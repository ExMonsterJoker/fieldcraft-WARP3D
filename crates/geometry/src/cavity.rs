//! Layer 1 stepped two-tier CAD cavity subtraction for Stage B2b (`geometry.crack_cavity`).
//!
//! Subtracts a planar Fracture Affected Zone (FAZ) cavity built from pre-compiled `G1` biarc
//! segments ([`BiarcSeg2`]) and an optional 2D wake polygon using Contingency B union-then-cut:
//!
//! 1. Extrude Cut 1 (the `±r_box` biarc offset strip) along `±plane_normal`.
//! 2. Extrude Cut 2 (the wake polygon overlapped by `0.25 * r_box` into Cut 1) along `±eps_slit`.
//! 3. Combine with guarded `BoolOp::Union(cut1, cut2)`.
//! 4. Subtract once from the host with guarded `BoolOp::Cut(host, union)`.
//!
//! All coordinates inside this module are geometry millimetres (converted from SI metres on
//! [`CrackCavityRecord`] through [`fieldcraft_model::units`]). Post-boolean face tagging matches
//! subtracted cutter `Plane` faces with negated outward normals (`dot(n1, n2) < -(1 - SAME_DIR)`)
//! and never falls back silently to `nearest(|_| true)`.

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_model::units::{geometry_length, to_geometry_length, to_geometry_point};
use fieldcraft_model::{BiarcSeg2, CavityFingerprint, CrackCavityRecord};
use solidcore_record::{Loop2, Plane, Region2, Seg2, Vec2, Vec3};
use solidcraft_kernel::{BoolOp, Body, guard};

use crate::partition::{SAME_DIRECTION, base_name, lexical};
use crate::{Error, Face, FaceSurface, LINEAR_TOLERANCE, Result, Shape, SurfaceMesh};

/// Parallel-direction sine tolerance for analytic surface matching.
const PARALLEL_SINE: f64 = 1e-6; // unit-factors: dimensionless sine of an angle
/// Cone half-angle tolerance (radians).
const SAME_ANGLE: f64 = 1e-9; // unit-factors: radians
/// Provisional overlap fraction of `r_box` extending Cut 2 (wake slit) into Cut 1 (FAZ strip)
/// so `BoolOp::Union` merges cleanly without coplanar seam faces or sliver walls.
const WAKE_OVERLAP_FRACTION: f64 = 0.25;
/// Maximum footprint sample spacing as a fraction of `r_box` for `d_clear` pre-check.
const CLEARANCE_SAMPLE_FRACTION: f64 = 0.1;
/// Search radius around the breakout footprint (multiple of `r_box`) for nearby fillets.
const FILLET_SEARCH_MULTIPLE: f64 = 2.0;
/// Minimum `r_box`-relative factor for `delta_out`.
const DELTA_OUT_MIN_FRACTION: f64 = 0.15;
/// Maximum `r_box`-relative factor for `delta_out`.
const DELTA_OUT_MAX_FRACTION: f64 = 0.5;
/// Maximum `d_clear`-relative factor for `delta_out`.
const DELTA_OUT_CLEAR_FRACTION: f64 = 0.35;
/// Maximum `r_fillet_min`-relative factor for `delta_out`.
const DELTA_OUT_FILLET_FRACTION: f64 = 0.25;
/// Minimum `tol_kernel` multiple for `delta_out`.
const DELTA_OUT_TOL_MULTIPLE: f64 = 10.0;
/// Hard cap on breakout footprint samples in `d_clear`.
const MAX_CLEARANCE_SAMPLES: usize = 2048;

/// FNV-1a 64-bit offset basis and prime for deterministic digests.
pub(crate) const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
pub(crate) const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Structured diff of face names produced by [`apply_cavity_cuts`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FaceNamingDiff {
    pub added: Vec<String>,
    pub split: Vec<String>,
    pub preserved: Vec<String>,
    pub missing: Vec<String>,
}

/// Summary of one stepped cavity subtraction applied to a host body.
#[derive(Debug, Clone, PartialEq)]
pub struct CavityCutReport {
    pub prefix: String,
    pub host_body: String,
    /// Removed volume in SI cubic metres (`m³`).
    pub volume_delta: f64,
    /// Tagged cavity tie-wall faces (`crack_cavity:<prefix>*`).
    pub cavity_faces: Vec<String>,
    /// Tagged wake slit faces (`crack_wake_{pos,neg}:<prefix>*`).
    pub wake_faces: Vec<String>,
    /// Minimum clearance to nearby fillets / other faces (SI metres).
    pub min_fillet_clearance: f64,
    pub face_naming_diff: FaceNamingDiff,
    pub fingerprint: CavityFingerprint,
}

/// Returns `true` if `name` strictly matches `crack_cavity:<prefix>` or
/// `crack_cavity:<prefix>#<digits>` (preventing `c1` vs `c10` prefix collisions).
pub fn matches_cavity_face(name: &str, prefix: &str) -> bool {
    let want = format!("crack_cavity:{prefix}");
    matches_exact_or_numbered(name, &want)
}

/// Returns `true` if `name` strictly matches `crack_wake_pos:<prefix>` or
/// `crack_wake_neg:<prefix>` (with optional `#<digits>` split suffix).
pub fn matches_wake_face(name: &str, prefix: &str) -> bool {
    let pos = format!("crack_wake_pos:{prefix}");
    let neg = format!("crack_wake_neg:{prefix}");
    matches_exact_or_numbered(name, &pos) || matches_exact_or_numbered(name, &neg)
}

fn matches_exact_or_numbered(name: &str, base: &str) -> bool {
    if name == base {
        return true;
    }
    match name.strip_prefix(base).and_then(|rest| rest.strip_prefix('#')) {
        Some(digits) => !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()),
        None => false,
    }
}

fn vec3(p: [f64; 3]) -> Vec3 {
    Vec3 { x: p[0], y: p[1], z: p[2] }
}

fn vec2(p: [f64; 2]) -> Vec2 {
    Vec2 { x: p[0], y: p[1] }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm3(sub3(a, b))
}

fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn add2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn scale2(a: [f64; 2], s: f64) -> [f64; 2] {
    [a[0] * s, a[1] * s]
}

fn norm2(a: [f64; 2]) -> f64 {
    dot2(a, a).sqrt()
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    norm2(sub2(a, b))
}

fn to_world(origin: [f64; 3], u: [f64; 3], v: [f64; 3], p: [f64; 2]) -> [f64; 3] {
    [origin[0] + p[0] * u[0] + p[1] * v[0], origin[1] + p[0] * u[1] + p[1] * v[1], origin[2] + p[0] * u[2] + p[1] * v[2]]
}

fn fnv_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_update_f64(hash: &mut u64, v: f64) {
    let bits = if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() };
    fnv_update(hash, &bits.to_le_bytes());
}

/// Shortest distance from `p` to triangle `(a, b, c)`.
fn point_triangle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let (ab, ac, ap) = (sub3(b, a), sub3(c, a), sub3(p, a));
    let (d1, d2) = (dot3(ab, ap), dot3(ac, ap));
    let lerp = |o: [f64; 3], d: [f64; 3], t: f64| [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
    if d1 <= 0.0 && d2 <= 0.0 {
        return dist3(p, a);
    }
    let bp = sub3(p, b);
    let (d3, d4) = (dot3(ab, bp), dot3(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return dist3(p, b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return dist3(p, lerp(a, ab, d1 / (d1 - d3)));
    }
    let cp = sub3(p, c);
    let (d5, d6) = (dot3(ab, cp), dot3(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return dist3(p, c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return dist3(p, lerp(a, ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return dist3(p, lerp(b, sub3(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let denom = va + vb + vc;
    if denom.abs() < f64::MIN_POSITIVE {
        return dist3(p, a);
    }
    let (v, w) = (vb / denom, vc / denom);
    dist3(p, [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w])
}

/// Computes `same_surface` between two analytic surfaces. When `negate_plane_normal` is `true`,
/// `Plane` faces require strictly negated outward normals (`dot(n1, n2) < -(1 - SAME_DIRECTION)`),
/// because subtracting the cutter solid turns its outward plane normals inside-out into cavity
/// walls.
fn same_surface_with_orientation(a: Option<FaceSurface>, b: Option<FaceSurface>, tol: f64, negate_plane_normal: bool) -> bool {
    let close = |x: [f64; 3], y: [f64; 3]| dist3(x, y) <= tol;
    let parallel = |x: [f64; 3], y: [f64; 3]| norm3(cross3(x, y)) <= PARALLEL_SINE;
    let on_line = |p: [f64; 3], o: [f64; 3], axis: [f64; 3]| norm3(cross3(sub3(p, o), axis)) <= tol;
    match (a, b) {
        (None, None) => true,
        (Some(FaceSurface::Plane { normal: n1, point: p1 }), Some(FaceSurface::Plane { normal: n2, point: p2 })) => {
            let dir_ok = if negate_plane_normal { dot3(n1, n2) < -(1.0 - SAME_DIRECTION) } else { dot3(n1, n2) > 1.0 - SAME_DIRECTION };
            dir_ok && dot3(sub3(p2, p1), n1).abs() <= tol
        }
        (Some(FaceSurface::Cylinder { origin: o1, axis: a1, radius: r1 }), Some(FaceSurface::Cylinder { origin: o2, axis: a2, radius: r2 })) => {
            (r1 - r2).abs() <= tol && parallel(a1, a2) && on_line(o2, o1, a1)
        }
        (Some(FaceSurface::Cone { apex: p1, axis: a1, half_angle: h1 }), Some(FaceSurface::Cone { apex: p2, axis: a2, half_angle: h2 })) => {
            close(p1, p2) && dot3(a1, a2) > 1.0 - SAME_DIRECTION && (h1 - h2).abs() <= SAME_ANGLE
        }
        (Some(FaceSurface::Sphere { center: c1, radius: r1 }), Some(FaceSurface::Sphere { center: c2, radius: r2 })) => {
            close(c1, c2) && (r1 - r2).abs() <= tol
        }
        (
            Some(FaceSurface::Torus { center: c1, axis: a1, major: m1, minor: n1 }),
            Some(FaceSurface::Torus { center: c2, axis: a2, major: m2, minor: n2 }),
        ) => close(c1, c2) && parallel(a1, a2) && (m1 - m2).abs() <= tol && (n1 - n2).abs() <= tol,
        _ => false,
    }
}

/// Converts a slice of [`BiarcSeg2`] from SI metres to geometry millimetres.
fn biarcs_to_mm(biarcs: &[BiarcSeg2]) -> Vec<BiarcSeg2> {
    let len = to_geometry_length;
    biarcs
        .iter()
        .map(|seg| match *seg {
            BiarcSeg2::Line { start, end, s0, s1 } => {
                BiarcSeg2::Line { start: [len(start[0]), len(start[1])], end: [len(end[0]), len(end[1])], s0: len(s0), s1: len(s1) }
            }
            BiarcSeg2::Arc { start, end, center, radius, sweep_rad, s0, s1 } => BiarcSeg2::Arc {
                start: [len(start[0]), len(start[1])],
                end: [len(end[0]), len(end[1])],
                center: [len(center[0]), len(center[1])],
                radius: len(radius),
                sweep_rad,
                s0: len(s0),
                s1: len(s1),
            },
        })
        .collect()
}

/// Samples the un-oversized biarc breakout footprint in 3D geometry coordinates (mm).
fn sample_footprint(origin: [f64; 3], u: [f64; 3], v: [f64; 3], biarcs_mm: &[BiarcSeg2], r_box_mm: f64) -> Vec<[f64; 3]> {
    let step = (CLEARANCE_SAMPLE_FRACTION * r_box_mm).max(LINEAR_TOLERANCE);
    let mut pts = Vec::new();
    for seg in biarcs_mm {
        let seg_len = (seg.s1() - seg.s0()).abs();
        let remaining = MAX_CLEARANCE_SAMPLES.saturating_sub(pts.len());
        if remaining == 0 {
            break;
        }
        let n = ((seg_len / step).ceil() as usize).clamp(1, remaining.max(1));
        for k in 0..=n {
            if pts.len() >= MAX_CLEARANCE_SAMPLES {
                break;
            }
            let t = (k as f64) / (n as f64);
            let p2 = match *seg {
                BiarcSeg2::Line { start, end, .. } => [start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1])],
                BiarcSeg2::Arc { start, center, radius, sweep_rad, .. } => {
                    let a0 = (start[1] - center[1]).atan2(start[0] - center[0]);
                    let a = a0 + t * sweep_rad;
                    [center[0] + radius * a.cos(), center[1] + radius * a.sin()]
                }
            };
            pts.push(to_world(origin, u, v, p2));
        }
    }
    pts
}

/// Analytic point-to-surface distance (always >= 0) for excluding curved breakout faces
/// independently of tessellation chord error.
fn point_surface_dist(p: [f64; 3], surf: FaceSurface) -> f64 {
    match surf {
        FaceSurface::Plane { normal, point } => dot3(sub3(p, point), normal).abs(),
        FaceSurface::Cylinder { origin, axis, radius } => (norm3(cross3(sub3(p, origin), axis)) - radius).abs(),
        FaceSurface::Sphere { center, radius } => (dist3(p, center) - radius).abs(),
        FaceSurface::Torus { center, axis, major, minor } => {
            let d = sub3(p, center);
            let z = dot3(d, axis);
            let radial = norm3([d[0] - z * axis[0], d[1] - z * axis[1], d[2] - z * axis[2]]);
            ((radial - major).hypot(z) - minor).abs()
        }
        FaceSurface::Cone { apex, axis, half_angle } => {
            let d = sub3(p, apex);
            let z = dot3(d, axis);
            let radial = norm3([d[0] - z * axis[0], d[1] - z * axis[1], d[2] - z * axis[2]]);
            if z < 0.0 {
                norm3(d)
            } else {
                (radial * half_angle.cos() - z * half_angle.sin()).abs()
            }
        }
    }
}

/// Returns `(d_clear, r_fillet_min, delta_out_mm)` in geometry millimetres.
///
/// Enforces the locked rule from `doc-b2b-cad-cavity-design.md`:
/// `delta_out = min(0.5 * r_box, 0.35 * d_clear, 0.25 * r_fillet_min) >= max(0.15 * r_box, 10 * tol_kernel)`.
fn check_clearance_and_delta_out(
    prefix: &str,
    footprint: &[[f64; 3]],
    host_surfaces: &[Option<FaceSurface>],
    host_mesh: &SurfaceMesh,
    r_box_mm: f64,
    requested_delta_out_mm: f64,
    tol_kernel: f64,
    host_tess_tol: f64,
) -> Result<(f64, f64, f64)> {
    // Compute minimum triangle distance from the footprint to each host face.
    let mut face_min_dist = vec![f64::INFINITY; host_surfaces.len()];
    for (tri, &f) in host_mesh.triangles.iter().zip(&host_mesh.tri_face) {
        let Some(slot) = face_min_dist.get_mut(f as usize) else { continue };
        let q = |k: usize| tri.get(k).and_then(|&idx| host_mesh.positions.get(idx as usize)).copied().unwrap_or([0.0; 3]);
        let (a, b, c) = (q(0), q(1), q(2));
        for &p in footprint {
            let d = point_triangle(p, a, b, c);
            if d.is_finite() {
                *slot = slot.min(d);
            }
        }
    }

    // Exclude breakout faces using exact analytic distance when available (preventing curved
    // faces such as a cylindrical bore from being misclassified as `F_other` by chord error).
    let mut d_clear = f64::INFINITY;
    let mut r_fillet_min = f64::INFINITY;
    let search_r = FILLET_SEARCH_MULTIPLE * r_box_mm;
    for (f, &d_face) in face_min_dist.iter().enumerate() {
        let surf = host_surfaces.get(f).copied().flatten();
        let is_breakout = match surf {
            Some(s) => {
                let d_analytic = footprint.iter().map(|&p| point_surface_dist(p, s)).fold(f64::INFINITY, f64::min);
                d_analytic <= tol_kernel && d_face <= host_tess_tol.max(tol_kernel)
            }
            None => d_face <= host_tess_tol.max(tol_kernel),
        };
        if is_breakout {
            continue;
        }
        d_clear = d_clear.min(d_face);
        if d_face <= search_r {
            match surf {
                Some(FaceSurface::Cylinder { radius, .. }) if radius.is_finite() && radius > 0.0 => {
                    r_fillet_min = r_fillet_min.min(radius);
                }
                Some(FaceSurface::Torus { minor, .. }) if minor.is_finite() && minor > 0.0 => {
                    r_fillet_min = r_fillet_min.min(minor);
                }
                _ => {}
            }
        }
    }

    let delta_max = (DELTA_OUT_MAX_FRACTION * r_box_mm).min(DELTA_OUT_CLEAR_FRACTION * d_clear).min(DELTA_OUT_FILLET_FRACTION * r_fillet_min);
    let delta_min = (DELTA_OUT_MIN_FRACTION * r_box_mm).max(DELTA_OUT_TOL_MULTIPLE * tol_kernel);
    if !delta_max.is_finite() || delta_max < delta_min {
        return Err(Error::Invalid(format!(
            "cavity_cutter: delta_out bounds infeasible for `{prefix}` (delta_max={delta_max:.6e} < delta_min={delta_min:.6e}, d_clear={d_clear:.6e}, r_fillet_min={r_fillet_min:.6e})"
        )));
    }
    let effective = if requested_delta_out_mm.is_finite() && requested_delta_out_mm > 0.0 {
        if requested_delta_out_mm < delta_min {
            return Err(Error::Invalid(format!(
                "cavity_cutter: requested delta_out={:.6e} < min bound {delta_min:.6e} for `{prefix}`",
                requested_delta_out_mm
            )));
        }
        requested_delta_out_mm.min(delta_max)
    } else {
        delta_max
    };
    Ok((d_clear, r_fillet_min, effective))
}

fn seg_unit_tangent_start(seg: &BiarcSeg2) -> Option<[f64; 2]> {
    match *seg {
        BiarcSeg2::Line { start, end, .. } => {
            let d = sub2(end, start);
            let len = norm2(d);
            (len > 0.0 && len.is_finite()).then(|| scale2(d, 1.0 / len))
        }
        BiarcSeg2::Arc { start, center, sweep_rad, .. } => {
            let r = sub2(start, center);
            let len = norm2(r);
            if !(len > 0.0 && len.is_finite()) {
                return None;
            }
            let sign = if sweep_rad >= 0.0 { 1.0 } else { -1.0 };
            Some([-sign * r[1] / len, sign * r[0] / len])
        }
    }
}

fn seg_unit_tangent_end(seg: &BiarcSeg2) -> Option<[f64; 2]> {
    match *seg {
        BiarcSeg2::Line { start, end, .. } => {
            let d = sub2(end, start);
            let len = norm2(d);
            (len > 0.0 && len.is_finite()).then(|| scale2(d, 1.0 / len))
        }
        BiarcSeg2::Arc { end, center, sweep_rad, .. } => {
            let r = sub2(end, center);
            let len = norm2(r);
            if !(len > 0.0 && len.is_finite()) {
                return None;
            }
            let sign = if sweep_rad >= 0.0 { 1.0 } else { -1.0 };
            Some([-sign * r[1] / len, sign * r[0] / len])
        }
    }
}

/// Computes the signed area of a closed `Seg2` loop (positive = CCW).
fn seg2_loop_signed_area(segs: &[Seg2]) -> f64 {
    let mut area = 0.0;
    for seg in segs {
        match *seg {
            Seg2::Line { a, b } => {
                area += 0.5 * (a.x * b.y - b.x * a.y);
            }
            Seg2::Arc { center, radius, start, sweep } => {
                let a = [center.x + radius * start.cos(), center.y + radius * start.sin()];
                let end = start + sweep;
                let b = [center.x + radius * end.cos(), center.y + radius * end.sin()];
                area += 0.5 * (a[0] * b[1] - b[0] * a[1]);
                area += 0.5 * radius * radius * (sweep - sweep.sin());
            }
            _ => {}
        }
    }
    area
}

/// Offsets one [`BiarcSeg2`] by signed distance `d` along its left normal `(-t.y, t.x)`.
fn offset_biarc_seg(seg: &BiarcSeg2, d: f64, tol: f64) -> Result<(Seg2, [f64; 2], [f64; 2])> {
    match *seg {
        BiarcSeg2::Line { start, end, .. } => {
            let dir = sub2(end, start);
            let len = norm2(dir);
            if !(len > tol && len.is_finite()) {
                return Err(Error::Invalid("cavity_cutter: degenerate zero-length biarc line segment".into()));
            }
            let n_left = [-dir[1] / len, dir[0] / len];
            let a = add2(start, scale2(n_left, d));
            let b = add2(end, scale2(n_left, d));
            Ok((Seg2::Line { a: vec2(a), b: vec2(b) }, a, b))
        }
        BiarcSeg2::Arc { start, end, center, radius, sweep_rad, .. } => {
            // For CCW (sweep > 0), left normal points inward toward center.
            let new_r = if sweep_rad >= 0.0 { radius - d } else { radius + d };
            if !(new_r > tol && new_r.is_finite()) {
                return Err(Error::Invalid(format!("cavity_cutter: offset radius {new_r:.6e} collapsed (source radius={radius:.6e}, offset={d:.6e})")));
            }
            let a0 = (start[1] - center[1]).atan2(start[0] - center[0]);
            let a1 = (end[1] - center[1]).atan2(end[0] - center[0]);
            let p0 = [center[0] + new_r * a0.cos(), center[1] + new_r * a0.sin()];
            let p1 = [center[0] + new_r * a1.cos(), center[1] + new_r * a1.sin()];
            Ok((Seg2::Arc { center: vec2(center), radius: new_r, start: a0, sweep: sweep_rad }, p0, p1))
        }
    }
}

fn reverse_seg2(seg: Seg2) -> Seg2 {
    match seg {
        Seg2::Line { a, b } => Seg2::Line { a: b, b: a },
        Seg2::Arc { center, radius, start, sweep } => Seg2::Arc { center, radius, start: start + sweep, sweep: -sweep },
        other => other,
    }
}

fn seg_start_end(seg: &BiarcSeg2) -> ([f64; 2], [f64; 2]) {
    match *seg {
        BiarcSeg2::Line { start, end, .. } | BiarcSeg2::Arc { start, end, .. } => (start, end),
    }
}

/// Computes the signed area of a closed biarc loop (positive = CCW).
fn biarc_signed_area(biarcs: &[BiarcSeg2]) -> f64 {
    let mut area = 0.0;
    for seg in biarcs {
        match *seg {
            BiarcSeg2::Line { start, end, .. } => {
                area += 0.5 * (start[0] * end[1] - end[0] * start[1]);
            }
            BiarcSeg2::Arc { start, end, radius, sweep_rad, .. } => {
                area += 0.5 * (start[0] * end[1] - end[0] * start[1]);
                area += 0.5 * radius * radius * (sweep_rad - sweep_rad.sin());
            }
        }
    }
    area
}

/// Builds the 2D `Region2` for Cut 1 (the `±r_box` biarc FAZ strip).
///
/// For open curves, extends both ends tangentially outward by `delta_out_mm` along the `±r_box`
/// offset lines before closing the start/end caps, and emits the outer loop in CCW order.
fn build_cut1_region(biarcs_mm: &[BiarcSeg2], r_box_mm: f64, delta_out_mm: f64, tol: f64) -> Result<Region2> {
    let (Some(first), Some(last)) = (biarcs_mm.first(), biarcs_mm.last()) else {
        return Err(Error::Invalid("cavity_cutter: biarcs must be non-empty".into()));
    };
    let (p_start, _) = seg_start_end(first);
    let (_, p_end) = seg_start_end(last);
    let is_closed = biarcs_mm.len() >= 2 && dist2(p_start, p_end) <= tol.max(1e-6 * r_box_mm);

    if is_closed {
        let ccw = biarc_signed_area(biarcs_mm) >= 0.0;
        let d_outer = if ccw { -r_box_mm } else { r_box_mm };
        let d_inner = -d_outer;
        let mut outer_segs = Vec::with_capacity(biarcs_mm.len());
        let mut inner_segs = Vec::with_capacity(biarcs_mm.len());
        for seg in biarcs_mm {
            outer_segs.push(offset_biarc_seg(seg, d_outer, tol)?.0);
            inner_segs.push(reverse_seg2(offset_biarc_seg(seg, d_inner, tol)?.0));
        }
        Ok(Region2 { outer: Loop2 { segs: outer_segs }, holes: vec![Loop2 { segs: inner_segs }] })
    } else {
        let t_start = seg_unit_tangent_start(first)
            .ok_or_else(|| Error::Invalid("cavity_cutter: degenerate start tangent on biarc curve".into()))?;
        let t_end = seg_unit_tangent_end(last)
            .ok_or_else(|| Error::Invalid("cavity_cutter: degenerate end tangent on biarc curve".into()))?;
        let ext = if delta_out_mm.is_finite() && delta_out_mm > tol { delta_out_mm } else { 0.0 };

        let mut left_segs = Vec::with_capacity(biarcs_mm.len());
        let mut left_start = [0.0; 2];
        let mut left_end = [0.0; 2];
        for (i, seg) in biarcs_mm.iter().enumerate() {
            let (s, a, b) = offset_biarc_seg(seg, r_box_mm, tol)?;
            if i == 0 {
                left_start = a;
            }
            left_end = b;
            left_segs.push(s);
        }
        let mut right_segs = Vec::with_capacity(biarcs_mm.len());
        let mut right_start = [0.0; 2];
        let mut right_end = [0.0; 2];
        for (i, seg) in biarcs_mm.iter().enumerate() {
            let (s, a, b) = offset_biarc_seg(seg, -r_box_mm, tol)?;
            if i == 0 {
                right_start = a;
            }
            right_end = b;
            right_segs.push(s);
        }

        let left_start_ext = add2(left_start, scale2(t_start, -ext));
        let left_end_ext = add2(left_end, scale2(t_end, ext));
        let right_start_ext = add2(right_start, scale2(t_start, -ext));
        let right_end_ext = add2(right_end, scale2(t_end, ext));

        let mut segs = Vec::with_capacity(biarcs_mm.len() * 2 + 6);
        if ext > 0.0 {
            segs.push(Seg2::Line { a: vec2(left_start_ext), b: vec2(left_start) });
        }
        segs.extend(left_segs);
        if ext > 0.0 {
            segs.push(Seg2::Line { a: vec2(left_end), b: vec2(left_end_ext) });
        }
        // End cap: left_end_ext -> right_end_ext
        segs.push(Seg2::Line { a: vec2(left_end_ext), b: vec2(right_end_ext) });
        if ext > 0.0 {
            segs.push(Seg2::Line { a: vec2(right_end_ext), b: vec2(right_end) });
        }
        // Right side reversed: right_end -> right_start
        for s in right_segs.into_iter().rev() {
            segs.push(reverse_seg2(s));
        }
        if ext > 0.0 {
            segs.push(Seg2::Line { a: vec2(right_start), b: vec2(right_start_ext) });
        }
        // Start cap: right_start_ext -> left_start_ext
        segs.push(Seg2::Line { a: vec2(right_start_ext), b: vec2(left_start_ext) });

        // Guarantee CCW orientation for the outer loop.
        if seg2_loop_signed_area(&segs) < 0.0 {
            segs.reverse();
            for s in &mut segs {
                *s = reverse_seg2(*s);
            }
        }
        Ok(Region2 { outer: Loop2 { segs }, holes: Vec::new() })
    }
}

/// Returns `(distance, unit_left_normal)` from `p` to the closest point on `seg`.
fn closest_distance_and_normal_on_seg(p: [f64; 2], seg: &BiarcSeg2) -> Option<(f64, [f64; 2])> {
    match *seg {
        BiarcSeg2::Line { start, end, .. } => {
            let d = sub2(end, start);
            let len_sq = dot2(d, d);
            if !(len_sq > 0.0 && len_sq.is_finite()) {
                return None;
            }
            let t = (dot2(sub2(p, start), d) / len_sq).clamp(0.0, 1.0);
            let q = add2(start, scale2(d, t));
            let len = len_sq.sqrt();
            Some((dist2(p, q), [-d[1] / len, d[0] / len]))
        }
        BiarcSeg2::Arc { start, end, center, radius, sweep_rad, .. } => {
            if !(radius > 0.0 && radius.is_finite()) {
                return None;
            }
            let a0 = (start[1] - center[1]).atan2(start[0] - center[0]);
            let v = sub2(p, center);
            let r_p = norm2(v);
            if r_p > 0.0 && r_p.is_finite() {
                let mut da = v[1].atan2(v[0]) - a0;
                if sweep_rad >= 0.0 {
                    while da < 0.0 {
                        da += std::f64::consts::TAU;
                    }
                    while da >= std::f64::consts::TAU {
                        da -= std::f64::consts::TAU;
                    }
                    if da <= sweep_rad {
                        return Some(((r_p - radius).abs(), scale2(v, 1.0 / r_p)));
                    }
                } else {
                    while da > 0.0 {
                        da -= std::f64::consts::TAU;
                    }
                    while da <= -std::f64::consts::TAU {
                        da += std::f64::consts::TAU;
                    }
                    if da >= sweep_rad {
                        return Some(((r_p - radius).abs(), scale2(v, 1.0 / r_p)));
                    }
                }
            }
            let d_s = dist2(p, start);
            let d_e = dist2(p, end);
            let (q, d_best) = if d_s <= d_e { (start, d_s) } else { (end, d_e) };
            let rq = sub2(q, center);
            let rq_len = norm2(rq);
            if !(rq_len > 0.0 && rq_len.is_finite()) {
                return None;
            }
            Some((d_best, scale2(rq, 1.0 / rq_len)))
        }
    }
}

/// Extends vertices of `wake_poly_mm` that lie on the biarc centerline (including interior arc
/// samples) into Cut 1 by `overlap` (`0.25 * r_box`) along the segment's normal away from the
/// wake interior so Cut 2 overlaps Cut 1 cleanly during `BoolOp::Union`.
fn overlap_wake_polygon(wake_poly_mm: &[[f64; 2]], biarcs_mm: &[BiarcSeg2], overlap: f64, r_box_mm: f64) -> Vec<Vec2> {
    let n = wake_poly_mm.len();
    if n < 3 {
        return Vec::new();
    }
    let centroid = wake_poly_mm.iter().fold([0.0; 2], |acc, p| [acc[0] + p[0] / (n as f64), acc[1] + p[1] / (n as f64)]);
    let snap_tol = 0.25 * r_box_mm;
    let mut out = Vec::with_capacity(n);
    for &p in wake_poly_mm {
        let best = biarcs_mm
            .iter()
            .filter_map(|seg| closest_distance_and_normal_on_seg(p, seg))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let moved = match best {
            Some((d, normal)) if d <= snap_tol => {
                // Orient the segment normal away from the wake interior (into Cut 1).
                let to_interior = sub2(centroid, p);
                let into_cut1 = if dot2(normal, to_interior) > 0.0 { scale2(normal, -1.0) } else { normal };
                add2(p, scale2(into_cut1, overlap))
            }
            _ => p,
        };
        out.push(vec2(moved));
    }
    // Check signed area to ensure CCW loop orientation for SolidCraft extrude.
    let mut area2 = 0.0;
    for i in 0..out.len() {
        let a = out[i];
        let b = out[(i + 1) % out.len()];
        area2 += a.x * b.y - b.x * a.y;
    }
    if area2 < 0.0 {
        out.reverse();
    }
    out
}

/// Extracts analytic surfaces of a raw kernel `Body`.
fn body_surfaces(body: &Body) -> Result<Vec<Option<FaceSurface>>> {
    let xyz = |v: Vec3| [v.x, v.y, v.z];
    guard("cavity face surfaces", || {
        Ok((0..body.face_count())
            .map(|f| {
                solidcraft_kernel::face_surface(body, f).map(|s| match s {
                    solidcraft_kernel::FaceSurface::Plane { normal, point } => {
                        FaceSurface::Plane { normal: xyz(normal.vec()), point: xyz(point) }
                    }
                    solidcraft_kernel::FaceSurface::Cylinder { origin, axis, radius } => {
                        FaceSurface::Cylinder { origin: xyz(origin), axis: xyz(axis.vec()), radius }
                    }
                    solidcraft_kernel::FaceSurface::Cone { apex, axis, half_angle } => {
                        FaceSurface::Cone { apex: xyz(apex), axis: xyz(axis.vec()), half_angle }
                    }
                    solidcraft_kernel::FaceSurface::Sphere { center, radius } => FaceSurface::Sphere { center: xyz(center), radius },
                    solidcraft_kernel::FaceSurface::Torus { center, axis, major, minor } => {
                        FaceSurface::Torus { center: xyz(center), axis: xyz(axis.vec()), major, minor }
                    }
                })
            })
            .collect())
    })
    .map_err(Error::from)
}

/// Computes per-face area-weighted centroids from a tessellation mesh.
fn face_centroids(mesh: &SurfaceMesh, count: usize) -> Vec<[f64; 3]> {
    let mut sums = vec![([0.0; 3], 0.0_f64); count];
    for (tri, &f) in mesh.triangles.iter().zip(&mesh.tri_face) {
        let Some((sum, area)) = sums.get_mut(f as usize) else { continue };
        let q = |k: usize| tri.get(k).and_then(|&i| mesh.positions.get(i as usize)).copied().unwrap_or([0.0; 3]);
        let (a, b, c) = (q(0), q(1), q(2));
        let cr = cross3(sub3(b, a), sub3(c, a));
        let w = 0.5 * norm3(cr);
        for k in 0..3 {
            sum[k] += w * (a[k] + b[k] + c[k]) / 3.0;
        }
        *area += w;
    }
    sums.into_iter().map(|(s, w)| if w > 0.0 && w.is_finite() { s.map(|x| x / w) } else { s }).collect()
}

/// Computes a deterministic point lying directly on each face (centroid of its largest triangle),
/// avoiding hole interiors where a face's area-weighted centroid can fall off the face.
fn face_sample_points(mesh: &SurfaceMesh, count: usize) -> Vec<[f64; 3]> {
    let mut best = vec![([0.0; 3], -1.0_f64); count];
    for (tri, &f) in mesh.triangles.iter().zip(&mesh.tri_face) {
        let Some(slot) = best.get_mut(f as usize) else { continue };
        let q = |k: usize| tri.get(k).and_then(|&i| mesh.positions.get(i as usize)).copied().unwrap_or([0.0; 3]);
        let (a, b, c) = (q(0), q(1), q(2));
        let area = 0.5 * norm3(cross3(sub3(b, a), sub3(c, a)));
        if area > slot.1 {
            *slot = ([(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0], area);
        }
    }
    best.into_iter().map(|(p, _)| p).collect()
}

/// Minimum distance from `p` to any triangle of `face_idx` in `mesh`.
fn min_dist_to_face(p: [f64; 3], face_idx: usize, mesh: &SurfaceMesh) -> f64 {
    let mut best = f64::INFINITY;
    for (tri, &f) in mesh.triangles.iter().zip(&mesh.tri_face) {
        if f as usize != face_idx {
            continue;
        }
        let q = |k: usize| tri.get(k).and_then(|&i| mesh.positions.get(i as usize)).copied().unwrap_or([0.0; 3]);
        let d = point_triangle(p, q(0), q(1), q(2));
        if d.is_finite() {
            best = best.min(d);
        }
    }
    best
}

/// Subtracts the stepped two-tier cavity defined by `spec` from `body`.
///
/// Uses Contingency B union-then-cut (`BoolOp::Union(cut1, cut2)` then `BoolOp::Cut(host, union)`)
/// and cutter-local face tagging with strict negated outward `Plane` normal matching.
pub fn apply_cavity_cuts(body: &Shape, spec: &CrackCavityRecord) -> Result<(Shape, CavityCutReport)> {
    spec.validate().map_err(|e| Error::Invalid(format!("cavity_cutter: {e}")))?;

    let r_box_mm = to_geometry_length(spec.r_box);
    let eps_slit_mm = to_geometry_length(spec.eps_slit);
    let delta_out_req_mm = to_geometry_length(spec.delta_out);
    let origin_mm = to_geometry_point(spec.plane_origin);
    let tol_kernel = LINEAR_TOLERANCE;
    let biarcs_mm = biarcs_to_mm(&spec.biarcs);

    let host_measure = body.measure()?;
    let host_size = body.size()?;
    let host_surfaces = body.face_surfaces()?;
    let host_tess_tol = (host_size * crate::edges::EDGE_TOLERANCE).max(tol_kernel);
    let host_mesh = body.tessellate(host_tess_tol)?;

    // 1. Pre-check `d_clear` / `r_fillet_min` -> `delta_out` bounds.
    let footprint = sample_footprint(origin_mm, spec.plane_u, spec.plane_v, &biarcs_mm, r_box_mm);
    let (_d_clear, r_fillet_min, delta_out_mm) = check_clearance_and_delta_out(
        &spec.prefix,
        &footprint,
        &host_surfaces,
        &host_mesh,
        r_box_mm,
        delta_out_req_mm,
        tol_kernel,
        host_tess_tol,
    )?;

    // 2. Build Cut 1 (FAZ strip) and optional Cut 2 (wake slit) on `Plane { origin, x, y }`.
    let plane = Plane { origin: vec3(origin_mm), x: vec3(spec.plane_u), y: vec3(spec.plane_v) };
    let region1 = build_cut1_region(&biarcs_mm, r_box_mm, delta_out_mm, tol_kernel)?;
    let cut1_bodies = guard("cavity cut1 extrude", || solidcraft_kernel::extrude(&plane, std::slice::from_ref(&region1), -r_box_mm, r_box_mm))
        .map_err(|e| Error::Failed(format!("cavity_cutter: Cut 1 extrude failed for `{}`: {e}", spec.prefix)))?;
    let cut1 = cut1_bodies
        .into_iter()
        .next()
        .ok_or_else(|| Error::Failed(format!("cavity_cutter: Cut 1 extrude produced no solid for `{}`", spec.prefix)))?;
    let cut1_surfaces = body_surfaces(&cut1)?;

    let (cutter, cut2_surfaces) = if !spec.wake_polygon.is_empty() {
        let wake_mm: Vec<[f64; 2]> = spec.wake_polygon.iter().map(|p| [to_geometry_length(p[0]), to_geometry_length(p[1])]).collect();
        let wake_pts = overlap_wake_polygon(&wake_mm, &biarcs_mm, WAKE_OVERLAP_FRACTION * r_box_mm, r_box_mm);
        if wake_pts.len() < 3 {
            return Err(Error::Invalid(format!("cavity_cutter: wake_polygon has fewer than 3 vertices for `{}`", spec.prefix)));
        }
        let region2 = Region2 { outer: Loop2::polygon(&wake_pts), holes: Vec::new() };
        let cut2_bodies =
            guard("cavity cut2 extrude", || solidcraft_kernel::extrude(&plane, std::slice::from_ref(&region2), -eps_slit_mm, eps_slit_mm))
                .map_err(|e| Error::Failed(format!("cavity_cutter: Cut 2 extrude failed for `{}`: {e}", spec.prefix)))?;
        let cut2 = cut2_bodies
            .into_iter()
            .next()
            .ok_or_else(|| Error::Failed(format!("cavity_cutter: Cut 2 extrude produced no solid for `{}`", spec.prefix)))?;
        let c2_surfs = body_surfaces(&cut2)?;
        let union = guard("cavity cutter union", || solidcraft_kernel::boolean(&cut1, &cut2, BoolOp::Union))
            .map_err(|e| Error::Failed(format!("cavity_subtract: union of Cut 1 and Cut 2 failed for `{}`: {e}", spec.prefix)))?
            .ok_or_else(|| Error::Failed(format!("cavity_subtract: union of Cut 1 and Cut 2 returned empty solid for `{}`", spec.prefix)))?;
        (union, c2_surfs)
    } else {
        (cut1, Vec::new())
    };

    // 3. Contingency B: single `BoolOp::Cut(host, union)`.
    let result_body = guard("cavity host cut", || solidcraft_kernel::boolean(&body.body, &cutter, BoolOp::Cut))
        .map_err(|e| Error::Failed(format!("cavity_subtract: host cut failed for `{}`: {e}", spec.prefix)))?
        .ok_or_else(|| Error::Failed(format!("cavity_subtract: host cut returned empty solid for `{}`", spec.prefix)))?;

    let mut result_shape = Shape {
        name: body.name.clone(),
        body: result_body,
        faces: Vec::new(),
        face_map: Vec::new(),
        cuts: Vec::new(),
        color: body.color,
    };
    let result_measure = result_shape.measure()?;
    let result_surfaces = result_shape.face_surfaces()?;
    let result_mesh = result_shape.tessellate(host_tess_tol)?;
    let count = result_surfaces.len();
    let centroids = face_centroids(&result_mesh, count);
    let sample_points = face_sample_points(&result_mesh, count);

    // 4. Cutter-local face tagging with strict negated-normal `Plane` matching and no silent fallback.
    let match_tol = (0.1 * eps_slit_mm).min(1e-4 * r_box_mm).max(tol_kernel);
    let mut raw_names: Vec<(String, bool)> = Vec::with_capacity(count);
    let mut matched_host_bases = BTreeSet::new();

    for i in 0..count {
        let surf = result_surfaces.get(i).copied().flatten();
        let centroid = centroids.get(i).copied().unwrap_or([0.0; 3]);
        let probe = sample_points.get(i).copied().unwrap_or(centroid);

        // (a) Try matching a host face by surface + proximity using an on-face sample point.
        let mut best_host: Option<(f64, usize)> = None;
        for (h, &hs) in host_surfaces.iter().enumerate() {
            if same_surface_with_orientation(surf, hs, match_tol, false) {
                let d = min_dist_to_face(probe, h, &host_mesh);
                if best_host.is_none_or(|(bd, _)| d < bd) {
                    best_host = Some((d, h));
                }
            }
        }
        if let Some((d, h)) = best_host
            && d <= host_tess_tol.max(10.0 * match_tol)
            && let Some(hface) = body.faces.get(h)
        {
            matched_host_bases.insert(base_name(&hface.name).to_string());
            raw_names.push((hface.name.clone(), hface.exact));
            continue;
        }

        // (b) Try matching Cut 2 (wake slit) with negated outward `Plane` normal.
        if let Some(FaceSurface::Plane { normal: r_normal, .. }) = surf
            && cut2_surfaces.iter().any(|&cs| same_surface_with_orientation(surf, cs, match_tol, true))
        {
            let along = dot3(r_normal, spec.plane_normal);
            if along.abs() > 1.0 - SAME_DIRECTION {
                // Subtracted face whose outward normal points `-plane_normal` lies on the `+eps_slit` side.
                let label = if along < 0.0 {
                    format!("crack_wake_pos:{}", spec.prefix)
                } else {
                    format!("crack_wake_neg:{}", spec.prefix)
                };
                raw_names.push((label, true));
                continue;
            }
            raw_names.push((format!("crack_cavity:{}", spec.prefix), true));
            continue;
        }

        // (c) Try matching Cut 1 (FAZ tie walls) with negated outward `Plane` normal.
        if cut1_surfaces.iter().any(|&cs| same_surface_with_orientation(surf, cs, match_tol, true)) {
            raw_names.push((format!("crack_cavity:{}", spec.prefix), true));
            continue;
        }

        // (d) Try matching non-planar Cut 2 walls (if any).
        if !cut2_surfaces.is_empty() && cut2_surfaces.iter().any(|&cs| same_surface_with_orientation(surf, cs, match_tol, true)) {
            raw_names.push((format!("crack_cavity:{}", spec.prefix), true));
            continue;
        }

        // No silent `nearest(|_| true)` fallback: report detailed diagnostic error.
        let mut nearest_d = f64::INFINITY;
        for h in 0..host_surfaces.len() {
            let d = min_dist_to_face(centroid, h, &host_mesh);
            if d.is_finite() {
                nearest_d = nearest_d.min(d);
            }
        }
        return Err(Error::Failed(format!(
            "cavity_face_naming: unmatched face {i} on body `{}` (centroid={centroid:?}, surface={surf:?}, nearest_host_dist={nearest_d:.6e})",
            body.name
        )));
    }

    // 5. Lexical renumbering for split faces sharing the same base name.
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by(|&a, &b| lexical(centroids.get(a).unwrap_or(&[0.0; 3]), centroids.get(b).unwrap_or(&[0.0; 3]), host_size));
    let bases: Vec<String> = raw_names.iter().map(|(nm, _)| base_name(nm).to_string()).collect();
    let mut final_names: Vec<Option<String>> = vec![None; count];
    let mut grouped: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &idx in &order {
        if let Some(b) = bases.get(idx) {
            grouped.entry(b.clone()).or_default().push(idx);
        }
    }
    let mut split_diff = Vec::new();
    for (base, idxs) in &grouped {
        let distinct = {
            let mut v: Vec<&str> = idxs.iter().filter_map(|&j| raw_names.get(j).map(|x| x.0.as_str())).collect();
            v.sort_unstable();
            v.dedup();
            v.len() == idxs.len()
        };
        if idxs.len() > 1 && !distinct {
            split_diff.push(base.clone());
        }
        for (k, &j) in idxs.iter().enumerate() {
            if let Some(slot) = final_names.get_mut(j) {
                *slot = Some(if distinct {
                    raw_names.get(j).map(|x| x.0.clone()).unwrap_or_default()
                } else {
                    format!("{base}#{k}")
                });
            }
        }
    }

    result_shape.faces = (0..count)
        .map(|i| Face {
            name: final_names.get(i).and_then(Option::as_deref).unwrap_or_default().to_string(),
            exact: raw_names.get(i).is_some_and(|x| x.1),
            members: Vec::new(),
            kept_surface: None,
        })
        .collect();

    // 6. Build FaceNamingDiff, fingerprint, and CavityCutReport (SI units).
    let host_name_set: BTreeSet<String> = body.faces.iter().map(|f| f.name.clone()).collect();
    let result_name_set: BTreeSet<String> = result_shape.faces.iter().map(|f| f.name.clone()).collect();
    let preserved: Vec<String> = host_name_set.intersection(&result_name_set).cloned().collect();
    let missing: Vec<String> = body
        .faces
        .iter()
        .map(|f| base_name(&f.name).to_string())
        .collect::<BTreeSet<_>>()
        .difference(&matched_host_bases)
        .cloned()
        .collect();
    let added: Vec<String> = result_name_set.difference(&host_name_set).cloned().collect();

    let mut cavity_faces: Vec<String> = result_shape.faces.iter().map(|f| f.name.clone()).filter(|n| matches_cavity_face(n, &spec.prefix)).collect();
    cavity_faces.sort();
    let mut wake_faces: Vec<String> = result_shape.faces.iter().map(|f| f.name.clone()).filter(|n| matches_wake_face(n, &spec.prefix)).collect();
    wake_faces.sort();

    let m_per_mm = geometry_length(1.0);
    let vol_delta_mm3 = (host_measure.volume - result_measure.volume).max(0.0);
    let volume_delta = vol_delta_mm3 * m_per_mm * m_per_mm * m_per_mm;
    let min_fillet_clearance = if r_fillet_min.is_finite() { geometry_length(r_fillet_min) } else { f64::INFINITY };

    let mut checksum = FNV_OFFSET;
    fnv_update(&mut checksum, spec.prefix.as_bytes());
    fnv_update_f64(&mut checksum, volume_delta);
    for (i, f) in result_shape.faces.iter().enumerate() {
        if matches_cavity_face(&f.name, &spec.prefix) || matches_wake_face(&f.name, &spec.prefix) {
            fnv_update(&mut checksum, f.name.as_bytes());
            if let Some(surf) = result_surfaces.get(i).copied().flatten() {
                match surf {
                    FaceSurface::Plane { normal, point } => {
                        fnv_update(&mut checksum, b"P");
                        for v in normal.into_iter().chain(point) {
                            fnv_update_f64(&mut checksum, v);
                        }
                    }
                    FaceSurface::Cylinder { origin, axis, radius } => {
                        fnv_update(&mut checksum, b"C");
                        for v in origin.into_iter().chain(axis) {
                            fnv_update_f64(&mut checksum, v);
                        }
                        fnv_update_f64(&mut checksum, radius);
                    }
                    FaceSurface::Cone { apex, axis, half_angle } => {
                        fnv_update(&mut checksum, b"K");
                        for v in apex.into_iter().chain(axis) {
                            fnv_update_f64(&mut checksum, v);
                        }
                        fnv_update_f64(&mut checksum, half_angle);
                    }
                    FaceSurface::Sphere { center, radius } => {
                        fnv_update(&mut checksum, b"S");
                        for v in center {
                            fnv_update_f64(&mut checksum, v);
                        }
                        fnv_update_f64(&mut checksum, radius);
                    }
                    FaceSurface::Torus { center, axis, major, minor } => {
                        fnv_update(&mut checksum, b"T");
                        for v in center.into_iter().chain(axis) {
                            fnv_update_f64(&mut checksum, v);
                        }
                        fnv_update_f64(&mut checksum, major);
                        fnv_update_f64(&mut checksum, minor);
                    }
                }
            }
        }
    }

    let fingerprint = CavityFingerprint {
        volume_delta,
        cavity_face_count: cavity_faces.len(),
        wake_face_count: wake_faces.len(),
        surface_checksum: checksum,
    };

    let report = CavityCutReport {
        prefix: spec.prefix.clone(),
        host_body: body.name.clone(),
        volume_delta,
        cavity_faces,
        wake_faces,
        min_fillet_clearance,
        face_naming_diff: FaceNamingDiff { added, split: split_diff, preserved, missing },
        fingerprint,
    };

    Ok((result_shape, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fieldcraft_model::CrackCurveInput;

    #[test]
    fn prefix_boundary_matching_avoids_c1_c10_collision() {
        assert!(matches_cavity_face("crack_cavity:c1", "c1"));
        assert!(matches_cavity_face("crack_cavity:c1#0", "c1"));
        assert!(matches_cavity_face("crack_cavity:c1#12", "c1"));
        assert!(!matches_cavity_face("crack_cavity:c10", "c1"));
        assert!(!matches_cavity_face("crack_cavity:c10#0", "c1"));
        assert!(!matches_cavity_face("crack_cavity:c1_extra", "c1"));
        assert!(matches_wake_face("crack_wake_pos:c1", "c1"));
        assert!(matches_wake_face("crack_wake_neg:c1#0", "c1"));
        assert!(!matches_wake_face("crack_wake_pos:c10", "c1"));
    }

    #[test]
    fn negated_plane_normal_matching_accepts_opposite_and_rejects_same() {
        let cutter = Some(FaceSurface::Plane { normal: [0.0, 0.0, 1.0], point: [0.0, 0.0, 0.05] });
        let subtracted = Some(FaceSurface::Plane { normal: [0.0, 0.0, -1.0], point: [1.0, 2.0, 0.05] });
        let same_dir = Some(FaceSurface::Plane { normal: [0.0, 0.0, 1.0], point: [1.0, 2.0, 0.05] });
        assert!(same_surface_with_orientation(subtracted, cutter, 1e-4, true));
        assert!(!same_surface_with_orientation(same_dir, cutter, 1e-4, true));
        assert!(same_surface_with_orientation(same_dir, cutter, 1e-4, false));
    }

    #[test]
    fn straight_biarc_cavity_cuts_block_and_preserves_step_invariants() {
        // Host block: 0..60 x 0..40 x -20..20 mm.
        let mut host = crate::block([0.0, 0.0, -20.0], [60.0, 40.0, 20.0]).unwrap();
        host.faces = (0..host.body.face_count())
            .map(|i| Face { name: format!("host_f{i}"), exact: true, members: Vec::new(), kept_surface: None })
            .collect();

        // Straight crack front along x = 20..40 mm at y = 20 mm, z = 0 mm (stored in SI metres).
        let spec = CrackCavityRecord {
            prefix: "c1".into(),
            host_body: host.name.clone(),
            plane_origin: [0.0, 0.020, 0.0],
            plane_u: [1.0, 0.0, 0.0],
            plane_v: [0.0, 0.0, 1.0],
            plane_normal: [0.0, -1.0, 0.0],
            curve_input: CrackCurveInput::Points {
                points: vec![[0.020, 0.020, 0.0], [0.040, 0.020, 0.0]],
                start_tangent: None,
                end_tangent: None,
                closed: false,
                wake_polygon: None,
            },
            biarcs: vec![BiarcSeg2::Line { start: [0.020, 0.0], end: [0.040, 0.0], s0: 0.0, s1: 0.020 }],
            r_box: 0.002,
            eps_slit: 0.0001,
            delta_out: 0.001,
            d_buf: 0.0015,
            // Break out through the host's z = +20 mm face so the cut leaves a single shell.
            wake_polygon: vec![[0.020, 0.0], [0.040, 0.0], [0.040, 0.022], [0.020, 0.022]],
            wall_descriptors: Vec::new(),
            fingerprint: CavityFingerprint { volume_delta: 0.0, cavity_face_count: 0, wake_face_count: 0, surface_checksum: 0 },
        };

        let (cut, report) = apply_cavity_cuts(&host, &spec).unwrap();
        assert!(report.volume_delta > 0.0, "expected positive removed volume");
        assert!(!report.cavity_faces.is_empty(), "expected tagged cavity faces: {:?}", report);
        assert!(report.wake_faces.iter().any(|f| f.starts_with("crack_wake_pos:c1")), "wake faces: {:?}", report.wake_faces);
        assert!(report.wake_faces.iter().any(|f| f.starts_with("crack_wake_neg:c1")), "wake faces: {:?}", report.wake_faces);
        assert!(cut.cuts.is_empty());
        assert!(cut.face_map.is_empty());
        assert_eq!(cut.shells().unwrap(), 1);
        assert!(report.face_naming_diff.missing.is_empty(), "missing host faces: {:?}", report.face_naming_diff.missing);
    }

    #[test]
    fn infeasible_delta_out_is_rejected_without_panicking() {
        let mut host = crate::block([0.0, 0.0, -20.0], [60.0, 40.0, 20.0]).unwrap();
        host.faces = (0..host.body.face_count())
            .map(|i| Face { name: format!("host_f{i}"), exact: true, members: Vec::new(), kept_surface: None })
            .collect();
        let spec = CrackCavityRecord {
            prefix: "bad".into(),
            host_body: host.name.clone(),
            plane_origin: [0.0, 0.020, 0.0],
            plane_u: [1.0, 0.0, 0.0],
            plane_v: [0.0, 0.0, 1.0],
            plane_normal: [0.0, -1.0, 0.0],
            curve_input: CrackCurveInput::Points {
                points: vec![[0.020, 0.020, 0.0], [0.040, 0.020, 0.0]],
                start_tangent: None,
                end_tangent: None,
                closed: false,
                wake_polygon: None,
            },
            biarcs: vec![BiarcSeg2::Line { start: [0.020, 0.0], end: [0.040, 0.0], s0: 0.0, s1: 0.020 }],
            r_box: 0.002,
            eps_slit: 0.0001,
            // Smaller than 0.15 * r_box = 0.0003 m
            delta_out: 0.00001,
            d_buf: 0.0015,
            wake_polygon: Vec::new(),
            wall_descriptors: Vec::new(),
            fingerprint: CavityFingerprint { volume_delta: 0.0, cavity_face_count: 0, wake_face_count: 0, surface_checksum: 0 },
        };
        let err = apply_cavity_cuts(&host, &spec).unwrap_err();
        assert!(err.to_string().contains("cavity_cutter"), "got {err}");
    }

    #[test]
    fn curved_arc_corner_crack_cuts_block_with_single_shell_and_tags() {
        // Host block spanning [0..60] x [0..40] x [0..40] mm so x = 0 and z = 0 are corner faces.
        let mut host = crate::block([0.0, 0.0, 0.0], [60.0, 40.0, 40.0]).unwrap();
        host.faces = (0..host.body.face_count())
            .map(|i| Face { name: format!("host_f{i}"), exact: true, members: Vec::new(), kept_surface: None })
            .collect();

        // Quarter-circle corner crack front (radius 10 mm) in plane y = 20 mm with interior arc
        // samples on the wake polygon at u = 0.25, 0.5, 0.75.
        let r_m = 0.010_f64;
        let frac = |u: f64| {
            let a = u * std::f64::consts::FRAC_PI_2;
            [r_m * a.cos(), r_m * a.sin()]
        };
        let wake_polygon = vec![[-0.001, -0.001], [r_m, -0.001], [r_m, 0.0], frac(0.25), frac(0.5), frac(0.75), [0.0, r_m], [-0.001, r_m]];
        let spec = CrackCavityRecord {
            prefix: "c_arc".into(),
            host_body: host.name.clone(),
            plane_origin: [0.0, 0.020, 0.0],
            plane_u: [1.0, 0.0, 0.0],
            plane_v: [0.0, 0.0, 1.0],
            plane_normal: [0.0, -1.0, 0.0],
            curve_input: CrackCurveInput::Points {
                points: vec![[r_m, 0.020, 0.0], [r_m * std::f64::consts::FRAC_1_SQRT_2, 0.020, r_m * std::f64::consts::FRAC_1_SQRT_2], [0.0, 0.020, r_m]],
                start_tangent: None,
                end_tangent: None,
                closed: false,
                wake_polygon: Some(wake_polygon.clone()),
            },
            biarcs: vec![BiarcSeg2::Arc {
                start: [r_m, 0.0],
                end: [0.0, r_m],
                center: [0.0, 0.0],
                radius: r_m,
                sweep_rad: std::f64::consts::FRAC_PI_2,
                s0: 0.0,
                s1: r_m * std::f64::consts::FRAC_PI_2,
            }],
            r_box: 0.002,
            eps_slit: 0.0001,
            delta_out: 0.001,
            d_buf: 0.0015,
            wake_polygon,
            wall_descriptors: Vec::new(),
            fingerprint: CavityFingerprint { volume_delta: 0.0, cavity_face_count: 0, wake_face_count: 0, surface_checksum: 0 },
        };

        let (cut, report) = apply_cavity_cuts(&host, &spec).unwrap();
        assert!(report.volume_delta > 0.0, "expected positive volume_delta");
        assert_eq!(cut.shells().unwrap(), 1, "expected single shell for corner breakout crack");
        assert!(!report.cavity_faces.is_empty(), "expected crack_cavity:* faces");
        assert!(report.wake_faces.iter().any(|f| f.starts_with("crack_wake_pos:c_arc")), "wake faces: {:?}", report.wake_faces);
        assert!(report.wake_faces.iter().any(|f| f.starts_with("crack_wake_neg:c_arc")), "wake faces: {:?}", report.wake_faces);
        assert!(cut.cuts.is_empty());
        assert!(cut.face_map.is_empty());
    }
}
