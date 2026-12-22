//! B-Rep-free curve, spline, wake-closure, and `G1` biarc compiler for Stage B2b CAD cavities.
//!
//! Converts canonical SI [`CrackCurveInput`] records into bounded, planar `G1` [`BiarcSeg2`]
//! segments (`<= MAX_BIARC_SEGMENTS`), knot arc-length stations `{s_k}`, exact analytic
//! [`CavityWallDescriptor`] walls (`Plane` / `Cylinder` only), and a validated 2D wake polygon.
//!
//! All coordinates and lengths are in SI metres. Arithmetic uses `libm` for cross-platform
//! bit-for-bit determinism.

use std::f64::consts::PI;

use fieldcraft_model::{BiarcSeg2, CavityWallDescriptor, CavityWallGeometry, CrackCurveInput, MAX_BIARC_SEGMENTS, MAX_COORD, MAX_CRACK_CURVE_POINTS};

use super::curves::{add3, build_plane_basis, cross3, dot3, norm3, scale3, sub3, unit3};
use crate::{Error, Result};

/// Maximum permitted out-of-plane deviation relative to total curve length.
const PLANARITY_REL_TOL: f64 = 1e-4; // unit-factors: dimensionless ratio
/// Maximum permitted radial deviation of a compiled biarc segment relative to `r_box`.
const BIARC_DEV_REL_TOL: f64 = 1e-3; // unit-factors: dimensionless ratio
/// Maximum angular sweep of a single compiled biarc arc segment, in radians (`22.5°`).
const MAX_BIARC_SWEEP_RAD: f64 = PI / 8.0; // unit-factors: angle in radians
/// Collinearity threshold (`|sin theta|`) for detecting straight point chains.
const COLLINEAR_SIN_TOL: f64 = 1e-6; // unit-factors: dimensionless sine of angle
/// Default `r_box / min(a, t)` ratio for analytic constructor curves.
const CONSTRUCTOR_R_BOX_RATIO: f64 = 0.20; // unit-factors: dimensionless ratio
/// Default `r_box / total_arc_length` ratio for `Points` curves when `r_box_override` is `None`.
const POINTS_R_BOX_RATIO: f64 = 0.10; // unit-factors: dimensionless ratio
/// Default curvature cap `r_box <= 0.45 * R_min` for auto-sized cavity boxes.
const AUTO_R_BOX_CURV_CAP: f64 = 0.45; // unit-factors: dimensionless ratio
/// Hard curvature validity limit `r_box < 0.50 * R_min`.
const HARD_R_BOX_CURV_LIMIT: f64 = 0.50; // unit-factors: dimensionless ratio
/// Default wake slit half-thickness ratio `eps_slit / r_box`.
const DEFAULT_EPS_SLIT_RATIO: f64 = 0.025; // unit-factors: dimensionless ratio
/// Lower wake slit half-thickness bound ratio `min_slit >= 0.01 * r_box`.
const MIN_EPS_SLIT_RATIO: f64 = 0.01; // unit-factors: dimensionless ratio
/// Upper wake slit half-thickness bound ratio `max_slit <= 0.05 * r_box`.
const MAX_EPS_SLIT_RATIO: f64 = 0.05; // unit-factors: dimensionless ratio
/// Minimum weld-distance multiplier for `min_slit = max(10 * weld_distance, 0.01 * r_box)`.
const WELD_SLIT_FACTOR: f64 = 10.0; // unit-factors: dimensionless multiplier
/// Default outward tangent extension ratio `delta_out / r_box`.
const DEFAULT_DELTA_OUT_RATIO: f64 = 0.50; // unit-factors: dimensionless ratio
/// Conservative core-radius fraction (`r_core = 0.75 * r_box`) used to estimate default `d_buf`.
const DEFAULT_CORE_RATIO: f64 = 0.75; // unit-factors: dimensionless ratio
/// Default total core ring count matching [`super::block::CrackBlockParams::default`].
const DEFAULT_CORE_RINGS: usize = 6;
/// Default halo ring count matching [`super::block::CrackBlockParams::default`].
const DEFAULT_HALO_RINGS: usize = 2;
/// Default geometric radial ring grading ratio matching [`super::block::CrackBlockParams::default`].
const DEFAULT_RING_GRADING: f64 = 1.8; // unit-factors: dimensionless ratio
/// Maximum samples per curve span when checking planarity, curvature, and self-intersection.
const DENSE_SAMPLES_PER_SPAN: usize = 8;
/// Maximum adaptive bisection depth per polyline/curve span before failing `MAX_BIARC_SEGMENTS`.
const MAX_BIARC_BISECT_DEPTH: usize = 10;
/// Samples used for closed-curve and constructor arc-length integration.
const ARC_SAMPLES: usize = 256;
/// Tolerance for duplicate consecutive 2D points relative to curve length.
const DUP_POINT_REL_TOL: f64 = 1e-12; // unit-factors: dimensionless ratio

/// Compiled, validated planar crack-cavity curve ready for CAD cavity cutting and `Hex20`
/// transition-ring generation.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledCavityCurve {
    pub plane_origin: [f64; 3],
    pub plane_u: [f64; 3],
    pub plane_v: [f64; 3],
    pub plane_normal: [f64; 3],
    pub biarcs: Vec<BiarcSeg2>,
    /// Monotonically increasing biarc knot arc-lengths `{s_0, s_1, ..., s_M}`.
    pub knots: Vec<f64>,
    pub wall_descriptors: Vec<CavityWallDescriptor>,
    pub wake_polygon: Vec<[f64; 2]>,
    pub r_box: f64,
    pub eps_slit: f64,
    pub delta_out: f64,
    pub d_buf: f64,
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

fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn norm2(a: [f64; 2]) -> f64 {
    libm::hypot(a[0], a[1])
}

fn unit2(a: [f64; 2]) -> Option<[f64; 2]> {
    if !a[0].is_finite() || !a[1].is_finite() {
        return None;
    }
    let l = norm2(a);
    (l > 0.0 && l.is_finite()).then(|| [a[0] / l, a[1] / l])
}

fn perp_left(v: [f64; 2]) -> [f64; 2] {
    [-v[1], v[0]]
}

fn to_3d(origin: [f64; 3], u: [f64; 3], v: [f64; 3], p: [f64; 2]) -> [f64; 3] {
    add3(origin, add3(scale3(u, p[0]), scale3(v, p[1])))
}

fn dir_to_3d(u: [f64; 3], v: [f64; 3], d: [f64; 2]) -> [f64; 3] {
    add3(scale3(u, d[0]), scale3(v, d[1]))
}

fn project_to_2d(origin: [f64; 3], u: [f64; 3], v: [f64; 3], p: [f64; 3]) -> [f64; 2] {
    let d = sub3(p, origin);
    [dot3(d, u), dot3(d, v)]
}

fn check_override_r_box(r_box_override: Option<f64>) -> Result<Option<f64>> {
    if let Some(r) = r_box_override {
        if !r.is_finite() || r <= 0.0 || r > MAX_COORD {
            return Err(Error::Invalid(format!("curve_validation: r_box override must be finite, positive, and <= {MAX_COORD}, got {r}")));
        }
        return Ok(Some(r));
    }
    Ok(None)
}

/// Validates and computes `eps_slit` without `f64::clamp` (returns `Err` when `min_slit > max_slit`).
fn compute_eps_slit(r_box: f64, weld_distance: f64) -> Result<f64> {
    if !weld_distance.is_finite() || weld_distance < 0.0 {
        return Err(Error::Invalid(format!("cavity_cutter: weld_distance must be finite and >= 0, got {weld_distance}")));
    }
    let min_slit = (WELD_SLIT_FACTOR * weld_distance).max(MIN_EPS_SLIT_RATIO * r_box);
    let max_slit = MAX_EPS_SLIT_RATIO * r_box;
    if !min_slit.is_finite() || !max_slit.is_finite() || min_slit > max_slit {
        return Err(Error::Invalid(format!(
            "cavity_cutter: min_slit ({min_slit:.3e} m) exceeds max_slit ({max_slit:.3e} m) for r_box={r_box:.3e} m, weld_distance={weld_distance:.3e} m"
        )));
    }
    let target = DEFAULT_EPS_SLIT_RATIO * r_box;
    Ok(target.max(min_slit).min(max_slit))
}

/// Estimates default dual-buffer distance `d_buf = r_box - radii[DEFAULT_HALO_RINGS]` using the
/// default ring grading inside `r_core = 0.75 * r_box`.
fn default_d_buf(r_box: f64) -> f64 {
    let r_core = DEFAULT_CORE_RATIO * r_box;
    let radii = super::block::compute_ring_radii(0.0, r_core, DEFAULT_CORE_RINGS, DEFAULT_RING_GRADING);
    let r_halo = radii.get(DEFAULT_HALO_RINGS).copied().unwrap_or(0.0);
    (r_box - r_halo).max(0.0)
}

/// Checks whether two closed 2D line segments `(a, b)` and `(c, d)` properly intersect.
fn segments_intersect_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], tol: f64) -> bool {
    let ab = sub2(b, a);
    let cd = sub2(d, c);
    let denom = cross2(ab, cd);
    let scale = (norm2(ab) * norm2(cd)).max(1e-30);
    if denom.abs() <= 1e-12 * scale {
        // Collinear overlap check.
        let ac = sub2(c, a);
        let ab_len = norm2(ab);
        if ab_len <= tol {
            return false;
        }
        let dist = cross2(ac, ab).abs() / ab_len;
        if dist > tol {
            return false;
        }
        let t0 = dot2(sub2(c, a), ab) / (ab_len * ab_len);
        let t1 = dot2(sub2(d, a), ab) / (ab_len * ab_len);
        let lo = t0.min(t1);
        let hi = t0.max(t1);
        return hi > 1e-9 && lo < 1.0 - 1e-9;
    }
    let ac = sub2(c, a);
    let t = cross2(ac, cd) / denom;
    let u = cross2(ac, ab) / denom;
    (-1e-9..=1.0 + 1e-9).contains(&t) && (-1e-9..=1.0 + 1e-9).contains(&u)
}

/// Checks whether a 2D polyline has any non-adjacent self-intersection.
fn polyline_self_intersects(pts: &[[f64; 2]], closed: bool, tol: f64) -> bool {
    let n_segs = if closed { pts.len() } else { pts.len().saturating_sub(1) };
    if n_segs < 3 {
        return false;
    }
    for i in 0..n_segs {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        for j in (i + 2)..n_segs {
            if closed && i == 0 && j + 1 == n_segs {
                continue;
            }
            let c = pts[j];
            let d = pts[(j + 1) % pts.len()];
            if segments_intersect_2d(a, b, c, d, tol) {
                return true;
            }
        }
    }
    false
}

/// Computes the signed area of a closed 2D polygon.
fn signed_area_2d(poly: &[[f64; 2]]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += cross2(a, b);
    }
    0.5 * sum
}

/// Fits a deterministic right-handed orthonormal plane basis `(origin, u, v, normal)` to 3D
/// points and optional start/end tangents.
fn fit_plane_basis(
    points: &[[f64; 3]],
    start_tangent: Option<[f64; 3]>,
    end_tangent: Option<[f64; 3]>,
) -> Result<([f64; 3], [f64; 3], [f64; 3], [f64; 3])> {
    let first = *points.first().ok_or_else(|| Error::Invalid("curve_validation: empty point list".into()))?;
    let mut chord = [0.0; 3];
    for p in points.iter().skip(1) {
        let d = sub3(*p, first);
        if norm3(d) > norm3(chord) {
            chord = d;
        }
    }
    let ref_tangent = start_tangent
        .and_then(unit3)
        .or_else(|| end_tangent.and_then(unit3))
        .or_else(|| unit3(chord))
        .ok_or_else(|| Error::Invalid("curve_validation: degenerate crack-front points (all points coincide)".into()))?;

    // Accumulate Newell-like normal from triangle fans (deterministic, SVD-free).
    let mut normal_acc = [0.0; 3];
    for i in 1..points.len().saturating_sub(1) {
        let v1 = sub3(points[i], first);
        let v2 = sub3(points[i + 1], first);
        let c = cross3(v1, v2);
        if dot3(c, normal_acc) < 0.0 {
            normal_acc = sub3(normal_acc, c);
        } else {
            normal_acc = add3(normal_acc, c);
        }
    }

    let normal = if let Some(n) = unit3(normal_acc) {
        n
    } else {
        // Straight / collinear curve: pick a deterministic orthogonal plane normal.
        let axis = if ref_tangent[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let candidate = cross3(ref_tangent, axis);
        unit3(candidate).ok_or_else(|| Error::Invalid("curve_validation: failed to construct plane normal for straight curve".into()))?
    };

    let (u, v, n) = build_plane_basis(normal, ref_tangent)?;
    Ok((first, u, v, n))
}

/// Natural or clamped 2D cubic spline parameterized by cumulative chord length.
struct CubicSpline2 {
    params: Vec<f64>,
    pts: Vec<[f64; 2]>,
    d2: Vec<[f64; 2]>,
}

impl CubicSpline2 {
    fn fit(pts: Vec<[f64; 2]>, closed: bool, start_tan: Option<[f64; 2]>, end_tan: Option<[f64; 2]>) -> Result<Self> {
        let n = pts.len();
        if n < 2 {
            return Err(Error::Invalid("curve_validation: spline requires at least 2 points".into()));
        }
        let mut params = Vec::with_capacity(n + usize::from(closed));
        params.push(0.0);
        let mut acc = 0.0;
        for i in 1..n {
            acc += norm2(sub2(pts[i], pts[i - 1]));
            params.push(acc);
        }
        if closed {
            acc += norm2(sub2(pts[0], pts[n - 1]));
            params.push(acc);
        }
        if !acc.is_finite() || acc <= 0.0 {
            return Err(Error::Invalid("curve_validation: zero-length curve".into()));
        }
        if n == 2 && !closed {
            return Ok(Self { params, pts, d2: vec![[0.0, 0.0]; 2] });
        }

        // Solve tridiagonal system for second derivatives per coordinate using natural/clamped BCs
        // (for closed curves, duplicate wrap endpoint with chord-matched slope for smooth C1 closure).
        let work_pts = if closed {
            let mut v = pts.clone();
            v.push(pts[0]);
            v
        } else {
            pts.clone()
        };
        let m = work_pts.len();
        let mut d2 = vec![[0.0, 0.0]; m];

        for comp in 0..2 {
            let mut a = vec![0.0; m];
            let mut b = vec![0.0; m];
            let mut c = vec![0.0; m];
            let mut rhs = vec![0.0; m];

            if closed {
                let d_first = params[1] - params[0];
                let d_last = params[m - 1] - params[m - 2];
                let t_wrap = unit2(add2(sub2(work_pts[1], work_pts[0]), sub2(work_pts[m - 1], work_pts[m - 2])));
                let slope = t_wrap.map_or(0.0, |t| t[comp]);
                b[0] = d_first / 3.0;
                c[0] = d_first / 6.0;
                rhs[0] = (work_pts[1][comp] - work_pts[0][comp]) / d_first - slope;
                a[m - 1] = d_last / 6.0;
                b[m - 1] = d_last / 3.0;
                rhs[m - 1] = slope - (work_pts[m - 1][comp] - work_pts[m - 2][comp]) / d_last;
            } else {
                if let Some(t0) = start_tan {
                    let h0 = params[1] - params[0];
                    b[0] = h0 / 3.0;
                    c[0] = h0 / 6.0;
                    rhs[0] = (work_pts[1][comp] - work_pts[0][comp]) / h0 - t0[comp];
                } else {
                    b[0] = 1.0;
                }
                if let Some(t1) = end_tan {
                    let hm = params[m - 1] - params[m - 2];
                    a[m - 1] = hm / 6.0;
                    b[m - 1] = hm / 3.0;
                    rhs[m - 1] = t1[comp] - (work_pts[m - 1][comp] - work_pts[m - 2][comp]) / hm;
                } else {
                    b[m - 1] = 1.0;
                }
            }

            for i in 1..(m - 1) {
                let h0 = params[i] - params[i - 1];
                let h1 = params[i + 1] - params[i];
                a[i] = h0 / 6.0;
                b[i] = (h0 + h1) / 3.0;
                c[i] = h1 / 6.0;
                rhs[i] = (work_pts[i + 1][comp] - work_pts[i][comp]) / h1 - (work_pts[i][comp] - work_pts[i - 1][comp]) / h0;
            }

            // Thomas algorithm (diagonally dominant for natural/clamped cubic spline).
            for i in 1..m {
                if b[i - 1].abs() < 1e-30 {
                    return Err(Error::Invalid("curve_validation: singular spline tridiagonal system".into()));
                }
                let factor = a[i] / b[i - 1];
                b[i] -= factor * c[i - 1];
                rhs[i] -= factor * rhs[i - 1];
            }
            if b[m - 1].abs() < 1e-30 {
                return Err(Error::Invalid("curve_validation: singular spline tridiagonal system".into()));
            }
            d2[m - 1][comp] = rhs[m - 1] / b[m - 1];
            for i in (0..(m - 1)).rev() {
                d2[i][comp] = (rhs[i] - c[i] * d2[i + 1][comp]) / b[i];
            }
        }

        Ok(Self { params, pts: work_pts, d2 })
    }

    fn span_count(&self) -> usize {
        self.pts.len().saturating_sub(1)
    }

    fn eval(&self, t: f64) -> [f64; 2] {
        let m = self.pts.len();
        let i = self.params.partition_point(|&v| v < t).clamp(1, m - 1) - 1;
        let h = self.params[i + 1] - self.params[i];
        if h <= 0.0 {
            return self.pts[i];
        }
        let a = (self.params[i + 1] - t) / h;
        let b = (t - self.params[i]) / h;
        let h2_6 = h * h / 6.0;
        [
            a * self.pts[i][0] + b * self.pts[i + 1][0] + ((a * a * a - a) * self.d2[i][0] + (b * b * b - b) * self.d2[i + 1][0]) * h2_6,
            a * self.pts[i][1] + b * self.pts[i + 1][1] + ((a * a * a - a) * self.d2[i][1] + (b * b * b - b) * self.d2[i + 1][1]) * h2_6,
        ]
    }

    fn deriv1(&self, t: f64) -> [f64; 2] {
        let m = self.pts.len();
        let i = self.params.partition_point(|&v| v < t).clamp(1, m - 1) - 1;
        let h = self.params[i + 1] - self.params[i];
        if h <= 0.0 {
            return [1.0, 0.0];
        }
        let a = (self.params[i + 1] - t) / h;
        let b = (t - self.params[i]) / h;
        let h_6 = h / 6.0;
        [
            (self.pts[i + 1][0] - self.pts[i][0]) / h + (-(3.0 * a * a - 1.0) * self.d2[i][0] + (3.0 * b * b - 1.0) * self.d2[i + 1][0]) * h_6,
            (self.pts[i + 1][1] - self.pts[i][1]) / h + (-(3.0 * a * a - 1.0) * self.d2[i][1] + (3.0 * b * b - 1.0) * self.d2[i + 1][1]) * h_6,
        ]
    }

    fn deriv2(&self, t: f64) -> [f64; 2] {
        let m = self.pts.len();
        let i = self.params.partition_point(|&v| v < t).clamp(1, m - 1) - 1;
        let h = self.params[i + 1] - self.params[i];
        if h <= 0.0 {
            return [0.0, 0.0];
        }
        let a = (self.params[i + 1] - t) / h;
        let b = (t - self.params[i]) / h;
        [a * self.d2[i][0] + b * self.d2[i + 1][0], a * self.d2[i][1] + b * self.d2[i + 1][1]]
    }

    fn min_radius_of_curvature(&self) -> f64 {
        let n_spans = self.span_count();
        let mut r_min = f64::INFINITY;
        for i in 0..n_spans {
            let t0 = self.params[i];
            let t1 = self.params[i + 1];
            for k in 0..=DENSE_SAMPLES_PER_SPAN {
                let t = t0 + (t1 - t0) * (k as f64) / (DENSE_SAMPLES_PER_SPAN as f64);
                let d1 = self.deriv1(t);
                let d2 = self.deriv2(t);
                let speed = norm2(d1);
                let cross = cross2(d1, d2).abs();
                if cross > 1e-30 && speed > 0.0 {
                    let r = (speed * speed * speed) / cross;
                    if r.is_finite() {
                        r_min = r_min.min(r);
                    }
                }
            }
        }
        r_min
    }
}

/// Evaluates the exact 2D point and unit tangent at local parameter `u ∈ [0, 1]` on a `BiarcSeg2`.
pub(crate) fn eval_biarc_seg(seg: &BiarcSeg2, u: f64) -> ([f64; 2], [f64; 2]) {
    let t = u.clamp(0.0, 1.0);
    match *seg {
        BiarcSeg2::Line { start, end, .. } => {
            let d = sub2(end, start);
            let p = add2(start, scale2(d, t));
            let dir = unit2(d).unwrap_or([1.0, 0.0]);
            (p, dir)
        }
        BiarcSeg2::Arc { start, center, radius, sweep_rad, .. } => {
            let v0 = sub2(start, center);
            let ang0 = libm::atan2(v0[1], v0[0]);
            let ang = ang0 + t * sweep_rad;
            let (s, c) = (libm::sin(ang), libm::cos(ang));
            let p = [center[0] + radius * c, center[1] + radius * s];
            let sign = if sweep_rad >= 0.0 { 1.0 } else { -1.0 };
            let tan = [-sign * s, sign * c];
            (p, tan)
        }
    }
}

/// Distance from 2D point `p` to `BiarcSeg2` segment.
fn dist_point_to_biarc(seg: &BiarcSeg2, p: [f64; 2]) -> f64 {
    match *seg {
        BiarcSeg2::Line { start, end, .. } => {
            let ab = sub2(end, start);
            let len2 = dot2(ab, ab);
            if len2 <= 0.0 {
                return norm2(sub2(p, start));
            }
            let t = (dot2(sub2(p, start), ab) / len2).clamp(0.0, 1.0);
            norm2(sub2(p, add2(start, scale2(ab, t))))
        }
        BiarcSeg2::Arc { center, radius, .. } => (norm2(sub2(p, center)) - radius).abs(),
    }
}

/// Builds a single circular arc (or straight line) from `p0` to `p1` with exact starting unit
/// tangent `t0`. For an isosceles chord triangle (`|q - p0| == |p1 - q|`), the ending tangent is
/// automatically the reflection of `t0` across the chord `p1 - p0`.
fn arc_from_start_tangent(p0: [f64; 2], p1: [f64; 2], t0: [f64; 2], s0: f64) -> Option<BiarcSeg2> {
    let chord = sub2(p1, p0);
    let chord_len = norm2(chord);
    if chord_len <= 1e-14 {
        return None;
    }
    let n0 = perp_left(t0);
    let denom = 2.0 * dot2(chord, n0);
    if denom.abs() <= 1e-12 * chord_len {
        if dot2(chord, t0) <= 0.0 {
            return None;
        }
        return Some(BiarcSeg2::Line { start: p0, end: p1, s0, s1: s0 + chord_len });
    }
    let r_signed = (chord_len * chord_len) / denom;
    let radius = r_signed.abs();
    if !radius.is_finite() || radius <= 0.0 {
        return None;
    }
    if radius > 1e6 * chord_len {
        if dot2(chord, t0) <= 0.0 {
            return None;
        }
        return Some(BiarcSeg2::Line { start: p0, end: p1, s0, s1: s0 + chord_len });
    }
    let center = add2(p0, scale2(n0, r_signed));
    let v0 = sub2(p0, center);
    let v1 = sub2(p1, center);
    let a0 = libm::atan2(v0[1], v0[0]);
    let a1 = libm::atan2(v1[1], v1[0]);
    let mut sweep = a1 - a0;
    if r_signed > 0.0 {
        while sweep <= 0.0 {
            sweep += 2.0 * PI;
        }
    } else {
        while sweep >= 0.0 {
            sweep -= 2.0 * PI;
        }
    }
    if !sweep.is_finite() || sweep.abs() <= 0.0 || sweep.abs() > PI {
        return None;
    }
    let len = radius * sweep.abs();
    Some(BiarcSeg2::Arc { start: p0, end: p1, center, radius, sweep_rad: sweep, s0, s1: s0 + len })
}

/// Fitted G1 Hermite biarc (either one merged arc/line or two tangent-continuous arcs).
enum HermiteBiarc {
    One(BiarcSeg2),
    Two(BiarcSeg2, BiarcSeg2),
}

/// Computes an exact G1 2-arc Hermite biarc matching `(p0, t0)` and `(p1, t1)` using the
/// equal-chord-distance Meek–Walton / Bolton construction (`d1 = d2 = d`).
///
/// If both resulting arcs lie on the same circle (same center and radius within tight relative
/// tolerance and matching sweep direction), they are merged into a single `BiarcSeg2::Arc`.
fn fit_biarc_hermite(p0: [f64; 2], t0: [f64; 2], p1: [f64; 2], t1: [f64; 2], s0: f64) -> Option<HermiteBiarc> {
    let t0 = unit2(t0)?;
    let t1 = unit2(t1)?;
    let v = sub2(p1, p0);
    let chord_len = norm2(v);
    if chord_len <= 1e-14 {
        return None;
    }
    let v_hat = scale2(v, 1.0 / chord_len);

    // Exact straight-line case: both endpoint tangents align with the chord.
    if cross2(t0, v_hat).abs() <= 1e-10 && cross2(t1, v_hat).abs() <= 1e-10 && dot2(t0, v_hat) > 0.0 && dot2(t1, v_hat) > 0.0 {
        return Some(HermiteBiarc::One(BiarcSeg2::Line { start: p0, end: p1, s0, s1: s0 + chord_len }));
    }

    // Solve `a * d^2 + b * d + c = 0` from `|(p1 - d*t1) - (p0 + d*t0)| = 2*d`.
    let a = 2.0 * (1.0 - dot2(t0, t1));
    let b = 2.0 * dot2(v, add2(t0, t1));
    let c = -dot2(v, v);
    let d = if a.abs() <= 1e-12 {
        // Parallel tangents (`t0 ≈ t1`): linear inflection S-curve solution.
        if b <= 1e-12 * chord_len {
            return None;
        }
        -c / b
    } else {
        let disc = b * b - 4.0 * a * c;
        if !disc.is_finite() || disc < 0.0 {
            return None;
        }
        let sqrt_disc = libm::sqrt(disc);
        if b >= 0.0 { (-2.0 * c) / (b + sqrt_disc) } else { (-b + sqrt_disc) / (2.0 * a) }
    };
    if !d.is_finite() || d <= 0.0 || d > 1e3 * chord_len {
        return None;
    }

    let q = add2(p0, scale2(t0, d));
    let r = sub2(p1, scale2(t1, d));
    let pm = scale2(add2(q, r), 0.5);
    let tm = unit2(sub2(r, q))?;

    let seg1 = arc_from_start_tangent(p0, pm, t0, s0)?;
    let seg2 = arc_from_start_tangent(pm, p1, tm, seg1.s1())?;

    // Verify exact G1 tangent continuity at both the joint `pm` and endpoint `p1`.
    let (_, t1_end) = eval_biarc_seg(&seg1, 1.0);
    let (_, t2_start) = eval_biarc_seg(&seg2, 0.0);
    let (_, t2_end) = eval_biarc_seg(&seg2, 1.0);
    if dot2(t1_end, t2_start) < 1.0 - 1e-12 || dot2(t2_end, t1) < 1.0 - 1e-12 {
        return None;
    }

    // Merge into one arc when both halves lie on the same circle.
    if let (
        BiarcSeg2::Arc { start: st1, center: c1, radius: r1, sweep_rad: sw1, s0: sa, .. },
        BiarcSeg2::Arc { end: en2, center: c2, radius: r2, sweep_rad: sw2, s1: sb, .. },
    ) = (seg1, seg2)
        && sw1 * sw2 > 0.0
    {
        let r_ref = r1.max(r2);
        if (r1 - r2).abs() <= 1e-10 * r_ref && norm2(sub2(c1, c2)) <= 1e-10 * r_ref && (sw1 + sw2).abs() <= PI {
            let merged = BiarcSeg2::Arc { start: st1, end: en2, center: scale2(add2(c1, c2), 0.5), radius: 0.5 * (r1 + r2), sweep_rad: sw1 + sw2, s0: sa, s1: sb };
            return Some(HermiteBiarc::One(merged));
        }
    }

    Some(HermiteBiarc::Two(seg1, seg2))
}

/// Adaptively subdivides parametric curve `eval(t)` with exact tangent `eval_tan(t)` on
/// `[t0, t1]` into G1-continuous `BiarcSeg2` segments satisfying radial deviation `<= dev_tol`
/// and angular step `<= MAX_BIARC_SWEEP_RAD`.
#[allow(clippy::too_many_arguments)]
fn subdivide_to_biarcs<F: Fn(f64) -> [f64; 2], G: Fn(f64) -> [f64; 2]>(
    eval: &F,
    eval_tan: &G,
    t0: f64,
    t1: f64,
    dev_tol: f64,
    depth: usize,
    s_acc: &mut f64,
    out: &mut Vec<BiarcSeg2>,
) -> Result<()> {
    if out.len() >= MAX_BIARC_SEGMENTS {
        return Err(Error::Limit(format!("curve_validation: compiled biarc segment count exceeds MAX_BIARC_SEGMENTS ({MAX_BIARC_SEGMENTS})")));
    }
    let p0 = eval(t0);
    let tm = 0.5 * (t0 + t1);
    let p1 = eval(t1);
    let chord_len = norm2(sub2(p1, p0));
    if chord_len <= 1e-14 {
        return Ok(());
    }
    let t0_vec = unit2(eval_tan(t0)).ok_or_else(|| Error::Invalid("curve_validation: degenerate start tangent during biarc fitting".into()))?;
    let t1_vec = unit2(eval_tan(t1)).ok_or_else(|| Error::Invalid("curve_validation: degenerate end tangent during biarc fitting".into()))?;

    let sweep_ok = |seg: &BiarcSeg2| match *seg {
        BiarcSeg2::Line { .. } => true,
        BiarcSeg2::Arc { sweep_rad, .. } => sweep_rad.abs() <= MAX_BIARC_SWEEP_RAD + 1e-12,
    };

    if let Some(pair) = fit_biarc_hermite(p0, t0_vec, p1, t1_vec, *s_acc) {
        match pair {
            HermiteBiarc::One(seg) => {
                let dev =
                    [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875].iter().map(|&u| dist_point_to_biarc(&seg, eval(t0 + u * (t1 - t0)))).fold(0.0_f64, f64::max);
                if sweep_ok(&seg) && dev <= dev_tol {
                    *s_acc = seg.s1();
                    out.push(seg);
                    return Ok(());
                }
            }
            HermiteBiarc::Two(seg1, seg2) => {
                let dev = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
                    .iter()
                    .map(|&u| {
                        let p = eval(t0 + u * (t1 - t0));
                        dist_point_to_biarc(&seg1, p).min(dist_point_to_biarc(&seg2, p))
                    })
                    .fold(0.0_f64, f64::max);
                if sweep_ok(&seg1) && sweep_ok(&seg2) && dev <= dev_tol {
                    if out.len() + 2 > MAX_BIARC_SEGMENTS {
                        return Err(Error::Limit(format!(
                            "curve_validation: compiled biarc segment count exceeds MAX_BIARC_SEGMENTS ({MAX_BIARC_SEGMENTS})"
                        )));
                    }
                    *s_acc = seg2.s1();
                    out.push(seg1);
                    out.push(seg2);
                    return Ok(());
                }
            }
        }
    }

    if depth >= MAX_BIARC_BISECT_DEPTH {
        return Err(Error::Limit(format!(
            "curve_validation: biarc adaptive subdivision reached depth {MAX_BIARC_BISECT_DEPTH} without meeting tolerance {dev_tol:.3e}"
        )));
    }
    subdivide_to_biarcs(eval, eval_tan, t0, tm, dev_tol, depth + 1, s_acc, out)?;
    subdivide_to_biarcs(eval, eval_tan, tm, t1, dev_tol, depth + 1, s_acc, out)?;
    Ok(())
}

/// Checks whether offsetting `biarcs` by `±r_box` creates any self-intersection between
/// non-adjacent offset segments.
fn offset_biarcs_self_intersect(biarcs: &[BiarcSeg2], r_box: f64, closed: bool, tol: f64) -> bool {
    for sign in [-1.0_f64, 1.0_f64] {
        let mut pts = Vec::with_capacity(biarcs.len() * 2 + 1);
        for (idx, seg) in biarcs.iter().enumerate() {
            let n_sub = if matches!(seg, BiarcSeg2::Arc { .. }) { 4 } else { 1 };
            let start_k = if idx == 0 { 0 } else { 1 };
            for k in start_k..=n_sub {
                let u = (k as f64) / (n_sub as f64);
                let (p, t) = eval_biarc_seg(seg, u);
                let n = perp_left(t);
                pts.push(add2(p, scale2(n, sign * r_box)));
            }
        }
        if closed && pts.len() >= 2 {
            pts.pop();
        }
        if polyline_self_intersects(&pts, closed, tol) {
            return true;
        }
    }
    false
}

/// Builds exact analytic `CavityWallDescriptor` entries (`Plane`/`Cylinder` only) for each
/// compiled biarc segment's `+r_box` (`pos`) and `-r_box` (`neg`) offset walls.
fn build_wall_descriptors(
    prefix: &str,
    plane_origin: [f64; 3],
    plane_u: [f64; 3],
    plane_v: [f64; 3],
    plane_normal: [f64; 3],
    biarcs: &[BiarcSeg2],
    r_box: f64,
    eps_slit: f64,
) -> Vec<CavityWallDescriptor> {
    let mut walls = Vec::with_capacity(biarcs.len() * 2 + 4);
    for (idx, seg) in biarcs.iter().enumerate() {
        match *seg {
            BiarcSeg2::Line { start, end, s0, s1 } => {
                let dir = unit2(sub2(end, start)).unwrap_or([1.0, 0.0]);
                let n2 = perp_left(dir);
                let n3 = unit3(dir_to_3d(plane_u, plane_v, n2)).unwrap_or(plane_v);
                for (side, sgn) in [("pos", 1.0_f64), ("neg", -1.0_f64)] {
                    let p_off = add2(start, scale2(n2, sgn * r_box));
                    let o3 = to_3d(plane_origin, plane_u, plane_v, p_off);
                    let normal = scale3(n3, -sgn);
                    walls.push(CavityWallDescriptor {
                        face_label: format!("crack_cavity:{prefix}:{idx}:{side}"),
                        s0,
                        s1,
                        geometry: CavityWallGeometry::Plane { origin: o3, normal },
                    });
                }
            }
            BiarcSeg2::Arc { center, radius, sweep_rad, s0, s1, .. } => {
                let c3 = to_3d(plane_origin, plane_u, plane_v, center);
                // For a CCW arc (`sweep_rad > 0`), `perp_left(t)` points toward the center, so
                // offsetting by `+r_box * perp_left(t)` reduces the radius by `r_box`.
                let ccw_sign = if sweep_rad >= 0.0 { -1.0 } else { 1.0 };
                for (side, sgn) in [("pos", 1.0_f64), ("neg", -1.0_f64)] {
                    let r_wall = (radius + ccw_sign * sgn * r_box).max(1e-12);
                    walls.push(CavityWallDescriptor {
                        face_label: format!("crack_cavity:{prefix}:{idx}:{side}"),
                        s0,
                        s1,
                        geometry: CavityWallGeometry::Cylinder { axis_origin: c3, axis_dir: plane_normal, radius: r_wall },
                    });
                }
            }
        }
    }
    let s_end = biarcs.last().map_or(0.0, BiarcSeg2::s1);
    walls.push(CavityWallDescriptor {
        face_label: format!("crack_cavity:{prefix}:cap_pos"),
        s0: 0.0,
        s1: s_end,
        geometry: CavityWallGeometry::Plane { origin: add3(plane_origin, scale3(plane_normal, r_box)), normal: plane_normal },
    });
    walls.push(CavityWallDescriptor {
        face_label: format!("crack_cavity:{prefix}:cap_neg"),
        s0: 0.0,
        s1: s_end,
        geometry: CavityWallGeometry::Plane { origin: add3(plane_origin, scale3(plane_normal, -r_box)), normal: scale3(plane_normal, -1.0) },
    });
    walls.push(CavityWallDescriptor {
        face_label: format!("crack_wake_pos:{prefix}"),
        s0: 0.0,
        s1: s_end,
        geometry: CavityWallGeometry::Plane { origin: add3(plane_origin, scale3(plane_normal, eps_slit)), normal: plane_normal },
    });
    walls.push(CavityWallDescriptor {
        face_label: format!("crack_wake_neg:{prefix}"),
        s0: 0.0,
        s1: s_end,
        geometry: CavityWallGeometry::Plane { origin: add3(plane_origin, scale3(plane_normal, -eps_slit)), normal: scale3(plane_normal, -1.0) },
    });
    walls
}

/// Builds a validated 2D wake polygon for either a closed curve (interior loop), an open curve
/// (tangentially extended by `delta_out` on the `+b` side + mouth chord), or a user-supplied
/// override polygon.
fn build_wake_polygon(
    biarcs: &[BiarcSeg2],
    closed: bool,
    delta_out: f64,
    include_corner_origin: bool,
    wake_override: Option<&[[f64; 2]]>,
    tol: f64,
) -> Result<Vec<[f64; 2]>> {
    if let Some(poly) = wake_override {
        if poly.len() < 3 {
            return Err(Error::Invalid(format!("curve_validation: wake_polygon requires at least 3 vertices, got {}", poly.len())));
        }
        if poly.len() > MAX_CRACK_CURVE_POINTS {
            return Err(Error::Limit(format!(
                "curve_validation: wake_polygon exceeds MAX_CRACK_CURVE_POINTS ({MAX_CRACK_CURVE_POINTS}), got {}",
                poly.len()
            )));
        }
        for (i, p) in poly.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || p[0].abs() > MAX_COORD || p[1].abs() > MAX_COORD {
                return Err(Error::Invalid(format!("curve_validation: wake_polygon[{i}] has non-finite or out-of-range coordinate {p:?}")));
            }
        }
        if signed_area_2d(poly).abs() <= tol * tol {
            return Err(Error::Invalid("curve_validation: wake_polygon has zero area".into()));
        }
        if polyline_self_intersects(poly, true, tol) {
            return Err(Error::Invalid("curve_validation: wake_polygon self-intersects".into()));
        }
        return Ok(poly.to_vec());
    }

    let mut samples = Vec::with_capacity(biarcs.len() * 2 + 4);
    for (idx, seg) in biarcs.iter().enumerate() {
        let n_sub = if matches!(seg, BiarcSeg2::Arc { .. }) { 4 } else { 1 };
        let start_k = if idx == 0 { 0 } else { 1 };
        for k in start_k..=n_sub {
            let u = (k as f64) / (n_sub as f64);
            samples.push(eval_biarc_seg(seg, u).0);
        }
    }

    if closed {
        if samples.len() >= 2 {
            let first = samples[0];
            let last = samples[samples.len() - 1];
            if norm2(sub2(last, first)) <= tol {
                samples.pop();
            }
        }
        if samples.len() < 3 || signed_area_2d(&samples).abs() <= tol * tol {
            return Err(Error::Invalid("curve_validation: closed wake polygon is degenerate".into()));
        }
        if polyline_self_intersects(&samples, true, tol) {
            return Err(Error::Invalid("curve_validation: closed wake polygon self-intersects".into()));
        }
        return Ok(samples);
    }

    // Open curve: extend outward along the end tangents (`-t_start` at start, `+t_end` at end)
    // by `delta_out` and close with the mouth chord. When the front is straight (zero area under
    // pure tangent extension), offset along the canonical `+b` wake normal instead.
    let (Some(first_seg), Some(last_seg)) = (biarcs.first(), biarcs.last()) else {
        return Err(Error::Invalid("curve_validation: empty biarc list".into()));
    };
    let (p_start, t_start) = eval_biarc_seg(first_seg, 0.0);
    let (p_end, t_end) = eval_biarc_seg(last_seg, 1.0);

    let ext_start_tan = sub2(p_start, scale2(t_start, delta_out));
    let ext_end_tan = add2(p_end, scale2(t_end, delta_out));
    let mut tan_poly = Vec::with_capacity(samples.len() + if include_corner_origin { 3 } else { 2 });
    tan_poly.extend_from_slice(&samples);
    tan_poly.push(ext_end_tan);
    if include_corner_origin {
        tan_poly.push([-delta_out, -delta_out]);
    }
    tan_poly.push(ext_start_tan);

    if tan_poly.len() >= 3 && signed_area_2d(&tan_poly).abs() > tol * tol && !polyline_self_intersects(&tan_poly, true, tol) {
        return Ok(tan_poly);
    }

    let chord = sub2(p_end, p_start);
    let n_start = perp_left(t_start);
    let n_end = perp_left(t_end);
    let wake_sign = if samples.len() >= 3 {
        let mid = samples[samples.len() / 2];
        let side = cross2(chord, sub2(mid, p_start));
        if side >= 0.0 { 1.0 } else { -1.0 }
    } else {
        1.0
    };
    let ext_start = add2(p_start, scale2(n_start, wake_sign * delta_out));
    let ext_end = add2(p_end, scale2(n_end, wake_sign * delta_out));

    let mut poly = Vec::with_capacity(samples.len() + 2);
    poly.extend_from_slice(&samples);
    poly.push(ext_end);
    poly.push(ext_start);

    if poly.len() < 3 || signed_area_2d(&poly).abs() <= tol * tol {
        return Err(Error::Invalid("curve_validation: open-curve wake polygon is degenerate".into()));
    }
    if polyline_self_intersects(&poly, true, tol) {
        return Err(Error::Invalid("curve_validation: open-curve wake polygon self-intersects".into()));
    }
    Ok(poly)
}

/// Collects monotonically increasing knot arc-lengths `{s_0, ..., s_M}` from `biarcs`.
fn collect_knots(biarcs: &[BiarcSeg2]) -> Vec<f64> {
    let mut knots = Vec::with_capacity(biarcs.len() + 1);
    if let Some(first) = biarcs.first() {
        knots.push(first.s0());
    }
    for seg in biarcs {
        knots.push(seg.s1());
    }
    knots
}

fn compile_constructor(
    prefix: &str,
    curve_kind: &str,
    a: f64,
    c: f64,
    t: f64,
    point: [f64; 3],
    tangent: [f64; 3],
    crack_normal: [f64; 3],
    r_box_override: Option<f64>,
    weld_distance: f64,
) -> Result<CompiledCavityCurve> {
    let (u, v, n) = build_plane_basis(crack_normal, tangent)?;
    let (closed, include_corner_origin, wake_ext_extra, eval_fn, eval_tan_fn, total_len, r_min): (
        bool,
        bool,
        f64,
        Box<dyn Fn(f64) -> [f64; 2]>,
        Box<dyn Fn(f64) -> [f64; 2]>,
        f64,
        f64,
    ) = match curve_kind {
        "quarter_elliptical_corner" => {
            let r_min = (a * a / c).min(c * c / a);
            let phi_end = 0.5 * PI;
            let len = integrate_ellipse_len(a, c, 0.0, phi_end);
            (
                false,
                true,
                0.0,
                Box::new(move |u_par: f64| [c * libm::cos(u_par * phi_end), a * libm::sin(u_par * phi_end)]),
                Box::new(move |u_par: f64| [-c * phi_end * libm::sin(u_par * phi_end), a * phi_end * libm::cos(u_par * phi_end)]),
                len,
                r_min,
            )
        }
        "semi_elliptical_surface" => {
            let r_min = (a * a / c).min(c * c / a);
            let phi_end = PI;
            let len = integrate_ellipse_len(a, c, 0.0, phi_end);
            (
                false,
                false,
                0.0,
                Box::new(move |u_par: f64| [c * libm::cos(u_par * phi_end), a * libm::sin(u_par * phi_end)]),
                Box::new(move |u_par: f64| [-c * phi_end * libm::sin(u_par * phi_end), a * phi_end * libm::cos(u_par * phi_end)]),
                len,
                r_min,
            )
        }
        "embedded_elliptical" | "embedded_ellipse" => {
            let r_min = (a * a / c).min(c * c / a);
            let phi_end = 2.0 * PI;
            let len = integrate_ellipse_len(a, c, 0.0, phi_end);
            (
                true,
                false,
                0.0,
                Box::new(move |u_par: f64| [c * libm::cos(u_par * phi_end), a * libm::sin(u_par * phi_end)]),
                Box::new(move |u_par: f64| [-c * phi_end * libm::sin(u_par * phi_end), a * phi_end * libm::cos(u_par * phi_end)]),
                len,
                r_min,
            )
        }
        "straight_through" | "through_wall" => {
            (false, false, a, Box::new(move |u_par: f64| [u_par * t, 0.0]), Box::new(move |_u_par: f64| [t, 0.0]), t, f64::INFINITY)
        }
        other => {
            return Err(Error::Invalid(format!("curve_validation: unsupported constructor curve_kind `{other}`")));
        }
    };

    let auto_r_box = (CONSTRUCTOR_R_BOX_RATIO * a.min(t)).min(AUTO_R_BOX_CURV_CAP * r_min);
    let r_box = r_box_override.unwrap_or(auto_r_box);
    if r_min.is_finite() && r_box >= HARD_R_BOX_CURV_LIMIT * r_min {
        return Err(Error::Invalid(format!(
            "curve_validation: r_box ({r_box:.3e} m) must be < 0.5 * R_min ({:.3e} m)",
            HARD_R_BOX_CURV_LIMIT * r_min
        )));
    }
    let eps_slit = compute_eps_slit(r_box, weld_distance)?;
    let delta_out = DEFAULT_DELTA_OUT_RATIO * r_box;
    let d_buf = default_d_buf(r_box);

    let dev_tol = BIARC_DEV_REL_TOL * r_box;
    let mut s_acc = 0.0;
    let mut biarcs = Vec::new();
    let n_init = if closed {
        8
    } else if curve_kind == "straight_through" || curve_kind == "through_wall" {
        1
    } else {
        4
    };
    for i in 0..n_init {
        let t0 = (i as f64) / (n_init as f64);
        let t1 = ((i + 1) as f64) / (n_init as f64);
        subdivide_to_biarcs(&|x| eval_fn(x), &|x| eval_tan_fn(x), t0, t1, dev_tol, 0, &mut s_acc, &mut biarcs)?;
    }
    if biarcs.is_empty() {
        return Err(Error::Invalid("curve_validation: constructor produced zero biarc segments".into()));
    }

    let dup_tol = (DUP_POINT_REL_TOL * total_len).max(1e-15);
    if offset_biarcs_self_intersect(&biarcs, r_box, closed, dup_tol) {
        return Err(Error::Invalid("curve_validation: offset biarc contour self-intersects at ±r_box".into()));
    }

    let knots = collect_knots(&biarcs);
    let wall_descriptors = build_wall_descriptors(prefix, point, u, v, n, &biarcs, r_box, eps_slit);
    let wake_polygon = build_wake_polygon(&biarcs, closed, wake_ext_extra + delta_out, include_corner_origin, None, dup_tol)?;

    Ok(CompiledCavityCurve {
        plane_origin: point,
        plane_u: u,
        plane_v: v,
        plane_normal: n,
        biarcs,
        knots,
        wall_descriptors,
        wake_polygon,
        r_box,
        eps_slit,
        delta_out,
        d_buf,
    })
}

fn integrate_ellipse_len(a: f64, c: f64, phi_start: f64, phi_end: f64) -> f64 {
    let dphi = (phi_end - phi_start) / (ARC_SAMPLES as f64);
    let speed = |phi: f64| libm::hypot(-c * libm::sin(phi), a * libm::cos(phi));
    let mut acc = 0.0;
    for i in 0..ARC_SAMPLES {
        let p0 = phi_start + (i as f64) * dphi;
        let pm = p0 + 0.5 * dphi;
        let p1 = p0 + dphi;
        acc += (dphi / 6.0) * (speed(p0) + 4.0 * speed(pm) + speed(p1));
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn compile_points(
    prefix: &str,
    points: &[[f64; 3]],
    start_tangent: Option<[f64; 3]>,
    end_tangent: Option<[f64; 3]>,
    closed: bool,
    wake_override: Option<&[[f64; 2]]>,
    r_box_override: Option<f64>,
    weld_distance: f64,
) -> Result<CompiledCavityCurve> {
    let min_pts = if closed { 3 } else { 2 };
    if points.len() < min_pts {
        return Err(Error::Invalid(format!("curve_validation: points curve requires at least {min_pts} points, got {}", points.len())));
    }
    if points.len() > MAX_CRACK_CURVE_POINTS {
        return Err(Error::Limit(format!(
            "curve_validation: points curve exceeds MAX_CRACK_CURVE_POINTS ({MAX_CRACK_CURVE_POINTS}), got {}",
            points.len()
        )));
    }

    let (origin, u, v, n) = fit_plane_basis(points, start_tangent, end_tangent)?;

    // Compute approximate total length and check planarity against `1e-4 * total_length`.
    let mut total_len = 0.0;
    for i in 1..points.len() {
        total_len += norm3(sub3(points[i], points[i - 1]));
    }
    if closed {
        total_len += norm3(sub3(points[0], points[points.len() - 1]));
    }
    if !total_len.is_finite() || total_len <= 0.0 {
        return Err(Error::Invalid("curve_validation: points curve has zero or non-finite total length".into()));
    }
    let plane_tol = PLANARITY_REL_TOL * total_len;
    for (i, p) in points.iter().enumerate() {
        let dev = dot3(sub3(*p, origin), n).abs();
        if dev > plane_tol {
            return Err(Error::Invalid(format!("curve_validation: point[{i}] deviates from crack plane by {dev:.3e} m (limit {plane_tol:.3e} m)")));
        }
    }

    let dup_tol = (DUP_POINT_REL_TOL * total_len).max(1e-15);
    let mut pts2: Vec<[f64; 2]> = Vec::with_capacity(points.len());
    for p in points {
        let q = project_to_2d(origin, u, v, *p);
        if pts2.last().is_none_or(|prev| norm2(sub2(q, *prev)) > dup_tol) {
            pts2.push(q);
        }
    }
    if closed && pts2.len() >= 2 && norm2(sub2(pts2[pts2.len() - 1], pts2[0])) <= dup_tol {
        pts2.pop();
    }
    if pts2.len() < min_pts {
        return Err(Error::Invalid("curve_validation: too few distinct points after deduplication".into()));
    }

    // Pre-fit polyline self-intersection check.
    if polyline_self_intersects(&pts2, closed, dup_tol) {
        return Err(Error::Invalid("curve_validation: input crack-front polyline self-intersects".into()));
    }

    let t0_2d = start_tangent.and_then(|t| unit2([dot3(t, u), dot3(t, v)]));
    let t1_2d = end_tangent.and_then(|t| unit2([dot3(t, u), dot3(t, v)]));

    // Detect straight / collinear point chains.
    let chord_dir = unit2(sub2(pts2[pts2.len() - 1], pts2[0])).unwrap_or([1.0, 0.0]);
    let is_straight = !closed
        && (pts2.len() == 2 || pts2.iter().all(|p| cross2(sub2(*p, pts2[0]), chord_dir).abs() <= COLLINEAR_SIN_TOL * total_len))
        && t0_2d.is_none_or(|t| cross2(t, chord_dir).abs() <= COLLINEAR_SIN_TOL)
        && t1_2d.is_none_or(|t| cross2(t, chord_dir).abs() <= COLLINEAR_SIN_TOL);

    if is_straight {
        let p_start = pts2[0];
        let p_end = pts2[pts2.len() - 1];
        let seg_len = norm2(sub2(p_end, p_start));
        let auto_r_box = POINTS_R_BOX_RATIO * seg_len;
        let r_box = r_box_override.unwrap_or(auto_r_box);
        let eps_slit = compute_eps_slit(r_box, weld_distance)?;
        let delta_out = DEFAULT_DELTA_OUT_RATIO * r_box;
        let d_buf = default_d_buf(r_box);
        let biarcs = vec![BiarcSeg2::Line { start: p_start, end: p_end, s0: 0.0, s1: seg_len }];
        let knots = collect_knots(&biarcs);
        let wall_descriptors = build_wall_descriptors(prefix, origin, u, v, n, &biarcs, r_box, eps_slit);
        let wake_polygon = build_wake_polygon(&biarcs, false, delta_out, false, wake_override, dup_tol)?;
        return Ok(CompiledCavityCurve {
            plane_origin: origin,
            plane_u: u,
            plane_v: v,
            plane_normal: n,
            biarcs,
            knots,
            wall_descriptors,
            wake_polygon,
            r_box,
            eps_slit,
            delta_out,
            d_buf,
        });
    }

    let spline = CubicSpline2::fit(pts2, closed, t0_2d, t1_2d)?;
    let r_min = spline.min_radius_of_curvature();
    let auto_r_box = (POINTS_R_BOX_RATIO * total_len).min(AUTO_R_BOX_CURV_CAP * r_min);
    let r_box = r_box_override.unwrap_or(auto_r_box);
    if r_min.is_finite() && r_box >= HARD_R_BOX_CURV_LIMIT * r_min {
        return Err(Error::Invalid(format!(
            "curve_validation: r_box ({r_box:.3e} m) must be < 0.5 * R_min ({:.3e} m)",
            HARD_R_BOX_CURV_LIMIT * r_min
        )));
    }
    let eps_slit = compute_eps_slit(r_box, weld_distance)?;
    let delta_out = DEFAULT_DELTA_OUT_RATIO * r_box;
    let d_buf = default_d_buf(r_box);

    let dev_tol = BIARC_DEV_REL_TOL * r_box;
    let mut s_acc = 0.0;
    let mut biarcs = Vec::new();
    let eval = |t: f64| spline.eval(t);
    let eval_tan = |t: f64| spline.deriv1(t);
    for i in 0..spline.span_count() {
        subdivide_to_biarcs(&eval, &eval_tan, spline.params[i], spline.params[i + 1], dev_tol, 0, &mut s_acc, &mut biarcs)?;
    }
    if biarcs.is_empty() {
        return Err(Error::Invalid("curve_validation: spline produced zero biarc segments".into()));
    }

    if offset_biarcs_self_intersect(&biarcs, r_box, closed, dup_tol) {
        return Err(Error::Invalid("curve_validation: offset biarc contour self-intersects at ±r_box".into()));
    }

    let knots = collect_knots(&biarcs);
    let wall_descriptors = build_wall_descriptors(prefix, origin, u, v, n, &biarcs, r_box, eps_slit);
    let wake_polygon = build_wake_polygon(&biarcs, closed, delta_out, false, wake_override, dup_tol)?;

    Ok(CompiledCavityCurve {
        plane_origin: origin,
        plane_u: u,
        plane_v: v,
        plane_normal: n,
        biarcs,
        knots,
        wall_descriptors,
        wake_polygon,
        r_box,
        eps_slit,
        delta_out,
        d_buf,
    })
}

/// Compiles a canonical SI [`CrackCurveInput`] into a validated `G1` biarc representation using
/// `"cavity"` as the temporary wall label prefix.
pub fn compile_crack_cavity_curve(input: &CrackCurveInput, r_box_override: Option<f64>, weld_distance: f64) -> Result<CompiledCavityCurve> {
    compile_crack_cavity_curve_with_prefix("cavity", input, r_box_override, weld_distance)
}

/// Compiles a canonical SI [`CrackCurveInput`] into a validated `G1` biarc representation with
/// wall descriptors labeled for `prefix`.
pub fn compile_crack_cavity_curve_with_prefix(
    prefix: &str,
    input: &CrackCurveInput,
    r_box_override: Option<f64>,
    weld_distance: f64,
) -> Result<CompiledCavityCurve> {
    input.validate().map_err(|e| Error::Invalid(format!("curve_validation: {e}")))?;
    let r_box_override = check_override_r_box(r_box_override)?;
    match input {
        CrackCurveInput::Constructor { curve_kind, a, c, t, point, tangent, crack_normal } => {
            compile_constructor(prefix, curve_kind, *a, *c, *t, *point, *tangent, *crack_normal, r_box_override, weld_distance)
        }
        CrackCurveInput::Points { points, start_tangent, end_tangent, closed, wake_polygon } => {
            compile_points(prefix, points, *start_tangent, *end_tangent, *closed, wake_polygon.as_deref(), r_box_override, weld_distance)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_slit_exceeds_max_slit_returns_err_without_panic() {
        let input = CrackCurveInput::Constructor {
            curve_kind: "quarter_elliptical_corner".into(),
            a: 0.01,
            c: 0.02,
            t: 0.025,
            point: [0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            crack_normal: [0.0, -1.0, 0.0],
        };
        // With r_box = 0.002 m, max_slit = 1e-4 m. weld_distance = 2e-5 m gives min_slit = 2e-4 m > max_slit.
        let err = compile_crack_cavity_curve(&input, None, 2e-5).unwrap_err();
        assert!(err.to_string().contains("cavity_cutter"), "unexpected error: {err}");
        assert!(err.to_string().contains("min_slit"), "unexpected error: {err}");
    }

    #[test]
    fn constructor_ex9_11_auto_sizes_r_box_and_eps_slit() {
        let input = CrackCurveInput::Constructor {
            curve_kind: "quarter_elliptical_corner".into(),
            a: 0.01,
            c: 0.02,
            t: 0.025,
            point: [0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            crack_normal: [0.0, -1.0, 0.0],
        };
        let compiled = compile_crack_cavity_curve(&input, None, 1e-6).unwrap();
        assert!((compiled.r_box - 0.002).abs() < 1e-12);
        assert!((compiled.eps_slit - 5e-5).abs() < 1e-12);
        assert!(compiled.d_buf > 1.5e-3, "expected d_buf > 1.5e-3 on Ex 9.11, got {}", compiled.d_buf);
        assert!(!compiled.biarcs.is_empty());
        assert!(compiled.biarcs.len() <= MAX_BIARC_SEGMENTS);
        assert_eq!(compiled.knots.len(), compiled.biarcs.len() + 1);
        assert_eq!(compiled.wall_descriptors.len(), compiled.biarcs.len() * 2 + 4);
        assert!(compiled.wake_polygon.len() >= 3);
    }

    fn point_strictly_inside_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
        let mut inside = false;
        let n = poly.len();
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            let ab = sub2(b, a);
            let ab_len = norm2(ab);
            if ab_len > 0.0 {
                let t = (dot2(sub2(p, a), ab) / (ab_len * ab_len)).clamp(0.0, 1.0);
                let dist = norm2(sub2(p, add2(a, scale2(ab, t))));
                if dist <= 1e-12 {
                    return false;
                }
            }
            let intersects = (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if intersects {
                inside = !inside;
            }
        }
        inside
    }

    #[test]
    fn biarc_knots_are_g1_continuous() {
        let cases = [
            (
                "quarter_elliptical_corner",
                false,
                CrackCurveInput::Constructor {
                    curve_kind: "quarter_elliptical_corner".into(),
                    a: 0.01,
                    c: 0.02,
                    t: 0.025,
                    point: [0.0, 0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0],
                    crack_normal: [0.0, -1.0, 0.0],
                },
            ),
            (
                "semi_elliptical_surface",
                false,
                CrackCurveInput::Constructor {
                    curve_kind: "semi_elliptical_surface".into(),
                    a: 0.01,
                    c: 0.025,
                    t: 0.025,
                    point: [0.0, 0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0],
                    crack_normal: [0.0, -1.0, 0.0],
                },
            ),
            (
                "embedded_elliptical",
                true,
                CrackCurveInput::Constructor {
                    curve_kind: "embedded_elliptical".into(),
                    a: 0.01,
                    c: 0.02,
                    t: 0.025,
                    point: [0.0, 0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0],
                    crack_normal: [0.0, -1.0, 0.0],
                },
            ),
        ];

        for (label, closed, input) in cases {
            let compiled = compile_crack_cavity_curve(&input, None, 1e-6).unwrap();
            let m = compiled.biarcs.len();
            assert!(m >= 2, "{label}: expected multiple biarc segments");
            for i in 0..(m - 1) {
                let (pe, te) = eval_biarc_seg(&compiled.biarcs[i], 1.0);
                let (ps, ts) = eval_biarc_seg(&compiled.biarcs[i + 1], 0.0);
                assert!(norm2(sub2(pe, ps)) < 1e-12, "{label} knot {i}: C0 gap {}", norm2(sub2(pe, ps)));
                let d = dot2(te, ts);
                assert!(d >= 1.0 - 1e-12, "{label} knot {i}: expected dot(t_end, t_start) >= 1 - 1e-12, got {d}");
            }
            if closed {
                let (_, te) = eval_biarc_seg(&compiled.biarcs[m - 1], 1.0);
                let (_, ts) = eval_biarc_seg(&compiled.biarcs[0], 0.0);
                let d = dot2(te, ts);
                assert!(d >= 1.0 - 1e-12, "{label} closing knot: expected dot >= 1 - 1e-12, got {d}");
            }
        }
    }

    #[test]
    fn wake_polygon_encloses_origin_strictly() {
        let quarter = CrackCurveInput::Constructor {
            curve_kind: "quarter_elliptical_corner".into(),
            a: 0.01,
            c: 0.02,
            t: 0.025,
            point: [0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            crack_normal: [0.0, -1.0, 0.0],
        };
        let cq = compile_crack_cavity_curve(&quarter, None, 1e-6).unwrap();
        assert!(point_strictly_inside_polygon([0.0, 0.0], &cq.wake_polygon), "quarter_elliptical_corner wake must enclose (0, 0) strictly");

        let semi = CrackCurveInput::Constructor {
            curve_kind: "semi_elliptical_surface".into(),
            a: 0.01,
            c: 0.025,
            t: 0.025,
            point: [0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            crack_normal: [0.0, -1.0, 0.0],
        };
        let cs = compile_crack_cavity_curve(&semi, None, 1e-6).unwrap();
        assert!(point_strictly_inside_polygon([0.0, 0.0], &cs.wake_polygon), "semi_elliptical_surface wake must enclose (0, 0) strictly");

        let through = CrackCurveInput::Constructor {
            curve_kind: "straight_through".into(),
            a: 0.01,
            c: 0.01,
            t: 0.025,
            point: [0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            crack_normal: [0.0, -1.0, 0.0],
        };
        let ct = compile_crack_cavity_curve(&through, None, 1e-6).unwrap();
        let max_y = ct.wake_polygon.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        assert!((max_y - (0.01 + ct.delta_out)).abs() < 1e-12, "expected straight_through wake depth a+delta_out={}, got {max_y}", 0.01 + ct.delta_out);
    }

    #[test]
    fn points_straight_two_and_collinear_compile_to_single_line() {
        let two = CrackCurveInput::Points {
            points: vec![[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]],
            start_tangent: None,
            end_tangent: None,
            closed: false,
            wake_polygon: None,
        };
        let c = compile_crack_cavity_curve(&two, None, 1e-6).unwrap();
        assert_eq!(c.biarcs.len(), 1);
        assert!(matches!(c.biarcs[0], BiarcSeg2::Line { .. }));
        assert!((c.r_box - 0.005).abs() < 1e-12);

        let collinear = CrackCurveInput::Points {
            points: vec![[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.05, 0.0, 0.0]],
            start_tangent: None,
            end_tangent: None,
            closed: false,
            wake_polygon: None,
        };
        let c2 = compile_crack_cavity_curve(&collinear, None, 1e-6).unwrap();
        assert_eq!(c2.biarcs.len(), 1);
        assert!(matches!(c2.biarcs[0], BiarcSeg2::Line { .. }));
    }

    #[test]
    fn points_open_curved_and_closed_curves_compile_with_wake() {
        // Open quarter-circle arc points.
        let pts: Vec<[f64; 3]> = (0..=8)
            .map(|i| {
                let th = 0.5 * PI * (i as f64) / 8.0;
                [0.02 * libm::cos(th), 0.02 * libm::sin(th), 0.0]
            })
            .collect();
        let open = CrackCurveInput::Points { points: pts, start_tangent: None, end_tangent: None, closed: false, wake_polygon: None };
        let c = compile_crack_cavity_curve(&open, None, 1e-6).unwrap();
        assert!(c.biarcs.len() >= 2 && c.biarcs.len() <= MAX_BIARC_SEGMENTS);
        assert!(c.wake_polygon.len() >= 5);
        assert!(signed_area_2d(&c.wake_polygon).abs() > 0.0);

        // Closed circle points.
        let ring: Vec<[f64; 3]> = (0..12)
            .map(|i| {
                let th = 2.0 * PI * (i as f64) / 12.0;
                [0.03 * libm::cos(th), 0.03 * libm::sin(th), 0.0]
            })
            .collect();
        let closed = CrackCurveInput::Points { points: ring, start_tangent: None, end_tangent: None, closed: true, wake_polygon: None };
        let c_closed = compile_crack_cavity_curve(&closed, None, 1e-6).unwrap();
        assert!(c_closed.biarcs.len() >= 4 && c_closed.biarcs.len() <= MAX_BIARC_SEGMENTS);
        assert!(signed_area_2d(&c_closed.wake_polygon).abs() > 0.0);
    }

    #[test]
    fn points_wake_polygon_override_validated() {
        let valid = CrackCurveInput::Points {
            points: vec![[0.0, 0.0, 0.0], [0.04, 0.0, 0.0]],
            start_tangent: None,
            end_tangent: None,
            closed: false,
            wake_polygon: Some(vec![[0.0, 0.0], [0.04, 0.0], [0.04, 0.01], [0.0, 0.01]]),
        };
        let c = compile_crack_cavity_curve(&valid, None, 1e-6).unwrap();
        assert_eq!(c.wake_polygon.len(), 4);

        // Bowtie self-intersecting wake polygon rejected.
        let bowtie = CrackCurveInput::Points {
            points: vec![[0.0, 0.0, 0.0], [0.04, 0.0, 0.0]],
            start_tangent: None,
            end_tangent: None,
            closed: false,
            wake_polygon: Some(vec![[0.0, 0.0], [0.04, 0.01], [0.04, 0.0], [0.0, 0.01]]),
        };
        assert!(compile_crack_cavity_curve(&bowtie, None, 1e-6).is_err());
    }

    #[test]
    fn rejects_non_planar_and_excessive_curvature_and_self_intersection() {
        let non_planar = CrackCurveInput::Points {
            points: vec![[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.04, 0.02, 0.0], [0.06, 0.01, 0.01]],
            start_tangent: None,
            end_tangent: None,
            closed: false,
            wake_polygon: None,
        };
        assert!(compile_crack_cavity_curve(&non_planar, None, 1e-6).is_err());

        let bowtie = CrackCurveInput::Points {
            points: vec![[0.0, 0.0, 0.0], [0.02, 0.02, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0]],
            start_tangent: None,
            end_tangent: None,
            closed: false,
            wake_polygon: None,
        };
        assert!(compile_crack_cavity_curve(&bowtie, None, 1e-6).is_err());

        // r_box >= 0.5 * R_min rejected.
        let tight = CrackCurveInput::Constructor {
            curve_kind: "quarter_elliptical_corner".into(),
            a: 0.01,
            c: 0.02,
            t: 0.025,
            point: [0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            crack_normal: [0.0, -1.0, 0.0],
        };
        // R_min = a^2 / c = 0.005 m, hard limit = 0.0025 m.
        assert!(compile_crack_cavity_curve(&tight, Some(0.003), 1e-6).is_err());
    }
}
