//! Surface-locked Darboux frame sweep with Bishop parallel-transport fallback, curvature
//! clamping (`kappa * r_tube < 0.75`), and twist-cap auto-subdivision (`|tau_g| * ds <= 12 deg`).

use super::curves::{CrackFrontCurve, add3, cross3, dot3, norm3, scale3, sub3, unit3};
use crate::{Error, Result};

/// Maximum permitted product `kappa * r_tube` before clamping `r_tube`.
pub const MAX_KAPPA_R: f64 = 0.75; // unit-factors: dimensionless curvature-radius ratio
/// Slightly below [`MAX_KAPPA_R`] so clamped tubes satisfy `< 0.75` strictly.
const CLAMP_KAPPA_R: f64 = 0.749; // unit-factors: dimensionless curvature-radius ratio
/// Maximum permitted geodesic twist per station span, in degrees.
pub const MAX_TWIST_DEG: f64 = 12.0; // unit-factors: angle in degrees
/// Maximum recursive auto-subdivision passes to satisfy the twist cap.
pub const MAX_TWIST_SUBDIVISIONS: usize = 4;

/// Local orthonormal crack-front frame at arc-length station `s`.
///
/// `(t, b, n)` is right-handed with:
/// - `t`: unit tangent along the crack front
/// - `b`: unit crack-propagation direction (normal to the front, in the crack plane)
/// - `n`: unit crack-plane / surface normal
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepFrame {
    pub s: f64,
    pub origin: [f64; 3],
    pub t: [f64; 3],
    pub b: [f64; 3],
    pub n: [f64; 3],
    /// Estimated discrete curvature `|dt/ds|` (1/m).
    pub kappa: f64,
    /// Estimated geodesic twist rate `dθ/ds` (rad/m).
    pub tau_g: f64,
}

/// Output of [`build_sweep_frames`] with sweep diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepResult {
    pub frames: Vec<SweepFrame>,
    pub used_bishop_fallback: bool,
    pub r_tube: f64,
    pub curvature_clamped: bool,
    pub max_kappa_r: f64,
    pub max_twist_deg: f64,
    pub twist_subdivisions: usize,
}

/// Rotate vector `v` around unit axis `axis` by angle `theta` (Rodrigues formula, `libm`).
fn rotate_around(v: [f64; 3], axis: [f64; 3], theta: f64) -> [f64; 3] {
    let (s, c) = (libm::sin(theta), libm::cos(theta));
    let axv = cross3(axis, v);
    let adv = dot3(axis, v);
    add3(add3(scale3(v, c), scale3(axv, s)), scale3(axis, adv * (1.0 - c)))
}

/// Minimum-rotation parallel transport of `v` from unit tangent `t0` to unit tangent `t1`.
fn parallel_transport(v: [f64; 3], t0: [f64; 3], t1: [f64; 3]) -> [f64; 3] {
    let d = dot3(t0, t1).clamp(-1.0, 1.0);
    if d > 1.0 - 1e-14 {
        return v;
    }
    let axis_raw = cross3(t0, t1);
    let Some(axis) = unit3(axis_raw) else {
        // 180-degree reversal: reflect across plane orthogonal to any perpendicular axis.
        let ref_v = if t0[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let Some(p) = unit3(cross3(t0, ref_v)) else { return v };
        return rotate_around(v, p, std::f64::consts::PI);
    };
    let theta = libm::acos(d);
    rotate_around(v, axis, theta)
}

/// Any deterministic unit vector orthogonal to unit vector `t`.
fn fallback_normal(t: [f64; 3], preferred: [f64; 3]) -> [f64; 3] {
    let proj = sub3(preferred, scale3(t, dot3(preferred, t)));
    if let Some(n) = unit3(proj)
        && norm3(proj) > 1e-6
    {
        return n;
    }
    let ref_v = if t[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    unit3(cross3(t, ref_v)).unwrap_or([0.0, 0.0, 1.0])
}

/// True when the sampled curve points lie in a single plane within relative tolerance `1e-9`.
fn is_planar_curve(points: &[[f64; 3]], plane_normal: [f64; 3]) -> bool {
    let Some(&p0) = points.first() else { return true };
    let scale = points.iter().map(|&p| norm3(sub3(p, p0))).fold(0.0_f64, f64::max);
    if scale <= 0.0 {
        return true;
    }
    let max_dev = points.iter().map(|&p| dot3(sub3(p, p0), plane_normal).abs()).fold(0.0_f64, f64::max);
    max_dev <= 1e-9 * scale
}

/// True when all provided surface normals are parallel to the reference plane normal within `1e-9`.
fn normals_are_constant(normals: &[Option<[f64; 3]>], plane_normal: [f64; 3]) -> bool {
    normals.iter().all(|n| n.and_then(unit3).is_some_and(|u| (1.0 - dot3(u, plane_normal).abs()).abs() <= 1e-9))
}

fn evaluate_frames(curve: &dyn CrackFrontCurve, plane_normal: [f64; 3], stations: &[f64]) -> (Vec<SweepFrame>, bool) {
    let m = stations.len();
    let closed = curve.is_closed();
    let origins: Vec<[f64; 3]> = stations.iter().map(|&s| curve.eval(s)).collect();
    let tangents: Vec<[f64; 3]> = stations.iter().map(|&s| unit3(curve.tangent(s)).unwrap_or([1.0, 0.0, 0.0])).collect();
    let normals: Vec<Option<[f64; 3]>> = stations.iter().map(|&s| curve.surface_normal(s).and_then(unit3)).collect();

    let missing_normal = normals.iter().any(Option::is_none);
    let planar = is_planar_curve(&origins, plane_normal) && normals_are_constant(&normals, plane_normal);
    let used_bishop_fallback = missing_normal || planar;

    let mut frames = Vec::with_capacity(m);
    if used_bishop_fallback {
        let mut n_cur = fallback_normal(tangents[0], normals[0].unwrap_or(plane_normal));
        for i in 0..m {
            if i > 0 {
                n_cur = parallel_transport(n_cur, tangents[i - 1], tangents[i]);
                // Re-orthogonalize against current tangent to prevent drift.
                n_cur = fallback_normal(tangents[i], n_cur);
            }
            let t = tangents[i];
            let b = unit3(cross3(n_cur, t)).unwrap_or_else(|| fallback_normal(t, [0.0, 1.0, 0.0]));
            let n = unit3(cross3(t, b)).unwrap_or(n_cur);
            frames.push(SweepFrame { s: stations[i], origin: origins[i], t, b, n, kappa: 0.0, tau_g: 0.0 });
        }
        // Smoothly close any holonomy twist around a closed curve.
        if closed && m >= 3 {
            let transported = parallel_transport(frames[m - 1].n, frames[m - 1].t, frames[0].t);
            let angle = libm::atan2(dot3(transported, frames[0].b), dot3(transported, frames[0].n));
            let length = curve.arc_length();
            if angle.abs() > 1e-12 && length > 0.0 {
                for frame in &mut frames {
                    let corr = -angle * (frame.s / length);
                    let n_new = unit3(rotate_around(frame.n, frame.t, corr)).unwrap_or(frame.n);
                    let b_new = unit3(cross3(n_new, frame.t)).unwrap_or(frame.b);
                    frame.n = unit3(cross3(frame.t, b_new)).unwrap_or(n_new);
                    frame.b = b_new;
                }
            }
        }
    } else {
        for i in 0..m {
            let t = tangents[i];
            let n_raw = normals[i].unwrap_or(plane_normal);
            let n_ortho = fallback_normal(t, n_raw);
            let b = unit3(cross3(n_ortho, t)).unwrap_or_else(|| fallback_normal(t, [0.0, 1.0, 0.0]));
            let n = unit3(cross3(t, b)).unwrap_or(n_ortho);
            frames.push(SweepFrame { s: stations[i], origin: origins[i], t, b, n, kappa: 0.0, tau_g: 0.0 });
        }
    }

    // Estimate discrete curvature `kappa` and twist rate `tau_g`.
    let length = curve.arc_length();
    let spans = if closed { m } else { m.saturating_sub(1) };
    for i in 0..spans {
        let j = (i + 1) % m;
        let ds = if closed && j == 0 { length - stations[i] } else { stations[j] - stations[i] };
        if ds <= 0.0 || !ds.is_finite() {
            continue;
        }
        let d_ang_t = libm::acos(dot3(frames[i].t, frames[j].t).clamp(-1.0, 1.0));
        let k_span = d_ang_t / ds;
        let n_trans = parallel_transport(frames[i].n, frames[i].t, frames[j].t);
        let twist_ang = libm::atan2(dot3(frames[j].n, cross3(frames[j].t, n_trans)), dot3(frames[j].n, n_trans));
        let tau_span = twist_ang / ds;
        frames[i].kappa = frames[i].kappa.max(k_span);
        frames[j].kappa = frames[j].kappa.max(k_span);
        frames[i].tau_g = tau_span;
    }
    if !closed && m >= 2 {
        frames[m - 1].tau_g = frames[m - 2].tau_g;
    }

    (frames, used_bishop_fallback)
}

/// Builds Darboux (or Bishop fallback) frames along `curve` at `station_s`, enforcing the
/// per-station twist cap (`|tau_g| * ds <= 12 deg`, up to `MAX_TWIST_SUBDIVISIONS = 4`) and
/// curvature clearance (`kappa * r_tube < 0.75`).
pub fn build_sweep_frames(curve: &dyn CrackFrontCurve, crack_plane_normal: [f64; 3], station_s: &[f64], target_r_tube: f64) -> Result<SweepResult> {
    let plane_normal = unit3(crack_plane_normal)
        .ok_or_else(|| Error::Invalid(format!("crack_plane_normal must be finite and non-zero, got {crack_plane_normal:?}")))?;
    if !target_r_tube.is_finite() || target_r_tube <= 0.0 {
        return Err(Error::Invalid(format!("target_r_tube must be finite and positive, got {target_r_tube}")));
    }
    let length = curve.arc_length();
    if !length.is_finite() || length <= 0.0 {
        return Err(Error::Invalid(format!("curve arc_length must be finite and positive, got {length}")));
    }
    let min_stations = if curve.is_closed() { 3 } else { 2 };
    if station_s.len() < min_stations {
        return Err(Error::Invalid(format!("need at least {min_stations} curve stations, got {}", station_s.len())));
    }
    for w in station_s.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
            return Err(Error::Invalid("curve station arc-length values must be finite and strictly increasing".into()));
        }
    }
    if station_s.first().is_some_and(|&s| s < -1e-12) || station_s.last().is_some_and(|&s| s > length + 1e-12) {
        return Err(Error::Invalid("curve station arc-length values must lie within [0, arc_length]".into()));
    }

    let twist_cap_rad = MAX_TWIST_DEG.to_radians();
    let closed = curve.is_closed();
    let mut stations = station_s.to_vec();
    let mut twist_subdivisions = 0usize;
    let mut frames;
    let mut used_bishop_fallback;

    loop {
        (frames, used_bishop_fallback) = evaluate_frames(curve, plane_normal, &stations);
        let m = frames.len();
        let spans = if closed { m } else { m.saturating_sub(1) };
        let mut insert_after = Vec::new();
        for i in 0..spans {
            let j = (i + 1) % m;
            let ds = if closed && j == 0 { length - stations[i] } else { stations[j] - stations[i] };
            let span_twist = frames[i].tau_g.abs() * ds;
            if span_twist > twist_cap_rad {
                insert_after.push((i, stations[i] + 0.5 * ds));
            }
        }
        if insert_after.is_empty() || twist_subdivisions >= MAX_TWIST_SUBDIVISIONS {
            break;
        }
        let mut next_stations = Vec::with_capacity(stations.len() + insert_after.len());
        let mut ptr = 0usize;
        for (i, &s) in stations.iter().enumerate() {
            next_stations.push(s);
            if let Some(&(idx, s_mid)) = insert_after.get(ptr)
                && idx == i
            {
                next_stations.push(s_mid);
                ptr += 1;
            }
        }
        stations = next_stations;
        twist_subdivisions += 1;
    }

    let max_kappa = frames.iter().map(|f| f.kappa).fold(0.0_f64, f64::max);
    let raw_kappa_r = max_kappa * target_r_tube;
    let (r_tube, curvature_clamped) = if raw_kappa_r >= MAX_KAPPA_R { (CLAMP_KAPPA_R / max_kappa, true) } else { (target_r_tube, false) };
    let max_kappa_r = max_kappa * r_tube;

    let m = frames.len();
    let spans = if closed { m } else { m.saturating_sub(1) };
    let mut max_twist_rad = 0.0_f64;
    for i in 0..spans {
        let j = (i + 1) % m;
        let ds = if closed && j == 0 { length - frames[i].s } else { frames[j].s - frames[i].s };
        max_twist_rad = max_twist_rad.max(frames[i].tau_g.abs() * ds);
    }

    Ok(SweepResult {
        frames,
        used_bishop_fallback,
        r_tube,
        curvature_clamped,
        max_kappa_r,
        max_twist_deg: max_twist_rad.to_degrees(),
        twist_subdivisions,
    })
}
