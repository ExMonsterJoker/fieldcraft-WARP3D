//! Parametric 3D crack-front curves and analytic surface reuse for the curve-swept `Hex20` engine.
//!
//! Reuses [`AnalyticSurface`] from [`crate::tet::geometry`] directly so no duplicate surface
//! representation exists in `fieldcraft-mesh`. All lengths and coordinates are in SI metres.

use std::f64::consts::PI;

use fieldcraft_model::MAX_COORD;

use super::tube::phi_knot;
use crate::{Error, Result};

pub use crate::tet::geometry::AnalyticSurface;

/// Number of sub-intervals for deterministic arc-length parameterization of elliptic fronts.
const ARC_TABLE_SAMPLES: usize = 256;
/// Collinearity threshold (`|sin theta|`) for `(normal, tangent)` plane basis construction.
const MIN_SIN_ANGLE: f64 = 1e-6; // unit-factors: dimensionless sine of angle

/// A deterministic, SI-metre 3D crack-front curve parameterized by arc length `s ∈ [0, arc_length()]`.
pub trait CrackFrontCurve {
    /// Position `[x, y, z]` at arc length `s`.
    fn eval(&self, s: f64) -> [f64; 3];
    /// Unit tangent vector at arc length `s`.
    fn tangent(&self, s: f64) -> [f64; 3];
    /// Host crack-plane or surface normal at arc length `s`, if defined (`None` triggers Bishop
    /// parallel-transport fallback in [`super::sweep`]).
    fn surface_normal(&self, s: f64) -> Option<[f64; 3]>;
    /// Total arc length in SI metres.
    fn arc_length(&self) -> f64;
    /// Whether the curve is closed (e.g., an embedded ellipse).
    fn is_closed(&self) -> bool;
}

pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    libm::sqrt(dot3(a, a))
}

pub(crate) fn unit3(a: [f64; 3]) -> Option<[f64; 3]> {
    if !a.iter().all(|c| c.is_finite()) {
        return None;
    }
    let l = norm3(a);
    (l > 0.0 && l.is_finite()).then(|| scale3(a, 1.0 / l))
}

fn require_finite_point(name: &str, p: [f64; 3]) -> Result<[f64; 3]> {
    if !p.iter().all(|c| c.is_finite() && c.abs() <= MAX_COORD) {
        return Err(Error::Invalid(format!("{name} must have finite coordinates within ±{MAX_COORD}, got {p:?}")));
    }
    Ok(p)
}

fn require_pos_len(name: &str, v: f64) -> Result<f64> {
    if !v.is_finite() || v <= 0.0 || v > MAX_COORD {
        return Err(Error::Invalid(format!("{name} must be finite, positive, and <= {MAX_COORD}, got {v}")));
    }
    Ok(v)
}

/// Builds a deterministic right-handed orthonormal triad `(u, v, n)` from a crack-plane normal
/// and an in-plane reference tangent, rejecting collinear or degenerate inputs.
pub(crate) fn build_plane_basis(normal: [f64; 3], tangent: [f64; 3]) -> Result<([f64; 3], [f64; 3], [f64; 3])> {
    let n = unit3(normal).ok_or_else(|| Error::Invalid(format!("normal must be finite and non-zero, got {normal:?}")))?;
    let t_raw = unit3(tangent).ok_or_else(|| Error::Invalid(format!("tangent must be finite and non-zero, got {tangent:?}")))?;
    let t_proj = sub3(t_raw, scale3(n, dot3(t_raw, n)));
    let sin_ang = norm3(t_proj);
    if !sin_ang.is_finite() || sin_ang < MIN_SIN_ANGLE {
        return Err(Error::Invalid(format!("tangent {tangent:?} is collinear with normal {normal:?}")));
    }
    let u = scale3(t_proj, 1.0 / sin_ang);
    let v = unit3(cross3(n, u)).ok_or_else(|| Error::Invalid("failed to build orthonormal crack-plane basis".into()))?;
    Ok((u, v, n))
}

/// Arc-length parameterized planar elliptic arc or closed ellipse in 3D space.
#[derive(Debug, Clone)]
pub struct EllipticFrontCurve {
    center: [f64; 3],
    axis_c: [f64; 3],
    axis_a: [f64; 3],
    normal: [f64; 3],
    a: f64,
    c: f64,
    phi_start: f64,
    phi_end: f64,
    is_closed: bool,
    /// Monotonic cumulative arc length `s_table[i]` at angle `phi_i`.
    s_table: Vec<f64>,
    total_length: f64,
}

impl EllipticFrontCurve {
    #[allow(clippy::too_many_arguments)]
    fn new(a: f64, c: f64, center: [f64; 3], normal: [f64; 3], tangent: [f64; 3], phi_start: f64, phi_end: f64, is_closed: bool) -> Result<Self> {
        let a = require_pos_len("a", a)?;
        let c = require_pos_len("c", c)?;
        let center = require_finite_point("center", center)?;
        let (axis_c, axis_a, n) = build_plane_basis(normal, tangent)?;
        let dphi = (phi_end - phi_start) / (ARC_TABLE_SAMPLES as f64);
        let speed = |phi: f64| libm::hypot(-c * libm::sin(phi), a * libm::cos(phi));
        let mut s_table = Vec::with_capacity(ARC_TABLE_SAMPLES + 1);
        let mut acc = 0.0;
        s_table.push(0.0);
        for i in 0..ARC_TABLE_SAMPLES {
            let p0 = phi_start + (i as f64) * dphi;
            let pm = p0 + 0.5 * dphi;
            let p1 = p0 + dphi;
            // Composite Simpson rule on each sub-interval (deterministic, libm-only).
            acc += (dphi / 6.0) * (speed(p0) + 4.0 * speed(pm) + speed(p1));
            s_table.push(acc);
        }
        let total_length = acc;
        if !total_length.is_finite() || total_length <= 0.0 {
            return Err(Error::Invalid("elliptic crack front has zero or non-finite arc length".into()));
        }
        Ok(Self { center, axis_c, axis_a, normal: n, a, c, phi_start, phi_end, is_closed, s_table, total_length })
    }

    fn phi_at(&self, s: f64) -> f64 {
        let clamped = if self.is_closed {
            let r = libm::fmod(s, self.total_length);
            if r < 0.0 { r + self.total_length } else { r }
        } else {
            s.clamp(0.0, self.total_length)
        };
        if clamped <= 0.0 {
            return self.phi_start;
        }
        if clamped >= self.total_length {
            return self.phi_end;
        }
        let hi_idx = self.s_table.partition_point(|&v| v < clamped).clamp(1, ARC_TABLE_SAMPLES);
        let lo_idx = hi_idx - 1;
        let s0 = self.s_table[lo_idx];
        let s1 = self.s_table[hi_idx];
        let dphi = (self.phi_end - self.phi_start) / (ARC_TABLE_SAMPLES as f64);
        let t = if s1 > s0 { (clamped - s0) / (s1 - s0) } else { 0.0 };
        let mut phi = self.phi_start + ((lo_idx as f64) + t) * dphi;
        // 3 damped Newton iterations to sharpen arc-length inversion.
        let p0 = self.phi_start + (lo_idx as f64) * dphi;
        for _ in 0..3 {
            let pm = 0.5 * (p0 + phi);
            let ds = phi - p0;
            let f_val = s0 + (ds / 6.0) * (self.speed(p0) + 4.0 * self.speed(pm) + self.speed(phi)) - clamped;
            let df = self.speed(phi);
            if df <= 0.0 {
                break;
            }
            let next = (phi - f_val / df).clamp(p0, p0 + dphi);
            if (next - phi).abs() <= 1e-14 {
                phi = next;
                break;
            }
            phi = next;
        }
        phi
    }

    fn speed(&self, phi: f64) -> f64 {
        libm::hypot(-self.c * libm::sin(phi), self.a * libm::cos(phi))
    }

    fn eval_phi(&self, phi: f64) -> [f64; 3] {
        let uc = self.c * libm::cos(phi);
        let va = self.a * libm::sin(phi);
        add3(self.center, add3(scale3(self.axis_c, uc), scale3(self.axis_a, va)))
    }

    fn tangent_phi(&self, phi: f64) -> [f64; 3] {
        let dc = -self.c * libm::sin(phi);
        let da = self.a * libm::cos(phi);
        let raw = add3(scale3(self.axis_c, dc), scale3(self.axis_a, da));
        unit3(raw).unwrap_or(self.axis_a)
    }
}

impl CrackFrontCurve for EllipticFrontCurve {
    fn eval(&self, s: f64) -> [f64; 3] {
        self.eval_phi(self.phi_at(s))
    }

    fn tangent(&self, s: f64) -> [f64; 3] {
        self.tangent_phi(self.phi_at(s))
    }

    fn surface_normal(&self, _s: f64) -> Option<[f64; 3]> {
        Some(self.normal)
    }

    fn arc_length(&self) -> f64 {
        self.total_length
    }

    fn is_closed(&self) -> bool {
        self.is_closed
    }
}

/// Straight through-wall crack front running from `origin` along `dir` by `thickness`.
#[derive(Debug, Clone)]
pub struct ThroughWallFrontCurve {
    origin: [f64; 3],
    dir: [f64; 3],
    normal: [f64; 3],
    thickness: f64,
}

impl CrackFrontCurve for ThroughWallFrontCurve {
    fn eval(&self, s: f64) -> [f64; 3] {
        add3(self.origin, scale3(self.dir, s.clamp(0.0, self.thickness)))
    }

    fn tangent(&self, _s: f64) -> [f64; 3] {
        self.dir
    }

    fn surface_normal(&self, _s: f64) -> Option<[f64; 3]> {
        Some(self.normal)
    }

    fn arc_length(&self) -> f64 {
        self.thickness
    }

    fn is_closed(&self) -> bool {
        false
    }
}

/// Semi-elliptical surface crack front (`phi ∈ [0, π]`) with depth `a` and half-length `c`.
pub fn semi_elliptical_surface(a: f64, c: f64, origin: [f64; 3], normal: [f64; 3], tangent: [f64; 3]) -> Result<impl CrackFrontCurve> {
    EllipticFrontCurve::new(a, c, origin, normal, tangent, 0.0, PI, false)
}

/// Quarter-elliptical corner crack front (`phi ∈ [0, π/2]`) with depth `a` and surface length `c`.
pub fn quarter_elliptical_corner(a: f64, c: f64, origin: [f64; 3], normal: [f64; 3], tangent: [f64; 3]) -> Result<impl CrackFrontCurve> {
    EllipticFrontCurve::new(a, c, origin, normal, tangent, 0.0, 0.5 * PI, false)
}

/// Closed embedded elliptical crack front (`phi ∈ [0, 2π]`) centered at `center`.
pub fn embedded_elliptical(a: f64, c: f64, center: [f64; 3], normal: [f64; 3], tangent: [f64; 3]) -> Result<impl CrackFrontCurve> {
    EllipticFrontCurve::new(a, c, center, normal, tangent, 0.0, 2.0 * PI, true)
}

/// Straight through-wall crack front of length `thickness` starting at `origin` along `tangent`.
pub fn through_wall(thickness: f64, origin: [f64; 3], normal: [f64; 3], tangent: [f64; 3]) -> Result<impl CrackFrontCurve> {
    let thickness = require_pos_len("thickness", thickness)?;
    let origin = require_finite_point("origin", origin)?;
    let (dir, _, n) = build_plane_basis(normal, tangent)?;
    Ok(ThroughWallFrontCurve { origin, dir, normal: n, thickness })
}

/// Samples arc-length station positions along `curve` with optional free-surface endpoint grading
/// reusing [`phi_knot`] from [`super::tube`].
///
/// For open curves, returns `n_phi + 1` monotonically increasing stations spanning `[0, L]`.
/// For closed curves, returns `n_phi` uniform stations in `[0, L)` (wrapping back to `0`).
pub(crate) fn sample_curve_stations(curve: &dyn CrackFrontCurve, n_phi: usize, phi_clustering: f64) -> Vec<f64> {
    let length = curve.arc_length();
    if curve.is_closed() {
        return (0..n_phi).map(|i| length * (i as f64) / (n_phi as f64)).collect();
    }
    let mut out = Vec::with_capacity(n_phi + 1);
    let half = n_phi / 2;
    for i in 0..=n_phi {
        let s = if i == 0 {
            0.0
        } else if i == n_phi {
            length
        } else if phi_clustering <= 1.0 + 1e-12 || half == 0 {
            length * (i as f64) / (n_phi as f64)
        } else if i <= half {
            let u = (i as f64) / (half as f64);
            let frac = phi_knot(u, phi_clustering) / (0.5 * PI);
            0.5 * length * frac
        } else {
            let u = ((n_phi - i) as f64) / (half as f64);
            let frac = phi_knot(u, phi_clustering) / (0.5 * PI);
            length * (1.0 - 0.5 * frac)
        };
        out.push(s);
    }
    out
}
