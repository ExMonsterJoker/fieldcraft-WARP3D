//! Crack-front curvature fitting and tangential strain `e_33` (`di1dsf.f`).

use serde::{Deserialize, Serialize};

use crate::frame::front::{CrackFront, FrontOrder};
use crate::snapshot::context::{DomainSubsetCache, FractureContext};
use crate::Result;

/// Curvature fitting mode (`di1dsf.f::di_calc_curvature`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurvatureMode {
    /// Automatic quadratic/quartic polynomial fit with straightness guard.
    Auto,
    /// Exact 3-point circumcircle fit (recovers exact `R = a` on circular arcs).
    Circular,
}

/// Fitted crack-front curvature in the local `(X_1, X_3)` plane.
///
/// Sign convention: `kappa > 0` for a convex outward-advancing front (e.g. a penny
/// or semi-elliptical crack advancing along `+X_1`, where `X_1(z) ~ -z^2 / (2R)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CurvatureFit {
    Straight,
    Circle {
        center_xz: [f64; 2],
        radius: f64,
        kappa: f64,
    },
    QuadraticPoly {
        coeffs: [f64; 3],
        kappa: f64,
    },
    QuarticPoly {
        coeffs: [f64; 5],
        kappa: f64,
    },
}

impl CurvatureFit {
    /// Signed curvature `kappa(s)` at the station.
    pub fn kappa(&self) -> f64 {
        match *self {
            Self::Straight => 0.0,
            Self::Circle { kappa, .. }
            | Self::QuadraticPoly { kappa, .. }
            | Self::QuarticPoly { kappa, .. } => kappa,
        }
    }

    /// Project `point_local` orthogonally onto the crack front described by `self`
    /// and `front_local_segments`, returning `(x_signed, phi, kappa_local)`.
    pub fn project_local(
        &self,
        point_local: [f64; 3],
        front_local_segments: &[([f64; 3], [f64; 3])],
    ) -> (f64, f64, f64) {
        let [px, _, pz] = point_local;
        match *self {
            Self::Straight => {
                if front_local_segments.is_empty() {
                    (px, 0.0, 0.0)
                } else {
                    let mut best_seg = front_local_segments[0];
                    let mut best_dist_sq = f64::INFINITY;
                    for &(p0, p1) in front_local_segments {
                        let mx = 0.5 * (p0[0] + p1[0]);
                        let mz = 0.5 * (p0[2] + p1[2]);
                        let d_sq = (px - mx).powi(2) + (pz - mz).powi(2);
                        if d_sq < best_dist_sq {
                            best_dist_sq = d_sq;
                            best_seg = (p0, p1);
                        }
                    }
                    let (p0, p1) = if best_seg.1[2] >= best_seg.0[2] {
                        best_seg
                    } else {
                        (best_seg.1, best_seg.0)
                    };
                    let dx = p1[0] - p0[0];
                    let dz = p1[2] - p0[2];
                    let len = dx.hypot(dz);
                    if len <= 1.0e-15 {
                        (px, 0.0, 0.0)
                    } else {
                        let x_s = ((px - p0[0]) * dz - (pz - p0[2]) * dx) / len;
                        let phi = (-dx).atan2(dz);
                        (x_s, phi, 0.0)
                    }
                }
            }
            Self::Circle {
                center_xz: [x_c, z_c],
                radius,
                kappa,
            } => {
                let d1 = px - x_c;
                let d2 = pz - z_c;
                let dist = d1.hypot(d2);
                if x_c <= 0.0 {
                    (dist - radius, d2.atan2(d1), kappa)
                } else {
                    (radius - dist, (-d2).atan2(-d1), kappa)
                }
            }
            Self::QuadraticPoly {
                coeffs: [a, b, c], ..
            } => newton_poly_projection(px, pz, |z| {
                let g = (a * z + b) * z + c;
                let gp = 2.0 * a * z + b;
                let gpp = 2.0 * a;
                (g, gp, gpp)
            }),
            Self::QuarticPoly {
                coeffs: [a, b, c, d, e],
                ..
            } => newton_poly_projection(px, pz, |z| {
                let g = (((a * z + b) * z + c) * z + d) * z + e;
                let gp = ((4.0 * a * z + 3.0 * b) * z + 2.0 * c) * z + d;
                let gpp = (12.0 * a * z + 6.0 * b) * z + 2.0 * c;
                (g, gp, gpp)
            }),
        }
    }
}

fn newton_poly_projection(
    px: f64,
    pz: f64,
    eval: impl Fn(f64) -> (f64, f64, f64),
) -> (f64, f64, f64) {
    let mut z = pz;
    for _ in 0..15 {
        let (g, gp, gpp) = eval(z);
        let f = (z - pz) + (g - px) * gp;
        let fp = 1.0 + gp * gp + (g - px) * gpp;
        if fp.abs() <= 1.0e-20 {
            break;
        }
        let dz = f / fp;
        z -= dz;
        if dz.abs() <= 1.0e-13 * (1.0 + z.abs()) {
            break;
        }
    }
    let (x_star, gp, gpp) = eval(z);
    let denom = (1.0 + gp * gp).sqrt();
    let x_signed = ((px - x_star) - gp * (pz - z)) / denom;
    let phi = (-gp).atan();
    let kappa_local = -gpp / (denom * denom * denom);
    (x_signed, phi, kappa_local)
}

/// Rotate a 3x3 tensor `m` from station Cartesian `(X_1, X_2, X_3)` into the moving
/// curvilinear triad `(e1_tilde, e2_tilde, e3_tilde)` via `R * m * R^T`, where
/// `e1_tilde = (cos phi, 0, sin phi)`, `e2_tilde = (0, 1, 0)`, `e3_tilde = (-sin phi, 0, cos phi)`.
pub fn rotate_mat3_to_moving_triad(m: [[f64; 3]; 3], c: f64, s: f64) -> [[f64; 3]; 3] {
    let mut t = [[0.0_f64; 3]; 3];
    for j in 0..3 {
        t[0][j] = c * m[0][j] + s * m[2][j];
        t[1][j] = m[1][j];
        t[2][j] = -s * m[0][j] + c * m[2][j];
    }
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        out[i][0] = t[i][0] * c + t[i][2] * s;
        out[i][1] = t[i][1];
        out[i][2] = -t[i][0] * s + t[i][2] * c;
    }
    out
}

/// Fit crack-front curvature from local `(X_1, X_3)` coordinates of neighboring front nodes.
pub fn fit_station_curvature(
    local_xz: &[[f64; 2]],
    seg_len: f64,
    mode: CurvatureMode,
) -> CurvatureFit {
    if local_xz.len() < 3 || seg_len <= 0.0 {
        return CurvatureFit::Straight;
    }

    let fit = match mode {
        CurvatureMode::Circular => {
            if local_xz.len() >= 5 {
                fit_circle(local_xz[1], local_xz[2], local_xz[3])
            } else {
                fit_circle(local_xz[0], local_xz[1], local_xz[2])
            }
        }
        CurvatureMode::Auto => {
            if local_xz.len() >= 5 {
                fit_quartic(&local_xz[..5])
            } else {
                fit_quadratic(local_xz[0], local_xz[1], local_xz[2])
            }
        }
    };

    if (fit.kappa() * seg_len).abs() <= 1.0e-6 {
        CurvatureFit::Straight
    } else {
        fit
    }
}

fn fit_circle(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]) -> CurvatureFit {
    let [x1, z1] = p1;
    let [x2, z2] = p2;
    let [x3, z3] = p3;

    let denom_x = 2.0 * (x1 * (z3 - z2) + x2 * (z1 - z3) + x3 * (z2 - z1));
    let denom_z = 2.0 * (z1 * (x3 - x2) + z2 * (x1 - x3) + z3 * (x2 - x1));
    if denom_x.abs() <= 1e-20 || denom_z.abs() <= 1e-20 {
        return CurvatureFit::Straight;
    }

    let r1_sq = x1 * x1 + z1 * z1;
    let r2_sq = x2 * x2 + z2 * z2;
    let r3_sq = x3 * x3 + z3 * z3;

    let x_c = (r1_sq * (z3 - z2) + r2_sq * (z1 - z3) + r3_sq * (z2 - z1)) / denom_x;
    let z_c = (r1_sq * (x3 - x2) + r2_sq * (x1 - x3) + r3_sq * (x2 - x1)) / denom_z;
    let radius = ((x1 - x_c).powi(2) + (z1 - z_c).powi(2)).sqrt();
    if !radius.is_finite() || radius <= 0.0 {
        return CurvatureFit::Straight;
    }
    let kappa = if x_c < 0.0 { 1.0 / radius } else { -1.0 / radius };
    CurvatureFit::Circle {
        center_xz: [x_c, z_c],
        radius,
        kappa,
    }
}

fn fit_quadratic(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]) -> CurvatureFit {
    let [x1, z1] = p1;
    let [x2, z2] = p2;
    let [x3, z3] = p3;
    let d32 = z3 - z2;
    let d31 = z3 - z1;
    let d12 = z1 - z2;
    if d32.abs() <= 1e-20 || d31.abs() <= 1e-20 || d12.abs() <= 1e-20 {
        return CurvatureFit::Straight;
    }
    let a = (x3 - x2) / (d32 * d31) - (x1 - x2) / (d12 * d31);
    let b = (x1 - x2 + a * (z2 * z2 - z1 * z1)) / d12;
    let c = x1 - a * z1 * z1 - b * z1;
    let kappa = -2.0 * a / (1.0 + b * b).powf(1.5);
    CurvatureFit::QuadraticPoly {
        coeffs: [a, b, c],
        kappa,
    }
}

fn fit_quartic(pts: &[[f64; 2]]) -> CurvatureFit {
    let mut a = [[0.0_f64; 5]; 5];
    let mut b = [0.0_f64; 5];
    for i in 0..5 {
        let [x, z] = pts[i];
        b[i] = x;
        a[i][0] = 1.0;
        a[i][1] = z;
        a[i][2] = z * z;
        a[i][3] = z * z * z;
        a[i][4] = z * z * z * z;
    }

    let Some(sol) = solve_5x5_pivoted(a, b) else {
        return CurvatureFit::Straight;
    };
    let [e, d, c, b_coef, a_coef] = sol;
    let kappa = -2.0 * c / (1.0 + d * d).powf(1.5);
    CurvatureFit::QuarticPoly {
        coeffs: [a_coef, b_coef, c, d, e],
        kappa,
    }
}

fn solve_5x5_pivoted(mut a: [[f64; 5]; 5], mut b: [f64; 5]) -> Option<[f64; 5]> {
    for k in 0..4 {
        let mut pivot_row = k;
        let mut max_ratio = 0.0_f64;
        for (i, row) in a.iter().enumerate().skip(k) {
            let row_max = row.iter().copied().map(f64::abs).fold(0.0, f64::max);
            if row_max <= 1e-20 {
                return None;
            }
            let ratio = row[k].abs() / row_max;
            if ratio > max_ratio {
                max_ratio = ratio;
                pivot_row = i;
            }
        }
        if pivot_row != k {
            a.swap(k, pivot_row);
            b.swap(k, pivot_row);
        }
        let diag = a[k][k];
        if diag.abs() <= 1e-20 {
            return None;
        }
        for i in (k + 1)..5 {
            let factor = a[i][k] / diag;
            for j in (k + 1)..5 {
                a[i][j] -= factor * a[k][j];
            }
            b[i] -= factor * b[k];
        }
    }

    let mut x = [0.0_f64; 5];
    for i in (0..5).rev() {
        let mut sum = b[i];
        for j in (i + 1)..5 {
            sum -= a[i][j] * x[j];
        }
        if a[i][i].abs() <= 1e-20 {
            return None;
        }
        x[i] = sum / a[i][i];
    }
    Some(x)
}

/// Compute crack-front tangential strain `e_33` over `active_segments` (`di1dsf.f::di_calc_e33`).
pub fn compute_e33(
    ctx: &FractureContext,
    cache: &DomainSubsetCache,
    front: &CrackFront,
    active_segments: &[usize],
) -> Result<f64> {
    if active_segments.is_empty() {
        return Ok(0.0);
    }

    let mut len_undisp = 0.0_f64;
    let mut len_disp = 0.0_f64;

    match front.front_order {
        FrontOrder::Linear => {
            for &seg in active_segments {
                let idx = front.segment_node_indices(seg);
                let n0 = front.front_nodes[idx[0]];
                let n1 = front.front_nodes[idx[1]];
                let p0 = ctx.node_coords(n0)?;
                let p1 = ctx.node_coords(n1)?;
                let u0 = cache.displacement(n0).unwrap_or([0.0; 3]);
                let u1 = cache.displacement(n1).unwrap_or([0.0; 3]);
                let q0 = fem::frame::add(p0, u0);
                let q1 = fem::frame::add(p1, u1);
                len_undisp += fem::frame::norm(fem::frame::sub(p1, p0));
                len_disp += fem::frame::norm(fem::frame::sub(q1, q0));
            }
        }
        FrontOrder::Quadratic => {
            let g4 = fem::quadrature::gauss_legendre(4);
            for &seg in active_segments {
                let idx = front.segment_node_indices(seg);
                let n0 = front.front_nodes[idx[0]];
                let n1 = front.front_nodes[idx[1]];
                let n2 = front.front_nodes[idx[2]];
                let p0 = ctx.node_coords(n0)?;
                let p1 = ctx.node_coords(n1)?;
                let p2 = ctx.node_coords(n2)?;
                let q0 = fem::frame::add(p0, cache.displacement(n0).unwrap_or([0.0; 3]));
                let q1 = fem::frame::add(p1, cache.displacement(n1).unwrap_or([0.0; 3]));
                let q2 = fem::frame::add(p2, cache.displacement(n2).unwrap_or([0.0; 3]));

                for &(xi, w) in g4 {
                    let dsf = [xi - 0.5, -2.0 * xi, xi + 0.5];
                    let dp = [0, 1, 2].map(|c| dsf[0] * p0[c] + dsf[1] * p1[c] + dsf[2] * p2[c]);
                    let dq = [0, 1, 2].map(|c| dsf[0] * q0[c] + dsf[1] * q1[c] + dsf[2] * q2[c]);
                    len_undisp += fem::frame::norm(dp) * w;
                    len_disp += fem::frame::norm(dq) * w;
                }
            }
        }
    }

    if len_undisp <= 1e-30 {
        return Ok(0.0);
    }
    Ok((len_disp - len_undisp) / len_undisp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_radius_and_straight_guard() {
        let r = 100.0_f64;
        let pts: Vec<[f64; 2]> = [-0.1_f64, 0.0, 0.1]
            .into_iter()
            .map(|theta| [r * (theta.cos() - 1.0), r * theta.sin()])
            .collect();
        let fit = fit_station_curvature(&pts, 10.0, CurvatureMode::Circular);
        assert!((fit.kappa() - 1.0 / r).abs() < 1e-12);

        let straight = fit_station_curvature(
            &[[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]],
            1.0,
            CurvatureMode::Auto,
        );
        assert_eq!(straight, CurvatureFit::Straight);

        // 5-point slice where inner 3 points lie on R=100 circle, outer 2 are perturbed.
        let five_pts = [
            [-5.0, -20.0],
            [r * ((-0.1_f64).cos() - 1.0), r * (-0.1_f64).sin()],
            [0.0, 0.0],
            [r * ((0.1_f64).cos() - 1.0), r * (0.1_f64).sin()],
            [-5.0, 20.0],
        ];
        let fit5 = fit_station_curvature(&five_pts, 10.0, CurvatureMode::Circular);
        assert!((fit5.kappa() - 1.0 / r).abs() < 1e-12);
    }
}
