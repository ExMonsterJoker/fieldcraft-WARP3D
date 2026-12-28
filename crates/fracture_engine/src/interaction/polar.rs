//! Closest-point polar coordinates `(r, theta)` on straight and curved crack fronts (`dielem_b.f`).

use crate::error::{FractureError, Result};
use crate::frame::curvature::CurvatureFit;

/// Local polar coordinates `(r, theta)` relative to the closest point on the crack front.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolarPoint {
    pub r: f64,
    pub theta: f64,
    pub x_signed: f64,
    pub y_local: f64,
    pub phi: f64,
    pub kappa_local: f64,
}

/// Project `point_local` orthogonally onto the crack front described by `curvature`
/// and `front_local_segments` to compute `(r, theta)`.
pub fn polar_coords(point_local: [f64; 3], curvature: &CurvatureFit, front_local_segments: &[([f64; 3], [f64; 3])]) -> Result<PolarPoint> {
    let [px, py, pz] = point_local;
    let y_local = py;
    let (x_signed, phi, kappa_local) = curvature.project_local(point_local, front_local_segments);

    let r = x_signed.hypot(y_local);
    if !r.is_finite() || r <= 1.0e-15 {
        return Err(FractureError::DegenerateFront(format!("singular polar radius r={r:.3e} at local point [{px:.3e}, {py:.3e}, {pz:.3e}]")));
    }
    let theta = y_local.atan2(x_signed);

    Ok(PolarPoint { r, theta, x_signed, y_local, phi, kappa_local })
}

/// Returns `true` when `curvature` is non-straight and every quadratic crack-front segment pair
/// `(p0, p1), (p1, p2)` in `front_local_segments` has its mid-side `p1` lying on the straight
/// corner chord `p0 -> p2` (i.e. a `CollapsedQuarterPoint` block with straight Ring-1 chords).
pub(crate) fn is_straight_chord_front(curvature: &CurvatureFit, front_local_segments: &[([f64; 3], [f64; 3])]) -> bool {
    if matches!(curvature, CurvatureFit::Straight) || front_local_segments.len() < 2 || !front_local_segments.len().is_multiple_of(2) {
        return false;
    }
    let mut saw_pair = false;
    let (pairs, _) = front_local_segments.as_chunks::<2>();
    for pair in pairs {
        let (p0, p1a) = pair[0];
        let (p1b, p2) = pair[1];
        let seam_dx = p1a[0] - p1b[0];
        let seam_dz = p1a[2] - p1b[2];
        let dx = p2[0] - p0[0];
        let dz = p2[2] - p0[2];
        let seg_len = dx.hypot(dz);
        if seg_len <= 1.0e-15 {
            continue;
        }
        if seam_dx.hypot(seam_dz) > 1.0e-6 * seg_len {
            return false;
        }
        let mx = 0.5 * (p0[0] + p2[0]);
        let mz = 0.5 * (p0[2] + p2[2]);
        let sag = (p1a[0] - mx).hypot(p1a[2] - mz);
        if sag > 1.0e-6 * seg_len {
            return false;
        }
        saw_pair = true;
    }
    saw_pair
}

/// Projects `point_local` onto the piecewise-linear front chord segments in `front_local_segments`
/// while retaining `(phi, kappa_local)` from `curvature`, keeping Ring 1 and Ring 2+ strictly
/// continuous across the `k = 1` interface when a `CollapsedQuarterPoint` mesh has straight chords.
pub(crate) fn chord_polar_coords(
    point_local: [f64; 3],
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
) -> Result<PolarPoint> {
    let [px, py, pz] = point_local;
    let (_, phi, kappa_local) = curvature.project_local(point_local, front_local_segments);
    let (s_phi, c_phi) = phi.sin_cos();

    let mut best_dist_sq = f64::INFINITY;
    let mut best_pt = [0.0_f64; 3];
    for &(p0, p1) in front_local_segments {
        let dx = p1[0] - p0[0];
        let dz = p1[2] - p0[2];
        let len_sq = dx * dx + dz * dz;
        let t = if len_sq > 1.0e-30 { ((px - p0[0]) * dx + (pz - p0[2]) * dz) / len_sq } else { 0.0 };
        let tc = t.clamp(0.0, 1.0);
        let qx = p0[0] + tc * dx;
        let qz = p0[2] + tc * dz;
        let d_sq = (px - qx) * (px - qx) + (pz - qz) * (pz - qz);
        if d_sq < best_dist_sq {
            best_dist_sq = d_sq;
            best_pt = [qx, p0[1] + tc * (p1[1] - p0[1]), qz];
        }
    }

    let x_signed = c_phi * (px - best_pt[0]) + s_phi * (pz - best_pt[2]);
    let r = x_signed.hypot(py);
    if !r.is_finite() || r <= 1.0e-15 {
        return Err(FractureError::DegenerateFront(format!("singular chord polar radius r={r:.3e} at local point [{px:.3e}, {py:.3e}, {pz:.3e}]")));
    }
    let theta = py.atan2(x_signed);
    Ok(PolarPoint { r, theta, x_signed, y_local: py, phi, kappa_local })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn polar_coords_straight_circle_and_polynomials() -> Result<()> {
        // Straight front along Z: all 4 quadrants
        for (px, py, exp_r, exp_theta) in [
            (3.0, 4.0, 5.0, (4.0_f64).atan2(3.0)),
            (-3.0, 4.0, 5.0, (4.0_f64).atan2(-3.0)),
            (-3.0, -4.0, 5.0, (-4.0_f64).atan2(-3.0)),
            (3.0, -4.0, 5.0, (-4.0_f64).atan2(3.0)),
        ] {
            let p = polar_coords([px, py, 1.0], &CurvatureFit::Straight, &[])?;
            assert!((p.r - exp_r).abs() < 1e-13);
            assert!((p.theta - exp_theta).abs() < 1e-13);
            assert_eq!(p.phi, 0.0);
            assert_eq!(p.kappa_local, 0.0);
        }

        // Convex circle R = 100 centered at (-100, 0)
        let r_curv = 100.0_f64;
        let circle_convex = CurvatureFit::Circle { center_xz: [-r_curv, 0.0], radius: r_curv, kappa: 1.0 / r_curv };
        let phi = 0.05_f64;
        let r_pt = 0.2_f64;
        let theta_pt = 0.6 * PI;
        let x_s = r_pt * theta_pt.cos();
        let y_l = r_pt * theta_pt.sin();
        let rad = r_curv + x_s;
        let pt = [rad * phi.cos() - r_curv, y_l, rad * phi.sin()];
        let p = polar_coords(pt, &circle_convex, &[])?;
        assert!((p.r - r_pt).abs() < 1e-12);
        assert!((p.theta - theta_pt).abs() < 1e-12);
        assert!((p.phi - phi).abs() < 1e-12);
        assert!((p.kappa_local - 1.0 / r_curv).abs() < 1e-14);

        // Concave circle R = 100 centered at (+100, 0)
        let circle_concave = CurvatureFit::Circle { center_xz: [r_curv, 0.0], radius: r_curv, kappa: -1.0 / r_curv };
        let rad_c = r_curv - x_s;
        let pt_c = [r_curv - rad_c * phi.cos(), y_l, rad_c * phi.sin()];
        let pc = polar_coords(pt_c, &circle_concave, &[])?;
        assert!((pc.r - r_pt).abs() < 1e-12);
        assert!((pc.theta - theta_pt).abs() < 1e-12);
        assert!((pc.phi + phi).abs() < 1e-12);
        assert!((pc.kappa_local + 1.0 / r_curv).abs() < 1e-14);

        // Quadratic parabola x = -0.01 * z^2
        let quad = CurvatureFit::QuadraticPoly { coeffs: [-0.01, 0.0, 0.0], kappa: 0.02 };
        let pq = polar_coords([0.5, 0.5, 0.0], &quad, &[])?;
        assert!((pq.r - (0.5_f64).hypot(0.5)).abs() < 1e-12);
        assert!((pq.theta - 0.25 * PI).abs() < 1e-12);
        assert!((pq.phi).abs() < 1e-12);
        assert!((pq.kappa_local - 0.02).abs() < 1e-12);

        // Off-origin point on quadratic parabola: z_star = 5.0, gp = -0.1, gpp = -0.02
        let z_s = 5.0_f64;
        let gp_s = -0.02 * z_s;
        let denom_s = (1.0 + gp_s * gp_s).sqrt();
        let pq_off = polar_coords([-0.01 * z_s * z_s + 0.3 / denom_s, 0.4, z_s - 0.3 * gp_s / denom_s], &quad, &[])?;
        assert!((pq_off.r - 0.5).abs() < 1e-12);
        assert!((pq_off.phi - (-gp_s).atan()).abs() < 1e-12);
        assert!((pq_off.kappa_local - 0.02 / denom_s.powi(3)).abs() < 1e-12);

        // Quartic polynomial x = -0.005 * z^2
        let quart = CurvatureFit::QuarticPoly { coeffs: [0.0, 0.0, -0.005, 0.0, 0.0], kappa: 0.01 };
        let pq4 = polar_coords([-0.3, -0.4, 0.0], &quart, &[])?;
        assert!((pq4.r - 0.5).abs() < 1e-12);
        assert!((pq4.theta - (-0.4_f64).atan2(-0.3)).abs() < 1e-12);

        Ok(())
    }

    #[test]
    fn straight_chord_front_detection_and_projection() -> Result<()> {
        let r_curv = 0.010_f64;
        let circle = CurvatureFit::Circle { center_xz: [-r_curv, 0.0], radius: r_curv, kappa: 1.0 / r_curv };
        let half_ang = 0.065_f64;
        let p0 = [r_curv * (half_ang.cos() - 1.0), 0.0, -r_curv * half_ang.sin()];
        let p2 = [r_curv * (half_ang.cos() - 1.0), 0.0, r_curv * half_ang.sin()];
        let p_mid_chord = [0.5 * (p0[0] + p2[0]), 0.0, 0.5 * (p0[2] + p2[2])];
        let p_mid_arc = [0.0, 0.0, 0.0];

        assert!(is_straight_chord_front(&circle, &[(p0, p_mid_chord), (p_mid_chord, p2)]));
        assert!(!is_straight_chord_front(&circle, &[(p0, p_mid_arc), (p_mid_arc, p2)]));
        assert!(!is_straight_chord_front(&CurvatureFit::Straight, &[(p0, p_mid_chord), (p_mid_chord, p2)]));

        let segs = [(p0, p_mid_chord), (p_mid_chord, p2)];
        let p = chord_polar_coords([p_mid_chord[0] - 0.0005, 0.0, 0.0], &circle, &segs)?;
        assert!((p.r - 0.0005).abs() < 1e-12, "r={}", p.r);
        assert!((p.theta - PI).abs() < 1e-12, "theta={}", p.theta);
        assert!((p.kappa_local - 1.0 / r_curv).abs() < 1e-14);

        // Concave circular arc (kappa < 0): center at (+R, 0), chord bows slightly toward +x.
        let concave = CurvatureFit::Circle { center_xz: [r_curv, 0.0], radius: r_curv, kappa: -1.0 / r_curv };
        let cp0 = [r_curv * (1.0 - half_ang.cos()), 0.0, -r_curv * half_ang.sin()];
        let cp2 = [r_curv * (1.0 - half_ang.cos()), 0.0, r_curv * half_ang.sin()];
        let cp_mid_chord = [0.5 * (cp0[0] + cp2[0]), 0.0, 0.5 * (cp0[2] + cp2[2])];
        let csegs = [(cp0, cp_mid_chord), (cp_mid_chord, cp2)];
        assert!(is_straight_chord_front(&concave, &csegs));
        let cp = chord_polar_coords([cp_mid_chord[0] - 0.0005, 0.0, 0.0], &concave, &csegs)?;
        assert!((cp.r - 0.0005).abs() < 1e-12, "concave r={}", cp.r);
        assert!((cp.theta - PI).abs() < 1e-12, "concave theta={}", cp.theta);
        assert!((cp.kappa_local + 1.0 / r_curv).abs() < 1e-14);

        // 3D Rodrigues rotation invariance of chord_polar_coords (performed in local triad frame).
        let triad_rot_angle = 0.73_f64;
        let (sa, ca) = triad_rot_angle.sin_cos();
        let rot_xz = |v: [f64; 3]| [ca * v[0] + sa * v[2], v[1], -sa * v[0] + ca * v[2]];
        let rot_center = rot_xz([-r_curv, 0.0, 0.0]);
        let rot_circle = CurvatureFit::Circle { center_xz: [rot_center[0], rot_center[2]], radius: r_curv, kappa: 1.0 / r_curv };
        let rp0 = rot_xz(p0);
        let rp_mid = rot_xz(p_mid_chord);
        let rp2 = rot_xz(p2);
        let rsegs = [(rp0, rp_mid), (rp_mid, rp2)];
        assert!(is_straight_chord_front(&rot_circle, &rsegs));
        let rp = chord_polar_coords(rot_xz([p_mid_chord[0] - 0.0005, 0.0001, 0.0002]), &rot_circle, &rsegs)?;
        let bp = chord_polar_coords([p_mid_chord[0] - 0.0005, 0.0001, 0.0002], &circle, &segs)?;
        assert!((rp.r - bp.r).abs() < 1e-12, "rot r={} vs {}", rp.r, bp.r);
        assert!((rp.theta - bp.theta).abs() < 1e-12, "rot theta={} vs {}", rp.theta, bp.theta);
        Ok(())
    }
}
