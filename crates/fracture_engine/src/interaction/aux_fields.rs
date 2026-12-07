//! Williams Modes I/II/III and unit-point-force `T`-stress auxiliary fields (`dielem_b.f`).

use std::f64::consts::PI;

use crate::result::PlaneConstraint;

/// Auxiliary state selector for two-state mechanical interaction integrals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuxMode {
    ModeI = 0,
    ModeII = 1,
    ModeIII = 2,
    TStress = 3,
}

/// All four auxiliary modes evaluated in a single volume/surface pass.
pub const ALL_AUX_MODES: [AuxMode; 4] = [
    AuxMode::ModeI,
    AuxMode::ModeII,
    AuxMode::ModeIII,
    AuxMode::TStress,
];

/// Local-frame auxiliary stress, symmetric tensor strain, and `X_1`-displacement gradient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AuxFieldPoint {
    pub stress: [[f64; 3]; 3],
    pub strain: [[f64; 3]; 3],
    pub du_dx1: [f64; 3],
}

/// Evaluate exact unit-intensity auxiliary fields at `(r, theta)` (`dielem_b.f`).
pub fn eval_aux_field(
    mode: AuxMode,
    r: f64,
    theta: f64,
    young: f64,
    poisson: f64,
    plane_constraint: PlaneConstraint,
) -> AuxFieldPoint {
    let mu = young / (2.0 * (1.0 + poisson));
    let is_pstrain = plane_constraint == PlaneConstraint::PlaneStrain;
    let kappa = if is_pstrain {
        3.0 - 4.0 * poisson
    } else {
        (3.0 - poisson) / (1.0 + poisson)
    };

    let (st, ct) = theta.sin_cos();
    let (st2, ct2) = (0.5 * theta).sin_cos();
    let (s32, c32) = (1.5 * theta).sin_cos();

    let mut s11 = 0.0_f64;
    let mut s22 = 0.0_f64;
    let mut s33 = 0.0_f64;
    let mut s12 = 0.0_f64;
    let mut s13 = 0.0_f64;
    let mut s23 = 0.0_f64;
    let mut du1 = 0.0_f64;
    let mut du2 = 0.0_f64;
    let mut du3 = 0.0_f64;

    match mode {
        AuxMode::ModeI => {
            let inv_s2pr = 1.0 / (2.0 * PI * r).sqrt();
            let c_k = inv_s2pr / (4.0 * mu);
            s11 = inv_s2pr * ct2 * (1.0 - st2 * s32);
            s22 = inv_s2pr * ct2 * (1.0 + st2 * s32);
            s12 = inv_s2pr * st2 * ct2 * c32;
            if is_pstrain {
                s33 = poisson * (s11 + s22);
            }
            du1 = c_k
                * (ct * ct2 * (kappa + 1.0 - 2.0 * ct2 * ct2)
                    + st * st2 * (kappa + 1.0 - 6.0 * ct2 * ct2));
            du2 = c_k
                * (ct * st2 * (kappa + 1.0 - 2.0 * ct2 * ct2)
                    - st * ct2 * (kappa + 5.0 - 6.0 * ct2 * ct2));
        }
        AuxMode::ModeII => {
            let inv_s2pr = 1.0 / (2.0 * PI * r).sqrt();
            let c_k = inv_s2pr / (4.0 * mu);
            s11 = -inv_s2pr * st2 * (2.0 + ct2 * c32);
            s22 = inv_s2pr * st2 * ct2 * c32;
            s12 = inv_s2pr * ct2 * (1.0 - st2 * s32);
            if is_pstrain {
                s33 = poisson * (s11 + s22);
            }
            du1 = c_k
                * (ct * st2 * (kappa + 1.0 + 2.0 * ct2 * ct2)
                    + st * ct2 * (-kappa + 3.0 - 6.0 * ct2 * ct2));
            du2 = c_k
                * (ct * ct2 * (-kappa + 3.0 - 2.0 * ct2 * ct2)
                    + st * st2 * (-kappa + 3.0 - 6.0 * ct2 * ct2));
        }
        AuxMode::ModeIII => {
            let inv_s2pr = 1.0 / (2.0 * PI * r).sqrt();
            s13 = -inv_s2pr * st2;
            s23 = inv_s2pr * ct2;
            du3 = (inv_s2pr / mu) * (st2 * ct - ct2 * st);
        }
        AuxMode::TStress => {
            let inv_pi_r = 1.0 / (PI * r);
            let c_t = 1.0 / (4.0 * PI * young * r);
            let (s3t, c3t) = (3.0 * theta).sin_cos();
            s11 = -inv_pi_r * ct * ct * ct;
            s12 = -inv_pi_r * ct * ct * st;
            s22 = -inv_pi_r * ct * st * st;
            if is_pstrain {
                s33 = -poisson * inv_pi_r * ct;
                du1 = c_t * (ct * (4.0 * poisson * poisson + poisson - 3.0) - c3t * (1.0 + poisson));
                du2 = -c_t * (st * (4.0 * poisson * poisson + poisson - 3.0) + s3t * (1.0 + poisson));
            } else {
                du1 = -c_t * (ct * (3.0 - poisson) + c3t * (1.0 + poisson));
                du2 = -c_t * (st * (poisson - 3.0) + s3t * (1.0 + poisson));
            }
        }
    }

    let e11 = (s11 - poisson * (s22 + s33)) / young;
    let e22 = (s22 - poisson * (s11 + s33)) / young;
    let e33 = if is_pstrain {
        0.0
    } else {
        (s33 - poisson * (s11 + s22)) / young
    };
    let s_shear = (1.0 + poisson) / young;
    let e12 = s_shear * s12;
    let e13 = s_shear * s13;
    let e23 = s_shear * s23;

    AuxFieldPoint {
        stress: [[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]],
        strain: [[e11, e12, e13], [e12, e22, e23], [e13, e23, e33]],
        du_dx1: [du1, du2, du3],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn williams_u(mode: AuxMode, r: f64, theta: f64, e: f64, nu: f64, pc: PlaneConstraint) -> [f64; 3] {
        let mu = e / (2.0 * (1.0 + nu));
        let kappa = if pc == PlaneConstraint::PlaneStrain {
            3.0 - 4.0 * nu
        } else {
            (3.0 - nu) / (1.0 + nu)
        };
        let coeff = (r / (2.0 * PI)).sqrt() / (2.0 * mu);
        let (st2, ct2) = (0.5 * theta).sin_cos();
        match mode {
            AuxMode::ModeI => [
                coeff * ct2 * (kappa - 1.0 + 2.0 * st2 * st2),
                coeff * st2 * (kappa + 1.0 - 2.0 * ct2 * ct2),
                0.0,
            ],
            AuxMode::ModeII => [
                coeff * st2 * (kappa + 1.0 + 2.0 * ct2 * ct2),
                -coeff * ct2 * (kappa - 1.0 - 2.0 * st2 * st2),
                0.0,
            ],
            AuxMode::ModeIII => [0.0, 0.0, (2.0 / mu) * (r / (2.0 * PI)).sqrt() * st2],
            AuxMode::TStress => [0.0; 3],
        }
    }

    #[test]
    fn aux_fields_match_fd_gradients_and_crack_face_limits() {
        let e = 200_000.0;
        let nu = 0.3;
        let h = 1.0e-7;
        for pc in [PlaneConstraint::PlaneStrain, PlaneConstraint::PlaneStress] {
            for &(x, y) in &[(0.4_f64, 0.3_f64), (-0.3, 0.5), (-0.4, -0.2), (0.5, -0.1)] {
                let r = x.hypot(y);
                let theta = y.atan2(x);
                for mode in ALL_AUX_MODES {
                    let aux = eval_aux_field(mode, r, theta, e, nu, pc);
                    assert!(
                        (aux.du_dx1[0] - aux.strain[0][0]).abs() < 1e-14,
                        "{mode:?} {pc:?} du1/dx1 != e11"
                    );
                    if mode != AuxMode::TStress {
                        let rp = (x + h).hypot(y);
                        let tp = y.atan2(x + h);
                        let rm = (x - h).hypot(y);
                        let tm = y.atan2(x - h);
                        let up = williams_u(mode, rp, tp, e, nu, pc);
                        let um = williams_u(mode, rm, tm, e, nu, pc);
                        for k in 0..3 {
                            let fd = (up[k] - um[k]) / (2.0 * h);
                            assert!(
                                (aux.du_dx1[k] - fd).abs() < 1e-7,
                                "{mode:?} {pc:?} k={k}: analyt={} vs fd={fd}",
                                aux.du_dx1[k]
                            );
                        }
                    }
                }
            }
        }

        // Crack-face limits at theta = +pi
        let r = 0.5;
        let aux_t_ps = eval_aux_field(AuxMode::TStress, r, PI, e, nu, PlaneConstraint::PlaneStress);
        assert!((aux_t_ps.du_dx1[0] - 1.0 / (PI * e * r)).abs() < 1e-14);
        let aux_t_pe = eval_aux_field(AuxMode::TStress, r, PI, e, nu, PlaneConstraint::PlaneStrain);
        assert!((aux_t_pe.du_dx1[0] - (1.0 - nu * nu) / (PI * e * r)).abs() < 1e-14);
    }
}
