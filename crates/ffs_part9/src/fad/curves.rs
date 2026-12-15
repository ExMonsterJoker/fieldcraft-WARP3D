//! API 579-1 / ASME FFS-1 Part 9 Option 1, Option 2, and Option 3 FAD curve evaluators.

use crate::fad::FadOption;

pub const FAD_CURVE_POINTS: usize = 101;
const OPTION3_LR_DEDUP_TOL: f64 = 1e-12; // unit-factors: dimensionless L_r vertex merge tolerance

/// Runtime evaluator for API 579 Option 2 uniaxial true stress–true strain curves.
#[derive(Debug, Clone)]
pub enum Option2Evaluator {
    Bilinear {
        young: f64,
        yield_stress: f64,
        hardening_modulus: f64,
    },
    /// `(total_strain, stress)` pairs, prepended with `(0.0, 0.0)`.
    Table {
        young: f64,
        points: Vec<(f64, f64)>,
    },
    RambergOsgood {
        young: f64,
        sigma_ys: f64,
        alpha: f64,
        n: f64,
    },
}

impl Option2Evaluator {
    pub(crate) fn eps_ref(&self, sigma: f64) -> f64 {
        if !sigma.is_finite() || sigma <= 0.0 {
            return 0.0;
        }
        match self {
            Option2Evaluator::Bilinear { young, yield_stress, hardening_modulus } => {
                if sigma <= *yield_stress || *hardening_modulus <= 0.0 {
                    sigma / *young
                } else {
                    sigma / *young + (sigma - *yield_stress) / *hardening_modulus
                }
            }
            Option2Evaluator::Table { points, .. } => {
                let Some(&last) = points.last() else {
                    return f64::NAN;
                };
                if sigma >= last.1 {
                    return last.0;
                }
                for w in points.windows(2) {
                    let (Some(&(e0, s0)), Some(&(e1, s1))) = (w.first(), w.get(1)) else {
                        continue;
                    };
                    if sigma <= s1 && s1 > s0 {
                        let t = (sigma - s0) / (s1 - s0);
                        return e0 + t * (e1 - e0);
                    }
                }
                last.0
            }
            Option2Evaluator::RambergOsgood { young, sigma_ys, alpha, n } => {
                let ratio = sigma / *sigma_ys;
                let pow = libm::pow(ratio, *n);
                if !pow.is_finite() {
                    return f64::INFINITY;
                }
                sigma / *young + *alpha * (*sigma_ys / *young) * pow
            }
        }
    }

    pub(crate) fn young(&self) -> f64 {
        match *self {
            Option2Evaluator::Bilinear { young, .. } | Option2Evaluator::Table { young, .. } | Option2Evaluator::RambergOsgood { young, .. } => young,
        }
    }
}

/// Validate `(plastic_strain, true_stress)` table pairs in SI for Option 2.
pub fn validate_table_points(points: &[(f64, f64)]) -> Result<(), &'static str> {
    let Some(&(e0, s0)) = points.first() else {
        return Err("plastic hardening table is empty");
    };
    if !e0.is_finite() || e0 != 0.0 {
        return Err("Option 2 requires a hardening table starting at plastic strain 0.0; use Option 1 or Ramberg-Osgood");
    }
    if !s0.is_finite() || s0 <= 0.0 {
        return Err("plastic hardening table contains non-finite, negative strain, or non-positive stress values");
    }
    for &(strain, stress) in points {
        if !strain.is_finite() || strain < 0.0 || !stress.is_finite() || stress <= 0.0 {
            return Err("plastic hardening table contains non-finite, negative strain, or non-positive stress values");
        }
    }
    for w in points.windows(2) {
        let (Some(&(ea, sa)), Some(&(eb, sb))) = (w.first(), w.get(1)) else {
            continue;
        };
        if eb <= ea {
            return Err("Option 2 requires strictly increasing plastic strains in hardening table");
        }
        if sb <= sa {
            return Err("Option 2 does not support softening or flat-plateau hardening tables; use Option 1 or Ramberg-Osgood");
        }
    }
    Ok(())
}

/// Evaluate API 579-1 / ASME FFS-1 Part 9 Option 1 or Option 2 allowable toughness ratio $K_{r,\text{allow}}(L_r)$.
pub fn evaluate_fad_curve(option: FadOption, lr: f64, lr_max_eff: f64, opt2: Option<&Option2Evaluator>) -> f64 {
    let sigma_ys = match opt2 {
        Some(Option2Evaluator::Bilinear { yield_stress, .. }) => *yield_stress,
        Some(Option2Evaluator::Table { points, .. }) => points.get(1).map_or(0.0, |p| p.1),
        Some(Option2Evaluator::RambergOsgood { sigma_ys, .. }) => *sigma_ys,
        None => 0.0,
    };
    evaluate_fad_curve_with_ys(option, lr, lr_max_eff, sigma_ys, opt2)
}

/// Evaluate Option 1 or Option 2 curve using explicit reference `sigma_ys`.
pub(crate) fn evaluate_fad_curve_with_ys(option: FadOption, lr: f64, lr_max_eff: f64, sigma_ys: f64, opt2: Option<&Option2Evaluator>) -> f64 {
    if !lr.is_finite() || !lr_max_eff.is_finite() || lr < 0.0 || lr_max_eff <= 0.0 || lr > lr_max_eff {
        return 0.0;
    }
    if lr == 0.0 {
        return 1.0;
    }
    match option {
        FadOption::Option1 => {
            let term1 = 1.0 - 0.14 * lr * lr;
            let lr2 = lr * lr;
            let lr6 = lr2 * lr2 * lr2;
            let term2 = 0.3 + 0.7 * libm::exp(-0.65 * lr6);
            let val = term1 * term2;
            if val.is_finite() { val.max(0.0) } else { 0.0 }
        }
        FadOption::Option2 => {
            let Some(eval) = opt2 else {
                return 0.0;
            };
            if !sigma_ys.is_finite() || sigma_ys <= 0.0 {
                return 0.0;
            }
            let e = eval.young();
            let sigma_ref = lr * sigma_ys;
            let eps_ref = eval.eps_ref(sigma_ref);
            if !eps_ref.is_finite() || eps_ref <= 0.0 {
                return 0.0;
            }
            let ratio = (e * eps_ref) / sigma_ref;
            let denom = ratio + (lr * lr * lr * sigma_ys) / (2.0 * e * eps_ref);
            if !denom.is_finite() || denom <= 0.0 {
                return 0.0;
            }
            let val = libm::pow(denom, -0.5);
            if val.is_finite() { val.max(0.0) } else { 0.0 }
        }
        FadOption::Option3 => 0.0,
    }
}

/// Build an Option 3 FAD envelope polyline anchored at `(0.0, 1.0)`, sorted by ascending `L_r`,
/// deduplicated at matching `L_r` by taking the minimum `K_{r,allow}`, and clipped at `effective_lr_max`.
pub fn build_option3_curve(raw_vertices: &[(f64, f64)], effective_lr_max: f64) -> Vec<[f64; 2]> {
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(raw_vertices.len() + 1);
    pts.push([0.0, 1.0]);
    for &(lr, kr) in raw_vertices {
        if lr.is_finite() && kr.is_finite() && lr >= 0.0 {
            pts.push([lr, kr.clamp(0.0, 1.0)]);
        }
    }
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));

    let mut dedup: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for pt in pts {
        if let Some(last) = dedup.last_mut()
            && (pt[0] - last[0]).abs() <= OPTION3_LR_DEDUP_TOL
        {
            last[1] = last[1].min(pt[1]);
        } else {
            dedup.push(pt);
        }
    }

    let mut clipped: Vec<[f64; 2]> = Vec::with_capacity(dedup.len() + 1);
    for pt in &dedup {
        if pt[0] <= effective_lr_max + OPTION3_LR_DEDUP_TOL {
            clipped.push([pt[0].min(effective_lr_max), pt[1]]);
        } else {
            if let Some(&prev) = clipped.last()
                && prev[0] < effective_lr_max
                && pt[0] > prev[0]
            {
                let t = (effective_lr_max - prev[0]) / (pt[0] - prev[0]);
                let kr_cut = prev[1] + t * (pt[1] - prev[1]);
                clipped.push([effective_lr_max, kr_cut.clamp(0.0, 1.0)]);
            }
            break;
        }
    }
    clipped
}

/// Evaluate piecewise-linear Option 3 `K_{r,allow}(L_r)` over an anchored sorted polyline.
pub(crate) fn eval_option3_curve(vertices: &[[f64; 2]], lr: f64, effective_lr_max: f64) -> f64 {
    if !lr.is_finite() || !effective_lr_max.is_finite() || lr < 0.0 || effective_lr_max <= 0.0 || lr > effective_lr_max {
        return 0.0;
    }
    if lr == 0.0 {
        return vertices.first().map_or(1.0, |v| v[1]);
    }
    for win in vertices.windows(2) {
        let (Some(&[x0, y0]), Some(&[x1, y1])) = (win.first(), win.get(1)) else {
            continue;
        };
        if lr <= x1 + OPTION3_LR_DEDUP_TOL {
            let span = x1 - x0;
            if span.abs() <= OPTION3_LR_DEDUP_TOL {
                return y1;
            }
            let t = ((lr - x0) / span).clamp(0.0, 1.0);
            return y0 + t * (y1 - y0);
        }
    }
    vertices.last().map_or(0.0, |v| v[1])
}

// API 579-1 / ASME FFS-1 (2021) Table 9.3: Plasticity Interaction Factor xi(L_r^P, X).
const XI_LR_AXIS: [f64; 31] = [
    0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6,
    1.7, 1.8, 1.9, 2.0,
];
const XI_X_AXIS: [f64; 19] = [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0];

#[rustfmt::skip]
#[allow(clippy::approx_constant)]
const XI_TABLE: [[f64; 19]; 31] = [
    [1.0, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000], // 0.0
    [1.0, 1.000, 1.000, 1.000, 1.000, 1.000, 1.001, 1.001, 1.002, 1.003, 1.011, 1.019, 1.023, 1.026, 1.028, 1.029, 1.030, 1.031, 1.032], // 0.01
    [1.0, 1.000, 1.000, 1.001, 1.001, 1.001, 1.002, 1.003, 1.004, 1.006, 1.019, 1.031, 1.038, 1.042, 1.044, 1.046, 1.048, 1.051, 1.047], // 0.02
    [1.0, 1.001, 1.001, 1.001, 1.001, 1.002, 1.003, 1.004, 1.006, 1.008, 1.026, 1.040, 1.048, 1.053, 1.056, 1.059, 1.060, 1.061, 1.062], // 0.03
    [1.0, 1.001, 1.001, 1.001, 1.002, 1.002, 1.004, 1.006, 1.008, 1.011, 1.031, 1.047, 1.056, 1.061, 1.065, 1.068, 1.071, 1.076, 1.081], // 0.04
    [1.0, 1.002, 1.002, 1.003, 1.003, 1.004, 1.006, 1.009, 1.012, 1.016, 1.039, 1.058, 1.068, 1.074, 1.078, 1.083, 1.087, 1.092, 1.099], // 0.06
    [1.0, 1.002, 1.003, 1.004, 1.004, 1.005, 1.008, 1.012, 1.016, 1.020, 1.045, 1.066, 1.077, 1.084, 1.088, 1.093, 1.098, 1.103, 1.112], // 0.08
    [1.0, 1.004, 1.004, 1.005, 1.006, 1.007, 1.011, 1.015, 1.020, 1.024, 1.050, 1.072, 1.084, 1.092, 1.097, 1.102, 1.108, 1.114, 1.122], // 0.1
    [1.0, 1.005, 1.006, 1.007, 1.008, 1.009, 1.013, 1.018, 1.023, 1.028, 1.054, 1.077, 1.090, 1.099, 1.104, 1.110, 1.116, 1.122, 1.132], // 0.12
    [1.0, 1.007, 1.008, 1.009, 1.010, 1.011, 1.016, 1.022, 1.027, 1.032, 1.057, 1.082, 1.096, 1.105, 1.111, 1.117, 1.123, 1.131, 1.142], // 0.14
    [1.0, 1.008, 1.010, 1.011, 1.012, 1.013, 1.019, 1.025, 1.031, 1.035, 1.060, 1.086, 1.101, 1.111, 1.117, 1.123, 1.130, 1.138, 1.149], // 0.16
    [1.0, 1.010, 1.012, 1.013, 1.014, 1.016, 1.022, 1.029, 1.034, 1.038, 1.063, 1.090, 1.106, 1.116, 1.124, 1.129, 1.137, 1.145, 1.158], // 0.18
    [1.0, 1.012, 1.014, 1.015, 1.017, 1.018, 1.026, 1.033, 1.038, 1.041, 1.066, 1.094, 1.110, 1.121, 1.128, 1.136, 1.144, 1.153, 1.166], // 0.2
    [1.0, 1.027, 1.029, 1.031, 1.033, 1.035, 1.045, 1.051, 1.054, 1.055, 1.080, 1.113, 1.133, 1.146, 1.155, 1.165, 1.175, 1.187, 1.205], // 0.3
    [1.0, 1.049, 1.052, 1.054, 1.057, 1.059, 1.068, 1.071, 1.071, 1.071, 1.099, 1.135, 1.157, 1.173, 1.184, 1.196, 1.209, 1.225, 1.248], // 0.4
    [1.0, 1.082, 1.085, 1.087, 1.089, 1.091, 1.096, 1.096, 1.095, 1.095, 1.126, 1.164, 1.187, 1.203, 1.215, 1.229, 1.246, 1.266, 1.292], // 0.5
    [1.0, 1.126, 1.128, 1.129, 1.130, 1.131, 1.131, 1.129, 1.128, 1.129, 1.161, 1.196, 1.218, 1.234, 1.248, 1.262, 1.284, 1.311, 1.337], // 0.6
    [1.0, 1.176, 1.175, 1.175, 1.175, 1.174, 1.171, 1.169, 1.168, 1.169, 1.195, 1.224, 1.242, 1.256, 1.269, 1.288, 1.314, 1.343, 1.365], // 0.7
    [1.0, 1.215, 1.214, 1.212, 1.211, 1.210, 1.204, 1.200, 1.198, 1.196, 1.210, 1.228, 1.241, 1.252, 1.267, 1.291, 1.316, 1.341, 1.355], // 0.8
    [1.0, 1.215, 1.212, 1.210, 1.208, 1.206, 1.198, 1.191, 1.185, 1.180, 1.178, 1.184, 1.190, 1.199, 1.218, 1.240, 1.259, 1.271, 1.272], // 0.9
    [1.0, 1.133, 1.130, 1.128, 1.125, 1.123, 1.112, 1.102, 1.094, 1.087, 1.070, 1.067, 1.069, 1.080, 1.098, 1.105, 1.104, 1.094, 1.073], // 1.0
    [1.0, 0.951, 0.948, 0.946, 0.943, 0.941, 0.930, 0.921, 0.912, 0.905, 0.884, 0.877, 0.882, 0.887, 0.879, 0.861, 0.842, 0.820, 0.801], // 1.1
    [1.0, 0.710, 0.708, 0.707, 0.705, 0.703, 0.695, 0.688, 0.682, 0.677, 0.661, 0.658, 0.649, 0.633, 0.613, 0.597, 0.583, 0.571, 0.561], // 1.2
    [1.0, 0.498, 0.497, 0.496, 0.495, 0.494, 0.490, 0.486, 0.483, 0.480, 0.471, 0.461, 0.449, 0.439, 0.426, 0.427, 0.420, 0.415, 0.413], // 1.3
    [1.0, 0.376, 0.375, 0.375, 0.375, 0.374, 0.373, 0.371, 0.370, 0.368, 0.363, 0.361, 0.359, 0.358, 0.357, 0.355, 0.354, 0.351, 0.351], // 1.4
    [1.0, 0.334, 0.334, 0.333, 0.333, 0.333, 0.332, 0.331, 0.331, 0.330, 0.330, 0.331, 0.332, 0.333, 0.332, 0.333, 0.331, 0.333, 0.331], // 1.5
    [1.0, 0.320, 0.319, 0.319, 0.319, 0.319, 0.318, 0.318, 0.317, 0.317, 0.317, 0.319, 0.320, 0.321, 0.320, 0.320, 0.322, 0.319, 0.319], // 1.6
    [1.0, 0.308, 0.308, 0.308, 0.308, 0.308, 0.307, 0.307, 0.306, 0.306, 0.306, 0.307, 0.308, 0.309, 0.309, 0.308, 0.309, 0.308, 0.308], // 1.7
    [1.0, 0.296, 0.296, 0.296, 0.296, 0.296, 0.295, 0.295, 0.294, 0.294, 0.294, 0.295, 0.296, 0.296, 0.295, 0.297, 0.295, 0.297, 0.292], // 1.8
    [1.0, 0.283, 0.283, 0.283, 0.283, 0.282, 0.282, 0.282, 0.281, 0.281, 0.281, 0.281, 0.282, 0.282, 0.284, 0.283, 0.281, 0.280, 0.280], // 1.9
    [1.0, 0.268, 0.268, 0.268, 0.268, 0.268, 0.267, 0.267, 0.267, 0.266, 0.266, 0.266, 0.266, 0.266, 0.262, 0.261, 0.256, 0.263, 0.266], // >=2.0
];

/// Bilinearly interpolate API 579-1 (2021) Table 9.3 $\xi(L_r^P, X_J)$.
pub fn table_9_3_xi(lr_p: f64, x_j: f64) -> f64 {
    if !lr_p.is_finite() || !x_j.is_finite() || lr_p <= 0.0 || x_j <= 0.0 {
        return 1.0;
    }
    let lr = lr_p.clamp(0.0, 2.0);
    let x = x_j.clamp(0.0, 5.0);

    let mut r0 = 0usize;
    let mut r1 = 30usize;
    for i in 0..30 {
        if lr <= XI_LR_AXIS[i + 1] {
            r0 = i;
            r1 = i + 1;
            break;
        }
    }
    let lr0 = XI_LR_AXIS[r0];
    let lr1 = XI_LR_AXIS[r1];
    let tr = if lr1 > lr0 { ((lr - lr0) / (lr1 - lr0)).clamp(0.0, 1.0) } else { 0.0 };

    let mut c0 = 0usize;
    let mut c1 = 18usize;
    for j in 0..18 {
        if x <= XI_X_AXIS[j + 1] {
            c0 = j;
            c1 = j + 1;
            break;
        }
    }
    let x0 = XI_X_AXIS[c0];
    let x1 = XI_X_AXIS[c1];
    let tx = if x1 > x0 { ((x - x0) / (x1 - x0)).clamp(0.0, 1.0) } else { 0.0 };

    let v00 = XI_TABLE[r0][c0];
    let v01 = XI_TABLE[r0][c1];
    let v10 = XI_TABLE[r1][c0];
    let v11 = XI_TABLE[r1][c1];
    let v0 = v00 + tx * (v01 - v00);
    let v1 = v10 + tx * (v11 - v10);
    v0 + tr * (v1 - v0)
}

/// Evaluate API 579-1 (2021) Sec. 9.4.3 plasticity interaction factor $\Phi(L_r^P, L_r^{SR})$.
/// When `flaw_size_m` is `Some(a)`, computes exact Para. 9.4.3.2 Step 10.1 Eq. (9.12)–(9.14) $\Phi_0$;
/// when `None`, falls back to the $1 / f_{\text{Opt1}}(L_r^{SR})$ surrogate.
pub(crate) fn sec_9_4_3_phi(lr_p: f64, lr_sr: f64, k_i_p: f64, k_i_sr: f64, sigma_ys: f64, flaw_size_m: Option<f64>, plane_strain: bool) -> f64 {
    const CUTOFF: f64 = 1e-9; // unit-factors: smooth threshold for L_r and L_r^SR
    if !k_i_sr.is_finite() || k_i_sr <= 0.0 {
        return 1.0;
    }
    let phi_0 = if let Some(a) = flaw_size_m {
        if a.is_finite() && a > 0.0 && sigma_ys.is_finite() && sigma_ys > 0.0 {
            let beta = if plane_strain { 6.0 } else { 2.0 };
            let r_ratio = k_i_sr / sigma_ys;
            let a_eff = a + (r_ratio * r_ratio) / (beta * core::f64::consts::PI);
            libm::sqrt(a_eff / a)
        } else {
            1.0
        }
    } else if !lr_sr.is_finite() || lr_sr < CUTOFF {
        1.0
    } else {
        let f_sr = evaluate_fad_curve_with_ys(FadOption::Option1, lr_sr, lr_sr.max(1.0), 1.0, None);
        if f_sr > 1e-6 { 1.0 / f_sr } else { 1.0e6 } // unit-factors: reciprocal floor for Option 1 FAD curve
    };
    if !lr_p.is_finite() || lr_p < CUTOFF || !k_i_p.is_finite() || k_i_p <= 0.0 {
        return phi_0;
    }
    let x_j = lr_p * (phi_0 * k_i_sr / k_i_p);
    phi_0 * table_9_3_xi(lr_p, x_j)
}
