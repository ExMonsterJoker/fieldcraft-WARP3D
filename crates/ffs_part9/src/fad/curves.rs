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
