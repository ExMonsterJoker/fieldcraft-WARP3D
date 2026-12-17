//! Pure-Rust, `wasm32`-clean API 579-1 / ASME FFS-1 (2021) Annex 9D weld residual stress kernel.
//!
//! All public inputs and outputs use strict SI units (`Pa`, `m`, `J/m`). Code-specified
//! thickness and heat-input thresholds (`mm`, `J/mm`, `J/mm^2`) are scaled internally.

use crate::report::FfsError;

const YIELD_ELEVATION_PA: f64 = 69.0e6;
const GIRTH_REVERSAL_THICKNESS_MM: f64 = 9.525;
const X_CLAMP_REL_TOL: f64 = 1.0e-4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeldMaterial {
    Ferritic,
    Austenitic,
}

/// Weld groove geometry metadata.
///
/// Per API 579-1 (2021) §9D.2.4, the Annex 9D bounding residual stress solutions
/// apply equally to single-V and double-V joints; this enum records joint metadata
/// without altering the bounding stress equations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrooveKind {
    SingleV,
    DoubleV,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeldSide {
    X0AtInner,
    X0AtOuter,
    X0AtBottom,
    X0AtTop,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum YieldInput {
    Actual(f64),
    MinimumSpecified(f64),
}

/// Heat-treatment state for API 579-1 (2021) Annex 9D evaluation.
///
/// Note: For ferritic steels, `Pwht` applies the §9D.4.1(a) uniform weld-zone
/// replacement (`0.3 * sigma_ys_r` parallel, `0.2 * sigma_ys_r` perpendicular)
/// without `y`-attenuation across `y_m`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeatTreatment {
    AsWelded,
    Pwht,
}

/// Welding processes defined in API 579-1 (2021) Table 9D.1M.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeldProcess {
    Smaw,
    Saw,
    Gtaw,
    Gmaw,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HeatInputSpec {
    ExplicitJPerM(f64),
    Table9D1MDefault { process: WeldProcess },
}

#[derive(Debug, Clone, PartialEq)]
pub enum WeldJoint {
    PipeGirth { inner_radius_m: f64, thickness_m: f64, weld_width_m: f64, groove: GrooveKind, weld_side: WeldSide, heat_input: HeatInputSpec },
    PipeSeam { inner_radius_m: f64, thickness_m: f64, weld_width_m: f64, groove: GrooveKind, weld_side: WeldSide },
    PlateButt { thickness_m: f64, weld_width_m: f64, groove: GrooveKind, weld_side: WeldSide },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalWeldStress {
    pub parallel_pa: f64,
    pub transverse_pa: f64,
    pub through_wall_pa: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Annex9dOutput {
    pub stress: LocalWeldStress,
    pub warnings: Vec<String>,
}

fn check_pos_finite(name: &'static str, v: f64) -> Result<f64, FfsError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(FfsError::param(name, format!("{name} must be a positive finite number, got {v}")));
    }
    Ok(v)
}

fn table_9d_1m_default_j_per_mm(process: WeldProcess, material: WeldMaterial) -> f64 {
    match (process, material) {
        (WeldProcess::Smaw, WeldMaterial::Ferritic) => 1130.0,
        (WeldProcess::Smaw, WeldMaterial::Austenitic) => 940.0,
        (WeldProcess::Saw, WeldMaterial::Ferritic) => 1220.0,
        (WeldProcess::Saw, WeldMaterial::Austenitic) => 1080.0,
        (WeldProcess::Gtaw, _) => 500.0,
        (WeldProcess::Gmaw, _) => 390.0,
    }
}

fn effective_yield_pa(yield_in: YieldInput) -> Result<f64, FfsError> {
    match yield_in {
        YieldInput::Actual(sy) => check_pos_finite("yield_strength_pa", sy),
        YieldInput::MinimumSpecified(sy) => Ok(check_pos_finite("yield_strength_pa", sy)? + YIELD_ELEVATION_PA),
    }
}

fn clamp_x_m(x_m: f64, t_m: f64) -> Result<f64, FfsError> {
    if !x_m.is_finite() {
        return Err(FfsError::param("x_m", "through-wall coordinate x_m must be finite"));
    }
    let tol = X_CLAMP_REL_TOL * t_m;
    if x_m < -tol || x_m > t_m + tol {
        return Err(FfsError::param("x_m", format!("through-wall coordinate x_m={x_m} lies outside [0, {t_m}] beyond tolerance {tol}")));
    }
    Ok(x_m.clamp(0.0, t_m))
}

fn eval_girth_transverse_pa(
    sigma_ys_r: f64,
    mean_radius_m: f64,
    t_m: f64,
    w_m: f64,
    x_m: f64,
    y_m: f64,
    material: WeldMaterial,
    heat_input: HeatInputSpec,
) -> Result<f64, FfsError> {
    let t_mm = t_m * 1000.0;
    let q_dot_j_per_mm = match heat_input {
        HeatInputSpec::ExplicitJPerM(q) => check_pos_finite("heat_input_j_per_m", q)? / 1000.0,
        HeatInputSpec::Table9D1MDefault { process } => table_9d_1m_default_j_per_mm(process, material),
    };
    let q_over_t = q_dot_j_per_mm / t_mm;
    let u = x_m / t_m;
    let u2 = u * u;
    let u3 = u2 * u;
    let u4 = u2 * u2;

    // API 579-1 (2021) §9D.5.1(b) Eqs. (9D.7)–(9D.9)
    let base = match material {
        WeldMaterial::Ferritic => {
            if q_over_t > 120.0 {
                sigma_ys_r * (1.00 - 0.22 * u - 3.06 * u2 + 1.88 * u3)
            } else if q_over_t > 50.0 {
                sigma_ys_r * (1.00 - 4.43 * u + 13.53 * u2 - 16.93 * u3 + 7.03 * u4)
            } else {
                sigma_ys_r * (1.00 - 6.80 * u + 24.30 * u2 - 28.68 * u3 + 11.18 * u4)
            }
        }
        WeldMaterial::Austenitic => {
            if q_over_t > 120.0 {
                sigma_ys_r * (1.00 - 0.22 * u - 3.06 * u2 + 1.88 * u3)
            } else {
                sigma_ys_r * (1.00 - 6.80 * u + 24.30 * u2 - 28.68 * u3 + 11.18 * u4)
            }
        }
    };

    // API 579-1 (2021) §9D.5.1(c) Eqs. (9D.10)–(9D.13), with mean radius r = r_i + t/2 (§9D.14 Nomenclature)
    let limit_m = 2.0 * libm::sqrt(mean_radius_m * t_m);
    if t_mm > GIRTH_REVERSAL_THICKNESS_MM {
        if limit_m <= w_m {
            return Err(FfsError::param(
                "weld_width_m",
                format!("degenerate girth-weld attenuation: 2*sqrt(r*t)={limit_m} <= 1.0*w ({w_m}) for t={t_mm} mm"),
            ));
        }
        if y_m <= w_m {
            Ok(base)
        } else if y_m >= limit_m {
            Ok(0.0)
        } else {
            Ok(base * (limit_m - y_m) / (limit_m - w_m))
        }
    } else {
        if limit_m <= 2.0 * w_m {
            return Err(FfsError::param(
                "weld_width_m",
                format!("degenerate girth-weld attenuation: 2*sqrt(r*t)={limit_m} <= 2.0*w ({}) for t={t_mm} mm", 2.0 * w_m),
            ));
        }
        if y_m <= w_m {
            Ok(base)
        } else if y_m <= 2.0 * w_m {
            let frac = (y_m - w_m) / w_m;
            Ok(base * (1.0 - 1.5 * frac))
        } else if y_m >= limit_m {
            Ok(0.0)
        } else {
            Ok(-0.5 * base * (limit_m - y_m) / (limit_m - 2.0 * w_m))
        }
    }
}

fn eval_girth_parallel_pa(sigma_ys_r: f64, t_m: f64, w_m: f64, x_m: f64, y_m: f64) -> f64 {
    // API 579-1 (2021) §9D.5.2 Eqs. (9D.14)–(9D.21)
    let t_mm = t_m * 1000.0;
    let sigma_o = sigma_ys_r;
    let sigma_i = if t_mm <= 15.0 {
        sigma_ys_r
    } else if t_mm <= 85.0 {
        sigma_ys_r * (1.0 - 0.0143 * (t_mm - 15.0))
    } else {
        0.0
    };
    let base = sigma_i + (sigma_o - sigma_i) * (x_m / t_m);
    if y_m <= w_m {
        base
    } else if y_m >= 1.5 * w_m {
        0.0
    } else {
        base * (1.5 * w_m - y_m) / (0.5 * w_m)
    }
}

fn eval_seam_or_plate_as_welded(sigma_ys_r: f64, t_m: f64, w_m: f64, x_m: f64, y_m: f64) -> LocalWeldStress {
    // API 579-1 (2021) §9D.6.1–9D.6.2 Eqs. (9D.22)–(9D.27)
    let u = x_m / t_m;
    let u2 = u * u;
    let u3 = u2 * u;
    let base_t = sigma_ys_r * (1.230 - 9.269 * u + 17.641 * u2 - 8.660 * u3);
    let transverse_pa = if y_m <= w_m {
        base_t
    } else if y_m >= 2.0 * w_m {
        0.0
    } else {
        base_t * (2.0 * w_m - y_m) / w_m
    };

    let parallel_pa = if y_m <= w_m {
        sigma_ys_r
    } else if y_m >= 1.5 * w_m {
        0.0
    } else {
        sigma_ys_r * (1.5 * w_m - y_m) / (0.5 * w_m)
    };

    LocalWeldStress { parallel_pa, transverse_pa, through_wall_pa: 0.0 }
}

/// Evaluate API 579-1 / ASME FFS-1 (2021) Annex 9D local weld residual stress `[parallel, transverse, through_wall]` in Pa.
///
/// `x_m` is measured from the `x=0` surface defined by `weld_side` (opposite the widest groove / last pass).
/// `y_m` is the non-negative surface distance from the weld centerline.
pub fn evaluate_annex9d(
    joint: &WeldJoint,
    material: WeldMaterial,
    yield_in: YieldInput,
    heat_treatment: HeatTreatment,
    x_m: f64,
    y_m: f64,
) -> Result<Annex9dOutput, FfsError> {
    if !y_m.is_finite() || y_m < 0.0 {
        return Err(FfsError::param("y_m", format!("weld centerline distance y_m must be finite and >= 0, got {y_m}")));
    }
    let sigma_ys_r = effective_yield_pa(yield_in)?;

    if material == WeldMaterial::Austenitic && heat_treatment == HeatTreatment::Pwht {
        return Err(FfsError::param(
            "heat_treatment",
            "PWHT residual stress reductions (API 579-1 §9D.4.1) do not apply to austenitic stainless steels",
        ));
    }

    let (t_m, w_m, mean_radius_m_opt, heat_input_opt) = match joint {
        WeldJoint::PipeGirth { inner_radius_m, thickness_m, weld_width_m, weld_side, heat_input, .. } => {
            if !matches!(weld_side, WeldSide::X0AtInner | WeldSide::X0AtOuter) {
                return Err(FfsError::param("weld_side", "pipe_girth requires x0_at_inner or x0_at_outer"));
            }
            let t_m = check_pos_finite("thickness_m", *thickness_m)?;
            let w_m = check_pos_finite("weld_width_m", *weld_width_m)?;
            let r_i = check_pos_finite("inner_radius_m", *inner_radius_m)?;
            let mean_radius_m = r_i + 0.5 * t_m;
            (t_m, w_m, Some(mean_radius_m), Some(*heat_input))
        }
        WeldJoint::PipeSeam { inner_radius_m, thickness_m, weld_width_m, weld_side, .. } => {
            if !matches!(weld_side, WeldSide::X0AtInner | WeldSide::X0AtOuter) {
                return Err(FfsError::param("weld_side", "pipe_seam requires x0_at_inner or x0_at_outer"));
            }
            let _ = check_pos_finite("inner_radius_m", *inner_radius_m)?;
            (check_pos_finite("thickness_m", *thickness_m)?, check_pos_finite("weld_width_m", *weld_width_m)?, None, None)
        }
        WeldJoint::PlateButt { thickness_m, weld_width_m, weld_side, .. } => {
            if !matches!(weld_side, WeldSide::X0AtBottom | WeldSide::X0AtTop) {
                return Err(FfsError::param("weld_side", "plate_butt requires x0_at_bottom or x0_at_top"));
            }
            (check_pos_finite("thickness_m", *thickness_m)?, check_pos_finite("weld_width_m", *weld_width_m)?, None, None)
        }
    };

    let x_clamped = clamp_x_m(x_m, t_m)?;

    let stress = match heat_treatment {
        HeatTreatment::Pwht => LocalWeldStress {
            // API 579-1 (2021) §9D.4.1(a) Eqs. (9D.3)–(9D.4): uniform weld-zone replacement without y-attenuation.
            parallel_pa: 0.3 * sigma_ys_r,
            transverse_pa: 0.2 * sigma_ys_r,
            through_wall_pa: 0.0,
        },
        HeatTreatment::AsWelded => match (mean_radius_m_opt, heat_input_opt) {
            (Some(mean_radius_m), Some(heat_input)) => LocalWeldStress {
                parallel_pa: eval_girth_parallel_pa(sigma_ys_r, t_m, w_m, x_clamped, y_m),
                transverse_pa: eval_girth_transverse_pa(sigma_ys_r, mean_radius_m, t_m, w_m, x_clamped, y_m, material, heat_input)?,
                through_wall_pa: 0.0,
            },
            _ => eval_seam_or_plate_as_welded(sigma_ys_r, t_m, w_m, x_clamped, y_m),
        },
    };

    Ok(Annex9dOutput { stress, warnings: Vec::new() })
}
