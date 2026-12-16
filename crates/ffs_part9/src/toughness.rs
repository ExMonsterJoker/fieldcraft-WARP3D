//! Fracture toughness input, API 579-1 (2021) Annex 9F Master Curve / CVN / UCS-66 models,
//! Annex 9H $T$-stress constraint shifting, and upper-shelf caps (strictly SI units).

use serde::{Deserialize, Serialize};

use crate::report::FfsError;

const KELVIN_OFFSET: f64 = 273.15; // unit-factors: API 579-1 Annex 9F empirical equation uses °C
const BELOW_73K_THRESHOLD: f64 = 73.15;
const DEFAULT_TOUGHNESS_PROB: f64 = 0.05;
const DEFAULT_B_EFF_M: f64 = 0.025;
const FULL_SIZE_CVN_WIDTH_M: f64 = 0.010;
const MASTER_CURVE_LOWER_SHELF_PA_SQRT_M: f64 = 20.0e6;
const DEFAULT_UPPER_SHELF_CAP_PA_SQRT_M: f64 = 220.0e6;
const ANNEX_9H_SLOPE_PA_PER_K: f64 = 10.0e6;
const MPA_SCALE: f64 = 1.0e6; // unit-factors: API 579-1 Annex 9F empirical equations take MPa
const KJ_M2_TO_J_M2: f64 = 1.0e3; // unit-factors: API 579-1 Eq. (9F.86)/(9F.88) J_1mm output is in kJ/m^2

fn default_true() -> bool {
    true
}

#[inline]
pub(crate) fn k_to_c(t_k: f64) -> f64 {
    t_k - KELVIN_OFFSET
}

#[inline]
pub(crate) fn c_to_k(t_c: f64) -> f64 {
    t_c + KELVIN_OFFSET
}

pub(crate) fn validate_temp_k(t_k: f64, path: &'static str, below_73k: &mut bool) -> Result<(), FfsError> {
    if !t_k.is_finite() || t_k <= 0.0 {
        return Err(FfsError::param(path, "temperature must be a positive finite Kelvin value (> 0 K)"));
    }
    if t_k < BELOW_73K_THRESHOLD {
        *below_73k = true;
    }
    Ok(())
}

/// ASME Section VIII-1 UCS-66 impact-test exemption curve group (API 579-1 Para. 9F.4.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ucs66Curve {
    A,
    B,
    C,
    D,
}

/// Upper-shelf fracture toughness cap per API 579-1 (2021) Para. 9F.4.4.2.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UpperShelfCap {
    Fixed {
        #[serde(rename = "k_max")]
        k_max_pa_sqrt_m: f64,
    },
    WallinJ1mm {
        #[serde(rename = "use_energy")]
        use_energy_j: f64,
        #[serde(default = "default_true")]
        lower_bound_5pct: bool,
    },
}

/// Crack-tip constraint adjustment model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ConstraintConfig {
    Api579Annex9H {
        #[serde(default, rename = "delta_t0_min")]
        delta_t0_min_k: Option<f64>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToughnessInput {
    KMat {
        value: f64,
    },
    JIc {
        value: f64,
        #[serde(default = "default_true")]
        plane_strain: bool,
    },
    AsmeExemption {
        curve: Ucs66Curve,
        #[serde(default)]
        low_sulfur: bool,
        #[serde(default, rename = "assessment_temp")]
        assessment_temp_k: Option<f64>,
        #[serde(default, rename = "toughness_prob")]
        prob: Option<f64>,
        #[serde(default, rename = "b_eff")]
        b_eff_m: Option<f64>,
    },
    CvnOptionB {
        #[serde(rename = "cvn")]
        cvn_j: f64,
        #[serde(rename = "test_temp")]
        test_temp_k: f64,
        #[serde(default, rename = "cvn_sigma_ys")]
        sigma_ys_pa: Option<f64>,
        #[serde(default, rename = "specimen_width")]
        specimen_width_m: Option<f64>,
        #[serde(default, rename = "assessment_temp")]
        assessment_temp_k: Option<f64>,
        #[serde(default, rename = "toughness_prob")]
        prob: Option<f64>,
        #[serde(default, rename = "b_eff")]
        b_eff_m: Option<f64>,
    },
    CvnOptionC {
        #[serde(rename = "t_28j")]
        t_28j_k: f64,
        #[serde(default, rename = "cv_us")]
        cv_us_j: Option<f64>,
        #[serde(default, rename = "assessment_temp")]
        assessment_temp_k: Option<f64>,
        #[serde(default, rename = "toughness_prob")]
        prob: Option<f64>,
        #[serde(default, rename = "b_eff")]
        b_eff_m: Option<f64>,
    },
    MasterCurve {
        #[serde(rename = "t_0")]
        t0_k: f64,
        #[serde(default, rename = "assessment_temp")]
        assessment_temp_k: Option<f64>,
        #[serde(default, rename = "toughness_prob")]
        prob: Option<f64>,
        #[serde(default, rename = "b_eff")]
        b_eff_m: Option<f64>,
    },
}

impl ToughnessInput {
    pub(crate) fn is_annex_9f(&self) -> bool {
        !matches!(self, ToughnessInput::KMat { .. } | ToughnessInput::JIc { .. })
    }

    pub fn assessment_temp_k(&self) -> Option<f64> {
        match self {
            Self::KMat { .. } | Self::JIc { .. } => None,
            Self::AsmeExemption { assessment_temp_k, .. }
            | Self::CvnOptionB { assessment_temp_k, .. }
            | Self::CvnOptionC { assessment_temp_k, .. }
            | Self::MasterCurve { assessment_temp_k, .. } => *assessment_temp_k,
        }
    }

    pub fn with_assessment_temp_k(self, temp_k: f64) -> Self {
        match self {
            Self::AsmeExemption { curve, low_sulfur, prob, b_eff_m, .. } => {
                Self::AsmeExemption { curve, low_sulfur, assessment_temp_k: Some(temp_k), prob, b_eff_m }
            }
            Self::CvnOptionB { cvn_j, test_temp_k, sigma_ys_pa, specimen_width_m, prob, b_eff_m, .. } => {
                Self::CvnOptionB { cvn_j, test_temp_k, sigma_ys_pa, specimen_width_m, assessment_temp_k: Some(temp_k), prob, b_eff_m }
            }
            Self::CvnOptionC { t_28j_k, cv_us_j, prob, b_eff_m, .. } => {
                Self::CvnOptionC { t_28j_k, cv_us_j, assessment_temp_k: Some(temp_k), prob, b_eff_m }
            }
            Self::MasterCurve { t0_k, prob, b_eff_m, .. } => {
                Self::MasterCurve { t0_k, assessment_temp_k: Some(temp_k), prob, b_eff_m }
            }
            other => other,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedToughness {
    pub k_mat: f64,
    pub k_mat_uncapped: Option<f64>,
    pub j_mat: Option<f64>,
    pub toughness_is_estimated: bool,
    pub e_eff_toughness: f64,
    pub delta_t0_k: Option<f64>,
    pub below_73k: bool,
    pub outside_e1921_window: bool,
    pub cvn_below_13_5j: bool,
    pub cvn_us_above_200j: bool,
}

fn validate_prob_and_beff(prob: Option<f64>, b_eff_m: Option<f64>) -> Result<(f64, f64), FfsError> {
    let p = prob.unwrap_or(DEFAULT_TOUGHNESS_PROB);
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(FfsError::param("fad/toughness_prob", "`toughness_prob` must be a finite number strictly in (0, 1)"));
    }
    let b = b_eff_m.unwrap_or(DEFAULT_B_EFF_M);
    if !b.is_finite() || b <= 0.0 {
        return Err(FfsError::param("fad/b_eff", "`b_eff` must be a positive finite length in meters"));
    }
    Ok((p, b))
}

fn ucs66_c_t0_celsius(curve: Ucs66Curve, low_sulfur: bool) -> f64 {
    if low_sulfur {
        match curve {
            Ucs66Curve::A => -18.9,
            Ucs66Curve::B => -40.1,
            Ucs66Curve::C => -61.2,
            Ucs66Curve::D => -75.6,
        }
    } else {
        match curve {
            Ucs66Curve::A => -14.8,
            Ucs66Curve::B => -36.0,
            Ucs66Curve::C => -57.1,
            Ucs66Curve::D => -71.4,
        }
    }
}

/// Evaluate Master Curve $K_{Jc}$ (Pa·√m) per API 579-1 (2021) Eq. (9F.84) with 20 MPa·√m floor.
pub(crate) fn master_curve_k_jc(t_k: f64, t0_k: f64, prob: f64, b_eff_m: f64) -> (f64, bool) {
    let dt = k_to_c(t_k) - k_to_c(t0_k);
    let outside = !(-50.0..=50.0).contains(&dt);
    let k_0_25_mpa = 31.0 + 77.0 * libm::exp(0.0190 * dt);
    let size_factor = libm::pow(DEFAULT_B_EFF_M / b_eff_m, 0.25);
    let prob_factor = libm::pow(-libm::log(1.0 - prob), 0.25);
    let k_jc_mpa = 20.0 + (k_0_25_mpa - 20.0) * size_factor * prob_factor;
    let k_jc = (k_jc_mpa * MPA_SCALE).max(MASTER_CURVE_LOWER_SHELF_PA_SQRT_M);
    (k_jc, outside)
}

/// Compute Annex 9H $\Delta T_0$ (K) from effective $T_{11}$ (Pa) per Eq. (9H.8)–(9H.9).
pub(crate) fn annex_9h_delta_t0(t_11_eff_pa: f64, delta_t0_min_k: Option<f64>) -> f64 {
    let raw = if t_11_eff_pa < 0.0 { t_11_eff_pa / ANNEX_9H_SLOPE_PA_PER_K } else { 0.0 };
    if let Some(min_dt) = delta_t0_min_k { raw.max(min_dt) } else { raw }
}

/// Validate static parameters on `ToughnessInput`, `UpperShelfCap`, and `ConstraintConfig`.
pub(crate) fn validate_toughness_static(
    toughness: ToughnessInput,
    upper_shelf_cap: Option<UpperShelfCap>,
    constraint: Option<ConstraintConfig>,
) -> Result<(), FfsError> {
    if !toughness.is_annex_9f() {
        if upper_shelf_cap.is_some() {
            return Err(FfsError::param("fad/upper_shelf_cap", "`upper_shelf_cap` is only supported with Annex 9F toughness models"));
        }
        if constraint.is_some() {
            return Err(FfsError::param("fad/constraint", "`constraint` is only supported with Annex 9F toughness models"));
        }
    }

    if let Some(cap) = upper_shelf_cap {
        match cap {
            UpperShelfCap::Fixed { k_max_pa_sqrt_m } => {
                if !k_max_pa_sqrt_m.is_finite() || k_max_pa_sqrt_m <= 0.0 {
                    return Err(FfsError::param("fad/upper_shelf_cap/k_max", "`k_max` must be a positive finite number"));
                }
            }
            UpperShelfCap::WallinJ1mm { use_energy_j, .. } => {
                if !use_energy_j.is_finite() || use_energy_j <= 0.0 {
                    return Err(FfsError::param("fad/upper_shelf_cap/use_energy", "`use_energy` must be a positive finite number"));
                }
            }
        }
    }

    if let Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k }) = constraint
        && let Some(min_dt) = delta_t0_min_k
        && (!min_dt.is_finite() || min_dt > 0.0)
    {
        return Err(FfsError::param("fad/constraint/delta_t0_min", "`delta_t0_min` must be a finite number <= 0.0 K"));
    }

    let mut dummy_below_73k = false;
    match toughness {
        ToughnessInput::KMat { value } => {
            if !value.is_finite() || value <= 0.0 {
                return Err(FfsError::param("fad/k_mat", "`k_mat` must be a positive finite number"));
            }
        }
        ToughnessInput::JIc { value, .. } => {
            if !value.is_finite() || value <= 0.0 {
                return Err(FfsError::param("fad/j_ic", "`j_ic` must be a positive finite number"));
            }
        }
        ToughnessInput::AsmeExemption { assessment_temp_k, prob, b_eff_m, .. } => {
            if let Some(t) = assessment_temp_k {
                validate_temp_k(t, "fad/assessment_temp", &mut dummy_below_73k)?;
            }
            validate_prob_and_beff(prob, b_eff_m)?;
        }
        ToughnessInput::CvnOptionB { cvn_j, test_temp_k, sigma_ys_pa, specimen_width_m, assessment_temp_k, prob, b_eff_m } => {
            if !cvn_j.is_finite() || cvn_j <= 0.0 {
                return Err(FfsError::param("fad/cvn", "`cvn` must be a positive finite energy in Joules"));
            }
            if let Some(UpperShelfCap::WallinJ1mm { use_energy_j, .. }) = upper_shelf_cap
                && (!use_energy_j.is_finite() || use_energy_j <= 28.0)
            {
                return Err(FfsError::param("fad/cv_us", "`use_energy` must be > 28.0 J for `cvn_option_b`"));
            }
            validate_temp_k(test_temp_k, "fad/test_temp", &mut dummy_below_73k)?;
            if let Some(t) = assessment_temp_k {
                validate_temp_k(t, "fad/assessment_temp", &mut dummy_below_73k)?;
            }
            if let Some(ys) = sigma_ys_pa
                && (!ys.is_finite() || ys <= 0.0)
            {
                return Err(FfsError::param("fad/cvn_sigma_ys", "`cvn_sigma_ys` must be a positive finite stress"));
            }
            if let Some(w) = specimen_width_m
                && (!w.is_finite() || w <= 0.0 || w > FULL_SIZE_CVN_WIDTH_M)
            {
                return Err(FfsError::param("fad/specimen_width", "`specimen_width` must be a finite length in (0, 0.010] m"));
            }
            validate_prob_and_beff(prob, b_eff_m)?;
        }
        ToughnessInput::CvnOptionC { t_28j_k, cv_us_j, assessment_temp_k, prob, b_eff_m } => {
            validate_temp_k(t_28j_k, "fad/t_28j", &mut dummy_below_73k)?;
            if let Some(t) = assessment_temp_k {
                validate_temp_k(t, "fad/assessment_temp", &mut dummy_below_73k)?;
            }
            if let Some(cv) = cv_us_j {
                if !cv.is_finite() || cv <= 0.0 {
                    return Err(FfsError::param("fad/cv_us", "`cv_us` must be a positive finite energy in Joules"));
                }
            } else if !matches!(upper_shelf_cap, Some(UpperShelfCap::WallinJ1mm { .. })) {
                return Err(FfsError::param("fad/cv_us", "`cv_us` is required for `cvn_option_c` unless `upper_shelf_cap` is `wallin_j1mm`"));
            }
            validate_prob_and_beff(prob, b_eff_m)?;
        }
        ToughnessInput::MasterCurve { t0_k, assessment_temp_k, prob, b_eff_m } => {
            validate_temp_k(t0_k, "fad/t_0", &mut dummy_below_73k)?;
            if let Some(t) = assessment_temp_k {
                validate_temp_k(t, "fad/assessment_temp", &mut dummy_below_73k)?;
            }
            validate_prob_and_beff(prob, b_eff_m)?;
        }
    }
    Ok(())
}

/// Resolve base $T_0$ (K) and assessment parameters for Annex 9F models.
pub(crate) fn resolve_annex_9f_t0_k(
    toughness: ToughnessInput,
    upper_shelf_cap: Option<UpperShelfCap>,
    sigma_ys_pa: f64,
    below_73k: &mut bool,
    cvn_below_13_5j: &mut bool,
    cvn_us_above_200j: &mut bool,
) -> Result<(f64, f64, f64, f64, bool), FfsError> {
    let fallback_cv_us = match upper_shelf_cap {
        Some(UpperShelfCap::WallinJ1mm { use_energy_j, .. }) => Some(use_energy_j),
        _ => None,
    };
    match toughness {
        ToughnessInput::AsmeExemption { curve, low_sulfur, assessment_temp_k, prob, b_eff_m } => {
            let assessment_temp_k = assessment_temp_k.ok_or_else(|| {
                FfsError::param("fad/assessment_temp", "`assessment_temp` is required when `temp_source` is `scalar`")
            })?;
            validate_temp_k(assessment_temp_k, "fad/assessment_temp", below_73k)?;
            let (p, b) = validate_prob_and_beff(prob, b_eff_m)?;
            let c_t0_c = ucs66_c_t0_celsius(curve, low_sulfur);
            let ys_mpa = sigma_ys_pa / MPA_SCALE;
            let t0_c = if low_sulfur { c_t0_c + 0.0958 * ys_mpa } else { c_t0_c + 0.1021 * ys_mpa };
            Ok((c_to_k(t0_c), assessment_temp_k, p, b, true))
        }
        ToughnessInput::CvnOptionB { cvn_j, test_temp_k, sigma_ys_pa: cvn_ys, specimen_width_m, assessment_temp_k, prob, b_eff_m } => {
            let assessment_temp_k = assessment_temp_k.ok_or_else(|| {
                FfsError::param("fad/assessment_temp", "`assessment_temp` is required when `temp_source` is `scalar`")
            })?;
            validate_temp_k(test_temp_k, "fad/test_temp", below_73k)?;
            validate_temp_k(assessment_temp_k, "fad/assessment_temp", below_73k)?;
            let (p, b) = validate_prob_and_beff(prob, b_eff_m)?;
            let ys_mpa = cvn_ys.unwrap_or(sigma_ys_pa) / MPA_SCALE;
            let width_m = specimen_width_m.unwrap_or(FULL_SIZE_CVN_WIDTH_M);
            // Eq. (9F.13): correct subsize CVN energy to full-size 10 mm specimen.
            let cv_full = cvn_j * (FULL_SIZE_CVN_WIDTH_M / width_m);
            // Eq. (9F.60): lower-shelf CVN energy.
            let cv_ls = 2.50 + libm::pow(ys_mpa / 460.0, 2.0);
            // Eq. (9F.66) fallback (100 J) when no upper-shelf energy is supplied.
            let cv_us = fallback_cv_us.unwrap_or(100.0);
            if !cv_us.is_finite() || cv_us <= 28.0 {
                return Err(FfsError::param("fad/cv_us", "`cv_us` must be > 28.0 J for `cvn_option_b`"));
            }
            if cv_full <= cv_ls {
                return Err(FfsError::param("fad/cvn", "full-size CVN energy must exceed lower-shelf energy C_{V-LS}"));
            }
            if cv_full < 13.5 {
                *cvn_below_13_5j = true;
            }
            if cv_us > 200.0 {
                *cvn_us_above_200j = true;
            }
            // Eq. (9F.68): hyperbolic tangent width parameter C (°C).
            let c_param = 34.0 + ys_mpa / 35.1 - cv_us / 14.3;
            let t_cv_c = k_to_c(test_temp_k);
            // Eq. (9F.70) or Eq. (9F.72) when C_V >= C_{V-US}.
            let t_28j_c = if cv_full < cv_us {
                let beta = if cv_full >= 28.0 { 0.25 } else { 1.0 };
                let num = (cv_full - cv_ls) * (cv_us - 28.0);
                let den = (28.0 - cv_ls) * (cv_us - cv_full);
                t_cv_c - beta * c_param * libm::log(num / den)
            } else {
                t_cv_c - (c_param / 4.0) * libm::log(19.0 * (cv_us - 28.0) / 28.0)
            };
            // Eq. (9F.74): Level 2 Delta T_0 = +18 °C.
            let t0_c = t_28j_c - 79.0 + ys_mpa / 9.0 - cv_us / 59.0 + 18.0;
            Ok((c_to_k(t0_c), assessment_temp_k, p, b, true))
        }
        ToughnessInput::CvnOptionC { t_28j_k, cv_us_j, assessment_temp_k, prob, b_eff_m } => {
            let assessment_temp_k = assessment_temp_k.ok_or_else(|| {
                FfsError::param("fad/assessment_temp", "`assessment_temp` is required when `temp_source` is `scalar`")
            })?;
            validate_temp_k(t_28j_k, "fad/t_28j", below_73k)?;
            validate_temp_k(assessment_temp_k, "fad/assessment_temp", below_73k)?;
            let (p, b) = validate_prob_and_beff(prob, b_eff_m)?;
            let cv_us = cv_us_j
                .or(fallback_cv_us)
                .ok_or_else(|| FfsError::param("fad/cv_us", "`cv_us` is required for `cvn_option_c` unless `upper_shelf_cap` is `wallin_j1mm`"))?;
            if cv_us > 200.0 {
                *cvn_us_above_200j = true;
            }
            let ys_mpa = sigma_ys_pa / MPA_SCALE;
            let t_28j_c = k_to_c(t_28j_k);
            // Eq. (9F.74): Level 2 Delta T_0 = +18 °C.
            let t0_c = t_28j_c - 79.0 + ys_mpa / 9.0 - cv_us / 59.0 + 18.0;
            Ok((c_to_k(t0_c), assessment_temp_k, p, b, true))
        }
        ToughnessInput::MasterCurve { t0_k, assessment_temp_k, prob, b_eff_m } => {
            let assessment_temp_k = assessment_temp_k.ok_or_else(|| {
                FfsError::param("fad/assessment_temp", "`assessment_temp` is required when `temp_source` is `scalar`")
            })?;
            validate_temp_k(t0_k, "fad/t_0", below_73k)?;
            validate_temp_k(assessment_temp_k, "fad/assessment_temp", below_73k)?;
            let (p, b) = validate_prob_and_beff(prob, b_eff_m)?;
            Ok((t0_k, assessment_temp_k, p, b, false))
        }
        ToughnessInput::KMat { .. } | ToughnessInput::JIc { .. } => {
            Err(FfsError::other("internal error: non-Annex 9F toughness passed to resolve_annex_9f_t0_k"))
        }
    }
}

/// Apply API 579-1 Para. 9F.4.4.2 upper-shelf cap to an Annex 9F transition $K_{Jc}$ (Pa·√m).
pub(crate) fn apply_upper_shelf_cap(k_jc: f64, upper_shelf_cap: Option<UpperShelfCap>, e_prime: f64) -> (f64, Option<f64>) {
    let k_max = match upper_shelf_cap {
        None => DEFAULT_UPPER_SHELF_CAP_PA_SQRT_M,
        Some(UpperShelfCap::Fixed { k_max_pa_sqrt_m }) => k_max_pa_sqrt_m,
        Some(UpperShelfCap::WallinJ1mm { use_energy_j, lower_bound_5pct }) => {
            // Eq. (9F.86) median (0.74) or Eq. (9F.88) 5% lower-bound (0.53) in kJ/m^2.
            let coeff = if lower_bound_5pct { 0.53 } else { 0.74 };
            let j_1mm = coeff * libm::pow(use_energy_j, 1.28) * KJ_M2_TO_J_M2;
            // Eq. (9F.90): K_mat-US = sqrt(0.7 * J_1mm * E / (1 - nu^2))
            libm::sqrt(0.7 * j_1mm * e_prime)
        }
    };
    if k_jc > k_max { (k_max, Some(k_jc)) } else { (k_jc, None) }
}

/// Resolve `(k_mat, j_mat, toughness_is_estimated, e_eff_toughness)` and provenance in SI units.
pub(crate) fn resolve_toughness_full(
    toughness: ToughnessInput,
    upper_shelf_cap: Option<UpperShelfCap>,
    delta_t0_k: Option<f64>,
    young: f64,
    poisson: f64,
    sigma_ys_pa: f64,
) -> Result<ResolvedToughness, FfsError> {
    let e_prime = young / (1.0 - poisson * poisson);
    let e_eff_toughness = match toughness {
        ToughnessInput::JIc { plane_strain: false, .. } => young,
        _ => e_prime,
    };
    match toughness {
        ToughnessInput::KMat { value } => {
            if !value.is_finite() || value <= 0.0 {
                return Err(FfsError::param("fad/k_mat", "`k_mat` must be a positive finite number"));
            }
            Ok(ResolvedToughness {
                k_mat: value,
                k_mat_uncapped: None,
                j_mat: Some(value * value / e_prime),
                toughness_is_estimated: false,
                e_eff_toughness,
                delta_t0_k: None,
                below_73k: false,
                outside_e1921_window: false,
                cvn_below_13_5j: false,
                cvn_us_above_200j: false,
            })
        }
        ToughnessInput::JIc { value, .. } => {
            if !value.is_finite() || value <= 0.0 {
                return Err(FfsError::param("fad/j_ic", "`j_ic` must be a positive finite number"));
            }
            Ok(ResolvedToughness {
                k_mat: libm::sqrt(value * e_eff_toughness),
                k_mat_uncapped: None,
                j_mat: Some(value),
                toughness_is_estimated: false,
                e_eff_toughness,
                delta_t0_k: None,
                below_73k: false,
                outside_e1921_window: false,
                cvn_below_13_5j: false,
                cvn_us_above_200j: false,
            })
        }
        _ => {
            let mut below_73k = false;
            let mut cvn_below_13_5j = false;
            let mut cvn_us_above_200j = false;
            let (base_t0_k, t_assess_k, prob, b_eff_m, estimated) =
                resolve_annex_9f_t0_k(toughness, upper_shelf_cap, sigma_ys_pa, &mut below_73k, &mut cvn_below_13_5j, &mut cvn_us_above_200j)?;
            let shifted_t0_k = base_t0_k + delta_t0_k.unwrap_or(0.0);
            let (k_jc, outside_e1921_window) = master_curve_k_jc(t_assess_k, shifted_t0_k, prob, b_eff_m);
            let (k_mat, k_mat_uncapped) = apply_upper_shelf_cap(k_jc, upper_shelf_cap, e_prime);
            Ok(ResolvedToughness {
                k_mat,
                k_mat_uncapped,
                j_mat: Some(k_mat * k_mat / e_prime),
                toughness_is_estimated: estimated,
                e_eff_toughness,
                delta_t0_k,
                below_73k,
                outside_e1921_window,
                cvn_below_13_5j,
                cvn_us_above_200j,
            })
        }
    }
}
