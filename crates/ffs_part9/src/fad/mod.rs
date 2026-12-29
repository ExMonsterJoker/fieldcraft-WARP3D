//! API 579-1 / ASME FFS-1 Part 9 Failure Assessment Diagram (FAD) evaluation.

pub mod curves;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::fad::curves::{
    FAD_CURVE_POINTS, Option2Evaluator, build_option3_curve, eval_option3_curve, evaluate_fad_curve_with_ys, sec_9_4_3_phi, validate_table_points,
};
use crate::input::{
    DrivingForceSeries, ElasticPairing, IncrementSample, KinematicsMode, MIN_J_DENOM, MaterialInput, RingExclusion, StressStrainCurve,
};
use crate::profile::{PreparedStation, StationProfile, build_station_profiles};
use crate::report::{DiagnosticSeverity, FfsDiagnostic, FfsError, MAX_SAMPLE_IDS, push_diag, sample_ids, sample_ids_with_extra};
use crate::toughness::{
    ConstraintConfig, ResolvedToughness, ToughnessInput, UpperShelfCap, annex_9h_delta_t0, resolve_toughness_full, validate_toughness_static,
};

const ACCEPT_TOL: f64 = 1e-12; // unit-factors: dimensionless FAD acceptance tolerance
const OPTION3_JE_EXCEEDS_JEP_WARN: f64 = 1.02;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FadOption {
    #[default]
    Option1,
    Option2,
    Option3,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum Option2Curve {
    /// Derive true stress-strain curve from crack-zone solid material (`MaterialInput::model_curve`).
    #[default]
    ModelMaterial,
    /// Ramberg-Osgood: eps = sigma/E + alpha * (sigma_ys/E) * (sigma/sigma_ys)^n.
    RambergOsgood { alpha: f64, n: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReactionComponent {
    X,
    Y,
    Z,
    #[default]
    Magnitude,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
#[non_exhaustive]
pub enum LrInput {
    ReferenceStress { sigma_ref_full: f64 },
    DirectLoadRatio { l_r_full: f64 },
    ReactionRatio { bc_set: String, component: ReactionComponent, limit_load: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KrSource {
    #[default]
    Auto,
    ElasticKi,
    LinearScaledStep1Ki,
    KjPlaneStrain,
    KjPlaneStress,
    ElasticJe,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum StationSelection {
    /// Worst station at each increment: lowest Reserve Factor (tie-break: highest radial
    /// distance sqrt(Lr^2 + Kr^2), then highest Lr, then earliest traversal index).
    #[default]
    Governing,
    DomainId {
        domain_id: String,
    },
    /// API 579-1 (2021) Annex 9I linear Mode-I stress intensity front averaging.
    Annex9I,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecondaryMode {
    #[default]
    Additive,
    Partitioned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecondaryScaling {
    #[default]
    Constant,
    ProportionalToLoadFactor,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SecondaryOverride {
    #[serde(default)]
    pub mode: SecondaryMode,
    #[serde(default)]
    pub scaling: SecondaryScaling,
    pub k_i_sr: f64,
    pub sigma_ref_sr: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_11_sr: Option<f64>,
    #[serde(default, rename = "flaw_size", skip_serializing_if = "Option::is_none")]
    pub flaw_size_m: Option<f64>,
    #[serde(default = "default_true")]
    pub plane_strain: bool,
}

/// Configuration for automatic primary/secondary $\Phi(L_r^P, L_r^{SR})$ evaluation on split
/// fracture profiles (`StationProfile::split`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SecondaryPhiConfig {
    #[serde(default, rename = "flaw_size", skip_serializing_if = "Option::is_none")]
    pub flaw_size_m: Option<f64>,
    #[serde(default = "default_true")]
    pub plane_strain: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_ref_sr: Option<f64>,
}

impl Default for SecondaryPhiConfig {
    fn default() -> Self {
        Self { flaw_size_m: None, plane_strain: true, sigma_ref_sr: None }
    }
}

/// Provenance of secondary/residual inputs used during FAD evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecondarySource {
    ManualOverride,
    AutoSplit,
    #[default]
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MethodAPsf {
    pub psf_p: f64,
    pub psf_sr: f64,
    pub psf_k: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitingMode {
    Unloaded,
    Fracture,
    ElasticPlastic,
    PlasticCollapse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TempSource {
    #[default]
    Scalar,
    StationField,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FadConfig {
    #[serde(default)]
    pub option: FadOption,
    #[serde(default)]
    pub option2_curve: Option2Curve,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elastic_step: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elastic_load_scale: Option<f64>,
    pub lr_input: LrInput,
    pub toughness: ToughnessInput,
    #[serde(default)]
    pub kr_source: KrSource,
    #[serde(default)]
    pub station_selection: StationSelection,
    #[serde(default)]
    pub sigma_ys: Option<f64>,
    #[serde(default)]
    pub sigma_uts: Option<f64>,
    #[serde(default)]
    pub l_r_max: Option<f64>,
    #[serde(default)]
    pub young: Option<f64>,
    #[serde(default)]
    pub poisson: Option<f64>,
    #[serde(default)]
    pub mixed_mode: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper_shelf_cap: Option<UpperShelfCap>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<ConstraintConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method_a_psf: Option<MethodAPsf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_override: Option<SecondaryOverride>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_phi: Option<SecondaryPhiConfig>,
    #[serde(default)]
    pub temp_source: TempSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_ys_curve: Option<Vec<[f64; 2]>>,
}

impl FadConfig {
    /// Construct a [`FadConfig`] with required `lr_input` and `toughness` and default options.
    pub fn new(lr_input: LrInput, toughness: ToughnessInput) -> Self {
        Self {
            option: FadOption::Option1,
            option2_curve: Option2Curve::default(),
            elastic_step: None,
            elastic_load_scale: None,
            lr_input,
            toughness,
            kr_source: KrSource::Auto,
            station_selection: StationSelection::Governing,
            sigma_ys: None,
            sigma_uts: None,
            l_r_max: None,
            young: None,
            poisson: None,
            mixed_mode: false,
            upper_shelf_cap: None,
            constraint: None,
            method_a_psf: None,
            secondary_override: None,
            secondary_phi: None,
            temp_source: TempSource::Scalar,
            sigma_ys_curve: None,
        }
    }

    /// Validate static `FadConfig` invariants independent of `DrivingForceSeries` or `MaterialInput`.
    pub fn validate(&self) -> Result<(), FfsError> {
        validate_toughness_static(self.toughness, self.upper_shelf_cap, self.constraint)?;
        if let Some(e) = self.young
            && (!e.is_finite() || e <= 0.0)
        {
            return Err(FfsError::param("fad/young", "Young's modulus must be a positive finite number"));
        }
        if let Some(nu) = self.poisson
            && (!nu.is_finite() || !(nu > -1.0 && nu < 0.5))
        {
            return Err(FfsError::param("fad/poisson", "Poisson's ratio must satisfy -1.0 < poisson < 0.5"));
        }
        if let Some(ys) = self.sigma_ys
            && (!ys.is_finite() || ys <= 0.0)
        {
            return Err(FfsError::param("fad/sigma_ys", "yield strength must be a positive finite number"));
        }
        if let Some(uts) = self.sigma_uts {
            if !uts.is_finite() || uts <= 0.0 {
                return Err(FfsError::param("fad/sigma_uts", "ultimate tensile strength must be a positive finite number"));
            }
            if let Some(ys) = self.sigma_ys
                && uts < ys
            {
                return Err(FfsError::param("fad/sigma_uts", "ultimate tensile strength must be greater than or equal to yield strength"));
            }
        }
        if let Some(lrm) = self.l_r_max
            && (!lrm.is_finite() || lrm < 1.0)
        {
            return Err(FfsError::param("fad/l_r_max", "`l_r_max` must be a finite number >= 1.0"));
        }
        if self.option == FadOption::Option2
            && let Option2Curve::RambergOsgood { alpha, n } = self.option2_curve
        {
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(FfsError::param("fad/ramberg_alpha", "Ramberg-Osgood alpha must be > 0"));
            }
            if !n.is_finite() || n <= 1.0 {
                return Err(FfsError::param("fad/ramberg_n", "Ramberg-Osgood exponent n must be > 1"));
            }
        }
        match &self.lr_input {
            LrInput::ReferenceStress { sigma_ref_full } if !sigma_ref_full.is_finite() || *sigma_ref_full < 0.0 => {
                return Err(FfsError::param("fad/sigma_ref_full", "`sigma_ref_full` must be a finite number >= 0"));
            }
            LrInput::DirectLoadRatio { l_r_full } if !l_r_full.is_finite() || *l_r_full < 0.0 => {
                return Err(FfsError::param("fad/l_r_full", "`l_r_full` must be a finite number >= 0"));
            }
            LrInput::ReactionRatio { limit_load, .. } if !limit_load.is_finite() || *limit_load <= 0.0 => {
                return Err(FfsError::param("fad/limit_load", "`limit_load` must be a positive finite number"));
            }
            _ => {}
        }
        if let Some(psf) = self.method_a_psf {
            if !psf.psf_p.is_finite() || psf.psf_p < 1.0 {
                return Err(FfsError::param("fad/method_a_psf/psf_p", "`psf_p` must be a finite number >= 1.0"));
            }
            if !psf.psf_sr.is_finite() || psf.psf_sr < 1.0 {
                return Err(FfsError::param("fad/method_a_psf/psf_sr", "`psf_sr` must be a finite number >= 1.0"));
            }
            if !psf.psf_k.is_finite() || psf.psf_k < 1.0 {
                return Err(FfsError::param("fad/method_a_psf/psf_k", "`psf_k` must be a finite number >= 1.0"));
            }
            if self.option == FadOption::Option3 {
                return Err(FfsError::param("fad/method_a_psf", "`method_a_psf` is not supported with Option 3 FAD"));
            }
        }
        if let Some(sec) = self.secondary_override {
            if !sec.k_i_sr.is_finite() {
                return Err(FfsError::param("fad/secondary_override/k_i_sr", "`k_i_sr` must be finite"));
            }
            if sec.mode == SecondaryMode::Partitioned && sec.k_i_sr < 0.0 {
                return Err(FfsError::param("fad/secondary_override/k_i_sr", "`k_i_sr` must be >= 0.0 under `partitioned` secondary mode"));
            }
            if !sec.sigma_ref_sr.is_finite() || sec.sigma_ref_sr < 0.0 {
                return Err(FfsError::param("fad/secondary_override/sigma_ref_sr", "`sigma_ref_sr` must be a finite number >= 0.0"));
            }
            if let Some(t11) = sec.t_11_sr
                && !t11.is_finite()
            {
                return Err(FfsError::param("fad/secondary_override/t_11_sr", "`t_11_sr` must be finite"));
            }
            if let Some(a) = sec.flaw_size_m
                && (!a.is_finite() || a <= 0.0)
            {
                return Err(FfsError::param("fad/secondary_override/flaw_size", "`flaw_size` must be a positive finite length"));
            }
            if self.option == FadOption::Option3 {
                return Err(FfsError::param("fad/secondary_override", "`secondary_override` is not supported with Option 3 FAD"));
            }
        }
        if let Some(phi_cfg) = self.secondary_phi {
            if let Some(a) = phi_cfg.flaw_size_m
                && (!a.is_finite() || a <= 0.0)
            {
                return Err(FfsError::param("fad/secondary_phi/flaw_size", "`flaw_size` must be a positive finite length"));
            }
            if let Some(s) = phi_cfg.sigma_ref_sr
                && (!s.is_finite() || s <= 0.0)
            {
                return Err(FfsError::param("fad/secondary_phi/sigma_ref_sr", "`sigma_ref_sr` must be a positive finite stress"));
            }
        }
        if self.option == FadOption::Option3 {
            if !matches!(self.kr_source, KrSource::Auto | KrSource::ElasticJe) {
                return Err(FfsError::param(
                    "fad/kr_source",
                    "Option 3 FAD requires `kr_source: \"elastic_je\"` (or `\"auto\"`) so K_r = sqrt(E' J_e) / K_mat preserves K_r <= sqrt(J_e / J_ep) <=> J_ep <= J_mat",
                ));
            }
            if matches!(self.station_selection, StationSelection::Annex9I) {
                return Err(FfsError::param("fad/station_mode", "`annex9i` front averaging is not supported with Option 3 FAD"));
            }
            if self.mixed_mode {
                return Err(FfsError::param("fad/mixed_mode", "`mixed_mode` is not supported with Option 3 FAD"));
            }
            if self.constraint.is_some() {
                return Err(FfsError::param("fad/constraint", "`constraint` is not supported with Option 3 FAD"));
            }
        }
        if matches!(self.station_selection, StationSelection::Annex9I) {
            if self.mixed_mode {
                return Err(FfsError::param("fad/mixed_mode", "`mixed_mode` is not supported with `annex9i` Mode-I front averaging"));
            }
            if matches!(self.kr_source, KrSource::KjPlaneStrain | KrSource::KjPlaneStress | KrSource::ElasticJe) {
                return Err(FfsError::param(
                    "fad/kr_source",
                    "`annex9i` requires Mode-I linear stress intensity (`auto`, `elastic_ki`, or `linear_scaled_step1_ki`)",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FadPoint {
    pub domain_id: String,
    #[serde(rename = "warp_step")]
    pub step_number: usize,
    pub frame_index: Option<usize>,
    pub increment: usize,
    pub load_factor: f64,
    pub l_r: f64,
    pub k_r: f64,
    pub k_r_allow: f64,
    pub k_eff: Option<f64>,
    pub kr_source_used: KrSource,
    pub reserve_factor: Option<f64>,
    pub safety_margin: Option<f64>,
    pub acceptable: bool,
    pub limiting_mode: LimitingMode,
    pub intersection: Option<[f64; 2]>,
    pub epfm_k_j_ratio: Option<f64>,
    pub epfm_j_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_r_elastic: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_r_epfm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_opt3: Option<f64>,
    pub reaction_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "delta_t0")]
    pub delta_t0_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phi_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_r_primary: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_r_secondary: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assessment_temp_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_mat: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_ys: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FadSummary {
    pub option: FadOption,
    pub effective_lr_max: f64,
    pub k_mat: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_mat_uncapped: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "delta_t0")]
    pub delta_t0_k: Option<f64>,
    pub j_mat: Option<f64>,
    #[serde(default)]
    pub toughness_is_estimated: bool,
    pub sigma_ys: f64,
    pub sigma_uts: Option<f64>,
    pub envelope: Vec<[f64; 2]>,
    pub trajectory: Vec<FadPoint>,
    pub active_stations: Vec<FadPoint>,
    pub active_verdict: Option<FadPoint>,
    #[serde(default)]
    pub secondary_source: SecondarySource,
}

/// Compute radial Reserve Factor (`RF`), safety margin (`RF - 1`), acceptability, limiting mode,
/// and FAD envelope intersection `(RF * L_r, RF * K_r)`.
pub fn reserve_factor(
    l_r: f64,
    k_r: f64,
    lr_max_eff: f64,
    kr_allow_fn: impl Fn(f64) -> f64,
) -> (Option<f64>, Option<f64>, bool, LimitingMode, Option<[f64; 2]>) {
    if !l_r.is_finite() || !k_r.is_finite() || !lr_max_eff.is_finite() || l_r < 0.0 || k_r < 0.0 || lr_max_eff <= 0.0 {
        return (None, None, false, LimitingMode::Fracture, None);
    }

    let kr_at_lr = kr_allow_fn(l_r);
    let acceptable = (l_r <= lr_max_eff) && (k_r <= kr_at_lr + ACCEPT_TOL);

    if l_r == 0.0 && k_r == 0.0 {
        return (None, None, true, LimitingMode::Unloaded, None);
    }
    if k_r == 0.0 {
        let rf = lr_max_eff / l_r;
        return (Some(rf), Some(rf - 1.0), acceptable, LimitingMode::PlasticCollapse, Some([lr_max_eff, 0.0]));
    }
    if l_r == 0.0 {
        let rf = 1.0 / k_r;
        return (Some(rf), Some(rf - 1.0), acceptable, LimitingMode::Fracture, Some([0.0, 1.0]));
    }

    let s_max = lr_max_eff / l_r;
    let k_cut = kr_allow_fn(lr_max_eff);
    if s_max * k_r <= k_cut {
        let rf = s_max;
        return (Some(rf), Some(rf - 1.0), acceptable, LimitingMode::PlasticCollapse, Some([lr_max_eff, rf * k_r]));
    }

    // Exact boundary check so a point placed exactly on K_{r,allow}(L_r) evaluates RF == 1.0.
    let rf = if l_r <= lr_max_eff && (k_r - kr_at_lr).abs() == 0.0 {
        1.0
    } else {
        let mut lo = 0.0_f64;
        let mut hi = s_max;
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            let g = mid * k_r - kr_allow_fn(mid * l_r);
            if !g.is_finite() || g >= 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let inter = [rf * l_r, rf * k_r];
    let mode = if inter[0] < 0.2 * lr_max_eff { LimitingMode::Fracture } else { LimitingMode::ElasticPlastic };
    (Some(rf), Some(rf - 1.0), acceptable, mode, Some(inter))
}

/// Shared 64-point coarse scan + 32-step bisection first-crossing solver for non-monotonic
/// $\Phi(L_r, L_r^{SR})$ load paths and Annex 9J MPT sweeps.
pub(crate) fn first_crossing_reserve_factor(
    lr_max_eff: f64,
    l_r_unit: f64,
    k_r_primary_unit: f64,
    eval_at_lambda: impl Fn(f64) -> (f64, f64, f64),
) -> (Option<f64>, Option<f64>, bool, LimitingMode, Option<[f64; 2]>) {
    if !lr_max_eff.is_finite() || lr_max_eff <= 0.0 || !l_r_unit.is_finite() || l_r_unit < 0.0 {
        return (None, None, false, LimitingMode::Fracture, None);
    }

    let g_at = |lam: f64| -> (f64, f64, f64, f64) {
        let (lr, kr, kr_allow) = eval_at_lambda(lam);
        let g = if !lr.is_finite() || !kr.is_finite() || !kr_allow.is_finite() { f64::NAN } else { (kr - kr_allow).max(lr - lr_max_eff) };
        (lr, kr, kr_allow, g)
    };

    let (lr_0, kr_0, kr_allow_0, g_0) = g_at(0.0);
    if !g_0.is_finite() || lr_0 > lr_max_eff || kr_0 > kr_allow_0 + ACCEPT_TOL {
        return (None, None, false, LimitingMode::Fracture, None);
    }

    let (lr_1, kr_1, kr_allow_1, _) = g_at(1.0);
    let acceptable = lr_1.is_finite() && kr_1.is_finite() && kr_allow_1.is_finite() && lr_1 <= lr_max_eff && kr_1 <= kr_allow_1 + ACCEPT_TOL;

    const MAX_LAMBDA_BRACKET: f64 = 1.0e6; // unit-factors: upper load-factor bracket cap
    let lambda_max = if l_r_unit > 0.0 {
        lr_max_eff / l_r_unit
    } else if k_r_primary_unit > 0.0 {
        (1.0 / k_r_primary_unit).clamp(1.0, MAX_LAMBDA_BRACKET)
    } else {
        MAX_LAMBDA_BRACKET
    };

    const COARSE_N: usize = 64;
    let mut prev_lam = 0.0;
    let mut prev_g = g_0;
    let mut bracket: Option<(f64, f64)> = None;
    for i in 1..=COARSE_N {
        let lam = lambda_max * (i as f64) / (COARSE_N as f64);
        let (_, _, _, g) = g_at(lam);
        if prev_g <= 0.0 && (!g.is_finite() || g > 0.0) {
            bracket = Some((prev_lam, lam));
            break;
        }
        prev_lam = lam;
        prev_g = g;
    }

    if let Some((mut lo, mut hi)) = bracket {
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            let (_, _, _, g_mid) = g_at(mid);
            if !g_mid.is_finite() || g_mid > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let rf = 0.5 * (lo + hi);
        let (lr_rf, kr_rf, kr_allow_rf, _) = g_at(rf);
        let inter = [lr_rf, kr_rf];
        let mode = if lr_rf >= lr_max_eff - ACCEPT_TOL && kr_rf <= kr_allow_rf + ACCEPT_TOL {
            LimitingMode::PlasticCollapse
        } else if lr_rf < 0.2 * lr_max_eff {
            LimitingMode::Fracture
        } else {
            LimitingMode::ElasticPlastic
        };
        (Some(rf), Some(rf - 1.0), acceptable, mode, Some(inter))
    } else if l_r_unit > 0.0 {
        let rf = lambda_max;
        let (_, kr_end, _, _) = g_at(rf);
        (Some(rf), Some(rf - 1.0), acceptable, LimitingMode::PlasticCollapse, Some([lr_max_eff, kr_end]))
    } else {
        (None, None, acceptable, LimitingMode::Unloaded, None)
    }
}

fn pick_governing_index(points: &[FadPoint]) -> Option<usize> {
    let mut best: Option<(usize, &FadPoint)> = None;
    for (idx, pt) in points.iter().enumerate() {
        let replace = match best {
            None => true,
            Some((best_idx, best_pt)) => {
                let better_rf = match (pt.reserve_factor, best_pt.reserve_factor) {
                    (Some(a), Some(b)) => a.total_cmp(&b),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => std::cmp::Ordering::Equal,
                };
                match better_rf {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => {
                        let r_a = (pt.l_r * pt.l_r + pt.k_r * pt.k_r).sqrt();
                        let r_b = (best_pt.l_r * best_pt.l_r + best_pt.k_r * best_pt.k_r).sqrt();
                        match r_b.total_cmp(&r_a) {
                            std::cmp::Ordering::Less => true,
                            std::cmp::Ordering::Greater => false,
                            std::cmp::Ordering::Equal => match best_pt.l_r.total_cmp(&pt.l_r) {
                                std::cmp::Ordering::Less => true,
                                std::cmp::Ordering::Greater => false,
                                std::cmp::Ordering::Equal => idx < best_idx,
                            },
                        }
                    }
                }
            }
        };
        if replace {
            best = Some((idx, pt));
        }
    }
    best.map(|(i, _)| i)
}

fn resolve_paired_elastic_je(
    pairing: &ElasticPairing,
    material: &MaterialInput,
    ring_exclusion: RingExclusion,
    elastic_override: Option<(f64, f64)>,
    step_name: &str,
    increments: &[IncrementSample],
    profiles_by_step: &BTreeMap<usize, Vec<&StationProfile>>,
    diags: &mut Vec<FfsDiagnostic>,
) -> Result<(BTreeMap<String, f64>, f64), FfsError> {
    if !pairing.load_scale.is_finite() || pairing.load_scale <= 0.0 {
        return Err(FfsError::param("fad/elastic_load_scale", "`elastic_load_scale` must be a positive finite number"));
    }
    let has_stations = pairing.series.increments.iter().any(|i| !i.stations.is_empty());
    if !has_stations {
        return Err(FfsError::param("fad/elastic_step", "paired elastic step contains no fracture domain results"));
    }
    if pairing.series.increments.len() > 1 {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.step_frame_mismatch",
            "paired linear static elastic step contains multiple domain steps; selecting step 1",
        );
    }
    let selected_inc = pairing
        .series
        .increments
        .iter()
        .find(|i| i.increment == 1)
        .or_else(|| pairing.series.increments.first())
        .ok_or_else(|| FfsError::param("fad/elastic_step", "paired elastic step contains no fracture domain results"))?;
    let single_series = DrivingForceSeries {
        step_name: pairing.series.step_name.clone(),
        is_nonlinear: false,
        kinematics: pairing.series.kinematics,
        increments: vec![selected_inc.clone()],
        active_frame: None,
        domains_truncated: false,
        step1_is_elastic: Some(true),
        planned_steps: Some(1),
        completed_steps: Some(1),
        reaction_truncated: false,
        reaction_bc_has_mpc: false,
        has_unsplit_secondary: false,
    };
    let (e_profiles, _, _, _) = build_station_profiles(&single_series, material, ring_exclusion, elastic_override);
    let mut e_by_dom: BTreeMap<String, &StationProfile> = BTreeMap::new();
    for ep in &e_profiles {
        if e_by_dom.insert(ep.domain_id.clone(), ep).is_some() {
            return Err(FfsError::param("fad/elastic_step", format!("paired elastic step contains duplicate domain `{}`", ep.domain_id)));
        }
    }
    let mut j_ref_by_domain = BTreeMap::new();
    for inc in increments {
        let step_profs = profiles_by_step.get(&inc.increment).map(Vec::as_slice).unwrap_or(&[]);
        if step_profs.len() != e_by_dom.len() {
            return Err(FfsError::param(
                "fad/elastic_step",
                format!(
                    "paired elastic step has {} crack-front station(s), whereas step `{}` increment {} has {}",
                    e_by_dom.len(),
                    step_name,
                    inc.increment,
                    step_profs.len()
                ),
            ));
        }
        for prof in step_profs {
            let Some(e_prof) = e_by_dom.get(&prof.domain_id) else {
                return Err(FfsError::param(
                    "fad/elastic_step",
                    format!("crack-front domain `{}` is missing from paired elastic step", prof.domain_id),
                ));
            };
            if e_prof.front_nodes != prof.front_nodes {
                return Err(FfsError::param(
                    "fad/elastic_step",
                    format!("crack-front node topology mismatch on domain `{}` between paired elastic and EPFM steps", prof.domain_id),
                ));
            }
            j_ref_by_domain.entry(prof.domain_id.clone()).or_insert(e_prof.j_mean);
        }
    }
    Ok((j_ref_by_domain, pairing.load_scale))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_fad(
    fad: &FadConfig,
    series: &DrivingForceSeries,
    material: &MaterialInput,
    ring_exclusion: RingExclusion,
    elastic_override: Option<(f64, f64)>,
    elastic_pairing: Option<&ElasticPairing>,
    all_profiles: &[StationProfile],
    prepared_stations: &[PreparedStation],
    active_step_num: usize,
    active_frame: Option<usize>,
    active_load_factor: f64,
    diags: &mut Vec<FfsDiagnostic>,
) -> Result<FadSummary, FfsError> {
    fad.validate()?;
    let Some((young, poisson)) = elastic_override else {
        return Err(FfsError::param("fad/young", "elastic properties could not be resolved"));
    };
    if fad.temp_source == TempSource::StationField && fad.toughness.assessment_temp_k().is_some() {
        return Err(FfsError::param(
            "fad/temp_source",
            "`temp_source: station_field` conflicts with explicit `fad/assessment_temp`; omit `assessment_temp` or use `temp_source: scalar`",
        ));
    }
    let active_ys_curve = fad.sigma_ys_curve.as_deref().or(material.sigma_ys_curve.as_deref());
    let station_temps: Vec<f64> = all_profiles.iter().filter_map(|p| p.temperature_k).filter(|t| t.is_finite()).collect();
    let temps_vary = if let (Some(&tmin), Some(&tmax)) =
        (station_temps.iter().min_by(|a, b| a.total_cmp(b)), station_temps.iter().max_by(|a, b| a.total_cmp(b)))
    {
        (tmax - tmin).abs() > 1e-6
    } else {
        false
    };
    if fad.temp_source == TempSource::Scalar && temps_vary {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.transient_temp_overridden_by_scalar",
            "station temperatures vary across frames/stations, but `temp_source` is `scalar`; evaluating at scalar `fad/assessment_temp`",
        );
    }
    if fad.temp_source == TempSource::StationField && !fad.toughness.is_annex_9f() {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.station_temp_ignored_for_constant_toughness",
            "`temp_source: station_field` is active with temperature-invariant `KMat`/`JIc` toughness",
        );
    }
    if temps_vary && active_ys_curve.is_none() {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.transient_constant_sigma_ys",
            "station temperatures vary across frames/stations without `sigma_ys_curve`; evaluating with constant `sigma_ys`",
        );
    }
    if fad.temp_source == TempSource::StationField && matches!(fad.station_selection, StationSelection::Annex9I) {
        push_diag(
            diags,
            DiagnosticSeverity::Info,
            "ffs.annex9i_station_temp_envelope",
            "Annex 9I with `temp_source: station_field` evaluates K_mat(T) at min_s T(s, t_k) and sigma_ys(T) at max_s T(s, t_k)",
        );
    }

    let scalar_ys_opt = fad.sigma_ys.or(material.sigma_ys);
    let sigma_ys = if let Some(ys) = scalar_ys_opt {
        if !ys.is_finite() || ys <= 0.0 {
            return Err(FfsError::param("fad/sigma_ys", "yield strength must be a positive finite number"));
        }
        ys
    } else if let Some(curve) = active_ys_curve {
        let ref_t = fad.toughness.assessment_temp_k().or_else(|| station_temps.first().copied()).unwrap_or(293.15);
        crate::mat::eval_sigma_ys_curve(Some(curve), None, ref_t)?
    } else {
        return Err(FfsError::param("fad/sigma_ys", "yield strength could not be derived from crack-zone material; specify `fad/sigma_ys`"));
    };

    let mut sigma_ys_exceeds_uts_warned = false;
    let base_lr_max = if let Some(lrm) = fad.l_r_max {
        lrm
    } else if let Some(uts) = fad.sigma_uts {
        if sigma_ys > uts {
            if active_ys_curve.is_none() && fad.temp_source == TempSource::Scalar {
                return Err(FfsError::param("fad/sigma_uts", "ultimate tensile strength must be greater than or equal to yield strength"));
            }
            sigma_ys_exceeds_uts_warned = true;
            let sigma_flow = sigma_ys.max(0.5 * (sigma_ys + uts));
            sigma_flow / sigma_ys
        } else {
            (sigma_ys + uts) / (2.0 * sigma_ys)
        }
    } else {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.default_lr_max",
            "neither `sigma_uts` nor `l_r_max` specified; using conservative plastic collapse cutoff L_r_max = 1.0",
        );
        1.0
    };
    if sigma_ys_exceeds_uts_warned {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.sigma_ys_exceeds_uts",
            "cold-shock sigma_ys(T) exceeds sigma_uts; clamping sigma_flow = max(sigma_ys(T), (sigma_ys(T) + sigma_uts)/2) so L_r_max >= 1.0",
        );
    }

    let mat_label = material.material_names.first().map(String::as_str).unwrap_or("crack-zone");
    let (base_eff_lr_max, opt2_eval) = match fad.option {
        FadOption::Option1 | FadOption::Option3 => (base_lr_max, None),
        FadOption::Option2 => match &fad.option2_curve {
            Option2Curve::RambergOsgood { alpha, n } => {
                (base_lr_max, Some(Option2Evaluator::RambergOsgood { young, sigma_ys, alpha: *alpha, n: *n }))
            }
            Option2Curve::ModelMaterial => {
                let Some(curve) = material.model_curve.as_ref() else {
                    return Err(FfsError::param(
                        "fad/option2_source",
                        if material.material_names.is_empty() {
                            "Option 2 (Model Material) requires a solid material in the model; use Option 1 or Ramberg-Osgood".to_string()
                        } else {
                            format!("material `{mat_label}` has no supported plasticity curve for Option 2; use Option 1 or Ramberg-Osgood")
                        },
                    ));
                };
                match curve {
                    StressStrainCurve::Bilinear { young: curve_e, yield_stress, hardening_modulus } => {
                        if !yield_stress.is_finite() || *yield_stress <= 0.0 || !hardening_modulus.is_finite() || *hardening_modulus < 0.0 {
                            return Err(FfsError::param(
                                "fad/option2_source",
                                format!("material `{mat_label}` has invalid bilinear plasticity parameters"),
                            ));
                        }
                        let eff = if *hardening_modulus == 0.0 {
                            let plateau = *yield_stress / sigma_ys;
                            let clamped = base_lr_max.min(plateau);
                            if clamped < base_lr_max {
                                push_diag(
                                    diags,
                                    DiagnosticSeverity::Warning,
                                    "ffs.option2_perfectly_plastic_cutoff",
                                    format!(
                                        "perfectly plastic bilinear material `{mat_label}` (H = 0) caps Option 2 cutoff at L_r_max,eff = {clamped:.4}"
                                    ),
                                );
                            }
                            clamped
                        } else {
                            base_lr_max
                        };
                        (
                            eff,
                            Some(Option2Evaluator::Bilinear { young: *curve_e, yield_stress: *yield_stress, hardening_modulus: *hardening_modulus }),
                        )
                    }
                    StressStrainCurve::Table { young: curve_e, points } => {
                        if let Err(msg) = validate_table_points(points) {
                            return Err(FfsError::param("fad/option2_source", msg));
                        }
                        let mut curve_pts = Vec::with_capacity(points.len() + 1);
                        curve_pts.push((0.0_f64, 0.0_f64));
                        for &(p_strain, stress) in points {
                            curve_pts.push((stress / curve_e + p_strain, stress));
                        }
                        let last_stress = points.last().map_or(sigma_ys, |p| p.1);
                        let plateau = last_stress / sigma_ys;
                        let eff = base_lr_max.min(plateau);
                        if eff < base_lr_max {
                            push_diag(
                                diags,
                                DiagnosticSeverity::Warning,
                                "ffs.option2_table_plateau",
                                format!("hardening table for `{mat_label}` caps Option 2 collapse cutoff at table plateau L_r_max,eff = {eff:.4}"),
                            );
                        }
                        (eff, Some(Option2Evaluator::Table { young: *curve_e, points: curve_pts }))
                    }
                    StressStrainCurve::RambergOsgood { young: curve_e, sigma_ys: curve_ys, alpha, n } => {
                        (base_lr_max, Some(Option2Evaluator::RambergOsgood { young: *curve_e, sigma_ys: *curve_ys, alpha: *alpha, n: *n }))
                    }
                }
            }
        },
    };

    let base_toughness_input = if fad.temp_source == TempSource::StationField && fad.toughness.is_annex_9f() {
        let ref_t = station_temps.first().copied().unwrap_or(293.15);
        fad.toughness.with_assessment_temp_k(ref_t)
    } else {
        fad.toughness
    };
    let base_toughness = resolve_toughness_full(base_toughness_input, fad.upper_shelf_cap, None, young, poisson, sigma_ys)?;
    if fad.option == FadOption::Option3 && base_toughness.below_73k {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.temperature.below_73k",
            "temperature below 73.15 K (-200 °C) is outside standard ferritic correlation range",
        );
    }
    if fad.option == FadOption::Option3 && base_toughness.outside_e1921_window && fad.constraint.is_none() {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.master_curve.outside_e1921_window",
            "assessment temperature is outside ASTM E1921 Master Curve window (T - T_0 outside [-50 K, +50 K])",
        );
    }
    if base_toughness.cvn_below_13_5j {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.cvn.below_13_5j",
            "full-size CVN energy < 13.5 J is outside API 579-1 Para. 9F.4.3.2 Option B recommended range",
        );
    }
    if base_toughness.cvn_us_above_200j {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.cvn.cv_us_above_200j",
            "upper-shelf CVN energy > 200 J is outside API 579-1 Para. 9F.4.3.2 recommended range",
        );
    }
    if let Some(sec) = fad.secondary_override
        && sec.flaw_size_m.is_none()
        && sec.k_i_sr > 0.0
    {
        push_diag(
            diags,
            DiagnosticSeverity::Info,
            "ffs.secondary.phi0_lr_sr_fallback",
            "secondary_override.flaw_size omitted; using 1/f_Opt1(L_r^SR) surrogate for Phi_0 instead of Eq. (9.12)-(9.14)",
        );
    }
    let k_mat = base_toughness.k_mat;
    let j_mat = base_toughness.j_mat;
    let toughness_is_estimated = base_toughness.toughness_is_estimated;
    let e_eff_toughness = base_toughness.e_eff_toughness;

    match &fad.lr_input {
        LrInput::ReferenceStress { sigma_ref_full } => {
            if !sigma_ref_full.is_finite() || *sigma_ref_full < 0.0 {
                return Err(FfsError::param("fad/sigma_ref_full", "`sigma_ref_full` must be a finite number >= 0"));
            }
        }
        LrInput::DirectLoadRatio { l_r_full } => {
            if !l_r_full.is_finite() || *l_r_full < 0.0 {
                return Err(FfsError::param("fad/l_r_full", "`l_r_full` must be a finite number >= 0"));
            }
        }
        LrInput::ReactionRatio { bc_set, limit_load, .. } => {
            if !limit_load.is_finite() || *limit_load <= 0.0 {
                return Err(FfsError::param("fad/limit_load", "`limit_load` must be a positive finite number"));
            }
            if series.has_unsplit_secondary {
                return Err(FfsError::param("fad/lr_mode", reaction_ratio_unsplit_error(series.is_nonlinear)));
            }
            if series.reaction_bc_has_mpc {
                push_diag(
                    diags,
                    DiagnosticSeverity::Warning,
                    "ffs.reaction_mpc_warning",
                    format!("BC set `{bc_set}` includes inclined/MPC symmetry nodes; verify reaction component alignment"),
                );
            }
        }
    }

    if let StationSelection::DomainId { domain_id } = &fad.station_selection
        && !all_profiles.iter().any(|p| p.domain_id == *domain_id)
    {
        return Err(FfsError::param(
            "fad/domain_id",
            format!("domain `{domain_id}` was not found in fracture results for step `{}`", series.step_name),
        ));
    }

    let first_step = series.increments.first();
    let step1_k_by_domain: BTreeMap<String, f64> = if let Some(fs) = first_step {
        all_profiles
            .iter()
            .filter(|p| p.increment == fs.increment)
            .filter_map(|p| p.k_i_mean.or(p.k_j_plane_strain).map(|k| (p.domain_id.clone(), k)))
            .collect()
    } else {
        BTreeMap::new()
    };
    let monotonic_positive_lambdas = series.increments.first().is_some_and(|fs| fs.load_factor > 0.0)
        && series.increments.windows(2).all(|w| match (w.first(), w.get(1)) {
            (Some(a), Some(b)) => b.load_factor >= a.load_factor && a.load_factor > 0.0,
            _ => true,
        });
    let can_linear_scale_step1 = series.increments.len() >= 2
        && first_step.is_some_and(|fs| fs.increment == 1)
        && series.step1_is_elastic != Some(false)
        && monotonic_positive_lambdas
        && !step1_k_by_domain.is_empty();

    if series.is_nonlinear
        && fad.option != FadOption::Option3
        && fad.secondary_override.is_none()
        && (series.has_unsplit_secondary || prepared_stations.iter().any(|st| st.split.is_some()))
    {
        return Err(FfsError::param(
            "fad/option",
            "nonlinear steps with thermal or residual secondary loading require `option: \"option3\"` (Level 3 Method C) unless `secondary_override` is supplied",
        ));
    }

    if fad.option == FadOption::Option3 {
        if !matches!(fad.kr_source, KrSource::Auto | KrSource::ElasticJe) {
            return Err(FfsError::param(
                "fad/kr_source",
                "Option 3 FAD requires `kr_source: \"elastic_je\"` (or `\"auto\"`) so K_r = sqrt(E' J_e) / K_mat preserves K_r <= sqrt(J_e / J_ep) <=> J_ep <= J_mat",
            ));
        }
    } else if fad.kr_source == KrSource::ElasticJe && elastic_pairing.is_none() {
        return Err(FfsError::param("fad/kr_source", "`elastic_je` requires a paired `fad/elastic_step` (or `option: \"option3\"`)"));
    }

    if fad.option != FadOption::Option3 && fad.kr_source == KrSource::LinearScaledStep1Ki && !can_linear_scale_step1 {
        return Err(FfsError::param(
            "fad/kr_source",
            "`linear_scaled_step1_ki` requires at least 2 matched increments with positive monotonic load factors and Step-1 fracture results",
        ));
    }

    let kr_source_effective = if fad.option == FadOption::Option3 {
        KrSource::ElasticJe
    } else {
        match fad.kr_source {
            KrSource::Auto => {
                if elastic_pairing.is_some() {
                    KrSource::ElasticJe
                } else if !material.has_plasticity
                    || (fad.secondary_override.is_none() && !prepared_stations.is_empty() && prepared_stations.iter().all(|s| s.split.is_some()))
                {
                    KrSource::ElasticKi
                } else if can_linear_scale_step1 {
                    KrSource::LinearScaledStep1Ki
                } else {
                    KrSource::KjPlaneStrain
                }
            }
            explicit => explicit,
        }
    };

    if fad.option != FadOption::Option3
        && fad.kr_source == KrSource::ElasticKi
        && !all_profiles.is_empty()
        && all_profiles.iter().all(|p| p.k_i_mean.is_none())
    {
        return Err(FfsError::param(
            "fad/kr_source",
            "`elastic_ki` requires interaction integral output (`interaction_integral: true`), which is absent on this step",
        ));
    }

    if fad.option != FadOption::Option3
        && material.has_plasticity
        && matches!(kr_source_effective, KrSource::KjPlaneStrain | KrSource::KjPlaneStress)
        && !all_profiles.is_empty()
    {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.epfm_double_count",
            "plotting elastic-plastic K_J on an Option 1 / Option 2 FAD double-counts crack-tip plasticity already embedded in f(L_r); prefer multi-increment Step-1 elastic K_I scaling",
        );
    }

    let nlgeom_active = series.kinematics == KinematicsMode::FiniteStrain;
    let mut negative_lambda_warned = false;
    let mut nonpositive_k_ids = Vec::new();
    let mut nonpositive_k_extra = 0usize;
    let mut reaction_truncated_warned = false;
    let mut reaction_zero_warned = false;
    let mut step1_plastic_warned = false;

    let mut eval_step_lr = |inc: &IncrementSample, diags: &mut Vec<FfsDiagnostic>| -> Option<(f64, Option<f64>)> {
        if inc.load_factor < 0.0 && !negative_lambda_warned {
            push_diag(
                diags,
                DiagnosticSeverity::Warning,
                "ffs.negative_load_factor",
                "negative load factor encountered; L_r uses |lambda| magnitude",
            );
            negative_lambda_warned = true;
        }
        match &fad.lr_input {
            LrInput::ReferenceStress { sigma_ref_full } => Some((inc.load_factor.abs() * (*sigma_ref_full) / sigma_ys, None)),
            LrInput::DirectLoadRatio { l_r_full } => Some((inc.load_factor.abs() * (*l_r_full), None)),
            LrInput::ReactionRatio { bc_set, limit_load, .. } => match inc.reaction_scalar {
                None => {
                    if series.is_nonlinear {
                        if inc.frame_index == Some(0) {
                            return Some((0.0, Some(0.0)));
                        }
                        if series.reaction_truncated {
                            if !reaction_truncated_warned {
                                push_diag(
                                    diags,
                                    DiagnosticSeverity::Warning,
                                    "ffs.reaction_truncated",
                                    format!(
                                        "frame reactions unavailable past MAX_FRAME_VALUES at step {}; omitting ReactionRatio FAD point(s)",
                                        inc.increment
                                    ),
                                );
                                reaction_truncated_warned = true;
                            }
                            return None;
                        }
                        if inc.load_factor.abs() > 0.0 && !reaction_zero_warned {
                            push_diag(
                                diags,
                                DiagnosticSeverity::Warning,
                                "ffs.reaction_zero_or_missing",
                                format!("frame has no nodal reactions on `{bc_set}`"),
                            );
                            reaction_zero_warned = true;
                        }
                        Some((0.0, Some(0.0)))
                    } else {
                        if !reaction_zero_warned {
                            push_diag(
                                diags,
                                DiagnosticSeverity::Warning,
                                "ffs.reaction_zero_or_missing",
                                format!("no nodal reactions stored for step `{}` on `{bc_set}`", series.step_name),
                            );
                            reaction_zero_warned = true;
                        }
                        Some((0.0, Some(0.0)))
                    }
                }
                Some(r_val) => {
                    if r_val == 0.0 && (!series.is_nonlinear || inc.load_factor.abs() > 0.0) && !reaction_zero_warned {
                        push_diag(
                            diags,
                            DiagnosticSeverity::Warning,
                            "ffs.reaction_zero_or_missing",
                            format!("nodal reaction sum on `{bc_set}` is zero at load factor {}", inc.load_factor),
                        );
                        reaction_zero_warned = true;
                    }
                    Some((r_val / (*limit_load), Some(r_val)))
                }
            },
        }
    };

    let mut profiles_by_step: BTreeMap<usize, Vec<&StationProfile>> = BTreeMap::new();
    for p in all_profiles {
        profiles_by_step.entry(p.increment).or_default().push(p);
    }

    let mut trajectory = Vec::with_capacity(series.increments.len());
    let mut active_stations = Vec::new();
    let mut effective_lr_max = base_eff_lr_max;
    let mut option3_envelope: Option<Vec<[f64; 2]>> = None;

    if fad.option == FadOption::Option3 {
        if let (Some(planned), Some(completed)) = (series.planned_steps, series.completed_steps)
            && completed < planned
        {
            push_diag(
                diags,
                DiagnosticSeverity::Warning,
                "ffs.option3_partial_convergence",
                format!(
                    "Option 3 FAD evaluated on partial nonlinear convergence ({completed} of {planned} planned increments completed); preserving deck load factors"
                ),
            );
        }
        if series.increments.is_empty() {
            return Err(FfsError::other("Option 3 FAD requires at least one matched fracture increment"));
        }

        enum ElasticJSource {
            Paired { j_ref_by_domain: BTreeMap<String, f64>, load_scale: f64 },
            Step1 { j1_by_domain: BTreeMap<String, f64>, lambda_1: f64 },
        }

        let elastic_source = if let Some(pairing) = elastic_pairing {
            let (j_ref_by_domain, load_scale) = resolve_paired_elastic_je(
                pairing,
                material,
                ring_exclusion,
                elastic_override,
                &series.step_name,
                &series.increments,
                &profiles_by_step,
                diags,
            )?;
            ElasticJSource::Paired { j_ref_by_domain, load_scale }
        } else {
            if series.step1_is_elastic != Some(true) {
                return Err(FfsError::param(
                    "fad/elastic_step",
                    "Option 3 single-run Step-1 scaling requires verified elastic Increment 1 (`step1_is_elastic == true`); pair a linear-elastic `Static` step via `fad/elastic_step`",
                ));
            }
            let Some(step1_ms) = series.increments.iter().find(|m| m.increment == 1) else {
                return Err(FfsError::param(
                    "fad/elastic_step",
                    "Option 3 single-run Step-1 scaling requires Increment 1 fracture results; pair a linear-elastic `Static` step via `fad/elastic_step`",
                ));
            };
            if !step1_ms.load_factor.is_finite() || step1_ms.load_factor <= 0.0 {
                return Err(FfsError::param(
                    "fad/elastic_step",
                    "Option 3 single-run Step-1 scaling requires positive finite Increment-1 load factor",
                ));
            }
            let step1_profs = profiles_by_step.get(&1).map(Vec::as_slice).unwrap_or(&[]);
            let mut j1_by_domain = BTreeMap::new();
            for p in step1_profs {
                if !p.j_mean.is_finite() || p.j_mean <= 0.0 {
                    return Err(FfsError::param(
                        "fad/elastic_step",
                        format!("Option 3 Step-1 scaling requires positive finite J_1 on station `{}` (got {})", p.domain_id, p.j_mean),
                    ));
                }
                j1_by_domain.insert(p.domain_id.clone(), p.j_mean);
            }
            for ms in &series.increments {
                for prof in profiles_by_step.get(&ms.increment).map(Vec::as_slice).unwrap_or(&[]) {
                    if !j1_by_domain.contains_key(&prof.domain_id) {
                        return Err(FfsError::param(
                            "fad/elastic_step",
                            format!("station `{}` at step {} is missing from Increment 1", prof.domain_id, ms.increment),
                        ));
                    }
                }
            }
            ElasticJSource::Step1 { j1_by_domain, lambda_1: step1_ms.load_factor }
        };

        let eval_je = |domain_id: &str, load_factor: f64| -> f64 {
            match &elastic_source {
                ElasticJSource::Paired { j_ref_by_domain, load_scale } => {
                    let j_ref = j_ref_by_domain.get(domain_id).copied().unwrap_or(f64::NAN);
                    let factor = load_scale * load_factor;
                    factor * factor * j_ref
                }
                ElasticJSource::Step1 { j1_by_domain, lambda_1 } => {
                    let j_1 = j1_by_domain.get(domain_id).copied().unwrap_or(f64::NAN);
                    let factor = load_factor / *lambda_1;
                    factor * factor * j_1
                }
            }
        };

        let mut valid_steps: Vec<(&IncrementSample, f64, Option<f64>)> = Vec::with_capacity(series.increments.len());
        for ms in &series.increments {
            if let Some((l_r, reaction_value)) = eval_step_lr(ms, diags) {
                valid_steps.push((ms, l_r, reaction_value));
            }
        }
        if valid_steps.is_empty() {
            return Err(FfsError::other("Option 3 FAD could not evaluate L_r on any matched fracture increment"));
        }
        let max_evaluated_lr = valid_steps.iter().map(|(_, lr, _)| *lr).filter(|v| v.is_finite()).fold(0.0_f64, f64::max);
        if max_evaluated_lr <= 0.0 {
            return Err(FfsError::param("fad/lr_mode", "Option 3 FAD requires at least one evaluated increment with positive L_r"));
        }
        effective_lr_max = base_eff_lr_max.min(max_evaluated_lr);
        if effective_lr_max < base_eff_lr_max {
            push_diag(
                diags,
                DiagnosticSeverity::Warning,
                "ffs.option3_lr_truncated",
                format!("Option 3 FAD envelope capped at max evaluated L_r = {effective_lr_max:.4} (below requested L_r,max = {base_eff_lr_max:.4})"),
            );
        }

        let mut station_raw_vertices: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
        let mut je_exceeds_jep_ids: Vec<String> = Vec::new();
        for &(ms, l_r, _) in &valid_steps {
            let step_profiles = profiles_by_step.get(&ms.increment).map(Vec::as_slice).unwrap_or(&[]);
            for prof in step_profiles {
                let j_e = eval_je(&prof.domain_id, ms.load_factor);
                let j_ep = prof.j_mean;
                if !j_e.is_finite() || !j_ep.is_finite() || j_e <= 0.0 || j_ep <= MIN_J_DENOM {
                    return Err(FfsError::other(format!(
                        "Option 3 FAD requires positive finite J_e and J_ep > {MIN_J_DENOM:.1e} on station `{}` at step {} (got J_e = {j_e:.4e}, J_ep = {j_ep:.4e})",
                        prof.domain_id, ms.increment
                    )));
                }
                let ratio = j_e / j_ep;
                if ratio > OPTION3_JE_EXCEEDS_JEP_WARN {
                    je_exceeds_jep_ids.push(format!("{}@step{}", prof.domain_id, ms.increment));
                }
                let kr_allow_v = ratio.sqrt().min(1.0);
                station_raw_vertices.entry(prof.domain_id.clone()).or_default().push((l_r, kr_allow_v));
            }
        }
        if !je_exceeds_jep_ids.is_empty() {
            push_diag(
                diags,
                DiagnosticSeverity::Warning,
                "ffs.option3_je_exceeds_jep",
                format!("elastic J_e exceeded elastic-plastic J_ep by > 2% (clamped to K_r,allow <= 1.0) on: {}", sample_ids(&je_exceeds_jep_ids)),
            );
        }

        let option3_curves: BTreeMap<String, Vec<[f64; 2]>> =
            station_raw_vertices.iter().map(|(id, raw)| (id.clone(), build_option3_curve(raw, effective_lr_max))).collect();

        for (ms, l_r, reaction_value) in valid_steps {
            let step_profiles = profiles_by_step.get(&ms.increment).map(Vec::as_slice).unwrap_or(&[]);
            let mut step_points = Vec::with_capacity(step_profiles.len());
            for prof in step_profiles {
                let j_e = eval_je(&prof.domain_id, ms.load_factor);
                let k_eff_val = (e_eff_toughness * j_e).sqrt();
                let k_eff = Some(k_eff_val);
                let k_r = k_eff_val / k_mat;
                let curve_pts = option3_curves.get(&prof.domain_id).map(Vec::as_slice).unwrap_or(&[]);
                let station_kr_allow = |lr: f64| eval_option3_curve(curve_pts, lr, effective_lr_max);
                let k_r_allow = station_kr_allow(l_r);
                let (reserve_factor, safety_margin, acceptable, limiting_mode, intersection) =
                    reserve_factor(l_r, k_r, effective_lr_max, station_kr_allow);
                let epfm_k_j_ratio = prof.k_j_plane_strain.filter(|k| k.is_finite()).map(|kj| kj.max(0.0) / k_mat);
                let epfm_j_ratio = match (prof.j_mean, j_mat) {
                    (jm, Some(jmat)) if jm.is_finite() && jm >= 0.0 && jmat > 0.0 => Some(jm / jmat),
                    _ => None,
                };
                let f_opt3 = epfm_k_j_ratio.filter(|&kp| kp > 0.0).map(|kp| k_r / kp);
                step_points.push(FadPoint {
                    domain_id: prof.domain_id.clone(),
                    step_number: ms.increment,
                    frame_index: ms.frame_index,
                    increment: ms.converged_increment,
                    load_factor: ms.load_factor,
                    l_r,
                    k_r,
                    k_r_allow,
                    k_eff,
                    kr_source_used: KrSource::ElasticJe,
                    reserve_factor,
                    safety_margin,
                    acceptable,
                    limiting_mode,
                    intersection,
                    epfm_k_j_ratio,
                    epfm_j_ratio,
                    k_r_elastic: Some(k_r),
                    k_r_epfm: epfm_k_j_ratio,
                    f_opt3,
                    reaction_value,
                    delta_t0_k: None,
                    phi_factor: None,
                    k_r_primary: None,
                    k_r_secondary: None,
                    assessment_temp_k: fad.toughness.assessment_temp_k(),
                    k_mat: Some(k_mat),
                    sigma_ys: Some(sigma_ys),
                });
            }

            let selected_idx = match &fad.station_selection {
                StationSelection::Governing => pick_governing_index(&step_points),
                StationSelection::DomainId { domain_id } => step_points.iter().position(|pt| pt.domain_id == *domain_id),
                StationSelection::Annex9I => None,
            };
            if let Some(idx) = selected_idx
                && let Some(pt) = step_points.get(idx).cloned()
            {
                trajectory.push(pt);
            }

            if ms.increment == active_step_num {
                active_stations = step_points;
            }
        }

        let envelope_station = match &fad.station_selection {
            StationSelection::DomainId { domain_id } => Some(domain_id.as_str()),
            StationSelection::Governing | StationSelection::Annex9I => pick_governing_index(&active_stations)
                .and_then(|i| active_stations.get(i))
                .map(|p| p.domain_id.as_str())
                .or_else(|| trajectory.last().map(|p| p.domain_id.as_str()))
                .or_else(|| option3_curves.keys().next().map(String::as_str)),
        };
        option3_envelope = Some(envelope_station.and_then(|id| option3_curves.get(id)).cloned().unwrap_or_default());
    } else {
        let paired_elastic_je = if kr_source_effective == KrSource::ElasticJe {
            let pairing = elastic_pairing
                .ok_or_else(|| FfsError::param("fad/kr_source", "`elastic_je` requires a paired `fad/elastic_step` (or `option: \"option3\"`)"))?;
            Some(resolve_paired_elastic_je(
                pairing,
                material,
                ring_exclusion,
                elastic_override,
                &series.step_name,
                &series.increments,
                &profiles_by_step,
                diags,
            )?)
        } else {
            None
        };

        let mut annex9i_scratch: Vec<PreparedStation> = Vec::new();
        let mut step1_scratch: Vec<PreparedStation> = Vec::new();
        if kr_source_effective == KrSource::LinearScaledStep1Ki
            && let Some(fs) = first_step
        {
            step1_scratch.extend(prepared_stations.iter().filter(|s| s.increment == fs.increment).copied());
            if matches!(fad.station_selection, StationSelection::Annex9I) {
                step1_scratch.sort_by(|a, b| a.s_length.unwrap_or(0.0).total_cmp(&b.s_length.unwrap_or(0.0)));
            }
        }

        let mut flags_accum = FrontDiagFlags::default();
        let mut active_resolved_toughness: Option<ResolvedToughness> = None;

        for (step_idx, ms) in series.increments.iter().enumerate() {
            let Some((l_r, reaction_value)) = eval_step_lr(ms, diags) else {
                continue;
            };
            if step_idx == 0 && kr_source_effective == KrSource::LinearScaledStep1Ki && !step1_plastic_warned && (l_r >= 0.5 || nlgeom_active) {
                push_diag(
                    diags,
                    DiagnosticSeverity::Warning,
                    "ffs.epfm_step1_may_be_plastic",
                    "proportional scaling from Step-1 K_I assumes Increment 1 is linear-elastic; Step-1 L_r >= 0.5 or finite strain may introduce approximation",
                );
                step1_plastic_warned = true;
            }

            let step_slice_raw: Vec<PreparedStation> = prepared_stations.iter().filter(|s| s.increment == ms.increment).copied().collect();
            let step_slice: &[PreparedStation] = if matches!(fad.station_selection, StationSelection::Annex9I) {
                if step_slice_raw.len() < 2 {
                    return Err(FfsError::param(
                        "fad/station_mode",
                        format!("`annex9i` requires at least 2 crack-front stations at step {}", ms.increment),
                    ));
                }
                for st in &step_slice_raw {
                    let Some(sl) = st.s_length else {
                        return Err(FfsError::param("fad/station_mode", "`annex9i` requires finite `s_length` on all stations"));
                    };
                    if !sl.is_finite() {
                        return Err(FfsError::param("fad/station_mode", "`annex9i` requires finite `s_length` on all stations"));
                    }
                }
                annex9i_scratch.clear();
                annex9i_scratch.extend_from_slice(&step_slice_raw);
                annex9i_scratch.sort_by(|a, b| a.s_length.unwrap_or(0.0).total_cmp(&b.s_length.unwrap_or(0.0)));
                let total_len =
                    annex9i_scratch.last().and_then(|s| s.s_length).unwrap_or(0.0) - annex9i_scratch.first().and_then(|s| s.s_length).unwrap_or(0.0);
                if !total_len.is_finite() || total_len <= 0.0 {
                    return Err(FfsError::param("fad/station_mode", "`annex9i` requires positive total crack-front arc length"));
                }
                &annex9i_scratch
            } else {
                &step_slice_raw
            };

            let mut step_points = Vec::with_capacity(if matches!(fad.station_selection, StationSelection::Annex9I) { 1 } else { step_slice.len() });
            let ctx = FrontEvalContext {
                fad,
                effective_lr_max,
                sigma_ys,
                sigma_ys_curve: active_ys_curve,
                young,
                poisson,
                e_eff_toughness,
                opt2_eval: opt2_eval.as_ref(),
                kr_source_effective,
                l_r_raw: l_r,
                load_factor: ms.load_factor,
                lambda_1: first_step.map_or(1.0, |fs| fs.load_factor),
                step1_stations: if step1_scratch.is_empty() { None } else { Some(&step1_scratch) },
                paired_elastic_je: paired_elastic_je.as_ref(),
                all_profiles,
                step_number: ms.increment,
                frame_index: ms.frame_index,
                converged_increment: ms.converged_increment,
                reaction_value,
                kinematics: series.kinematics,
            };
            let res = evaluate_front_state(step_slice, &ctx, Some(&mut step_points), Some(&mut nonpositive_k_ids), &mut nonpositive_k_extra)?;

            flags_accum.merge(res.flags);
            if ms.increment == active_step_num {
                active_resolved_toughness = Some(ResolvedToughness {
                    k_mat: res.k_mat,
                    k_mat_uncapped: res.k_mat_uncapped,
                    j_mat: res.j_mat,
                    toughness_is_estimated,
                    e_eff_toughness,
                    delta_t0_k: res.delta_t0_k,
                    below_73k: res.flags.below_73k,
                    outside_e1921_window: res.flags.outside_e1921_window,
                    cvn_below_13_5j: base_toughness.cvn_below_13_5j,
                    cvn_us_above_200j: base_toughness.cvn_us_above_200j,
                });
            }

            if matches!(fad.station_selection, StationSelection::Annex9I) {
                if let Some(pt) = step_points.first().cloned() {
                    trajectory.push(pt);
                }
            } else {
                let selected_idx = match &fad.station_selection {
                    StationSelection::Governing => pick_governing_index(&step_points),
                    StationSelection::DomainId { domain_id } => step_points.iter().position(|pt| pt.domain_id == *domain_id),
                    StationSelection::Annex9I => None,
                };
                if let Some(idx) = selected_idx
                    && let Some(pt) = step_points.get(idx).cloned()
                {
                    trajectory.push(pt);
                }
            }

            if ms.increment == active_step_num {
                active_stations = step_points;
            }
        }

        let secondary_source = if fad.secondary_override.is_some() {
            SecondarySource::ManualOverride
        } else if flags_accum.used_auto_split {
            SecondarySource::AutoSplit
        } else {
            SecondarySource::None
        };
        if sigma_ys_exceeds_uts_warned {
            flags_accum.sigma_ys_exceeds_uts = false;
        }
        // `ffs.secondary.phi0_lr_sr_fallback` is already emitted upfront in `evaluate_fad`.
        flags_accum.phi0_lr_sr_fallback = false;
        emit_front_flags(flags_accum, all_profiles, diags);
        if let Some(active_t) = active_resolved_toughness {
            return finish_fad_summary(
                fad,
                series,
                active_frame,
                active_load_factor,
                kr_source_effective,
                effective_lr_max,
                active_t.k_mat,
                active_t.k_mat_uncapped,
                active_t.delta_t0_k,
                active_t.j_mat,
                toughness_is_estimated,
                sigma_ys,
                opt2_eval.as_ref(),
                None,
                trajectory,
                active_stations,
                &nonpositive_k_ids,
                nonpositive_k_extra,
                secondary_source,
                diags,
            );
        }
    }

    let secondary_source = if fad.secondary_override.is_some() { SecondarySource::ManualOverride } else { SecondarySource::None };
    finish_fad_summary(
        fad,
        series,
        active_frame,
        active_load_factor,
        kr_source_effective,
        effective_lr_max,
        k_mat,
        base_toughness.k_mat_uncapped,
        base_toughness.delta_t0_k,
        j_mat,
        toughness_is_estimated,
        sigma_ys,
        opt2_eval.as_ref(),
        option3_envelope,
        trajectory,
        active_stations,
        &nonpositive_k_ids,
        nonpositive_k_extra,
        secondary_source,
        diags,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_fad_summary(
    fad: &FadConfig,
    series: &DrivingForceSeries,
    active_frame: Option<usize>,
    active_load_factor: f64,
    kr_source_effective: KrSource,
    effective_lr_max: f64,
    k_mat: f64,
    k_mat_uncapped: Option<f64>,
    delta_t0_k: Option<f64>,
    j_mat: Option<f64>,
    toughness_is_estimated: bool,
    sigma_ys: f64,
    opt2_eval: Option<&Option2Evaluator>,
    option3_envelope: Option<Vec<[f64; 2]>>,
    trajectory: Vec<FadPoint>,
    active_stations: Vec<FadPoint>,
    nonpositive_k_ids: &[String],
    nonpositive_k_extra: usize,
    secondary_source: SecondarySource,
    diags: &mut Vec<FfsDiagnostic>,
) -> Result<FadSummary, FfsError> {
    if !nonpositive_k_ids.is_empty() {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.nonpositive_k",
            format!("negative effective stress intensity clamped to K_r = 0 on: {}", sample_ids_with_extra(nonpositive_k_ids, nonpositive_k_extra)),
        );
    }

    let active_verdict = if active_frame == Some(0) && series.is_nonlinear {
        Some(FadPoint {
            domain_id: String::new(),
            step_number: 0,
            frame_index: Some(0),
            increment: 0,
            load_factor: active_load_factor,
            l_r: 0.0,
            k_r: 0.0,
            k_r_allow: 1.0,
            k_eff: Some(0.0),
            kr_source_used: kr_source_effective,
            reserve_factor: None,
            safety_margin: None,
            acceptable: true,
            limiting_mode: LimitingMode::Unloaded,
            intersection: None,
            epfm_k_j_ratio: None,
            epfm_j_ratio: None,
            k_r_elastic: Some(0.0),
            k_r_epfm: Some(0.0),
            f_opt3: None,
            reaction_value: matches!(fad.lr_input, LrInput::ReactionRatio { .. }).then_some(0.0),
            delta_t0_k,
            phi_factor: None,
            k_r_primary: None,
            k_r_secondary: None,
            assessment_temp_k: fad.toughness.assessment_temp_k(),
            k_mat: Some(k_mat),
            sigma_ys: Some(sigma_ys),
        })
    } else if matches!(fad.station_selection, StationSelection::Annex9I) {
        active_stations.first().cloned()
    } else {
        let idx = match &fad.station_selection {
            StationSelection::Governing => pick_governing_index(&active_stations),
            StationSelection::DomainId { domain_id } => active_stations.iter().position(|pt| pt.domain_id == *domain_id),
            StationSelection::Annex9I => None,
        };
        idx.and_then(|i| active_stations.get(i).cloned())
    };

    let envelope = if let Some(opt3_env) = option3_envelope {
        opt3_env
    } else {
        let kr_allow_fn = |lr: f64| evaluate_fad_curve_with_ys(fad.option, lr, effective_lr_max, sigma_ys, opt2_eval);
        let mut env = Vec::with_capacity(FAD_CURVE_POINTS);
        for i in 0..FAD_CURVE_POINTS {
            let lr = effective_lr_max * (i as f64) / ((FAD_CURVE_POINTS - 1) as f64);
            let kr = kr_allow_fn(lr);
            env.push([lr, kr]);
        }
        env
    };

    Ok(FadSummary {
        option: fad.option,
        effective_lr_max,
        k_mat,
        k_mat_uncapped,
        delta_t0_k,
        j_mat,
        toughness_is_estimated,
        sigma_ys,
        sigma_uts: fad.sigma_uts,
        envelope,
        trajectory,
        active_stations,
        active_verdict,
        secondary_source,
    })
}

pub(crate) fn emit_front_flags(flags: FrontDiagFlags, all_profiles: &[StationProfile], diags: &mut Vec<FfsDiagnostic>) {
    if flags.negative_k_sr_clamped {
        push_diag(
            diags,
            DiagnosticSeverity::Info,
            "ffs.secondary.negative_k_clamped",
            "negative secondary stress intensity K_I^SR < 0 clamped to 0.0 per API 579-1 Para. 9.4.3.2 Step 9 (Phi = 1.0)",
        );
    }
    if flags.split_phi_clamped_nonpositive {
        push_diag(
            diags,
            DiagnosticSeverity::Info,
            "ffs.secondary_phi.clamped_nonpositive",
            "non-positive secondary stress intensity K_I^SR <= 0 clamped Phi = 1.0 per API 579-1 Para. 9.4.3.2 Step 9",
        );
    }
    if flags.split_phi0_sigma_ref_surrogate {
        push_diag(
            diags,
            DiagnosticSeverity::Info,
            "ffs.secondary_phi.sigma_ref_surrogate",
            "secondary_phi.flaw_size omitted; using 1/f_Opt1(L_r^SR) surrogate from sigma_ref_sr for Phi_0 instead of Eq. (9.12)-(9.14)",
        );
    }
    if flags.nonzero_shear {
        push_diag(
            diags,
            DiagnosticSeverity::Info,
            "ffs.mixed_mode.nonzero_shear",
            "nonzero Mode-II/Mode-III shear stress intensity included in coplanar mixed-mode K_eff",
        );
    }
    if flags.ignored_t11_sr {
        push_diag(
            diags,
            DiagnosticSeverity::Info,
            "ffs.annex9h.t11_sr_ignored_partitioned",
            "`secondary_override.t_11_sr` ignored under `partitioned` mode (FEA total `t_11_mean` used directly)",
        );
    }
    if let Some(idx) = flags.annex9i_governing_t11_profile_idx
        && let Some(prof) = all_profiles.get(idx)
    {
        push_diag(
            diags,
            DiagnosticSeverity::Info,
            "ffs.annex9h.annex9i_governing_t11",
            format!(
                "Annex 9I + Annex 9H selected conservative governing T-stress from `{}` (t_11_mean = {:.4e} Pa)",
                prof.domain_id, flags.annex9i_governing_t11_val
            ),
        );
    }
    if flags.below_73k {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.temperature.below_73k",
            "temperature below 73.15 K (-200 °C) is outside standard ferritic correlation range",
        );
    }
    if flags.outside_e1921_window {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.master_curve.outside_e1921_window",
            "assessment temperature is outside ASTM E1921 Master Curve window (T - T_0 outside [-50 K, +50 K])",
        );
    }
    if flags.phi0_lr_sr_fallback {
        push_diag(
            diags,
            DiagnosticSeverity::Info,
            "ffs.secondary.phi0_lr_sr_fallback",
            "secondary_override.flaw_size omitted; using 1/f_Opt1(L_r^SR) surrogate for Phi_0 instead of Eq. (9.12)-(9.14)",
        );
    }
    if flags.sigma_ys_exceeds_uts {
        push_diag(
            diags,
            DiagnosticSeverity::Warning,
            "ffs.sigma_ys_exceeds_uts",
            "cold-shock sigma_ys(T) exceeds sigma_uts; clamping sigma_flow = max(sigma_ys(T), (sigma_ys(T) + sigma_uts)/2) so L_r_max >= 1.0",
        );
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FrontDiagFlags {
    pub negative_k_sr_clamped: bool,
    pub split_phi_clamped_nonpositive: bool,
    pub split_phi0_sigma_ref_surrogate: bool,
    pub used_auto_split: bool,
    pub nonzero_shear: bool,
    pub ignored_t11_sr: bool,
    pub outside_e1921_window: bool,
    pub below_73k: bool,
    pub phi0_lr_sr_fallback: bool,
    pub sigma_ys_exceeds_uts: bool,
    pub annex9i_governing_t11_profile_idx: Option<usize>,
    pub annex9i_governing_t11_val: f64,
}

impl FrontDiagFlags {
    pub fn merge(&mut self, other: Self) {
        self.negative_k_sr_clamped |= other.negative_k_sr_clamped;
        self.split_phi_clamped_nonpositive |= other.split_phi_clamped_nonpositive;
        self.split_phi0_sigma_ref_surrogate |= other.split_phi0_sigma_ref_surrogate;
        self.used_auto_split |= other.used_auto_split;
        self.nonzero_shear |= other.nonzero_shear;
        self.ignored_t11_sr |= other.ignored_t11_sr;
        self.outside_e1921_window |= other.outside_e1921_window;
        self.below_73k |= other.below_73k;
        self.phi0_lr_sr_fallback |= other.phi0_lr_sr_fallback;
        self.sigma_ys_exceeds_uts |= other.sigma_ys_exceeds_uts;
        if self.annex9i_governing_t11_profile_idx.is_none() && other.annex9i_governing_t11_profile_idx.is_some() {
            self.annex9i_governing_t11_profile_idx = other.annex9i_governing_t11_profile_idx;
            self.annex9i_governing_t11_val = other.annex9i_governing_t11_val;
        }
    }
}

#[allow(dead_code)] // limiting_mode and acceptable are consumed by PR A2 mat.rs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrontEvalResult {
    pub k_mat: f64,
    pub k_mat_uncapped: Option<f64>,
    pub j_mat: Option<f64>,
    pub delta_t0_k: Option<f64>,
    pub max_load_factor: Option<f64>,
    pub limiting_mode: LimitingMode,
    pub acceptable: bool,
    pub flags: FrontDiagFlags,
}

pub(crate) struct FrontEvalContext<'a> {
    pub fad: &'a FadConfig,
    pub effective_lr_max: f64,
    pub sigma_ys: f64,
    pub sigma_ys_curve: Option<&'a [[f64; 2]]>,
    pub young: f64,
    pub poisson: f64,
    pub e_eff_toughness: f64,
    pub opt2_eval: Option<&'a Option2Evaluator>,
    pub kr_source_effective: KrSource,
    pub l_r_raw: f64,
    pub load_factor: f64,
    pub lambda_1: f64,
    pub step1_stations: Option<&'a [PreparedStation]>,
    pub paired_elastic_je: Option<&'a (BTreeMap<String, f64>, f64)>,
    pub all_profiles: &'a [StationProfile],
    pub step_number: usize,
    pub frame_index: Option<usize>,
    pub converged_increment: usize,
    pub reaction_value: Option<f64>,
    pub kinematics: KinematicsMode,
}

pub(crate) fn raw_k_for_station(st: &PreparedStation, st_idx: usize, ctx: &FrontEvalContext<'_>) -> (KrSource, Option<f64>) {
    match ctx.kr_source_effective {
        KrSource::Auto => {
            if let Some(ki) = st.k_i_mean {
                (KrSource::ElasticKi, Some(ki))
            } else {
                (KrSource::KjPlaneStrain, st.k_j_plane_strain)
            }
        }
        KrSource::ElasticKi => (KrSource::ElasticKi, st.k_i_mean),
        KrSource::ElasticJe => {
            let domain_id = ctx.all_profiles.get(st.profile_idx).map(|p| p.domain_id.as_str()).unwrap_or("");
            let k_e = ctx.paired_elastic_je.and_then(|(j_ref_by_domain, load_scale)| {
                j_ref_by_domain.get(domain_id).map(|&j_ref| {
                    let factor = load_scale * ctx.load_factor;
                    let j_e = factor * factor * j_ref;
                    libm::sqrt(ctx.e_eff_toughness * j_e)
                })
            });
            (KrSource::ElasticJe, k_e)
        }
        KrSource::LinearScaledStep1Ki => {
            let k_1 = ctx
                .step1_stations
                .and_then(|s1| {
                    let dom = ctx.all_profiles.get(st.profile_idx).map(|p| p.domain_id.as_str())?;
                    s1.get(st_idx)
                        .filter(|p| ctx.all_profiles.get(p.profile_idx).map(|pr| pr.domain_id.as_str()) == Some(dom))
                        .or_else(|| s1.iter().find(|cand| ctx.all_profiles.get(cand.profile_idx).is_some_and(|p| p.domain_id == dom)))
                })
                .and_then(|p| p.k_i_mean.or(p.k_j_plane_strain));
            let scaled = k_1.filter(|_| ctx.lambda_1 > 0.0).map(|k1| k1 * (ctx.load_factor / ctx.lambda_1));
            (KrSource::LinearScaledStep1Ki, scaled)
        }
        KrSource::KjPlaneStrain => (KrSource::KjPlaneStrain, st.k_j_plane_strain),
        KrSource::KjPlaneStress => (KrSource::KjPlaneStress, st.k_j_plane_stress),
    }
}

struct SplitPointInput {
    k_i_sr: f64,
    /// `(t_11_p, t_11_sr_clamped, delta_t0_min_k, local_toughness)` when Annex 9H is active.
    annex9h: Option<(f64, f64, Option<f64>, ToughnessInput)>,
}

#[allow(clippy::type_complexity)]
fn evaluate_station_or_front_point(
    k_i_p: f64,
    k_ii_p: f64,
    k_iii_p: f64,
    resolved: ResolvedToughness,
    split_input: Option<SplitPointInput>,
    ctx: &FrontEvalContext<'_>,
    flags: &mut FrontDiagFlags,
) -> Result<(f64, f64, f64, f64, Option<f64>, Option<f64>, Option<f64>, Option<f64>, Option<f64>, bool, LimitingMode, Option<[f64; 2]>), FfsError> {
    let fad = ctx.fad;
    let psf_p = fad.method_a_psf.map_or(1.0, |p| p.psf_p);
    let psf_sr = fad.method_a_psf.map_or(1.0, |p| p.psf_sr);
    let psf_k = fad.method_a_psf.map_or(1.0, |p| p.psf_k);
    let k_mat_eff = resolved.k_mat / psf_k;
    let kr_allow_fn = |lr: f64| evaluate_fad_curve_with_ys(fad.option, lr, ctx.effective_lr_max, ctx.sigma_ys, ctx.opt2_eval);

    if fad.mixed_mode && (k_ii_p != 0.0 || k_iii_p != 0.0) {
        flags.nonzero_shear = true;
    }
    let poisson = ctx.poisson;
    let combine_k = |k_i_term: f64, lam: f64| -> f64 {
        if fad.mixed_mode {
            let k2 = lam * psf_p * k_ii_p;
            let k3 = lam * psf_p * k_iii_p;
            libm::sqrt(k_i_term * k_i_term + k2 * k2 + (k3 * k3) / (1.0 - poisson))
        } else {
            k_i_term
        }
    };

    if let Some(sec) = fad.secondary_override {
        let k_i_sr_eff = if sec.mode == SecondaryMode::Additive && sec.k_i_sr < 0.0 {
            flags.negative_k_sr_clamped = true;
            0.0
        } else {
            sec.k_i_sr
        };
        let l_r_sr_base = sec.sigma_ref_sr / ctx.sigma_ys;
        let l_r_eff_1 = psf_p * ctx.l_r_raw;
        let l_r_sr_1 = psf_sr * l_r_sr_base;
        let phi_1 = if k_i_sr_eff > 0.0 {
            if sec.flaw_size_m.is_none() {
                flags.phi0_lr_sr_fallback = true;
            }
            sec_9_4_3_phi(l_r_eff_1, l_r_sr_1, psf_p * k_i_p, psf_sr * k_i_sr_eff, ctx.sigma_ys, sec.flaw_size_m, sec.plane_strain)
        } else {
            1.0
        };
        let k_eff_1 = combine_k(psf_p * k_i_p + phi_1 * psf_sr * k_i_sr_eff, 1.0);
        let k_r_1 = k_eff_1 / k_mat_eff;
        let k_r_allow_1 = kr_allow_fn(l_r_eff_1);
        let k_r_primary_unit = combine_k(psf_p * k_i_p, 1.0) / k_mat_eff;
        let k_r_secondary_1 = (phi_1 * psf_sr * k_i_sr_eff) / k_mat_eff;

        let (rf, sm, acc, mode, inter) = if k_i_sr_eff > 0.0 {
            first_crossing_reserve_factor(ctx.effective_lr_max, l_r_eff_1, k_r_primary_unit, |lam| {
                let lr_lam = lam * l_r_eff_1;
                let lam_sr = match sec.scaling {
                    SecondaryScaling::Constant => 1.0,
                    SecondaryScaling::ProportionalToLoadFactor => lam,
                };
                let lr_sr_lam = lam_sr * l_r_sr_base * psf_sr;
                let k_sr_lam = lam_sr * psf_sr * k_i_sr_eff;
                let phi_lam = sec_9_4_3_phi(lr_lam, lr_sr_lam, lam * psf_p * k_i_p, k_sr_lam, ctx.sigma_ys, sec.flaw_size_m, sec.plane_strain);
                let k_eff_lam = combine_k(lam * psf_p * k_i_p + phi_lam * k_sr_lam, lam);
                (lr_lam, k_eff_lam / k_mat_eff, kr_allow_fn(lr_lam))
            })
        } else {
            reserve_factor(l_r_eff_1, k_r_1, ctx.effective_lr_max, kr_allow_fn)
        };
        Ok((l_r_eff_1, k_r_1, k_r_allow_1, k_eff_1, Some(phi_1), Some(k_r_primary_unit), Some(k_r_secondary_1), rf, sm, acc, mode, inter))
    } else if let Some(sp) = split_input {
        flags.used_auto_split = true;
        if !sp.k_i_sr.is_finite() {
            return Err(FfsError::param("fad/secondary_phi", "non-finite secondary stress intensity K_I^SR"));
        }
        let l_r_eff_1 = psf_p * ctx.l_r_raw;
        let (k_i_sr_eff, l_r_sr_base, flaw_size_m, plane_strain, phi_1) = if sp.k_i_sr <= 0.0 {
            flags.split_phi_clamped_nonpositive = true;
            (0.0, 0.0, None, true, 1.0)
        } else {
            let Some(phi_cfg) = fad.secondary_phi else {
                return Err(FfsError::param(
                    "fad/secondary_phi",
                    "positive secondary K_I^SR > 0 requires `fad.secondary_phi` with either `flaw_size` or `sigma_ref_sr`",
                ));
            };
            let (l_r_sr_base, flaw_size_m) = if phi_cfg.flaw_size_m.is_some() {
                (0.0, phi_cfg.flaw_size_m)
            } else if let Some(sigma_ref_sr) = phi_cfg.sigma_ref_sr {
                flags.split_phi0_sigma_ref_surrogate = true;
                (sigma_ref_sr / ctx.sigma_ys, None)
            } else {
                return Err(FfsError::param(
                    "fad/secondary_phi",
                    "positive secondary K_I^SR > 0 requires either `flaw_size` or `sigma_ref_sr` in `fad.secondary_phi`",
                ));
            };
            let phi_1 =
                sec_9_4_3_phi(l_r_eff_1, psf_sr * l_r_sr_base, psf_p * k_i_p, psf_sr * sp.k_i_sr, ctx.sigma_ys, flaw_size_m, phi_cfg.plane_strain);
            (sp.k_i_sr, l_r_sr_base, flaw_size_m, phi_cfg.plane_strain, phi_1)
        };
        let k_eff_1 = psf_p * k_i_p + phi_1 * psf_sr * k_i_sr_eff;
        let k_r_1 = k_eff_1 / k_mat_eff;
        let k_r_allow_1 = kr_allow_fn(l_r_eff_1);
        let k_r_primary_unit = (psf_p * k_i_p) / k_mat_eff;
        let k_r_secondary_1 = (phi_1 * psf_sr * k_i_sr_eff) / k_mat_eff;

        let (rf, sm, acc, mode, inter) = if k_i_sr_eff > 0.0 || sp.annex9h.is_some() {
            let k_mat_eff_at = |lam: f64| -> f64 {
                if let Some((t11_p, t11_sr_clamped, delta_t0_min_k, local_toughness)) = sp.annex9h {
                    let dt0 = annex_9h_delta_t0(lam * t11_p + t11_sr_clamped, delta_t0_min_k);
                    resolve_toughness_full(local_toughness, fad.upper_shelf_cap, Some(dt0), ctx.young, ctx.poisson, ctx.sigma_ys)
                        .map_or(f64::NAN, |r| r.k_mat / psf_k)
                } else {
                    k_mat_eff
                }
            };
            first_crossing_reserve_factor(ctx.effective_lr_max, l_r_eff_1, k_r_primary_unit, |lam| {
                let lr_lam = lam * l_r_eff_1;
                let k_sr_lam = psf_sr * k_i_sr_eff;
                let phi_lam = if k_i_sr_eff > 0.0 {
                    sec_9_4_3_phi(lr_lam, psf_sr * l_r_sr_base, lam * psf_p * k_i_p, k_sr_lam, ctx.sigma_ys, flaw_size_m, plane_strain)
                } else {
                    1.0
                };
                let k_eff_lam = lam * psf_p * k_i_p + phi_lam * k_sr_lam;
                (lr_lam, k_eff_lam / k_mat_eff_at(lam), kr_allow_fn(lr_lam))
            })
        } else {
            reserve_factor(l_r_eff_1, k_r_1, ctx.effective_lr_max, kr_allow_fn)
        };
        Ok((l_r_eff_1, k_r_1, k_r_allow_1, k_eff_1, Some(phi_1), Some(k_r_primary_unit), Some(k_r_secondary_1), rf, sm, acc, mode, inter))
    } else {
        let l_r_eff = psf_p * ctx.l_r_raw;
        let k_eff_1 = combine_k(psf_p * k_i_p, 1.0);
        let k_r_1 = k_eff_1 / k_mat_eff;
        let k_r_allow_1 = kr_allow_fn(l_r_eff);
        let (rf, sm, acc, mode, inter) = reserve_factor(l_r_eff, k_r_1, ctx.effective_lr_max, kr_allow_fn);
        Ok((l_r_eff, k_r_1, k_r_allow_1, k_eff_1, None, None, None, rf, sm, acc, mode, inter))
    }
}

fn resolve_local_lr_max(ctx: &FrontEvalContext<'_>, local_ys: f64, flags: &mut FrontDiagFlags) -> f64 {
    let fad = ctx.fad;
    let local_lr_max = match (fad.l_r_max, fad.sigma_uts) {
        (Some(lrm), _) => lrm,
        (None, Some(uts)) => {
            if local_ys > uts {
                flags.sigma_ys_exceeds_uts = true;
            }
            let sigma_flow = local_ys.max(0.5 * (local_ys + uts));
            sigma_flow / local_ys
        }
        (None, None) => 1.0,
    };
    match ctx.opt2_eval {
        Some(Option2Evaluator::Bilinear { yield_stress, hardening_modulus, .. }) if *hardening_modulus == 0.0 => {
            local_lr_max.min(*yield_stress / local_ys)
        }
        Some(Option2Evaluator::Table { points, .. }) => {
            let last_stress = points.last().map_or(local_ys, |p| p.1);
            local_lr_max.min(last_stress / local_ys)
        }
        _ => local_lr_max,
    }
}

pub(crate) fn reaction_ratio_unsplit_error(is_nonlinear: bool) -> &'static str {
    if is_nonlinear {
        "`reaction_ratio` cannot be used on a nonlinear step with secondary thermal or initial-stress loads (`split_primary_secondary` is not supported on nonlinear steps); use `reference_stress` or `direct_load_ratio`"
    } else {
        "`reaction_ratio` cannot be used on an unsplit solve with secondary thermal, initial-stress, or nonzero prescribed-displacement loads; re-solve with `split_primary_secondary: true`"
    }
}

/// Slice-based, allocation-free front-state evaluator shared by `evaluate()` and `mat::evaluate_mat()`.
/// When `out_points` is `Some`, populates `FadPoint` entries for reporting; when `None`, performs zero heap allocations.
pub(crate) fn evaluate_front_state(
    stations: &[PreparedStation],
    ctx: &FrontEvalContext<'_>,
    mut out_points: Option<&mut Vec<FadPoint>>,
    mut nonpositive_k_ids: Option<&mut Vec<String>>,
    nonpositive_k_extra: &mut usize,
) -> Result<FrontEvalResult, FfsError> {
    let mut flags = FrontDiagFlags::default();
    let fad = ctx.fad;

    if fad.secondary_override.is_none() && fad.mixed_mode && stations.iter().any(|s| s.split.is_some()) {
        return Err(FfsError::param("fad/mixed_mode", "`mixed_mode` is not supported with primary/secondary split profiles"));
    }

    if matches!(fad.station_selection, StationSelection::Annex9I) {
        if stations.len() < 2 {
            return Err(FfsError::param("fad/station_mode", "`annex9i` requires at least 2 crack-front stations"));
        }
        let any_split = stations.iter().any(|s| s.split.is_some());
        let all_split = stations.iter().all(|s| s.split.is_some());
        let use_split = if fad.secondary_override.is_none() && any_split {
            if !all_split {
                return Err(FfsError::param(
                    "fad/station_mode",
                    "`annex9i` requires consistent primary/secondary split ring data across all crack-front stations",
                ));
            }
            if !matches!(ctx.kr_source_effective, KrSource::Auto | KrSource::ElasticKi) {
                return Err(FfsError::param(
                    "fad/kr_source",
                    "primary/secondary split evaluation requires `kr_source: \"auto\"` or `\"elastic_ki\"`",
                ));
            }
            true
        } else {
            false
        };

        let (t_kmat_opt, t_ys_opt) = if fad.temp_source == TempSource::StationField {
            let mut t_min = f64::INFINITY;
            let mut t_max = f64::NEG_INFINITY;
            for st in stations {
                let Some(t) = st.temperature_k.filter(|v| v.is_finite() && *v > 0.0) else {
                    return Err(FfsError::param(
                        "fad/temp_source",
                        format!("`temp_source: station_field` requires finite positive station temperature_k at step {}", ctx.step_number),
                    ));
                };
                t_min = t_min.min(t);
                t_max = t_max.max(t);
            }
            (Some(t_min), Some(t_max))
        } else {
            (fad.toughness.assessment_temp_k(), fad.toughness.assessment_temp_k())
        };
        let local_ys = match (t_ys_opt, ctx.sigma_ys_curve) {
            (Some(t), Some(_)) => crate::mat::eval_sigma_ys_curve(ctx.sigma_ys_curve, Some(ctx.sigma_ys), t)?,
            _ => ctx.sigma_ys,
        };
        let local_lr_max = resolve_local_lr_max(ctx, local_ys, &mut flags);
        let local_lr_raw = match &fad.lr_input {
            LrInput::ReferenceStress { sigma_ref_full } => ctx.load_factor.abs() * (*sigma_ref_full) / local_ys,
            _ => ctx.l_r_raw,
        };
        let local_toughness = match t_kmat_opt {
            Some(t) if fad.temp_source == TempSource::StationField => fad.toughness.with_assessment_temp_k(t),
            _ => fad.toughness,
        };

        let mut max_t11_eff = f64::NEG_INFINITY;
        let mut gov_t11_profile_idx: Option<usize> = None;
        let mut gov_t11_raw = 0.0_f64;
        let mut gov_split_t11: Option<(f64, f64)> = None;

        if let Some(ConstraintConfig::Api579Annex9H { .. }) = fad.constraint {
            if use_split {
                for st in stations {
                    let Some(sp) = st.split else { continue };
                    if !sp.t_11_primary.is_finite() || !sp.t_11_secondary.is_finite() {
                        return Err(FfsError::param(
                            "fad/constraint",
                            "`api579_annex9h` with `annex9i` requires finite split T-stresses on all crack-front stations",
                        ));
                    }
                    let t11_sr_clamped = sp.t_11_secondary.max(-0.4 * local_ys);
                    let eff = sp.t_11_primary + t11_sr_clamped;
                    if eff > max_t11_eff {
                        max_t11_eff = eff;
                        gov_t11_profile_idx = Some(st.profile_idx);
                        gov_t11_raw = sp.t_11_primary + sp.t_11_secondary;
                        gov_split_t11 = Some((sp.t_11_primary, t11_sr_clamped));
                    }
                }
            } else {
                let t11_sr_cap = match fad.secondary_override {
                    Some(sec) if sec.mode == SecondaryMode::Additive => sec.t_11_sr.map(|sr| sr.max(-0.4 * local_ys)).unwrap_or(0.0),
                    Some(sec) if sec.mode == SecondaryMode::Partitioned => {
                        if sec.t_11_sr.is_some() {
                            flags.ignored_t11_sr = true;
                        }
                        0.0
                    }
                    _ => 0.0,
                };
                for st in stations {
                    let Some(t11) = st.t_11_mean.filter(|v| v.is_finite()) else {
                        return Err(FfsError::param(
                            "fad/constraint",
                            "`api579_annex9h` with `annex9i` requires finite `t_11_mean` on all crack-front stations",
                        ));
                    };
                    let eff = t11 + t11_sr_cap;
                    if eff > max_t11_eff {
                        max_t11_eff = eff;
                        gov_t11_profile_idx = Some(st.profile_idx);
                        gov_t11_raw = t11;
                    }
                }
            }
            flags.annex9i_governing_t11_profile_idx = gov_t11_profile_idx;
            flags.annex9i_governing_t11_val = gov_t11_raw;
        }

        let delta_t0_k = fad.constraint.map(|ConstraintConfig::Api579Annex9H { delta_t0_min_k }| annex_9h_delta_t0(max_t11_eff, delta_t0_min_k));
        let resolved = resolve_toughness_full(local_toughness, fad.upper_shelf_cap, delta_t0_k, ctx.young, ctx.poisson, local_ys)?;
        flags.below_73k |= resolved.below_73k;
        flags.outside_e1921_window |= resolved.outside_e1921_window;

        let mut total_len = 0.0_f64;
        let mut integral_p = 0.0_f64;
        let mut integral_sr = 0.0_f64;
        let mut prev_s = 0.0_f64;
        let mut prev_kp = 0.0_f64;
        let mut prev_ksr = 0.0_f64;
        let mut used_src_first = KrSource::ElasticKi;

        for (i, st) in stations.iter().enumerate() {
            let Some(s_len) = st.s_length.filter(|s| s.is_finite()) else {
                return Err(FfsError::param("fad/station_mode", "`annex9i` requires finite `s_length` on all stations"));
            };
            let (k_p_raw, k_sr_val) = if use_split {
                let sp = st.split.ok_or_else(|| FfsError::param("fad/station_mode", "missing split data in `annex9i`"))?;
                if !sp.k_i_primary.is_finite() || !sp.k_i_secondary.is_finite() {
                    return Err(FfsError::param("fad/kr_source", format!("non-finite split K_I at step {} in `annex9i`", ctx.step_number)));
                }
                if i == 0 {
                    used_src_first = KrSource::ElasticKi;
                }
                (sp.k_i_primary, sp.k_i_secondary)
            } else {
                let (used_src, raw_k) = raw_k_for_station(st, i, ctx);
                if i == 0 {
                    used_src_first = used_src;
                }
                let Some(k_val) = raw_k.filter(|k| k.is_finite()) else {
                    return Err(FfsError::param(
                        "fad/kr_source",
                        format!("missing or non-finite K_eff for {used_src:?} at step {} in `annex9i`", ctx.step_number),
                    ));
                };
                let k_p_raw = match fad.secondary_override {
                    Some(sec) if sec.mode == SecondaryMode::Partitioned => k_val - sec.k_i_sr,
                    _ => k_val,
                };
                (k_p_raw, 0.0)
            };
            let k_p = if k_p_raw < 0.0 {
                if let Some(ids) = nonpositive_k_ids.as_deref_mut() {
                    if ids.len() < MAX_SAMPLE_IDS {
                        if let Some(p) = ctx.all_profiles.get(st.profile_idx) {
                            ids.push(p.domain_id.clone());
                        }
                    } else {
                        *nonpositive_k_extra += 1;
                    }
                }
                0.0
            } else {
                k_p_raw
            };
            if i > 0 {
                let ds = s_len - prev_s;
                if ds < 0.0 {
                    return Err(FfsError::param("fad/station_mode", "`annex9i` requires monotonic `s_length` ordering"));
                }
                integral_p += 0.5 * (prev_kp + k_p) * ds;
                if use_split {
                    integral_sr += 0.5 * (prev_ksr + k_sr_val) * ds;
                }
                total_len += ds;
            }
            prev_s = s_len;
            prev_kp = k_p;
            prev_ksr = k_sr_val;
        }
        if !total_len.is_finite() || total_len <= 0.0 {
            return Err(FfsError::param("fad/station_mode", "`annex9i` requires positive total crack-front arc length"));
        }
        let local_ctx = FrontEvalContext { sigma_ys: local_ys, effective_lr_max: local_lr_max, l_r_raw: local_lr_raw, ..*ctx };
        let k_i_bar = integral_p / total_len;
        let split_input = if use_split {
            let k_i_sr_bar = integral_sr / total_len;
            let annex9h = match (fad.constraint, gov_split_t11) {
                (Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k }), Some((t11_p, t11_sr_clamped))) => {
                    Some((t11_p, t11_sr_clamped, delta_t0_min_k, local_toughness))
                }
                _ => None,
            };
            Some(SplitPointInput { k_i_sr: k_i_sr_bar, annex9h })
        } else {
            None
        };
        let (l_r, k_r, k_r_allow, k_eff_val, phi_factor, k_r_primary, k_r_secondary, rf, sm, acc, mode, inter) =
            evaluate_station_or_front_point(k_i_bar, 0.0, 0.0, resolved, split_input, &local_ctx, &mut flags)?;

        if let Some(pts) = out_points.as_deref_mut() {
            pts.push(FadPoint {
                domain_id: "annex9i_front".to_string(),
                step_number: ctx.step_number,
                frame_index: ctx.frame_index,
                increment: ctx.converged_increment,
                load_factor: ctx.load_factor,
                l_r,
                k_r,
                k_r_allow,
                k_eff: Some(k_eff_val),
                kr_source_used: used_src_first,
                reserve_factor: rf,
                safety_margin: sm,
                acceptable: acc,
                limiting_mode: mode,
                intersection: inter,
                epfm_k_j_ratio: None,
                epfm_j_ratio: None,
                k_r_elastic: None,
                k_r_epfm: None,
                f_opt3: None,
                reaction_value: ctx.reaction_value,
                delta_t0_k: resolved.delta_t0_k,
                phi_factor,
                k_r_primary,
                k_r_secondary,
                assessment_temp_k: t_kmat_opt,
                k_mat: Some(resolved.k_mat),
                sigma_ys: Some(local_ys),
            });
        }

        return Ok(FrontEvalResult {
            k_mat: resolved.k_mat,
            k_mat_uncapped: resolved.k_mat_uncapped,
            j_mat: resolved.j_mat,
            delta_t0_k: resolved.delta_t0_k,
            max_load_factor: rf,
            limiting_mode: mode,
            acceptable: acc,
            flags,
        });
    }

    let mut gov_result: Option<FrontEvalResult> = None;
    let mut gov_l_r = 0.0_f64;
    let mut gov_k_r = 0.0_f64;

    for (i, st) in stations.iter().enumerate() {
        let domain_id = ctx.all_profiles.get(st.profile_idx).map(|p| p.domain_id.as_str()).unwrap_or("");
        if let StationSelection::DomainId { domain_id: target } = &fad.station_selection
            && domain_id != target
        {
            continue;
        }

        let station_temp = if fad.temp_source == TempSource::StationField {
            let Some(t) = st.temperature_k.filter(|v| v.is_finite() && *v > 0.0) else {
                return Err(FfsError::param(
                    "fad/temp_source",
                    format!(
                        "`temp_source: station_field` requires finite positive station temperature_k on `{domain_id}` at step {}",
                        ctx.step_number
                    ),
                ));
            };
            Some(t)
        } else {
            fad.toughness.assessment_temp_k()
        };
        let local_ys = match (station_temp, ctx.sigma_ys_curve) {
            (Some(t), Some(_)) => crate::mat::eval_sigma_ys_curve(ctx.sigma_ys_curve, Some(ctx.sigma_ys), t)?,
            _ => ctx.sigma_ys,
        };
        let local_lr_max = resolve_local_lr_max(ctx, local_ys, &mut flags);
        let local_lr_raw = match &fad.lr_input {
            LrInput::ReferenceStress { sigma_ref_full } => ctx.load_factor.abs() * (*sigma_ref_full) / local_ys,
            _ => ctx.l_r_raw,
        };
        let local_toughness = match station_temp {
            Some(t) if fad.temp_source == TempSource::StationField => fad.toughness.with_assessment_temp_k(t),
            _ => fad.toughness,
        };

        let use_split = fad.secondary_override.is_none() && st.split.is_some();
        if use_split && !matches!(ctx.kr_source_effective, KrSource::Auto | KrSource::ElasticKi) {
            return Err(FfsError::param("fad/kr_source", "primary/secondary split evaluation requires `kr_source: \"auto\"` or `\"elastic_ki\"`"));
        }

        let mut split_annex9h: Option<(f64, f64, Option<f64>, ToughnessInput)> = None;
        let delta_t0_k = match fad.constraint {
            Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k }) => {
                if use_split {
                    let sp = st.split.ok_or_else(|| FfsError::param("fad/constraint", "missing split data"))?;
                    if !sp.t_11_primary.is_finite() || !sp.t_11_secondary.is_finite() {
                        return Err(FfsError::param(
                            "fad/constraint",
                            format!("`api579_annex9h` requires finite split T-stresses on station `{domain_id}`"),
                        ));
                    }
                    let t11_sr_clamped = sp.t_11_secondary.max(-0.4 * local_ys);
                    split_annex9h = Some((sp.t_11_primary, t11_sr_clamped, delta_t0_min_k, local_toughness));
                    Some(annex_9h_delta_t0(sp.t_11_primary + t11_sr_clamped, delta_t0_min_k))
                } else {
                    let Some(t11) = st.t_11_mean.filter(|v| v.is_finite()) else {
                        return Err(FfsError::param(
                            "fad/constraint",
                            format!("`api579_annex9h` requires finite `t_11_mean` on station `{domain_id}`"),
                        ));
                    };
                    let t11_sr_cap = match fad.secondary_override {
                        Some(sec) if sec.mode == SecondaryMode::Additive => sec.t_11_sr.map(|sr| sr.max(-0.4 * local_ys)).unwrap_or(0.0),
                        Some(sec) if sec.mode == SecondaryMode::Partitioned => {
                            if sec.t_11_sr.is_some() {
                                flags.ignored_t11_sr = true;
                            }
                            0.0
                        }
                        _ => 0.0,
                    };
                    Some(annex_9h_delta_t0(t11 + t11_sr_cap, delta_t0_min_k))
                }
            }
            None => None,
        };
        let resolved = resolve_toughness_full(local_toughness, fad.upper_shelf_cap, delta_t0_k, ctx.young, ctx.poisson, local_ys)?;
        flags.below_73k |= resolved.below_73k;
        flags.outside_e1921_window |= resolved.outside_e1921_window;

        let (used_src, k_p_raw, split_input) = if use_split {
            let sp = st.split.ok_or_else(|| FfsError::param("fad/kr_source", "missing split data"))?;
            if !sp.k_i_primary.is_finite() || !sp.k_i_secondary.is_finite() {
                return Err(FfsError::param("fad/kr_source", format!("non-finite split K_I at step {} domain `{domain_id}`", ctx.step_number)));
            }
            (KrSource::ElasticKi, sp.k_i_primary, Some(SplitPointInput { k_i_sr: sp.k_i_secondary, annex9h: split_annex9h }))
        } else {
            let (used_src, raw_k) = raw_k_for_station(st, i, ctx);
            let Some(k_val) = raw_k.filter(|k| k.is_finite()) else {
                let hint = if ctx.kinematics == KinematicsMode::FiniteStrain && matches!(used_src, KrSource::ElasticKi) {
                    " (for FiniteStrain with inapplicable interaction integral, use KrSource::KjPlaneStrain)"
                } else {
                    ""
                };
                return Err(FfsError::param(
                    "fad/kr_source",
                    format!("missing or non-finite K_eff for {used_src:?} at step {} domain `{domain_id}`{hint}", ctx.step_number),
                ));
            };
            let k_p_raw = match fad.secondary_override {
                Some(sec) if sec.mode == SecondaryMode::Partitioned => k_val - sec.k_i_sr,
                _ => k_val,
            };
            (used_src, k_p_raw, None)
        };
        let k_i_p = if k_p_raw < 0.0 {
            if let Some(ids) = nonpositive_k_ids.as_deref_mut() {
                if ids.len() < MAX_SAMPLE_IDS {
                    ids.push(domain_id.to_string());
                } else {
                    *nonpositive_k_extra += 1;
                }
            }
            0.0
        } else {
            k_p_raw
        };

        let k_ii_p = if fad.mixed_mode { st.k_ii_mean.filter(|v| v.is_finite()).unwrap_or(0.0) } else { 0.0 };
        let k_iii_p = if fad.mixed_mode { st.k_iii_mean.filter(|v| v.is_finite()).unwrap_or(0.0) } else { 0.0 };
        let local_ctx = FrontEvalContext { sigma_ys: local_ys, effective_lr_max: local_lr_max, l_r_raw: local_lr_raw, ..*ctx };
        let (l_r, k_r, k_r_allow, k_eff_val, phi_factor, k_r_primary, k_r_secondary, rf, sm, acc, mode, inter) =
            evaluate_station_or_front_point(k_i_p, k_ii_p, k_iii_p, resolved, split_input, &local_ctx, &mut flags)?;

        let replace_gov = match gov_result {
            None => true,
            Some(prev) => match (rf, prev.max_load_factor) {
                (Some(a), Some(b)) => match a.total_cmp(&b) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => {
                        let r_a = libm::sqrt(l_r * l_r + k_r * k_r);
                        let r_b = libm::sqrt(gov_l_r * gov_l_r + gov_k_r * gov_k_r);
                        match r_b.total_cmp(&r_a) {
                            std::cmp::Ordering::Less => true,
                            std::cmp::Ordering::Greater => false,
                            std::cmp::Ordering::Equal => gov_l_r.total_cmp(&l_r) == std::cmp::Ordering::Less,
                        }
                    }
                },
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => false,
            },
        };
        if replace_gov {
            gov_l_r = l_r;
            gov_k_r = k_r;
            gov_result = Some(FrontEvalResult {
                k_mat: resolved.k_mat,
                k_mat_uncapped: resolved.k_mat_uncapped,
                j_mat: resolved.j_mat,
                delta_t0_k: resolved.delta_t0_k,
                max_load_factor: rf,
                limiting_mode: mode,
                acceptable: acc,
                flags,
            });
        }

        if let Some(pts) = out_points.as_deref_mut() {
            let epfm_k_j_ratio = st.k_j_plane_strain.filter(|k| k.is_finite()).map(|kj| kj.max(0.0) / resolved.k_mat);
            let epfm_j_ratio = match (st.j_mean, resolved.j_mat) {
                (jm, Some(jmat)) if jm.is_finite() && jm >= 0.0 && jmat > 0.0 => Some(jm / jmat),
                _ => None,
            };
            let k_elastic_scaled = ctx
                .paired_elastic_je
                .and_then(|(j_ref_by_domain, load_scale)| {
                    j_ref_by_domain.get(domain_id).map(|&j_ref| {
                        let factor = load_scale * ctx.load_factor;
                        libm::sqrt(ctx.e_eff_toughness * factor * factor * j_ref)
                    })
                })
                .or_else(|| {
                    ctx.step1_stations
                        .and_then(|s1| s1.iter().find(|cand| ctx.all_profiles.get(cand.profile_idx).is_some_and(|p| p.domain_id == domain_id)))
                        .and_then(|p| p.k_i_mean.or(p.k_j_plane_strain))
                        .filter(|_| ctx.lambda_1 > 0.0)
                        .map(|k1| k1 * (ctx.load_factor / ctx.lambda_1))
                });
            let k_r_elastic = k_elastic_scaled.filter(|k| k.is_finite()).map(|k| k.max(0.0) / resolved.k_mat);
            let k_r_epfm = epfm_k_j_ratio;
            let f_opt3 = match (k_r_elastic, k_r_epfm) {
                (Some(ke), Some(kp)) if kp > 0.0 => Some(ke / kp),
                _ => None,
            };
            pts.push(FadPoint {
                domain_id: domain_id.to_string(),
                step_number: ctx.step_number,
                frame_index: ctx.frame_index,
                increment: ctx.converged_increment,
                load_factor: ctx.load_factor,
                l_r,
                k_r,
                k_r_allow,
                k_eff: Some(k_eff_val),
                kr_source_used: used_src,
                reserve_factor: rf,
                safety_margin: sm,
                acceptable: acc,
                limiting_mode: mode,
                intersection: inter,
                epfm_k_j_ratio,
                epfm_j_ratio,
                k_r_elastic,
                k_r_epfm,
                f_opt3,
                reaction_value: ctx.reaction_value,
                delta_t0_k: resolved.delta_t0_k,
                phi_factor,
                k_r_primary,
                k_r_secondary,
                assessment_temp_k: station_temp,
                k_mat: Some(resolved.k_mat),
                sigma_ys: Some(local_ys),
            });
        }
    }

    if let Some(mut res) = gov_result {
        res.flags = flags;
        Ok(res)
    } else {
        let base = resolve_toughness_full(fad.toughness, fad.upper_shelf_cap, None, ctx.young, ctx.poisson, ctx.sigma_ys)?;
        Ok(FrontEvalResult {
            k_mat: base.k_mat,
            k_mat_uncapped: base.k_mat_uncapped,
            j_mat: base.j_mat,
            delta_t0_k: None,
            max_load_factor: None,
            limiting_mode: LimitingMode::Unloaded,
            acceptable: true,
            flags,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{SpreadStatus, StationProfile};
    use crate::{DrivingForceSeries, IncrementSample, RingExclusion, RingSample, StationSample, ToughnessInput};

    fn base_fad_input(
        kr_source: KrSource,
        kinematics: KinematicsMode,
        k_i: Option<f64>,
        j_val: f64,
    ) -> (DrivingForceSeries, MaterialInput, FadConfig, Vec<StationProfile>) {
        let station = StationSample {
            domain_id: "cf_0001".to_string(),
            front_nodes: vec![1, 2],
            focus_node: None,
            s_norm: 0.0,
            s_length: None,
            rings: vec![RingSample {
                ring: 1,
                j: j_val,
                k_i,
                k_ii: None,
                k_iii: None,
                t_11: None,
                t_33: None,
                k_i_primary: None,
                k_i_secondary: None,
                t_11_primary: None,
                t_11_secondary: None,
            }],
            interaction_stress_state: None,
            temperature_k: None,
        };
        let series = DrivingForceSeries {
            step_name: "Step1".to_string(),
            is_nonlinear: kinematics == KinematicsMode::FiniteStrain,
            kinematics,
            increments: vec![IncrementSample {
                increment: 1,
                frame_index: None,
                time_s: None,
                converged_increment: 1,
                load_factor: 1.0,
                stations: vec![station],
                reaction_scalar: None,
            }],
            active_frame: None,
            domains_truncated: false,
            step1_is_elastic: Some(true),
            planned_steps: Some(1),
            completed_steps: Some(1),
            reaction_truncated: false,
            reaction_bc_has_mpc: false,
            has_unsplit_secondary: false,
        };
        let material = MaterialInput {
            young: Some(210.0e9),
            poisson: Some(0.3),
            sigma_ys: Some(400.0e6),
            sigma_uts: Some(550.0e6),
            has_plasticity: false,
            model_curve: None,
            sigma_ys_curve: None,
            material_names: vec!["Steel".to_string()],
        };
        let mut fad = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.5 }, ToughnessInput::KMat { value: 50.0e6 });
        fad.kr_source = kr_source;
        fad.sigma_ys = Some(400.0e6);
        fad.sigma_uts = Some(550.0e6);
        let profile = StationProfile {
            domain_id: "cf_0001".to_string(),
            increment: 1,
            frame_index: None,
            front_nodes: vec![1, 2],
            focus_node: None,
            s_length: None,
            s_norm: 0.0,
            total_rings: 1,
            kept_rings: 1,
            excluded_rings: Vec::new(),
            j_mean: j_val,
            j_min: j_val,
            j_max: j_val,
            ring_spread: Some(0.0),
            spread_status: SpreadStatus::Good,
            k_i_mean: k_i,
            k_ii_mean: None,
            k_iii_mean: None,
            k_j_plane_strain: if j_val.is_finite() { Some((210.0e9 / (1.0 - 0.09) * j_val.max(0.0)).sqrt()) } else { None },
            k_j_plane_stress: if j_val.is_finite() { Some((210.0e9 * j_val.max(0.0)).sqrt()) } else { None },
            t_11_mean: None,
            t_33_mean: None,
            interaction_stress_state: None,
            temperature_k: None,
            time_s: None,
            rings: Vec::new(),
            split: None,
        };
        (series, material, fad, vec![profile])
    }

    #[test]
    fn missing_k_eff_returns_param_error_instead_of_zero_kr() {
        let (mut series, material, fad, mut profiles) = base_fad_input(KrSource::ElasticKi, KinematicsMode::FiniteStrain, Some(1.0e6), 1000.0);
        // Second station has k_i_mean = None (e.g. Inapplicable), bypassing the all-None pre-check.
        let mut p2 = profiles[0].clone();
        p2.domain_id = "cf_0002".to_string();
        p2.k_i_mean = None;
        profiles.push(p2);
        let mut s2 = series.increments[0].stations[0].clone();
        s2.domain_id = "cf_0002".to_string();
        s2.rings[0].k_i = None;
        series.increments[0].stations.push(s2);

        let prep = crate::profile::aggregate_profiles(&series, &material, RingExclusion::default(), Some((210.0e9, 0.3)));
        let mut diags = Vec::new();
        let err = evaluate_fad(
            &fad,
            &series,
            &material,
            RingExclusion::default(),
            Some((210.0e9, 0.3)),
            None,
            &prep.all_profiles,
            &prep.stations,
            1,
            None,
            1.0,
            &mut diags,
        )
        .unwrap_err();
        assert_eq!(err.path, Some("fad/kr_source"));
        assert!(err.to_string().contains("KjPlaneStrain"), "unexpected error: {err}");

        let (series2, material2, fad2, _profiles2) = base_fad_input(KrSource::KjPlaneStrain, KinematicsMode::SmallStrain, None, f64::NAN);
        let prep2 = crate::profile::aggregate_profiles(&series2, &material2, RingExclusion::default(), Some((210.0e9, 0.3)));
        let mut diags2 = Vec::new();
        let err2 = evaluate_fad(
            &fad2,
            &series2,
            &material2,
            RingExclusion::default(),
            Some((210.0e9, 0.3)),
            None,
            &prep2.all_profiles,
            &prep2.stations,
            1,
            None,
            1.0,
            &mut diags2,
        )
        .unwrap_err();
        assert_eq!(err2.path, Some("fad/kr_source"));
    }
}
