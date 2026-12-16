//! API 579-1 / ASME FFS-1 (2021) Annex 9J Minimum Allowable Temperature (MAT)
//! and Maximum Permissible Pressure (MPT) sweep kernel (strictly SI units).

use serde::{Deserialize, Serialize};

use crate::fad::{
    FadConfig, FadOption, FrontDiagFlags, FrontEvalContext, KrSource, LimitingMode, LrInput, StationSelection, TempSource, evaluate_front_state,
    raw_k_for_station,
};
use crate::input::{FfsAssessmentInput, MAX_RING_EXCLUSION, RingExclusion};
use crate::profile::{PreparedStation, aggregate_profiles};
use crate::report::{DiagnosticSeverity, FfsDiagnostic, FfsError, finalize_diagnostics, push_diag};
use crate::toughness::{ToughnessInput, resolve_toughness_full};

pub const MIN_MAT_SWEEP_POINTS: usize = 2;
pub const MAX_MAT_SWEEP_POINTS: usize = 100;
const DEFAULT_MAT_SWEEP_POINTS: usize = 25;

fn default_n_points() -> usize {
    DEFAULT_MAT_SWEEP_POINTS
}

/// Configuration for an API 579-1 Annex 9J MAT/MPT temperature-pressure sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatConfig {
    #[serde(rename = "t_min")]
    pub t_min_k: f64,
    #[serde(rename = "t_max")]
    pub t_max_k: f64,
    #[serde(default = "default_n_points")]
    pub n_points: usize,
    #[serde(default, rename = "ref_pressure", skip_serializing_if = "Option::is_none")]
    pub ref_pressure_pa: Option<f64>,
    pub fad: FadConfig,
}

impl MatConfig {
    /// Construct a `MatConfig` with default `n_points = 25` and `ref_pressure_pa = None`.
    pub fn new(t_min_k: f64, t_max_k: f64, fad: FadConfig) -> Self {
        Self { t_min_k, t_max_k, n_points: DEFAULT_MAT_SWEEP_POINTS, ref_pressure_pa: None, fad }
    }
}

/// Convergence and governing-mode classification at a single MAT/MPT temperature point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatPointStatus {
    Converged,
    SecondaryFractureAtZeroLoad,
    LimitLoadGoverned,
    DidNotConverge,
}

/// Single temperature point along an Annex 9J MAT/MPT envelope sweep (SI units).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MatPoint {
    #[serde(rename = "temp")]
    pub temp_k: f64,
    #[serde(rename = "k_mat")]
    pub k_mat_pa_sqrt_m: f64,
    #[serde(default, rename = "k_mat_uncapped", skip_serializing_if = "Option::is_none")]
    pub k_mat_uncapped_pa_sqrt_m: Option<f64>,
    #[serde(default, rename = "delta_t0", skip_serializing_if = "Option::is_none")]
    pub delta_t0_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_load_factor: Option<f64>,
    #[serde(default, rename = "p_allow", skip_serializing_if = "Option::is_none")]
    pub p_allow_pa: Option<f64>,
    pub limiting_mode: LimitingMode,
    pub status: MatPointStatus,
}

/// Complete Annex 9J MAT/MPT sweep report (SI units).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatReport {
    pub step: String,
    pub active_warp_step: usize,
    pub active_frame: Option<usize>,
    #[serde(default, rename = "mat", skip_serializing_if = "Option::is_none")]
    pub mat_k: Option<f64>,
    pub points: Vec<MatPoint>,
    pub diagnostics: Vec<FfsDiagnostic>,
}

fn with_assessment_temp(toughness: ToughnessInput, temp_k: f64) -> Option<ToughnessInput> {
    toughness.is_annex_9f().then(|| toughness.with_assessment_temp_k(temp_k))
}

fn emit_front_flags(flags: FrontDiagFlags, all_profiles: &[crate::profile::StationProfile], diags: &mut Vec<FfsDiagnostic>) {
    if flags.negative_k_sr_clamped {
        push_diag(
            diags,
            DiagnosticSeverity::Info,
            "ffs.secondary.negative_k_clamped",
            "negative secondary stress intensity K_I^SR < 0 clamped to 0.0 per API 579-1 Para. 9.4.3.2 Step 9 (Phi = 1.0)",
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

/// Evaluate an API 579-1 (2021) Annex 9J Minimum Allowable Temperature (MAT) and
/// Maximum Permissible Pressure (MPT) sweep on SI inputs.
/// Evaluate temperature-dependent yield strength $\sigma_{ys}(T)$ (Pa) from a monotonic
/// `(temp_k, sigma_ys_pa)` curve, falling back to `scalar_ys` when `curve` is `None`.
/// Temperatures outside the curve domain are clamped to the nearest endpoint.
pub fn eval_sigma_ys_curve(curve: Option<&[[f64; 2]]>, scalar_ys: Option<f64>, temp_k: f64) -> Result<f64, FfsError> {
    if !temp_k.is_finite() || temp_k <= 0.0 {
        return Err(FfsError::param("fad/assessment_temp", "temperature must be finite and > 0 K"));
    }
    if let Some(pts) = curve {
        if pts.is_empty() {
            return Err(FfsError::param("fad/sigma_ys_curve", "`sigma_ys_curve` must not be empty"));
        }
        for (i, &[t, ys]) in pts.iter().enumerate() {
            if !t.is_finite() || t <= 0.0 || !ys.is_finite() || ys <= 0.0 {
                return Err(FfsError::param("fad/sigma_ys_curve", "`sigma_ys_curve` entries must have finite positive temperature (K) and yield stress (Pa)"));
            }
            if i > 0 && t <= pts[i - 1][0] {
                return Err(FfsError::param("fad/sigma_ys_curve", "`sigma_ys_curve` temperatures must be strictly increasing"));
            }
        }
        if temp_k <= pts[0][0] {
            return Ok(pts[0][1]);
        }
        if temp_k >= pts[pts.len() - 1][0] {
            return Ok(pts[pts.len() - 1][1]);
        }
        let hi = pts.partition_point(|&[t, _]| t < temp_k).clamp(1, pts.len() - 1);
        let lo = hi - 1;
        let dt = pts[hi][0] - pts[lo][0];
        let w = if dt > 0.0 { (temp_k - pts[lo][0]) / dt } else { 0.0 };
        return Ok((1.0 - w) * pts[lo][1] + w * pts[hi][1]);
    }
    let ys = scalar_ys.ok_or_else(|| {
        FfsError::param("fad/sigma_ys", "yield strength could not be derived from crack-zone material; specify `fad/sigma_ys`")
    })?;
    if !ys.is_finite() || ys <= 0.0 {
        return Err(FfsError::param("fad/sigma_ys", "yield strength must be a positive finite number"));
    }
    Ok(ys)
}

pub fn evaluate_mat(input: &FfsAssessmentInput, config: &MatConfig) -> Result<MatReport, FfsError> {
    if let RingExclusion::Count { count } = input.ring_exclusion
        && count > MAX_RING_EXCLUSION
    {
        return Err(FfsError::param("exclude_inner_rings", format!("inner ring exclusion count must be at most {MAX_RING_EXCLUSION}, got {count}")));
    }

    if let Some(top_dom) = input.domain_id.as_deref()
        && let StationSelection::DomainId { domain_id: fad_dom } = &config.fad.station_selection
        && top_dom != fad_dom
    {
        return Err(FfsError::param(
            "domain_id",
            format!("conflicting `domain_id` (`{top_dom}`) and `fad/domain_id` (`{fad_dom}`); specify matching values or omit one"),
        ));
    }

    if !config.t_min_k.is_finite() || config.t_min_k <= 0.0 {
        return Err(FfsError::param("mat_sweep/t_min", "minimum sweep temperature must be a positive finite Kelvin value (> 0 K)"));
    }
    if !config.t_max_k.is_finite() || config.t_max_k < config.t_min_k {
        return Err(FfsError::param("mat_sweep/t_max", "maximum sweep temperature must be finite and >= `t_min`"));
    }
    if !(MIN_MAT_SWEEP_POINTS..=MAX_MAT_SWEEP_POINTS).contains(&config.n_points) {
        return Err(FfsError::param(
            "mat_sweep/n_points",
            format!("sweep point count must be between {MIN_MAT_SWEEP_POINTS} and {MAX_MAT_SWEEP_POINTS}, got {}", config.n_points),
        ));
    }
    if let Some(p_ref) = config.ref_pressure_pa
        && (!p_ref.is_finite() || p_ref <= 0.0)
    {
        return Err(FfsError::param("mat_sweep/ref_pressure", "reference pressure must be a positive finite number"));
    }

    let fad = &config.fad;
    if fad.option != FadOption::Option1 {
        return Err(FfsError::param("fad/option", "MAT/MPT sweep requires `option1` (API 579-1 Annex 9J Level 2)"));
    }
    fad.validate()?;
    if !matches!(fad.lr_input, LrInput::ReferenceStress { .. } | LrInput::DirectLoadRatio { .. }) {
        return Err(FfsError::param("fad/lr_mode", "MAT/MPT sweep supports `reference_stress` or `direct_load_ratio` only"));
    }
    if with_assessment_temp(fad.toughness, config.t_min_k).is_none() {
        return Err(FfsError::param(
            "fad/toughness_mode",
            "MAT/MPT sweep requires a temperature-dependent Annex 9F toughness model (`asme_exemption`, `cvn_option_b`, `cvn_option_c`, or `master_curve`)",
        ));
    }

    let young = fad.young.or(input.material.young).ok_or_else(|| {
        FfsError::param("fad/young", "Young's modulus could not be derived from an isotropic crack-zone material; specify `fad/young`")
    })?;
    if !young.is_finite() || young <= 0.0 {
        return Err(FfsError::param("fad/young", "Young's modulus must be a positive finite number"));
    }
    let poisson = fad.poisson.or(input.material.poisson).ok_or_else(|| {
        FfsError::param("fad/poisson", "Poisson's ratio could not be derived from an isotropic crack-zone material; specify `fad/poisson`")
    })?;
    if !poisson.is_finite() || !(poisson > -1.0 && poisson < 0.5) {
        return Err(FfsError::param("fad/poisson", "Poisson's ratio must satisfy -1.0 < poisson < 0.5"));
    }
    let active_ys_curve = fad.sigma_ys_curve.as_deref().or(input.material.sigma_ys_curve.as_deref());
    let sigma_ys = if let Some(ys) = fad.sigma_ys.or(input.material.sigma_ys) {
        ys
    } else if let Some(curve) = active_ys_curve {
        eval_sigma_ys_curve(Some(curve), None, config.t_min_k)?
    } else {
        return Err(FfsError::param("fad/sigma_ys", "yield strength could not be derived from crack-zone material; specify `fad/sigma_ys`"));
    };
    if !sigma_ys.is_finite() || sigma_ys <= 0.0 {
        return Err(FfsError::param("fad/sigma_ys", "yield strength must be a positive finite number"));
    }
    if let Some(uts) = fad.sigma_uts
        && uts < sigma_ys
        && active_ys_curve.is_none()
    {
        return Err(FfsError::param("fad/sigma_uts", "ultimate tensile strength must be greater than or equal to yield strength"));
    }

    let mut diags = Vec::new();
    if input.series.domains_truncated {
        push_diag(
            &mut diags,
            DiagnosticSeverity::Warning,
            "ffs.domains_truncated",
            "fracture solver output limits were reached; some crack-front stations or increments may be missing",
        );
    }

    let effective_lr_max = if let Some(lrm) = fad.l_r_max {
        lrm
    } else if let Some(uts) = fad.sigma_uts {
        if sigma_ys > uts {
            let sigma_flow = sigma_ys.max(0.5 * (sigma_ys + uts));
            sigma_flow / sigma_ys
        } else {
            (sigma_ys + uts) / (2.0 * sigma_ys)
        }
    } else {
        push_diag(
            &mut diags,
            DiagnosticSeverity::Warning,
            "ffs.default_lr_max",
            "neither `sigma_uts` nor `l_r_max` specified; using conservative plastic collapse cutoff L_r_max = 1.0",
        );
        1.0
    };

    let prep = aggregate_profiles(&input.series, &input.material, input.ring_exclusion, Some((young, poisson)));
    diags.extend(prep.diags);

    if let Some(top_dom) = input.domain_id.as_deref()
        && !prep.all_profiles.iter().any(|p| p.domain_id == top_dom)
    {
        return Err(FfsError::param(
            "domain_id",
            format!("domain `{top_dom}` was not found in fracture results for step `{}`", input.series.step_name),
        ));
    }

    let (active_warp_step, active_frame, active_load_factor) = if let Some(frame_idx) = input.series.active_frame {
        if frame_idx == 0 && input.series.is_nonlinear {
            return Err(FfsError::param("frame", "cannot run MAT/MPT sweep on unloaded frame 0"));
        } else if let Some(inc) = input.series.increments.iter().find(|m| m.frame_index == Some(frame_idx)) {
            (inc.increment, Some(frame_idx), inc.load_factor)
        } else {
            return Err(FfsError::param("frame", format!("frame {frame_idx} was not found in fracture results")));
        }
    } else if let Some(last) = input.series.increments.last() {
        (last.increment, last.frame_index, last.load_factor)
    } else {
        return Err(FfsError::other("no fracture increments available for MAT/MPT sweep"));
    };
    if !active_load_factor.is_finite() || active_load_factor <= 0.0 {
        return Err(FfsError::param("frame", "active load factor must be finite and positive for MAT/MPT sweep"));
    }

    let step_meta = prep
        .steps
        .iter()
        .find(|s| s.increment == active_warp_step)
        .ok_or_else(|| FfsError::other(format!("active step {active_warp_step} has no prepared station data")))?;
    let raw_slice = &prep.stations[step_meta.station_range.clone()];
    if raw_slice.is_empty() {
        return Err(FfsError::other(format!("no crack-front stations found for step {active_warp_step}")));
    }

    let mut annex9i_scratch: Vec<PreparedStation> = Vec::new();
    let step_slice: &[PreparedStation] = if matches!(fad.station_selection, StationSelection::Annex9I) {
        if raw_slice.len() < 2 {
            return Err(FfsError::param("fad/station_mode", "`annex9i` requires at least 2 crack-front stations"));
        }
        for st in raw_slice {
            let Some(sl) = st.s_length.filter(|v| v.is_finite()) else {
                return Err(FfsError::param("fad/station_mode", "`annex9i` requires finite `s_length` on all stations"));
            };
            let _ = sl;
        }
        annex9i_scratch.extend_from_slice(raw_slice);
        annex9i_scratch.sort_by(|a, b| a.s_length.unwrap_or(0.0).total_cmp(&b.s_length.unwrap_or(0.0)));
        let total_len =
            annex9i_scratch.last().and_then(|s| s.s_length).unwrap_or(0.0) - annex9i_scratch.first().and_then(|s| s.s_length).unwrap_or(0.0);
        if !total_len.is_finite() || total_len <= 0.0 {
            return Err(FfsError::param("fad/station_mode", "`annex9i` requires positive total crack-front arc length"));
        }
        &annex9i_scratch
    } else {
        raw_slice
    };

    if let StationSelection::DomainId { domain_id } = &fad.station_selection
        && !step_slice.iter().any(|st| prep.all_profiles.get(st.profile_idx).is_some_and(|p| p.domain_id == *domain_id))
    {
        return Err(FfsError::param("fad/domain_id", format!("domain `{domain_id}` was not found at step {active_warp_step}")));
    }

    let kr_source_effective = match fad.kr_source {
        KrSource::Auto => {
            if step_slice.iter().all(|s| s.k_i_mean.is_some()) {
                KrSource::ElasticKi
            } else {
                KrSource::KjPlaneStrain
            }
        }
        other => other,
    };

    let l_r_raw = match &fad.lr_input {
        LrInput::ReferenceStress { sigma_ref_full } => active_load_factor * (*sigma_ref_full / sigma_ys),
        LrInput::DirectLoadRatio { l_r_full } => active_load_factor * (*l_r_full),
        LrInput::ReactionRatio { .. } => {
            return Err(FfsError::param("fad/lr_mode", "MAT/MPT sweep supports `reference_stress` or `direct_load_ratio` only"));
        }
    };
    if !l_r_raw.is_finite() || l_r_raw < 0.0 {
        return Err(FfsError::param("fad/lr_mode", "effective primary load ratio L_r must be finite and non-negative"));
    }

    let e_eff_toughness = young / (1.0 - poisson * poisson);
    let first_step = input.series.increments.first();
    let mut step1_scratch: Vec<PreparedStation> = Vec::new();
    if kr_source_effective == KrSource::LinearScaledStep1Ki
        && let Some(fs) = first_step
    {
        step1_scratch.extend(prep.stations.iter().filter(|s| s.increment == fs.increment).copied());
        if matches!(fad.station_selection, StationSelection::Annex9I) {
            step1_scratch.sort_by(|a, b| a.s_length.unwrap_or(0.0).total_cmp(&b.s_length.unwrap_or(0.0)));
        }
    }

    let base_ctx = FrontEvalContext {
        fad,
        effective_lr_max,
        sigma_ys,
        sigma_ys_curve: active_ys_curve,
        young,
        poisson,
        e_eff_toughness,
        opt2_eval: None,
        kr_source_effective,
        l_r_raw,
        load_factor: active_load_factor,
        lambda_1: first_step.map_or(1.0, |fs| fs.load_factor),
        step1_stations: if step1_scratch.is_empty() { None } else { Some(&step1_scratch) },
        paired_elastic_je: None,
        all_profiles: &prep.all_profiles,
        step_number: active_warp_step,
        frame_index: active_frame,
        converged_increment: step_meta.converged_increment,
        reaction_value: step_meta.reaction_scalar,
        kinematics: input.series.kinematics,
    };

    // Reject zero primary driving force upfront (`ffs.mat.no_primary_load`).
    let mut max_primary_k = 0.0_f64;
    for (i, st) in step_slice.iter().enumerate() {
        if let StationSelection::DomainId { domain_id } = &fad.station_selection
            && prep.all_profiles.get(st.profile_idx).is_none_or(|p| p.domain_id != *domain_id)
        {
            continue;
        }
        let (_, raw_k) = raw_k_for_station(st, i, &base_ctx);
        if let Some(k_val) = raw_k.filter(|v| v.is_finite()) {
            let k_p = match fad.secondary_override {
                Some(sec) if sec.mode == crate::fad::SecondaryMode::Partitioned => k_val - sec.k_i_sr,
                _ => k_val,
            };
            max_primary_k = max_primary_k.max(k_p);
        }
        if fad.mixed_mode {
            max_primary_k = max_primary_k.max(st.k_ii_mean.unwrap_or(0.0).abs()).max(st.k_iii_mean.unwrap_or(0.0).abs());
        }
    }
    if l_r_raw <= 0.0 && max_primary_k <= 0.0 {
        return Err(FfsError::param(
            "mat_sweep",
            "ffs.mat.no_primary_load: primary driving force and primary L_r are both zero; cannot solve Annex 9J load factor",
        ));
    }

    let n = config.n_points;
    let mut points = Vec::with_capacity(n);
    let mut flags_accum = FrontDiagFlags::default();
    let mut mat_k: Option<f64> = None;

    let mut fad_t = fad.clone();
    fad_t.temp_source = TempSource::Scalar;
    fad_t.toughness =
        with_assessment_temp(fad.toughness, config.t_min_k).ok_or_else(|| FfsError::param("fad/toughness_mode", "unsupported toughness"))?;
    let base_toughness = resolve_toughness_full(fad_t.toughness, fad_t.upper_shelf_cap, None, young, poisson, sigma_ys)?;
    if base_toughness.cvn_below_13_5j {
        push_diag(
            &mut diags,
            DiagnosticSeverity::Warning,
            "ffs.cvn.below_13_5j",
            "full-size CVN energy < 13.5 J is outside API 579-1 Para. 9F.4.3.2 Option B recommended range",
        );
    }
    if base_toughness.cvn_us_above_200j {
        push_diag(
            &mut diags,
            DiagnosticSeverity::Warning,
            "ffs.cvn.cv_us_above_200j",
            "upper-shelf CVN energy > 200 J is outside API 579-1 Para. 9F.4.3.2 recommended range",
        );
    }

    for i in 0..n {
        let frac = (i as f64) / ((n - 1) as f64);
        let temp_k = if i + 1 == n { config.t_max_k } else { config.t_min_k + frac * (config.t_max_k - config.t_min_k) };
        fad_t.toughness =
            with_assessment_temp(fad.toughness, temp_k).ok_or_else(|| FfsError::param("fad/toughness_mode", "unsupported toughness"))?;
        let local_ys = eval_sigma_ys_curve(active_ys_curve, Some(sigma_ys), temp_k)?;
        let local_lr_max = if let Some(lrm) = fad.l_r_max {
            lrm
        } else if let Some(uts) = fad.sigma_uts {
            if local_ys > uts {
                flags_accum.sigma_ys_exceeds_uts = true;
            }
            let sigma_flow = local_ys.max(0.5 * (local_ys + uts));
            sigma_flow / local_ys
        } else {
            1.0
        };
        let local_lr_raw = match &fad.lr_input {
            LrInput::ReferenceStress { sigma_ref_full } => active_load_factor * (*sigma_ref_full / local_ys),
            _ => l_r_raw,
        };
        let ctx_t = FrontEvalContext {
            fad: &fad_t,
            sigma_ys: local_ys,
            effective_lr_max: local_lr_max,
            l_r_raw: local_lr_raw,
            ..base_ctx
        };
        let res = evaluate_front_state(step_slice, &ctx_t, None, None, &mut 0)?;
        flags_accum.merge(res.flags);

        let max_load_factor = res.max_load_factor.map(|rf| rf * active_load_factor);
        let status = match max_load_factor {
            None => {
                // Distinguish zero-load secondary fracture (unacceptable at lambda = 0) from solver failure.
                if fad.secondary_override.is_some() && !res.acceptable && res.limiting_mode == LimitingMode::Fracture {
                    MatPointStatus::SecondaryFractureAtZeroLoad
                } else {
                    MatPointStatus::DidNotConverge
                }
            }
            Some(_) if res.limiting_mode == LimitingMode::PlasticCollapse => MatPointStatus::LimitLoadGoverned,
            Some(_) => MatPointStatus::Converged,
        };

        let p_allow_pa = match (max_load_factor, config.ref_pressure_pa) {
            (Some(lam), Some(p_ref)) => Some(lam * p_ref),
            _ => None,
        };

        if mat_k.is_none() && max_load_factor.is_some_and(|lam| lam >= 1.0) {
            mat_k = Some(temp_k);
        }

        points.push(MatPoint {
            temp_k,
            k_mat_pa_sqrt_m: res.k_mat,
            k_mat_uncapped_pa_sqrt_m: res.k_mat_uncapped,
            delta_t0_k: res.delta_t0_k,
            max_load_factor,
            p_allow_pa,
            limiting_mode: res.limiting_mode,
            status,
        });
    }

    emit_front_flags(flags_accum, &prep.all_profiles, &mut diags);
    finalize_diagnostics(&mut diags);

    Ok(MatReport { step: input.series.step_name.clone(), active_warp_step, active_frame, mat_k, points, diagnostics: diags })
}
