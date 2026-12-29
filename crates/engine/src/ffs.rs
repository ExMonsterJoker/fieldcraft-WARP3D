//! Layer 6 Fitness-for-Service (FFS) adapter translating FieldCraft `Model`, `StaticResult`,
//! and `FractureData` into `ffs_part9` contracts, plus `FfsPanelContext` for UI panels.

use std::collections::{BTreeMap, BTreeSet};

pub use ffs_part9::{
    ConstraintConfig, DiagnosticSeverity, DrivingForceSeries, ElasticPairing, EvaluatedStep, FAD_CURVE_POINTS, FadConfig, FadOption, FadPoint,
    FadSummary, FfsAssessmentInput, FfsDiagnostic, FfsError, FfsMaterialDefaults, FfsReport, IncrementSample, KinematicsMode, KrSource, LimitingMode,
    LrInput, MAX_DIAGNOSTICS, MAX_RING_EXCLUSION, MatConfig, MatPoint, MatPointStatus, MatReport, MaterialInput, MethodAPsf, Option2Curve,
    ReactionComponent, RingExclusion, RingSample, SecondaryMode, SecondaryOverride, SecondaryPhiConfig, SecondaryScaling, SecondarySource,
    SplitMode1, SpreadStatus, StationProfile, StationSample, StationSelection, StepStationPoint, StressState, StressStrainCurve, TempSource,
    ToughnessInput, Ucs66Curve, UpperShelfCap, evaluate_fad_curve, evaluate_mat, reserve_factor, validate_table_points,
};
use fieldcraft_model::{BoundaryCondition, Elastic, InitialField, Load, Material, Model, Plastic, Procedure, SectionKind, Step, Target};
use fieldcraft_solver::StaticResult;
pub use fracture_engine::{DomainIntegralResult, InteractionStressState, RingIntegral};

use crate::Session;

/// Request parameters for evaluating FFS profiles and optional FAD on a solved step.
#[derive(Debug, Clone)]
pub struct FfsRequest {
    pub step: String,
    pub ring_exclusion: RingExclusion,
    pub active_frame: Option<usize>,
    pub fad: Option<FadConfig>,
    pub domain_id: Option<String>,
    pub step1_is_elastic: Option<bool>,
}

/// Optional paired linear-elastic reference step for Option 3 Mode A (or elastic $J_e$ scaling).
#[derive(Debug, Clone, Copy)]
pub struct ElasticReference<'a> {
    pub domains: &'a [DomainIntegralResult],
    pub load_scale: f64,
}

/// Consolidated read-only UI context for the FFS / FAD panels.
#[derive(Debug, Clone)]
pub struct FfsPanelContext {
    pub defaults: Option<FfsMaterialDefaults>,
    pub bc_sets: Vec<String>,
    pub elastic_steps: Vec<String>,
}

/// Single read-only context query for `ui-egui` FFS/FAD panels.
pub fn context(session: &Session, step: &str) -> FfsPanelContext {
    FfsPanelContext {
        defaults: material_defaults(session, step),
        bc_sets: reaction_bc_sets(session, step),
        elastic_steps: elastic_reference_steps(session, step),
    }
}

/// Extract crack-zone elastic/plastic defaults in SI for `step` in O(sections + |front_nodes|),
/// without calling `model.resolve()`.
pub fn material_defaults(session: &Session, step: &str) -> Option<FfsMaterialDefaults> {
    let fh = session.fracture_history(step)?;
    if !fh.has_domains() {
        return None;
    }
    Some(extract_material_defaults(&session.model, fh.iter_domains()))
}

/// Summarize ring-filtered crack-front profiles and spread status in SI, shared across `results.ffs`
/// and UI summary panels so displayed spread numbers stay identical.
pub fn summarize_fracture_spread(
    model: &Model,
    domains: &[DomainIntegralResult],
    ring_exclusion: RingExclusion,
) -> (Vec<StationProfile>, Option<f64>, SpreadStatus, Vec<FfsDiagnostic>) {
    build_station_profiles_with_override(model, domains, ring_exclusion, None)
}

/// Summarize ring-filtered crack-front profiles directly from stored [`StationFractureRecord`]
/// entries without cloning `DomainIntegralResult` values.
pub fn summarize_fracture_spread_stations(
    model: &Model,
    stations: &[fieldcraft_io::results::StationFractureRecord],
    ring_exclusion: RingExclusion,
) -> (Vec<StationProfile>, Option<f64>, SpreadStatus, Vec<FfsDiagnostic>) {
    build_station_profiles_iter(model, stations.iter().map(|s| &s.domain), ring_exclusion, None)
}

pub(crate) fn build_station_profiles_with_override(
    model: &Model,
    domains: &[DomainIntegralResult],
    ring_exclusion: RingExclusion,
    elastic_override: Option<(f64, f64)>,
) -> (Vec<StationProfile>, Option<f64>, SpreadStatus, Vec<FfsDiagnostic>) {
    build_station_profiles_iter(model, domains.iter(), ring_exclusion, elastic_override)
}

fn build_station_profiles_iter<'a>(
    model: &Model,
    domains: impl Iterator<Item = &'a DomainIntegralResult> + Clone,
    ring_exclusion: RingExclusion,
    elastic_override: Option<(f64, f64)>,
) -> (Vec<StationProfile>, Option<f64>, SpreadStatus, Vec<FfsDiagnostic>) {
    let (chosen, _, _) = select_crack_zone_material(model, domains.clone());
    let (young, poisson) = chosen
        .and_then(|(_, mat)| match mat.elastic {
            Some(Elastic::Isotropic { young, poisson }) => Some((Some(young), Some(poisson))),
            _ => None,
        })
        .unwrap_or((None, None));
    let material = MaterialInput {
        young,
        poisson,
        sigma_ys: None,
        sigma_uts: None,
        has_plasticity: false,
        model_curve: None,
        sigma_ys_curve: None,
        material_names: Vec::new(),
    };
    let series = DrivingForceSeries {
        step_name: String::new(),
        is_nonlinear: false,
        kinematics: KinematicsMode::SmallStrain,
        increments: domains_to_increments(model, domains),
        active_frame: None,
        domains_truncated: false,
        step1_is_elastic: None,
        planned_steps: None,
        completed_steps: None,
        reaction_truncated: false,
        reaction_bc_has_mpc: false,
        has_unsplit_secondary: false,
    };
    ffs_part9::build_station_profiles(&series, &material, ring_exclusion, elastic_override)
}

/// Sorted, deduplicated boundary-condition set names on `step` for `LrInput::ReactionRatio`.
pub fn reaction_bc_sets(session: &Session, step: &str) -> Vec<String> {
    let mut names: Vec<String> = session
        .model
        .step(step)
        .map(|st| st.boundary_conditions.iter().filter_map(|bc| session.model.boundary_condition(bc)?.target().set().map(str::to_string)).collect())
        .unwrap_or_default();
    names.sort();
    names.dedup();
    names
}

/// Sorted names of non-stale `Procedure::Static` steps with non-empty fracture results,
/// excluding `exclude_step`, for Option 3 FAD elastic-step pairing.
pub fn elastic_reference_steps(session: &Session, exclude_step: &str) -> Vec<String> {
    session
        .current_fracture_steps()
        .into_iter()
        .filter(|name| {
            *name != exclude_step
                && session.result(name).is_some()
                && session.model.step(name).is_some_and(|st| matches!(st.procedure, Procedure::Static {}))
        })
        .map(str::to_string)
        .collect()
}

/// Request parameters for evaluating an Annex 9J MAT/MPT temperature-pressure sweep.
#[derive(Debug, Clone)]
pub struct MatRequest {
    pub step: String,
    pub ring_exclusion: RingExclusion,
    pub active_frame: Option<usize>,
    pub domain_id: Option<String>,
    pub t_min_k: f64,
    pub t_max_k: f64,
    pub n_points: usize,
    pub ref_pressure_pa: Option<f64>,
    pub fad: FadConfig,
}

/// Evaluate complete crack-front fracture profiles and optional API 579-1 Part 9 Option 1 /
/// Option 2 / Option 3 FAD assessment on SI inputs, with an optional paired linear-elastic
/// reference step (`elastic_ref`).
pub fn evaluate_step_ffs_with_elastic(
    model: &Model,
    static_result: &StaticResult,
    domains: &[DomainIntegralResult],
    step_numbers: &[usize],
    domains_truncated: bool,
    req: &FfsRequest,
    elastic_ref: Option<ElasticReference<'_>>,
) -> Result<FfsReport, FfsError> {
    evaluate_step_ffs_with_profiles(model, static_result, domains, step_numbers, domains_truncated, req, elastic_ref).map(|(report, _)| report)
}

/// Evaluate FFS report and return all station profiles across increments so CSV export avoids
/// recomputing `build_station_profiles_with_override()`.
pub fn evaluate_step_ffs_with_profiles(
    model: &Model,
    static_result: &StaticResult,
    domains: &[DomainIntegralResult],
    step_numbers: &[usize],
    domains_truncated: bool,
    req: &FfsRequest,
    elastic_ref: Option<ElasticReference<'_>>,
) -> Result<(FfsReport, Vec<StationProfile>), FfsError> {
    evaluate_step_ffs_with_history(model, static_result, domains, step_numbers, domains_truncated, req, elastic_ref, None)
}

/// Evaluate FFS report using optional per-frame [`fieldcraft_io::results::StepFractureHistory`]
/// (carrying `time_s` and per-station `temperature_k`) and return all station profiles.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_step_ffs_with_history(
    model: &Model,
    static_result: &StaticResult,
    domains: &[DomainIntegralResult],
    step_numbers: &[usize],
    domains_truncated: bool,
    req: &FfsRequest,
    elastic_ref: Option<ElasticReference<'_>>,
    fracture_history: Option<&fieldcraft_io::results::StepFractureHistory>,
) -> Result<(FfsReport, Vec<StationProfile>), FfsError> {
    let (chosen, material_names, any_solid_plastic) = select_crack_zone_material(model, domains);
    let material = build_material_input(chosen, material_names, any_solid_plastic, static_result);

    let mut extra_diags = Vec::new();
    let series = if let Some(fh) = fracture_history.filter(|h| !h.frames.is_empty()) {
        build_series_from_history(model, static_result, fh, domains_truncated, req, &mut extra_diags)?
    } else {
        build_series(model, static_result, domains, step_numbers, domains_truncated, req, &mut extra_diags)?
    };
    let thermal_active = step_has_thermal_loading(model, &static_result.step, static_result, fracture_history);
    let has_split = fracture_history.is_some_and(|fh| fh.split_provenance.is_some());
    if !has_split && thermal_active && req.fad.as_ref().is_some_and(|f| f.secondary_override.is_none()) {
        extra_diags.push(FfsDiagnostic {
            severity: DiagnosticSeverity::Warning,
            code: "ffs.thermal_split_pr_b1_warning".into(),
            message: "thermal loads are active without `secondary_override`; PR B1 evaluates total K/J as primary until PR B2 adds dual-RHS F_P/F_SR splitting".into(),
        });
    }
    let elastic_pairing = elastic_ref.map(|eref| build_elastic_pairing(model, eref, &mut extra_diags)).transpose()?;

    let input = FfsAssessmentInput {
        series,
        material,
        ring_exclusion: req.ring_exclusion,
        domain_id: req.domain_id.clone(),
        fad: req.fad.clone(),
        elastic_pairing,
    };

    let (mut report, all_profiles) = ffs_part9::evaluate_with_profiles(&input)?;
    report.diagnostics.extend(extra_diags);
    ffs_part9::finalize_diagnostics(&mut report.diagnostics);
    Ok((report, all_profiles))
}

/// Evaluate complete crack-front fracture profiles and optional API 579-1 Part 9 Option 1 /
/// Option 2 / Option 3 FAD assessment from a canonical [`fieldcraft_io::results::StepFractureHistory`].
pub fn evaluate_step_ffs_from_history(
    model: &Model,
    static_result: &StaticResult,
    fh: &fieldcraft_io::results::StepFractureHistory,
    req: &FfsRequest,
    elastic_ref: Option<(&fieldcraft_io::results::StepFractureHistory, f64)>,
) -> Result<(FfsReport, Vec<StationProfile>), FfsError> {
    let (chosen, material_names, any_solid_plastic) = select_crack_zone_material(model, fh.iter_domains());
    let material = build_material_input(chosen, material_names, any_solid_plastic, static_result);
    let domains_truncated = fh.domains_truncated.unwrap_or(false);
    let mut extra_diags = Vec::new();
    let series = build_series_from_history(model, static_result, fh, domains_truncated, req, &mut extra_diags)?;
    let thermal_active = step_has_thermal_loading(model, &static_result.step, static_result, Some(fh));
    let has_split = fh.split_provenance.is_some();
    if !has_split && thermal_active && req.fad.as_ref().is_some_and(|f| f.secondary_override.is_none()) {
        extra_diags.push(FfsDiagnostic {
            severity: DiagnosticSeverity::Warning,
            code: "ffs.thermal_split_pr_b1_warning".into(),
            message: "thermal loads are active without `secondary_override`; PR B1 evaluates total K/J as primary until PR B2 adds dual-RHS F_P/F_SR splitting".into(),
        });
    }
    let elastic_domains: Option<Vec<DomainIntegralResult>> = elastic_ref.map(|(eh, _)| eh.iter_domains().cloned().collect());
    let elastic_pairing = match (&elastic_domains, elastic_ref) {
        (Some(doms), Some((_, load_scale))) => Some(build_elastic_pairing(model, ElasticReference { domains: doms, load_scale }, &mut extra_diags)?),
        _ => None,
    };

    let input = FfsAssessmentInput {
        series,
        material,
        ring_exclusion: req.ring_exclusion,
        domain_id: req.domain_id.clone(),
        fad: req.fad.clone(),
        elastic_pairing,
    };

    let (mut report, all_profiles) = ffs_part9::evaluate_with_profiles(&input)?;
    report.diagnostics.extend(extra_diags);
    ffs_part9::finalize_diagnostics(&mut report.diagnostics);
    Ok((report, all_profiles))
}

/// Evaluate an API 579-1 (2021) Annex 9J MAT/MPT sweep on a linear `Static` step or a verified
/// elastic Step-1 frame of a `NonlinearStatic` step.
pub fn evaluate_step_mat(session: &Session, req: &MatRequest) -> Result<MatReport, FfsError> {
    let step_def = session.model.step(&req.step).ok_or_else(|| FfsError::param("step", format!("step `{}` does not exist in model", req.step)))?;
    let static_result = match session.result(&req.step).map(|r| r.kind()) {
        Some(crate::results::Kind::Static(sr)) => sr,
        _ => return Err(FfsError::other(format!("step `{}` is not a static step with fracture results", req.step))),
    };
    let fh = session
        .fracture_history(&req.step)
        .filter(|h| h.has_domains())
        .ok_or_else(|| FfsError::other(format!("no fracture results are stored for step `{}`", req.step)))?;
    let step1_is_elastic = fh.step1_is_elastic;
    let domains_truncated = fh.domains_truncated.unwrap_or(false);

    let effective_frame = match &step_def.procedure {
        Procedure::Static {} | Procedure::CoupledTemperatureDisplacement {} => req.active_frame,
        Procedure::NonlinearStatic(_) => {
            if step1_is_elastic != Some(true) {
                return Err(FfsError::param(
                    "step",
                    format!(
                        "step `{}` is nonlinear and Step 1 is not verified linear-elastic; Annex 9J MAT/MPT requires a linear `Static` step or elastic Step-1",
                        req.step
                    ),
                ));
            }
            if let Some(frame) = req.active_frame
                && frame != 1
            {
                return Err(FfsError::param(
                    "frame",
                    format!("nonlinear step `{}` MAT/MPT sweep is restricted to elastic Frame 1 (got frame {frame})", req.step),
                ));
            }
            Some(1)
        }
        _ => return Err(FfsError::param("step", format!("step `{}` is not a static step", req.step))),
    };

    let ffs_req = FfsRequest {
        step: req.step.clone(),
        ring_exclusion: req.ring_exclusion,
        active_frame: effective_frame,
        fad: Some(req.fad.clone()),
        domain_id: req.domain_id.clone(),
        step1_is_elastic,
    };

    let (chosen, material_names, any_solid_plastic) = select_crack_zone_material(&session.model, fh.iter_domains());
    let material = build_material_input(chosen, material_names, any_solid_plastic, static_result);
    let mut extra_diags = Vec::new();
    let series = build_series_from_history(&session.model, static_result, fh, domains_truncated, &ffs_req, &mut extra_diags)?;

    let input = FfsAssessmentInput {
        series,
        material,
        ring_exclusion: req.ring_exclusion,
        domain_id: req.domain_id.clone(),
        fad: Some(req.fad.clone()),
        elastic_pairing: None,
    };
    let mut mat_cfg = MatConfig::new(req.t_min_k, req.t_max_k, req.fad.clone());
    mat_cfg.n_points = req.n_points;
    mat_cfg.ref_pressure_pa = req.ref_pressure_pa;

    let mut report = ffs_part9::evaluate_mat(&input, &mat_cfg)?;
    report.diagnostics.extend(extra_diags);
    ffs_part9::finalize_diagnostics(&mut report.diagnostics);
    Ok(report)
}

fn step_increment_count(step: &Step) -> usize {
    match &step.procedure {
        Procedure::Static {} => 1,
        Procedure::NonlinearStatic(nl) => ((1.0 / nl.initial_increment).round() as usize).clamp(1, nl.max_increments.max(1) as usize),
        _ => 1,
    }
}

fn select_crack_zone_material<'a, 'b>(
    model: &'a Model,
    domains: impl IntoIterator<Item = &'b DomainIntegralResult>,
) -> (Option<(&'a str, &'a Material)>, Vec<String>, bool) {
    let front_nodes: BTreeSet<u32> = domains.into_iter().flat_map(|d| d.front_nodes.iter().copied()).collect();

    let mut touching_mats: BTreeSet<String> = BTreeSet::new();
    let mut all_solid_mats: BTreeSet<String> = BTreeSet::new();
    let mut any_solid_plastic = false;

    for sec in model.sections().values() {
        if !matches!(sec.kind, SectionKind::Solid {}) {
            continue;
        }
        if let Some(mat) = model.material(&sec.material) {
            if mat.plastic.is_some() {
                any_solid_plastic = true;
            }
            all_solid_mats.insert(sec.material.clone());
            if !front_nodes.is_empty()
                && let Some(rset) = model.resolve_set_partial(&sec.set)
                && rset.elements.iter().any(|eid| model.element(*eid).is_some_and(|el| el.nodes.iter().any(|n| front_nodes.contains(n))))
            {
                touching_mats.insert(sec.material.clone());
            }
        }
    }

    let candidate_names: BTreeSet<String> = if !touching_mats.is_empty() { touching_mats } else { all_solid_mats };
    let mut candidates: Vec<(&'a str, &'a Material)> =
        candidate_names.iter().filter_map(|name| model.materials().get_key_value(name.as_str()).map(|(k, v)| (k.as_str(), v))).collect();

    candidates.sort_by(|(name_a, mat_a), (name_b, mat_b)| {
        let key = |mat: &Material| -> (bool, f64) {
            match mat.plastic.as_ref().map(Plastic::initial_yield) {
                Some(sy) if sy.is_finite() && sy > 0.0 => (false, sy),
                _ => (true, f64::INFINITY),
            }
        };
        let ka = key(mat_a);
        let kb = key(mat_b);
        ka.0.cmp(&kb.0).then_with(|| ka.1.total_cmp(&kb.1)).then_with(|| name_a.cmp(name_b))
    });

    let names: Vec<String> = candidate_names.into_iter().collect();
    (candidates.first().copied(), names, any_solid_plastic)
}

fn extract_material_defaults<'b>(model: &Model, domains: impl IntoIterator<Item = &'b DomainIntegralResult>) -> FfsMaterialDefaults {
    let (chosen, material_names, any_solid_plastic) = select_crack_zone_material(model, domains);
    let Some((_, mat)) = chosen else {
        return FfsMaterialDefaults {
            young: None,
            poisson: None,
            sigma_ys: None,
            has_plasticity: any_solid_plastic,
            option2_supported: false,
            material_names,
        };
    };

    let (young, poisson) = match mat.elastic {
        Some(Elastic::Isotropic { young, poisson }) => (Some(young), Some(poisson)),
        _ => (None, None),
    };
    let sigma_ys = mat.plastic.as_ref().map(Plastic::initial_yield).filter(|v| v.is_finite() && *v > 0.0);
    let has_plasticity = mat.plastic.is_some() || any_solid_plastic;
    let option2_supported = young.is_some() && is_option2_plastic_supported(mat.plastic.as_ref());

    FfsMaterialDefaults { young, poisson, sigma_ys, has_plasticity, option2_supported, material_names }
}

fn is_option2_plastic_supported(plastic: Option<&Plastic>) -> bool {
    match plastic {
        Some(Plastic::Bilinear { yield_stress, hardening_modulus, .. }) => {
            yield_stress.is_finite() && *yield_stress > 0.0 && hardening_modulus.is_finite() && *hardening_modulus >= 0.0
        }
        Some(Plastic::Table { points }) => {
            let pairs: Vec<(f64, f64)> = points.iter().map(|p| (p.strain, p.stress)).collect();
            validate_table_points(&pairs).is_ok()
        }
        Some(Plastic::JohnsonCook { .. }) | None => false,
    }
}

fn build_material_input(
    chosen: Option<(&str, &Material)>,
    material_names: Vec<String>,
    any_solid_plastic: bool,
    static_result: &StaticResult,
) -> MaterialInput {
    let (young, poisson, sigma_ys, mat_plastic) = match chosen {
        Some((_, mat)) => {
            let (e, nu) = match mat.elastic {
                Some(Elastic::Isotropic { young, poisson }) => (Some(young), Some(poisson)),
                _ => (None, None),
            };
            let sy = mat.plastic.as_ref().map(Plastic::initial_yield).filter(|v| v.is_finite() && *v > 0.0);
            (e, nu, sy, mat.plastic.as_ref())
        }
        None => (None, None, None, None),
    };
    let model_curve = match (young, mat_plastic) {
        (Some(e), Some(Plastic::Bilinear { yield_stress, hardening_modulus, .. })) => {
            Some(StressStrainCurve::Bilinear { young: e, yield_stress: *yield_stress, hardening_modulus: *hardening_modulus })
        }
        (Some(e), Some(Plastic::Table { points })) => {
            Some(StressStrainCurve::Table { young: e, points: points.iter().map(|p| (p.strain, p.stress)).collect() })
        }
        _ => None,
    };
    let has_plasticity = mat_plastic.is_some() || any_solid_plastic || static_result.elements.iter().any(|e| !e.plastic_strain.is_empty());

    MaterialInput { young, poisson, sigma_ys, sigma_uts: None, has_plasticity, model_curve, sigma_ys_curve: None, material_names }
}

fn to_ffs_stress_state(s: InteractionStressState) -> StressState {
    match s {
        InteractionStressState::PlaneStrain => StressState::PlaneStrain,
        InteractionStressState::PlaneStress => StressState::PlaneStress,
    }
}

fn focus_node_for_domain(d: &DomainIntegralResult) -> Option<u32> {
    if d.front_nodes.len() == 1 {
        d.front_nodes.first().copied()
    } else if d.front_nodes.len() >= 2 {
        d.front_nodes.get(d.front_nodes.len() / 2).copied()
    } else {
        None
    }
}

fn group_domains_by_step<'a>(model: &Model, domains: impl IntoIterator<Item = &'a DomainIntegralResult>) -> BTreeMap<usize, Vec<StationSample>> {
    let mut by_step_raw: BTreeMap<usize, Vec<&DomainIntegralResult>> = BTreeMap::new();
    for d in domains {
        by_step_raw.entry(d.step).or_default().push(d);
    }
    by_step_raw
        .into_iter()
        .map(|(step, mut step_domains)| {
            let all_s_pos = step_domains.iter().all(|d| d.s_position.is_some_and(f64::is_finite));
            if all_s_pos {
                step_domains.sort_by(|a, b| a.s_position.unwrap_or(0.0).total_cmp(&b.s_position.unwrap_or(0.0)));
            }
            const DUP_S_POS_TOL: f64 = 1.0e-12; // unit-factors: dimensionless s_position duplicate threshold
            let duplicate_s_pos = all_s_pos
                && step_domains.windows(2).any(|w| (w[1].s_position.unwrap_or(0.0) - w[0].s_position.unwrap_or(0.0)).abs() <= DUP_S_POS_TOL);
            let m = step_domains.len();
            let focus_nodes: Vec<Option<u32>> = step_domains.iter().map(|d| focus_node_for_domain(d)).collect();
            let coords: Vec<Option<[f64; 3]>> = focus_nodes.iter().map(|fn_id| fn_id.and_then(|id| model.node(id)).map(|n| n.xyz)).collect();
            let all_coords = m > 0 && !duplicate_s_pos && coords.iter().all(Option::is_some);
            let mut cum_lengths = Vec::with_capacity(if all_coords { m } else { 0 });
            if all_coords {
                cum_lengths.push(0.0_f64);
                for i in 1..m {
                    let prev = cum_lengths.last().copied().unwrap_or(0.0);
                    let dist = match (coords.get(i - 1).copied().flatten(), coords.get(i).copied().flatten()) {
                        (Some(a), Some(b)) => ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt(),
                        _ => 0.0,
                    };
                    cum_lengths.push(prev + dist);
                }
            }
            let total_len = cum_lengths.last().copied().unwrap_or(0.0);
            let stations = step_domains
                .into_iter()
                .enumerate()
                .map(|(i, d)| {
                    let focus_node = focus_nodes.get(i).copied().flatten();
                    let s_length = if all_coords { cum_lengths.get(i).copied() } else { None };
                    let fallback_s =
                        || d.s_position.filter(|v| v.is_finite()).unwrap_or_else(|| if m <= 1 { 0.0 } else { (i as f64) / ((m - 1) as f64) });
                    const MIN_ARC_LEN: f64 = 1.0e-12; // unit-factors: dimensionless arc-length threshold
                    let s_norm = if all_coords && total_len > MIN_ARC_LEN {
                        cum_lengths.get(i).map_or_else(fallback_s, |s| s / total_len)
                    } else {
                        fallback_s()
                    };
                    StationSample {
                        domain_id: d.domain_id.clone(),
                        front_nodes: d.front_nodes.clone(),
                        focus_node,
                        s_norm,
                        s_length,
                        rings: d
                            .rings
                            .iter()
                            .map(|r| RingSample {
                                ring: r.ring,
                                j: r.j,
                                k_i: r.k_i,
                                k_ii: r.k_ii,
                                k_iii: r.k_iii,
                                t_11: r.t_11,
                                t_33: r.t_33,
                                k_i_primary: None,
                                k_i_secondary: None,
                                t_11_primary: None,
                                t_11_secondary: None,
                            })
                            .collect(),
                        interaction_stress_state: d.interaction_stress_state.map(to_ffs_stress_state),
                        temperature_k: None,
                    }
                })
                .collect();
            (step, stations)
        })
        .collect()
}

fn domains_to_increments<'a>(model: &Model, domains: impl IntoIterator<Item = &'a DomainIntegralResult>) -> Vec<IncrementSample> {
    group_domains_by_step(model, domains)
        .into_iter()
        .map(|(step, stations)| IncrementSample {
            increment: step,
            frame_index: None,
            time_s: None,
            converged_increment: step,
            load_factor: 1.0,
            stations,
            reaction_scalar: None,
        })
        .collect()
}

fn check_bc_set_mpc(model: &Model, step_name: &str, bc_nodes: &BTreeSet<u32>) -> bool {
    let bc_iter: Box<dyn Iterator<Item = &BoundaryCondition>> = match model.step(step_name) {
        Some(step) => Box::new(step.boundary_conditions.iter().filter_map(|name| model.boundary_condition(name))),
        None => Box::new(model.boundary_conditions().values()),
    };
    for bc in bc_iter {
        if let BoundaryCondition::Symmetry { target: Target::Set(set_name), plane } = bc
            && plane.axis().is_none()
            && let Some(rset) = model.resolve_set_partial(set_name)
            && rset.nodes.iter().any(|n| bc_nodes.contains(n))
        {
            return true;
        }
    }
    false
}

fn sum_reaction_scalar(vec: [f64; 3], component: ReactionComponent) -> f64 {
    match component {
        ReactionComponent::X => vec[0].abs(),
        ReactionComponent::Y => vec[1].abs(),
        ReactionComponent::Z => vec[2].abs(),
        ReactionComponent::Magnitude => (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt(),
    }
}

struct ReactionSpec {
    component: ReactionComponent,
    node_indices: BTreeSet<usize>,
    bc_nodes: BTreeSet<u32>,
    has_mpc: bool,
}

fn resolve_reaction_spec(model: &Model, static_result: &StaticResult, req: &FfsRequest) -> Result<Option<ReactionSpec>, FfsError> {
    let Some(LrInput::ReactionRatio { bc_set, component, limit_load }) = req.fad.as_ref().map(|f| &f.lr_input) else {
        return Ok(None);
    };
    if !limit_load.is_finite() || *limit_load <= 0.0 {
        return Err(FfsError::param("fad/limit_load", "`limit_load` must be a positive finite number"));
    }
    let Some(rset) = model.resolve_set_partial(bc_set) else {
        return Err(FfsError::param("fad/bc_set", format!("set `{bc_set}` does not exist")));
    };
    let node_indices: BTreeSet<usize> = rset.nodes.iter().filter_map(|l| static_result.nodes.binary_search(l).ok()).collect();
    if node_indices.is_empty() {
        return Err(FfsError::param("fad/bc_set", format!("set `{bc_set}` has no nodes in solved step `{}`", req.step)));
    }
    let bc_nodes: BTreeSet<u32> = rset.nodes.iter().copied().collect();
    let has_mpc = check_bc_set_mpc(model, &static_result.step, &bc_nodes);
    Ok(Some(ReactionSpec { component: *component, node_indices, bc_nodes, has_mpc }))
}

fn step_has_thermal_loading(
    model: &Model,
    step_name: &str,
    static_result: &StaticResult,
    fh: Option<&fieldcraft_io::results::StepFractureHistory>,
) -> bool {
    static_result.temperature.is_some()
        || static_result.thermal_state.as_ref().is_some_and(|ts| ts.field.is_some())
        || fh.is_some_and(|h| h.frames.iter().any(|f| f.stations.iter().any(|s| s.temperature_k.is_some())))
        || model.step(step_name).is_some_and(|st| {
            matches!(st.procedure, Procedure::CoupledTemperatureDisplacement {})
                || st.loads.iter().any(|l| matches!(model.load(l), Some(Load::Temperature { .. })))
        })
}

fn step_has_secondary_loads(
    model: &Model,
    step_name: &str,
    static_result: &StaticResult,
    fh: Option<&fieldcraft_io::results::StepFractureHistory>,
) -> bool {
    let thermal_active = step_has_thermal_loading(model, step_name, static_result, fh);
    let initial_stress_active = model.initial_fields().values().any(|f| matches!(f, InitialField::Stress { .. }));
    let step = model.step(step_name);
    let is_nonlinear = step.is_some_and(|st| matches!(st.procedure, Procedure::NonlinearStatic(_)));
    let nonzero_disp_bc = !is_nonlinear
        && step.is_some_and(|st| {
            st.boundary_conditions.iter().filter_map(|n| model.boundary_condition(n)).any(|bc| match bc {
                BoundaryCondition::Displacement { values, .. } => values.iter().flatten().any(|&v| v != 0.0),
                BoundaryCondition::Cylindrical { radial, axial, tangential, .. } => {
                    [radial, axial, tangential].into_iter().flatten().any(|&v| v != 0.0)
                }
                _ => false,
            })
        });
    thermal_active || initial_stress_active || nonzero_disp_bc
}

fn build_series_from_history(
    model: &Model,
    static_result: &StaticResult,
    fh: &fieldcraft_io::results::StepFractureHistory,
    domains_truncated: bool,
    req: &FfsRequest,
    _extra_diags: &mut Vec<FfsDiagnostic>,
) -> Result<DrivingForceSeries, FfsError> {
    let is_nonlinear = static_result.nonlinear.is_some();
    if !is_nonlinear && req.active_frame.is_some() && fh.frames.len() <= 1 && fh.frames.first().is_none_or(|f| f.time_s.is_none()) {
        return Err(FfsError::param("frame", format!("step `{}` is a linear static step: it has one state and no frames", req.step)));
    }
    if let Some(hist) = static_result.nonlinear.as_ref()
        && let Some(frame_idx) = req.active_frame
        && hist.frames.get(frame_idx).is_none()
        && !fh.frames.iter().any(|f| f.frame_index == frame_idx)
    {
        return Err(FfsError::param(
            "frame",
            format!("step `{}` has frames 0 to {}; there is no frame {frame_idx}", req.step, hist.frames.len().saturating_sub(1)),
        ));
    }
    let kinematics =
        if model.step(&static_result.step).is_some_and(|s| matches!(s.procedure, Procedure::NonlinearStatic(ref nl) if nl.nonlinear_geometry)) {
            KinematicsMode::FiniteStrain
        } else {
            KinematicsMode::SmallStrain
        };
    let reaction_spec = resolve_reaction_spec(model, static_result, req)?;
    let has_unsplit_secondary = fh.split_provenance.is_none() && step_has_secondary_loads(model, &static_result.step, static_result, Some(fh));
    let mut reaction_truncated = false;
    let converged_incs: Vec<_> =
        static_result.nonlinear.as_ref().map_or_else(Vec::new, |hist| hist.increments.iter().filter(|inc| inc.converged).collect());

    let mut increments = Vec::with_capacity(fh.frames.len());
    for (idx, frame) in fh.frames.iter().enumerate() {
        let doms: Vec<DomainIntegralResult> = frame.stations.iter().map(|s| s.domain.clone()).collect();
        let grouped = group_domains_by_step(model, &doms);
        let mut stations = grouped.into_values().next().unwrap_or_default();
        let temp_by_domain: BTreeMap<&str, Option<f64>> =
            frame.stations.iter().map(|rec| (rec.domain.domain_id.as_str(), rec.temperature_k)).collect();
        let split_by_domain: BTreeMap<&str, BTreeMap<usize, &fieldcraft_io::results::SplitRingSample>> = frame
            .stations
            .iter()
            .filter_map(|rec| rec.split_rings.as_deref().map(|sr| (rec.domain.domain_id.as_str(), sr.iter().map(|s| (s.ring, s)).collect())))
            .collect();
        for st in &mut stations {
            if let Some(&t) = temp_by_domain.get(st.domain_id.as_str()) {
                st.temperature_k = t;
            }
            if let Some(sr_map) = split_by_domain.get(st.domain_id.as_str()) {
                for ring in &mut st.rings {
                    if let Some(sr) = sr_map.get(&ring.ring) {
                        ring.k_i_primary = Some(sr.k_i_primary);
                        ring.k_i_secondary = Some(sr.k_i_secondary);
                        ring.t_11_primary = Some(sr.t_11_primary);
                        ring.t_11_secondary = Some(sr.t_11_secondary);
                    }
                }
            }
        }
        let reaction_scalar = if let Some(ref rspec) = reaction_spec {
            if fh.split_provenance.is_some() {
                let Some(rxn) = frame.primary_reaction.as_deref().or(fh.primary_reaction.as_deref()) else {
                    return Err(FfsError::param(
                        "fad/lr_mode",
                        format!("`reaction_ratio` on split step `{}` requires stored `primary_reaction`", req.step),
                    ));
                };
                let sum = rxn
                    .iter()
                    .filter(|(label, _)| rspec.bc_nodes.contains(label))
                    .fold([0.0; 3], |acc, (_, r)| [acc[0] + r[0], acc[1] + r[1], acc[2] + r[2]]);
                Some(sum_reaction_scalar(sum, rspec.component))
            } else if has_unsplit_secondary {
                None
            } else if !is_nonlinear && !static_result.reaction.is_empty() {
                let sum = rspec
                    .node_indices
                    .iter()
                    .filter_map(|&idx| static_result.reaction.get(idx))
                    .fold([0.0; 3], |acc, r| [acc[0] + r[0], acc[1] + r[1], acc[2] + r[2]]);
                Some(sum_reaction_scalar(sum, rspec.component))
            } else if is_nonlinear && let Some(nl) = static_result.nonlinear.as_ref() {
                let fi = if frame.frame_index > 0 && frame.frame_index < nl.frames.len() {
                    Some(frame.frame_index)
                } else {
                    nl.frames.get(idx + 1).map(|_| idx + 1)
                };
                match fi.and_then(|i| nl.frames.get(i)) {
                    None => {
                        reaction_truncated = true;
                        None
                    }
                    Some(nl_frame) if nl_frame.reaction.is_empty() => None,
                    Some(nl_frame) => {
                        let sum = nl_frame
                            .reaction
                            .iter()
                            .filter(|(i, _)| rspec.node_indices.contains(i))
                            .fold([0.0; 3], |acc, (_, r)| [acc[0] + r[0], acc[1] + r[1], acc[2] + r[2]]);
                        Some(sum_reaction_scalar(sum, rspec.component))
                    }
                }
            } else {
                return Err(FfsError::param("fad/lr_mode", format!("`reaction_ratio` on step `{}` has no primary-only reactions stored", req.step)));
            }
        } else {
            None
        };
        let inc_num = frame.stations.first().map(|s| s.domain.step).filter(|&s| s > 0).unwrap_or(if is_nonlinear {
            frame.frame_index.max(idx + 1)
        } else {
            idx + 1
        });
        let converged_increment = if is_nonlinear {
            frame.frame_index.checked_sub(1).and_then(|p| converged_incs.get(p)).map_or(frame.frame_index.max(inc_num), |inc| inc.number)
        } else {
            inc_num
        };
        increments.push(IncrementSample {
            increment: inc_num,
            frame_index: Some(frame.frame_index),
            time_s: frame.time_s,
            converged_increment,
            load_factor: frame.load_factor,
            stations,
            reaction_scalar,
        });
    }
    let (planned_steps, completed_steps) = if is_nonlinear {
        let planned = model.step(&static_result.step).filter(|s| matches!(s.procedure, Procedure::NonlinearStatic(_))).map(step_increment_count);
        (planned, Some(converged_incs.len()))
    } else {
        (Some(fh.frames.len()), Some(fh.frames.len()))
    };
    Ok(DrivingForceSeries {
        step_name: static_result.step.clone(),
        is_nonlinear,
        kinematics,
        increments,
        active_frame: req.active_frame,
        domains_truncated,
        step1_is_elastic: req.step1_is_elastic,
        planned_steps,
        completed_steps,
        reaction_truncated,
        reaction_bc_has_mpc: reaction_spec.is_some_and(|r| r.has_mpc),
        has_unsplit_secondary,
    })
}

fn build_series(
    model: &Model,
    static_result: &StaticResult,
    domains: &[DomainIntegralResult],
    step_numbers: &[usize],
    domains_truncated: bool,
    req: &FfsRequest,
    extra_diags: &mut Vec<FfsDiagnostic>,
) -> Result<DrivingForceSeries, FfsError> {
    let history = static_result.nonlinear.as_ref();
    let is_nonlinear = history.is_some();
    let kinematics =
        if model.step(&static_result.step).is_some_and(|s| matches!(s.procedure, Procedure::NonlinearStatic(ref nl) if nl.nonlinear_geometry)) {
            KinematicsMode::FiniteStrain
        } else {
            KinematicsMode::SmallStrain
        };

    let reaction_spec = resolve_reaction_spec(model, static_result, req)?;
    let has_unsplit_secondary = step_has_secondary_loads(model, &static_result.step, static_result, None);

    let mut by_step = group_domains_by_step(model, domains);

    let mut increments = Vec::new();
    let mut unmatched_steps = Vec::new();
    let mut reaction_truncated = false;

    match history {
        None => {
            if req.active_frame.is_some() {
                return Err(FfsError::param("frame", format!("step `{}` is a linear static step: it has one state and no frames", req.step)));
            }
            if by_step.len() > 1 {
                extra_diags.push(FfsDiagnostic {
                    severity: DiagnosticSeverity::Warning,
                    code: "ffs.step_frame_mismatch".into(),
                    message: "linear static step contains multiple fracture domain steps; selecting step 1".into(),
                });
            }
            let selected = if by_step.contains_key(&1) { Some(1) } else { by_step.keys().next().copied() };
            if let Some(inc_num) = selected
                && let Some(stations) = by_step.remove(&inc_num)
            {
                let reaction_scalar = reaction_spec.as_ref().and_then(|rspec| {
                    if static_result.reaction.is_empty() {
                        None
                    } else {
                        let sum = rspec
                            .node_indices
                            .iter()
                            .filter_map(|&idx| static_result.reaction.get(idx))
                            .fold([0.0; 3], |acc, r| [acc[0] + r[0], acc[1] + r[1], acc[2] + r[2]]);
                        Some(sum_reaction_scalar(sum, rspec.component))
                    }
                });
                increments.push(IncrementSample {
                    increment: inc_num,
                    frame_index: None,
                    time_s: None,
                    converged_increment: 1,
                    load_factor: 1.0,
                    stations,
                    reaction_scalar,
                });
            }
        }
        Some(hist) => {
            if let Some(frame_idx) = req.active_frame
                && hist.frames.get(frame_idx).is_none()
            {
                return Err(FfsError::param(
                    "frame",
                    format!("step `{}` has frames 0 to {}; there is no frame {frame_idx}", req.step, hist.frames.len().saturating_sub(1)),
                ));
            }
            let converged_incs: Vec<_> = hist.increments.iter().filter(|inc| inc.converged).collect();
            for (dom_step, stations) in by_step {
                let pos = if !step_numbers.is_empty() {
                    step_numbers.iter().position(|&s| s == dom_step)
                } else if hist.frames.len() >= 2 && converged_incs.len() + 1 == hist.frames.len() {
                    dom_step.checked_sub(1).filter(|&p| p < converged_incs.len())
                } else {
                    None
                };
                if let Some(p) = pos {
                    let frame_idx = p + 1;
                    let conv_inc = converged_incs.get(p).copied();
                    let load_factor =
                        hist.frames.get(frame_idx).map(|f| f.load_factor).or_else(|| conv_inc.map(|inc| inc.load_factor)).unwrap_or(1.0);
                    let converged_increment = conv_inc.map_or(p + 1, |inc| inc.number);
                    let frame_index = (frame_idx < hist.frames.len()).then_some(frame_idx);
                    let reaction_scalar = reaction_spec.as_ref().and_then(|rspec| {
                        let Some(fi) = frame_index else {
                            reaction_truncated = true;
                            return None;
                        };
                        let Some(frame) = hist.frames.get(fi) else {
                            reaction_truncated = true;
                            return None;
                        };
                        if fi == 0 {
                            return Some(0.0);
                        }
                        if frame.reaction.is_empty() {
                            return None;
                        }
                        let sum = frame
                            .reaction
                            .iter()
                            .filter(|(idx, _)| rspec.node_indices.contains(idx))
                            .fold([0.0; 3], |acc, (_, r)| [acc[0] + r[0], acc[1] + r[1], acc[2] + r[2]]);
                        Some(sum_reaction_scalar(sum, rspec.component))
                    });
                    increments.push(IncrementSample {
                        increment: dom_step,
                        frame_index,
                        time_s: None,
                        converged_increment,
                        load_factor,
                        stations,
                        reaction_scalar,
                    });
                } else {
                    unmatched_steps.push(dom_step);
                }
            }
        }
    }

    if !unmatched_steps.is_empty() {
        let sample: Vec<String> = unmatched_steps.iter().take(8).map(usize::to_string).collect();
        let suffix = if unmatched_steps.len() > 8 { format!(" (+{} more)", unmatched_steps.len() - 8) } else { String::new() };
        extra_diags.push(FfsDiagnostic {
            severity: DiagnosticSeverity::Warning,
            code: "ffs.unmatched_domain_step".into(),
            message: format!("unmatched fracture domain step(s) skipped: {}{suffix}", sample.join(", ")),
        });
    }

    let completed_nl = history.map(|h| h.increments.iter().filter(|inc| inc.converged).count());
    let (planned_steps, completed_steps) = match (model.step(&static_result.step), history) {
        (Some(step_def), Some(_)) if matches!(step_def.procedure, Procedure::NonlinearStatic(_)) => {
            (Some(step_increment_count(step_def)), completed_nl)
        }
        (Some(_), None) => (Some(1), Some(usize::from(!increments.is_empty()))),
        _ => (None, completed_nl),
    };

    Ok(DrivingForceSeries {
        step_name: req.step.clone(),
        is_nonlinear,
        kinematics,
        increments,
        active_frame: req.active_frame,
        domains_truncated,
        step1_is_elastic: req.step1_is_elastic,
        planned_steps,
        completed_steps,
        reaction_truncated,
        reaction_bc_has_mpc: reaction_spec.is_some_and(|r| r.has_mpc),
        has_unsplit_secondary,
    })
}

fn build_elastic_pairing(model: &Model, eref: ElasticReference<'_>, extra_diags: &mut Vec<FfsDiagnostic>) -> Result<ElasticPairing, FfsError> {
    if !eref.load_scale.is_finite() || eref.load_scale <= 0.0 {
        return Err(FfsError::param("fad/elastic_load_scale", "`elastic_load_scale` must be a positive finite number"));
    }
    if eref.domains.is_empty() {
        return Err(FfsError::param("fad/elastic_step", "paired elastic step contains no fracture domain results"));
    }
    let mut by_step = group_domains_by_step(model, eref.domains);
    if by_step.len() > 1 {
        extra_diags.push(FfsDiagnostic {
            severity: DiagnosticSeverity::Warning,
            code: "ffs.step_frame_mismatch".into(),
            message: "paired linear static elastic step contains multiple fracture domain steps; selecting step 1".into(),
        });
    }
    let selected = if by_step.contains_key(&1) { Some(1) } else { by_step.keys().next().copied() };
    let stations = selected.and_then(|s| by_step.remove(&s)).unwrap_or_default();
    let series = DrivingForceSeries {
        step_name: String::new(),
        is_nonlinear: false,
        kinematics: KinematicsMode::SmallStrain,
        increments: vec![IncrementSample {
            increment: selected.unwrap_or(1),
            frame_index: None,
            time_s: None,
            converged_increment: 1,
            load_factor: 1.0,
            stations,
            reaction_scalar: None,
        }],
        active_frame: None,
        domains_truncated: false,
        step1_is_elastic: None,
        planned_steps: Some(1),
        completed_steps: Some(1),
        reaction_truncated: false,
        reaction_bc_has_mpc: false,
        has_unsplit_secondary: false,
    };
    Ok(ElasticPairing { series, load_scale: eref.load_scale })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use fieldcraft_solver::Stats;
    use fieldcraft_solver::nonlinear::{History, Increment};

    #[test]
    fn completed_steps_excludes_cutback_increments() {
        let mut model = Model::default();
        model
            .add_step(
                Step::new(
                    "NL",
                    Procedure::NonlinearStatic(fieldcraft_model::NonlinearStatic { initial_increment: 0.5, max_increments: 4, ..Default::default() }),
                ),
                None,
            )
            .unwrap();

        let inc = |number: usize, load_factor: f64, converged: bool| Increment {
            number,
            load_factor,
            size: 0.5,
            iterations: Vec::new(),
            converged,
            cutback: (!converged).then(|| "cutback".to_string()),
            negative_pivots: 0,
            augmentations: 0,
        };
        let static_result = StaticResult {
            step: "NL".into(),
            nodes: vec![1],
            displacement: vec![[0.0; 3]],
            rotation: vec![[0.0; 3]],
            reaction: vec![[0.0; 3]],
            reaction_moment: vec![[0.0; 3]],
            stress: vec![[0.0; 6]],
            von_mises: vec![0.0],
            elements: Vec::new(),
            shells: Vec::new(),
            beams: Vec::new(),
            contacts: Vec::new(),
            thermal_state: None,
            plastic_strain: Vec::new(),
            applied_total: [0.0; 3],
            reaction_total: [0.0; 3],
            reference_points: Vec::new(),
            temperature: None,
            table_ranges: Vec::new(),
            nonlinear: Some(History {
                increments: vec![inc(1, 0.5, true), inc(2, 0.75, false), inc(2, 1.0, true)],
                iterations: 9,
                ..Default::default()
            }),
            stats: Stats { dofs: 3, equations: 3, factor_entries: 6, lanczos_vectors: 0 },
            warnings: Vec::new(),
        };
        let dom = DomainIntegralResult {
            domain_id: "cf_0001".into(),
            step: 1,
            front_nodes: vec![1],
            s_position: Some(0.0),
            normal: [0.0, 1.0, 0.0],
            tangent: [0.0, 0.0, 1.0],
            advance: [1.0, 0.0, 0.0],
            area_aq: 1.0,
            rings: vec![RingIntegral { ring: 2, j: 100.0, k_i: None, k_ii: None, k_iii: None, t_11: None, t_33: None }],
            j_mean: 100.0,
            j_min: 100.0,
            j_max: 100.0,
            ring_spread: None,
            j_total: Some(100.0),
            k_j_plane_strain: None,
            k_j_plane_stress: None,
            k_i_mean: None,
            k_ii_mean: None,
            k_iii_mean: None,
            t_11_mean: None,
            t_33_mean: None,
            interaction_stress_state: None,
        };
        let req = FfsRequest {
            step: "NL".into(),
            ring_exclusion: RingExclusion::Auto,
            active_frame: None,
            fad: None,
            domain_id: None,
            step1_is_elastic: None,
        };
        let mut diags = Vec::new();
        let series = build_series(&model, &static_result, std::slice::from_ref(&dom), &[1, 2], false, &req, &mut diags).unwrap();
        assert_eq!(series.planned_steps, Some(2));
        assert_eq!(series.completed_steps, Some(2));

        // Verify build_series_from_history uses planned step_increment_count and converged_incs.len()
        // rather than fh.frames.len() for nonlinear steps (cutback / early termination case).
        model
            .add_step(
                Step::new(
                    "NL_PARTIAL",
                    Procedure::NonlinearStatic(fieldcraft_model::NonlinearStatic {
                        initial_increment: 0.1,
                        max_increments: 20,
                        ..Default::default()
                    }),
                ),
                None,
            )
            .unwrap();
        let partial_static = StaticResult {
            step: "NL_PARTIAL".into(),
            nonlinear: Some(History {
                increments: vec![
                    inc(1, 0.1, true),
                    inc(2, 0.2, true),
                    inc(3, 0.3, false),
                    inc(3, 0.25, true),
                    inc(4, 0.35, true),
                    inc(5, 0.45, true),
                    inc(6, 0.55, true),
                ],
                iterations: 14,
                ..Default::default()
            }),
            ..static_result
        };
        let fh = fieldcraft_io::results::StepFractureHistory {
            step: "NL_PARTIAL".into(),
            frames: vec![fieldcraft_io::results::FrameFractureRecord {
                frame_index: 1,
                time_s: None,
                load_factor: 0.55,
                stations: vec![fieldcraft_io::results::StationFractureRecord {
                    domain_id: dom.domain_id.clone(),
                    temperature_k: None,
                    domain: dom,
                    split_rings: None,
                }],
                primary_reaction: None,
            }],
            split_provenance: None,
            primary_reaction: None,
            definition: None,
            crack_set: None,
            domains_truncated: Some(false),
            step1_is_elastic: None,
            backend: Some(fieldcraft_io::results::FractureBackend::Warp3d),
            step0: None,
        };
        let partial_req = FfsRequest { step: "NL_PARTIAL".into(), ..req };
        let hist_series = build_series_from_history(&model, &partial_static, &fh, false, &partial_req, &mut diags).unwrap();
        assert_eq!(hist_series.planned_steps, Some(10));
        assert_eq!(hist_series.completed_steps, Some(6));
    }

    #[test]
    fn split_history_ffs_reaction_ratio_secondary_phi_and_mat() {
        let mut s = crate::Session::default();
        for (id, xyz) in [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [1.0, 1.0, 0.0]),
            (4, [0.0, 1.0, 0.0]),
            (5, [0.0, 0.0, 1.0]),
            (6, [1.0, 0.0, 1.0]),
            (7, [1.0, 1.0, 1.0]),
            (8, [0.0, 1.0, 1.0]),
        ] {
            s.model.set_node(id, xyz).unwrap();
        }
        s.model.set_element(1, fieldcraft_model::ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        s.model.add_set("all", fieldcraft_model::Set { elements: vec![1], ..Default::default() }).unwrap();
        s.model.add_set("clamp", fieldcraft_model::Set { nodes: vec![1, 2, 3, 4], ..Default::default() }).unwrap();
        s.model
            .add_material(
                "Steel",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 200.0e9, poisson: 0.3 }),
                    plastic: Some(fieldcraft_model::Plastic::Bilinear {
                        yield_stress: 400.0e6,
                        hardening_modulus: 1.0e9,
                        hardening: Default::default(),
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        s.model
            .add_section(
                "solid",
                fieldcraft_model::Section {
                    set: "all".into(),
                    material: "Steel".into(),
                    kind: fieldcraft_model::SectionKind::Solid {},
                    formulation: Default::default(),
                    reference_point: None,
                },
            )
            .unwrap();
        s.model
            .add_boundary_condition("fix", fieldcraft_model::BoundaryCondition::Fixed { target: fieldcraft_model::Target::Set("clamp".into()) })
            .unwrap();
        let mut st_coupled = Step::new("Coupled", Procedure::CoupledTemperatureDisplacement {});
        st_coupled.boundary_conditions.insert("fix".into());
        s.model.add_step(st_coupled, None).unwrap();

        let sr = StaticResult {
            step: "Coupled".into(),
            nodes: vec![1, 2, 3, 4, 5, 6, 7, 8],
            displacement: vec![[0.0; 3]; 8],
            rotation: vec![[0.0; 3]; 8],
            reaction: vec![[0.0, 0.0, -90.0e3]; 8], // total reaction = -360 kN (vs primary = -100 kN)
            reaction_moment: vec![[0.0; 3]; 8],
            stress: vec![[0.0; 6]; 8],
            von_mises: vec![0.0; 8],
            elements: Vec::new(),
            shells: Vec::new(),
            beams: Vec::new(),
            contacts: Vec::new(),
            thermal_state: None,
            plastic_strain: Vec::new(),
            applied_total: [0.0; 3],
            reaction_total: [0.0, 0.0, -360.0e3],
            reference_points: Vec::new(),
            temperature: Some(vec![300.0; 8]),
            table_ranges: Vec::new(),
            nonlinear: None,
            stats: Stats { dofs: 24, equations: 12, factor_entries: 100, lanczos_vectors: 0 },
            warnings: Vec::new(),
        };
        let dom = DomainIntegralResult {
            domain_id: "cf_0001".into(),
            step: 1,
            front_nodes: vec![1, 2],
            s_position: Some(0.0),
            normal: [0.0, 1.0, 0.0],
            tangent: [0.0, 0.0, 1.0],
            advance: [1.0, 0.0, 0.0],
            area_aq: 1.0,
            rings: vec![
                RingIntegral { ring: 1, j: 8_000.0, k_i: Some(36.0e6), k_ii: Some(0.0), k_iii: Some(0.0), t_11: Some(-10.0e6), t_33: Some(0.0) },
                RingIntegral { ring: 2, j: 10_000.0, k_i: Some(40.0e6), k_ii: Some(0.0), k_iii: Some(0.0), t_11: Some(-10.0e6), t_33: Some(0.0) },
            ],
            j_mean: 10_000.0,
            j_min: 10_000.0,
            j_max: 10_000.0,
            ring_spread: None,
            j_total: None,
            k_j_plane_strain: Some(40.0e6),
            k_j_plane_stress: Some(38.0e6),
            k_i_mean: Some(40.0e6),
            k_ii_mean: Some(0.0),
            k_iii_mean: Some(0.0),
            t_11_mean: Some(-10.0e6),
            t_33_mean: Some(0.0),
            interaction_stress_state: Some(fracture_engine::InteractionStressState::PlaneStrain),
        };
        let split_rings = vec![
            fieldcraft_io::results::SplitRingSample {
                ring: 1,
                k_i_primary: 24.0e6,
                k_i_secondary: 12.0e6,
                t_11_primary: -5.0e6,
                t_11_secondary: -5.0e6,
            },
            fieldcraft_io::results::SplitRingSample {
                ring: 2,
                k_i_primary: 25.0e6,
                k_i_secondary: 15.0e6,
                t_11_primary: -5.0e6,
                t_11_secondary: -5.0e6,
            },
        ];
        let fh = fieldcraft_io::results::StepFractureHistory {
            step: "Coupled".into(),
            frames: vec![fieldcraft_io::results::FrameFractureRecord {
                frame_index: 0,
                time_s: Some(0.0),
                load_factor: 1.0,
                stations: vec![fieldcraft_io::results::StationFractureRecord {
                    domain_id: "cf_0001".into(),
                    temperature_k: Some(293.15),
                    domain: dom.clone(),
                    split_rings: Some(split_rings),
                }],
                primary_reaction: None,
            }],
            split_provenance: Some(fieldcraft_io::results::SplitProvenance {
                primary_override_bcs: Vec::new(),
                thermal_as_primary: false,
                secondary_override_loads: Vec::new(),
            }),
            primary_reaction: Some(vec![(1, [0.0, 0.0, -25.0e3]), (2, [0.0, 0.0, -25.0e3]), (3, [0.0, 0.0, -25.0e3]), (4, [0.0, 0.0, -25.0e3])]),
            definition: None,
            crack_set: None,
            domains_truncated: Some(false),
            step1_is_elastic: Some(true),
            backend: Some(fieldcraft_io::results::FractureBackend::Native),
            step0: None,
        };

        let mut fad = FadConfig::new(
            LrInput::ReactionRatio { bc_set: "clamp".into(), component: ReactionComponent::Magnitude, limit_load: 200.0e3 },
            ToughnessInput::MasterCurve { t0_k: 223.15, assessment_temp_k: Some(293.15), prob: None, b_eff_m: None },
        );
        fad.secondary_phi = Some(ffs_part9::SecondaryPhiConfig { flaw_size_m: Some(0.01), plane_strain: true, sigma_ref_sr: None });

        let req = FfsRequest {
            step: "Coupled".into(),
            ring_exclusion: RingExclusion::Auto,
            active_frame: None,
            fad: Some(fad.clone()),
            domain_id: None,
            step1_is_elastic: None,
        };
        let (rep, _) = evaluate_step_ffs_with_history(&s.model, &sr, std::slice::from_ref(&dom), &[1], false, &req, None, Some(&fh)).unwrap();
        let fad_summary = rep.fad.as_ref().expect("fad summary");
        assert_eq!(fad_summary.secondary_source, ffs_part9::SecondarySource::AutoSplit);
        // Must NOT emit PR B1 unsplit warning when split_provenance is present.
        assert!(!rep.diagnostics.iter().any(|d| d.code == "ffs.thermal_split_pr_b1_warning"));
        // Primary reaction total on clamp is 100 kN / 200 kN = 0.5 (not total 360 kN / 200 kN = 1.8).
        let pt = &fad_summary.active_stations[0];
        assert!((pt.l_r - 0.5).abs() < 1e-9, "expected primary L_r = 0.5, got {}", pt.l_r);
        assert!(pt.phi_factor.is_some(), "expected phi_factor in split mode");

        // Also exercise evaluate_step_mat on CoupledTemperatureDisplacement with split history.
        s.store_result(crate::StepResult::Implicit(fieldcraft_solver::StepResult::Static(sr)));
        s.store_fracture_history(Some(fh));

        let mut fad_mat = FadConfig::new(
            LrInput::DirectLoadRatio { l_r_full: 0.5 },
            ToughnessInput::MasterCurve { t0_k: 223.15, assessment_temp_k: Some(293.15), prob: None, b_eff_m: None },
        );
        fad_mat.secondary_phi = fad.secondary_phi;
        let mat_rep = evaluate_step_mat(
            &s,
            &MatRequest {
                step: "Coupled".into(),
                ring_exclusion: RingExclusion::Auto,
                active_frame: None,
                domain_id: None,
                t_min_k: 200.0,
                t_max_k: 320.0,
                n_points: 5,
                ref_pressure_pa: Some(10.0e6),
                fad: fad_mat,
            },
        )
        .unwrap();
        assert_eq!(mat_rep.points.len(), 5);
    }

    #[test]
    fn displacement_controlled_nonlinear_and_idle_initial_temp_allow_reaction_ratio() {
        use fieldcraft_solver::StaticThermalState;
        use fieldcraft_solver::nonlinear::{History, Increment};

        let mut model = Model::default();
        for (id, xyz) in [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [1.0, 1.0, 0.0]),
            (4, [0.0, 1.0, 0.0]),
            (5, [0.0, 0.0, 1.0]),
            (6, [1.0, 0.0, 1.0]),
            (7, [1.0, 1.0, 1.0]),
            (8, [0.0, 1.0, 1.0]),
        ] {
            model.set_node(id, xyz).unwrap();
        }
        model.set_element(1, fieldcraft_model::ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        model.add_set("all", fieldcraft_model::Set { elements: vec![1], ..Default::default() }).unwrap();
        model.add_set("clamp", fieldcraft_model::Set { nodes: vec![1, 2, 3, 4], ..Default::default() }).unwrap();
        model.add_set("top", fieldcraft_model::Set { nodes: vec![5, 6, 7, 8], ..Default::default() }).unwrap();
        model
            .add_material(
                "Steel",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 200.0e9, poisson: 0.3 }),
                    plastic: Some(fieldcraft_model::Plastic::Bilinear {
                        yield_stress: 400.0e6,
                        hardening_modulus: 1.0e9,
                        hardening: Default::default(),
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        model
            .add_section(
                "solid",
                fieldcraft_model::Section {
                    set: "all".into(),
                    material: "Steel".into(),
                    kind: fieldcraft_model::SectionKind::Solid {},
                    formulation: Default::default(),
                    reference_point: None,
                },
            )
            .unwrap();
        model.add_boundary_condition("fix", BoundaryCondition::Fixed { target: Target::Set("clamp".into()) }).unwrap();
        model
            .add_boundary_condition(
                "pull_disp",
                BoundaryCondition::Displacement { target: Target::Set("top".into()), values: [None, None, Some(1.0e-3), None, None, None] },
            )
            .unwrap();
        // Idle InitialField::Temperature with no thermal load / heat_step / Coupled step.
        model.set_initial_field("t0", InitialField::Temperature { values: (1..=8).map(|n| (n, 293.15)).collect(), source: String::new() }).unwrap();

        let mut nl_step = Step::new("NLDisp", Procedure::NonlinearStatic(Default::default()));
        nl_step.boundary_conditions.insert("fix".into());
        nl_step.boundary_conditions.insert("pull_disp".into());
        model.add_step(nl_step, None).unwrap();

        let mut st_idle = Step::new("StaticIdleT0", Procedure::Static {});
        st_idle.boundary_conditions.insert("fix".into());
        model.add_step(st_idle, None).unwrap();

        let dom = DomainIntegralResult {
            domain_id: "cf_0001".into(),
            step: 1,
            front_nodes: vec![1, 2],
            s_position: Some(0.0),
            normal: [0.0, 1.0, 0.0],
            tangent: [0.0, 0.0, 1.0],
            advance: [1.0, 0.0, 0.0],
            area_aq: 1.0,
            rings: vec![RingIntegral {
                ring: 2,
                j: 10_000.0,
                k_i: Some(40.0e6),
                k_ii: Some(0.0),
                k_iii: Some(0.0),
                t_11: Some(-10.0e6),
                t_33: Some(0.0),
            }],
            j_mean: 10_000.0,
            j_min: 10_000.0,
            j_max: 10_000.0,
            ring_spread: None,
            j_total: None,
            k_j_plane_strain: Some(40.0e6),
            k_j_plane_stress: Some(38.0e6),
            k_i_mean: Some(40.0e6),
            k_ii_mean: Some(0.0),
            k_iii_mean: Some(0.0),
            t_11_mean: Some(-10.0e6),
            t_33_mean: Some(0.0),
            interaction_stress_state: Some(fracture_engine::InteractionStressState::PlaneStrain),
        };

        let mut fad_rr = FadConfig::new(
            LrInput::ReactionRatio { bc_set: "clamp".into(), component: ReactionComponent::Magnitude, limit_load: 200.0e3 },
            ToughnessInput::KMat { value: 100.0e6 },
        );
        fad_rr.option = FadOption::Option1;

        // 1) Displacement-controlled NonlinearStatic with idle InitialField::Temperature must allow ReactionRatio and Option1.
        let sr_nl = StaticResult {
            step: "NLDisp".into(),
            nodes: vec![1, 2, 3, 4, 5, 6, 7, 8],
            displacement: vec![[0.0; 3]; 8],
            rotation: vec![[0.0; 3]; 8],
            reaction: vec![[0.0, 0.0, -25.0e3]; 8],
            reaction_moment: vec![[0.0; 3]; 8],
            stress: vec![[0.0; 6]; 8],
            von_mises: vec![0.0; 8],
            elements: Vec::new(),
            shells: Vec::new(),
            beams: Vec::new(),
            contacts: Vec::new(),
            thermal_state: Some(Box::new(StaticThermalState { field: None, initial_temperature: vec![Some(293.15); 8] })),
            plastic_strain: Vec::new(),
            applied_total: [0.0; 3],
            reaction_total: [0.0, 0.0, -100.0e3],
            reference_points: Vec::new(),
            temperature: None,
            table_ranges: Vec::new(),
            nonlinear: Some(History {
                increments: vec![Increment {
                    number: 1,
                    load_factor: 1.0,
                    size: 1.0,
                    iterations: Vec::new(),
                    converged: true,
                    cutback: None,
                    negative_pivots: 0,
                    augmentations: 0,
                }],
                frames: vec![
                    fieldcraft_solver::nonlinear::Frame {
                        load_factor: 0.0,
                        displacement: vec![[0.0; 3]; 8],
                        reaction: Vec::new(),
                        reference_points: Vec::new(),
                        stress: vec![[0.0; 6]; 8],
                        contacts: Vec::new(),
                        plastic_strain: Vec::new(),
                        element_plastic_strain: Vec::new(),
                    },
                    fieldcraft_solver::nonlinear::Frame {
                        load_factor: 1.0,
                        displacement: vec![[0.0; 3]; 8],
                        reaction: (0..4).map(|idx| (idx, [0.0, 0.0, -25.0e3])).collect(),
                        reference_points: Vec::new(),
                        stress: vec![[0.0; 6]; 8],
                        contacts: Vec::new(),
                        plastic_strain: Vec::new(),
                        element_plastic_strain: Vec::new(),
                    },
                ],
                iterations: 2,
                ..Default::default()
            }),
            stats: Stats { dofs: 24, equations: 12, factor_entries: 100, lanczos_vectors: 0 },
            warnings: Vec::new(),
        };
        let req_nl = FfsRequest {
            step: "NLDisp".into(),
            ring_exclusion: RingExclusion::Auto,
            active_frame: None,
            fad: Some(fad_rr.clone()),
            domain_id: None,
            step1_is_elastic: Some(true),
        };
        let (rep_nl, _) = evaluate_step_ffs_with_history(&model, &sr_nl, std::slice::from_ref(&dom), &[1], false, &req_nl, None, None).unwrap();
        let pt_nl = &rep_nl.fad.as_ref().unwrap().active_stations[0];
        assert!((pt_nl.l_r - 0.5).abs() < 1e-9, "expected L_r = 0.5, got {}", pt_nl.l_r);
        assert!(!rep_nl.diagnostics.iter().any(|d| d.code == "ffs.thermal_split_pr_b1_warning"));

        // 2) Static step with idle InitialField::Temperature (no Load::Temperature / heat_step / Coupled) also allows ReactionRatio.
        let sr_idle = StaticResult { step: "StaticIdleT0".into(), nonlinear: None, ..sr_nl.clone() };
        let req_idle = FfsRequest {
            step: "StaticIdleT0".into(),
            ring_exclusion: RingExclusion::Auto,
            active_frame: None,
            fad: Some(fad_rr.clone()),
            domain_id: None,
            step1_is_elastic: None,
        };
        let (rep_idle, _) = evaluate_step_ffs_with_history(&model, &sr_idle, std::slice::from_ref(&dom), &[1], false, &req_idle, None, None).unwrap();
        let pt_idle = &rep_idle.fad.as_ref().unwrap().active_stations[0];
        assert!((pt_idle.l_r - 0.5).abs() < 1e-9);
        assert!(!rep_idle.diagnostics.iter().any(|d| d.code == "ffs.thermal_split_pr_b1_warning"));

        // 3) NonlinearStatic with active thermal loading gives a nonlinear-specific ReactionRatio error without split hint.
        let mut sr_nl_hot = sr_nl;
        sr_nl_hot.temperature = Some(vec![350.0; 8]);
        let err_nl_hot = evaluate_step_ffs_with_history(&model, &sr_nl_hot, &[dom], &[1], false, &req_nl, None, None).unwrap_err();
        assert_eq!(err_nl_hot.path, Some("fad/lr_mode"));
        assert!(err_nl_hot.message.contains("not supported on nonlinear steps"), "unexpected error: {}", err_nl_hot.message);
        assert!(!err_nl_hot.message.contains("re-solve with `split_primary_secondary: true`"), "unexpected hint: {}", err_nl_hot.message);
    }
}
