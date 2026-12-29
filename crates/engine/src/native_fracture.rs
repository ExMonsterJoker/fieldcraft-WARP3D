//! Native pure-Rust 3D fracture-mechanics runner backed by `fracture_engine`.
//!
//! Runs `fieldcraft_solver::solve_static` (with a lazy `StaticSnapshot` over
//! `PreparedDomain::halo_elements()`) for linear `Static` steps or
//! `fieldcraft_solver::solve_nonlinear_chain_with` for `NonlinearStatic` steps,
//! evaluating `PreparedDomain::evaluate_all` / `evaluate_j` on converged increments
//! and mapping `FractureStepResult` into [`NativeFractureSolution`].

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_fem::element::{Formulation, Solid, ThermalStrain};
use fieldcraft_fem::material::{Elasticity, elasticity};
use fieldcraft_fem::snapshot::{GaussPointData, GaussPointSnapshot};
use fieldcraft_io::results::{
    FractureBackend, FrameFractureRecord, SplitProvenance, SplitRingSample, StationFractureRecord, Step0Status, Step0Summary, StepFractureHistory,
};
use fieldcraft_model::{
    BoundaryCondition, Directional, ElementKind, InitialField, Integration, Load, Model, Plastic, Procedure, Resolved, SectionKind, Step, Target,
    TipMode,
};
use fieldcraft_solver::{
    HeatResult, Limits, NonlinearOptions, SplitBatchFrame, SplitBatchSpec, StaticResult, ThermalFieldFrames, solve_nonlinear_chain_with,
    solve_static, solve_static_batch_rhs, solve_static_split_batch, solve_static_with_field,
};
use fracture_engine::{
    AdvanceHint, CrackFrontSpec, CrackFunctionType, DEFAULT_ELASTIC_DOMAIN_RINGS, DEFAULT_EPFM_DOMAIN_RINGS, DomainConfig, DomainIntegralResult,
    FieldCraftContext, FractureError, FractureStepResult, FrontOrder, FrontQOrder, HexHalo, InteractionOutcome, InteractionStressState,
    KinematicsMode, MAX_RINGS_PER_DOMAIN, MechanicalOnlyReason, PlaneConstraint, PointwiseStyle, PreparedDomain, QProfile, ResidualFormulation,
    RingIntegral, StepMetadata, SymmetryPlane, check_dual_buffer_invariant, crack_block_hex_component, extract_hex_halo_with_tip_mode,
    order_crack_front, resolve_crack_normal_and_symmetry, topological_ring_depth_with_tip_mode,
};

use crate::{EngineError, Result, Session};

const STEP1_ELASTIC_PEEQ_TOL: f64 = 1.0e-12; // unit-factors: dimensionless plastic strain zero threshold

/// Thermal/transient options for [`run_native_fracture_with_thermal`].
#[derive(Debug, Clone, Default)]
pub struct NativeThermalOptions {
    pub heat_step: Option<String>,
    pub frame_stride: Option<usize>,
    pub frame_indices: Option<Vec<usize>>,
    pub crack_face_convection: bool,
}

/// Solve-time primary/secondary load-splitting options for [`run_native_fracture_with_thermal`].
#[derive(Debug, Clone, Default)]
pub struct NativeSplitOptions {
    pub split_primary_secondary: bool,
    pub primary_override_bcs: Vec<String>,
    pub thermal_as_primary: bool,
    /// Mechanical loads (e.g. a thermal-expansion piping moment on a `Load::RemoteLoad`) routed
    /// to the secondary RHS instead of the default primary RHS (API 579-1 §9.3.4.3). Empty = all
    /// mechanical loads are primary.
    pub secondary_override_loads: Vec<String>,
}

/// Complete native pure-Rust fracture solution in FieldCraft SI units.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeFractureSolution {
    pub static_result: StaticResult,
    /// Newly solved `continues_from` ancestor results (in chain order, excluding `static_result`).
    pub ancestor_results: Vec<StaticResult>,
    pub fracture: Vec<DomainIntegralResult>,
    pub step_numbers: Vec<usize>,
    pub domains_truncated: bool,
    pub step1_is_elastic: Option<bool>,
    pub step0_max_peeq: Option<f64>,
    pub warnings: Vec<String>,
    pub history: Option<StepFractureHistory>,
}

/// Single source of truth for whether `session` (and optional `step`) is eligible for
/// native pure-Rust fracture evaluation.
///
/// When a non-empty canonical `"crack_front"`, `model.crack_blocks` `<prefix>_front`, or prefixed
/// `*_front` set exists (uniquely, or selected via `native_fracture_eligible_for`), mixed
/// `Tet10`/`Hex20` assemblies are accepted provided the extracted hex halo and its entire connected
/// hex crack-block component contain only `Hex8`/`Hex20` elements with zero shared nodes touching
/// non-hex elements, and any recorded `TipMode` is valid for the candidate step procedure.
/// Otherwise, the whole-model `Hex8`/`Hex20` check applies.
pub fn native_fracture_eligible(session: &Session, step: Option<&str>) -> bool {
    native_fracture_eligible_for(session, step, None)
}

/// As [`native_fracture_eligible`], allowing explicit `front_set` disambiguation when multiple
/// crack fronts exist in the model.
pub fn native_fracture_eligible_for(session: &Session, step: Option<&str>, explicit_front_set: Option<&str>) -> bool {
    let model = &session.model;
    let crack_front = match canonical_crack_front_nodes(model, explicit_front_set) {
        Ok(cf) => cf,
        Err(_) => return false,
    };
    let candidate_steps: Vec<&Step> = match step {
        Some(name) => match model.step(name) {
            Some(st) => vec![st],
            None => return false,
        },
        None => model
            .steps()
            .iter()
            .filter(|st| matches!(st.procedure, Procedure::Static {} | Procedure::CoupledTemperatureDisplacement {} | Procedure::NonlinearStatic(_)))
            .collect(),
    };
    if step.is_none() && candidate_steps.is_empty() && !model.steps().is_empty() {
        return false;
    }
    if candidate_steps.iter().any(|st| classify_native_fracture_step(model, st).is_err()) {
        return false;
    }
    if let Some((front_name, front_nodes)) = crack_front {
        let tip_mode = resolve_tip_mode_for_front(model, &front_name);
        if let Some(tm) = tip_mode
            && candidate_steps.iter().any(|st| validate_tip_mode_for_step(tm, st).is_err())
        {
            return false;
        }
        if candidate_steps.is_empty() {
            return extract_hex_halo_with_tip_mode(model, &front_nodes, DEFAULT_ELASTIC_DOMAIN_RINGS.1, tip_mode).is_ok();
        }
        return candidate_steps.iter().all(|st| {
            let max_ring = resolve_max_ring(model, st, &front_nodes, None, tip_mode);
            extract_hex_halo_with_tip_mode(model, &front_nodes, max_ring, tip_mode).is_ok()
        });
    }
    !model.elements().values().any(|e| !matches!(e.kind, ElementKind::Hex8 | ElementKind::Hex20))
}

/// Deterministic lookup of candidate crack-front set names across `"crack_front"`,
/// `model.crack_blocks` (`<prefix>_front`), and any non-empty resolved `*_front` set.
pub(crate) fn crack_front_candidates(model: &Model) -> Vec<String> {
    let mut names = BTreeSet::new();
    let resolved = model.resolve().ok();
    let non_empty = |name: &str| -> bool {
        if let Some(r) = &resolved
            && let Some(rs) = r.sets.get(name)
        {
            return !rs.nodes.is_empty();
        }
        model.set(name).is_some_and(|s| !s.nodes.is_empty())
    };
    if non_empty("crack_front") {
        names.insert("crack_front".to_string());
    }
    for cb in model.crack_blocks() {
        let front = format!("{}_front", cb.prefix);
        if non_empty(&front) {
            names.insert(front);
        }
    }
    if let Some(r) = &resolved {
        for (name, set) in &r.sets {
            if name.ends_with("_front") && !set.nodes.is_empty() {
                names.insert(name.clone());
            }
        }
    } else {
        for (name, set) in model.sets() {
            if name.ends_with("_front") && !set.nodes.is_empty() {
                names.insert(name.clone());
            }
        }
    }
    names.into_iter().collect()
}

/// Resolves the crack-front set name explicitly (`explicit_front_set`) or deterministically when
/// a single candidate exists; returns a disambiguation error listing candidate sets when `> 1`
/// exist and no `explicit_front_set` is passed.
pub(crate) fn resolve_crack_front_set_name(model: &Model, explicit_front_set: Option<&str>) -> std::result::Result<Option<String>, String> {
    if let Some(explicit) = explicit_front_set {
        let resolved = model.resolve().ok();
        let exists_non_empty = resolved.as_ref().and_then(|r| r.sets.get(explicit)).is_some_and(|s| !s.nodes.is_empty())
            || model.set(explicit).is_some_and(|s| !s.nodes.is_empty());
        if exists_non_empty {
            return Ok(Some(explicit.to_string()));
        }
        return Err(format!("explicit `front_set` `{explicit}` does not exist or has no nodes"));
    }
    let candidates = crack_front_candidates(model);
    match candidates.as_slice() {
        [] => Ok(None),
        [only] => Ok(Some(only.clone())),
        many => {
            Err(format!("multiple crack front sets found ({}); pass `front_set` (or `crack_front.set`) explicitly to disambiguate", many.join(", ")))
        }
    }
}

fn canonical_crack_front_nodes(model: &Model, explicit_front_set: Option<&str>) -> std::result::Result<Option<(String, Vec<u32>)>, String> {
    let Some(name) = resolve_crack_front_set_name(model, explicit_front_set)? else {
        return Ok(None);
    };
    let resolved = model.resolve().map_err(|e| e.to_string())?;
    let Some(set) = resolved.sets.get(&name) else {
        return Ok(None);
    };
    if set.nodes.is_empty() {
        return Ok(None);
    }
    Ok(Some((name, set.nodes.clone())))
}

/// Looks up durable [`TipMode`] metadata for a crack front set `<prefix>_front`.
pub(crate) fn resolve_tip_mode_for_front(model: &Model, front_set: &str) -> Option<TipMode> {
    let prefix = front_set.strip_suffix("_front")?;
    model.crack_block(prefix).map(|cb| cb.tip_mode)
}

/// Validates a crack block's [`TipMode`] against the active step procedure pre-solve.
///
/// Returns non-fatal advisory warnings on `Ok(warnings)`, or a rejection message on `Err(msg)`.
pub(crate) fn validate_tip_mode_for_step(tip_mode: TipMode, step: &Step) -> std::result::Result<Vec<String>, String> {
    match tip_mode {
        TipMode::CollapsedQuarterPoint => match &step.procedure {
            Procedure::Static {} | Procedure::CoupledTemperatureDisplacement {} => Ok(Vec::new()),
            Procedure::NonlinearStatic(_) => Err(format!(
                "step `{}`: TipMode::CollapsedQuarterPoint is rejected in NonlinearStatic/plasticity steps; use CollapsedBluntingMidpoint (Hex20R) or a linear Static step",
                step.name
            )),
            other => Err(format!("step `{}` ({}): unsupported procedure for TipMode::CollapsedQuarterPoint", step.name, other.name())),
        },
        TipMode::CollapsedBluntingMidpoint => match &step.procedure {
            Procedure::NonlinearStatic(nl) if !nl.nonlinear_geometry => Ok(Vec::new()),
            Procedure::NonlinearStatic(_) => Err(format!(
                "step `{}`: TipMode::CollapsedBluntingMidpoint requires small-strain NonlinearStatic (`nonlinear_geometry: false`)",
                step.name
            )),
            Procedure::Static {} | Procedure::CoupledTemperatureDisplacement {} => Ok(vec![format!(
                "advisory: step `{}` pairs TipMode::CollapsedBluntingMidpoint with linear `{}`; CollapsedQuarterPoint is recommended for LEFM",
                step.name,
                step.procedure.name()
            )]),
            other => Err(format!("step `{}` ({}): unsupported procedure for TipMode::CollapsedBluntingMidpoint", step.name, other.name())),
        },
        TipMode::KeyholeRootRadius(rho_0) => Err(format!(
            "step `{}`: TipMode::KeyholeRootRadius({rho_0:.3e} m) is rejected in native_fracture pending finite-strain keyhole q-field V&V",
            step.name
        )),
    }
}

fn resolve_max_ring(model: &Model, step: &Step, front_nodes: &[u32], explicit_rings: Option<usize>, tip_mode: Option<TipMode>) -> usize {
    match explicit_rings {
        Some(r) => r,
        None if matches!(step.procedure, Procedure::NonlinearStatic(_)) => {
            // Tied crack blocks extract `max_ring + 1` halo rings and require >= 2 hex buffer
            // rings outside the halo (`check_dual_buffer_invariant`), so auto-promotion to
            // `DEFAULT_EPFM_DOMAIN_RINGS.1` (10) requires 13 total rings when ties are present.
            let required_depth = if model.ties().is_empty() { DEFAULT_EPFM_DOMAIN_RINGS.1 } else { DEFAULT_EPFM_DOMAIN_RINGS.1 + 3 };
            if topological_ring_depth_with_tip_mode(model, front_nodes, required_depth, tip_mode) >= required_depth {
                DEFAULT_EPFM_DOMAIN_RINGS.1
            } else {
                DEFAULT_ELASTIC_DOMAIN_RINGS.1
            }
        }
        None => DEFAULT_ELASTIC_DOMAIN_RINGS.1,
    }
}

fn minimum_face_edge_length(model: &Model, faces: &[fieldcraft_model::ElementFace]) -> Option<f64> {
    let mut min_len_sq = f64::INFINITY;
    for ef in faces {
        let Some(elem) = model.element(ef.element) else { continue };
        let Some(face_idx) = usize::from(ef.face).checked_sub(1) else { continue };
        let Some(local_face) = elem.kind.faces().get(face_idx) else { continue };
        let corners = match local_face.len() {
            6 => 3,
            8 => 4,
            n => n,
        };
        for i in 0..corners {
            let (Some(&la), Some(&lb)) = (local_face.get(i), local_face.get((i + 1) % corners)) else { continue };
            let (Some(&na), Some(&nb)) = (elem.nodes.get(la), elem.nodes.get(lb)) else { continue };
            let (Some(pa), Some(pb)) = (model.node(na).map(|n| n.xyz), model.node(nb).map(|n| n.xyz)) else { continue };
            let dx = pb[0] - pa[0];
            let dy = pb[1] - pa[1];
            let dz = pb[2] - pa[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2.is_finite() && d2 > 0.0 && d2 < min_len_sq {
                min_len_sq = d2;
            }
        }
    }
    min_len_sq.is_finite().then(|| min_len_sq.sqrt())
}

fn halo_has_full_hex20(model: &Model, resolved: &Resolved, halo_elements: &BTreeSet<u32>) -> bool {
    let mut elem_to_int: BTreeMap<u32, Integration> = BTreeMap::new();
    for section in model.sections().values() {
        if let Some(rset) = resolved.sets.get(&section.set) {
            for &eid in &rset.elements {
                elem_to_int.insert(eid, section.formulation.integration);
            }
        }
    }
    halo_elements
        .iter()
        .any(|&eid| model.element(eid).is_some_and(|e| e.kind == ElementKind::Hex20) && elem_to_int.get(&eid).copied() != Some(Integration::Reduced))
}

fn format_tie_witness(stats: &fieldcraft_solver::tie::TieStats) -> String {
    let mut parts = Vec::new();
    if let Some(node) = stats.worst_normal_gap_node {
        parts.push(format!("node={node}"));
    }
    if let Some(face) = stats.worst_normal_gap_face {
        parts.push(format!("face={face}"));
    }
    if let Some(xyz) = stats.worst_normal_gap_xyz {
        parts.push(format!("xyz=[{:.6e}, {:.6e}, {:.6e}]", xyz[0], xyz[1], xyz[2]));
    }
    if let Some(h_min) = stats.worst_normal_gap_h_min {
        let ratio = if h_min.is_finite() && h_min > 0.0 { format!("{:.3e}", stats.max_normal_gap / h_min) } else { "n/a".into() };
        parts.push(format!("h_min={h_min:.3e} m, g_0/h_min={ratio}"));
    }
    if parts.is_empty() {
        format!("g_0={:.3e} m", stats.max_normal_gap)
    } else {
        format!("g_0={:.3e} m ({})", stats.max_normal_gap, parts.join(", "))
    }
}

/// Shared pre-solve mortar-tie and `Hex20R` crack-block gate invoked before all six structural
/// solver call sites in this module.
fn gate_crack_block_ties(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    prep: Option<&PreparedNativeDomain>,
    limits: &Limits,
    warnings: &mut Vec<String>,
) -> Result<()> {
    let Some(prep) = prep else { return Ok(()) };
    let is_nl = matches!(step.procedure, Procedure::NonlinearStatic(_));
    if model.ties().is_empty() {
        if is_nl && halo_has_full_hex20(model, resolved, &prep.halo.elements) {
            warnings.push(
                "warning: crack-block halo uses full-integration Hex20 in a NonlinearStatic step; Hex20R (reduced integration) is recommended to avoid volumetric locking".into(),
            );
        }
        return Ok(());
    }

    let component = crack_block_hex_component(model, &prep.halo);
    let mut component_nodes: BTreeSet<u32> = BTreeSet::new();
    for &eid in &component {
        if let Some(elem) = model.element(eid) {
            component_nodes.extend(elem.nodes.iter().copied());
        }
    }

    let mut touching_ties: Vec<(&str, &fieldcraft_model::Tie, Vec<u32>, Option<f64>)> = Vec::new();
    for (name, tie) in model.ties() {
        let Some(sec) = resolved.sets.get(&tie.secondary) else { continue };
        let Some(main) = resolved.sets.get(&tie.main) else { continue };
        let sec_nodes: BTreeSet<u32> = sec
            .nodes
            .iter()
            .copied()
            .chain(sec.faces.iter().flat_map(|ef| {
                let elem = model.element(ef.element);
                let face_idx = usize::from(ef.face).checked_sub(1);
                elem.zip(face_idx)
                    .and_then(|(e, fi)| e.kind.faces().get(fi).map(|lf| lf.iter().filter_map(|&li| e.nodes.get(li).copied()).collect::<Vec<_>>()))
                    .unwrap_or_default()
            }))
            .collect();
        let main_nodes: BTreeSet<u32> = main
            .nodes
            .iter()
            .copied()
            .chain(main.faces.iter().flat_map(|ef| {
                let elem = model.element(ef.element);
                let face_idx = usize::from(ef.face).checked_sub(1);
                elem.zip(face_idx)
                    .and_then(|(e, fi)| e.kind.faces().get(fi).map(|lf| lf.iter().filter_map(|&li| e.nodes.get(li).copied()).collect::<Vec<_>>()))
                    .unwrap_or_default()
            }))
            .collect();
        let sec_in_comp = sec_nodes.iter().any(|n| component_nodes.contains(n));
        let main_in_comp = main_nodes.iter().any(|n| component_nodes.contains(n));
        if sec_in_comp || main_in_comp {
            let block_tie_nodes: Vec<u32> = if sec_in_comp {
                sec_nodes.iter().copied().filter(|n| component_nodes.contains(n)).collect()
            } else {
                main_nodes.iter().copied().filter(|n| component_nodes.contains(n)).collect()
            };
            let host_faces = if sec_in_comp { &main.faces } else { &sec.faces };
            let h_host = minimum_face_edge_length(model, host_faces);
            touching_ties.push((name.as_str(), tie, block_tie_nodes, h_host));
        }
    }

    if touching_ties.is_empty() {
        if is_nl && halo_has_full_hex20(model, resolved, &prep.halo.elements) {
            warnings.push(
                "warning: crack-block halo uses full-integration Hex20 in a NonlinearStatic step; Hex20R (reduced integration) is recommended to avoid volumetric locking".into(),
            );
        }
        return Ok(());
    }

    if is_nl && halo_has_full_hex20(model, resolved, &prep.halo.elements) {
        return Err(EngineError::Params(
            "tied NonlinearStatic crack-block halos require Hex20R (Integration::Reduced) on all Hex20 elements in halo.elements".into(),
        ));
    }

    let diag = fieldcraft_solver::tie::diagnose_structural(model, limits)?;
    let by_name: BTreeMap<&str, &fieldcraft_solver::tie::TieStats> = diag.ties.iter().map(|t| (t.name.as_str(), t)).collect();

    for (name, _tie, block_tie_nodes, h_host) in touching_ties {
        let Some(stats) = by_name.get(name).copied() else {
            return Err(EngineError::Params(format!("tie `{name}`: missing pre-solve mortar diagnostics")));
        };
        if !stats.has_explicit_position_tolerance {
            return Err(EngineError::Params(format!(
                "tie `{name}` touches the crack-block hex component and must specify an explicit `position_tolerance` (guideline: 0.01..0.05 * h_min)"
            )));
        }
        let witness = format_tie_witness(stats);
        if stats.untied_nodes > 0 {
            return Err(EngineError::Params(format!(
                "tie `{name}` rejected pre-solve: {} secondary node(s) are untied (`untied_nodes` must be 0); worst {witness}",
                stats.untied_nodes
            )));
        }
        if stats.negative_total_nodes > 0 {
            return Err(EngineError::Params(format!(
                "tie `{name}` rejected pre-solve: {} secondary node(s) had non-positive or non-finite mortar total (`negative_total_nodes` must be 0); worst {witness}",
                stats.negative_total_nodes
            )));
        }
        if !stats.min_coverage_ratio.is_finite() || stats.min_coverage_ratio < 0.99 {
            return Err(EngineError::Params(format!(
                "tie `{name}` rejected pre-solve: min_coverage_ratio {:.6} < 0.99; worst {witness}",
                stats.min_coverage_ratio
            )));
        }
        if !stats.max_coverage_ratio.is_finite() || stats.max_coverage_ratio > 1.05 {
            return Err(EngineError::Params(format!(
                "tie `{name}` rejected pre-solve: max_coverage_ratio {:.6} > 1.05; worst {witness}",
                stats.max_coverage_ratio
            )));
        }
        let Some(h_edge) = h_host else {
            return Err(EngineError::Params(format!(
                "tie `{name}` touches the crack-block hex component and must define non-empty host element faces so the dual buffer invariant can be verified"
            )));
        };
        check_dual_buffer_invariant(model, &prep.halo, &block_tie_nodes, h_edge).map_err(fracture_to_engine)?;
        warnings.push(format!(
            "info: tie `{name}` diagnostics: max_normal_gap={:.3e} m, worst {witness}, max_chord_separation={:.3e} m, coverage=[{:.4}, {:.4}], max_stencil_width={}",
            stats.max_normal_gap, stats.max_chord_separation, stats.min_coverage_ratio, stats.max_coverage_ratio, stats.max_stencil_width
        ));
    }

    Ok(())
}

fn thermal_unsupported_message(kind: &str) -> String {
    #[cfg(feature = "warp3d")]
    {
        format!("native fracture does not support {kind}; use `backend: \"warp3d\"` for thermal fracture")
    }
    #[cfg(not(feature = "warp3d"))]
    {
        format!("native fracture does not support {kind}")
    }
}

fn classify_native_fracture_step(model: &Model, step: &Step) -> std::result::Result<(), String> {
    if !matches!(step.procedure, Procedure::Static {} | Procedure::CoupledTemperatureDisplacement {} | Procedure::NonlinearStatic(_)) {
        return Err(format!(
            "native fracture only supports Static, CoupledTemperatureDisplacement, and NonlinearStatic steps, got `{}` ({})",
            step.name,
            step.procedure.name()
        ));
    }
    if !matches!(step.procedure, Procedure::CoupledTemperatureDisplacement {}) && step_has_non_structural_thermal(model, step) {
        return Err(thermal_unsupported_message("heat-transfer loads or temperature boundary conditions"));
    }
    let has_init_temp = model.initial_fields().values().any(|f| matches!(f, InitialField::Temperature { .. }));
    if let Procedure::NonlinearStatic(nl) = &step.procedure {
        if chain_has_imperfection(model, &step.name) {
            return Err("native fracture does not support `imperfection` in a `NonlinearStatic` step or its `continues_from` chain".into());
        }
        if nl.nonlinear_geometry && (has_init_temp || chain_has_thermal(model, &step.name)) {
            return Err(thermal_unsupported_message("FiniteStrain with thermal loads"));
        }
    }
    let thermal_active =
        has_init_temp || chain_has_thermal(model, &step.name) || matches!(step.procedure, Procedure::CoupledTemperatureDisplacement {});
    let is_nl = matches!(step.procedure, Procedure::NonlinearStatic(_));
    for section in model.sections().values() {
        if !matches!(section.kind, SectionKind::Solid {}) {
            continue;
        }
        let Some(mat) = model.material(&section.material) else { continue };
        if thermal_active && mat.thermal.as_ref().and_then(|t| t.expansion.as_ref()).is_some_and(|e| matches!(e, Directional::Orthotropic(_))) {
            return Err(thermal_unsupported_message("orthotropic thermal expansion"));
        }
        if is_nl && matches!(mat.plastic, Some(Plastic::JohnsonCook { .. })) {
            return Err(thermal_unsupported_message("Johnson-Cook temperature-dependent plasticity"));
        }
    }
    Ok(())
}

/// Solve `step` using FieldCraft's native static/nonlinear solver and `fracture_engine` domain integrals.
pub fn run_native_fracture(
    model: &Model,
    step: &str,
    crack: Option<&CrackFrontSpec>,
    predecessor: Option<&StaticResult>,
    limits: &Limits,
) -> Result<NativeFractureSolution> {
    run_native_fracture_with_thermal(model, step, crack, predecessor, None, &NativeThermalOptions::default(), &NativeSplitOptions::default(), limits)
}

/// As [`run_native_fracture`], with optional cached `HeatResult` transient frames, thermal options,
/// and solve-time primary/secondary split options.
#[allow(clippy::too_many_arguments)]
pub fn run_native_fracture_with_thermal(
    model: &Model,
    step: &str,
    crack: Option<&CrackFrontSpec>,
    predecessor: Option<&StaticResult>,
    heat: Option<(&HeatResult, bool /* hash_current */)>,
    thermal_opts: &NativeThermalOptions,
    split: &NativeSplitOptions,
    limits: &Limits,
) -> Result<NativeFractureSolution> {
    run_native_fracture_with_options(model, step, crack, predecessor, heat, thermal_opts, split, false, limits)
}

/// As [`run_native_fracture_with_thermal`], plus `skip_step0_equilibrium` for `NonlinearStatic`.
#[allow(clippy::too_many_arguments)]
pub fn run_native_fracture_with_options(
    model: &Model,
    step: &str,
    crack: Option<&CrackFrontSpec>,
    predecessor: Option<&StaticResult>,
    heat: Option<(&HeatResult, bool /* hash_current */)>,
    thermal_opts: &NativeThermalOptions,
    split: &NativeSplitOptions,
    skip_step0_equilibrium: bool,
    limits: &Limits,
) -> Result<NativeFractureSolution> {
    if !split.split_primary_secondary
        && (!split.primary_override_bcs.is_empty() || split.thermal_as_primary || !split.secondary_override_loads.is_empty())
    {
        return Err(EngineError::Params(
            "`primary_override_bcs`, `thermal_as_primary`, and `secondary_override_loads` require `split_primary_secondary: true`".into(),
        ));
    }
    let orig_step = model.step(step).ok_or_else(|| EngineError::Params(format!("step `{step}` does not exist")))?;
    if let Err(msg) = classify_native_fracture_step(model, orig_step) {
        return Err(EngineError::Params(msg));
    }
    if split.split_primary_secondary {
        if matches!(orig_step.procedure, Procedure::NonlinearStatic(_)) {
            return Err(EngineError::Params(
                "`split_primary_secondary` is only supported on linear `Static` and `CoupledTemperatureDisplacement` steps".into(),
            ));
        }
        let Some(spec) = crack else {
            return Err(EngineError::Params("`split_primary_secondary: true` requires `crack_front` (or `auto_crack_front: true`)".into()));
        };
        if spec.interaction_integral == Some(false) {
            return Err(EngineError::Params("`split_primary_secondary: true` requires `interaction_integral: true` (cannot be `false`)".into()));
        }
    }
    if skip_step0_equilibrium && !matches!(orig_step.procedure, Procedure::NonlinearStatic(_)) {
        return Err(EngineError::Params("`skip_step0_equilibrium` is only supported on `NonlinearStatic` steps".into()));
    }
    let resolved = model.resolve()?;

    match &orig_step.procedure {
        Procedure::CoupledTemperatureDisplacement {} => {
            if thermal_opts.heat_step.is_some() || thermal_opts.frame_stride.is_some() || thermal_opts.frame_indices.is_some() {
                return Err(EngineError::Params(
                    "CoupledTemperatureDisplacement computes its own temperature field; omit `heat_step`/`heat_frames` or switch to `Static`/`NonlinearStatic`".into(),
                ));
            }
            run_static_fracture(model, &resolved, orig_step, crack, None, thermal_opts, split, limits)
        }
        Procedure::Static {} => run_static_fracture(model, &resolved, orig_step, crack, heat, thermal_opts, split, limits),
        Procedure::NonlinearStatic(nl) => {
            let kinematics = if nl.nonlinear_geometry { KinematicsMode::FiniteStrain } else { KinematicsMode::SmallStrain };
            let final_target_lambda = nl.load_path.as_ref().and_then(|p| p.last().map(|pt| pt[1])).unwrap_or(1.0);
            let is_chained = nl.continues_from.is_some();
            run_nonlinear_fracture(
                model,
                &resolved,
                orig_step,
                crack,
                predecessor,
                heat,
                thermal_opts,
                skip_step0_equilibrium,
                limits,
                kinematics,
                final_target_lambda,
                is_chained,
            )
        }
        other => Err(EngineError::Params(format!(
            "native fracture only supports Static, CoupledTemperatureDisplacement, and NonlinearStatic steps, got `{}` ({})",
            orig_step.name,
            other.name()
        ))),
    }
}

fn select_heat_frames(heat: &HeatResult, opts: &NativeThermalOptions) -> Result<Vec<usize>> {
    let n_frames = heat.frames.len();
    if n_frames == 0 || heat.times.len() != n_frames {
        return Err(EngineError::Params(format!("cached HeatResult for step `{}` has no valid frames", heat.step)));
    }
    if opts.frame_stride.is_some() && opts.frame_indices.is_some() {
        return Err(EngineError::Params("specify at most one of `heat_frames.stride` or `heat_frames.indices`".into()));
    }
    let indices: Vec<usize> = if let Some(ref idx_list) = opts.frame_indices {
        if idx_list.is_empty() {
            return Err(EngineError::Params("`heat_frames.indices` must not be empty".into()));
        }
        let mut sorted = idx_list.clone();
        sorted.sort_unstable();
        sorted.dedup();
        if let Some(&bad) = sorted.iter().find(|&&i| i >= n_frames) {
            return Err(EngineError::Params(format!("`heat_frames.indices` entry {bad} out of range (0..{n_frames})")));
        }
        sorted
    } else if let Some(stride) = opts.frame_stride {
        if stride == 0 {
            return Err(EngineError::Params("`heat_frames.stride` must be >= 1".into()));
        }
        let mut out: Vec<usize> = (0..n_frames).step_by(stride).collect();
        if out.last().copied() != Some(n_frames - 1) {
            out.push(n_frames - 1);
        }
        out
    } else {
        (0..n_frames).collect()
    };
    Ok(indices)
}

fn build_heat_node_lookup(model: &Model, heat: &HeatResult, frame_indices: &[usize], front_nodes: &[u32]) -> Result<Vec<usize>> {
    let mut heat_idx_by_label = BTreeMap::new();
    for (idx, &label) in heat.nodes.iter().enumerate() {
        heat_idx_by_label.insert(label, idx);
    }
    let mut missing = BTreeSet::new();
    for elem in model.elements().values() {
        for &nid in &elem.nodes {
            let Some(&hi) = heat_idx_by_label.get(&nid) else {
                missing.insert(nid);
                continue;
            };
            for &fi in frame_indices {
                if !heat.frames.get(fi).and_then(|f| f.get(hi)).copied().is_some_and(f64::is_finite) {
                    missing.insert(nid);
                }
            }
        }
    }
    for &nid in front_nodes {
        let Some(&hi) = heat_idx_by_label.get(&nid) else {
            missing.insert(nid);
            continue;
        };
        for &fi in frame_indices {
            if !heat.frames.get(fi).and_then(|f| f.get(hi)).copied().is_some_and(f64::is_finite) {
                missing.insert(nid);
            }
        }
    }
    if !missing.is_empty() {
        let sample: Vec<u32> = missing.into_iter().take(8).collect();
        return Err(EngineError::Params(format!(
            "cached HeatResult `{}` is missing finite temperatures for structural/crack-front node(s) {:?}",
            heat.step, sample
        )));
    }
    let mut mesh_labels: Vec<u32> = model.nodes().keys().copied().collect();
    mesh_labels.sort_unstable();
    let mut map = Vec::with_capacity(mesh_labels.len());
    for label in mesh_labels {
        map.push(heat_idx_by_label.get(&label).copied().unwrap_or(usize::MAX));
    }
    Ok(map)
}

fn station_mean_temperature(front_nodes: &[u32], temp_lookup: &BTreeMap<u32, f64>, step_name: &str) -> Result<Option<f64>> {
    if front_nodes.is_empty() {
        return Ok(None);
    }
    let mut sum = 0.0;
    for &nid in front_nodes {
        let Some(&t) = temp_lookup.get(&nid).filter(|v| v.is_finite()) else {
            return Err(EngineError::Params(format!("step `{step_name}`: crack-front node {nid} lacks a finite nodal temperature")));
        };
        sum += t;
    }
    Ok(Some(sum / (front_nodes.len() as f64)))
}

fn frame_max_j(domains: &[DomainIntegralResult], step_name: &str) -> Result<Option<f64>> {
    let mut max_j: Option<f64> = None;
    for dom in domains {
        for r in &dom.rings {
            if !r.j.is_finite() {
                return Err(EngineError::Params(format!(
                    "step `{step_name}`: non-finite J-integral ({}) on domain `{}` ring {}",
                    r.j, dom.domain_id, r.ring
                )));
            }
            max_j = Some(match max_j {
                Some(prev) => prev.max(r.j),
                None => r.j,
            });
        }
    }
    Ok(max_j)
}

fn build_step0_summary(model: &Model, static_result: &StaticResult, skip_step0_equilibrium: bool, step0_max_peeq: Option<f64>) -> Step0Summary {
    let has_initial_stress = model.initial_fields().values().any(|f| matches!(f, InitialField::Stress { .. }));
    let Some(nl) = static_result.nonlinear.as_ref() else {
        return Step0Summary { status: Step0Status::NotApplicable, max_peeq: None, residual_norm: None, iterations: None };
    };
    if !has_initial_stress {
        return Step0Summary { status: Step0Status::NotApplicable, max_peeq: None, residual_norm: None, iterations: None };
    }
    if skip_step0_equilibrium {
        return Step0Summary { status: Step0Status::Skipped, max_peeq: None, residual_norm: None, iterations: None };
    }
    match nl.step0.as_deref() {
        Some(inc) if inc.iterations.is_empty() => {
            Step0Summary { status: Step0Status::AlreadyEquilibrated, max_peeq: step0_max_peeq, residual_norm: None, iterations: Some(0) }
        }
        Some(inc) => Step0Summary {
            status: Step0Status::Converged,
            max_peeq: step0_max_peeq,
            residual_norm: inc.iterations.last().map(|it| it.force),
            iterations: Some(inc.iterations.len()),
        },
        None => Step0Summary { status: Step0Status::NotApplicable, max_peeq: None, residual_norm: None, iterations: None },
    }
}

/// Normalize flat WARP3D fracture output into a canonical [`StepFractureHistory`].
///
/// Groups domain results by `dom.step` (matching `Warp3dSolution::step_numbers`, which is
/// the sorted list of solved WARP3D step numbers, one per increment rather than one per
/// station). Pairs `load_factor` from `static_result.nonlinear` converged increments
/// (defaulting to `1.0` for linear static steps).
pub(crate) fn normalize_warp3d_fracture_history(
    step_name: &str,
    static_result: &StaticResult,
    fracture: &[DomainIntegralResult],
    step_numbers: &[usize],
    domains_truncated: bool,
    step1_is_elastic: Option<bool>,
    definition: Option<[u8; 32]>,
    crack_set: Option<(String, [u8; 32])>,
) -> Result<Option<StepFractureHistory>> {
    if fracture.is_empty() {
        return Ok(None);
    }
    let is_nonlinear = static_result.nonlinear.is_some();
    let nl = static_result.nonlinear.as_ref();
    let converged_incs: Vec<_> = nl.map_or_else(Vec::new, |h| h.increments.iter().filter(|inc| inc.converged).collect());
    let mut frames = Vec::new();
    if step_numbers.is_empty() {
        let stations = build_station_records(fracture, None, None, step_name)?;
        frames.push(FrameFractureRecord { frame_index: 0, time_s: None, load_factor: 1.0, stations, primary_reaction: None });
    } else {
        let mut grouped: BTreeMap<usize, Vec<DomainIntegralResult>> = BTreeMap::new();
        for dom in fracture {
            grouped.entry(dom.step).or_default().push(dom.clone());
        }
        for (step_num, doms) in grouped {
            let pos = step_numbers.iter().position(|&s| s == step_num);
            let frame_index = if is_nonlinear { pos.map_or(step_num, |p| p + 1) } else { 0 };
            let load_factor = if is_nonlinear {
                nl.and_then(|h| h.frames.get(frame_index).map(|f| f.load_factor))
                    .or_else(|| pos.and_then(|p| converged_incs.get(p)).map(|inc| inc.load_factor))
                    .or_else(|| step_num.checked_sub(1).and_then(|i| nl.and_then(|h| h.increments.get(i))).map(|inc| inc.load_factor))
                    .unwrap_or(1.0)
            } else {
                1.0
            };
            let stations = build_station_records(&doms, None, None, step_name)?;
            frames.push(FrameFractureRecord { frame_index, time_s: None, load_factor, stations, primary_reaction: None });
        }
    }
    Ok(Some(StepFractureHistory {
        step: step_name.to_string(),
        frames,
        split_provenance: None,
        primary_reaction: None,
        definition,
        crack_set,
        domains_truncated: Some(domains_truncated),
        step1_is_elastic,
        backend: Some(FractureBackend::Warp3d),
        step0: None,
    }))
}

fn build_station_records(
    domains: &[DomainIntegralResult],
    temp_lookup: Option<&BTreeMap<u32, f64>>,
    split_rings: Option<&[Option<Vec<SplitRingSample>>]>,
    step_name: &str,
) -> Result<Vec<StationFractureRecord>> {
    let mut out = Vec::with_capacity(domains.len());
    for (i, dom) in domains.iter().enumerate() {
        let temperature_k = match temp_lookup {
            Some(map) => station_mean_temperature(&dom.front_nodes, map, step_name)?,
            None => None,
        };
        let split = split_rings.and_then(|s| s.get(i).cloned()).flatten();
        out.push(StationFractureRecord { domain_id: dom.domain_id.clone(), temperature_k, domain: dom.clone(), split_rings: split });
    }
    Ok(out)
}

fn disp_by_node_from_u(mesh: &fieldcraft_solver::system::Mesh, u: &[f64]) -> BTreeMap<u32, [f64; 3]> {
    let mut disp_by_node = BTreeMap::new();
    for (slot, &label) in mesh.labels.iter().enumerate() {
        if let (Ok(dx), Ok(dy), Ok(dz)) =
            (mesh.dof(slot, fieldcraft_fem::DofKind::Ux), mesh.dof(slot, fieldcraft_fem::DofKind::Uy), mesh.dof(slot, fieldcraft_fem::DofKind::Uz))
        {
            disp_by_node.insert(label, [u.get(dx).copied().unwrap_or(0.0), u.get(dy).copied().unwrap_or(0.0), u.get(dz).copied().unwrap_or(0.0)]);
        }
    }
    disp_by_node
}

fn extract_split_rings_for_stations(
    step_res_total: &FractureStepResult,
    step_res_p: &FractureStepResult,
    step_res_sr: &FractureStepResult,
) -> Vec<Option<Vec<SplitRingSample>>> {
    step_res_total
        .stations
        .iter()
        .enumerate()
        .map(|(i, st_tot)| {
            let (Some(st_p), Some(st_sr)) = (step_res_p.stations.get(i), step_res_sr.stations.get(i)) else {
                return None;
            };
            let (InteractionOutcome::Computed(ir_p), InteractionOutcome::Computed(ir_sr)) = (&st_p.interaction, &st_sr.interaction) else {
                return None;
            };
            let p_map: BTreeMap<usize, &fracture_engine::InteractionRingTerms> = ir_p.rings.iter().map(|r| (r.ring, r)).collect();
            let sr_map: BTreeMap<usize, &fracture_engine::InteractionRingTerms> = ir_sr.rings.iter().map(|r| (r.ring, r)).collect();
            let mut out = Vec::with_capacity(st_tot.rings.len());
            for rj in &st_tot.rings {
                let (Some(rp), Some(rsr)) = (p_map.get(&rj.ring), sr_map.get(&rj.ring)) else {
                    return None;
                };
                out.push(SplitRingSample {
                    ring: rj.ring,
                    k_i_primary: rp.k_i,
                    k_i_secondary: rsr.k_i,
                    t_11_primary: rp.t_11,
                    t_11_secondary: rsr.t_11,
                });
            }
            Some(out)
        })
        .collect()
}

/// Whether `system::loads` assembles this load into the mechanical load vector. Heat-transfer
/// loads, `Temperature` fields and electromagnetic sources are not mechanical load vectors.
fn is_mechanical_load(load: &Load) -> bool {
    matches!(
        load,
        Load::Force { .. }
            | Load::Moment { .. }
            | Load::Traction { .. }
            | Load::Pressure { .. }
            | Load::Gravity { .. }
            | Load::BodyForce { .. }
            | Load::Centrifugal { .. }
            | Load::PipePressure { .. }
            | Load::HydrostaticPressure { .. }
            | Load::BearingLoad { .. }
            | Load::RemoteLoad { .. }
    )
}

/// Validate `secondary_override_loads` against `step` and return the name set. Each name must
/// resolve to a mechanical load active in `step`.
fn secondary_override_set(model: &Model, step: &Step, secondary_override_loads: &[String]) -> Result<BTreeSet<String>> {
    let mut secondary: BTreeSet<String> = BTreeSet::new();
    for load_name in secondary_override_loads {
        let Some(load) = model.load(load_name) else {
            return Err(EngineError::Params(format!("unknown load `{load_name}` in `secondary_override_loads`")));
        };
        if !step.loads.contains(load_name) {
            return Err(EngineError::Params(format!("load `{load_name}` in `secondary_override_loads` is not active in step `{}`", step.name)));
        }
        if !is_mechanical_load(load) {
            return Err(EngineError::Params(format!(
                "`secondary_override_loads` only accepts mechanical loads (`{load_name}` is a `{}` load)",
                load.kind()
            )));
        }
        secondary.insert(load_name.clone());
    }
    Ok(secondary)
}

/// Split the step's mechanical load vector into (primary, secondary) parts: names in
/// `secondary_override_loads` assemble into the secondary vector, every other mechanical load
/// stays primary (API 579-1 §9.3.4.3 default).
fn partition_mechanical_loads(
    model: &Model,
    resolved: &Resolved,
    mesh: &fieldcraft_solver::system::Mesh,
    step: &Step,
    active: &[bool],
    secondary_override_loads: &[String],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let secondary = secondary_override_set(model, step, secondary_override_loads)?;
    if secondary.is_empty() {
        let f_p = fieldcraft_solver::system::loads(model, resolved, mesh, step, active)?;
        let f_s = vec![0.0; mesh.dofs()];
        return Ok((f_p, f_s));
    }
    let mut primary_step = step.clone();
    primary_step.loads.retain(|n| !secondary.contains(n.as_str()));
    let mut secondary_step = step.clone();
    secondary_step.loads.retain(|n| secondary.contains(n.as_str()));
    let f_p = fieldcraft_solver::system::loads(model, resolved, mesh, &primary_step, active)?;
    let f_s = fieldcraft_solver::system::loads(model, resolved, mesh, &secondary_step, active)?;
    Ok((f_p, f_s))
}

fn partition_prescribed_displacements(
    model: &Model,
    resolved: &Resolved,
    mesh: &fieldcraft_solver::system::Mesh,
    step: &Step,
    active: &[bool],
    primary_override_bcs: &[String],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut override_set: BTreeSet<&str> = BTreeSet::new();
    for bc_name in primary_override_bcs {
        let Some(bc) = model.boundary_condition(bc_name) else {
            return Err(EngineError::Params(format!("unknown boundary condition `{bc_name}` in `primary_override_bcs`")));
        };
        if !step.boundary_conditions.contains(bc_name) {
            return Err(EngineError::Params(format!(
                "boundary condition `{bc_name}` in `primary_override_bcs` is not active in step `{}`",
                step.name
            )));
        }
        if !matches!(bc, BoundaryCondition::Displacement { .. }) {
            return Err(EngineError::Params(format!(
                "`primary_override_bcs` only accepts `Displacement` boundary conditions (`{bc_name}` is not a prescribed-displacement BC)"
            )));
        }
        override_set.insert(bc_name.as_str());
    }

    let ndofs = mesh.dofs();
    let mut u_p_p = vec![0.0; ndofs];
    let mut u_p_sr = vec![0.0; ndofs];
    let mut seen_nonzero: Vec<Option<bool>> = vec![None; ndofs];

    for name in &step.boundary_conditions {
        let Some(bc) = model.boundary_condition(name) else {
            return Err(EngineError::Params(format!("boundary condition `{name}` is missing")));
        };
        let slots: Vec<usize> = match bc.target() {
            Target::ReferencePoint(rp) => match mesh.point(rp) {
                Some(rp_idx) => vec![mesh.layout.point_slot(rp_idx)],
                None => continue,
            },
            target @ Target::Set(_) => resolved.target_nodes(target).iter().filter_map(|l| mesh.layout.slot(*l)).collect(),
        };
        let is_override = override_set.contains(name.as_str());
        for slot in slots {
            for kind in mesh.layout.kinds(slot).iter() {
                let Some(v) = kind.number().and_then(|dof| bc.value(dof)) else { continue };
                let index = mesh.dof(slot, kind)?;
                if !active.get(index).copied().unwrap_or(false) {
                    continue;
                }
                if v != 0.0 {
                    if let Some(prev_override) = seen_nonzero[index]
                        && prev_override != is_override
                    {
                        return Err(EngineError::Params(format!(
                            "`primary_override_bcs`: boundary condition `{name}` overlaps another nonzero prescribed-displacement BC on {} with conflicting override status",
                            mesh.describe_dof(index)
                        )));
                    }
                    seen_nonzero[index] = Some(is_override);
                    if is_override {
                        u_p_p[index] = v;
                    } else {
                        u_p_sr[index] = v;
                    }
                }
            }
        }
    }
    Ok((u_p_p, u_p_sr))
}

fn check_crack_zone_materials(model: &Model, resolved: &Resolved, halo_elements: &[u32]) -> Result<()> {
    let mut mats: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (sec_name, sec) in model.sections() {
        if !matches!(sec.kind, SectionKind::Solid {}) {
            continue;
        }
        let Some(rsec) = resolved.sets.get(&sec.set) else { continue };
        let elem_set: BTreeSet<u32> = rsec.elements.iter().copied().collect();
        if halo_elements.iter().any(|e| elem_set.contains(e)) {
            mats.entry(sec.material.clone()).or_default().insert(sec_name.clone());
        }
    }
    if mats.len() > 1 {
        let desc: Vec<String> =
            mats.into_iter().map(|(m, secs)| format!("`{m}` (section(s): {})", secs.into_iter().collect::<Vec<_>>().join(", "))).collect();
        return Err(EngineError::Params(format!(
            "bimaterial crack-zone interface is not supported until I_mat is implemented (found materials: {})",
            desc.join("; ")
        )));
    }
    Ok(())
}

fn check_crack_face_convection_warning(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    heat_step_name: Option<&str>,
    corners: &[u32],
    is_closed: bool,
    crack_face_convection: bool,
    warnings: &mut Vec<String>,
) {
    if crack_face_convection || is_closed || corners.len() < 2 {
        return;
    }
    let endpoints = [corners[0], corners[corners.len() - 1]];
    // Build exterior solid faces (faces belonging to exactly 1 solid element).
    let mut face_counts: BTreeMap<[u32; 4], (usize, Vec<u32>, Vec<u32>)> = BTreeMap::new();
    let mut front_elems = BTreeSet::new();
    for (&eid, elem) in model.elements() {
        if elem.nodes.iter().any(|n| endpoints.contains(n)) {
            front_elems.insert(eid);
        }
        for f in elem.kind.faces() {
            let nodes: Vec<u32> = f.iter().filter_map(|&idx| elem.nodes.get(idx).copied()).collect();
            if nodes.len() >= 3 {
                let mut key_nodes = nodes.clone();
                key_nodes.sort_unstable();
                let key = [key_nodes[0], key_nodes[1], key_nodes[2], key_nodes.get(3).copied().unwrap_or(u32::MAX)];
                let entry = face_counts.entry(key).or_insert_with(|| (0, Vec::new(), nodes));
                entry.0 += 1;
                if entry.0 == 1 {
                    entry.1.push(eid);
                }
            }
        }
    }
    let mut exterior_nodes = BTreeSet::new();
    let mut crack_front_exterior_nodes = BTreeSet::new();
    for (cnt, elems, face_nodes) in face_counts.values() {
        if *cnt == 1 {
            let is_front_elem = elems.iter().any(|e| front_elems.contains(e));
            for &nid in face_nodes {
                exterior_nodes.insert(nid);
                if is_front_elem {
                    crack_front_exterior_nodes.insert(nid);
                }
            }
        }
    }
    if !endpoints.iter().any(|ep| exterior_nodes.contains(ep)) {
        return;
    }
    let thermal_step = heat_step_name.and_then(|n| model.step(n)).unwrap_or(step);
    let mut touches = false;
    for bc_name in &thermal_step.boundary_conditions {
        let Some(BoundaryCondition::Temperature { target, .. }) = model.boundary_condition(bc_name) else {
            continue;
        };
        if resolved.target_nodes(target).iter().any(|n| endpoints.contains(n) || crack_front_exterior_nodes.contains(n)) {
            touches = true;
            break;
        }
    }
    if !touches {
        for load_name in &thermal_step.loads {
            let Some(load) = model.load(load_name) else { continue };
            let set_name = match load {
                Load::SurfaceFlux { set, .. } | Load::Convection { set, .. } | Load::Radiation { set, .. } => set,
                _ => continue,
            };
            let Some(rset) = resolved.sets.get(set_name) else { continue };
            let hits_node = rset.nodes.iter().any(|n| endpoints.contains(n) || crack_front_exterior_nodes.contains(n))
                || rset.faces.iter().any(|fc| {
                    model.face_nodes(*fc).is_some_and(|nodes| nodes.iter().any(|n| endpoints.contains(n) || crack_front_exterior_nodes.contains(n)))
                });
            if hits_node {
                touches = true;
                break;
            }
        }
    }
    if touches {
        warnings.push(
            "surface-breaking crack front touches thermal boundary conditions while `crack_face_convection` is false; interior crack faces default to adiabatic (set `crack_face_convection: true` if fluid/convection enters the crack)".into(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_static_fracture(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    crack: Option<&CrackFrontSpec>,
    heat: Option<(&HeatResult, bool)>,
    thermal_opts: &NativeThermalOptions,
    split: &NativeSplitOptions,
    limits: &Limits,
) -> Result<NativeFractureSolution> {
    if split.split_primary_secondary {
        let orig_spec = crack
            .ok_or_else(|| EngineError::Params("`split_primary_secondary: true` requires `crack_front` (or `auto_crack_front: true`)".into()))?;
        return run_static_split_fracture(model, resolved, step, orig_spec, heat, thermal_opts, split, limits);
    }
    let prepared = if let Some(spec) = crack { Some(prepare_domain(model, resolved, step, spec, KinematicsMode::SmallStrain)?) } else { None };
    let mut warnings: Vec<String> = Vec::new();
    let mut warned_inapplicable: BTreeSet<MechanicalOnlyReason> = BTreeSet::new();
    let mut warned_single_ring = false;

    if let (Some(prep), Some((heat_res, hash_current))) = (prepared.as_ref(), heat) {
        if !hash_current {
            return Err(EngineError::Params(format!("cached HeatResult `{}` is stale; re-run `solve.heat`", heat_res.step)));
        }
        check_crack_face_convection_warning(
            model,
            resolved,
            step,
            Some(&heat_res.step),
            &prep.ordered_corners,
            prep.is_closed,
            thermal_opts.crack_face_convection,
            &mut warnings,
        );
    } else if let Some(prep) = prepared.as_ref() {
        check_crack_face_convection_warning(
            model,
            resolved,
            step,
            None,
            &prep.ordered_corners,
            prep.is_closed,
            thermal_opts.crack_face_convection,
            &mut warnings,
        );
    }

    if let Some((heat_res, hash_current)) = heat {
        if !hash_current {
            return Err(EngineError::Params(format!("cached HeatResult `{}` is stale; re-run `solve.heat`", heat_res.step)));
        }
        let frame_indices = select_heat_frames(heat_res, thermal_opts)?;
        let front_nodes = prepared.as_ref().map_or(&[][..], |p| p.front_nodes.as_slice());
        let heat_map = build_heat_node_lookup(model, heat_res, &frame_indices, front_nodes)?;
        let mesh = fieldcraft_solver::system::Mesh::new(model, resolved, limits.max_dofs)?;
        let mut sys_warnings = Vec::new();
        let initial = fieldcraft_solver::system::InitialState::new(model, &mesh, step, &mut sys_warnings)?;
        warnings.extend(sys_warnings);
        let red = fieldcraft_solver::analysis::reduction_for_step(model, resolved, &mesh, step, limits, &mut warnings)?;
        let mech_f = fieldcraft_solver::system::loads(model, resolved, &mesh, step, &red.active)?;

        let mut rhs_storage: Vec<Vec<f64>> = Vec::with_capacity(frame_indices.len());
        let mut frame_fields: Vec<Vec<Option<f64>>> = Vec::with_capacity(frame_indices.len());
        for &fi in &frame_indices {
            let hframe = &heat_res.frames[fi];
            let field: Vec<Option<f64>> = heat_map.iter().map(|&hi| if hi == usize::MAX { None } else { hframe.get(hi).copied() }).collect();
            let mut f_i = mech_f.clone();
            fieldcraft_solver::system::add_thermal_loads(&mut f_i, &mesh, &field, &initial.temperature)?;
            initial.add_stress_loads(&mut f_i, &mesh)?;
            rhs_storage.push(f_i);
            frame_fields.push(field);
        }
        let rhs_refs: Vec<&[f64]> = rhs_storage.iter().map(Vec::as_slice).collect();

        let elem_props = prepared.as_ref().map(|p| collect_halo_element_props(model, resolved, p.domain.halo_elements())).transpose()?;
        let nodal_initial_stress = if prepared.as_ref().is_some_and(|p| p.has_initial_stress) { model.initial_state()?.1 } else { BTreeMap::new() };
        let init_temp_map: BTreeMap<u32, f64> =
            mesh.labels.iter().copied().zip(initial.temperature.iter().copied()).filter_map(|(l, t)| t.map(|v| (l, v))).collect();

        let mut frame_records: Vec<FrameFractureRecord> = Vec::with_capacity(frame_indices.len());
        let mut peak_k: Option<usize> = None;
        let mut peak_j: f64 = f64::NEG_INFINITY;
        let mut peak_domains: Vec<DomainIntegralResult> = Vec::new();

        let mut cb_err: Option<EngineError> = None;
        gate_crack_block_ties(model, resolved, step, prepared.as_ref(), limits, &mut warnings)?;
        solve_static_batch_rhs(model, Some(&step.name), limits, &rhs_refs, |k, u| {
            let fi = frame_indices[k];
            let time_s = heat_res.times.get(fi).copied();
            let step_num = k + 1;

            let mut temp_by_node = BTreeMap::new();
            for (n_idx, &label) in mesh.labels.iter().enumerate() {
                if let Some(t) = frame_fields[k].get(n_idx).copied().flatten() {
                    temp_by_node.insert(label, t);
                }
            }

            let mut frame_domains = Vec::new();
            if let (Some(spec), Some(prep), Some(props)) = (crack, prepared.as_ref(), elem_props.as_ref()) {
                let disp_by_node = disp_by_node_from_u(&mesh, u);
                let snap = StaticSnapshot {
                    model,
                    increment: step_num,
                    load_factor: 1.0,
                    disp_by_node,
                    has_thermal_field: true,
                    temp_by_node: temp_by_node.clone(),
                    init_temp_by_node: init_temp_map.clone(),
                    elem_props: props,
                    nodal_initial_stress: &nodal_initial_stress,
                };
                let meta = StepMetadata { step_index: k };
                let interaction_requested = spec.interaction_integral.unwrap_or(false);
                let interaction_stress_state = Some(spec.interaction_stress_state.unwrap_or_default());
                let step_res = match if interaction_requested { prep.domain.evaluate_all(&snap, meta) } else { prep.domain.evaluate_j(&snap, meta) } {
                    Ok(r) => r,
                    Err(e) => {
                        cb_err = Some(fracture_to_engine(e));
                        return Err(fieldcraft_solver::Error::Internal("fracture_engine evaluation failed".into()));
                    }
                };
                map_step_result(
                    &step_res,
                    prep,
                    spec.function_type,
                    interaction_stress_state,
                    &mut frame_domains,
                    &mut warnings,
                    &mut warned_inapplicable,
                    &mut warned_single_ring,
                );
                match frame_max_j(&frame_domains, &step.name) {
                    Ok(Some(j_val)) => {
                        if peak_k.is_none() || j_val > peak_j {
                            peak_j = j_val;
                            peak_k = Some(k);
                            peak_domains = frame_domains.clone();
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        cb_err = Some(e);
                        return Err(fieldcraft_solver::Error::Internal("non-finite J".into()));
                    }
                }
            }
            let stations = match build_station_records(&frame_domains, Some(&temp_by_node), None, &step.name) {
                Ok(s) => s,
                Err(e) => {
                    cb_err = Some(e);
                    return Err(fieldcraft_solver::Error::Internal("station temperature failed".into()));
                }
            };
            frame_records.push(FrameFractureRecord { frame_index: fi, time_s, load_factor: 1.0, stations, primary_reaction: None });
            Ok(())
        })
        .map_err(|e| cb_err.unwrap_or(EngineError::Solver(e)))?;

        let chosen_k = peak_k.unwrap_or_else(|| frame_indices.len().saturating_sub(1));
        // `gate_crack_block_ties` already ran before `solve_static_batch_rhs` on the same model/step.
        let static_result = solve_static_with_field(model, Some(&step.name), limits, Some(&frame_fields[chosen_k]))?;
        let step0 = Some(build_step0_summary(model, &static_result, false, None));
        let history = frame_records.iter().any(|f| !f.stations.is_empty()).then(|| StepFractureHistory {
            step: step.name.clone(),
            frames: frame_records,
            split_provenance: None,
            primary_reaction: None,
            definition: None,
            crack_set: None,
            domains_truncated: Some(false),
            step1_is_elastic: Some(true),
            backend: Some(FractureBackend::Native),
            step0,
        });
        let step_numbers = if peak_domains.is_empty() { Vec::new() } else { vec![chosen_k + 1] };
        return Ok(NativeFractureSolution {
            static_result,
            ancestor_results: Vec::new(),
            fracture: peak_domains,
            step_numbers,
            domains_truncated: false,
            step1_is_elastic: Some(true),
            step0_max_peeq: None,
            warnings,
            history,
        });
    }

    gate_crack_block_ties(model, resolved, step, prepared.as_ref(), limits, &mut warnings)?;
    let static_result = solve_static(model, Some(&step.name), limits)?;
    let mut fracture: Vec<DomainIntegralResult> = Vec::new();

    if let (Some(spec), Some(prep)) = (crack, prepared.as_ref()) {
        let halo = prep.domain.halo_elements();
        let elem_props = collect_halo_element_props(model, resolved, halo)?;
        let nodal_initial_stress = if prep.has_initial_stress {
            let (_, stress_map) = model.initial_state()?;
            stress_map
        } else {
            BTreeMap::new()
        };

        let snap1 = StaticSnapshot::new(model, 1, 1.0, Some(&static_result), &elem_props, &nodal_initial_stress);
        let meta = StepMetadata { step_index: 0 };
        let interaction_requested = spec.interaction_integral.unwrap_or(false);
        let interaction_stress_state = Some(spec.interaction_stress_state.unwrap_or_default());
        let step_res = if interaction_requested { prep.domain.evaluate_all(&snap1, meta) } else { prep.domain.evaluate_j(&snap1, meta) }
            .map_err(fracture_to_engine)?;

        map_step_result(
            &step_res,
            prep,
            spec.function_type,
            interaction_stress_state,
            &mut fracture,
            &mut warnings,
            &mut warned_inapplicable,
            &mut warned_single_ring,
        );
    }

    let temp_lookup: Option<BTreeMap<u32, f64>> =
        static_result.temperature.as_ref().map(|temps| static_result.nodes.iter().copied().zip(temps.iter().copied()).collect());
    let stations = build_station_records(&fracture, temp_lookup.as_ref(), None, &step.name)?;
    let history = if stations.is_empty() {
        None
    } else {
        Some(StepFractureHistory {
            step: step.name.clone(),
            frames: vec![FrameFractureRecord { frame_index: 0, time_s: None, load_factor: 1.0, stations, primary_reaction: None }],
            split_provenance: None,
            primary_reaction: None,
            definition: None,
            crack_set: None,
            domains_truncated: Some(false),
            step1_is_elastic: Some(true),
            backend: Some(FractureBackend::Native),
            step0: Some(build_step0_summary(model, &static_result, false, None)),
        })
    };

    Ok(NativeFractureSolution {
        static_result,
        ancestor_results: Vec::new(),
        fracture,
        step_numbers: vec![1],
        domains_truncated: false,
        step1_is_elastic: Some(true),
        step0_max_peeq: None,
        warnings,
        history,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_static_split_fracture(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    orig_spec: &CrackFrontSpec,
    heat: Option<(&HeatResult, bool)>,
    thermal_opts: &NativeThermalOptions,
    split: &NativeSplitOptions,
    limits: &Limits,
) -> Result<NativeFractureSolution> {
    if orig_spec.interaction_integral == Some(false) {
        return Err(EngineError::Params("`split_primary_secondary: true` requires `interaction_integral: true` (cannot be `false`)".into()));
    }
    let mut warnings: Vec<String> = Vec::new();
    let mut warned_inapplicable: BTreeSet<MechanicalOnlyReason> = BTreeSet::new();
    let mut warned_single_ring = false;
    let mut spec_owned = orig_spec.clone();
    if spec_owned.interaction_integral.is_none() {
        spec_owned.interaction_integral = Some(true);
        warnings.push("info: auto-enabled `interaction_integral: true` for primary/secondary split".into());
        log::info!("solve.static: auto-enabled interaction_integral=true for primary/secondary split on step `{}`", step.name);
    }
    let spec = &spec_owned;
    // Fail fast on unknown/inactive/non-mechanical secondary loads, before domain preparation.
    secondary_override_set(model, step, &split.secondary_override_loads)?;
    let prep = prepare_domain(model, resolved, step, spec, KinematicsMode::SmallStrain)?;

    if let Some((heat_res, hash_current)) = heat {
        if !hash_current {
            return Err(EngineError::Params(format!("cached HeatResult `{}` is stale; re-run `solve.heat`", heat_res.step)));
        }
        check_crack_face_convection_warning(
            model,
            resolved,
            step,
            Some(&heat_res.step),
            &prep.ordered_corners,
            prep.is_closed,
            thermal_opts.crack_face_convection,
            &mut warnings,
        );
    } else {
        check_crack_face_convection_warning(
            model,
            resolved,
            step,
            None,
            &prep.ordered_corners,
            prep.is_closed,
            thermal_opts.crack_face_convection,
            &mut warnings,
        );
    }

    let mesh = fieldcraft_solver::system::Mesh::new(model, resolved, limits.max_dofs)?;
    let mut sys_warnings = Vec::new();
    let initial = fieldcraft_solver::system::InitialState::new(model, &mesh, step, &mut sys_warnings)?;
    warnings.extend(sys_warnings);
    let red = fieldcraft_solver::analysis::reduction_for_step(model, resolved, &mesh, step, limits, &mut warnings)?;
    let (u_p_p, u_p_sr) = partition_prescribed_displacements(model, resolved, &mesh, step, &red.active, &split.primary_override_bcs)?;

    let (mech_f_p, mech_f_s) = partition_mechanical_loads(model, resolved, &mesh, step, &red.active, &split.secondary_override_loads)?;
    let mut init_stress_f = vec![0.0; mesh.dofs()];
    initial.add_stress_loads(&mut init_stress_f, &mesh)?;

    let (frame_indices, frame_times, frame_fields, f_p_storage, f_sr_storage): (
        Vec<usize>,
        Vec<Option<f64>>,
        Vec<Option<Vec<Option<f64>>>>,
        Vec<Vec<f64>>,
        Vec<Vec<f64>>,
    ) = if let Some((heat_res, _)) = heat {
        let indices = select_heat_frames(heat_res, thermal_opts)?;
        let heat_map = build_heat_node_lookup(model, heat_res, &indices, &prep.front_nodes)?;
        let mut times = Vec::with_capacity(indices.len());
        let mut fields = Vec::with_capacity(indices.len());
        let mut fp_vec = Vec::with_capacity(indices.len());
        let mut fsr_vec = Vec::with_capacity(indices.len());
        for &fi in &indices {
            let hframe = &heat_res.frames[fi];
            let field: Vec<Option<f64>> = heat_map.iter().map(|&hi| if hi == usize::MAX { None } else { hframe.get(hi).copied() }).collect();
            let mut therm_f = vec![0.0; mesh.dofs()];
            fieldcraft_solver::system::add_thermal_loads(&mut therm_f, &mesh, &field, &initial.temperature)?;
            if split.thermal_as_primary {
                let f_p_k: Vec<f64> = mech_f_p.iter().zip(&therm_f).map(|(a, b)| a + b).collect();
                fp_vec.push(f_p_k);
                let f_sr_k: Vec<f64> = init_stress_f.iter().zip(&mech_f_s).map(|(a, b)| a + b).collect();
                fsr_vec.push(f_sr_k);
            } else {
                let f_sr_k: Vec<f64> = init_stress_f.iter().zip(&therm_f).zip(&mech_f_s).map(|((a, b), c)| a + b + c).collect();
                fp_vec.push(mech_f_p.clone());
                fsr_vec.push(f_sr_k);
            }
            times.push(heat_res.times.get(fi).copied());
            fields.push(Some(field));
        }
        (indices, times, fields, fp_vec, fsr_vec)
    } else {
        let f_sr0: Vec<f64> = init_stress_f.iter().zip(&mech_f_s).map(|(a, b)| a + b).collect();
        (vec![0], vec![None], vec![None], vec![mech_f_p], vec![f_sr0])
    };

    let batch_frames: Vec<SplitBatchFrame<'_>> = (0..frame_indices.len())
        .map(|k| SplitBatchFrame { f_p: &f_p_storage[k], f_sr: &f_sr_storage[k], external_field: frame_fields[k].as_deref() })
        .collect();
    let batch_spec = SplitBatchSpec { u_p_p: &u_p_p, u_p_sr: &u_p_sr, thermal_as_primary: split.thermal_as_primary, frames: &batch_frames };

    let elem_props = collect_halo_element_props(model, resolved, prep.domain.halo_elements())?;
    let nodal_initial_stress = if prep.has_initial_stress { model.initial_state()?.1 } else { BTreeMap::new() };
    let empty_initial_stress: BTreeMap<u32, [f64; 6]> = BTreeMap::new();
    let init_temp_map: BTreeMap<u32, f64> =
        mesh.labels.iter().copied().zip(initial.temperature.iter().copied()).filter_map(|(l, t)| t.map(|v| (l, v))).collect();

    let n_frames = frame_indices.len();
    let n_plus_one_mode = split.thermal_as_primary && n_frames > 1;
    let interaction_stress_state = Some(spec.interaction_stress_state.unwrap_or_default());

    let mut frame_records: Vec<FrameFractureRecord> = Vec::with_capacity(n_frames);
    let mut peak_k: Option<usize> = None;
    let mut peak_j: f64 = f64::NEG_INFINITY;
    let mut peak_domains: Vec<DomainIntegralResult> = Vec::new();
    let mut cb_err: Option<EngineError> = None;
    let mut cached_const_p: Option<fracture_engine::FractureStepResult> = None;
    let mut cached_const_sr: Option<fracture_engine::FractureStepResult> = None;

    gate_crack_block_ties(model, resolved, step, Some(&prep), limits, &mut warnings)?;
    let out = solve_static_split_batch(model, Some(&step.name), limits, &batch_spec, |k, u_total, u_p, u_sr, frame_r_p, frame_field| {
        let fi = frame_indices[k];
        let time_s = frame_times[k];
        let step_num = k + 1;

        let mut temp_by_node = BTreeMap::new();
        if let Some(fld) = frame_field {
            for (n_idx, &label) in mesh.labels.iter().enumerate() {
                if let Some(t) = fld.get(n_idx).copied().flatten() {
                    temp_by_node.insert(label, t);
                }
            }
        }
        let has_thermal_field = frame_field.is_some();

        let snap_total = StaticSnapshot {
            model,
            increment: step_num,
            load_factor: 1.0,
            disp_by_node: disp_by_node_from_u(&mesh, u_total),
            has_thermal_field,
            temp_by_node: temp_by_node.clone(),
            init_temp_by_node: init_temp_map.clone(),
            elem_props: &elem_props,
            nodal_initial_stress: &nodal_initial_stress,
        };

        let meta = StepMetadata { step_index: k };
        let (step_res_total, step_res_p_owned, step_res_sr_owned);
        let (step_res_p, step_res_sr): (&fracture_engine::FractureStepResult, &fracture_engine::FractureStepResult) = {
            let mut eval_snap = |snap: &StaticSnapshot<'_>, label: &'static str| {
                prep.domain.evaluate_all(snap, meta).map_err(|e| {
                    cb_err = Some(fracture_to_engine(e));
                    fieldcraft_solver::Error::Internal(label.into())
                })
            };
            step_res_total = eval_snap(&snap_total, "fracture_engine total evaluation failed")?;
            let p_ref = if !split.thermal_as_primary {
                if let Some(ref r) = cached_const_p {
                    r
                } else {
                    let snap_p = StaticSnapshot {
                        model,
                        increment: step_num,
                        load_factor: 1.0,
                        disp_by_node: disp_by_node_from_u(&mesh, u_p),
                        has_thermal_field: false,
                        temp_by_node: BTreeMap::new(),
                        init_temp_by_node: BTreeMap::new(),
                        elem_props: &elem_props,
                        nodal_initial_stress: &empty_initial_stress,
                    };
                    cached_const_p.insert(eval_snap(&snap_p, "fracture_engine primary evaluation failed")?)
                }
            } else {
                let snap_p = StaticSnapshot {
                    model,
                    increment: step_num,
                    load_factor: 1.0,
                    disp_by_node: disp_by_node_from_u(&mesh, u_p),
                    has_thermal_field,
                    temp_by_node: temp_by_node.clone(),
                    init_temp_by_node: init_temp_map.clone(),
                    elem_props: &elem_props,
                    nodal_initial_stress: &empty_initial_stress,
                };
                step_res_p_owned = eval_snap(&snap_p, "fracture_engine primary evaluation failed")?;
                &step_res_p_owned
            };
            let sr_ref = if split.thermal_as_primary {
                if let Some(ref r) = cached_const_sr {
                    r
                } else {
                    let snap_sr = StaticSnapshot {
                        model,
                        increment: step_num,
                        load_factor: 0.0,
                        disp_by_node: disp_by_node_from_u(&mesh, u_sr),
                        has_thermal_field: false,
                        temp_by_node: BTreeMap::new(),
                        init_temp_by_node: BTreeMap::new(),
                        elem_props: &elem_props,
                        nodal_initial_stress: &nodal_initial_stress,
                    };
                    cached_const_sr.insert(eval_snap(&snap_sr, "fracture_engine secondary evaluation failed")?)
                }
            } else {
                let snap_sr = StaticSnapshot {
                    model,
                    increment: step_num,
                    load_factor: 0.0,
                    disp_by_node: disp_by_node_from_u(&mesh, u_sr),
                    has_thermal_field,
                    temp_by_node: temp_by_node.clone(),
                    init_temp_by_node: init_temp_map.clone(),
                    elem_props: &elem_props,
                    nodal_initial_stress: &nodal_initial_stress,
                };
                step_res_sr_owned = eval_snap(&snap_sr, "fracture_engine secondary evaluation failed")?;
                &step_res_sr_owned
            };
            (p_ref, sr_ref)
        };

        let mut frame_domains = Vec::new();
        map_step_result(
            &step_res_total,
            &prep,
            spec.function_type,
            interaction_stress_state,
            &mut frame_domains,
            &mut warnings,
            &mut warned_inapplicable,
            &mut warned_single_ring,
        );
        let split_rings_by_station = extract_split_rings_for_stations(&step_res_total, step_res_p, step_res_sr);

        let is_new_peak = match frame_max_j(&frame_domains, &step.name) {
            Ok(Some(j_val)) => {
                if peak_k.is_none() || j_val > peak_j {
                    peak_j = j_val;
                    peak_k = Some(k);
                    peak_domains = frame_domains.clone();
                    true
                } else {
                    false
                }
            }
            Ok(None) => false,
            Err(e) => {
                cb_err = Some(e);
                return Err(fieldcraft_solver::Error::Internal("non-finite J".into()));
            }
        };

        let temp_lookup_opt = (!temp_by_node.is_empty()).then_some(&temp_by_node);
        let stations = match build_station_records(&frame_domains, temp_lookup_opt, Some(&split_rings_by_station), &step.name) {
            Ok(s) => s,
            Err(e) => {
                cb_err = Some(e);
                return Err(fieldcraft_solver::Error::Internal("station temperature failed".into()));
            }
        };
        frame_records.push(FrameFractureRecord {
            frame_index: fi,
            time_s,
            load_factor: 1.0,
            stations,
            primary_reaction: if n_plus_one_mode { Some(frame_r_p.to_vec()) } else { None },
        });
        Ok(is_new_peak)
    })
    .map_err(|e| cb_err.unwrap_or(EngineError::Solver(e)))?;

    let chosen_k = peak_k.unwrap_or_else(|| frame_indices.len().saturating_sub(1));
    let step_numbers = if peak_domains.is_empty() { Vec::new() } else { vec![chosen_k + 1] };
    let primary_reaction = if !n_plus_one_mode { out.primary_reactions.into_iter().next() } else { None };
    let history = if frame_records.is_empty() {
        None
    } else {
        Some(StepFractureHistory {
            step: step.name.clone(),
            frames: frame_records,
            split_provenance: Some(SplitProvenance {
                primary_override_bcs: split.primary_override_bcs.clone(),
                thermal_as_primary: split.thermal_as_primary,
                secondary_override_loads: split.secondary_override_loads.clone(),
            }),
            primary_reaction,
            definition: None,
            crack_set: None,
            domains_truncated: Some(false),
            step1_is_elastic: Some(true),
            backend: Some(FractureBackend::Native),
            step0: Some(build_step0_summary(model, &out.static_result, false, None)),
        })
    };

    Ok(NativeFractureSolution {
        static_result: out.static_result,
        ancestor_results: Vec::new(),
        fracture: peak_domains,
        step_numbers,
        domains_truncated: false,
        step1_is_elastic: Some(true),
        step0_max_peeq: None,
        warnings,
        history,
    })
}

pub(crate) fn scan_max_peeq(model: &Model, snap: &dyn GaussPointSnapshot) -> fieldcraft_solver::Result<f64> {
    let mut max_peeq = 0.0_f64;
    for &eid in model.elements().keys() {
        let gps = snap.element_gauss_points(eid).map_err(fieldcraft_solver::Error::Fem)?;
        for gp in gps {
            max_peeq = max_peeq.max(gp.plastic_strain.abs());
        }
    }
    Ok(max_peeq)
}

#[allow(clippy::too_many_arguments)]
fn run_nonlinear_fracture(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    crack: Option<&CrackFrontSpec>,
    predecessor: Option<&StaticResult>,
    heat: Option<(&HeatResult, bool)>,
    thermal_opts: &NativeThermalOptions,
    skip_step0_equilibrium: bool,
    limits: &Limits,
    kinematics: KinematicsMode,
    final_target_lambda: f64,
    is_chained: bool,
) -> Result<NativeFractureSolution> {
    let prepared = if let Some(spec) = crack { Some(prepare_domain(model, resolved, step, spec, kinematics)?) } else { None };

    let interaction_requested = crack.and_then(|c| c.interaction_integral).unwrap_or(false);
    let interaction_stress_state = crack.map(|c| c.interaction_stress_state.unwrap_or_default());
    let every_step = crack.and_then(|c| c.every_step).unwrap_or(false);
    let increment_interval = crack.and_then(|c| c.increment_interval);
    let function_type = crack.map_or(CrackFunctionType::Pointwise, |c| c.function_type);

    let mut step_numbers: Vec<usize> = Vec::new();
    let mut fracture: Vec<DomainIntegralResult> = Vec::new();
    let mut step1_is_elastic: Option<bool> = None;
    let mut step0_max_peeq: Option<f64> = None;
    let mut warnings: Vec<String> = Vec::new();
    let mut warned_inapplicable: BTreeSet<MechanicalOnlyReason> = BTreeSet::new();
    let mut warned_single_ring = false;

    if let (Some(prep), Some((heat_res, hash_current))) = (prepared.as_ref(), heat) {
        if !hash_current {
            return Err(EngineError::Params(format!("cached HeatResult `{}` is stale; re-run `solve.heat`", heat_res.step)));
        }
        check_crack_face_convection_warning(
            model,
            resolved,
            step,
            Some(&heat_res.step),
            &prep.ordered_corners,
            prep.is_closed,
            thermal_opts.crack_face_convection,
            &mut warnings,
        );
    } else if let Some(prep) = prepared.as_ref() {
        check_crack_face_convection_warning(
            model,
            resolved,
            step,
            None,
            &prep.ordered_corners,
            prep.is_closed,
            thermal_opts.crack_face_convection,
            &mut warnings,
        );
    }

    if let Some((heat_res, hash_current)) = heat {
        if !hash_current {
            return Err(EngineError::Params(format!("cached HeatResult `{}` is stale; re-run `solve.heat`", heat_res.step)));
        }
        let frame_indices = select_heat_frames(heat_res, thermal_opts)?;
        let front_nodes = prepared.as_ref().map_or(&[][..], |p| p.front_nodes.as_slice());
        let heat_map = build_heat_node_lookup(model, heat_res, &frame_indices, front_nodes)?;
        let mut mesh_labels: Vec<u32> = model.nodes().keys().copied().collect();
        mesh_labels.sort_unstable();
        let times_s: Vec<f64> = frame_indices.iter().map(|&fi| heat_res.times[fi]).collect();
        let rows: Vec<Vec<f64>> = frame_indices
            .iter()
            .map(|&fi| {
                let hf = &heat_res.frames[fi];
                heat_map.iter().map(|&hi| if hi == usize::MAX { 293.15 } else { hf[hi] }).collect()
            })
            .collect();
        let row_refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        let tf = ThermalFieldFrames { times_s: &times_s, nodal_temps_k: &row_refs };

        let mut frame_records: Vec<FrameFractureRecord> = Vec::with_capacity(frame_indices.len());
        let mut cb_err: Option<EngineError> = None;
        let mut on_target_frame = |k: usize, time_s: f64, snap: &dyn GaussPointSnapshot, temps: &[f64]| -> fieldcraft_solver::Result<()> {
            let fi = frame_indices[k];
            let step_num = k + 1;
            step_numbers.push(step_num);
            let mut temp_by_node = BTreeMap::new();
            for (n_idx, &label) in mesh_labels.iter().enumerate() {
                if let Some(&t) = temps.get(n_idx) {
                    temp_by_node.insert(label, t);
                }
            }
            let mut frame_domains = Vec::new();
            if crack.is_some()
                && let Some(prep) = prepared.as_ref()
            {
                let meta = StepMetadata { step_index: k };
                let step_res = match if interaction_requested { prep.domain.evaluate_all(snap, meta) } else { prep.domain.evaluate_j(snap, meta) } {
                    Ok(r) => r,
                    Err(e) => {
                        cb_err = Some(fracture_to_engine(e));
                        return Err(fieldcraft_solver::Error::Internal("fracture_engine evaluation failed".into()));
                    }
                };
                map_step_result(
                    &step_res,
                    prep,
                    function_type,
                    interaction_stress_state,
                    &mut frame_domains,
                    &mut warnings,
                    &mut warned_inapplicable,
                    &mut warned_single_ring,
                );
                fracture.extend(frame_domains.iter().cloned());
            }
            let stations = match build_station_records(&frame_domains, Some(&temp_by_node), None, &step.name) {
                Ok(s) => s,
                Err(e) => {
                    cb_err = Some(e);
                    return Err(fieldcraft_solver::Error::Internal("station temperature failed".into()));
                }
            };
            frame_records.push(FrameFractureRecord { frame_index: fi, time_s: Some(time_s), load_factor: 1.0, stations, primary_reaction: None });
            Ok(())
        };
        let mut step0_observer = |snap: &dyn GaussPointSnapshot| -> fieldcraft_solver::Result<()> {
            if snap.increment() == 0 {
                step0_max_peeq = Some(scan_max_peeq(model, snap)?);
            }
            Ok(())
        };
        let mut tie_warnings = Vec::new();
        gate_crack_block_ties(model, resolved, step, prepared.as_ref(), limits, &mut tie_warnings)?;
        let mut chain = solve_nonlinear_chain_with(
            model,
            Some(&step.name),
            limits,
            predecessor,
            NonlinearOptions {
                initial: None,
                observer: Some(&mut step0_observer),
                thermal_frames: Some(tf),
                on_target_frame: Some(&mut on_target_frame),
                skip_step0_equilibrium,
            },
        )
        .map_err(|e| cb_err.unwrap_or(EngineError::Solver(e)))?;
        warnings.extend(tie_warnings);
        let static_result =
            chain.pop().ok_or_else(|| EngineError::Internal { command: "native_fracture".into(), message: "empty nonlinear chain".into() })?;
        let step0 = Some(build_step0_summary(model, &static_result, skip_step0_equilibrium, step0_max_peeq));
        let history = frame_records.iter().any(|f| !f.stations.is_empty()).then(|| StepFractureHistory {
            step: step.name.clone(),
            frames: frame_records,
            split_provenance: None,
            primary_reaction: None,
            definition: None,
            crack_set: None,
            domains_truncated: Some(false),
            step1_is_elastic: None,
            backend: Some(FractureBackend::Native),
            step0,
        });
        return Ok(NativeFractureSolution {
            static_result,
            ancestor_results: chain,
            fracture,
            step_numbers,
            domains_truncated: false,
            step1_is_elastic: None,
            step0_max_peeq,
            warnings,
            history,
        });
    }

    let mut observer_err: Option<EngineError> = None;
    let mut frame_records: Vec<FrameFractureRecord> = Vec::new();

    let mut observer = |snap: &dyn GaussPointSnapshot| -> fieldcraft_solver::Result<()> {
        let inc = snap.increment();
        if inc == 0 {
            step0_max_peeq = Some(scan_max_peeq(model, snap)?);
            return Ok(());
        }
        step_numbers.push(inc);

        if inc == 1 && !is_chained {
            step1_is_elastic = Some(scan_max_peeq(model, snap)? <= STEP1_ELASTIC_PEEQ_TOL);
        }

        let Some(prep) = prepared.as_ref() else {
            return Ok(());
        };

        let should_eval = if every_step {
            true
        } else if let Some(k) = increment_interval {
            let k = k.max(1);
            inc == 1 || inc.is_multiple_of(k) || (snap.load_factor() - final_target_lambda).abs() <= 1.0e-9 // unit-factors: dimensionless load factor tolerance
        } else {
            (snap.load_factor() - final_target_lambda).abs() <= 1.0e-9 // unit-factors: dimensionless load factor tolerance
        };

        if !should_eval {
            return Ok(());
        }

        let meta = StepMetadata { step_index: 0 };
        let res = if interaction_requested { prep.domain.evaluate_all(snap, meta) } else { prep.domain.evaluate_j(snap, meta) };

        let step_res = match res {
            Ok(r) => r,
            Err(e) => {
                observer_err = Some(fracture_to_engine(e));
                return Err(fieldcraft_solver::Error::Internal("fracture_engine evaluation failed".into()));
            }
        };

        let mut frame_domains = Vec::new();
        map_step_result(
            &step_res,
            prep,
            function_type,
            interaction_stress_state,
            &mut frame_domains,
            &mut warnings,
            &mut warned_inapplicable,
            &mut warned_single_ring,
        );
        fracture.extend(frame_domains.iter().cloned());
        let stations = match build_station_records(&frame_domains, None, None, &step.name) {
            Ok(s) => s,
            Err(e) => {
                observer_err = Some(e);
                return Err(fieldcraft_solver::Error::Internal("station record failed".into()));
            }
        };
        if !stations.is_empty() {
            frame_records.push(FrameFractureRecord {
                frame_index: inc,
                time_s: None,
                load_factor: snap.load_factor(),
                stations,
                primary_reaction: None,
            });
        }
        Ok(())
    };

    let mut tie_warnings = Vec::new();
    gate_crack_block_ties(model, resolved, step, prepared.as_ref(), limits, &mut tie_warnings)?;
    let solve_res = solve_nonlinear_chain_with(
        model,
        Some(&step.name),
        limits,
        predecessor,
        NonlinearOptions { initial: None, observer: Some(&mut observer), skip_step0_equilibrium, ..Default::default() },
    );
    warnings.extend(tie_warnings);

    if let Some(err) = observer_err {
        return Err(err);
    }

    let mut chain = solve_res?;
    let static_result =
        chain.pop().ok_or_else(|| EngineError::Internal { command: "native_fracture".into(), message: "empty nonlinear chain".into() })?;
    let effective_step1_is_elastic = if is_chained { None } else { step1_is_elastic };
    let step0 = Some(build_step0_summary(model, &static_result, skip_step0_equilibrium, step0_max_peeq));
    let history = frame_records.iter().any(|f| !f.stations.is_empty()).then(|| StepFractureHistory {
        step: step.name.clone(),
        frames: frame_records,
        split_provenance: None,
        primary_reaction: None,
        definition: None,
        crack_set: None,
        domains_truncated: Some(false),
        step1_is_elastic: effective_step1_is_elastic,
        backend: Some(FractureBackend::Native),
        step0,
    });

    Ok(NativeFractureSolution {
        static_result,
        ancestor_results: chain,
        fracture,
        step_numbers,
        domains_truncated: false,
        step1_is_elastic: effective_step1_is_elastic,
        step0_max_peeq,
        warnings,
        history,
    })
}

struct HaloElementProps {
    formulation: Formulation,
    d: Elasticity,
    expansion: Option<([f64; 3], f64)>,
}

struct StaticSnapshot<'a> {
    model: &'a Model,
    increment: usize,
    load_factor: f64,
    disp_by_node: BTreeMap<u32, [f64; 3]>,
    has_thermal_field: bool,
    temp_by_node: BTreeMap<u32, f64>,
    init_temp_by_node: BTreeMap<u32, f64>,
    elem_props: &'a BTreeMap<u32, HaloElementProps>,
    nodal_initial_stress: &'a BTreeMap<u32, [f64; 6]>,
}

impl<'a> StaticSnapshot<'a> {
    fn new(
        model: &'a Model,
        increment: usize,
        load_factor: f64,
        static_result: Option<&StaticResult>,
        elem_props: &'a BTreeMap<u32, HaloElementProps>,
        nodal_initial_stress: &'a BTreeMap<u32, [f64; 6]>,
    ) -> Self {
        let disp_by_node = match static_result {
            Some(sr) => sr.nodes.iter().copied().zip(sr.displacement.iter().copied()).collect(),
            None => BTreeMap::new(),
        };
        let mut has_thermal_field = false;
        let mut temp_by_node = BTreeMap::new();
        let mut init_temp_by_node = BTreeMap::new();
        if let Some(sr) = static_result
            && let Some(ts) = sr.thermal_state.as_ref()
        {
            if let Some(field) = ts.field.as_ref() {
                has_thermal_field = true;
                temp_by_node = sr.nodes.iter().copied().zip(field.iter().copied()).filter_map(|(n, t)| t.map(|v| (n, v))).collect();
            }
            init_temp_by_node = sr.nodes.iter().copied().zip(ts.initial_temperature.iter().copied()).filter_map(|(n, t)| t.map(|v| (n, v))).collect();
        }
        Self { model, increment, load_factor, disp_by_node, has_thermal_field, temp_by_node, init_temp_by_node, elem_props, nodal_initial_stress }
    }
}

impl GaussPointSnapshot for StaticSnapshot<'_> {
    fn load_factor(&self) -> f64 {
        self.load_factor
    }

    fn increment(&self) -> usize {
        self.increment
    }

    fn element_gauss_points(&self, elem_label: u32) -> fieldcraft_fem::Result<Vec<GaussPointData>> {
        let elem = self.model.element(elem_label).ok_or_else(|| fieldcraft_fem::Error::Invalid(format!("element {elem_label} is missing")))?;
        let props = self
            .elem_props
            .get(&elem_label)
            .ok_or_else(|| fieldcraft_fem::Error::Invalid(format!("section/material missing for element {elem_label}")))?;

        let mut xyz = Vec::with_capacity(elem.nodes.len());
        let mut u = Vec::with_capacity(elem.nodes.len());
        for &nid in &elem.nodes {
            let node = self.model.node(nid).ok_or_else(|| fieldcraft_fem::Error::Invalid(format!("node {nid} is missing")))?;
            xyz.push(node.xyz);
            let disp = if self.increment == 0 { [0.0; 3] } else { self.disp_by_node.get(&nid).copied().unwrap_or([0.0; 3]) };
            u.push(disp);
        }

        let thermal = if self.increment == 0 || !self.has_thermal_field {
            None
        } else if let Some((alpha, reference)) = props.expansion {
            let delta: Vec<f64> = elem
                .nodes
                .iter()
                .map(|nid| {
                    let start = self.init_temp_by_node.get(nid).copied().unwrap_or(reference);
                    self.temp_by_node.get(nid).copied().map_or(0.0, |t| t - start)
                })
                .collect();
            delta.iter().any(|&d| d != 0.0).then_some(ThermalStrain { alpha, delta })
        } else {
            None
        };

        let solid = Solid::new(elem.kind, &xyz, props.formulation)?;
        if self.nodal_initial_stress.is_empty() {
            solid.linear_snapshot(&props.d, &u, thermal.as_ref(), None, None)
        } else {
            let nodal_sigma0: Vec<[f64; 6]> = elem.nodes.iter().map(|nid| self.nodal_initial_stress.get(nid).copied().unwrap_or([0.0; 6])).collect();
            let pts_sigma0 = solid.nodal_initial_to_points(&nodal_sigma0)?;
            solid.linear_snapshot(&props.d, &u, thermal.as_ref(), Some(&pts_sigma0), None)
        }
    }

    fn node_displacement(&self, node_label: u32) -> Option<[f64; 3]> {
        if self.increment == 0 { self.model.node(node_label).map(|_| [0.0; 3]) } else { self.disp_by_node.get(&node_label).copied() }
    }
}

fn collect_halo_element_props(model: &Model, resolved: &Resolved, halo: &[u32]) -> Result<BTreeMap<u32, HaloElementProps>> {
    let halo_set: BTreeSet<u32> = halo.iter().copied().collect();
    let mut props = BTreeMap::new();
    for section in model.sections().values() {
        if !matches!(section.kind, SectionKind::Solid {}) {
            continue;
        }
        let Some(rset) = resolved.sets.get(&section.set) else {
            continue;
        };
        let mat = model.material(&section.material).ok_or_else(|| EngineError::Params(format!("material `{}` is missing", section.material)))?;
        let elastic =
            mat.elastic.as_ref().ok_or_else(|| EngineError::Params(format!("material `{}` has no elastic properties", section.material)))?;
        let d = elasticity(elastic).map_err(|e| EngineError::Params(format!("material `{}`: {e}", section.material)))?;
        let expansion = mat.thermal.and_then(|t| t.expansion.map(|a| (a.axes(), t.reference_temperature)));
        for &eid in &rset.elements {
            if !halo_set.contains(&eid) {
                continue;
            }
            let elem = model.element(eid).ok_or_else(|| EngineError::Params(format!("element {eid} is missing")))?;
            let form = Formulation::from_section(elem.kind, &section.formulation).map_err(|e| EngineError::Params(format!("element {eid}: {e}")))?;
            props.insert(eid, HaloElementProps { formulation: form, d, expansion });
        }
    }
    Ok(props)
}

struct PreparedNativeDomain {
    domain: PreparedDomain,
    halo: HexHalo,
    ordered_corners: Vec<u32>,
    front_nodes: Vec<u32>,
    is_closed: bool,
    young: f64,
    poisson: f64,
    has_initial_stress: bool,
}

fn prepare_domain(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    spec: &CrackFrontSpec,
    kinematics: KinematicsMode,
) -> Result<PreparedNativeDomain> {
    if spec.interaction_stress_state.is_some() && spec.interaction_integral != Some(true) {
        return Err(EngineError::Params("crack front `interaction_stress_state` requires `interaction_integral: true`".into()));
    }

    let tip_mode = resolve_tip_mode_for_front(model, &spec.set);
    if let Some(tm) = tip_mode {
        validate_tip_mode_for_step(tm, step).map_err(EngineError::Params)?;
    }

    let rset = resolved.sets.get(&spec.set).ok_or_else(|| EngineError::Params(format!("crack front node set `{}` not found", spec.set)))?;
    let ordered = order_crack_front(model, &spec.set, &rset.nodes, false).map_err(fracture_to_engine)?;
    let (normal, symmetric) = resolve_crack_normal_and_symmetry(model, resolved, step, spec, &ordered.corners).map_err(fracture_to_engine)?;

    let (front_nodes, front_order) = if ordered.is_quadratic {
        let m = if ordered.is_closed { ordered.corners.len() } else { ordered.corners.len().saturating_sub(1) };
        let mut nodes = Vec::with_capacity(ordered.corners.len() + ordered.midsides.len());
        for (i, &c) in ordered.corners.iter().enumerate() {
            nodes.push(c);
            if let Some(&mid) = ordered.midsides.get(i)
                && (ordered.is_closed || i < m)
            {
                nodes.push(mid);
            }
        }
        (nodes, FrontOrder::Quadratic)
    } else {
        (ordered.corners.clone(), FrontOrder::Linear)
    };

    let max_ring = resolve_max_ring(model, step, &ordered.corners, spec.rings, tip_mode);
    if !(2..=MAX_RINGS_PER_DOMAIN).contains(&max_ring) {
        return Err(EngineError::Params(format!("crack front domain `rings` must be in 2..={MAX_RINGS_PER_DOMAIN}, got {max_ring}")));
    }
    let min_ring = spec.ring_start.unwrap_or(1);
    if !(1..=max_ring).contains(&min_ring) {
        return Err(EngineError::Params(format!("crack front domain `ring_start` ({min_ring}) must be in 1..={max_ring}")));
    }
    let summary_ring_range = if min_ring == 1 && max_ring >= 2 { (2, max_ring) } else { (min_ring, max_ring) };

    let q_profile = match spec.function_type {
        CrackFunctionType::FrontAverage => QProfile::UniformFrontAdvance,
        CrackFunctionType::Pointwise => QProfile::PointwiseStation {
            style: PointwiseStyle::Auto,
            order: if ordered.is_quadratic { FrontQOrder::Quadratic } else { FrontQOrder::Linear },
            include_midside_stations: false,
        },
    };

    let plane_constraint = match spec.interaction_stress_state.unwrap_or_default() {
        InteractionStressState::PlaneStrain => PlaneConstraint::PlaneStrain,
        InteractionStressState::PlaneStress => PlaneConstraint::PlaneStress,
    };

    let halo = extract_hex_halo_with_tip_mode(model, &ordered.corners, max_ring, tip_mode).map_err(fracture_to_engine)?;
    let crack_face_loads = detect_crack_face_loads(model, resolved, step, &ordered.corners, normal, Some(&halo.elements));
    let crack_face_refs: Vec<&str> = crack_face_loads.iter().map(String::as_str).collect();
    let hints = infer_advance_hints(model, resolved, step, &ordered.corners, &front_nodes, ordered.is_closed, normal, &spec.set, &crack_face_loads)?;
    let advance_hint = match q_profile {
        QProfile::UniformFrontAdvance => AdvanceHint::Direction(hints.first().copied().unwrap_or([1.0, 0.0, 0.0])),
        QProfile::PointwiseStation { .. } => AdvanceHint::PerStation(hints),
    };

    let has_initial_stress = model.initial_fields().values().any(|f| matches!(f, InitialField::Stress { .. }))
        && fieldcraft_model::initial::left_out(model, step).is_none();

    let front_normal_sym = detect_front_normal_symmetry(model, resolved, step, &ordered.corners, ordered.is_closed, normal);
    let symmetry = resolve_symmetry_plane(symmetric, front_normal_sym);

    let ctx = FieldCraftContext::from_model_halo(model, &step.name, &halo, &crack_face_refs, has_initial_stress).map_err(fracture_to_engine)?;

    let residual = if has_initial_stress {
        ResidualFormulation::InitialStateJ7J8 { baseline: None, omit_j7_j8_front_elems: false }
    } else {
        ResidualFormulation::None
    };

    let config = DomainConfig {
        front_nodes: front_nodes.clone(),
        closed_loop: ordered.is_closed,
        front_order,
        crack_plane_normal: normal,
        advance_hint,
        q_profile,
        min_ring,
        max_ring,
        summary_ring_range,
        symmetry,
        kinematics,
        plane_constraint,
        residual,
        include_j_therm: true,
        ..DomainConfig::default()
    };

    let domain = PreparedDomain::new_with_tip_mode(&ctx, config, tip_mode).map_err(fracture_to_engine)?;
    check_crack_zone_materials(model, resolved, domain.halo_elements())?;
    let young = domain.young();
    let poisson = domain.poisson();
    Ok(PreparedNativeDomain {
        domain,
        halo,
        ordered_corners: ordered.corners,
        front_nodes,
        is_closed: ordered.is_closed,
        young,
        poisson,
        has_initial_stress,
    })
}

fn infer_advance_hints(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    corners: &[u32],
    all_front: &[u32],
    is_closed: bool,
    normal: [f64; 3],
    front_set_name: &str,
    crack_face_loads: &[String],
) -> Result<Vec<[f64; 3]>> {
    let front_set: BTreeSet<u32> = all_front.iter().copied().collect();
    // Collect crack-face nodes (from `<prefix>_crack_face`, `crack_face`, or active crack-face loads)
    // so full-tube open fronts orient `x1` strictly away from the crack face into the ligament.
    let mut crack_face_nodes = BTreeSet::new();
    let add_face_set_nodes = |name: &str, out: &mut BTreeSet<u32>| {
        if let Some(rset) = resolved.sets.get(name) {
            for ef in &rset.faces {
                if let Some(elem) = model.element(ef.element)
                    && let Some(local) = elem.kind.faces().get(usize::from(ef.face.saturating_sub(1)))
                {
                    for &li in *local {
                        if let Some(&nid) = elem.nodes.get(li) {
                            out.insert(nid);
                        }
                    }
                }
            }
        }
    };
    if let Some(prefix) = front_set_name.strip_suffix("_front") {
        add_face_set_nodes(&format!("{prefix}_crack_face"), &mut crack_face_nodes);
    }
    if crack_face_nodes.is_empty() {
        add_face_set_nodes("crack_face", &mut crack_face_nodes);
    }
    if crack_face_nodes.is_empty() {
        for load_name in crack_face_loads {
            if let Some(Load::Pressure { set, .. }) = model.load(load_name) {
                add_face_set_nodes(set, &mut crack_face_nodes);
            }
        }
    }
    let mut sym_nodes = BTreeSet::new();
    for bc_name in &step.boundary_conditions {
        let Some(BoundaryCondition::Symmetry { target: Target::Set(bc_set), plane }) = model.boundary_condition(bc_name) else {
            continue;
        };
        let Some(p_norm) = plane.unit_normal() else { continue };
        let dot_n = (p_norm[0] * normal[0] + p_norm[1] * normal[1] + p_norm[2] * normal[2]).abs();
        if dot_n > 0.99
            && let Some(rset) = resolved.sets.get(bc_set)
            && corners.iter().any(|c| rset.nodes.contains(c))
        {
            sym_nodes.extend(rset.nodes.iter().copied());
        }
    }

    let mut front_centroid = [0.0_f64; 3];
    for &c in corners {
        if let Some(n) = model.node(c) {
            for (c, &x) in front_centroid.iter_mut().zip(&n.xyz) {
                *c += x;
            }
        }
    }
    if !corners.is_empty() {
        let inv = 1.0 / (corners.len() as f64);
        for c in &mut front_centroid {
            *c *= inv;
        }
    }

    let mut hints = Vec::with_capacity(corners.len());
    for &c in corners {
        let p = model.node(c).ok_or_else(|| EngineError::Params(format!("crack front node {c} missing")))?.xyz;

        let mut dir = [0.0_f64; 3];
        if !sym_nodes.is_empty() {
            for elem in model.elements().values() {
                if !elem.nodes.contains(&c) {
                    continue;
                }
                for edge in elem.kind.edges() {
                    let edge_nodes: Vec<u32> = edge.iter().filter_map(|&idx| elem.nodes.get(idx).copied()).collect();
                    if !edge_nodes.contains(&c) {
                        continue;
                    }
                    for nid in edge_nodes {
                        if nid != c
                            && !front_set.contains(&nid)
                            && sym_nodes.contains(&nid)
                            && let Some(q) = model.node(nid)
                        {
                            let v = [q.xyz[0] - p[0], q.xyz[1] - p[1], q.xyz[2] - p[2]];
                            if let Some(u) = normalize_nonzero(project_onto_plane(v, normal)) {
                                for k in 0..3 {
                                    dir[k] += u[k];
                                }
                            }
                        }
                    }
                }
            }
        }

        let proj = project_onto_plane(dir, normal);
        if let Some(u) = normalize_nonzero(proj) {
            hints.push(u);
            continue;
        }

        if is_closed {
            let radial = [p[0] - front_centroid[0], p[1] - front_centroid[1], p[2] - front_centroid[2]];
            if let Some(u) = normalize_nonzero(project_onto_plane(radial, normal)) {
                hints.push(u);
                continue;
            }
        }

        // For full-tube open fronts (no crack-plane Symmetry BC), orient the advance direction
        // strictly away from adjacent crack-face nodes (`p - q`) so `J` and `K_I` stay positive.
        if !crack_face_nodes.is_empty() {
            let mut away = [0.0_f64; 3];
            for elem in model.elements().values() {
                if !elem.nodes.contains(&c) {
                    continue;
                }
                for edge in elem.kind.edges() {
                    let edge_nodes: Vec<u32> = edge.iter().filter_map(|&idx| elem.nodes.get(idx).copied()).collect();
                    if !edge_nodes.contains(&c) {
                        continue;
                    }
                    for nid in edge_nodes {
                        if nid != c
                            && !front_set.contains(&nid)
                            && crack_face_nodes.contains(&nid)
                            && let Some(q) = model.node(nid)
                        {
                            let v = [p[0] - q.xyz[0], p[1] - q.xyz[1], p[2] - q.xyz[2]];
                            if let Some(u) = normalize_nonzero(project_onto_plane(v, normal)) {
                                for k in 0..3 {
                                    away[k] += u[k];
                                }
                            }
                        }
                    }
                }
            }
            if let Some(u) = normalize_nonzero(project_onto_plane(away, normal)) {
                hints.push(u);
                continue;
            }
        }

        let mut elem_dir = [0.0_f64; 3];
        for elem in model.elements().values() {
            if !elem.nodes.contains(&c) || elem.nodes.is_empty() {
                continue;
            }
            let mut ec = [0.0_f64; 3];
            let mut cnt = 0usize;
            for &nid in &elem.nodes {
                if let Some(n) = model.node(nid) {
                    for (c, &x) in ec.iter_mut().zip(&n.xyz) {
                        *c += x;
                    }
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let inv = 1.0 / (cnt as f64);
                for k in 0..3 {
                    elem_dir[k] += ec[k] * inv - p[k];
                }
            }
        }
        let u = normalize_nonzero(project_onto_plane(elem_dir, normal))
            .or_else(|| normalize_nonzero(project_onto_plane([1.0, 0.0, 0.0], normal)))
            .or_else(|| normalize_nonzero(project_onto_plane([0.0, 0.0, 1.0], normal)))
            .unwrap_or([1.0, 0.0, 0.0]);
        hints.push(u);
    }
    Ok(hints)
}

fn project_onto_plane(v: [f64; 3], normal: [f64; 3]) -> [f64; 3] {
    let d = v[0] * normal[0] + v[1] * normal[1] + v[2] * normal[2];
    [v[0] - d * normal[0], v[1] - d * normal[1], v[2] - d * normal[2]]
}

fn normalize_nonzero(v: [f64; 3]) -> Option<[f64; 3]> {
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if norm.is_finite() && norm > 1.0e-12 { Some([v[0] / norm, v[1] / norm, v[2] / norm]) } else { None } // unit-factors: dimensionless unit-vector norm threshold
}

fn detect_crack_face_loads(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    corners: &[u32],
    normal: [f64; 3],
    halo_elements: Option<&BTreeSet<u32>>,
) -> Vec<String> {
    let Some(p0) = corners.first().and_then(|&c| model.node(c)).map(|n| n.xyz) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for load_name in &step.loads {
        let Some(load) = model.load(load_name) else { continue };
        let set_name = match load {
            Load::Pressure { set, .. } | Load::Traction { set, .. } => set,
            _ => continue,
        };
        let Some(rset) = resolved.sets.get(set_name) else { continue };
        let faces: Vec<_> = match halo_elements {
            Some(halo) => rset.faces.iter().copied().filter(|ef| halo.contains(&ef.element)).collect(),
            None => rset.faces.clone(),
        };
        if faces.is_empty() {
            continue;
        }
        let on_plane = faces.iter().all(|ef| {
            let Some(elem) = model.element(ef.element) else { return false };
            let Some(face_idx) = usize::from(ef.face).checked_sub(1) else { return false };
            let Some(local_face) = elem.kind.faces().get(face_idx) else { return false };
            let mut pts = Vec::with_capacity(local_face.len());
            let mut fc = [0.0_f64; 3];
            for &li in *local_face {
                let Some(nid) = elem.nodes.get(li).copied() else { return false };
                let Some(n) = model.node(nid) else { return false };
                for (c, &x) in fc.iter_mut().zip(&n.xyz) {
                    *c += x;
                }
                pts.push(n.xyz);
            }
            if pts.len() < 3 {
                return false;
            }
            let inv = 1.0 / (pts.len() as f64);
            let centroid_off = ((fc[0] * inv - p0[0]) * normal[0] + (fc[1] * inv - p0[1]) * normal[1] + (fc[2] * inv - p0[2]) * normal[2]).abs();
            if centroid_off > 1.0e-5 {
                return false;
            }
            if pts.iter().any(|x| ((x[0] - p0[0]) * normal[0] + (x[1] - p0[1]) * normal[1] + (x[2] - p0[2]) * normal[2]).abs() > 1.0e-4) {
                return false;
            }
            let a = pts[0];
            let mut face_normal = None;
            for i in 1..pts.len() {
                let u = [pts[i][0] - a[0], pts[i][1] - a[1], pts[i][2] - a[2]];
                for p in &pts[(i + 1)..] {
                    let v = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
                    let cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                    if let Some(n) = normalize_nonzero(cross) {
                        face_normal = Some(n);
                        break;
                    }
                }
                if face_normal.is_some() {
                    break;
                }
            }
            let Some(fnorm) = face_normal else { return false };
            let align = (fnorm[0] * normal[0] + fnorm[1] * normal[1] + fnorm[2] * normal[2]).abs();
            align >= 0.999
        });
        if on_plane {
            out.push(load_name.clone());
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn map_step_result(
    step_res: &FractureStepResult,
    prep: &PreparedNativeDomain,
    function_type: CrackFunctionType,
    stress_state: Option<InteractionStressState>,
    out: &mut Vec<DomainIntegralResult>,
    warnings: &mut Vec<String>,
    warned_inapplicable: &mut BTreeSet<MechanicalOnlyReason>,
    warned_single_ring: &mut bool,
) {
    let total_len = prep.domain.front().total_length;
    let e_pstrain = prep.young / (1.0 - prep.poisson * prep.poisson);
    let e_pstress = prep.young;

    for st in &step_res.stations {
        let int_map: BTreeMap<usize, &fracture_engine::InteractionRingTerms> = match &st.interaction {
            InteractionOutcome::Computed(ir) => ir.rings.iter().map(|r| (r.ring, r)).collect(),
            _ => BTreeMap::new(),
        };

        let rings: Vec<RingIntegral> = st
            .rings
            .iter()
            .map(|rj| {
                let ir = int_map.get(&rj.ring).copied();
                RingIntegral {
                    ring: rj.ring,
                    j: rj.j_total,
                    k_i: ir.map(|x| x.k_i),
                    k_ii: ir.map(|x| x.k_ii),
                    k_iii: ir.map(|x| x.k_iii),
                    t_11: ir.map(|x| x.t_11),
                    t_33: ir.map(|x| x.t_33),
                }
            })
            .collect();

        let (r_lo, r_hi) = step_res.summary_ring_range;
        let mut summary_count = 0usize;
        let mut j_min = f64::INFINITY;
        let mut j_max = f64::NEG_INFINITY;
        for r in &st.rings {
            if r.ring >= r_lo && r.ring <= r_hi {
                summary_count += 1;
                j_min = j_min.min(r.j_total);
                j_max = j_max.max(r.j_total);
            }
        }
        if summary_count == 0 {
            for r in &st.rings {
                j_min = j_min.min(r.j_total);
                j_max = j_max.max(r.j_total);
            }
        }
        let (j_min, j_max) = if j_min.is_finite() && j_max.is_finite() { (j_min, j_max) } else { (st.j_mean, st.j_mean) };

        if summary_count < 2 && !*warned_single_ring {
            *warned_single_ring = true;
            warnings.push(format!(
                "fracture summary ring range ({r_lo}..={r_hi}) contains only {summary_count} ring(s); ring_spread is unavailable (pass rings >= 3 with ring_start = 1 for >= 2 summary rings)"
            ));
        }
        let ring_spread = st.ring_spread_pct.map(|pct| pct / 100.0);

        let (k_i_mean, k_ii_mean, k_iii_mean, t_11_mean, t_33_mean, int_state) = match &st.interaction {
            InteractionOutcome::Computed(ir) => {
                if let Some(rel_err) = ir.energy_consistency_rel_err {
                    log::info!(
                        "native_fracture step={} station={} energy_consistency_rel_err={rel_err:.3e}",
                        step_res.increment,
                        st.station_index + 1,
                    );
                }
                for ring in &ir.rings {
                    log::debug!(
                        "native_fracture step={} station={} ring={} i_mech={:?} i_therm={:?} i_init={:?} i_face={:?}",
                        step_res.increment,
                        st.station_index + 1,
                        ring.ring,
                        ring.i_mech,
                        ring.i_therm,
                        ring.i_init,
                        ring.i_face,
                    );
                }
                (Some(ir.k_i), Some(ir.k_ii), Some(ir.k_iii), Some(ir.t_11), Some(ir.t_33), stress_state)
            }
            InteractionOutcome::Inapplicable(diag) => {
                for reason in diag.blocking_reasons() {
                    if warned_inapplicable.insert(reason) {
                        warnings.push(format!(
                            "interaction integral skipped at step {}: {reason} (max_peeq={:.3e})",
                            step_res.increment, diag.max_plastic_strain
                        ));
                    }
                }
                (None, None, None, None, None, None)
            }
            InteractionOutcome::NotRequested => (None, None, None, None, None, None),
        };

        let (front_nodes, s_position) = match function_type {
            CrackFunctionType::FrontAverage => (prep.ordered_corners.clone(), None),
            CrackFunctionType::Pointwise => {
                let s = (total_len > 0.0).then_some((st.arc_length / total_len).clamp(0.0, 1.0));
                (vec![st.front_node], s)
            }
        };

        out.push(DomainIntegralResult {
            domain_id: format!("cf_{:04}", st.station_index + 1),
            step: step_res.increment,
            front_nodes,
            s_position,
            normal: st.triad.axes[1],
            tangent: st.triad.axes[2],
            advance: st.triad.axes[0],
            area_aq: st.rings.first().map_or(0.0, |r| r.a_q),
            rings,
            j_mean: st.j_mean,
            j_min,
            j_max,
            ring_spread,
            j_total: Some(st.j_mean),
            k_j_plane_strain: Some(signed_sqrt_je(st.j_mean, e_pstrain)),
            k_j_plane_stress: Some(signed_sqrt_je(st.j_mean, e_pstress)),
            k_i_mean,
            k_ii_mean,
            k_iii_mean,
            t_11_mean,
            t_33_mean,
            interaction_stress_state: int_state,
        });
    }
}

fn signed_sqrt_je(j: f64, e_eff: f64) -> f64 {
    if j == 0.0 || !j.is_finite() || !e_eff.is_finite() || e_eff <= 0.0 { 0.0 } else { j.signum() * (j.abs() * e_eff).sqrt() }
}

fn step_has_non_structural_thermal(model: &Model, step: &Step) -> bool {
    step.loads.iter().any(|name| model.load(name).is_some_and(Load::is_thermal))
        || step.boundary_conditions.iter().any(|name| model.boundary_condition(name).is_some_and(BoundaryCondition::is_thermal))
}

fn step_has_thermal_load(model: &Model, step: &Step) -> bool {
    step.loads.iter().any(|name| model.load(name).is_some_and(|l| matches!(l, Load::Temperature { .. })))
}

fn any_in_chain(model: &Model, start_step: &str, mut pred: impl FnMut(&Step) -> bool) -> bool {
    let mut cursor = Some(start_step);
    let max_hops = model.steps().len();
    for _ in 0..=max_hops {
        let Some(name) = cursor else {
            return false;
        };
        let Some(step) = model.step(name) else {
            return false;
        };
        if pred(step) {
            return true;
        }
        let Procedure::NonlinearStatic(nl) = &step.procedure else {
            return false;
        };
        cursor = nl.continues_from.as_deref();
    }
    false
}

fn chain_has_thermal(model: &Model, start_step: &str) -> bool {
    any_in_chain(model, start_step, |s| step_has_thermal_load(model, s) || step_has_non_structural_thermal(model, s))
}

fn chain_has_imperfection(model: &Model, start_step: &str) -> bool {
    any_in_chain(model, start_step, |s| matches!(&s.procedure, Procedure::NonlinearStatic(nl) if nl.imperfection.is_some()))
}

fn detect_front_normal_symmetry(model: &Model, resolved: &Resolved, step: &Step, corners: &[u32], is_closed: bool, normal: [f64; 3]) -> bool {
    if is_closed || corners.len() < 2 {
        return false;
    }
    let Some(&first) = corners.first() else {
        return false;
    };
    let Some(&last) = corners.last() else {
        return false;
    };
    for bc_name in &step.boundary_conditions {
        let Some(BoundaryCondition::Symmetry { target, plane }) = model.boundary_condition(bc_name) else {
            continue;
        };
        let Some(p_norm) = plane.unit_normal() else {
            continue;
        };
        let dot_n = (p_norm[0] * normal[0] + p_norm[1] * normal[1] + p_norm[2] * normal[2]).abs();
        if dot_n >= 0.01 {
            continue;
        }
        let target_set: BTreeSet<u32> = resolved.target_nodes(target).iter().copied().collect();
        if (target_set.contains(&first) || target_set.contains(&last)) && !corners.iter().all(|c| target_set.contains(c)) {
            return true;
        }
    }
    false
}

fn resolve_symmetry_plane(crack_plane_sym: bool, front_normal_sym: bool) -> SymmetryPlane {
    match (crack_plane_sym, front_normal_sym) {
        (true, true) => SymmetryPlane::QuarterX2X3,
        (true, false) => SymmetryPlane::CrackPlaneX2,
        (false, true) => SymmetryPlane::FrontNormalX3,
        (false, false) => SymmetryPlane::None,
    }
}

fn fracture_to_engine(err: FractureError) -> EngineError {
    match err {
        FractureError::ModelError(err) => EngineError::Model(err),
        FractureError::SnapshotError(err) => EngineError::Internal { command: "native_fracture".into(), message: format!("snapshot error: {err}") },
        FractureError::RulePointCountMismatch { elem_label, expected, actual } => EngineError::Internal {
            command: "native_fracture".into(),
            message: format!("Gauss-point count mismatch on element {elem_label}: expected {expected}, got {actual}"),
        },
        other => EngineError::Params(format!("native fracture: {other}")),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use fieldcraft_model::{NonlinearStatic, Set, Symmetry};

    #[test]
    fn symmetry_plane_variants_and_front_normal_detection() {
        assert_eq!(resolve_symmetry_plane(false, false), SymmetryPlane::None);
        assert_eq!(resolve_symmetry_plane(true, false), SymmetryPlane::CrackPlaneX2);
        assert_eq!(resolve_symmetry_plane(false, true), SymmetryPlane::FrontNormalX3);
        assert_eq!(resolve_symmetry_plane(true, true), SymmetryPlane::QuarterX2X3);

        let mut model = Model::default();
        model.set_node(1, [0.0, 0.0, 1.0]).unwrap();
        model.set_node(2, [1.0, 0.0, 0.0]).unwrap();
        model.set_node(3, [1.0, 1.0, 0.0]).unwrap();
        model.set_node(4, [0.0, 1.0, 0.0]).unwrap();
        model.set_node(5, [0.0, 0.0, 2.0]).unwrap();
        model.set_node(6, [1.0, 0.0, 2.0]).unwrap();
        model.set_node(7, [1.0, 1.0, 2.0]).unwrap();
        model.set_node(8, [0.0, 1.0, 2.0]).unwrap();
        model.set_element(1, fieldcraft_model::ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        model.add_set("all", Set { elements: vec![1], ..Set::default() }).unwrap();
        model
            .add_material(
                "Steel",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 2.0e11, poisson: 0.3 }),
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
        model.add_set("mid", Set { nodes: vec![1], ..Set::default() }).unwrap();
        model.add_boundary_condition("sym_x", BoundaryCondition::Symmetry { target: Target::Set("mid".into()), plane: Symmetry::X }).unwrap();
        let mut step = Step::new("Load", Procedure::Static {});
        step.boundary_conditions.insert("sym_x".into());
        model.add_step(step, None).unwrap();

        let resolved = model.resolve().unwrap();
        let step_ref = model.step("Load").unwrap();
        assert!(detect_front_normal_symmetry(&model, &resolved, step_ref, &[1, 2], false, [0.0, 1.0, 0.0]));
        assert!(!detect_front_normal_symmetry(&model, &resolved, step_ref, &[1, 2], true, [0.0, 1.0, 0.0]));
    }

    #[test]
    fn step_has_thermal_detects_loads_and_bcs() {
        let mut model = Model::default();
        model.set_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_set("all", Set { nodes: vec![1], ..Set::default() }).unwrap();
        model.add_load("t_load", Load::Temperature { target: Target::Set("all".into()), value: 100.0 }).unwrap();
        model.add_load("flux", Load::SurfaceFlux { set: "all".into(), flux: 10.0 }).unwrap();
        model.add_boundary_condition("t_bc", BoundaryCondition::Temperature { target: Target::Set("all".into()), value: 50.0 }).unwrap();

        let mut s_mech = Step::new("Mech", Procedure::Static {});
        let s_mech_ref = {
            model.add_step(s_mech.clone(), None).unwrap();
            model.step("Mech").unwrap()
        };
        assert!(!step_has_thermal_load(&model, s_mech_ref));
        assert!(!step_has_non_structural_thermal(&model, s_mech_ref));

        s_mech.loads.insert("t_load".into());
        assert!(step_has_thermal_load(&model, &s_mech));
        assert!(!step_has_non_structural_thermal(&model, &s_mech));

        let mut s_flux = Step::new("Flux", Procedure::Static {});
        s_flux.loads.insert("flux".into());
        assert!(step_has_non_structural_thermal(&model, &s_flux));

        let mut s_bc = Step::new("Tbc", Procedure::Static {});
        s_bc.boundary_conditions.insert("t_bc".into());
        assert!(step_has_non_structural_thermal(&model, &s_bc));
    }

    #[test]
    fn rejects_initial_temperature_and_thermal_step_and_imperfection_chain() {
        // Gate 2: NonlinearStatic + InitialField::Temperature is unblocked for small strain; Static + InitialField::Temperature is allowed.
        let mut model = Model::default();
        model.set_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.set_initial_field("t0", InitialField::Temperature { values: BTreeMap::from([(1, 20.0)]), source: String::new() }).unwrap();
        model
            .add_step(Step::new("NL", Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: false, ..NonlinearStatic::default() })), None)
            .unwrap();
        model.add_step(Step::new("NLFinite", Procedure::NonlinearStatic(NonlinearStatic::default())), None).unwrap();
        model.add_step(Step::new("Static", Procedure::Static {}), None).unwrap();
        assert!(classify_native_fracture_step(&model, model.step("Static").unwrap()).is_ok());
        assert!(classify_native_fracture_step(&model, model.step("NL").unwrap()).is_ok());
        assert!(classify_native_fracture_step(&model, model.step("NLFinite").unwrap()).is_err());

        // Gate 1: FiniteStrain + thermal in continues_from chain is rejected.
        let mut model2 = Model::default();
        model2.set_node(1, [0.0, 0.0, 0.0]).unwrap();
        model2.add_set("all", Set { nodes: vec![1], ..Set::default() }).unwrap();
        model2.add_load("t_load", Load::Temperature { target: Target::Set("all".into()), value: 100.0 }).unwrap();
        let mut pre = Step::new("Preheat", Procedure::NonlinearStatic(NonlinearStatic::default()));
        pre.loads.insert("t_load".into());
        model2.add_step(pre, None).unwrap();
        model2
            .add_step(
                Step::new(
                    "FiniteStep",
                    Procedure::NonlinearStatic(NonlinearStatic {
                        nonlinear_geometry: true,
                        continues_from: Some("Preheat".into()),
                        ..NonlinearStatic::default()
                    }),
                ),
                None,
            )
            .unwrap();
        assert!(matches!(run_native_fracture(&model2, "FiniteStep", None, None, &Limits::default()), Err(EngineError::Params(_))));

        // Imperfection in continues_from chain is rejected.
        model2.add_step(Step::new("Buckle", Procedure::Buckle { modes: 1, shift: None }), None).unwrap();
        model2
            .add_step(
                Step::new(
                    "Step1",
                    Procedure::NonlinearStatic(NonlinearStatic {
                        imperfection: Some(fieldcraft_model::Imperfection { step: "Buckle".into(), mode: 1, scale: 1e-4 }),
                        ..NonlinearStatic::default()
                    }),
                ),
                None,
            )
            .unwrap();
        model2
            .add_step(
                Step::new(
                    "Step2",
                    Procedure::NonlinearStatic(NonlinearStatic { continues_from: Some("Step1".into()), ..NonlinearStatic::default() }),
                ),
                None,
            )
            .unwrap();
        assert!(chain_has_imperfection(&model2, "Step2"));
        let err2 = run_native_fracture(&model2, "Step2", None, None, &Limits::default()).unwrap_err();
        assert!(matches!(err2, EngineError::Params(_)));
    }

    #[test]
    fn detect_crack_face_loads_ignores_refined_bore_wall_near_crack_plane() {
        use fieldcraft_model::{ElementFace, ElementKind};

        let mut model = Model::default();
        model.set_node(1, [100.0, 0.0, 0.0]).unwrap();
        model.set_node(2, [105.0, 0.0, 0.0]).unwrap();
        model.set_node(3, [105.0, 0.0, 1.0]).unwrap();
        model.set_node(4, [100.0, 0.0, 1.0]).unwrap();
        model.set_node(5, [100.0, 1.0, 0.0]).unwrap();
        model.set_node(6, [105.0, 1.0, 0.0]).unwrap();
        model.set_node(7, [105.0, 1.0, 1.0]).unwrap();
        model.set_node(8, [100.0, 1.0, 1.0]).unwrap();
        model.set_element(1, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();

        model.set_node(9, [100.0, 0.0, 0.0]).unwrap();
        model.set_node(10, [100.0, 2.0e-7, 0.0]).unwrap();
        model.set_node(11, [100.0, 2.0e-7, 1.0]).unwrap();
        model.set_node(12, [100.0, 0.0, 1.0]).unwrap();
        model.set_node(13, [101.0, 0.0, 0.0]).unwrap();
        model.set_node(14, [101.0, 2.0e-7, 0.0]).unwrap();
        model.set_node(15, [101.0, 2.0e-7, 1.0]).unwrap();
        model.set_node(16, [101.0, 0.0, 1.0]).unwrap();
        model.set_element(2, ElementKind::Hex8, vec![9, 10, 11, 12, 13, 14, 15, 16]).unwrap();

        model.add_set("all", Set { elements: vec![1, 2], ..Set::default() }).unwrap();
        model
            .add_material(
                "Steel",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 2.0e11, poisson: 0.3 }),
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
        model.add_set("crack_face", Set { faces: vec![ElementFace { element: 1, face: 1 }], ..Set::default() }).unwrap();
        model.add_set("bore_wall", Set { faces: vec![ElementFace { element: 2, face: 5 }], ..Set::default() }).unwrap();
        model.add_load("crack_p", Load::Pressure { set: "crack_face".into(), magnitude: 10.0 }).unwrap();
        model.add_load("bore_p", Load::Pressure { set: "bore_wall".into(), magnitude: 10.0 }).unwrap();

        let mut step = Step::new("Load", Procedure::Static {});
        step.loads.insert("crack_p".into());
        step.loads.insert("bore_p".into());
        model.add_step(step, None).unwrap();

        let resolved = model.resolve().unwrap();
        let step_ref = model.step("Load").unwrap();
        let detected = detect_crack_face_loads(&model, &resolved, step_ref, &[2, 3], [0.0, 1.0, 0.0], None);
        assert_eq!(detected, vec!["crack_p".to_string()]);
    }

    #[test]
    fn detect_crack_face_loads_accepts_union_with_offset_wake_face_outside_halo() {
        use fieldcraft_model::{ElementFace, ElementKind};

        let mut model = Model::default();
        // Hex8 element 1 (in halo) with face 1 (nodes 1-2-3-4) exactly on crack plane y = 0.
        model.set_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.set_node(2, [1.0, 0.0, 0.0]).unwrap();
        model.set_node(3, [1.0, 0.0, 1.0]).unwrap();
        model.set_node(4, [0.0, 0.0, 1.0]).unwrap();
        model.set_node(5, [0.0, 1.0, 0.0]).unwrap();
        model.set_node(6, [1.0, 1.0, 0.0]).unwrap();
        model.set_node(7, [1.0, 1.0, 1.0]).unwrap();
        model.set_node(8, [0.0, 1.0, 1.0]).unwrap();
        model.set_element(1, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();

        // Tet4 element 100 (outside halo) representing a host wake face offset by 50 um in y.
        model.set_node(101, [2.0, 50.0e-6, 0.0]).unwrap();
        model.set_node(102, [3.0, 50.0e-6, 0.0]).unwrap();
        model.set_node(103, [2.0, 50.0e-6, 1.0]).unwrap();
        model.set_node(104, [2.0, 1.0, 0.0]).unwrap();
        model.set_element(100, ElementKind::Tet4, vec![101, 102, 103, 104]).unwrap();

        model
            .add_material(
                "Steel",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 200e9, poisson: 0.3 }),
                    ..fieldcraft_model::Material::default()
                },
            )
            .unwrap();
        model.add_set("all", Set { elements: vec![1, 100], ..Set::default() }).unwrap();
        model
            .add_section(
                "Solid",
                fieldcraft_model::Section {
                    set: "all".into(),
                    material: "Steel".into(),
                    kind: fieldcraft_model::SectionKind::Solid {},
                    formulation: fieldcraft_model::Formulation::default(),
                    reference_point: None,
                },
            )
            .unwrap();

        // Union load set: Hex8 crack face (elem 1) + offset host wake face (elem 100).
        model
            .add_set(
                "cf_loaded",
                Set { faces: vec![ElementFace { element: 1, face: 1 }, ElementFace { element: 100, face: 1 }], ..Set::default() },
            )
            .unwrap();
        // Wake-only load outside the halo must be rejected.
        model.add_set("wake_only", Set { faces: vec![ElementFace { element: 100, face: 1 }], ..Set::default() }).unwrap();
        // Bore-wall face touching the halo (perpendicular to y = 0) must still be rejected.
        model.add_set("bore_touch", Set { faces: vec![ElementFace { element: 1, face: 3 }], ..Set::default() }).unwrap();

        model.add_load("p_cf_loaded", Load::Pressure { set: "cf_loaded".into(), magnitude: 1.0e6 }).unwrap();
        model.add_load("p_wake_only", Load::Pressure { set: "wake_only".into(), magnitude: 1.0e6 }).unwrap();
        model.add_load("p_bore", Load::Pressure { set: "bore_touch".into(), magnitude: 1.0e6 }).unwrap();

        let mut step = Step::new("Load", Procedure::Static {});
        for l in ["p_cf_loaded", "p_wake_only", "p_bore"] {
            step.loads.insert(l.into());
        }
        model.add_step(step, None).unwrap();

        let resolved = model.resolve().unwrap();
        let step_ref = model.step("Load").unwrap();
        let halo_elems: BTreeSet<u32> = [1].into_iter().collect();

        // Without halo filter, the 50 um offset rejects the union set.
        let without_halo = detect_crack_face_loads(&model, &resolved, step_ref, &[2, 3], [0.0, 1.0, 0.0], None);
        assert!(without_halo.is_empty(), "without halo filter, 50 um wake offset rejects union: {without_halo:?}");

        // With halo filter, only the union load is detected (wake_only and bore_touch rejected).
        let with_halo = detect_crack_face_loads(&model, &resolved, step_ref, &[2, 3], [0.0, 1.0, 0.0], Some(&halo_elems));
        assert_eq!(with_halo, vec!["p_cf_loaded".to_string()]);
    }

    #[test]
    fn native_fracture_eligible_rejects_non_hex_and_ineligible_multistep_none() {
        let mut session = Session::default();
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
            session.model.set_node(id, xyz).unwrap();
        }
        session.model.set_element(1, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        session.model.add_set("all", Set { nodes: vec![1], ..Set::default() }).unwrap();
        session.model.add_load("t_load", Load::Temperature { target: Target::Set("all".into()), value: 50.0 }).unwrap();
        session.model.add_load("flux", Load::SurfaceFlux { set: "all".into(), flux: 10.0 }).unwrap();

        session.model.add_step(Step::new("Mech", Procedure::Static {}), None).unwrap();
        assert!(native_fracture_eligible(&session, None));

        // Static + Load::Temperature is now eligible for small-strain thermal fracture.
        let mut therm_step = Step::new("Therm", Procedure::Static {});
        therm_step.loads.insert("t_load".into());
        session.model.add_step(therm_step, None).unwrap();
        assert!(native_fracture_eligible(&session, None));
        assert!(native_fracture_eligible(&session, Some("Therm")));

        // Multi-step model with `step: None`: a non-structural heat-transfer step makes `None` ineligible, while naming `"Mech"` stays eligible.
        let mut flux_step = Step::new("Flux", Procedure::Static {});
        flux_step.loads.insert("flux".into());
        session.model.add_step(flux_step, None).unwrap();
        assert!(!native_fracture_eligible(&session, None));
        assert!(native_fracture_eligible(&session, Some("Mech")));
        assert!(!native_fracture_eligible(&session, Some("Flux")));

        // Replace Hex8 with Wedge6 -> ineligible regardless of step.
        session.model.remove_element(1).unwrap();
        session.model.set_element(1, ElementKind::Wedge6, vec![1, 2, 3, 5, 6, 7]).unwrap();
        assert!(!native_fracture_eligible(&session, Some("Mech")));
        assert!(!native_fracture_eligible(&session, None));
    }

    #[test]
    fn fracture_to_engine_partitions_model_internal_and_params_errors() {
        let cancelled = fracture_to_engine(FractureError::ModelError(fieldcraft_model::Error::Cancelled));
        assert!(matches!(cancelled, EngineError::Model(fieldcraft_model::Error::Cancelled)));
        assert!(cancelled.is_cancelled());

        let snap_err = fracture_to_engine(FractureError::SnapshotError(fieldcraft_fem::Error::Singular("singular".into())));
        assert!(matches!(snap_err, EngineError::Internal { ref command, .. } if command == "native_fracture"));

        let rule_err = fracture_to_engine(FractureError::RulePointCountMismatch { elem_label: 7, expected: 8, actual: 27 });
        assert!(matches!(rule_err, EngineError::Internal { ref command, .. } if command == "native_fracture"));

        let param_err = fracture_to_engine(FractureError::InvalidInput("bad front".into()));
        assert!(matches!(param_err, EngineError::Params(_)));
    }

    #[test]
    fn finite_strain_follower_pressure_marks_interaction_inapplicable() {
        use fieldcraft_model::ElementFace;

        // Six-Hex8 block split along y = 0 for x < 0.5 (crack front along x = 0.5, 3 rings in x).
        let mut session = Session::default();
        let coords = [
            (1, [0.5, -0.5, 0.0]),
            (2, [1.0, -0.5, 0.0]),
            (3, [1.0, 0.0, 0.0]),
            (4, [0.5, 0.0, 0.0]),
            (5, [0.5, -0.5, 1.0]),
            (6, [1.0, -0.5, 1.0]),
            (7, [1.0, 0.0, 1.0]),
            (8, [0.5, 0.0, 1.0]),
            (9, [1.0, 0.5, 0.0]),
            (10, [0.5, 0.5, 0.0]),
            (11, [1.0, 0.5, 1.0]),
            (12, [0.5, 0.5, 1.0]),
            (13, [0.0, -0.5, 0.0]),
            (14, [0.0, 0.0, 0.0]),
            (15, [0.0, -0.5, 1.0]),
            (16, [0.0, 0.0, 1.0]),
            (17, [0.0, 0.0, 0.0]),
            (18, [0.0, 0.5, 0.0]),
            (19, [0.0, 0.0, 1.0]),
            (20, [0.0, 0.5, 1.0]),
            // Far-right layer (x = 1.5) for Ring 3 halo
            (21, [1.5, -0.5, 0.0]),
            (22, [1.5, 0.0, 0.0]),
            (23, [1.5, 0.5, 0.0]),
            (24, [1.5, -0.5, 1.0]),
            (25, [1.5, 0.0, 1.0]),
            (26, [1.5, 0.5, 1.0]),
        ];
        for (id, xyz) in coords {
            session.model.set_node(id, xyz).unwrap();
        }
        session.model.set_element(1, ElementKind::Hex8, vec![13, 1, 4, 14, 15, 5, 8, 16]).unwrap();
        session.model.set_element(2, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        session.model.set_element(3, ElementKind::Hex8, vec![17, 4, 10, 18, 19, 8, 12, 20]).unwrap();
        session.model.set_element(4, ElementKind::Hex8, vec![4, 3, 9, 10, 8, 7, 11, 12]).unwrap();
        session.model.set_element(5, ElementKind::Hex8, vec![2, 21, 22, 3, 6, 24, 25, 7]).unwrap();
        session.model.set_element(6, ElementKind::Hex8, vec![3, 22, 23, 9, 7, 25, 26, 11]).unwrap();

        let mut crack_faces = Vec::new();
        for eid in [1_u32, 3_u32] {
            let elem = session.model.element(eid).unwrap();
            for (fi, f) in ElementKind::Hex8.faces().iter().enumerate() {
                let on_crack_plane = f.iter().all(|&li| session.model.node(elem.nodes[li]).unwrap().xyz[1].abs() < 1e-12);
                if on_crack_plane {
                    crack_faces.push(ElementFace { element: eid, face: (fi + 1) as u8 });
                }
            }
        }
        assert_eq!(crack_faces.len(), 2);

        session.model.add_set("all", Set { elements: vec![1, 2, 3, 4, 5, 6], ..Set::default() }).unwrap();
        session.model.add_set("front", Set { nodes: vec![4, 8], ..Set::default() }).unwrap();
        session.model.add_set("fix_right", Set { nodes: vec![21, 22, 23, 24, 25, 26], ..Set::default() }).unwrap();
        session.model.add_set("crack_faces", Set { faces: crack_faces, ..Set::default() }).unwrap();

        session
            .model
            .add_material(
                "Steel",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 2.0e11, poisson: 0.3 }),
                    ..Default::default()
                },
            )
            .unwrap();
        session
            .model
            .add_section(
                "solid",
                fieldcraft_model::Section {
                    set: "all".into(),
                    material: "Steel".into(),
                    kind: SectionKind::Solid {},
                    formulation: Default::default(),
                    reference_point: None,
                },
            )
            .unwrap();

        session.model.add_boundary_condition("fix_r", BoundaryCondition::Fixed { target: Target::Set("fix_right".into()) }).unwrap();
        session.model.add_load("cf_p", Load::Pressure { set: "crack_faces".into(), magnitude: 1.0e7 }).unwrap();

        let mut step = Step::new(
            "NL",
            Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: true, initial_increment: 1.0, max_increments: 1, ..Default::default() }),
        );
        step.boundary_conditions.insert("fix_r".into());
        step.loads.insert("cf_p".into());
        session.model.add_step(step, None).unwrap();

        let crack = CrackFrontSpec {
            set: "front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: None,
            rings: Some(2),
            ring_start: None,
            interaction_integral: Some(true),
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };
        let sol = run_native_fracture(&session.model, "NL", Some(&crack), None, &Limits::default()).unwrap();
        assert!(!sol.fracture.is_empty());
        for d in &sol.fracture {
            assert!(d.j_mean.is_finite() && d.j_mean > 0.0, "expected positive J under follower pressure, got {}", d.j_mean);
            assert_eq!(d.k_i_mean, None, "FiniteStrain interaction integral must be Inapplicable");
        }
        assert!(
            sol.warnings.iter().any(|w| w.contains("interaction integral skipped") && w.contains("finite_strain")),
            "expected finite_strain inapplicable warning, got {:?}",
            sol.warnings
        );
    }

    fn build_six_hex20_cracked_block(young: f64) -> Session {
        use fieldcraft_model::{Elastic, Material, Section, Thermal};

        let mut session = Session::default();
        let coords = [
            (1, [0.5, -0.5, 0.0]),
            (2, [1.0, -0.5, 0.0]),
            (3, [1.0, 0.0, 0.0]),
            (4, [0.5, 0.0, 0.0]),
            (5, [0.5, -0.5, 1.0]),
            (6, [1.0, -0.5, 1.0]),
            (7, [1.0, 0.0, 1.0]),
            (8, [0.5, 0.0, 1.0]),
            (9, [1.0, 0.5, 0.0]),
            (10, [0.5, 0.5, 0.0]),
            (11, [1.0, 0.5, 1.0]),
            (12, [0.5, 0.5, 1.0]),
            (13, [0.0, -0.5, 0.0]),
            (14, [0.0, 0.0, 0.0]),
            (15, [0.0, -0.5, 1.0]),
            (16, [0.0, 0.0, 1.0]),
            (17, [0.0, 0.0, 0.0]),
            (18, [0.0, 0.5, 0.0]),
            (19, [0.0, 0.0, 1.0]),
            (20, [0.0, 0.5, 1.0]),
            (21, [1.5, -0.5, 0.0]),
            (22, [1.5, 0.0, 0.0]),
            (23, [1.5, 0.5, 0.0]),
            (24, [1.5, -0.5, 1.0]),
            (25, [1.5, 0.0, 1.0]),
            (26, [1.5, 0.5, 1.0]),
        ];
        for (id, xyz) in coords {
            session.model.set_node(id, xyz).unwrap();
        }
        let hex8_conn = [
            vec![13, 1, 4, 14, 15, 5, 8, 16],
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            vec![17, 4, 10, 18, 19, 8, 12, 20],
            vec![4, 3, 9, 10, 8, 7, 11, 12],
            vec![2, 21, 22, 3, 6, 24, 25, 7],
            vec![3, 22, 23, 9, 7, 25, 26, 11],
        ];
        // Promote Hex8 connectivity to Hex20 (12 edge midnodes per element, shared by corner pair).
        const EDGES: [(usize, usize); 12] = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)];
        let mut next_id = 27_u32;
        let mut edge_mid: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut mid_of_front = None;
        for (idx, c8) in hex8_conn.iter().enumerate() {
            let mut c20 = c8.clone();
            for (ea, eb) in EDGES {
                let (a, b) = (c8[ea], c8[eb]);
                let key = (a.min(b), a.max(b));
                let mid = *edge_mid.entry(key).or_insert_with(|| {
                    let pa = session.model.node(a).unwrap().xyz;
                    let pb = session.model.node(b).unwrap().xyz;
                    let id = next_id;
                    next_id += 1;
                    session.model.set_node(id, [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])]).unwrap();
                    id
                });
                if key == (4, 8) {
                    mid_of_front = Some(mid);
                }
                c20.push(mid);
            }
            session.model.set_element((idx + 1) as u32, ElementKind::Hex20, c20).unwrap();
        }
        let all_nodes: Vec<u32> = (1..next_id).collect();
        session.model.add_set("all", Set { elements: vec![1, 2, 3, 4, 5, 6], ..Set::default() }).unwrap();
        session.model.add_set("all_nodes", Set { nodes: all_nodes, ..Set::default() }).unwrap();
        session.model.add_set("front", Set { nodes: vec![4, mid_of_front.unwrap(), 8], ..Set::default() }).unwrap();
        session.model.add_set("n1", Set { nodes: vec![1], ..Set::default() }).unwrap();
        session.model.add_set("n2", Set { nodes: vec![2], ..Set::default() }).unwrap();
        session.model.add_set("n10", Set { nodes: vec![10], ..Set::default() }).unwrap();

        session
            .model
            .add_material(
                "Steel",
                Material {
                    elastic: Some(Elastic::Isotropic { young, poisson: 0.3 }),
                    thermal: Some(Thermal { expansion: Some(Directional::Isotropic(1.2e-5)), reference_temperature: 293.15, ..Thermal::default() }),
                    ..Default::default()
                },
            )
            .unwrap();
        session
            .model
            .add_section(
                "solid",
                Section {
                    set: "all".into(),
                    material: "Steel".into(),
                    kind: SectionKind::Solid {},
                    formulation: Default::default(),
                    reference_point: None,
                },
            )
            .unwrap();
        session
    }

    #[test]
    fn nakamura_parks_uniform_thermal_expansion_zero_identity() {
        // Six-Hex20 cracked block with stress-free 3-2-1 rigid-body BCs and uniform delta_T = 100 K.
        // Nakamura & Parks (1992): unrestrained uniform thermal expansion produces zero stress,
        // so both J and I_therm must vanish to machine precision.
        let mut session = build_six_hex20_cracked_block(1000.0);

        // 3-2-1 rigid-body constraints (stress-free thermal expansion).
        session
            .model
            .add_boundary_condition(
                "bc1",
                BoundaryCondition::Displacement { target: Target::Set("n1".into()), values: [Some(0.0), Some(0.0), Some(0.0), None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc2",
                BoundaryCondition::Displacement { target: Target::Set("n2".into()), values: [None, Some(0.0), Some(0.0), None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc10",
                BoundaryCondition::Displacement { target: Target::Set("n10".into()), values: [None, None, Some(0.0), None, None, None] },
            )
            .unwrap();
        session.model.add_load("heat", Load::Temperature { target: Target::Set("all_nodes".into()), value: 393.15 }).unwrap();

        let mut s_static = Step::new("StaticTherm", Procedure::Static {});
        for bc in ["bc1", "bc2", "bc10"] {
            s_static.boundary_conditions.insert(bc.into());
        }
        s_static.loads.insert("heat".into());
        session.model.add_step(s_static, None).unwrap();

        let mut s_nl = Step::new(
            "NLTherm",
            Procedure::NonlinearStatic(NonlinearStatic {
                nonlinear_geometry: false,
                initial_increment: 1.0,
                max_increments: 1,
                ..Default::default()
            }),
        );
        for bc in ["bc1", "bc2", "bc10"] {
            s_nl.boundary_conditions.insert(bc.into());
        }
        s_nl.loads.insert("heat".into());
        session.model.add_step(s_nl, None).unwrap();

        let crack = CrackFrontSpec {
            set: "front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: None,
            rings: Some(2),
            ring_start: None,
            interaction_integral: Some(true),
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };

        let sol_static = run_native_fracture(&session.model, "StaticTherm", Some(&crack), None, &Limits::default()).unwrap();
        let sol_nl = run_native_fracture(&session.model, "NLTherm", Some(&crack), None, &Limits::default()).unwrap();
        assert!(!sol_static.fracture.is_empty(), "StaticTherm: expected fracture results");
        assert_eq!(sol_static.fracture.len(), sol_nl.fracture.len(), "StaticTherm and NLTherm domain count mismatch");
        for (ds, dn) in sol_static.fracture.iter().zip(&sol_nl.fracture) {
            assert!(ds.j_mean.abs() < 1.0e-12, "StaticTherm: expected |J| < 1e-12 J/m^2, got {}", ds.j_mean);
            assert!(dn.j_mean.abs() < 1.0e-12, "NLTherm: expected |J| < 1e-12 J/m^2, got {}", dn.j_mean);
            let ki_s = ds.k_i_mean.expect("StaticTherm: expected interaction integral K_I");
            let ki_n = dn.k_i_mean.expect("NLTherm: expected interaction integral K_I");
            assert!((ki_s - ki_n).abs() < 1.0e-12, "StaticTherm vs NLTherm K_I mismatch: {ki_s} vs {ki_n}");
        }
    }

    #[test]
    fn evaluate_all_combined_thermal_and_face_pressure_reports_nonzero_components() {
        let mut session = build_six_hex20_cracked_block(200.0e9);

        // Collect clamped boundary sets: u_y = 0 on y = +-0.5, u_z = 0 on all nodes, u_x = 0 on x = 1.5.
        let mut y_clamped = Vec::new();
        let mut x_clamped = Vec::new();
        let mut x_buckets: BTreeMap<i64, Vec<u32>> = BTreeMap::new();
        for (&nid, node) in session.model.nodes() {
            if (node.xyz[1].abs() - 0.5).abs() < 1.0e-12 {
                y_clamped.push(nid);
            }
            if (node.xyz[0] - 1.5).abs() < 1.0e-12 {
                x_clamped.push(nid);
            }
            x_buckets.entry((node.xyz[0] * 1.0e12).round() as i64).or_default().push(nid);
        }
        session.model.add_set("y_clamped", Set { nodes: y_clamped, ..Set::default() }).unwrap();
        session.model.add_set("x_clamped", Set { nodes: x_clamped, ..Set::default() }).unwrap();
        session
            .model
            .add_set(
                "crack_face",
                Set {
                    faces: vec![fieldcraft_model::ElementFace { element: 1, face: 5 }, fieldcraft_model::ElementFace { element: 3, face: 3 }],
                    ..Set::default()
                },
            )
            .unwrap();

        session
            .model
            .add_boundary_condition(
                "bc_y",
                BoundaryCondition::Displacement { target: Target::Set("y_clamped".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_z",
                BoundaryCondition::Displacement { target: Target::Set("all_nodes".into()), values: [None, None, Some(0.0), None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_x",
                BoundaryCondition::Displacement { target: Target::Set("x_clamped".into()), values: [Some(0.0), None, None, None, None, None] },
            )
            .unwrap();

        session.model.add_load("face_p", Load::Pressure { set: "crack_face".into(), magnitude: 100.0e6 }).unwrap();

        let mut step = Step::new("Combined", Procedure::Static {});
        for bc in ["bc_y", "bc_z", "bc_x"] {
            step.boundary_conditions.insert(bc.into());
        }
        step.loads.insert("face_p".into());
        for (idx, (x_key, nodes)) in x_buckets.into_iter().enumerate() {
            let x = x_key as f64 * 1.0e-12;
            let temp = 293.15 - 100.0 * (1.0 - 2.0 * x / 1.5);
            let set_name = format!("t_col_{idx}");
            let load_name = format!("t_load_{idx}");
            session.model.add_set(&set_name, Set { nodes, ..Set::default() }).unwrap();
            session.model.add_load(&load_name, Load::Temperature { target: Target::Set(set_name), value: temp }).unwrap();
            step.loads.insert(load_name);
        }
        session.model.add_step(step, None).unwrap();

        let crack = CrackFrontSpec {
            set: "front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: None,
            rings: Some(2),
            ring_start: None,
            interaction_integral: Some(true),
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };

        let resolved = session.model.resolve().unwrap();
        let step_ref = session.model.step("Combined").unwrap();
        let static_result = solve_static(&session.model, Some("Combined"), &Limits::default()).unwrap();
        let prep = prepare_domain(&session.model, &resolved, step_ref, &crack, KinematicsMode::SmallStrain).unwrap();
        let elem_props = collect_halo_element_props(&session.model, &resolved, prep.domain.halo_elements()).unwrap();
        let empty_init = BTreeMap::new();
        let snap = StaticSnapshot::new(&session.model, 1, 1.0, Some(&static_result), &elem_props, &empty_init);
        let step_res = prep.domain.evaluate_all(&snap, StepMetadata { step_index: 0 }).unwrap();

        assert!(!step_res.stations.is_empty(), "expected evaluated crack front stations");
        let l2 = |arr: [f64; 4]| arr.iter().map(|v| v * v).sum::<f64>().sqrt();
        for st in &step_res.stations {
            let InteractionOutcome::Computed(ir) = &st.interaction else {
                panic!("expected computed interaction integral");
            };
            let rel_err = ir.energy_consistency_rel_err.expect("energy_consistency_rel_err");
            assert!(rel_err < 0.25, "energy_consistency_rel_err too high: {rel_err}");
            let ring2 = ir.rings.iter().find(|r| r.ring == 2).expect("ring 2 interaction terms");
            let n_mech = l2(ring2.i_mech.expect("i_mech"));
            let n_therm = l2(ring2.i_therm.expect("i_therm"));
            let n_face = l2(ring2.i_face.expect("i_face"));
            assert!(n_mech > 1.0e-6, "expected nonzero i_mech, got {n_mech}");
            assert!(n_therm > 1.0e-6, "expected nonzero i_therm, got {n_therm}");
            assert!(n_face > 1.0e-6, "expected nonzero i_face, got {n_face}");
        }
    }

    #[test]
    fn detect_crack_face_loads_accepts_pipe_axial_crack_face_and_ignores_bore_wall() {
        const IN_TO_M: f64 = 0.0254;
        let mut session = Session::default();
        session.execute("model.units", &serde_json::json!({ "system": "m-kg-s-N-Pa" })).unwrap();
        let mesh_info = session
            .execute(
                "mesh.crack",
                &serde_json::json!({
                    "template": "pipe_axial",
                    "wall_side": "id",
                    "a": 0.20 * IN_TO_M,
                    "c": 1.60 * IN_TO_M,
                    "t": 1.0 * IN_TO_M,
                    "r_i": 60.0 * IN_TO_M,
                    "length": 20.0 * IN_TO_M,
                    "tip_connectivity": "untied",
                    "midside_position": "midpoint",
                    "n_rings": 5,
                    "n_sectors": 6,
                    "n_phi": 10,
                    "phi_clustering": 1.0
                }),
            )
            .unwrap();
        let n_elems = mesh_info["elements"].as_u64().unwrap() as u32;
        session.model.add_set("all_elems", Set { elements: (1..=n_elems).collect(), ..Set::default() }).unwrap();
        session
            .model
            .add_material(
                "Steel",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 200.0e9, poisson: 0.3 }),
                    ..Default::default()
                },
            )
            .unwrap();
        session
            .model
            .add_section(
                "solid",
                fieldcraft_model::Section {
                    set: "all_elems".into(),
                    material: "Steel".into(),
                    kind: fieldcraft_model::SectionKind::Solid {},
                    formulation: Default::default(),
                    reference_point: None,
                },
            )
            .unwrap();

        session.model.add_load("bore_wall", Load::Pressure { set: "bore_wall".into(), magnitude: 1.0e6 }).unwrap();
        session.model.add_load("crack_face", Load::Pressure { set: "crack_face".into(), magnitude: 1.0e6 }).unwrap();
        let mut step = Step::new("Load", Procedure::Static {});
        step.boundary_conditions.insert("crack_sym_plane".into());
        step.boundary_conditions.insert("crack_sym_midplane".into());
        step.boundary_conditions.insert("crack_fix_rigid".into());
        step.loads.insert("bore_wall".into());
        step.loads.insert("crack_face".into());
        session.model.add_step(step, None).unwrap();

        let resolved = session.model.resolve().unwrap();
        let step_ref = session.model.step("Load").unwrap();
        let front_set = resolved.sets.get("crack_front").expect("crack_front set");
        let ordered = order_crack_front(&session.model, "crack_front", &front_set.nodes, false).unwrap();
        let spec = CrackFrontSpec {
            set: "crack_front".into(),
            normal: None,
            symmetric: None,
            rings: Some(5),
            ring_start: None,
            interaction_integral: None,
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };
        let (normal, _) = resolve_crack_normal_and_symmetry(&session.model, &resolved, step_ref, &spec, &ordered.corners).unwrap();
        let detected = detect_crack_face_loads(&session.model, &resolved, step_ref, &ordered.corners, normal, None);
        assert_eq!(detected, vec!["crack_face".to_string()]);
    }

    #[test]
    fn bimaterial_crack_zone_refused_until_imat() {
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
            (9, [2.0, 0.0, 0.0]),
            (10, [2.0, 1.0, 0.0]),
            (11, [2.0, 0.0, 1.0]),
            (12, [2.0, 1.0, 1.0]),
        ] {
            model.set_node(id, xyz).unwrap();
        }
        model.set_element(1, fieldcraft_model::ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        model.set_element(2, fieldcraft_model::ElementKind::Hex8, vec![2, 9, 10, 3, 6, 11, 12, 7]).unwrap();
        model.add_set("left", Set { elements: vec![1], ..Set::default() }).unwrap();
        model.add_set("right", Set { elements: vec![2], ..Set::default() }).unwrap();
        model.add_set("crack_front", Set { nodes: vec![2, 6], ..Set::default() }).unwrap();
        model.add_set("fix_nodes", Set { nodes: vec![1, 4, 5, 8], ..Set::default() }).unwrap();
        model
            .add_material(
                "SteelA",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 200.0e9, poisson: 0.3 }),
                    ..Default::default()
                },
            )
            .unwrap();
        model
            .add_material(
                "SteelB",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 200.0e9, poisson: 0.3 }),
                    ..Default::default()
                },
            )
            .unwrap();
        model
            .add_section(
                "sec_a",
                fieldcraft_model::Section {
                    set: "left".into(),
                    material: "SteelA".into(),
                    kind: fieldcraft_model::SectionKind::Solid {},
                    formulation: Default::default(),
                    reference_point: None,
                },
            )
            .unwrap();
        model
            .add_section(
                "sec_b",
                fieldcraft_model::Section {
                    set: "right".into(),
                    material: "SteelB".into(),
                    kind: fieldcraft_model::SectionKind::Solid {},
                    formulation: Default::default(),
                    reference_point: None,
                },
            )
            .unwrap();
        model.add_boundary_condition("fix", BoundaryCondition::Fixed { target: Target::Set("fix_nodes".into()) }).unwrap();
        let mut step = Step::new("Load", Procedure::Static {});
        step.boundary_conditions.insert("fix".into());
        model.add_step(step, None).unwrap();

        let crack = CrackFrontSpec {
            set: "crack_front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: Some(false),
            rings: Some(2),
            ring_start: None,
            interaction_integral: None,
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };
        let err = run_native_fracture(&model, "Load", Some(&crack), None, &Limits::default()).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("bimaterial crack-zone interface is not supported"), "unexpected error: {msg}");
        assert!(msg.contains("SteelA") && msg.contains("SteelB"), "expected both materials in error: {msg}");
    }

    #[test]
    fn coupled_temperature_displacement_rejects_heat_step() {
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
        model.add_set("all", Set { elements: vec![1], ..Set::default() }).unwrap();
        model.add_set("crack_front", Set { nodes: vec![1, 2], ..Set::default() }).unwrap();
        model
            .add_material(
                "Steel",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 200.0e9, poisson: 0.3 }),
                    thermal: Some(fieldcraft_model::Thermal {
                        conductivity: Some(fieldcraft_model::Directional::Isotropic(50.0)),
                        expansion: Some(fieldcraft_model::Directional::Isotropic(1.2e-5)),
                        ..Default::default()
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
        model.add_step(Step::new("Coupled", Procedure::CoupledTemperatureDisplacement {}), None).unwrap();

        let opts = NativeThermalOptions { heat_step: Some("Heat".into()), ..Default::default() };
        let err = run_native_fracture_with_thermal(&model, "Coupled", None, None, None, &opts, &NativeSplitOptions::default(), &Limits::default())
            .unwrap_err();
        assert!(err.to_string().contains("CoupledTemperatureDisplacement computes its own temperature field"), "unexpected error: {err}");
    }

    #[test]
    fn split_static_primary_thermal_superposition_bc_override_and_guards() {
        let mut session = build_six_hex20_cracked_block(200.0e9);

        let mut bot_y = Vec::new();
        let mut top_y = Vec::new();
        let mut x_clamped = Vec::new();
        let mut far_top = Vec::new();
        let mut x_buckets: BTreeMap<i64, Vec<u32>> = BTreeMap::new();
        for (&nid, node) in session.model.nodes() {
            if (node.xyz[1] + 0.5).abs() < 1.0e-12 {
                bot_y.push(nid);
            }
            if (node.xyz[1] - 0.5).abs() < 1.0e-12 {
                top_y.push(nid);
                if node.xyz[0] > 0.75 {
                    far_top.push(nid);
                }
            }
            if (node.xyz[0] - 1.5).abs() < 1.0e-12 {
                x_clamped.push(nid);
            }
            x_buckets.entry((node.xyz[0] * 1.0e12).round() as i64).or_default().push(nid);
        }
        session.model.add_set("bot_y", Set { nodes: bot_y, ..Set::default() }).unwrap();
        session.model.add_set("top_y", Set { nodes: top_y, ..Set::default() }).unwrap();
        session.model.add_set("x_clamped", Set { nodes: x_clamped, ..Set::default() }).unwrap();
        session.model.add_set("far_top", Set { nodes: far_top, ..Set::default() }).unwrap();
        session
            .model
            .add_set(
                "crack_face",
                Set {
                    faces: vec![fieldcraft_model::ElementFace { element: 1, face: 5 }, fieldcraft_model::ElementFace { element: 3, face: 3 }],
                    ..Set::default()
                },
            )
            .unwrap();

        session
            .model
            .add_boundary_condition(
                "bc_y_bot",
                BoundaryCondition::Displacement { target: Target::Set("bot_y".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_y_top",
                BoundaryCondition::Displacement { target: Target::Set("top_y".into()), values: [None, Some(1.0e-4), None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_z",
                BoundaryCondition::Displacement { target: Target::Set("all_nodes".into()), values: [None, None, Some(0.0), None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_x",
                BoundaryCondition::Displacement { target: Target::Set("x_clamped".into()), values: [Some(0.0), None, None, None, None, None] },
            )
            .unwrap();
        session.model.add_boundary_condition("bc_fixed_unused", BoundaryCondition::Fixed { target: Target::Set("n1".into()) }).unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_y_overlap",
                BoundaryCondition::Displacement { target: Target::Set("far_top".into()), values: [None, Some(1.0e-4), None, None, None, None] },
            )
            .unwrap();
        session.model.add_load("face_p", Load::Pressure { set: "crack_face".into(), magnitude: 80.0e6 }).unwrap();

        let mut step = Step::new("Combined", Procedure::Static {});
        for bc in ["bc_y_bot", "bc_y_top", "bc_z", "bc_x"] {
            step.boundary_conditions.insert(bc.into());
        }
        step.loads.insert("face_p".into());
        for (idx, (x_key, nodes)) in x_buckets.into_iter().enumerate() {
            let x = x_key as f64 * 1.0e-12;
            let temp = 293.15 - 100.0 * (1.0 - 2.0 * x / 1.5);
            let set_name = format!("t_col_{idx}");
            let load_name = format!("t_load_{idx}");
            session.model.add_set(&set_name, Set { nodes, ..Set::default() }).unwrap();
            session.model.add_load(&load_name, Load::Temperature { target: Target::Set(set_name), value: temp }).unwrap();
            step.loads.insert(load_name);
        }
        session.model.add_step(step, None).unwrap();

        let mut step_overlap = session.model.step("Combined").unwrap().clone();
        step_overlap.name = "Overlap".into();
        step_overlap.boundary_conditions.insert("bc_y_overlap".into());
        session.model.add_step(step_overlap, None).unwrap();

        let crack_auto = CrackFrontSpec {
            set: "front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: None,
            rings: Some(2),
            ring_start: None,
            interaction_integral: None, // must auto-enable in split mode
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };

        // 1. Steady-state split: mechanical face_p is primary; bc_y_top + thermal gradient are secondary.
        let sol_default = run_native_fracture_with_thermal(
            &session.model,
            "Combined",
            Some(&crack_auto),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec![],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap();
        let hist_default = sol_default.history.as_ref().expect("split history");
        assert_eq!(
            hist_default.split_provenance,
            Some(fieldcraft_io::results::SplitProvenance {
                primary_override_bcs: vec![],
                thermal_as_primary: false,
                secondary_override_loads: vec![]
            })
        );
        assert!(hist_default.primary_reaction.is_some());
        assert_eq!(hist_default.frames.len(), 1);
        for st in &hist_default.frames[0].stations {
            let sr = st.split_rings.as_ref().expect("split_rings present");
            assert_eq!(sr.len(), st.domain.rings.len());
            for (spl, tot) in sr.iter().zip(&st.domain.rings) {
                assert_eq!(spl.ring, tot.ring);
                let ki_tot = tot.k_i.expect("total k_i");
                let t11_tot = tot.t_11.expect("total t_11");
                assert!((spl.k_i_primary + spl.k_i_secondary - ki_tot).abs() <= 1.0e-5 * ki_tot.abs().max(1.0));
                assert!((spl.t_11_primary + spl.t_11_secondary - t11_tot).abs() <= 1.0e-4 * t11_tot.abs().max(1.0));
            }
        }

        // 2. Promote bc_y_top to primary via primary_override_bcs: increases K_I^P and decreases K_I^SR while K_I^tot matches.
        let sol_override = run_native_fracture_with_thermal(
            &session.model,
            "Combined",
            Some(&crack_auto),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec!["bc_y_top".into()],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap();
        let hist_override = sol_override.history.as_ref().expect("override history");
        let def_kp = hist_default.frames[0].stations[0].split_rings.as_ref().unwrap()[0].k_i_primary;
        let ovr_kp = hist_override.frames[0].stations[0].split_rings.as_ref().unwrap()[0].k_i_primary;
        assert!((ovr_kp - def_kp).abs() > 1.0, "expected bc_y_top override to change K_I^P: def={def_kp}, ovr={ovr_kp}");
        let tot_default = hist_default.frames[0].stations[0].domain.rings[0].k_i.unwrap();
        let tot_override = hist_override.frames[0].stations[0].domain.rings[0].k_i.unwrap();
        assert!((tot_default - tot_override).abs() <= 1.0e-4 * tot_default.abs().max(1.0));

        // 3. Guards:
        // Override flags without split_primary_secondary.
        let err = run_native_fracture_with_thermal(
            &session.model,
            "Combined",
            Some(&crack_auto),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: false,
                primary_override_bcs: vec!["bc_y_top".into()],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("split_primary_secondary: true"), "{err}");

        // Missing crack_front.
        let err = run_native_fracture_with_thermal(
            &session.model,
            "Combined",
            None,
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec![],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("crack_front"), "{err}");

        // Explicit interaction_integral: Some(false).
        let crack_no_ii = CrackFrontSpec { interaction_integral: Some(false), ..crack_auto.clone() };
        let err = run_native_fracture_with_thermal(
            &session.model,
            "Combined",
            Some(&crack_no_ii),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec![],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("interaction_integral"), "{err}");

        // Unknown / inactive / non-Displacement / conflicting overlapping BCs.
        for bad_bc in ["no_such_bc", "bc_fixed_unused"] {
            let err = run_native_fracture_with_thermal(
                &session.model,
                "Combined",
                Some(&crack_auto),
                None,
                None,
                &NativeThermalOptions::default(),
                &NativeSplitOptions {
                    split_primary_secondary: true,
                    primary_override_bcs: vec![bad_bc.into()],
                    thermal_as_primary: false,
                    secondary_override_loads: vec![],
                },
                &Limits::default(),
            )
            .unwrap_err();
            assert!(err.to_string().contains(bad_bc), "bad_bc={bad_bc}: {err}");
        }
        session.model.set_boundary_condition_active("Combined", "bc_fixed_unused", true).unwrap();
        let err = run_native_fracture_with_thermal(
            &session.model,
            "Combined",
            Some(&crack_auto),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec!["bc_fixed_unused".into()],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("Displacement"), "{err}");

        let err = run_native_fracture_with_thermal(
            &session.model,
            "Overlap",
            Some(&crack_auto),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec!["bc_y_top".into()],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("conflicting override"), "{err}");
    }

    #[test]
    fn split_secondary_override_remote_load_superposition_and_guards() {
        // API 579-1 §9.3.4.3: a thermal-expansion piping moment (`Load::RemoteLoad`) named in
        // `secondary_override_loads` routes to the secondary RHS; the default keeps it primary.
        // Superposition: split K_I^P / K_I^S must match the separate single-load Static runs
        // (pressure-only for primary, remote-moment-only for secondary) by linearity.
        let mut session = build_six_hex20_cracked_block(200.0e9);
        let mut bot_y = Vec::new();
        let mut top_y = Vec::new();
        let mut x_clamped = Vec::new();
        for (&nid, node) in session.model.nodes() {
            if (node.xyz[1] + 0.5).abs() < 1.0e-12 {
                bot_y.push(nid);
            }
            if (node.xyz[1] - 0.5).abs() < 1.0e-12 {
                top_y.push(nid);
            }
            if (node.xyz[0] - 1.5).abs() < 1.0e-12 {
                x_clamped.push(nid);
            }
        }
        session.model.add_set("bot_y", Set { nodes: bot_y, ..Set::default() }).unwrap();
        session.model.add_set("top_y", Set { nodes: top_y, ..Set::default() }).unwrap();
        session.model.add_set("x_clamped", Set { nodes: x_clamped, ..Set::default() }).unwrap();
        session
            .model
            .add_set(
                "crack_face",
                Set {
                    faces: vec![fieldcraft_model::ElementFace { element: 1, face: 5 }, fieldcraft_model::ElementFace { element: 3, face: 3 }],
                    ..Set::default()
                },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_y_bot",
                BoundaryCondition::Displacement { target: Target::Set("bot_y".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_x",
                BoundaryCondition::Displacement { target: Target::Set("x_clamped".into()), values: [Some(0.0), None, None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_z",
                BoundaryCondition::Displacement { target: Target::Set("all_nodes".into()), values: [None, None, Some(0.0), None, None, None] },
            )
            .unwrap();
        session.model.add_load("face_p", Load::Pressure { set: "crack_face".into(), magnitude: 80.0e6 }).unwrap();
        session
            .model
            .add_load(
                "remote_bend",
                Load::RemoteLoad { set: "top_y".into(), point: [0.75, 0.5, 0.5], force: [0.0, 0.0, 0.0], moment: [0.0, 0.0, 2.0e5] },
            )
            .unwrap();
        session.model.add_load("temp_load", Load::Temperature { target: Target::Set("all_nodes".into()), value: 293.15 }).unwrap();
        session
            .model
            .add_load(
                "inactive_load",
                Load::Force { target: Target::Set("top_y".into()), vector: [0.0, 1.0e3, 0.0], distribution: Default::default() },
            )
            .unwrap();

        let make_step = |name: &str, loads: &[&str]| {
            let mut step = Step::new(name, Procedure::Static {});
            for bc in ["bc_y_bot", "bc_x", "bc_z"] {
                step.boundary_conditions.insert(bc.into());
            }
            for load in loads {
                step.loads.insert((*load).into());
            }
            step
        };
        session.model.add_step(make_step("Combined", &["face_p", "remote_bend", "temp_load"]), None).unwrap();
        session.model.add_step(make_step("PressureOnly", &["face_p"]), None).unwrap();
        session.model.add_step(make_step("RemoteOnly", &["remote_bend"]), None).unwrap();

        let crack = CrackFrontSpec {
            set: "front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: None,
            rings: Some(2),
            ring_start: None,
            interaction_integral: Some(true),
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };
        let split_ring0 = |model: &Model, step_name: &str, secondary: &[&str]| {
            let sol = run_native_fracture_with_thermal(
                model,
                step_name,
                Some(&crack),
                None,
                None,
                &NativeThermalOptions::default(),
                &NativeSplitOptions {
                    split_primary_secondary: true,
                    primary_override_bcs: vec![],
                    thermal_as_primary: false,
                    secondary_override_loads: secondary.iter().map(|s| (*s).to_string()).collect(),
                },
                &Limits::default(),
            )
            .unwrap();
            let hist = sol.history.as_ref().expect("split history");
            let spl = &hist.frames[0].stations[0].split_rings.as_ref().expect("split_rings")[0];
            (spl.k_i_primary, spl.k_i_secondary)
        };
        let total_k = |model: &Model, step_name: &str| {
            let sol = run_native_fracture_with_thermal(
                model,
                step_name,
                Some(&crack),
                None,
                None,
                &NativeThermalOptions::default(),
                &NativeSplitOptions::default(),
                &Limits::default(),
            )
            .unwrap();
            sol.fracture[0].rings[0].k_i.expect("total k_i")
        };

        let k_pressure = total_k(&session.model, "PressureOnly");
        let k_remote = total_k(&session.model, "RemoteOnly");
        assert!(k_pressure.abs() > 1.0 && k_remote.abs() > 1.0, "single-load references must be nonzero: p={k_pressure}, remote={k_remote}");

        // Default: both mechanical loads primary, secondary ~0 (no thermal/BC secondary source here;
        // temp_load is uniform reference temperature, so it contributes nothing either way).
        let (kp_def, ks_def) = split_ring0(&session.model, "Combined", &[]);
        assert!(
            (kp_def - (k_pressure + k_remote)).abs() <= 1.0e-4 * (k_pressure + k_remote).abs().max(1.0),
            "default K_P={kp_def} vs sum={}",
            k_pressure + k_remote
        );
        assert!(ks_def.abs() <= 1.0e-6 * kp_def.abs().max(1.0), "default K_S should vanish, got {ks_def}");

        // Remote moment routed to secondary: K_P == pressure-only, K_S == remote-only (superposition).
        let (kp_sec, ks_sec) = split_ring0(&session.model, "Combined", &["remote_bend"]);
        let tol_p = 1.0e-4 * k_pressure.abs().max(1.0);
        let tol_s = 1.0e-4 * k_remote.abs().max(1.0);
        assert!((kp_sec - k_pressure).abs() <= tol_p, "K_P={kp_sec} vs pressure-only {k_pressure}");
        assert!((ks_sec - k_remote).abs() <= tol_s, "K_S={ks_sec} vs remote-only {k_remote}");
        assert!((ks_sec - ks_def).abs() > 1.0, "secondary routing must move K_I^S: def={ks_def}, sec={ks_sec}");

        // Provenance records the routing.
        let sol_prov = run_native_fracture_with_thermal(
            &session.model,
            "Combined",
            Some(&crack),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                secondary_override_loads: vec!["remote_bend".into()],
                ..NativeSplitOptions::default()
            },
            &Limits::default(),
        )
        .unwrap();
        assert_eq!(sol_prov.history.as_ref().unwrap().split_provenance.as_ref().unwrap().secondary_override_loads, vec!["remote_bend".to_string()]);

        // Guards: unknown, step-inactive, and non-mechanical load names fail fast.
        for (step_name, bad, needle) in [
            ("Combined", "no_such_load", "no_such_load"),
            ("RemoteOnly", "face_p", "not active"),
            ("Combined", "inactive_load", "not active"),
            ("Combined", "temp_load", "mechanical"),
        ] {
            let err = run_native_fracture_with_thermal(
                &session.model,
                step_name,
                Some(&crack),
                None,
                None,
                &NativeThermalOptions::default(),
                &NativeSplitOptions { split_primary_secondary: true, secondary_override_loads: vec![bad.into()], ..NativeSplitOptions::default() },
                &Limits::default(),
            )
            .unwrap_err();
            assert!(err.to_string().contains(needle), "step={step_name} bad={bad}: {err}");
        }
        // Without split_primary_secondary the option is refused.
        let err = run_native_fracture_with_thermal(
            &session.model,
            "Combined",
            Some(&crack),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions { secondary_override_loads: vec!["remote_bend".into()], ..NativeSplitOptions::default() },
            &Limits::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("split_primary_secondary: true"), "{err}");
    }

    #[test]
    fn split_coupled_and_transient_1_plus_n_and_n_plus_1() {
        let mut session = build_six_hex20_cracked_block(200.0e9);
        let mut steel = session.model.material("Steel").unwrap().clone();
        steel.density = Some(7850.0);
        steel.thermal = Some(fieldcraft_model::Thermal {
            conductivity: Some(fieldcraft_model::Directional::Isotropic(50.0)),
            specific_heat: Some(500.0),
            expansion: Some(fieldcraft_model::Directional::Isotropic(1.2e-5)),
            reference_temperature: 293.15,
        });
        session.model.replace_material("Steel", steel).unwrap();

        let mut y_clamped = Vec::new();
        let mut bot_y = Vec::new();
        let mut top_y = Vec::new();
        let mut left_nodes = Vec::new();
        let mut right_nodes = Vec::new();
        for (&nid, node) in session.model.nodes() {
            if (node.xyz[1].abs() - 0.5).abs() < 1.0e-12 {
                y_clamped.push(nid);
            }
            if (node.xyz[1] + 0.5).abs() < 1.0e-12 {
                bot_y.push(nid);
            }
            if (node.xyz[1] - 0.5).abs() < 1.0e-12 {
                top_y.push(nid);
            }
            if node.xyz[0] < 0.05 {
                left_nodes.push(nid);
            }
            if (node.xyz[0] - 1.5).abs() < 1.0e-12 {
                right_nodes.push(nid);
            }
        }
        session.model.add_set("y_clamped", Set { nodes: y_clamped, ..Set::default() }).unwrap();
        session.model.add_set("bot_y", Set { nodes: bot_y, ..Set::default() }).unwrap();
        session.model.add_set("top_y", Set { nodes: top_y, ..Set::default() }).unwrap();
        session.model.add_set("left_nodes", Set { nodes: left_nodes, ..Set::default() }).unwrap();
        session.model.add_set("right_nodes", Set { nodes: right_nodes, ..Set::default() }).unwrap();
        session
            .model
            .add_set(
                "crack_face",
                Set {
                    faces: vec![fieldcraft_model::ElementFace { element: 1, face: 5 }, fieldcraft_model::ElementFace { element: 3, face: 3 }],
                    ..Set::default()
                },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_y",
                BoundaryCondition::Displacement { target: Target::Set("y_clamped".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_y_bot",
                BoundaryCondition::Displacement { target: Target::Set("bot_y".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_z",
                BoundaryCondition::Displacement { target: Target::Set("all_nodes".into()), values: [None, None, Some(0.0), None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_x",
                BoundaryCondition::Displacement { target: Target::Set("right_nodes".into()), values: [Some(0.0), None, None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition("t_hot", BoundaryCondition::Temperature { target: Target::Set("left_nodes".into()), value: 493.15 })
            .unwrap();
        session
            .model
            .add_boundary_condition("t_cold", BoundaryCondition::Temperature { target: Target::Set("right_nodes".into()), value: 293.15 })
            .unwrap();
        session.model.add_load("face_p", Load::Pressure { set: "crack_face".into(), magnitude: 50.0e6 }).unwrap();
        session
            .model
            .add_load("pull_y", Load::Force { target: Target::Set("top_y".into()), vector: [0.0, 1.0e7, 0.0], distribution: Default::default() })
            .unwrap();

        let mut heat_step = Step::new("Heat", Procedure::HeatTransfer { transient: Some(fieldcraft_model::Transient::new(1.0, 0.5)) });
        heat_step.boundary_conditions.insert("t_hot".into());
        heat_step.boundary_conditions.insert("t_cold".into());
        session.model.add_step(heat_step, None).unwrap();

        let mut static_step = Step::new("Load", Procedure::Static {});
        for bc in ["bc_y", "bc_z", "bc_x"] {
            static_step.boundary_conditions.insert(bc.into());
        }
        static_step.loads.insert("face_p".into());
        session.model.add_step(static_step, None).unwrap();

        let mut coupled_step = Step::new("Coupled", Procedure::CoupledTemperatureDisplacement {});
        for bc in ["bc_y_bot", "bc_z", "bc_x", "t_hot", "t_cold"] {
            coupled_step.boundary_conditions.insert(bc.into());
        }
        coupled_step.loads.insert("pull_y".into());
        session.model.add_step(coupled_step, None).unwrap();

        let crack = CrackFrontSpec {
            set: "front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: None,
            rings: Some(2),
            ring_start: None,
            interaction_integral: None,
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };

        // 1. CoupledTemperatureDisplacement split.
        let sol_coupled = run_native_fracture_with_thermal(
            &session.model,
            "Coupled",
            Some(&crack),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec![],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap();
        let hist_coupled = sol_coupled.history.as_ref().expect("coupled history");
        assert!(hist_coupled.split_provenance.is_some());
        assert!(hist_coupled.primary_reaction.is_some());
        let sr_c = hist_coupled.frames[0].stations[0].split_rings.as_ref().unwrap();
        assert!(sr_c[0].k_i_primary.abs() > 1.0 && sr_c[0].k_i_secondary.abs() > 1.0);

        // 2. Transient 1+N and N+1 split using solved HeatResult.
        let heat_res = fieldcraft_solver::solve_heat(&session.model, Some("Heat"), &Limits::default()).unwrap();
        let thermal_opts = NativeThermalOptions { heat_step: Some("Heat".into()), ..Default::default() };

        let sol_1_n = run_native_fracture_with_thermal(
            &session.model,
            "Load",
            Some(&crack),
            None,
            Some((&heat_res, true)),
            &thermal_opts,
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec![],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap();
        let hist_1_n = sol_1_n.history.as_ref().expect("1+N history");
        assert!(hist_1_n.frames.len() >= 2);
        assert!(hist_1_n.primary_reaction.is_some());
        assert!(hist_1_n.frames.iter().all(|f| f.primary_reaction.is_none()));
        let kp0 = hist_1_n.frames[0].stations[0].split_rings.as_ref().unwrap()[0].k_i_primary;
        let kp1 = hist_1_n.frames[1].stations[0].split_rings.as_ref().unwrap()[0].k_i_primary;
        assert!((kp0 - kp1).abs() <= 1.0e-6 * kp0.abs().max(1.0), "expected constant K_I^P in 1+N mode");

        let sol_n_1 = run_native_fracture_with_thermal(
            &session.model,
            "Load",
            Some(&crack),
            None,
            Some((&heat_res, true)),
            &thermal_opts,
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec![],
                thermal_as_primary: true,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap();
        let hist_n_1 = sol_n_1.history.as_ref().expect("N+1 history");
        assert!(hist_n_1.frames.len() >= 2);
        assert!(hist_n_1.primary_reaction.is_none());
        assert!(hist_n_1.frames.iter().all(|f| f.primary_reaction.is_some()));
        let ks0 = hist_n_1.frames[0].stations[0].split_rings.as_ref().unwrap()[0].k_i_secondary;
        let ks1 = hist_n_1.frames[1].stations[0].split_rings.as_ref().unwrap()[0].k_i_secondary;
        assert!((ks0 - ks1).abs() <= 1.0e-6 * ks0.abs().max(1.0), "expected constant K_I^SR in N+1 mode");
    }

    #[test]
    fn split_handles_nonzero_reference_point_displacement_bc() {
        let mut session = build_six_hex20_cracked_block(200.0e9);

        let mut bot_y = Vec::new();
        let mut top_y = Vec::new();
        let mut x_clamped = Vec::new();
        for (&nid, node) in session.model.nodes() {
            if (node.xyz[1] + 0.5).abs() < 1.0e-12 {
                bot_y.push(nid);
            }
            if (node.xyz[1] - 0.5).abs() < 1.0e-12 {
                top_y.push(nid);
            }
            if (node.xyz[0] - 1.5).abs() < 1.0e-12 {
                x_clamped.push(nid);
            }
        }
        session.model.add_set("bot_y", Set { nodes: bot_y, ..Set::default() }).unwrap();
        session.model.add_set("top_y", Set { nodes: top_y, ..Set::default() }).unwrap();
        session.model.add_set("x_clamped", Set { nodes: x_clamped, ..Set::default() }).unwrap();
        session
            .model
            .add_set(
                "crack_face",
                Set {
                    faces: vec![fieldcraft_model::ElementFace { element: 1, face: 5 }, fieldcraft_model::ElementFace { element: 3, face: 3 }],
                    ..Set::default()
                },
            )
            .unwrap();

        session.model.add_reference_point("rp_top", fieldcraft_model::ReferencePoint { xyz: [0.5, 0.5, 0.0], label: 9001 }).unwrap();
        session
            .model
            .add_coupling(
                "top_link",
                fieldcraft_model::Coupling {
                    reference_point: "rp_top".into(),
                    set: "top_y".into(),
                    kind: fieldcraft_model::CouplingKind::Kinematic,
                    dofs: fieldcraft_model::Dofs::from_bits(0b111),
                },
            )
            .unwrap();

        session
            .model
            .add_boundary_condition(
                "bc_y_bot",
                BoundaryCondition::Displacement { target: Target::Set("bot_y".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_z",
                BoundaryCondition::Displacement { target: Target::Set("all_nodes".into()), values: [None, None, Some(0.0), None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_x",
                BoundaryCondition::Displacement { target: Target::Set("x_clamped".into()), values: [Some(0.0), None, None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "rp_disp",
                BoundaryCondition::Displacement {
                    target: Target::ReferencePoint("rp_top".into()),
                    values: [None, Some(1.0e-4), None, None, None, None],
                },
            )
            .unwrap();
        session.model.add_load("face_p", Load::Pressure { set: "crack_face".into(), magnitude: 10.0e6 }).unwrap();

        let mut step = Step::new("RpSplit", Procedure::Static {});
        for bc in ["bc_y_bot", "bc_z", "bc_x", "rp_disp"] {
            step.boundary_conditions.insert(bc.into());
        }
        step.loads.insert("face_p".into());
        session.model.add_step(step, None).unwrap();

        let crack = CrackFrontSpec {
            set: "front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: None,
            rings: Some(2),
            ring_start: None,
            interaction_integral: None,
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };

        // 1) Default split: nonzero ReferencePoint displacement is secondary (u_p_sr).
        let sol_sr = run_native_fracture_with_thermal(
            &session.model,
            "RpSplit",
            Some(&crack),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec![],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap();
        let hist_sr = sol_sr.history.as_ref().expect("split history");
        let sr0 = &hist_sr.frames[0].stations[0].split_rings.as_ref().unwrap()[0];
        let tot0 = hist_sr.frames[0].stations[0].domain.rings[0].k_i.unwrap();
        assert!((sr0.k_i_primary + sr0.k_i_secondary - tot0).abs() <= 1.0e-4 * tot0.abs().max(1.0));
        assert!(sr0.k_i_secondary.abs() > 1.0);

        // 2) Override split: promote rp_disp to primary via primary_override_bcs.
        let sol_p = run_native_fracture_with_thermal(
            &session.model,
            "RpSplit",
            Some(&crack),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec!["rp_disp".into()],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap();
        let hist_p = sol_p.history.as_ref().expect("override split history");
        let sp0 = &hist_p.frames[0].stations[0].split_rings.as_ref().unwrap()[0];
        assert!((sp0.k_i_primary + sp0.k_i_secondary - tot0).abs() <= 1.0e-4 * tot0.abs().max(1.0));
        assert!((sp0.k_i_primary - tot0).abs() <= 1.0e-4 * tot0.abs().max(1.0), "expected all K_I in primary when rp_disp overridden");
        assert!(sp0.k_i_secondary.abs() <= 1.0e-4 * tot0.abs().max(1.0));
    }

    #[test]
    fn split_with_initial_stress_keeps_primary_clean_under_j7_j8() {
        let mut session = build_six_hex20_cracked_block(200.0e9);

        let mut bot_y = Vec::new();
        let mut x_clamped = Vec::new();
        let mut stress_map = BTreeMap::new();
        for (&nid, node) in session.model.nodes() {
            if (node.xyz[1] + 0.5).abs() < 1.0e-12 {
                bot_y.push(nid);
            }
            if (node.xyz[0] - 1.5).abs() < 1.0e-12 {
                x_clamped.push(nid);
            }
            // Self-varying tensile-to-compressive residual sigma_yy(x) across the block.
            let sigma_yy = 40.0e6 * (1.0 - 2.0 * node.xyz[0] / 1.5);
            stress_map.insert(nid, [0.0, sigma_yy, 0.0, 0.0, 0.0, 0.0]);
        }
        session.model.add_set("bot_y", Set { nodes: bot_y, ..Set::default() }).unwrap();
        session.model.add_set("x_clamped", Set { nodes: x_clamped, ..Set::default() }).unwrap();
        session
            .model
            .add_set(
                "crack_face",
                Set {
                    faces: vec![fieldcraft_model::ElementFace { element: 1, face: 5 }, fieldcraft_model::ElementFace { element: 3, face: 3 }],
                    ..Set::default()
                },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_y_bot",
                BoundaryCondition::Displacement { target: Target::Set("bot_y".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_z",
                BoundaryCondition::Displacement { target: Target::Set("all_nodes".into()), values: [None, None, Some(0.0), None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_x",
                BoundaryCondition::Displacement { target: Target::Set("x_clamped".into()), values: [Some(0.0), None, None, None, None, None] },
            )
            .unwrap();
        session.model.add_load("face_p", Load::Pressure { set: "crack_face".into(), magnitude: 50.0e6 }).unwrap();

        let mut step = Step::new("InitSplit", Procedure::Static {});
        for bc in ["bc_y_bot", "bc_z", "bc_x"] {
            step.boundary_conditions.insert(bc.into());
        }
        step.loads.insert("face_p".into());
        session.model.add_step(step, None).unwrap();

        let crack = CrackFrontSpec {
            set: "front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: None,
            rings: Some(2),
            ring_start: None,
            interaction_integral: Some(true),
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };

        // Baseline without InitialField::Stress.
        let sol_mech = run_native_fracture_with_thermal(
            &session.model,
            "InitSplit",
            Some(&crack),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions::default(),
            &Limits::default(),
        )
        .unwrap();
        let mech_st = &sol_mech.history.as_ref().expect("mech history").frames[0].stations[0];
        let ki_mech = mech_st.domain.rings[0].k_i.expect("mech k_i");

        // Add InitialField::Stress so PreparedDomain uses InitialStateJ7J8 while snap_p uses empty_initial_stress.
        session.model.set_initial_field("wrs", InitialField::Stress { values: stress_map, source: String::new() }).unwrap();
        let sol_split = run_native_fracture_with_thermal(
            &session.model,
            "InitSplit",
            Some(&crack),
            None,
            None,
            &NativeThermalOptions::default(),
            &NativeSplitOptions {
                split_primary_secondary: true,
                primary_override_bcs: vec![],
                thermal_as_primary: false,
                secondary_override_loads: vec![],
            },
            &Limits::default(),
        )
        .unwrap();
        let st = &sol_split.history.as_ref().expect("split history").frames[0].stations[0];
        let sr = &st.split_rings.as_ref().expect("split_rings")[0];
        let ki_tot = st.domain.rings[0].k_i.expect("total k_i");
        let t11_tot = st.domain.rings[0].t_11.expect("total t_11");

        assert!(sr.k_i_secondary.abs() > 1.0, "expected nonzero secondary K_I from InitialField::Stress, got {}", sr.k_i_secondary);
        assert!(
            (sr.k_i_primary - ki_mech).abs() <= 1.0e-5 * ki_mech.abs().max(1.0),
            "primary K_I ({}) under InitialStateJ7J8 + empty_initial_stress must match mech-only baseline ({ki_mech})",
            sr.k_i_primary
        );
        assert!((sr.k_i_primary + sr.k_i_secondary - ki_tot).abs() <= 1.0e-4 * ki_tot.abs().max(1.0));
        assert!((sr.t_11_primary + sr.t_11_secondary - t11_tot).abs() <= 1.0e-4 * t11_tot.abs().max(1.0));
    }

    #[test]
    fn normalize_warp3d_fracture_history_and_step0_summary_contracts() {
        let make_dom = |id: &str| DomainIntegralResult {
            domain_id: id.into(),
            step: 1,
            front_nodes: vec![1],
            s_position: Some(0.0),
            normal: [0.0, 1.0, 0.0],
            tangent: [0.0, 0.0, 1.0],
            advance: [1.0, 0.0, 0.0],
            area_aq: 1.0,
            rings: vec![],
            j_mean: 100.0,
            j_min: 100.0,
            j_max: 100.0,
            ring_spread: None,
            j_total: None,
            k_j_plane_strain: None,
            k_j_plane_stress: None,
            k_i_mean: None,
            k_ii_mean: None,
            k_iii_mean: None,
            t_11_mean: None,
            t_33_mean: None,
            interaction_stress_state: None,
        };
        let mut sr = StaticResult {
            step: "Pull".into(),
            nodes: vec![1],
            displacement: vec![[0.0; 3]],
            rotation: vec![],
            reaction: vec![],
            reaction_moment: vec![],
            stress: vec![],
            von_mises: vec![],
            elements: vec![],
            shells: vec![],
            beams: vec![],
            reference_points: vec![],
            applied_total: [0.0; 3],
            reaction_total: [0.0; 3],
            stats: Default::default(),
            warnings: vec![],
            temperature: None,
            nonlinear: None,
            contacts: vec![],
            thermal_state: None,
            plastic_strain: Vec::new(),
            table_ranges: vec![],
        };

        // Empty fracture -> Ok(None).
        assert!(normalize_warp3d_fracture_history("Pull", &sr, &[], &[], false, None, None, None).unwrap().is_none());

        // Multiple stations sharing step 1 group into one frame.
        let mut d2 = make_dom("d2");
        d2.step = 2;
        let doms_same = vec![make_dom("d1"), make_dom("d2")];
        let same_step = normalize_warp3d_fracture_history("Pull", &sr, &doms_same, &[1], false, Some(true), Some([3u8; 32]), None).unwrap().unwrap();
        assert_eq!(same_step.frames.len(), 1);
        assert_eq!(same_step.frames[0].stations.len(), 2);
        assert_eq!(same_step.frames[0].load_factor, 1.0);
        assert_eq!(same_step.backend, Some(FractureBackend::Warp3d));
        assert!(same_step.step0.is_none());

        // Empty step_numbers with non-empty fracture -> single frame at load_factor 1.0.
        let doms = vec![make_dom("d1"), d2];
        let single = normalize_warp3d_fracture_history("Pull", &sr, &doms, &[], false, Some(true), Some([3u8; 32]), None).unwrap().unwrap();
        assert_eq!(single.frames.len(), 1);
        assert_eq!(single.frames[0].stations.len(), 2);
        assert_eq!(single.frames[0].load_factor, 1.0);

        // Nonlinear step_numbers pair load_factor from increments.
        let mut hist = fieldcraft_solver::nonlinear::History::default();
        hist.increments.push(fieldcraft_solver::nonlinear::Increment {
            number: 1,
            load_factor: 0.4,
            size: 0.4,
            iterations: vec![],
            converged: true,
            cutback: None,
            negative_pivots: 0,
            augmentations: 0,
        });
        hist.increments.push(fieldcraft_solver::nonlinear::Increment {
            number: 2,
            load_factor: 1.0,
            size: 0.6,
            iterations: vec![],
            converged: true,
            cutback: None,
            negative_pivots: 0,
            augmentations: 0,
        });
        sr.nonlinear = Some(hist);
        let grouped = normalize_warp3d_fracture_history("Pull", &sr, &doms, &[1, 2], false, None, None, None).unwrap().unwrap();
        assert_eq!(grouped.frames.len(), 2);
        assert_eq!(grouped.frames[0].load_factor, 0.4);
        assert_eq!(grouped.frames[1].load_factor, 1.0);

        // Step0Summary status mapping.
        let mut model = Model::default();
        assert_eq!(build_step0_summary(&model, &sr, false, None).status, Step0Status::NotApplicable);
        model.set_initial_field("s0", InitialField::Stress { values: BTreeMap::new(), source: String::new() }).unwrap();
        assert_eq!(build_step0_summary(&model, &sr, true, Some(1.0e-5)).status, Step0Status::Skipped);
        if let Some(nl) = sr.nonlinear.as_mut() {
            nl.step0 = Some(Box::new(fieldcraft_solver::nonlinear::Increment {
                number: 0,
                load_factor: 0.0,
                size: 0.0,
                iterations: vec![],
                converged: true,
                cutback: None,
                negative_pivots: 0,
                augmentations: 0,
            }));
        }
        let eq = build_step0_summary(&model, &sr, false, Some(2.0e-5));
        assert_eq!(eq.status, Step0Status::AlreadyEquilibrated);
        assert_eq!(eq.iterations, Some(0));
        assert_eq!(eq.max_peeq, Some(2.0e-5));
        if let Some(nl) = sr.nonlinear.as_mut()
            && let Some(inc) = nl.step0.as_deref_mut()
        {
            inc.iterations.push(fieldcraft_solver::nonlinear::Iteration {
                force: 1.5e-8,
                displacement: 2.0e-8,
                energy: 1.0e-12,
                line_search: 1.0,
                negative_pivots: 0,
                augmentation: 0,
            });
        }
        let conv = build_step0_summary(&model, &sr, false, Some(3.0e-5));
        assert_eq!(conv.status, Step0Status::Converged);
        assert_eq!(conv.iterations, Some(1));
        assert_eq!(conv.residual_norm, Some(1.5e-8));
        assert_eq!(conv.max_peeq, Some(3.0e-5));
    }

    #[test]
    fn resolve_max_ring_requires_buffer_margin_only_when_tied() {
        use fieldcraft_model::{ElementKind, NonlinearStatic, Tie};

        let build_chain = |n_rings: usize| {
            let mut m = Model::default();
            // 4 nodes per x-slice forming a chain of `n_rings` Hex8 elements along +X.
            let mut nid = 1_u32;
            let mut slices = Vec::with_capacity(n_rings + 1);
            for ix in 0..=n_rings {
                let x = ix as f64;
                let s = [nid, nid + 1, nid + 2, nid + 3];
                nid += 4;
                m.set_node(s[0], [x, 0.0, 0.0]).unwrap();
                m.set_node(s[1], [x, 1.0, 0.0]).unwrap();
                m.set_node(s[2], [x, 1.0, 1.0]).unwrap();
                m.set_node(s[3], [x, 0.0, 1.0]).unwrap();
                slices.push(s);
            }
            for ix in 0..n_rings {
                let a = slices[ix];
                let b = slices[ix + 1];
                m.set_element((ix + 1) as u32, ElementKind::Hex8, vec![a[0], b[0], b[1], a[1], a[3], b[3], b[2], a[2]]).unwrap();
            }
            m
        };

        let step = Step::new("NL", Procedure::NonlinearStatic(NonlinearStatic::default()));
        let front = [1_u32, 2, 3, 4];

        // Untied 10-ring model promotes to EPFM default (10).
        let untied_10 = build_chain(10);
        assert_eq!(resolve_max_ring(&untied_10, &step, &front, None, None), DEFAULT_EPFM_DOMAIN_RINGS.1);

        // Tied 12-ring model stays at elastic default (4) to preserve >= 2 buffer rings.
        let mut tied_12 = build_chain(12);
        tied_12.add_set("m", fieldcraft_model::Set { nodes: vec![1], ..fieldcraft_model::Set::default() }).unwrap();
        tied_12.add_set("s", fieldcraft_model::Set { nodes: vec![2], ..fieldcraft_model::Set::default() }).unwrap();
        tied_12.add_tie("t1", Tie::new("m", "s")).unwrap();
        assert_eq!(resolve_max_ring(&tied_12, &step, &front, None, None), DEFAULT_ELASTIC_DOMAIN_RINGS.1);

        // Tied 13-ring model promotes to EPFM default (10).
        let mut tied_13 = build_chain(13);
        tied_13.add_set("m", fieldcraft_model::Set { nodes: vec![1], ..fieldcraft_model::Set::default() }).unwrap();
        tied_13.add_set("s", fieldcraft_model::Set { nodes: vec![2], ..fieldcraft_model::Set::default() }).unwrap();
        tied_13.add_tie("t1", Tie::new("m", "s")).unwrap();
        assert_eq!(resolve_max_ring(&tied_13, &step, &front, None, None), DEFAULT_EPFM_DOMAIN_RINGS.1);
    }

    #[test]
    fn single_ring_summary_returns_none_and_warns_only_for_lt_two_rings() {
        use fracture_engine::{LocalTriad, RESULT_SCHEMA_VERSION, RingJTerms, StationResult};

        let mut session = build_six_hex20_cracked_block(200.0e9);
        let mut y_clamped = Vec::new();
        let mut x_clamped = Vec::new();
        for (&nid, node) in session.model.nodes() {
            if (node.xyz[1].abs() - 0.5).abs() < 1.0e-12 {
                y_clamped.push(nid);
            }
            if (node.xyz[0] - 1.5).abs() < 1.0e-12 {
                x_clamped.push(nid);
            }
        }
        session.model.add_set("y_clamped", Set { nodes: y_clamped, ..Set::default() }).unwrap();
        session.model.add_set("x_clamped", Set { nodes: x_clamped, ..Set::default() }).unwrap();
        session
            .model
            .add_set(
                "crack_face",
                Set {
                    faces: vec![fieldcraft_model::ElementFace { element: 1, face: 5 }, fieldcraft_model::ElementFace { element: 3, face: 3 }],
                    ..Set::default()
                },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_y",
                BoundaryCondition::Displacement { target: Target::Set("y_clamped".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_z",
                BoundaryCondition::Displacement { target: Target::Set("all_nodes".into()), values: [None, None, Some(0.0), None, None, None] },
            )
            .unwrap();
        session
            .model
            .add_boundary_condition(
                "bc_x",
                BoundaryCondition::Displacement { target: Target::Set("x_clamped".into()), values: [Some(0.0), None, None, None, None, None] },
            )
            .unwrap();
        session.model.add_load("face_p", Load::Pressure { set: "crack_face".into(), magnitude: 10.0e6 }).unwrap();
        let mut load_step = Step::new("Load", Procedure::Static {});
        for bc in ["bc_y", "bc_z", "bc_x"] {
            load_step.boundary_conditions.insert(bc.into());
        }
        load_step.loads.insert("face_p".into());
        session.model.add_step(load_step, None).unwrap();

        let resolved = session.model.resolve().unwrap();
        let step = session.model.step("Load").unwrap();
        let crack_single = CrackFrontSpec {
            set: "front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: None,
            rings: Some(2),
            ring_start: Some(1),
            interaction_integral: Some(false),
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };
        let sol_single = run_native_fracture(&session.model, "Load", Some(&crack_single), None, &Limits::default()).unwrap();
        assert!(!sol_single.fracture.is_empty());
        assert!(
            sol_single.fracture.iter().all(|d| d.j_mean.abs() > fracture_engine::MIN_J_DENOM),
            "expected nonzero J so None spread comes strictly from single-ring summary"
        );
        assert!(sol_single.fracture.iter().all(|d| d.ring_spread.is_none()), "single-ring summary must not emit numeric ring_spread");
        let single_warnings: Vec<_> = sol_single.warnings.iter().filter(|w| w.contains("ring_spread is unavailable")).collect();
        assert_eq!(single_warnings.len(), 1, "expected exactly 1 deduplicated single-ring warning, got {:?}", sol_single.warnings);
        let json_val = serde_json::to_value(&sol_single.fracture[0]).unwrap();
        assert!(json_val.get("ring_spread").is_some_and(serde_json::Value::is_null), "expected explicit JSON null: {json_val}");

        // Direct map_step_result checks for multi-ring normal spread vs multi-ring zero-J spread.
        let prep = prepare_domain(&session.model, &resolved, step, &crack_single, KinematicsMode::SmallStrain).unwrap();
        let triad = LocalTriad::from_normal_and_tangent([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]).unwrap();
        let ring = |r: usize, j: f64| RingJTerms {
            ring: r,
            j_mech: j,
            j_therm: 0.0,
            j_init_or_j7_j8: 0.0,
            j_face: 0.0,
            j_total: j,
            a_q: 1.0,
            symmetry_factor: 1.0,
        };

        // Multi-ring normal: ring_spread == Some(pct / 100.0) and NO warning.
        let step_ok = FractureStepResult {
            schema_version: RESULT_SCHEMA_VERSION,
            step_index: 0,
            increment: 1,
            load_factor: 1.0,
            kinematics_mode: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            summary_ring_range: (2, 3),
            stations: vec![StationResult {
                station_index: 0,
                front_node: prep.front_nodes[0],
                coords: [0.0; 3],
                arc_length: 0.0,
                triad,
                kappa: 0.0,
                e33: 0.0,
                rings: vec![ring(1, 50.0), ring(2, 100.0), ring(3, 104.0)],
                j_mean: 102.0,
                k_j: 0.0,
                ring_spread_pct: Some(100.0 * 4.0 / 102.0),
                interaction: InteractionOutcome::NotRequested,
            }],
        };
        let mut out_ok = Vec::new();
        let mut warn_ok = Vec::new();
        let mut warned_inapp = BTreeSet::new();
        let mut warned_sr = false;
        map_step_result(&step_ok, &prep, CrackFunctionType::Pointwise, None, &mut out_ok, &mut warn_ok, &mut warned_inapp, &mut warned_sr);
        assert!(warn_ok.is_empty(), "unexpected warning for multi-ring summary: {warn_ok:?}");
        assert!(!warned_sr);
        assert!((out_ok[0].ring_spread.expect("multi-ring spread") - (4.0 / 102.0)).abs() < 1e-12);

        // Multi-ring zero-J: ring_spread == None AND NO single-ring warning.
        let step_zero = FractureStepResult {
            schema_version: RESULT_SCHEMA_VERSION,
            step_index: 0,
            increment: 1,
            load_factor: 1.0,
            kinematics_mode: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            summary_ring_range: (2, 3),
            stations: vec![StationResult {
                station_index: 0,
                front_node: prep.front_nodes[0],
                coords: [0.0; 3],
                arc_length: 0.0,
                triad,
                kappa: 0.0,
                e33: 0.0,
                rings: vec![ring(1, 0.0), ring(2, 0.0), ring(3, 0.0)],
                j_mean: 0.0,
                k_j: 0.0,
                ring_spread_pct: None,
                interaction: InteractionOutcome::NotRequested,
            }],
        };
        let mut out_zero = Vec::new();
        let mut warn_zero = Vec::new();
        let mut warned_inapp_z = BTreeSet::new();
        let mut warned_sr_z = false;
        map_step_result(&step_zero, &prep, CrackFunctionType::Pointwise, None, &mut out_zero, &mut warn_zero, &mut warned_inapp_z, &mut warned_sr_z);
        assert_eq!(out_zero[0].ring_spread, None);
        assert!(warn_zero.is_empty(), "zero-J multi-ring summary must not emit single-ring warning: {warn_zero:?}");
        assert!(!warned_sr_z);
    }
}
