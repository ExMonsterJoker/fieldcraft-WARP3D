//! Native pure-Rust 3D fracture-mechanics runner backed by `fracture_engine`.
//!
//! Runs `fieldcraft_solver::solve_static` (with a lazy `StaticSnapshot` over
//! `PreparedDomain::halo_elements()`) for linear `Static` steps or
//! `fieldcraft_solver::solve_nonlinear_chain_with` for `NonlinearStatic` steps,
//! evaluating `PreparedDomain::evaluate_all` / `evaluate_j` on converged increments
//! and mapping `FractureStepResult` into [`NativeFractureSolution`].

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_fem::element::{Formulation, Solid};
use fieldcraft_fem::material::{Elasticity, elasticity};
use fieldcraft_fem::snapshot::{GaussPointData, GaussPointSnapshot};
use fieldcraft_model::{BoundaryCondition, ElementKind, InitialField, Load, Model, Procedure, Resolved, SectionKind, Step, Target};
use fieldcraft_solver::{Limits, NonlinearOptions, StaticResult, solve_nonlinear_chain_with, solve_static};
use fracture_engine::{
    AdvanceHint, CrackFrontSpec, CrackFunctionType, DEFAULT_ELASTIC_DOMAIN_RINGS, DEFAULT_EPFM_DOMAIN_RINGS, DomainConfig, DomainIntegralResult,
    FieldCraftContext, FractureError, FractureStepResult, FrontOrder, FrontQOrder, InteractionOutcome, InteractionStressState, KinematicsMode,
    MAX_RINGS_PER_DOMAIN, MechanicalOnlyReason, PlaneConstraint, PointwiseStyle, PreparedDomain, QProfile, ResidualFormulation, RingIntegral,
    StepMetadata, SymmetryPlane, order_crack_front, resolve_crack_normal_and_symmetry,
};

use crate::{EngineError, Result, Session};

const STEP1_ELASTIC_PEEQ_TOL: f64 = 1.0e-12; // unit-factors: dimensionless plastic strain zero threshold
const MIN_J_DENOM: f64 = 1.0e-12; // unit-factors: denominator floor for path-independence ring spread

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
    pub warnings: Vec<String>,
}

/// Single source of truth for whether `session` (and optional `step`) is eligible for
/// native pure-Rust fracture evaluation (only `Hex8`/`Hex20` elements, no thermal
/// fields/loads/BCs, and no active `imperfection` in the `continues_from` chain).
pub fn native_fracture_eligible(session: &Session, step: Option<&str>) -> bool {
    let model = &session.model;
    if model.elements().values().any(|e| !matches!(e.kind, ElementKind::Hex8 | ElementKind::Hex20)) {
        return false;
    }
    if model.initial_fields().values().any(|f| matches!(f, InitialField::Temperature { .. })) {
        return false;
    }
    let step_eligible = |st: &Step| -> bool {
        matches!(st.procedure, Procedure::Static {} | Procedure::NonlinearStatic(_))
            && !step_has_thermal(model, st)
            && !(matches!(st.procedure, Procedure::NonlinearStatic(_)) && chain_has_imperfection(model, &st.name))
    };
    match step {
        Some(name) => model.step(name).is_some_and(step_eligible),
        None => {
            let mut candidates =
                model.steps().iter().filter(|st| matches!(st.procedure, Procedure::Static {} | Procedure::NonlinearStatic(_))).peekable();
            if candidates.peek().is_none() { model.steps().is_empty() } else { candidates.all(step_eligible) }
        }
    }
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

/// Solve `step` using FieldCraft's native static/nonlinear solver and `fracture_engine` domain integrals.
pub fn run_native_fracture(
    model: &Model,
    step: &str,
    crack: Option<&CrackFrontSpec>,
    predecessor: Option<&StaticResult>,
    limits: &Limits,
) -> Result<NativeFractureSolution> {
    if model.initial_fields().values().any(|f| matches!(f, InitialField::Temperature { .. })) {
        return Err(EngineError::Params(thermal_unsupported_message("InitialField::Temperature")));
    }
    let orig_step = model.step(step).ok_or_else(|| EngineError::Params(format!("step `{step}` does not exist")))?;

    if step_has_thermal(model, orig_step) {
        return Err(EngineError::Params(thermal_unsupported_message("thermal loads or boundary conditions")));
    }
    if matches!(orig_step.procedure, Procedure::NonlinearStatic(_)) && chain_has_imperfection(model, step) {
        return Err(EngineError::Params(
            "native fracture does not support `imperfection` in a `NonlinearStatic` step or its `continues_from` chain".into(),
        ));
    }
    let resolved = model.resolve()?;

    match &orig_step.procedure {
        Procedure::Static {} => run_static_fracture(model, &resolved, orig_step, crack, limits),
        Procedure::NonlinearStatic(nl) => {
            let kinematics = if nl.nonlinear_geometry { KinematicsMode::FiniteStrain } else { KinematicsMode::SmallStrain };
            let final_target_lambda = nl.load_path.as_ref().and_then(|p| p.last().map(|pt| pt[1])).unwrap_or(1.0);
            let is_chained = nl.continues_from.is_some();
            run_nonlinear_fracture(model, &resolved, orig_step, crack, predecessor, limits, kinematics, final_target_lambda, is_chained)
        }
        other => Err(EngineError::Params(format!(
            "native fracture only supports Static and NonlinearStatic steps, got `{}` ({})",
            orig_step.name,
            other.name()
        ))),
    }
}

fn run_static_fracture(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    crack: Option<&CrackFrontSpec>,
    limits: &Limits,
) -> Result<NativeFractureSolution> {
    let mut prepared =
        if let Some(spec) = crack { Some(prepare_domain(model, resolved, step, spec, KinematicsMode::SmallStrain, false)?) } else { None };

    let static_result = solve_static(model, Some(&step.name), limits)?;
    let mut fracture: Vec<DomainIntegralResult> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut warned_inapplicable: BTreeSet<MechanicalOnlyReason> = BTreeSet::new();

    if let (Some(spec), Some(prep)) = (crack, prepared.as_mut()) {
        let halo = prep.domain.halo_elements();
        let elem_props = collect_halo_element_props(model, resolved, halo)?;
        let nodal_initial_stress = if prep.has_initial_stress {
            let (_, stress_map) = model.initial_state()?;
            stress_map
        } else {
            BTreeMap::new()
        };

        if prep.has_initial_stress {
            let snap0 = StaticSnapshot::new(model, 0, 0.0, None, &elem_props, &nodal_initial_stress);
            let baseline = prep.domain.capture_baseline(&snap0).map_err(fracture_to_engine)?;
            prep.domain = prep
                .domain
                .with_residual(ResidualFormulation::InitialStateJ7J8 { baseline: Some(baseline), omit_j7_j8_front_elems: false })
                .map_err(fracture_to_engine)?;
        }

        let snap1 = StaticSnapshot::new(model, 1, 1.0, Some(&static_result), &elem_props, &nodal_initial_stress);
        let meta = StepMetadata { step_index: 0 };
        let interaction_requested = spec.interaction_integral.unwrap_or(false);
        let interaction_stress_state = Some(spec.interaction_stress_state.unwrap_or_default());
        let step_res = if interaction_requested { prep.domain.evaluate_all(&snap1, meta) } else { prep.domain.evaluate_j(&snap1, meta) }
            .map_err(fracture_to_engine)?;

        map_step_result(&step_res, prep, spec.function_type, interaction_stress_state, &mut fracture, &mut warnings, &mut warned_inapplicable);
    }

    Ok(NativeFractureSolution {
        static_result,
        ancestor_results: Vec::new(),
        fracture,
        step_numbers: vec![1],
        domains_truncated: false,
        step1_is_elastic: Some(true),
        warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_nonlinear_fracture(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    crack: Option<&CrackFrontSpec>,
    predecessor: Option<&StaticResult>,
    limits: &Limits,
    kinematics: KinematicsMode,
    final_target_lambda: f64,
    is_chained: bool,
) -> Result<NativeFractureSolution> {
    let mut prepared = if let Some(spec) = crack { Some(prepare_domain(model, resolved, step, spec, kinematics, true)?) } else { None };

    let interaction_requested = crack.and_then(|c| c.interaction_integral).unwrap_or(false);
    let interaction_stress_state = crack.map(|c| c.interaction_stress_state.unwrap_or_default());
    let every_step = crack.and_then(|c| c.every_step).unwrap_or(false);
    let increment_interval = crack.and_then(|c| c.increment_interval);
    let function_type = crack.map_or(CrackFunctionType::Pointwise, |c| c.function_type);

    let mut step_numbers: Vec<usize> = Vec::new();
    let mut fracture: Vec<DomainIntegralResult> = Vec::new();
    let mut step1_is_elastic: Option<bool> = None;
    let mut warnings: Vec<String> = Vec::new();
    let mut warned_inapplicable: BTreeSet<MechanicalOnlyReason> = BTreeSet::new();
    let mut observer_err: Option<EngineError> = None;

    let mut observer = |snap: &dyn GaussPointSnapshot| -> fieldcraft_solver::Result<()> {
        let inc = snap.increment();
        if inc == 0 {
            if let Some(prep) = prepared.as_mut()
                && prep.has_initial_stress
            {
                let baseline = match prep.domain.capture_baseline(snap) {
                    Ok(b) => b,
                    Err(e) => {
                        observer_err = Some(fracture_to_engine(e));
                        return Err(fieldcraft_solver::Error::Internal("fracture_engine baseline capture failed".into()));
                    }
                };
                prep.domain = match prep
                    .domain
                    .with_residual(ResidualFormulation::InitialStateJ7J8 { baseline: Some(baseline), omit_j7_j8_front_elems: false })
                {
                    Ok(d) => d,
                    Err(e) => {
                        observer_err = Some(fracture_to_engine(e));
                        return Err(fieldcraft_solver::Error::Internal("fracture_engine residual update failed".into()));
                    }
                };
            }
            return Ok(());
        }
        step_numbers.push(inc);

        if inc == 1 && !is_chained {
            let mut max_peeq = 0.0_f64;
            for &eid in model.elements().keys() {
                let gps = snap.element_gauss_points(eid).map_err(fieldcraft_solver::Error::Fem)?;
                for gp in gps {
                    max_peeq = max_peeq.max(gp.plastic_strain.abs());
                }
            }
            step1_is_elastic = Some(max_peeq <= STEP1_ELASTIC_PEEQ_TOL);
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

        map_step_result(&step_res, prep, function_type, interaction_stress_state, &mut fracture, &mut warnings, &mut warned_inapplicable);
        Ok(())
    };

    let solve_res =
        solve_nonlinear_chain_with(model, Some(&step.name), limits, predecessor, NonlinearOptions { initial: None, observer: Some(&mut observer) });

    if let Some(err) = observer_err {
        return Err(err);
    }

    let mut chain = solve_res?;
    let static_result =
        chain.pop().ok_or_else(|| EngineError::Internal { command: "native_fracture".into(), message: "empty nonlinear chain".into() })?;

    Ok(NativeFractureSolution {
        static_result,
        ancestor_results: chain,
        fracture,
        step_numbers,
        domains_truncated: false,
        step1_is_elastic: if is_chained { None } else { step1_is_elastic },
        warnings,
    })
}

struct StaticSnapshot<'a> {
    model: &'a Model,
    increment: usize,
    load_factor: f64,
    disp_by_node: BTreeMap<u32, [f64; 3]>,
    elem_props: &'a BTreeMap<u32, (Formulation, Elasticity)>,
    nodal_initial_stress: &'a BTreeMap<u32, [f64; 6]>,
}

impl<'a> StaticSnapshot<'a> {
    fn new(
        model: &'a Model,
        increment: usize,
        load_factor: f64,
        static_result: Option<&StaticResult>,
        elem_props: &'a BTreeMap<u32, (Formulation, Elasticity)>,
        nodal_initial_stress: &'a BTreeMap<u32, [f64; 6]>,
    ) -> Self {
        let disp_by_node = match static_result {
            Some(sr) => sr.nodes.iter().copied().zip(sr.displacement.iter().copied()).collect(),
            None => BTreeMap::new(),
        };
        Self { model, increment, load_factor, disp_by_node, elem_props, nodal_initial_stress }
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
        let (formulation, d) = self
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

        let solid = Solid::new(elem.kind, &xyz, *formulation)?;
        if self.nodal_initial_stress.is_empty() {
            solid.linear_snapshot(d, &u, None, None, None)
        } else {
            let nodal_sigma0: Vec<[f64; 6]> = elem.nodes.iter().map(|nid| self.nodal_initial_stress.get(nid).copied().unwrap_or([0.0; 6])).collect();
            let pts_sigma0 = solid.nodal_initial_to_points(&nodal_sigma0)?;
            solid.linear_snapshot(d, &u, None, Some(&pts_sigma0), None)
        }
    }

    fn node_displacement(&self, node_label: u32) -> Option<[f64; 3]> {
        if self.increment == 0 { self.model.node(node_label).map(|_| [0.0; 3]) } else { self.disp_by_node.get(&node_label).copied() }
    }
}

fn collect_halo_element_props(model: &Model, resolved: &Resolved, halo: &[u32]) -> Result<BTreeMap<u32, (Formulation, Elasticity)>> {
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
        for &eid in &rset.elements {
            if !halo_set.contains(&eid) {
                continue;
            }
            let elem = model.element(eid).ok_or_else(|| EngineError::Params(format!("element {eid} is missing")))?;
            let form = Formulation::from_section(elem.kind, &section.formulation).map_err(|e| EngineError::Params(format!("element {eid}: {e}")))?;
            props.insert(eid, (form, d));
        }
    }
    Ok(props)
}

struct PreparedNativeDomain {
    domain: PreparedDomain,
    ordered_corners: Vec<u32>,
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
    is_nonlinear: bool,
) -> Result<PreparedNativeDomain> {
    if spec.interaction_stress_state.is_some() && spec.interaction_integral != Some(true) {
        return Err(EngineError::Params("crack front `interaction_stress_state` requires `interaction_integral: true`".into()));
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

    let max_ring = match spec.rings {
        Some(r) => r,
        None if is_nonlinear => {
            if topological_ring_depth(model, &ordered.corners, DEFAULT_EPFM_DOMAIN_RINGS.1) >= DEFAULT_EPFM_DOMAIN_RINGS.1 {
                DEFAULT_EPFM_DOMAIN_RINGS.1
            } else {
                DEFAULT_ELASTIC_DOMAIN_RINGS.1
            }
        }
        None => DEFAULT_ELASTIC_DOMAIN_RINGS.1,
    };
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

    let hints = infer_advance_hints(model, resolved, step, &ordered.corners, &front_nodes, ordered.is_closed, normal)?;
    let advance_hint = match q_profile {
        QProfile::UniformFrontAdvance => AdvanceHint::Direction(hints.first().copied().unwrap_or([1.0, 0.0, 0.0])),
        QProfile::PointwiseStation { .. } => AdvanceHint::PerStation(hints),
    };

    let has_initial_stress = model.initial_fields().values().any(|f| matches!(f, InitialField::Stress { .. }))
        && fieldcraft_model::initial::left_out(model, step).is_none();

    let front_normal_sym = detect_front_normal_symmetry(model, resolved, step, &ordered.corners, ordered.is_closed, normal);
    let symmetry = resolve_symmetry_plane(symmetric, front_normal_sym);

    let crack_face_loads = detect_crack_face_loads(model, resolved, step, &ordered.corners, normal);
    let crack_face_refs: Vec<&str> = crack_face_loads.iter().map(String::as_str).collect();
    let ctx = FieldCraftContext::from_model(model, &step.name, &crack_face_refs, has_initial_stress).map_err(fracture_to_engine)?;

    let residual = if has_initial_stress {
        ResidualFormulation::InitialStateJ7J8 { baseline: None, omit_j7_j8_front_elems: false }
    } else {
        ResidualFormulation::None
    };

    let config = DomainConfig {
        front_nodes,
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
        include_j_therm: false,
        ..DomainConfig::default()
    };

    let domain = PreparedDomain::new(&ctx, config).map_err(fracture_to_engine)?;
    let young = domain.young();
    let poisson = domain.poisson();
    Ok(PreparedNativeDomain { domain, ordered_corners: ordered.corners, young, poisson, has_initial_stress })
}

fn topological_ring_depth(model: &Model, front_nodes: &[u32], max_depth: usize) -> usize {
    if front_nodes.is_empty() || max_depth == 0 {
        return 0;
    }
    let mut visited_nodes: BTreeSet<u32> = front_nodes.iter().copied().collect();
    let elems: Vec<&fieldcraft_model::Element> = model.elements().values().collect();
    let mut visited_elems = vec![false; elems.len()];
    for depth in 1..=max_depth {
        let mut next_nodes = BTreeSet::new();
        for (idx, elem) in elems.iter().enumerate() {
            if visited_elems.get(idx).copied().unwrap_or(true) {
                continue;
            }
            if elem.nodes.iter().any(|n| visited_nodes.contains(n)) {
                if let Some(slot) = visited_elems.get_mut(idx) {
                    *slot = true;
                }
                for &n in &elem.nodes {
                    if !visited_nodes.contains(&n) {
                        next_nodes.insert(n);
                    }
                }
            }
        }
        if next_nodes.is_empty() {
            return depth - 1;
        }
        visited_nodes.extend(next_nodes);
    }
    max_depth
}

fn infer_advance_hints(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    corners: &[u32],
    all_front: &[u32],
    is_closed: bool,
    normal: [f64; 3],
) -> Result<Vec<[f64; 3]>> {
    let front_set: BTreeSet<u32> = all_front.iter().copied().collect();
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

fn detect_crack_face_loads(model: &Model, resolved: &Resolved, step: &Step, corners: &[u32], normal: [f64; 3]) -> Vec<String> {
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
        if rset.faces.is_empty() {
            continue;
        }
        let on_plane = rset.faces.iter().all(|ef| {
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

fn map_step_result(
    step_res: &FractureStepResult,
    prep: &PreparedNativeDomain,
    function_type: CrackFunctionType,
    stress_state: Option<InteractionStressState>,
    out: &mut Vec<DomainIntegralResult>,
    warnings: &mut Vec<String>,
    warned_inapplicable: &mut BTreeSet<MechanicalOnlyReason>,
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
        let summary_vals: Vec<f64> = st.rings.iter().filter(|r| r.ring >= r_lo && r.ring <= r_hi).map(|r| r.j_total).collect();
        let vals = if summary_vals.is_empty() { st.rings.iter().map(|r| r.j_total).collect::<Vec<_>>() } else { summary_vals };
        let j_min = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let j_max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (j_min, j_max) = if j_min.is_finite() && j_max.is_finite() { (j_min, j_max) } else { (st.j_mean, st.j_mean) };

        let ring_spread = st.ring_spread_pct.map(|pct| pct / 100.0).unwrap_or_else(|| (j_max - j_min).abs() / st.j_mean.abs().max(MIN_J_DENOM));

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

fn step_has_thermal(model: &Model, step: &Step) -> bool {
    step.loads.iter().any(|name| model.load(name).is_some_and(|l| matches!(l, Load::Temperature { .. }) || l.is_thermal()))
        || step.boundary_conditions.iter().any(|name| model.boundary_condition(name).is_some_and(BoundaryCondition::is_thermal))
}

fn chain_has_imperfection(model: &Model, start_step: &str) -> bool {
    let mut cursor = Some(start_step);
    let max_hops = model.steps().len();
    for _ in 0..=max_hops {
        let Some(name) = cursor else {
            return false;
        };
        let Some(step) = model.step(name) else {
            return false;
        };
        let Procedure::NonlinearStatic(nl) = &step.procedure else {
            return false;
        };
        if nl.imperfection.is_some() {
            return true;
        }
        cursor = nl.continues_from.as_deref();
    }
    false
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
        assert!(!step_has_thermal(&model, s_mech_ref));

        s_mech.loads.insert("t_load".into());
        assert!(step_has_thermal(&model, &s_mech));

        let mut s_flux = Step::new("Flux", Procedure::Static {});
        s_flux.loads.insert("flux".into());
        assert!(step_has_thermal(&model, &s_flux));

        let mut s_bc = Step::new("Tbc", Procedure::Static {});
        s_bc.boundary_conditions.insert("t_bc".into());
        assert!(step_has_thermal(&model, &s_bc));
    }

    #[test]
    fn rejects_initial_temperature_and_thermal_step_and_imperfection_chain() {
        let mut model = Model::default();
        model.set_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.set_initial_field("t0", InitialField::Temperature { values: BTreeMap::from([(1, 20.0)]), source: String::new() }).unwrap();
        let err = run_native_fracture(&model, "Load", None, None, &Limits::default()).unwrap_err();
        assert!(matches!(err, EngineError::Params(_)));

        let mut model2 = Model::default();
        model2.set_node(1, [0.0, 0.0, 0.0]).unwrap();
        model2.add_set("all", Set { nodes: vec![1], ..Set::default() }).unwrap();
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
        let detected = detect_crack_face_loads(&model, &resolved, step_ref, &[2, 3], [0.0, 1.0, 0.0]);
        assert_eq!(detected, vec!["crack_p".to_string()]);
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

        session.model.add_step(Step::new("Mech", Procedure::Static {}), None).unwrap();
        assert!(native_fracture_eligible(&session, None));

        // Multi-step model with `step: None`: an ineligible step makes `None` ineligible, while naming `"Mech"` stays eligible.
        let mut therm_step = Step::new("Therm", Procedure::Static {});
        therm_step.loads.insert("t_load".into());
        session.model.add_step(therm_step, None).unwrap();
        assert!(!native_fracture_eligible(&session, None));
        assert!(native_fracture_eligible(&session, Some("Mech")));
        assert!(!native_fracture_eligible(&session, Some("Therm")));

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
}
