//! Stateless `PreparedDomain` driver and physical guards (`didriv.f`).

use std::collections::{BTreeMap, BTreeSet};

use fem::snapshot::GaussPointSnapshot;
use serde::{Deserialize, Serialize};

use crate::assemble::{
    assemble_station_interaction, assemble_station_j, effective_modulus, symmetry_factor,
};
use crate::domain::extrap::{
    extrapolate_scalar_halo, extrapolate_small_strain_halo, extrapolate_voigt6_halo,
};
use crate::domain::face_j::evaluate_small_strain_j_face_bar;
use crate::domain::j_integral::{
    J7J8Inputs, evaluate_finite_strain_j_mech_bar, evaluate_small_strain_j_volume_bar,
};
use crate::domain::q_field::{FrontQOrder, PointwiseStyle, QProfile, front_nodal_q_values};
use crate::domain::rings::{
    RingPlan, StationKind, expand_pointwise_rings, expand_uniform_rings,
};
use crate::frame::curvature::{
    CurvatureFit, CurvatureMode, compute_e33, fit_station_curvature,
};
use crate::frame::front::{CrackFront, DEFAULT_BOX_TOL_RELAT, FrontOrder, SymmetryPlane};
use crate::frame::front_area::compute_front_q_area;
use crate::frame::triad::{AdvanceHint, LocalTriad, compute_station_tangent};
use crate::interaction::m_integral::evaluate_interaction_bar;
use crate::result::{
    FractureStepResult, InteractionOutcome, KinematicsMode, PlaneConstraint,
    RESULT_SCHEMA_VERSION, StationResult, StepMetadata,
};
use crate::snapshot::baseline::InitialStateBaseline;
use crate::snapshot::context::{DomainSubsetCache, FractureContext, TractionSpec};
use crate::{FiniteStrainConflict, FractureError, MechanicalOnlyDiagnostic, Result};

/// Mutually exclusive residual-stress formulation for domain `J` (`dielem_a.f`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualFormulation {
    None,
    /// WARP3D `J6` / Lei et al. (2000) explicit eigenstrain gradient.
    EigenstrainGradient {
        include_j_init: bool,
    },
    /// WARP3D Appendix K `J7 + J8` for Step-0 `InitialFields::stress`.
    InitialStateJ7J8 {
        baseline: Option<InitialStateBaseline>,
        omit_j7_j8_front_elems: bool,
    },
}

/// Configuration for [`PreparedDomain::new`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainConfig {
    pub front_nodes: Vec<u32>,
    pub closed_loop: bool,
    pub front_order: FrontOrder,
    pub crack_plane_normal: [f64; 3],
    pub advance_hint: AdvanceHint,
    pub tangent_override: Option<BTreeMap<usize, [f64; 3]>>,
    pub curvature_mode: CurvatureMode,
    pub q_profile: QProfile,
    pub min_ring: usize,
    pub max_ring: usize,
    pub summary_ring_range: (usize, usize),
    pub symmetry: SymmetryPlane,
    pub kinematics: KinematicsMode,
    pub plane_constraint: PlaneConstraint,
    pub residual: ResidualFormulation,
    pub include_j_therm: bool,
    pub box_tol_relat: f64,
}

impl Default for DomainConfig {
    fn default() -> Self {
        Self {
            front_nodes: Vec::new(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            tangent_override: None,
            curvature_mode: CurvatureMode::Auto,
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 5,
            summary_ring_range: (2, 5),
            symmetry: SymmetryPlane::None,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            residual: ResidualFormulation::None,
            include_j_therm: true,
            box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        }
    }
}

#[derive(Debug, Clone)]
struct PreparedStation {
    station_index: usize,
    front_node: u32,
    coords: [f64; 3],
    arc_length: f64,
    triad: LocalTriad,
    curvature: CurvatureFit,
    active_segments: Vec<usize>,
    front_local_segments: Vec<([f64; 3], [f64; 3])>,
    ring_plans: Vec<RingPlan>,
    ring1_elements: BTreeSet<u32>,
    a_qs: Vec<f64>,
    front_q_order: FrontQOrder,
}

/// Immutable precomputed crack-front topology, frames, rings, and `q`-fields (`didriv.f`).
#[derive(Debug, Clone)]
pub struct PreparedDomain {
    ctx: FractureContext,
    config: DomainConfig,
    front: CrackFront,
    stations: Vec<PreparedStation>,
    halo_elements: Vec<u32>,
    front_elements: BTreeSet<u32>,
    crack_faces_by_elem: BTreeMap<u32, Vec<usize>>,
    young: f64,
    poisson: f64,
}

impl PreparedDomain {
    /// Validate `ctx` and `config`, enforce static physical guards, and precompute
    /// `Ring 1..=N+1`, local triads, curvature, `q`-fields, and `A_q`.
    pub fn new(ctx: &FractureContext, config: DomainConfig) -> Result<Self> {
        ctx.validate()?;

        if config.max_ring < 2 {
            return Err(FractureError::InsufficientRings {
                requested: config.max_ring,
                minimum: 2,
            });
        }
        if config.min_ring < 1 || config.min_ring > config.max_ring {
            return Err(FractureError::InvalidInput(format!(
                "invalid ring range {}..={}",
                config.min_ring, config.max_ring
            )));
        }
        if config.summary_ring_range.0 < config.min_ring
            || config.summary_ring_range.1 > config.max_ring
            || config.summary_ring_range.0 > config.summary_ring_range.1
        {
            return Err(FractureError::InvalidInput(format!(
                "summary_ring_range {:?} outside {}..={}",
                config.summary_ring_range, config.min_ring, config.max_ring
            )));
        }

        // Static FiniteStrain exclusions
        if config.kinematics == KinematicsMode::FiniteStrain {
            if !ctx.crack_faces.is_empty() {
                return Err(FractureError::UnsupportedFiniteStrainCombination(
                    FiniteStrainConflict::CrackFaceTractions,
                ));
            }
            match config.residual {
                ResidualFormulation::EigenstrainGradient { .. } => {
                    return Err(FractureError::UnsupportedFiniteStrainCombination(
                        FiniteStrainConflict::EigenstrainGradient,
                    ));
                }
                ResidualFormulation::InitialStateJ7J8 { .. } => {
                    return Err(FractureError::UnsupportedFiniteStrainCombination(
                        FiniteStrainConflict::InitialStateJ7J8,
                    ));
                }
                ResidualFormulation::None => {}
            }
        }

        let front = CrackFront::build(
            ctx,
            config.front_nodes.clone(),
            config.closed_loop,
            config.front_order,
            config.crack_plane_normal,
            config.symmetry,
            config.box_tol_relat,
        )?;

        let node_to_elems = ctx.node_to_elements();
        let mut halo_set = BTreeSet::new();
        let mut stations = Vec::new();

        match config.q_profile {
            QProfile::UniformFrontAdvance => {
                if !front.is_collinear(ctx, 1.0e-4)? {
                    return Err(FractureError::DegenerateFront(
                        "QProfile::UniformFrontAdvance (Type 4) requires a straight, open collinear crack front"
                            .to_string(),
                    ));
                }
                let origin = ctx.node_coords(front.front_nodes[0])?;
                let p_last = ctx.node_coords(front.front_nodes[front.front_nodes.len() - 1])?;
                let t_raw = if let Some(overrides) = &config.tangent_override
                    && let Some(&t) = overrides.get(&0)
                {
                    t
                } else {
                    fem::frame::sub(p_last, origin)
                };
                let hint_vec = config.advance_hint.resolve_for_station(0, origin)?;
                let triad = LocalTriad::from_normal_and_tangent(
                    origin,
                    config.crack_plane_normal,
                    t_raw,
                    hint_vec,
                )?;

                let (ring_plans, halo) =
                    expand_uniform_rings(&node_to_elems, ctx, &front, config.max_ring);
                halo_set.extend(halo);

                let ring1_elements: BTreeSet<u32> = ring_plans[0].elements.iter().copied().collect();
                let mut a_qs = Vec::with_capacity(ring_plans.len());
                for plan in &ring_plans {
                    let fq = front_nodal_q_values(&front, plan, FrontQOrder::Linear);
                    a_qs.push(compute_front_q_area(ctx, &front, &fq)?);
                }

                let active_segments: Vec<usize> = (0..front.segment_count()).collect();
                let front_local_segments =
                    build_front_local_segments(ctx, &front, &active_segments, &triad)?;
                stations.push(PreparedStation {
                    station_index: 0,
                    front_node: front.front_nodes[0],
                    coords: origin,
                    arc_length: 0.0,
                    triad,
                    curvature: CurvatureFit::Straight,
                    active_segments,
                    front_local_segments,
                    ring_plans,
                    ring1_elements,
                    a_qs,
                    front_q_order: FrontQOrder::Linear,
                });
            }
            QProfile::PointwiseStation {
                style,
                order,
                include_midside_stations,
            } => {
                if include_midside_stations {
                    return Err(FractureError::InvalidInput(
                        "QProfile::PointwiseStation with include_midside_stations = true is not supported"
                            .to_string(),
                    ));
                }
                let corners = front.corner_indices();
                let n_corners = corners.len();
                let target_corners: Vec<usize> = match style {
                    PointwiseStyle::Auto => (0..n_corners).collect(),
                    PointwiseStyle::SingleStation(idx) => {
                        if idx >= n_corners {
                            return Err(FractureError::InvalidInput(format!(
                                "PointwiseStyle::SingleStation({idx}) out of range (n_corners={n_corners})"
                            )));
                        }
                        vec![idx]
                    }
                };

                for c_pos in target_corners {
                    let front_idx = corners[c_pos];
                    let front_node = front.front_nodes[front_idx];
                    let origin = ctx.node_coords(front_node)?;
                    let t_raw = compute_station_tangent(
                        &front,
                        ctx,
                        front_idx,
                        config.tangent_override.as_ref(),
                    )?;
                    let hint_vec = config.advance_hint.resolve_for_station(c_pos, origin)?;
                    let triad = LocalTriad::from_normal_and_tangent(
                        origin,
                        config.crack_plane_normal,
                        t_raw,
                        hint_vec,
                    )?;

                    let (kind, left_idx, right_idx) = if front.closed_loop {
                        let prev_c = if c_pos == 0 { n_corners - 1 } else { c_pos - 1 };
                        let next_c = (c_pos + 1) % n_corners;
                        (
                            StationKind::PointwiseType2,
                            Some(corners[prev_c]),
                            Some(corners[next_c]),
                        )
                    } else if c_pos == 0 {
                        (StationKind::PointwiseType1, None, Some(corners[1]))
                    } else if c_pos + 1 == n_corners {
                        (
                            StationKind::PointwiseType3,
                            Some(corners[c_pos - 1]),
                            None,
                        )
                    } else {
                        (
                            StationKind::PointwiseType2,
                            Some(corners[c_pos - 1]),
                            Some(corners[c_pos + 1]),
                        )
                    };

                    let (ring_plans, halo) = expand_pointwise_rings(
                        &node_to_elems,
                        ctx,
                        &front,
                        kind,
                        left_idx,
                        front_idx,
                        right_idx,
                        config.max_ring,
                    );
                    halo_set.extend(halo);

                    let ring1_elements: BTreeSet<u32> =
                        ring_plans[0].elements.iter().copied().collect();
                    let mut a_qs = Vec::with_capacity(ring_plans.len());
                    for plan in &ring_plans {
                        let fq = front_nodal_q_values(&front, plan, order);
                        a_qs.push(compute_front_q_area(ctx, &front, &fq)?);
                    }

                    // Curvature fit from neighboring front nodes
                    let cur_indices = collect_curvature_indices(&front, front_idx);
                    let mut local_xz = Vec::with_capacity(cur_indices.len());
                    for idx in cur_indices {
                        let p_loc = triad.point_to_local(ctx.node_coords(front.front_nodes[idx])?);
                        local_xz.push([p_loc[0], p_loc[2]]);
                    }
                    let seg_len = front.total_length / (front.segment_count().max(1) as f64);
                    let curvature =
                        fit_station_curvature(&local_xz, seg_len, config.curvature_mode);

                    let active_segments = station_active_segments(&front, c_pos, n_corners);
                    let front_local_segments =
                        build_front_local_segments(ctx, &front, &active_segments, &triad)?;

                    stations.push(PreparedStation {
                        station_index: c_pos,
                        front_node,
                        coords: origin,
                        arc_length: front.arc_lengths[front_idx],
                        triad,
                        curvature,
                        active_segments,
                        front_local_segments,
                        ring_plans,
                        ring1_elements,
                        a_qs,
                        front_q_order: order,
                    });
                }
            }
        }

        let halo_elements: Vec<u32> = halo_set.into_iter().collect();
        let (young, poisson) = verify_homogeneous_domain(ctx, &halo_elements)?;

        let mut front_elements = BTreeSet::new();
        for &n in &front.all_front_nodes {
            if let Some(elems) = node_to_elems.get(&n) {
                front_elements.extend(elems.iter().copied());
            }
        }

        let mut crack_faces_by_elem: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (idx, cf) in ctx.crack_faces.iter().enumerate() {
            crack_faces_by_elem.entry(cf.elem_label).or_default().push(idx);
        }
        for indices in crack_faces_by_elem.values_mut() {
            indices.sort_by_key(|&idx| (ctx.crack_faces[idx].face_idx, idx));
        }

        Ok(Self {
            ctx: ctx.clone(),
            config,
            front,
            stations,
            halo_elements,
            front_elements,
            crack_faces_by_elem,
            young,
            poisson,
        })
    }

    /// Evaluate domain `J`-integrals at the converged snapshot `snap`.
    pub fn evaluate_j(
        &self,
        snap: &dyn GaussPointSnapshot,
        meta: StepMetadata,
    ) -> Result<FractureStepResult> {
        let cache = DomainSubsetCache::populate(&self.ctx, &self.halo_elements, snap)?;
        self.evaluate_j_with_cache(&cache, meta)
    }

    /// Evaluate mechanical-only two-state interaction integrals (`K_I, K_II, K_III, T_11, T_33`).
    pub fn evaluate_interaction(
        &self,
        snap: &dyn GaussPointSnapshot,
        meta: StepMetadata,
    ) -> Result<FractureStepResult> {
        if self.config.kinematics == KinematicsMode::FiniteStrain {
            return Err(FractureError::UnsupportedFiniteStrainCombination(
                FiniteStrainConflict::InteractionIntegral,
            ));
        }
        let cache = DomainSubsetCache::populate(&self.ctx, &self.halo_elements, snap)?;
        self.check_combined_face_traction_and_thermal(&cache)?;
        self.check_mechanical_only(&cache)
            .map_err(FractureError::MechanicalOnlyViolation)?;

        let sym = symmetry_factor(self.config.symmetry);
        let mut station_results = Vec::with_capacity(self.stations.len());
        for st in &self.stations {
            let e33 = compute_e33(&self.ctx, &cache, &self.front, &st.active_segments)?;
            let mut ring_numbers = Vec::new();
            let mut i_bars = Vec::new();
            let mut a_qs = Vec::new();

            for (idx, plan) in st.ring_plans.iter().enumerate() {
                if plan.ring < self.config.min_ring || plan.ring > self.config.max_ring {
                    continue;
                }
                let i_bar = evaluate_interaction_bar(
                    &self.ctx,
                    &cache,
                    &st.triad,
                    &self.front,
                    &st.curvature,
                    &st.front_local_segments,
                    plan,
                    &st.ring1_elements,
                    st.front_q_order,
                    self.young,
                    self.poisson,
                    self.config.plane_constraint,
                    &self.crack_faces_by_elem,
                )?;
                ring_numbers.push(plan.ring);
                i_bars.push(i_bar);
                a_qs.push(st.a_qs[idx]);
            }

            let int_res = assemble_station_interaction(
                &ring_numbers,
                &i_bars,
                &a_qs,
                sym,
                self.config.symmetry,
                self.young,
                self.poisson,
                self.config.plane_constraint,
                e33,
                self.config.summary_ring_range,
                None,
            );

            station_results.push(StationResult {
                station_index: st.station_index,
                front_node: st.front_node,
                coords: st.coords,
                arc_length: st.arc_length,
                triad: st.triad,
                kappa: st.curvature.kappa(),
                e33,
                rings: Vec::new(),
                j_mean: 0.0,
                k_j: 0.0,
                ring_spread_pct: None,
                interaction: InteractionOutcome::Computed(int_res),
            });
        }

        Ok(FractureStepResult {
            schema_version: RESULT_SCHEMA_VERSION,
            step_index: meta.step_index,
            increment: cache.increment(),
            load_factor: cache.load_factor(),
            kinematics_mode: self.config.kinematics,
            plane_constraint: self.config.plane_constraint,
            summary_ring_range: self.config.summary_ring_range,
            stations: station_results,
        })
    }

    /// Evaluate domain `J` and (when mechanical-only holds) interaction integrals in a single cache pass.
    pub fn evaluate_all(
        &self,
        snap: &dyn GaussPointSnapshot,
        meta: StepMetadata,
    ) -> Result<FractureStepResult> {
        if self.config.kinematics == KinematicsMode::FiniteStrain {
            return Err(FractureError::UnsupportedFiniteStrainCombination(
                FiniteStrainConflict::InteractionIntegral,
            ));
        }
        let cache = DomainSubsetCache::populate(&self.ctx, &self.halo_elements, snap)?;
        let mut step_res = self.evaluate_j_with_cache(&cache, meta)?;

        match self.check_mechanical_only(&cache) {
            Err(diag) => {
                for st in &mut step_res.stations {
                    st.interaction = InteractionOutcome::Inapplicable(diag.clone());
                }
            }
            Ok(()) => {
                let sym = symmetry_factor(self.config.symmetry);
                for (st_prep, st_res) in self.stations.iter().zip(&mut step_res.stations) {
                    let mut ring_numbers = Vec::new();
                    let mut i_bars = Vec::new();
                    let mut a_qs = Vec::new();

                    for (idx, plan) in st_prep.ring_plans.iter().enumerate() {
                        if plan.ring < self.config.min_ring || plan.ring > self.config.max_ring {
                            continue;
                        }
                        let i_bar = evaluate_interaction_bar(
                            &self.ctx,
                            &cache,
                            &st_prep.triad,
                            &self.front,
                            &st_prep.curvature,
                            &st_prep.front_local_segments,
                            plan,
                            &st_prep.ring1_elements,
                            st_prep.front_q_order,
                            self.young,
                            self.poisson,
                            self.config.plane_constraint,
                            &self.crack_faces_by_elem,
                        )?;
                        ring_numbers.push(plan.ring);
                        i_bars.push(i_bar);
                        a_qs.push(st_prep.a_qs[idx]);
                    }

                    let int_res = assemble_station_interaction(
                        &ring_numbers,
                        &i_bars,
                        &a_qs,
                        sym,
                        self.config.symmetry,
                        self.young,
                        self.poisson,
                        self.config.plane_constraint,
                        st_res.e33,
                        self.config.summary_ring_range,
                        Some(st_res.j_mean),
                    );
                    st_res.interaction = InteractionOutcome::Computed(int_res);
                }
            }
        }

        Ok(step_res)
    }

    fn evaluate_j_with_cache(
        &self,
        cache: &DomainSubsetCache,
        meta: StepMetadata,
    ) -> Result<FractureStepResult> {
        if self.config.kinematics == KinematicsMode::FiniteStrain {
            for elem_label in cache.element_labels() {
                if let Some(pts) = cache.gauss_points(elem_label) {
                    for gp in pts {
                        if max_norm_inf(&gp.eps_thermal) > 1.0e-12 {
                            return Err(FractureError::UnsupportedFiniteStrainCombination(
                                FiniteStrainConflict::ActiveThermalStrain,
                            ));
                        }
                        if max_norm_inf(&gp.eps_initial) > 1.0e-12 {
                            return Err(FractureError::UnsupportedFiniteStrainCombination(
                                FiniteStrainConflict::ActiveInitialEigenstrain,
                            ));
                        }
                    }
                }
            }
        }

        self.check_combined_face_traction_and_thermal(cache)?;

        struct J7J8Storage<'a> {
            baseline: Option<&'a InitialStateBaseline>,
            nodal_w_eff: BTreeMap<u32, f64>,
            nodal_total_strain: BTreeMap<u32, [f64; 6]>,
            omit_front_elems: bool,
        }
        let mut j78_storage: Option<J7J8Storage<'_>> = None;
        let (want_j_therm, want_j_init) = match &self.config.residual {
            ResidualFormulation::InitialStateJ7J8 {
                baseline,
                omit_j7_j8_front_elems,
            } => {
                for &elem_label in &self.halo_elements {
                    if let Some(pts) = cache.gauss_points(elem_label) {
                        for gp in pts {
                            if max_norm_inf(&gp.eps_initial) > 1.0e-12 {
                                return Err(FractureError::InvalidInput(format!(
                                    "InitialStateJ7J8 does not allow nonzero eps_initial (element {elem_label})"
                                )));
                            }
                        }
                    }
                }
                if let Some(b) = baseline {
                    b.validate_against_cache(cache)?;
                }
                let nodal_w_eff = extrapolate_scalar_halo(&self.ctx, &self.halo_elements, |el, g| {
                    let gp = cache
                        .gauss_points(el)
                        .and_then(|pts| pts.get(g))
                        .ok_or_else(|| {
                            FractureError::InvalidInput(format!(
                                "cache missing Gauss point {g} for element {el}"
                            ))
                        })?;
                    if let Some(b) = baseline {
                        let b_wp0 = b.w_plastic_0(el).and_then(|s| s.get(g)).copied().ok_or_else(|| {
                            FractureError::BaselineMismatch(format!(
                                "baseline missing Gauss point {g} for element {el}"
                            ))
                        })?;
                        Ok(gp.w_elastic_0 + (gp.w_plastic_0 - b_wp0))
                    } else {
                        Ok(gp.w_mech_0())
                    }
                })?;
                let nodal_total_strain =
                    extrapolate_small_strain_halo(&self.ctx, cache, &self.halo_elements)?;
                j78_storage = Some(J7J8Storage {
                    baseline: baseline.as_ref(),
                    nodal_w_eff,
                    nodal_total_strain,
                    omit_front_elems: *omit_j7_j8_front_elems,
                });
                // Explicit J6 is disabled under InitialStateJ7J8 to avoid double counting
                // (WARP3D dielem_a.f:890-930).
                (false, false)
            }
            ResidualFormulation::EigenstrainGradient { include_j_init } => {
                (self.config.include_j_therm, *include_j_init)
            }
            ResidualFormulation::None => (self.config.include_j_therm, false),
        };
        let j7_j8_inputs = j78_storage.as_ref().map(|s| J7J8Inputs {
            baseline: s.baseline,
            nodal_w_eff: &s.nodal_w_eff,
            nodal_total_strain: &s.nodal_total_strain,
            omit_front_elems: s.omit_front_elems,
            front_elements: &self.front_elements,
        });

        let mut has_nonzero_thermal = false;
        let mut has_nonzero_initial = false;
        if want_j_therm || want_j_init {
            for elem_label in cache.element_labels() {
                if let Some(pts) = cache.gauss_points(elem_label) {
                    for gp in pts {
                        if want_j_therm && !has_nonzero_thermal && gp.eps_thermal.iter().any(|&c| c != 0.0) {
                            has_nonzero_thermal = true;
                        }
                        if want_j_init && !has_nonzero_initial && gp.eps_initial.iter().any(|&c| c != 0.0) {
                            has_nonzero_initial = true;
                        }
                    }
                }
            }
        }

        let nodal_eps_thermal = if want_j_therm && has_nonzero_thermal {
            Some(extrapolate_voigt6_halo(&self.ctx, &self.halo_elements, |el, g| {
                cache
                    .gauss_points(el)
                    .and_then(|pts| pts.get(g))
                    .map(|gp| gp.eps_thermal)
                    .ok_or_else(|| {
                        FractureError::InvalidInput(format!(
                            "cache missing Gauss point {g} for element {el}"
                        ))
                    })
            })?)
        } else {
            None
        };

        let nodal_eps_initial = if want_j_init && has_nonzero_initial {
            Some(extrapolate_voigt6_halo(&self.ctx, &self.halo_elements, |el, g| {
                cache
                    .gauss_points(el)
                    .and_then(|pts| pts.get(g))
                    .map(|gp| gp.eps_initial)
                    .ok_or_else(|| {
                        FractureError::InvalidInput(format!(
                            "cache missing Gauss point {g} for element {el}"
                        ))
                    })
            })?)
        } else {
            None
        };

        let sym = symmetry_factor(self.config.symmetry);
        let e_eff = effective_modulus(self.young, self.poisson, self.config.plane_constraint);

        let mut station_results = Vec::with_capacity(self.stations.len());
        for st in &self.stations {
            let e33 = compute_e33(&self.ctx, cache, &self.front, &st.active_segments)?;
            let mut ring_numbers = Vec::new();
            let mut j_vol_bars = Vec::new();
            let mut j_face_bars = Vec::new();
            let mut a_qs = Vec::new();

            for (idx, plan) in st.ring_plans.iter().enumerate() {
                if plan.ring < self.config.min_ring || plan.ring > self.config.max_ring {
                    continue;
                }
                let (j_vol, j_face_bar) = match self.config.kinematics {
                    KinematicsMode::FiniteStrain => {
                        let j_mech_bar = evaluate_finite_strain_j_mech_bar(
                            &self.ctx,
                            cache,
                            &st.triad,
                            &self.front,
                            &st.curvature,
                            &st.front_local_segments,
                            plan,
                            &st.ring1_elements,
                            st.front_q_order,
                        )?;
                        (
                            crate::domain::SmallStrainVolumeJBar {
                                j_mech_bar,
                                j_therm_bar: 0.0,
                                j_init_bar: 0.0,
                            },
                            0.0,
                        )
                    }
                    KinematicsMode::SmallStrain => {
                        let j_vol = evaluate_small_strain_j_volume_bar(
                            &self.ctx,
                            cache,
                            &st.triad,
                            &self.front,
                            &st.curvature,
                            &st.front_local_segments,
                            plan,
                            &st.ring1_elements,
                            st.front_q_order,
                            nodal_eps_thermal.as_ref(),
                            nodal_eps_initial.as_ref(),
                            j7_j8_inputs.as_ref(),
                        )?;
                        let j_face_bar = evaluate_small_strain_j_face_bar(
                            &self.ctx,
                            cache,
                            &st.triad,
                            &self.front,
                            &st.curvature,
                            &st.front_local_segments,
                            plan,
                            &st.ring1_elements,
                            st.front_q_order,
                            &self.crack_faces_by_elem,
                        )?;
                        (j_vol, j_face_bar)
                    }
                };
                ring_numbers.push(plan.ring);
                j_vol_bars.push(j_vol);
                j_face_bars.push(j_face_bar);
                a_qs.push(st.a_qs[idx]);
            }

            station_results.push(assemble_station_j(
                st.station_index,
                st.front_node,
                st.coords,
                st.arc_length,
                st.triad,
                st.curvature.kappa(),
                e33,
                &ring_numbers,
                &j_vol_bars,
                &j_face_bars,
                &a_qs,
                sym,
                e_eff,
                self.config.summary_ring_range,
            ));
        }

        Ok(FractureStepResult {
            schema_version: RESULT_SCHEMA_VERSION,
            step_index: meta.step_index,
            increment: cache.increment(),
            load_factor: cache.load_factor(),
            kinematics_mode: self.config.kinematics,
            plane_constraint: self.config.plane_constraint,
            summary_ring_range: self.config.summary_ring_range,
            stations: station_results,
        })
    }

    fn check_combined_face_traction_and_thermal(&self, cache: &DomainSubsetCache) -> Result<()> {
        let load_factor = cache.load_factor();
        for (&elem_label, cf_indices) in &self.crack_faces_by_elem {
            let Some(pts) = cache.gauss_points(elem_label) else {
                continue;
            };
            let active = cf_indices.iter().any(|&idx| {
                let cf = &self.ctx.crack_faces[idx];
                if cf.schedule.evaluate(load_factor).abs() == 0.0 {
                    return false;
                }
                match &cf.traction {
                    TractionSpec::UniformPressure(p) => *p != 0.0,
                    TractionSpec::UniformTraction(t) => *t != [0.0; 3],
                    TractionSpec::Field(_) => true,
                }
            });
            if !active {
                continue;
            }
            let max_th = pts
                .iter()
                .map(|gp| max_norm_inf(&gp.eps_thermal))
                .fold(0.0_f64, f64::max);
            if max_th > 1.0e-12 {
                return Err(FractureError::CombinedFaceTractionAndThermal {
                    elem_label,
                    max_thermal_strain: max_th,
                });
            }
        }
        Ok(())
    }

    fn check_mechanical_only(
        &self,
        cache: &DomainSubsetCache,
    ) -> std::result::Result<(), MechanicalOnlyDiagnostic> {
        let mut max_plastic_strain = 0.0_f64;
        let mut max_w_plastic_0 = 0.0_f64;
        let mut max_domain_w_elastic = 0.0_f64;
        let mut max_thermal_strain = 0.0_f64;
        let mut max_initial_eigenstrain = 0.0_f64;

        for elem_label in cache.element_labels() {
            if let Some(pts) = cache.gauss_points(elem_label) {
                for gp in pts {
                    max_plastic_strain = max_plastic_strain.max(gp.plastic_strain.abs());
                    max_w_plastic_0 = max_w_plastic_0.max(gp.w_plastic_0.abs());
                    max_domain_w_elastic = max_domain_w_elastic.max(gp.w_elastic_0.abs());
                    max_thermal_strain = max_thermal_strain.max(max_norm_inf(&gp.eps_thermal));
                    max_initial_eigenstrain =
                        max_initial_eigenstrain.max(max_norm_inf(&gp.eps_initial));
                }
            }
        }

        let initial_stress_active = self.ctx.initial_stress_active;
        let baseline_present = matches!(
            self.config.residual,
            ResidualFormulation::InitialStateJ7J8 {
                baseline: Some(_),
                ..
            }
        );

        let violated = max_plastic_strain > 1.0e-12
            || max_w_plastic_0 > 1.0e-12 * max_domain_w_elastic.max(f64::EPSILON)
            || max_thermal_strain > 1.0e-12
            || max_initial_eigenstrain > 1.0e-12
            || initial_stress_active
            || baseline_present;

        if violated {
            Err(MechanicalOnlyDiagnostic {
                max_plastic_strain,
                max_w_plastic_0,
                max_thermal_strain,
                max_initial_eigenstrain,
                initial_stress_active,
                baseline_present,
            })
        } else {
            Ok(())
        }
    }

    /// Capture an immutable [`InitialStateBaseline`] over `Ring 1..=N+1` elements.
    pub fn capture_baseline(&self, snap: &dyn GaussPointSnapshot) -> Result<InitialStateBaseline> {
        InitialStateBaseline::capture(&self.ctx, &self.halo_elements, snap)
    }

    /// Return a clone of this [`PreparedDomain`] with an updated [`ResidualFormulation`]
    /// without rebuilding topology, triads, rings, or `q`-fields.
    pub fn with_residual(&self, residual: ResidualFormulation) -> Result<Self> {
        if self.config.kinematics == KinematicsMode::FiniteStrain {
            match residual {
                ResidualFormulation::EigenstrainGradient { .. } => {
                    return Err(FractureError::UnsupportedFiniteStrainCombination(
                        FiniteStrainConflict::EigenstrainGradient,
                    ));
                }
                ResidualFormulation::InitialStateJ7J8 { .. } => {
                    return Err(FractureError::UnsupportedFiniteStrainCombination(
                        FiniteStrainConflict::InitialStateJ7J8,
                    ));
                }
                ResidualFormulation::None => {}
            }
        }
        let mut cloned = self.clone();
        cloned.config.residual = residual;
        Ok(cloned)
    }

    pub fn halo_elements(&self) -> &[u32] {
        &self.halo_elements
    }

    pub fn young(&self) -> f64 {
        self.young
    }

    pub fn poisson(&self) -> f64 {
        self.poisson
    }

    pub fn station_count(&self) -> usize {
        self.stations.len()
    }

    pub fn front(&self) -> &CrackFront {
        &self.front
    }

    pub fn summary_ring_range(&self) -> (usize, usize) {
        self.config.summary_ring_range
    }
}

fn verify_homogeneous_domain(ctx: &FractureContext, halo_elements: &[u32]) -> Result<(f64, f64)> {
    let mut ref_e_nu: Option<(f64, f64)> = None;
    for &elem_label in halo_elements {
        let entry = ctx.elements.get(&elem_label).ok_or_else(|| {
            FractureError::InvalidInput(format!("missing halo element {elem_label}"))
        })?;
        match ref_e_nu {
            None => ref_e_nu = Some((entry.young, entry.poisson)),
            Some((e0, nu0)) => {
                let rel_e = (entry.young - e0).abs() / e0.abs().max(1.0);
                let rel_nu = (entry.poisson - nu0).abs() / nu0.abs().max(1.0);
                if rel_e > 1.0e-12 || rel_nu > 1.0e-12 {
                    return Err(FractureError::InhomogeneousElasticDomain {
                        elem_label,
                        expected_e: e0,
                        expected_nu: nu0,
                        actual_e: entry.young,
                        actual_nu: entry.poisson,
                    });
                }
            }
        }
    }
    ref_e_nu.ok_or_else(|| {
        FractureError::DegenerateFront("no elements found in Ring 1..=N+1 halo".to_string())
    })
}

fn collect_curvature_indices(front: &CrackFront, front_idx: usize) -> Vec<usize> {
    let n = front.front_nodes.len();
    if front.closed_loop {
        if n >= 5 {
            vec![
                (front_idx + n - 2) % n,
                (front_idx + n - 1) % n,
                front_idx,
                (front_idx + 1) % n,
                (front_idx + 2) % n,
            ]
        } else {
            vec![(front_idx + n - 1) % n, front_idx, (front_idx + 1) % n]
        }
    } else if front_idx >= 2 && front_idx + 2 < n {
        vec![
            front_idx - 2,
            front_idx - 1,
            front_idx,
            front_idx + 1,
            front_idx + 2,
        ]
    } else if front_idx >= 1 && front_idx + 1 < n {
        vec![front_idx - 1, front_idx, front_idx + 1]
    } else if front_idx == 0 && n >= 3 {
        vec![0, 1, 2]
    } else if front_idx + 1 == n && n >= 3 {
        vec![n - 3, n - 2, n - 1]
    } else {
        vec![front_idx]
    }
}

fn station_active_segments(front: &CrackFront, c_pos: usize, n_corners: usize) -> Vec<usize> {
    let n_seg = front.segment_count();
    if front.closed_loop {
        let prev = if c_pos == 0 { n_seg - 1 } else { c_pos - 1 };
        let next = c_pos % n_seg;
        vec![prev, next]
    } else if c_pos == 0 {
        vec![0]
    } else if c_pos + 1 == n_corners {
        vec![n_seg - 1]
    } else {
        vec![c_pos - 1, c_pos]
    }
}

fn build_front_local_segments(
    ctx: &FractureContext,
    front: &CrackFront,
    active_segments: &[usize],
    triad: &LocalTriad,
) -> Result<Vec<([f64; 3], [f64; 3])>> {
    let mut out = Vec::new();
    for &seg in active_segments {
        let idx = front.segment_node_indices(seg);
        match front.front_order {
            FrontOrder::Linear => {
                let p0 = triad.point_to_local(ctx.node_coords(front.front_nodes[idx[0]])?);
                let p1 = triad.point_to_local(ctx.node_coords(front.front_nodes[idx[1]])?);
                out.push((p0, p1));
            }
            FrontOrder::Quadratic => {
                let p0 = triad.point_to_local(ctx.node_coords(front.front_nodes[idx[0]])?);
                let p1 = triad.point_to_local(ctx.node_coords(front.front_nodes[idx[1]])?);
                let p2 = triad.point_to_local(ctx.node_coords(front.front_nodes[idx[2]])?);
                out.push((p0, p1));
                out.push((p1, p2));
            }
        }
    }
    Ok(out)
}

fn max_norm_inf(v: &[f64; 6]) -> f64 {
    v.iter().copied().map(f64::abs).fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::context::ElementEntry;
    use fem::quadrature::Rule;
    use model::ElementKind;

    fn two_ring_hex8_ctx(second_young: f64) -> FractureContext {
        let mut ctx = FractureContext::default();
        for ix in 0..=2 {
            for iy in 0..=1 {
                for iz in 0..=1 {
                    let id = (ix * 4 + iy * 2 + iz + 1) as u32;
                    ctx.nodes.insert(id, [ix as f64, iy as f64, iz as f64]);
                }
            }
        }
        let n = |ix: u32, iy: u32, iz: u32| ix * 4 + iy * 2 + iz + 1;
        ctx.elements.insert(
            1,
            ElementEntry {
                kind: ElementKind::Hex8,
                nodes: vec![
                    n(0, 0, 0),
                    n(1, 0, 0),
                    n(1, 1, 0),
                    n(0, 1, 0),
                    n(0, 0, 1),
                    n(1, 0, 1),
                    n(1, 1, 1),
                    n(0, 1, 1),
                ],
                rule: Rule::Hex(2),
                young: 200_000.0,
                poisson: 0.3,
            },
        );
        ctx.elements.insert(
            2,
            ElementEntry {
                kind: ElementKind::Hex8,
                nodes: vec![
                    n(1, 0, 0),
                    n(2, 0, 0),
                    n(2, 1, 0),
                    n(1, 1, 0),
                    n(1, 0, 1),
                    n(2, 0, 1),
                    n(2, 1, 1),
                    n(1, 1, 1),
                ],
                rule: Rule::Hex(2),
                young: second_young,
                poisson: 0.3,
            },
        );
        ctx
    }

    #[test]
    fn prepared_domain_enforces_guards() {
        let ctx_inhom = two_ring_hex8_ctx(210_000.0);
        let cfg = DomainConfig {
            front_nodes: vec![1, 2],
            front_order: FrontOrder::Linear,
            max_ring: 2,
            summary_ring_range: (1, 2),
            ..DomainConfig::default()
        };
        let err = PreparedDomain::new(&ctx_inhom, cfg.clone());
        assert!(matches!(
            err,
            Err(FractureError::InhomogeneousElasticDomain { elem_label: 2, .. })
        ));

        let ctx_ok = two_ring_hex8_ctx(200_000.0);
        let mut cfg_rings = cfg.clone();
        cfg_rings.max_ring = 1;
        assert!(matches!(
            PreparedDomain::new(&ctx_ok, cfg_rings),
            Err(FractureError::InsufficientRings {
                requested: 1,
                minimum: 2
            })
        ));

        let mut cfg_fs = cfg;
        cfg_fs.kinematics = KinematicsMode::FiniteStrain;
        cfg_fs.residual = ResidualFormulation::InitialStateJ7J8 {
            baseline: None,
            omit_j7_j8_front_elems: true,
        };
        assert!(matches!(
            PreparedDomain::new(&ctx_ok, cfg_fs),
            Err(FractureError::UnsupportedFiniteStrainCombination(
                FiniteStrainConflict::InitialStateJ7J8
            ))
        ));

        let mut cfg_mid = DomainConfig {
            front_nodes: vec![1, 2],
            front_order: FrontOrder::Linear,
            max_ring: 2,
            summary_ring_range: (1, 2),
            ..DomainConfig::default()
        };
        cfg_mid.q_profile = QProfile::PointwiseStation {
            style: PointwiseStyle::Auto,
            order: FrontQOrder::Linear,
            include_midside_stations: true,
        };
        assert!(matches!(
            PreparedDomain::new(&ctx_ok, cfg_mid),
            Err(FractureError::InvalidInput(_))
        ));
    }

    #[test]
    fn mechanical_only_and_combined_face_thermal_guards() -> Result<()> {
        use crate::snapshot::analytical::AnalyticalSnapshot;
        use crate::snapshot::baseline::InitialStateBaseline;
        use crate::snapshot::context::{CrackFaceLoad, LoadSchedule};
        use fem::snapshot::GaussPointData;

        let ctx_base = two_ring_hex8_ctx(200_000.0);
        let cfg = DomainConfig {
            front_nodes: vec![1, 2],
            front_order: FrontOrder::Linear,
            max_ring: 2,
            summary_ring_range: (1, 2),
            ..DomainConfig::default()
        };
        let dom = PreparedDomain::new(&ctx_base, cfg.clone())?;
        let zero_gp = |xyz: [f64; 3]| GaussPointData {
            xyz_ref: xyz,
            f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sigma: [0.0; 6],
            w_elastic_0: 1.0,
            w_plastic_0: 0.0,
            plastic_strain: 0.0,
            eps_thermal: [0.0; 6],
            eps_initial: [0.0; 6],
        };

        // 1-4: plastic_strain, w_plastic_0, eps_thermal, eps_initial
        for case in 0..4 {
            let snap = AnalyticalSnapshot::from_fields(
                &ctx_base,
                1.0,
                1,
                |xyz| {
                    let mut gp = zero_gp(xyz);
                    match case {
                        0 => gp.plastic_strain = 1.0e-6,
                        1 => gp.w_plastic_0 = 1.0e-6,
                        2 => gp.eps_thermal[0] = 1.0e-6,
                        _ => gp.eps_initial[0] = 1.0e-6,
                    }
                    gp
                },
                |_| [0.0; 3],
            )?;
            let err = dom.evaluate_interaction(&snap, StepMetadata { step_index: 0 });
            assert!(matches!(err, Err(FractureError::MechanicalOnlyViolation(_))));
            let res = dom.evaluate_all(&snap, StepMetadata { step_index: 0 })?;
            assert!(matches!(
                res.stations[0].interaction,
                InteractionOutcome::Inapplicable(_)
            ));
        }

        // 5: initial_stress_active
        let mut ctx_init = ctx_base.clone();
        ctx_init.initial_stress_active = true;
        let dom_init = PreparedDomain::new(&ctx_init, cfg.clone())?;
        let snap_clean = AnalyticalSnapshot::from_fields(&ctx_init, 1.0, 1, zero_gp, |_| [0.0; 3])?;
        assert!(matches!(
            dom_init.evaluate_interaction(&snap_clean, StepMetadata { step_index: 0 }),
            Err(FractureError::MechanicalOnlyViolation(_))
        ));
        let res_init = dom_init.evaluate_all(&snap_clean, StepMetadata { step_index: 0 })?;
        assert!(matches!(
            res_init.stations[0].interaction,
            InteractionOutcome::Inapplicable(_)
        ));

        // 6: InitialStateBaseline present
        let baseline = InitialStateBaseline::capture(&ctx_base, &[1, 2], &snap_clean)?;
        let mut cfg_base = cfg.clone();
        cfg_base.residual = ResidualFormulation::InitialStateJ7J8 {
            baseline: Some(baseline),
            omit_j7_j8_front_elems: true,
        };
        let dom_b = PreparedDomain::new(&ctx_base, cfg_base)?;
        assert!(matches!(
            dom_b.evaluate_interaction(&snap_clean, StepMetadata { step_index: 0 }),
            Err(FractureError::MechanicalOnlyViolation(_))
        ));

        // CombinedFaceTractionAndThermal
        let mut ctx_cf = ctx_base.clone();
        ctx_cf.crack_faces.push(CrackFaceLoad {
            elem_label: 1,
            face_idx: 2,
            traction: TractionSpec::UniformPressure(10.0),
            schedule: LoadSchedule::GlobalLoadFactor,
        });
        let dom_cf = PreparedDomain::new(&ctx_cf, cfg.clone())?;
        let snap_th = AnalyticalSnapshot::from_fields(
            &ctx_cf,
            1.0,
            1,
            |xyz| {
                let mut gp = zero_gp(xyz);
                gp.eps_thermal[0] = 1.0e-5;
                gp
            },
            |_| [0.0; 3],
        )?;
        assert!(matches!(
            dom_cf.evaluate_j(&snap_th, StepMetadata { step_index: 0 }),
            Err(FractureError::CombinedFaceTractionAndThermal { elem_label: 1, .. })
        ));
        assert!(matches!(
            dom_cf.evaluate_interaction(&snap_th, StepMetadata { step_index: 0 }),
            Err(FractureError::CombinedFaceTractionAndThermal { elem_label: 1, .. })
        ));

        // FiniteStrain evaluate_j succeeds on clean snapshot; evaluate_interaction and evaluate_all reject
        let mut cfg_fs = cfg;
        cfg_fs.kinematics = KinematicsMode::FiniteStrain;
        let dom_fs = PreparedDomain::new(&ctx_base, cfg_fs)?;
        assert!(dom_fs.evaluate_j(&snap_clean, StepMetadata { step_index: 0 }).is_ok());
        assert!(matches!(
            dom_fs.evaluate_interaction(&snap_clean, StepMetadata { step_index: 0 }),
            Err(FractureError::UnsupportedFiniteStrainCombination(
                FiniteStrainConflict::InteractionIntegral
            ))
        ));
        assert!(matches!(
            dom_fs.evaluate_all(&snap_clean, StepMetadata { step_index: 0 }),
            Err(FractureError::UnsupportedFiniteStrainCombination(
                FiniteStrainConflict::InteractionIntegral
            ))
        ));

        Ok(())
    }

    #[test]
    fn j6_toggles_and_initial_state_j7_j8_gate() -> Result<()> {
        use crate::snapshot::analytical::AnalyticalSnapshot;
        use fem::snapshot::GaussPointData;

        let ctx = two_ring_hex8_ctx(200_000.0);
        let cfg_base = DomainConfig {
            front_nodes: vec![1, 2],
            front_order: FrontOrder::Linear,
            max_ring: 2,
            summary_ring_range: (1, 2),
            ..DomainConfig::default()
        };

        let snap = AnalyticalSnapshot::from_fields(
            &ctx,
            1.0,
            1,
            |xyz| GaussPointData {
                xyz_ref: xyz,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                w_elastic_0: 0.025,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [1.0e-3 * xyz[0], 0.0, 0.0, 0.0, 0.0, 0.0],
                eps_initial: [2.0e-3 * xyz[0], 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            |_| [0.0; 3],
        )?;

        // InitialStateJ7J8 rejects nonzero eps_initial
        let mut cfg_j78 = cfg_base.clone();
        cfg_j78.residual = ResidualFormulation::InitialStateJ7J8 {
            baseline: None,
            omit_j7_j8_front_elems: true,
        };
        let dom_j78 = PreparedDomain::new(&ctx, cfg_j78.clone())?;
        assert!(matches!(
            dom_j78.evaluate_j(&snap, StepMetadata { step_index: 0 }),
            Err(FractureError::InvalidInput(_))
        ));

        // InitialStateJ7J8 with eps_initial == 0: disables explicit J6, respects omit_j7_j8_front_elems,
        // and enforces InvalidBaselineIncrement on baseline capture.
        let snap_no_eig = AnalyticalSnapshot::from_fields(
            &ctx,
            1.0,
            1,
            |xyz| GaussPointData {
                xyz_ref: xyz,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                w_elastic_0: 0.025 + 0.01 * xyz[0],
                w_plastic_0: 0.005 * xyz[0],
                plastic_strain: 0.0,
                eps_thermal: [1.0e-3 * xyz[0], 0.0, 0.0, 0.0, 0.0, 0.0],
                eps_initial: [0.0; 6],
            },
            |xyz| [1.0e-3 * xyz[0], 0.0, 0.0],
        )?;
        let res_omit = dom_j78.evaluate_j(&snap_no_eig, StepMetadata { step_index: 0 })?;
        assert_eq!(res_omit.stations[0].rings[0].j_therm, 0.0);
        assert_eq!(res_omit.stations[0].rings[0].j_init_or_j7_j8, 0.0);
        assert!(res_omit.stations[0].rings[1].j_init_or_j7_j8.abs() > 1.0e-4);

        let dom_incl = dom_j78.with_residual(ResidualFormulation::InitialStateJ7J8 {
            baseline: None,
            omit_j7_j8_front_elems: false,
        })?;
        let res_incl = dom_incl.evaluate_j(&snap_no_eig, StepMetadata { step_index: 0 })?;
        assert!(res_incl.stations[0].rings[0].j_init_or_j7_j8.abs() > 1.0e-4);

        let baseline = dom_j78.capture_baseline(&snap_no_eig)?;
        let dom_b = dom_j78.with_residual(ResidualFormulation::InitialStateJ7J8 {
            baseline: Some(baseline),
            omit_j7_j8_front_elems: true,
        })?;
        assert!(matches!(
            dom_b.evaluate_j(&snap_no_eig, StepMetadata { step_index: 0 }),
            Err(FractureError::InvalidBaselineIncrement {
                baseline_increment: 1,
                snapshot_increment: 1
            })
        ));
        let snap_later = AnalyticalSnapshot::from_fields(
            &ctx,
            2.0,
            2,
            |xyz| GaussPointData {
                xyz_ref: xyz,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                w_elastic_0: 0.025 + 0.01 * xyz[0],
                w_plastic_0: 0.008 * xyz[0],
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            },
            |xyz| [1.0e-3 * xyz[0], 0.0, 0.0],
        )?;
        let res_later = dom_b.evaluate_j(&snap_later, StepMetadata { step_index: 1 })?;
        assert!(res_later.stations[0].rings[1].j_init_or_j7_j8.abs() > 1.0e-4);

        // Both toggles ON under EigenstrainGradient
        let mut cfg_on = cfg_base.clone();
        cfg_on.include_j_therm = true;
        cfg_on.residual = ResidualFormulation::EigenstrainGradient {
            include_j_init: true,
        };
        let dom_on = PreparedDomain::new(&ctx, cfg_on)?;
        let res_on = dom_on.evaluate_j(&snap, StepMetadata { step_index: 0 })?;
        let r_on = &res_on.stations[0].rings[1];
        assert!(r_on.j_therm.abs() > 1.0e-3);
        assert!(r_on.j_init_or_j7_j8.abs() > 1.0e-3);
        assert!(
            (r_on.j_total - (r_on.j_mech + r_on.j_therm + r_on.j_init_or_j7_j8 + r_on.j_face)).abs()
                < 1.0e-12
        );

        // Thermal OFF, Init ON
        let mut cfg_no_th = cfg_base.clone();
        cfg_no_th.include_j_therm = false;
        cfg_no_th.residual = ResidualFormulation::EigenstrainGradient {
            include_j_init: true,
        };
        let res_no_th = PreparedDomain::new(&ctx, cfg_no_th)?
            .evaluate_j(&snap, StepMetadata { step_index: 0 })?;
        assert_eq!(res_no_th.stations[0].rings[1].j_therm, 0.0);
        assert_eq!(
            res_no_th.stations[0].rings[1].j_init_or_j7_j8,
            r_on.j_init_or_j7_j8
        );

        // Thermal ON, Init OFF (via ResidualFormulation::None)
        let mut cfg_no_init = cfg_base;
        cfg_no_init.include_j_therm = true;
        cfg_no_init.residual = ResidualFormulation::None;
        let res_no_init = PreparedDomain::new(&ctx, cfg_no_init)?
            .evaluate_j(&snap, StepMetadata { step_index: 0 })?;
        assert_eq!(res_no_init.stations[0].rings[1].j_therm, r_on.j_therm);
        assert_eq!(res_no_init.stations[0].rings[1].j_init_or_j7_j8, 0.0);

        Ok(())
    }
}
