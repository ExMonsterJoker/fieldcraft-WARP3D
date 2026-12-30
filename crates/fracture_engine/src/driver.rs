//! Stateless `PreparedDomain` driver and physical guards (`didriv.f`).

use std::collections::{BTreeMap, BTreeSet};

use fem::snapshot::GaussPointSnapshot;
use serde::{Deserialize, Serialize};

use crate::assemble::{assemble_station_interaction, assemble_station_j, compute_front_eigenstrain, effective_modulus, symmetry_factor};
use crate::domain::extrap::{
    extrapolate_effective_initial_eigenstrain_halo, extrapolate_scalar_halo, extrapolate_small_strain_halo, extrapolate_voigt6_halo,
};
use crate::domain::face_j::evaluate_j_face_bar;
use crate::domain::j_integral::{J7J8Inputs, evaluate_finite_strain_j_mech_bar, evaluate_small_strain_j_volume_bar};
use crate::domain::q_field::{FrontQOrder, PointwiseStyle, QProfile, front_nodal_q_values};
use crate::domain::rings::{RingPlan, StationKind, expand_pointwise_rings, expand_uniform_rings};
use crate::error::{FiniteStrainConflict, FractureError, MechanicalOnlyDiagnostic, Result};
use crate::frame::curvature::{CurvatureFit, CurvatureMode, compute_e33, fit_station_curvature};
use crate::frame::front::{CrackFront, DEFAULT_BOX_TOL_RELAT, FrontOrder, SymmetryPlane};
use crate::frame::front_area::compute_front_q_area;
use crate::frame::triad::{AdvanceHint, LocalTriad, compute_station_tangent};
use crate::interaction::m_integral::evaluate_interaction_bar;
use crate::result::{FractureStepResult, InteractionOutcome, KinematicsMode, PlaneConstraint, RESULT_SCHEMA_VERSION, StationResult, StepMetadata};
use crate::snapshot::baseline::InitialStateBaseline;
use crate::snapshot::context::{DomainSubsetCache, FractureContext};

const ACTIVE_FIELD_TOL: f64 = 1.0e-12;

struct HaloEigenstrains {
    max_thermal: f64,
    max_initial: f64,
    nodal_eps_thermal: Option<BTreeMap<u32, [f64; 6]>>,
    nodal_eps_initial: Option<BTreeMap<u32, [f64; 6]>>,
}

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
        Self::new_with_tip_mode(ctx, config, None)
    }

    /// As [`PreparedDomain::new`], passing an optional [`model::TipMode`] to
    /// [`CrackFront::build_with_tip_mode`] (so `KeyholeRootRadius(rho_0)` skips coincident-tip
    /// clustering).
    pub fn new_with_tip_mode(ctx: &FractureContext, config: DomainConfig, tip_mode: Option<model::TipMode>) -> Result<Self> {
        ctx.validate()?;
        validate_domain_config(&config)?;

        let front = CrackFront::build_with_tip_mode(
            ctx,
            config.front_nodes.clone(),
            config.closed_loop,
            config.front_order,
            config.crack_plane_normal,
            config.symmetry,
            config.box_tol_relat,
            tip_mode,
        )?;

        let node_to_elems = ctx.node_to_elements();
        let mut halo_set = BTreeSet::new();
        let mut stations = Vec::new();

        match config.q_profile {
            QProfile::UniformFrontAdvance => {
                let (station, halo) = build_uniform_station(ctx, &config, &front, &node_to_elems)?;
                halo_set.extend(halo);
                stations.push(station);
            }
            QProfile::PointwiseStation { style, order, include_midside_stations } => {
                if include_midside_stations {
                    return Err(FractureError::InvalidInput(
                        "QProfile::PointwiseStation with include_midside_stations = true is not supported".to_string(),
                    ));
                }
                let corners = front.corner_indices();
                for c_pos in pointwise_target_corners(style, corners.len())? {
                    let (station, halo) = build_pointwise_station(ctx, &config, &front, &node_to_elems, &corners, c_pos, order)?;
                    halo_set.extend(halo);
                    stations.push(station);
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

        Ok(Self { ctx: ctx.clone(), config, front, stations, halo_elements, front_elements, crack_faces_by_elem, young, poisson })
    }

    /// Evaluate domain `J`-integrals at the converged snapshot `snap`.
    pub fn evaluate_j(&self, snap: &dyn GaussPointSnapshot, meta: StepMetadata) -> Result<FractureStepResult> {
        let cache = DomainSubsetCache::populate(&self.ctx, &self.halo_elements, snap)?;
        let res = self.evaluate_j_with_cache(&cache, meta)?;
        verify_step_result_finite(&res)?;
        Ok(res)
    }

    /// Evaluate small-strain two-state interaction integrals (`K_I, K_II, K_III, T_11, T_33`),
    /// including thermoelastic and eigenstrain contributions when enabled.
    pub fn evaluate_interaction(&self, snap: &dyn GaussPointSnapshot, meta: StepMetadata) -> Result<FractureStepResult> {
        if self.config.kinematics == KinematicsMode::FiniteStrain {
            return Err(FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::InteractionIntegral));
        }
        let cache = DomainSubsetCache::populate(&self.ctx, &self.halo_elements, snap)?;
        self.check_mechanical_only(&cache).map_err(FractureError::MechanicalOnlyViolation)?;

        let eig = self.prepare_interaction_eigenstrains(&cache, None)?;
        self.check_interaction_eigenstrain_consistency(&eig)?;

        let mut station_results = Vec::with_capacity(self.stations.len());
        for st in &self.stations {
            let e33 = compute_e33(&self.ctx, &cache, &self.front, &st.active_segments)?;
            let int_res = self.evaluate_station_interaction(&cache, st, e33, &eig, None)?;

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

        let res = FractureStepResult {
            schema_version: RESULT_SCHEMA_VERSION,
            step_index: meta.step_index,
            increment: cache.increment(),
            load_factor: cache.load_factor(),
            kinematics_mode: self.config.kinematics,
            plane_constraint: self.config.plane_constraint,
            summary_ring_range: self.config.summary_ring_range,
            stations: station_results,
        };
        verify_step_result_finite(&res)?;
        Ok(res)
    }

    /// Evaluate domain `J` and (when interaction-eligible) interaction integrals in a single cache pass.
    pub fn evaluate_all(&self, snap: &dyn GaussPointSnapshot, meta: StepMetadata) -> Result<FractureStepResult> {
        let cache = DomainSubsetCache::populate(&self.ctx, &self.halo_elements, snap)?;
        let (mut step_res, eig) = self.evaluate_j_with_cache_inner(&cache, meta)?;

        match self.check_mechanical_only(&cache) {
            Err(diag) => {
                for st in &mut step_res.stations {
                    st.interaction = InteractionOutcome::Inapplicable(diag.clone());
                }
            }
            Ok(()) => {
                let eig = self.prepare_interaction_eigenstrains(&cache, Some(eig))?;
                self.check_interaction_eigenstrain_consistency(&eig)?;
                for (st_prep, st_res) in self.stations.iter().zip(&mut step_res.stations) {
                    let int_res = self.evaluate_station_interaction(&cache, st_prep, st_res.e33, &eig, Some(st_res.j_mean))?;
                    st_res.interaction = InteractionOutcome::Computed(int_res);
                }
            }
        }

        verify_step_result_finite(&step_res)?;
        Ok(step_res)
    }

    fn evaluate_station_interaction(
        &self,
        cache: &DomainSubsetCache,
        st: &PreparedStation,
        e33: f64,
        eig: &HaloEigenstrains,
        j_mean_opt: Option<f64>,
    ) -> Result<crate::result::InteractionStationResult> {
        let sym = symmetry_factor(self.config.symmetry);
        let front_eigenstrain = compute_front_eigenstrain(
            &self.ctx,
            &self.front,
            &st.active_segments,
            &st.triad,
            eig.nodal_eps_thermal.as_ref(),
            eig.nodal_eps_initial.as_ref(),
        )?;
        let mut ring_numbers = Vec::new();
        let mut i_bars = Vec::new();
        let mut a_qs = Vec::new();

        for (idx, plan) in st.ring_plans.iter().enumerate() {
            if plan.ring < self.config.min_ring || plan.ring > self.config.max_ring {
                continue;
            }
            let i_bar = evaluate_interaction_bar(
                &self.ctx,
                cache,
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
                eig.nodal_eps_thermal.as_ref(),
                eig.nodal_eps_initial.as_ref(),
            )?;
            ring_numbers.push(plan.ring);
            i_bars.push(i_bar);
            a_qs.push(st.a_qs[idx]);
        }

        Ok(assemble_station_interaction(
            &ring_numbers,
            &i_bars,
            &a_qs,
            sym,
            self.config.symmetry,
            self.young,
            self.poisson,
            self.config.plane_constraint,
            e33,
            front_eigenstrain,
            self.config.summary_ring_range,
            j_mean_opt,
        ))
    }

    fn prepare_halo_eigenstrains(&self, cache: &DomainSubsetCache, want_j_therm: bool, want_j_init: bool) -> Result<HaloEigenstrains> {
        let mut max_thermal = 0.0_f64;
        let mut max_initial = 0.0_f64;
        let mut has_nonzero_thermal = false;
        let mut has_nonzero_initial = false;

        for elem_label in cache.element_labels() {
            if let Some(pts) = cache.gauss_points(elem_label) {
                for gp in pts {
                    max_thermal = nan_propagating_max(max_thermal, max_norm_inf(&gp.eps_thermal));
                    max_initial = nan_propagating_max(max_initial, max_norm_inf(&gp.eps_initial));
                    if want_j_therm && !has_nonzero_thermal && gp.eps_thermal.iter().any(|&c| c != 0.0) {
                        has_nonzero_thermal = true;
                    }
                    if want_j_init && !has_nonzero_initial && gp.eps_initial.iter().any(|&c| c != 0.0) {
                        has_nonzero_initial = true;
                    }
                }
            }
        }

        let nodal_eps_thermal = if want_j_therm && has_nonzero_thermal { Some(self.extrapolate_thermal_halo(cache)?) } else { None };

        let nodal_eps_initial = if want_j_init && has_nonzero_initial {
            Some(extrapolate_voigt6_halo(&self.ctx, &self.halo_elements, |el, g| {
                cache
                    .gauss_points(el)
                    .and_then(|pts| pts.get(g))
                    .map(|gp| gp.eps_initial)
                    .ok_or_else(|| FractureError::InvalidInput(format!("cache missing Gauss point {g} for element {el}")))
            })?)
        } else {
            None
        };

        Ok(HaloEigenstrains { max_thermal, max_initial, nodal_eps_thermal, nodal_eps_initial })
    }

    fn extrapolate_thermal_halo(&self, cache: &DomainSubsetCache) -> Result<BTreeMap<u32, [f64; 6]>> {
        extrapolate_voigt6_halo(&self.ctx, &self.halo_elements, |el, g| {
            cache
                .gauss_points(el)
                .and_then(|pts| pts.get(g))
                .map(|gp| gp.eps_thermal)
                .ok_or_else(|| FractureError::InvalidInput(format!("cache missing Gauss point {g} for element {el}")))
        })
    }

    fn ensure_no_explicit_eps_initial(&self, cache: &DomainSubsetCache) -> Result<()> {
        for &elem_label in &self.halo_elements {
            if let Some(pts) = cache.gauss_points(elem_label) {
                for gp in pts {
                    if max_norm_inf(&gp.eps_initial) > ACTIVE_FIELD_TOL {
                        return Err(FractureError::InvalidInput(format!(
                            "InitialStateJ7J8 does not allow nonzero eps_initial (element {elem_label})"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn prepare_interaction_eigenstrains(&self, cache: &DomainSubsetCache, j_eig: Option<HaloEigenstrains>) -> Result<HaloEigenstrains> {
        let is_j7_j8 = matches!(self.config.residual, ResidualFormulation::InitialStateJ7J8 { .. });
        if self.ctx.initial_stress_active && !is_j7_j8 {
            return Err(FractureError::InvalidInput(
                "interaction integral requires ResidualFormulation::InitialStateJ7J8 { baseline: None, .. } when initial_stress_active is true"
                    .to_string(),
            ));
        }
        if self.ctx.initial_stress_active || is_j7_j8 {
            if is_j7_j8 && j_eig.is_none() {
                self.ensure_no_explicit_eps_initial(cache)?;
            }
            let mut eig = match j_eig {
                Some(eig) => eig,
                None => self.prepare_halo_eigenstrains(cache, self.config.include_j_therm, false)?,
            };
            if self.config.include_j_therm && eig.nodal_eps_thermal.is_none() && eig.max_thermal > 0.0 {
                eig.nodal_eps_thermal = Some(self.extrapolate_thermal_halo(cache)?);
            }
            if is_j7_j8 {
                eig.nodal_eps_initial =
                    Some(extrapolate_effective_initial_eigenstrain_halo(&self.ctx, cache, &self.halo_elements, self.young, self.poisson)?);
            }
            Ok(eig)
        } else if let Some(eig) = j_eig {
            Ok(eig)
        } else {
            let want_j_init = matches!(self.config.residual, ResidualFormulation::EigenstrainGradient { include_j_init: true });
            self.prepare_halo_eigenstrains(cache, self.config.include_j_therm, want_j_init)
        }
    }

    fn check_interaction_eigenstrain_consistency(&self, eig: &HaloEigenstrains) -> Result<()> {
        if eig.max_thermal > ACTIVE_FIELD_TOL && !self.config.include_j_therm {
            return Err(FractureError::InvalidInput(
                "interaction integral requires include_j_therm == true when active thermal strain is present".to_string(),
            ));
        }
        if self.ctx.initial_stress_active && !matches!(self.config.residual, ResidualFormulation::InitialStateJ7J8 { .. }) {
            return Err(FractureError::InvalidInput(
                "interaction integral requires ResidualFormulation::InitialStateJ7J8 { baseline: None, .. } when initial_stress_active is true"
                    .to_string(),
            ));
        }
        if eig.max_initial > ACTIVE_FIELD_TOL && !matches!(self.config.residual, ResidualFormulation::EigenstrainGradient { include_j_init: true }) {
            return Err(FractureError::InvalidInput(
                "interaction integral requires ResidualFormulation::EigenstrainGradient { include_j_init: true } when active initial eigenstrain is present"
                    .to_string(),
            ));
        }
        Ok(())
    }

    fn evaluate_j_with_cache(&self, cache: &DomainSubsetCache, meta: StepMetadata) -> Result<FractureStepResult> {
        self.evaluate_j_with_cache_inner(cache, meta).map(|(res, _)| res)
    }

    fn evaluate_j_with_cache_inner(&self, cache: &DomainSubsetCache, meta: StepMetadata) -> Result<(FractureStepResult, HaloEigenstrains)> {
        struct J7J8Storage<'a> {
            baseline: Option<&'a InitialStateBaseline>,
            nodal_w_eff: BTreeMap<u32, f64>,
            nodal_total_strain: BTreeMap<u32, [f64; 6]>,
            omit_front_elems: bool,
        }
        let mut j78_storage: Option<J7J8Storage<'_>> = None;
        let (want_j_therm, want_j_init) = match &self.config.residual {
            ResidualFormulation::InitialStateJ7J8 { baseline, omit_j7_j8_front_elems } => {
                self.ensure_no_explicit_eps_initial(cache)?;
                if let Some(b) = baseline {
                    b.validate_against_cache(cache)?;
                }
                let nodal_w_eff = extrapolate_scalar_halo(&self.ctx, &self.halo_elements, |el, g| {
                    let gp = cache
                        .gauss_points(el)
                        .and_then(|pts| pts.get(g))
                        .ok_or_else(|| FractureError::InvalidInput(format!("cache missing Gauss point {g} for element {el}")))?;
                    if let Some(b) = baseline {
                        let b_wp0 = b
                            .w_plastic_0(el)
                            .and_then(|s| s.get(g))
                            .copied()
                            .ok_or_else(|| FractureError::BaselineMismatch(format!("baseline missing Gauss point {g} for element {el}")))?;
                        Ok(gp.w_elastic_0 + (gp.w_plastic_0 - b_wp0))
                    } else {
                        Ok(gp.w_mech_0())
                    }
                })?;
                let nodal_total_strain = extrapolate_small_strain_halo(&self.ctx, cache, &self.halo_elements)?;
                j78_storage =
                    Some(J7J8Storage { baseline: baseline.as_ref(), nodal_w_eff, nodal_total_strain, omit_front_elems: *omit_j7_j8_front_elems });
                // Explicit J6 is disabled under InitialStateJ7J8 to avoid double counting
                // (WARP3D dielem_a.f:890-930).
                (false, false)
            }
            ResidualFormulation::EigenstrainGradient { include_j_init } => (self.config.include_j_therm, *include_j_init),
            ResidualFormulation::None => (self.config.include_j_therm, false),
        };
        let eig = self.prepare_halo_eigenstrains(cache, want_j_therm, want_j_init)?;
        if self.config.kinematics == KinematicsMode::FiniteStrain {
            if eig.max_thermal > ACTIVE_FIELD_TOL {
                return Err(FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::ActiveThermalStrain));
            }
            if eig.max_initial > ACTIVE_FIELD_TOL {
                return Err(FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::ActiveInitialEigenstrain));
            }
        }
        let j7_j8_inputs = j78_storage.as_ref().map(|s| J7J8Inputs {
            baseline: s.baseline,
            nodal_w_eff: &s.nodal_w_eff,
            nodal_total_strain: &s.nodal_total_strain,
            omit_front_elems: s.omit_front_elems,
            front_elements: &self.front_elements,
        });

        let nodal_eps_thermal = eig.nodal_eps_thermal.as_ref();
        let nodal_eps_initial = eig.nodal_eps_initial.as_ref();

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
                        let j_face_bar = evaluate_j_face_bar(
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
                            KinematicsMode::FiniteStrain,
                        )?;
                        (crate::domain::SmallStrainVolumeJBar { j_mech_bar, j_therm_bar: 0.0, j_init_bar: 0.0 }, j_face_bar)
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
                            nodal_eps_thermal,
                            nodal_eps_initial,
                            j7_j8_inputs.as_ref(),
                        )?;
                        let j_face_bar = evaluate_j_face_bar(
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
                            KinematicsMode::SmallStrain,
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

        Ok((
            FractureStepResult {
                schema_version: RESULT_SCHEMA_VERSION,
                step_index: meta.step_index,
                increment: cache.increment(),
                load_factor: cache.load_factor(),
                kinematics_mode: self.config.kinematics,
                plane_constraint: self.config.plane_constraint,
                summary_ring_range: self.config.summary_ring_range,
                stations: station_results,
            },
            eig,
        ))
    }

    fn check_mechanical_only(&self, cache: &DomainSubsetCache) -> std::result::Result<(), MechanicalOnlyDiagnostic> {
        let mut max_plastic_strain = 0.0_f64;
        let mut max_w_plastic_0 = 0.0_f64;
        let mut max_domain_w_elastic = 0.0_f64;
        let mut max_thermal_strain = 0.0_f64;
        let mut max_initial_eigenstrain = 0.0_f64;

        for elem_label in cache.element_labels() {
            if let Some(pts) = cache.gauss_points(elem_label) {
                for gp in pts {
                    max_plastic_strain = nan_propagating_max(max_plastic_strain, gp.plastic_strain.abs());
                    max_w_plastic_0 = nan_propagating_max(max_w_plastic_0, gp.w_plastic_0.abs());
                    max_domain_w_elastic = nan_propagating_max(max_domain_w_elastic, gp.w_elastic_0.abs());
                    max_thermal_strain = nan_propagating_max(max_thermal_strain, max_norm_inf(&gp.eps_thermal));
                    max_initial_eigenstrain = nan_propagating_max(max_initial_eigenstrain, max_norm_inf(&gp.eps_initial));
                }
            }
        }

        let initial_stress_active = self.ctx.initial_stress_active;
        let baseline_present = matches!(self.config.residual, ResidualFormulation::InitialStateJ7J8 { baseline: Some(_), .. });
        let plasticity_active = !max_plastic_strain.is_finite()
            || !max_w_plastic_0.is_finite()
            || !max_domain_w_elastic.is_finite()
            || max_plastic_strain > 1.0e-12
            || max_w_plastic_0 > 1.0e-12 * nan_propagating_max(max_domain_w_elastic, f64::EPSILON);
        let finite_strain_active = self.config.kinematics == KinematicsMode::FiniteStrain;
        let initial_state_j7_j8_active = matches!(self.config.residual, ResidualFormulation::InitialStateJ7J8 { .. });

        let violated = plasticity_active || finite_strain_active || baseline_present;

        if violated {
            Err(MechanicalOnlyDiagnostic {
                max_plastic_strain,
                max_w_plastic_0,
                max_thermal_strain,
                max_initial_eigenstrain,
                initial_stress_active,
                baseline_present,
                plasticity_active,
                finite_strain_active,
                initial_state_j7_j8_active,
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
                    return Err(FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::EigenstrainGradient));
                }
                ResidualFormulation::InitialStateJ7J8 { .. } => {
                    return Err(FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::InitialStateJ7J8));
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

fn validate_domain_config(config: &DomainConfig) -> Result<()> {
    if config.max_ring < 2 {
        return Err(FractureError::InsufficientRings { requested: config.max_ring, minimum: 2 });
    }
    if config.min_ring < 1 || config.min_ring > config.max_ring {
        return Err(FractureError::InvalidInput(format!("invalid ring range {}..={}", config.min_ring, config.max_ring)));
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
        match config.residual {
            ResidualFormulation::EigenstrainGradient { .. } => {
                return Err(FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::EigenstrainGradient));
            }
            ResidualFormulation::InitialStateJ7J8 { .. } => {
                return Err(FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::InitialStateJ7J8));
            }
            ResidualFormulation::None => {}
        }
    }
    Ok(())
}

fn build_uniform_station(
    ctx: &FractureContext,
    config: &DomainConfig,
    front: &CrackFront,
    node_to_elems: &BTreeMap<u32, Vec<u32>>,
) -> Result<(PreparedStation, BTreeSet<u32>)> {
    if !front.is_collinear(ctx, 1.0e-4)? {
        return Err(FractureError::DegenerateFront(
            "QProfile::UniformFrontAdvance (Type 4) requires a straight, open collinear crack front".to_string(),
        ));
    }
    let origin = ctx.node_coords(front.front_nodes[0])?;
    let p_last = ctx.node_coords(front.front_nodes[front.front_nodes.len() - 1])?;
    let t_raw = match resolve_tangent_override(config.tangent_override.as_ref(), 0)? {
        Some(t) => t,
        None => fem::frame::sub(p_last, origin),
    };
    let hint_vec = config.advance_hint.resolve_for_station(0, origin)?;
    let triad = LocalTriad::from_normal_and_tangent(origin, config.crack_plane_normal, t_raw, hint_vec)?;

    let (ring_plans, halo) = expand_uniform_rings(node_to_elems, ctx, front, config.max_ring);

    let ring1_elements: BTreeSet<u32> = ring_plans[0].elements.iter().copied().collect();
    let mut a_qs = Vec::with_capacity(ring_plans.len());
    for plan in &ring_plans {
        let fq = front_nodal_q_values(front, plan, FrontQOrder::Linear);
        a_qs.push(compute_front_q_area(ctx, front, &fq)?);
    }

    let active_segments: Vec<usize> = (0..front.segment_count()).collect();
    let front_local_segments = build_front_local_segments(ctx, front, &active_segments, &triad)?;

    Ok((
        PreparedStation {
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
        },
        halo,
    ))
}

fn resolve_tangent_override(overrides: Option<&BTreeMap<usize, [f64; 3]>>, station_index: usize) -> Result<Option<[f64; 3]>> {
    let Some(overrides) = overrides else {
        return Ok(None);
    };
    let Some(&t) = overrides.get(&station_index) else {
        return Ok(None);
    };
    fem::frame::unit(t)
        .map(Some)
        .ok_or_else(|| FractureError::DegenerateFront(format!("tangent_override for station {station_index} is zero or non-finite")))
}

fn pointwise_target_corners(style: PointwiseStyle, n_corners: usize) -> Result<Vec<usize>> {
    match style {
        PointwiseStyle::Auto => Ok((0..n_corners).collect()),
        PointwiseStyle::SingleStation(idx) => {
            if idx >= n_corners {
                return Err(FractureError::InvalidInput(format!("PointwiseStyle::SingleStation({idx}) out of range (n_corners={n_corners})")));
            }
            Ok(vec![idx])
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_pointwise_station(
    ctx: &FractureContext,
    config: &DomainConfig,
    front: &CrackFront,
    node_to_elems: &BTreeMap<u32, Vec<u32>>,
    corners: &[usize],
    c_pos: usize,
    order: FrontQOrder,
) -> Result<(PreparedStation, BTreeSet<u32>)> {
    let n_corners = corners.len();
    let front_idx = corners[c_pos];
    let front_node = front.front_nodes[front_idx];
    let origin = ctx.node_coords(front_node)?;
    let t_raw = match resolve_tangent_override(config.tangent_override.as_ref(), c_pos)? {
        Some(t) => t,
        None => compute_station_tangent(front, ctx, front_idx, None)?,
    };
    let hint_vec = config.advance_hint.resolve_for_station(c_pos, origin)?;
    let triad = LocalTriad::from_normal_and_tangent(origin, config.crack_plane_normal, t_raw, hint_vec)?;

    let (kind, left_idx, right_idx) = if front.closed_loop {
        let prev_c = if c_pos == 0 { n_corners - 1 } else { c_pos - 1 };
        let next_c = (c_pos + 1) % n_corners;
        (StationKind::PointwiseType2, Some(corners[prev_c]), Some(corners[next_c]))
    } else if c_pos == 0 {
        (StationKind::PointwiseType1, None, Some(corners[1]))
    } else if c_pos + 1 == n_corners {
        (StationKind::PointwiseType3, Some(corners[c_pos - 1]), None)
    } else {
        (StationKind::PointwiseType2, Some(corners[c_pos - 1]), Some(corners[c_pos + 1]))
    };

    let (ring_plans, halo) = expand_pointwise_rings(node_to_elems, ctx, front, kind, left_idx, front_idx, right_idx, config.max_ring);

    let ring1_elements: BTreeSet<u32> = ring_plans[0].elements.iter().copied().collect();
    let mut a_qs = Vec::with_capacity(ring_plans.len());
    for plan in &ring_plans {
        let fq = front_nodal_q_values(front, plan, order);
        a_qs.push(compute_front_q_area(ctx, front, &fq)?);
    }

    // Curvature fit from neighboring front nodes. On quadratic fronts whose midside nodes lie on
    // the curve, keep the tight 5-point interleaved stencil; when any midside node sits on the
    // straight chord (e.g. CollapsedQuarterPoint), fall back to on-curve corners to avoid quartic
    // oscillation that can flip curvature and drive h3 = 1 + kappa * x_signed <= 0.
    let cur_indices = collect_curvature_indices(ctx, front, corners, c_pos)?;
    let mut local_xz = Vec::with_capacity(cur_indices.len());
    for idx in cur_indices {
        let p_loc = triad.point_to_local(ctx.node_coords(front.front_nodes[idx])?);
        local_xz.push([p_loc[0], p_loc[2]]);
    }
    let seg_len = front.total_length / f64::from(u32::try_from(front.segment_count().max(1)).unwrap_or(u32::MAX));
    let curvature = fit_station_curvature(&local_xz, seg_len, config.curvature_mode);

    let active_segments = station_active_segments(front, c_pos, n_corners);
    let front_local_segments = build_front_local_segments(ctx, front, &active_segments, &triad)?;

    Ok((
        PreparedStation {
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
        },
        halo,
    ))
}

fn verify_homogeneous_domain(ctx: &FractureContext, halo_elements: &[u32]) -> Result<(f64, f64)> {
    let mut ref_e_nu: Option<(f64, f64)> = None;
    for &elem_label in halo_elements {
        let entry = ctx.elements.get(&elem_label).ok_or_else(|| FractureError::InvalidInput(format!("missing halo element {elem_label}")))?;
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
    ref_e_nu.ok_or_else(|| FractureError::DegenerateFront("no elements found in Ring 1..=N+1 halo".to_string()))
}

/// Relative midpoint deviation below which a quadratic front segment's midside node is treated
/// as a straight-chord midpoint (e.g. `CollapsedQuarterPoint`) rather than an on-curve node.
/// Set to `1e-6` so `f32` or 7-digit ASCII exports of chord midpoints are also caught while
/// remaining orders of magnitude below curved-front sagittas (even 1,000 segments around a
/// circle have `s/L ≈ 7.8e-4`).
const CHORD_MIDPOINT_REL_TOL: f64 = 1.0e-6;

fn collect_curvature_indices(ctx: &FractureContext, front: &CrackFront, corners: &[usize], c_pos: usize) -> Result<Vec<usize>> {
    let front_idx = corners[c_pos];
    let interleaved = select_stencil_positions(front.front_nodes.len(), front_idx, front.closed_loop);
    if front.front_order == FrontOrder::Quadratic && stencil_has_chord_midpoint(ctx, front, &interleaved)? {
        let positions = select_stencil_positions(corners.len(), c_pos, front.closed_loop);
        return Ok(positions.into_iter().map(|i| corners[i]).collect());
    }
    Ok(interleaved)
}

fn select_stencil_positions(n: usize, pos: usize, closed_loop: bool) -> Vec<usize> {
    if closed_loop {
        if n >= 5 {
            vec![(pos + n - 2) % n, (pos + n - 1) % n, pos, (pos + 1) % n, (pos + 2) % n]
        } else if n >= 3 {
            vec![(pos + n - 1) % n, pos, (pos + 1) % n]
        } else {
            (0..n).collect()
        }
    } else if pos >= 2 && pos + 2 < n {
        vec![pos - 2, pos - 1, pos, pos + 1, pos + 2]
    } else if pos >= 1 && pos + 1 < n {
        vec![pos - 1, pos, pos + 1]
    } else if pos == 0 && n >= 3 {
        vec![0, 1, 2]
    } else if pos + 1 == n && n >= 3 {
        vec![n - 3, n - 2, n - 1]
    } else {
        (pos < n).then_some(pos).into_iter().collect()
    }
}

fn stencil_has_chord_midpoint(ctx: &FractureContext, front: &CrackFront, indices: &[usize]) -> Result<bool> {
    let n = front.front_nodes.len();
    for &idx in indices {
        if idx % 2 == 0 {
            continue;
        }
        let seg = idx / 2;
        let p0 = ctx.node_coords(front.front_nodes[2 * seg])?;
        let pm = ctx.node_coords(front.front_nodes[idx])?;
        let p2_idx = (2 * seg + 2) % n;
        let p2 = ctx.node_coords(front.front_nodes[p2_idx])?;
        let chord_len = fem::frame::norm(fem::frame::sub(p2, p0));
        if chord_len <= 1.0e-30 {
            continue;
        }
        let chord_mid = [0.5 * (p0[0] + p2[0]), 0.5 * (p0[1] + p2[1]), 0.5 * (p0[2] + p2[2])];
        let dev = fem::frame::norm(fem::frame::sub(pm, chord_mid));
        if dev <= CHORD_MIDPOINT_REL_TOL * chord_len {
            return Ok(true);
        }
    }
    Ok(false)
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

fn nan_propagating_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

fn max_norm_inf(v: &[f64; 6]) -> f64 {
    v.iter().copied().map(f64::abs).fold(0.0, nan_propagating_max)
}

fn check_finite(val: f64, field: &str, station_index: Option<usize>) -> Result<()> {
    if val.is_finite() {
        Ok(())
    } else {
        let msg = match station_index {
            Some(idx) => format!("non-finite fracture result field `{field}` at station {idx}"),
            None => format!("non-finite fracture result field `{field}`"),
        };
        Err(FractureError::InvalidInput(msg))
    }
}

fn verify_step_result_finite(res: &FractureStepResult) -> Result<()> {
    check_finite(res.load_factor, "load_factor", None)?;
    for st in &res.stations {
        let si = Some(st.station_index);
        for &c in &st.coords {
            check_finite(c, "coords", si)?;
        }
        check_finite(st.arc_length, "arc_length", si)?;
        for &c in &st.triad.origin {
            check_finite(c, "triad.origin", si)?;
        }
        for row in &st.triad.axes {
            for &c in row {
                check_finite(c, "triad.axes", si)?;
            }
        }
        check_finite(st.kappa, "kappa", si)?;
        check_finite(st.e33, "e33", si)?;
        check_finite(st.j_mean, "j_mean", si)?;
        check_finite(st.k_j, "k_j", si)?;
        if let Some(spread) = st.ring_spread_pct {
            check_finite(spread, "ring_spread_pct", si)?;
        }
        for r in &st.rings {
            check_finite(r.j_mech, "rings.j_mech", si)?;
            check_finite(r.j_therm, "rings.j_therm", si)?;
            check_finite(r.j_init_or_j7_j8, "rings.j_init_or_j7_j8", si)?;
            check_finite(r.j_face, "rings.j_face", si)?;
            check_finite(r.j_total, "rings.j_total", si)?;
            check_finite(r.a_q, "rings.a_q", si)?;
            check_finite(r.symmetry_factor, "rings.symmetry_factor", si)?;
        }
        match &st.interaction {
            InteractionOutcome::NotRequested => {}
            InteractionOutcome::Computed(int) => {
                check_finite(int.k_i, "interaction.k_i", si)?;
                check_finite(int.k_ii, "interaction.k_ii", si)?;
                check_finite(int.k_iii, "interaction.k_iii", si)?;
                check_finite(int.t_11, "interaction.t_11", si)?;
                check_finite(int.t_33, "interaction.t_33", si)?;
                check_finite(int.j_from_k, "interaction.j_from_k", si)?;
                if let Some(err) = int.energy_consistency_rel_err {
                    check_finite(err, "interaction.energy_consistency_rel_err", si)?;
                }
                for r in &int.rings {
                    check_finite(r.k_i, "interaction.rings.k_i", si)?;
                    check_finite(r.k_ii, "interaction.rings.k_ii", si)?;
                    check_finite(r.k_iii, "interaction.rings.k_iii", si)?;
                    check_finite(r.t_11, "interaction.rings.t_11", si)?;
                    check_finite(r.t_33, "interaction.rings.t_33", si)?;
                    for (name, arr_opt) in [
                        ("interaction.rings.i_mech", r.i_mech),
                        ("interaction.rings.i_therm", r.i_therm),
                        ("interaction.rings.i_init", r.i_init),
                        ("interaction.rings.i_face", r.i_face),
                    ] {
                        if let Some(arr) = arr_opt {
                            for &v in &arr {
                                check_finite(v, name, si)?;
                            }
                        }
                    }
                }
            }
            InteractionOutcome::Inapplicable(diag) => {
                check_finite(diag.max_plastic_strain, "interaction.diag.max_plastic_strain", si)?;
                check_finite(diag.max_w_plastic_0, "interaction.diag.max_w_plastic_0", si)?;
                check_finite(diag.max_thermal_strain, "interaction.diag.max_thermal_strain", si)?;
                check_finite(diag.max_initial_eigenstrain, "interaction.diag.max_initial_eigenstrain", si)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "driver/tests.rs"]
mod tests;
