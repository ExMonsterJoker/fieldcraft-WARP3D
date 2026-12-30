//! Tier 1 verification for linear-elastic interaction integrals with Step-0 `InitialFields::stress`.

mod common;

use std::collections::BTreeMap;
use std::f64::consts::PI;

use fem::initial::InitialFields;
use fem::quadrature::Rule;
use fem::snapshot::GaussPointSnapshot;
use fracture_engine::domain::isotropic_elastic_strain_voigt6;
use fracture_engine::{
    AdvanceHint, CurvatureMode, DEFAULT_BOX_TOL_RELAT, DomainConfig, FaceTractionField, FieldCraftContext, FractureStepResult, FrontOrder,
    FrontQOrder, InteractionOutcome, KinematicsMode, PlaneConstraint, PointwiseStyle, PreparedDomain, QProfile, ResidualFormulation, StepMetadata,
    SymmetryPlane, apply_consistent_face_tractions,
};
use model::{BoundaryCondition, Directional, Elastic, ElementFace, Formulation, Material, NonlinearStatic, Procedure, Step, Target, Thermal};
use solver::{Limits, NonlinearOptions, solve_nonlinear_with};

use crate::common::{CrackMeshFixture, add_grouped_nodal_temperatures, build_secp_hex20, load_gzip_json_verified};

const E: f64 = 200_000.0;
const NU: f64 = 0.30;
const MANIFEST_MESHES: &str = "crates/fracture_engine/tests/fixtures/meshes/manifest.json";

fn negate_voigt6(v: [f64; 6]) -> [f64; 6] {
    [-v[0], -v[1], -v[2], -v[3], -v[4], -v[5]]
}

fn solve_slanted_mixed_mode(
    fix: &CrackMeshFixture,
    formulation: Formulation,
    use_initial_stress: bool,
    stress_fn: impl Fn([f64; 3]) -> [f64; 6],
) -> FractureStepResult {
    let beta = 30.0_f64.to_radians();
    let (sb, cb) = beta.sin_cos();

    let mat = Material { elastic: Some(Elastic::Isotropic { young: E, poisson: NU }), ..Material::default() };
    let mut m = fix.to_model_with_formulation(mat, formulation);
    m.add_boundary_condition(
        "z_min",
        BoundaryCondition::Displacement { target: Target::Set("z_min".into()), values: [None, None, Some(0.0), None, None, None] },
    )
    .unwrap();
    m.add_boundary_condition(
        "z_max",
        BoundaryCondition::Displacement { target: Target::Set("z_max".into()), values: [None, None, Some(0.0), None, None, None] },
    )
    .unwrap();
    m.add_boundary_condition(
        "pin_0",
        BoundaryCondition::Displacement { target: Target::Set("pin_0".into()), values: [Some(0.0), Some(0.0), None, None, None, None] },
    )
    .unwrap();
    m.add_boundary_condition(
        "pin_1",
        BoundaryCondition::Displacement { target: Target::Set("pin_1".into()), values: [None, Some(0.0), None, None, None, None] },
    )
    .unwrap();

    let mut step = Step::new(
        "Step0",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("z_min".into());
    step.boundary_conditions.insert("z_max".into());
    step.boundary_conditions.insert("pin_0".into());
    step.boundary_conditions.insert("pin_1".into());
    m.add_step(step, None).unwrap();

    let pts = Rule::Hex(3).points();
    let mut stress_map = BTreeMap::new();
    let mut eig_map = BTreeMap::new();
    for (&elbl, el) in m.elements() {
        let mut xyz = [[0.0_f64; 3]; 20];
        for (a, &nid) in el.nodes.iter().enumerate() {
            xyz[a] = m.node(nid).unwrap().xyz;
        }
        let mut s_vals = Vec::with_capacity(pts.len());
        let mut e_vals = Vec::with_capacity(pts.len());
        for pt in &pts {
            let sh = fem::shape::hex20(pt.xi);
            let mut xyz_gp = [0.0_f64; 3];
            for (a, &na) in sh.values().iter().enumerate() {
                for c in 0..3 {
                    xyz_gp[c] += na * xyz[a][c];
                }
            }
            let s0 = stress_fn(xyz_gp);
            s_vals.push(s0);
            if !use_initial_stress {
                e_vals.push(negate_voigt6(isotropic_elastic_strain_voigt6(s0, E, NU)));
            }
        }
        stress_map.insert(elbl, s_vals);
        if !use_initial_stress {
            eig_map.insert(elbl, e_vals);
        }
    }
    let init = InitialFields { stress: Some(stress_map), eigenstrain: (!use_initial_stress).then_some(eig_map) };

    let ctx = FieldCraftContext::from_model(&m, "Step0", &[], use_initial_stress).unwrap();
    let residual = if use_initial_stress {
        ResidualFormulation::InitialStateJ7J8 { baseline: None, omit_j7_j8_front_elems: false }
    } else {
        ResidualFormulation::EigenstrainGradient { include_j_init: true }
    };
    let domain = PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [-sb, cb, 0.0],
            advance_hint: AdvanceHint::Direction([cb, sb, 0.0]),
            tangent_override: None,
            curvature_mode: CurvatureMode::Auto,
            q_profile: QProfile::PointwiseStation { style: PointwiseStyle::Auto, order: FrontQOrder::Linear, include_midside_stations: false },
            min_ring: 1,
            max_ring: 5,
            summary_ring_range: (2, 5),
            symmetry: SymmetryPlane::None,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            residual,
            include_j_therm: false,
            box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        },
    )
    .unwrap();

    let mut out: Option<FractureStepResult> = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        out = Some(domain.evaluate_all(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?);
        Ok(())
    };
    let res = solve_nonlinear_with(
        &m,
        Some("Step0"),
        &Limits::default(),
        NonlinearOptions { initial: Some(&init), observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();
    if let Some(step0) = res.nonlinear.as_ref().and_then(|n| n.step0.as_ref()) {
        assert!(step0.iterations.last().unwrap().force < 1.0e-8);
    }
    out.unwrap()
}

#[test]
fn tier1_free_body_uniform_initial_stress_zero_identity() {
    let w = 100.0;
    let fix = build_secp_hex20(w, 200.0, 20.0, 20.0, 8);
    let mat = Material { elastic: Some(Elastic::Isotropic { young: E, poisson: NU }), ..Material::default() };
    let mut m = fix.to_model(mat);
    // Rigid-body constraints matching uniform plane-strain free expansion for sigma0 = (s11, 0, nu*s11)
    m.add_boundary_condition(
        "fix_z",
        BoundaryCondition::Displacement { target: Target::Set("all_z".into()), values: [None, None, Some(0.0), None, None, None] },
    )
    .unwrap();
    m.add_boundary_condition(
        "fix_lig",
        BoundaryCondition::Displacement { target: Target::Set("ligament".into()), values: [None, Some(0.0), None, None, None, None] },
    )
    .unwrap();
    m.add_boundary_condition(
        "fix_pin_x",
        BoundaryCondition::Displacement { target: Target::Set("pin_x".into()), values: [Some(0.0), None, None, None, None, None] },
    )
    .unwrap();

    let mut step = Step::new(
        "FreeBody",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("fix_z".into());
    step.boundary_conditions.insert("fix_lig".into());
    step.boundary_conditions.insert("fix_pin_x".into());
    m.add_step(step, None).unwrap();

    // Uniform sigma^0 parallel to the crack plane (sigma^0_yy = 0, traction-free on crack faces)
    let sig0_11 = 100.0;
    let sigma0 = [sig0_11, 0.0, NU * sig0_11, 0.0, 0.0, 0.0];
    let mut stress_map = BTreeMap::new();
    for &elbl in m.elements().keys() {
        stress_map.insert(elbl, vec![sigma0; 27]);
    }
    let init = InitialFields { stress: Some(stress_map), eigenstrain: None };

    let ctx = FieldCraftContext::from_model(&m, "FreeBody", &[], true).unwrap();
    let dom = PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 6,
            summary_ring_range: (3, 6),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            residual: ResidualFormulation::InitialStateJ7J8 { baseline: None, omit_j7_j8_front_elems: false },
            include_j_therm: false,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let mut out: Option<FractureStepResult> = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        if out.is_none() {
            out = Some(dom.evaluate_all(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?);
        }
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("FreeBody"),
        &Limits::default(),
        NonlinearOptions { initial: Some(&init), observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();

    let res = out.unwrap();
    let InteractionOutcome::Computed(int_res) = &res.stations[0].interaction else {
        panic!("expected Computed interaction outcome");
    };
    assert!(int_res.k_i.abs() < 1.0e-5, "k_i={}", int_res.k_i);
    assert!(int_res.k_ii.abs() < 1.0e-10, "k_ii={}", int_res.k_ii);
    assert!(int_res.k_iii.abs() < 1.0e-10, "k_iii={}", int_res.k_iii);
    assert!(int_res.t_11.abs() < 1.0e-5, "t_11={}", int_res.t_11);
    assert!(int_res.t_33.abs() < 1.0e-5, "t_33={}", int_res.t_33);
}

#[test]
fn tier1_clamped_uniform_initial_stress_plane_strain_identity() {
    let w = 100.0;
    let fix = build_secp_hex20(w, 200.0, 20.0, 20.0, 8);
    let mat = Material { elastic: Some(Elastic::Isotropic { young: E, poisson: NU }), ..Material::default() };
    let m = fix.to_model(mat);
    let mut step = Step::new("Clamped", Procedure::Static {});
    step.output.clear();
    let mut m = m;
    m.add_step(step, None).unwrap();

    let sig0_11 = 100.0;
    let sigma0 = [sig0_11, 0.0, NU * sig0_11, 0.0, 0.0, 0.0];
    let ctx = FieldCraftContext::from_model(&m, "Clamped", &[], true).unwrap();
    let snap = fracture_engine::AnalyticalSnapshot::from_fields(
        &ctx,
        1.0,
        1,
        |xyz| fem::snapshot::GaussPointData {
            xyz_ref: xyz,
            f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sigma: sigma0,
            w_elastic_0: 0.5 * (sigma0[0] * sig0_11 * (1.0 - NU * NU) / E),
            w_plastic_0: 0.0,
            plastic_strain: 0.0,
            eps_thermal: [0.0; 6],
            eps_initial: [0.0; 6],
        },
        |_| [0.0; 3],
    )
    .unwrap();

    let dom = PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 6,
            summary_ring_range: (3, 6),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            residual: ResidualFormulation::InitialStateJ7J8 { baseline: None, omit_j7_j8_front_elems: false },
            include_j_therm: false,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let res = dom.evaluate_all(&snap, StepMetadata { step_index: 0 }).unwrap();
    let InteractionOutcome::Computed(int_res) = &res.stations[0].interaction else {
        panic!("expected Computed interaction outcome");
    };
    assert!(int_res.k_i.abs() < 1.0e-10, "k_i={}", int_res.k_i);
    assert!(int_res.k_ii.abs() < 1.0e-10, "k_ii={}", int_res.k_ii);
    assert!(int_res.k_iii.abs() < 1.0e-10, "k_iii={}", int_res.k_iii);
    assert!((int_res.t_11 - sig0_11).abs() < 1.0e-10, "t_11={} vs {}", int_res.t_11, sig0_11);
    assert!((int_res.t_33 - NU * sig0_11).abs() < 1.0e-10, "t_33={} vs {}", int_res.t_33, NU * sig0_11);
}

#[test]
fn tier1_initial_stress_eigenstrain_exact_equivalence_and_hybrid() {
    let fix: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm02_slanted_beta30").unwrap();
    let half_w = fix.geometry["half_w"];

    // Non-uniform 3D initial stress field exciting Mode I, II, III, T_11, and T_33
    let stress_fn = |xyz: [f64; 3]| -> [f64; 6] {
        let xr = xyz[0] / half_w;
        let yr = xyz[1] / half_w;
        let sxx = 40.0 * (1.0 - 2.0 * yr * yr);
        let syy = 80.0 * (1.0 - 3.0 * xr * xr);
        let szz = NU * (sxx + syy) + 25.0 * xr;
        let sxy = 30.0 * xr * yr;
        let sxz = 20.0 * (1.0 - yr * yr);
        let syz = 35.0 * xr;
        [sxx, syy, szz, sxy, sxz, syz]
    };

    // Standard displacement formulation: exact (<= 1e-11 relative) equivalence
    let r_stress = solve_slanted_mixed_mode(&fix, Formulation::default(), true, stress_fn);
    let r_eig = solve_slanted_mixed_mode(&fix, Formulation::default(), false, stress_fn);
    assert_eq!(r_stress.stations.len(), r_eig.stations.len());
    for (ss, se) in r_stress.stations.iter().zip(&r_eig.stations) {
        let (InteractionOutcome::Computed(is), InteractionOutcome::Computed(ie)) = (&ss.interaction, &se.interaction) else {
            panic!("expected Computed interaction outcomes");
        };
        let k_scale = (ie.k_i * ie.k_i + ie.k_ii * ie.k_ii + ie.k_iii * ie.k_iii).sqrt().max(1.0);
        let k_tol = 1.0e-11 * k_scale;
        // T-stress scales with E' ≈ 2.2e5 MPa, amplifying ~6e-15 strain rounding (centered extrap.rs
        // Jacobian vs uncentered fem::element::jacobian) to ~1.4e-9 MPa; scale against the O(100 MPa)
        // applied initial stress rather than a cancelled local T value.
        let t_tol = 1.0e-10 * ie.t_11.abs().max(ie.t_33.abs()).max(100.0);
        let j_tol = 1.0e-10 * ie.j_from_k.abs().max(1.0);
        assert!((is.k_i - ie.k_i).abs() <= k_tol, "k_i diff: {} vs {}", is.k_i, ie.k_i);
        assert!((is.k_ii - ie.k_ii).abs() <= k_tol, "k_ii diff: {} vs {}", is.k_ii, ie.k_ii);
        assert!((is.k_iii - ie.k_iii).abs() <= k_tol, "k_iii diff: {} vs {}", is.k_iii, ie.k_iii);
        assert!((is.t_11 - ie.t_11).abs() <= t_tol, "t_11 diff: {} vs {}", is.t_11, ie.t_11);
        assert!((is.t_33 - ie.t_33).abs() <= t_tol, "t_33 diff: {} vs {}", is.t_33, ie.t_33);
        assert!((is.j_from_k - ie.j_from_k).abs() <= j_tol, "j_from_k diff: {} vs {}", is.j_from_k, ie.j_from_k);
    }

    // Formulation::Hybrid: volumetric stress is L2-projected onto element pressure modes while
    // eps_tot is pointwise, leaving (theta_v - theta_v_bar)/3 * I in recovered eps_init_eff.
    // Outer-ring K_I/K_II/K_III remain accurate (< 0.5% on K, < 1% on j_from_k), while
    // front-node T_11/T_33 pick up the singular Ring-1 volumetric projection residual.
    let hybrid_form = Formulation { hybrid: true, ..Formulation::default() };
    let r_hyb_s = solve_slanted_mixed_mode(&fix, hybrid_form, true, stress_fn);
    let r_hyb_e = solve_slanted_mixed_mode(&fix, hybrid_form, false, stress_fn);
    for (ss, se) in r_hyb_s.stations.iter().zip(&r_hyb_e.stations) {
        let (InteractionOutcome::Computed(is), InteractionOutcome::Computed(ie)) = (&ss.interaction, &se.interaction) else {
            panic!("expected Computed interaction outcomes for Hybrid");
        };
        let scale_k = ie.k_i.abs().max(ie.k_ii.abs()).max(ie.k_iii.abs()).max(1.0);
        assert!((is.k_i - ie.k_i).abs() / scale_k < 0.005, "Hybrid k_i mismatch: {} vs {}", is.k_i, ie.k_i);
        assert!((is.k_ii - ie.k_ii).abs() / scale_k < 0.005, "Hybrid k_ii mismatch: {} vs {}", is.k_ii, ie.k_ii);
        assert!((is.k_iii - ie.k_iii).abs() / scale_k < 0.005, "Hybrid k_iii mismatch: {} vs {}", is.k_iii, ie.k_iii);
        let j_err = (is.j_from_k - ie.j_from_k).abs() / ie.j_from_k.abs().max(1.0e-12);
        assert!(j_err < 0.01, "Hybrid j_from_k mismatch: {} vs {} ({:.3}%)", is.j_from_k, ie.j_from_k, 100.0 * j_err);
    }
}

#[test]
fn tier1_combined_initial_stress_thermal_face_pressure_superposition() {
    let w = 100.0;
    let a = 20.0;
    let alpha = 1.2e-5;
    let fix = build_secp_hex20(w, 200.0, 20.0, a, 8);

    let run_case = |with_face: bool, with_thermal: bool, with_init_stress: bool| -> FractureStepResult {
        let mat = Material {
            elastic: Some(Elastic::Isotropic { young: E, poisson: NU }),
            thermal: with_thermal.then_some(Thermal {
                expansion: Some(Directional::Isotropic(alpha)),
                reference_temperature: 293.15,
                ..Thermal::default()
            }),
            ..Material::default()
        };
        let mut m = fix.to_model(mat);
        m.add_boundary_condition(
            "fix_z",
            BoundaryCondition::Displacement { target: Target::Set("all_z".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
        m.add_boundary_condition(
            "fix_lig",
            BoundaryCondition::Displacement { target: Target::Set("ligament".into()), values: [None, Some(0.0), None, None, None, None] },
        )
        .unwrap();
        m.add_boundary_condition(
            "fix_pin_x",
            BoundaryCondition::Displacement { target: Target::Set("pin_x".into()), values: [Some(0.0), None, None, None, None, None] },
        )
        .unwrap();

        let mut step = Step::new(
            "Combined",
            Procedure::NonlinearStatic(NonlinearStatic {
                nonlinear_geometry: false,
                initial_increment: 1.0,
                max_increments: 1,
                ..NonlinearStatic::default()
            }),
        );
        step.output.clear();
        step.boundary_conditions.insert("fix_z".into());
        step.boundary_conditions.insert("fix_lig".into());
        step.boundary_conditions.insert("fix_pin_x".into());

        let mut tsets = Vec::new();
        if with_face {
            let cf_faces: Vec<ElementFace> = fix.face_sets["crack_face"].iter().map(|&(element, face)| ElementFace { element, face }).collect();
            tsets.push(apply_consistent_face_tractions(&mut m, &mut step, &cf_faces, FaceTractionField::pressure(|_| 40.0), "cf_p").unwrap());
        }
        if with_thermal {
            add_grouped_nodal_temperatures(&mut m, &mut step, |xyz| 293.15 - 150.0 * (xyz[0] / w - 0.5).powi(2));
        }
        m.add_step(step, None).unwrap();

        let init = with_init_stress.then(|| {
            let pts = Rule::Hex(3).points();
            let mut stress_map = BTreeMap::new();
            for (&elbl, el) in m.elements() {
                let mut xyz = [[0.0_f64; 3]; 20];
                for (k, &nid) in el.nodes.iter().enumerate() {
                    xyz[k] = m.node(nid).unwrap().xyz;
                }
                let mut s_vals = Vec::with_capacity(pts.len());
                for pt in &pts {
                    let sh = fem::shape::hex20(pt.xi);
                    let mut x_gp = 0.0;
                    for (k, &nk) in sh.values().iter().enumerate() {
                        x_gp += nk * xyz[k][0];
                    }
                    let syy = 80.0 * (2.0 * PI * x_gp / w).cos();
                    s_vals.push([0.0, syy, NU * syy, 0.0, 0.0, 0.0]);
                }
                stress_map.insert(elbl, s_vals);
            }
            InitialFields { stress: Some(stress_map), eigenstrain: None }
        });

        let tset_refs: Vec<_> = tsets.iter().collect();
        let ctx = FieldCraftContext::from_model_with_tractions(&m, "Combined", &[], &tset_refs, with_init_stress).unwrap();
        let residual = if with_init_stress {
            ResidualFormulation::InitialStateJ7J8 { baseline: None, omit_j7_j8_front_elems: false }
        } else {
            ResidualFormulation::None
        };
        let domain = PreparedDomain::new(
            &ctx,
            DomainConfig {
                front_nodes: fix.front_nodes.clone(),
                closed_loop: false,
                front_order: FrontOrder::Quadratic,
                crack_plane_normal: [0.0, 1.0, 0.0],
                advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
                q_profile: QProfile::UniformFrontAdvance,
                min_ring: 1,
                max_ring: 6,
                summary_ring_range: (3, 6),
                symmetry: SymmetryPlane::CrackPlaneX2,
                kinematics: KinematicsMode::SmallStrain,
                plane_constraint: PlaneConstraint::PlaneStrain,
                residual,
                include_j_therm: with_thermal,
                ..DomainConfig::default()
            },
        )
        .unwrap();

        let mut out: Option<FractureStepResult> = None;
        let mut out_repeat: Option<FractureStepResult> = None;
        let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
            let r1 = domain.evaluate_all(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            let r2 = domain.evaluate_all(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            out = Some(r1);
            out_repeat = Some(r2);
            Ok(())
        };
        solve_nonlinear_with(
            &m,
            Some("Combined"),
            &Limits::default(),
            NonlinearOptions { initial: init.as_ref(), observer: Some(&mut observer), ..Default::default() },
        )
        .unwrap();
        let a = out.unwrap();
        let b = out_repeat.unwrap();
        if let (InteractionOutcome::Computed(ia), InteractionOutcome::Computed(ib)) = (&a.stations[0].interaction, &b.stations[0].interaction) {
            assert_eq!(ia.k_i.to_bits(), ib.k_i.to_bits());
            assert_eq!(ia.k_ii.to_bits(), ib.k_ii.to_bits());
            assert_eq!(ia.k_iii.to_bits(), ib.k_iii.to_bits());
            assert_eq!(ia.t_11.to_bits(), ib.t_11.to_bits());
            assert_eq!(ia.t_33.to_bits(), ib.t_33.to_bits());
            assert_eq!(ia.j_from_k.to_bits(), ib.j_from_k.to_bits());
        }
        a
    };

    let r_mech = run_case(true, false, false);
    let r_therm = run_case(false, true, false);
    let r_init = run_case(false, false, true);
    let r_all = run_case(true, true, true);

    let InteractionOutcome::Computed(im) = &r_mech.stations[0].interaction else {
        panic!("expected Computed mech");
    };
    let InteractionOutcome::Computed(it) = &r_therm.stations[0].interaction else {
        panic!("expected Computed therm");
    };
    let InteractionOutcome::Computed(ii) = &r_init.stations[0].interaction else {
        panic!("expected Computed init");
    };
    let InteractionOutcome::Computed(ia) = &r_all.stations[0].interaction else {
        panic!("expected Computed combined");
    };

    assert!(im.k_i > 0.0 && it.k_i > 0.0 && ii.k_i > 0.0);
    let k_sum = im.k_i + it.k_i + ii.k_i;
    let rel_sup = (ia.k_i - k_sum).abs() / ia.k_i.abs();
    assert!(rel_sup < 1.0e-6, "superposition mismatch: K_total={} vs sum={} (rel_err={:.3e})", ia.k_i, k_sum, rel_sup);
    let ec_err = ia.energy_consistency_rel_err.unwrap();
    assert!(ec_err < 0.015, "combined energy_consistency_rel_err={:.4} >= 1.5%", ec_err);
    assert!(ia.rings.iter().all(|r| r.i_therm.is_some() && r.i_init.is_some() && r.i_face.is_some()));
}
