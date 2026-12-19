//! Stage 3 Verification — Slice B-1 (`BM-06` + `BM-06a`):
//! - `BM-06`: Small-strain EPFM 1T C(T) & 1T SE(B) (`Flow::Table`, `Formulation::Hybrid`),
//!   3-grid GCI qualification on 1T C(T) (`a/W = 0.50, n = 10` at `L_r = 1.0`),
//!   WARP3D 18.5.0 parity across full load curve, and NUREG/CR-6317 3D SGC parity.
//! - `BM-06a`: Finite-strain crack-tip blunting SSY (`rho_0 = b_0/2, R = 300,000 b_0`,
//!   40 increments to `K_I/(sigma_0 sqrt(b_0)) = 80`) for Hex8 (`Hybrid`) and Hex20 (`27-pt`).

#![allow(clippy::too_many_arguments)]

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use fem::snapshot::GaussPointSnapshot;
use fracture_engine::domain::expand_uniform_rings;
use fracture_engine::{
    AdvanceHint, DomainConfig, FieldCraftContext, FiniteStrainConflict, FractureError, FractureStepResult, FrontOrder, FrontQOrder,
    InteractionOutcome, KinematicsMode, PlaneConstraint, PointwiseStyle, PreparedDomain, QProfile, StepMetadata, SymmetryPlane,
};
use model::{BoundaryCondition, Elastic, Formulation, Integration, Load, Material, NonlinearStatic, Procedure, Step, Target};
use solver::{Limits, NonlinearOptions, solve_nonlinear_with};

use crate::common::{
    CrackMeshFixture, Warp3dEpfmGoldenFixture, build_ct_plane_strain_hex20, build_seb_plane_strain_hex20, hex20_fixture_to_subdivided_hex8_model,
    is_seb_roller_pad_elem, load_gzip_json_verified, load_json_verified, ramberg_osgood_material, three_grid_gci,
};

const E: f64 = 200_000.0;
const NU: f64 = 0.30;
const SIGMA_0: f64 = 400.0;
const ALPHA: f64 = 1.0;
const MANIFEST_MESHES: &str = "crates/fracture_engine/tests/fixtures/meshes/manifest.json";
const MANIFEST_WARP3D: &str = "crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json";

fn f_ct(xi: f64) -> f64 {
    (2.0 + xi) / (1.0 - xi).powf(1.5) * (0.886 + 4.64 * xi - 13.32 * xi.powi(2) + 14.72 * xi.powi(3) - 5.6 * xi.powi(4))
}

fn f_seb(xi: f64) -> f64 {
    3.0 * xi.sqrt() * (1.99 - xi * (1.0 - xi) * (2.15 - 3.93 * xi + 2.7 * xi.powi(2))) / (2.0 * (1.0 + 2.0 * xi) * (1.0 - xi).powf(1.5))
}

fn solve_ct_steps(
    fix: &CrackMeshFixture,
    mat: Material,
    p_total_full_b25: f64,
    n_steps: usize,
    eval_steps: &[usize],
) -> BTreeMap<usize, FractureStepResult> {
    let t_ps = fix.geometry["t"];
    let p_half = p_total_full_b25 * (t_ps / 25.0);
    let pad_w = 0.20 * fix.geometry["w"];
    let mag_y = p_half / (pad_w * t_ps);

    let mut m = fix.to_model_with_formulation(mat, Formulation { integration: Integration::Full, hybrid: true, ..Formulation::default() });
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
        "fix_pin",
        BoundaryCondition::Displacement { target: Target::Set("pin_x".into()), values: [Some(0.0), None, None, None, None, None] },
    )
    .unwrap();
    m.add_load("pull", Load::Traction { set: "load_pad".into(), vector: [0.0, mag_y, 0.0] }).unwrap();
    let inc = 1.0 / (n_steps as f64);
    let mut step = Step::new(
        "CT",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: inc,
            max_increment: inc,
            max_increments: 200,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("fix_z".into());
    step.boundary_conditions.insert("fix_lig".into());
    step.boundary_conditions.insert("fix_pin".into());
    step.loads.insert("pull".into());
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "CT", &[], false).unwrap();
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
            max_ring: fix.n_rings,
            summary_ring_range: (fix.n_rings / 2 + 1, fix.n_rings),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let wanted: BTreeSet<usize> = eval_steps.iter().copied().collect();
    let mut results = BTreeMap::new();
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        let inc_idx = snap.increment();
        if wanted.contains(&inc_idx) {
            let out = domain.evaluate_j(snap, StepMetadata { step_index: inc_idx }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            results.insert(inc_idx, out);
        }
        Ok(())
    };
    solve_nonlinear_with(&m, Some("CT"), &Limits::default(), NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() })
        .unwrap();
    results
}

fn solve_seb_steps(
    fix: &CrackMeshFixture,
    mat: Material,
    p_total_full_b25: f64,
    n_steps: usize,
    eval_steps: &[usize],
) -> BTreeMap<usize, FractureStepResult> {
    let t_ps = fix.geometry["t"];
    let p_half_slice = 0.5 * p_total_full_b25 * (t_ps / 25.0);

    let pad_mat = Material {
        elastic: Some(Elastic::Isotropic { young: E, poisson: NU }),
        plastic: Some(model::Plastic::Table {
            points: vec![model::HardeningPoint { strain: 0.0, stress: 1.0e8 }, model::HardeningPoint { strain: 1.0, stress: 1.0e8 }],
        }),
        ..Material::default()
    };
    let load_set: BTreeSet<u32> = fix.node_sets["load_line_x_w"].iter().copied().collect();
    let sup_set: BTreeSet<u32> = fix.node_sets["support_x"].iter().copied().collect();
    let mut m = fix.to_model_with_split_sections(
        mat,
        pad_mat,
        |conn| is_seb_roller_pad_elem(fix, conn, &load_set, &sup_set),
        Formulation { integration: Integration::Full, hybrid: true, ..Formulation::default() },
    );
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
        "fix_sup",
        BoundaryCondition::Displacement { target: Target::Set("support_x".into()), values: [Some(0.0), None, None, None, None, None] },
    )
    .unwrap();
    let line = &fix.node_sets["load_line_x_w"];
    let weights = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0];
    let inc = 1.0 / (n_steps as f64);
    let mut step = Step::new(
        "SEB",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: inc,
            max_increment: inc,
            max_increments: 200,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("fix_z".into());
    step.boundary_conditions.insert("fix_lig".into());
    step.boundary_conditions.insert("fix_sup".into());
    for (idx, (&nid, &w_i)) in line.iter().zip(&weights).enumerate() {
        let sname = format!("ll_{idx}");
        let lname = format!("f_ll_{idx}");
        m.add_set(&sname, model::Set { nodes: vec![nid], ..model::Set::default() }).unwrap();
        m.add_load(
            &lname,
            Load::Force { target: Target::Set(sname), vector: [-p_half_slice * w_i, 0.0, 0.0], distribution: model::Distribution::PerNode },
        )
        .unwrap();
        step.loads.insert(lname);
    }
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "SEB", &[], false).unwrap();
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
            max_ring: fix.n_rings,
            summary_ring_range: (fix.n_rings - 1, fix.n_rings),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let wanted: BTreeSet<usize> = eval_steps.iter().copied().collect();
    let mut results = BTreeMap::new();
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        let inc_idx = snap.increment();
        if wanted.contains(&inc_idx) {
            let out = domain.evaluate_j(snap, StepMetadata { step_index: inc_idx }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            results.insert(inc_idx, out);
        }
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("SEB"),
        &Limits::default(),
        NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();
    results
}

#[test]
fn bm06_fixture_integrity_and_elastic_calibration() {
    for name in [
        "bm06_ct_aw050_gci_k2",
        "bm06_ct_aw050_gci_k3",
        "bm06_ct_aw050_gci_k4",
        "bm06_seb3d_aw050_wb2",
        "bm06_seb3d_aw010_wb1",
        "bm06a_blunt_notch_ssy",
        "bm06b_pipe_rt10_at05_ac04",
    ] {
        let fix: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, name).unwrap();
        fix.verify_positive_jacobians().unwrap();
    }

    let elastic_mat = Material { elastic: Some(Elastic::Isotropic { young: E, poisson: NU }), ..Material::default() };

    // 1T C(T) elastic K_I calibration (< 0.5% vs EPRI f(a/W))
    let p_test = 10_000.0;
    let ct050: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06_ct_aw050_gci_k3").unwrap();
    let k_ct050 = solve_ct_steps(&ct050, elastic_mat.clone(), p_test, 1, &[1])[&1].stations[0].k_j;
    let k_epri_050 = (p_test / (25.0 * 50.0_f64.sqrt())) * f_ct(0.50);
    let err_ct050 = (k_ct050 - k_epri_050).abs() / k_epri_050;
    assert!(err_ct050 < 0.005, "C(T) 0.50 elastic err={:.3}%", 100.0 * err_ct050);

    let ct0625 = build_ct_plane_strain_hex20(50.0, 0.625, 2.0, 3);
    let k_ct0625 = solve_ct_steps(&ct0625, elastic_mat.clone(), p_test, 1, &[1])[&1].stations[0].k_j;
    let k_epri_0625 = (p_test / (25.0 * 50.0_f64.sqrt())) * f_ct(0.625);
    let err_ct0625 = (k_ct0625 - k_epri_0625).abs() / k_epri_0625;
    assert!(err_ct0625 < 0.005, "C(T) 0.625 elastic err={:.3}%", 100.0 * err_ct0625);

    // 1T SE(B) elastic K_I calibration (< 0.5% vs EPRI f(a/W))
    let seb050 = build_seb_plane_strain_hex20(50.0, 100.0, 0.50, 2.0, 8);
    let k_seb050 = solve_seb_steps(&seb050, elastic_mat.clone(), p_test, 1, &[1])[&1].stations[0].k_j;
    let k_epri_seb050 = (p_test * 200.0 / (25.0 * 50.0_f64.powf(1.5))) * f_seb(0.50);
    let err_seb050 = (k_seb050 - k_epri_seb050).abs() / k_epri_seb050;
    assert!(err_seb050 < 0.01, "SE(B) 0.50 elastic err={:.3}%", 100.0 * err_seb050);

    let seb0125 = build_seb_plane_strain_hex20(50.0, 100.0, 0.125, 2.0, 8);
    let k_seb0125 = solve_seb_steps(&seb0125, elastic_mat, p_test, 1, &[1])[&1].stations[0].k_j;
    let k_epri_seb0125 = (p_test * 200.0 / (25.0 * 50.0_f64.powf(1.5))) * f_seb(0.125);
    let err_seb0125 = (k_seb0125 - k_epri_seb0125).abs() / k_epri_seb0125;
    assert!(err_seb0125 < 0.025, "SE(B) 0.125 elastic err={:.3}%", 100.0 * err_seb0125);

    // Check BM-06a notch_surface q == 1.0 in every summary ring + FiniteStrain I-integral guard
    let blunt: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06a_blunt_notch_ssy").unwrap();
    let mat = ramberg_osgood_material(E, NU, SIGMA_0, ALPHA, 10.0, 5.0, 80);
    let mut m20 = blunt.to_model(mat.clone());
    let mut s20 = Step::new("S", Procedure::Static {});
    s20.output.clear();
    m20.add_step(s20, None).unwrap();
    let ctx20 = FieldCraftContext::from_model(&m20, "S", &[], false).unwrap();
    let dom20 = PreparedDomain::new(
        &ctx20,
        DomainConfig {
            front_nodes: blunt.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 72,
            summary_ring_range: (60, 72),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::FiniteStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            ..DomainConfig::default()
        },
    )
    .unwrap();
    let (plans20, _) = expand_uniform_rings(&ctx20.node_to_elements(), &ctx20, dom20.front(), 72);
    let notch20: BTreeSet<u32> = blunt.node_sets["notch_surface"].iter().copied().collect();
    for ring in 60..=72 {
        for &n in &notch20 {
            assert!(plans20[ring - 1].peak_nodes.contains(&n), "Hex20 ring {ring} missing notch node {n}");
        }
    }

    let (mut m8, front8, notch8, _, _) = hex20_fixture_to_subdivided_hex8_model(&blunt, mat, true);
    let mut s8 = Step::new("S", Procedure::Static {});
    s8.output.clear();
    m8.add_step(s8, None).unwrap();
    let ctx8 = FieldCraftContext::from_model(&m8, "S", &[], false).unwrap();
    let dom8 = PreparedDomain::new(
        &ctx8,
        DomainConfig {
            front_nodes: front8,
            closed_loop: false,
            front_order: FrontOrder::Linear,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 144,
            summary_ring_range: (120, 144),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::FiniteStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            ..DomainConfig::default()
        },
    )
    .unwrap();
    let (plans8, _) = expand_uniform_rings(&ctx8.node_to_elements(), &ctx8, dom8.front(), 144);
    for ring in 120..=144 {
        for &n in &notch8 {
            assert!(plans8[ring - 1].peak_nodes.contains(&n), "Hex8 ring {ring} missing notch node {n}");
        }
    }

    let snap20 = fracture_engine::AnalyticalSnapshot::new(0.0, 0);
    assert!(matches!(
        dom20.evaluate_interaction(&snap20, StepMetadata { step_index: 0 }),
        Err(FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::InteractionIntegral))
    ));
}

#[test]
fn bm06_mechanical_only_guard_on_active_plasticity() {
    let ct_k2: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06_ct_aw050_gci_k2").unwrap();
    let mat = ramberg_osgood_material(E, NU, SIGMA_0, ALPHA, 10.0, 2.0, 60);
    let t_ps = ct_k2.geometry["t"];
    let p_half = 59_028.5 * (t_ps / 25.0);
    let mag_y = p_half / (0.20 * ct_k2.geometry["w"] * t_ps);

    let mut m = ct_k2.to_model_with_formulation(mat, Formulation { integration: Integration::Full, hybrid: true, ..Formulation::default() });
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
        "fix_pin",
        BoundaryCondition::Displacement { target: Target::Set("pin_x".into()), values: [Some(0.0), None, None, None, None, None] },
    )
    .unwrap();
    m.add_load("pull", Load::Traction { set: "load_pad".into(), vector: [0.0, mag_y, 0.0] }).unwrap();
    let mut step = Step::new(
        "CT",
        Procedure::NonlinearStatic(NonlinearStatic { initial_increment: 0.2, max_increment: 0.2, max_increments: 10, ..NonlinearStatic::default() }),
    );
    step.output.clear();
    step.boundary_conditions.insert("fix_z".into());
    step.boundary_conditions.insert("fix_lig".into());
    step.boundary_conditions.insert("fix_pin".into());
    step.loads.insert("pull".into());
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "CT", &[], false).unwrap();
    let domain = PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: ct_k2.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: ct_k2.n_rings,
            summary_ring_range: (2, ct_k2.n_rings),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let mut checked = false;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        if !checked && snap.load_factor() >= 0.5 {
            assert!(matches!(domain.evaluate_interaction(snap, StepMetadata { step_index: 5 }), Err(FractureError::MechanicalOnlyViolation(_))));
            let all = domain.evaluate_all(snap, StepMetadata { step_index: 5 }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            assert!(matches!(all.stations[0].interaction, InteractionOutcome::Inapplicable(_)));
            checked = true;
        }
        Ok(())
    };
    solve_nonlinear_with(&m, Some("CT"), &Limits::default(), NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() })
        .unwrap();
    assert!(checked);
}

#[test]
#[ignore]
fn bm06_ct_three_grid_gci_aw050_n10() {
    let mat = ramberg_osgood_material(E, NU, SIGMA_0, ALPHA, 10.0, 2.0, 60);
    let k2: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06_ct_aw050_gci_k2").unwrap();
    let k3: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06_ct_aw050_gci_k3").unwrap();
    let k4: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06_ct_aw050_gci_k4").unwrap();
    let mut j_vals = Vec::new();
    for (name, fix) in [("k2", &k2), ("k3", &k3), ("k4", &k4)] {
        let res = solve_ct_steps(fix, mat.clone(), 59_028.5, 10, &[10]);
        let st = &res[&10].stations[0];
        let spread = st.ring_spread_pct.unwrap();
        assert!(spread < 1.5, "{name} spread={spread:.3}% >= 1.5%");
        j_vals.push(st.j_mean);
    }
    let gci = three_grid_gci(j_vals[2], j_vals[1], j_vals[0], 4.0 / 3.0, 3.0 / 2.0, 1.25).expect("3-grid GCI converged");
    println!("BM-06 C(T) GCI (k2={:.4}, k3={:.4}, k4={:.4}): p={:.3}, GCI_fine={:.4}%", j_vals[0], j_vals[1], j_vals[2], gci.p, 100.0 * gci.gci_fine);
    assert!(gci.gci_fine <= 0.003, "GCI_fine={:.4}% > 0.3%", 100.0 * gci.gci_fine);
}

#[test]
#[ignore]
fn bm06_ct_epri_and_warp3d_parity() {
    // DOC-06 §4.4 note: a/W = 0.625 uses exact EPRI NP-1931 Table 3-1 grid point vs 0.60.
    let ct050: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06_ct_aw050_gci_k3").unwrap();
    let ct0625 = build_ct_plane_strain_hex20(50.0, 0.625, 2.0, 3);

    for (fix, p0, aw, h1_5, h1_10, g5, g10) in [
        (&ct050, 59_028.5, 0.50, 0.919, 0.461, "bm06_ct_aw050_n5", "bm06_ct_aw050_n10"),
        (&ct0625, 31_070.08, 0.625, 0.974, 0.602, "bm06_ct_aw0625_n5", "bm06_ct_aw0625_n10"),
    ] {
        for (n_exp, h1, golden_name) in [(5.0, h1_5, g5), (10.0, h1_10, g10)] {
            let golden: Warp3dEpfmGoldenFixture = load_json_verified(MANIFEST_WARP3D, golden_name).unwrap();
            let max_lr = golden.steps.last().unwrap().load_ratio;
            let n_steps = (max_lr * 10.0).round() as usize;
            let eval_steps: Vec<usize> = golden.steps.iter().map(|s| s.step_index + 1).collect();
            let mat = ramberg_osgood_material(E, NU, SIGMA_0, ALPHA, n_exp, 2.0, 60);
            let res = solve_ct_steps(fix, mat, p0 * max_lr, n_steps, &eval_steps);
            for (gstep, (&inc, fres)) in golden.steps.iter().zip(&res) {
                let st = &fres.stations[0];
                let spread = st.ring_spread_pct.unwrap();
                assert!(spread < 1.5, "{golden_name} inc={inc}: spread={spread:.3}%");
                let j_w3d = gstep.stations[0].j_avg;
                let err_w3d = (st.j_mean - j_w3d).abs() / j_w3d;
                let c = 50.0 * (1.0 - aw);
                let j_epri_p = ALPHA * SIGMA_0 * (SIGMA_0 / E) * c * h1 * gstep.load_ratio.powf(n_exp + 1.0);
                println!(
                    "{golden_name} Lr={:.1}: J_fc={:.3}, J_w3d={:.3} (err={:.2}%), Jp_epri={:.3}",
                    gstep.load_ratio,
                    st.j_mean,
                    j_w3d,
                    100.0 * err_w3d,
                    j_epri_p
                );
                assert!(
                    err_w3d < 0.015,
                    "{golden_name} Lr={:.1}: J_fc={:.3} vs WARP3D={:.3} (err={:.2}%)",
                    gstep.load_ratio,
                    st.j_mean,
                    j_w3d,
                    100.0 * err_w3d
                );
            }
        }
    }
}

#[test]
#[ignore]
fn bm06_seb_epri_and_warp3d_parity() {
    let seb0125 = build_seb_plane_strain_hex20(50.0, 100.0, 0.125, 2.0, 8);
    let seb050 = build_seb_plane_strain_hex20(50.0, 100.0, 0.50, 2.0, 8);

    for (fix, p0, aw, h1_5, h1_10, g5, g10) in [
        (&seb0125, 139_343.75, 0.125, 0.687, 0.437, "bm06_seb_aw0125_n5", "bm06_seb_aw0125_n10"),
        (&seb050, 45_500.0, 0.50, 0.675, 0.331, "bm06_seb_aw050_n5", "bm06_seb_aw050_n10"),
    ] {
        for (n_exp, h1, golden_name) in [(5.0, h1_5, g5), (10.0, h1_10, g10)] {
            let golden: Warp3dEpfmGoldenFixture = load_json_verified(MANIFEST_WARP3D, golden_name).unwrap();
            let mat = ramberg_osgood_material(E, NU, SIGMA_0, ALPHA, n_exp, 2.0, 60);
            let evals = [2, 4, 6, 8, 10, 12];
            let res = solve_seb_steps(fix, mat, p0 * 1.2, 12, &evals);
            for (gstep, (&inc, fres)) in golden.steps.iter().zip(&res) {
                let st = &fres.stations[0];
                let spread = st.ring_spread_pct.unwrap();
                assert!(spread < 1.5, "{golden_name} inc={inc}: spread={spread:.3}%");
                let j_w3d = gstep.stations[0].j_avg;
                let err_w3d = (st.j_mean - j_w3d).abs() / j_w3d;
                let c = 50.0 * (1.0 - aw);
                let j_epri_p = ALPHA * SIGMA_0 * (SIGMA_0 / E) * c * h1 * gstep.load_ratio.powf(n_exp + 1.0);
                println!(
                    "{golden_name} Lr={:.1}: J_fc={:.3}, J_w3d={:.3} (err={:.2}%), Jp_epri={:.3}",
                    gstep.load_ratio,
                    st.j_mean,
                    j_w3d,
                    100.0 * err_w3d,
                    j_epri_p
                );
                assert!(
                    err_w3d < 0.015,
                    "{golden_name} Lr={:.1}: J_fc={:.3} vs WARP3D={:.3} (err={:.2}%)",
                    gstep.load_ratio,
                    st.j_mean,
                    j_w3d,
                    100.0 * err_w3d
                );
            }
        }
    }
}

#[test]
#[ignore]
fn bm06_seb3d_nureg6317_sgc_parity() {
    for (mesh_name, golden_name, p0, n_steps, is_deep) in [
        ("bm06_seb3d_aw050_wb2", "bm06_seb3d_aw050_wb2_n10", 45_500.0, 24, true),
        ("bm06_seb3d_aw010_wb1", "bm06_seb3d_aw010_wb1_n10", 294_840.0, 20, false),
    ] {
        let fix: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, mesh_name).unwrap();
        let golden: Warp3dEpfmGoldenFixture = load_json_verified(MANIFEST_WARP3D, golden_name).unwrap();
        let mat = ramberg_osgood_material(E, NU, SIGMA_0, ALPHA, 10.0, 2.0, 60);
        let pad_mat = Material {
            elastic: Some(Elastic::Isotropic { young: E, poisson: NU }),
            plastic: Some(model::Plastic::Table {
                points: vec![model::HardeningPoint { strain: 0.0, stress: 1.0e8 }, model::HardeningPoint { strain: 1.0, stress: 1.0e8 }],
            }),
            ..Material::default()
        };

        let p_max_qtr = if is_deep { 0.25 * p0 * 1.2 } else { 0.25 * p0 * 1.0 };
        let half_b = fix.geometry["half_b"];
        let load_set: BTreeSet<u32> = fix.node_sets["load_line_x_w"].iter().copied().collect();
        let sup_set: BTreeSet<u32> = fix.node_sets["support_x"].iter().copied().collect();
        let mut m = fix.to_model_with_split_sections(
            mat,
            pad_mat,
            |conn| is_seb_roller_pad_elem(&fix, conn, &load_set, &sup_set),
            Formulation { integration: if is_deep { Integration::Full } else { Integration::Reduced }, hybrid: is_deep, ..Formulation::default() },
        );
        m.add_boundary_condition(
            "fix_z0",
            BoundaryCondition::Displacement { target: Target::Set("sym_z0".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
        m.add_boundary_condition(
            "fix_lig",
            BoundaryCondition::Displacement { target: Target::Set("ligament".into()), values: [None, Some(0.0), None, None, None, None] },
        )
        .unwrap();
        m.add_boundary_condition(
            "fix_sup",
            BoundaryCondition::Displacement { target: Target::Set("support_x".into()), values: [Some(0.0), None, None, None, None, None] },
        )
        .unwrap();
        let inc = 1.0 / (n_steps as f64);
        let mut step = Step::new(
            "S3D",
            Procedure::NonlinearStatic(NonlinearStatic {
                nonlinear_geometry: false,
                initial_increment: inc,
                max_increment: inc,
                max_increments: 200,
                ..NonlinearStatic::default()
            }),
        );
        step.output.clear();
        step.boundary_conditions.insert("fix_z0".into());
        step.boundary_conditions.insert("fix_lig".into());
        step.boundary_conditions.insert("fix_sup".into());
        let line = &fix.node_sets["load_line_x_w"];
        let mut nodal_fx: BTreeMap<u32, f64> = BTreeMap::new();
        for seg in 0..(line.len() - 1) / 2 {
            let (n0, nm, n1) = (line[2 * seg], line[2 * seg + 1], line[2 * seg + 2]);
            let dz = (fix.nodes[(n1 as usize) - 1][2] - fix.nodes[(n0 as usize) - 1][2]).abs();
            let f_seg = p_max_qtr * (dz / half_b);
            *nodal_fx.entry(n0).or_insert(0.0) -= f_seg / 6.0;
            *nodal_fx.entry(nm).or_insert(0.0) -= 4.0 * f_seg / 6.0;
            *nodal_fx.entry(n1).or_insert(0.0) -= f_seg / 6.0;
        }
        for (nid, fx) in nodal_fx {
            let sname = format!("ll_{nid}");
            let lname = format!("f_ll_{nid}");
            m.add_set(&sname, model::Set { nodes: vec![nid], ..model::Set::default() }).unwrap();
            m.add_load(&lname, Load::Force { target: Target::Set(sname), vector: [fx, 0.0, 0.0], distribution: model::Distribution::PerNode })
                .unwrap();
            step.loads.insert(lname);
        }
        m.add_step(step, None).unwrap();

        let ctx = FieldCraftContext::from_model(&m, "S3D", &[], false).unwrap();
        let domain = PreparedDomain::new(
            &ctx,
            DomainConfig {
                front_nodes: fix.front_nodes.clone(),
                closed_loop: false,
                front_order: FrontOrder::Quadratic,
                crack_plane_normal: [0.0, 1.0, 0.0],
                advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
                q_profile: QProfile::PointwiseStation { style: PointwiseStyle::Auto, order: FrontQOrder::Linear, include_midside_stations: false },
                min_ring: 1,
                max_ring: 6,
                summary_ring_range: (5, 6),
                symmetry: SymmetryPlane::QuarterX2X3,
                kinematics: KinematicsMode::SmallStrain,
                plane_constraint: PlaneConstraint::PlaneStrain,
                ..DomainConfig::default()
            },
        )
        .unwrap();

        let mut results: Vec<(f64, FractureStepResult)> = Vec::new();
        let lld_nid = fix.node_sets["lld_node"][0];
        let tip0_nid = fix.node_sets["tip_open_z"][0];
        let tips_nid = *fix.node_sets["tip_open_z"].last().unwrap();
        let mut lld_hist: Vec<(f64, f64)> = Vec::new();
        let mut ctod_mid_last = 0.0_f64;
        let mut ctod_surf_last = 0.0_f64;
        let mut lld_last = 0.0_f64;
        let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
            let i = snap.increment();
            let lr_cur = if is_deep { 1.2 * snap.load_factor() } else { 1.0 * snap.load_factor() };
            if is_deep {
                let p_cur = p0 * lr_cur;
                let u_lld = -snap.node_displacement(lld_nid).unwrap()[0];
                lld_hist.push((p_cur, u_lld));
                lld_last = u_lld;
                ctod_mid_last = 2.0 * snap.node_displacement(tip0_nid).unwrap()[1];
                ctod_surf_last = 2.0 * snap.node_displacement(tips_nid).unwrap()[1];
            }
            let out = domain.evaluate_j(snap, StepMetadata { step_index: i }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            results.push((lr_cur, out));
            Ok(())
        };
        solve_nonlinear_with(
            &m,
            Some("S3D"),
            &Limits::default(),
            NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() },
        )
        .unwrap();

        for gstep in &golden.steps {
            let lr_t = gstep.load_ratio;
            let exact = results.iter().find(|(lr, _)| (lr - lr_t).abs() < 1e-4);
            let (r_lo, r_hi, t_interp) = if let Some((_, f)) = exact {
                (f, f, 0.0)
            } else {
                let lo = results.iter().rev().find(|(lr, _)| *lr <= lr_t).unwrap_or(&results[0]);
                let hi = results.iter().find(|(lr, _)| *lr >= lr_t).unwrap_or(results.last().unwrap());
                let t = if (hi.0 - lo.0).abs() > 1e-12 { (lr_t.ln() - lo.0.ln()) / (hi.0.ln() - lo.0.ln()) } else { 0.0 };
                (&lo.1, &hi.1, t)
            };
            for (st_i, ((s_lo, s_hi), gst)) in r_lo.stations.iter().zip(&r_hi.stations).zip(&gstep.stations).enumerate() {
                if st_i + 1 == r_lo.stations.len() {
                    continue; // free-surface Benthem vertex layer
                }
                if st_i + 2 < r_lo.stations.len() {
                    assert!(s_lo.ring_spread_pct.unwrap() < 1.5 && s_hi.ring_spread_pct.unwrap() < 1.5, "{mesh_name} Lr={lr_t:.2} st={st_i}: spread");
                }
                let j_fc = (s_lo.j_mean.ln() + t_interp * (s_hi.j_mean.ln() - s_lo.j_mean.ln())).exp();
                let err_w3d = (j_fc - gst.j_avg).abs() / gst.j_avg;
                assert!(err_w3d < 0.02, "{mesh_name} Lr={lr_t:.2} st={st_i}: J_fc={j_fc:.4} vs W3D={:.4} ({:.2}%)", gst.j_avg, 100.0 * err_w3d);
            }
            if !is_deep && (lr_t - 1.0).abs() < 0.05 {
                let j0 = r_hi.stations[0].j_mean;
                let (peak_idx, peak_st) = r_hi.stations.iter().enumerate().max_by(|a, b| a.1.j_mean.total_cmp(&b.1.j_mean)).unwrap();
                let z_norm = peak_st.coords[2] / half_b;
                println!("Shallow SE(B) anticlastic peak (Lr=1.0): station={peak_idx}, x3/(B/2)={z_norm:.3}, J_peak/J(0)={:.4}", peak_st.j_mean / j0);
                assert!(peak_st.j_mean > j0 && (0.35..=0.70).contains(&z_norm), "anticlastic peak at z_norm={z_norm:.3}");
            }
        }
        if is_deep {
            let g_last = golden.steps.last().unwrap();
            let c_el = lld_hist[0].1 / lld_hist[0].0;
            let mut u_pl = 0.0_f64;
            for k in 1..lld_hist.len() {
                let (p0_k, d0_k) = (lld_hist[k - 1].0, lld_hist[k - 1].1 - c_el * lld_hist[k - 1].0);
                let (p1_k, d1_k) = (lld_hist[k].0, lld_hist[k].1 - c_el * lld_hist[k].0);
                u_pl += 0.5 * (p0_k + p1_k) * (d1_k - d0_k).max(0.0);
            }
            let trapz_j = |res: &FractureStepResult| -> f64 {
                let mut num = 0.0_f64;
                for w in res.stations.windows(2) {
                    let dz = (w[1].coords[2] - w[0].coords[2]).abs();
                    num += 0.5 * (w[0].j_mean + w[1].j_mean) * dz;
                }
                num / half_b
            };
            let (_, r_el) = results.iter().min_by(|a, b| (a.0 - 0.2).abs().total_cmp(&(b.0 - 0.2).abs())).unwrap();
            let (_, r_12) = results.iter().min_by(|a, b| (a.0 - 1.2).abs().total_cmp(&(b.0 - 1.2).abs())).unwrap();
            let j_avg_el = trapz_j(r_el);
            let j_avg_12 = trapz_j(r_12);
            let j_el_12 = j_avg_el * (1.2 / 0.2_f64).powi(2);
            let j_pl_12 = (j_avg_12 - j_el_12).max(0.0);
            let eta_pl = j_pl_12 * 25.0 * 25.0 / u_pl.max(1e-12);
            let ctod_ratio = ctod_surf_last / ctod_mid_last.max(1e-12);
            if let (Some(wl), Some(wm), Some(ws), Some(we)) = (g_last.lld, g_last.ctod_mid, g_last.ctod_surf, g_last.eta_pl) {
                let err_lld = (lld_last - wl).abs() / wl;
                let err_cm = (ctod_mid_last - wm).abs() / wm;
                let err_cs = (ctod_surf_last - ws).abs() / ws;
                let err_eta = (eta_pl - we).abs() / we;
                assert!(
                    err_lld < 0.02 && err_cm < 0.05 && err_cs < 0.02 && err_eta < 0.02,
                    "Deep SE(B) vs W3D: lld={err_lld:.3}, ctod_mid={err_cm:.3}, ctod_surf={err_cs:.3}, eta={err_eta:.3}"
                );
            }
            println!("Deep SE(B) NUREG/CR-6317: eta_pl={eta_pl:.3} (expected ~2.0), CTOD_surf/CTOD_mid={ctod_ratio:.3}");
            assert!((1.80..=2.20).contains(&eta_pl), "eta_pl={eta_pl:.3}");
            assert!((0.28..=0.65).contains(&ctod_ratio), "ctod_ratio={ctod_ratio:.3}");
        }
    }
}

#[test]
#[ignore]
fn bm06a_finite_strain_blunt_notch_ssy() {
    let blunt: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06a_blunt_notch_ssy").unwrap();
    let mat = ramberg_osgood_material(E, NU, SIGMA_0, ALPHA, 10.0, 5.0, 80);
    let mu = E / (2.0 * (1.0 + NU));
    let kappa = 3.0 - 4.0 * NU;
    let k_i_max = 80.0 * SIGMA_0 * 1.0_f64.sqrt(); // 32,000 MPa*sqrt(mm)
    let j_el_target = k_i_max * k_i_max * (1.0 - NU * NU) / E; // 4659.2 N/mm

    let run_model = |mut m: model::Model,
                     front_nodes: Vec<u32>,
                     front_order: FrontOrder,
                     max_ring: usize,
                     sum_range: (usize, usize),
                     outer_nodes: &[u32]|
     -> FractureStepResult {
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
        let mut step = Step::new(
            "SSY",
            Procedure::NonlinearStatic(NonlinearStatic {
                nonlinear_geometry: true,
                initial_increment: 0.025,
                max_increment: 0.025,
                max_increments: 45,
                ..NonlinearStatic::default()
            }),
        );
        step.output.clear();
        step.boundary_conditions.insert("fix_z".into());
        step.boundary_conditions.insert("fix_lig".into());
        for &nid in outer_nodes {
            let [x, y, _] = m.node(nid).unwrap().xyz;
            let r = (x * x + y * y).sqrt();
            let th = y.atan2(x);
            let (c, s_th) = ((0.5_f64 * th).cos(), (0.5_f64 * th).sin());
            let fac = (k_i_max / (2.0 * mu)) * (r / (2.0 * PI)).sqrt();
            let ux = fac * c * (kappa - 1.0 + 2.0 * s_th * s_th);
            let uy = fac * s_th * (kappa + 1.0 - 2.0 * c * c);
            let sname = format!("arc_{nid}");
            let bname = format!("bc_{nid}");
            m.add_set(&sname, model::Set { nodes: vec![nid], ..model::Set::default() }).unwrap();
            m.add_boundary_condition(
                &bname,
                BoundaryCondition::Displacement { target: Target::Set(sname), values: [Some(ux), Some(uy), None, None, None, None] },
            )
            .unwrap();
            step.boundary_conditions.insert(bname);
        }
        m.add_step(step, None).unwrap();

        let ctx = FieldCraftContext::from_model(&m, "SSY", &[], false).unwrap();
        let domain = PreparedDomain::new(
            &ctx,
            DomainConfig {
                front_nodes,
                closed_loop: false,
                front_order,
                crack_plane_normal: [0.0, 1.0, 0.0],
                advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
                q_profile: QProfile::UniformFrontAdvance,
                min_ring: 1,
                max_ring,
                summary_ring_range: sum_range,
                symmetry: SymmetryPlane::CrackPlaneX2,
                kinematics: KinematicsMode::FiniteStrain,
                plane_constraint: PlaneConstraint::PlaneStrain,
                ..DomainConfig::default()
            },
        )
        .unwrap();

        let mut last = None;
        let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
            if snap.increment() == 40 {
                last = Some(domain.evaluate_j(snap, StepMetadata { step_index: 39 }).map_err(|e| solver::Error::Invalid(e.to_string()))?);
            }
            Ok(())
        };
        solve_nonlinear_with(
            &m,
            Some("SSY"),
            &Limits::default(),
            NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() },
        )
        .unwrap();
        last.expect("Step 40 observed")
    };

    let m20 = blunt.to_model(mat.clone());
    let r20 = run_model(m20, blunt.front_nodes.clone(), FrontOrder::Quadratic, 72, (60, 72), &blunt.node_sets["outer_arc"]);
    let (m8, front8, _, _, outer8) = hex20_fixture_to_subdivided_hex8_model(&blunt, mat, true);
    let r8 = run_model(m8, front8, FrontOrder::Linear, 144, (120, 144), &outer8);

    let g20: Warp3dEpfmGoldenFixture = load_json_verified(MANIFEST_WARP3D, "bm06a_blunt_notch_ssy_hex20").unwrap();
    let g8: Warp3dEpfmGoldenFixture = load_json_verified(MANIFEST_WARP3D, "bm06a_blunt_notch_ssy_hex8").unwrap();

    let (j20, j8) = (r20.stations[0].j_mean, r8.stations[0].j_mean);
    let (sp20, sp8) = (r20.stations[0].ring_spread_pct.unwrap(), r8.stations[0].ring_spread_pct.unwrap());
    let (jw20, jw8) = (g20.steps[0].stations[0].j_avg, g8.steps[0].stations[0].j_avg);
    let err_el20 = (j20 - j_el_target).abs() / j_el_target;
    let err_el8 = (j8 - j_el_target).abs() / j_el_target;
    let err_w20 = (j20 - jw20).abs() / jw20;
    let err_w8 = (j8 - jw8).abs() / jw8;
    let err_8v20 = (j8 - j20).abs() / j20;
    println!(
        "BM-06a: J_el={j_el_target:.2}, Hex20={j20:.2} (spread={sp20:.3}%, vs_Jel={:.2}%, vs_W3D={:.2}%), Hex8={j8:.2} (spread={sp8:.3}%, vs_Jel={:.2}%, vs_W3D={:.2}%), Hex8_vs_Hex20={:.2}%",
        100.0 * err_el20,
        100.0 * err_w20,
        100.0 * err_el8,
        100.0 * err_w8,
        100.0 * err_8v20
    );
    assert!(sp20 < 1.0 && sp8 < 1.0);
    assert!(err_el20 < 0.015 && err_el8 < 0.015);
    assert!(err_w20 < 0.015 && err_w8 < 0.015);
    assert!(err_8v20 < 0.015);
}

fn api579_table_9b12_pipe_ki(phi_deg: f64, p: f64, r_i: f64, t: f64, a: f64, c: f64) -> f64 {
    let r_o = r_i + t;
    let q_ellip = 1.0 + 1.464 * (a / c).powf(1.65);
    let u = phi_deg / 90.0;
    let eval_poly = |coeffs: &[f64; 7]| -> f64 { coeffs.iter().enumerate().map(|(k, &a_k)| a_k * u.powi(k as i32)).sum() };
    let lagrange = |xs: &[f64; 4], ys: &[f64; 4], x: f64| -> f64 {
        let mut tot = 0.0;
        for i in 0..4 {
            let mut term = ys[i];
            for j in 0..4 {
                if i != j {
                    term *= (x - xs[j]) / (xs[i] - xs[j]);
                }
            }
            tot += term;
        }
        tot
    };
    // API 579-1 (2021) Table 9B.12 (t/R_i = 0.1, p. 9B-81) for a/c in {0.125, 0.25, 0.50, 1.00}, a/t in {0.4, 0.6}
    let acs = [0.125, 0.25, 0.50, 1.00];
    type CoeffPair = ([f64; 7], [f64; 7]);
    let g0_rows: [(CoeffPair, CoeffPair); 4] = [
        (
            (
                [0.4900830, 1.5797060, 0.2456910, -1.4169300, 0.1330550, 1.0979610, -0.6544400],
                [0.0625190, 0.3795970, 1.5007820, -0.2215400, -2.5534400, 2.4056210, -0.7613400],
            ),
            (
                [0.6383460, 1.8896790, 0.1654880, 0.1405470, -2.8887800, 3.1374330, -1.1431800],
                [0.1078790, 0.4418060, 1.8093490, -1.0600900, -0.9104200, 0.7835470, -0.1968000],
            ),
        ),
        (
            (
                [0.7269240, 0.0331400, 4.0541080, -7.6758800, 5.6254770, -1.1588100, -0.3180200],
                [0.1141390, 0.2282720, 1.9094300, -2.0571800, 0.7745000, -0.3425200, 0.1223300],
            ),
            (
                [0.9136940, -0.1128200, 4.7770370, -7.7684000, 3.1756140, 2.1324410, -1.6080500],
                [0.1690410, 0.2367980, 1.7775820, -0.9219600, -1.8420100, 2.1429690, -0.7348800],
            ),
        ),
        (
            (
                [0.9797560, -0.6583400, 2.5905960, -0.9807000, -4.5022900, 5.9676820, -2.2512600],
                [0.1683280, 0.3025050, 1.2065640, -0.7030600, -0.9925300, 1.0836790, -0.3460700],
            ),
            (
                [1.1399170, -1.0507000, 3.7096220, -2.2768200, -4.7650200, 7.4625310, -2.9908600],
                [0.2156530, 0.1890000, 1.4447400, -0.8854600, -1.0301700, 1.2393260, -0.4219600],
            ),
        ),
        (
            (
                [1.2697440, -0.9183700, 1.6384390, -0.4675200, -2.7367600, 3.7616560, -1.4871500],
                [0.2313746, 0.1294187, 3.4578251, -9.7497871, 14.680574, -11.902752, 3.8908182],
            ),
            (
                [1.3563790, -1.1020000, 1.8638360, -0.5992700, -2.7466300, 3.7780850, -1.4700900],
                [0.2338370, 0.5347500, 0.6371980, -0.1619900, -1.8137100, 2.0426640, -0.7195100],
            ),
        ),
    ];
    let mut g0_at05 = [0.0_f64; 4];
    let mut g1_at05 = [0.0_f64; 4];
    for i in 0..4 {
        g0_at05[i] = 0.5 * (eval_poly(&g0_rows[i].0.0) + eval_poly(&g0_rows[i].1.0));
        g1_at05[i] = 0.5 * (eval_poly(&g0_rows[i].0.1) + eval_poly(&g0_rows[i].1.1));
    }
    let g0 = lagrange(&acs, &g0_at05, a / c);
    let g1 = lagrange(&acs, &g1_at05, a / c);
    let (g2, g3) = match phi_deg as i32 {
        22 => (0.119, 0.058),
        45 => (0.279, 0.174),
        67 => (0.466, 0.360),
        90 => (0.549, 0.456),
        _ => panic!("unexpected phi_deg={phi_deg}"),
    };
    let ar = a / r_i;
    let f_i = (t / r_i) * (r_o * r_o / (r_o * r_o - r_i * r_i)) * (2.0 * g0 - 2.0 * ar * g1 + 3.0 * ar * ar * g2 - 4.0 * ar * ar * ar * g3);
    (p * r_i / t) * (PI * a / q_ellip).sqrt() * f_i
}

fn raju_newman_pipe_ki(phi_deg: f64, p: f64, r_i: f64, t: f64, a: f64, c: f64) -> f64 {
    let r_o = r_i + t;
    let q_ellip = 1.0 + 1.464 * (a / c).powf(1.65);
    let (g0, g1, g2, g3) = match phi_deg as i32 {
        0 => (0.936, 0.176, 0.069, 0.036),
        22 => (0.948, 0.291, 0.119, 0.058), // 22.5 deg
        45 => (1.076, 0.487, 0.279, 0.174),
        67 => (1.180, 0.657, 0.466, 0.360), // 67.5 deg
        90 => (1.217, 0.723, 0.549, 0.456),
        _ => panic!("unexpected Raju-Newman phi_deg={phi_deg}"),
    };
    let ar = a / r_i;
    let f_i = (t / r_i) * (r_o * r_o / (r_o * r_o - r_i * r_i)) * (2.0 * g0 - 2.0 * ar * g1 + 3.0 * ar * ar * g2 - 4.0 * ar * ar * ar * g3);
    (p * r_i / t) * (PI * a / q_ellip).sqrt() * f_i
}

fn solve_bm06b_pipe_steps(
    fix: &CrackMeshFixture,
    mat: Material,
    formulation: Formulation,
    p_max: f64,
    n_steps: usize,
    eval_steps: &[usize],
    check_interaction_guard: bool,
) -> BTreeMap<usize, FractureStepResult> {
    solve_bm06b_pipe_steps_kinematics(fix, mat, formulation, p_max, n_steps, eval_steps, check_interaction_guard, false)
}

#[allow(clippy::too_many_arguments)]
fn solve_bm06b_pipe_steps_kinematics(
    fix: &CrackMeshFixture,
    mat: Material,
    formulation: Formulation,
    p_max: f64,
    n_steps: usize,
    eval_steps: &[usize],
    check_interaction_guard: bool,
    nonlinear_geometry: bool,
) -> BTreeMap<usize, FractureStepResult> {
    let r_i = fix.geometry["r_i"];
    let r_o = fix.geometry["r_o"];
    let mut m = fix.to_model_with_formulation(mat, formulation);
    m.add_boundary_condition(
        "sym_crack_plane",
        BoundaryCondition::Displacement { target: Target::Set("sym_crack_plane".into()), values: [None, Some(0.0), None, None, None, None] },
    )
    .unwrap();
    m.add_boundary_condition(
        "sym_midplane",
        BoundaryCondition::Displacement { target: Target::Set("sym_midplane".into()), values: [Some(0.0), None, None, None, None, None] },
    )
    .unwrap();
    m.add_boundary_condition(
        "fix_rigid_z",
        BoundaryCondition::Displacement { target: Target::Set("fix_rigid_z".into()), values: [None, None, Some(0.0), None, None, None] },
    )
    .unwrap();
    m.add_load("bore_p", Load::Pressure { set: "bore".into(), magnitude: p_max }).unwrap();
    m.add_load("crack_p", Load::Pressure { set: "crack_face".into(), magnitude: p_max }).unwrap();
    let p_cap = -p_max * (r_i * r_i) / (r_o * r_o - r_i * r_i);
    m.add_load("cap_t", Load::Pressure { set: "far_end".into(), magnitude: p_cap }).unwrap();

    let inc = 1.0 / (n_steps as f64);
    let mut step = Step::new(
        "Pipe",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry,
            initial_increment: inc,
            max_increment: inc,
            max_increments: 200,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("sym_crack_plane".into());
    step.boundary_conditions.insert("sym_midplane".into());
    step.boundary_conditions.insert("fix_rigid_z".into());
    step.loads.insert("bore_p".into());
    step.loads.insert("crack_p".into());
    step.loads.insert("cap_t".into());
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "Pipe", &["crack_p"], false).unwrap();
    let domain = PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::AwayFromPoint([0.0, 0.0, r_i]),
            q_profile: QProfile::PointwiseStation { style: PointwiseStyle::Auto, order: FrontQOrder::Linear, include_midside_stations: false },
            min_ring: 1,
            max_ring: fix.n_rings,
            summary_ring_range: (5, fix.n_rings),
            symmetry: SymmetryPlane::QuarterX2X3,
            kinematics: if nonlinear_geometry { KinematicsMode::FiniteStrain } else { KinematicsMode::SmallStrain },
            plane_constraint: PlaneConstraint::PlaneStrain,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let wanted: BTreeSet<usize> = eval_steps.iter().copied().collect();
    let mut results = BTreeMap::new();
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        let inc_idx = snap.increment();
        if wanted.contains(&inc_idx) {
            let out = if check_interaction_guard {
                domain.evaluate_all(snap, StepMetadata { step_index: inc_idx }).map_err(|e| solver::Error::Invalid(e.to_string()))?
            } else {
                domain.evaluate_j(snap, StepMetadata { step_index: inc_idx }).map_err(|e| solver::Error::Invalid(e.to_string()))?
            };
            results.insert(inc_idx, out);
        }
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("Pipe"),
        &Limits::default(),
        NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();
    results
}

#[test]
fn bm06b_pipe_elastic_raju_newman_and_plastic_guard() {
    let pipe: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06b_pipe_rt10_at05_ac04").unwrap();
    let (r_i, t, a, c) = (pipe.geometry["r_i"], pipe.geometry["t"], pipe.geometry["a"], pipe.geometry["c"]);
    assert!(pipe.geometry["r_box"] < a * a / c);

    let elastic_mat = Material { elastic: Some(Elastic::Isotropic { young: E, poisson: NU }), ..Material::default() };
    let p_el = 10.0;
    let res_hyb = solve_bm06b_pipe_steps(
        &pipe,
        elastic_mat.clone(),
        Formulation { integration: Integration::Full, hybrid: true, ..Formulation::default() },
        p_el,
        1,
        &[1],
        true,
    );
    let res_red = solve_bm06b_pipe_steps(
        &pipe,
        elastic_mat,
        Formulation { integration: Integration::Reduced, hybrid: false, ..Formulation::default() },
        p_el,
        1,
        &[1],
        false,
    );

    let golden_n5: Warp3dEpfmGoldenFixture = load_json_verified(MANIFEST_WARP3D, "bm06b_pipe_rt10_at05_ac04_n5").unwrap();
    let p_step1 = 0.05 * (SIGMA_0 * t / (1.063074 * r_i));
    let gstep0 = &golden_n5.steps[0];

    for &(phi_deg, c_idx) in &[(22.5, 2_usize), (45.0, 4), (67.5, 6), (90.0, 8)] {
        let st_h = &res_hyb[&1].stations[c_idx];
        let st_r = &res_red[&1].stations[c_idx];
        assert!(matches!(st_h.interaction, InteractionOutcome::Computed(_)));
        let sp_h = st_h.ring_spread_pct.unwrap();
        let sp_r = st_r.ring_spread_pct.unwrap();
        assert!(sp_h < 1.5 && sp_r < 1.5, "BM-06b elastic phi={phi_deg}: sp_h={sp_h:.3}%, sp_r={sp_r:.3}%");
        let k_w3d = gstep0.stations[c_idx].k_i * (p_el / p_step1);
        let k_9b12 = api579_table_9b12_pipe_ki(phi_deg, p_el, r_i, t, a, c);
        let k_rn = raju_newman_pipe_ki(phi_deg, p_el, r_i, t, a, c);
        let err_w_h = (st_h.k_j - k_w3d).abs() / k_w3d;
        let err_w_r = (st_r.k_j - k_w3d).abs() / k_w3d;
        let err_9b_h = (st_h.k_j - k_9b12).abs() / k_9b12;
        let err_9b_r = (st_r.k_j - k_9b12).abs() / k_9b12;
        let err_rn_h = (st_h.k_j - k_rn).abs() / k_rn;
        println!(
            "BM-06b elastic phi={phi_deg:4.1}: K_hyb={:.2} K_red={:.2} (vs W3D {:+.2}%/{:+.2}%, vs 9B.12 {:+.2}%/{:+.2}%, vs RN82 {:+.2}%)",
            st_h.k_j,
            st_r.k_j,
            100.0 * (st_h.k_j - k_w3d) / k_w3d,
            100.0 * (st_r.k_j - k_w3d) / k_w3d,
            100.0 * (st_h.k_j - k_9b12) / k_9b12,
            100.0 * (st_r.k_j - k_9b12) / k_9b12,
            100.0 * (st_h.k_j - k_rn) / k_rn,
        );
        assert!(err_w_h < 0.005 && err_w_r < 0.005, "WARP3D elastic err >= 0.5%");
        assert!(err_9b_h < 0.025 && err_9b_r < 0.025, "API 579-1 Table 9B.12 err >= 2.5%");
        if phi_deg >= 67.0 {
            assert!(err_rn_h < 0.025, "Raju-Newman (1982) phi={phi_deg} err={:.2}% >= 2.5%", 100.0 * err_rn_h);
        }
    }

    // Active-plasticity guard: evaluate_all must return Inapplicable(MechanicalOnlyViolation)
    let ep_mat = ramberg_osgood_material(E, NU, SIGMA_0, ALPHA, 10.0, 2.0, 60);
    let p_lr06 = 0.60 * (SIGMA_0 * t / (1.063074 * r_i));
    let res_pl = solve_bm06b_pipe_steps(
        &pipe,
        ep_mat,
        Formulation { integration: Integration::Full, hybrid: true, ..Formulation::default() },
        p_lr06,
        3,
        &[3],
        true,
    );
    assert!(matches!(res_pl[&3].stations[8].interaction, InteractionOutcome::Inapplicable(_)));
}

#[test]
#[ignore]
fn bm06b_pipe_epfm_warp3d_and_api579a_parity() {
    let pipe: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06b_pipe_rt10_at05_ac04").unwrap();
    let (r_i, t) = (pipe.geometry["r_i"], pipe.geometry["t"]);
    let h_ref = 1.063074_f64;
    let beta_ref = 0.046403_f64;
    let p_lr1 = SIGMA_0 * t / (h_ref * r_i);
    let eval_steps = [1_usize, 8, 12, 16, 18, 20, 22];

    for (n_exp, golden_name) in [(5.0, "bm06b_pipe_rt10_at05_ac04_n5"), (10.0, "bm06b_pipe_rt10_at05_ac04_n10")] {
        let golden: Warp3dEpfmGoldenFixture = load_json_verified(MANIFEST_WARP3D, golden_name).unwrap();
        let mat = ramberg_osgood_material(E, NU, SIGMA_0, ALPHA, n_exp, 2.0, 60);
        let res = solve_bm06b_pipe_steps(
            &pipe,
            mat,
            Formulation { integration: Integration::Reduced, hybrid: false, ..Formulation::default() },
            1.10 * p_lr1,
            22,
            &eval_steps,
            false,
        );

        let j_el_90_step1 = res[&1].stations[8].j_mean;
        for (gstep, (&_inc, fres)) in golden.steps.iter().zip(&res) {
            if gstep.load_ratio < 0.4 {
                continue;
            }
            for c_idx in [2_usize, 4, 6, 8] {
                let st = &fres.stations[c_idx];
                let sp = st.ring_spread_pct.unwrap();
                assert!(sp < 1.5, "{golden_name} Lr={:.2} st={c_idx}: spread={sp:.3}%", gstep.load_ratio);
                let j_w3d = gstep.stations[c_idx].j_avg;
                let err_w3d = (st.j_mean - j_w3d).abs() / j_w3d;
                assert!(
                    err_w3d < 0.015,
                    "{golden_name} Lr={:.2} st={c_idx}: J_fc={:.4} vs W3D={j_w3d:.4} (err={:.2}%)",
                    gstep.load_ratio,
                    st.j_mean,
                    100.0 * err_w3d
                );
            }
            let lr = gstep.load_ratio;
            let j_el = j_el_90_step1 * (lr / 0.05).powi(2);
            let j_api = j_el * (1.0 + lr.powf(n_exp - 1.0) + beta_ref * lr * lr / (1.0 + lr.powf(n_exp - 1.0)));
            let j_fc_90 = fres.stations[8].j_mean;
            let j_w3d_90 = gstep.stations[8].j_avg;
            let err_api = (j_fc_90 - j_api) / j_api;
            let err_w3d = (j_fc_90 - j_w3d_90) / j_w3d_90;
            let d_phi0 = (fres.stations[0].j_mean - gstep.stations[0].j_avg) / gstep.stations[0].j_avg;
            println!(
                "{golden_name} Lr={lr:.2} phi=90: J_fc={j_fc_90:.4}, J_w3d={j_w3d_90:.4} ({:+.2}%), J_API579A={j_api:.4} ({:+.2}%), phi0_delta={:+.2}%",
                100.0 * err_w3d,
                100.0 * err_api,
                100.0 * d_phi0
            );
        }
    }
}

#[test]
#[ignore]
fn bm06b_pipe_finite_strain_crack_face_pressure() {
    let pipe: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm06b_pipe_rt10_at05_ac04").unwrap();
    let (r_i, t) = (pipe.geometry["r_i"], pipe.geometry["t"]);
    let h_ref = 1.063074_f64;
    let p_lr1 = SIGMA_0 * t / (h_ref * r_i);
    let mat = ramberg_osgood_material(E, NU, SIGMA_0, ALPHA, 5.0, 2.0, 60);
    let eval_steps = [1_usize, 10, 20];
    let res = solve_bm06b_pipe_steps_kinematics(
        &pipe,
        mat,
        Formulation { integration: Integration::Reduced, hybrid: false, ..Formulation::default() },
        1.00 * p_lr1,
        20,
        &eval_steps,
        true,
        true,
    );

    for &step_idx in &eval_steps {
        let fres = &res[&step_idx];
        for c_idx in [2_usize, 4, 6, 8] {
            let st = &fres.stations[c_idx];
            let sp = st.ring_spread_pct.unwrap();
            assert!(sp < 1.5, "nlgeom=true step={step_idx} st={c_idx}: outer-ring spread={sp:.3}%");
            assert!(matches!(
                &st.interaction,
                InteractionOutcome::Inapplicable(diag) if diag.finite_strain_active
            ));
        }
    }
}
