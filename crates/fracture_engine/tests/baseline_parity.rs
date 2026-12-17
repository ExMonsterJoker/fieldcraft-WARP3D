//! Parity and semantics tests for `ResidualFormulation::InitialStateJ7J8`
//! (`baseline: None` vs `InitialStateBaseline`) and `NonlinearOptions::skip_step0_equilibrium`.

mod common;

use std::collections::BTreeMap;
use std::f64::consts::PI;

use fem::initial::InitialFields;
use fem::snapshot::GaussPointSnapshot;
use fracture_engine::{
    AdvanceHint, DomainConfig, FieldCraftContext, FractureError, FrontOrder, InitialStateBaseline, KinematicsMode, PlaneConstraint, PreparedDomain,
    QProfile, ResidualFormulation, StepMetadata, SymmetryPlane,
};
use model::{BoundaryCondition, Elastic, HardeningPoint, Load, Material, NonlinearStatic, Plastic, Procedure, Step, Target};
use solver::{Limits, NonlinearOptions, solve_nonlinear_with};

use crate::common::build_secp_hex20;

const E: f64 = 206_000.0;
const NU: f64 = 0.30;

fn build_secp_residual_model(sig0: f64, sigma_y: f64, tension_mpa: f64) -> (common::CrackMeshFixture, model::Model, InitialFields) {
    let w = 100.0;
    let a = 20.0;
    let fix = build_secp_hex20(w, 200.0, 20.0, a, 6);
    let mat = Material {
        elastic: Some(Elastic::Isotropic { young: E, poisson: NU }),
        plastic: Some(Plastic::Table {
            points: vec![HardeningPoint { stress: sigma_y, strain: 0.0 }, HardeningPoint { stress: sigma_y + 2000.0, strain: 0.2 }],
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
    m.add_load("tension", Load::Pressure { set: "load_end".into(), magnitude: -tension_mpa }).unwrap();

    let mut step = Step::new(
        "Step1",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 4,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("fix_z".into());
    step.boundary_conditions.insert("fix_lig".into());
    step.boundary_conditions.insert("fix_pin_x".into());
    step.loads.insert("tension".into());
    m.add_step(step, None).unwrap();

    let pts = fem::quadrature::Rule::Hex(3).points();
    let mut stress_map = BTreeMap::new();
    for (&elbl, el) in m.elements() {
        let mut xyz = [[0.0_f64; 3]; 20];
        for (idx, &nid) in el.nodes.iter().enumerate() {
            xyz[idx] = m.node(nid).unwrap().xyz;
        }
        let mut s_vals = Vec::with_capacity(pts.len());
        for pt in &pts {
            let sh = fem::shape::hex20(pt.xi);
            let mut x_gp = 0.0;
            for (idx, &n_a) in sh.values().iter().enumerate() {
                x_gp += n_a * xyz[idx][0];
            }
            let syy = sig0 * (2.0 * PI * x_gp / w).cos();
            s_vals.push([0.0, syy, NU * syy, 0.0, 0.0, 0.0]);
        }
        stress_map.insert(elbl, s_vals);
    }
    let init = InitialFields { stress: Some(stress_map), eigenstrain: None };
    (fix, m, init)
}

fn prepare_secp_domain(m: &model::Model, fix: &common::CrackMeshFixture) -> PreparedDomain {
    let ctx = FieldCraftContext::from_model(m, "Step1", &[], true).unwrap();
    PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 5,
            summary_ring_range: (2, 5),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            residual: ResidualFormulation::InitialStateJ7J8 { baseline: None, omit_j7_j8_front_elems: false },
            include_j_therm: false,
            ..DomainConfig::default()
        },
    )
    .unwrap()
}

#[test]
fn baseline_none_matches_captured_baseline_when_step0_is_elastic() {
    let (fix, m, init) = build_secp_residual_model(40.0, 400.0, 30.0);
    let dom_none = prepare_secp_domain(&m, &fix);
    let mut dom_base: Option<PreparedDomain> = None;
    let mut j_none_inc1 = None;
    let mut j_base_inc1 = None;

    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        if snap.increment() == 0 {
            let b: InitialStateBaseline = dom_none.capture_baseline(snap).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            dom_base = Some(
                dom_none
                    .with_residual(ResidualFormulation::InitialStateJ7J8 { baseline: Some(b), omit_j7_j8_front_elems: false })
                    .map_err(|e| solver::Error::Invalid(e.to_string()))?,
            );
        } else if let Some(ref db) = dom_base {
            let r_none = dom_none.evaluate_j(snap, StepMetadata { step_index: 1 }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            let r_base = db.evaluate_j(snap, StepMetadata { step_index: 1 }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            j_none_inc1 = Some(r_none.stations[0].j_mean);
            j_base_inc1 = Some(r_base.stations[0].j_mean);
        }
        Ok(())
    };

    solve_nonlinear_with(
        &m,
        Some("Step1"),
        &Limits::default(),
        NonlinearOptions { initial: Some(&init), observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();

    let jn = j_none_inc1.expect("inc 1 j with baseline: None");
    let jb = j_base_inc1.expect("inc 1 j with baseline: Some");
    assert!(jn > 0.0);
    assert!((jn - jb).abs() <= 1.0e-12 * jn.abs(), "elastic Step-0 parity mismatch: none={jn}, base={jb}");
}

#[test]
fn baseline_none_preserves_step0_plasticity_while_baseline_some_subtracts_it() {
    let (fix, m, init) = build_secp_residual_model(110.0, 120.0, 25.0);
    let dom_none = prepare_secp_domain(&m, &fix);
    let mut dom_base: Option<PreparedDomain> = None;
    let mut step0_j = None;
    let mut step0_max_wp0 = 0.0_f64;
    let mut j_none_inc1 = None;
    let mut j_base_inc1 = None;

    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        if snap.increment() == 0 {
            for &eid in m.elements().keys() {
                for gp in snap.element_gauss_points(eid)? {
                    step0_max_wp0 = step0_max_wp0.max(gp.w_plastic_0);
                }
            }
            let r0 = dom_none.evaluate_j(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            step0_j = Some(r0.stations[0].j_mean);

            let b = dom_none.capture_baseline(snap).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            let db = dom_none
                .with_residual(ResidualFormulation::InitialStateJ7J8 { baseline: Some(b), omit_j7_j8_front_elems: false })
                .map_err(|e| solver::Error::Invalid(e.to_string()))?;
            assert!(matches!(db.evaluate_j(snap, StepMetadata { step_index: 0 }), Err(FractureError::InvalidBaselineIncrement { .. })));
            dom_base = Some(db);
        } else if let Some(ref db) = dom_base {
            let r_none = dom_none.evaluate_j(snap, StepMetadata { step_index: 1 }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            let r_base = db.evaluate_j(snap, StepMetadata { step_index: 1 }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
            j_none_inc1 = Some(r_none.stations[0].j_mean);
            j_base_inc1 = Some(r_base.stations[0].j_mean);
        }
        Ok(())
    };

    solve_nonlinear_with(
        &m,
        Some("Step1"),
        &Limits::default(),
        NonlinearOptions { initial: Some(&init), observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();

    assert!(step0_max_wp0 > 0.0, "expected Step-0 crack-tip plastic work > 0, got {step0_max_wp0}");
    assert!(step0_j.unwrap() > 0.0, "expected positive Step-0 J with baseline: None");
    let jn = j_none_inc1.expect("inc 1 j with baseline: None");
    let jb = j_base_inc1.expect("inc 1 j with baseline: Some");
    assert!(jn > jb, "expected baseline: None ({jn}) > baseline: Some ({jb}) when Step 0 yields");
}

#[test]
fn skip_step0_equilibrium_skips_step0_and_warns() {
    let (_fix, m, init) = build_secp_residual_model(40.0, 400.0, 30.0);
    let mut saw_inc0 = false;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        if snap.increment() == 0 {
            saw_inc0 = true;
        }
        Ok(())
    };

    let res = solve_nonlinear_with(
        &m,
        Some("Step1"),
        &Limits::default(),
        NonlinearOptions { initial: Some(&init), observer: Some(&mut observer), skip_step0_equilibrium: true, ..Default::default() },
    )
    .unwrap();

    assert!(!saw_inc0, "observer must not see inc == 0 when skip_step0_equilibrium is true");
    assert!(res.nonlinear.as_ref().unwrap().step0.is_none());
    assert!(res.warnings.iter().any(|w| w.contains("skip_step0_equilibrium")), "expected warning, got {:?}", res.warnings);
}
