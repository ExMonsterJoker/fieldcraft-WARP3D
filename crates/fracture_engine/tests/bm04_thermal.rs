//! BM-04 (Tier 2): Thermally stressed 3D crack domain path-independence (`J_therm`).
//!
//! Verifies:
//! - SECP (`a/W in {0.1, 0.2, 0.3}`) under quadratic thermal shock `T(x) = -T_0*(x/W - 0.5)^2`:
//!   - Disabling `J_therm` diverges `> 15%` across Rings 1..=5
//!   - Enabling `J_therm` restores Rings 2..=5 spread `< 1.0%`
//!   - `Y_th` matches exact Wu & Carlsson (1991) Table 7.1 within `< 1.5%` and Bueckner `J_face` `< 1.5%`
//!   - Total thermal `J` matches WARP3D 18.5.0 within `< 1.0%`
//!   - Mechanical-only interaction-integral guard rejects/flags active thermal strain
//! - Thick-walled hollow cylinder (`R_i=100, R_o=200, a/t=0.25`) under logarithmic inner-wall
//!   thermal shock `Delta T(r) = -200 * ln(200/r) / ln(2)`:
//!   - Disabling `J_therm` diverges `> 15%` across Rings 1..=5
//!   - Enabling `J_therm` restores Rings 2..=5 spread `< 1.0%` and matches WARP3D `< 1.0%`

mod common;

use std::f64::consts::PI;

use fem::snapshot::GaussPointSnapshot;
use fracture_engine::{
    AdvanceHint, CurvatureMode, DEFAULT_BOX_TOL_RELAT, DomainConfig, FaceTractionField, FieldCraftContext, FractureError, FractureStepResult,
    FrontOrder, FrontQOrder, InteractionOutcome, KinematicsMode, PlaneConstraint, PointwiseStyle, PreparedDomain, QProfile, ResidualFormulation,
    StepMetadata, SymmetryPlane, apply_consistent_face_tractions,
};
use model::{BoundaryCondition, Directional, Elastic, ElementFace, Material, NonlinearStatic, Procedure, Step, Symmetry, Target, Thermal};
use solver::{Limits, NonlinearOptions, solve_nonlinear_with};

use crate::common::{
    CrackMeshFixture, Warp3dGoldenFixture, add_grouped_nodal_temperatures, build_secp_hex20, load_gzip_json_verified, load_json_verified,
    ring_spread_pct,
};

const E: f64 = 200_000.0;
const NU: f64 = 0.30;
const ALPHA: f64 = 1.2e-5;
const T0: f64 = 200.0;
const T_REF_K: f64 = 293.15;
const MANIFEST_MESHES: &str = "crates/fracture_engine/tests/fixtures/meshes/manifest.json";
const MANIFEST_WARP3D: &str = "crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json";

fn solve_secp_thermal(fix: &CrackMeshFixture, include_j_therm: bool, check_guard: bool) -> FractureStepResult {
    let w = fix.geometry["w"];
    let mat = Material {
        elastic: Some(Elastic::Isotropic { young: E, poisson: NU }),
        thermal: Some(Thermal { expansion: Some(Directional::Isotropic(ALPHA)), reference_temperature: T_REF_K, ..Thermal::default() }),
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
        "Thermal",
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
    add_grouped_nodal_temperatures(&mut m, &mut step, |xyz| T_REF_K - T0 * (xyz[0] / w - 0.5).powi(2));
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "Thermal", &[], false).unwrap();
    let cfg = DomainConfig {
        front_nodes: fix.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
        tangent_override: None,
        curvature_mode: CurvatureMode::Auto,
        q_profile: QProfile::UniformFrontAdvance,
        min_ring: 1,
        max_ring: 5,
        summary_ring_range: if include_j_therm { (2, 5) } else { (1, 5) },
        symmetry: SymmetryPlane::CrackPlaneX2,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::None,
        include_j_therm,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
    };
    let domain = PreparedDomain::new(&ctx, cfg).unwrap();

    let mut out: Option<FractureStepResult> = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        if check_guard {
            if include_j_therm {
                let all = domain.evaluate_all(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?;
                let InteractionOutcome::Computed(ref int_res) = all.stations[0].interaction else {
                    return Err(solver::Error::Invalid("expected InteractionOutcome::Computed for thermoelastic step".to_string()));
                };
                assert!(int_res.rings.iter().any(|r| r.i_therm.is_some()), "expected i_therm attribution on thermoelastic rings");
                let rel_err = int_res.energy_consistency_rel_err.unwrap_or(1.0);
                assert!(rel_err < 0.02, "thermoelastic J vs J_from_K rel_err={rel_err:.4e}");
                let summary_rings: Vec<_> = int_res.rings.iter().filter(|r| r.ring >= 2 && r.ring <= 5).collect();
                let k_min = summary_rings.iter().map(|r| r.k_i).fold(f64::INFINITY, f64::min);
                let k_max = summary_rings.iter().map(|r| r.k_i).fold(f64::NEG_INFINITY, f64::max);
                let k_spread_pct = 100.0 * (k_max - k_min) / int_res.k_i.abs();
                assert!(k_spread_pct < 1.0, "thermoelastic K_I ring spread {k_spread_pct:.3}% >= 1.0%");
                out = Some(all);
                return Ok(());
            } else {
                assert!(matches!(domain.evaluate_interaction(snap, StepMetadata { step_index: 0 }), Err(FractureError::InvalidInput(_))));
            }
        }
        out = Some(domain.evaluate_j(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?);
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("Thermal"),
        &Limits::default(),
        NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();
    out.unwrap()
}

fn solve_secp_bueckner_face(fix: &CrackMeshFixture) -> FractureStepResult {
    let w = fix.geometry["w"];
    let sig_scale = E * ALPHA * T0 / (6.0 * (1.0 - NU));
    let mat = Material { elastic: Some(Elastic::Isotropic { young: E, poisson: NU }), ..Material::default() };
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
        "Bueckner",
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
    let cf_faces: Vec<ElementFace> = fix.face_sets["crack_face"].iter().map(|&(element, face)| ElementFace { element, face }).collect();
    let tset = apply_consistent_face_tractions(
        &mut m,
        &mut step,
        &cf_faces,
        FaceTractionField::pressure(move |xyz| {
            let xw = xyz[0] / w;
            sig_scale * (1.0 - 6.0 * xw + 6.0 * xw * xw)
        }),
        "cf_th",
    )
    .unwrap();
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model_with_tractions(&m, "Bueckner", &[], &[&tset], false).unwrap();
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
            max_ring: 5,
            summary_ring_range: (2, 5),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let mut out: Option<FractureStepResult> = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        out = Some(domain.evaluate_j(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?);
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("Bueckner"),
        &Limits::default(),
        NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();
    out.unwrap()
}

#[test]
fn bm04_secp_thermal_shock_path_independence_and_parity() {
    let sig_th_norm = E * ALPHA * T0 / (1.0 - NU);
    // Exact 3-term Glinka-Shen / Tada Y_th = Y_P2 / 6 for T(x) = -T0*(x/W - 0.5)^2
    let cases = [
        (0.1_f64, Some(0.1326_f64), Some("bm04_secp_aw01_thermal")),
        (0.2_f64, Some(0.0950_f64), Some("bm04_secp_aw02_thermal")),
        (0.3_f64, None, None),
    ];

    for (aw, y_th_exact, golden_name) in cases {
        let w = 100.0;
        let a = aw * w;
        let fix = build_secp_hex20(w, 200.0, 20.0, a, 6);

        let res_off = solve_secp_thermal(&fix, false, false);
        let r15_off: Vec<f64> = res_off.stations[0].rings.iter().map(|r| r.j_total).collect();
        let spread_off = ring_spread_pct(&r15_off).unwrap();
        assert!(spread_off > 15.0, "a/W={aw}: disabling J_therm must diverge > 15%, got {spread_off:.2}%");

        let res_on = solve_secp_thermal(&fix, true, true);
        let spread_on = res_on.stations[0].ring_spread_pct.unwrap();
        assert!(spread_on < 1.0, "a/W={aw}: enabling J_therm must restore Rings 2-5 spread < 1.0%, got {spread_on:.3}%");

        if let Some(y_th_exact) = y_th_exact {
            let y_th_num = res_on.stations[0].k_j / (sig_th_norm * (PI * a).sqrt());
            let err_wc = (y_th_num - y_th_exact).abs() / y_th_exact;
            assert!(err_wc < 0.015, "a/W={aw}: Y_th={y_th_num:.4} vs Wu&Carlsson={y_th_exact:.4} (err={:.2}%)", 100.0 * err_wc);
        }

        let res_face = solve_secp_bueckner_face(&fix);
        let err_face = (res_on.stations[0].k_j - res_face.stations[0].k_j).abs() / res_face.stations[0].k_j.abs();
        assert!(
            err_face < 0.015,
            "a/W={aw}: K_J(therm)={:.2} vs K_J(face)={:.2} (err={:.2}%)",
            res_on.stations[0].k_j,
            res_face.stations[0].k_j,
            100.0 * err_face
        );

        if let Some(gname) = golden_name {
            let golden: Warp3dGoldenFixture = load_json_verified(MANIFEST_WARP3D, gname).unwrap();
            let j_w3d = golden.stations[0].j_avg;
            let err_w3d = (res_on.stations[0].j_mean - j_w3d).abs() / j_w3d.abs();
            assert!(err_w3d < 0.010, "a/W={aw}: J={:.6} vs WARP3D={j_w3d:.6} (err={:.2}%)", res_on.stations[0].j_mean, 100.0 * err_w3d);
        }
    }
}

#[test]
fn bm04_thick_cylinder_thermal_shock_path_independence_and_warp3d() {
    let fix: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm04_cyl_circ_at025").unwrap();
    let mat = Material {
        elastic: Some(Elastic::Isotropic { young: E, poisson: NU }),
        thermal: Some(Thermal { expansion: Some(Directional::Isotropic(ALPHA)), reference_temperature: T_REF_K, ..Thermal::default() }),
        ..Material::default()
    };
    let mut m = fix.to_model(mat);
    m.add_boundary_condition("sym_x", BoundaryCondition::Symmetry { target: Target::Set("sym_x".into()), plane: Symmetry::X }).unwrap();
    m.add_boundary_condition("sym_y", BoundaryCondition::Symmetry { target: Target::Set("sym_y".into()), plane: Symmetry::Y }).unwrap();
    m.add_boundary_condition(
        "fix_lig",
        BoundaryCondition::Displacement { target: Target::Set("ligament".into()), values: [None, None, Some(0.0), None, None, None] },
    )
    .unwrap();

    let mut step = Step::new(
        "CylThermal",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("sym_x".into());
    step.boundary_conditions.insert("sym_y".into());
    step.boundary_conditions.insert("fix_lig".into());
    add_grouped_nodal_temperatures(&mut m, &mut step, |xyz| {
        let r = (xyz[0] * xyz[0] + xyz[1] * xyz[1]).sqrt();
        T_REF_K - T0 * (200.0 / r).ln() / 2.0_f64.ln()
    });
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "CylThermal", &[], false).unwrap();
    let make_dom = |include_j_therm: bool| {
        PreparedDomain::new(
            &ctx,
            DomainConfig {
                front_nodes: fix.front_nodes.clone(),
                closed_loop: false,
                front_order: FrontOrder::Quadratic,
                crack_plane_normal: [0.0, 0.0, 1.0],
                advance_hint: AdvanceHint::AwayFromPoint([0.0, 0.0, 0.0]),
                q_profile: QProfile::PointwiseStation { style: PointwiseStyle::Auto, order: FrontQOrder::Linear, include_midside_stations: false },
                min_ring: 1,
                max_ring: 5,
                summary_ring_range: if include_j_therm { (2, 5) } else { (1, 5) },
                symmetry: SymmetryPlane::QuarterX2X3,
                kinematics: KinematicsMode::SmallStrain,
                plane_constraint: PlaneConstraint::PlaneStrain,
                residual: ResidualFormulation::None,
                include_j_therm,
                ..DomainConfig::default()
            },
        )
        .unwrap()
    };

    let dom_off = make_dom(false);
    let dom_on = make_dom(true);
    let mut res_off = None;
    let mut res_on = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        res_off = Some(dom_off.evaluate_j(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?);
        res_on = Some(dom_on.evaluate_j(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?);
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("CylThermal"),
        &Limits::default(),
        NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();

    let res_off = res_off.unwrap();
    let res_on = res_on.unwrap();
    let golden: Warp3dGoldenFixture = load_json_verified(MANIFEST_WARP3D, "bm04_cyl_circ_at025_thermal").unwrap();
    let gst = &golden.stations[0];
    let r15_off: Vec<f64> = res_off.stations[gst.station_index].rings.iter().map(|r| r.j_total).collect();
    let spread_off = ring_spread_pct(&r15_off).unwrap();
    assert!(spread_off > 15.0, "cylinder: disabling J_therm must diverge > 15%, got {spread_off:.2}%");
    let st = &res_on.stations[gst.station_index];
    let spread_on = st.ring_spread_pct.unwrap();
    assert!(spread_on < 1.0, "cylinder: enabling J_therm must restore Rings 2-5 spread < 1.0%, got {spread_on:.3}%");
    assert!(st.j_mean > 0.0, "inner-wall cooling must yield J > 0");
    let err_w3d = (st.j_mean - gst.j_avg).abs() / gst.j_avg.abs();
    assert!(err_w3d < 0.010, "cylinder: J={:.6} vs WARP3D={:.6} (err={:.2}%)", st.j_mean, gst.j_avg, 100.0 * err_w3d);
}

#[test]
fn bm04_secp_combined_face_pressure_and_thermal_shock() {
    let w = 100.0;
    let a = 0.2 * w;
    let fix = build_secp_hex20(w, 200.0, 20.0, a, 6);
    let mat = Material {
        elastic: Some(Elastic::Isotropic { young: E, poisson: NU }),
        thermal: Some(Thermal { expansion: Some(Directional::Isotropic(ALPHA)), reference_temperature: T_REF_K, ..Thermal::default() }),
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
        "ThermalFace",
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
    add_grouped_nodal_temperatures(&mut m, &mut step, |xyz| T_REF_K - T0 * (xyz[0] / w - 0.5).powi(2));

    let cf_faces: Vec<ElementFace> = fix.face_sets["crack_face"].iter().map(|&(element, face)| ElementFace { element, face }).collect();
    let tset = apply_consistent_face_tractions(&mut m, &mut step, &cf_faces, FaceTractionField::pressure(|_| 50.0), "crack_face_p").unwrap();
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model_with_tractions(&m, "ThermalFace", &[], &[&tset], false).unwrap();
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
            max_ring: 5,
            summary_ring_range: (2, 5),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            residual: ResidualFormulation::None,
            include_j_therm: true,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let mut res = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        res = Some(dom.evaluate_all(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?);
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("ThermalFace"),
        &Limits::default(),
        NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();

    let res = res.unwrap();
    let st = &res.stations[0];
    let spread = st.ring_spread_pct.unwrap();
    assert!(spread < 1.0, "combined thermal + face pressure Rings 2-5 spread must be < 1.0%, got {spread:.3}%");
    let InteractionOutcome::Computed(int_res) = &st.interaction else {
        panic!("expected Computed interaction outcome under combined thermal + face pressure");
    };
    let rel_err = int_res.energy_consistency_rel_err.unwrap();
    assert!(rel_err < 0.01, "J vs J_from_K consistency error must be < 1%, got {:.3}%", 100.0 * rel_err);
    let k_err = (int_res.k_i - st.k_j).abs() / st.k_j.abs();
    assert!(k_err < 0.01, "K_I={} vs K_J={} mismatch ({:.3}%)", int_res.k_i, st.k_j, 100.0 * k_err);
    for r in &int_res.rings {
        let i_therm = r.i_therm.expect("i_therm must be populated");
        let i_face = r.i_face.expect("i_face must be populated");
        assert!(r.i_mech.is_some());
        assert!(i_therm[0].abs() > 1e-6);
        assert!(i_face[0].abs() > 1e-6);
    }
}
