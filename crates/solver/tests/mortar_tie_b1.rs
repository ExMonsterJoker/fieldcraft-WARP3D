//! Stage B1a mortar-tie diagnostics, guard, and inclined-symmetry crosspoint tests.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Formulation, Load, Material, Model, Procedure, Section, SectionKind, Set, Step,
    Symmetry, Target, Tie,
};
use fieldcraft_solver::{Limits, diagnose_structural, solve_static};

fn add_steel_material(model: &mut Model, young: f64, poisson: f64) {
    model
        .add_material("steel", Material { elastic: Some(Elastic::Isotropic { young, poisson }), ..Material::default() })
        .unwrap();
}

fn add_hex8_box(model: &mut Model, base_node: u32, elem_id: u32, x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) {
    let coords = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    for (i, xyz) in coords.into_iter().enumerate() {
        model.set_node(base_node + i as u32, xyz).unwrap();
    }
    let nodes: Vec<u32> = (0..8).map(|i| base_node + i).collect();
    model.set_element(elem_id, ElementKind::Hex8, nodes).unwrap();
}

fn two_tied_hex8_model(pos_tol: Option<f64>, z_gap: f64, sec_x_shift: f64) -> Model {
    two_tied_hex8_model_opt(pos_tol, z_gap, sec_x_shift, true)
}

fn two_tied_hex8_model_opt(pos_tol: Option<f64>, z_gap: f64, sec_x_shift: f64, with_step: bool) -> Model {
    let mut m = Model::default();
    add_steel_material(&mut m, 200_000.0, 0.3);
    // Main hex8: [0, 1] x [0, 1] x [0, 1]; top face is face 2 (+Z: nodes 5,6,7,8).
    add_hex8_box(&mut m, 1, 1, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
    // Secondary hex8: [sec_x_shift, 1 + sec_x_shift] x [0, 1] x [1 + z_gap, 2 + z_gap];
    // bottom face is face 1 (-Z: nodes 9,10,11,12).
    add_hex8_box(&mut m, 9, 2, sec_x_shift, 1.0 + sec_x_shift, 0.0, 1.0, 1.0 + z_gap, 2.0 + z_gap);

    m.add_set("all", Set { elements: vec![1, 2], ..Set::default() }).unwrap();
    m.add_set("main_top", Set { faces: vec![ElementFace { element: 1, face: 2 }], ..Set::default() }).unwrap();
    m.add_set("sec_bot", Set { faces: vec![ElementFace { element: 2, face: 1 }], ..Set::default() }).unwrap();
    m.add_section(
        "solid",
        Section {
            set: "all".into(),
            material: "steel".into(),
            kind: SectionKind::Solid {},
            formulation: Formulation::default(),
            reference_point: None,
        },
    )
    .unwrap();
    m.add_tie(
        "t1",
        Tie {
            main: "main_top".into(),
            secondary: "sec_bot".into(),
            position_tolerance: pos_tol,
        },
    )
    .unwrap();
    if with_step {
        m.add_step(Step::new("Base", Procedure::Static {}), None).unwrap();
    }
    m
}

#[test]
fn diagnose_structural_zero_ties_returns_empty() {
    let m = Model::default();
    let d = diagnose_structural(&m, &Limits::default()).unwrap();
    assert!(d.ties.is_empty());
}

#[test]
fn diagnose_structural_reports_explicit_tolerance_and_coverage() {
    let m = two_tied_hex8_model(Some(0.05), 0.0, 0.0);
    let d = diagnose_structural(&m, &Limits::default()).unwrap();
    assert_eq!(d.ties.len(), 1);
    let st = &d.ties[0];
    assert_eq!(st.name, "t1");
    assert!(st.has_explicit_position_tolerance);
    assert_eq!(st.untied_nodes, 0);
    assert_eq!(st.negative_total_nodes, 0);
    assert!((st.min_coverage_ratio - 1.0).abs() < 1e-10, "min_cov={}", st.min_coverage_ratio);
    assert!((st.max_coverage_ratio - 1.0).abs() < 1e-10, "max_cov={}", st.max_coverage_ratio);
    assert!(st.max_normal_gap < 1e-12);
    assert!(st.max_chord_separation < 1e-12);
    assert!(st.max_stencil_width >= 2);
}

#[test]
fn diagnose_structural_flags_default_tolerance_and_gap_untied_nodes() {
    // No explicit position_tolerance, large gap exceeding default 0.5 * thickness (0.5).
    let m = two_tied_hex8_model(None, 0.8, 0.0);
    let d = diagnose_structural(&m, &Limits::default()).unwrap();
    let st = &d.ties[0];
    assert!(!st.has_explicit_position_tolerance);
    assert_eq!(st.untied_nodes, 4);
    assert_eq!(st.negative_total_nodes, 4);
    assert_eq!(st.min_coverage_ratio, 0.0);
    assert_eq!(st.max_coverage_ratio, 0.0);
}

#[test]
fn diagnose_structural_reports_partial_coverage_on_overhang() {
    // Shift secondary face by 0.25 in +X so only 75% overlaps main face.
    let m = two_tied_hex8_model(Some(0.05), 0.0, 0.25);
    let d = diagnose_structural(&m, &Limits::default()).unwrap();
    let st = &d.ties[0];
    assert!(st.has_explicit_position_tolerance);
    assert!(st.min_coverage_ratio < 0.99, "expected partial coverage < 0.99, got {}", st.min_coverage_ratio);
}

#[test]
fn diagnose_structural_shared_node_multi_tie_attribution() {
    // Two ties sharing the same secondary surface: both ties must receive the untied attribution.
    let mut m = two_tied_hex8_model(Some(0.05), 0.5, 0.0);
    m.add_tie(
        "t2",
        Tie {
            main: "main_top".into(),
            secondary: "sec_bot".into(),
            position_tolerance: Some(0.05),
        },
    )
    .unwrap();
    let d = diagnose_structural(&m, &Limits::default()).unwrap();
    assert_eq!(d.ties.len(), 2);
    for st in &d.ties {
        assert_eq!(st.untied_nodes, 4, "tie `{}` missing shared untied attribution", st.name);
        assert_eq!(st.negative_total_nodes, 4, "tie `{}` missing shared negative_total attribution", st.name);
    }
}

#[test]
fn project_tie_crosspoints_handles_inclined_symmetry_plane_k1_and_k2() {
    let mut m = two_tied_hex8_model_opt(Some(0.05), 0.0, 0.0, false);
    // Hold bottom of main hex in Z, fix one corner in X/Y to prevent rigid motion.
    m.add_set("bot", Set { nodes: vec![1, 2, 3, 4], ..Set::default() }).unwrap();
    m.add_set("top", Set { nodes: vec![13, 14, 15, 16], ..Set::default() }).unwrap();
    m.add_set("pin", Set { nodes: vec![1], ..Set::default() }).unwrap();
    m.add_set("sym_inclined", Set { nodes: vec![1, 5, 9, 13], ..Set::default() }).unwrap();
    m.add_set("sym_y0", Set { nodes: vec![1, 2, 5, 6, 9, 10, 13, 14], ..Set::default() }).unwrap();

    // Node 9 sits on BOTH the inclined symmetry plane (k=1) and y=0 symmetry plane (k=2).
    m.add_boundary_condition(
        "fix_z",
        BoundaryCondition::Displacement { target: Target::Set("bot".into()), values: [None, None, Some(0.0), None, None, None] },
    )
    .unwrap();
    m.add_boundary_condition(
        "fix_pin",
        BoundaryCondition::Displacement { target: Target::Set("pin".into()), values: [Some(0.0), Some(0.0), Some(0.0), None, None, None] },
    )
    .unwrap();
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    m.add_boundary_condition(
        "sym_45",
        BoundaryCondition::Symmetry {
            target: Target::Set("sym_inclined".into()),
            plane: Symmetry::from_normal([inv_s2, -inv_s2, 0.0]).unwrap(),
        },
    )
    .unwrap();
    m.add_boundary_condition(
        "sym_y",
        BoundaryCondition::Displacement { target: Target::Set("sym_y0".into()), values: [None, Some(0.0), None, None, None, None] },
    )
    .unwrap();
    // Apply uniform +Z tension on the top face.
    m.add_load("pull", Load::Force { target: Target::Set("top".into()), vector: [0.0, 0.0, 10.0], distribution: fieldcraft_model::Distribution::PerNode })
        .unwrap();

    let mut step = Step::new("Static", Procedure::Static {});
    step.boundary_conditions.insert("fix_z".into());
    step.boundary_conditions.insert("fix_pin".into());
    step.boundary_conditions.insert("sym_45".into());
    step.boundary_conditions.insert("sym_y".into());
    step.loads.insert("pull".into());
    m.add_step(step, None).unwrap();

    let res = solve_static(&m, Some("Static"), &Limits::default()).expect("inclined symmetry crosspoint should solve cleanly");
    assert!(res.displacement.iter().flat_map(|d| d.iter()).all(|v| v.is_finite()));
    // Top nodes should move strictly upward (+Z).
    for slot in 12..16 {
        assert!(res.displacement[slot][2] > 0.0, "expected +Z motion at top node slot {slot}");
    }
}
