//! Stage B1a mortar-tie diagnostics, guard, and inclined-symmetry crosspoint tests.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use fieldcraft_mesh::cdt::{CdtOptions, tetrahedralize};
use fieldcraft_mesh::surface::{BoundarySurface, SurfaceOptions};
use fieldcraft_mesh::tet::geometry::AnalyticSurface;
use fieldcraft_mesh::tet::{Order, QualityOptions, quality_mesh};
use fieldcraft_model::{
    BoundaryCondition, Directional, Distribution, Elastic, ElementFace, ElementKind, Formulation, Load, Material, Model, Procedure, Section,
    SectionKind, Set, Step, Symmetry, Target, Thermal, Tie,
};
use fieldcraft_solver::{Limits, diagnose_heat, diagnose_structural, solve_heat, solve_static};

fn add_steel_material(model: &mut Model, young: f64, poisson: f64) {
    model.add_material("steel", Material { elastic: Some(Elastic::Isotropic { young, poisson }), ..Material::default() }).unwrap();
}

fn add_hex8_box(model: &mut Model, base_node: u32, elem_id: u32, x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) {
    let coords = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
    for (i, xyz) in coords.into_iter().enumerate() {
        model.set_node(base_node + i as u32, xyz).unwrap();
    }
    let nodes: Vec<u32> = (0..8).map(|i| base_node + i).collect();
    model.set_element(elem_id, ElementKind::Hex8, nodes).unwrap();
}

fn add_hex20_box(
    model: &mut Model,
    base_node: u32,
    elem_id: u32,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    z0: f64,
    z1: f64,
    z_mid_bump: impl Fn(f64, f64, f64) -> f64,
) {
    let xm = 0.5 * (x0 + x1);
    let ym = 0.5 * (y0 + y1);
    let zm = 0.5 * (z0 + z1);
    let pts = [
        // Corners 0..7
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
        // Bottom mid-sides 8..11
        [xm, y0, z0 + z_mid_bump(xm, y0, z0)],
        [x1, ym, z0 + z_mid_bump(x1, ym, z0)],
        [xm, y1, z0 + z_mid_bump(xm, y1, z0)],
        [x0, ym, z0 + z_mid_bump(x0, ym, z0)],
        // Top mid-sides 12..15
        [xm, y0, z1 + z_mid_bump(xm, y0, z1)],
        [x1, ym, z1 + z_mid_bump(x1, ym, z1)],
        [xm, y1, z1 + z_mid_bump(xm, y1, z1)],
        [x0, ym, z1 + z_mid_bump(x0, ym, z1)],
        // Vertical mid-sides 16..19
        [x0, y0, zm],
        [x1, y0, zm],
        [x1, y1, zm],
        [x0, y1, zm],
    ];
    for (i, xyz) in pts.into_iter().enumerate() {
        model.set_node(base_node + i as u32, xyz).unwrap();
    }
    model.set_element(elem_id, ElementKind::Hex20, (0..20).map(|i| base_node + i).collect()).unwrap();
}

fn add_tet10_prism_at(model: &mut Model, base_node: u32, elem_id: u32, c0: [f64; 3], c1: [f64; 3], c2: [f64; 3], c3: [f64; 3]) {
    let mid = |a: [f64; 3], b: [f64; 3]| [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
    let pts = [c0, c1, c2, c3, mid(c0, c1), mid(c1, c2), mid(c2, c0), mid(c0, c3), mid(c1, c3), mid(c2, c3)];
    for (i, xyz) in pts.into_iter().enumerate() {
        model.set_node(base_node + i as u32, xyz).unwrap();
    }
    model.set_element(elem_id, ElementKind::Tet10, (0..10).map(|i| base_node + i).collect()).unwrap();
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
    m.add_tie("t1", Tie { main: "main_top".into(), secondary: "sec_bot".into(), position_tolerance: pos_tol }).unwrap();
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
    assert_eq!(st.negative_total_nodes, 0, "out-of-tolerance empty rows must not count as negative_total_nodes");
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
    m.add_tie("t2", Tie { main: "main_top".into(), secondary: "sec_bot".into(), position_tolerance: Some(0.05) }).unwrap();
    let d = diagnose_structural(&m, &Limits::default()).unwrap();
    assert_eq!(d.ties.len(), 2);
    for st in &d.ties {
        assert_eq!(st.untied_nodes, 4, "tie `{}` missing shared untied attribution", st.name);
        assert_eq!(st.negative_total_nodes, 0, "tie `{}` must not conflate empty rows with negative_total_nodes", st.name);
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
        BoundaryCondition::Symmetry { target: Target::Set("sym_inclined".into()), plane: Symmetry::from_normal([inv_s2, -inv_s2, 0.0]).unwrap() },
    )
    .unwrap();
    m.add_boundary_condition(
        "sym_y",
        BoundaryCondition::Displacement { target: Target::Set("sym_y0".into()), values: [None, Some(0.0), None, None, None, None] },
    )
    .unwrap();
    // Apply uniform +Z tension on the top face.
    m.add_load(
        "pull",
        Load::Force { target: Target::Set("top".into()), vector: [0.0, 0.0, 10.0], distribution: fieldcraft_model::Distribution::PerNode },
    )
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

#[test]
fn diagnose_structural_curved_face_reports_chord_separation_above_normal_gap() {
    let mut m = Model::default();
    add_steel_material(&mut m, 200_000.0, 0.3);
    // Main Hex20 [0,1]^3 with flat top face (z=1).
    add_hex20_box(&mut m, 1, 1, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, |_, _, _| 0.0);
    // Secondary Hex20 [0,1]^2 x [1,2] whose bottom face mid-sides bulge gently upward (+Z).
    add_hex20_box(&mut m, 100, 2, 0.0, 1.0, 0.0, 1.0, 1.0, 2.0, |_, _, z| if (z - 1.0).abs() < 1e-12 { 0.02 } else { 0.0 });
    // Slightly shift secondary bottom mid-side at (0.5, 0, 1) tangentially in +X to expose
    // quadratic re-interpolation tangential offset omitted by normal gap alone.
    m.set_node(108, [0.53, 0.0, 1.02]).unwrap();
    m.set_node(110, [0.53, 1.0, 1.02]).unwrap();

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
    m.add_tie("curved", Tie { main: "main_top".into(), secondary: "sec_bot".into(), position_tolerance: Some(0.1) }).unwrap();
    m.add_step(Step::new("Base", Procedure::Static {}), None).unwrap();
    let d = diagnose_structural(&m, &Limits::default()).unwrap();
    let st = &d.ties[0];
    assert!(st.max_normal_gap.is_finite() && st.max_normal_gap > 0.0, "max_normal_gap={}", st.max_normal_gap);
    // With `integrate_faces_curved`, projecting along the exact secondary normal removes the
    // tangential offset that flat sub-facet projection left, so chord separation matches or
    // slightly exceeds normal gap (within rounding).
    assert!(
        st.max_chord_separation + 1e-14 >= st.max_normal_gap,
        "expected chord separation ({:.6e}) >= normal gap ({:.6e})",
        st.max_chord_separation,
        st.max_normal_gap
    );
}

#[test]
fn diagnose_structural_flags_true_negative_total_on_partially_covered_quad8() {
    let mut m = Model::default();
    add_steel_material(&mut m, 200_000.0, 0.3);
    // Secondary Quad8 face on [0,1]x[0,1] at z=1 (bottom face of element 2).
    add_hex20_box(&mut m, 100, 2, 0.0, 1.0, 0.0, 1.0, 1.0, 2.0, |_, _, _| 0.0);
    // Small main Quad8 patch covering only [0.02, 0.22] x [0.02, 0.22] at z=1.
    // On this corner sliver the α = 3/8 dual basis function for opposite nodes dips negative,
    // yielding a non-empty overlap row with negative total (distinct from untied empty rows).
    add_hex20_box(&mut m, 1, 1, 0.02, 0.22, 0.02, 0.22, 0.0, 1.0, |_, _, _| 0.0);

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
    m.add_tie("partial_q8", Tie { main: "main_top".into(), secondary: "sec_bot".into(), position_tolerance: Some(0.05) }).unwrap();
    m.add_step(Step::new("Base", Procedure::Static {}), None).unwrap();
    let d = diagnose_structural(&m, &Limits::default()).unwrap();
    let st = &d.ties[0];
    assert!(st.negative_total_nodes > 0, "expected negative_total_nodes > 0 on corner-sliver Quad8 partial overlap, got {st:?}");
    assert!(st.untied_nodes >= st.negative_total_nodes);
}

#[test]
fn diagnose_structural_flags_coverage_above_105_on_corner_double_pairing() {
    let mut m = Model::default();
    add_steel_material(&mut m, 200_000.0, 0.3);
    // Two overlapping main Hex8 elements whose top faces both sit within position_tolerance of the
    // secondary bottom face (simulating double-pairing at a 90° cavity corner).
    add_hex8_box(&mut m, 1, 1, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
    add_hex8_box(&mut m, 10, 2, 0.0, 1.0, 0.0, 1.0, -0.005, 0.995);
    add_hex8_box(&mut m, 20, 3, 0.0, 1.0, 0.0, 1.0, 1.0, 2.0);

    m.add_set("all", Set { elements: vec![1, 2, 3], ..Set::default() }).unwrap();
    m.add_set("main_both", Set { faces: vec![ElementFace { element: 1, face: 2 }, ElementFace { element: 2, face: 2 }], ..Set::default() }).unwrap();
    m.add_set("sec_bot", Set { faces: vec![ElementFace { element: 3, face: 1 }], ..Set::default() }).unwrap();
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
    m.add_tie("double_pair", Tie { main: "main_both".into(), secondary: "sec_bot".into(), position_tolerance: Some(0.05) }).unwrap();
    m.add_step(Step::new("Base", Procedure::Static {}), None).unwrap();
    let d = diagnose_structural(&m, &Limits::default()).unwrap();
    let st = &d.ties[0];
    assert!(st.max_coverage_ratio > 1.05, "expected max_coverage_ratio > 1.05, got {}", st.max_coverage_ratio);
}

#[test]
fn project_tie_crosspoints_handles_k3_and_quadratic_mixed_orientations() {
    // 1. k=3: three linearly independent planes (inclined 45° + Y=0 + Z=0) at secondary node 9.
    {
        let mut m = two_tied_hex8_model_opt(Some(0.05), 0.0, 0.0, false);
        m.add_set("bot", Set { nodes: vec![1, 2, 3, 4], ..Set::default() }).unwrap();
        m.add_set("top", Set { nodes: vec![13, 14, 15, 16], ..Set::default() }).unwrap();
        m.add_set("k3_node", Set { nodes: vec![9], ..Set::default() }).unwrap();
        m.add_set("sym_y0", Set { nodes: vec![1, 2, 5, 6, 9, 10, 13, 14], ..Set::default() }).unwrap();

        m.add_boundary_condition(
            "fix_bot",
            BoundaryCondition::Displacement { target: Target::Set("bot".into()), values: [Some(0.0), Some(0.0), Some(0.0), None, None, None] },
        )
        .unwrap();
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        m.add_boundary_condition(
            "sym_45",
            BoundaryCondition::Symmetry { target: Target::Set("k3_node".into()), plane: Symmetry::from_normal([inv_s2, -inv_s2, 0.0]).unwrap() },
        )
        .unwrap();
        m.add_boundary_condition(
            "sym_y",
            BoundaryCondition::Displacement { target: Target::Set("sym_y0".into()), values: [None, Some(0.0), None, None, None, None] },
        )
        .unwrap();
        m.add_boundary_condition(
            "fix_z9",
            BoundaryCondition::Displacement { target: Target::Set("k3_node".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
        m.add_load("pull", Load::Force { target: Target::Set("top".into()), vector: [0.0, 0.0, 10.0], distribution: Distribution::PerNode }).unwrap();

        let mut step = Step::new("Static", Procedure::Static {});
        for bc in ["fix_bot", "sym_45", "sym_y", "fix_z9"] {
            step.boundary_conditions.insert(bc.into());
        }
        step.loads.insert("pull".into());
        m.add_step(step, None).unwrap();

        let res = solve_static(&m, Some("Static"), &Limits::default()).expect("k=3 crosspoint should solve cleanly");
        assert!(res.displacement.iter().flat_map(|d| d.iter()).all(|v| v.is_finite()));
    }

    // 2. Quadratic mixed Quad8 -> Tri6 AND Tri6 -> Quad8 across an inclined symmetry plane.
    for swap_roles in [false, true] {
        let mut m = Model::default();
        add_steel_material(&mut m, 200_000.0, 0.3);
        // Hex20 [0,1]^3 with top face (Quad8) at z=1.
        add_hex20_box(&mut m, 1, 1, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, |_, _, _| 0.0);
        // Two Tet10s whose bottom Tri6 faces tile [0,1]^2 at z=1 (right-handed orientation).
        add_tet10_prism_at(&mut m, 100, 2, [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 2.0]);
        add_tet10_prism_at(&mut m, 200, 3, [1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 2.0]);

        m.add_set("all", Set { elements: vec![1, 2, 3], ..Set::default() }).unwrap();
        m.add_set("q8_face", Set { faces: vec![ElementFace { element: 1, face: 2 }], ..Set::default() }).unwrap();
        m.add_set("t6_faces", Set { faces: vec![ElementFace { element: 2, face: 1 }, ElementFace { element: 3, face: 1 }], ..Set::default() })
            .unwrap();
        m.add_set("bot", Set { nodes: vec![1, 2, 3, 4, 9, 10, 11, 12], ..Set::default() }).unwrap();
        m.add_set("top", Set { nodes: vec![103, 203], ..Set::default() }).unwrap();
        // Inclined symmetry on the shared corner node at (0,0,1) for both Hex20 (node 5) and Tet10 (node 100).
        m.add_set("sym_inc", Set { nodes: vec![5, 100], ..Set::default() }).unwrap();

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
        let (main, sec) = if swap_roles { ("q8_face", "t6_faces") } else { ("t6_faces", "q8_face") };
        m.add_tie("mixed_t", Tie { main: main.into(), secondary: sec.into(), position_tolerance: Some(0.05) }).unwrap();
        m.add_boundary_condition(
            "fix_bot",
            BoundaryCondition::Displacement { target: Target::Set("bot".into()), values: [Some(0.0), Some(0.0), Some(0.0), None, None, None] },
        )
        .unwrap();
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        m.add_boundary_condition(
            "sym_45",
            BoundaryCondition::Symmetry { target: Target::Set("sym_inc".into()), plane: Symmetry::from_normal([inv_s2, -inv_s2, 0.0]).unwrap() },
        )
        .unwrap();
        m.add_load("pull", Load::Force { target: Target::Set("top".into()), vector: [0.0, 0.0, 5.0], distribution: Distribution::PerNode }).unwrap();

        let mut step = Step::new("Static", Procedure::Static {});
        step.boundary_conditions.insert("fix_bot".into());
        step.boundary_conditions.insert("sym_45".into());
        step.loads.insert("pull".into());
        m.add_step(step, None).unwrap();

        let res = solve_static(&m, Some("Static"), &Limits::default())
            .unwrap_or_else(|e| panic!("quadratic mixed crosspoint (swap_roles={swap_roles}) failed: {e}"));
        assert!(res.displacement.iter().flat_map(|d| d.iter()).all(|v| v.is_finite()));
    }
}

#[test]
fn project_tie_crosspoints_tolerates_u0_roundoff_on_chained_nonlinear_step() {
    let mut m = two_tied_hex8_model_opt(Some(0.05), 0.0, 0.0, false);
    m.add_set("bot", Set { nodes: vec![1, 2, 3, 4], ..Set::default() }).unwrap();
    m.add_set("top", Set { nodes: vec![13, 14, 15, 16], ..Set::default() }).unwrap();
    m.add_set("pin", Set { nodes: vec![1], ..Set::default() }).unwrap();
    m.add_set("sym_inclined", Set { nodes: vec![1, 5, 9, 13], ..Set::default() }).unwrap();
    m.add_set("sym_y0", Set { nodes: vec![1, 2, 5, 6, 9, 10, 13, 14], ..Set::default() }).unwrap();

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
        BoundaryCondition::Symmetry { target: Target::Set("sym_inclined".into()), plane: Symmetry::from_normal([inv_s2, -inv_s2, 0.0]).unwrap() },
    )
    .unwrap();
    m.add_boundary_condition(
        "sym_y",
        BoundaryCondition::Displacement { target: Target::Set("sym_y0".into()), values: [None, Some(0.0), None, None, None, None] },
    )
    .unwrap();
    m.add_load("pull1", Load::Force { target: Target::Set("top".into()), vector: [0.0, 0.0, 10.0], distribution: Distribution::PerNode }).unwrap();
    m.add_load("pull2", Load::Force { target: Target::Set("top".into()), vector: [0.0, 0.0, 20.0], distribution: Distribution::PerNode }).unwrap();

    let nl1 = fieldcraft_model::NonlinearStatic {
        initial_increment: 1.0,
        max_increment: 1.0,
        max_increments: 2,
        ..fieldcraft_model::NonlinearStatic::default()
    };
    let mut s1 = Step::new("Step1", Procedure::NonlinearStatic(nl1.clone()));
    for bc in ["fix_z", "fix_pin", "sym_45", "sym_y"] {
        s1.boundary_conditions.insert(bc.into());
    }
    s1.loads.insert("pull1".into());
    m.add_step(s1, None).unwrap();

    let nl2 = fieldcraft_model::NonlinearStatic { continues_from: Some("Step1".into()), ..nl1 };
    let mut s2 = Step::new("Step2", Procedure::NonlinearStatic(nl2));
    for bc in ["fix_z", "fix_pin", "sym_45", "sym_y"] {
        s2.boundary_conditions.insert(bc.into());
    }
    s2.loads.insert("pull2".into());
    m.add_step(s2, None).unwrap();

    let chain1 =
        fieldcraft_solver::solve_nonlinear_chain_with(&m, Some("Step1"), &Limits::default(), None, Default::default()).expect("Step1 should solve");
    let r1 = chain1.last().unwrap();
    let chain = fieldcraft_solver::solve_nonlinear_chain_with(&m, Some("Step2"), &Limits::default(), Some(r1), Default::default())
        .expect("chained Step2 with inclined symmetry tie crosspoint should not skip projection");
    let r2 = chain.last().unwrap();
    assert!(r2.displacement.iter().flat_map(|d| d.iter()).all(|v| v.is_finite()));
}

// -----------------------------------------------------------------------------
// B1.1: Curved cylinder cavity mortar-tie patch tests (both orientations)
// References: Puso et al. (2008); Popp et al. (2012); Puso (2004).
// -----------------------------------------------------------------------------

fn build_hollow_cylinder_surface(r_in: f64, r_out: f64, h: f64, n_theta: usize, nz: usize) -> BoundarySurface {
    let mut pts = Vec::new();
    let mut tris = Vec::new();
    let mut tags = Vec::new();

    // Inner and outer cylindrical rings: (nz + 1) rings each.
    let mut in_ring = Vec::with_capacity(nz + 1);
    let mut out_ring = Vec::with_capacity(nz + 1);
    for iz in 0..=nz {
        let z = h * (iz as f64) / (nz as f64);
        let ibase = pts.len() as u32;
        for i in 0..n_theta {
            let th = TAU * (i as f64) / (n_theta as f64);
            pts.push([r_in * th.cos(), r_in * th.sin(), z]);
        }
        in_ring.push(ibase);
        let obase = pts.len() as u32;
        for i in 0..n_theta {
            let th = TAU * (i as f64) / (n_theta as f64);
            pts.push([r_out * th.cos(), r_out * th.sin(), z]);
        }
        out_ring.push(obase);
    }
    let at = |base: u32, i: usize| base + (i % n_theta) as u32;

    // Face 0: bottom annulus (z = 0, outward normal -Z).
    // Face 1: top annulus (z = h, outward normal +Z).
    for i in 0..n_theta {
        let (ib0, ib1) = (at(in_ring[0], i), at(in_ring[0], i + 1));
        let (ob0, ob1) = (at(out_ring[0], i), at(out_ring[0], i + 1));
        tris.push([ib0, ib1, ob1]);
        tris.push([ib0, ob1, ob0]);
        tags.extend([0u32, 0]);

        let (it0, it1) = (at(in_ring[nz], i), at(in_ring[nz], i + 1));
        let (ot0, ot1) = (at(out_ring[nz], i), at(out_ring[nz], i + 1));
        tris.push([it0, ot1, it1]);
        tris.push([it0, ot0, ot1]);
        tags.extend([1u32, 1]);
    }
    // Face 2: outer cylinder (r = r_out, outward normal +e_r).
    // Face 3: inner cavity cylinder (r = r_in, outward normal -e_r).
    for iz in 0..nz {
        for i in 0..n_theta {
            let (ob0, ob1) = (at(out_ring[iz], i), at(out_ring[iz], i + 1));
            let (ot0, ot1) = (at(out_ring[iz + 1], i), at(out_ring[iz + 1], i + 1));
            tris.push([ob0, ob1, ot1]);
            tris.push([ob0, ot1, ot0]);
            tags.extend([2u32, 2]);

            let (ib0, ib1) = (at(in_ring[iz], i), at(in_ring[iz], i + 1));
            let (it0, it1) = (at(in_ring[iz + 1], i), at(in_ring[iz + 1], i + 1));
            tris.push([ib0, it1, ib1]);
            tris.push([ib0, it0, it1]);
            tags.extend([3u32, 3]);
        }
    }
    BoundarySurface::new(&pts, &tris, &tags, &SurfaceOptions::default()).expect("hollow cylinder surface")
}

fn add_hex20_sleeve(model: &mut Model, r_in: f64, r_tie: f64, h: f64, n_theta: usize, nz: usize) -> (Vec<ElementFace>, Vec<u32>, f64) {
    let mut node_map: BTreeMap<(usize, usize, usize), u32> = BTreeMap::new();
    let mut next_node = 1u32;
    let r_mid = 0.5 * (r_in + r_tie);
    let mut get_node = |ir: usize, it: usize, iz: usize| -> u32 {
        let key = (ir, it % (2 * n_theta), iz);
        if let Some(&id) = node_map.get(&key) {
            return id;
        }
        let r = match key.0 {
            0 => r_in,
            1 => r_mid,
            _ => r_tie,
        };
        let th = TAU * (key.1 as f64) / ((2 * n_theta) as f64);
        let z = h * (key.2 as f64) / ((2 * nz) as f64);
        let id = next_node;
        next_node += 1;
        model.set_node(id, [r * th.cos(), r * th.sin(), z]).unwrap();
        node_map.insert(key, id);
        id
    };

    let mut elems_to_add = Vec::with_capacity(n_theta * nz);
    let mut outer_faces = Vec::with_capacity(n_theta * nz);
    let mut next_elem = 1u32;
    for iz in 0..nz {
        let z0 = 2 * iz;
        let zm = z0 + 1;
        let z1 = z0 + 2;
        for it in 0..n_theta {
            let t0 = 2 * it;
            let tm = t0 + 1;
            let t1 = t0 + 2;
            let conn = vec![
                // Corners 0..7
                get_node(0, t0, z0),
                get_node(2, t0, z0),
                get_node(2, t1, z0),
                get_node(0, t1, z0),
                get_node(0, t0, z1),
                get_node(2, t0, z1),
                get_node(2, t1, z1),
                get_node(0, t1, z1),
                // Bottom mid-sides 8..11
                get_node(1, t0, z0),
                get_node(2, tm, z0),
                get_node(1, t1, z0),
                get_node(0, tm, z0),
                // Top mid-sides 12..15
                get_node(1, t0, z1),
                get_node(2, tm, z1),
                get_node(1, t1, z1),
                get_node(0, tm, z1),
                // Vertical mid-sides 16..19
                get_node(0, t0, zm),
                get_node(2, t0, zm),
                get_node(2, t1, zm),
                get_node(0, t1, zm),
            ];
            let eid = next_elem;
            next_elem += 1;
            elems_to_add.push((eid, conn));
            // Face 4 of Hex20 is &[1, 2, 6, 5, 9, 18, 13, 17] at r = r_tie.
            outer_faces.push(ElementFace { element: eid, face: 4 });
        }
    }
    drop(get_node);
    let mut elem_ids = Vec::with_capacity(elems_to_add.len());
    for (eid, conn) in elems_to_add {
        model.set_element(eid, ElementKind::Hex20, conn).unwrap();
        elem_ids.push(eid);
    }
    let chord_h = 2.0 * r_tie * (TAU / (2.0 * n_theta as f64)).sin();
    let dz = h / (nz as f64);
    let h_min = chord_h.min(dz);
    (outer_faces, elem_ids, h_min)
}

fn build_b1_1_cylinder_model(n_theta_hex: usize, nz_hex: usize, n_theta_tet: usize, swap_roles: bool) -> (Model, Vec<u32>, f64, f64) {
    let t0 = std::time::Instant::now();
    let e_mod = 200_000.0_f64; // 200 GPa in MPa
    let nu = 0.3_f64;
    let r_tie = 0.050_f64;
    let chord_tie = 2.0 * r_tie * (TAU / (2.0 * n_theta_tet as f64)).sin();
    let r_in = r_tie - chord_tie;
    let r_out = r_tie + chord_tie;
    let h = chord_tie;

    let mut m = Model::default();
    add_steel_material(&mut m, e_mod, nu);

    let (hex_tie_faces, mut all_elems, h_hex_min) = add_hex20_sleeve(&mut m, r_in, r_tie, h, n_theta_hex, nz_hex);

    let surf = build_hollow_cylinder_surface(r_tie, r_out, h, n_theta_tet, 1);
    let cdt = tetrahedralize(&surf, &CdtOptions::default()).expect("hollow cylinder CDT");
    let analytic = vec![
        Some(AnalyticSurface::Plane { normal: [0.0, 0.0, -1.0], point: [0.0, 0.0, 0.0] }),
        Some(AnalyticSurface::Plane { normal: [0.0, 0.0, 1.0], point: [0.0, 0.0, h] }),
        Some(AnalyticSurface::Cylinder { origin: [0.0, 0.0, 0.0], axis: [0.0, 0.0, 1.0], radius: r_out }),
        Some(AnalyticSurface::Cylinder { origin: [0.0, 0.0, 0.0], axis: [0.0, 0.0, 1.0], radius: r_tie }),
    ];
    let chord_tie = 2.0 * r_tie * (TAU / (2.0 * n_theta_tet as f64)).sin();
    let opts = QualityOptions {
        size: Some(chord_tie * 1.4),
        curvature_angle: 0.0,
        proximity: 0.0,
        rounds: 0,
        odt_passes: 0,
        improve: true,
        order: Order::Quadratic,
        ..QualityOptions::default()
    };
    let qm = quality_mesh(&surf, &cdt, analytic, &opts).expect("hollow cylinder Tet10 quality mesh");
    let _ = t0;
    assert_eq!(qm.kind, ElementKind::Tet10);
    assert_eq!(qm.report.straightened, 0, "B1.1 cavity Tet10 mesh must have report.straightened == 0, got {:?}", qm.report);

    let tet_node_offset = 100_000u32;
    let tet_elem_offset = 100_000u32;
    for (i, &xyz) in qm.points.iter().enumerate() {
        m.set_node(tet_node_offset + i as u32, xyz).unwrap();
    }
    for (i, conn) in qm.elements.iter().enumerate() {
        let eid = tet_elem_offset + i as u32;
        m.set_element(eid, ElementKind::Tet10, conn.iter().map(|&n| tet_node_offset + n).collect()).unwrap();
        all_elems.push(eid);
    }
    let mut tet_tie_faces = Vec::new();
    for bf in &qm.boundary {
        if bf.face == 3 {
            let fnum = bf.element_face().expect("tet boundary face number");
            tet_tie_faces.push(ElementFace { element: tet_elem_offset + bf.tet, face: fnum });
        }
    }
    assert!(!tet_tie_faces.is_empty());

    // Measure H_host,cavity (minimum edge length on the Tet10 cavity surface) and verify curved-edge sagitta.
    let mut h_tet_min = f64::INFINITY;
    for &f in &tet_tie_faces {
        let fnodes = m.face_nodes(f).unwrap();
        for &nid in &fnodes {
            let p = m.node(nid).unwrap().xyz;
            let r = p[0].hypot(p[1]);
            assert!((r - r_tie).abs() < 1e-6, "cavity node {nid} off cylinder: r={r:.9} != {r_tie:.9}");
        }
        for k in 0..3 {
            let a = m.node(fnodes[k]).unwrap().xyz;
            let b = m.node(fnodes[(k + 1) % 3]).unwrap().xyz;
            let len = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            h_tet_min = h_tet_min.min(len);
        }
    }
    let _ = h_tet_min;
    // Per doc-b1 notation, h_min is the minimum element edge length on the crack-block (Hex20) tie surface.
    let h_min = h_hex_min;

    m.add_set("all", Set { elements: all_elems, ..Set::default() }).unwrap();
    m.add_set("hex_tie", Set { faces: hex_tie_faces, ..Set::default() }).unwrap();
    m.add_set("tet_tie", Set { faces: tet_tie_faces, ..Set::default() }).unwrap();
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
    let (main, secondary) = if swap_roles { ("hex_tie", "tet_tie") } else { ("tet_tie", "hex_tie") };
    m.add_tie("cyl_tie", Tie { main: main.into(), secondary: secondary.into(), position_tolerance: Some(0.02 * h_min) }).unwrap();

    let mut cap_nodes = Vec::new();
    for (nid, node) in m.nodes() {
        let z = node.xyz[2];
        if z.abs() < 1e-9 || (z - h).abs() < 1e-9 {
            cap_nodes.push(*nid);
        }
    }
    (m, cap_nodes, h_min, r_out)
}

fn solve_with_cap_dirichlet(base: &Model, cap_nodes: &[u32], name: &str, u_exact: impl Fn([f64; 3]) -> [f64; 3]) -> fieldcraft_solver::StaticResult {
    let mut m = base.clone();
    let mut step = Step::new(name, Procedure::Static {});
    for (idx, &nid) in cap_nodes.iter().enumerate() {
        let p = m.node(nid).unwrap().xyz;
        let u = u_exact(p);
        let set_name = format!("c{idx}");
        let bc_name = format!("b{idx}");
        m.add_set(&set_name, Set { nodes: vec![nid], ..Set::default() }).unwrap();
        m.add_boundary_condition(
            &bc_name,
            BoundaryCondition::Displacement { target: Target::Set(set_name), values: [Some(u[0]), Some(u[1]), Some(u[2]), None, None, None] },
        )
        .unwrap();
        step.boundary_conditions.insert(bc_name);
    }
    m.add_step(step, None).unwrap();
    solve_static(&m, Some(name), &Limits::default()).unwrap_or_else(|e| panic!("B1.1 {name} failed: {e}"))
}

fn run_b1_1_cylinder_patch_test(swap_roles: bool) {
    let label = if swap_roles { "Tri6->Quad8" } else { "Quad8->Tri6" };
    let e_mod = 200_000.0_f64;
    let (n_hex, nz_hex, n_tet) = (80, 1, 80);
    let r_tie = 0.050_f64;
    let chord_tet = 2.0 * r_tie * (TAU / (2.0 * n_tet as f64)).sin();
    let r_in = r_tie - chord_tet;
    let h = chord_tet;
    let (m, _cap_nodes, h_min, r_out) = build_b1_1_cylinder_model(n_hex, nz_hex, n_tet, swap_roles);
    let diag_model = {
        let mut dm = m.clone();
        dm.add_step(Step::new("Base", Procedure::Static {}), None).unwrap();
        dm
    };
    let diag = diagnose_structural(&diag_model, &Limits::default()).expect("diagnose_structural on B1.1 cylinder");
    assert_eq!(diag.ties.len(), 1);
    let st = &diag.ties[0];
    assert!(st.has_explicit_position_tolerance);
    assert_eq!(st.untied_nodes, 0, "[{label}] untied_nodes={}", st.untied_nodes);
    assert_eq!(st.negative_total_nodes, 0, "[{label}] negative_total_nodes={}", st.negative_total_nodes);
    assert!(st.min_coverage_ratio >= 0.99, "[{label}] min_cov={}", st.min_coverage_ratio);
    assert!(st.max_coverage_ratio <= 1.05, "[{label}] max_cov={}", st.max_coverage_ratio);
    let norm_gap_ratio = st.max_normal_gap / h_min;
    let chord_sep_ratio = st.max_chord_separation / h_min;
    eprintln!(
        "[B1.1 {label}] h_min={h_min:.6e} min_cov={:.6} max_cov={:.6} g_n/h={norm_gap_ratio:.3e} g_c/h={chord_sep_ratio:.3e}",
        st.min_coverage_ratio, st.max_coverage_ratio
    );
    assert!(norm_gap_ratio <= 2e-5, "[{label}] max_normal_gap/h_min={norm_gap_ratio:.3e} > 2e-5");
    assert!(chord_sep_ratio <= 2e-5, "[{label}] max_chord_separation/h_min={chord_sep_ratio:.3e} > 2e-5");

    let solve_tension_pressure = |sig_t: f64| -> fieldcraft_solver::StaticResult {
        let mut mc = m.clone();
        let bot_nodes: Vec<u32> = mc.nodes().iter().filter_map(|(nid, n)| (n.xyz[2].abs() < 1e-9).then_some(*nid)).collect();
        mc.add_set("b11_bot", Set { nodes: bot_nodes, ..Set::default() }).unwrap();
        mc.add_boundary_condition(
            "b11_fix_z",
            BoundaryCondition::Displacement { target: Target::Set("b11_bot".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
        let mut inner_bot: Vec<(u32, [f64; 3])> = mc
            .nodes()
            .iter()
            .filter_map(|(nid, n)| {
                (*nid < 100_000 && n.xyz[2].abs() < 1e-9 && (n.xyz[0].hypot(n.xyz[1]) - r_in).abs() < 1e-5).then_some((*nid, n.xyz))
            })
            .collect();
        inner_bot.sort_by_key(|&(nid, _)| nid);
        let pin0 = inner_bot[0].0;
        let pin1 = inner_bot
            .iter()
            .max_by(|a, b| {
                let da = (a.1[0] - inner_bot[0].1[0]).hypot(a.1[1] - inner_bot[0].1[1]);
                let db = (b.1[0] - inner_bot[0].1[0]).hypot(b.1[1] - inner_bot[0].1[1]);
                da.total_cmp(&db)
            })
            .unwrap()
            .0;
        mc.add_set("b11_p0", Set { nodes: vec![pin0], ..Set::default() }).unwrap();
        mc.add_set("b11_p1", Set { nodes: vec![pin1], ..Set::default() }).unwrap();
        mc.add_boundary_condition(
            "b11_bc_p0",
            BoundaryCondition::Displacement { target: Target::Set("b11_p0".into()), values: [Some(0.0), Some(0.0), None, None, None, None] },
        )
        .unwrap();
        mc.add_boundary_condition(
            "b11_bc_p1",
            BoundaryCondition::Displacement { target: Target::Set("b11_p1".into()), values: [None, Some(0.0), None, None, None, None] },
        )
        .unwrap();
        let mut top_faces = Vec::new();
        for (&eid, elem) in mc.elements() {
            for fnum in 1..=elem.kind.faces().len() as u8 {
                let face = ElementFace { element: eid, face: fnum };
                if let Some(fnodes) = mc.face_nodes(face)
                    && fnodes.iter().all(|&nid| (mc.node(nid).unwrap().xyz[2] - h).abs() < 1e-7)
                {
                    top_faces.push(face);
                }
            }
        }
        mc.add_set("b11_top", Set { faces: top_faces, ..Set::default() }).unwrap();
        mc.add_load("b11_press", Load::Pressure { set: "b11_top".into(), magnitude: -sig_t }).unwrap();
        let mut step = Step::new("B11_Tension", Procedure::Static {});
        for bc in ["b11_fix_z", "b11_bc_p0", "b11_bc_p1"] {
            step.boundary_conditions.insert(bc.into());
        }
        step.loads.insert("b11_press".into());
        mc.add_step(step, None).unwrap();
        solve_static(&mc, Some("B11_Tension"), &Limits::default()).expect("B11_Tension pressure")
    };

    // 1. Uniform axial tension: sigma_zz = 100 MPa -> rel error < 1e-5.
    let sig_t = 100.0_f64;
    let res_t = solve_tension_pressure(sig_t);
    let u_tension_z = |p: [f64; 3]| sig_t / e_mod * p[2];
    let (mut num_uz, mut den_uz) = (0.0_f64, 0.0_f64);
    for (&nid, u) in res_t.nodes.iter().zip(&res_t.displacement) {
        let ue = u_tension_z(m.node(nid).unwrap().xyz);
        num_uz += (u[2] - ue).powi(2);
        den_uz += ue * ue;
    }
    let err_t = (num_uz / den_uz.max(1e-30)).sqrt();
    let max_vm_err_t = res_t.von_mises.iter().map(|&vm| (vm - sig_t).abs() / sig_t).fold(0.0_f64, f64::max);
    eprintln!("[B1.1 {label}] tension: rel_l2_uz={err_t:.3e}, max_rel_vm={max_vm_err_t:.3e}");

    // 2. Pure bending: sigma_zz = sigma_b * (x / r_out) -> rel error < 0.1% (1e-3).
    // Apply exact nodal forces integrated on z = h with the exact quadratic surface Jacobian
    // (u_z = 0 on flat z = 0 cap + 2 minimal XY pins), avoiding Dirichlet-vs-tie conflicts on r_tie.
    let sig_b = 100.0_f64;
    let res_b = {
        let mut mc = m.clone();
        let bot_nodes: Vec<u32> = mc.nodes().iter().filter_map(|(nid, n)| (n.xyz[2].abs() < 1e-9).then_some(*nid)).collect();
        mc.add_set("b11_bot", Set { nodes: bot_nodes, ..Set::default() }).unwrap();
        mc.add_boundary_condition(
            "b11_fix_z",
            BoundaryCondition::Displacement { target: Target::Set("b11_bot".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
        let mut inner_bot: Vec<(u32, [f64; 3])> = mc
            .nodes()
            .iter()
            .filter_map(|(nid, n)| {
                (*nid < 100_000 && n.xyz[2].abs() < 1e-9 && (n.xyz[0].hypot(n.xyz[1]) - r_in).abs() < 1e-5).then_some((*nid, n.xyz))
            })
            .collect();
        inner_bot.sort_by_key(|&(nid, _)| nid);
        let pin0 = inner_bot[0].0;
        let pin1 = inner_bot
            .iter()
            .max_by(|a, b| {
                let da = (a.1[0] - inner_bot[0].1[0]).hypot(a.1[1] - inner_bot[0].1[1]);
                let db = (b.1[0] - inner_bot[0].1[0]).hypot(b.1[1] - inner_bot[0].1[1]);
                da.total_cmp(&db)
            })
            .unwrap()
            .0;
        mc.add_set("b11_p0", Set { nodes: vec![pin0], ..Set::default() }).unwrap();
        mc.add_set("b11_p1", Set { nodes: vec![pin1], ..Set::default() }).unwrap();
        mc.add_boundary_condition(
            "b11_bc_p0",
            BoundaryCondition::Displacement { target: Target::Set("b11_p0".into()), values: [Some(0.0), Some(0.0), None, None, None, None] },
        )
        .unwrap();
        mc.add_boundary_condition(
            "b11_bc_p1",
            BoundaryCondition::Displacement { target: Target::Set("b11_p1".into()), values: [None, Some(0.0), None, None, None, None] },
        )
        .unwrap();
        let mut fz: BTreeMap<u32, f64> = BTreeMap::new();
        // Exact quadratic surface quadrature on top (z = h) faces.
        let gp3 = [(-0.774_596_669_241_483_4_f64, 5.0 / 9.0), (0.0, 8.0 / 9.0), (0.774_596_669_241_483_4, 5.0 / 9.0)];
        let tri_q: [(f64, f64, f64); 7] = [
            (1.0 / 3.0, 1.0 / 3.0, 0.225 * 0.5),
            (0.059_715_871_789_770, 0.470_142_064_105_115, 0.132_394_152_788_506 * 0.5),
            (0.470_142_064_105_115, 0.059_715_871_789_770, 0.132_394_152_788_506 * 0.5),
            (0.470_142_064_105_115, 0.470_142_064_105_115, 0.132_394_152_788_506 * 0.5),
            (0.797_426_985_353_087, 0.101_286_507_323_456, 0.125_939_180_544_827 * 0.5),
            (0.101_286_507_323_456, 0.797_426_985_353_087, 0.125_939_180_544_827 * 0.5),
            (0.101_286_507_323_456, 0.101_286_507_323_456, 0.125_939_180_544_827 * 0.5),
        ];
        for (&eid, elem) in mc.elements() {
            for fnum in 1..=elem.kind.faces().len() as u8 {
                let face = ElementFace { element: eid, face: fnum };
                let Some(fnodes) = mc.face_nodes(face) else { continue };
                let pts: Vec<[f64; 3]> = fnodes.iter().map(|&nid| mc.node(nid).unwrap().xyz).collect();
                if !pts.iter().all(|p| (p[2] - h).abs() < 1e-7) {
                    continue;
                }
                if pts.len() == 8 {
                    let cs: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
                    let ms: [[f64; 2]; 4] = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
                    for &(r, wr) in &gp3 {
                        for &(s, ws) in &gp3 {
                            let mut n = [0.0_f64; 8];
                            let mut dr = [0.0_f64; 8];
                            let mut ds = [0.0_f64; 8];
                            for k in 0..4 {
                                let [a, b] = cs[k];
                                let (u, v) = (1.0 + r * a, 1.0 + s * b);
                                let w = r * a + s * b - 1.0;
                                n[k] = 0.25 * u * v * w;
                                dr[k] = 0.25 * a * v * (w + u);
                                ds[k] = 0.25 * b * u * (w + v);
                                let [am, bm] = ms[k];
                                if am == 0.0 {
                                    n[4 + k] = 0.5 * (1.0 - r * r) * (1.0 + s * bm);
                                    dr[4 + k] = -r * (1.0 + s * bm);
                                    ds[4 + k] = 0.5 * bm * (1.0 - r * r);
                                } else {
                                    n[4 + k] = 0.5 * (1.0 + r * am) * (1.0 - s * s);
                                    dr[4 + k] = 0.5 * am * (1.0 - s * s);
                                    ds[4 + k] = -s * (1.0 + r * am);
                                }
                            }
                            let (mut x, mut xr, mut xs) = ([0.0; 3], [0.0; 3], [0.0; 3]);
                            for k in 0..8 {
                                for d in 0..3 {
                                    x[d] += n[k] * pts[k][d];
                                    xr[d] += dr[k] * pts[k][d];
                                    xs[d] += ds[k] * pts[k][d];
                                }
                            }
                            let da = (xr[0] * xs[1] - xr[1] * xs[0]).abs();
                            let sig = sig_b * (x[0] / r_out);
                            for (a, &nid) in fnodes.iter().enumerate() {
                                *fz.entry(nid).or_insert(0.0) += wr * ws * da * n[a] * sig;
                            }
                        }
                    }
                } else if pts.len() == 6 {
                    for &(r, s, wq) in &tri_q {
                        let l = [1.0 - r - s, r, s];
                        let dl_r = [-1.0, 1.0, 0.0];
                        let dl_s = [-1.0, 0.0, 1.0];
                        let mut n = [0.0_f64; 6];
                        let mut dr = [0.0_f64; 6];
                        let mut ds = [0.0_f64; 6];
                        for k in 0..3 {
                            n[k] = l[k] * (2.0 * l[k] - 1.0);
                            dr[k] = (4.0 * l[k] - 1.0) * dl_r[k];
                            ds[k] = (4.0 * l[k] - 1.0) * dl_s[k];
                            let j = (k + 1) % 3;
                            n[3 + k] = 4.0 * l[k] * l[j];
                            dr[3 + k] = 4.0 * (dl_r[k] * l[j] + l[k] * dl_r[j]);
                            ds[3 + k] = 4.0 * (dl_s[k] * l[j] + l[k] * dl_s[j]);
                        }
                        let (mut x, mut xr, mut xs) = ([0.0; 3], [0.0; 3], [0.0; 3]);
                        for k in 0..6 {
                            for d in 0..3 {
                                x[d] += n[k] * pts[k][d];
                                xr[d] += dr[k] * pts[k][d];
                                xs[d] += ds[k] * pts[k][d];
                            }
                        }
                        let da = (xr[0] * xs[1] - xr[1] * xs[0]).abs();
                        let sig = sig_b * (x[0] / r_out);
                        for (a, &nid) in fnodes.iter().enumerate() {
                            *fz.entry(nid).or_insert(0.0) += wq * da * n[a] * sig;
                        }
                    }
                }
            }
        }
        let mut step = Step::new("B11_Bending", Procedure::Static {});
        for bc in ["b11_fix_z", "b11_bc_p0", "b11_bc_p1"] {
            step.boundary_conditions.insert(bc.into());
        }
        for (i, (&nid, &force_z)) in fz.iter().enumerate() {
            if force_z.abs() <= 1e-18 {
                continue;
            }
            let sn = format!("bf{i}");
            let ln = format!("bl{i}");
            mc.add_set(&sn, Set { nodes: vec![nid], ..Set::default() }).unwrap();
            mc.add_load(&ln, Load::Force { target: Target::Set(sn), vector: [0.0, 0.0, force_z], distribution: Distribution::PerNode }).unwrap();
            step.loads.insert(ln);
        }
        mc.add_step(step, None).unwrap();
        solve_static(&mc, Some("B11_Bending"), &Limits::default()).expect("B11_Bending traction")
    };
    let (mut num_uz_b, mut den_uz_b) = (0.0_f64, 0.0_f64);
    for (&nid, u) in res_b.nodes.iter().zip(&res_b.displacement) {
        let p = m.node(nid).unwrap().xyz;
        let ue_z = (sig_b / (e_mod * r_out)) * p[0] * p[2];
        num_uz_b += (u[2] - ue_z).powi(2);
        den_uz_b += ue_z * ue_z;
    }
    let err_b = (num_uz_b / den_uz_b.max(1e-30)).sqrt();
    eprintln!("[B1.1 {label}] bending: rel_l2_uz={err_b:.3e}");

    // 3. Infinitesimal 1 mrad rigid rotation about Z with BCs only on outer Tet10 wall (r = r_out),
    // leaving both caps and the entire curved tie interface completely free.
    let theta = 1e-3_f64;
    let u_rot = |p: [f64; 3]| [-theta * p[1], theta * p[0], 0.0];
    let outer_tet_nodes: Vec<u32> =
        m.nodes().iter().filter_map(|(nid, n)| (*nid >= 100_000 && (n.xyz[0].hypot(n.xyz[1]) - r_out).abs() < 1e-5).then_some(*nid)).collect();
    let res_r = solve_with_cap_dirichlet(&m, &outer_tet_nodes, "B11_Rotation", u_rot);
    let max_vm_r = res_r.von_mises.iter().copied().fold(0.0_f64, f64::max);
    let norm_vm_r = max_vm_r / (e_mod * theta);
    eprintln!("[B1.1 {label}] rigid_rot: max_vm={max_vm_r:.3e} MPa, vm/(E*theta)={norm_vm_r:.3e}");
    assert!(err_t < 1e-5, "[{label}] tension rel_l2_uz={err_t:.3e} >= 1e-5");
    assert!(max_vm_err_t < 1e-4, "[{label}] tension max_rel_vm={max_vm_err_t:.3e} >= 1e-4");
    assert!(err_b < 1e-3, "[{label}] bending rel_l2_u={err_b:.3e} >= 1e-3");
    assert!(max_vm_r < 1e-3, "[{label}] rigid rotation parasitic sigma_VM={max_vm_r:.3e} MPa >= 1e-3 MPa");
    assert!(norm_vm_r < 5e-6, "[{label}] rigid rotation sigma_VM/(E*theta)={norm_vm_r:.3e} >= 5e-6");
}

#[test]
fn b1_1_curved_cylinder_patch_quad8_to_tri6() {
    run_b1_1_cylinder_patch_test(false);
}

#[test]
fn b1_1_curved_cylinder_patch_tri6_to_quad8() {
    run_b1_1_cylinder_patch_test(true);
}

fn attach_conductivity(model: &mut Model, k: f64) {
    let mut mat = model.material("steel").unwrap().clone();
    mat.thermal = Some(Thermal { conductivity: Some(Directional::Isotropic(k)), ..Thermal::default() });
    model.replace_material("steel", mat).unwrap();
}

#[test]
fn diagnose_heat_parity_and_shared_node_attribution() {
    // Partially overlapping pair (overhang gives untied nodes) plus a shared-node multi-tie case.
    let mut m = two_tied_hex8_model_opt(Some(0.1), 0.0, 0.5, true);
    attach_conductivity(&mut m, 40.0);
    let ds = diagnose_structural(&m, &Limits::default()).expect("diagnose_structural");
    let dh = diagnose_heat(&m, &Limits::default()).expect("diagnose_heat");
    assert_eq!(ds.ties.len(), dh.ties.len());
    for (ts, th) in ds.ties.iter().zip(&dh.ties) {
        assert_eq!(ts.name, th.name);
        assert_eq!(ts.tied_secondary_nodes, th.tied_secondary_nodes);
        assert_eq!(ts.untied_secondary_nodes, th.untied_secondary_nodes);
        assert_eq!(ts.untied_nodes, ts.untied_secondary_nodes.len());
        assert!(ts.tied_secondary_nodes.windows(2).all(|w| w[0] < w[1]), "tied nodes must be sorted and deduped");
        assert!(ts.untied_secondary_nodes.windows(2).all(|w| w[0] < w[1]), "untied nodes must be sorted and deduped");
        assert!(!ts.untied_secondary_nodes.is_empty(), "expected untied overhang nodes");
    }

    // Multi-tie shared node attribution (both ties share the secondary surface node set).
    let mut m2 = two_tied_hex8_model_opt(Some(0.1), 0.0, 0.5, true);
    attach_conductivity(&mut m2, 40.0);
    m2.add_tie("t2", Tie { main: "main_top".into(), secondary: "sec_bot".into(), position_tolerance: Some(0.1) }).unwrap();
    let ds2 = diagnose_structural(&m2, &Limits::default()).unwrap();
    let dh2 = diagnose_heat(&m2, &Limits::default()).unwrap();
    assert_eq!(ds2.ties.len(), 2);
    assert_eq!(ds2.ties[0].tied_secondary_nodes, ds2.ties[1].tied_secondary_nodes);
    assert_eq!(ds2.ties[0].untied_secondary_nodes, ds2.ties[1].untied_secondary_nodes);
    for (ts, th) in ds2.ties.iter().zip(&dh2.ties) {
        assert_eq!(ts.tied_secondary_nodes, th.tied_secondary_nodes);
        assert_eq!(ts.untied_secondary_nodes, th.untied_secondary_nodes);
        assert!(!ts.tied_secondary_nodes.is_empty());
        assert!(!ts.untied_secondary_nodes.is_empty());
    }
}

fn run_b1b_steady_heat_patch_test(swap_roles: bool) {
    let label = if swap_roles { "Tri6->Quad8" } else { "Quad8->Tri6" };
    let (mut m, cap_nodes, _h_min, r_out) = build_b1_1_cylinder_model(32, 1, 32, swap_roles);
    attach_conductivity(&mut m, 40.0);
    let r_tie = 0.050_f64;
    let r_in = r_tie - 2.0 * r_tie * (TAU / 64.0).sin();
    let h = 2.0 * r_tie * (TAU / 64.0).sin();

    // 1. Axial linear temperature patch test: T(z) = 300 + 100 * (z / h).
    // Prescribe T = 300 K on z = 0 and uniform heat flux q = +k * dT / h entering z = h so the
    // tie interface carries full axial conduction without redundant Dirichlet rows at z = h.
    let (t0, dt) = (300.0_f64, 100.0_f64);
    let k_th = 40.0_f64;
    let mut m_lin = m.clone();
    let mut st_lin = Step::new("B1b_HeatLinear", Procedure::HeatTransfer { transient: None });
    let bot_cap: Vec<u32> = cap_nodes.iter().copied().filter(|&nid| m_lin.node(nid).unwrap().xyz[2].abs() < 1e-9).collect();
    m_lin.add_set("cap_bot", Set { nodes: bot_cap, ..Set::default() }).unwrap();
    m_lin.add_boundary_condition("cap_bot_t", BoundaryCondition::Temperature { target: Target::Set("cap_bot".into()), value: t0 }).unwrap();
    st_lin.boundary_conditions.insert("cap_bot_t".into());
    let mut top_faces = Vec::new();
    for (&eid, elem) in m_lin.elements() {
        for fnum in 1..=elem.kind.faces().len() as u8 {
            let fc = ElementFace { element: eid, face: fnum };
            if let Some(ns) = m_lin.face_nodes(fc)
                && ns.iter().all(|&nid| (m_lin.node(nid).unwrap().xyz[2] - h).abs() < 1e-7)
            {
                top_faces.push(fc);
            }
        }
    }
    m_lin.add_set("cap_top", Set { faces: top_faces, ..Set::default() }).unwrap();
    m_lin.add_load("cap_top_q", Load::SurfaceFlux { set: "cap_top".into(), flux: k_th * dt / h }).unwrap();
    st_lin.loads.insert("cap_top_q".into());
    m_lin.add_step(st_lin, None).unwrap();

    // Verify exact thermal-vs-structural tie node parity on the curved cylinder interface.
    let ds = diagnose_structural(&m_lin, &Limits::default()).expect("diagnose_structural");
    let dh = diagnose_heat(&m_lin, &Limits::default()).expect("diagnose_heat");
    assert_eq!(ds.ties.len(), 1);
    assert_eq!(dh.ties.len(), 1);
    assert_eq!(ds.ties[0].tied_secondary_nodes, dh.ties[0].tied_secondary_nodes);
    assert_eq!(ds.ties[0].untied_secondary_nodes, dh.ties[0].untied_secondary_nodes);
    assert_eq!(dh.ties[0].untied_nodes, 0);
    assert_eq!(dh.ties[0].negative_total_nodes, 0);

    let res_lin = solve_heat(&m_lin, Some("B1b_HeatLinear"), &Limits::default()).expect("steady linear heat");
    let (mut num_lin, mut den_lin) = (0.0_f64, 0.0_f64);
    for (&nid, &t_val) in res_lin.nodes.iter().zip(res_lin.temperature()) {
        let p = m_lin.node(nid).unwrap().xyz;
        let t_ex = t0 + dt * (p[2] / h);
        num_lin += (t_val - t_ex).powi(2);
        den_lin += t_ex * t_ex;
    }
    let rel_l2_lin = (num_lin / den_lin.max(1e-30)).sqrt();
    eprintln!("[B1b steady_heat {label}] axial_linear rel_l2_T={rel_l2_lin:.3e}");
    assert!(rel_l2_lin < 1e-5, "[{label}] axial linear heat rel_l2_T={rel_l2_lin:.3e} >= 1e-5");

    // 2. Radial logarithmic thick-cylinder conduction across the curved tie interface:
    //    T(r) = T_in + (T_out - T_in) * ln(r / r_in) / ln(r_out / r_in).
    // Note: on a 1-element-thick quadratic sleeve, the FE discretization error of ln(r) is ~7.5e-5
    // (same order for both orientations).
    let (t_in, t_out) = (500.0_f64, 300.0_f64);
    let ln_ratio = (r_out / r_in).ln();
    let t_exact = |r: f64| t_in + (t_out - t_in) * (r / r_in).ln() / ln_ratio;
    let mut m_rad = m;
    let mut st_rad = Step::new("B1b_HeatRadial", Procedure::HeatTransfer { transient: None });
    let radial_bcs: Vec<(u32, f64)> = m_rad
        .nodes()
        .iter()
        .filter_map(|(&nid, node)| {
            let r = node.xyz[0].hypot(node.xyz[1]);
            if (r - r_in).abs() < 1e-5 {
                Some((nid, t_in))
            } else if (r - r_out).abs() < 1e-5 {
                Some((nid, t_out))
            } else {
                None
            }
        })
        .collect();
    for (nid, value) in radial_bcs {
        let sn = format!("hr{nid}");
        m_rad.add_set(&sn, Set { nodes: vec![nid], ..Set::default() }).unwrap();
        m_rad.add_boundary_condition(&sn, BoundaryCondition::Temperature { target: Target::Set(sn.clone()), value }).unwrap();
        st_rad.boundary_conditions.insert(sn);
    }
    m_rad.add_step(st_rad, None).unwrap();
    let res_rad = solve_heat(&m_rad, Some("B1b_HeatRadial"), &Limits::default()).expect("steady radial heat");
    let (mut num_rad, mut den_rad) = (0.0_f64, 0.0_f64);
    for (&nid, &t_val) in res_rad.nodes.iter().zip(res_rad.temperature()) {
        let p = m_rad.node(nid).unwrap().xyz;
        let t_ex = t_exact(p[0].hypot(p[1]));
        num_rad += (t_val - t_ex).powi(2);
        den_rad += t_ex * t_ex;
    }
    let rel_l2_rad = (num_rad / den_rad.max(1e-30)).sqrt();
    eprintln!("[B1b steady_heat {label}] radial_log rel_l2_T={rel_l2_rad:.3e}");
    assert!(rel_l2_rad < 1e-4, "[{label}] radial log heat rel_l2_T={rel_l2_rad:.3e} >= 1e-4");
}

#[test]
fn b1b_steady_heat_patch_quad8_to_tri6() {
    run_b1b_steady_heat_patch_test(false);
}

#[test]
fn b1b_steady_heat_patch_tri6_to_quad8() {
    run_b1b_steady_heat_patch_test(true);
}

#[test]
fn b1b_steady_heat_dirichlet_both_sides_tri6_to_quad8() {
    let (mut m, cap_nodes, _h_min, _r_out) = build_b1_1_cylinder_model(32, 1, 32, true);
    attach_conductivity(&mut m, 40.0);
    let r_tie = 0.050_f64;
    let h = 2.0 * r_tie * (TAU / 64.0).sin();
    let (t0, dt) = (300.0_f64, 100.0_f64);

    let mut st = Step::new("B1b_HeatLinearDirichletBoth", Procedure::HeatTransfer { transient: None });
    let bot_cap: Vec<u32> = cap_nodes.iter().copied().filter(|&nid| m.node(nid).unwrap().xyz[2].abs() < 1e-9).collect();
    let top_cap: Vec<u32> = cap_nodes.iter().copied().filter(|&nid| (m.node(nid).unwrap().xyz[2] - h).abs() < 1e-7).collect();
    assert!(!bot_cap.is_empty() && !top_cap.is_empty());
    m.add_set("cap_bot", Set { nodes: bot_cap, ..Set::default() }).unwrap();
    m.add_set("cap_top", Set { nodes: top_cap, ..Set::default() }).unwrap();
    m.add_boundary_condition("cap_bot_t", BoundaryCondition::Temperature { target: Target::Set("cap_bot".into()), value: t0 }).unwrap();
    m.add_boundary_condition("cap_top_t", BoundaryCondition::Temperature { target: Target::Set("cap_top".into()), value: t0 + dt }).unwrap();
    st.boundary_conditions.insert("cap_bot_t".into());
    st.boundary_conditions.insert("cap_top_t".into());
    m.add_step(st, None).unwrap();

    let res = solve_heat(&m, Some("B1b_HeatLinearDirichletBoth"), &Limits::default()).expect("both-sides Dirichlet steady heat");
    let (mut num, mut den) = (0.0_f64, 0.0_f64);
    for (&nid, &t_val) in res.nodes.iter().zip(res.temperature()) {
        let p = m.node(nid).unwrap().xyz;
        let t_ex = t0 + dt * (p[2] / h);
        num += (t_val - t_ex).powi(2);
        den += t_ex * t_ex;
    }
    let rel_l2 = (num / den.max(1e-30)).sqrt();
    eprintln!("[B1b steady_heat_dirichlet_both Tri6->Quad8] rel_l2_T={rel_l2:.3e}");
    assert!(rel_l2 < 1e-5, "both-sides Dirichlet axial linear heat rel_l2_T={rel_l2:.3e} >= 1e-5");
}
