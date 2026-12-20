//! Stage B1a mortar-tie diagnostics, guard, and inclined-symmetry crosspoint tests.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use fieldcraft_model::{
    BoundaryCondition, Distribution, Elastic, ElementFace, ElementKind, Formulation, Load, Material, Model, Procedure, Section, SectionKind, Set,
    Step, Symmetry, Target, Tie,
};
use fieldcraft_solver::{Limits, diagnose_structural, solve_static};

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
    assert!(
        st.max_chord_separation > st.max_normal_gap,
        "expected chord separation ({:.6e}) > normal gap ({:.6e})",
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
