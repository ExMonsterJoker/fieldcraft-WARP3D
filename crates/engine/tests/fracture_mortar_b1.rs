//! Stage B1a mixed-mesh halo eligibility and dual-buffer invariant tests.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;

use fieldcraft_engine::native_fracture::run_native_fracture;
use fieldcraft_engine::{Session, native_fracture_eligible};
use fieldcraft_mesh::crack::{CrackMesh, CrackParams, CrackTemplate, MidsidePosition, TipConnectivity, generate_uniform_crack_mesh};
use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Formulation, Integration, Load, Material, Model, NonlinearStatic, Procedure, Section,
    SectionKind, Set, Step, Symmetry, Target, Tie,
};
use fieldcraft_solver::Limits;
use fracture_engine::{
    CrackFrontSpec, CrackFunctionType, FieldCraftContext, check_dual_buffer_invariant, crack_block_hex_component, extract_hex_halo,
};

fn add_steel(m: &mut Model) {
    m.add_material("steel", Material { elastic: Some(Elastic::Isotropic { young: 200_000.0, poisson: 0.3 }), ..Material::default() }).unwrap();
}

fn add_hex8(m: &mut Model, base_node: u32, elem_id: u32, x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) {
    let pts = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
    for (i, xyz) in pts.into_iter().enumerate() {
        m.set_node(base_node + i as u32, xyz).unwrap();
    }
    m.set_element(elem_id, ElementKind::Hex8, (0..8).map(|i| base_node + i).collect()).unwrap();
}

fn add_disconnected_tet10(m: &mut Model, base_node: u32, elem_id: u32, x_off: f64) {
    let corners = [[x_off, 0.0, 0.0], [x_off + 1.0, 0.0, 0.0], [x_off, 1.0, 0.0], [x_off, 0.0, 1.0]];
    let mids = [[x_off + 0.5, 0.0, 0.0], [x_off + 0.5, 0.5, 0.0], [x_off, 0.5, 0.0], [x_off, 0.0, 0.5], [x_off + 0.5, 0.0, 0.5], [x_off, 0.5, 0.5]];
    for (i, xyz) in corners.into_iter().chain(mids).enumerate() {
        m.set_node(base_node + i as u32, xyz).unwrap();
    }
    m.set_element(elem_id, ElementKind::Tet10, (0..10).map(|i| base_node + i).collect()).unwrap();
}

fn mixed_hex_tet_model(share_node_with_component: bool) -> Model {
    let mut m = Model::default();
    add_steel(&mut m);
    // Hex8 crack block: element 1 at x=[0,1].
    add_hex8(&mut m, 1, 1, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
    // Disconnected Tet10 host: element 2 at x=[5,6].
    add_disconnected_tet10(&mut m, 100, 2, 5.0);
    if share_node_with_component {
        // Replace corner 0 of Tet10 with node 5 (belonging to Hex8 element 1).
        m.set_element(2, ElementKind::Tet10, vec![5, 101, 102, 103, 104, 105, 106, 107, 108, 109]).unwrap();
    }
    m.add_set("all", Set { elements: vec![1, 2], ..Set::default() }).unwrap();
    m.add_set("crack_front", Set { nodes: vec![1, 4], ..Set::default() }).unwrap();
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
    m.add_step(Step::new("Static", Procedure::Static {}), None).unwrap();
    m
}

#[test]
fn mixed_tet10_hex8_without_shared_nodes_is_eligible_and_extracts_hex_halo() {
    let m = mixed_hex_tet_model(false);
    let halo = extract_hex_halo(&m, &[1, 4], 2).expect("disconnected Tet10 should be allowed");
    assert!(halo.elements.contains(&1));
    assert!(!halo.elements.contains(&2));
    let comp = crack_block_hex_component(&m, &halo);
    assert_eq!(comp.len(), 1);
    assert!(comp.contains(&1));

    let ctx = FieldCraftContext::from_model_halo(&m, "Static", &halo, &[], false).expect("hex halo context should succeed");
    assert_eq!(ctx.elements.len(), 1);
    assert!(ctx.elements.contains_key(&1));

    let mut session = Session::default();
    session.model = m;
    assert!(native_fracture_eligible(&session, Some("Static")));
}

#[test]
fn mixed_tet10_hex8_with_shared_node_is_rejected() {
    let m = mixed_hex_tet_model(true);
    let err = extract_hex_halo(&m, &[1, 4], 2).expect_err("shared node between Hex8 and Tet10 must error");
    assert!(err.to_string().contains("Tet10"), "unexpected error: {err}");

    let mut session = Session::default();
    session.model = m;
    assert!(!native_fracture_eligible(&session, Some("Static")));
}

#[test]
fn check_dual_buffer_invariant_enforces_two_rings_and_distance() {
    let mut m = Model::default();
    add_steel(&mut m);
    // Build a chain of 4 hex8 elements along X: [0,1], [1,2], [2,3], [3,4].
    add_hex8(&mut m, 1, 1, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
    let mut prev_right = [2u32, 3, 6, 7];
    for i in 1..4u32 {
        let x1 = (i + 1) as f64;
        let b = 10 + i * 4;
        m.set_node(b, [x1, 0.0, 0.0]).unwrap();
        m.set_node(b + 1, [x1, 1.0, 0.0]).unwrap();
        m.set_node(b + 2, [x1, 0.0, 1.0]).unwrap();
        m.set_node(b + 3, [x1, 1.0, 1.0]).unwrap();
        let nodes = vec![prev_right[0], b, b + 1, prev_right[1], prev_right[2], b + 2, b + 3, prev_right[3]];
        m.set_element(i + 1, ElementKind::Hex8, nodes).unwrap();
        prev_right = [b, b + 1, b + 2, b + 3];
    }
    let halo = extract_hex_halo(&m, &[1], 0).unwrap(); // elem 1 only (x in [0,1])
    // Node 2 is on halo (ring 0) -> must fail.
    assert!(check_dual_buffer_invariant(&m, &halo, &[2], 0.5).is_err());
    // Element 2 nodes (e.g. 14) are 1 ring outside halo -> must fail.
    assert!(check_dual_buffer_invariant(&m, &halo, &[14], 0.5).is_err());
    // Far node at x=4 with small H_host=1.0 -> d_buf=3.0 >= 1.0, 3 rings outside -> must pass.
    m.set_node(999, [4.0, 0.0, 0.0]).unwrap();
    assert!(check_dual_buffer_invariant(&m, &halo, &[999], 1.0).is_ok());
    // Same far node with huge H_host=5.0 -> d_buf=3.0 < 5.0 -> must fail.
    assert!(check_dual_buffer_invariant(&m, &halo, &[999], 5.0).is_err());
}

fn crack_block_model_with_integration(integration: Integration, nonlinear: bool) -> (Model, CrackFrontSpec, ElementFace) {
    let t = 0.0254_f64;
    let a = 0.40 * t;
    let c = a / 0.25;
    let params = CrackParams {
        template: CrackTemplate::PlateSurface,
        a,
        c: Some(c),
        t,
        width: Some(8.0 * t),
        height: Some(8.0 * t),
        tube_radius_ratio: 0.15,
        tip_connectivity: TipConnectivity::Untied,
        midside_position: MidsidePosition::Midpoint,
        ..Default::default()
    };
    let u = generate_uniform_crack_mesh(&params, 2).expect("PlateSurface level 2 mesh");
    let mesh: &CrackMesh = &u.mesh;
    let mut m = Model::default();
    for (idx, &xyz) in mesh.points.iter().enumerate() {
        m.set_node((idx + 1) as u32, xyz).unwrap();
    }
    for (idx, conn) in mesh.elements.iter().enumerate() {
        m.set_element((idx + 1) as u32, ElementKind::Hex20, conn.iter().map(|&n| n + 1).collect()).unwrap();
    }
    let mut sets: BTreeMap<String, Set> = BTreeMap::new();
    for (name, nodes) in &mesh.sets.node_sets {
        sets.entry(name.clone()).or_default().nodes = nodes.iter().map(|&n| n + 1).collect();
    }
    for (name, elems) in &mesh.sets.element_sets {
        sets.entry(name.clone()).or_default().elements = elems.iter().map(|&e| e + 1).collect();
    }
    for (name, faces) in &mesh.sets.face_sets {
        sets.entry(name.clone()).or_default().faces = faces.iter().map(|&(e, f)| ElementFace { element: e + 1, face: f }).collect();
    }
    for (name, set) in sets {
        m.add_set(&name, set).unwrap();
    }
    let all_elems: Vec<u32> = (1..=mesh.elements.len() as u32).collect();
    m.add_set("all", Set { elements: all_elems, ..Set::default() }).unwrap();
    add_steel(&mut m);
    m.add_section(
        "solid",
        Section {
            set: "all".into(),
            material: "steel".into(),
            kind: SectionKind::Solid {},
            formulation: Formulation { integration, ..Default::default() },
            reference_point: None,
        },
    )
    .unwrap();
    m.add_boundary_condition("sym_y", BoundaryCondition::Symmetry { target: Target::Set("sym_crack_plane".into()), plane: Symmetry::Y }).unwrap();
    m.add_boundary_condition("sym_x", BoundaryCondition::Symmetry { target: Target::Set("sym_midplane".into()), plane: Symmetry::X }).unwrap();
    m.add_boundary_condition(
        "fix_z",
        BoundaryCondition::Displacement { target: Target::Set("fix_rigid_z".into()), values: [None, None, Some(0.0), None, None, None] },
    )
    .unwrap();
    m.add_load("tension", Load::Pressure { set: "load_end".into(), magnitude: -10.0 }).unwrap();
    let proc = if nonlinear {
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increment: 1.0,
            max_increments: 2,
            max_iterations: 15,
            ..NonlinearStatic::default()
        })
    } else {
        Procedure::Static {}
    };
    let mut step = Step::new("Load", proc);
    step.boundary_conditions.insert("sym_y".into());
    step.boundary_conditions.insert("sym_x".into());
    step.boundary_conditions.insert("fix_z".into());
    step.loads.insert("tension".into());
    m.add_step(step, None).unwrap();

    let load_face = m.set("load_end").unwrap().faces[0];
    let crack = CrackFrontSpec {
        set: "crack_front".into(),
        normal: None,
        symmetric: Some(true),
        rings: Some(2),
        ring_start: Some(1),
        interaction_integral: Some(true),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };
    (m, crack, load_face)
}

#[test]
fn gate_crack_block_ties_rejects_bad_ties_and_allows_unrelated_tie() {
    let base_hex_node = 50_000u32;
    let base_elem = 50_000u32;

    // 1. Missing position_tolerance on a tie touching the crack block -> rejected pre-solve.
    {
        let (mut m, crack, block_face) = crack_block_model_with_integration(Integration::Reduced, false);
        add_hex8(&mut m, base_hex_node, base_elem, 10.0, 11.0, 10.0, 11.0, 10.0, 11.0);
        m.add_set("ext_all", Set { elements: vec![base_elem], ..Set::default() }).unwrap();
        m.add_section(
            "ext_solid",
            Section {
                set: "ext_all".into(),
                material: "steel".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation::default(),
                reference_point: None,
            },
        )
        .unwrap();
        m.add_set("block_tie_f", Set { faces: vec![block_face], ..Set::default() }).unwrap();
        m.add_set("ext_f", Set { faces: vec![ElementFace { element: base_elem, face: 1 }], ..Set::default() }).unwrap();
        m.add_tie("bad_tol", Tie { main: "ext_f".into(), secondary: "block_tie_f".into(), position_tolerance: None }).unwrap();

        let err = run_native_fracture(&m, "Load", Some(&crack), None, &Limits::default()).expect_err("missing position_tolerance must fail");
        let msg = err.to_string();
        assert!(msg.contains("bad_tol") && msg.contains("position_tolerance"), "unexpected error: {msg}");
    }

    // 2. Empty host_faces (node-only main set touching crack block) -> must NOT silently skip dual buffer check.
    {
        let (mut m, crack, block_face) = crack_block_model_with_integration(Integration::Reduced, false);
        m.add_set("block_tie_f", Set { faces: vec![block_face], ..Set::default() }).unwrap();
        m.add_set("node_only_main", Set { nodes: vec![1], ..Set::default() }).unwrap();
        m.add_tie("no_host_faces", Tie { main: "node_only_main".into(), secondary: "block_tie_f".into(), position_tolerance: Some(1e-3) }).unwrap();

        let err = run_native_fracture(&m, "Load", Some(&crack), None, &Limits::default()).expect_err("empty host_faces must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("no_host_faces"), "unexpected error: {msg}");
    }

    // 3. Overhang (min_coverage_ratio < 0.99) -> rejected pre-solve.
    {
        let (mut m, crack, block_face) = crack_block_model_with_integration(Integration::Reduced, false);
        // Attach a small shifted Hex8 right next to `block_face` so overlap is partial (< 0.99).
        let f_nodes = m.face_nodes(block_face).unwrap();
        let mut min_xyz = [f64::INFINITY; 3];
        let mut max_xyz = [f64::NEG_INFINITY; 3];
        for n in f_nodes {
            let p = m.node(n).unwrap().xyz;
            for k in 0..3 {
                min_xyz[k] = min_xyz[k].min(p[k]);
                max_xyz[k] = max_xyz[k].max(p[k]);
            }
        }
        // Build a flat-aligned Hex8 covering only half the span of the face (overhang).
        let (dx, dy, dz) = (max_xyz[0] - min_xyz[0], max_xyz[1] - min_xyz[1], max_xyz[2] - min_xyz[2]);
        let thick = dx.max(dy).max(dz) * 0.5;
        let (x0, x1, y0, y1, z0, z1) = if dx <= dy && dx <= dz {
            (max_xyz[0], max_xyz[0] + thick, min_xyz[1], min_xyz[1] + 0.5 * dy, min_xyz[2], max_xyz[2])
        } else if dy <= dz {
            (min_xyz[0], min_xyz[0] + 0.5 * dx, max_xyz[1], max_xyz[1] + thick, min_xyz[2], max_xyz[2])
        } else {
            (min_xyz[0], min_xyz[0] + 0.5 * dx, min_xyz[1], max_xyz[1], max_xyz[2], max_xyz[2] + thick)
        };
        add_hex8(&mut m, base_hex_node, base_elem, x0, x1, y0, y1, z0, z1);
        m.add_set("ext_all", Set { elements: vec![base_elem], ..Set::default() }).unwrap();
        m.add_section(
            "ext_solid",
            Section {
                set: "ext_all".into(),
                material: "steel".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation::default(),
                reference_point: None,
            },
        )
        .unwrap();
        m.add_set("block_tie_f", Set { faces: vec![block_face], ..Set::default() }).unwrap();
        let ext_face = if dx <= dy && dx <= dz {
            6
        } else if dy <= dz {
            3
        } else {
            1
        };
        m.add_set("ext_f", Set { faces: vec![ElementFace { element: base_elem, face: ext_face }], ..Set::default() }).unwrap();
        m.add_tie("overhang", Tie { main: "ext_f".into(), secondary: "block_tie_f".into(), position_tolerance: Some(thick * 0.2) }).unwrap();

        let err = run_native_fracture(&m, "Load", Some(&crack), None, &Limits::default()).expect_err("overhang tie must fail pre-solve");
        let msg = err.to_string();
        assert!(msg.contains("overhang") && (msg.contains("untied_nodes") || msg.contains("min_coverage_ratio")), "unexpected error: {msg}");
    }

    // 4. max_coverage_ratio > 1.05 (two coincident main faces paired to the crack block face).
    {
        let (mut m, crack, block_face) = crack_block_model_with_integration(Integration::Reduced, false);
        let f_nodes = m.face_nodes(block_face).unwrap();
        let mut min_xyz = [f64::INFINITY; 3];
        let mut max_xyz = [f64::NEG_INFINITY; 3];
        for n in f_nodes {
            let p = m.node(n).unwrap().xyz;
            for k in 0..3 {
                min_xyz[k] = min_xyz[k].min(p[k]);
                max_xyz[k] = max_xyz[k].max(p[k]);
            }
        }
        let (dx, dy, dz) = (max_xyz[0] - min_xyz[0], max_xyz[1] - min_xyz[1], max_xyz[2] - min_xyz[2]);
        let thick = dx.max(dy).max(dz) * 0.5;
        let eps = thick * 0.01;
        let (x0, x1, y0, y1, z0, z1, ext_face) = if dx <= dy && dx <= dz {
            (max_xyz[0], max_xyz[0] + thick, min_xyz[1], max_xyz[1], min_xyz[2], max_xyz[2], 6u8)
        } else if dy <= dz {
            (min_xyz[0], max_xyz[0], max_xyz[1], max_xyz[1] + thick, min_xyz[2], max_xyz[2], 3u8)
        } else {
            (min_xyz[0], max_xyz[0], min_xyz[1], max_xyz[1], max_xyz[2], max_xyz[2] + thick, 1u8)
        };
        add_hex8(&mut m, base_hex_node, base_elem, x0, x1, y0, y1, z0, z1);
        add_hex8(&mut m, base_hex_node + 10, base_elem + 1, x0 + eps, x1 + eps, y0, y1, z0, z1);
        m.add_set("ext_all", Set { elements: vec![base_elem, base_elem + 1], ..Set::default() }).unwrap();
        m.add_section(
            "ext_solid",
            Section {
                set: "ext_all".into(),
                material: "steel".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation::default(),
                reference_point: None,
            },
        )
        .unwrap();
        m.add_set("block_tie_f", Set { faces: vec![block_face], ..Set::default() }).unwrap();
        m.add_set(
            "ext_f",
            Set {
                faces: vec![ElementFace { element: base_elem, face: ext_face }, ElementFace { element: base_elem + 1, face: ext_face }],
                ..Set::default()
            },
        )
        .unwrap();
        m.add_tie("double_cov", Tie { main: "ext_f".into(), secondary: "block_tie_f".into(), position_tolerance: Some(thick * 0.2) }).unwrap();

        let err = run_native_fracture(&m, "Load", Some(&crack), None, &Limits::default()).expect_err("double-coverage tie must fail pre-solve");
        let msg = err.to_string();
        assert!(msg.contains("double_cov") && msg.contains("max_coverage_ratio"), "unexpected error: {msg}");
    }

    // 5. Unrelated non-fracture tie (between two disconnected Tet10 elements far away, no position_tolerance) -> ALLOWED!
    {
        let (mut m, crack, _block_face) = crack_block_model_with_integration(Integration::Reduced, false);
        add_disconnected_tet10(&mut m, 50_000, 50_000, 10.0);
        add_disconnected_tet10(&mut m, 50_100, 50_001, 10.0);
        m.set_node(50_000, [10.0, 0.0, 0.0]).unwrap();
        // Shift second Tet10 slightly in Z so face 1 rests on face 1 of first Tet10 (both z=0), pinned to prevent rigid motion.
        m.add_set("ext_all", Set { elements: vec![50_000, 50_001], ..Set::default() }).unwrap();
        m.add_section(
            "ext_solid",
            Section {
                set: "ext_all".into(),
                material: "steel".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation::default(),
                reference_point: None,
            },
        )
        .unwrap();
        m.add_set("ext_fix", Set { nodes: (50_000..50_010).chain(50_100..50_110).collect(), ..Set::default() }).unwrap();
        m.add_boundary_condition(
            "ext_bc",
            BoundaryCondition::Displacement { target: Target::Set("ext_fix".into()), values: [Some(0.0), Some(0.0), Some(0.0), None, None, None] },
        )
        .unwrap();
        m.add_set("ext_m", Set { faces: vec![ElementFace { element: 50_000, face: 1 }], ..Set::default() }).unwrap();
        m.add_set("ext_s", Set { faces: vec![ElementFace { element: 50_001, face: 1 }], ..Set::default() }).unwrap();
        // Deliberately omit position_tolerance on this UNRELATED non-fracture tie.
        m.add_tie("unrelated", Tie { main: "ext_m".into(), secondary: "ext_s".into(), position_tolerance: None }).unwrap();
        if let Some(mut st) = m.step("Load").cloned() {
            st.boundary_conditions.insert("ext_bc".into());
            m.replace_step(st).unwrap();
        }

        let sol = run_native_fracture(&m, "Load", Some(&crack), None, &Limits::default())
            .expect("unrelated non-fracture tie without position_tolerance must not be rejected by crack-block gate");
        assert!(!sol.fracture.is_empty());
    }
}

#[test]
fn hex20r_error_on_tied_nonlinear_vs_warning_on_untied_nonlinear() {
    // 1. Tied NonlinearStatic crack block with full Hex20 integration -> hard error requiring Hex20R.
    {
        let (mut m, crack, block_face) = crack_block_model_with_integration(Integration::Full, true);
        add_hex8(&mut m, 50_000, 50_000, 10.0, 11.0, 10.0, 11.0, 10.0, 11.0);
        m.add_set("ext_all", Set { elements: vec![50_000], ..Set::default() }).unwrap();
        m.add_section(
            "ext_solid",
            Section {
                set: "ext_all".into(),
                material: "steel".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation::default(),
                reference_point: None,
            },
        )
        .unwrap();
        m.add_set("block_tie_f", Set { faces: vec![block_face], ..Set::default() }).unwrap();
        m.add_set("ext_f", Set { faces: vec![ElementFace { element: 50_000, face: 1 }], ..Set::default() }).unwrap();
        m.add_tie("touching", Tie { main: "ext_f".into(), secondary: "block_tie_f".into(), position_tolerance: Some(1e-3) }).unwrap();

        let err =
            run_native_fracture(&m, "Load", Some(&crack), None, &Limits::default()).expect_err("tied NonlinearStatic with full Hex20 halo must fail");
        assert!(err.to_string().contains("Hex20R"), "unexpected error: {err}");
    }

    // 2. Untied NonlinearStatic crack block with full Hex20 integration -> succeeds with Hex20R warning.
    {
        let (m, crack, _block_face) = crack_block_model_with_integration(Integration::Full, true);
        let sol = run_native_fracture(&m, "Load", Some(&crack), None, &Limits::default())
            .expect("untied NonlinearStatic with full Hex20 halo should still solve with warning");
        assert!(
            sol.warnings.iter().any(|w| w.contains("Hex20R")),
            "expected Hex20R warning on untied NonlinearStatic Hex20, got warnings: {:?}",
            sol.warnings
        );
    }
}
