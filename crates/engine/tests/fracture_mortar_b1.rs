//! Stage B1a mixed-mesh halo eligibility and dual-buffer invariant tests.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use fieldcraft_engine::{Session, native_fracture_eligible};
use fieldcraft_model::{
    Elastic, ElementKind, Formulation, Material, Model, Procedure, Section, SectionKind, Set, Step,
};
use fracture_engine::{
    FieldCraftContext, check_dual_buffer_invariant, crack_block_hex_component, extract_hex_halo,
};

fn add_steel(m: &mut Model) {
    m.add_material("steel", Material { elastic: Some(Elastic::Isotropic { young: 200_000.0, poisson: 0.3 }), ..Material::default() })
        .unwrap();
}

fn add_hex8(m: &mut Model, base_node: u32, elem_id: u32, x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) {
    let pts = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    for (i, xyz) in pts.into_iter().enumerate() {
        m.set_node(base_node + i as u32, xyz).unwrap();
    }
    m.set_element(elem_id, ElementKind::Hex8, (0..8).map(|i| base_node + i).collect()).unwrap();
}

fn add_disconnected_tet10(m: &mut Model, base_node: u32, elem_id: u32, x_off: f64) {
    let corners = [
        [x_off, 0.0, 0.0],
        [x_off + 1.0, 0.0, 0.0],
        [x_off, 1.0, 0.0],
        [x_off, 0.0, 1.0],
    ];
    let mids = [
        [x_off + 0.5, 0.0, 0.0],
        [x_off + 0.5, 0.5, 0.0],
        [x_off, 0.5, 0.0],
        [x_off, 0.0, 0.5],
        [x_off + 0.5, 0.0, 0.5],
        [x_off, 0.5, 0.5],
    ];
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
