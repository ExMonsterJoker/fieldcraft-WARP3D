use std::collections::BTreeSet;

use fieldcraft_model::{ElementKind, Model};

use super::*;
use crate::quality::{GateOptions, conformity, quality_report, validity_gate};

fn to_model(mesh: &CrackMesh) -> Model {
    let mut m = Model::default();
    for (i, &xyz) in mesh.points.iter().enumerate() {
        m.set_node((i + 1) as u32, xyz).unwrap();
    }
    for (i, conn) in mesh.elements.iter().enumerate() {
        let nodes: Vec<u32> = conn.iter().map(|&nid| nid + 1).collect();
        m.set_element((i + 1) as u32, ElementKind::Hex20, nodes).unwrap();
    }
    m
}

fn check_mesh_invariants(mesh: &CrackMesh, expected_tied: bool, n_rings: usize, n_phi: usize, template: CrackTemplate) {
    let is_circ = template == CrackTemplate::PipeCircumferential;
    assert!(!mesh.points.is_empty());
    assert!(!mesh.elements.is_empty());
    assert_eq!(mesh.elements.len(), mesh.summary.estimated_elements);

    // Every generated node must be referenced by at least one Hex20 element (zero orphan nodes).
    let mut referenced = vec![false; mesh.points.len()];
    for conn in &mesh.elements {
        for &nid in conn {
            referenced[nid as usize] = true;
        }
    }
    assert!(referenced.iter().all(|&r| r), "found {} orphan nodes unreferenced by any Hex20 element", referenced.iter().filter(|&&r| !r).count());

    // Every Ring-1 element must have 20 distinct node IDs.
    let ring1 = &mesh.sets.element_sets["crack_ring_1"];
    assert!(!ring1.is_empty());
    for &eid in ring1 {
        let uniq: BTreeSet<u32> = mesh.elements[eid as usize].iter().copied().collect();
        assert_eq!(uniq.len(), 20, "Ring-1 element {eid} must have 20 distinct node IDs");
    }

    // Canonical sets present.
    assert_eq!(mesh.sets.node_sets["crack_front"].len(), 2 * n_phi + 1);
    assert!(!mesh.sets.node_sets["crack_ligament"].is_empty());
    assert!(!mesh.sets.node_sets["sym_crack_plane"].is_empty());
    assert!(!mesh.sets.node_sets["sym_midplane"].is_empty());
    assert_eq!(mesh.sets.node_sets["fix_rigid_z"].len(), 1);
    assert_eq!(mesh.sets.node_sets.contains_key("crack_tip_tied"), expected_tied);

    // All coincident Ring-1 tip nodes on the symmetry midplane must be in `sym_midplane`,
    // whereas `sym_crack_plane` must contain only `ang_slot == 0` front nodes (excluding non-front tip nodes).
    let front_set: BTreeSet<u32> = mesh.sets.node_sets["crack_front"].iter().copied().collect();
    let sym_mid_set: BTreeSet<u32> = mesh.sets.node_sets["sym_midplane"].iter().copied().collect();
    let sym_crack_set: BTreeSet<u32> = mesh.sets.node_sets["sym_crack_plane"].iter().copied().collect();
    let front_coords: Vec<[f64; 3]> = front_set.iter().map(|&nid| mesh.points[nid as usize]).collect();
    let midplane_axis = match template {
        CrackTemplate::PlateSurface | CrackTemplate::PipeAxial => 0,
        CrackTemplate::PipeCircumferential => 1,
        CrackTemplate::PlateThrough => 2,
    };
    let mut coincident_midplane_tips = 0usize;
    for &eid in ring1 {
        for &nid in &mesh.elements[eid as usize] {
            let xyz = mesh.points[nid as usize];
            let on_front = front_coords.iter().any(|fc| {
                let dx = xyz[0] - fc[0];
                let dy = xyz[1] - fc[1];
                let dz = xyz[2] - fc[2];
                dx * dx + dy * dy + dz * dz < 1e-24
            });
            if on_front {
                if xyz[midplane_axis].abs() < 1e-12 {
                    assert!(sym_mid_set.contains(&nid), "midplane coincident tip node {nid} missing from sym_midplane");
                    coincident_midplane_tips += 1;
                }
                if !front_set.contains(&nid) {
                    assert!(!sym_crack_set.contains(&nid), "non-front tip node {nid} must not be in sym_crack_plane");
                }
            }
        }
    }
    assert!(coincident_midplane_tips > 1, "expected multiple coincident tip nodes on sym_midplane");

    for r in 1..=n_rings {
        assert!(!mesh.sets.element_sets[&format!("crack_ring_{r}")].is_empty());
    }
    assert!(!mesh.sets.element_sets["crack_tube"].is_empty());
    assert!(!mesh.sets.face_sets["crack_face"].is_empty());
    assert!(!mesh.sets.face_sets["load_end"].is_empty());

    // Quality report, validity gate, and conformity (allowing only intentional Ring-1 tip split).
    let model = to_model(mesh);
    let rep = quality_report(&model, None, 10).unwrap();
    assert_eq!(rep.measured, mesh.elements.len());
    assert_eq!(rep.valid, mesh.elements.len());
    assert_eq!(rep.collapsed_wedges, ring1.len());
    assert!(rep.invalid.is_empty(), "invalid elements: {:?}", rep.invalid);
    assert!(rep.undetermined.is_empty());

    let gate = validity_gate(&model, &GateOptions::default()).unwrap();
    assert!(gate.passed());

    // Non-Ring-1 elements must be 100% conforming (zero open edges, coincident nodes, or midside mismatches).
    let ring1_set: BTreeSet<u32> = ring1.iter().copied().collect();
    let non_ring1_nodes: Vec<(u32, [f64; 3])> = mesh
        .elements
        .iter()
        .enumerate()
        .filter(|(i, _)| !ring1_set.contains(&(*i as u32)))
        .flat_map(|(_, conn)| conn.iter().copied())
        .collect::<BTreeSet<u32>>()
        .into_iter()
        .map(|nid| (nid + 1, mesh.points[nid as usize]))
        .collect();
    let non_ring1_elems: Vec<(u32, ElementKind, Vec<u32>)> = mesh
        .elements
        .iter()
        .enumerate()
        .filter(|(i, _)| !ring1_set.contains(&(*i as u32)))
        .map(|(i, conn)| ((i + 1) as u32, ElementKind::Hex20, conn.iter().map(|&n| n + 1).collect()))
        .collect();
    let conf = conformity(&non_ring1_nodes, non_ring1_elems.iter().map(|(l, k, c)| (*l, *k, c.as_slice())), 1e-12).unwrap();
    assert!(
        conf.is_conforming(),
        "non-Ring-1 conformity failed: open_edges={:?} coords={:?}, coincident={:?}, midside={:?}",
        &conf.open_edges[..conf.open_edges.len().min(6)],
        conf.open_edges.iter().take(6).map(|&[a, b]| (mesh.points[(a - 1) as usize], mesh.points[(b - 1) as usize])).collect::<Vec<_>>(),
        &conf.coincident[..conf.coincident.len().min(6)],
        &conf.midside_mismatches[..conf.midside_mismatches.len().min(6)],
    );

    // Entire mesh must have zero midside mismatches.
    let all_nodes: Vec<(u32, [f64; 3])> = mesh.points.iter().enumerate().map(|(i, &p)| ((i + 1) as u32, p)).collect();
    let all_elems: Vec<(u32, ElementKind, Vec<u32>)> =
        mesh.elements.iter().enumerate().map(|(i, conn)| ((i + 1) as u32, ElementKind::Hex20, conn.iter().map(|&n| n + 1).collect())).collect();
    let conf_all = conformity(&all_nodes, all_elems.iter().map(|(l, k, c)| (*l, *k, c.as_slice())), 1e-12).unwrap();
    assert!(conf_all.midside_mismatches.is_empty(), "midside mismatches: {:?}", conf_all.midside_mismatches);

    // Every crack_face quad must have its right-hand outward normal pointing into the crack opening.
    for &(eid, f1) in &mesh.sets.face_sets["crack_face"] {
        let fc = ElementKind::Hex20.faces()[(f1 - 1) as usize];
        let p = |i: usize| mesh.points[mesh.elements[eid as usize][fc[i]] as usize];
        let d02 = [p(2)[0] - p(0)[0], p(2)[1] - p(0)[1], p(2)[2] - p(0)[2]];
        let d13 = [p(3)[0] - p(1)[0], p(3)[1] - p(1)[1], p(3)[2] - p(1)[2]];
        let n = [d02[1] * d13[2] - d02[2] * d13[1], d02[2] * d13[0] - d02[0] * d13[2], d02[0] * d13[1] - d02[1] * d13[0]];
        if is_circ {
            assert!(n[0] < 0.0, "PipeCircumferential crack_face normal must point in -x, got {n:?}");
        } else {
            assert!(n[1] < 0.0, "crack_face normal must point in -y, got {n:?}");
        }
    }
}

#[test]
fn all_four_templates_generate_valid_meshes() {
    let cases = [
        CrackParams {
            template: CrackTemplate::PlateSurface,
            a: 0.01,
            c: Some(0.025),
            t: 0.025,
            width: Some(0.1),
            height: Some(0.1),
            ..Default::default()
        },
        CrackParams {
            template: CrackTemplate::PlateThrough,
            a: 0.02,
            c: None,
            t: 0.005, // thin plate: a > t is valid for through-wall cracks
            width: Some(0.1),
            height: Some(0.1),
            ..Default::default()
        },
        CrackParams {
            template: CrackTemplate::PipeAxial,
            wall_side: WallSide::Id,
            a: 0.01,
            c: Some(0.025),
            t: 0.025,
            r_i: Some(0.2),
            length: Some(0.2),
            width: None,
            height: None,
            ..Default::default()
        },
        CrackParams {
            template: CrackTemplate::PipeAxial,
            wall_side: WallSide::Od,
            a: 0.012,
            c: Some(0.04),
            t: 0.02,
            r_i: Some(0.4),
            length: Some(0.3),
            width: None,
            height: None,
            ..Default::default()
        },
        CrackParams {
            template: CrackTemplate::PipeCircumferential,
            wall_side: WallSide::Id,
            a: 0.01,
            c: Some(0.03),
            t: 0.025,
            r_i: Some(0.2),
            length: Some(0.2),
            width: None,
            height: None,
            ..Default::default()
        },
        CrackParams {
            template: CrackTemplate::PipeCircumferential,
            wall_side: WallSide::Od,
            a: 0.01,
            c: Some(0.03),
            t: 0.025,
            r_i: Some(0.2),
            length: Some(0.2),
            width: None,
            height: None,
            ..Default::default()
        },
    ];

    for p in &cases {
        let mesh = generate_crack_mesh(p).unwrap_or_else(|e| panic!("failed for {:?} {:?}: {e}", p.template, p.wall_side));
        check_mesh_invariants(&mesh, false, p.n_rings, p.n_phi, p.template);
    }
}

#[test]
fn tip_connectivity_midside_and_custom_tube_params() {
    for tip in [TipConnectivity::Untied, TipConnectivity::Tied] {
        for mid in [MidsidePosition::Midpoint, MidsidePosition::QuarterPoint] {
            let p = CrackParams {
                template: CrackTemplate::PlateSurface,
                tip_connectivity: tip,
                midside_position: mid,
                n_rings: 4,
                ring_grading: 1.5,
                n_sectors: 6,
                n_phi: 12,
                ..Default::default()
            };
            let mesh = generate_crack_mesh(&p).unwrap();
            check_mesh_invariants(&mesh, tip == TipConnectivity::Tied, 4, 12, CrackTemplate::PlateSurface);
        }
    }
}

#[test]
fn slender_deep_and_thick_pipe_curvature_bounds() {
    // Slender crack: a/c = 0.0625 triggers curvature clamping (0.768 * a^2/c < 0.05 * a).
    let slender = CrackParams {
        template: CrackTemplate::PipeAxial,
        wall_side: WallSide::Od,
        a: 0.012,
        c: Some(0.192),
        t: 0.02,
        r_i: Some(0.4),
        length: Some(0.5),
        width: None,
        height: None,
        n_rings: 3,
        n_sectors: 4,
        n_phi: 10,
        ..Default::default()
    };
    let m_slender = generate_crack_mesh(&slender).unwrap();
    assert!(m_slender.summary.curvature_clamped);
    check_mesh_invariants(&m_slender, false, 3, 10, CrackTemplate::PipeAxial);

    // Deep crack (a/t = 0.75) in thick pipe (R_i/t = 5).
    let deep = CrackParams {
        template: CrackTemplate::PipeAxial,
        wall_side: WallSide::Id,
        a: 0.015,
        c: Some(0.03),
        t: 0.02,
        r_i: Some(0.1),
        length: Some(0.2),
        width: None,
        height: None,
        n_rings: 4,
        n_sectors: 6,
        n_phi: 12,
        ..Default::default()
    };
    let m_deep = generate_crack_mesh(&deep).unwrap();
    check_mesh_invariants(&m_deep, false, 4, 12, CrackTemplate::PipeAxial);
}

#[test]
fn pipe_analytical_radius_projection_and_determinism() {
    let p = CrackParams {
        template: CrackTemplate::PipeAxial,
        wall_side: WallSide::Id,
        a: 0.01,
        c: Some(0.025),
        t: 0.025,
        r_i: Some(0.2),
        length: Some(0.2),
        width: None,
        height: None,
        n_rings: 4,
        n_sectors: 6,
        n_phi: 10,
        ..Default::default()
    };
    let m1 = generate_crack_mesh(&p).unwrap();
    let m2 = generate_crack_mesh(&p).unwrap();
    assert_eq!(m1, m2);

    let r_i = 0.2;
    let r_o = 0.225;
    for &(eid, f1) in &m1.sets.face_sets["bore_wall"] {
        let face = ElementKind::Hex20.faces()[(f1 - 1) as usize];
        for &ni in face {
            let xyz = m1.points[m1.elements[eid as usize][ni] as usize];
            let r = libm::hypot(xyz[1], xyz[2]);
            assert!((r - r_i).abs() <= 1e-12 * r_i, "bore radius error: {r}");
        }
    }
    for &(eid, f1) in &m1.sets.face_sets["outer_wall"] {
        let face = ElementKind::Hex20.faces()[(f1 - 1) as usize];
        for &ni in face {
            let xyz = m1.points[m1.elements[eid as usize][ni] as usize];
            let r = libm::hypot(xyz[1], xyz[2]);
            assert!((r - r_o).abs() <= 1e-12 * r_i, "outer radius error: {r}");
        }
    }

    // Also verify PipeCircumferential analytical radius projection.
    let p_circ = CrackParams { template: CrackTemplate::PipeCircumferential, ..p };
    let m_circ = generate_crack_mesh(&p_circ).unwrap();
    for &(eid, f1) in &m_circ.sets.face_sets["bore_wall"] {
        let face = ElementKind::Hex20.faces()[(f1 - 1) as usize];
        for &ni in face {
            let xyz = m_circ.points[m_circ.elements[eid as usize][ni] as usize];
            let r = libm::hypot(xyz[1], xyz[2]);
            assert!((r - r_i).abs() <= 1e-12 * r_i, "circ bore radius error: {r}");
        }
    }
    for &(eid, f1) in &m_circ.sets.face_sets["outer_wall"] {
        let face = ElementKind::Hex20.faces()[(f1 - 1) as usize];
        for &ni in face {
            let xyz = m_circ.points[m_circ.elements[eid as usize][ni] as usize];
            let r = libm::hypot(xyz[1], xyz[2]);
            assert!((r - r_o).abs() <= 1e-12 * r_i, "circ outer radius error: {r}");
        }
    }
}

#[test]
fn hostile_params_never_panic() {
    let bad_cases = [
        CrackParams { a: 0.0, ..Default::default() },
        CrackParams { a: -0.01, ..Default::default() },
        CrackParams { a: f64::NAN, ..Default::default() },
        CrackParams { a: 0.022, t: 0.025, ..Default::default() }, // a >= 0.85 * t
        CrackParams { n_sectors: 7, ..Default::default() },       // odd n_sectors
        CrackParams { n_phi: 11, ..Default::default() },          // odd n_phi
        CrackParams { n_rings: 2, ..Default::default() },         // below min
        CrackParams { tube_radius_ratio: 0.5, ..Default::default() },
        CrackParams { template: CrackTemplate::PlateThrough, a: 0.09, width: Some(0.1), ..Default::default() },
        CrackParams { template: CrackTemplate::PipeAxial, r_i: None, length: Some(0.2), ..Default::default() },
    ];
    for p in &bad_cases {
        assert!(generate_crack_mesh(p).is_err(), "expected error for {p:?}");
    }
}

fn fnv1a_hash_mesh(mesh: &CrackMesh) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut h, &(mesh.points.len() as u64).to_le_bytes());
    for p in &mesh.points {
        for &c in p {
            mix(&mut h, &c.to_bits().to_le_bytes());
        }
    }
    mix(&mut h, &(mesh.elements.len() as u64).to_le_bytes());
    for conn in &mesh.elements {
        for &nid in conn {
            mix(&mut h, &nid.to_le_bytes());
        }
    }
    mix(&mut h, &(mesh.sets.node_sets.len() as u64).to_le_bytes());
    for (k, v) in &mesh.sets.node_sets {
        mix(&mut h, k.as_bytes());
        mix(&mut h, &(v.len() as u64).to_le_bytes());
        for &id in v {
            mix(&mut h, &id.to_le_bytes());
        }
    }
    mix(&mut h, &(mesh.sets.element_sets.len() as u64).to_le_bytes());
    for (k, v) in &mesh.sets.element_sets {
        mix(&mut h, k.as_bytes());
        mix(&mut h, &(v.len() as u64).to_le_bytes());
        for &id in v {
            mix(&mut h, &id.to_le_bytes());
        }
    }
    mix(&mut h, &(mesh.sets.face_sets.len() as u64).to_le_bytes());
    for (k, v) in &mesh.sets.face_sets {
        mix(&mut h, k.as_bytes());
        mix(&mut h, &(v.len() as u64).to_le_bytes());
        for &(eid, f) in v {
            mix(&mut h, &eid.to_le_bytes());
            mix(&mut h, &[f]);
        }
    }
    h
}

#[test]
fn legacy_generate_crack_mesh_is_bit_for_bit_preserved() {
    let cases = [
        (
            "plate_surface",
            CrackParams {
                template: CrackTemplate::PlateSurface,
                a: 0.01,
                c: Some(0.025),
                t: 0.025,
                width: Some(0.1),
                height: Some(0.1),
                ..Default::default()
            },
        ),
        (
            "plate_through",
            CrackParams {
                template: CrackTemplate::PlateThrough,
                a: 0.02,
                c: None,
                t: 0.005,
                width: Some(0.1),
                height: Some(0.1),
                ..Default::default()
            },
        ),
        (
            "pipe_axial_id",
            CrackParams {
                template: CrackTemplate::PipeAxial,
                wall_side: WallSide::Id,
                a: 0.01,
                c: Some(0.025),
                t: 0.025,
                r_i: Some(0.2),
                length: Some(0.2),
                width: None,
                height: None,
                ..Default::default()
            },
        ),
        (
            "pipe_axial_od",
            CrackParams {
                template: CrackTemplate::PipeAxial,
                wall_side: WallSide::Od,
                a: 0.012,
                c: Some(0.04),
                t: 0.02,
                r_i: Some(0.4),
                length: Some(0.3),
                width: None,
                height: None,
                ..Default::default()
            },
        ),
        (
            "pipe_circ_id",
            CrackParams {
                template: CrackTemplate::PipeCircumferential,
                wall_side: WallSide::Id,
                a: 0.01,
                c: Some(0.03),
                t: 0.025,
                r_i: Some(0.2),
                length: Some(0.2),
                width: None,
                height: None,
                ..Default::default()
            },
        ),
        (
            "pipe_circ_od",
            CrackParams {
                template: CrackTemplate::PipeCircumferential,
                wall_side: WallSide::Od,
                a: 0.01,
                c: Some(0.03),
                t: 0.025,
                r_i: Some(0.2),
                length: Some(0.2),
                width: None,
                height: None,
                ..Default::default()
            },
        ),
    ];
    let expected = [
        ("plate_surface", 0xa777ce5a9a4922e8_u64, 20999_usize, 4480_usize),
        ("plate_through", 0x1ce12db514606044, 15243, 3200),
        ("pipe_axial_id", 0x699f7cc23492e5bf, 54875, 12400),
        ("pipe_axial_od", 0x4bbcc772cd99be40, 54875, 12400),
        ("pipe_circ_id", 0xcdc2bdb599030cf9, 25511, 5440),
        ("pipe_circ_od", 0x7acc1d7d7b470e0f, 25511, 5440),
    ];
    for ((name, p), (exp_name, exp_hash, exp_pts, exp_elems)) in cases.iter().zip(expected.iter()) {
        assert_eq!(name, exp_name);
        let m = generate_crack_mesh(p).unwrap();
        let hash = fnv1a_hash_mesh(&m);
        assert_eq!(hash, *exp_hash, "legacy hash drifted for {name}");
        assert_eq!(m.points.len(), *exp_pts);
        assert_eq!(m.elements.len(), *exp_elems);
    }
}

#[test]
fn uniform_plate_surface_refinement_and_invariants() {
    let t = 0.0254;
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

    let mut r_one_third_ref: Option<f64> = None;
    let mut r_one_ref: Option<f64> = None;

    for (k, expected_elems) in [(2usize, 1_072usize), (3, 3_618), (4, 8_576)] {
        let u = generate_uniform_crack_mesh(&params, k).unwrap();
        assert_eq!(u.refinement_level, k);
        assert_eq!(u.mesh.elements.len(), expected_elems);
        assert_eq!(u.mesh.summary.estimated_elements, expected_elems);
        assert!(!u.mesh.summary.curvature_clamped);
        assert_eq!(u.ring_outer_radii.len(), 3 * k);
        assert!(u.ring_outer_radii.windows(2).all(|w| w[1] > w[0]));

        let r_third = u.ring_outer_radii[k - 1];
        let r_outer = u.ring_outer_radii[3 * k - 1];
        assert!((r_outer - 0.792 * u.mesh.summary.r_box).abs() <= 1e-15);
        if let Some(prev) = r_one_third_ref {
            assert!((r_third - prev).abs() <= 1e-15, "r(1/3) drifted at k={k}: {r_third} vs {prev}");
        } else {
            r_one_third_ref = Some(r_third);
        }
        if let Some(prev) = r_one_ref {
            assert!((r_outer - prev).abs() <= 1e-15, "r(1.0) drifted at k={k}: {r_outer} vs {prev}");
        } else {
            r_one_ref = Some(r_outer);
        }

        check_mesh_invariants(&u.mesh, false, 3 * k, 4 * k, CrackTemplate::PlateSurface);

        // Guaranteed unconstrained crack-mouth corner node [0, 0, 0].
        let origin_nid = u
            .mesh
            .points
            .iter()
            .position(|&p| p[0].abs() < 1e-14 && p[1].abs() < 1e-14 && p[2].abs() < 1e-14)
            .expect("missing crack-mouth corner node [0, 0, 0]") as u32;
        assert!(!u.mesh.sets.node_sets["sym_crack_plane"].contains(&origin_nid));
        assert!(u.mesh.sets.node_sets["sym_midplane"].contains(&origin_nid));
    }

    // Hostile-input rejections.
    assert!(matches!(generate_uniform_crack_mesh(&params, 0), Err(Error::Invalid(_))));
    assert!(matches!(generate_uniform_crack_mesh(&params, 1), Err(Error::Invalid(_))));
    assert!(matches!(generate_uniform_crack_mesh(&params, 200), Err(Error::Limit(_))));
    for bad_tpl in [CrackTemplate::PlateThrough, CrackTemplate::PipeAxial, CrackTemplate::PipeCircumferential] {
        let bad = CrackParams { template: bad_tpl, ..params.clone() };
        assert!(matches!(generate_uniform_crack_mesh(&bad, 2), Err(Error::Invalid(_))));
    }
}
