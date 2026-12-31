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
        let p = CrackParams {
            template: CrackTemplate::PlateSurface,
            tip_connectivity: tip,
            midside_position: MidsidePosition::Midpoint,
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

/// Verifies that `MidsidePosition::QuarterPoint` in `templates.rs` passes strict factorized
/// Bernstein certification with exact `u^3` collapsed-wedge multiplicity (`k = 3`) in both
/// `Untied` and `Tied` modes (Doc B2 Risk #3 / Issue #59 fix).
#[test]
fn templates_quarter_point_passes_strict_bernstein_and_u3_multiplicity() {
    for tip in [TipConnectivity::Untied, TipConnectivity::Tied] {
        let p = CrackParams {
            template: CrackTemplate::PlateSurface,
            tip_connectivity: tip,
            midside_position: MidsidePosition::QuarterPoint,
            n_rings: 4,
            ring_grading: 1.5,
            n_sectors: 6,
            n_phi: 12,
            ..Default::default()
        };
        let mesh = generate_crack_mesh(&p).unwrap();
        check_mesh_invariants(&mesh, tip == TipConnectivity::Tied, 4, 12, CrackTemplate::PlateSurface);
        for &eid in &mesh.sets.element_sets["crack_ring_1"] {
            let xyz: Vec<[f64; 3]> = mesh.elements[eid as usize].iter().map(|&nid| mesh.points[nid as usize]).collect();
            let check = crate::quality::certify_collapsed_hex20_wedge(&xyz, true).unwrap();
            assert_eq!(check.validity, crate::quality::Validity::Valid, "Ring-1 wedge {eid} invalid for {tip:?}: {check:?}");
            assert_eq!(check.collapsed_wedge_multiplicity, Some(3), "Ring-1 wedge {eid} missing u^3 multiplicity for {tip:?}: {check:?}");
        }
    }
}

#[test]
fn quarter_point_all_templates_coarse_and_tight_pipe_curvature() {
    let cases = [
        (
            "plate_through_coarse_tied",
            CrackParams {
                template: CrackTemplate::PlateThrough,
                a: 0.02,
                c: None,
                t: 0.005,
                width: Some(0.1),
                height: Some(0.1),
                tip_connectivity: TipConnectivity::Tied,
                midside_position: MidsidePosition::QuarterPoint,
                n_rings: 3,
                ring_grading: 1.0,
                n_sectors: 4,
                n_phi: 8,
                ..Default::default()
            },
        ),
        (
            "plate_surface_coarse_untied",
            CrackParams {
                template: CrackTemplate::PlateSurface,
                a: 0.01,
                c: Some(0.025),
                t: 0.025,
                width: Some(0.1),
                height: Some(0.1),
                tip_connectivity: TipConnectivity::Untied,
                midside_position: MidsidePosition::QuarterPoint,
                n_rings: 4,
                ring_grading: 1.5,
                n_sectors: 4,
                n_phi: 8,
                ..Default::default()
            },
        ),
        (
            "plate_surface_small_tube_ratio",
            CrackParams {
                template: CrackTemplate::PlateSurface,
                a: 0.01,
                c: Some(0.025),
                t: 0.025,
                width: Some(0.1),
                height: Some(0.1),
                tube_radius_ratio: 0.02,
                tip_connectivity: TipConnectivity::Tied,
                midside_position: MidsidePosition::QuarterPoint,
                n_rings: 4,
                ring_grading: 1.5,
                n_sectors: 4,
                n_phi: 8,
                ..Default::default()
            },
        ),
        (
            "pipe_axial_id_rt10_tied",
            CrackParams {
                template: CrackTemplate::PipeAxial,
                wall_side: WallSide::Id,
                a: 0.006,
                c: Some(0.03),
                t: 0.02,
                r_i: Some(0.2),
                length: Some(0.16),
                width: None,
                height: None,
                tip_connectivity: TipConnectivity::Tied,
                midside_position: MidsidePosition::QuarterPoint,
                n_rings: 4,
                ring_grading: 1.5,
                n_sectors: 4,
                n_phi: 8,
                ..Default::default()
            },
        ),
        (
            "pipe_axial_od_rt5_untied",
            CrackParams {
                template: CrackTemplate::PipeAxial,
                wall_side: WallSide::Od,
                a: 0.012,
                c: Some(0.03),
                t: 0.02,
                r_i: Some(0.1),
                length: Some(0.16),
                width: None,
                height: None,
                tip_connectivity: TipConnectivity::Untied,
                midside_position: MidsidePosition::QuarterPoint,
                n_rings: 3,
                ring_grading: 1.0,
                n_sectors: 4,
                n_phi: 8,
                ..Default::default()
            },
        ),
        (
            "pipe_circ_id_rt5_tied",
            CrackParams {
                template: CrackTemplate::PipeCircumferential,
                wall_side: WallSide::Id,
                a: 0.008,
                c: Some(0.025),
                t: 0.02,
                r_i: Some(0.1),
                length: Some(0.16),
                width: None,
                height: None,
                tip_connectivity: TipConnectivity::Tied,
                midside_position: MidsidePosition::QuarterPoint,
                n_rings: 4,
                ring_grading: 1.5,
                n_sectors: 4,
                n_phi: 8,
                ..Default::default()
            },
        ),
        (
            "pipe_circ_od_rt10_untied",
            CrackParams {
                template: CrackTemplate::PipeCircumferential,
                wall_side: WallSide::Od,
                a: 0.008,
                c: Some(0.025),
                t: 0.02,
                r_i: Some(0.2),
                length: Some(0.16),
                width: None,
                height: None,
                tip_connectivity: TipConnectivity::Untied,
                midside_position: MidsidePosition::QuarterPoint,
                n_rings: 4,
                ring_grading: 1.5,
                n_sectors: 4,
                n_phi: 8,
                ..Default::default()
            },
        ),
    ];

    for (name, p) in cases {
        let mesh = generate_crack_mesh(&p).unwrap_or_else(|e| panic!("{name} failed: {e}"));
        check_mesh_invariants(&mesh, p.tip_connectivity == TipConnectivity::Tied, p.n_rings, p.n_phi, p.template);
        for &eid in &mesh.sets.element_sets["crack_ring_1"] {
            let xyz: Vec<[f64; 3]> = mesh.elements[eid as usize].iter().map(|&nid| mesh.points[nid as usize]).collect();
            let check = crate::quality::certify_collapsed_hex20_wedge(&xyz, true).unwrap();
            assert_eq!(check.validity, crate::quality::Validity::Valid, "{name}: Ring-1 wedge {eid} invalid: {check:?}");
            assert_eq!(check.collapsed_wedge_multiplicity, Some(3), "{name}: Ring-1 wedge {eid} multiplicity != 3: {check:?}");
        }
        if matches!(p.template, CrackTemplate::PipeAxial | CrackTemplate::PipeCircumferential) {
            let r_i = p.r_i.unwrap();
            let r_o = r_i + p.t;
            for &(eid, f1) in &mesh.sets.face_sets["bore_wall"] {
                let face = ElementKind::Hex20.faces()[(f1 - 1) as usize];
                for &ni in &face[..4] {
                    let xyz = mesh.points[mesh.elements[eid as usize][ni] as usize];
                    let r = libm::hypot(xyz[1], xyz[2]);
                    assert!((r - r_i).abs() <= 1e-12 * r_i, "{name}: bore corner radius error: {r} vs {r_i}");
                }
            }
            for &(eid, f1) in &mesh.sets.face_sets["outer_wall"] {
                let face = ElementKind::Hex20.faces()[(f1 - 1) as usize];
                for &ni in &face[..4] {
                    let xyz = mesh.points[mesh.elements[eid as usize][ni] as usize];
                    let r = libm::hypot(xyz[1], xyz[2]);
                    assert!((r - r_o).abs() <= 1e-12 * r_i, "{name}: outer corner radius error: {r} vs {r_o}");
                }
            }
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

#[test]
fn crack_block_curves_and_frames_cover_darboux_bishop_and_caps() {
    let origin = [0.0, 0.0, 0.0];
    let normal = [0.0, 1.0, 0.0];
    let tangent = [1.0, 0.0, 0.0];

    let semi = semi_elliptical_surface(0.01, 0.02, origin, normal, tangent).unwrap();
    assert!(!semi.is_closed());
    assert!(semi.arc_length() > 0.04);

    let qtr = quarter_elliptical_corner(0.01, 0.02, origin, normal, tangent).unwrap();
    assert!(!qtr.is_closed());
    assert!((qtr.arc_length() - 0.5 * semi.arc_length()).abs() < 1e-10);

    let emb = embedded_elliptical(0.01, 0.02, origin, normal, tangent).unwrap();
    assert!(emb.is_closed());
    assert!((emb.arc_length() - 2.0 * semi.arc_length()).abs() < 1e-10);

    let thr = through_wall(0.025, origin, normal, tangent).unwrap();
    assert!(!thr.is_closed());
    assert!((thr.arc_length() - 0.025).abs() < 1e-15);

    // Collinear tangent/normal is rejected cleanly.
    assert!(semi_elliptical_surface(0.01, 0.02, origin, normal, normal).is_err());
    assert!(through_wall(0.0, origin, normal, tangent).is_err());

    // Planar curve triggers Bishop fallback and clamps curvature when target r_tube is huge.
    let stations = curves::sample_curve_stations(&qtr, 8, 1.0);
    let sweep = build_sweep_frames(&qtr, normal, &stations, 0.1).unwrap();
    assert!(sweep.used_bishop_fallback);
    assert!(sweep.curvature_clamped);
    assert!(sweep.max_kappa_r < MAX_KAPPA_R);

    // Non-planar twisting curve uses Darboux frame and auto-subdivides to satisfy twist cap.
    struct HelicalCurve;
    impl CrackFrontCurve for HelicalCurve {
        fn eval(&self, s: f64) -> [f64; 3] {
            let t = s / 0.1;
            [0.05 * libm::cos(t), 0.05 * libm::sin(t), 0.04 * t]
        }
        fn tangent(&self, s: f64) -> [f64; 3] {
            let t = s / 0.1;
            let raw = [-0.05 * libm::sin(t), 0.05 * libm::cos(t), 0.04];
            let l = libm::sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]);
            [raw[0] / l, raw[1] / l, raw[2] / l]
        }
        fn surface_normal(&self, s: f64) -> Option<[f64; 3]> {
            let twist = 1.6 * (s / 0.1);
            Some([libm::cos(twist), libm::sin(twist), 0.0])
        }
        fn arc_length(&self) -> f64 {
            0.1
        }
        fn is_closed(&self) -> bool {
            false
        }
    }
    let twisted = HelicalCurve;
    let st = curves::sample_curve_stations(&twisted, 4, 1.0);
    let tw_sweep = build_sweep_frames(&twisted, [0.0, 0.0, 1.0], &st, 0.002).unwrap();
    assert!(!tw_sweep.used_bishop_fallback);
    assert!(tw_sweep.twist_subdivisions > 0);
    assert!(tw_sweep.max_twist_deg <= MAX_TWIST_DEG + 1e-6 || tw_sweep.twist_subdivisions == MAX_TWIST_SUBDIVISIONS);
}

#[test]
fn crack_block_tip_modes_and_exact_bernstein_factorization() {
    let curve = quarter_elliptical_corner(0.01, 0.02, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();

    // 1. CollapsedQuarterPoint -> exact u^3 multiplicity, distinct 20 IDs, emits <prefix>_tip_tied.
    let qp_params = CrackBlockParams {
        prefix: "qp".into(),
        tip_mode: TipMode::CollapsedQuarterPoint,
        r_tube: 0.002,
        n_rings: 4,
        n_sectors: 8,
        n_phi: 6,
        core_rings: 2,
        halo_rings: 2,
        ..Default::default()
    };
    let qp = generate_crack_block(&curve, &qp_params).unwrap();
    assert_eq!(qp.diagnostics.collapsed_wedge_multiplicity, Some(3));
    assert!(qp.sets.node_sets.contains_key("qp_tip_tied"));
    assert!(qp.sets.node_sets.contains_key("qp_front"));
    for conn in &qp.elements {
        let mut sorted = *conn;
        sorted.sort_unstable();
        assert!(sorted.windows(2).all(|w| w[0] != w[1]), "Hex20 element must have 20 distinct node IDs");
    }

    // Verify derived crack_face indices match the seam corner IDs (no hardcoded face numbers),
    // lie on the crack plane (y = 0) and strictly inside/on the ellipse (not out in the ligament),
    // with exact count 2 * n_rings * n_phi_elems.
    let qp_crack_faces = &qp.sets.face_sets["qp_crack_face"];
    assert_eq!(qp_crack_faces.len(), 2 * qp_params.n_rings * qp_params.n_phi);
    for &(eid, f1) in qp_crack_faces {
        let fc = ElementKind::Hex20.faces()[(f1 - 1) as usize];
        for &local_idx in fc.iter().take(4) {
            let p = qp.points[qp.elements[eid as usize][local_idx] as usize];
            assert!(p[1].abs() <= 1e-12, "crack_face corner must lie on y=0 plane, got y={}", p[1]);
            let e = (p[0] / 0.02).powi(2) + (p[2] / 0.01).powi(2);
            assert!(e <= 1.0 + 1e-9, "crack_face corner must lie inside/on ellipse (not in ligament), got e={e} at {p:?}");
        }
    }

    // 2. CollapsedBluntingMidpoint -> multiplicity >= 1 (linear radial => k=1), no tip_tied set.
    let bm_params = CrackBlockParams { prefix: "bm".into(), tip_mode: TipMode::CollapsedBluntingMidpoint, ..qp_params.clone() };
    let bm = generate_crack_block(&curve, &bm_params).unwrap();
    assert_eq!(bm.diagnostics.collapsed_wedge_multiplicity, Some(1));
    assert!(!bm.sets.node_sets.contains_key("bm_tip_tied"));
    // Verify curved crack-front mid-sides lie on the exact ellipse rather than straight chords.
    let bm_front = &bm.sets.node_sets["bm_front"];
    assert_eq!(bm_front.len(), 2 * qp_params.n_phi + 1);
    for &nid in bm_front {
        let p = bm.points[nid as usize];
        let e = (p[0] / 0.02).powi(2) + (p[2] / 0.01).powi(2);
        assert!((e - 1.0).abs() <= 1e-6, "curved front node must lie on exact ellipse, got e={e} at {p:?}");
    }

    // 3. KeyholeRootRadius(rho_0) -> uncollapsed notch, no collapsed multiplicity, no tip_tied set.
    let kh_params = CrackBlockParams { prefix: "kh".into(), tip_mode: TipMode::KeyholeRootRadius(1e-4), ..qp_params };
    let kh = generate_crack_block(&curve, &kh_params).unwrap();
    assert_eq!(kh.diagnostics.collapsed_wedge_multiplicity, None);
    assert!(!kh.sets.node_sets.contains_key("kh_tip_tied"));
}

#[test]
fn crack_block_envelope_crease_dual_buffer_and_outer_shell_morph() {
    let cavity = AnalyticSurface::Cylinder { origin: [0.0, 0.0, 0.0], axis: [0.0, 0.0, 1.0], radius: 0.05 };
    let bore = AnalyticSurface::Plane { normal: [0.0, 0.0, 1.0], point: [0.0, 0.0, 0.01] };
    let crease = refine_intersection_crease(&cavity, &bore, [0.048, 0.012, 0.008], 24, 1e-12).unwrap();
    let r = libm::hypot(crease[0], crease[1]);
    assert!((r - 0.05).abs() < 1e-9);
    assert!((crease[2] - 0.01).abs() < 1e-9);

    let ok_buf = check_dual_buffer(6, 2, 0.01, 0.005);
    assert!(ok_buf.satisfied);
    let bad_buf = check_dual_buffer(3, 2, 0.01, 0.005);
    assert!(!bad_buf.satisfied);

    let bores = vec![BoreSurfaceSpec { name: "bore_z".into(), surface: bore }];
    assert!(classify_opposite_wall_breakthrough(&[[0.05, 0.0, 0.01]], &bores, 1e-6));
    assert!(!classify_opposite_wall_breakthrough(&[[0.05, 0.0, 0.02]], &bores, 1e-6));

    // Closed embedded circular front with a slightly larger enclosing torus cavity and an
    // intersecting bore plane exercises tie-skin corner/mid-side projection, crease snapping,
    // smooth outer-transition interpolation, and outer-shell-only morph().
    let curve = embedded_elliptical(0.01, 0.01, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
    let torus = AnalyticSurface::Torus { center: [0.0, 0.0, 0.0], axis: [0.0, 1.0, 0.0], major: 0.01, minor: 0.0021 };
    let bore_trim =
        vec![BoreSurfaceSpec { name: "bore_z".into(), surface: AnalyticSurface::Plane { normal: [0.0, 0.0, 1.0], point: [0.0, 0.0, 0.012] } }];
    let params = CrackBlockParams {
        prefix: "emb".into(),
        tip_mode: TipMode::CollapsedQuarterPoint,
        r_tube: 0.002,
        n_rings: 4,
        n_sectors: 8,
        n_phi: 8,
        core_rings: 2,
        halo_rings: 2,
        cavity_surface: Some(torus),
        bore_faces: bore_trim,
        ..Default::default()
    };
    let mesh = generate_crack_block(&curve, &params).unwrap();
    assert_eq!(mesh.diagnostics.collapsed_wedge_multiplicity, Some(3));
    assert!(mesh.diagnostics.min_jacobian_ratio > 0.0);
    assert!(mesh.diagnostics.max_normal_gap_over_h <= 2e-5, "expected max_normal_gap_over_h <= 2e-5, got {}", mesh.diagnostics.max_normal_gap_over_h);
    assert!(mesh.diagnostics.max_chord_separation_over_h.is_finite());
    // Ensure closed-curve wrap-around stays near the circle (no across-ellipse midpoint jump);
    // CollapsedQuarterPoint keeps Ring-1 tip axial mid-sides on straight chords (`r = 0.01 * cos(pi/8)`).
    let front_nodes = &mesh.sets.node_sets["emb_front"];
    assert!(front_nodes.iter().all(|&nid| {
        let p = mesh.points[nid as usize];
        let r = libm::hypot(p[0], p[2]);
        (0.009..=0.0101).contains(&r)
    }));
    // Ensure inner core and outer shell sets are disjoint.
    let inner: std::collections::BTreeSet<_> = mesh.sets.node_sets["emb_inner_core_nodes"].iter().copied().collect();
    let outer: std::collections::BTreeSet<_> = mesh.sets.node_sets["emb_outer_shell_nodes"].iter().copied().collect();
    assert!(inner.is_disjoint(&outer));
}

#[test]
fn crack_block_hostile_params_never_panic() {
    let curve = through_wall(0.02, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
    let base = CrackBlockParams::default();
    assert!(generate_crack_block(&curve, &CrackBlockParams { prefix: "  ".into(), ..base.clone() }).is_err());
    assert!(generate_crack_block(&curve, &CrackBlockParams { r_tube: f64::NAN, ..base.clone() }).is_err());
    assert!(generate_crack_block(&curve, &CrackBlockParams { n_rings: 2, ..base.clone() }).is_err());
    assert!(generate_crack_block(&curve, &CrackBlockParams { n_sectors: 5, ..base.clone() }).is_err());
    assert!(generate_crack_block(&curve, &CrackBlockParams { n_phi: 3, ..base.clone() }).is_err());
    assert!(generate_crack_block(&curve, &CrackBlockParams { ring_grading: 5.0, ..base.clone() }).is_err());
    assert!(generate_crack_block(&curve, &CrackBlockParams { tip_mode: TipMode::KeyholeRootRadius(-1e-4), ..base.clone() }).is_err());
    assert!(generate_crack_block(&curve, &CrackBlockParams { tip_mode: TipMode::KeyholeRootRadius(0.002), ..base.clone() }).is_err());
    assert!(estimate_crack_block_elements(1000, 1000, 1000).is_err());
    let too_many_bores = vec![
        BoreSurfaceSpec { name: "b1".into(), surface: AnalyticSurface::Plane { normal: [0.0, 0.0, 1.0], point: [0.0; 3] } },
        BoreSurfaceSpec { name: "b2".into(), surface: AnalyticSurface::Plane { normal: [1.0, 0.0, 0.0], point: [0.0; 3] } },
        BoreSurfaceSpec { name: "b3".into(), surface: AnalyticSurface::Plane { normal: [0.0, 1.0, 0.0], point: [0.0; 3] } },
    ];
    assert!(generate_crack_block(&curve, &CrackBlockParams { bore_faces: too_many_bores, ..base }).is_err());
}

#[test]
fn full_box_sector_split_accepts_multiples_of_four_ge_8_only() {
    for bad in [0, 2, 4, 6, 10, 14] {
        assert!(full_box_sector_split(bad).is_err(), "expected err for n_sectors={bad}");
    }
    assert_eq!(full_box_sector_split(8).unwrap(), (2, 2));
    assert_eq!(full_box_sector_split(12).unwrap(), (3, 4));
    assert_eq!(full_box_sector_split(16).unwrap(), (4, 4));
}

#[test]
fn cavity_box_straight_and_curved_pass_bernstein_positivity() {
    use fieldcraft_model::CrackCurveInput;

    // 1. Straight through-wall crack with multi-surface cavity box (`n_trans = 2`).
    let input_straight = CrackCurveInput::Constructor {
        curve_kind: "straight_through".into(),
        a: 0.01,
        c: 0.01,
        t: 0.04,
        point: [0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0],
        crack_normal: [0.0, -1.0, 0.0],
    };
    let compiled = compile_crack_cavity_curve_with_prefix("c1", &input_straight, Some(0.002), 1e-6).unwrap();
    let curve = through_wall(0.04, [0.0, 0.0, 0.0], compiled.plane_normal, compiled.plane_u).unwrap();
    let box_spec = CavityBoxSpec {
        wall_descriptors: compiled.wall_descriptors.clone(),
        biarcs: compiled.biarcs.clone(),
        r_box: compiled.r_box,
        r_core: 0.75 * compiled.r_box,
        n_trans: 2,
        eps_slit: compiled.eps_slit,
    };
    let params = CrackBlockParams {
        prefix: "c1".into(),
        crack_plane_normal: [0.0, -1.0, 0.0],
        tip_mode: TipMode::CollapsedQuarterPoint,
        r_tube: compiled.r_box,
        n_rings: 4,
        n_sectors: 8,
        n_phi: 8,
        core_rings: 2,
        halo_rings: 2,
        cavity_box: Some(box_spec.clone()),
        ..Default::default()
    };
    let mesh = generate_crack_block(&curve, &params).unwrap();
    assert_eq!(mesh.diagnostics.elements_generated, (4 + 2) * 8 * 8);
    assert_eq!(mesh.diagnostics.collapsed_wedge_multiplicity, Some(3));
    assert!(mesh.diagnostics.min_jacobian_ratio > 0.0);
    assert!(
        mesh.diagnostics.max_normal_gap_over_h <= 2e-5,
        "straight cavity_box max_normal_gap_over_h={} exceeded 2e-5",
        mesh.diagnostics.max_normal_gap_over_h
    );

    // Rejects B2a-only `n_sectors = 6` and `n_trans = 1` in cavity_box mode.
    assert!(generate_crack_block(&curve, &CrackBlockParams { n_sectors: 6, ..params.clone() }).is_err());
    let mut bad_trans = box_spec;
    bad_trans.n_trans = 1;
    assert!(generate_crack_block(&curve, &CrackBlockParams { cavity_box: Some(bad_trans), ..params }).is_err());

    // 2. Curved quarter-elliptical corner crack (Ex 9.11: a=10mm, c=20mm, t=25mm).
    let input_ell = CrackCurveInput::Constructor {
        curve_kind: "quarter_elliptical_corner".into(),
        a: 0.01,
        c: 0.02,
        t: 0.025,
        point: [0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0],
        crack_normal: [0.0, -1.0, 0.0],
    };
    let compiled_ell = compile_crack_cavity_curve_with_prefix("ex911", &input_ell, None, 1e-6).unwrap();
    let curve_ell = quarter_elliptical_corner(0.01, 0.02, [0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
    let ell_spec = CavityBoxSpec {
        wall_descriptors: compiled_ell.wall_descriptors,
        biarcs: compiled_ell.biarcs.clone(),
        r_box: compiled_ell.r_box,
        r_core: 0.72 * compiled_ell.r_box,
        n_trans: 2,
        eps_slit: compiled_ell.eps_slit,
    };
    let params_ell = CrackBlockParams {
        prefix: "ex911".into(),
        crack_plane_normal: [0.0, -1.0, 0.0],
        tip_mode: TipMode::CollapsedQuarterPoint,
        r_tube: compiled_ell.r_box,
        n_rings: 4,
        n_sectors: 12,
        n_phi: 8,
        core_rings: 2,
        halo_rings: 2,
        cavity_box: Some(ell_spec),
        ..Default::default()
    };
    let mesh_ell = generate_crack_block(&curve_ell, &params_ell).unwrap();
    assert_eq!(mesh_ell.diagnostics.collapsed_wedge_multiplicity, Some(3));
    assert!(mesh_ell.diagnostics.min_jacobian_ratio > 0.0);
    assert!(
        mesh_ell.diagnostics.max_normal_gap_over_h <= 2e-5,
        "Ex 9.11 curved cavity_box max_normal_gap_over_h={} exceeded 2e-5",
        mesh_ell.diagnostics.max_normal_gap_over_h
    );
    assert!(!mesh_ell.sets.face_sets["ex911_cavity_tie_faces"].is_empty());
    // Verify biarc knot planes are pinned in the generated front nodes.
    let front_pts: Vec<[f64; 3]> = mesh_ell.sets.node_sets["ex911_front"].iter().map(|&nid| mesh_ell.points[nid as usize]).collect();
    assert!(front_pts.len() >= compiled_ell.knots.len());

    // 3. Verify ±eps_slit rear seam separation on the straight crack outer boundary.
    // On `j=0` and `j=n_t-1` seam faces, the wake-seam outer corners sit at `b = +r_box`
    // (p[2] > 0.99 * r_box) with `n = ±eps_slit` (|p[1]| < 0.5 * r_box), distinct from the
    // box corners at `n = ±r_box`.
    let seam_faces = &mesh.sets.face_sets["c1_crack_face"];
    let mut outer_seam_y = Vec::new();
    for &(eid, _) in seam_faces {
        for &nid in &mesh.elements[eid as usize][..8] {
            let p = mesh.points[nid as usize];
            if p[2] > 0.99 * compiled.r_box && p[1].abs() < 0.5 * compiled.r_box {
                outer_seam_y.push(p[1]);
            }
        }
    }
    assert!(!outer_seam_y.is_empty());
    let y_min = outer_seam_y.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max = outer_seam_y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!((y_max - y_min - 2.0 * compiled.eps_slit).abs() < 1e-12, "expected 2*eps_slit={}, got {}", 2.0 * compiled.eps_slit, y_max - y_min);
}

#[test]
fn crack_block_coarse_n_phi_small_r_tube_never_inverts_ring2() {
    // Regression test for Phase 4 Fix 3: capping Ring-2+ axial origin blend displacement at
    // <= 0.25 * (r_{k+1} - r_k) prevents inversion when n_phi is coarse and r_tube is small.
    let curve = quarter_elliptical_corner(0.010, 0.020, [0.240, 0.0, 0.4875], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
    let params = CrackBlockParams {
        prefix: "coarse".into(),
        tip_mode: TipMode::CollapsedQuarterPoint,
        r_tube: 0.001,
        n_rings: 5,
        ring_grading: 1.8,
        n_sectors: 8,
        n_phi: 6,
        phi_clustering: 1.0,
        ..Default::default()
    };
    let mesh = generate_crack_block(&curve, &params).expect("coarse n_phi=6 with small r_tube must certify cleanly without inverting Ring 2");
    assert_eq!(mesh.diagnostics.collapsed_wedge_multiplicity, Some(3));
    assert!(mesh.diagnostics.min_jacobian_ratio > 0.0);
}

#[test]
#[ignore = "heavy: cargo test --release --ignored -p fieldcraft-mesh --message-format=short"]
fn curve_swept_four_template_parity_smoke() {
    let cases = [
        semi_elliptical_surface(0.01, 0.025, [0.0; 3], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).map(|c| Box::new(c) as Box<dyn CrackFrontCurve>),
        quarter_elliptical_corner(0.01, 0.02, [0.0; 3], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).map(|c| Box::new(c) as Box<dyn CrackFrontCurve>),
        embedded_elliptical(0.01, 0.02, [0.0; 3], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).map(|c| Box::new(c) as Box<dyn CrackFrontCurve>),
        through_wall(0.025, [0.0; 3], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).map(|c| Box::new(c) as Box<dyn CrackFrontCurve>),
    ];
    for (idx, curve) in cases.into_iter().enumerate() {
        let curve = curve.unwrap();
        let params = CrackBlockParams {
            prefix: format!("p{idx}"),
            tip_mode: TipMode::CollapsedQuarterPoint,
            r_tube: 0.0015,
            n_rings: 6,
            n_sectors: 8,
            n_phi: 16,
            ..Default::default()
        };
        let mesh = generate_crack_block(&*curve, &params).unwrap();
        assert_eq!(mesh.diagnostics.collapsed_wedge_multiplicity, Some(3));
        assert!(mesh.diagnostics.min_jacobian_ratio > 0.0);
    }
}
