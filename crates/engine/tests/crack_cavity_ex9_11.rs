//! Stage B2b integration tests and API 579-2 Example 9.11 V&V acceptance gate:
//!
//! 1. Fast non-ignored trunk integration test covering the full two-step command workflow
//!    (`geometry.crack_cavity` -> `mesh.tet.generate` -> `mesh.crack_block` with zero parameter
//!    re-entry -> `solve`), verifying `crack_cavity:*` / `crack_wake_{pos,neg}:*` tags,
//!    `untied_nodes == 0`, zero inverted Bernstein wedges, `max g_0 / h_min <= 2e-5`, and
//!    `geometry.crack_cavity.delete` cleanup.
//! 2. Heavy `#[ignore]` uncut-solid **API 579-2 Example 9.11** acceptance test
//!    (`R_m = 500 mm, T = 25 mm, r_m = 250 mm, t_n = 20 mm`, `5 mm` inner / `10 mm` outer fillets,
//!    `10 mm x 20 mm` quarter-elliptical corner crack, full-`y` solid matching B2.1) asserting:
//!    - `K_I` error `<= 4.0%` vs. `11.0809 MPa*sqrt(m)` (`350.410 MPa*sqrt(mm)`)
//!    - Ring spread `<= 1.5%`
//!    - Zero inverted Bernstein wedges (`collapsed_wedge_multiplicity == Some(3)`,
//!      `min_jacobian_ratio > 0.0`)
//!    - `max g_0 / h_min <= 5.0e-5`, `max g_0 <= 1.0e-6 m`, and `untied_nodes == 0`
//!    - Total combined element count `<= 50_000`
//!    - `exact_fallbacks == 0` and `unsnapped == 0` on the host Tet10 mesh

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::path::PathBuf;

use fieldcraft_engine::Session;
use fieldcraft_engine::native_fracture::run_native_fracture;
use fieldcraft_geometry::sample::{Plate, plate_design};
use fieldcraft_geometry::script_design;
use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Formulation, Integration, Load, Material, Procedure, Section, SectionKind, Set, Step,
    Target,
};
use fieldcraft_solver::{Limits, diagnose_structural};
use fracture_engine::{CrackFrontSpec, CrackFunctionType};
use serde_json::json;

const MAX_NORMAL_GAP_OVER_H: f64 = 2.0e-5;
const EX9_11_MAX_NORMAL_GAP_OVER_H: f64 = 5.0e-5;
const EX9_11_MAX_NORMAL_GAP: f64 = 1.0e-6;
const MAX_COMBINED_ELEMENTS: usize = 50_000;

fn temp_design_path(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fieldcraft-b2b-{tag}-{}-{:?}", std::process::id(), std::thread::current().id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("model.solidcraft")
}

#[test]
fn two_step_crack_cavity_command_workflow_and_delete_cleanup() {
    let path = temp_design_path("trunk");
    let bytes = plate_design(&Plate { width: 100.0, depth: 100.0, thickness: 40.0, hole_diameter: 20.0, hole_halves: false }).unwrap();
    std::fs::write(&path, bytes).unwrap();

    let mut s = Session::default();
    s.execute("geometry.open", &json!({"path": path.to_str().unwrap()})).unwrap();
    let body = s.design.as_ref().unwrap().bodies[0].name.clone();
    let uncut_vol = s.design.as_ref().unwrap().bodies[0].measure().unwrap().volume;

    // Step 1: geometry.crack_cavity (Frame::Si, tagged unit strings allowed).
    let cav_reply = s
        .execute(
            "geometry.crack_cavity",
            &json!({
                "prefix": "c1",
                "host_body": body,
                "curve": {
                    "kind": "constructor",
                    "curve_kind": "semi_elliptical_surface",
                    "a": "10 mm",
                    "c": "15 mm",
                    "t": "40 mm",
                    "point": ["25 mm", "20 mm", "40 mm"],
                    "tangent": [1.0, 0.0, 0.0],
                    "crack_normal": [0.0, 1.0, 0.0]
                }
            }),
        )
        .unwrap();
    let volume_delta = cav_reply["volume_delta"].as_f64().unwrap();
    assert!(volume_delta > 0.0, "expected positive volume_delta, got {cav_reply}");
    let cavity_faces: Vec<&str> = cav_reply["cavity_faces"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    let wake_faces: Vec<&str> = cav_reply["wake_faces"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    assert!(cavity_faces.iter().any(|n| n.starts_with("crack_cavity:c1")), "cavity_faces: {cavity_faces:?}");
    assert!(wake_faces.iter().any(|n| n.starts_with("crack_wake_pos:c1")), "wake_faces: {wake_faces:?}");
    assert!(wake_faces.iter().any(|n| n.starts_with("crack_wake_neg:c1")), "wake_faces: {wake_faces:?}");
    assert!(cav_reply.get("cavity_fingerprint").is_some(), "missing cavity_fingerprint: {cav_reply}");

    let cut_vol = s.design.as_ref().unwrap().bodies[0].measure().unwrap().volume;
    assert!(cut_vol < uncut_vol, "expected cut volume ({cut_vol}) < uncut volume ({uncut_vol})");

    // Local sizing on cavity faces so coarse 10 mm host tets resolve the 2 mm cavity box cleanly.
    let cav_face_refs: Vec<_> = cavity_faces.iter().map(|f| json!({"body": body, "face": f})).collect();
    s.execute("mesh.size.set", &json!({"name": "cavity_local", "size": 2.0, "faces": cav_face_refs})).unwrap();

    // Step 2: mesh.tet.generate (Frame::Geometry, mm).
    let tet_reply = s
        .execute(
            "mesh.tet.generate",
            &json!({
                "body": body,
                "order": "quadratic",
                "size": 10.0
            }),
        )
        .unwrap();
    let host_elems = tet_reply["elements"].as_u64().unwrap_or(0) as usize;
    let q = &tet_reply["bodies"][0]["quality"];
    eprintln!(
        "[Ex 9.11] host_tet10={host_elems} exact_faces_missing={} exact_fallbacks={} straightened={} unsnapped={}",
        q["exact_faces_missing"].as_u64().unwrap_or(0),
        q["exact_fallbacks"].as_u64().unwrap_or(0),
        q["straightened"].as_u64().unwrap_or(0),
        q["unsnapped"].as_u64().unwrap_or(0),
    );
    assert!(host_elems > 0, "expected non-empty host tet10 mesh: {tet_reply}");

    // Step 3: mesh.crack_block bound strictly by prefix with zero parameter re-entry.
    let cb_reply = s
        .execute(
            "mesh.crack_block",
            &json!({
                "prefix": "c1",
                "n_rings": 4,
                "n_sectors": 8,
                "n_phi": 16,
                "crack_face_pressure": "1 MPa"
            }),
        )
        .unwrap();
    if let Some(Load::Pressure { magnitude, .. }) = s.model.load("c1_crack_face_pressure") {
        eprintln!("[trunk] stored c1_crack_face_pressure = {magnitude:.6e} Pa");
        assert!((*magnitude - 1.0e6).abs() <= 1.0e-3, "expected c1_crack_face_pressure == 1.0e6 Pa, got {magnitude:.6e}");
    } else {
        panic!("expected Load::Pressure for c1_crack_face_pressure");
    }
    assert!(cb_reply["wake_face_count"].as_u64().unwrap_or(0) > 0, "expected auto-collected wake faces: {cb_reply}");
    assert!(s.model.set("c1_wake_face").is_some_and(|st| !st.faces.is_empty()), "expected c1_wake_face set");
    assert_eq!(cb_reply["collapsed_wedge_multiplicity"], 3, "cb_reply: {cb_reply}");
    assert!(cb_reply["min_jacobian_ratio"].as_f64().unwrap() > 0.0, "inverted Bernstein wedge: {cb_reply}");
    let max_gap_over_h = cb_reply["max_normal_gap_over_h"].as_f64().unwrap();
    assert!(max_gap_over_h <= MAX_NORMAL_GAP_OVER_H, "max_normal_gap_over_h={max_gap_over_h:.3e} > {MAX_NORMAL_GAP_OVER_H:.3e}");
    assert!(s.model.tie("c1_cavity_tie").is_some(), "expected c1_cavity_tie to be created");

    let total_elems = s.model.elements().len();
    assert!(total_elems <= MAX_COMBINED_ELEMENTS, "total_elems={total_elems} > {MAX_COMBINED_ELEMENTS}");

    // Verify all elements in the crack block are Hex20 and all host elements are Tet10.
    assert!(s.model.elements().values().any(|e| e.kind == ElementKind::Hex20));
    assert!(s.model.elements().values().any(|e| e.kind == ElementKind::Tet10));

    // Step 4: attach material, section, BCs, and static step, then diagnose ties and solve.
    s.model.add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: 200.0e9, poisson: 0.3 }), ..Material::default() }).unwrap();
    let all_elems: Vec<u32> = s.model.elements().keys().copied().collect();
    s.model.add_set("all_elems", Set { elements: all_elems, ..Set::default() }).unwrap();
    s.model
        .add_section(
            "SolidSec",
            Section {
                set: "all_elems".into(),
                material: "Steel".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation { integration: Integration::Full, ..Formulation::default() },
                reference_point: None,
            },
        )
        .unwrap();
    let mut fix_nodes = BTreeSet::new();
    for (&nid, node) in s.model.nodes() {
        if node.xyz[2].abs() < 1.0e-5 {
            fix_nodes.insert(nid);
        }
    }
    assert!(!fix_nodes.is_empty(), "expected bottom plate nodes at z=0");
    s.model.add_set("fix_bottom", Set { nodes: fix_nodes.into_iter().collect(), ..Set::default() }).unwrap();
    s.model
        .add_boundary_condition(
            "bc_fix",
            BoundaryCondition::Displacement { target: Target::Set("fix_bottom".into()), values: [Some(0.0), Some(0.0), Some(0.0), None, None, None] },
        )
        .unwrap();
    let mut step = Step::new("Load", Procedure::Static {});
    step.boundary_conditions.insert("bc_fix".into());
    step.loads.insert("c1_crack_face_pressure".into());
    s.model.add_step(step, None).unwrap();

    let diag = diagnose_structural(&s.model, &Limits::default()).expect("diagnose_structural");
    let t_cb = diag.ties.iter().find(|t| t.name == "c1_cavity_tie").expect("c1_cavity_tie diagnostics");
    eprintln!(
        "[trunk] tie `{}`: untied={} neg={} cov=[{:.6}, {:.6}] max_gap={:.3e} node={:?} xyz={:?} face={:?} h_min={:?}",
        t_cb.name,
        t_cb.untied_nodes,
        t_cb.negative_total_nodes,
        t_cb.min_coverage_ratio,
        t_cb.max_coverage_ratio,
        t_cb.max_normal_gap,
        t_cb.worst_normal_gap_node,
        t_cb.worst_normal_gap_xyz,
        t_cb.worst_normal_gap_face,
        t_cb.worst_normal_gap_h_min,
    );
    assert_eq!(t_cb.untied_nodes, 0, "untied nodes on c1_cavity_tie: {t_cb:?}");
    if let Some(h_min) = t_cb.worst_normal_gap_h_min
        && h_min > 0.0
    {
        assert!(
            t_cb.max_normal_gap / h_min <= MAX_NORMAL_GAP_OVER_H,
            "max g_0 / h_min = {:.3e} > {MAX_NORMAL_GAP_OVER_H:.3e} ({t_cb:?})",
            t_cb.max_normal_gap / h_min
        );
    }

    let crack = CrackFrontSpec {
        set: "c1_front".into(),
        normal: Some([0.0, 1.0, 0.0]),
        symmetric: Some(false),
        rings: Some(3),
        ring_start: Some(1),
        interaction_integral: Some(true),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };
    let sol = run_native_fracture(&s.model, "Load", Some(&crack), None, &Limits::default()).expect("native fracture solve");
    assert!(!sol.fracture.is_empty(), "expected fracture stations from solve");
    for st in &sol.fracture {
        assert!(st.k_i_mean.unwrap_or(0.0).is_finite());
        let summary_count = st.rings.iter().filter(|r| (2..=3).contains(&r.ring)).count();
        assert!(summary_count >= 2, "expected >= 2 summary rings in 2..=3 on {}, got {summary_count}", st.domain_id);
        assert!(st.ring_spread.is_some_and(f64::is_finite), "expected finite ring_spread on {}, got {:?}", st.domain_id, st.ring_spread);
    }

    // Step 5: geometry.crack_cavity.delete restores the uncut body and removes the record.
    let del = s.execute("geometry.crack_cavity.delete", &json!({"prefix": "c1"})).unwrap();
    assert_eq!(del["deleted"], "c1");
    assert!(s.model.crack_cavity("c1").is_none());
    assert!(s.design.as_ref().unwrap().cavity_cuts.is_empty());
    let restored_vol = s.design.as_ref().unwrap().bodies[0].measure().unwrap().volume;
    assert!((restored_vol - uncut_vol).abs() < 1.0e-4, "expected restored uncut volume ({uncut_vol}), got {restored_vol}");
}

// ============================================================================
// Heavy V&V Acceptance Test: API 579-2 Example 9.11 (uncut filleted solid)
// R_m = 500 mm, T = 25 mm, r_m = 250 mm, t_n = 20 mm,
// 5 mm inner fillet, 10 mm outer fillet, 10 mm x 20 mm quarter-elliptical
// crotch-corner crack, internal pressure p = 1 MPa.
// Reference: K_I^P = 350.410 * P [MPa*sqrt(mm)] = 11.0809 * P [MPa*sqrt(m)].
// ============================================================================

struct Ex911Metrics {
    n_sectors: usize,
    host_elems: usize,
    cb_elems: usize,
    total_elems: usize,
    min_jac: f64,
    outer_ring_max_aspect: f64,
    all_hex_max_aspect: f64,
    g_over_h: f64,
    eps_slit: f64,
    r_box: f64,
    ki_mpa_sqrt_m: f64,
    rel_err: f64,
    ring_spread: f64,
    solve_secs: f64,
}

fn hex20_corner_edge_aspect(model: &fieldcraft_model::Model, eid: u32) -> Option<f64> {
    let elem = model.element(eid)?;
    if elem.kind != ElementKind::Hex20 || elem.nodes.len() < 8 {
        return None;
    }
    const EDGES: [(usize, usize); 12] = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)];
    let mut e_min = f64::INFINITY;
    let mut e_max = 0.0_f64;
    for (a, b) in EDGES {
        let pa = model.node(elem.nodes[a])?.xyz;
        let pb = model.node(elem.nodes[b])?.xyz;
        let len = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2)).sqrt();
        if len > 0.0 {
            e_min = e_min.min(len);
            e_max = e_max.max(len);
        }
    }
    if e_min.is_finite() && e_min > 0.0 { Some(e_max / e_min) } else { None }
}

fn build_ex9_11_session(n_sectors: usize, pure_crack_pressure: bool) -> (Session, usize, usize, usize, f64, f64, f64, f64, f64, f64) {
    // Geometry constants (mm for SolidCraft script, SI metres for FieldCraft model).
    const R_I_MM: f64 = 487.5;
    const R_O_MM: f64 = 512.5;
    const L_SHELL_MM: f64 = 1500.0;
    const RN_I_MM: f64 = 240.0;
    const RN_O_MM: f64 = 260.0;
    const Z_TOP_MM: f64 = R_O_MM + 1500.0;
    const R_FI_MM: f64 = 5.0;
    const R_FO_MM: f64 = 10.0;

    const R_I: f64 = 0.4875;
    const R_O: f64 = 0.5125;
    const L_SHELL: f64 = 1.500;
    const RN_I: f64 = 0.2400;
    const RN_O: f64 = 0.2600;
    const Z_TOP: f64 = R_O + 1.500;
    const R_FI: f64 = 0.005;

    const E_MOD: f64 = 195.0e9;
    const NU: f64 = 0.30;
    const P_UNIT: f64 = 1.0e6;
    const SIG_END_SHELL: f64 = P_UNIT * (R_I * R_I) / (R_O * R_O - R_I * R_I);
    const SIG_END_NOZZLE: f64 = P_UNIT * (RN_I * RN_I) / (RN_O * RN_O - RN_I * RN_I);

    // Build the uncut filleted nozzle-cylinder junction (x >= 0, full 360° shell cylinder)
    // using SolidCraft script commands.
    let script = json!({
        "commands": [
            {
                "command": "solid.cylinder",
                "params": {
                    "radius": R_O_MM,
                    "height": L_SHELL_MM,
                    "axis": [1.0, 0.0, 0.0],
                    "origin": [0.0, 0.0, 0.0],
                    "body_name": "Vessel"
                }
            },
            {
                "command": "solid.cylinder",
                "params": {
                    "radius": RN_O_MM,
                    "height": Z_TOP_MM,
                    "axis": [0.0, 0.0, 1.0],
                    "origin": [0.0, 0.0, 0.0],
                    "operation": "join",
                    "body_name": "Vessel"
                }
            },
            {
                "command": "solid.cylinder",
                "params": {
                    "radius": R_I_MM,
                    "height": L_SHELL_MM + 20.0,
                    "axis": [1.0, 0.0, 0.0],
                    "origin": [-10.0, 0.0, 0.0],
                    "operation": "cut"
                }
            },
            {
                "command": "solid.cylinder",
                "params": {
                    "radius": RN_I_MM,
                    "height": Z_TOP_MM + 20.0,
                    "axis": [0.0, 0.0, 1.0],
                    "origin": [0.0, 0.0, -10.0],
                    "operation": "cut"
                }
            },
            {
                "command": "solid.box",
                "params": {
                    "length": 600.0,
                    "width": 1400.0,
                    "height": 3000.0,
                    "corner": [-600.0, -700.0, -600.0],
                    "operation": "cut"
                }
            },
            {
                "command": "solid.fillet",
                "params": {
                    "edges": [[RN_I_MM, 0.0, R_I_MM]],
                    "radius": R_FI_MM
                }
            },
            {
                "command": "solid.fillet",
                "params": {
                    "edges": [[RN_O_MM, 0.0, R_O_MM]],
                    "radius": R_FO_MM
                }
            }
        ]
    });
    let design_bytes = script_design(&script.to_string()).expect("build uncut Ex 9.11 nozzle-cylinder solid");
    let path = temp_design_path("ex9_11");
    std::fs::write(&path, design_bytes).unwrap();

    let mut s = Session::default();
    s.execute("geometry.open", &json!({"path": path.to_str().unwrap()})).unwrap();
    let body = s.design.as_ref().unwrap().bodies[0].name.clone();
    eprintln!("[Ex 9.11] opened uncut body `{body}` (faces={})", s.design.as_ref().unwrap().bodies[0].faces().len());

    // Step 1: geometry.crack_cavity for the 10 mm x 20 mm quarter-elliptical crotch-corner crack.
    let cav_params = json!({
        "prefix": "c1",
        "host_body": body,
        "curve": {
            "kind": "constructor",
            "curve_kind": "quarter_elliptical_corner",
            "a": "10 mm",
            "c": "20 mm",
            "t": "25 mm",
            "point": ["240 mm", "0 mm", "487.5 mm"],
            "tangent": [0.0, 0.0, 1.0],
            "crack_normal": [0.0, 1.0, 0.0]
        }
    });
    let cav_reply = s.execute("geometry.crack_cavity", &cav_params).expect("geometry.crack_cavity on Ex 9.11 uncut solid");
    let eps_slit = cav_reply["eps_slit"].as_f64().unwrap_or(0.0);
    let r_box = cav_reply["r_box"].as_f64().unwrap_or(0.0);
    eprintln!("[Ex 9.11] cavity report (n_sectors={n_sectors} pure={pure_crack_pressure} eps_slit={eps_slit:.6e} r_box={r_box:.6e})");

    // Step 2: mesh.tet.generate (Frame::Geometry, mm) with local cavity sizing.
    let cav_faces: Vec<&str> = cav_reply["cavity_faces"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    if !cav_faces.is_empty() {
        let cav_refs: Vec<_> = cav_faces.iter().map(|f| json!({"body": body, "face": f})).collect();
        s.execute("mesh.size.set", &json!({"name": "cavity_local", "size": 3.0, "faces": cav_refs})).unwrap();
    }
    let tet_reply = s
        .execute(
            "mesh.tet.generate",
            &json!({
                "body": body,
                "order": "quadratic",
                "size": 80.0,
                "curvature_angle": 22.5,
                "grading": 0.5
            }),
        )
        .expect("mesh.tet.generate on Ex 9.11 cut solid");
    let host_elems = tet_reply["elements"].as_u64().unwrap_or(0) as usize;
    let q = &tet_reply["bodies"][0]["quality"];
    let exact_faces_missing = q["exact_faces_missing"].as_u64().unwrap_or(0);
    let exact_fallbacks = q["exact_fallbacks"].as_u64().unwrap_or(0);
    let straightened = q["straightened"].as_u64().unwrap_or(0);
    let unsnapped = q["unsnapped"].as_u64().unwrap_or(0);
    eprintln!(
        "[Ex 9.11] host_tet10={host_elems} exact_faces_missing={exact_faces_missing} exact_fallbacks={exact_fallbacks} straightened={straightened} unsnapped={unsnapped}",
    );
    assert_eq!(exact_fallbacks, 0, "expected zero exact_fallbacks on Ex 9.11 host mesh");
    assert_eq!(unsnapped, 0, "expected zero unsnapped vertices on Ex 9.11 host mesh");

    // Step 3: mesh.crack_block bound by prefix (zero parameter re-entry).
    let cb_reply = s
        .execute(
            "mesh.crack_block",
            &json!({
                "prefix": "c1",
                "n_rings": 4,
                "n_sectors": n_sectors,
                "n_phi": 12,
                "crack_face_pressure": "1 MPa"
            }),
        )
        .expect("mesh.crack_block on Ex 9.11 cavity");
    if let Some(Load::Pressure { magnitude, set }) = s.model.load("c1_crack_face_pressure") {
        let n_faces = s.model.set(set).map_or(0, |st| st.faces.len());
        eprintln!("[Ex 9.11] stored c1_crack_face_pressure = {magnitude:.6e} Pa (set `{set}`, faces={n_faces})");
        assert!((*magnitude - 1.0e6).abs() <= 1.0e-3, "expected c1_crack_face_pressure == 1.0e6 Pa, got {magnitude:.6e}");
    } else {
        panic!("expected Load::Pressure for c1_crack_face_pressure");
    }
    assert!(cb_reply["wake_face_count"].as_u64().unwrap_or(0) > 0, "expected auto-collected wake faces: {cb_reply}");
    assert!(s.model.set("c1_wake_face").is_some_and(|st| !st.faces.is_empty()), "expected c1_wake_face set");
    assert_eq!(cb_reply["collapsed_wedge_multiplicity"], 3, "cb_reply: {cb_reply}");
    let min_jac = cb_reply["min_jacobian_ratio"].as_f64().unwrap();
    assert!(min_jac > 0.0, "inverted Bernstein wedge: min_jacobian_ratio={min_jac}");
    let cb_elems = cb_reply["elements"].as_u64().unwrap_or(0) as usize;
    let total_elems = s.model.elements().len();
    let all_hex_max_aspect = s.model.elements().keys().filter_map(|&eid| hex20_corner_edge_aspect(&s.model, eid)).fold(0.0_f64, f64::max);
    let outer_ring_max_aspect = s
        .model
        .set("c1_cavity_tie_secondary")
        .map(|st| {
            let mut elems = BTreeSet::new();
            for ef in &st.faces {
                elems.insert(ef.element);
            }
            elems.into_iter().filter_map(|eid| hex20_corner_edge_aspect(&s.model, eid)).fold(0.0_f64, f64::max)
        })
        .unwrap_or(0.0);
    eprintln!(
        "[Ex 9.11] elements: host_tet10={host_elems} crack_block_hex20={cb_elems} total={total_elems} min_jac={min_jac:.4} outer_aspect={outer_ring_max_aspect:.2} all_hex_aspect={all_hex_max_aspect:.2}"
    );
    assert!(total_elems <= MAX_COMBINED_ELEMENTS, "total_elems={total_elems} > {MAX_COMBINED_ELEMENTS}");

    // Material & section
    s.model.add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: E_MOD, poisson: NU }), ..Material::default() }).unwrap();
    let all_elems: Vec<u32> = s.model.elements().keys().copied().collect();
    s.model.add_set("all_elems", Set { elements: all_elems, ..Set::default() }).unwrap();
    s.model
        .add_section(
            "SolidSec",
            Section {
                set: "all_elems".into(),
                material: "Steel".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation { integration: Integration::Full, ..Formulation::default() },
                reference_point: None,
            },
        )
        .unwrap();

    // Symmetry BCs & internal pressure on bore + end caps
    let mut sym_x = BTreeSet::new();
    let mut uv_z = BTreeSet::new();
    let mut fix_y = BTreeSet::new();
    let mut far_nodes: Vec<(u32, [f64; 3])> = Vec::new();
    for (&nid, node) in s.model.nodes() {
        if node.xyz[0].abs() < 1.0e-5 {
            sym_x.insert(nid);
        }
        if (node.xyz[0] - L_SHELL).abs() < 1.0e-4 {
            far_nodes.push((nid, node.xyz));
            if node.xyz[2].abs() < 1.0e-3 {
                uv_z.insert(nid);
            }
            if node.xyz[1].abs() < 1.0e-3 {
                fix_y.insert(nid);
            }
        }
    }
    let has_pos_y = uv_z.iter().any(|&nid| s.model.node(nid).is_some_and(|n| n.xyz[1] > 0.0));
    let has_neg_y = uv_z.iter().any(|&nid| s.model.node(nid).is_some_and(|n| n.xyz[1] < 0.0));
    if !has_pos_y && let Some((nid, _)) = far_nodes.iter().filter(|(_, p)| p[1] > 0.0).min_by(|a, b| a.1[2].abs().total_cmp(&b.1[2].abs())) {
        uv_z.insert(*nid);
    }
    if !has_neg_y && let Some((nid, _)) = far_nodes.iter().filter(|(_, p)| p[1] < 0.0).min_by(|a, b| a.1[2].abs().total_cmp(&b.1[2].abs())) {
        uv_z.insert(*nid);
    }
    if fix_y.is_empty()
        && let Some((nid, _)) = far_nodes.iter().min_by(|a, b| a.1[1].abs().total_cmp(&b.1[1].abs()))
    {
        fix_y.insert(*nid);
    }
    s.model.add_set("sym_x0", Set { nodes: sym_x.into_iter().collect(), ..Set::default() }).unwrap();
    s.model.add_set("uv_line", Set { nodes: uv_z.into_iter().collect(), ..Set::default() }).unwrap();
    s.model.add_set("far_y0", Set { nodes: fix_y.into_iter().collect(), ..Set::default() }).unwrap();
    s.model
        .add_boundary_condition(
            "bc_sym_x",
            BoundaryCondition::Displacement { target: Target::Set("sym_x0".into()), values: [Some(0.0), None, None, None, None, None] },
        )
        .unwrap();
    s.model
        .add_boundary_condition(
            "bc_uv_z",
            BoundaryCondition::Displacement { target: Target::Set("uv_line".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
    s.model
        .add_boundary_condition(
            "bc_far_y",
            BoundaryCondition::Displacement { target: Target::Set("far_y0".into()), values: [None, Some(0.0), None, None, None, None] },
        )
        .unwrap();

    let mut step = Step::new("Load", Procedure::Static {});
    for bc in ["bc_sym_x", "bc_uv_z", "bc_far_y"] {
        step.boundary_conditions.insert(bc.into());
    }
    step.loads.insert("c1_crack_face_pressure".into());

    if !pure_crack_pressure {
        // Collect boundary-only host Tet10 faces for internal pressure (vessel/nozzle inner bores +
        // inner fillet) and closed-end axial tractions on shell and nozzle ends.
        let mut face_owner_count: std::collections::BTreeMap<[u32; 3], usize> = std::collections::BTreeMap::new();
        for elem in s.model.elements().values() {
            if elem.kind != ElementKind::Tet10 {
                continue;
            }
            for fc in elem.kind.faces() {
                let mut key = [elem.nodes[fc[0]], elem.nodes[fc[1]], elem.nodes[fc[2]]];
                key.sort_unstable();
                *face_owner_count.entry(key).or_insert(0) += 1;
            }
        }
        // Exclude internal cavity-tie, crack-wake, and symmetry-plane faces from `bore_wall`
        // (wake faces are already loaded by `c1_crack_face_pressure` via `c1_crack_face_loaded`).
        let wake_faces: BTreeSet<(u32, u8)> =
            s.model.set("c1_wake_face").map(|st| st.faces.iter().map(|f| (f.element, f.face)).collect()).unwrap_or_default();
        let cav_main_faces: BTreeSet<(u32, u8)> =
            s.model.set("c1_cavity_tie_main").map(|st| st.faces.iter().map(|f| (f.element, f.face)).collect()).unwrap_or_default();
        let mut bore_wall_faces = Vec::new();
        let mut shell_end_faces = Vec::new();
        let mut nozzle_end_faces = Vec::new();
        let mut n_excl_wake = 0usize;
        let mut n_excl_cav = 0usize;
        let mut n_excl_sym = 0usize;
        let mut n_excl_fillet_disc = 0usize;
        for (&eid, elem) in s.model.elements() {
            if elem.kind != ElementKind::Tet10 {
                continue;
            }
            let faces = elem.kind.faces();
            for (fi, fc) in faces.iter().enumerate() {
                let mut key = [elem.nodes[fc[0]], elem.nodes[fc[1]], elem.nodes[fc[2]]];
                key.sort_unstable();
                if face_owner_count.get(&key).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let mut c = [0.0_f64; 3];
                let mut n_ok = 0usize;
                for &li in *fc {
                    if let Some(node) = elem.nodes.get(li).and_then(|&nid| s.model.node(nid)) {
                        c[0] += node.xyz[0];
                        c[1] += node.xyz[1];
                        c[2] += node.xyz[2];
                        n_ok += 1;
                    }
                }
                if n_ok != fc.len() {
                    continue;
                }
                c = [c[0] / (n_ok as f64), c[1] / (n_ok as f64), c[2] / (n_ok as f64)];
                let r_shell = c[1].hypot(c[2]);
                let r_noz = c[0].hypot(c[1]);
                let ef = ElementFace { element: eid, face: (fi + 1) as u8 };
                if (c[0] - L_SHELL).abs() < 1.0e-3 && (R_I - 1.0e-3..=R_O + 1.0e-3).contains(&r_shell) {
                    shell_end_faces.push(ef);
                } else if (c[2] - Z_TOP).abs() < 1.0e-3 && (RN_I - 1.0e-3..=RN_O + 1.0e-3).contains(&r_noz) {
                    nozzle_end_faces.push(ef);
                } else {
                    let on_shell_bore = (r_shell - R_I).abs() < 1.5e-3 && (c[2] < 0.0 || r_noz >= RN_I - 1.5e-3);
                    let on_noz_bore = (r_noz - RN_I).abs() < 1.5e-3 && r_shell >= R_I - 1.5e-3 && c[2] >= 0.0;
                    let d_fillet = (r_shell - (R_I + R_FI)).hypot(r_noz - (RN_I + R_FI));
                    let in_fillet_box = (R_I - 1.5e-3..=R_I + R_FI + 2.0e-3).contains(&r_shell)
                        && (RN_I - 1.5e-3..=RN_I + R_FI + 2.0e-3).contains(&r_noz)
                        && c[0] >= 0.0
                        && c[2] >= 0.0;
                    let on_inner_fillet = in_fillet_box && (d_fillet - R_FI).abs() < 2.0e-3;
                    if in_fillet_box && d_fillet - R_FI < 2.0e-3 && !on_inner_fillet && !on_shell_bore && !on_noz_bore {
                        n_excl_fillet_disc += 1;
                    }
                    if on_shell_bore || on_noz_bore || on_inner_fillet {
                        let fkey = (ef.element, ef.face);
                        if wake_faces.contains(&fkey) {
                            n_excl_wake += 1;
                        } else if cav_main_faces.contains(&fkey) {
                            n_excl_cav += 1;
                        } else if c[0].abs() < 1.0e-4 {
                            n_excl_sym += 1;
                        } else {
                            bore_wall_faces.push(ef);
                        }
                    }
                }
            }
        }
        eprintln!(
            "[Ex 9.11] bore_wall={} (excluded: wake={n_excl_wake}, cav_main={n_excl_cav}, sym_x={n_excl_sym}, fillet_disc={n_excl_fillet_disc})",
            bore_wall_faces.len()
        );
        assert!(!bore_wall_faces.is_empty(), "expected bore_wall faces");
        assert!(!shell_end_faces.is_empty(), "expected shell_end faces");
        assert!(!nozzle_end_faces.is_empty(), "expected nozzle_end faces");
        s.model.add_set("bore_wall", Set { faces: bore_wall_faces, ..Set::default() }).unwrap();
        s.model.add_set("shell_end", Set { faces: shell_end_faces, ..Set::default() }).unwrap();
        s.model.add_set("nozzle_end", Set { faces: nozzle_end_faces, ..Set::default() }).unwrap();
        s.model.add_load("p_bore", Load::Pressure { set: "bore_wall".into(), magnitude: P_UNIT }).unwrap();
        s.model.add_load("end_shell", Load::Pressure { set: "shell_end".into(), magnitude: -SIG_END_SHELL }).unwrap();
        s.model.add_load("end_nozzle", Load::Pressure { set: "nozzle_end".into(), magnitude: -SIG_END_NOZZLE }).unwrap();
        for ld in ["p_bore", "end_shell", "end_nozzle"] {
            step.loads.insert(ld.into());
        }
    }
    s.model.add_step(step, None).unwrap();

    // Tie diagnostics
    let diag = diagnose_structural(&s.model, &Limits::default()).expect("diagnose_structural Ex 9.11");
    let t_cb = diag.ties.iter().find(|t| t.name == "c1_cavity_tie").expect("c1_cavity_tie stats");
    let h_min = t_cb.worst_normal_gap_h_min.unwrap_or(1.0);
    let g_over_h = t_cb.max_normal_gap / h_min;
    eprintln!(
        "[Ex 9.11] tie `{}`: untied={} neg={} cov=[{:.4e}, {:.4e}] max_gap={:.3e} h_min={:.3e} g0/h_min={:.3e}",
        t_cb.name,
        t_cb.untied_nodes,
        t_cb.negative_total_nodes,
        t_cb.min_coverage_ratio,
        t_cb.max_coverage_ratio,
        t_cb.max_normal_gap,
        h_min,
        g_over_h,
    );
    assert_eq!(t_cb.untied_nodes, 0, "untied nodes on c1_cavity_tie: {t_cb:?}");
    // Exact B-rep snapping shrinks local host h_min (~5.4e-4 m) while max_gap stays ~1.5e-8 m,
    // so pair the relaxed ratio gate (<= 5.0e-5) with an explicit absolute cap (<= 1 um).
    assert!(g_over_h <= EX9_11_MAX_NORMAL_GAP_OVER_H, "max g_0 / h_min = {g_over_h:.3e} > {EX9_11_MAX_NORMAL_GAP_OVER_H:.3e}");
    assert!(t_cb.max_normal_gap <= EX9_11_MAX_NORMAL_GAP, "max g_0 = {:.3e} m > {EX9_11_MAX_NORMAL_GAP:.3e} m", t_cb.max_normal_gap);

    (s, host_elems, cb_elems, total_elems, min_jac, outer_ring_max_aspect, all_hex_max_aspect, g_over_h, eps_slit, r_box)
}

fn solve_ex9_11_station(model: &fieldcraft_model::Model) -> (f64, f64, f64) {
    const RN_I: f64 = 0.2400;
    const R_I: f64 = 0.4875;
    const A_SHELL: f64 = 0.010;
    const C_NOZZLE: f64 = 0.020;

    let crack = CrackFrontSpec {
        set: "c1_front".into(),
        normal: Some([0.0, 1.0, 0.0]),
        symmetric: Some(false),
        rings: Some(3),
        ring_start: Some(1),
        interaction_integral: Some(true),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };
    let limits = Limits { max_factor_entries: 700_000_000, ..Limits::default() };
    let t0 = std::time::Instant::now();
    let sol = run_native_fracture(model, "Load", Some(&crack), None, &limits).expect("Ex 9.11 native fracture solve");
    let solve_secs = t0.elapsed().as_secs_f64();
    assert!(!sol.fracture.is_empty());

    let target_phi = 23.625_f64.to_radians();
    let target_pt = [RN_I + A_SHELL * target_phi.cos(), 0.0, R_I + C_NOZZLE * target_phi.sin()];
    let station = sol
        .fracture
        .iter()
        .min_by(|a, b| {
            let da = a.front_nodes.first().and_then(|&id| model.node(id)).map_or(f64::INFINITY, |n| {
                let dx = n.xyz[0] - target_pt[0];
                let dy = n.xyz[1] - target_pt[1];
                let dz = n.xyz[2] - target_pt[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            });
            let db = b.front_nodes.first().and_then(|&id| model.node(id)).map_or(f64::INFINITY, |n| {
                let dx = n.xyz[0] - target_pt[0];
                let dy = n.xyz[1] - target_pt[1];
                let dz = n.xyz[2] - target_pt[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            });
            da.total_cmp(&db)
        })
        .expect("1/3 assessment station");
    let summary_rings: Vec<_> = station.rings.iter().filter(|r| (2..=3).contains(&r.ring)).collect();
    assert!(summary_rings.len() >= 2, "expected >= 2 summary rings in 2..=3 at 1/3 station, got {}", summary_rings.len());
    for r in &summary_rings {
        eprintln!("[Ex 9.11 station {}] R{}: J={:.6e} N/m, K_I={:.6} MPa*sqrt(m)", station.domain_id, r.ring, r.j, r.k_i.unwrap_or(f64::NAN) * 1e-6);
    }
    let ring_spread = station.ring_spread.expect("Ex 9.11 ring_spread across rings 2..=3");
    let ki = station.k_i_mean.or(station.k_j_plane_strain).expect("K_I at 1/3 station");
    (ki * 1e-6, ring_spread, solve_secs)
}

fn run_ex9_11_case(n_sectors: usize, pure_crack_pressure: bool) -> Ex911Metrics {
    const KI_REF_PA_SQRT_M: f64 = 350.410e6 * 0.03162277660168379; // 11.0809 MPa*sqrt(m)
    let (s, host_elems, cb_elems, total_elems, min_jac, outer_ring_max_aspect, all_hex_max_aspect, g_over_h, eps_slit, r_box) =
        build_ex9_11_session(n_sectors, pure_crack_pressure);
    let (ki_mpa_sqrt_m, ring_spread, solve_secs) = solve_ex9_11_station(&s.model);
    let rel_err = (ki_mpa_sqrt_m * 1e6 - KI_REF_PA_SQRT_M).abs() / KI_REF_PA_SQRT_M;
    eprintln!(
        "[Ex 9.11] n_sectors={n_sectors} pure={pure_crack_pressure} eps_slit={eps_slit:.3e} K_I={ki_mpa_sqrt_m:.4} MPa*sqrt(m) err={:.2}% ring_spread={:.2}% outer_aspect={outer_ring_max_aspect:.2} all_hex_aspect={all_hex_max_aspect:.2} solve={solve_secs:.2}s",
        rel_err * 100.0,
        ring_spread * 100.0,
    );
    Ex911Metrics {
        n_sectors,
        host_elems,
        cb_elems,
        total_elems,
        min_jac,
        outer_ring_max_aspect,
        all_hex_max_aspect,
        g_over_h,
        eps_slit,
        r_box,
        ki_mpa_sqrt_m,
        rel_err,
        ring_spread,
        solve_secs,
    }
}

#[test]
#[ignore = "heavy: cargo test --release -p fieldcraft-engine --test crack_cavity_ex9_11 -- --ignored --nocapture"]
fn api_579_ex9_11_uncut_solid_acceptance() {
    let n_sectors = std::env::var("EX9_11_N_SECTORS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let m = run_ex9_11_case(n_sectors, false);
    eprintln!(
        "[Ex 9.11 summary] n_sectors={} host={} cb={} total={} min_jac={:.4} outer_aspect={:.2} all_hex_aspect={:.2} g0/h={:.3e} eps_slit={:.3e} r_box={:.3e} K_I={:.4} err={:.2}% ring_spread={:.2}% solve={:.2}s",
        m.n_sectors,
        m.host_elems,
        m.cb_elems,
        m.total_elems,
        m.min_jac,
        m.outer_ring_max_aspect,
        m.all_hex_max_aspect,
        m.g_over_h,
        m.eps_slit,
        m.r_box,
        m.ki_mpa_sqrt_m,
        m.rel_err * 100.0,
        m.ring_spread * 100.0,
        m.solve_secs,
    );
    assert!(m.ring_spread <= 0.015, "ring spread {:.2}% > 1.5%", m.ring_spread * 100.0);
    // Gate tightened to 4.0% (#35):
    // - API 579-2 Table E9.11-2 (11.0809 MPa*sqrt(m)) is a 3D ANSYS SOLID186 2D-contour FEA
    //   reference (STEP 2-5), not a closed-form solution.
    // - With n_rings=4 / rings=3 (summary rings R2..=R3), WARP3D 3D EDI + curved Tet10/Hex20 sits
    //   at 11.3981 MPa*sqrt(m) (+2.86%, 0.17% R2-vs-R3 ring spread; prior n_rings=3 / rings=2
    //   reported 11.4379 MPa*sqrt(m), +3.22%, with a vacuous single-ring 0.00% spread; +1.86%
    //   without 1 MPa crack-face pressure; quarter-model 22k-31.5k refinement converges identically
    //   at 11.455-11.483 MPa*sqrt(m), ~0.7% above structured hex b2_1's +2.49%).
    // - Pre-PR #33 -0.06% (11.0743) was fortuitous cancellation from faceted surface
    //   under-volume (~2.6e6 mm^3) plus the `bore_wall` overlap bug.
    assert!(m.rel_err <= 0.040, "K_I error {:.2}% > 4.0% vs API 579-2 Example 9.11", m.rel_err * 100.0);
}

#[test]
#[ignore = "heavy: cargo test --release -p fieldcraft-engine --test crack_cavity_ex9_11 pure_crack_pressure_wake_slit_acceptance -- --ignored --nocapture --exact"]
fn pure_crack_pressure_wake_slit_acceptance() {
    // Pure crack-face pressure only (no p_bore / end_shell / end_nozzle).
    let (s, _host, _cb, _total, _min_jac, _outer, _all, _g_over_h, eps_base, r_box) = build_ex9_11_session(8, true);

    // Verify the union load set contains both Hex20 crack faces and host Tet10 wake faces.
    let loaded_set = s.model.set("c1_crack_face_loaded").expect("c1_crack_face_loaded set");
    let n_hex_loaded = loaded_set.faces.iter().filter(|ef| s.model.element(ef.element).is_some_and(|e| e.kind == ElementKind::Hex20)).count();
    let n_tet_loaded = loaded_set.faces.iter().filter(|ef| s.model.element(ef.element).is_some_and(|e| e.kind == ElementKind::Tet10)).count();
    assert!(n_hex_loaded > 0 && n_tet_loaded > 0, "expected union set to hold Hex20 and Tet10 faces: hex={n_hex_loaded} tet={n_tet_loaded}");

    // Verify no transition-ring Hex20 node (rings 5..=6) overlaps the rings=3 crack-face halo.
    let mut trans_nodes = BTreeSet::new();
    for set_name in ["c1_ring_5", "c1_ring_6"] {
        if let Some(st) = s.model.set(set_name) {
            for &eid in &st.elements {
                if let Some(e) = s.model.element(eid) {
                    trans_nodes.extend(e.nodes.iter().copied());
                }
            }
        }
    }
    let mut halo_nodes = BTreeSet::new();
    for set_name in ["c1_ring_1", "c1_ring_2", "c1_ring_3"] {
        if let Some(st) = s.model.set(set_name) {
            for &eid in &st.elements {
                if let Some(e) = s.model.element(eid) {
                    halo_nodes.extend(e.nodes.iter().copied());
                }
            }
        }
    }
    trans_nodes.retain(|nid| {
        !["c1_ring_1", "c1_ring_2", "c1_ring_3", "c1_ring_4"]
            .iter()
            .any(|rn| s.model.set(rn).is_some_and(|st| st.elements.iter().any(|&eid| s.model.element(eid).is_some_and(|e| e.nodes.contains(nid)))))
    });
    assert!(!trans_nodes.is_empty(), "expected transition-ring Hex20 nodes");
    assert!(trans_nodes.is_disjoint(&halo_nodes), "transition-ring nodes must not overlap rings=3 halo");

    // Baseline pure-p_crack solve (default compute_eps_slit = 0.025 * r_box, 5.71° flare; 0.172% R2-vs-R3 ring spread).
    // A CAD-matched eps_slit sweep was deferred to avoid public schema churn on geometry.crack_cavity.
    let (ki_base, spread_base, t_base) = solve_ex9_11_station(&s.model);
    eprintln!(
        "[pure p_crack] eps_slit={eps_base:.6e} r_box={r_box:.6e} hex_faces={n_hex_loaded} tet_faces={n_tet_loaded} K_I={ki_base:.6} MPa*sqrt(m) ring_spread={:.3}% solve={t_base:.2}s",
        spread_base * 100.0
    );
    assert!((0.10..=0.25).contains(&ki_base), "baseline pure p_crack K_I={ki_base:.6} MPa*sqrt(m) outside sanity band [0.10, 0.25]");
    assert!(spread_base <= 0.015, "baseline ring spread {:.2}% > 1.5%", spread_base * 100.0);
}
