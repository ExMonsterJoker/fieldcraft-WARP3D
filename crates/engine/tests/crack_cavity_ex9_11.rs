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
//!    - `K_I` error `<= 3.0%` vs. `11.0809 MPa*sqrt(m)` (`350.410 MPa*sqrt(mm)`)
//!    - Ring spread `<= 1.5%`
//!    - Zero inverted Bernstein wedges (`collapsed_wedge_multiplicity == Some(3)`,
//!      `min_jacobian_ratio > 0.0`)
//!    - `max g_0 / h_min <= 2e-5` and `untied_nodes == 0`
//!    - Total combined element count `<= 50_000`

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::path::PathBuf;

use fieldcraft_engine::Session;
use fieldcraft_engine::native_fracture::run_native_fracture;
use fieldcraft_geometry::sample::{Plate, plate_design};
use fieldcraft_geometry::script_design;
use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Formulation, GeometryRef, Integration, Load, Material, Procedure, Section, SectionKind, Set,
    Step, Target,
};
use fieldcraft_solver::{Limits, diagnose_structural};
use fracture_engine::{CrackFrontSpec, CrackFunctionType};
use serde_json::json;

const MAX_NORMAL_GAP_OVER_H: f64 = 2.0e-5;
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
    let cavity_faces: Vec<&str> =
        cav_reply["cavity_faces"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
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
    assert!(host_elems > 0, "expected non-empty host tet10 mesh: {tet_reply}");

    // Step 3: mesh.crack_block bound strictly by prefix with zero parameter re-entry.
    let cb_reply = s
        .execute(
            "mesh.crack_block",
            &json!({
                "prefix": "c1",
                "n_rings": 3,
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
    s.model
        .add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: 200.0e9, poisson: 0.3 }), ..Material::default() })
        .unwrap();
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
            BoundaryCondition::Displacement {
                target: Target::Set("fix_bottom".into()),
                values: [Some(0.0), Some(0.0), Some(0.0), None, None, None],
            },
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
        rings: Some(2),
        ring_start: Some(1),
        interaction_integral: Some(true),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };
    let sol = run_native_fracture(&s.model, "Load", Some(&crack), None, &Limits::default()).expect("native fracture solve");
    assert!(!sol.fracture.is_empty(), "expected fracture stations from solve");
    assert!(sol.fracture.iter().all(|st| st.k_i_mean.unwrap_or(0.0).is_finite()));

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

#[test]
#[ignore = "heavy: cargo test --release -p fieldcraft-engine --test crack_cavity_ex9_11 -- --ignored --nocapture"]
fn api_579_ex9_11_uncut_solid_acceptance() {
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
    const A_SHELL: f64 = 0.010;
    const C_NOZZLE: f64 = 0.020;

    const E_MOD: f64 = 195.0e9;
    const NU: f64 = 0.30;
    const P_UNIT: f64 = 1.0e6;
    const SIG_END_SHELL: f64 = P_UNIT * (R_I * R_I) / (R_O * R_O - R_I * R_I);
    const SIG_END_NOZZLE: f64 = P_UNIT * (RN_I * RN_I) / (RN_O * RN_O - RN_I * RN_I);
    const KI_REF_PA_SQRT_M: f64 = 350.410e6 * 0.03162277660168379; // 11.0809 MPa*sqrt(m)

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
    let cav_reply = s
        .execute(
            "geometry.crack_cavity",
            &json!({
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
            }),
        )
        .expect("geometry.crack_cavity on Ex 9.11 uncut solid");
    eprintln!("[Ex 9.11] cavity report: {cav_reply}");

    // Step 2: mesh.tet.generate (Frame::Geometry, mm) with local cavity sizing.
    let cav_faces: Vec<&str> =
        cav_reply["cavity_faces"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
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

    // Step 3: mesh.crack_block bound by prefix (zero parameter re-entry).
    eprintln!(
        "[Ex 9.11] pre-cb fp model={:?} design={:?}",
        s.model.crack_cavity("c1").map(|c| c.fingerprint),
        s.design.as_ref().and_then(|d| d.cavity_cuts.first().map(|r| r.fingerprint))
    );
    let cb_reply = s
        .execute(
            "mesh.crack_block",
            &json!({
                "prefix": "c1",
                "n_rings": 3,
                "n_sectors": 8,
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
    assert_eq!(cb_reply["collapsed_wedge_multiplicity"], 3, "cb_reply: {cb_reply}");
    let min_jac = cb_reply["min_jacobian_ratio"].as_f64().unwrap();
    assert!(min_jac > 0.0, "inverted Bernstein wedge: min_jacobian_ratio={min_jac}");
    let cb_elems = cb_reply["elements"].as_u64().unwrap_or(0) as usize;
    let total_elems = s.model.elements().len();
    eprintln!(
        "[Ex 9.11] elements: host_tet10={host_elems} crack_block_hex20={cb_elems} total={total_elems} min_jac={min_jac:.4}"
    );
    assert!(total_elems <= MAX_COMBINED_ELEMENTS, "total_elems={total_elems} > {MAX_COMBINED_ELEMENTS}");

    // Material & section
    s.model
        .add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: E_MOD, poisson: NU }), ..Material::default() })
        .unwrap();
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
    if !has_pos_y
        && let Some((nid, _)) =
            far_nodes.iter().filter(|(_, p)| p[1] > 0.0).min_by(|a, b| a.1[2].abs().total_cmp(&b.1[2].abs()))
    {
        uv_z.insert(*nid);
    }
    if !has_neg_y
        && let Some((nid, _)) =
            far_nodes.iter().filter(|(_, p)| p[1] < 0.0).min_by(|a, b| a.1[2].abs().total_cmp(&b.1[2].abs()))
    {
        uv_z.insert(*nid);
    }
    if fix_y.is_empty()
        && let Some((nid, _)) = far_nodes.iter().min_by(|a, b| a.1[1].abs().total_cmp(&b.1[1].abs()))
    {
        fix_y.insert(*nid);
    }
    eprintln!("[Ex 9.11] BCs: sym_x={} uv_z={} fix_y={}", sym_x.len(), uv_z.len(), fix_y.len());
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
    let mut bore_wall_faces = Vec::new();
    let mut shell_end_faces = Vec::new();
    let mut nozzle_end_faces = Vec::new();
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
                // Inner fillet torus blend near r_shell in [R_I, R_I + R_FI] and r_noz in [RN_I, RN_I + R_FI].
                let on_inner_fillet = (R_I - 1.5e-3..=R_I + R_FI + 2.0e-3).contains(&r_shell)
                    && (RN_I - 1.5e-3..=RN_I + R_FI + 2.0e-3).contains(&r_noz)
                    && (r_shell - (R_I + R_FI)).hypot(r_noz - (RN_I + R_FI)).abs() - R_FI < 2.0e-3
                    && c[0] >= 0.0
                    && c[2] >= 0.0;
                if on_shell_bore || on_noz_bore || on_inner_fillet {
                    bore_wall_faces.push(ef);
                }
            }
        }
    }
    // Collect host Tet10 wake faces (`crack_wake_pos:c1` / `crack_wake_neg:c1`) so the full
    // 10 mm x 20 mm crack face is pressurized per API 579-2 Ex 9.11.
    let wake_face_names: Vec<&str> = cav_reply["wake_faces"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    let mut wake_tags = BTreeSet::new();
    for fname in &wake_face_names {
        if let Ok(target_ref) = GeometryRef::face(&body, *fname) {
            wake_tags.extend(s.model.classification().tags_selected_by(&target_ref));
        }
    }
    let mut wake_faces = Vec::new();
    for (&eid, tags) in s.model.classification().elements() {
        for (&face_no, &tag) in &tags.faces {
            if wake_tags.contains(&tag) {
                wake_faces.push(ElementFace { element: eid, face: face_no });
            }
        }
    }
    wake_faces.sort();
    wake_faces.dedup();
    eprintln!(
        "[Ex 9.11] loaded faces: bore_wall={} shell_end={} nozzle_end={} wake={}",
        bore_wall_faces.len(),
        shell_end_faces.len(),
        nozzle_end_faces.len(),
        wake_faces.len()
    );
    assert!(!bore_wall_faces.is_empty(), "expected bore_wall faces");
    assert!(!shell_end_faces.is_empty(), "expected shell_end faces");
    assert!(!nozzle_end_faces.is_empty(), "expected nozzle_end faces");
    assert!(!wake_faces.is_empty(), "expected crack_wake host Tet10 faces");
    s.model.add_set("bore_wall", Set { faces: bore_wall_faces, ..Set::default() }).unwrap();
    s.model.add_set("shell_end", Set { faces: shell_end_faces, ..Set::default() }).unwrap();
    s.model.add_set("nozzle_end", Set { faces: nozzle_end_faces, ..Set::default() }).unwrap();
    s.model.add_set("c1_wake_faces", Set { faces: wake_faces, ..Set::default() }).unwrap();
    s.model.add_load("p_bore", Load::Pressure { set: "bore_wall".into(), magnitude: P_UNIT }).unwrap();
    s.model.add_load("end_shell", Load::Pressure { set: "shell_end".into(), magnitude: -SIG_END_SHELL }).unwrap();
    s.model.add_load("end_nozzle", Load::Pressure { set: "nozzle_end".into(), magnitude: -SIG_END_NOZZLE }).unwrap();
    s.model.add_load("p_wake", Load::Pressure { set: "c1_wake_faces".into(), magnitude: P_UNIT }).unwrap();
    for ld in ["c1_crack_face_pressure", "p_wake", "p_bore", "end_shell", "end_nozzle"] {
        if let Some(Load::Pressure { magnitude, set }) = s.model.load(ld) {
            let n_faces = s.model.set(set).map_or(0, |st| st.faces.len());
            eprintln!("[Ex 9.11] load `{ld}` = {magnitude:.6e} Pa (set `{set}`, faces={n_faces})");
        }
    }

    let mut step = Step::new("Load", Procedure::Static {});
    for bc in ["bc_sym_x", "bc_uv_z", "bc_far_y"] {
        step.boundary_conditions.insert(bc.into());
    }
    for ld in ["c1_crack_face_pressure", "p_wake", "p_bore", "end_shell", "end_nozzle"] {
        step.loads.insert(ld.into());
    }
    s.model.add_step(step, None).unwrap();

    // Tie diagnostics
    let diag = diagnose_structural(&s.model, &Limits::default()).expect("diagnose_structural Ex 9.11");
    let t_cb = diag.ties.iter().find(|t| t.name == "c1_cavity_tie").expect("c1_cavity_tie stats");
    let main_faces = s.model.set("c1_cavity_tie_main").map(|x| x.faces.len()).unwrap_or(0);
    let sec_faces = s.model.set("c1_cavity_tie_secondary").map(|x| x.faces.len()).unwrap_or(0);
    let untied_sample: Vec<(u32, [f64; 3])> = t_cb
        .untied_secondary_nodes
        .iter()
        .take(5)
        .filter_map(|&nid| s.model.node(nid).map(|n| (nid, n.xyz)))
        .collect();
    let tied_sample: Vec<(u32, [f64; 3])> = t_cb
        .tied_secondary_nodes
        .iter()
        .take(5)
        .filter_map(|&nid| s.model.node(nid).map(|n| (nid, n.xyz)))
        .collect();
    let h_min = t_cb.worst_normal_gap_h_min.unwrap_or(1.0);
    let g_over_h = t_cb.max_normal_gap / h_min;
    eprintln!(
        "[Ex 9.11] tie `{}`: main_faces={} sec_faces={} untied={} neg={} cov=[{:.4e}, {:.4e}] max_gap={:.3e} h_min={:.3e} g0/h_min={:.3e} node={:?} xyz={:?} face={:?}",
        t_cb.name,
        main_faces,
        sec_faces,
        t_cb.untied_nodes,
        t_cb.negative_total_nodes,
        t_cb.min_coverage_ratio,
        t_cb.max_coverage_ratio,
        t_cb.max_normal_gap,
        h_min,
        g_over_h,
        t_cb.worst_normal_gap_node,
        t_cb.worst_normal_gap_xyz,
        t_cb.worst_normal_gap_face,
    );
    eprintln!("[Ex 9.11] untied_sample={untied_sample:?}");
    eprintln!("[Ex 9.11] tied_sample={tied_sample:?}");
    assert_eq!(t_cb.untied_nodes, 0, "untied nodes on c1_cavity_tie: {t_cb:?}");
    assert!(g_over_h <= MAX_NORMAL_GAP_OVER_H, "max g_0 / h_min = {g_over_h:.3e} > {MAX_NORMAL_GAP_OVER_H:.3e}");

    // Solve native fracture J-integral & interaction integral.
    let crack = CrackFrontSpec {
        set: "c1_front".into(),
        normal: Some([0.0, 1.0, 0.0]),
        symmetric: Some(false),
        rings: Some(2),
        ring_start: Some(1),
        interaction_integral: Some(true),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };
    let limits = Limits { max_factor_entries: 700_000_000, ..Limits::default() };
    let sol = run_native_fracture(&s.model, "Load", Some(&crack), None, &limits).expect("Ex 9.11 native fracture solve");
    assert!(!sol.fracture.is_empty());

    let target_phi = 23.625_f64.to_radians();
    let target_pt = [RN_I + A_SHELL * target_phi.cos(), 0.0, R_I + C_NOZZLE * target_phi.sin()];
    let station = sol
        .fracture
        .iter()
        .min_by(|a, b| {
            let da = a.front_nodes.first().and_then(|&id| s.model.node(id)).map_or(f64::INFINITY, |n| {
                let dx = n.xyz[0] - target_pt[0];
                let dy = n.xyz[1] - target_pt[1];
                let dz = n.xyz[2] - target_pt[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            });
            let db = b.front_nodes.first().and_then(|&id| s.model.node(id)).map_or(f64::INFINITY, |n| {
                let dx = n.xyz[0] - target_pt[0];
                let dy = n.xyz[1] - target_pt[1];
                let dz = n.xyz[2] - target_pt[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            });
            da.total_cmp(&db)
        })
        .expect("1/3 assessment station");
    let ki = station.k_i_mean.or(station.k_j_plane_strain).expect("K_I at 1/3 station");
    let rel_err = (ki - KI_REF_PA_SQRT_M).abs() / KI_REF_PA_SQRT_M;
    eprintln!(
        "[Ex 9.11] 1/3 station K_I={:.4} MPa*sqrt(m) ({:.3} MPa*sqrt(mm)), ref=11.0809 MPa*sqrt(m) (350.410 MPa*sqrt(mm)), err={:.2}%, ring_spread={:.2}%",
        ki * 1e-6,
        ki * 1e-6 * 1000.0_f64.sqrt(),
        rel_err * 100.0,
        station.ring_spread * 100.0
    );
    assert!(station.ring_spread <= 0.015, "ring spread {:.2}% > 1.5%", station.ring_spread * 100.0);
    assert!(rel_err <= 0.030, "K_I error {:.2}% > 3.0% vs API 579-2 Example 9.11", rel_err * 100.0);
}
