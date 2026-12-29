//! Regression tests for Issue #44 (`A1_medium` `Tet10` mid-side straightening, `unsnapped`
//! concave-cylinder vertices, and dual-mortar coverage overshoot/undershoot) plus a
//! high-aspect-ratio `B1`/`B4`-like curved-pipe cavity test confirming Layer 1's spatial
//! `size_at` tessellation avoids both `MIN_RELATIVE_TOLERANCE` floor clamping and curved-wall
//! triangle explosion.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use fieldcraft_engine::Session;
use fieldcraft_geometry::script_design;
use fieldcraft_model::{Elastic, Formulation, Integration, Material, Procedure, Section, SectionKind, Set, Step};
use fieldcraft_solver::{Limits, diagnose_structural};
use serde_json::json;

const MAX_NORMAL_GAP_M: f64 = 1.0e-6;
const MAX_NORMAL_GAP_OVER_H: f64 = 5.0e-5;
const MIN_COV: f64 = 0.99;
const MAX_COV: f64 = 1.05;
const MAX_COMBINED_ELEMENTS: usize = 50_000;

fn temp_design_path(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fieldcraft-issue44-{tag}-{}-{:?}", std::process::id(), std::thread::current().id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("model.solidcraft")
}

fn attach_elastic_static(s: &mut Session) {
    s.model.add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: 195.0e9, poisson: 0.30 }), ..Material::default() }).unwrap();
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
    s.model.add_step(Step::new("Load", Procedure::Static {}), None).unwrap();
}

fn assert_clean_tie(s: &Session, label: &str) {
    let diag = diagnose_structural(&s.model, &Limits::default()).expect("diagnose_structural");
    let st = diag.ties.iter().find(|t| t.name == "c1_cavity_tie").expect("c1_cavity_tie stats");
    let h_min = st.worst_normal_gap_h_min.unwrap_or(1.0);
    let g_over_h = st.max_normal_gap / h_min;
    eprintln!(
        "[{label}] untied={} neg={} cov=[{:.6}, {:.6}] max_gap={:.3e}m h_min={:.3e}m g0/h_min={:.3e}",
        st.untied_nodes, st.negative_total_nodes, st.min_coverage_ratio, st.max_coverage_ratio, st.max_normal_gap, h_min, g_over_h,
    );
    assert_eq!(st.untied_nodes, 0, "{label}: untied_nodes != 0 ({st:?})");
    assert_eq!(st.negative_total_nodes, 0, "{label}: negative_total_nodes != 0 ({st:?})");
    assert!(st.min_coverage_ratio >= MIN_COV, "{label}: min_cov={} < {MIN_COV}", st.min_coverage_ratio);
    assert!(st.max_coverage_ratio <= MAX_COV, "{label}: max_cov={} > {MAX_COV}", st.max_coverage_ratio);
    assert!(st.max_normal_gap <= MAX_NORMAL_GAP_M, "{label}: max_gap={:.3e} > {MAX_NORMAL_GAP_M:.3e}", st.max_normal_gap);
    assert!(g_over_h <= MAX_NORMAL_GAP_OVER_H, "{label}: g0/h_min={g_over_h:.3e} > {MAX_NORMAL_GAP_OVER_H:.3e}");
}

fn run_a1_medium(tag: &str, explicit_tolerance_mm: Option<f64>) -> Session {
    let script = json!({
        "commands": [
            {
                "command": "solid.box",
                "params": {
                    "length": 200.0,
                    "width": 400.0,
                    "height": 200.0,
                    "corner": [0.0, -200.0, 0.0],
                    "body_name": "Block"
                }
            }
        ]
    });
    let design_bytes = script_design(&script.to_string()).expect("build A1 quarter-symmetry block");
    let path = temp_design_path(tag);
    std::fs::write(&path, design_bytes).unwrap();

    let mut s = Session::default();
    s.execute("geometry.open", &json!({"path": path.to_str().unwrap()})).unwrap();
    let body = s.design.as_ref().unwrap().bodies[0].name.clone();

    let cav_reply = s
        .execute(
            "geometry.crack_cavity",
            &json!({
                "prefix": "c1",
                "host_body": body,
                "r_box": "2.0 mm",
                "curve": {
                    "kind": "constructor",
                    "curve_kind": "quarter_elliptical_corner",
                    "a": "10 mm",
                    "c": "10 mm",
                    "t": "200 mm",
                    "point": ["0 mm", "0 mm", "0 mm"],
                    "tangent": [1.0, 0.0, 0.0],
                    "crack_normal": [0.0, -1.0, 0.0]
                }
            }),
        )
        .expect("geometry.crack_cavity for A1_medium");
    let cav_faces: Vec<&str> = cav_reply["cavity_faces"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    let cav_refs: Vec<_> = cav_faces.iter().map(|f| json!({"body": body, "face": f})).collect();
    s.execute("mesh.size.set", &json!({"name": "cavity_local", "size": 0.38, "faces": cav_refs})).unwrap();

    let mut tet_params = json!({
        "body": body,
        "order": "quadratic",
        "size": 32.0,
        "grading": 0.40
    });
    if let Some(tol) = explicit_tolerance_mm {
        tet_params["tolerance"] = json!(tol);
    }
    let tet_reply = s.execute("mesh.tet.generate", &tet_params).expect("mesh.tet.generate for A1_medium");
    let host_elems = tet_reply["elements"].as_u64().unwrap_or(0) as usize;
    let q = &tet_reply["bodies"][0]["quality"];
    let exact_missing = q["exact_faces_missing"].as_u64().unwrap_or(0);
    let exact_fb = q["exact_fallbacks"].as_u64().unwrap_or(0);
    let unsnapped = q["unsnapped"].as_u64().unwrap_or(0);
    let snap_gap = q["snap_gap"].as_f64().unwrap_or(0.0);
    let straightened = q["straightened"].as_u64().unwrap_or(0);
    eprintln!(
        "[{tag}] host_tet10={host_elems} exact_missing={exact_missing} exact_fb={exact_fb} unsnapped={unsnapped} snap_gap={snap_gap:.3e} straightened={straightened}"
    );
    assert_eq!(exact_missing, 0, "{tag}: exact_faces_missing != 0");
    assert_eq!(exact_fb, 0, "{tag}: exact_fallbacks != 0");
    assert_eq!(unsnapped, 0, "{tag}: unsnapped != 0 (snap_gap={snap_gap:.3e})");
    assert_eq!(snap_gap, 0.0, "{tag}: snap_gap != 0.0");
    assert_eq!(straightened, 0, "{tag}: straightened != 0");

    let cb_reply = s
        .execute(
            "mesh.crack_block",
            &json!({
                "prefix": "c1",
                "n_rings": 4,
                "n_sectors": 8,
                "n_phi": 16,
                "phi_clustering": 1.0
            }),
        )
        .expect("mesh.crack_block for A1_medium");
    assert_eq!(cb_reply["collapsed_wedge_multiplicity"], 3, "{tag}: {cb_reply}");
    assert!(cb_reply["min_jacobian_ratio"].as_f64().unwrap() > 0.0, "{tag}: inverted wedge");

    attach_elastic_static(&mut s);
    s
}

#[test]
fn a1_medium_tet10_curved_midsides_and_mortar_coverage() {
    let mut s = run_a1_medium("a1-medium-default", None);
    assert_clean_tie(&s, "a1-medium-default");

    // Verify headroom under the Phase 2 `0.4 * eps_slit` clamp (`2.84 µm` on B1/B4).
    let mut tie = s.model.tie("c1_cavity_tie").unwrap().clone();
    tie.position_tolerance = Some(2.84e-6);
    s.model.remove_tie("c1_cavity_tie").unwrap();
    s.model.add_tie("c1_cavity_tie", tie).unwrap();
    assert_clean_tie(&s, "a1-medium-phase2-clamp-2.84um");
}

#[test]
fn a1_medium_coarse_explicit_tolerance_layer2_recovery() {
    // Explicit coarse tolerance `0.49 mm` bypasses Layer 1 `size_at`, recreating the 8-triangle
    // coarse cavity tessellation with the 3-boundary-face ear tet + pinched interior star.
    let s = run_a1_medium("a1-medium-coarse-0.49", Some(0.49));
    assert_clean_tie(&s, "a1-medium-coarse-0.49");
}

#[test]
fn b1_b4_curved_pipe_local_tessellation_and_min_tolerance() {
    // Hollow pipe (R_in = 254 mm, t = 25.4 mm, L = 1000 mm, diag ~ 1203 mm) where global
    // `k * h_local` tessellation would hit MIN_RELATIVE_TOLERANCE and explode to 62k-543k tris.
    let script = json!({
        "commands": [
            {
                "command": "solid.cylinder",
                "params": {
                    "radius": 279.4,
                    "height": 1000.0,
                    "axis": [0.0, 0.0, 1.0],
                    "origin": [0.0, 0.0, 0.0],
                    "body_name": "Pipe"
                }
            },
            {
                "command": "solid.cylinder",
                "params": {
                    "radius": 254.0,
                    "height": 1020.0,
                    "axis": [0.0, 0.0, 1.0],
                    "origin": [0.0, 0.0, -10.0],
                    "operation": "cut"
                }
            }
        ]
    });
    let design_bytes = script_design(&script.to_string()).expect("build hollow pipe");
    let path = temp_design_path("b1-pipe");
    std::fs::write(&path, design_bytes).unwrap();

    let mut s = Session::default();
    s.execute("geometry.open", &json!({"path": path.to_str().unwrap()})).unwrap();
    let body = s.design.as_ref().unwrap().bodies[0].name.clone();

    s.execute(
        "geometry.crack_cavity",
        &json!({
            "prefix": "c1",
            "host_body": body,
            "r_box": "0.40 mm",
            "curve": {
                "kind": "constructor",
                "curve_kind": "semi_elliptical_surface",
                "a": "5 mm",
                "c": "25 mm",
                "t": "25.4 mm",
                "point": ["254 mm", "0 mm", "500 mm"],
                "tangent": [0.0, 0.0, 1.0],
                "crack_normal": [0.0, 1.0, 0.0]
            }
        }),
    )
    .expect("geometry.crack_cavity on hollow pipe");

    // Direct Layer 1 check at h_local = 0.15 mm: global scaling `LOCAL_CHORD_RATIO * 0.15 = 0.0075 mm`
    // would fall below `MIN_RELATIVE_TOLERANCE * diag` (~0.0120 mm) and explode the curved pipe to
    // 62k-543k triangles, whereas curvature-aware `tessellate_sized` keeps triangle count bounded.
    let shape = s.design.as_ref().unwrap().body(&body).unwrap();
    let diag = shape.size().unwrap();
    let default_tol = fieldcraft_mesh::DEFAULT_RELATIVE_TOLERANCE * diag;
    assert!(
        fieldcraft_geometry::LOCAL_CHORD_RATIO * 0.15 < fieldcraft_mesh::MIN_RELATIVE_TOLERANCE * diag,
        "test premise: 0.05 * 0.15 mm should fall below MIN_RELATIVE_TOLERANCE * diag ({:.6})",
        fieldcraft_mesh::MIN_RELATIVE_TOLERANCE * diag,
    );
    let base_mesh = shape.tessellate(default_tol).expect("baseline pipe tessellation");
    // Check A: h_local = 0.15 mm on the curved pipe wall away from the cavity succeeds without
    // hitting MIN_RELATIVE_TOLERANCE and refines only the local patch.
    let local_wall_0_15 = |pt: [f64; 3]| {
        let dx = pt[0] - 254.0;
        let dy = pt[1];
        let dz = pt[2] - 200.0;
        if (dx * dx + dy * dy + dz * dz).sqrt() <= 30.0 { 0.15 } else { f64::INFINITY }
    };
    let wall_sized_mesh = shape.tessellate_sized(default_tol, Some(&local_wall_0_15)).expect("localized 0.15 mm pipe-wall tessellation");
    assert!(
        wall_sized_mesh.triangles.len() <= base_mesh.triangles.len() + 5_000,
        "b1-pipe: wall_sized_tris {} > base_tris {} + 5000 (curved-wall explosion)",
        wall_sized_mesh.triangles.len(),
        base_mesh.triangles.len(),
    );

    // Check B: h_local = 0.80 mm around the cavity does not explode non-cavity host pipe faces.
    let local_cav_0_80 = |pt: [f64; 3]| {
        let dx = pt[0] - 254.0;
        let dy = pt[1];
        let dz = pt[2] - 500.0;
        if (dx * dx + dy * dy + dz * dz).sqrt() <= 30.0 { 0.80 } else { f64::INFINITY }
    };
    let cav_sized_mesh = shape.tessellate_sized(default_tol, Some(&local_cav_0_80)).expect("localized 0.80 mm cavity tessellation");
    let faces = shape.faces();
    let count_host_tris = |mesh: &fieldcraft_geometry::SurfaceMesh| {
        mesh.tri_face
            .iter()
            .filter(|&&fi| faces.get(fi as usize).is_none_or(|f| !f.name.starts_with("crack_cavity:") && !f.name.starts_with("crack_wake")))
            .count()
    };
    let base_host_tris = count_host_tris(&base_mesh);
    let sized_host_tris = count_host_tris(&cav_sized_mesh);
    eprintln!(
        "[b1-pipe] diag={diag:.2}mm default_tol={default_tol:.4}mm base_tris={} wall_sized_tris={} cav_sized_tris={} host_tris={base_host_tris}->{sized_host_tris}",
        base_mesh.triangles.len(),
        wall_sized_mesh.triangles.len(),
        cav_sized_mesh.triangles.len(),
    );
    assert!(
        cav_sized_mesh.triangles.len() <= base_mesh.triangles.len() * 2,
        "b1-pipe: cav_sized_tris {} > 2x base_tris {} (curved-wall explosion)",
        cav_sized_mesh.triangles.len(),
        base_mesh.triangles.len(),
    );
    assert!(
        sized_host_tris <= base_host_tris * 2,
        "b1-pipe: sized_host_tris {sized_host_tris} > 2x base_host_tris {base_host_tris} (cavity bled onto host pipe)",
    );
}

#[test]
#[ignore = "heavy: ~53s high-aspect-ratio B1/B4 Tet10 + mortar regression"]
fn b1_b4_high_aspect_ratio_cavity_tet10_and_mortar() {
    // Large-diagonal plate (400 x 600 x 40 mm, diag ~ 722 mm, default_tol ~ 0.722 mm) with a
    // high-aspect-ratio (c/a = 3.0, R_min = 2.67 mm) semi-elliptical surface crack cavity.
    let script = json!({
        "commands": [
            {
                "command": "solid.box",
                "params": {
                    "length": 400.0,
                    "width": 600.0,
                    "height": 40.0,
                    "corner": [-200.0, -300.0, 0.0],
                    "body_name": "Plate"
                }
            }
        ]
    });
    let design_bytes = script_design(&script.to_string()).expect("build large plate");
    let path = temp_design_path("b1-plate");
    std::fs::write(&path, design_bytes).unwrap();

    let mut s = Session::default();
    s.execute("geometry.open", &json!({"path": path.to_str().unwrap()})).unwrap();
    let body = s.design.as_ref().unwrap().bodies[0].name.clone();

    let cav_reply = s
        .execute(
            "geometry.crack_cavity",
            &json!({
                "prefix": "c1",
                "host_body": body,
                "r_box": "1.0 mm",
                "curve": {
                    "kind": "constructor",
                    "curve_kind": "semi_elliptical_surface",
                    "a": "8 mm",
                    "c": "24 mm",
                    "t": "40 mm",
                    "point": ["0 mm", "0 mm", "40 mm"],
                    "tangent": [1.0, 0.0, 0.0],
                    "crack_normal": [0.0, 1.0, 0.0]
                }
            }),
        )
        .expect("geometry.crack_cavity for B1/B4-like plate");
    let eps_slit_m = cav_reply["eps_slit"].as_f64().unwrap();
    let cav_faces: Vec<&str> = cav_reply["cavity_faces"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    let cav_refs: Vec<_> = cav_faces.iter().map(|f| json!({"body": body, "face": f})).collect();
    s.execute("mesh.size.set", &json!({"name": "cavity_local", "size": 0.60, "faces": cav_refs})).unwrap();

    let tet_reply = s
        .execute(
            "mesh.tet.generate",
            &json!({
                "body": body,
                "order": "quadratic",
                "size": 35.0,
                "grading": 0.45
            }),
        )
        .expect("mesh.tet.generate for B1/B4-like plate");
    let host_elems = tet_reply["elements"].as_u64().unwrap_or(0) as usize;
    let q = &tet_reply["bodies"][0]["quality"];
    let exact_missing = q["exact_faces_missing"].as_u64().unwrap_or(0);
    let exact_fb = q["exact_fallbacks"].as_u64().unwrap_or(0);
    let unsnapped = q["unsnapped"].as_u64().unwrap_or(0);
    let snap_gap = q["snap_gap"].as_f64().unwrap_or(0.0);
    let straightened = q["straightened"].as_u64().unwrap_or(0);
    eprintln!(
        "[b1-plate-c-over-a-3] host_tet10={host_elems} eps_slit={eps_slit_m:.3e} exact_missing={exact_missing} exact_fb={exact_fb} unsnapped={unsnapped} snap_gap={snap_gap:.3e} straightened={straightened}"
    );
    assert_eq!(exact_missing, 0, "b1-plate-c-over-a-3: exact_faces_missing != 0");
    assert_eq!(exact_fb, 0, "b1-plate-c-over-a-3: exact_fallbacks != 0");
    assert_eq!(unsnapped, 0, "b1-plate-c-over-a-3: unsnapped != 0 (snap_gap={snap_gap:.3e})");
    assert_eq!(snap_gap, 0.0, "b1-plate-c-over-a-3: snap_gap != 0.0");
    assert_eq!(straightened, 0, "b1-plate-c-over-a-3: straightened != 0");

    let cb_reply = s
        .execute(
            "mesh.crack_block",
            &json!({
                "prefix": "c1",
                "n_rings": 4,
                "n_sectors": 8,
                "n_phi": 16
            }),
        )
        .expect("mesh.crack_block for B1/B4-like plate");
    assert_eq!(cb_reply["collapsed_wedge_multiplicity"], 3, "b1-plate-c-over-a-3: {cb_reply}");
    assert!(cb_reply["min_jacobian_ratio"].as_f64().unwrap() > 0.0, "b1-plate-c-over-a-3: inverted wedge");
    let total_elems = s.model.elements().len();
    eprintln!("[b1-plate-c-over-a-3] total_elems={total_elems}");
    assert!(total_elems <= MAX_COMBINED_ELEMENTS, "b1-plate-c-over-a-3: total_elems {total_elems} > {MAX_COMBINED_ELEMENTS}");

    attach_elastic_static(&mut s);
    assert_clean_tie(&s, "b1-plate-c-over-a-3");
}
