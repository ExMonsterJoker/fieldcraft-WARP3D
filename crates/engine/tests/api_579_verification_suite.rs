//! API 579-2 Fracture Mechanics Code & Benchmark Verification Suite (`ASME V&V 10.1-2012`).
//!
//! Phase 1 implements **Benchmark B0a / B0b** (embedded penny-shaped crack, Sneddon 1946):
//! - Uses a `1/4`-symmetry solid block `x ∈ [0, 200 mm], y ∈ [-200, 200 mm], z ∈ [0, 200 mm]`
//!   (`L / a = 20`) so the full-360° `Hex20` crack block and `±r_box` / `±eps_slit` CAD cavity
//!   run through the exact production pipeline (`geometry.crack_cavity` -> `mesh.tet.generate` ->
//!   `mesh.crack_block` -> `run_native_fracture`) used by B1–B4 and Ex 9.11.
//! - Uses the `quarter_elliptical_corner` constructor (`a = c = 10 mm`) with `point = [0, 0, 0]`,
//!   `tangent = [1, 0, 0]`, and `crack_normal = [0, -1, 0]`, so the quarter-circle front lies on
//!   `y = 0` at `p(φ) = [a cos(φ), 0, a sin(φ)]` for `φ ∈ [0°, 90°]`.
//! - Symmetry BCs `u_x = 0` on `x = 0` and `u_z = 0` on `z = 0` are applied to **both** host `Tet10`
//!   and crack-block `Hex20` nodes (the two end planes are symmetry planes, not free surfaces).
//! - **B0a:** remote tension `σ_yy = 100.0 MPa` on `y = ±200 mm`, `p_c = 0` (inactive).
//! - **B0b:** Bueckner uniform crack-face pressure `p_c = 100.0 MPa` on the exact cloned mesh,
//!   remote traction `σ_yy = 0`.
//! - Omits `phi_clustering` in `mesh.crack_block` so the production default (`1.75`) is exercised.
//!
//! Exact closed-form reference (Sneddon, 1946):
//! `K_I = (2 / π) * σ * sqrt(π * a) = 11.28379167 MPa·√m` (`356.824823 MPa·√mm`).
//!
//! Run in WSL using the optimized test profile:
//! `cargo test -p fieldcraft-engine --test api_579_verification_suite -- --ignored --nocapture --test-threads=1`

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::path::PathBuf;
use std::time::Instant;

use fieldcraft_engine::Session;
use fieldcraft_engine::native_fracture::run_native_fracture;
use fieldcraft_geometry::script_design;
use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Formulation, Integration, Load, Material, Procedure, Section, SectionKind, Set, Step,
    Target,
};
use fieldcraft_solver::{Limits, diagnose_structural};
use fracture_engine::{CrackFrontSpec, CrackFunctionType};
use serde_json::json;

const MAX_COMBINED_ELEMENTS: usize = 50_000;
const B0_E_MOD_PA: f64 = 195.0e9;
const B0_NU: f64 = 0.30;
const B0_LOAD_PA: f64 = 100.0e6;
const B0_A_M: f64 = 0.010;
const B0_HALF_L_MM: f64 = 200.0;
const B0_HALF_L_M: f64 = 0.200;
const B0_R_BOX_MM: f64 = 4.0;
const MIN_TRANSITION_RINGS: usize = 2;

// Sneddon's 11.2838 MPa·√m is the infinite-medium closed form, whereas B0 models a finite
// `L / a = 20` cube with free outer faces at `x = L, z = L`, so the `+0.15%` asymptote
// (`+0.350% -> +0.181% -> +0.155%`) is expected finite-domain bias (plus the minor curved-wall
// chord residual tracked in #49).
const B0_MAX_ERR_INTERIOR: f64 = 0.005; // 0.50%
const B0_MAX_ERR_ENDPOINT: f64 = 0.0075; // 0.75%
const B0_MAX_KI_KJ_DELTA: f64 = 0.0015; // 0.15%
const B0_MAX_SUPERPOSITION_DELTA: f64 = 0.002; // 0.20%
const B0_MAX_RING_SPREAD_FINE: f64 = 0.0025; // 0.25%
const B0_MAX_RING_SPREAD_COARSE: f64 = 0.005; // 0.50%
const B0_MAX_MODE_PURITY_MPA_SQRT_M: f64 = 0.01; // 0.01 MPa·√m
const B0_MAX_GAP_M: f64 = 1.0e-6;
// Default `phi_clustering = 1.75` concentrates circumferential spacing near 0°/90° to
// `h_min ≈ 0.50 mm` at `n_phi = 12`, so `g0/h_min` on coarse is slightly above `1.0e-3`
// even though `max_gap = 6.43e-7 m <= 1.0e-6 m`.
const B0_MAX_GAP_OVER_H_COARSE: f64 = 1.5e-3;
const B0_MAX_GAP_OVER_H_REFINED: f64 = 5.0e-4;
const B0_COV_MIN: f64 = 0.99;
const B0_COV_MAX: f64 = 1.05;
const B0_CAUCHY_EPS: f64 = 0.001; // 0.10%
const B0_INTERIOR_PHI_MIN_DEG: f64 = 15.0;
const B0_INTERIOR_PHI_MAX_DEG: f64 = 75.0;
const B0_ENDPOINT_TOL_DEG: f64 = 1.0e-3;

fn sneddon_penny_ki_mpa_sqrt_m(sigma_pa: f64, a_m: f64) -> f64 {
    ((2.0 / PI) * sigma_pa * (PI * a_m).sqrt()) * 1.0e-6
}

fn temp_design_path(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fieldcraft-api579-vv-{tag}-{}-{:?}", std::process::id(), std::thread::current().id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("model.solidcraft")
}

#[derive(Clone, Copy, Debug)]
struct B0MeshConfig {
    label: &'static str,
    cavity_size_mm: f64,
    far_size_mm: f64,
    grading: f64,
    n_rings: usize,
    n_sectors: usize,
    n_phi: usize,
}

// Under default `phi_clustering = 1.75`, the two interior 22.5°/67.5° biarc knots fall within
// `0.25 * ds_local` on `coarse` (`n_phi = 12`) and snap cleanly (`n_elem_phi = 12`), whereas on
// `medium` (`n_phi = 16`) and `fine` (`n_phi = 20`) they sit outside the snap band and are
// inserted as 2 non-sliver knot stations (`n_elem_phi = 18` and `22`).
const B0_COARSE: B0MeshConfig =
    B0MeshConfig { label: "coarse", cavity_size_mm: 1.40, far_size_mm: 45.0, grading: 0.45, n_rings: 4, n_sectors: 8, n_phi: 12 };
const B0_MEDIUM: B0MeshConfig =
    B0MeshConfig { label: "medium", cavity_size_mm: 1.00, far_size_mm: 32.0, grading: 0.40, n_rings: 6, n_sectors: 12, n_phi: 16 };
const B0_FINE: B0MeshConfig =
    B0MeshConfig { label: "fine", cavity_size_mm: 0.75, far_size_mm: 26.0, grading: 0.35, n_rings: 8, n_sectors: 16, n_phi: 20 };

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum B0LoadMode {
    RemoteTension,
    CrackFacePressure,
}

#[derive(Clone, Debug)]
struct B0MeshMeta {
    cfg: B0MeshConfig,
    host_tet10: usize,
    cb_hex20: usize,
    n_elem_phi: usize,
    exact_faces_missing: u64,
    exact_fallbacks: u64,
    unsnapped: u64,
    tet_straightened: u64,
    cavity_straightened: bool,
    min_jac: f64,
    eps_slit_m: f64,
    r_box_m: f64,
    build_secs: f64,
}

#[derive(Clone, Debug)]
struct B0StationSample {
    phi_deg: f64,
    k_i: f64,
    k_j_ps: f64,
    k_ii: f64,
    k_iii: f64,
    ring_spread: f64,
    summary_rings: Vec<(usize, f64)>,
}

#[derive(Clone, Debug)]
struct B0RunResult {
    case_label: String,
    mesh: B0MeshMeta,
    total_elems: usize,
    untied_nodes: usize,
    negative_total_nodes: usize,
    min_cov: f64,
    max_cov: f64,
    g0_over_h_min: f64,
    max_gap_m: f64,
    stations: Vec<B0StationSample>,
    full_ki_mean: f64,
    full_ki_min: f64,
    full_ki_max: f64,
    full_ring_spread: f64,
    interior_ki_mean: f64,
    interior_ki_min: f64,
    interior_ki_max: f64,
    interior_ring_spread: f64,
    interior_stations: usize,
    max_interior_err: f64,
    max_interior_ki_kj: f64,
    max_interior_kii: f64,
    max_interior_kiii: f64,
    ki_ref: f64,
    signed_err_interior: f64,
    solve_secs: f64,
}

impl B0RunResult {
    fn print_summary_line(&self) {
        eprintln!(
            "{} | host_tet10={} | hex20={} | total={} | n_elem_phi={} | g0/h_min={:.3e} | ring_spread={:.3}% | K_I_mean={:.4} | K_I_ref={:.4} | signed_err_%={:+.3}%",
            self.case_label,
            self.mesh.host_tet10,
            self.mesh.cb_hex20,
            self.total_elems,
            self.mesh.n_elem_phi,
            self.g0_over_h_min,
            self.interior_ring_spread * 100.0,
            self.interior_ki_mean,
            self.ki_ref,
            self.signed_err_interior * 100.0,
        );
    }

    fn print_details(&self) {
        let full_uniformity = if self.full_ki_mean.abs() > 0.0 { (self.full_ki_max - self.full_ki_min) / self.full_ki_mean } else { 0.0 };
        let int_uniformity =
            if self.interior_ki_mean.abs() > 0.0 { (self.interior_ki_max - self.interior_ki_min) / self.interior_ki_mean } else { 0.0 };
        eprintln!(
            "  [detail {}] r_box={:.4e} eps_slit={:.4e} min_jac={:.4} cov=[{:.6}, {:.6}] max_gap={:.3e}m exact_missing={} exact_fb={} unsnapped={} tet_str={} cb_str={} untied={} neg={} build={:.2}s solve={:.2}s",
            self.case_label,
            self.mesh.r_box_m,
            self.mesh.eps_slit_m,
            self.mesh.min_jac,
            self.min_cov,
            self.max_cov,
            self.max_gap_m,
            self.mesh.exact_faces_missing,
            self.mesh.exact_fallbacks,
            self.mesh.unsnapped,
            self.mesh.tet_straightened,
            self.mesh.cavity_straightened,
            self.untied_nodes,
            self.negative_total_nodes,
            self.mesh.build_secs,
            self.solve_secs,
        );
        eprintln!(
            "  [front  {}] full({}): mean={:.4} [{:.4}, {:.4}] unif={:.3}% max_spread={:.3}% | interior 15..75deg({}): mean={:.4} [{:.4}, {:.4}] unif={:.3}% max_spread={:.3}% max_err={:.3}% max|KI-KJ|={:.4}% max|KII|={:.4} max|KIII|={:.4}",
            self.case_label,
            self.stations.len(),
            self.full_ki_mean,
            self.full_ki_min,
            self.full_ki_max,
            full_uniformity * 100.0,
            self.full_ring_spread * 100.0,
            self.interior_stations,
            self.interior_ki_mean,
            self.interior_ki_min,
            self.interior_ki_max,
            int_uniformity * 100.0,
            self.interior_ring_spread * 100.0,
            self.max_interior_err * 100.0,
            self.max_interior_ki_kj * 100.0,
            self.max_interior_kii,
            self.max_interior_kiii,
        );
        for target_phi in [0.0_f64, 45.0, 90.0] {
            if let Some(st) = self.stations.iter().min_by(|a, b| (a.phi_deg - target_phi).abs().total_cmp(&(b.phi_deg - target_phi).abs())) {
                let err_pct = (st.k_i - self.ki_ref) / self.ki_ref * 100.0;
                let rings_str: Vec<String> = st.summary_rings.iter().map(|(r, v)| format!("R{r}:{v:.4}")).collect();
                eprintln!(
                    "  [phi{target_phi:02.0}  {}] phi={:.2}deg K_I={:.5} ({err_pct:+.3}%) K_J_ps={:.5} K_II={:.5} K_III={:.5} spread={:.4}% rings=[{}]",
                    self.case_label,
                    st.phi_deg,
                    st.k_i,
                    st.k_j_ps,
                    st.k_ii,
                    st.k_iii,
                    st.ring_spread * 100.0,
                    rings_str.join(", "),
                );
            }
        }
    }
}

/// Builds a shared B0 meshed `Session` (`geometry.crack_cavity` -> `mesh.tet.generate` ->
/// `mesh.crack_block`) once per refinement level so B0a and B0b solve on bit-identical cloned meshes.
fn build_b0_base_session(cfg: B0MeshConfig) -> (Session, B0MeshMeta) {
    let t_build = Instant::now();
    let script = json!({
        "commands": [
            {
                "command": "solid.box",
                "params": {
                    "length": B0_HALF_L_MM,
                    "width": 2.0 * B0_HALF_L_MM,
                    "height": B0_HALF_L_MM,
                    "corner": [0.0, -B0_HALF_L_MM, 0.0],
                    "body_name": "Block"
                }
            }
        ]
    });
    let design_bytes = script_design(&script.to_string()).expect("build B0 quarter-symmetry block");
    let path = temp_design_path(&format!("b0-{}", cfg.label));
    std::fs::write(&path, design_bytes).unwrap();

    let mut s = Session::default();
    let open_res = s.execute("geometry.open", &json!({"path": path.to_str().unwrap()}));
    if let Some(dir) = path.parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
    open_res.unwrap();
    let body = s.design.as_ref().unwrap().bodies[0].name.clone();

    let cav_reply = s
        .execute(
            "geometry.crack_cavity",
            &json!({
                "prefix": "c1",
                "host_body": body,
                "r_box": format!("{} mm", B0_R_BOX_MM),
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
        .expect("geometry.crack_cavity for B0");
    let eps_slit_m = cav_reply["eps_slit"].as_f64().unwrap_or(0.0);
    let r_box_m = cav_reply["r_box"].as_f64().unwrap_or(0.0);
    let cav_faces: Vec<&str> = cav_reply["cavity_faces"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    assert!(!cav_faces.is_empty(), "expected tagged cavity faces for B0");
    let cav_refs: Vec<_> = cav_faces.iter().map(|f| json!({"body": body, "face": f})).collect();
    s.execute("mesh.size.set", &json!({"name": "cavity_local", "size": cfg.cavity_size_mm, "faces": cav_refs})).unwrap();

    let tet_reply = s
        .execute(
            "mesh.tet.generate",
            &json!({
                "body": body,
                "order": "quadratic",
                "size": cfg.far_size_mm,
                "grading": cfg.grading
            }),
        )
        .expect("mesh.tet.generate for B0");
    let host_tet10 = tet_reply["elements"].as_u64().unwrap_or(0) as usize;
    let q = &tet_reply["bodies"][0]["quality"];
    let exact_faces_missing = q["exact_faces_missing"].as_u64().unwrap_or(0);
    let exact_fallbacks = q["exact_fallbacks"].as_u64().unwrap_or(0);
    let unsnapped = q["unsnapped"].as_u64().unwrap_or(0);
    let tet_straightened = q["straightened"].as_u64().unwrap_or(0);

    // Omit `phi_clustering` so the production default (1.75) is exercised.
    let cb_reply = s
        .execute(
            "mesh.crack_block",
            &json!({
                "prefix": "c1",
                "n_rings": cfg.n_rings,
                "n_sectors": cfg.n_sectors,
                "n_phi": cfg.n_phi,
                "crack_face_pressure": format!("{} Pa", B0_LOAD_PA)
            }),
        )
        .expect("mesh.crack_block for B0");
    assert_eq!(cb_reply["collapsed_wedge_multiplicity"], 3, "cb_reply: {cb_reply}");
    let min_jac = cb_reply["min_jacobian_ratio"].as_f64().unwrap();
    let cavity_straightened = cb_reply["cavity_straightened"].as_bool().unwrap_or(false);
    let cb_hex20 = cb_reply["elements"].as_u64().unwrap_or(0) as usize;
    let ring_sector_denom = (cfg.n_rings + MIN_TRANSITION_RINGS) * cfg.n_sectors;
    assert_eq!(cb_hex20 % ring_sector_denom, 0, "b0-{}: cb_hex20 ({cb_hex20}) not divisible by {ring_sector_denom}", cfg.label);
    let n_elem_phi = cb_hex20 / ring_sector_denom;
    let build_secs = t_build.elapsed().as_secs_f64();

    eprintln!(
        "  [mesh b0-{}] cavity_size={:.2}mm far_size={:.1}mm host_tet10={host_tet10} cb_hex20={cb_hex20} n_elem_phi={n_elem_phi} total={} tet_str={tet_straightened} cb_str={cavity_straightened} build={build_secs:.2}s",
        cfg.label,
        cfg.cavity_size_mm,
        cfg.far_size_mm,
        s.model.elements().len(),
    );

    let meta = B0MeshMeta {
        cfg,
        host_tet10,
        cb_hex20,
        n_elem_phi,
        exact_faces_missing,
        exact_fallbacks,
        unsnapped,
        tet_straightened,
        cavity_straightened,
        min_jac,
        eps_slit_m,
        r_box_m,
        build_secs,
    };
    (s, meta)
}

fn configure_b0_model(s: &mut Session, mode: B0LoadMode) -> (usize, usize, usize, usize) {
    s.model
        .add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: B0_E_MOD_PA, poisson: B0_NU }), ..Material::default() })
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

    let mut hex_nodes = BTreeSet::new();
    for elem in s.model.elements().values() {
        if elem.kind == ElementKind::Hex20 {
            hex_nodes.extend(elem.nodes.iter().copied());
        }
    }

    let mut sym_x = BTreeSet::new();
    let mut sym_z = BTreeSet::new();
    let mut sym_x_hex = 0usize;
    let mut sym_x_tet = 0usize;
    let mut sym_z_hex = 0usize;
    let mut sym_z_tet = 0usize;
    let mut far_y_node: Option<(u32, f64)> = None;

    for (&nid, node) in s.model.nodes() {
        let [x, y, z] = node.xyz;
        if x.abs() < 1.0e-5 {
            sym_x.insert(nid);
            if hex_nodes.contains(&nid) {
                sym_x_hex += 1;
            } else {
                sym_x_tet += 1;
            }
        }
        if z.abs() < 1.0e-5 {
            sym_z.insert(nid);
            if hex_nodes.contains(&nid) {
                sym_z_hex += 1;
            } else {
                sym_z_tet += 1;
            }
        }
        let dist = ((x - B0_HALF_L_M).powi(2) + y.powi(2) + (z - B0_HALF_L_M).powi(2)).sqrt();
        if far_y_node.is_none_or(|(_, best)| dist < best) {
            far_y_node = Some((nid, dist));
        }
    }

    assert!(sym_x_tet > 0 && sym_x_hex > 0, "expected x=0 symmetry on both Tet10 ({sym_x_tet}) and Hex20 ({sym_x_hex})");
    assert!(sym_z_tet > 0 && sym_z_hex > 0, "expected z=0 symmetry on both Tet10 ({sym_z_tet}) and Hex20 ({sym_z_hex})");
    let fix_y_nid = far_y_node.expect("far y=0 rigid-body restraint node").0;

    s.model.add_set("sym_x0", Set { nodes: sym_x.into_iter().collect(), ..Set::default() }).unwrap();
    s.model.add_set("sym_z0", Set { nodes: sym_z.into_iter().collect(), ..Set::default() }).unwrap();
    s.model.add_set("fix_y0", Set { nodes: vec![fix_y_nid], ..Set::default() }).unwrap();

    s.model
        .add_boundary_condition(
            "bc_sym_x",
            BoundaryCondition::Displacement { target: Target::Set("sym_x0".into()), values: [Some(0.0), None, None, None, None, None] },
        )
        .unwrap();
    s.model
        .add_boundary_condition(
            "bc_sym_z",
            BoundaryCondition::Displacement { target: Target::Set("sym_z0".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
    s.model
        .add_boundary_condition(
            "bc_fix_y",
            BoundaryCondition::Displacement { target: Target::Set("fix_y0".into()), values: [None, Some(0.0), None, None, None, None] },
        )
        .unwrap();

    let mut step = Step::new("Load", Procedure::Static {});
    for bc in ["bc_sym_x", "bc_sym_z", "bc_fix_y"] {
        step.boundary_conditions.insert(bc.into());
    }

    match mode {
        B0LoadMode::RemoteTension => {
            let mut face_owner_count: BTreeMap<[u32; 3], usize> = BTreeMap::new();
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
            let mut end_faces = Vec::new();
            for (&eid, elem) in s.model.elements() {
                if elem.kind != ElementKind::Tet10 {
                    continue;
                }
                for (fi, fc) in elem.kind.faces().iter().enumerate() {
                    let mut key = [elem.nodes[fc[0]], elem.nodes[fc[1]], elem.nodes[fc[2]]];
                    key.sort_unstable();
                    if face_owner_count.get(&key).copied().unwrap_or(0) != 1 {
                        continue;
                    }
                    let on_y_end = fc.iter().all(|&li| {
                        elem.nodes.get(li).and_then(|&nid| s.model.node(nid)).is_some_and(|n| (n.xyz[1].abs() - B0_HALF_L_M).abs() < 1.0e-4)
                    });
                    if on_y_end {
                        end_faces.push(ElementFace { element: eid, face: (fi + 1) as u8 });
                    }
                }
            }
            assert!(!end_faces.is_empty(), "expected y = ±200 mm remote tension faces");
            s.model.add_set("remote_y_ends", Set { faces: end_faces, ..Set::default() }).unwrap();
            s.model.add_load("remote_tension", Load::Pressure { set: "remote_y_ends".into(), magnitude: -B0_LOAD_PA }).unwrap();
            step.loads.insert("remote_tension".into());
        }
        B0LoadMode::CrackFacePressure => {
            assert!(s.model.load("c1_crack_face_pressure").is_some(), "expected c1_crack_face_pressure from mesh.crack_block for B0b");
            step.loads.insert("c1_crack_face_pressure".into());
        }
    }

    s.model.add_step(step, None).unwrap();
    (sym_x_tet, sym_x_hex, sym_z_tet, sym_z_hex)
}

fn solve_b0_on_base(base: &Session, mesh: &B0MeshMeta, mode: B0LoadMode) -> B0RunResult {
    let mode_tag = match mode {
        B0LoadMode::RemoteTension => "B0a",
        B0LoadMode::CrackFacePressure => "B0b",
    };
    let case_label = format!("{mode_tag}_{}", mesh.cfg.label);
    let mut s = base.clone();
    let total_elems = s.model.elements().len();
    let (sx_tet, sx_hex, sz_tet, sz_hex) = configure_b0_model(&mut s, mode);
    eprintln!("[{case_label}] sym_x=(tet:{sx_tet}, hex:{sx_hex}) sym_z=(tet:{sz_tet}, hex:{sz_hex})");

    let limits = Limits { max_factor_entries: 900_000_000, ..Limits::default() };
    let diag = diagnose_structural(&s.model, &limits).expect("diagnose_structural B0");
    let t_cb = diag.ties.iter().find(|t| t.name == "c1_cavity_tie").expect("c1_cavity_tie stats");
    let h_min = t_cb.worst_normal_gap_h_min.unwrap_or(1.0);
    let g0_over_h_min = t_cb.max_normal_gap / h_min;

    let max_ring = mesh.cfg.n_rings - 1;
    let crack = CrackFrontSpec {
        set: "c1_front".into(),
        normal: Some([0.0, -1.0, 0.0]),
        symmetric: Some(false),
        rings: Some(max_ring),
        ring_start: Some(1),
        interaction_integral: Some(true),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };
    let t_solve = Instant::now();
    let sol = run_native_fracture(&s.model, "Load", Some(&crack), None, &limits).expect("B0 native fracture solve");
    let solve_secs = t_solve.elapsed().as_secs_f64();
    assert!(!sol.fracture.is_empty(), "expected fracture stations for {case_label}");

    let ki_ref = sneddon_penny_ki_mpa_sqrt_m(B0_LOAD_PA, B0_A_M);
    let mut stations = Vec::with_capacity(sol.fracture.len());
    for st in &sol.fracture {
        let k_i = st.k_i_mean.unwrap_or_else(|| panic!("{case_label}: missing k_i_mean")) * 1.0e-6;
        let k_j_ps = st.k_j_plane_strain.unwrap_or_else(|| panic!("{case_label}: missing k_j_plane_strain")) * 1.0e-6;
        let k_ii = st.k_ii_mean.unwrap_or_else(|| panic!("{case_label}: missing k_ii_mean")) * 1.0e-6;
        let k_iii = st.k_iii_mean.unwrap_or_else(|| panic!("{case_label}: missing k_iii_mean")) * 1.0e-6;
        let xyz = st.front_nodes.first().and_then(|&id| s.model.node(id)).map(|n| n.xyz).expect("station front node xyz");
        let phi_deg = xyz[2].atan2(xyz[0]).to_degrees();
        let summary_rings: Vec<(usize, f64)> = st
            .rings
            .iter()
            .filter(|r| r.ring >= 2 && r.ring <= max_ring)
            .map(|r| (r.ring, r.k_i.unwrap_or_else(|| panic!("{case_label}: missing ring {} k_i", r.ring)) * 1.0e-6))
            .collect();
        assert!(
            summary_rings.len() >= 2,
            "{case_label} phi={phi_deg:.2}deg: expected >= 2 summary rings in 2..={max_ring}, got {}",
            summary_rings.len()
        );
        let ring_spread = st.ring_spread.expect("B0 ring_spread");
        stations.push(B0StationSample { phi_deg, k_i, k_j_ps, k_ii, k_iii, ring_spread, summary_rings });
    }

    let stats = |vals: &[f64]| -> (f64, f64, f64) {
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (mean, mn, mx)
    };

    let full_kis: Vec<f64> = stations.iter().map(|st| st.k_i).collect();
    let full_ring_spread = stations.iter().map(|st| st.ring_spread).fold(0.0_f64, f64::max);
    let (full_ki_mean, full_ki_min, full_ki_max) = stats(&full_kis);

    let interior: Vec<&B0StationSample> =
        stations.iter().filter(|st| (B0_INTERIOR_PHI_MIN_DEG..=B0_INTERIOR_PHI_MAX_DEG).contains(&st.phi_deg)).collect();
    assert!(!interior.is_empty(), "no interior (15..75 deg) K_I stations for {case_label}");
    let int_kis: Vec<f64> = interior.iter().map(|st| st.k_i).collect();
    let (interior_ki_mean, interior_ki_min, interior_ki_max) = stats(&int_kis);
    let interior_ring_spread = interior.iter().map(|st| st.ring_spread).fold(0.0_f64, f64::max);
    let max_interior_err = interior.iter().map(|st| (st.k_i - ki_ref).abs() / ki_ref).fold(0.0_f64, f64::max);
    let max_interior_ki_kj = interior.iter().map(|st| (st.k_i - st.k_j_ps).abs() / st.k_j_ps.abs()).fold(0.0_f64, f64::max);
    let max_interior_kii = interior.iter().map(|st| st.k_ii.abs()).fold(0.0_f64, f64::max);
    let max_interior_kiii = interior.iter().map(|st| st.k_iii.abs()).fold(0.0_f64, f64::max);
    let interior_stations = interior.len();
    let signed_err_interior = (interior_ki_mean - ki_ref) / ki_ref;

    let res = B0RunResult {
        case_label,
        mesh: mesh.clone(),
        total_elems,
        untied_nodes: t_cb.untied_nodes,
        negative_total_nodes: t_cb.negative_total_nodes,
        min_cov: t_cb.min_coverage_ratio,
        max_cov: t_cb.max_coverage_ratio,
        g0_over_h_min,
        max_gap_m: t_cb.max_normal_gap,
        stations,
        full_ki_mean,
        full_ki_min,
        full_ki_max,
        full_ring_spread,
        interior_ki_mean,
        interior_ki_min,
        interior_ki_max,
        interior_ring_spread,
        interior_stations,
        max_interior_err,
        max_interior_ki_kj,
        max_interior_kii,
        max_interior_kiii,
        ki_ref,
        signed_err_interior,
        solve_secs,
    };
    res.print_summary_line();
    res.print_details();
    res
}

fn assert_geometry_and_tie_health(res: &B0RunResult, expect_exact_n_phi: Option<usize>, max_g0_over_h: f64) {
    let lbl = &res.case_label;
    assert_eq!(res.mesh.exact_faces_missing, 0, "{lbl}: exact_faces_missing != 0");
    assert_eq!(res.mesh.exact_fallbacks, 0, "{lbl}: exact_fallbacks != 0");
    assert_eq!(res.mesh.unsnapped, 0, "{lbl}: unsnapped != 0");
    assert_eq!(res.mesh.tet_straightened, 0, "{lbl}: tet_straightened != 0");
    assert!(!res.mesh.cavity_straightened, "{lbl}: cavity_straightened == true");
    assert_eq!(res.untied_nodes, 0, "{lbl}: untied_nodes != 0");
    assert_eq!(res.negative_total_nodes, 0, "{lbl}: negative_total_nodes != 0");
    assert!(res.mesh.min_jac > 0.0, "{lbl}: min_jac {} <= 0.0", res.mesh.min_jac);
    assert!(res.total_elems <= MAX_COMBINED_ELEMENTS, "{lbl}: total_elems {} > {MAX_COMBINED_ELEMENTS}", res.total_elems);
    assert!(
        res.min_cov >= B0_COV_MIN && res.max_cov <= B0_COV_MAX,
        "{lbl}: cov [{:.6}, {:.6}] outside [{B0_COV_MIN}, {B0_COV_MAX}]",
        res.min_cov,
        res.max_cov
    );
    assert!(res.max_gap_m <= B0_MAX_GAP_M, "{lbl}: max_gap {:.3e} m > {B0_MAX_GAP_M:.3e} m", res.max_gap_m);
    assert!(res.g0_over_h_min <= max_g0_over_h, "{lbl}: g0/h_min {:.3e} > {max_g0_over_h:.3e}", res.g0_over_h_min);
    assert!(res.mesh.n_elem_phi >= res.mesh.cfg.n_phi, "{lbl}: n_elem_phi ({}) < n_phi ({})", res.mesh.n_elem_phi, res.mesh.cfg.n_phi);
    if let Some(expected) = expect_exact_n_phi {
        assert_eq!(res.mesh.n_elem_phi, expected, "{lbl}: expected exact n_elem_phi == {expected}, got {}", res.mesh.n_elem_phi);
    }
}

fn assert_pointwise_superposition(label: &str, b0a: &B0RunResult, b0b: &B0RunResult) {
    assert_eq!(b0a.stations.len(), b0b.stations.len(), "{label}: station count mismatch ({} vs {})", b0a.stations.len(), b0b.stations.len());
    let mut max_ki_diff = 0.0_f64;
    let mut max_kj_diff = 0.0_f64;
    let mut worst_ki_phi = 0.0_f64;
    let mut worst_kj_phi = 0.0_f64;
    let mut matched = 0usize;
    for (sa, sb) in b0a.stations.iter().zip(&b0b.stations) {
        assert!((sa.phi_deg - sb.phi_deg).abs() < 1.0e-6, "{label}: station phi mismatch ({:.6} vs {:.6} deg)", sa.phi_deg, sb.phi_deg);
        if (B0_INTERIOR_PHI_MIN_DEG..=B0_INTERIOR_PHI_MAX_DEG).contains(&sa.phi_deg) {
            matched += 1;
            let ki_diff = (sb.k_i - sa.k_i).abs() / sa.k_i.abs();
            let kj_diff = (sb.k_j_ps - sa.k_j_ps).abs() / sa.k_j_ps.abs();
            if ki_diff > max_ki_diff {
                max_ki_diff = ki_diff;
                worst_ki_phi = sa.phi_deg;
            }
            if kj_diff > max_kj_diff {
                max_kj_diff = kj_diff;
                worst_kj_phi = sa.phi_deg;
            }
        }
    }
    assert!(matched > 0, "{label}: no matched interior stations");
    eprintln!(
        "  [superposition {label}] matched={matched} max|B0b-B0a|/B0a: K_I={:.4}% (@{worst_ki_phi:.2}deg) K_J_ps={:.4}% (@{worst_kj_phi:.2}deg) (gate <= {:.2}%)",
        max_ki_diff * 100.0,
        max_kj_diff * 100.0,
        B0_MAX_SUPERPOSITION_DELTA * 100.0,
    );
    assert!(
        max_ki_diff <= B0_MAX_SUPERPOSITION_DELTA,
        "{label}: max pointwise |K_I_B0b - K_I_B0a| / |K_I_B0a| = {:.4}% at {worst_ki_phi:.2}deg > {:.2}%",
        max_ki_diff * 100.0,
        B0_MAX_SUPERPOSITION_DELTA * 100.0
    );
    assert!(
        max_kj_diff <= B0_MAX_SUPERPOSITION_DELTA,
        "{label}: max pointwise |K_J_B0b - K_J_B0a| / |K_J_B0a| = {:.4}% at {worst_kj_phi:.2}deg > {:.2}%",
        max_kj_diff * 100.0,
        B0_MAX_SUPERPOSITION_DELTA * 100.0
    );
}

fn assert_fine_accuracy_and_rings(res: &B0RunResult) {
    let lbl = &res.case_label;
    assert!(res.interior_stations >= 3, "{lbl}: expected >= 3 interior stations (15..75 deg), got {}", res.interior_stations);
    assert!(
        res.interior_ring_spread <= B0_MAX_RING_SPREAD_FINE,
        "{lbl}: interior ring_spread {:.3}% > {:.2}%",
        res.interior_ring_spread * 100.0,
        B0_MAX_RING_SPREAD_FINE * 100.0
    );

    for st in &res.stations {
        if (B0_INTERIOR_PHI_MIN_DEG..=B0_INTERIOR_PHI_MAX_DEG).contains(&st.phi_deg) {
            let err = (st.k_i - res.ki_ref).abs() / res.ki_ref;
            assert!(
                err <= B0_MAX_ERR_INTERIOR,
                "{lbl} phi={:.2}deg: pointwise |err| = {:.3}% > {:.2}%",
                st.phi_deg,
                err * 100.0,
                B0_MAX_ERR_INTERIOR * 100.0
            );
            for &(ring, k_r) in &st.summary_rings {
                let r_err = (k_r - res.ki_ref).abs() / res.ki_ref;
                assert!(
                    r_err <= B0_MAX_ERR_INTERIOR,
                    "{lbl} phi={:.2}deg R{ring}: |err| = {:.3}% > {:.2}%",
                    st.phi_deg,
                    r_err * 100.0,
                    B0_MAX_ERR_INTERIOR * 100.0
                );
            }
            assert!(
                st.k_ii.abs() <= B0_MAX_MODE_PURITY_MPA_SQRT_M,
                "{lbl} phi={:.2}deg: |K_II| = {:.5} > {B0_MAX_MODE_PURITY_MPA_SQRT_M}",
                st.phi_deg,
                st.k_ii.abs()
            );
            assert!(
                st.k_iii.abs() <= B0_MAX_MODE_PURITY_MPA_SQRT_M,
                "{lbl} phi={:.2}deg: |K_III| = {:.5} > {B0_MAX_MODE_PURITY_MPA_SQRT_M}",
                st.phi_deg,
                st.k_iii.abs()
            );
        }
    }

    for endpoint_deg in [0.0_f64, 90.0] {
        let ep = res
            .stations
            .iter()
            .find(|st| (st.phi_deg - endpoint_deg).abs() <= B0_ENDPOINT_TOL_DEG)
            .unwrap_or_else(|| panic!("{lbl}: missing symmetry endpoint station at phi={endpoint_deg}deg"));
        let err = (ep.k_i - res.ki_ref).abs() / res.ki_ref;
        assert!(
            err <= B0_MAX_ERR_ENDPOINT,
            "{lbl} endpoint phi={:.3}deg: |err| = {:.3}% > {:.2}%",
            ep.phi_deg,
            err * 100.0,
            B0_MAX_ERR_ENDPOINT * 100.0
        );
    }
}

fn assert_cauchy_convergence(label: &str, coarse: &B0RunResult, medium: &B0RunResult, fine: &B0RunResult) {
    let d_cm = (medium.interior_ki_mean - coarse.interior_ki_mean).abs();
    let d_mf = (fine.interior_ki_mean - medium.interior_ki_mean).abs();
    let d_mf_rel = d_mf / fine.ki_ref;
    eprintln!(
        "  [cauchy {label}] coarse={:.5} ({:+.3}%) -> medium={:.5} ({:+.3}%) -> fine={:.5} ({:+.3}%) | |m-c|={d_cm:.5} |f-m|={d_mf:.5} ({:.4}% of K_ref)",
        coarse.interior_ki_mean,
        coarse.signed_err_interior * 100.0,
        medium.interior_ki_mean,
        medium.signed_err_interior * 100.0,
        fine.interior_ki_mean,
        fine.signed_err_interior * 100.0,
        d_mf_rel * 100.0,
    );
    assert!(
        d_mf <= d_cm || d_mf_rel < B0_CAUCHY_EPS,
        "{label}: non-Cauchy convergence: |fine - medium| = {d_mf:.5} ({:.4}%) > |medium - coarse| = {d_cm:.5}",
        d_mf_rel * 100.0
    );
    assert!(
        fine.signed_err_interior.abs() <= B0_MAX_ERR_INTERIOR,
        "{label}: fine signed_err {:+.3}% exceeds ±{:.2}%",
        fine.signed_err_interior * 100.0,
        B0_MAX_ERR_INTERIOR * 100.0
    );
}

#[test]
fn b0_reference_and_ladder_invariants() {
    let k_ref = sneddon_penny_ki_mpa_sqrt_m(B0_LOAD_PA, B0_A_M);
    assert!((k_ref - 11.28379167).abs() <= 1.0e-6, "unexpected Sneddon K_I reference: {k_ref:.8}");

    let ladder = [B0_COARSE, B0_MEDIUM, B0_FINE];
    for cfg in ladder {
        let max_ring = cfg.n_rings - 1;
        assert!(max_ring >= 3, "{}: max_ring ({max_ring}) must yield >= 2 summary rings", cfg.label);
    }
    for pair in ladder.windows(2) {
        let (lo, hi) = (pair[0], pair[1]);
        assert!(hi.cavity_size_mm < lo.cavity_size_mm, "{} -> {}: cavity_size_mm must decrease", lo.label, hi.label);
        assert!(hi.n_rings > lo.n_rings, "{} -> {}: n_rings must increase", lo.label, hi.label);
        assert!(hi.n_sectors > lo.n_sectors, "{} -> {}: n_sectors must increase", lo.label, hi.label);
        assert!(hi.n_phi > lo.n_phi, "{} -> {}: n_phi must increase", lo.label, hi.label);
    }
}

#[test]
#[ignore = "heavy: cargo xtask test --heavy (monthly heavy run)"]
fn b0_penny_crack_superposition_and_convergence_heavy() {
    eprintln!("=== Phase 1: B0a / B0b (Sneddon 1946 embedded penny crack, quarter-symmetry block, default phi_clustering=1.75) ===");
    eprintln!("case | host_tet10 | hex20 | total | n_elem_phi | g0/h_min | ring_spread | K_I_mean | K_I_ref | signed_err_%");

    let (base_coarse, meta_coarse) = build_b0_base_session(B0_COARSE);
    let b0a_coarse = solve_b0_on_base(&base_coarse, &meta_coarse, B0LoadMode::RemoteTension);
    let b0b_coarse = solve_b0_on_base(&base_coarse, &meta_coarse, B0LoadMode::CrackFacePressure);
    drop(base_coarse);

    let (base_medium, meta_medium) = build_b0_base_session(B0_MEDIUM);
    let b0a_medium = solve_b0_on_base(&base_medium, &meta_medium, B0LoadMode::RemoteTension);
    let b0b_medium = solve_b0_on_base(&base_medium, &meta_medium, B0LoadMode::CrackFacePressure);
    drop(base_medium);

    let (base_fine, meta_fine) = build_b0_base_session(B0_FINE);
    let b0a_fine = solve_b0_on_base(&base_fine, &meta_fine, B0LoadMode::RemoteTension);
    let b0b_fine = solve_b0_on_base(&base_fine, &meta_fine, B0LoadMode::CrackFacePressure);
    drop(base_fine);

    // 1. Geometry & tie health (all 3 meshes, B0a & B0b) + monotonic max_gap and g0/h_min non-growth.
    for (res, exact_n_phi, max_g0_over_h) in [
        (&b0a_coarse, Some(12), B0_MAX_GAP_OVER_H_COARSE),
        (&b0b_coarse, Some(12), B0_MAX_GAP_OVER_H_COARSE),
        (&b0a_medium, None, B0_MAX_GAP_OVER_H_REFINED),
        (&b0b_medium, None, B0_MAX_GAP_OVER_H_REFINED),
        (&b0a_fine, None, B0_MAX_GAP_OVER_H_REFINED),
        (&b0b_fine, None, B0_MAX_GAP_OVER_H_REFINED),
    ] {
        assert_geometry_and_tie_health(res, exact_n_phi, max_g0_over_h);
    }
    assert!(
        b0a_fine.max_gap_m <= b0a_medium.max_gap_m && b0a_medium.max_gap_m <= b0a_coarse.max_gap_m,
        "B0a max_gap grew under refinement: coarse={:.3e} medium={:.3e} fine={:.3e}",
        b0a_coarse.max_gap_m,
        b0a_medium.max_gap_m,
        b0a_fine.max_gap_m
    );
    assert!(
        b0b_fine.max_gap_m <= b0b_medium.max_gap_m && b0b_medium.max_gap_m <= b0b_coarse.max_gap_m,
        "B0b max_gap grew under refinement: coarse={:.3e} medium={:.3e} fine={:.3e}",
        b0b_coarse.max_gap_m,
        b0b_medium.max_gap_m,
        b0b_fine.max_gap_m
    );
    assert!(
        b0a_fine.g0_over_h_min <= b0a_medium.g0_over_h_min && b0a_medium.g0_over_h_min <= b0a_coarse.g0_over_h_min,
        "B0a g0/h_min grew under refinement: coarse={:.3e} medium={:.3e} fine={:.3e}",
        b0a_coarse.g0_over_h_min,
        b0a_medium.g0_over_h_min,
        b0a_fine.g0_over_h_min
    );
    assert!(
        b0b_fine.g0_over_h_min <= b0b_medium.g0_over_h_min && b0b_medium.g0_over_h_min <= b0b_coarse.g0_over_h_min,
        "B0b g0/h_min grew under refinement: coarse={:.3e} medium={:.3e} fine={:.3e}",
        b0b_coarse.g0_over_h_min,
        b0b_medium.g0_over_h_min,
        b0b_fine.g0_over_h_min
    );

    // 2. Domain independence on coarse/medium (fine checked per-ring below) &
    // 3. Cross-formulation agreement (all 3 meshes, B0a & B0b).
    for res in [&b0a_coarse, &b0b_coarse, &b0a_medium, &b0b_medium] {
        assert!(
            res.interior_ring_spread <= B0_MAX_RING_SPREAD_COARSE,
            "{}: interior ring_spread {:.3}% > {:.2}%",
            res.case_label,
            res.interior_ring_spread * 100.0,
            B0_MAX_RING_SPREAD_COARSE * 100.0
        );
    }
    for res in [&b0a_coarse, &b0b_coarse, &b0a_medium, &b0b_medium, &b0a_fine, &b0b_fine] {
        assert!(
            res.max_interior_ki_kj <= B0_MAX_KI_KJ_DELTA,
            "{}: max pointwise |K_I - K_J_ps| / |K_J_ps| = {:.4}% > {:.2}%",
            res.case_label,
            res.max_interior_ki_kj * 100.0,
            B0_MAX_KI_KJ_DELTA * 100.0
        );
    }

    // 4. Pointwise Bueckner superposition (coarse, medium & fine).
    assert_pointwise_superposition("coarse", &b0a_coarse, &b0b_coarse);
    assert_pointwise_superposition("medium", &b0a_medium, &b0b_medium);
    assert_pointwise_superposition("fine", &b0a_fine, &b0b_fine);

    // 5. Pointwise accuracy, per-ring check, symmetry endpoints (0/90 deg), & mode purity (fine).
    assert_fine_accuracy_and_rings(&b0a_fine);
    assert_fine_accuracy_and_rings(&b0b_fine);

    // 6. Spatial Cauchy convergence (coarse -> medium -> fine).
    assert_cauchy_convergence("B0a", &b0a_coarse, &b0a_medium, &b0a_fine);
    assert_cauchy_convergence("B0b", &b0b_coarse, &b0b_medium, &b0b_fine);
}

fn q8_shape_and_dshape(c: [f64; 2]) -> ([f64; 8], [f64; 8], [f64; 8]) {
    const CORNERS: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    const MIDS: [[f64; 2]; 4] = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
    let [r, s] = c;
    let mut n = [0.0_f64; 8];
    let mut dr = [0.0_f64; 8];
    let mut ds = [0.0_f64; 8];
    for k in 0..4 {
        let [a, b] = CORNERS[k];
        let (u, v) = (1.0 + r * a, 1.0 + s * b);
        let w = r * a + s * b - 1.0;
        n[k] = u * v * w * 0.25;
        dr[k] = v * (w + u) * (a * 0.25);
        ds[k] = u * (w + v) * (b * 0.25);
    }
    for k in 0..4 {
        let [a, b] = MIDS[k];
        if a == 0.0 {
            n[4 + k] = (1.0 - r * r) * (1.0 + s * b) * 0.5;
            dr[4 + k] = -(1.0 + s * b) * r;
            ds[4 + k] = (1.0 - r * r) * (b * 0.5);
        } else {
            n[4 + k] = (1.0 + r * a) * (1.0 - s * s) * 0.5;
            dr[4 + k] = (1.0 - s * s) * (a * 0.5);
            ds[4 + k] = -(1.0 + r * a) * s;
        }
    }
    (n, dr, ds)
}

fn q8_multiplier(n: &[f64; 8]) -> [f64; 8] {
    let a = fieldcraft_fem::mortar::alpha(8);
    let mut phi = [0.0_f64; 8];
    for k in 0..4 {
        phi[k] = n[k] + a * (n[4 + k] + n[4 + (k + 3) % 4]);
        phi[4 + k] = (1.0 - 2.0 * a) * n[4 + k];
    }
    phi
}

fn q8_exact_jac(face: &[[f64; 3]], c: [f64; 2]) -> (f64, [f64; 3]) {
    let (_, dr, ds) = q8_shape_and_dshape(c);
    let mut tr = [0.0_f64; 3];
    let mut ts = [0.0_f64; 3];
    for k in 0..8 {
        for d in 0..3 {
            tr[d] += dr[k] * face[k][d];
            ts[d] += ds[k] * face[k][d];
        }
    }
    let cr = [tr[1] * ts[2] - tr[2] * ts[1], tr[2] * ts[0] - tr[0] * ts[2], tr[0] * ts[1] - tr[1] * ts[0]];
    let jac = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
    (jac, [cr[0] / jac, cr[1] / jac, cr[2] / jac])
}

fn face_unit_normal(xs: &[[f64; 3]]) -> Option<[f64; 3]> {
    let corners = match xs.len() {
        3 | 6 => 3,
        4 | 8 => 4,
        _ => return None,
    };
    let a = fieldcraft_fem::mortar::area_vector(&xs[..corners])?;
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    (len.is_finite() && len > 0.0).then_some([a[0] / len, a[1] / len, a[2] / len])
}

fn solve_8x8(m: &[[f64; 8]; 8], rhs_in: [f64; 8]) -> [f64; 8] {
    let mut aug = *m;
    let mut rhs = rhs_in;
    for c in 0..8 {
        let p = (c..8).max_by(|&i, &j| aug[i][c].abs().total_cmp(&aug[j][c].abs())).unwrap();
        aug.swap(c, p);
        rhs.swap(c, p);
        for r in 0..8 {
            if r != c {
                let f = aug[r][c] / aug[c][c];
                let pivot_row = aug[c];
                for (dst, &src) in aug[r].iter_mut().zip(&pivot_row).skip(c) {
                    *dst -= f * src;
                }
                rhs[r] -= f * rhs[c];
            }
        }
    }
    std::array::from_fn(|c| rhs[c] / aug[c][c])
}

/// Exact `A0m_4x8` residual & virtual-work audit cited in Issues #42, #43, and #49.
///
/// Measures runtime, Issue #43 curved-edge cap metrics (`elem=10458 f=4` and worst flat
/// `y = +4.00 mm` cap face), tie constraint residuals `r_tie`, and Issue #49 `T^T(-K u0)`
/// residuals under both axial `sigma_yy` and lateral `sigma_xx`.
#[test]
#[ignore = "heavy: cargo xtask test --heavy (monthly heavy run)"]
fn b0_a0m_4x8_residuals() {
    let t_total = Instant::now();
    let t_build = Instant::now();
    let script = json!({
        "commands": [
            {
                "command": "solid.box",
                "params": {
                    "length": B0_HALF_L_MM,
                    "width": 2.0 * B0_HALF_L_MM,
                    "height": B0_HALF_L_MM,
                    "corner": [0.0, -B0_HALF_L_MM, 0.0],
                    "body_name": "Block"
                }
            }
        ]
    });
    let design_bytes = script_design(&script.to_string()).expect("build A0m_4x8 quarter-symmetry block");
    let path = temp_design_path("a0m-4x8");
    std::fs::write(&path, design_bytes).unwrap();
    let mut s = Session::default();
    let open_res = s.execute("geometry.open", &json!({"path": path.to_str().unwrap()}));
    if let Some(dir) = path.parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
    open_res.unwrap();
    let body = s.design.as_ref().unwrap().bodies[0].name.clone();

    let cav_reply = s
        .execute(
            "geometry.crack_cavity",
            &json!({
                "prefix": "c1",
                "host_body": body,
                "r_box": format!("{} mm", B0_R_BOX_MM),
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
        .expect("geometry.crack_cavity for A0m_4x8");
    let eps_slit_m = cav_reply["eps_slit"].as_f64().unwrap_or(0.0);
    let r_box_m = cav_reply["r_box"].as_f64().unwrap_or(0.0);
    let cav_faces: Vec<&str> = cav_reply["cavity_faces"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    let cav_refs: Vec<_> = cav_faces.iter().map(|f| json!({"body": body, "face": f})).collect();
    s.execute("mesh.size.set", &json!({"name": "cavity_local", "size": 1.00, "faces": cav_refs})).unwrap();

    let tet_reply =
        s.execute("mesh.tet.generate", &json!({"body": body, "order": "quadratic", "size": 32.0, "grading": 0.40})).expect("mesh.tet.generate");
    let host_tet10 = tet_reply["elements"].as_u64().unwrap_or(0) as usize;
    let q = &tet_reply["bodies"][0]["quality"];
    let tet_straightened = q["straightened"].as_u64().unwrap_or(0);

    let cb_reply = s
        .execute(
            "mesh.crack_block",
            &json!({
                "prefix": "c1",
                "n_rings": 4,
                "n_sectors": 8,
                "n_phi": 16,
                "phi_clustering": 1.0,
                "crack_face_pressure": format!("{} Pa", B0_LOAD_PA)
            }),
        )
        .expect("mesh.crack_block A0m_4x8");
    let cb_hex20 = cb_reply["elements"].as_u64().unwrap_or(0) as usize;
    let build_secs = t_build.elapsed().as_secs_f64();

    configure_b0_model(&mut s, B0LoadMode::RemoteTension);
    let limits = Limits::default();
    let t_diag = Instant::now();
    let diag = diagnose_structural(&s.model, &limits).expect("diagnose_structural");
    let diag_secs = t_diag.elapsed().as_secs_f64();
    let st = &diag.ties[0];
    let tie = s.model.tie(&st.name).expect("c1_cavity_tie").clone();
    let tol = tie.position_tolerance.unwrap_or(1.0e-4);

    let t_red = Instant::now();
    let resolved = s.model.resolve().expect("resolve");
    let mesh = fieldcraft_solver::system::Mesh::new(&s.model, &resolved, limits.max_dofs).expect("Mesh::new");
    let step_ref = s.model.step("Load").unwrap();
    let mut warns = Vec::new();
    let red = fieldcraft_solver::analysis::reduction_for_step(&s.model, &resolved, &mesh, step_ref, &limits, &mut warns).expect("reduction_for_step");
    let mut tie_warns = Vec::new();
    let tie_rows = fieldcraft_solver::tie::rows(&s.model, &resolved, &mesh, &mut tie_warns).expect("tie::rows");
    let red_secs = t_red.elapsed().as_secs_f64();

    eprintln!(
        "[A0m_4x8 meta] host_tet10={host_tet10} cb_hex20={cb_hex20} r_box={:.4}mm eps_slit={:.4}mm tet_str={tet_straightened} ndof={} neq={} tie_rows={} pos_tol={tol:.3e}",
        r_box_m * 1.0e3,
        eps_slit_m * 1.0e3,
        mesh.dofs(),
        red.neq(),
        tie_rows.len(),
    );
    eprintln!(
        "[A0m_4x8 tie] untied={} neg={} cov=[{:.6}, {:.6}] max_gap={:.3e} m max_stencil={} diag_s={diag_secs:.2} red_s={red_secs:.2} build_s={build_secs:.2}",
        st.untied_nodes, st.negative_total_nodes, st.min_coverage_ratio, st.max_coverage_ratio, st.max_normal_gap, st.max_stencil_width
    );

    // --- Issue #43 per-face curved-edge cap audit ---
    let t_cap = Instant::now();
    let sec_set = s.model.set(&tie.secondary).expect("sec set");
    let main_set = s.model.set(&tie.main).expect("main set");
    let face_coords = |ef: ElementFace| -> (Vec<u32>, Vec<[f64; 3]>) {
        let el = s.model.element(ef.element).unwrap();
        let fc = el.kind.faces()[(ef.face - 1) as usize];
        let nids: Vec<u32> = fc.iter().map(|&li| el.nodes[li]).collect();
        let xyz: Vec<[f64; 3]> = nids.iter().map(|&nid| s.model.node(nid).unwrap().xyz).collect();
        (nids, xyz)
    };
    let main_faces: Vec<(Vec<u32>, Vec<[f64; 3]>, Option<[f64; 3]>, [f64; 3], [f64; 3])> = main_set
        .faces
        .iter()
        .map(|&ef| {
            let (nids, xyz) = face_coords(ef);
            let n = face_unit_normal(&xyz);
            let mut mn = [f64::INFINITY; 3];
            let mut mx = [f64::NEG_INFINITY; 3];
            for p in &xyz {
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            (nids, xyz, n, mn, mx)
        })
        .collect();

    let g5 = fieldcraft_fem::quadrature::gauss_legendre(5);
    #[derive(Clone, Debug)]
    struct CapAudit {
        ef: ElementFace,
        area_ratio: f64,
        d_pf_rel: f64,
        max_cov_err: f64,
        max_cov: f64,
        bio_err: f64,
        sum_psi_err: f64,
        vw_d: f64,
        vw_tot: f64,
        max_dm_n: f64,
    }
    let audit_cap_face = |ef: ElementFace, xs: &[[f64; 3]], ns_hat: [f64; 3]| -> Option<CapAudit> {
        if xs.len() != 8 {
            return None;
        }
        let mut d_pf = [0.0_f64; 8];
        for &(eta, we) in g5 {
            for &(xi, wx) in g5 {
                let (jac, _) = q8_exact_jac(xs, [xi, eta]);
                let (nv, _, _) = q8_shape_and_dshape([xi, eta]);
                let phi = q8_multiplier(&nv);
                for a in 0..8 {
                    d_pf[a] += wx * we * jac * phi[a];
                }
            }
        }
        let mut mass = [[0.0_f64; 8]; 8];
        let mut d_m_self = [0.0_f64; 8];
        let mut area_self = 0.0_f64;
        fieldcraft_fem::mortar::integrate_self(xs, |weight, _shape, mult| {
            area_self += weight;
            for a in 0..8 {
                d_m_self[a] += weight * mult[a];
                for b in 0..8 {
                    mass[a][b] += weight * mult[a] * mult[b];
                }
            }
        })?;
        let mut a_mat = [[0.0_f64; 8]; 8];
        for a in 0..8 {
            let mut rhs = [0.0_f64; 8];
            rhs[a] = d_m_self[a];
            a_mat[a] = solve_8x8(&mass, rhs);
        }
        let mut bio_err = 0.0_f64;
        let mut sum_psi_err = 0.0_f64;
        for (a, a_row) in a_mat.iter().enumerate() {
            for b in 0..8 {
                let entry: f64 = a_row.iter().zip(&mass).map(|(&av, m_row)| av * m_row[b]).sum();
                let target = if a == b { d_m_self[a] } else { 0.0 };
                bio_err = bio_err.max((entry - target).abs() / d_m_self[a]);
            }
        }
        for &(eta, _) in g5 {
            for &(xi, _) in g5 {
                let (nv, _, _) = q8_shape_and_dshape([xi, eta]);
                let phi = q8_multiplier(&nv);
                let mut sum_psi = 0.0_f64;
                for a_row in &a_mat {
                    sum_psi += a_row.iter().zip(&phi).map(|(&av, &pv)| av * pv).sum::<f64>();
                }
                sum_psi_err = sum_psi_err.max((sum_psi - 1.0).abs());
            }
        }
        let d_pf_rel = (0..8).map(|a| (d_m_self[a] - d_pf[a]).abs() / d_pf[a]).fold(0.0_f64, f64::max);

        let mut s_mn = [f64::INFINITY; 3];
        let mut s_mx = [f64::NEG_INFINITY; 3];
        for p in xs {
            for k in 0..3 {
                s_mn[k] = s_mn[k].min(p[k]);
                s_mx[k] = s_mx[k].max(p[k]);
            }
        }
        let mut tot = [0.0_f64; 8];
        let mut area_ov = 0.0_f64;
        let mut m_map: BTreeMap<u32, [f64; 8]> = BTreeMap::new();
        let mut d_m: BTreeMap<u32, f64> = BTreeMap::new();
        let min_ov = 1.0e-12 * d_m_self.iter().sum::<f64>().abs();
        for (mnids, xm, nm_opt, m_mn, m_mx) in &main_faces {
            if (0..3).any(|k| m_mx[k] + tol < s_mn[k] || m_mn[k] - tol > s_mx[k]) {
                continue;
            }
            if let Some(nm_hat) = *nm_opt {
                let dot_n = ns_hat[0] * nm_hat[0] + ns_hat[1] * nm_hat[1] + ns_hat[2] * nm_hat[2];
                if dot_n.abs() < 0.5 {
                    continue;
                }
            }
            let mut local_area = 0.0_f64;
            let mut local_gap = 0.0_f64;
            let mut local_m = [[0.0_f64; 8]; 8];
            let mut local_dm = [0.0_f64; 8];
            fieldcraft_fem::mortar::integrate_faces_curved(xs, xm, |p| {
                local_area += p.weight;
                local_gap += p.weight * p.gap().abs();
                let n_m = mnids.len().min(8);
                for (dm_slot, &pm) in local_dm.iter_mut().zip(&p.main).take(n_m) {
                    *dm_slot += p.weight * pm;
                }
                for (a_row, m_row) in a_mat.iter().zip(&mut local_m) {
                    let psi: f64 = a_row.iter().zip(&p.multiplier).map(|(&av, &mv)| av * mv).sum();
                    for (m_slot, &pm) in m_row.iter_mut().zip(&p.main).take(n_m) {
                        *m_slot += p.weight * psi * pm;
                    }
                }
            });
            if !(local_area > min_ov) || local_gap / local_area > tol {
                continue;
            }
            area_ov += local_area;
            for (j, &mid) in mnids.iter().enumerate().take(8) {
                *d_m.entry(mid).or_insert(0.0) += local_dm[j];
                let entry = m_map.entry(mid).or_insert([0.0; 8]);
                for a in 0..8 {
                    entry[a] += local_m[a][j];
                    tot[a] += local_m[a][j];
                }
            }
        }
        let max_cov_err = (0..8).map(|a| (tot[a] / d_m_self[a] - 1.0).abs()).fold(0.0_f64, f64::max);
        let max_cov = (0..8).map(|a| tot[a] / d_m_self[a]).fold(0.0_f64, f64::max);
        let max_dm_n = d_m.values().map(|&v| (B0_LOAD_PA * v).abs()).fold(0.0_f64, f64::max);
        let mut vw_d = 0.0_f64;
        let mut vw_tot = 0.0_f64;
        for (&mid, row) in &m_map {
            let dm = d_m.get(&mid).copied().unwrap_or(0.0);
            let mut f_d = 0.0_f64;
            let mut f_tot = 0.0_f64;
            for a in 0..8 {
                f_d += (row[a] / d_m_self[a]) * d_m_self[a];
                f_tot += (row[a] / tot[a]) * d_m_self[a];
            }
            vw_d = vw_d.max((B0_LOAD_PA * (f_d - dm)).abs());
            vw_tot = vw_tot.max((B0_LOAD_PA * (f_tot - dm)).abs());
        }
        Some(CapAudit { ef, area_ratio: area_ov / area_self, d_pf_rel, max_cov_err, max_cov, bio_err, sum_psi_err, vw_d, vw_tot, max_dm_n })
    };

    let mut target_10458: Option<CapAudit> = None;
    let mut worst_cap: Option<CapAudit> = None;
    let mut cap_count = 0usize;
    for &ef in &sec_set.faces {
        let (_, xs) = face_coords(ef);
        let on_top_cap = xs.iter().all(|p| (p[1] - B0_R_BOX_MM * 1.0e-3).abs() < 1.0e-5);
        if !on_top_cap {
            continue;
        }
        let Some(ns_hat) = face_unit_normal(&xs) else { continue };
        let Some(aud) = audit_cap_face(ef, &xs, ns_hat) else { continue };
        cap_count += 1;
        if ef.element == 10458 && ef.face == 4 {
            target_10458 = Some(aud.clone());
        }
        if worst_cap.as_ref().is_none_or(|w| aud.max_cov_err > w.max_cov_err) {
            worst_cap = Some(aud);
        }
    }
    let cap_secs = t_cap.elapsed().as_secs_f64();
    eprintln!("[A0m_4x8 cap_audit] flat_y=+4mm_faces={cap_count} audit_s={cap_secs:.2}");
    for (tag, opt) in [("elem=10458 f=4", &target_10458), ("worst_top_cap", &worst_cap)] {
        if let Some(a) = opt {
            eprintln!(
                "  [{tag}] elem={} f={} area_ov/self={:.6} max|D_m-D_pf|={:.3e} max|cov-1|={:.3e} (max_cov={:.6}) bio={:.3e} sum_psi={:.3e} max_dm={:.2} N vw(D_a)={:.3e} N vw(tot_a)={:.3e} N",
                a.ef.element, a.ef.face, a.area_ratio, a.d_pf_rel, a.max_cov_err, a.max_cov, a.bio_err, a.sum_psi_err, a.max_dm_n, a.vw_d, a.vw_tot
            );
        }
    }

    // --- Issue #43 tie constraint residuals r_tie ---
    let eval_r_tie = |u_fn: &dyn Fn([f64; 3]) -> [f64; 3]| -> f64 {
        let mut u = vec![0.0_f64; mesh.dofs()];
        for (slot, &nid) in mesh.labels.iter().enumerate() {
            let uv = u_fn(s.model.node(nid).unwrap().xyz);
            for (k, kind) in [fieldcraft_fem::DofKind::Ux, fieldcraft_fem::DofKind::Uy, fieldcraft_fem::DofKind::Uz].into_iter().enumerate() {
                if let Ok(d) = mesh.dof(slot, kind) {
                    u[d] = uv[k];
                }
            }
        }
        let mut mx = 0.0_f64;
        for row in &tie_rows {
            let pivot_c = row.terms.iter().find(|&&(d, _)| d == row.pivot).map_or(1.0, |&(_, c)| c);
            let res: f64 = row.terms.iter().map(|&(d, c)| c * u[d]).sum::<f64>() - row.value;
            mx = mx.max((res / pivot_c).abs());
        }
        mx
    };
    let e_s = B0_LOAD_PA / B0_E_MOD_PA;
    let nu_s = -B0_NU * B0_LOAD_PA / B0_E_MOD_PA;
    let r_tie_lin_x = eval_r_tie(&|p| [p[0], 0.0, 0.0]);
    let r_tie_lin_z = eval_r_tie(&|p| [0.0, 0.0, p[2]]);
    let r_tie_u0_yy = eval_r_tie(&|p| [nu_s * p[0], e_s * p[1], nu_s * p[2]]);
    let r_tie_u0_xx = eval_r_tie(&|p| [e_s * p[0], nu_s * p[1], nu_s * p[2]]);
    eprintln!("[A0m_4x8 r_tie] lin_x={r_tie_lin_x:.3e} lin_z={r_tie_lin_z:.3e} u0_yy={r_tie_u0_yy:.3e} m u0_xx={r_tie_u0_xx:.3e} m");

    // --- Issue #49 equilibrium residuals T^T(-K u0) ---
    let r_box = B0_R_BOX_MM * 1.0e-3;
    let r_in_wall = B0_A_M - r_box;
    let r_out_wall = B0_A_M + r_box;
    let trans_kinds = fieldcraft_solver::system::translation_kinds(false, false);
    let eval_tt_req = |label: &str, u_fn: &dyn Fn([f64; 3]) -> [f64; 3]| {
        let mut u0 = vec![0.0_f64; mesh.dofs()];
        for (slot, &nid) in mesh.labels.iter().enumerate() {
            let uv = u_fn(s.model.node(nid).unwrap().xyz);
            for (k, kind) in [fieldcraft_fem::DofKind::Ux, fieldcraft_fem::DofKind::Uy, fieldcraft_fem::DofKind::Uz].into_iter().enumerate() {
                if let Ok(d) = mesh.dof(slot, kind) {
                    u0[d] = uv[k];
                }
            }
        }
        let mut r_eq = vec![0.0_f64; mesh.dofs()];
        for el in &mesh.elements {
            let d_list = el.dofs(&mesh.layout, trans_kinds).unwrap();
            let k_el = el.kernel().unwrap().stiffness(&el.d).unwrap();
            let n = d_list.len();
            for i in 0..n {
                let mut sum = 0.0_f64;
                for j in 0..n {
                    sum += k_el.get(i, j) * u0[d_list[j]];
                }
                r_eq[d_list[i]] -= sum;
            }
        }
        let mut tt_r = vec![0.0_f64; red.neq()];
        for (d, &rd) in r_eq.iter().enumerate() {
            for (eq, w) in red.free_row(d) {
                tt_r[eq] += w * rd;
            }
        }
        let is_cap = |p: [f64; 3]| {
            let r = p[0].hypot(p[2]);
            (p[1].abs() - r_box).abs() < 1.0e-4 && r > r_in_wall + 1.0e-4 && r < r_out_wall - 1.0e-4
        };
        let is_outer_wall = |p: [f64; 3]| {
            let r = p[0].hypot(p[2]);
            (r - r_out_wall).abs() < 1.0e-4 && p[1].abs() < r_box - 1.0e-4 && p[0] > 1.0e-4 && p[2] > 1.0e-4
        };
        let is_any_wall = |p: [f64; 3]| {
            let r = p[0].hypot(p[2]);
            ((r - r_out_wall).abs() < 1.0e-4 || (r - r_in_wall).abs() < 1.0e-4) && p[1].abs() < r_box - 1.0e-4 && p[0] > 1.0e-4 && p[2] > 1.0e-4
        };
        let rim_dist = |p: [f64; 3]| {
            let r = p[0].hypot(p[2]);
            let dr = (r - r_in_wall).abs().min((r - r_out_wall).abs());
            let dy = (p[1].abs() - r_box).abs();
            dr.hypot(dy)
        };
        let mut cap_raw_max = 0.0_f64;
        let mut outer_wall_raw_max = 0.0_f64;
        for (d, &rd) in r_eq.iter().enumerate() {
            let p = mesh.xyz[d / 3];
            if is_cap(p) {
                cap_raw_max = cap_raw_max.max(rd.abs());
            }
            if is_outer_wall(p) {
                outer_wall_raw_max = outer_wall_raw_max.max(rd.abs());
            }
        }
        let mut cap_max = (0.0_f64, 0u32, [0.0; 3], 0.0_f64, 0.0_f64);
        let mut cap_int_max = 0.0_f64;
        let mut outer_wall_max = (0.0_f64, 0u32, [0.0; 3], 0.0_f64, 0.0_f64);
        let mut any_wall_max = 0.0_f64;
        for (eq, &d) in red.eq_dof.iter().enumerate() {
            let slot = d / 3;
            let p = mesh.xyz[slot];
            let val = tt_r[eq].abs();
            if is_cap(p) {
                let rd = rim_dist(p);
                if val > cap_max.0 {
                    cap_max = (val, mesh.labels[slot], p, rd, r_eq[d]);
                }
                if rd > 2.5e-3 {
                    cap_int_max = cap_int_max.max(val);
                }
            }
            if is_outer_wall(p) && val > outer_wall_max.0 {
                outer_wall_max = (val, mesh.labels[slot], p, rim_dist(p), r_eq[d]);
            }
            if is_any_wall(p) {
                any_wall_max = any_wall_max.max(val);
            }
        }
        eprintln!(
            "[A0m_4x8 {label}] cap_raw={cap_raw_max:.2} N cap_Ttr={:.4} N (node={} rim_d={:.2}mm raw={:.2} N) cap_int(>2.5mm)={cap_int_max:.4} N | outer_wall_raw={outer_wall_raw_max:.2} N outer_wall_Ttr={:.4} N (node={} rim_d={:.2}mm raw={:.2} N) any_wall_Ttr={any_wall_max:.4} N",
            cap_max.0,
            cap_max.1,
            cap_max.3 * 1.0e3,
            cap_max.4,
            outer_wall_max.0,
            outer_wall_max.1,
            outer_wall_max.3 * 1.0e3,
            outer_wall_max.4
        );
        (cap_raw_max, cap_max.0, outer_wall_raw_max, outer_wall_max.0)
    };
    let (cap_raw_y, cap_ttr_y, _wall_raw_y, wall_bleed_y) = eval_tt_req("sigma_yy", &|p| [nu_s * p[0], e_s * p[1], nu_s * p[2]]);
    let (_cap_raw_x, cap_bleed_x, wall_raw_x, wall_ttr_x) = eval_tt_req("sigma_xx", &|p| [e_s * p[0], nu_s * p[1], nu_s * p[2]]);
    let total_secs = t_total.elapsed().as_secs_f64();
    eprintln!("[A0m_4x8 runtime] total={total_secs:.2}s (build={build_secs:.2}s diag={diag_secs:.2}s red={red_secs:.2}s cap_audit={cap_secs:.2}s)");

    // Non-vacuity, tie health, and Issue #43 post-patch regression assertions.
    assert_eq!(st.untied_nodes, 0, "untied={}", st.untied_nodes);
    assert_eq!(st.negative_total_nodes, 0, "neg={}", st.negative_total_nodes);
    assert!(
        st.min_coverage_ratio >= 0.9999 && st.max_coverage_ratio <= 1.0001,
        "global cov out of bounds: [{}, {}]",
        st.min_coverage_ratio,
        st.max_coverage_ratio
    );
    let wc = worst_cap.expect("expected at least one flat y=+4mm curved-edge cap face");
    assert!(wc.max_dm_n > 10.0, "vacuous cap nodal force max|p*d_m|={:.3e} N", wc.max_dm_n);
    assert!(wc.d_pf_rel < 1.0e-13, "max|D_m-D_pf|={:.3e} >= 1e-13", wc.d_pf_rel);
    assert!(wc.max_cov_err < 2.0e-4, "worst cap max|cov-1|={:.3e} >= 2e-4", wc.max_cov_err);
    assert!(wc.vw_d < 1.0e-10, "worst cap vw(D_a)={:.3e} N >= 1e-10 N", wc.vw_d);
    assert!(wc.vw_tot < 0.05, "worst cap vw(tot_a)={:.3e} N >= 0.05 N", wc.vw_tot);
    assert!(
        r_tie_lin_x < 2.0e-7 && r_tie_lin_z < 2.0e-7 && r_tie_u0_yy < 5.0e-11 && r_tie_u0_xx < 1.0e-10,
        "r_tie regression: lin_x={r_tie_lin_x:.3e} lin_z={r_tie_lin_z:.3e} u0_yy={r_tie_u0_yy:.3e} u0_xx={r_tie_u0_xx:.3e}"
    );
    assert!(cap_raw_y > 10.0, "vacuous cap traction under sigma_yy: {cap_raw_y:.4} N");
    assert!(wall_raw_x > 10.0, "vacuous curved-wall traction under sigma_xx: {wall_raw_x:.4} N");
    assert!(cap_ttr_y.is_finite() && cap_ttr_y < 0.05, "cap sigma_yy T^T r_eq too high: {cap_ttr_y:.4} N");
    // NOTE: ~1.69 N on the r = 14 mm curved wall under sigma_xx is the remaining Issue #49 Item 2
    // geometric chord residual (unchanged by flat-cap mortar quadrature).
    assert!(wall_ttr_x.is_finite() && wall_ttr_x < 3.0, "curved-wall sigma_xx T^T r_eq too high: {wall_ttr_x:.4} N");
    assert!(wall_bleed_y.is_finite() && cap_bleed_x.is_finite());
}
