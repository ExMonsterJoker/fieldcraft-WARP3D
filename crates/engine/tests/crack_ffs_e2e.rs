#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(feature = "warp3d"), allow(dead_code, unused_imports))]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use fieldcraft_engine::Session;
use serde_json::{Value, json};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("fieldcraft_{prefix}_{}_{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(feature = "warp3d")]
fn setup_plate_crack_session() -> Session {
    let mut s = Session::default();
    let mesh_res = s
        .execute(
            "mesh.crack",
            &json!({
                "template": "plate_surface",
                "a": 10.0,
                "c": 25.0,
                "t": 25.0,
                "width": 100.0,
                "height": 100.0,
                "n_rings": 4,
                "n_sectors": 4,
                "n_phi": 8
            }),
        )
        .unwrap();
    let n_elems = mesh_res["elements"].as_u64().unwrap();
    let all_elems: Vec<u64> = (1..=n_elems).collect();

    s.execute("model.set.create", &json!({"name": "all_elems", "elements": all_elems})).unwrap();
    s.execute(
        "model.material.create",
        &json!({
            "name": "Steel",
            "elastic": {"type": "isotropic", "young": 206843.0, "poisson": 0.3},
            "density": 7.85e-9
        }),
    )
    .unwrap();
    s.execute(
        "model.material.plasticity",
        &json!({
            "name": "Steel",
            "plastic": {
                "type": "table",
                "points": [
                    {"strain": 0.0, "stress": 413.7},
                    {"strain": 0.01, "stress": 480.0},
                    {"strain": 0.05, "stress": 560.0}
                ]
            }
        }),
    )
    .unwrap();
    s.execute(
        "model.section.create",
        &json!({
            "name": "solid_sec",
            "set": "all_elems",
            "material": "Steel",
            "kind": {"type": "solid"}
        }),
    )
    .unwrap();
    s.execute("model.load.create", &json!({"name": "tension_el", "type": "pressure", "set": "load_end", "magnitude": -100.0})).unwrap();
    s.execute("model.load.create", &json!({"name": "tension_ep", "type": "pressure", "set": "load_end", "magnitude": -200.0})).unwrap();

    let bcs = json!(["crack_sym_plane", "crack_sym_midplane", "crack_fix_rigid"]);
    s.execute(
        "model.step.create",
        &json!({
            "name": "Elastic",
            "procedure": {"type": "static"},
            "boundary_conditions": bcs,
            "loads": ["tension_el"]
        }),
    )
    .unwrap();
    s.execute(
        "model.step.create",
        &json!({
            "name": "EPFM",
            "procedure": {
                "type": "nonlinear_static",
                "nonlinear_geometry": false,
                "initial_increment": 0.25,
                "max_increments": 4
            },
            "boundary_conditions": bcs,
            "loads": ["tension_ep"]
        }),
    )
    .unwrap();
    s
}

#[cfg(feature = "warp3d")]
#[test]
fn crack_untied_and_tied_check_deck_reload_and_opt_out() {
    let dir = TempDir::new("crack_e2e");
    let mut s = setup_plate_crack_session();

    // 1. Pre-flight check on both Elastic and EPFM steps.
    let chk_el = s.execute("warp3d.check", &json!({"step": "Elastic"})).unwrap();
    assert_eq!(chk_el["ready"], true, "{chk_el}");
    assert_eq!(chk_el["errors"], 0, "{chk_el}");
    assert!(
        chk_el["diagnostics"].as_array().unwrap().iter().any(|d| d["code"] == "warp3d.plasticity_in_static"),
        "expected plasticity_in_static warning: {chk_el}"
    );

    let chk_ep = s.execute("warp3d.check", &json!({"step": "EPFM"})).unwrap();
    assert_eq!(chk_ep["ready"], true, "{chk_ep}");
    assert_eq!(chk_ep["errors"], 0, "{chk_ep}");

    // 2. Write WARP3D decks with `crack_front` omitted (canonical auto-binding).
    let el_before_path = dir.path().join("el_before.inp");
    let ep_before_path = dir.path().join("ep_before.inp");
    s.execute("deck.write", &json!({"format": "warp3d", "steps": ["Elastic"], "path": el_before_path.to_string_lossy()})).unwrap();
    s.execute("deck.write", &json!({"format": "warp3d", "steps": ["EPFM"], "path": ep_before_path.to_string_lossy()})).unwrap();

    let el_before = std::fs::read_to_string(&el_before_path).unwrap();
    let ep_before = std::fs::read_to_string(&ep_before_path).unwrap();
    assert!(!el_before.contains("stress-strain curve"), "Static step must ignore plasticity");
    assert!(el_before.contains("yld_pt 1.00000000e20") || el_before.contains("yld_pt 1.0e20"), "{el_before}");
    assert!(el_before.contains("domain cf_0001"), "auto-bound domain expected");
    assert!(el_before.contains("q-values automatic rings 2-4"), "{el_before}");
    assert!(el_before.contains("symmetric"), "{el_before}");

    assert!(ep_before.contains("stress-strain curve 1"), "Nonlinear step must emit stress-strain curve");
    assert!(ep_before.contains("domain cf_0001"));

    // 3. Save to `.fieldcraft`, reopen in a fresh Session, and verify identical decks.
    let fc_path = dir.path().join("crack_model.fieldcraft");
    s.execute("file.save", &json!({"path": fc_path.to_string_lossy()})).unwrap();

    let mut reloaded = Session::default();
    reloaded.execute("file.open", &json!({"path": fc_path.to_string_lossy()})).unwrap();

    let chk_el_after = reloaded.execute("warp3d.check", &json!({"step": "Elastic"})).unwrap();
    assert_eq!(chk_el_after["ready"], true, "{chk_el_after}");
    assert_eq!(chk_el_after["errors"], 0, "{chk_el_after}");

    let el_after_path = dir.path().join("el_after.inp");
    let ep_after_path = dir.path().join("ep_after.inp");
    reloaded.execute("deck.write", &json!({"format": "warp3d", "steps": ["Elastic"], "path": el_after_path.to_string_lossy()})).unwrap();
    reloaded.execute("deck.write", &json!({"format": "warp3d", "steps": ["EPFM"], "path": ep_after_path.to_string_lossy()})).unwrap();

    assert_eq!(std::fs::read_to_string(&el_after_path).unwrap(), el_before, "Elastic deck must match bit-for-bit after reload");
    assert_eq!(std::fs::read_to_string(&ep_after_path).unwrap(), ep_before, "EPFM deck must match bit-for-bit after reload");

    // 4. Opt out of canonical auto-binding via `auto_crack_front: false`.
    let no_cf_path = dir.path().join("no_cf.inp");
    reloaded
        .execute("deck.write", &json!({"format": "warp3d", "steps": ["Elastic"], "auto_crack_front": false, "path": no_cf_path.to_string_lossy()}))
        .unwrap();
    let no_cf_text = std::fs::read_to_string(&no_cf_path).unwrap();
    assert!(!no_cf_text.contains("domain cf_"), "auto_crack_front: false must omit domains");
    assert!(!no_cf_text.contains("compute domain"), "auto_crack_front: false must omit compute domain");

    // 5. Tied-tip quarter-point pipe_axial model compacts nodes and emits WARP3D-only collapse warning.
    let mut s_tied = Session::default();
    let pipe_res = s_tied
        .execute(
            "mesh.crack",
            &json!({
                "template": "pipe_axial",
                "wall_side": "id",
                "a": 6.0,
                "c": 30.0,
                "t": 20.0,
                "r_i": 200.0,
                "length": 160.0,
                "tip_connectivity": "tied",
                "midside_position": "quarter_point",
                "n_rings": 4,
                "n_sectors": 4,
                "n_phi": 8
            }),
        )
        .unwrap();
    let n_elems = pipe_res["elements"].as_u64().unwrap();
    let total_nodes = s_tied.model.nodes().len();
    assert!(s_tied.model.set("crack_tip_tied").is_some());

    s_tied.execute("model.set.create", &json!({"name": "all_elems", "elements": (1..=n_elems).collect::<Vec<_>>()})).unwrap();
    s_tied.execute("model.material.create", &json!({"name": "Steel", "elastic": {"type": "isotropic", "young": 206843.0, "poisson": 0.3}})).unwrap();
    s_tied
        .execute("model.section.create", &json!({"name": "solid_sec", "set": "all_elems", "material": "Steel", "kind": {"type": "solid"}}))
        .unwrap();
    s_tied.execute("model.load.create", &json!({"name": "bore_p", "type": "pressure", "set": "bore_wall", "magnitude": 10.0})).unwrap();
    s_tied
        .execute(
            "model.step.create",
            &json!({
                "name": "Load",
                "procedure": {"type": "static"},
                "boundary_conditions": ["crack_sym_plane", "crack_sym_midplane", "crack_fix_rigid"],
                "loads": ["bore_p"]
            }),
        )
        .unwrap();

    let chk_tied = s_tied.execute("warp3d.check", &json!({"step": "Load"})).unwrap();
    assert_eq!(chk_tied["ready"], true, "{chk_tied}");
    assert_eq!(chk_tied["errors"], 0, "{chk_tied}");
    assert!(
        chk_tied["diagnostics"].as_array().unwrap().iter().any(|d| d["message"].as_str().is_some_and(|m| m.contains("crack_tip_tied"))),
        "expected tied-tip export warning: {chk_tied}"
    );

    let tied_path = dir.path().join("pipe_tied.inp");
    s_tied.execute("deck.write", &json!({"format": "warp3d", "steps": ["Load"], "path": tied_path.to_string_lossy()})).unwrap();
    let tied_text = std::fs::read_to_string(&tied_path).unwrap();
    let num_nodes_line = tied_text.lines().find(|l| l.starts_with("number of nodes")).unwrap();
    let exported_nodes: usize = num_nodes_line.split_whitespace().last().unwrap().parse().unwrap();
    assert!(exported_nodes < total_nodes, "expected tied-tip compaction: exported {exported_nodes} < model {total_nodes}");
}

#[cfg(feature = "warp3d")]
fn write_synthetic_warp3d_dir(
    dir: &std::path::Path,
    n_nodes: usize,
    n_elems: usize,
    front_nodes: &[u32],
    increments: &[(usize, f64, f64)], // (step_num, j_90, peeq_1)
) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("model.inp"), "! fieldcraft-units: mm-t-s-N-MPa\n").unwrap();
    let row26 = |vm: f64, eps: f64| -> String {
        let mut cols = [0.0f64; 26];
        cols[1] = 100.0;
        cols[7] = vm;
        cols[8] = eps;
        cols.iter().map(|v| format!("{v:.8e}")).collect::<Vec<_>>().join(" ")
    };

    let mut out = String::new();
    for (idx, &nid) in front_nodes.iter().enumerate() {
        let dom_id = format!("cf_{:04}", idx + 1);
        out.push_str(&format!(
            "     Domain definition:  {dom_id}\n\
             \n\
                    Number of front nodes:    1 Nodes on front:\n\
                          {nid}\n\
                    Direction cosines:   0.000000  0.000000  1.000000\n\
                    Tangent vector direction cosines:   1.000000  0.000000  0.000000\n\
                    Front order:  1     Verify front: T Domain type:  1\n\
                 ** end of domain definition **\n\n"
        ));
    }

    for &(step_num, j_90, peeq_1) in increments {
        let tag = format!("{step_num:07}");
        let wnd = vec!["0.0 0.01 0.0"; n_nodes].join("\n");
        let wnr = vec!["0.0 0.0 0.0"; n_nodes].join("\n");
        let srow = row26(200.0, 0.0);
        let wns = vec![srow.as_str(); n_nodes].join("\n");
        let erow = row26(200.0, peeq_1);
        let wes = vec![erow.as_str(); n_elems].join("\n");
        std::fs::write(dir.join(format!("wnd{tag}_text")), format!("#\n{wnd}\n")).unwrap();
        std::fs::write(dir.join(format!("wnr{tag}_text")), format!("#\n{wnr}\n")).unwrap();
        std::fs::write(dir.join(format!("wns{tag}_text")), format!("#\n{wns}\n")).unwrap();
        std::fs::write(dir.join(format!("wes{tag}_text")), format!("#\n{wes}\n")).unwrap();

        out.push_str(&format!("loading: test step: {step_num}\n"));
        for idx in 0..front_nodes.len() {
            let dom_id = format!("cf_{:04}", idx + 1);
            let scale = 0.25 + 0.75 * (idx as f64) / ((front_nodes.len() - 1).max(1) as f64);
            let j_val = j_90 * scale;
            let j_r2 = j_val * 0.99;
            let j_r3 = j_val * 1.00;
            let j_r4 = j_val * 1.01;
            out.push_str(&format!(
                "                         domain-integral post-processing\n\
                 step: {step_num:5}\n\
                 domain id: {dom_id}\n\
                 area under q along front: 1.000000E+00\n\
                 J-integral components\n\
                 domain dm1 dm2 dm3 dm4 dm5 dm6 dm7 dm8 total J killed ele\n\
                   1 {j_val:.4E} 0.0 0.0 0.0 0.0 0.0 0.0 0.0 {j_val:.4E} ( 0)\n\
                   2 {j_r2:.4E} 0.0 0.0 0.0 0.0 0.0 0.0 0.0 {j_r2:.4E} ( 0)\n\
                   3 {j_r3:.4E} 0.0 0.0 0.0 0.0 0.0 0.0 0.0 {j_r3:.4E} ( 0)\n\
                   4 {j_r4:.4E} 0.0 0.0 0.0 0.0 0.0 0.0 0.0 {j_r4:.4E} ( 0)\n\
                    average: {j_val:.4E} minimum: {j_r2:.4E} maximum: {j_r4:.4E} ({dom_id})\n\n"
            ));
        }
    }
    std::fs::write(dir.join("warp3d.out"), out).unwrap();
}

#[cfg(feature = "warp3d")]
#[test]
fn crack_option3_fad_paired_elastic_and_csv_export() {
    let dir = TempDir::new("crack_opt3_e2e");
    let mut s = setup_plate_crack_session();

    let n_nodes = s.model.nodes().len();
    let n_elems = s.model.elements().len();
    let front_nodes = s.model.set("crack_front").unwrap().nodes.clone();
    assert_eq!(front_nodes.len(), 17);

    // Elastic step: -100 MPa (J_e(1.0) = 2.0 N/mm = 2000 J/m^2).
    // EPFM step: -200 MPa (s = 2.0), 4 increments (lambda = 0.25, 0.50, 0.75, 1.00):
    //   J_e(lambda_k) = (2.0 * lambda_k)^2 * 2.0 N/mm = {0.5, 2.0, 4.5, 8.0} N/mm.
    //   J_ep(lambda_k) = {0.5, 2.1, 6.0, 16.0} N/mm, with peeq > 1e-12 in Step 1.
    let el_dir = dir.path().join("run_el");
    let ep_dir = dir.path().join("run_ep");
    write_synthetic_warp3d_dir(&el_dir, n_nodes, n_elems, &front_nodes, &[(1, 2.0, 0.0)]);
    write_synthetic_warp3d_dir(&ep_dir, n_nodes, n_elems, &front_nodes, &[(1, 0.5, 1.0e-4), (2, 2.1, 5.0e-4), (3, 6.0, 2.0e-3), (4, 16.0, 8.0e-3)]);

    s.execute("results.read", &json!({"format": "warp3d", "step": "Elastic", "path": el_dir.to_string_lossy()})).unwrap();
    s.execute("results.read", &json!({"format": "warp3d", "step": "EPFM", "path": ep_dir.to_string_lossy()})).unwrap();

    // 1. Single-run Option 3 without `elastic_step` must fail because Increment 1 has plastic strain.
    let err_mode_b = s
        .execute(
            "results.ffs",
            &json!({
                "step": "EPFM",
                "fad": {
                    "option": "option3",
                    "lr_mode": "direct_load_ratio",
                    "l_r_full": 1.0,
                    "toughness_mode": "k_mat",
                    "k_mat": 2000.0
                }
            }),
        )
        .unwrap_err()
        .to_string();
    assert!(err_mode_b.contains("elastic_step") || err_mode_b.contains("plastic"), "{err_mode_b}");

    // 2. Option 3 refuses `elastic_ki` and `kj_plane_strain`.
    for bad_kr in ["elastic_ki", "kj_plane_strain"] {
        let err = s
            .execute(
                "results.ffs",
                &json!({
                    "step": "EPFM",
                    "fad": {
                        "option": "option3",
                        "elastic_step": "Elastic",
                        "kr_source": bad_kr,
                        "lr_mode": "direct_load_ratio",
                        "l_r_full": 1.0,
                        "toughness_mode": "k_mat",
                        "k_mat": 2000.0
                    }
                }),
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("Option 3") || err.contains("elastic_je"), "{bad_kr}: {err}");
    }

    // 3. Paired Option 3 FAD with `kr_source: "auto"` -> `elastic_je`, auto-detected s = 2.0, and CSV export.
    // E' = 206843 / (1 - 0.09) = 227300 MPa. At Step 4, J_ep = 16 N/mm -> K_J = sqrt(227300 * 16) = 1907.0 MPa*sqrt(mm).
    // With k_mat = 2000.0 MPa*sqrt(mm), Step 4 is ACCEPTABLE (K_J < K_mat).
    let csv_path = dir.path().join("option3_ffs.csv");
    let rep = s
        .execute(
            "results.ffs",
            &json!({
                "step": "EPFM",
                "fad": {
                    "option": "option3",
                    "elastic_step": "Elastic",
                    "kr_source": "auto",
                    "lr_mode": "direct_load_ratio",
                    "l_r_full": 1.0,
                    "toughness_mode": "k_mat",
                    "k_mat": 2000.0,
                    "sigma_ys": 413.7,
                    "sigma_uts": 560.0
                },
                "path": csv_path.to_string_lossy()
            }),
        )
        .unwrap();

    let fad = &rep["fad"];
    assert_eq!(fad["option"], "option3", "{fad}");
    let envelope = fad["envelope"].as_array().unwrap();
    assert!(!envelope.is_empty());
    assert!((envelope[0][0].as_f64().unwrap() - 0.0).abs() < 1e-12);
    assert!((envelope[0][1].as_f64().unwrap() - 1.0).abs() < 1e-12);

    let traj = fad["trajectory"].as_array().unwrap();
    assert_eq!(traj.len(), 4);
    let hist = rep["step_history"].as_array().unwrap();
    assert_eq!(hist.len(), 4);
    let e_prime = 206_843.0_f64 / (1.0 - 0.3 * 0.3);
    for (idx, pt) in traj.iter().enumerate() {
        assert_eq!(pt["kr_source_used"], "elastic_je", "{pt}");
        let kr = pt["k_r"].as_f64().unwrap();
        let kr_allow = pt["k_r_allow"].as_f64().unwrap();
        let j_ep = hist[idx]["j_mean"].as_f64().unwrap();
        let k_j = (e_prime * j_ep).sqrt();
        assert!(((kr / kr_allow) - (k_j / 2000.0)).abs() < 1e-6, "step {idx}: kr={kr}, kr_allow={kr_allow}, k_j={k_j}, j_ep={j_ep}, pt={pt}");
        assert_eq!(pt["acceptable"].as_bool().unwrap(), j_ep * e_prime <= 2000.0 * 2000.0);
    }
    assert_eq!(fad["active_verdict"]["acceptable"], true);

    // Verify CSV file written and matches trajectory + active_stations count.
    let csv_text = std::fs::read_to_string(&csv_path).unwrap();
    let lines: Vec<&str> = csv_text.lines().collect();
    let n_stations = rep["active_profiles"].as_array().unwrap().len();
    assert_eq!(n_stations, 17);
    assert_eq!(lines.len(), 1 + traj.len() + n_stations);
    let header_cols: Vec<&str> = lines[0].split(',').collect();
    assert_eq!(rep["columns"].as_array().unwrap().len(), header_cols.len());
    assert_eq!(rep["rows"].as_u64().unwrap() as usize, traj.len() + n_stations);

    // Also verify failing K_mat = 1500.0 MPa*sqrt(mm) flips Step 4 to UNACCEPTABLE (1907 > 1500).
    let rep_fail = s
        .execute(
            "results.ffs",
            &json!({
                "step": "EPFM",
                "fad": {
                    "option": "option3",
                    "elastic_step": "Elastic",
                    "kr_source": "auto",
                    "lr_mode": "direct_load_ratio",
                    "l_r_full": 1.0,
                    "toughness_mode": "k_mat",
                    "k_mat": 1500.0,
                    "sigma_ys": 413.7,
                    "sigma_uts": 560.0
                }
            }),
        )
        .unwrap();
    assert_eq!(rep_fail["fad"]["active_verdict"]["acceptable"], false, "{rep_fail}");
    let _ = Value::Null;
}
