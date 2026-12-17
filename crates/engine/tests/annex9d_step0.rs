//! Fast default-CI integration tests for API 579-1 Annex 9D `model.initial_field.weld_residual`,
//! `NonlinearStatic` Step-0 equilibrium (`baseline: None` + `step0_residual_norm`), and
//! PR B2 linear `Static` dual-RHS primary/secondary superposition (`F_init -> F_SR`).

use fieldcraft_engine::Session;
use serde_json::json;

fn build_cracked_plate_session(with_plasticity: bool) -> Session {
    let mut s = Session::default();
    let mut mat = json!({
        "name": "Steel",
        "elastic": {"type": "isotropic", "young": 200.0e9, "poisson": 0.3}
    });
    if with_plasticity {
        mat["plastic"] = json!({"type": "bilinear", "yield_stress": 300.0e6, "hardening_modulus": 2.0e9});
    }
    s.run_script(&json!([
        {"command": "model.units", "params": {"system": "m-kg-s-N-Pa"}},
        {"command": "mesh.crack", "params": {
            "template": "plate_through",
            "a": 0.010,
            "t": 0.020,
            "width": 0.060,
            "height": 0.080,
            "n_rings": 4,
            "n_sectors": 6,
            "n_phi": 8,
            "apply_symmetry_bcs": true
        }}
    ]))
    .unwrap();
    let all_elems: Vec<u32> = s.model.elements().keys().copied().collect();
    s.run_script(&json!([
        {"command": "model.set.create", "params": {"name": "all_el", "elements": all_elems}},
        {"command": "model.material.create", "params": mat},
        {"command": "model.section.create", "params": {"name": "solid", "set": "all_el", "material": "Steel", "kind": {"type": "solid"}, "formulation": {}}}
    ]))
    .unwrap();
    s
}

#[test]
fn nonlinear_step0_weld_residual_uses_baseline_none_and_reports_step0_residual_norm() {
    let mut s = build_cracked_plate_session(true);
    s.execute(
        "model.initial_field.weld_residual",
        &json!({
            "name": "PlateWRS",
            "joint_type": "plate_butt",
            "material": "ferritic",
            "groove": "single_v",
            "heat_treatment": "as_welded",
            "yield_strength": 230.0e6,
            "yield_is_actual": true,
            "weld_side": "x0_at_bottom",
            "origin": [0.0, 0.0, 0.0],
            "weld_dir": [1.0, 0.0, 0.0],
            "through_thickness_dir": [0.0, 0.0, 1.0],
            "thickness": 0.020,
            "weld_width": 0.025
        }),
    )
    .unwrap();

    s.run_script(&json!([
        {"command": "model.load.create", "params": {"name": "Pull", "type": "pressure", "set": "load_end", "magnitude": -20.0e6}},
        {"command": "model.step.create", "params": {
            "name": "NL",
            "procedure": {"type": "nonlinear_static", "nonlinear_geometry": false, "initial_increment": 0.5, "min_increment": 0.01, "max_increment": 1.0},
            "boundary_conditions": ["crack_fix_rigid", "crack_sym_plane", "crack_sym_midplane"],
            "loads": ["Pull"]
        }}
    ]))
    .unwrap();

    let res = s
        .execute(
            "solve.nonlinear",
            &json!({
                "step": "NL",
                "crack_front": {"set": "crack_front", "rings": 3, "interaction_integral": true}
            }),
        )
        .unwrap();

    let step0_norm = res["step0_residual_norm"].as_f64().expect("step0_residual_norm must be present");
    assert!(step0_norm.is_finite() && step0_norm < 1.0e-6, "step0_residual_norm={step0_norm}");
    let step0_peeq = res["step0_max_peeq"].as_f64().expect("step0_max_peeq must be present");
    assert!(step0_peeq.is_finite() && step0_peeq > 0.0, "expected Step-0 crack-tip yielding (peeq > 0), got {step0_peeq}");
    let fracture = res["fracture"].as_array().expect("fracture results present");
    assert!(!fracture.is_empty());
    let j_val = fracture[0]["rings"][0]["j"].as_f64().expect("j value");
    assert!(j_val > 0.0, "expected positive J preserving Step-0 plasticity, got {j_val}");
}

#[test]
fn skip_step0_equilibrium_opts_out_on_nonlinear_and_is_rejected_on_static() {
    let mut s = build_cracked_plate_session(true);
    s.execute(
        "model.initial_field.weld_residual",
        &json!({
            "name": "PlateWRS",
            "joint_type": "plate_butt",
            "material": "ferritic",
            "groove": "single_v",
            "heat_treatment": "pwht",
            "yield_strength": 200.0e6,
            "yield_is_actual": true,
            "weld_side": "x0_at_bottom",
            "origin": [0.0, 0.0, 0.0],
            "weld_dir": [1.0, 0.0, 0.0],
            "through_thickness_dir": [0.0, 0.0, 1.0],
            "thickness": 0.020,
            "weld_width": 0.012
        }),
    )
    .unwrap();

    s.run_script(&json!([
        {"command": "model.load.create", "params": {"name": "Pull", "type": "pressure", "set": "load_end", "magnitude": -20.0e6}},
        {"command": "model.step.create", "params": {
            "name": "NL",
            "procedure": {"type": "nonlinear_static", "nonlinear_geometry": false, "initial_increment": 0.5, "min_increment": 0.01, "max_increment": 1.0},
            "boundary_conditions": ["crack_fix_rigid", "crack_sym_plane", "crack_sym_midplane"],
            "loads": ["Pull"]
        }},
        {"command": "model.step.create", "params": {
            "name": "Lin",
            "procedure": {"type": "static"},
            "boundary_conditions": ["crack_fix_rigid", "crack_sym_plane", "crack_sym_midplane"],
            "loads": ["Pull"]
        }}
    ]))
    .unwrap();

    let err = s.execute("solve.static", &json!({"step": "Lin", "skip_step0_equilibrium": true})).unwrap_err().to_string();
    assert!(err.contains("skip_step0_equilibrium"), "expected skip_step0_equilibrium rejection, got {err}");

    let res = s.execute("solve.nonlinear", &json!({"step": "NL", "skip_step0_equilibrium": true})).unwrap();
    assert!(res["step0_residual_norm"].is_null());
    assert!(res["step0_max_peeq"].is_null());
    let warnings = res["warnings"].as_array().unwrap();
    assert!(warnings.iter().any(|w| w.as_str().unwrap_or("").contains("skip_step0_equilibrium")), "expected warning, got {warnings:?}");
}

#[test]
fn linear_static_split_routes_annex9d_initial_stress_to_f_sr() {
    let mut s = build_cracked_plate_session(false);
    s.execute(
        "model.initial_field.weld_residual",
        &json!({
            "name": "PlateWRS",
            "joint_type": "plate_butt",
            "material": "ferritic",
            "groove": "single_v",
            "heat_treatment": "as_welded",
            "yield_strength": 250.0e6,
            "yield_is_actual": true,
            "weld_side": "x0_at_bottom",
            "origin": [0.0, 0.0, 0.0],
            "weld_dir": [1.0, 0.0, 0.0],
            "through_thickness_dir": [0.0, 0.0, 1.0],
            "thickness": 0.020,
            "weld_width": 0.025
        }),
    )
    .unwrap();

    s.run_script(&json!([
        {"command": "model.load.create", "params": {"name": "Pull", "type": "pressure", "set": "load_end", "magnitude": -50.0e6}},
        {"command": "model.step.create", "params": {
            "name": "SplitStatic",
            "procedure": {"type": "static"},
            "boundary_conditions": ["crack_fix_rigid", "crack_sym_plane", "crack_sym_midplane"],
            "loads": ["Pull"]
        }}
    ]))
    .unwrap();

    let _res = s
        .execute(
            "solve.static",
            &json!({
                "step": "SplitStatic",
                "auto_crack_front": true,
                "split_primary_secondary": true
            }),
        )
        .unwrap();

    let hist = s.fracture_history("SplitStatic").expect("fracture history present");
    let station = &hist.frames[0].stations[0];
    let sr = &station.split_rings.as_ref().expect("split_rings present")[0];
    let kp = sr.k_i_primary;
    let ksr = sr.k_i_secondary;
    let ktot = station.domain.rings[0].k_i.expect("total k_i");
    assert!(ksr.abs() > 1.0e3, "expected non-zero K_I^SR from Annex 9D F_init, got {ksr}");
    assert!((kp + ksr - ktot).abs() <= 1.0e-5 * ktot.abs().max(1.0), "kp={kp}, ksr={ksr}, ktot={ktot}");
}
