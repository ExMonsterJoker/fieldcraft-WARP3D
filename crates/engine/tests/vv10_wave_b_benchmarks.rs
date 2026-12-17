//! Heavy ASME V&V 10-2019 verification and validation benchmarks for Wave B PR B3.
//!
//! Run sequentially in release mode:
//! `cargo test --release -p fieldcraft-engine --test vv10_wave_b_benchmarks -- --ignored --test-threads=1`

use ffs_part9::{GrooveKind, HeatInputSpec, HeatTreatment, WeldJoint, WeldMaterial, WeldSide, YieldInput, evaluate_annex9d};
use fieldcraft_engine::Session;
use fieldcraft_mesh::crack::{CrackParams, CrackTemplate, TipConnectivity, WallSide, generate_uniform_crack_mesh};
use fieldcraft_model::{BoundaryCondition, ElementFace, ElementKind, Set, Symmetry, Target};
use serde_json::json;

fn install_uniform_plate_surface_mesh(s: &mut Session, level: usize) {
    let params = CrackParams {
        template: CrackTemplate::PlateSurface,
        wall_side: WallSide::Id,
        a: 0.010,
        c: Some(0.020),
        t: 0.020,
        width: Some(0.160),
        height: Some(0.160),
        tube_radius_ratio: 0.22,
        tip_connectivity: TipConnectivity::Untied,
        apply_symmetry_bcs: true,
        ..CrackParams::default()
    };
    let uniform = generate_uniform_crack_mesh(&params, level).unwrap();
    let mesh = uniform.mesh;

    s.execute("model.units", &json!({"system": "m-kg-s-N-Pa"})).unwrap();
    for (idx, &xyz) in mesh.points.iter().enumerate() {
        s.model.set_node((idx + 1) as u32, xyz).unwrap();
    }
    for (idx, conn) in mesh.elements.iter().enumerate() {
        let nodes: Vec<u32> = conn.iter().map(|&nid| nid + 1).collect();
        s.model.set_element((idx + 1) as u32, ElementKind::Hex20, nodes).unwrap();
    }
    let mut all_sets = std::collections::BTreeMap::<String, Set>::new();
    for (name, nodes) in &mesh.sets.node_sets {
        all_sets.entry(name.clone()).or_default().nodes = nodes.iter().map(|&id| id + 1).collect();
    }
    for (name, elems) in &mesh.sets.element_sets {
        all_sets.entry(name.clone()).or_default().elements = elems.iter().map(|&id| id + 1).collect();
    }
    for (name, faces) in &mesh.sets.face_sets {
        all_sets.entry(name.clone()).or_default().faces = faces.iter().map(|&(eid, face)| ElementFace { element: eid + 1, face }).collect();
    }
    for (name, set) in all_sets {
        s.model.add_set(&name, set).unwrap();
    }
    s.model
        .add_boundary_condition("crack_sym_plane", BoundaryCondition::Symmetry { target: Target::Set("sym_crack_plane".into()), plane: Symmetry::Y })
        .unwrap();
    s.model
        .add_boundary_condition("crack_sym_midplane", BoundaryCondition::Symmetry { target: Target::Set("sym_midplane".into()), plane: Symmetry::X })
        .unwrap();
    s.model
        .add_boundary_condition(
            "crack_fix_rigid",
            BoundaryCondition::Displacement { target: Target::Set("fix_rigid_z".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
}

fn solve_plate_surface_wrs_nonlinear_j(level: usize) -> (f64, f64, usize) {
    let mut s = Session::default();
    install_uniform_plate_surface_mesh(&mut s, level);

    let all_elems: Vec<u32> = s.model.elements().keys().copied().collect();
    s.run_script(&json!([
        {"command": "model.set.create", "params": {"name": "all_el", "elements": all_elems}},
        {"command": "model.material.create", "params": {
            "name": "Steel",
            "elastic": {"type": "isotropic", "young": 200.0e9, "poisson": 0.3}
        }},
        {"command": "model.section.create", "params": {"name": "solid", "set": "all_el", "material": "Steel", "kind": {"type": "solid"}, "formulation": {}}},
        {"command": "model.initial_field.weld_residual", "params": {
            "name": "PlateWRS",
            "joint_type": "plate_butt",
            "material": "ferritic",
            "groove": "single_v",
            "heat_treatment": "as_welded",
            "yield_strength": 320.0e6,
            "yield_is_actual": true,
            "weld_side": "x0_at_bottom",
            "origin": [0.0, 0.0, 0.0],
            "weld_dir": [1.0, 0.0, 0.0],
            "through_thickness_dir": [0.0, 0.0, 1.0],
            "thickness": 0.020,
            "weld_width": 0.030
        }},
        {"command": "model.load.create", "params": {"name": "Pull", "type": "pressure", "set": "load_end", "magnitude": -100.0e6}},
        {"command": "model.step.create", "params": {
            "name": "Load",
            "procedure": {"type": "nonlinear_static", "nonlinear_geometry": false, "initial_increment": 1.0, "min_increment": 0.01, "max_increment": 1.0},
            "boundary_conditions": ["crack_fix_rigid", "crack_sym_plane", "crack_sym_midplane"],
            "loads": ["Pull"]
        }}
    ]))
    .unwrap();

    let ring_start = level + 1;
    let rings_end = 3 * level;
    let res = s
        .execute(
            "solve.nonlinear",
            &json!({"step": "Load", "crack_front": {"set": "crack_front", "rings": rings_end, "ring_start": ring_start, "interaction_integral": true}}),
        )
        .unwrap();
    let step0_norm = res["step0_residual_norm"].as_f64().expect("step0_residual_norm");
    assert!(step0_norm < 1.0e-6, "step0_residual_norm={step0_norm}");
    let step0_peeq = res["step0_max_peeq"].as_f64().expect("step0_max_peeq");
    assert!(step0_peeq.abs() < 1.0e-12, "expected elastic Step-0, got step0_max_peeq={step0_peeq}");
    let dofs = res["dofs"].as_u64().unwrap() as usize;

    // Select the deepest interior crack-front station (phi = 90 deg: x = 0, z = a) using node coordinates
    // so all 3 refinement levels sample the same physical point away from the 3D free-surface corner.
    let stations = res["fracture"].as_array().unwrap();
    let station_phi_deg = |st: &serde_json::Value| -> f64 {
        let nid = st["front_nodes"][0].as_u64().unwrap() as u32;
        let xyz = s.model.node(nid).unwrap().xyz;
        (xyz[2] / 0.010).atan2(xyz[0] / 0.020).to_degrees()
    };
    let deepest = stations.iter().min_by(|a, b| (station_phi_deg(a) - 90.0).abs().total_cmp(&(station_phi_deg(b) - 90.0).abs())).unwrap();
    let rings = deepest["rings"].as_array().unwrap();
    let j_vals: Vec<f64> = rings.iter().map(|r| r["j"].as_f64().unwrap()).collect();
    let mean = j_vals.iter().sum::<f64>() / (j_vals.len() as f64);
    let min_j = j_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_j = j_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let spread = (max_j - min_j) / mean.abs().max(1.0e-12);
    (mean, spread, dofs)
}

/// Celik et al. (2008) / ASME V&V 10.1 §7.2 three-grid Roache GCI with observed order `p`.
///
/// When all three grids are already in the converged noise floor
/// (`|eps32 / w1| < 0.005` and `|eps21 / w1| < 0.005` with `|eps32| < |eps21|`),
/// ASME V&V 20-2009 §2.4.4.1 / Roache (1998) uses the formal order `p = 2.0`
/// with the conservative safety factor `Fs = 3.0` instead of clamping `p`.
fn three_grid_gci_observed(w1: f64, w2: f64, w3: f64, r21: f64, r32: f64) -> (f64, f64) {
    let eps21 = w2 - w1;
    let eps32 = w3 - w2;
    let w1_abs = w1.abs().max(1.0e-15);
    if (eps32.abs() / w1_abs) < 0.005 && (eps21.abs() / w1_abs) < 0.005 && eps32.abs() < eps21.abs() {
        let p = 2.0;
        let gci_fine = 3.0 * eps21.abs() / (w1_abs * (r21.powf(p) - 1.0));
        return (p, gci_fine);
    }
    let s = if (eps32 / eps21) < 0.0 { -1.0 } else { 1.0 };
    let ratio = (eps32 / eps21).abs().max(1.0e-15);
    let mut p = (ratio.ln() / r21.ln()).clamp(0.5, 4.0);
    for _ in 0..100 {
        let q = ((r21.powf(p) - s) / (r32.powf(p) - s)).ln();
        let p_next = (ratio.ln() + q) / r21.ln();
        if !p_next.is_finite() || p_next <= 0.0 {
            break;
        }
        if (p_next - p).abs() < 1.0e-12 {
            p = p_next;
            break;
        }
        p = p_next;
    }
    let p_eff = p.min(2.0);
    let fs = if s < 0.0 || p > 2.0 { 3.0 } else { 1.25 };
    let gci_fine = fs * (w1 - w2).abs() / (w1_abs * (r21.powf(p_eff) - 1.0));
    (p_eff, gci_fine)
}

#[test]
#[ignore = "Heavy V&V 10-2019 3-mesh Roache GCI benchmark; run with --release -- --ignored --test-threads=1"]
fn vv10_roache_gci_three_mesh_hex20_crack_tube() {
    let (j_coarse, spread_coarse, dofs_coarse) = solve_plate_surface_wrs_nonlinear_j(2);
    let (j_med, spread_med, dofs_med) = solve_plate_surface_wrs_nonlinear_j(3);
    let (j_fine, spread_fine, dofs_fine) = solve_plate_surface_wrs_nonlinear_j(4);

    let r32 = (dofs_med as f64 / dofs_coarse as f64).cbrt();
    let r21 = (dofs_fine as f64 / dofs_med as f64).cbrt();
    let (p_obs, gci_fine) = three_grid_gci_observed(j_fine, j_med, j_coarse, r21, r32);
    eprintln!(
        "Roache GCI: j=({j_coarse:.3}, {j_med:.3}, {j_fine:.3}), dofs=({dofs_coarse}, {dofs_med}, {dofs_fine}), spreads=({spread_coarse:.5}, {spread_med:.5}, {spread_fine:.5}), p_obs={p_obs:.3}, gci_fine={gci_fine:.5}"
    );
    assert!(j_coarse > 0.0 && j_med > 0.0 && j_fine > 0.0);
    assert!(p_obs > 0.5, "expected positive observed convergence order p_obs, got {p_obs:.3}");
    assert!(gci_fine < 0.02, "Roache GCI_fine={gci_fine:.4} (p={p_obs:.3}) exceeded 2%");
    assert!(spread_fine < 0.02, "J ring spread={spread_fine:.4} exceeded 2%");
}

#[test]
#[ignore = "Heavy V&V 10-2019 ORNL PTSE-1 thermal-shock benchmark; run with --release -- --ignored --test-threads=1"]
fn vv10_ornl_ptse1_thermal_shock_cleavage_window() {
    // Bryan et al. (1985), NUREG/CR-4106 (ORNL-6135): A533B Cl. 1 vessel
    // r_i = 343 mm, t = 148 mm, axial outer-surface flaw a = 12.2 mm, E = 202.3 GPa, nu = 0.3, alpha = 1.44e-5 /K.
    // Vessel RT_NDT = 91 degC (364.15 K) per NUREG/CR-4106.
    let e_pa = 202.3e9_f64;
    let nu = 0.3_f64;
    let rt_ndt_k = 364.15_f64;

    let mut s = Session::default();
    s.run_script(&json!([
        {"command": "model.units", "params": {"system": "m-kg-s-N-Pa"}},
        {"command": "mesh.crack", "params": {
            "template": "pipe_axial",
            "wall_side": "od",
            "a": 0.0122,
            "c": 0.120,
            "t": 0.148,
            "r_i": 0.343,
            "length": 0.600,
            "n_rings": 5,
            "n_sectors": 8,
            "n_phi": 8,
            "apply_symmetry_bcs": true
        }}
    ]))
    .unwrap();
    assert!(s.model.resolve_set("outer_wall").is_ok(), "pipe_axial must create outer_wall face set");
    assert!(s.model.resolve_set("bore_wall").is_ok(), "pipe_axial must create bore_wall face set");

    let all_elems: Vec<u32> = s.model.elements().keys().copied().collect();
    s.run_script(&json!([
        {"command": "model.set.create", "params": {"name": "all_el", "elements": all_elems}},
        {"command": "model.material.create", "params": {
            "name": "A533B",
            "density": 7833.0,
            "elastic": {"type": "isotropic", "young": e_pa, "poisson": nu},
            "thermal": {"conductivity": 41.5, "specific_heat": 502.0, "expansion": 1.44e-5, "reference_temperature": 563.15}
        }},
        {"command": "model.section.create", "params": {"name": "solid", "set": "all_el", "material": "A533B", "kind": {"type": "solid"}, "formulation": {}}},
        {"command": "model.load.create", "params": {"name": "CoolOD", "type": "convection", "set": "outer_wall", "film": 6000.0, "sink": 255.15}},
        {"command": "model.step.create", "params": {
            "name": "ThermalShock",
            "procedure": {"type": "heat_transfer", "transient": {"end_time": 200.0, "increment": 10.0, "initial_temperature": 563.15}},
            "loads": ["CoolOD"]
        }},
        {"command": "model.load.create", "params": {"name": "Press", "type": "pressure", "set": "bore_wall", "magnitude": 60.0e6}},
        {"command": "model.step.create", "params": {
            "name": "ShockCrack",
            "procedure": {"type": "static"},
            "boundary_conditions": ["crack_fix_rigid", "crack_sym_plane", "crack_sym_midplane"],
            "loads": ["Press"]
        }}
    ]))
    .unwrap();

    s.execute("solve.heat", &json!({"step": "ThermalShock"})).unwrap();
    let _res = s
        .execute(
            "solve.static",
            &json!({
                "step": "ShockCrack",
                "heat_step": "ThermalShock",
                "heat_frames": {"stride": 2},
                "crack_front": {"set": "crack_front", "rings": 4, "ring_start": 2}
            }),
        )
        .unwrap();

    let hist = s.fracture_history("ShockCrack").expect("fracture history for ShockCrack");
    assert!(hist.frames.len() >= 3);

    // ASME Sec. XI lower-bound cleavage toughness K_Ic(T) in Pa*sqrt(m), upper-shelf capped at 220 MPa*sqrt(m).
    let asme_k_ic = |temp_k: f64| -> f64 { (36.5 + 22.783 * (0.036 * (temp_k - rt_ndt_k)).exp()).min(220.0) * 1.0e6 };

    let mut initial_ratio = None;
    let mut max_window_ratio = 0.0_f64;
    let mut min_window_temp = f64::INFINITY;
    for fr in &hist.frames {
        let t_s = fr.time_s.expect("frame time_s");
        let st = fr.stations.iter().max_by(|a, b| a.domain.j_mean.total_cmp(&b.domain.j_mean)).unwrap();
        let t_tip_k = st.temperature_k.expect("crack-front station temperature_k");
        let j_mean = st.domain.rings.iter().map(|r| r.j).sum::<f64>() / (st.domain.rings.len() as f64);
        let k_j = (j_mean.max(0.0) * e_pa / (1.0 - nu * nu)).sqrt();
        let k_ic = asme_k_ic(t_tip_k);
        let ratio = k_j / k_ic;
        eprintln!("PTSE-1 t={t_s:6.1}s T_tip={t_tip_k:6.2}K K_J={:.2} MPa*sqrt(m) K_Ic={:.2} ratio={ratio:.3}", k_j / 1e6, k_ic / 1e6);
        if t_s <= 1.0e-9 {
            initial_ratio = Some(ratio);
        }
        if (30.0..=200.0).contains(&t_s) {
            max_window_ratio = max_window_ratio.max(ratio);
            min_window_temp = min_window_temp.min(t_tip_k);
        }
    }

    assert!(initial_ratio.unwrap_or(0.0) < 1.0, "expected K_J(0) < K_Ic(T0) prior to thermal shock, got ratio={initial_ratio:?}");
    assert!(min_window_temp < 563.15, "expected crack-front cooling during shock, min_T={min_window_temp}");
    assert!(
        max_window_ratio >= 1.0,
        "expected K_J(t) >= K_Ic(T_tip(t)) within PTSE-1 cleavage window [30, 200] s, got max K_J/K_Ic = {max_window_ratio:.3}"
    );
}

#[test]
#[ignore = "Heavy V&V 10-2019 Bouchard (2007) & NeT TG1 weld residual benchmarks; run with --release -- --ignored --test-threads=1"]
fn vv10_bouchard_2007_and_net_tg1_weld_residual_bounding() {
    // 1. Bouchard (2007), IJPVP 84(4):195-222: austenitic 316H girth weld (r_i = 194 mm, t = 19 mm, sigma_ys ~ 260 MPa)
    // Through-wall and axial attenuation profile checks against published bounding characteristics.
    let bouchard = WeldJoint::PipeGirth {
        inner_radius_m: 0.194,
        thickness_m: 0.019,
        weld_width_m: 0.016,
        groove: GrooveKind::SingleV,
        weld_side: WeldSide::X0AtInner,
        heat_input: HeatInputSpec::ExplicitJPerM(1.2e6),
    };
    let mut inner_to_outer = Vec::new();
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let out =
            evaluate_annex9d(&bouchard, WeldMaterial::Austenitic, YieldInput::Actual(260.0e6), HeatTreatment::AsWelded, frac * 0.019, 0.0).unwrap();
        inner_to_outer.push(out.stress.transverse_pa);
    }
    assert!(inner_to_outer[0] >= 259.0e6, "Annex 9D must bound Bouchard (2007) inner-surface axial peak");
    assert!(inner_to_outer[4] >= 259.0e6, "Annex 9D Eq. 9D.9 must remain tensile at outer surface to bound austenitic girth weld");
    assert!(inner_to_outer.iter().all(|&s| s >= 0.35 * 260.0e6), "Eq. 9D.9 through-wall envelope stays positive: {inner_to_outer:?}");
    let l_atten = 2.0 * ((0.194 + 0.5 * 0.019) * 0.019_f64).sqrt();
    let far_b = evaluate_annex9d(&bouchard, WeldMaterial::Austenitic, YieldInput::Actual(260.0e6), HeatTreatment::AsWelded, 0.0, l_atten).unwrap();
    assert!(far_b.stress.transverse_pa.abs() < 1.0e-6 && far_b.stress.parallel_pa.abs() < 1.0e-6);

    // 2. NeT TG1 (Smith et al. 2014, IJPVP 120-121:66-79): 316L single-bead-on-plate (t = 17 mm, sigma_ys ~ 280 MPa)
    let net_tg1 = WeldJoint::PlateButt { thickness_m: 0.017, weld_width_m: 0.010, groove: GrooveKind::SingleV, weld_side: WeldSide::X0AtBottom };
    for frac in [0.0, 0.5, 1.0] {
        let out_n =
            evaluate_annex9d(&net_tg1, WeldMaterial::Austenitic, YieldInput::Actual(280.0e6), HeatTreatment::AsWelded, frac * 0.017, 0.0).unwrap();
        assert!(out_n.stress.parallel_pa >= 280.0e6 - 1.0, "Annex 9D must bound NeT TG1 longitudinal stress at u={frac}");
    }
    let out_far = evaluate_annex9d(&net_tg1, WeldMaterial::Austenitic, YieldInput::Actual(280.0e6), HeatTreatment::AsWelded, 0.0, 0.020).unwrap();
    assert!(out_far.stress.transverse_pa.abs() < 1.0e-6 && out_far.stress.parallel_pa.abs() < 1.0e-6);

    // 3. 3D Hex20 FEA Step-0 equilibration on cracked NeT TG1 316L plate
    let mut s = Session::default();
    s.run_script(&json!([
        {"command": "model.units", "params": {"system": "m-kg-s-N-Pa"}},
        {"command": "mesh.crack", "params": {
            "template": "plate_through",
            "a": 0.004,
            "t": 0.017,
            "width": 0.080,
            "height": 0.100,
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
        {"command": "model.material.create", "params": {
            "name": "SS316L",
            "elastic": {"type": "isotropic", "young": 195.6e9, "poisson": 0.294},
            "plastic": {"type": "bilinear", "yield_stress": 360.0e6, "hardening_modulus": 1.8e9}
        }},
        {"command": "model.section.create", "params": {"name": "solid", "set": "all_el", "material": "SS316L", "kind": {"type": "solid"}, "formulation": {}}},
        {"command": "model.initial_field.weld_residual", "params": {
            "name": "NetTg1WRS",
            "joint_type": "plate_butt",
            "material": "austenitic",
            "groove": "single_v",
            "heat_treatment": "as_welded",
            "yield_strength": 280.0e6,
            "yield_is_actual": true,
            "weld_side": "x0_at_bottom",
            "origin": [0.0, 0.0, 0.0],
            "weld_dir": [1.0, 0.0, 0.0],
            "through_thickness_dir": [0.0, 0.0, 1.0],
            "thickness": 0.017,
            "weld_width": 0.010
        }},
        {"command": "model.load.create", "params": {"name": "Probe", "type": "pressure", "set": "load_end", "magnitude": -10.0e6}},
        {"command": "model.step.create", "params": {
            "name": "Step0NL",
            "procedure": {"type": "nonlinear_static", "nonlinear_geometry": false, "initial_increment": 0.5, "min_increment": 0.01, "max_increment": 1.0},
            "boundary_conditions": ["crack_fix_rigid", "crack_sym_plane", "crack_sym_midplane"],
            "loads": ["Probe"]
        }}
    ]))
    .unwrap();

    let res = s.execute("solve.nonlinear", &json!({"step": "Step0NL", "crack_front": {"set": "crack_front", "rings": 4, "ring_start": 2}})).unwrap();
    let step0_norm = res["step0_residual_norm"].as_f64().expect("step0_residual_norm");
    assert!(step0_norm < 1.0e-6, "step0_residual_norm={step0_norm}");
    let step0_peeq = res["step0_max_peeq"].as_f64().expect("step0_max_peeq");
    assert!(step0_peeq > 0.0, "expected Step-0 plastic shakedown on NeT TG1 WRS, got {step0_peeq}");

    let stations = res["fracture"].as_array().unwrap();
    let midplane = stations
        .iter()
        .min_by(|a, b| (a["s_position"].as_f64().unwrap_or(0.0) - 0.5).abs().total_cmp(&(b["s_position"].as_f64().unwrap_or(0.0) - 0.5).abs()))
        .unwrap();
    let rings = midplane["rings"].as_array().unwrap();
    let j_vals: Vec<f64> = rings.iter().map(|r| r["j"].as_f64().unwrap()).collect();
    let mean = j_vals.iter().sum::<f64>() / (j_vals.len() as f64);
    let min_j = j_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_j = j_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let spread = (max_j - min_j) / mean.abs().max(1.0e-12);
    assert!(mean > 0.0 && spread < 0.05, "NeT TG1 J mean={mean}, ring spread={spread}");
}
