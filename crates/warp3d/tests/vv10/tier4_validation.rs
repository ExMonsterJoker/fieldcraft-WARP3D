//! Tier 4: Strict ASME V&V 10.1-2012 §8 Approach 1 physical validation against
//! NASA/TM-2012-217456 (March 2012, Wells & Allen, Appendix A pp. 71–74),
//! 2219-T8 aluminum surface-cracked tension (SCT) plate, scalar pre-tearing CMOD
//! at `Force = 240.3 kN`.

use fieldcraft_mesh::crack::{CrackParams, CrackTemplate, MidsidePosition, TipConnectivity, UniformCrackMesh, generate_uniform_crack_mesh};
use fieldcraft_model::units::Preset;
use fieldcraft_model::{Elastic, Load, Material, Model, NonlinearStatic, Plastic, Procedure, Step};
use fieldcraft_warp3d::write_deck;

use crate::common::crack_mesh_to_model;
use crate::harness::{assert_clean_run, run_serialized_warp3d};
use crate::stats::{Approach1Input, approach1_area_metric, eng_to_eng_plastic, extract_cmod_and_reaction};

// NASA/TM-2012-217456 Appendix A (pp. 71–74) specimen geometry (SI metres).
const NASA_T: f64 = 0.00950;
const NASA_W_FULL: f64 = 0.08882;
const NASA_L_HALF: f64 = 0.08890;
const NASA_A: f64 = 0.00617;
const NASA_C: f64 = 0.00635;

// 2219-T8 aluminum elastic constants and verbatim 17-point Lab-1 WARP3D engineering curve
// (Appendix A p. 71 & Table A2 p. 74).
const NASA_E: f64 = 74.46e9;
const NASA_NU: f64 = 0.33;
const NASA_LAB1_ENG_CURVE: [(f64, f64); 17] = [
    (0.00426, 317.0e6),
    (0.00540, 361.1e6),
    (0.00609, 375.4e6),
    (0.00721, 386.0e6),
    (0.00835, 391.8e6),
    (0.00954, 396.2e6),
    (0.01057, 399.6e6),
    (0.01159, 402.9e6),
    (0.01247, 405.1e6),
    (0.01362, 408.5e6),
    (0.01481, 411.4e6),
    (0.01578, 414.3e6),
    (0.02600, 437.4e6),
    (0.03613, 454.4e6),
    (0.04666, 464.8e6),
    (0.05645, 469.8e6),
    (0.06377, 472.2e6),
];

// Strictly pre-tearing scalar SRQ at Force = 240.3 kN (Table A2 p. 74).
// (Tearing initiation at 252.0 kN / 0.11354 mm is excluded per stationary-crack Non-Goal.)
const NASA_FORCE_FULL_N: f64 = 240_300.0;
const NASA_CMOD_EXP_M: f64 = 0.10312e-3;
const NASA_DELTA_EXP_FRAC: f64 = 0.030;
const NASA_DELTA_MOD_FRAC: f64 = 0.045;
const NASA_M_GATE: f64 = 0.10;
const NASA_M_CONDITIONAL_K4: f64 = 0.07;

const NASA_EPFM_STEPS: usize = 40;
/// WARP3D `convergence test norm res tol` is in percent (`ratio*100`):
/// `1.0e-4` => `1.0e-6` relative force residual.
const WARP_FORCE_TOL_1E6_REL: f64 = 1.0e-4;
/// Non-gating §4.1 `30–150 kN` elastic stiffness reference (`2,676 kN/mm ± 2.5%`).
const NASA_STIFFNESS_EXP_KN_PER_MM: f64 = 2_676.0;

fn nasa_plate_params() -> CrackParams {
    CrackParams {
        template: CrackTemplate::PlateSurface,
        a: NASA_A,
        c: Some(NASA_C),
        t: NASA_T,
        width: Some(0.5 * NASA_W_FULL),
        height: Some(NASA_L_HALF),
        tube_radius_ratio: 0.15,
        tip_connectivity: TipConnectivity::Untied,
        midside_position: MidsidePosition::Midpoint,
        ..Default::default()
    }
}

fn nasa_al2219_material() -> Material {
    let points = eng_to_eng_plastic(NASA_E, &NASA_LAB1_ENG_CURVE).expect("valid NASA 2219-T8 engineering curve");
    Material { elastic: Some(Elastic::Isotropic { young: NASA_E, poisson: NASA_NU }), plastic: Some(Plastic::Table { points }), ..Default::default() }
}

fn nasa_remote_stress(full_load_n: f64) -> f64 {
    full_load_n / (NASA_W_FULL * NASA_T)
}

fn build_nasa_elastic_model(level: usize) -> (Model, UniformCrackMesh) {
    let params = nasa_plate_params();
    let u = generate_uniform_crack_mesh(&params, level).expect("uniform NASA PlateSurface mesh");
    let mut model = crack_mesh_to_model(&u.mesh, CrackTemplate::PlateSurface, nasa_al2219_material());
    model.add_load("tension", Load::Pressure { set: "load_end".into(), magnitude: -nasa_remote_stress(NASA_FORCE_FULL_N) }).unwrap();
    let mut step = Step::new("NASA_Elastic", Procedure::Static {});
    step.boundary_conditions.insert("crack_sym_plane".into());
    step.boundary_conditions.insert("crack_sym_midplane".into());
    step.boundary_conditions.insert("crack_fix_rigid".into());
    step.loads.insert("tension".into());
    model.add_step(step, None).unwrap();
    (model, u)
}

fn build_nasa_epfm_model(level: usize) -> (Model, UniformCrackMesh) {
    let params = nasa_plate_params();
    let u = generate_uniform_crack_mesh(&params, level).expect("uniform NASA PlateSurface mesh");
    let mut model = crack_mesh_to_model(&u.mesh, CrackTemplate::PlateSurface, nasa_al2219_material());
    model.add_load("tension", Load::Pressure { set: "load_end".into(), magnitude: -nasa_remote_stress(NASA_FORCE_FULL_N) }).unwrap();
    let mut nl = NonlinearStatic {
        nonlinear_geometry: false,
        initial_increment: 1.0 / (NASA_EPFM_STEPS as f64),
        max_increments: NASA_EPFM_STEPS as u32,
        max_iterations: 25,
        ..NonlinearStatic::default()
    };
    nl.tolerances.force = WARP_FORCE_TOL_1E6_REL;
    let mut step = Step::new("NASA_EPFM", Procedure::NonlinearStatic(nl));
    step.boundary_conditions.insert("crack_sym_plane".into());
    step.boundary_conditions.insert("crack_sym_midplane".into());
    step.boundary_conditions.insert("crack_fix_rigid".into());
    step.loads.insert("tension".into());
    model.add_step(step, None).unwrap();
    (model, u)
}

#[test]
fn tier4_nasa_tm217456_preflight_curve_mesh_and_deck() {
    let pts = eng_to_eng_plastic(NASA_E, &NASA_LAB1_ENG_CURVE).unwrap();
    assert_eq!(pts.len(), 17);
    assert_eq!(pts[0].strain, 0.0);
    assert_eq!(pts[0].stress, 317.0e6);
    for pair in pts.windows(2) {
        assert!(pair[1].strain > pair[0].strain, "non-increasing plastic strain");
        assert!(pair[1].stress > pair[0].stress, "non-increasing stress");
    }

    let (model, u) = build_nasa_epfm_model(3);
    assert_eq!(u.mesh.elements.len(), 3_618);
    assert!(!u.mesh.summary.curvature_clamped);
    assert!((u.mesh.summary.r_box - 0.15 * NASA_A).abs() <= 1e-15);

    let has_origin = model.nodes().values().any(|n| (n.xyz[0] * n.xyz[0] + n.xyz[1] * n.xyz[1] + n.xyz[2] * n.xyz[2]).sqrt() <= 1e-9);
    assert!(has_origin, "expected unconstrained corner node at [0, 0, 0]");

    let deck = write_deck(&model, Some("NASA_EPFM"), None, Preset::MKgS).unwrap();
    assert!(deck.text.contains("norm res tol 1.0000e-4"));
}

#[test]
#[ignore = "heavy: live WARP3D 18.5.0 V&V10 Tier 4"]
fn live_tier4_nasa_tm217456_cmod_validation() {
    // Phase 1: Linear-elastic k = 3 vs k = 4 CMOD discretization check.
    let (el_k3_model, _) = build_nasa_elastic_model(3);
    let Some((sol_el_k3, telem_el_k3)) = run_serialized_warp3d("tier4_nasa_elastic_k3", &el_k3_model, "NASA_Elastic", None, None) else {
        return;
    };
    assert_clean_run("tier4_nasa_elastic_k3", 1, &sol_el_k3, &telem_el_k3);
    let cmod_el_k3 = extract_cmod_and_reaction(&el_k3_model, &sol_el_k3, NASA_FORCE_FULL_N).expect("elastic k=3 CMOD");

    let (el_k4_model, _) = build_nasa_elastic_model(4);
    let (sol_el_k4, telem_el_k4) =
        run_serialized_warp3d("tier4_nasa_elastic_k4", &el_k4_model, "NASA_Elastic", None, Some(4)).expect("elastic k=4 WARP3D run");
    assert_clean_run("tier4_nasa_elastic_k4", 1, &sol_el_k4, &telem_el_k4);
    let cmod_el_k4 = extract_cmod_and_reaction(&el_k4_model, &sol_el_k4, NASA_FORCE_FULL_N).expect("elastic k=4 CMOD");

    let el_disc_delta = (cmod_el_k4.cmod - cmod_el_k3.cmod).abs() / cmod_el_k4.cmod.abs();
    let el_stiffness_k3 = (NASA_FORCE_FULL_N / 1e3) / (cmod_el_k3.cmod * 1e3);
    println!(
        "[tier4_nasa] Elastic CMOD check: k=3 -> {:.6} mm (stiffness={:.1} kN/mm), k=4 -> {:.6} mm, rel_delta={:.4}%",
        cmod_el_k3.cmod * 1e3,
        el_stiffness_k3,
        cmod_el_k4.cmod * 1e3,
        el_disc_delta * 100.0
    );

    // Phase 2: Primary Grid 2 (k = 3, 3,618 Hex20) EPFM physical validation at 240.3 kN.
    let (ep_k3_model, _) = build_nasa_epfm_model(3);
    let (sol_ep_k3, telem_ep_k3) = run_serialized_warp3d("tier4_nasa_epfm_k3", &ep_k3_model, "NASA_EPFM", None, None).expect("EPFM k=3 WARP3D run");
    assert_clean_run("tier4_nasa_epfm_k3", NASA_EPFM_STEPS, &sol_ep_k3, &telem_ep_k3);
    let cmod_ep_k3 = extract_cmod_and_reaction(&ep_k3_model, &sol_ep_k3, NASA_FORCE_FULL_N).expect("EPFM k=3 CMOD");

    // Non-gating §4.1 30–150 kN secant stiffness diagnostic (frames 5 -> 30.0375 kN, 25 -> 150.1875 kN).
    if let Some(hist) = sol_ep_k3.static_result.nonlinear.as_ref()
        && hist.frames.len() > 25
        && let Some(pos) = sol_ep_k3.static_result.nodes.iter().position(|&n| n == cmod_ep_k3.corner_node)
    {
        let cmod_f5_mm = 2.0 * hist.frames[5].displacement[pos][1] * 1e3;
        let cmod_f25_mm = 2.0 * hist.frames[25].displacement[pos][1] * 1e3;
        let df_kn = (NASA_FORCE_FULL_N / 1e3) * ((25.0 - 5.0) / (NASA_EPFM_STEPS as f64));
        let dcmod_mm = cmod_f25_mm - cmod_f5_mm;
        if dcmod_mm.abs() > 1e-12 {
            let stiffness_kn_mm = df_kn / dcmod_mm;
            let stiffness_rel_diff = (stiffness_kn_mm - NASA_STIFFNESS_EXP_KN_PER_MM) / NASA_STIFFNESS_EXP_KN_PER_MM;
            println!(
                "[tier4_nasa] Non-gating 30-150 kN secant stiffness: {:.1} kN/mm vs NASA §4.1 {:.1} kN/mm +/- 2.5% (diff={:+.2}%)",
                stiffness_kn_mm,
                NASA_STIFFNESS_EXP_KN_PER_MM,
                stiffness_rel_diff * 100.0
            );
        }
    }

    let delta_mod_k3 = NASA_DELTA_MOD_FRAC * cmod_ep_k3.cmod;
    let delta_exp = NASA_DELTA_EXP_FRAC * NASA_CMOD_EXP_M;
    let a1_k3 = approach1_area_metric(Approach1Input { w_mod: cmod_ep_k3.cmod, delta_mod: delta_mod_k3, w_exp: NASA_CMOD_EXP_M, delta_exp })
        .expect("Approach 1 metric (k=3)");

    let rel_cmod_diff = (cmod_ep_k3.cmod - NASA_CMOD_EXP_M) / NASA_CMOD_EXP_M;
    println!(
        "[tier4_nasa] EPFM k=3 @ 240.3 kN: corner_node={}, 2*|R_y|={:.4} kN (rel_err={:.3e}), w_mod={:.5} mm, w_exp={:.5} mm (diff={:+.3}%), delta_mod={:.5} mm, delta_exp={:.5} mm, sigma_mod={:.6} mm, sigma_exp={:.6} mm, A={:.6} mm, M={:.4}% (gate <= 10.0%)",
        cmod_ep_k3.corner_node,
        cmod_ep_k3.full_plate_reaction_y / 1e3,
        cmod_ep_k3.rel_load_error,
        cmod_ep_k3.cmod * 1e3,
        NASA_CMOD_EXP_M * 1e3,
        rel_cmod_diff * 100.0,
        delta_mod_k3 * 1e3,
        delta_exp * 1e3,
        a1_k3.sigma_mod * 1e3,
        a1_k3.sigma_exp * 1e3,
        a1_k3.area * 1e3,
        a1_k3.normalized_m * 100.0,
    );

    // Phase 3: Conditional k = 4 EPFM check if M > 7%.
    if a1_k3.normalized_m > NASA_M_CONDITIONAL_K4 {
        println!("[tier4_nasa] M={:.4}% > 7.0%; triggering conditional k = 4 EPFM check", a1_k3.normalized_m * 100.0);
        let (ep_k4_model, _) = build_nasa_epfm_model(4);
        let (sol_ep_k4, telem_ep_k4) =
            run_serialized_warp3d("tier4_nasa_epfm_k4", &ep_k4_model, "NASA_EPFM", None, Some(4)).expect("EPFM k=4 WARP3D run");
        assert_clean_run("tier4_nasa_epfm_k4", NASA_EPFM_STEPS, &sol_ep_k4, &telem_ep_k4);
        let cmod_ep_k4 = extract_cmod_and_reaction(&ep_k4_model, &sol_ep_k4, NASA_FORCE_FULL_N).expect("EPFM k=4 CMOD");
        let a1_k4 = approach1_area_metric(Approach1Input {
            w_mod: cmod_ep_k4.cmod,
            delta_mod: NASA_DELTA_MOD_FRAC * cmod_ep_k4.cmod,
            w_exp: NASA_CMOD_EXP_M,
            delta_exp,
        })
        .expect("Approach 1 metric (k=4)");
        let ep_disc_delta = (cmod_ep_k4.cmod - cmod_ep_k3.cmod).abs() / cmod_ep_k4.cmod.abs();
        println!(
            "[tier4_nasa] Conditional EPFM k=4: w_mod={:.5} mm, 2*|R_y|={:.4} kN (rel_err={:.3e}), k3-vs-k4 delta={:.4}%, A={:.6} mm, M={:.4}%",
            cmod_ep_k4.cmod * 1e3,
            cmod_ep_k4.full_plate_reaction_y / 1e3,
            cmod_ep_k4.rel_load_error,
            ep_disc_delta * 100.0,
            a1_k4.area * 1e3,
            a1_k4.normalized_m * 100.0
        );
        assert!(a1_k4.normalized_m <= NASA_M_GATE, "Tier 4 conditional k=4 Approach 1 M={:.4}% > 10.0%", a1_k4.normalized_m * 100.0);
    }

    assert!(a1_k3.normalized_m <= NASA_M_GATE, "Tier 4 k=3 Approach 1 M={:.4}% > 10.0%", a1_k3.normalized_m * 100.0);
}
