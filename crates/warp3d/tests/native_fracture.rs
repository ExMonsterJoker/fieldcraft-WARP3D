//! Integration tests for `run_native_fracture` on `vv10` `PlateSurface` (`Hex20`)
//! and `evaluate_step_ffs`, plus optional A/B parity against external `warp3d`.

#[path = "common/mod.rs"]
mod common;

use fieldcraft_mesh::crack::{CrackParams, CrackTemplate, MidsidePosition, TipConnectivity, generate_uniform_crack_mesh};
use fieldcraft_model::{Load, Model, NonlinearStatic, Procedure, Step};
use fieldcraft_solver::Limits;
use fieldcraft_warp3d::{
    CrackFrontSpec, CrackFunctionType, FadConfig, FadOption, FfsRequest, KrSource, LrInput, RingExclusion, StationSelection, ToughnessInput,
    evaluate_step_ffs, find_warp3d_binary, run_native_fracture, run_warp3d,
};

use crate::common::{E_API579A, NU_API579A, SIGMA_YS_API579A, api579a_steel_material, crack_mesh_to_model};

fn plate_surface_model(nonlinear: bool, n_steps: usize) -> Model {
    let t = 0.0254_f64;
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
    let u = generate_uniform_crack_mesh(&params, 2).expect("PlateSurface level 2 mesh");
    let mat = if nonlinear {
        api579a_steel_material()
    } else {
        fieldcraft_model::Material {
            elastic: Some(fieldcraft_model::Elastic::Isotropic { young: E_API579A, poisson: NU_API579A }),
            ..Default::default()
        }
    };
    let mut model = crack_mesh_to_model(&u.mesh, CrackTemplate::PlateSurface, mat);
    model.add_load("tension", Load::Pressure { set: "load_end".into(), magnitude: -0.5 * SIGMA_YS_API579A }).unwrap();
    let proc = if nonlinear {
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0 / (n_steps as f64),
            max_increment: 1.0 / (n_steps as f64),
            max_increments: n_steps as u32,
            max_iterations: 25,
            ..NonlinearStatic::default()
        })
    } else {
        Procedure::Static {}
    };
    let mut step = Step::new("Load", proc);
    step.boundary_conditions.insert("crack_sym_plane".into());
    step.boundary_conditions.insert("crack_sym_midplane".into());
    step.boundary_conditions.insert("crack_fix_rigid".into());
    step.loads.insert("tension".into());
    model.add_step(step, None).unwrap();
    model
}

#[test]
fn native_fracture_plate_surface_static_interaction_and_ffs() {
    let model = plate_surface_model(false, 1);
    let crack = CrackFrontSpec {
        set: "crack_front".into(),
        normal: None,
        symmetric: Some(true),
        rings: Some(3),
        ring_start: Some(1),
        interaction_integral: Some(true),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };

    let sol = run_native_fracture(&model, "Load", Some(&crack), &Limits::default()).expect("run_native_fracture static");
    assert_eq!(sol.step1_is_elastic, Some(true));
    assert!(!sol.fracture.is_empty(), "expected non-empty fracture domains");

    println!("{:<8} {:>8} {:>12} {:>12} {:>12} {:>9} {:>8}", "domain", "s_pos", "j_mean", "k_j", "k_i", "rel_diff", "surface");
    let mut saw_free_surface = false;
    let mut interior_count = 0usize;
    for dom in &sol.fracture {
        assert!(
            dom.j_mean.is_finite() && dom.j_mean > 0.0,
            "expected positive J at {}, got {} (advance={:?}, normal={:?})",
            dom.domain_id,
            dom.j_mean,
            dom.advance,
            dom.normal
        );
        assert!(dom.ring_spread.is_finite() && dom.ring_spread < 0.15, "excessive ring spread: {}", dom.ring_spread);
        let kj = dom.k_j_plane_strain.expect("k_j_plane_strain");
        let ki = dom.k_i_mean.expect("k_i_mean");
        assert!(kj > 0.0 && ki > 0.0);
        let rel_diff = (ki - kj).abs() / kj;
        let is_free_surface = dom.front_nodes.first().and_then(|&nid| model.node(nid)).is_some_and(|n| n.xyz[2].abs() < 1.0e-9);
        println!(
            "{:<8} {:>8.4} {:>12.4e} {:>12.4e} {:>12.4e} {:>8.3}% {:>8}",
            dom.domain_id,
            dom.s_position.unwrap_or(0.0),
            dom.j_mean,
            kj,
            ki,
            100.0 * rel_diff,
            is_free_surface
        );
        if is_free_surface {
            saw_free_surface = true;
            assert!(rel_diff < 0.10, "free-surface {} K_I={ki} vs K_J={kj} rel_diff={rel_diff}", dom.domain_id);
        } else {
            interior_count += 1;
            assert!(rel_diff < 0.03, "interior {} K_I={ki} vs K_J={kj} rel_diff={rel_diff}", dom.domain_id);
        }
    }
    assert!(saw_free_surface, "expected at least one free-surface station");
    assert!(interior_count > 0, "expected at least one interior/deepest-point station");

    let req = FfsRequest {
        step: "Load".into(),
        ring_exclusion: RingExclusion::Count { count: 1 },
        active_frame: None,
        domain_id: None,
        step1_is_elastic: sol.step1_is_elastic,
        fad: Some(FadConfig {
            option: FadOption::Option1,
            option2_curve: Default::default(),
            elastic_step: None,
            elastic_load_scale: None,
            lr_input: LrInput::DirectLoadRatio { l_r_full: 0.5 },
            toughness: ToughnessInput::KMat { value: 100.0e6 },
            kr_source: KrSource::Auto,
            station_selection: StationSelection::Governing,
            sigma_ys: Some(SIGMA_YS_API579A),
            sigma_uts: Some(600.0e6),
            l_r_max: Some(1.5),
            young: Some(E_API579A),
            poisson: Some(NU_API579A),
        }),
    };
    let rep =
        evaluate_step_ffs(&model, &sol.static_result, &sol.fracture, &sol.step_numbers, sol.domains_truncated, &req).expect("evaluate_step_ffs");
    assert!(!rep.active_profiles.is_empty());
    assert!(rep.fad.as_ref().and_then(|f| f.active_verdict.as_ref()).is_some());

    let require_warp3d = std::env::var_os("FIELDCRAFT_REQUIRE_WARP3D").is_some();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let warp_sol_opt = if require_warp3d {
        let _bin = find_warp3d_binary().expect("FIELDCRAFT_REQUIRE_WARP3D is set but WARP3D binary was not found");
        Some(run_warp3d(&model, "Load", Some(&crack), 2, None, &cancel).expect("run_warp3d failed under FIELDCRAFT_REQUIRE_WARP3D"))
    } else if find_warp3d_binary().is_ok() {
        match run_warp3d(&model, "Load", Some(&crack), 2, None, &cancel) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("optional warp3d A/B parity skipped after error: {e}");
                None
            }
        }
    } else {
        None
    };
    if let Some(warp_sol) = warp_sol_opt {
        let native_deep = sol.fracture.last().expect("native deepest");
        let warp_deep = warp_sol.fracture.last().expect("warp3d deepest");
        let kj_native = native_deep.k_j_plane_strain.unwrap();
        let kj_warp = warp_deep.k_j_plane_strain.unwrap();
        let rel = (kj_native - kj_warp).abs() / kj_warp;
        println!(
            "A/B parity deepest ({} s={:.4}): native K_J={kj_native:.4e} vs warp3d K_J={kj_warp:.4e} (rel={:.3}%)",
            native_deep.domain_id,
            native_deep.s_position.unwrap_or(0.0),
            100.0 * rel
        );
        assert!(rel < 0.02, "A/B parity K_J native={kj_native} vs warp3d={kj_warp} (rel={rel:.4})");
    }
}

#[test]
fn native_fracture_nonlinear_increment_interval_anchors_first_and_last() {
    let model = plate_surface_model(true, 4);
    let crack = CrackFrontSpec {
        set: "crack_front".into(),
        normal: None,
        symmetric: Some(true),
        rings: Some(3),
        ring_start: Some(1),
        interaction_integral: Some(false),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: Some(2),
    };

    let sol = run_native_fracture(&model, "Load", Some(&crack), &Limits::default()).expect("run_native_fracture nonlinear");
    assert_eq!(sol.step_numbers, vec![1, 2, 3, 4]);
    let eval_steps: std::collections::BTreeSet<usize> = sol.fracture.iter().map(|d| d.step).collect();
    assert_eq!(eval_steps.into_iter().collect::<Vec<_>>(), vec![1, 2, 4]);
}
