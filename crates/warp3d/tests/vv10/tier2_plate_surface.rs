//! Tier 2: Calculation Verification on `PlateSurface` (`8t x 8t`, `a/t = 0.40`, `a/c = 0.25`,
//! `tube_radius_ratio = 0.15`, `Untied`, `Midpoint`) with serialized WARP3D 18.5.0 execution.

use fieldcraft_mesh::crack::{CrackParams, CrackTemplate, MidsidePosition, TipConnectivity, UniformCrackMesh, generate_uniform_crack_mesh};
use fieldcraft_model::{Load, Model, NonlinearStatic, Procedure, Step};
use fieldcraft_warp3d::{
    CrackFrontSpec, CrackFunctionType, ElasticReference, FadConfig, FadOption, FfsRequest, KrSource, LrInput, RingExclusion, StationSelection,
    ToughnessInput, evaluate_step_ffs_with_elastic,
};

use crate::common::{E_API579A, NU_API579A, SIGMA_YS_API579A, api579a_steel_material, crack_mesh_to_model};
use crate::gci::{GciError, ThreeGridInput, compute_three_grid_gci};
use crate::harness::{assert_clean_run, radial_width_weighted_j, run_ffs_shadow_audit, run_serialized_warp3d};

const N_SPATIAL_STEPS: usize = 40;
/// WARP3D `convergence test norm res tol` is in percent (`ratio*100`):
/// `1.0e-4` => `1.0e-6` relative residual; `1.0e-2` => `1.0e-4` relative residual.
const WARP_FORCE_TOL_1E6_REL: f64 = 1.0e-4;
const WARP_FORCE_TOL_1E4_REL: f64 = 1.0e-2;

fn tier2_plate_params() -> CrackParams {
    let t = 0.0254_f64;
    let a = 0.40 * t;
    let c = a / 0.25;
    CrackParams {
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
    }
}

fn build_tier2_static_model(level: usize, stress: f64) -> (Model, UniformCrackMesh) {
    let params = tier2_plate_params();
    let u = generate_uniform_crack_mesh(&params, level).expect("uniform PlateSurface mesh");
    let mut model = crack_mesh_to_model(&u.mesh, CrackTemplate::PlateSurface, api579a_steel_material());
    model.add_load("tension", Load::Pressure { set: "load_end".into(), magnitude: -stress }).unwrap();
    let mut step = Step::new("Elastic", Procedure::Static {});
    step.boundary_conditions.insert("crack_sym_plane".into());
    step.boundary_conditions.insert("crack_sym_midplane".into());
    step.boundary_conditions.insert("crack_fix_rigid".into());
    step.loads.insert("tension".into());
    model.add_step(step, None).unwrap();
    (model, u)
}

fn build_tier2_epfm_model(level: usize, stress: f64, n_steps: usize, force_tol: f64) -> (Model, UniformCrackMesh) {
    let params = tier2_plate_params();
    let u = generate_uniform_crack_mesh(&params, level).expect("uniform PlateSurface mesh");
    let mut model = crack_mesh_to_model(&u.mesh, CrackTemplate::PlateSurface, api579a_steel_material());
    model.add_load("tension", Load::Pressure { set: "load_end".into(), magnitude: -stress }).unwrap();
    let mut nl = NonlinearStatic {
        nonlinear_geometry: false,
        initial_increment: 1.0 / (n_steps as f64),
        max_increments: n_steps as u32,
        max_iterations: 25,
        ..NonlinearStatic::default()
    };
    nl.tolerances.force = force_tol;
    let mut step = Step::new("EPFM", Procedure::NonlinearStatic(nl));
    step.boundary_conditions.insert("crack_sym_plane".into());
    step.boundary_conditions.insert("crack_sym_midplane".into());
    step.boundary_conditions.insert("crack_fix_rigid".into());
    step.loads.insert("tension".into());
    model.add_step(step, None).unwrap();
    (model, u)
}

fn tier2_crack_spec(level: usize, increment_interval: Option<usize>) -> CrackFrontSpec {
    CrackFrontSpec {
        set: "crack_front".into(),
        normal: None,
        symmetric: Some(true),
        rings: Some(3 * level),
        ring_start: Some(1),
        interaction_integral: Some(false),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval,
    }
}

fn deepest_domain_at_step(sol: &fieldcraft_warp3d::Warp3dSolution, step_no: usize) -> &fieldcraft_warp3d::DomainIntegralResult {
    let mut step_doms: Vec<&fieldcraft_warp3d::DomainIntegralResult> = sol.fracture.iter().filter(|d| d.step == step_no).collect();
    step_doms.sort_by(|a, b| a.s_position.unwrap_or(0.0).total_cmp(&b.s_position.unwrap_or(0.0)).then_with(|| a.domain_id.cmp(&b.domain_id)));
    step_doms.last().copied().expect("missing deepest-point domain")
}

#[test]
#[ignore = "heavy: live WARP3D 18.5.0 V&V10 Tier 2"]
fn live_tier2_plate_surface_elastic_spatial_gci() {
    let e_prime = E_API579A / (1.0 - NU_API579A * NU_API579A);
    let a = tier2_plate_params().a;
    let mut kj_grids = [0.0_f64; 3];
    let mut shadow_deltas = [0.0_f64; 3];

    for (idx, k) in [4usize, 3, 2].into_iter().enumerate() {
        let (model, u) = build_tier2_static_model(k, SIGMA_YS_API579A);
        let crack = tier2_crack_spec(k, None);
        let tag = format!("tier2_2A_elastic_k{k}");
        let cap = (k == 4).then_some(4);
        let Some((sol, telem)) = run_serialized_warp3d(&tag, &model, "Elastic", Some(&crack), cap) else {
            return;
        };
        assert_clean_run(&tag, 1, &sol, &telem);
        let deep = deepest_domain_at_step(&sol, 1);
        let w = radial_width_weighted_j(&tag, &deep.rings, &u.ring_outer_radii, k, a, e_prime);
        let (_, _, delta) = run_ffs_shadow_audit(&tag, &model, &sol, k, None, w.j_weighted);
        kj_grids[idx] = w.k_j_weighted;
        shadow_deltas[idx] = delta;
    }

    let gci = compute_three_grid_gci(ThreeGridInput { h: [1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0], f: kj_grids }).expect("Study 2A GCI failed");
    println!(
        "[tier2_2A] K_J=[{:.4}, {:.4}, {:.4}] MPa*sqrt(m), p={:.4}, GCI_21={:.4}%, AR={:.4}, K_extrap={:.4}, Auto shadow deltas=[{:.4}%, {:.4}%, {:.4}%]",
        kj_grids[0] / 1e6,
        kj_grids[1] / 1e6,
        kj_grids[2] / 1e6,
        gci.observed_order_p,
        gci.gci21 * 100.0,
        gci.asymptotic_ratio,
        gci.f_extrap / 1e6,
        shadow_deltas[0] * 100.0,
        shadow_deltas[1] * 100.0,
        shadow_deltas[2] * 100.0,
    );
    assert!(gci.gci21 <= 0.01, "Study 2A GCI_21 {:.4}% > 1.0%", gci.gci21 * 100.0);
}

#[test]
#[ignore = "heavy: live WARP3D 18.5.0 V&V10 Tier 2"]
fn live_tier2_plate_surface_epfm_load_step_convergence() {
    let e_prime = E_API579A / (1.0 - NU_API579A * NU_API579A);
    let a = tier2_plate_params().a;
    let k = 3usize;
    let peak_stress = 1.25 * SIGMA_YS_API579A;

    // Paired Grid 2 elastic solve for Option 3 sensitivity reporting.
    let (el_model, _) = build_tier2_static_model(k, SIGMA_YS_API579A);
    let el_crack = tier2_crack_spec(k, None);
    let Some((sol_el, telem_el)) = run_serialized_warp3d("tier2_2B_elastic_k3", &el_model, "Elastic", Some(&el_crack), None) else {
        return;
    };
    assert_clean_run("tier2_2B_elastic_k3", 1, &sol_el, &telem_el);

    // Temporal triplet (fine-to-coarse): 100/4, 50/2, 25/1 -> anchor sigma_m/sigma_YS = 1.00 at steps 80, 40, 20.
    let configs = [(100usize, 4usize, 80usize), (50, 2, 40), (25, 1, 20)];
    let mut j_anchor = [0.0_f64; 3];
    let mut kr_allow_count = [0.0_f64; 3];
    let mut rf_count = [0.0_f64; 3];

    for (idx, (n_steps, interval, anchor_step)) in configs.into_iter().enumerate() {
        let (model, u) = build_tier2_epfm_model(k, peak_stress, n_steps, WARP_FORCE_TOL_1E6_REL);
        let crack = tier2_crack_spec(k, Some(interval));
        let tag = format!("tier2_2B_n{n_steps}_int{interval}");
        let (sol, telem) = run_serialized_warp3d(&tag, &model, "EPFM", Some(&crack), None).expect("Study 2B EPFM run");
        assert_clean_run(&tag, n_steps, &sol, &telem);

        let deep = deepest_domain_at_step(&sol, anchor_step);
        let w = radial_width_weighted_j(&tag, &deep.rings, &u.ring_outer_radii, k, a, e_prime);
        j_anchor[idx] = w.j_weighted;

        let active_frame = sol.step_numbers.iter().position(|&s| s == anchor_step).expect("anchor step missing") + 1;
        let _ = run_ffs_shadow_audit(&tag, &model, &sol, k, Some(anchor_step), w.j_weighted);

        let req = FfsRequest {
            step: "EPFM".into(),
            ring_exclusion: RingExclusion::Count { count: k },
            active_frame: Some(active_frame),
            domain_id: Some(deep.domain_id.clone()),
            step1_is_elastic: sol.step1_is_elastic,
            fad: Some(FadConfig {
                option: FadOption::Option3,
                option2_curve: Default::default(),
                elastic_step: Some("Elastic".into()),
                elastic_load_scale: None,
                lr_input: LrInput::DirectLoadRatio { l_r_full: 1.25 },
                toughness: ToughnessInput::KMat { value: 100.0e6 },
                kr_source: KrSource::Auto,
                station_selection: StationSelection::DomainId { domain_id: deep.domain_id.clone() },
                sigma_ys: Some(SIGMA_YS_API579A),
                sigma_uts: Some(600.0e6),
                l_r_max: Some(2.0),
                young: Some(E_API579A),
                poisson: Some(NU_API579A),
            }),
        };
        let rep = evaluate_step_ffs_with_elastic(
            &model,
            &sol.static_result,
            &sol.fracture,
            &sol.step_numbers,
            sol.domains_truncated,
            &req,
            Some(ElasticReference { domains: &sol_el.fracture, load_scale: 1.25 }),
        )
        .expect("Option 3 FAD evaluation");
        assert_eq!(rep.active_warp_step, anchor_step);
        let fad = rep.fad.as_ref().expect("FAD summary");
        let pt = fad.active_verdict.as_ref().expect("active verdict");
        kr_allow_count[idx] = pt.k_r_allow;
        rf_count[idx] = pt.reserve_factor.unwrap_or(0.0);
        println!(
            "[{tag}] Option 3 @ sigma_m/sigma_YS=1.00 (step {anchor_step}): K_r_allow={:.5}, reserve_factor={:.5}",
            kr_allow_count[idx], rf_count[idx]
        );
    }

    // Tolerance-floor check: 50 steps at 1e-4 rel (1e-2%) vs 1e-6 rel (1e-4%).
    let (model_tol, u_tol) = build_tier2_epfm_model(k, peak_stress, 50, WARP_FORCE_TOL_1E4_REL);
    let crack_tol = tier2_crack_spec(k, Some(2));
    let (sol_tol, telem_tol) = run_serialized_warp3d("tier2_2B_n50_tol1e4rel", &model_tol, "EPFM", Some(&crack_tol), None).expect("tol check run");
    assert_clean_run("tier2_2B_n50_tol1e4rel", 50, &sol_tol, &telem_tol);
    let deep_tol = deepest_domain_at_step(&sol_tol, 40);
    let j_40_tol4 = radial_width_weighted_j("tier2_2B_n50_tol1e4rel", &deep_tol.rings, &u_tol.ring_outer_radii, k, a, e_prime).j_weighted;
    let iter_err = (j_40_tol4 - j_anchor[1]).abs();
    let rel_iter_err = iter_err / j_anchor[1].abs().max(1e-12);
    let step_diff = (j_anchor[0] - j_anchor[1]).abs();
    // WARP3D prints J to 4 significant digits in stdout (~5e-4 relative quantization),
    // so the tolerance floor is bounded by both relative precision (1e-3) and 10% of |J_80 - J_40|.
    println!(
        "[tier2_2B] Tolerance floor: |J_40(1e-4 rel) - J_40(1e-6 rel)| = {iter_err:.4} (rel={rel_iter_err:.4e}) vs 0.10 * |J_80 - J_40| = {:.4}",
        0.10 * step_diff
    );
    assert!(
        rel_iter_err <= 1.0e-3 && iter_err <= 0.10 * step_diff.max(1e-12),
        "iterative error {iter_err} (rel={rel_iter_err}) exceeds tolerance floor"
    );

    let gci_t =
        compute_three_grid_gci(ThreeGridInput { h: [1.0 / 100.0, 1.0 / 50.0, 1.0 / 25.0], f: j_anchor }).expect("Study 2B temporal GCI failed");
    println!(
        "[tier2_2B] Temporal GCI: J(80,40,20)=[{:.4}, {:.4}, {:.4}], p_t={:.4}, GCI_t={:.4}%, AR={:.4}, K_r_allow={:?}, RF={:?}",
        j_anchor[0],
        j_anchor[1],
        j_anchor[2],
        gci_t.observed_order_p,
        gci_t.gci21 * 100.0,
        gci_t.asymptotic_ratio,
        kr_allow_count,
        rf_count
    );
    assert!(gci_t.gci21 <= 0.01, "Study 2B temporal GCI_t {:.4}% > 1.0%", gci_t.gci21 * 100.0);
}

#[derive(Debug)]
enum Study2cOutcome {
    MonotoneGci(crate::gci::GciReport),
    NoiseFloorDominated { spread: f64, tol_check_rel_diff: f64 },
}

#[test]
#[ignore = "heavy: live WARP3D 18.5.0 V&V10 Tier 2"]
fn live_tier2_plate_surface_epfm_spatial_gci() {
    let e_prime = E_API579A / (1.0 - NU_API579A * NU_API579A);
    let a = tier2_plate_params().a;
    let mut j_grids = [0.0_f64; 3];
    let mut kj_grids = [0.0_f64; 3];
    let mut shadow_delta_g1 = 0.0_f64;

    for (idx, k) in [4usize, 3, 2].into_iter().enumerate() {
        let (model, u) = build_tier2_epfm_model(k, SIGMA_YS_API579A, N_SPATIAL_STEPS, WARP_FORCE_TOL_1E6_REL);
        let crack = tier2_crack_spec(k, None);
        let tag = format!("tier2_2C_epfm_k{k}");
        let cap = (k == 4).then_some(4);
        let Some((sol, telem)) = run_serialized_warp3d(&tag, &model, "EPFM", Some(&crack), cap) else {
            return;
        };
        assert_clean_run(&tag, N_SPATIAL_STEPS, &sol, &telem);
        let deep = deepest_domain_at_step(&sol, N_SPATIAL_STEPS);
        let w = radial_width_weighted_j(&tag, &deep.rings, &u.ring_outer_radii, k, a, e_prime);
        let (_, _, delta) = run_ffs_shadow_audit(&tag, &model, &sol, k, None, w.j_weighted);
        if k == 4 {
            shadow_delta_g1 = delta;
        }
        j_grids[idx] = w.j_weighted;
        kj_grids[idx] = w.k_j_weighted;
    }

    let h = [1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0];
    let j_gci = compute_three_grid_gci(ThreeGridInput { h, f: j_grids });
    let outcome = match compute_three_grid_gci(ThreeGridInput { h, f: kj_grids }) {
        Ok(rep) => Study2cOutcome::MonotoneGci(rep),
        Err(GciError::Oscillatory(_) | GciError::ZeroDifference(_) | GciError::Divergent(_)) => {
            let j_min = j_grids.iter().copied().fold(f64::INFINITY, f64::min);
            let j_max = j_grids.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let spread = (j_max - j_min).abs() / j_grids[0].abs().max(1e-12);
            assert!(spread <= 0.005, "Study 2C non-monotone spread {:.4}% > 0.5%: {j_grids:?}", spread * 100.0);

            // Lazy self-contained Grid 2 tolerance-floor check (1e-4 rel vs 1e-6 rel).
            let (m_tol, u_tol) = build_tier2_epfm_model(3, SIGMA_YS_API579A, N_SPATIAL_STEPS, WARP_FORCE_TOL_1E4_REL);
            let crack_tol = tier2_crack_spec(3, None);
            let (sol_tol, telem_tol) = run_serialized_warp3d("tier2_2C_k3_tol1e4rel", &m_tol, "EPFM", Some(&crack_tol), None).expect("2C tol check");
            assert_clean_run("tier2_2C_k3_tol1e4rel", N_SPATIAL_STEPS, &sol_tol, &telem_tol);
            let deep_tol = deepest_domain_at_step(&sol_tol, N_SPATIAL_STEPS);
            let j2_tol4 = radial_width_weighted_j("tier2_2C_k3_tol1e4rel", &deep_tol.rings, &u_tol.ring_outer_radii, 3, a, e_prime).j_weighted;
            let tol_check_rel_diff = (j2_tol4 - j_grids[1]).abs() / j_grids[1].abs().max(1e-12);
            assert!(tol_check_rel_diff <= 1.0e-3, "Study 2C tol_check_rel_diff={tol_check_rel_diff:.6e} > 1e-3");
            Study2cOutcome::NoiseFloorDominated { spread, tol_check_rel_diff }
        }
        Err(e) => panic!("Study 2C GCI failed: {e}"),
    };

    println!(
        "[tier2_2C] J=[{:.4}, {:.4}, {:.4}] J/m^2, K_J=[{:.4}, {:.4}, {:.4}] MPa*sqrt(m) (N_steps={N_SPATIAL_STEPS}), Grid1 Auto shadow delta={:.4}%, j_gci={j_gci:?}, kj_outcome={outcome:?}",
        j_grids[0],
        j_grids[1],
        j_grids[2],
        kj_grids[0] / 1e6,
        kj_grids[1] / 1e6,
        kj_grids[2] / 1e6,
        shadow_delta_g1 * 100.0
    );
    match outcome {
        Study2cOutcome::MonotoneGci(ref rep) => {
            assert!(rep.gci21 <= 0.01, "Study 2C GCI_21(K_J) {:.4}% > 1.0%", rep.gci21 * 100.0);
        }
        Study2cOutcome::NoiseFloorDominated { spread, tol_check_rel_diff } => {
            println!("[tier2_2C] NoiseFloorDominated verified: spread={:.4}%, tol_check_rel_diff={tol_check_rel_diff:.6e}", spread * 100.0);
        }
    }
}
