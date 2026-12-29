use ffs_part9::fad::curves::build_option3_curve;
use ffs_part9::{
    ConstraintConfig, DiagnosticSeverity, DrivingForceSeries, ElasticPairing, EvaluatedStep, FadConfig, FadOption, FfsAssessmentInput, FfsDiagnostic,
    IncrementSample, KinematicsMode, KrSource, LimitingMode, LrInput, MAX_DIAGNOSTICS, MaterialInput, MethodAPsf, Option2Evaluator,
    ReactionComponent, RingExclusion, RingSample, SecondaryMode, SecondaryOverride, SecondaryScaling, SpreadStatus, StationSample, StressState,
    StressStrainCurve, ToughnessInput, UpperShelfCap, build_station_profiles, evaluate, evaluate_fad_curve, finalize_diagnostics, reserve_factor,
};

fn sample_rings(rings: &[(usize, f64)], k_is: Option<&[f64]>) -> Vec<RingSample> {
    rings
        .iter()
        .enumerate()
        .map(|(i, &(ring, j))| RingSample {
            ring,
            j,
            k_i: k_is.and_then(|ks| ks.get(i).copied()),
            k_ii: None,
            k_iii: None,
            t_11: None,
            t_33: None,
            k_i_primary: None,
            k_i_secondary: None,
            t_11_primary: None,
            t_11_secondary: None,
        })
        .collect()
}

fn sample_station(domain_id: &str, front_nodes: Vec<u32>, rings: &[(usize, f64)], k_is: Option<&[f64]>) -> StationSample {
    StationSample {
        domain_id: domain_id.to_string(),
        front_nodes,
        focus_node: None,
        s_norm: 0.0,
        s_length: None,
        rings: sample_rings(rings, k_is),
        interaction_stress_state: None,
        temperature_k: None,
    }
}

fn default_material(model_curve: Option<StressStrainCurve>) -> MaterialInput {
    let has_plasticity = model_curve.is_some();
    MaterialInput {
        young: Some(210.0e9),
        poisson: Some(0.3),
        sigma_ys: Some(400.0e6),
        sigma_uts: None,
        has_plasticity,
        model_curve,
        sigma_ys_curve: None,
        material_names: vec!["Steel".to_string()],
    }
}

fn single_step_series(step_name: &str, stations: Vec<StationSample>) -> DrivingForceSeries {
    DrivingForceSeries {
        step_name: step_name.to_string(),
        is_nonlinear: false,
        kinematics: KinematicsMode::SmallStrain,
        increments: vec![IncrementSample {
            increment: 1,
            frame_index: None,
            time_s: None,
            converged_increment: 1,
            load_factor: 1.0,
            stations,
            reaction_scalar: None,
        }],
        active_frame: None,
        domains_truncated: false,
        step1_is_elastic: None,
        planned_steps: Some(1),
        completed_steps: Some(1),
        reaction_truncated: false,
        reaction_bc_has_mpc: false,
        has_unsplit_secondary: false,
    }
}

#[test]
fn api579_option1_closed_form_oracle_and_cutoff() {
    let lr_max = 1.15;
    assert!((evaluate_fad_curve(FadOption::Option1, 0.0, lr_max, None) - 1.0).abs() < 1e-12);
    for lr in [0.0_f64, 0.25, 0.5, 0.8, 1.0, 1.15] {
        let expected = (1.0 - 0.14 * lr * lr) * (0.3 + 0.7 * (-0.65 * lr.powi(6)).exp());
        let got = evaluate_fad_curve(FadOption::Option1, lr, lr_max, None);
        assert!((got - expected).abs() < 1e-12, "lr={lr}: got {got}, expected {expected}");
    }
    assert_eq!(evaluate_fad_curve(FadOption::Option1, 1.1500001, lr_max, None), 0.0);
    assert_eq!(evaluate_fad_curve(FadOption::Option1, -0.1, lr_max, None), 0.0);
}

#[test]
fn api579_option2_elastic_equivalence_bilinear_table_ro_and_refusals() {
    let young = 200.0e9;
    let sigma_ys = 400.0e6;

    // 1. Bilinear with H > 0: strictly elastic segment (Lr <= 1.0) matches (1 + 0.5 Lr^2)^(-1/2).
    let bil = Option2Evaluator::Bilinear { young, yield_stress: sigma_ys, hardening_modulus: 2.0e9 };
    for lr in [0.2_f64, 0.5, 0.9, 1.0] {
        let expected = (1.0_f64 + 0.5 * lr * lr).powf(-0.5);
        let got = evaluate_fad_curve(FadOption::Option2, lr, 1.25, Some(&bil));
        assert!((got - expected).abs() < 1e-12, "bilinear elastic lr={lr}: got {got}, expected {expected}");
    }
    let got_plastic = evaluate_fad_curve(FadOption::Option2, 1.1, 1.25, Some(&bil));
    assert!(got_plastic < (1.0_f64 + 0.5 * 1.1 * 1.1).powf(-0.5) && got_plastic > 0.0);

    // 2. Table below sigma_0 / sigma_ys matches (1 + 0.5 Lr^2)^(-1/2) to 1e-12.
    let tbl = Option2Evaluator::Table { young, points: vec![(0.0, 0.0), (sigma_ys / young, sigma_ys), (500.0e6 / young + 0.02, 500.0e6)] };
    for lr in [0.1_f64, 0.6, 1.0] {
        let expected = (1.0_f64 + 0.5 * lr * lr).powf(-0.5);
        let got = evaluate_fad_curve(FadOption::Option2, lr, 1.25, Some(&tbl));
        assert!((got - expected).abs() < 1e-12, "table elastic lr={lr}: got {got}, expected {expected}");
    }

    // 3. Ramberg-Osgood includes plastic strain alpha * Lr^n for all Lr > 0.
    let (alpha, n) = (0.002 * young / sigma_ys, 5.0);
    let ro = Option2Evaluator::RambergOsgood { young, sigma_ys, alpha, n };
    for lr in [0.5_f64, 1.0, 1.2] {
        let eps_ratio = 1.0 + alpha * lr.powf(n - 1.0);
        let expected = (eps_ratio + 0.5 * lr * lr / eps_ratio).powf(-0.5);
        let got = evaluate_fad_curve(FadOption::Option2, lr, 1.3, Some(&ro));
        assert!((got - expected).abs() < 1e-12, "RO lr={lr}: got {got}, expected {expected}");
    }

    // 4. Perfectly plastic Bilinear (H == 0) clamps lr_max_eff = min(lr_max, 1.0).
    let st = sample_station("cf_0001", vec![1], &[(1, 10.0e3), (2, 10.0e3)], Some(&[40.0e6, 40.0e6]));
    let mut fad_cfg = FadConfig {
        option: FadOption::Option2,
        sigma_uts: Some(550.0e6),
        ..FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 1.0 }, ToughnessInput::KMat { value: 100.0e6 })
    };
    let req_pp = FfsAssessmentInput {
        series: single_step_series("Load", vec![st.clone()]),
        material: default_material(Some(StressStrainCurve::Bilinear { young: 210.0e9, yield_stress: sigma_ys, hardening_modulus: 0.0 })),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_cfg.clone()),
        elastic_pairing: None,
    };
    let rep_pp = evaluate(&req_pp).unwrap();
    let fad_pp = rep_pp.fad.unwrap();
    assert!((fad_pp.effective_lr_max - 1.0).abs() < 1e-12);
    assert!(!fad_pp.toughness_is_estimated);
    assert!(rep_pp.diagnostics.iter().any(|d| d.code == "ffs.option2_perfectly_plastic_cutoff"));
    let v_at_1 = fad_pp.active_verdict.unwrap();
    assert!((v_at_1.k_r_allow - (1.5_f64).powf(-0.5)).abs() < 1e-12);

    // 5. Table plateau clamping when l_r_max > sigma_last / sigma_ys.
    fad_cfg.l_r_max = Some(1.3);
    let req_tbl = FfsAssessmentInput {
        series: single_step_series("Load", vec![st.clone()]),
        material: default_material(Some(StressStrainCurve::Table { young: 210.0e9, points: vec![(0.0, 400.0e6), (0.05, 440.0e6)] })),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_cfg.clone()),
        elastic_pairing: None,
    };
    let rep_tbl = evaluate(&req_tbl).unwrap();
    let fad_tbl = rep_tbl.fad.unwrap();
    assert!((fad_tbl.effective_lr_max - 1.1).abs() < 1e-12);
    assert!(rep_tbl.diagnostics.iter().any(|d| d.code == "ffs.option2_table_plateau"));

    // 6. Rejection of softening Table and missing curve.
    let req_soft = FfsAssessmentInput {
        series: single_step_series("Load", vec![st.clone()]),
        material: default_material(Some(StressStrainCurve::Table { young: 210.0e9, points: vec![(0.0, 400.0e6), (0.05, 380.0e6)] })),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_cfg.clone()),
        elastic_pairing: None,
    };
    assert_eq!(evaluate(&req_soft).unwrap_err().path, Some("fad/option2_source"));

    let req_none = FfsAssessmentInput {
        series: single_step_series("Load", vec![st]),
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_cfg),
        elastic_pairing: None,
    };
    assert_eq!(evaluate(&req_none).unwrap_err().path, Some("fad/option2_source"));
}

#[test]
fn radial_reserve_factor_invariants_across_all_limiting_modes() {
    let lr_max = 1.15;
    let curve = |lr: f64| evaluate_fad_curve(FadOption::Option1, lr, lr_max, None);

    let (rf, sm, ok, mode, inter) = reserve_factor(0.0, 0.0, lr_max, curve);
    assert_eq!((rf, sm, ok, mode, inter), (None, None, true, LimitingMode::Unloaded, None));

    let (rf, _, ok, mode, inter) = reserve_factor(0.0, 0.5, lr_max, curve);
    assert!((rf.unwrap() - 2.0).abs() < 1e-12);
    assert!(ok);
    assert_eq!(mode, LimitingMode::Fracture);
    assert_eq!(inter, Some([0.0, 1.0]));

    let (rf, _, ok, mode, inter) = reserve_factor(0.5, 0.0, lr_max, curve);
    assert!((rf.unwrap() - 2.3).abs() < 1e-12);
    assert!(ok);
    assert_eq!(mode, LimitingMode::PlasticCollapse);
    assert_eq!(inter, Some([lr_max, 0.0]));

    let cases = [
        (0.05, 0.80, true, LimitingMode::Fracture),
        (0.05, 1.20, false, LimitingMode::Fracture),
        (0.50, 0.50, true, LimitingMode::ElasticPlastic),
        (0.75, 0.95, false, LimitingMode::ElasticPlastic),
        (1.00, 0.20, true, LimitingMode::PlasticCollapse),
        (1.20, 0.15, false, LimitingMode::PlasticCollapse),
    ];
    for (lr, kr, expect_ok, expect_mode) in cases {
        let (rf_opt, sm_opt, ok, mode, inter_opt) = reserve_factor(lr, kr, lr_max, curve);
        let rf = rf_opt.unwrap();
        assert_eq!(ok, expect_ok, "lr={lr}, kr={kr}, rf={rf}");
        assert_eq!(rf >= 1.0, ok, "RF >= 1 <=> acceptable failed at ({lr}, {kr})");
        assert!((sm_opt.unwrap() - (rf - 1.0)).abs() < 1e-12);
        assert_eq!(mode, expect_mode, "lr={lr}, kr={kr}");
        let inter = inter_opt.unwrap();
        if mode == LimitingMode::PlasticCollapse {
            assert!((inter[0] - lr_max).abs() < 1e-12);
            assert!(inter[1] <= curve(lr_max) + 1e-12);
        } else {
            assert!((inter[1] - curve(inter[0])).abs() < 1e-12);
        }
    }

    for lr in [0.1, 0.6, 1.15] {
        let kr = curve(lr);
        let (rf, _, ok, _, _) = reserve_factor(lr, kr, lr_max, curve);
        assert!(ok);
        assert!((rf.unwrap() - 1.0).abs() < 1e-12);
    }
    let (rf_cut, _, ok_cut, mode_cut, _) = reserve_factor(lr_max, curve(lr_max) * 0.5, lr_max, curve);
    assert!(ok_cut);
    assert!((rf_cut.unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(mode_cut, LimitingMode::PlasticCollapse);

    let bil_pp = Option2Evaluator::Bilinear { young: 200e9, yield_stress: 400e6, hardening_modulus: 0.0 };
    let curve_pp = |lr: f64| evaluate_fad_curve(FadOption::Option2, lr, 1.0, Some(&bil_pp));
    let (rf_pp, _, ok_pp, mode_pp, inter_pp) = reserve_factor(0.8, 0.4, 1.0, curve_pp);
    assert!(ok_pp);
    assert_eq!(mode_pp, LimitingMode::PlasticCollapse);
    assert!((rf_pp.unwrap() - 1.25).abs() < 1e-12);
    assert!((inter_pp.unwrap()[0] - 1.0).abs() < 1e-12);
}

#[test]
fn ring_exclusion_spread_boundaries_empty_rings_and_multi_material_defaults() {
    let mat = MaterialInput {
        young: Some(70.0e9),
        poisson: Some(0.33),
        sigma_ys: Some(250.0e6),
        sigma_uts: None,
        has_plasticity: true,
        model_curve: Some(StressStrainCurve::Bilinear { young: 70.0e9, yield_stress: 250.0e6, hardening_modulus: 500.0e6 }),
        sigma_ys_curve: None,
        material_names: vec!["Alu".to_string(), "Steel".to_string()],
    };
    let stations = vec![
        sample_station("d0_empty", vec![], &[], None),
        sample_station("d1_one", vec![10], &[(1, 100.0)], None),
        sample_station("d2_two", vec![10, 11, 12], &[(2, 100.0), (4, 105.0)], None),
        sample_station("d3_three", vec![11], &[(1, 50.0), (2, 100.0), (3, 105.0)], None),
        sample_station("d5_five", vec![12], &[(5, 100.0), (1, 80.0), (2, 100.0), (3, 104.0), (4, 105.0)], None),
        sample_station("b_good", vec![10], &[(2, 97.5), (3, 102.5)], None),
        sample_station("b_caut_lo", vec![10], &[(2, 97.499995), (3, 102.500005)], None),
        sample_station("b_caut_hi", vec![10], &[(2, 95.0), (3, 105.0)], None),
        sample_station("b_poor", vec![10], &[(2, 94.999995), (3, 105.000005)], None),
        sample_station("b_neg", vec![10], &[(2, -5.0), (3, -5.2)], None),
        sample_station("b_zero", vec![10], &[(2, 1e-15), (3, -1e-15)], None),
    ];
    let series = single_step_series("Load", stations);
    let (profs, max_spread, worst, diags) = build_station_profiles(&series, &mat, RingExclusion::Auto, None);
    assert_eq!(profs[0].total_rings, 0);
    assert_eq!(profs[0].kept_rings, 0);
    assert_eq!(profs[0].focus_node, None);
    assert_eq!(profs[0].ring_spread, None);
    assert_eq!(profs[0].spread_status, SpreadStatus::Unverified);

    assert_eq!(profs[1].kept_rings, 1);
    assert_eq!(profs[1].ring_spread, None);
    assert_eq!(profs[1].spread_status, SpreadStatus::Unverified);

    assert_eq!(profs[2].focus_node, Some(11));
    assert!(profs[2].excluded_rings.is_empty());
    assert_eq!(profs[2].kept_rings, 2);

    assert_eq!(profs[3].excluded_rings, vec![1]);
    assert_eq!(profs[3].kept_rings, 2);
    assert!(profs[3].ring_spread.is_some());
    assert_eq!(profs[3].spread_status, SpreadStatus::Good);
    assert_eq!(profs[4].excluded_rings, vec![1]);
    assert_eq!(profs[4].kept_rings, 4);

    assert_eq!(profs[5].spread_status, SpreadStatus::Good);
    assert_eq!(profs[6].spread_status, SpreadStatus::Caution);
    assert_eq!(profs[7].spread_status, SpreadStatus::Caution);
    assert_eq!(profs[8].spread_status, SpreadStatus::Poor);
    assert_eq!(profs[9].spread_status, SpreadStatus::Good);
    assert_eq!(profs[10].ring_spread, None);
    assert_eq!(profs[10].spread_status, SpreadStatus::Unverified);
    assert!(max_spread.is_some());
    assert_eq!(worst, SpreadStatus::Poor);
    assert!(diags.iter().any(|d| d.code == "ffs.multiple_crack_materials"));
    assert!(diags.iter().any(|d| d.code == "ffs.insufficient_rings"));
    assert!(diags.iter().any(|d| d.code == "ffs.nonpositive_j"));

    let single = single_step_series("Load", vec![sample_station("one_r", vec![10], &[(1, 10.0)], None)]);
    let (p_clamp, clamp_max_spread, _, d_clamp) = build_station_profiles(&single, &mat, RingExclusion::Count { count: 99 }, None);
    assert_eq!(p_clamp[0].kept_rings, 1);
    assert_eq!(p_clamp[0].ring_spread, None);
    assert_eq!(clamp_max_spread, None);
    assert!(d_clamp.iter().any(|d| d.code == "ffs.rings_clamped"));

    // Auto excludes Ring 1 only when Ring 1 is present.
    let inner = sample_station("cf_0001", vec![1], &[(1, 1.0e3), (2, 2.0e3), (3, 2.0e3), (4, 2.0e3)], None);
    let outer = sample_station("cf_0002", vec![2], &[(5, 5.0e3), (6, 5.1e3), (7, 5.2e3), (8, 5.3e3)], None);
    let (profs2, _, _, _) = build_station_profiles(&single_step_series("Load", vec![inner, outer]), &mat, RingExclusion::Auto, None);
    assert_eq!(profs2[0].excluded_rings, vec![1]);
    assert_eq!(profs2[0].kept_rings, 3);
    assert!(profs2[1].excluded_rings.is_empty());
    assert_eq!(profs2[1].kept_rings, 4);
}

#[test]
fn sparse_steps_frame_truncation_reaction_ratio_and_epfm_guard() {
    let series = DrivingForceSeries {
        step_name: "Pull".to_string(),
        is_nonlinear: true,
        kinematics: KinematicsMode::SmallStrain,
        increments: vec![
            IncrementSample {
                increment: 1,
                frame_index: Some(1),
                time_s: None,
                converged_increment: 1,
                load_factor: 0.25,
                stations: vec![sample_station("cf_0001", vec![1], &[(2, 2.0e3), (3, 2.0e3)], Some(&[20.0e6, 20.0e6]))],
                reaction_scalar: Some(50.0e3),
            },
            IncrementSample {
                increment: 10,
                frame_index: Some(2),
                time_s: None,
                converged_increment: 2,
                load_factor: 0.60,
                stations: vec![sample_station("cf_0001", vec![1], &[(2, 14.0e3), (3, 14.0e3)], Some(&[48.0e6, 48.0e6]))],
                reaction_scalar: Some(120.0e3),
            },
            IncrementSample {
                increment: 15,
                frame_index: None,
                time_s: None,
                converged_increment: 3,
                load_factor: 1.00,
                stations: vec![sample_station("cf_0001", vec![1], &[(2, 45.0e3), (3, 45.0e3)], Some(&[80.0e6, 80.0e6]))],
                reaction_scalar: None,
            },
        ],
        active_frame: Some(2),
        domains_truncated: true,
        step1_is_elastic: Some(true),
        planned_steps: Some(3),
        completed_steps: Some(3),
        reaction_truncated: true,
        reaction_bc_has_mpc: true,
        has_unsplit_secondary: false,
    };

    let fad_cfg = FadConfig {
        sigma_uts: Some(500.0e6),
        ..FadConfig::new(
            LrInput::ReactionRatio { bc_set: "fix".into(), component: ReactionComponent::Z, limit_load: 200.0e3 },
            ToughnessInput::JIc { value: 100.0e3, plane_strain: true },
        )
    };

    let mat = default_material(Some(StressStrainCurve::Bilinear { young: 210.0e9, yield_stress: 400.0e6, hardening_modulus: 1.0e9 }));
    let rep = evaluate(&FfsAssessmentInput {
        series: series.clone(),
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_cfg.clone()),
        elastic_pairing: None,
    })
    .unwrap();
    assert!(rep.diagnostics.iter().any(|d| d.code == "ffs.domains_truncated"));
    assert!(rep.diagnostics.iter().any(|d| d.code == "ffs.reaction_mpc_warning"));
    assert!(rep.diagnostics.iter().any(|d| d.code == "ffs.reaction_truncated"));
    let fad = rep.fad.unwrap();
    assert_eq!(fad.trajectory.len(), 2);
    assert_eq!(fad.trajectory[0].step_number, 1);
    assert!((fad.trajectory[0].l_r - 0.25).abs() < 1e-12);
    assert!((fad.trajectory[1].l_r - 0.60).abs() < 1e-12);
    assert_eq!(fad.trajectory[1].kr_source_used, KrSource::LinearScaledStep1Ki);
    assert!((fad.trajectory[1].k_eff.unwrap() - 20.0e6 * (0.60 / 0.25)).abs() < 1e-6);

    // Frame 0 gives unloaded verdict with zero spurious reaction warning.
    let mut series_f0 = series.clone();
    series_f0.active_frame = Some(0);
    let rep_f0 = evaluate(&FfsAssessmentInput {
        series: series_f0,
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_cfg.clone()),
        elastic_pairing: None,
    })
    .unwrap();
    assert!(!rep_f0.diagnostics.iter().any(|d| d.code == "ffs.reaction_zero_or_missing"));
    let v0 = rep_f0.fad.unwrap().active_verdict.unwrap();
    assert_eq!(v0.limiting_mode, LimitingMode::Unloaded);
    assert_eq!(v0.l_r, 0.0);
    assert_eq!(v0.reaction_value, Some(0.0));

    // Explicit KjPlaneStrain on plastic step emits ffs.epfm_double_count.
    let mut fad_kj = fad_cfg;
    fad_kj.kr_source = KrSource::KjPlaneStrain;
    let rep_kj = evaluate(&FfsAssessmentInput {
        series,
        material: mat,
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_kj),
        elastic_pairing: None,
    })
    .unwrap();
    assert!(rep_kj.diagnostics.iter().any(|d| d.code == "ffs.epfm_double_count"));
}

#[test]
fn ffs_report_rings_step_history_evaluated_steps_and_domain_id_precedence() {
    let mut d_a_1 = sample_station("cf_0001", vec![1], &[(3, 3.0e3), (1, 1.0e3), (2, 2.0e3)], Some(&[21.0e6, 19.0e6, 20.0e6]));
    d_a_1.interaction_stress_state = Some(StressState::PlaneStress);
    let d_b_1 = sample_station("cf_0002", vec![2], &[(1, 4.0e3), (2, 5.0e3), (3, 5.0e3)], Some(&[25.0e6, 26.0e6, 27.0e6]));
    let mut d_a_3 = sample_station("cf_0001", vec![1], &[(1, 10.0e3), (2, 12.0e3), (3, 12.0e3)], Some(&[40.0e6, 42.0e6, 42.0e6]));
    d_a_3.interaction_stress_state = Some(StressState::PlaneStress);
    let d_b_3 = sample_station("cf_0002", vec![2], &[(1, 20.0e3), (2, 24.0e3), (3, 24.0e3)], Some(&[55.0e6, 56.0e6, 56.0e6]));

    let mut series = DrivingForceSeries {
        step_name: "Pull".to_string(),
        is_nonlinear: true,
        kinematics: KinematicsMode::SmallStrain,
        increments: vec![
            IncrementSample {
                increment: 1,
                frame_index: Some(1),
                time_s: None,
                converged_increment: 1,
                load_factor: 0.25,
                stations: vec![d_a_1, d_b_1],
                reaction_scalar: None,
            },
            IncrementSample {
                increment: 3,
                frame_index: Some(3),
                time_s: None,
                converged_increment: 3,
                load_factor: 1.00,
                stations: vec![d_a_3, d_b_3],
                reaction_scalar: None,
            },
        ],
        active_frame: Some(2),
        domains_truncated: false,
        step1_is_elastic: Some(true),
        planned_steps: Some(3),
        completed_steps: Some(3),
        reaction_truncated: false,
        reaction_bc_has_mpc: false,
        has_unsplit_secondary: false,
    };

    let rep = evaluate(&FfsAssessmentInput {
        series: series.clone(),
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: None,
        elastic_pairing: None,
    })
    .unwrap();
    assert!(rep.active_profiles.is_empty());
    assert_eq!(rep.step1_is_elastic, Some(true));
    assert_eq!(rep.evaluated_steps.len(), 2);
    assert_eq!(rep.evaluated_steps[0], EvaluatedStep { increment: 1, frame_index: Some(1), load_factor: 0.25 });
    assert_eq!(rep.evaluated_steps[1], EvaluatedStep { increment: 3, frame_index: Some(3), load_factor: 1.00 });
    assert_eq!(rep.step_history_domain_id.as_deref(), Some("cf_0002"));
    assert_eq!(rep.step_history.len(), 2);
    assert!((rep.step_history[0].j_mean - 5.0e3).abs() < 1e-6);
    assert!((rep.step_history[1].j_mean - 24.0e3).abs() < 1e-6);

    series.active_frame = Some(1);
    series.step1_is_elastic = Some(false);
    let rep_dom = evaluate(&FfsAssessmentInput {
        series: series.clone(),
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: Some("cf_0001".to_string()),
        fad: None,
        elastic_pairing: None,
    })
    .unwrap();
    assert_eq!(rep_dom.step1_is_elastic, Some(false));
    assert_eq!(rep_dom.step_history_domain_id.as_deref(), Some("cf_0001"));
    assert_eq!(rep_dom.active_profiles[0].interaction_stress_state, Some(StressState::PlaneStress));
    let ring_ids: Vec<usize> = rep_dom.active_profiles[0].rings.iter().map(|r| r.ring).collect();
    assert_eq!(ring_ids, vec![1, 2, 3]);

    // Check JSON wire compatibility for `warp_step`
    let json = serde_json::to_value(&rep_dom).unwrap();
    assert_eq!(json["evaluated_steps"][0]["warp_step"], 1);
    assert_eq!(json["active_profiles"][0]["warp_step"], 1);
    assert_eq!(json["step_history"][0]["warp_step"], 1);

    let err_unknown = evaluate(&FfsAssessmentInput {
        series,
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: Some("cf_9999".to_string()),
        fad: None,
        elastic_pairing: None,
    })
    .unwrap_err();
    assert_eq!(err_unknown.path, Some("domain_id"));
}

#[test]
fn api579_option3_equivalence_mode_a_mode_b_guards_and_envelope() {
    let young = 210.0e9;
    let poisson = 0.3;
    let e_prime = young / (1.0 - poisson * poisson);
    let sigma_ys = 400.0e6;
    let mat = default_material(Some(StressStrainCurve::Bilinear { young, yield_stress: sigma_ys, hardening_modulus: 2.0e9 }));

    let e_series = single_step_series(
        "Elastic",
        vec![
            sample_station("cf_0001", vec![1], &[(1, 1.0e3), (2, 2.5e3), (3, 2.5e3)], Some(&[20.0e6, 22.0e6, 22.0e6])),
            sample_station("cf_0002", vec![2], &[(1, 1.0e3), (2, 5.0e3), (3, 5.0e3)], Some(&[30.0e6, 32.0e6, 32.0e6])),
        ],
    );

    let ep_series = DrivingForceSeries {
        step_name: "Pull".to_string(),
        is_nonlinear: true,
        kinematics: KinematicsMode::SmallStrain,
        increments: vec![
            IncrementSample {
                increment: 1,
                frame_index: Some(1),
                time_s: None,
                converged_increment: 1,
                load_factor: 0.25,
                stations: vec![
                    sample_station("cf_0001", vec![1], &[(1, 100.0), (2, 625.0), (3, 625.0)], Some(&[1.0e6, 1.0e6, 1.0e6])),
                    sample_station("cf_0002", vec![2], &[(1, 100.0), (2, 1250.0), (3, 1250.0)], None),
                ],
                reaction_scalar: None,
            },
            IncrementSample {
                increment: 2,
                frame_index: Some(2),
                time_s: None,
                converged_increment: 2,
                load_factor: 0.50,
                stations: vec![
                    sample_station("cf_0001", vec![1], &[(1, 500.0), (2, 3125.0), (3, 3125.0)], Some(&[2.0e6, 2.0e6, 2.0e6])),
                    sample_station("cf_0002", vec![2], &[(1, 500.0), (2, 10_000.0), (3, 10_000.0)], None),
                ],
                reaction_scalar: None,
            },
            IncrementSample {
                increment: 3,
                frame_index: Some(3),
                time_s: None,
                converged_increment: 3,
                load_factor: 1.00,
                stations: vec![
                    sample_station("cf_0001", vec![1], &[(1, 1000.0), (2, 20_000.0), (3, 20_000.0)], Some(&[3.0e6, 3.0e6, 3.0e6])),
                    sample_station("cf_0002", vec![2], &[(1, 1000.0), (2, 50_000.0), (3, 50_000.0)], None),
                ],
                reaction_scalar: None,
            },
        ],
        active_frame: None,
        domains_truncated: false,
        step1_is_elastic: Some(false),
        planned_steps: Some(3),
        completed_steps: Some(3),
        reaction_truncated: false,
        reaction_bc_has_mpc: false,
        has_unsplit_secondary: false,
    };

    let base_opt3_fad = |toughness: ToughnessInput, lr_full: f64, l_r_max: Option<f64>| FadConfig {
        option: FadOption::Option3,
        elastic_step: Some("Elastic".into()),
        l_r_max,
        ..FadConfig::new(LrInput::DirectLoadRatio { l_r_full: lr_full }, toughness)
    };

    for (toughness, j_crit) in [
        (ToughnessInput::KMat { value: (50_000.0_f64 * e_prime).sqrt() }, 50_000.0_f64),
        (ToughnessInput::JIc { value: 50_000.0_f64, plane_strain: true }, 50_000.0_f64),
        (ToughnessInput::JIc { value: 50_000.0_f64, plane_strain: false }, 50_000.0_f64),
    ] {
        let rep_on = evaluate(&FfsAssessmentInput {
            series: ep_series.clone(),
            material: mat.clone(),
            ring_exclusion: RingExclusion::Auto,
            domain_id: None,
            fad: Some(base_opt3_fad(toughness, 1.0, Some(1.2))),
            elastic_pairing: Some(ElasticPairing { series: e_series.clone(), load_scale: 2.0 }),
        })
        .unwrap();
        let fad_on = rep_on.fad.as_ref().unwrap();
        let v_on = fad_on.active_verdict.as_ref().unwrap();
        assert_eq!(v_on.domain_id, "cf_0002");
        assert_eq!(v_on.kr_source_used, KrSource::ElasticJe);
        assert!(v_on.acceptable);
        assert!((v_on.k_r - v_on.k_r_allow).abs() < 1e-12);
        assert!((v_on.reserve_factor.unwrap() - 1.0).abs() < 1e-12);
        assert!(v_on.k_r_elastic.is_some());
        assert!(v_on.k_r_epfm.is_some());
        assert!(v_on.f_opt3.is_some());
        assert!((fad_on.effective_lr_max - 1.0).abs() < 1e-12);
        assert!(rep_on.diagnostics.iter().any(|d| d.code == "ffs.option3_lr_truncated"));
        assert_eq!(fad_on.envelope[0], [0.0, 1.0]);
        assert_eq!(fad_on.envelope.len(), 4);
        assert!((fad_on.envelope[3][1] - (20_000.0_f64 / j_crit).sqrt()).abs() < 1e-12);

        // Verify FadPoint JSON preserves both `warp_step` and `increment`.
        let v_json = serde_json::to_value(v_on).unwrap();
        assert_eq!(v_json["warp_step"], 3);
        assert_eq!(v_json["increment"], 3);
    }

    // Duplicate L_r takes minimum K_{r,allow}
    let dedup_curve = build_option3_curve(&[(0.5, 0.9), (0.5, 0.7), (1.0, 0.6)], 1.0);
    assert_eq!(dedup_curve.len(), 3);
    assert!((dedup_curve[1][1] - 0.7).abs() < 1e-12);
}

#[test]
fn finite_strain_auto_kr_source_rejects_and_kj_plane_strain_succeeds() {
    let station = StationSample {
        domain_id: "cf_0001".to_string(),
        front_nodes: vec![1, 2, 3],
        focus_node: None,
        s_norm: 0.0,
        s_length: None,
        rings: vec![RingSample {
            ring: 2,
            j: 1.5e4,
            k_i: None,
            k_ii: None,
            k_iii: None,
            t_11: None,
            t_33: None,
            k_i_primary: None,
            k_i_secondary: None,
            t_11_primary: None,
            t_11_secondary: None,
        }],
        interaction_stress_state: None,
        temperature_k: None,
    };
    let mut series = single_step_series("FiniteStrainLoad", vec![station]);
    series.is_nonlinear = true;
    series.kinematics = KinematicsMode::FiniteStrain;

    let mut fad = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.5 }, ToughnessInput::KMat { value: 100.0e6 });
    let material = default_material(None);

    let err = evaluate(&FfsAssessmentInput {
        series: series.clone(),
        material: material.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad.clone()),
        elastic_pairing: None,
    })
    .unwrap_err();
    assert_eq!(err.path, Some("fad/kr_source"));
    assert!(err.message.contains("KjPlaneStrain"), "unexpected error message: {}", err.message);

    fad.kr_source = KrSource::KjPlaneStrain;
    let report = evaluate(&FfsAssessmentInput {
        series,
        material,
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad),
        elastic_pairing: None,
    })
    .unwrap();
    let verdict = report.fad.as_ref().expect("fad").active_verdict.as_ref().expect("active_verdict");
    assert!(verdict.k_r.is_finite() && verdict.k_r > 0.0, "expected finite positive k_r, got {}", verdict.k_r);
    assert_eq!(verdict.kr_source_used, KrSource::KjPlaneStrain);
}

#[test]
fn wave_a_pr_a1_wire_keys_temp_guards_upper_shelf_mixed_mode_psf_and_diagnostics() {
    // 1. Wire keys strip `_k` suffixes and `delta_t0` serializes without `_k`.
    let mut fad = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.4 },
        ToughnessInput::MasterCurve { t0_k: 223.15, assessment_temp_k: Some(253.15), prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad.constraint = Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k: Some(-30.0) });
    let fad_json = serde_json::to_value(&fad).unwrap();
    assert_eq!(fad_json["toughness"]["t_0"], 223.15);
    assert_eq!(fad_json["toughness"]["assessment_temp"], 253.15);
    assert_eq!(fad_json["constraint"]["delta_t0_min"], -30.0);
    assert!(fad_json["toughness"].get("t_0_k").is_none());

    // 2. Temperature <= 0 K rejected; < 73.15 K emits warning.
    let mut fad_zero_k = fad.clone();
    fad_zero_k.toughness = ToughnessInput::MasterCurve { t0_k: 0.0, assessment_temp_k: Some(250.0), prob: None, b_eff_m: None };
    let st = sample_station("cf_0001", vec![1], &[(2, 5.0e3)], Some(&[20.0e6]));
    let mut st_with_t11 = st.clone();
    st_with_t11.rings[0].t_11 = Some(-10.0e6);
    assert_eq!(
        evaluate(&FfsAssessmentInput {
            series: single_step_series("Load", vec![st_with_t11.clone()]),
            material: default_material(None),
            ring_exclusion: RingExclusion::Auto,
            domain_id: None,
            fad: Some(fad_zero_k),
            elastic_pairing: None,
        })
        .unwrap_err()
        .path,
        Some("fad/t_0")
    );

    let mut fad_cold = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.4 },
        ToughnessInput::MasterCurve { t0_k: 60.0, assessment_temp_k: Some(70.0), prob: None, b_eff_m: None },
    );
    let rep_cold = evaluate(&FfsAssessmentInput {
        series: single_step_series("Load", vec![st_with_t11]),
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_cold.clone()),
        elastic_pairing: None,
    })
    .unwrap();
    assert!(rep_cold.diagnostics.iter().any(|d| d.code == "ffs.temperature.below_73k"));

    // 3. UpperShelfCap rejected on KMat/JIc, WallinJ1mm caps high-T MasterCurve and sets k_mat_uncapped.
    let mut fad_kmat_cap = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.3 }, ToughnessInput::KMat { value: 250.0e6 });
    fad_kmat_cap.upper_shelf_cap = Some(UpperShelfCap::Fixed { k_max_pa_sqrt_m: 220.0e6 });
    assert_eq!(
        evaluate(&FfsAssessmentInput {
            series: single_step_series("Load", vec![st.clone()]),
            material: default_material(None),
            ring_exclusion: RingExclusion::Auto,
            domain_id: None,
            fad: Some(fad_kmat_cap),
            elastic_pairing: None,
        })
        .unwrap_err()
        .path,
        Some("fad/upper_shelf_cap")
    );

    fad_cold.toughness = ToughnessInput::MasterCurve { t0_k: 200.0, assessment_temp_k: Some(320.0), prob: Some(0.5), b_eff_m: Some(0.025) };
    fad_cold.upper_shelf_cap = Some(UpperShelfCap::WallinJ1mm { use_energy_j: 80.0, lower_bound_5pct: true });
    let rep_cap = evaluate(&FfsAssessmentInput {
        series: single_step_series("Load", vec![st.clone()]),
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_cold),
        elastic_pairing: None,
    })
    .unwrap();
    let fad_cap = rep_cap.fad.as_ref().unwrap();
    assert!(fad_cap.k_mat_uncapped.unwrap() > fad_cap.k_mat);

    // 4. Para. 9.4.3.2 Step 9 negative K_I^SR clamping under Additive; Partitioned rejects k_i_sr < 0.
    let mut fad_sec = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.4 }, ToughnessInput::KMat { value: 100.0e6 });
    fad_sec.secondary_override = Some(SecondaryOverride {
        mode: SecondaryMode::Additive,
        scaling: SecondaryScaling::Constant,
        k_i_sr: -10.0e6,
        sigma_ref_sr: 50.0e6,
        t_11_sr: None,
        flaw_size_m: None,
        plane_strain: true,
    });
    let rep_sec = evaluate(&FfsAssessmentInput {
        series: single_step_series("Load", vec![st.clone()]),
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_sec.clone()),
        elastic_pairing: None,
    })
    .unwrap();
    assert!(rep_sec.diagnostics.iter().any(|d| d.severity == DiagnosticSeverity::Info && d.code == "ffs.secondary.negative_k_clamped"));
    assert_eq!(rep_sec.fad.as_ref().unwrap().active_verdict.as_ref().unwrap().phi_factor, Some(1.0));

    fad_sec.secondary_override.as_mut().unwrap().mode = SecondaryMode::Partitioned;
    assert_eq!(
        evaluate(&FfsAssessmentInput {
            series: single_step_series("Load", vec![st]),
            material: default_material(None),
            ring_exclusion: RingExclusion::Auto,
            domain_id: None,
            fad: Some(fad_sec),
            elastic_pairing: None,
        })
        .unwrap_err()
        .path,
        Some("fad/secondary_override/k_i_sr")
    );

    // 5. Mixed-mode coplanar K_eff + Method A PSFs emit Info diagnostic.
    let mut st_mm = sample_station("cf_mm", vec![1], &[(2, 5.0e3)], Some(&[20.0e6]));
    st_mm.rings[0].k_ii = Some(10.0e6);
    st_mm.rings[0].k_iii = Some(5.0e6);
    let mut fad_mm = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.4 }, ToughnessInput::KMat { value: 100.0e6 });
    fad_mm.mixed_mode = true;
    fad_mm.method_a_psf = Some(MethodAPsf { psf_p: 1.1, psf_sr: 1.0, psf_k: 1.2 });
    let rep_mm = evaluate(&FfsAssessmentInput {
        series: single_step_series("Load", vec![st_mm]),
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_mm),
        elastic_pairing: None,
    })
    .unwrap();
    assert!(rep_mm.diagnostics.iter().any(|d| d.severity == DiagnosticSeverity::Info && d.code == "ffs.mixed_mode.nonzero_shear"));
    let v_mm = rep_mm.fad.as_ref().unwrap().active_verdict.as_ref().unwrap();
    assert!(v_mm.k_eff.unwrap() > 22.0e6);

    // 6. finalize_diagnostics deduplicates by (severity, code), sorts Error < Warning < Info, and truncates at index 99.
    let mut diags = Vec::new();
    diags.push(FfsDiagnostic { severity: DiagnosticSeverity::Info, code: "dup".into(), message: "first".into() });
    diags.push(FfsDiagnostic { severity: DiagnosticSeverity::Info, code: "dup".into(), message: "second".into() });
    for i in 0..105 {
        diags.push(FfsDiagnostic {
            severity: if i % 2 == 0 { DiagnosticSeverity::Warning } else { DiagnosticSeverity::Error },
            code: format!("code_{i:03}").into(),
            message: "msg".into(),
        });
    }
    finalize_diagnostics(&mut diags);
    assert_eq!(diags.len(), MAX_DIAGNOSTICS);
    assert_eq!(diags[0].severity, DiagnosticSeverity::Error);
    assert_eq!(diags[MAX_DIAGNOSTICS - 1].code, "ffs.diagnostics_truncated");
    assert_eq!(diags[MAX_DIAGNOSTICS - 1].severity, DiagnosticSeverity::Info);
}

#[test]
fn station_field_conflicts_with_explicit_assessment_temp() {
    use ffs_part9::TempSource;

    let mut st = sample_station("cf_0001", vec![1], &[(2, 2.0e3)], Some(&[20.0e6]));
    st.temperature_k = Some(250.0);

    let mut fad = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.4 },
        ToughnessInput::MasterCurve { t0_k: 223.15, assessment_temp_k: Some(250.0), prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad.temp_source = TempSource::StationField;

    let err = evaluate(&FfsAssessmentInput {
        series: single_step_series("Load", vec![st]),
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad),
        elastic_pairing: None,
    })
    .unwrap_err();
    assert_eq!(err.path, Some("fad/temp_source"));
    assert!(err.to_string().contains("assessment_temp"), "unexpected error: {err}");
}

#[test]
fn annex9i_station_field_uses_min_temp_for_k_mat_and_max_temp_for_sigma_ys() {
    use ffs_part9::{StationSelection, TempSource, eval_sigma_ys_curve};

    let t_cold = 213.15;
    let t_warm = 333.15;
    let mut s1 = sample_station("cf_0001", vec![1], &[(2, 4.0e3)], Some(&[25.0e6]));
    s1.s_length = Some(0.0);
    s1.temperature_k = Some(t_cold);

    let mut s2 = sample_station("cf_0002", vec![2], &[(2, 6.0e3)], Some(&[35.0e6]));
    s2.s_length = Some(0.02);
    s2.temperature_k = Some(t_warm);

    let ys_curve = vec![[200.0, 520.0e6], [300.0, 420.0e6], [400.0, 320.0e6]];
    let mut fad = FadConfig::new(
        LrInput::ReferenceStress { sigma_ref_full: 180.0e6 },
        ToughnessInput::MasterCurve { t0_k: 223.15, assessment_temp_k: None, prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad.station_selection = StationSelection::Annex9I;
    fad.temp_source = TempSource::StationField;
    fad.sigma_ys = None;
    fad.sigma_uts = Some(550.0e6);
    fad.sigma_ys_curve = Some(ys_curve.clone());

    let mut mat = default_material(None);
    mat.sigma_ys = None;

    let rep = evaluate(&FfsAssessmentInput {
        series: single_step_series("Load", vec![s1, s2]),
        material: mat,
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad),
        elastic_pairing: None,
    })
    .unwrap();
    assert!(rep.diagnostics.iter().any(|d| d.code == "ffs.annex9i_station_temp_envelope"));

    let fad_summary = rep.fad.as_ref().unwrap();
    let verdict = fad_summary.active_verdict.as_ref().unwrap();
    assert_eq!(verdict.domain_id, "annex9i_front");
    assert_eq!(verdict.assessment_temp_k, Some(t_cold));

    let expected_ys_warm = eval_sigma_ys_curve(Some(&ys_curve), None, t_warm).unwrap();
    assert!((verdict.sigma_ys.unwrap() - expected_ys_warm).abs() < 1e-6);
    assert!((verdict.l_r - 180.0e6 / expected_ys_warm).abs() < 1e-12);

    // Confirm K_mat matches single-station Master Curve evaluated at T_cold (min_s T).
    let mut s_cold_only = sample_station("cf_0001", vec![1], &[(2, 4.0e3)], Some(&[25.0e6]));
    s_cold_only.temperature_k = Some(t_cold);
    let mut fad_cold = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.4 },
        ToughnessInput::MasterCurve { t0_k: 223.15, assessment_temp_k: Some(t_cold), prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad_cold.sigma_ys = Some(expected_ys_warm);
    fad_cold.sigma_uts = Some(550.0e6);
    let rep_cold = evaluate(&FfsAssessmentInput {
        series: single_step_series("Load", vec![s_cold_only]),
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_cold),
        elastic_pairing: None,
    })
    .unwrap();
    assert!((verdict.k_mat.unwrap() - rep_cold.fad.unwrap().k_mat).abs() < 1e-6);
}

#[test]
fn cold_shock_sigma_ys_above_uts_clamps_sigma_flow_for_curve_and_station_field() {
    use ffs_part9::TempSource;

    let mut st = sample_station("cf_0001", vec![1], &[(2, 2.0e3)], Some(&[5.0e6]));
    st.temperature_k = Some(150.0);

    let mut fad = FadConfig::new(
        LrInput::ReferenceStress { sigma_ref_full: 660.0e6 },
        ToughnessInput::MasterCurve { t0_k: 223.15, assessment_temp_k: None, prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad.temp_source = TempSource::StationField;
    fad.sigma_ys = None;
    fad.sigma_uts = Some(550.0e6);
    fad.sigma_ys_curve = Some(vec![[150.0, 650.0e6], [300.0, 400.0e6]]);

    let mut mat = default_material(None);
    mat.sigma_ys = None;

    let rep = evaluate(&FfsAssessmentInput {
        series: single_step_series("Load", vec![st.clone()]),
        material: mat,
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad),
        elastic_pairing: None,
    })
    .unwrap();
    assert!(
        rep.diagnostics.iter().any(|d| d.severity == DiagnosticSeverity::Warning && d.code == "ffs.sigma_ys_exceeds_uts"),
        "expected cold-shock clamp warning: {:?}",
        rep.diagnostics
    );
    let verdict = rep.fad.as_ref().unwrap().active_verdict.as_ref().unwrap();
    assert!((verdict.sigma_ys.unwrap() - 650.0e6).abs() < 1e-6);
    // sigma_flow = max(sigma_ys, (sigma_ys + sigma_uts)/2) = 650 MPa => L_r_max = 1.0, so L_r = 660/650 > 1.0 fails by PlasticCollapse at L_r = 1.0.
    assert!(!verdict.acceptable);
    assert_eq!(verdict.limiting_mode, LimitingMode::PlasticCollapse);
    assert!((verdict.intersection.unwrap()[0] - 1.0).abs() < 1e-12);

    // By contrast, scalar mode without a curve still refuses sigma_ys > sigma_uts.
    let mut fad_scalar = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.5 }, ToughnessInput::KMat { value: 100.0e6 });
    fad_scalar.sigma_ys = Some(650.0e6);
    fad_scalar.sigma_uts = Some(550.0e6);
    let err = evaluate(&FfsAssessmentInput {
        series: single_step_series("Load", vec![st]),
        material: default_material(None),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_scalar),
        elastic_pairing: None,
    })
    .unwrap_err();
    assert_eq!(err.path, Some("fad/sigma_uts"));
}

#[test]
fn split_rings_exclusion_secondary_phi_precedence_annex9i_9h_and_guards() {
    use ffs_part9::{MatConfig, SecondaryPhiConfig, SecondarySource, StationSelection, evaluate_mat};

    let make_split_ring = |ring: usize, kp: f64, ksr: f64, t11p: f64, t11sr: f64| RingSample {
        ring,
        j: (kp + ksr) * (kp + ksr) * (1.0 - 0.09) / 210.0e9,
        k_i: Some(kp + ksr),
        k_ii: None,
        k_iii: None,
        t_11: Some(t11p + t11sr),
        t_33: None,
        k_i_primary: Some(kp),
        k_i_secondary: Some(ksr),
        t_11_primary: Some(t11p),
        t_11_secondary: Some(t11sr),
    };

    // 1. Ring-exclusion consistency: Auto drops ring 1; Count{count:2} drops rings 1 and 2.
    let st_rings = StationSample {
        domain_id: "cf_0001".to_string(),
        front_nodes: vec![1, 2],
        focus_node: Some(1),
        s_norm: 0.0,
        s_length: Some(0.0),
        rings: vec![
            make_split_ring(1, 100.0e6, 50.0e6, -10.0e6, -20.0e6),
            make_split_ring(2, 20.0e6, 10.0e6, -5.0e6, -15.0e6),
            make_split_ring(3, 24.0e6, 14.0e6, -7.0e6, -25.0e6),
        ],
        interaction_stress_state: None,
        temperature_k: None,
    };
    let series_rings = single_step_series("Split", vec![st_rings.clone()]);
    let mat = default_material(None);
    let (profs_auto, _, _, diags_auto) = build_station_profiles(&series_rings, &mat, RingExclusion::Auto, None);
    assert!(diags_auto.is_empty());
    let sp_auto = profs_auto[0].split.expect("split auto");
    assert!((sp_auto.k_i_primary - 22.0e6).abs() < 1e-6);
    assert!((sp_auto.k_i_secondary - 12.0e6).abs() < 1e-6);
    assert!((profs_auto[0].k_i_mean.unwrap() - (sp_auto.k_i_primary + sp_auto.k_i_secondary)).abs() < 1e-6);
    assert!((profs_auto[0].t_11_mean.unwrap() - (sp_auto.t_11_primary + sp_auto.t_11_secondary)).abs() < 1e-6);

    let (profs_c2, _, _, _) = build_station_profiles(&series_rings, &mat, RingExclusion::Count { count: 2 }, None);
    let sp_c2 = profs_c2[0].split.expect("split count 2");
    assert!((sp_c2.k_i_primary - 24.0e6).abs() < 1e-6);
    assert!((sp_c2.k_i_secondary - 14.0e6).abs() < 1e-6);

    // Partial split ring data triggers ffs.split_rings.partial warning and sets split = None.
    let mut st_partial = st_rings.clone();
    st_partial.rings[2].k_i_secondary = None;
    let (profs_partial, _, _, diags_partial) =
        build_station_profiles(&single_step_series("SplitPartial", vec![st_partial]), &mat, RingExclusion::Auto, None);
    assert!(profs_partial[0].split.is_none());
    assert!(diags_partial.iter().any(|d| d.code == "ffs.split_rings.partial"));

    // 2. SecondaryPhiConfig error when K_I^SR > 0 without flaw_size or sigma_ref_sr.
    let mut fad_base = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.4 }, ToughnessInput::KMat { value: 100.0e6 });
    let err_missing_phi = evaluate(&FfsAssessmentInput {
        series: series_rings.clone(),
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_base.clone()),
        elastic_pairing: None,
    })
    .unwrap_err();
    assert_eq!(err_missing_phi.path, Some("fad/secondary_phi"));

    // Validation rejects <= 0 / non-finite flaw_size_m and sigma_ref_sr.
    fad_base.secondary_phi = Some(SecondaryPhiConfig { flaw_size_m: Some(0.0), plane_strain: true, sigma_ref_sr: None });
    assert_eq!(fad_base.validate().unwrap_err().path, Some("fad/secondary_phi/flaw_size"));
    fad_base.secondary_phi = Some(SecondaryPhiConfig { flaw_size_m: None, plane_strain: true, sigma_ref_sr: Some(-10.0) });
    assert_eq!(fad_base.validate().unwrap_err().path, Some("fad/secondary_phi/sigma_ref_sr"));

    // 3. Exact Eqs. 9.12-9.14 with flaw_size_m vs sigma_ref_sr surrogate vs SecondaryOverride precedence.
    fad_base.secondary_phi = Some(SecondaryPhiConfig { flaw_size_m: Some(0.015), plane_strain: true, sigma_ref_sr: None });
    let rep_flaw = evaluate(&FfsAssessmentInput {
        series: series_rings.clone(),
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_base.clone()),
        elastic_pairing: None,
    })
    .unwrap();
    let fad_flaw = rep_flaw.fad.as_ref().unwrap();
    assert_eq!(fad_flaw.secondary_source, SecondarySource::AutoSplit);
    let v_flaw = fad_flaw.active_verdict.as_ref().unwrap();
    assert!(v_flaw.phi_factor.unwrap() > 1.0);
    assert!((v_flaw.k_r_primary.unwrap() - 22.0e6 / 100.0e6).abs() < 1e-12);

    let mut fad_surr = fad_base.clone();
    fad_surr.secondary_phi = Some(SecondaryPhiConfig { flaw_size_m: None, plane_strain: true, sigma_ref_sr: Some(120.0e6) });
    let rep_surr = evaluate(&FfsAssessmentInput {
        series: series_rings.clone(),
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_surr.clone()),
        elastic_pairing: None,
    })
    .unwrap();
    assert!(rep_surr.diagnostics.iter().any(|d| d.code == "ffs.secondary_phi.sigma_ref_surrogate"));
    assert!(rep_surr.fad.as_ref().unwrap().active_verdict.as_ref().unwrap().phi_factor.unwrap() > 1.0);

    // SecondaryOverride takes precedence over StationProfile.split.
    let mut fad_override = fad_base.clone();
    fad_override.secondary_override = Some(SecondaryOverride {
        mode: SecondaryMode::Additive,
        scaling: SecondaryScaling::Constant,
        k_i_sr: 5.0e6,
        sigma_ref_sr: 50.0e6,
        t_11_sr: None,
        flaw_size_m: Some(0.015),
        plane_strain: true,
    });
    let rep_ov = evaluate(&FfsAssessmentInput {
        series: series_rings.clone(),
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_override),
        elastic_pairing: None,
    })
    .unwrap();
    assert_eq!(rep_ov.fad.as_ref().unwrap().secondary_source, SecondarySource::ManualOverride);

    // 4. Negative / zero K_I^SR clamps Phi = 1.0 without requiring flaw_size_m.
    let st_neg_sr = StationSample {
        domain_id: "cf_0001".to_string(),
        front_nodes: vec![1],
        focus_node: Some(1),
        s_norm: 0.0,
        s_length: Some(0.0),
        rings: vec![make_split_ring(2, 25.0e6, -8.0e6, -10.0e6, -5.0e6)],
        interaction_stress_state: None,
        temperature_k: None,
    };
    let mut fad_no_phi = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.4 }, ToughnessInput::KMat { value: 100.0e6 });
    let rep_neg_sr = evaluate(&FfsAssessmentInput {
        series: single_step_series("NegSR", vec![st_neg_sr]),
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_no_phi.clone()),
        elastic_pairing: None,
    })
    .unwrap();
    assert!(rep_neg_sr.diagnostics.iter().any(|d| d.code == "ffs.secondary_phi.clamped_nonpositive"));
    let v_neg = rep_neg_sr.fad.as_ref().unwrap().active_verdict.as_ref().unwrap();
    assert!((v_neg.phi_factor.unwrap() - 1.0).abs() < 1e-12);
    assert!((v_neg.k_r_secondary.unwrap() - 0.0).abs() < 1e-12);

    // 5. mixed_mode: true refused on split profiles.
    fad_no_phi.mixed_mode = true;
    let err_mm = evaluate(&FfsAssessmentInput {
        series: series_rings.clone(),
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_no_phi),
        elastic_pairing: None,
    })
    .unwrap_err();
    assert_eq!(err_mm.path, Some("fad/mixed_mode"));

    // 6. Annex 9I averages k_i_primary and k_i_secondary separately + Annex 9H clamps t_11_secondary at -0.4 * sigma_ys.
    let st_9i_1 = StationSample {
        domain_id: "cf_01".to_string(),
        front_nodes: vec![1],
        focus_node: Some(1),
        s_norm: 0.0,
        s_length: Some(0.0),
        rings: vec![make_split_ring(2, 10.0e6, 4.0e6, -20.0e6, -300.0e6)],
        interaction_stress_state: None,
        temperature_k: None,
    };
    let st_9i_2 = StationSample {
        domain_id: "cf_02".to_string(),
        front_nodes: vec![2],
        focus_node: Some(2),
        s_norm: 1.0,
        s_length: Some(0.1),
        rings: vec![make_split_ring(2, 30.0e6, 12.0e6, -20.0e6, -300.0e6)],
        interaction_stress_state: None,
        temperature_k: None,
    };
    let mut fad_9i = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::MasterCurve { t0_k: 223.15, assessment_temp_k: Some(253.15), prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad_9i.station_selection = StationSelection::Annex9I;
    fad_9i.secondary_phi = Some(SecondaryPhiConfig { flaw_size_m: Some(0.01), plane_strain: true, sigma_ref_sr: None });
    fad_9i.constraint = Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k: None });
    let rep_9i = evaluate(&FfsAssessmentInput {
        series: single_step_series("Split9I", vec![st_9i_1, st_9i_2]),
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_9i),
        elastic_pairing: None,
    })
    .unwrap();
    let v_9i = rep_9i.fad.as_ref().unwrap().active_verdict.as_ref().unwrap();
    // Separate averages: k_p_bar = 20 MPa*sqrt(m), k_sr_bar = 8 MPa*sqrt(m)
    assert!((v_9i.k_r_primary.unwrap() * v_9i.k_mat.unwrap() - 20.0e6).abs() < 1e-3);
    // T11_sr = -300 MPa clamped to -0.4 * 400 MPa = -160 MPa; total T11_eff = -20 - 160 = -180 MPa -> Delta T0 = -18.0 K
    assert!((v_9i.delta_t0_k.unwrap() - (-18.0)).abs() < 1e-12);

    // 7. NonlinearStatic with unsplit/split secondary refuses Option 1/2 unless SecondaryOverride is provided.
    let mut nl_series = series_rings.clone();
    nl_series.is_nonlinear = true;
    nl_series.has_unsplit_secondary = true;
    let err_nl = evaluate(&FfsAssessmentInput {
        series: nl_series,
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_base.clone()),
        elastic_pairing: None,
    })
    .unwrap_err();
    assert_eq!(err_nl.path, Some("fad/option"));

    // 8. LrInput::ReactionRatio refused when has_unsplit_secondary == true (linear vs nonlinear message, plus evaluate_mat).
    let mut unsplit_sec_series = single_step_series("UnsplitSec", vec![sample_station("cf_0001", vec![1], &[(2, 5.0e3)], Some(&[25.0e6]))]);
    unsplit_sec_series.has_unsplit_secondary = true;
    let fad_rr = FadConfig::new(
        LrInput::ReactionRatio { bc_set: "fix".into(), component: ReactionComponent::Z, limit_load: 100.0e3 },
        ToughnessInput::KMat { value: 100.0e6 },
    );
    let err_rr = evaluate(&FfsAssessmentInput {
        series: unsplit_sec_series.clone(),
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_rr.clone()),
        elastic_pairing: None,
    })
    .unwrap_err();
    assert_eq!(err_rr.path, Some("fad/lr_mode"));
    assert!(err_rr.message.contains("split_primary_secondary: true"), "unexpected message: {}", err_rr.message);

    let mut unsplit_nl_series = unsplit_sec_series.clone();
    unsplit_nl_series.is_nonlinear = true;
    let err_rr_nl = evaluate(&FfsAssessmentInput {
        series: unsplit_nl_series,
        material: mat.clone(),
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad_rr),
        elastic_pairing: None,
    })
    .unwrap_err();
    assert_eq!(err_rr_nl.path, Some("fad/lr_mode"));
    assert!(err_rr_nl.message.contains("not supported on nonlinear steps"), "unexpected message: {}", err_rr_nl.message);
    assert!(!err_rr_nl.message.contains("re-solve with `split_primary_secondary: true`"), "unexpected hint: {}", err_rr_nl.message);

    // 9. evaluate_mat rejects zero primary K_I^P even when K_I^SR > 0 (`ffs.mat.no_primary_load`)
    // and mirrors the has_unsplit_secondary guard for LrInput::ReactionRatio.
    let st_zero_p = StationSample {
        domain_id: "cf_0001".to_string(),
        front_nodes: vec![1],
        focus_node: Some(1),
        s_norm: 0.0,
        s_length: Some(0.0),
        rings: vec![make_split_ring(2, 0.0, 20.0e6, 0.0, 0.0)],
        interaction_stress_state: None,
        temperature_k: None,
    };
    let mut fad_mat = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.0 },
        ToughnessInput::MasterCurve { t0_k: 250.0, assessment_temp_k: None, prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad_mat.secondary_phi = Some(SecondaryPhiConfig { flaw_size_m: Some(0.01), plane_strain: true, sigma_ref_sr: None });
    let mat_cfg = MatConfig::new(220.0, 280.0, fad_mat.clone());
    let err_mat_zero_p = evaluate_mat(
        &FfsAssessmentInput {
            series: single_step_series("ZeroPrimary", vec![st_zero_p]),
            material: mat.clone(),
            ring_exclusion: RingExclusion::Auto,
            domain_id: None,
            fad: Some(fad_mat),
            elastic_pairing: None,
        },
        &mat_cfg,
    )
    .unwrap_err();
    assert!(err_mat_zero_p.to_string().contains("ffs.mat.no_primary_load"));

    let fad_mat_rr = FadConfig::new(
        LrInput::ReactionRatio { bc_set: "fix".into(), component: ReactionComponent::Z, limit_load: 100.0e3 },
        ToughnessInput::MasterCurve { t0_k: 250.0, assessment_temp_k: None, prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    let err_mat_rr = evaluate_mat(
        &FfsAssessmentInput {
            series: unsplit_sec_series,
            material: mat.clone(),
            ring_exclusion: RingExclusion::Auto,
            domain_id: None,
            fad: Some(fad_mat_rr.clone()),
            elastic_pairing: None,
        },
        &MatConfig::new(220.0, 280.0, fad_mat_rr),
    )
    .unwrap_err();
    assert_eq!(err_mat_rr.path, Some("fad/lr_mode"));
    assert!(err_mat_rr.message.contains("split_primary_secondary: true"), "unexpected message: {}", err_mat_rr.message);
}
