//! ASME V&V 10-2019 Code Verification & Experimental Validation Gate for `crates/ffs_part9` (PR A1).
//!
//! Sources:
//! - API 579-1 / ASME FFS-1 (December 2021) Part 9 & Annexes 9F, 9H, 9I
//! - API 579-2 / ASME PTB-14 (2nd Ed. / 2023) Part 9 Examples 3.10, 9.10A–D, 9.12
//! - Heerens & Hellmann (2002), Eng. Fract. Mech. 69(4):421–449
//! - Wallin (2002), Eng. Fract. Mech. 69(4):451–481
//! - Blanks, D. (2025), ASME PVP2025-151832

use ffs_part9::{
    ConstraintConfig, DiagnosticSeverity, DrivingForceSeries, FadConfig, IncrementSample, KinematicsMode, LrInput, MaterialInput, RingExclusion,
    RingSample, SecondaryMode, SecondaryOverride, SecondaryScaling, StationSample, StationSelection, TempSource, ToughnessInput, Ucs66Curve,
    UpperShelfCap, evaluate, table_9_3_xi,
};

const KELVIN: f64 = 273.15;

fn c_to_k(t_c: f64) -> f64 {
    t_c + KELVIN
}

fn rel_err(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1e-12)
}

fn make_input(stations: Vec<StationSample>, sigma_ys: f64, fad: FadConfig) -> ffs_part9::FfsAssessmentInput {
    ffs_part9::FfsAssessmentInput {
        series: DrivingForceSeries {
            step_name: "VV10".into(),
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
            step1_is_elastic: Some(true),
            planned_steps: Some(1),
            completed_steps: Some(1),
            reaction_truncated: false,
            reaction_bc_has_mpc: false,
            has_unsplit_secondary: false,
        },
        material: MaterialInput {
            young: Some(206.0e9),
            poisson: Some(0.3),
            sigma_ys: Some(sigma_ys),
            sigma_uts: Some(550.0e6),
            has_plasticity: false,
            model_curve: None,
            sigma_ys_curve: None,
            material_names: vec!["FerriticSteel".into()],
        },
        ring_exclusion: RingExclusion::Auto,
        domain_id: None,
        fad: Some(fad),
        elastic_pairing: None,
    }
}

fn single_station(k_i: f64, t_11: Option<f64>) -> StationSample {
    StationSample {
        domain_id: "cf_0001".into(),
        front_nodes: vec![1, 2, 3],
        focus_node: Some(2),
        s_norm: 0.0,
        s_length: Some(0.0),
        rings: vec![
            RingSample {
                ring: 2,
                j: k_i * k_i * (1.0 - 0.09) / 206.0e9,
                k_i: Some(k_i),
                k_ii: None,
                k_iii: None,
                t_11,
                k_i_primary: None,
                k_i_secondary: None,
                t_11_primary: None,
                t_11_secondary: None,
                t_33: None,
            },
            RingSample {
                ring: 3,
                j: k_i * k_i * (1.0 - 0.09) / 206.0e9,
                k_i: Some(k_i),
                k_ii: None,
                k_iii: None,
                t_11,
                k_i_primary: None,
                k_i_secondary: None,
                t_11_primary: None,
                t_11_secondary: None,
                t_33: None,
            },
        ],
        interaction_stress_state: None,
        temperature_k: None,
    }
}

#[test]
fn ptb14_examples_9_10_cvn_options_b_and_c_within_half_percent() {
    let sigma_ys = 345.0e6;
    let t_assess_k = c_to_k(-15.0);
    let b_eff = Some(0.050);
    let prob = Some(0.05);

    // Example 9.10B: CVN Option B, T_CV = 25 °C, mean CVN = 69.0 J, C_{V-US} = 110.5776 J -> K_Jc = 54.9290 MPa*sqrt(m)
    let mut fad_b = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.4 },
        ToughnessInput::CvnOptionB {
            cvn_j: 69.0,
            test_temp_k: c_to_k(25.0),
            sigma_ys_pa: Some(sigma_ys),
            specimen_width_m: Some(0.010),
            assessment_temp_k: Some(t_assess_k),
            prob,
            b_eff_m: b_eff,
        },
    );
    fad_b.upper_shelf_cap = Some(UpperShelfCap::WallinJ1mm { use_energy_j: 110.5776, lower_bound_5pct: true });
    let rep_b = evaluate(&make_input(vec![single_station(20.0e6, None)], sigma_ys, fad_b)).unwrap();
    let k_mat_b = rep_b.fad.as_ref().unwrap().k_mat / 1.0e6;
    assert!(rel_err(k_mat_b, 54.9290) < 0.005, "9.10B K_Jc = {k_mat_b:.4} vs 54.9290");
    assert!(rep_b.fad.as_ref().unwrap().toughness_is_estimated);

    // Example 9.10C: CVN Option B, T_CV = 65 °C, mean CVN = 110.0 J, C_{V-US} = 133.5173 J -> K_Jc = 41.9704 MPa*sqrt(m)
    let mut fad_c = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.4 },
        ToughnessInput::CvnOptionB {
            cvn_j: 110.0,
            test_temp_k: c_to_k(65.0),
            sigma_ys_pa: Some(sigma_ys),
            specimen_width_m: Some(0.010),
            assessment_temp_k: Some(t_assess_k),
            prob,
            b_eff_m: b_eff,
        },
    );
    fad_c.upper_shelf_cap = Some(UpperShelfCap::WallinJ1mm { use_energy_j: 133.5173, lower_bound_5pct: true });
    let rep_c = evaluate(&make_input(vec![single_station(20.0e6, None)], sigma_ys, fad_c)).unwrap();
    let k_mat_c = rep_c.fad.as_ref().unwrap().k_mat / 1.0e6;
    assert!(rel_err(k_mat_c, 41.9704) < 0.005, "9.10C K_Jc = {k_mat_c:.4} vs 41.9704");

    // Example 9.10D: CVN Option C, T_28J = -11.7117 °C, C_{V-US} = 150.0 J -> K_Jc = 71.1356 MPa*sqrt(m)
    let fad_d = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.4 },
        ToughnessInput::CvnOptionC { t_28j_k: c_to_k(-11.7117), cv_us_j: Some(150.0), assessment_temp_k: Some(t_assess_k), prob, b_eff_m: b_eff },
    );
    let rep_d = evaluate(&make_input(vec![single_station(20.0e6, None)], sigma_ys, fad_d)).unwrap();
    let k_mat_d = rep_d.fad.as_ref().unwrap().k_mat / 1.0e6;
    assert!(rel_err(k_mat_d, 71.1356) < 0.005, "9.10D K_Jc = {k_mat_d:.4} vs 71.1356");
    assert!(rep_d.fad.as_ref().unwrap().toughness_is_estimated);
}

#[test]
fn ptb14_asme_ucs66_exemption_and_annex_9h_example_9_12_and_blanks() {
    // Example 3.10: Curve D, high sulfur, sigma_ysA = 331 MPa -> T_0 = -37.6049 °C
    let t0_ex310 = -37.6049;
    let t_assess_k = c_to_k(-20.0);
    let fad_310 = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::AsmeExemption {
            curve: Ucs66Curve::D,
            low_sulfur: false,
            assessment_temp_k: Some(t_assess_k),
            prob: Some(0.05),
            b_eff_m: Some(0.025),
        },
    );
    let fad_310_ref = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::MasterCurve { t0_k: c_to_k(t0_ex310), assessment_temp_k: Some(t_assess_k), prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    let r_310 = evaluate(&make_input(vec![single_station(20.0e6, None)], 331.0e6, fad_310)).unwrap();
    let r_310_ref = evaluate(&make_input(vec![single_station(20.0e6, None)], 331.0e6, fad_310_ref)).unwrap();
    assert!(rel_err(r_310.fad.as_ref().unwrap().k_mat, r_310_ref.fad.as_ref().unwrap().k_mat) < 0.005);

    // Example 9.12 Step 6 + Annex 9H: Curve B, low sulfur, sigma_ysA = 330.948 MPa, T_0 = -8.3804 °C
    // T = 40 °F (277.594 K), L = 1.5 in (0.0381 m), P_f = 0.5, sigma_msys = 38 ksi (262.001 MPa)
    // Primary T-stress = -91.908 MPa, Secondary T-stress uncapped = -30.79365 ksi -> capped at -0.4 * 262.001 = -104.8004 MPa
    // Combined T = -196.7084 MPa -> Delta T_0 = -19.671 K -> K_mat = 146.85 MPa*sqrt(m)
    let mut fad_912 = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::AsmeExemption {
            curve: Ucs66Curve::B,
            low_sulfur: true,
            assessment_temp_k: Some(277.594),
            prob: Some(0.5),
            b_eff_m: Some(0.0381),
        },
    );
    fad_912.sigma_ys = Some(330.948e6);
    fad_912.constraint = Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k: None });
    fad_912.secondary_override = Some(SecondaryOverride {
        mode: SecondaryMode::Additive,
        scaling: SecondaryScaling::Constant,
        k_i_sr: 0.0,
        sigma_ref_sr: 0.0,
        t_11_sr: Some(-212.315e6),
        flaw_size_m: None,
        plane_strain: true,
    });
    let r_912_ucs = evaluate(&make_input(vec![single_station(20.0e6, Some(-91.908e6))], 330.948e6, fad_912)).unwrap();
    let fad_ucs = r_912_ucs.fad.as_ref().unwrap();
    // With sigma_ys = 330.948 MPa, secondary T_11 cap is -0.4 * 330.948 = -132.3792 MPa -> Delta T_0 = (-91.908 - 132.3792) / 10 = -22.4287 K
    assert!(rel_err(fad_ucs.delta_t0_k.unwrap(), -22.4287) < 0.005);
    assert!(fad_ucs.toughness_is_estimated);

    // To match Example 9.12's sigma_msys = 262.001 MPa cap (-104.800 MPa), verify direct cap on sigma_ys = 262.001 MPa with MasterCurve T_0 = -8.3804 °C:
    let mut fad_912_mc = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::MasterCurve { t0_k: c_to_k(-8.3804), assessment_temp_k: Some(277.594), prob: Some(0.5), b_eff_m: Some(0.0381) },
    );
    fad_912_mc.sigma_ys = Some(262.001e6);
    fad_912_mc.constraint = Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k: None });
    fad_912_mc.secondary_override = Some(SecondaryOverride {
        mode: SecondaryMode::Additive,
        scaling: SecondaryScaling::Constant,
        k_i_sr: 0.0,
        sigma_ref_sr: 0.0,
        t_11_sr: Some(-212.315e6),
        flaw_size_m: None,
        plane_strain: true,
    });
    let r_912 = evaluate(&make_input(vec![single_station(20.0e6, Some(-91.908e6))], 262.001e6, fad_912_mc)).unwrap();
    let fad_sum = r_912.fad.as_ref().unwrap();
    assert!(rel_err(fad_sum.delta_t0_k.unwrap(), -19.6708) < 0.005);
    assert!(rel_err(fad_sum.k_mat / 1.0e6, 146.85) < 0.005, "9.12 K_mat = {:.3}", fad_sum.k_mat / 1.0e6);

    // Blanks (ASME PVP2025-151832): T_11 = -10.5 MPa -> Delta T_0 = -1.05 K (-1.1 °C rounded); T_11 >= 0 -> 0.0 K
    let mut fad_blanks = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.2 },
        ToughnessInput::MasterCurve { t0_k: c_to_k(-50.0), assessment_temp_k: Some(c_to_k(-40.0)), prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad_blanks.constraint = Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k: None });
    let r_blanks = evaluate(&make_input(vec![single_station(20.0e6, Some(-10.5e6))], 350.0e6, fad_blanks.clone())).unwrap();
    assert!((r_blanks.fad.as_ref().unwrap().delta_t0_k.unwrap() - (-1.05)).abs() < 1e-12);

    let r_pos_t = evaluate(&make_input(vec![single_station(20.0e6, Some(15.0e6))], 350.0e6, fad_blanks)).unwrap();
    assert_eq!(r_pos_t.fad.as_ref().unwrap().delta_t0_k, Some(0.0));
}

#[test]
fn sec_9_4_3_table_9_3_xi_and_nonmonotonic_first_crossing_solver() {
    // Table 9.3 verification against Section 4 benchmark pack (L_r^P = 0.5080)
    assert!(rel_err(table_9_3_xi(0.5080, 0.7861), 1.1155) < 0.005);
    assert!(rel_err(table_9_3_xi(0.5080, 0.5039), 1.0980) < 0.005);
    assert!(rel_err(table_9_3_xi(0.5080, 0.6933), 1.1097) < 0.005);

    // Non-monotonicity check: xi(0, X) = 1.0, rises to 1.21-1.36 near L_r^P = 0.7-0.8, falls to 0.33 at L_r^P = 1.5
    assert!((table_9_3_xi(0.0, 1.0) - 1.0).abs() < 1e-12);
    let peak = table_9_3_xi(0.75, 1.0);
    assert!(peak > 1.20 && peak < 1.37, "expected interior peak in [1.21, 1.36], got {peak}");
    assert!(rel_err(table_9_3_xi(1.5, 1.0), 0.331) < 0.01);

    // First-crossing solver catches interior Phi peak under both Constant and ProportionalToLoadFactor
    for scaling in [SecondaryScaling::Constant, SecondaryScaling::ProportionalToLoadFactor] {
        let mut fad = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 1.0 }, ToughnessInput::KMat { value: 60.0e6 });
        fad.sigma_uts = Some(550.0e6);
        fad.secondary_override = Some(SecondaryOverride {
            mode: SecondaryMode::Additive,
            scaling,
            k_i_sr: 30.0e6,
            sigma_ref_sr: 150.0e6,
            t_11_sr: None,
            flaw_size_m: None,
            plane_strain: true,
        });
        let rep = evaluate(&make_input(vec![single_station(20.0e6, None)], 400.0e6, fad)).unwrap();
        let v = rep.fad.as_ref().unwrap().active_verdict.as_ref().unwrap();
        let rf = v.reserve_factor.unwrap();
        assert!(rf > 0.0 && rf < 1.5, "expected bounded RF under {scaling:?}, got {rf}");
        assert!(v.phi_factor.unwrap() > 1.0);
    }
}

#[test]
fn annex_9i_analytical_front_averaging_and_9h_combination() {
    // 1. Uniform front: K_I(s) = 30 MPa*sqrt(m) -> K_I_bar = 30 MPa*sqrt(m)
    let st_u = vec![
        StationSample {
            domain_id: "cf_01".into(),
            front_nodes: vec![1],
            focus_node: Some(1),
            s_norm: 0.0,
            s_length: Some(0.0),
            rings: vec![RingSample {
                ring: 2,
                j: 1.0,
                k_i: Some(30.0e6),
                k_ii: None,
                k_iii: None,
                t_11: Some(-20.0e6),
                k_i_primary: None,
                k_i_secondary: None,
                t_11_primary: None,
                t_11_secondary: None,
                t_33: None,
            }],
            interaction_stress_state: None,
            temperature_k: None,
        },
        StationSample {
            domain_id: "cf_02".into(),
            front_nodes: vec![2],
            focus_node: Some(2),
            s_norm: 1.0,
            s_length: Some(0.1),
            rings: vec![RingSample {
                ring: 2,
                j: 1.0,
                k_i: Some(30.0e6),
                k_ii: None,
                k_iii: None,
                t_11: Some(-5.0e6),
                k_i_primary: None,
                k_i_secondary: None,
                t_11_primary: None,
                t_11_secondary: None,
                t_33: None,
            }],
            interaction_stress_state: None,
            temperature_k: None,
        },
    ];
    let mut fad_u = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.2 },
        ToughnessInput::MasterCurve { t0_k: c_to_k(-50.0), assessment_temp_k: Some(c_to_k(-20.0)), prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad_u.station_selection = StationSelection::Annex9I;
    fad_u.constraint = Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k: None });
    let rep_u = evaluate(&make_input(st_u, 400.0e6, fad_u)).unwrap();
    let v_u = rep_u.fad.as_ref().unwrap().active_verdict.as_ref().unwrap();
    assert_eq!(v_u.domain_id, "annex9i_front");
    assert!((v_u.k_eff.unwrap() - 30.0e6).abs() < 1e-6);
    // Conservative max(t_11_eff) = -5 MPa -> Delta T_0 = -0.5 K
    assert!((v_u.delta_t0_k.unwrap() - (-0.5)).abs() < 1e-12);
    assert!(rep_u.diagnostics.iter().any(|d| d.severity == DiagnosticSeverity::Info && d.code == "ffs.annex9h.annex9i_governing_t11"));

    // 2. Parabolic semi-elliptical profile (m = 41): K_surf = 10, K_deep = 40 -> exact mean = 10 + 2/3 * 30 = 30 MPa*sqrt(m) (< 0.1%)
    let m = 41usize;
    let total_l = 0.2_f64;
    let st_p: Vec<StationSample> = (0..m)
        .map(|i| {
            let u = (i as f64) / ((m - 1) as f64);
            let k_i = (10.0 + 30.0 * 4.0 * u * (1.0 - u)) * 1.0e6;
            StationSample {
                domain_id: format!("cf_{i:02}"),
                front_nodes: vec![i as u32 + 1],
                focus_node: Some(i as u32 + 1),
                s_norm: u,
                s_length: Some(u * total_l),
                rings: vec![RingSample {
                    ring: 2,
                    j: 1.0,
                    k_i: Some(k_i),
                    k_ii: None,
                    k_iii: None,
                    t_11: None,
                    k_i_primary: None,
                    k_i_secondary: None,
                    t_11_primary: None,
                    t_11_secondary: None,
                    t_33: None,
                }],
                interaction_stress_state: None,
                temperature_k: None,
            }
        })
        .collect();
    let mut fad_p = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.2 }, ToughnessInput::KMat { value: 100.0e6 });
    fad_p.station_selection = StationSelection::Annex9I;
    let rep_p = evaluate(&make_input(st_p, 400.0e6, fad_p)).unwrap();
    let k_bar = rep_p.fad.as_ref().unwrap().active_verdict.as_ref().unwrap().k_eff.unwrap() / 1.0e6;
    assert!(rel_err(k_bar, 30.0) < 0.001, "parabolic Annex 9I mean = {k_bar:.4} vs 30.0");

    // 3. Partial compressive front: negative K_I clamped to 0.0 before trapezoidal integration
    let st_comp = vec![
        StationSample {
            domain_id: "cf_01".into(),
            front_nodes: vec![1],
            focus_node: Some(1),
            s_norm: 0.0,
            s_length: Some(0.0),
            rings: vec![RingSample {
                ring: 2,
                j: 1.0,
                k_i: Some(-20.0e6),
                k_ii: None,
                k_iii: None,
                t_11: None,
                k_i_primary: None,
                k_i_secondary: None,
                t_11_primary: None,
                t_11_secondary: None,
                t_33: None,
            }],
            interaction_stress_state: None,
            temperature_k: None,
        },
        StationSample {
            domain_id: "cf_02".into(),
            front_nodes: vec![2],
            focus_node: Some(2),
            s_norm: 1.0,
            s_length: Some(0.1),
            rings: vec![RingSample {
                ring: 2,
                j: 1.0,
                k_i: Some(20.0e6),
                k_ii: None,
                k_iii: None,
                t_11: None,
                k_i_primary: None,
                k_i_secondary: None,
                t_11_primary: None,
                t_11_secondary: None,
                t_33: None,
            }],
            interaction_stress_state: None,
            temperature_k: None,
        },
    ];
    let mut fad_comp = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.2 }, ToughnessInput::KMat { value: 100.0e6 });
    fad_comp.station_selection = StationSelection::Annex9I;
    let rep_comp = evaluate(&make_input(st_comp, 400.0e6, fad_comp)).unwrap();
    let k_comp = rep_comp.fad.as_ref().unwrap().active_verdict.as_ref().unwrap().k_eff.unwrap() / 1.0e6;
    assert!((k_comp - 10.0).abs() < 1e-9, "expected clamped mean 10.0, got {k_comp}");
}

#[test]
fn euro_fracture_toughness_dataset_temperature_size_scaling_and_quantiles() {
    let t0_k = c_to_k(-90.0);
    let pf_scale = 1.0 - libm::exp(-1.0);

    let eval_mc = |t_c: f64, prob: f64, b_eff_m: f64| -> ffs_part9::FfsReport {
        let mut fad = FadConfig::new(
            LrInput::DirectLoadRatio { l_r_full: 0.2 },
            ToughnessInput::MasterCurve { t0_k, assessment_temp_k: Some(c_to_k(t_c)), prob: Some(prob), b_eff_m: Some(b_eff_m) },
        );
        fad.upper_shelf_cap = Some(UpperShelfCap::Fixed { k_max_pa_sqrt_m: 1000.0e6 });
        evaluate(&make_input(vec![single_station(20.0e6, None)], 467.0e6, fad)).unwrap()
    };

    // 1. E1921 transition temperature dependence vs Wallin (2002) MML K_0 (B = 25 mm)
    assert!(rel_err(eval_mc(-91.0, pf_scale, 0.025).fad.unwrap().k_mat / 1e6, 106.55) < 0.005);
    assert!(rel_err(eval_mc(-60.0, pf_scale, 0.025).fad.unwrap().k_mat / 1e6, 167.16) < 0.005);
    assert!(rel_err(eval_mc(-40.0, pf_scale, 0.025).fad.unwrap().k_mat / 1e6, 230.11) < 0.005);
    assert!(rel_err(eval_mc(-20.0, pf_scale, 0.025).fad.unwrap().k_mat / 1e6, 322.17) < 0.005);

    // 2. Exact size-scaling law (12.5 mm -> 100 mm) at T = -91 °C and T = -40 °C (< 0.5%)
    for t_c in [-91.0, -40.0] {
        let k_12 = eval_mc(t_c, pf_scale, 0.0125).fad.unwrap().k_mat / 1e6;
        let k_100 = eval_mc(t_c, pf_scale, 0.100).fad.unwrap().k_mat / 1e6;
        let ratio = (k_12 - 20.0) / (k_100 - 20.0);
        let expected_ratio = (0.100_f64 / 0.0125_f64).powf(0.25);
        assert!(rel_err(ratio, expected_ratio) < 0.005, "size scaling ratio {ratio:.5} vs {expected_ratio:.5}");
    }

    // 3. Weibull quantile spread (5% / 50% / 95%) at T = -91 °C, B = 25 mm (< 0.5%)
    assert!(rel_err(eval_mc(-91.0, 0.05, 0.025).fad.unwrap().k_mat / 1e6, 61.26) < 0.005);
    assert!(rel_err(eval_mc(-91.0, 0.50, 0.025).fad.unwrap().k_mat / 1e6, 98.98) < 0.005);
    assert!(rel_err(eval_mc(-91.0, 0.95, 0.025).fad.unwrap().k_mat / 1e6, 133.89) < 0.005);

    // 4. Lower-shelf / E1921 window warning at T = -154 °C and cross-run bit-identical determinism
    let rep_low1 = eval_mc(-154.0, 0.05, 0.025);
    let rep_low2 = eval_mc(-154.0, 0.05, 0.025);
    assert!(rep_low1.diagnostics.iter().any(|d| d.code == "ffs.master_curve.outside_e1921_window"));
    assert!(rep_low1.fad.as_ref().unwrap().k_mat >= 20.0e6);
    assert_eq!(rep_low1.fad.as_ref().unwrap().k_mat.to_bits(), rep_low2.fad.as_ref().unwrap().k_mat.to_bits());
}

#[test]
fn ptb14_full_phi_with_flaw_size_and_fallback_diagnostic() {
    // API 579-1 Para. 9.4.3.2 Step 10.1 Eq. (9.12)-(9.14) exact Phi_0 = sqrt(a_eff / a)
    // With a = 0.025 m, K_I^SR = 30 MPa*sqrt(m), sigma_ys = 400 MPa, plane_strain (beta = 6):
    // a_eff = 0.025 + (30/400)^2 / (6*pi) = 0.025 + 0.0002984155 = 0.0252984155 m -> Phi_0 = 1.0059505
    // At L_r^P = 0.5080, K_I^P = 20 MPa*sqrt(m), sigma_ref_sr = 150 MPa -> X_J = 0.5080 * 1.0059505 * 30 / 20 = 0.766534
    // xi(0.5080, 0.766534) ≈ 1.1143 -> Phi = Phi_0 * xi ≈ 1.12096
    let mut fad_exact = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.5080 }, ToughnessInput::KMat { value: 120.0e6 });
    fad_exact.secondary_override = Some(SecondaryOverride {
        mode: SecondaryMode::Additive,
        scaling: SecondaryScaling::Constant,
        k_i_sr: 30.0e6,
        sigma_ref_sr: 150.0e6,
        t_11_sr: None,
        flaw_size_m: Some(0.025),
        plane_strain: true,
    });
    let rep_exact = evaluate(&make_input(vec![single_station(20.0e6, None)], 400.0e6, fad_exact.clone())).unwrap();
    let phi_exact = rep_exact.fad.as_ref().unwrap().active_verdict.as_ref().unwrap().phi_factor.unwrap();
    let expected_phi0 = libm::sqrt(1.0 + (30.0_f64 / 400.0_f64).powi(2) / (6.0 * core::f64::consts::PI * 0.025));
    let expected_xj = 0.5080 * expected_phi0 * 30.0 / 20.0;
    let expected_phi = expected_phi0 * table_9_3_xi(0.5080, expected_xj);
    assert!(rel_err(phi_exact, expected_phi) < 1e-9, "exact Phi {phi_exact} vs {expected_phi}");
    assert!(!rep_exact.diagnostics.iter().any(|d| d.code == "ffs.secondary.phi0_lr_sr_fallback"));

    // Fallback when flaw_size_m is None emits Info diagnostic
    fad_exact.secondary_override.as_mut().unwrap().flaw_size_m = None;
    let rep_fb = evaluate(&make_input(vec![single_station(20.0e6, None)], 400.0e6, fad_exact)).unwrap();
    assert!(rep_fb.diagnostics.iter().any(|d| d.code == "ffs.secondary.phi0_lr_sr_fallback"));
}

#[test]
fn cvn_option_b_upper_shelf_eq_9f72_and_guards() {
    // 1. Upper-shelf branch (cv_full >= cv_us): Eq. (9F.72) T_28J = T_CV - (C/4)*ln(19*(C_{V-US}-28)/28)
    let sigma_ys = 345.0e6;
    let cv_us = 100.0;
    let t_cv_c = 20.0;
    let mut fad_us = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::CvnOptionB {
            cvn_j: 120.0,
            test_temp_k: c_to_k(t_cv_c),
            sigma_ys_pa: Some(sigma_ys),
            specimen_width_m: Some(0.010),
            assessment_temp_k: Some(c_to_k(-20.0)),
            prob: Some(0.05),
            b_eff_m: Some(0.025),
        },
    );
    fad_us.upper_shelf_cap = Some(UpperShelfCap::WallinJ1mm { use_energy_j: cv_us, lower_bound_5pct: true });
    let rep_us = evaluate(&make_input(vec![single_station(20.0e6, None)], sigma_ys, fad_us)).unwrap();
    let c_param = 34.0 + 345.0 / 35.1 - cv_us / 14.3;
    let expected_t28j_c = t_cv_c - (c_param / 4.0) * libm::log(19.0 * (cv_us - 28.0) / 28.0);
    let expected_t0_c = expected_t28j_c - 79.0 + 345.0 / 9.0 - cv_us / 59.0 + 18.0;
    // Cross-check against CvnOptionC with the same analytical T_28J and C_{V-US}
    let mut fad_ref = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::CvnOptionC {
            t_28j_k: c_to_k(expected_t28j_c),
            cv_us_j: Some(cv_us),
            assessment_temp_k: Some(c_to_k(-20.0)),
            prob: Some(0.05),
            b_eff_m: Some(0.025),
        },
    );
    fad_ref.upper_shelf_cap = Some(UpperShelfCap::WallinJ1mm { use_energy_j: cv_us, lower_bound_5pct: true });
    let rep_ref = evaluate(&make_input(vec![single_station(20.0e6, None)], sigma_ys, fad_ref)).unwrap();
    assert!(
        rel_err(rep_us.fad.as_ref().unwrap().k_mat, rep_ref.fad.as_ref().unwrap().k_mat) < 1e-12,
        "Eq. (9F.72) T_0={expected_t0_c:.3} °C mismatch"
    );

    // 2. Reject cv_us <= 28.0 J
    let mut fad_bad_us = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::CvnOptionB {
            cvn_j: 20.0,
            test_temp_k: c_to_k(0.0),
            sigma_ys_pa: Some(sigma_ys),
            specimen_width_m: None,
            assessment_temp_k: Some(c_to_k(0.0)),
            prob: None,
            b_eff_m: None,
        },
    );
    fad_bad_us.upper_shelf_cap = Some(UpperShelfCap::WallinJ1mm { use_energy_j: 28.0, lower_bound_5pct: true });
    assert_eq!(evaluate(&make_input(vec![single_station(20.0e6, None)], sigma_ys, fad_bad_us)).unwrap_err().path, Some("fad/cv_us"));

    // 3. Reject cv_full <= cv_ls
    let fad_low = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::CvnOptionB {
            cvn_j: 2.0,
            test_temp_k: c_to_k(0.0),
            sigma_ys_pa: Some(sigma_ys),
            specimen_width_m: None,
            assessment_temp_k: Some(c_to_k(0.0)),
            prob: None,
            b_eff_m: None,
        },
    );
    assert_eq!(evaluate(&make_input(vec![single_station(20.0e6, None)], sigma_ys, fad_low)).unwrap_err().path, Some("fad/cvn"));

    // 4. Warnings for cv_full < 13.5 J and cv_us > 200 J
    let mut fad_warn = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::CvnOptionB {
            cvn_j: 10.0,
            test_temp_k: c_to_k(0.0),
            sigma_ys_pa: Some(sigma_ys),
            specimen_width_m: None,
            assessment_temp_k: Some(c_to_k(0.0)),
            prob: None,
            b_eff_m: None,
        },
    );
    fad_warn.upper_shelf_cap = Some(UpperShelfCap::WallinJ1mm { use_energy_j: 220.0, lower_bound_5pct: true });
    let rep_warn = evaluate(&make_input(vec![single_station(20.0e6, None)], sigma_ys, fad_warn)).unwrap();
    assert!(rep_warn.diagnostics.iter().any(|d| d.code == "ffs.cvn.below_13_5j"));
    assert!(rep_warn.diagnostics.iter().any(|d| d.code == "ffs.cvn.cv_us_above_200j"));
}

#[test]
fn option3_rejects_mixed_mode_and_constraint_and_plastic_collapse_with_secondary() {
    let mut fad_mm = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.3 }, ToughnessInput::KMat { value: 100.0e6 });
    fad_mm.option = ffs_part9::FadOption::Option3;
    fad_mm.mixed_mode = true;
    assert_eq!(fad_mm.validate().unwrap_err().path, Some("fad/mixed_mode"));

    let mut fad_con = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.3 },
        ToughnessInput::MasterCurve { t0_k: c_to_k(-50.0), assessment_temp_k: Some(c_to_k(-20.0)), prob: None, b_eff_m: None },
    );
    fad_con.option = ffs_part9::FadOption::Option3;
    fad_con.constraint = Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k: None });
    assert_eq!(fad_con.validate().unwrap_err().path, Some("fad/constraint"));

    // PlasticCollapse classification when secondary stress is active and fracture does not precede L_r_max
    let mut fad_pc = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.8 }, ToughnessInput::KMat { value: 500.0e6 });
    fad_pc.sigma_uts = Some(550.0e6);
    fad_pc.secondary_override = Some(SecondaryOverride {
        mode: SecondaryMode::Additive,
        scaling: SecondaryScaling::Constant,
        k_i_sr: 5.0e6,
        sigma_ref_sr: 50.0e6,
        t_11_sr: None,
        flaw_size_m: Some(0.025),
        plane_strain: true,
    });
    let rep_pc = evaluate(&make_input(vec![single_station(5.0e6, None)], 400.0e6, fad_pc)).unwrap();
    let v_pc = rep_pc.fad.as_ref().unwrap().active_verdict.as_ref().unwrap();
    assert_eq!(v_pc.limiting_mode, ffs_part9::LimitingMode::PlasticCollapse);
}

#[test]
fn mat_mpt_sweep_master_curve_parity_annex9h_and_step1_load_scaling() {
    use ffs_part9::{MatConfig, MatPointStatus, evaluate_mat};

    let fad = FadConfig::new(
        LrInput::ReferenceStress { sigma_ref_full: 200.0e6 },
        ToughnessInput::MasterCurve { t0_k: c_to_k(-50.0), assessment_temp_k: Some(c_to_k(0.0)), prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    let mut fad_uts = fad.clone();
    fad_uts.sigma_uts = Some(550.0e6);

    let input = make_input(vec![single_station(45.0e6, Some(-105.0e6))], 400.0e6, fad_uts.clone());
    let mut cfg = MatConfig::new(c_to_k(-100.0), c_to_k(20.0), fad_uts.clone());
    cfg.n_points = 13;
    cfg.ref_pressure_pa = Some(10.0e6);

    let report = evaluate_mat(&input, &cfg).unwrap();
    assert_eq!(report.points.len(), 13);
    assert!(report.mat_k.is_some());

    // Verify each swept point against single-point evaluate() and closed-form p_allow = lam * ref_pressure (< 0.5%).
    for pt in &report.points {
        let mut fad_pt = fad_uts.clone();
        fad_pt.toughness =
            ToughnessInput::MasterCurve { t0_k: c_to_k(-50.0), assessment_temp_k: Some(pt.temp_k), prob: Some(0.05), b_eff_m: Some(0.025) };
        let single = evaluate(&make_input(vec![single_station(45.0e6, Some(-105.0e6))], 400.0e6, fad_pt)).unwrap();
        let single_fad = single.fad.as_ref().unwrap();
        let single_v = single_fad.active_verdict.as_ref().unwrap();

        let rel_k = (pt.k_mat_pa_sqrt_m - single_fad.k_mat).abs() / single_fad.k_mat;
        assert!(rel_k < 0.005, "K_mat mismatch at {} K: {rel_k}", pt.temp_k);
        if let (Some(lam_mat), Some(lam_single)) = (pt.max_load_factor, single_v.reserve_factor) {
            let rel_lam = (lam_mat - lam_single).abs() / lam_single;
            assert!(rel_lam < 0.005, "lambda_max mismatch at {} K: {rel_lam}", pt.temp_k);
            let p_allow = pt.p_allow_pa.unwrap();
            assert!((p_allow - lam_mat * 10.0e6).abs() < 1.0e-6);
        }
    }

    let expected_mat = report.points.iter().find(|p| p.max_load_factor.is_some_and(|l| l >= 1.0)).map(|p| p.temp_k);
    assert_eq!(report.mat_k, expected_mat);

    // Dynamic Annex 9H negative T-stress shifts MAT colder.
    let mut fad_9h = fad_uts;
    fad_9h.constraint = Some(ConstraintConfig::Api579Annex9H { delta_t0_min_k: None });
    let mut cfg_9h = MatConfig::new(c_to_k(-100.0), c_to_k(20.0), fad_9h);
    cfg_9h.n_points = 13;
    let rep_9h = evaluate_mat(&input, &cfg_9h).unwrap();
    assert!(rep_9h.points.iter().all(|p| p.delta_t0_k.is_some_and(|dt| dt < 0.0)));
    assert!(rep_9h.mat_k.unwrap() <= report.mat_k.unwrap());
    assert!(
        rep_9h.points.last().unwrap().status == MatPointStatus::Converged
            || rep_9h.points.last().unwrap().status == MatPointStatus::LimitLoadGoverned
    );

    // Regression: elastic Step-1 NonlinearStatic at active_load_factor = 0.2 must scale
    // max_load_factor, p_allow_pa, and mat_k to match the equivalent full-load Static case.
    let mut nl_input = make_input(vec![single_station(0.2 * 45.0e6, Some(0.2 * -105.0e6))], 400.0e6, cfg.fad.clone());
    nl_input.series.is_nonlinear = true;
    nl_input.series.active_frame = Some(1);
    nl_input.series.increments[0].frame_index = Some(1);
    nl_input.series.increments[0].load_factor = 0.2;
    let nl_report = evaluate_mat(&nl_input, &cfg).unwrap();
    assert_eq!(nl_report.mat_k, report.mat_k);
    for (pt_nl, pt_lin) in nl_report.points.iter().zip(report.points.iter()) {
        assert!((pt_nl.k_mat_pa_sqrt_m - pt_lin.k_mat_pa_sqrt_m).abs() < 1.0e-3);
        match (pt_nl.max_load_factor, pt_lin.max_load_factor) {
            (Some(a), Some(b)) => assert!(rel_err(a, b) < 1.0e-6, "scaled lambda_max mismatch: {a} vs {b}"),
            (None, None) => {}
            other => panic!("status mismatch: {other:?}"),
        }
        match (pt_nl.p_allow_pa, pt_lin.p_allow_pa) {
            (Some(a), Some(b)) => assert!(rel_err(a, b) < 1.0e-6, "scaled p_allow mismatch: {a} vs {b}"),
            (None, None) => {}
            other => panic!("p_allow mismatch: {other:?}"),
        }
    }
}

#[test]
fn mat_mpt_sweep_secondary_fracture_and_validation_guards() {
    use ffs_part9::{MatConfig, MatPointStatus, evaluate_mat};

    let mut fad_sec = FadConfig::new(
        LrInput::DirectLoadRatio { l_r_full: 0.4 },
        ToughnessInput::MasterCurve { t0_k: c_to_k(0.0), assessment_temp_k: Some(c_to_k(0.0)), prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad_sec.sigma_uts = Some(550.0e6);
    fad_sec.secondary_override = Some(SecondaryOverride {
        mode: SecondaryMode::Additive,
        scaling: SecondaryScaling::Constant,
        k_i_sr: 35.0e6,
        sigma_ref_sr: 100.0e6,
        t_11_sr: None,
        flaw_size_m: Some(0.025),
        plane_strain: true,
    });

    let input = make_input(vec![single_station(20.0e6, None)], 400.0e6, fad_sec.clone());
    let mut cfg = MatConfig::new(c_to_k(-100.0), c_to_k(50.0), fad_sec.clone());
    cfg.n_points = 16;
    let rep = evaluate_mat(&input, &cfg).unwrap();
    assert_eq!(rep.points.first().unwrap().status, MatPointStatus::SecondaryFractureAtZeroLoad);
    assert!(rep.points.last().unwrap().max_load_factor.is_some());

    // Zero primary load rejection (`ffs.mat.no_primary_load`).
    let mut fad_zero = fad_sec.clone();
    fad_zero.lr_input = LrInput::DirectLoadRatio { l_r_full: 0.0 };
    let input_zero = make_input(vec![single_station(0.0, None)], 400.0e6, fad_zero.clone());
    let err_zero = evaluate_mat(&input_zero, &MatConfig::new(c_to_k(-50.0), c_to_k(50.0), fad_zero)).unwrap_err();
    assert!(err_zero.message.contains("ffs.mat.no_primary_load"));

    // Reject Option3, ReactionRatio, KMat, and invalid n_points.
    let mut fad_opt3 = fad_sec.clone();
    fad_opt3.option = ffs_part9::FadOption::Option3;
    assert_eq!(evaluate_mat(&input, &MatConfig::new(c_to_k(-50.0), c_to_k(50.0), fad_opt3)).unwrap_err().path, Some("fad/option"));

    let mut fad_rr = fad_sec.clone();
    fad_rr.lr_input = LrInput::ReactionRatio { bc_set: "fix".into(), component: ffs_part9::ReactionComponent::Magnitude, limit_load: 1.0e5 };
    assert_eq!(evaluate_mat(&input, &MatConfig::new(c_to_k(-50.0), c_to_k(50.0), fad_rr)).unwrap_err().path, Some("fad/lr_mode"));

    let fad_kmat = FadConfig::new(LrInput::DirectLoadRatio { l_r_full: 0.4 }, ToughnessInput::KMat { value: 100.0e6 });
    assert_eq!(evaluate_mat(&input, &MatConfig::new(c_to_k(-50.0), c_to_k(50.0), fad_kmat)).unwrap_err().path, Some("fad/toughness_mode"));

    let mut cfg_bad_n = MatConfig::new(c_to_k(-50.0), c_to_k(50.0), fad_sec);
    cfg_bad_n.n_points = 1;
    assert_eq!(evaluate_mat(&input, &cfg_bad_n).unwrap_err().path, Some("mat_sweep/n_points"));
}

#[test]
fn mat_mpt_sweep_forces_scalar_temp_source_over_station_field() {
    use ffs_part9::{MatConfig, evaluate_mat};

    let mut st = single_station(45.0e6, None);
    st.temperature_k = Some(c_to_k(80.0));

    let mut fad_scalar = FadConfig::new(
        LrInput::ReferenceStress { sigma_ref_full: 200.0e6 },
        ToughnessInput::MasterCurve { t0_k: c_to_k(-50.0), assessment_temp_k: None, prob: Some(0.05), b_eff_m: Some(0.025) },
    );
    fad_scalar.sigma_uts = Some(550.0e6);
    fad_scalar.temp_source = TempSource::Scalar;

    let mut fad_sf = fad_scalar.clone();
    fad_sf.temp_source = TempSource::StationField;

    let input_scalar = make_input(vec![st.clone()], 400.0e6, fad_scalar.clone());
    let input_sf = make_input(vec![st], 400.0e6, fad_sf.clone());

    let mut cfg_scalar = MatConfig::new(c_to_k(-100.0), c_to_k(20.0), fad_scalar);
    cfg_scalar.n_points = 7;
    let mut cfg_sf = MatConfig::new(c_to_k(-100.0), c_to_k(20.0), fad_sf);
    cfg_sf.n_points = 7;

    let rep_scalar = evaluate_mat(&input_scalar, &cfg_scalar).unwrap();
    let rep_sf = evaluate_mat(&input_sf, &cfg_sf).unwrap();

    assert_eq!(rep_sf.mat_k, rep_scalar.mat_k);
    assert!(rep_sf.points.last().unwrap().k_mat_pa_sqrt_m > rep_sf.points.first().unwrap().k_mat_pa_sqrt_m);
    for (a, b) in rep_sf.points.iter().zip(rep_scalar.points.iter()) {
        assert_eq!(a.k_mat_pa_sqrt_m.to_bits(), b.k_mat_pa_sqrt_m.to_bits());
        assert_eq!(a.max_load_factor.map(f64::to_bits), b.max_load_factor.map(f64::to_bits));
    }
}

#[test]
fn annex9d_matches_2021_fixture_and_rules() {
    use ffs_part9::{GrooveKind, HeatInputSpec, HeatTreatment, WeldJoint, WeldMaterial, WeldProcess, WeldSide, YieldInput, evaluate_annex9d};

    let raw: serde_json::Value = serde_json::from_str(include_str!("fixtures/annex9d_2021_fixture.json")).unwrap();
    let cases = raw["cases"].as_array().unwrap();
    assert!(cases.len() >= 6);

    for case in cases {
        let id = case["id"].as_str().unwrap();
        let material = match case["material"].as_str().unwrap() {
            "ferritic" => WeldMaterial::Ferritic,
            "austenitic" => WeldMaterial::Austenitic,
            other => panic!("unexpected material {other}"),
        };
        let heat_treatment = match case["heat_treatment"].as_str().unwrap() {
            "as_welded" => HeatTreatment::AsWelded,
            "pwht" => HeatTreatment::Pwht,
            other => panic!("unexpected ht {other}"),
        };
        let sy = case["yield_strength_pa"].as_f64().unwrap();
        let yield_in = if case["yield_is_actual"].as_bool().unwrap() { YieldInput::Actual(sy) } else { YieldInput::MinimumSpecified(sy) };
        let t = case["thickness_m"].as_f64().unwrap();
        let w = case["weld_width_m"].as_f64().unwrap();

        let joint = match case["joint"].as_str().unwrap() {
            "pipe_girth" => {
                let r = case["inner_radius_m"].as_f64().unwrap();
                let hi = match case.get("table_9d_1m_process").and_then(|v| v.as_str()) {
                    Some("smaw") => HeatInputSpec::Table9D1MDefault { process: WeldProcess::Smaw },
                    Some("saw") => HeatInputSpec::Table9D1MDefault { process: WeldProcess::Saw },
                    Some("gtaw") => HeatInputSpec::Table9D1MDefault { process: WeldProcess::Gtaw },
                    Some("gmaw") => HeatInputSpec::Table9D1MDefault { process: WeldProcess::Gmaw },
                    _ => HeatInputSpec::ExplicitJPerM(case["heat_input_j_per_m"].as_f64().unwrap()),
                };
                WeldJoint::PipeGirth {
                    inner_radius_m: r,
                    thickness_m: t,
                    weld_width_m: w,
                    groove: GrooveKind::SingleV,
                    weld_side: WeldSide::X0AtInner,
                    heat_input: hi,
                }
            }
            "pipe_seam" => WeldJoint::PipeSeam {
                inner_radius_m: case["inner_radius_m"].as_f64().unwrap(),
                thickness_m: t,
                weld_width_m: w,
                groove: GrooveKind::SingleV,
                weld_side: WeldSide::X0AtInner,
            },
            "plate_butt" => WeldJoint::PlateButt { thickness_m: t, weld_width_m: w, groove: GrooveKind::DoubleV, weld_side: WeldSide::X0AtBottom },
            other => panic!("unexpected joint {other}"),
        };

        for smp in case["samples"].as_array().unwrap() {
            let x = smp["x_m"].as_f64().unwrap();
            let y = smp["y_m"].as_f64().unwrap();
            let out = evaluate_annex9d(&joint, material, yield_in, heat_treatment, x, y).unwrap();
            let exp_p = smp["sigma_p_pa"].as_f64().unwrap();
            let exp_t = smp["sigma_t_pa"].as_f64().unwrap();
            let exp_x = smp["sigma_x_pa"].as_f64().unwrap();
            assert!((out.stress.parallel_pa - exp_p).abs() <= 1e-9 * exp_p.abs().max(1.0), "{id}: parallel mismatch");
            assert!((out.stress.transverse_pa - exp_t).abs() <= 1e-9 * exp_t.abs().max(1.0), "{id}: transverse mismatch");
            assert!((out.stress.through_wall_pa - exp_x).abs() <= 1e-9, "{id}: through-wall mismatch");
        }
    }
}

#[test]
fn annex9d_hostile_inputs_and_pwht_refusals() {
    use ffs_part9::{GrooveKind, HeatInputSpec, HeatTreatment, WeldJoint, WeldMaterial, WeldProcess, WeldSide, YieldInput, evaluate_annex9d};

    let girth = WeldJoint::PipeGirth {
        inner_radius_m: 0.25,
        thickness_m: 0.020,
        weld_width_m: 0.012,
        groove: GrooveKind::SingleV,
        weld_side: WeldSide::X0AtInner,
        heat_input: HeatInputSpec::Table9D1MDefault { process: WeldProcess::Gtaw },
    };

    // Austenitic + PWHT must be refused.
    assert!(evaluate_annex9d(&girth, WeldMaterial::Austenitic, YieldInput::Actual(250e6), HeatTreatment::Pwht, 0.01, 0.0).is_err());

    // x_m slightly outside [0, t] within 1e-4*t clamps cleanly; beyond 1e-4*t fails.
    assert!(evaluate_annex9d(&girth, WeldMaterial::Ferritic, YieldInput::Actual(300e6), HeatTreatment::AsWelded, -1e-6, 0.0).is_ok());
    assert!(evaluate_annex9d(&girth, WeldMaterial::Ferritic, YieldInput::Actual(300e6), HeatTreatment::AsWelded, -1e-4, 0.0).is_err());

    // Degenerate 2*sqrt(r_m*t) <= 1.0*w (t > 9.525 mm) and <= 2.0*w (t <= 9.525 mm) must be refused,
    // where r_m = r_i + t/2 is the mean radius per §9D.14 Nomenclature.
    let wide_thick = WeldJoint::PipeGirth {
        inner_radius_m: 0.05,
        thickness_m: 0.020,
        weld_width_m: 0.080, // r_m = 0.06, 2*sqrt(0.06*0.02) = 0.0693 <= 0.080
        groove: GrooveKind::SingleV,
        weld_side: WeldSide::X0AtInner,
        heat_input: HeatInputSpec::ExplicitJPerM(1.0e6),
    };
    assert!(evaluate_annex9d(&wide_thick, WeldMaterial::Ferritic, YieldInput::Actual(300e6), HeatTreatment::AsWelded, 0.01, 0.0).is_err());

    // Between 2*sqrt(r_i*t) = 0.0632 and 2*sqrt(r_m*t) = 0.0693 must succeed because r = r_m.
    let mean_radius_ok = WeldJoint::PipeGirth {
        inner_radius_m: 0.05,
        thickness_m: 0.020,
        weld_width_m: 0.065,
        groove: GrooveKind::SingleV,
        weld_side: WeldSide::X0AtInner,
        heat_input: HeatInputSpec::ExplicitJPerM(1.0e6),
    };
    assert!(evaluate_annex9d(&mean_radius_ok, WeldMaterial::Ferritic, YieldInput::Actual(300e6), HeatTreatment::AsWelded, 0.01, 0.0).is_ok());

    let wide_thin = WeldJoint::PipeGirth {
        inner_radius_m: 0.05,
        thickness_m: 0.008,
        weld_width_m: 0.025, // r_m = 0.054, 2*sqrt(0.054*0.008) = 0.0416 <= 2*0.025 = 0.050
        groove: GrooveKind::SingleV,
        weld_side: WeldSide::X0AtInner,
        heat_input: HeatInputSpec::ExplicitJPerM(1.0e6),
    };
    assert!(evaluate_annex9d(&wide_thin, WeldMaterial::Ferritic, YieldInput::Actual(300e6), HeatTreatment::AsWelded, 0.004, 0.0).is_err());
}

#[test]
fn annex9d_through_wall_quadrature_matches_analytical_integrals() {
    use ffs_part9::{GrooveKind, HeatInputSpec, HeatTreatment, WeldJoint, WeldMaterial, WeldSide, YieldInput, evaluate_annex9d};

    let sy = 320.0e6;
    let t = 0.020;
    let simpson = |f: &dyn Fn(f64) -> f64| -> f64 {
        let n = 1000usize;
        let h = t / (n as f64);
        let mut sum = f(0.0) + f(t);
        for i in 1..n {
            let w = if i % 2 == 0 { 2.0 } else { 4.0 };
            sum += w * f((i as f64) * h);
        }
        sum * h / 3.0
    };

    for (q_j_per_m, expected_norm) in [(3.0e6, 0.34), (1.5e6, 0.4685), (0.8e6, 0.766)] {
        let joint = WeldJoint::PipeGirth {
            inner_radius_m: 0.30,
            thickness_m: t,
            weld_width_m: 0.015,
            groove: GrooveKind::SingleV,
            weld_side: WeldSide::X0AtInner,
            heat_input: HeatInputSpec::ExplicitJPerM(q_j_per_m),
        };
        let integral = simpson(&|x| {
            evaluate_annex9d(&joint, WeldMaterial::Ferritic, YieldInput::Actual(sy), HeatTreatment::AsWelded, x, 0.0).unwrap().stress.transverse_pa
        });
        let expected = expected_norm * sy * t;
        assert!((integral - expected).abs() < 1e-10 * sy * t, "q={q_j_per_m}: got {integral}, expected {expected}");
    }

    let seam = WeldJoint::PipeSeam {
        inner_radius_m: 0.40,
        thickness_m: t,
        weld_width_m: 0.015,
        groove: GrooveKind::SingleV,
        weld_side: WeldSide::X0AtInner,
    };
    let seam_int = simpson(&|x| {
        evaluate_annex9d(&seam, WeldMaterial::Ferritic, YieldInput::Actual(sy), HeatTreatment::AsWelded, x, 0.0).unwrap().stress.transverse_pa
    });
    let expected_seam = (1.230 - 9.269 / 2.0 + 17.641 / 3.0 - 8.660 / 4.0) * sy * t;
    assert!((seam_int - expected_seam).abs() < 1e-10 * sy * t);
}
