//! Tier 0: Fast offline CI verification tests (no WARP3D binary required, target `< 5 s`).

use std::f64::consts::PI;

use fieldcraft_mesh::crack::{CrackParams, CrackTemplate, MidsidePosition, TipConnectivity, generate_uniform_crack_mesh};
use fieldcraft_model::units::Preset;
use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementKind, Load, Model, NonlinearStatic, Plastic, Procedure, Section, SectionKind, Set, Step, Target,
};
use fieldcraft_solver::{StaticResult, Stats};
use fieldcraft_warp3d::{CrackFrontSpec, CrackFunctionType, Warp3dSolution, write_deck};

use crate::common::{E_API579A, NU_API579A, SIGMA_YS_API579A, api579a_steel_material, crack_mesh_to_model};
use crate::gci::{GciError, ThreeGridInput, compute_three_grid_gci};
use crate::stats::{Approach1Input, StatsError, approach1_area_metric, eng_to_eng_plastic, extract_cmod_and_reaction};

#[test]
fn tier0_gci_asme_vv10_table2_and_errors() {
    // ASME V&V 10.1-2012 Table 2 cantilever beam GCI reference:
    // r21 = r32 = 2.0, p = 2.00256154, GCI_21 = 0.00128381, band = (12.9750, 13.0083) mm.
    let rep = compute_three_grid_gci(ThreeGridInput { h: [0.25, 0.50, 1.00], f: [12.991650, 13.031768, 13.192525175] }).unwrap();
    assert!((rep.observed_order_p - 2.00256154).abs() <= 1e-6, "p={}", rep.observed_order_p);
    assert!((rep.gci21 - 0.00128381).abs() <= 1e-6, "gci21={}", rep.gci21);
    assert!((rep.error_band.0 - 12.9750).abs() <= 1e-4, "band_lo={}", rep.error_band.0);
    assert!((rep.error_band.1 - 13.0083).abs() <= 1e-4, "band_hi={}", rep.error_band.1);
    assert!((rep.asymptotic_ratio - 1.0).abs() <= 0.01, "AR={}", rep.asymptotic_ratio);

    // Unequal refinement ratios (r32 = 1.5, r21 = 4/3) on exact f(h) = f0 + c * h^p.
    for p_exact in [1.0_f64, 2.0, 3.0] {
        let h: [f64; 3] = [1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0];
        let f0 = 100.0;
        let f = h.map(|hi| f0 + 5.0 * hi.powf(p_exact));
        let r = compute_three_grid_gci(ThreeGridInput { h, f }).unwrap();
        assert!((r.observed_order_p - p_exact).abs() <= 1e-9, "p_exact={p_exact}, got={}", r.observed_order_p);
        assert!((r.f_extrap - f0).abs() <= 1e-9);
    }

    // All 7 fail-loud GciError variants.
    assert!(matches!(compute_three_grid_gci(ThreeGridInput { h: [f64::NAN, 1.5, 2.5], f: [1.0, 2.0, 3.0] }), Err(GciError::NonFinite(_))));
    assert!(matches!(compute_three_grid_gci(ThreeGridInput { h: [1.0, 1.2, 2.0], f: [1.0, 2.0, 3.0] }), Err(GciError::RatioTooSmall(_))));
    assert!(matches!(compute_three_grid_gci(ThreeGridInput { h: [1.0, 2.0, 4.0], f: [0.0, 1.0, 4.0] }), Err(GciError::NearZeroReference(_))));
    assert!(matches!(compute_three_grid_gci(ThreeGridInput { h: [1.0, 2.0, 4.0], f: [10.0, 10.0, 11.0] }), Err(GciError::ZeroDifference(_))));
    assert!(matches!(compute_three_grid_gci(ThreeGridInput { h: [1.0, 2.0, 4.0], f: [10.0, 11.0, 10.5] }), Err(GciError::Oscillatory(_))));
    assert!(matches!(compute_three_grid_gci(ThreeGridInput { h: [1.0, 2.0, 4.0], f: [10.0, 12.0, 13.0] }), Err(GciError::Divergent(_))));
    assert!(matches!(compute_three_grid_gci(ThreeGridInput { h: [1.0, 2.0, 4.0], f: [10.0, 10.0000001, 20.0] }), Err(GciError::OrderOutOfBounds(_))));
}

#[test]
fn tier0_approach1_area_metric_asme_vv10_and_identities() {
    // ASME V&V 10.1-2012 §8.3 reference (M ~ 5.3%).
    let vv10 = approach1_area_metric(Approach1Input { w_mod: 12.99, delta_mod: 0.65, w_exp: 13.72, delta_exp: 0.41 }).unwrap();
    assert!((vv10.normalized_m - 0.0532).abs() <= 5e-4, "M={}", vv10.normalized_m);

    // Combined unequal-mean / unequal-variance analytical reference:
    // mu_m = 1, sigma_m = 1, mu_e = 0, sigma_e = 2 => A = 1.1666309 (shifted by +1 so w_exp != 0).
    let ref_case = approach1_area_metric(Approach1Input { w_mod: 2.0, delta_mod: 3.0, w_exp: 1.0, delta_exp: 6.0 }).unwrap();
    assert!((ref_case.area - 1.1666309).abs() <= 1e-5, "A={}", ref_case.area);

    // Equal-variance shift: A == |mu_m - mu_e|.
    let eq_var = approach1_area_metric(Approach1Input { w_mod: 10.5, delta_mod: 0.6, w_exp: 10.0, delta_exp: 0.6 }).unwrap();
    assert!((eq_var.area - 0.5).abs() <= 1e-12);

    // Equal-mean unequal-variance: A == sqrt(2 / PI) * |sigma_m - sigma_e|.
    let eq_mean = approach1_area_metric(Approach1Input { w_mod: 5.0, delta_mod: 3.0, w_exp: 5.0, delta_exp: 9.0 }).unwrap();
    let expected = (2.0 / PI).sqrt() * (3.0 - 1.0);
    assert!((eq_mean.area - expected).abs() <= 1e-6, "got={}, expected={expected}", eq_mean.area);

    // Symmetry in A and positive homogeneity scaling.
    let swapped = approach1_area_metric(Approach1Input { w_mod: 1.0, delta_mod: 6.0, w_exp: 2.0, delta_exp: 3.0 }).unwrap();
    assert!((swapped.area - ref_case.area).abs() <= 1e-12);
    let scaled = approach1_area_metric(Approach1Input { w_mod: 20.0, delta_mod: 30.0, w_exp: 10.0, delta_exp: 60.0 }).unwrap();
    assert!((scaled.area - 10.0 * ref_case.area).abs() <= 1e-5);
    assert!((scaled.normalized_m - ref_case.normalized_m).abs() <= 1e-6);

    // Invalid inputs rejected.
    assert!(matches!(
        approach1_area_metric(Approach1Input { w_mod: f64::NAN, delta_mod: 1.0, w_exp: 1.0, delta_exp: 1.0 }),
        Err(StatsError::InvalidInput(_))
    ));
    assert!(matches!(
        approach1_area_metric(Approach1Input { w_mod: 1.0, delta_mod: 0.0, w_exp: 1.0, delta_exp: 1.0 }),
        Err(StatsError::InvalidInput(_))
    ));
    assert!(matches!(
        approach1_area_metric(Approach1Input { w_mod: 1.0, delta_mod: 1.0, w_exp: 0.0, delta_exp: 1.0 }),
        Err(StatsError::InvalidInput(_))
    ));
}

#[test]
fn tier0_eng_to_eng_plastic_and_cmod_extractor() {
    let young = 70.0e9_f64;
    // Generic synthetic 5-decimal-rounded engineering curve: Point 0 rounds within 1e-5 of sigma_0 / E.
    let eng = [(0.00400, 280.0e6), (0.00600, 320.0e6), (0.01200, 360.0e6), (0.03000, 400.0e6)];
    let pts = eng_to_eng_plastic(young, &eng).unwrap();
    assert_eq!(pts.len(), 4);
    assert_eq!(pts[0].strain, 0.0);
    assert_eq!(pts[0].stress, 280.0e6);
    assert!((pts[1].strain - (0.006 - 320.0e6 / young)).abs() <= 1e-12);

    // Reject negative plastic strain and non-monotonic stress/strain.
    assert!(matches!(eng_to_eng_plastic(young, &[(0.004, 280.0e6), (0.004, 300.0e6)]), Err(StatsError::InvalidCurve(_))));
    assert!(matches!(eng_to_eng_plastic(young, &[(0.004, 280.0e6), (0.010, 270.0e6)]), Err(StatsError::InvalidCurve(_))));
    assert!(matches!(eng_to_eng_plastic(young, &[(0.005, 280.0e6), (0.010, 350.0e6)]), Err(StatsError::InvalidCurve(_))));

    // Synthetic StaticResult verifying CMOD = 2 * u_y(0,0,0) and quarter-symmetry 2 * |R_y|.
    let mut model = Model::default();
    model.set_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.set_node(2, [0.01, 0.0, 0.0]).unwrap();
    model.set_node(3, [0.0, 0.02, 0.0]).unwrap();
    model.set_node(4, [0.01, 0.02, 0.0]).unwrap();
    model.set_node(5, [0.0, 0.0, 0.01]).unwrap();
    model.set_node(6, [0.01, 0.0, 0.01]).unwrap();
    model.set_node(7, [0.0, 0.02, 0.01]).unwrap();
    model.set_node(8, [0.01, 0.02, 0.01]).unwrap();
    model.set_element(1, ElementKind::Hex8, vec![1, 2, 4, 3, 5, 6, 8, 7]).unwrap();
    model.add_set("sym_crack_plane", Set { nodes: vec![2, 6], ..Set::default() }).unwrap();

    let sol_traction = Warp3dSolution {
        static_result: StaticResult {
            step: "Pull".into(),
            nodes: vec![1, 2, 3, 4, 5, 6, 7, 8],
            displacement: vec![[0.0, 5.0e-5, 0.0], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]],
            rotation: vec![[0.0; 3]; 8],
            reaction: vec![[0.0, -50_000.0, 0.0]; 8],
            reaction_moment: vec![[0.0; 3]; 8],
            stress: vec![[0.0; 6]; 8],
            von_mises: vec![0.0; 8],
            elements: Vec::new(),
            shells: Vec::new(),
            beams: Vec::new(),
            reference_points: Vec::new(),
            applied_total: [0.0, 100_000.0, 0.0],
            reaction_total: [0.0, -100_000.0, 0.0],
            stats: Stats::default(),
            warnings: Vec::new(),
            table_ranges: Vec::new(),
            contacts: Vec::new(),
            temperature: None,
            nonlinear: None,
            thermal_state: None,
            plastic_strain: Vec::new(),
        },
        fracture: Vec::new(),
        step_numbers: vec![1],
        domains_truncated: false,
        step1_is_elastic: None,
        warnings: Vec::new(),
        stdout_log: String::new(),
    };
    let cmod_tr = extract_cmod_and_reaction(&model, &sol_traction, 200_000.0).unwrap();
    assert_eq!(cmod_tr.corner_node, 1);
    assert!((cmod_tr.cmod - 1.0e-4).abs() <= 1e-15);
    assert!((cmod_tr.full_plate_reaction_y - 200_000.0).abs() <= 1e-9);

    // Clamped-grip displacement BC (applied_total == 0, sum sym_crack_plane reactions).
    let mut sol_disp = sol_traction.clone();
    sol_disp.static_result.applied_total = [0.0, 0.0, 0.0];
    sol_disp.static_result.reaction_total = [0.0, 0.0, 0.0];
    let cmod_disp = extract_cmod_and_reaction(&model, &sol_disp, 200_000.0).unwrap();
    assert!((cmod_disp.full_plate_reaction_y - 200_000.0).abs() <= 1e-9);
    assert!(extract_cmod_and_reaction(&model, &sol_disp, 250_000.0).is_err());
}

#[test]
fn tier0_uniform_plate_surface_preflight_and_deck() {
    let t = 0.0254;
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

    for (k, expected_elems) in [(2usize, 1_072usize), (3, 3_618), (4, 8_576)] {
        let u = generate_uniform_crack_mesh(&params, k).unwrap();
        assert_eq!(u.mesh.elements.len(), expected_elems);
        assert!(!u.mesh.summary.curvature_clamped);
        assert!((u.mesh.summary.r_box - 0.15 * a).abs() <= 1e-15);

        let mut model = crack_mesh_to_model(&u.mesh, CrackTemplate::PlateSurface, api579a_steel_material());
        model.add_load("tension_el", Load::Pressure { set: "load_end".into(), magnitude: -SIGMA_YS_API579A }).unwrap();
        let mut el_step = Step::new("Elastic", Procedure::Static {});
        el_step.boundary_conditions.insert("crack_sym_plane".into());
        el_step.boundary_conditions.insert("crack_sym_midplane".into());
        el_step.boundary_conditions.insert("crack_fix_rigid".into());
        el_step.loads.insert("tension_el".into());
        model.add_step(el_step, None).unwrap();

        let mut nl = NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0 / 40.0,
            max_increments: 40,
            max_iterations: 25,
            ..NonlinearStatic::default()
        };
        nl.tolerances.force = 1.0e-4; // WARP3D `norm res tol` is in % -> 1e-4% = 1e-6 relative residual
        let mut s_ep = Step::new("EPFM", Procedure::NonlinearStatic(nl));
        s_ep.boundary_conditions.insert("crack_sym_plane".into());
        s_ep.boundary_conditions.insert("crack_sym_midplane".into());
        s_ep.boundary_conditions.insert("crack_fix_rigid".into());
        s_ep.loads.insert("tension_el".into());
        model.add_step(s_ep, None).unwrap();

        let crack = CrackFrontSpec {
            set: "crack_front".into(),
            normal: None,
            symmetric: Some(true),
            rings: Some(3 * k),
            ring_start: Some(1),
            interaction_integral: Some(false),
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };
        let deck_el = write_deck(&model, Some("Elastic"), Some(&crack), Preset::MKgS).unwrap();
        let deck_ep = write_deck(&model, Some("EPFM"), Some(&crack), Preset::MKgS).unwrap();
        assert!(deck_el.text.contains(&format!("q-values automatic rings 1-{}", 3 * k)));
        assert!(deck_ep.text.contains("norm res tol 1.0000e-4"));
        // Verify dummy Elastic material unused-warning suppression in tests.
        let _ = (
            E_API579A,
            NU_API579A,
            Elastic::Isotropic { young: E_API579A, poisson: NU_API579A },
            Plastic::Bilinear { yield_stress: 1.0, hardening_modulus: 1.0, hardening: fieldcraft_model::Hardening::Isotropic },
            BoundaryCondition::Symmetry { target: Target::Set("sym_midplane".into()), plane: fieldcraft_model::Symmetry::X },
            Section { set: "all".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None },
        );
    }
}
