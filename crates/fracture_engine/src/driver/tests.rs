use super::*;
use crate::snapshot::context::ElementEntry;
use fem::quadrature::Rule;
use model::ElementKind;

fn two_ring_hex8_ctx(second_young: f64) -> FractureContext {
    let mut ctx = FractureContext::default();
    for ix in 0..=2 {
        for iy in 0..=1 {
            for iz in 0..=1 {
                let id = (ix * 4 + iy * 2 + iz + 1) as u32;
                ctx.nodes.insert(id, [ix as f64, iy as f64, iz as f64]);
            }
        }
    }
    let n = |ix: u32, iy: u32, iz: u32| ix * 4 + iy * 2 + iz + 1;
    ctx.elements.insert(
        1,
        ElementEntry {
            kind: ElementKind::Hex8,
            nodes: vec![n(0, 0, 0), n(1, 0, 0), n(1, 1, 0), n(0, 1, 0), n(0, 0, 1), n(1, 0, 1), n(1, 1, 1), n(0, 1, 1)],
            rule: Rule::Hex(2),
            young: 200_000.0,
            poisson: 0.3,
        },
    );
    ctx.elements.insert(
        2,
        ElementEntry {
            kind: ElementKind::Hex8,
            nodes: vec![n(1, 0, 0), n(2, 0, 0), n(2, 1, 0), n(1, 1, 0), n(1, 0, 1), n(2, 0, 1), n(2, 1, 1), n(1, 1, 1)],
            rule: Rule::Hex(2),
            young: second_young,
            poisson: 0.3,
        },
    );
    ctx
}

#[test]
fn prepared_domain_enforces_guards() {
    let ctx_inhom = two_ring_hex8_ctx(210_000.0);
    let cfg =
        DomainConfig { front_nodes: vec![1, 2], front_order: FrontOrder::Linear, max_ring: 2, summary_ring_range: (1, 2), ..DomainConfig::default() };
    let err = PreparedDomain::new(&ctx_inhom, cfg.clone());
    assert!(matches!(err, Err(FractureError::InhomogeneousElasticDomain { elem_label: 2, .. })));

    let ctx_ok = two_ring_hex8_ctx(200_000.0);
    let mut cfg_rings = cfg.clone();
    cfg_rings.max_ring = 1;
    assert!(matches!(PreparedDomain::new(&ctx_ok, cfg_rings), Err(FractureError::InsufficientRings { requested: 1, minimum: 2 })));

    let mut cfg_fs = cfg;
    cfg_fs.kinematics = KinematicsMode::FiniteStrain;
    cfg_fs.residual = ResidualFormulation::InitialStateJ7J8 { baseline: None, omit_j7_j8_front_elems: true };
    assert!(matches!(
        PreparedDomain::new(&ctx_ok, cfg_fs),
        Err(FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::InitialStateJ7J8))
    ));

    let mut cfg_mid =
        DomainConfig { front_nodes: vec![1, 2], front_order: FrontOrder::Linear, max_ring: 2, summary_ring_range: (1, 2), ..DomainConfig::default() };
    cfg_mid.q_profile = QProfile::PointwiseStation { style: PointwiseStyle::Auto, order: FrontQOrder::Linear, include_midside_stations: true };
    assert!(matches!(PreparedDomain::new(&ctx_ok, cfg_mid), Err(FractureError::InvalidInput(_))));
}

#[test]
fn mechanical_only_and_combined_face_thermal_guards() -> Result<()> {
    use crate::snapshot::analytical::AnalyticalSnapshot;
    use crate::snapshot::baseline::InitialStateBaseline;
    use crate::snapshot::context::{CrackFaceLoad, LoadSchedule, TractionSpec};
    use fem::snapshot::GaussPointData;

    let ctx_base = two_ring_hex8_ctx(200_000.0);
    let cfg =
        DomainConfig { front_nodes: vec![1, 2], front_order: FrontOrder::Linear, max_ring: 2, summary_ring_range: (1, 2), ..DomainConfig::default() };
    let dom = PreparedDomain::new(&ctx_base, cfg.clone())?;
    let zero_gp = |xyz: [f64; 3]| GaussPointData {
        xyz_ref: xyz,
        f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        sigma: [0.0; 6],
        w_elastic_0: 1.0,
        w_plastic_0: 0.0,
        plastic_strain: 0.0,
        eps_thermal: [0.0; 6],
        eps_initial: [0.0; 6],
    };

    // 1-2: plastic_strain, w_plastic_0 still block interaction integrals
    for case in 0..2 {
        let snap = AnalyticalSnapshot::from_fields(
            &ctx_base,
            1.0,
            1,
            |xyz| {
                let mut gp = zero_gp(xyz);
                if case == 0 {
                    gp.plastic_strain = 1.0e-6;
                } else {
                    gp.w_plastic_0 = 1.0e-6;
                }
                gp
            },
            |_| [0.0; 3],
        )?;
        let err = dom.evaluate_interaction(&snap, StepMetadata { step_index: 0 });
        assert!(matches!(err, Err(FractureError::MechanicalOnlyViolation(_))));
        let res = dom.evaluate_all(&snap, StepMetadata { step_index: 0 })?;
        assert!(matches!(res.stations[0].interaction, InteractionOutcome::Inapplicable(_)));
    }

    // 3: eps_thermal allowed when include_j_therm == true; fails fast with InvalidInput when false
    let snap_therm = AnalyticalSnapshot::from_fields(
        &ctx_base,
        1.0,
        1,
        |xyz| {
            let mut gp = zero_gp(xyz);
            gp.eps_thermal[0] = 1.0e-6;
            gp
        },
        |_| [0.0; 3],
    )?;
    let res_th = dom.evaluate_all(&snap_therm, StepMetadata { step_index: 0 })?;
    assert!(matches!(res_th.stations[0].interaction, InteractionOutcome::Computed(_)));
    let mut cfg_no_th = cfg.clone();
    cfg_no_th.include_j_therm = false;
    let dom_no_th = PreparedDomain::new(&ctx_base, cfg_no_th)?;
    assert!(matches!(dom_no_th.evaluate_interaction(&snap_therm, StepMetadata { step_index: 0 }), Err(FractureError::InvalidInput(_))));
    assert!(matches!(dom_no_th.evaluate_all(&snap_therm, StepMetadata { step_index: 0 }), Err(FractureError::InvalidInput(_))));

    // 4: eps_initial fails fast under ResidualFormulation::None; succeeds under EigenstrainGradient { include_j_init: true }
    let snap_init = AnalyticalSnapshot::from_fields(
        &ctx_base,
        1.0,
        1,
        |xyz| {
            let mut gp = zero_gp(xyz);
            gp.eps_initial[0] = 1.0e-6;
            gp
        },
        |_| [0.0; 3],
    )?;
    assert!(matches!(dom.evaluate_interaction(&snap_init, StepMetadata { step_index: 0 }), Err(FractureError::InvalidInput(_))));
    assert!(matches!(dom.evaluate_all(&snap_init, StepMetadata { step_index: 0 }), Err(FractureError::InvalidInput(_))));
    let mut cfg_init_grad = cfg.clone();
    cfg_init_grad.residual = ResidualFormulation::EigenstrainGradient { include_j_init: true };
    let dom_init_grad = PreparedDomain::new(&ctx_base, cfg_init_grad)?;
    let res_init_grad = dom_init_grad.evaluate_all(&snap_init, StepMetadata { step_index: 0 })?;
    assert!(matches!(res_init_grad.stations[0].interaction, InteractionOutcome::Computed(_)));

    // 5: initial_stress_active
    let mut ctx_init = ctx_base.clone();
    ctx_init.initial_stress_active = true;
    let dom_init = PreparedDomain::new(&ctx_init, cfg.clone())?;
    let snap_clean = AnalyticalSnapshot::from_fields(&ctx_init, 1.0, 1, zero_gp, |_| [0.0; 3])?;
    let err_init = dom_init.evaluate_interaction(&snap_clean, StepMetadata { step_index: 0 });
    assert!(matches!(
        err_init,
        Err(FractureError::MechanicalOnlyViolation(ref diag))
            if !diag.blocking_reasons().is_empty()
                && diag.blocking_reasons() == vec![crate::error::MechanicalOnlyReason::InitialStress]
    ));
    let res_init = dom_init.evaluate_all(&snap_clean, StepMetadata { step_index: 0 })?;
    assert!(matches!(
        res_init.stations[0].interaction,
        InteractionOutcome::Inapplicable(ref diag)
            if !diag.blocking_reasons().is_empty()
                && diag.blocking_reasons() == vec![crate::error::MechanicalOnlyReason::InitialStress]
    ));

    // 6: InitialStateBaseline present
    let baseline = InitialStateBaseline::capture(&ctx_base, &[1, 2], &snap_clean)?;
    let mut cfg_base = cfg.clone();
    cfg_base.residual = ResidualFormulation::InitialStateJ7J8 { baseline: Some(baseline), omit_j7_j8_front_elems: true };
    let dom_b = PreparedDomain::new(&ctx_base, cfg_base)?;
    assert!(matches!(dom_b.evaluate_interaction(&snap_clean, StepMetadata { step_index: 0 }), Err(FractureError::MechanicalOnlyViolation(_))));

    // Combined small-strain crack-face traction + thermal strain is permitted in both evaluate_j and evaluate_interaction
    let mut ctx_cf = ctx_base.clone();
    ctx_cf.crack_faces.push(CrackFaceLoad {
        elem_label: 1,
        face_idx: 2,
        traction: TractionSpec::UniformPressure(10.0),
        schedule: LoadSchedule::GlobalLoadFactor,
        kinematics: crate::FaceLoadKinematics::ReferenceDead,
    });
    let dom_cf = PreparedDomain::new(&ctx_cf, cfg.clone())?;
    let snap_th = AnalyticalSnapshot::from_fields(
        &ctx_cf,
        1.0,
        1,
        |xyz| {
            let mut gp = zero_gp(xyz);
            gp.eps_thermal[0] = 1.0e-5;
            gp
        },
        |_| [0.0; 3],
    )?;
    assert!(dom_cf.evaluate_j(&snap_th, StepMetadata { step_index: 0 }).is_ok());
    let cf_int = dom_cf.evaluate_interaction(&snap_th, StepMetadata { step_index: 0 })?;
    assert!(matches!(
        cf_int.stations[0].interaction,
        InteractionOutcome::Computed(ref r) if r.rings.iter().all(|ring| ring.i_face.is_some())
    ));

    // FiniteStrain evaluate_j succeeds on clean snapshot; evaluate_interaction rejects;
    // evaluate_all degrades interaction to Inapplicable(finite_strain_active: true).
    let mut cfg_fs = cfg;
    cfg_fs.kinematics = KinematicsMode::FiniteStrain;
    let dom_fs = PreparedDomain::new(&ctx_base, cfg_fs)?;
    assert!(dom_fs.evaluate_j(&snap_clean, StepMetadata { step_index: 0 }).is_ok());
    assert!(matches!(
        dom_fs.evaluate_interaction(&snap_clean, StepMetadata { step_index: 0 }),
        Err(FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::InteractionIntegral))
    ));
    let fs_all = dom_fs.evaluate_all(&snap_clean, StepMetadata { step_index: 0 })?;
    assert!(fs_all.stations.iter().all(|s| matches!(
        &s.interaction,
        InteractionOutcome::Inapplicable(diag) if diag.finite_strain_active
    )));

    Ok(())
}

#[test]
fn j6_toggles_and_initial_state_j7_j8_gate() -> Result<()> {
    use crate::snapshot::analytical::AnalyticalSnapshot;
    use fem::snapshot::GaussPointData;

    let ctx = two_ring_hex8_ctx(200_000.0);
    let cfg_base =
        DomainConfig { front_nodes: vec![1, 2], front_order: FrontOrder::Linear, max_ring: 2, summary_ring_range: (1, 2), ..DomainConfig::default() };

    let snap = AnalyticalSnapshot::from_fields(
        &ctx,
        1.0,
        1,
        |xyz| GaussPointData {
            xyz_ref: xyz,
            f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sigma: [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            w_elastic_0: 0.025,
            w_plastic_0: 0.0,
            plastic_strain: 0.0,
            eps_thermal: [1.0e-3 * xyz[0], 0.0, 0.0, 0.0, 0.0, 0.0],
            eps_initial: [2.0e-3 * xyz[0], 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        |_| [0.0; 3],
    )?;

    // InitialStateJ7J8 rejects nonzero eps_initial
    let mut cfg_j78 = cfg_base.clone();
    cfg_j78.residual = ResidualFormulation::InitialStateJ7J8 { baseline: None, omit_j7_j8_front_elems: true };
    let dom_j78 = PreparedDomain::new(&ctx, cfg_j78.clone())?;
    assert!(matches!(dom_j78.evaluate_j(&snap, StepMetadata { step_index: 0 }), Err(FractureError::InvalidInput(_))));

    // InitialStateJ7J8 with eps_initial == 0: disables explicit J6, respects omit_j7_j8_front_elems,
    // and enforces InvalidBaselineIncrement on baseline capture.
    let snap_no_eig = AnalyticalSnapshot::from_fields(
        &ctx,
        1.0,
        1,
        |xyz| GaussPointData {
            xyz_ref: xyz,
            f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sigma: [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            w_elastic_0: 0.025 + 0.01 * xyz[0],
            w_plastic_0: 0.005 * xyz[0],
            plastic_strain: 0.0,
            eps_thermal: [1.0e-3 * xyz[0], 0.0, 0.0, 0.0, 0.0, 0.0],
            eps_initial: [0.0; 6],
        },
        |xyz| [1.0e-3 * xyz[0], 0.0, 0.0],
    )?;
    let res_omit = dom_j78.evaluate_j(&snap_no_eig, StepMetadata { step_index: 0 })?;
    assert_eq!(res_omit.stations[0].rings[0].j_therm, 0.0);
    assert_eq!(res_omit.stations[0].rings[0].j_init_or_j7_j8, 0.0);
    assert!(res_omit.stations[0].rings[1].j_init_or_j7_j8.abs() > 1.0e-4);

    let dom_incl = dom_j78.with_residual(ResidualFormulation::InitialStateJ7J8 { baseline: None, omit_j7_j8_front_elems: false })?;
    let res_incl = dom_incl.evaluate_j(&snap_no_eig, StepMetadata { step_index: 0 })?;
    assert!(res_incl.stations[0].rings[0].j_init_or_j7_j8.abs() > 1.0e-4);

    let baseline = dom_j78.capture_baseline(&snap_no_eig)?;
    let dom_b = dom_j78.with_residual(ResidualFormulation::InitialStateJ7J8 { baseline: Some(baseline), omit_j7_j8_front_elems: true })?;
    assert!(matches!(
        dom_b.evaluate_j(&snap_no_eig, StepMetadata { step_index: 0 }),
        Err(FractureError::InvalidBaselineIncrement { baseline_increment: 1, snapshot_increment: 1 })
    ));
    let snap_later = AnalyticalSnapshot::from_fields(
        &ctx,
        2.0,
        2,
        |xyz| GaussPointData {
            xyz_ref: xyz,
            f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sigma: [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            w_elastic_0: 0.025 + 0.01 * xyz[0],
            w_plastic_0: 0.008 * xyz[0],
            plastic_strain: 0.0,
            eps_thermal: [0.0; 6],
            eps_initial: [0.0; 6],
        },
        |xyz| [1.0e-3 * xyz[0], 0.0, 0.0],
    )?;
    let res_later = dom_b.evaluate_j(&snap_later, StepMetadata { step_index: 1 })?;
    assert!(res_later.stations[0].rings[1].j_init_or_j7_j8.abs() > 1.0e-4);

    // Both toggles ON under EigenstrainGradient
    let mut cfg_on = cfg_base.clone();
    cfg_on.include_j_therm = true;
    cfg_on.residual = ResidualFormulation::EigenstrainGradient { include_j_init: true };
    let dom_on = PreparedDomain::new(&ctx, cfg_on)?;
    let res_on = dom_on.evaluate_j(&snap, StepMetadata { step_index: 0 })?;
    let r_on = &res_on.stations[0].rings[1];
    assert!(r_on.j_therm.abs() > 1.0e-3);
    assert!(r_on.j_init_or_j7_j8.abs() > 1.0e-3);
    assert!((r_on.j_total - (r_on.j_mech + r_on.j_therm + r_on.j_init_or_j7_j8 + r_on.j_face)).abs() < 1.0e-12);

    // Thermal OFF, Init ON
    let mut cfg_no_th = cfg_base.clone();
    cfg_no_th.include_j_therm = false;
    cfg_no_th.residual = ResidualFormulation::EigenstrainGradient { include_j_init: true };
    let res_no_th = PreparedDomain::new(&ctx, cfg_no_th)?.evaluate_j(&snap, StepMetadata { step_index: 0 })?;
    assert_eq!(res_no_th.stations[0].rings[1].j_therm, 0.0);
    assert_eq!(res_no_th.stations[0].rings[1].j_init_or_j7_j8, r_on.j_init_or_j7_j8);

    // Thermal ON, Init OFF (via ResidualFormulation::None)
    let mut cfg_no_init = cfg_base;
    cfg_no_init.include_j_therm = true;
    cfg_no_init.residual = ResidualFormulation::None;
    let res_no_init = PreparedDomain::new(&ctx, cfg_no_init)?.evaluate_j(&snap, StepMetadata { step_index: 0 })?;
    assert_eq!(res_no_init.stations[0].rings[1].j_therm, r_on.j_therm);
    assert_eq!(res_no_init.stations[0].rings[1].j_init_or_j7_j8, 0.0);

    Ok(())
}

#[test]
fn unconstrained_uniform_thermal_expansion_yields_zero_k_and_t() -> Result<()> {
    use crate::snapshot::analytical::AnalyticalSnapshot;
    use fem::snapshot::GaussPointData;

    // Minimal 2-ring symmetric half-space around crack tip (x=0, y=0):
    // x in [-2, -1, 0, 1, 2], y in [0, 1, 2], z in [0, 1] (4x2x1 = 8 Hex8 elements).
    let mut sym_ctx = FractureContext::default();
    let node_id = |ix: u32, iy: u32, iz: u32| ix * 6 + iy * 2 + iz + 1;
    for ix in 0..=4_u32 {
        for iy in 0..=2_u32 {
            for iz in 0..=1_u32 {
                sym_ctx.nodes.insert(node_id(ix, iy, iz), [ix as f64 - 2.0, iy as f64, iz as f64]);
            }
        }
    }
    let mut elem_id = 1_u32;
    for ix in 0..4_u32 {
        for iy in 0..2_u32 {
            sym_ctx.elements.insert(
                elem_id,
                ElementEntry {
                    kind: ElementKind::Hex8,
                    nodes: vec![
                        node_id(ix, iy, 0),
                        node_id(ix + 1, iy, 0),
                        node_id(ix + 1, iy + 1, 0),
                        node_id(ix, iy + 1, 0),
                        node_id(ix, iy, 1),
                        node_id(ix + 1, iy, 1),
                        node_id(ix + 1, iy + 1, 1),
                        node_id(ix, iy + 1, 1),
                    ],
                    rule: Rule::Hex(2),
                    young: 200_000.0,
                    poisson: 0.3,
                },
            );
            elem_id += 1;
        }
    }

    let eps_th = 1.2e-3;
    let snap = AnalyticalSnapshot::from_fields(
        &sym_ctx,
        1.0,
        1,
        |xyz| GaussPointData {
            xyz_ref: xyz,
            f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sigma: [0.0; 6],
            w_elastic_0: 0.0,
            w_plastic_0: 0.0,
            plastic_strain: 0.0,
            eps_thermal: [eps_th, eps_th, eps_th, 0.0, 0.0, 0.0],
            eps_initial: [0.0; 6],
        },
        |xyz| [eps_th * xyz[0], eps_th * xyz[1], eps_th * xyz[2]],
    )?;

    for constraint in [PlaneConstraint::PlaneStrain, PlaneConstraint::PlaneStress] {
        let cfg = DomainConfig {
            front_nodes: vec![node_id(2, 0, 0), node_id(2, 0, 1)],
            front_order: FrontOrder::Linear,
            max_ring: 2,
            summary_ring_range: (2, 2),
            symmetry: SymmetryPlane::CrackPlaneX2,
            plane_constraint: constraint,
            ..DomainConfig::default()
        };
        let dom = PreparedDomain::new(&sym_ctx, cfg)?;
        let res = dom.evaluate_all(&snap, StepMetadata { step_index: 0 })?;
        for st in &res.stations {
            assert!((st.e33 - eps_th).abs() < 1.0e-12);
            let InteractionOutcome::Computed(ref int_res) = st.interaction else {
                return Err(FractureError::InvalidInput("expected InteractionOutcome::Computed".to_string()));
            };
            // Without FrontEigenstrain subtraction, T_11 = T_33 ~ 342.9; with it, residual is
            // purely coarse Hex(2) quadrature of the O(r^-1/2)/O(r^-1) aux fields (< 0.2% of E*eps_th).
            assert!(int_res.k_i.abs() < 0.5, "k_i={}", int_res.k_i);
            assert!(int_res.k_ii.abs() < 0.5, "k_ii={}", int_res.k_ii);
            assert!(int_res.k_iii.abs() < 0.5, "k_iii={}", int_res.k_iii);
            assert!(int_res.t_11.abs() < 0.5, "t_11={}", int_res.t_11);
            assert!(int_res.t_33.abs() < 0.5, "t_33={}", int_res.t_33);
        }
    }

    // Non-uniform thermal strain gradient populates i_mech/i_therm/i_init/i_face on rings.
    let ctx = two_ring_hex8_ctx(200_000.0);
    let snap_grad = AnalyticalSnapshot::from_fields(
        &ctx,
        1.0,
        1,
        |xyz| {
            let e = eps_th * (1.0 + xyz[0]);
            GaussPointData {
                xyz_ref: xyz,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: [0.0; 6],
                w_elastic_0: 0.0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [e, e, e, 0.0, 0.0, 0.0],
                eps_initial: [0.0; 6],
            }
        },
        |_| [0.0; 3],
    )?;
    let cfg_grad =
        DomainConfig { front_nodes: vec![1, 2], front_order: FrontOrder::Linear, max_ring: 2, summary_ring_range: (1, 2), ..DomainConfig::default() };
    let dom_grad = PreparedDomain::new(&ctx, cfg_grad)?;
    let res_grad = dom_grad.evaluate_interaction(&snap_grad, StepMetadata { step_index: 0 })?;
    let InteractionOutcome::Computed(ref int_grad) = res_grad.stations[0].interaction else {
        return Err(FractureError::InvalidInput("expected InteractionOutcome::Computed".to_string()));
    };
    assert!(int_grad.rings.iter().any(|r| { r.i_therm.is_some_and(|v| v.iter().any(|&x| x.abs() > 1.0e-12)) }));

    Ok(())
}

#[test]
fn pointwise_quadratic_tangent_override_keys_by_station_index() -> Result<()> {
    // 2-element Hex8 strip along x in [0, 2], y in [0, 1], z in [0, 1] with FrontOrder::Quadratic
    // front [1, 3, 2] (front_idx = 0, 1, 2 -> corner stations c_pos = 0 -> front_idx 0, c_pos = 1 -> front_idx 2).
    let mut ctx = FractureContext::default();
    for ix in 0..=2 {
        for iy in 0..=1 {
            for iz in 0..=1 {
                let id = (ix * 4 + iy * 2 + iz + 1) as u32;
                ctx.nodes.insert(id, [ix as f64, iy as f64, iz as f64]);
            }
        }
    }
    let n = |ix: u32, iy: u32, iz: u32| ix * 4 + iy * 2 + iz + 1;
    // Extra midside node along the crack front at (0, 0, 0.5) so FrontOrder::Quadratic has 3 front nodes.
    ctx.nodes.insert(100, [0.0, 0.0, 0.5]);
    ctx.elements.insert(
        1,
        ElementEntry {
            kind: ElementKind::Hex8,
            nodes: vec![n(0, 0, 0), n(1, 0, 0), n(1, 1, 0), n(0, 1, 0), n(0, 0, 1), n(1, 0, 1), n(1, 1, 1), n(0, 1, 1)],
            rule: Rule::Hex(2),
            young: 200_000.0,
            poisson: 0.3,
        },
    );
    ctx.elements.insert(
        2,
        ElementEntry {
            kind: ElementKind::Hex8,
            nodes: vec![n(1, 0, 0), n(2, 0, 0), n(2, 1, 0), n(1, 1, 0), n(1, 0, 1), n(2, 0, 1), n(2, 1, 1), n(1, 1, 1)],
            rule: Rule::Hex(2),
            young: 200_000.0,
            poisson: 0.3,
        },
    );

    let custom_t = [0.3, 0.0, 0.9539392014169457];
    let mut overrides = BTreeMap::new();
    overrides.insert(1_usize, custom_t);

    let cfg = DomainConfig {
        front_nodes: vec![n(0, 0, 0), 100, n(0, 0, 1)],
        front_order: FrontOrder::Quadratic,
        q_profile: QProfile::PointwiseStation { style: PointwiseStyle::Auto, order: FrontQOrder::Linear, include_midside_stations: false },
        tangent_override: Some(overrides),
        max_ring: 2,
        summary_ring_range: (1, 2),
        ..DomainConfig::default()
    };

    let dom = PreparedDomain::new(&ctx, cfg.clone())?;
    assert_eq!(dom.stations.len(), 2);
    assert_eq!(dom.stations[0].station_index, 0);
    assert_eq!(dom.stations[1].station_index, 1);

    // Station 0 keeps geometric tangent +Z
    assert!((dom.stations[0].triad.axes[2][2] - 1.0).abs() < 1e-12);
    // Station 1 (front_idx = 2) picks up tangent_override keyed by station_index = 1
    assert!((dom.stations[1].triad.axes[2][0] - custom_t[0]).abs() < 1e-12);
    assert!((dom.stations[1].triad.axes[2][2] - custom_t[2]).abs() < 1e-12);

    // Zero override on station 1 must fail fast with DegenerateFront
    let mut bad_cfg = cfg;
    bad_cfg.tangent_override = Some(BTreeMap::from([(1_usize, [0.0, 0.0, 0.0])]));
    assert!(matches!(PreparedDomain::new(&ctx, bad_cfg), Err(FractureError::DegenerateFront(_))));

    Ok(())
}
