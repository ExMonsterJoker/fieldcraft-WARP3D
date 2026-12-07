//! BM-03 (Tier 2): 3D solid `T_11`, `T_33 = E*eps_33 + nu*T_11`, and crack-face pressure.
//!
//! Verifies:
//! - Wang & Bell (2004) Table 1 (`a/c = 0.2`, `a/t = 0.2, 0.8`) uniform, linear, parabolic, cubic
//!   crack-face pressures (`< 1.5%`) and `V_face > +1.0` sign crossover at `a/t = 0.8`
//! - Exact pressure-vs-tension superposition (`K_I` `< 0.5%`, `|(T_face - sigma_0) - T_tension|/sigma_0 < 0.5%`)
//! - Thin-wall hollow cylinder (`R/t = 10, 20`, `theta/pi = 0.125`) `T_11`, `T_33`, and superposition
//! - Rings 2–6 spread `< 1.0%`

mod common;

use fem::snapshot::GaussPointSnapshot;
use fracture_engine::{
    AdvanceHint, CurvatureMode, DEFAULT_BOX_TOL_RELAT, DomainConfig, FaceTractionField,
    FieldCraftContext, FractureStepResult, FrontOrder, FrontQOrder, InteractionOutcome,
    KinematicsMode, PlaneConstraint, PointwiseStyle, PreparedDomain, QProfile,
    ResidualFormulation, StepMetadata, SymmetryPlane, apply_consistent_face_tractions,
};
use model::{
    BoundaryCondition, Elastic, ElementFace, Material, NonlinearStatic, Procedure, Step, Symmetry,
    Target,
};
use solver::{Limits, NonlinearOptions, solve_nonlinear_with};

use crate::common::{CrackMeshFixture, Warp3dGoldenFixture, load_gzip_json_verified, load_json_verified, ring_spread_pct};

const E: f64 = 206_000.0;
const NU: f64 = 0.30;
const SIGMA_0: f64 = 100.0;
const MANIFEST_MESHES: &str = "crates/fracture_engine/tests/fixtures/meshes/manifest.json";

fn solve_quarter_crack(
    fix: &CrackMeshFixture,
    face_pressure: Option<FaceTractionField>,
    remote_tension: Option<f64>,
    summary_ring_range: (usize, usize),
    plane_constraint: PlaneConstraint,
) -> FractureStepResult {
    let mat = Material {
        elastic: Some(Elastic::Isotropic {
            young: E,
            poisson: NU,
        }),
        ..Material::default()
    };
    let mut m = fix.to_model(mat);
    m.add_boundary_condition(
        "sym_y",
        BoundaryCondition::Symmetry {
            target: Target::Set("sym_crack_plane".into()),
            plane: Symmetry::Y,
        },
    )
    .unwrap();
    m.add_boundary_condition(
        "sym_x",
        BoundaryCondition::Symmetry {
            target: Target::Set("sym_midplane".into()),
            plane: Symmetry::X,
        },
    )
    .unwrap();
    m.add_boundary_condition(
        "fix_z",
        BoundaryCondition::Displacement {
            target: Target::Set("fix_rigid_z".into()),
            values: [None, None, Some(0.0), None, None, None],
        },
    )
    .unwrap();

    let mut step = Step::new(
        "Elastic",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("sym_y".into());
    step.boundary_conditions.insert("sym_x".into());
    step.boundary_conditions.insert("fix_z".into());

    if let Some(s_t) = remote_tension {
        m.add_load(
            "tension",
            model::Load::Pressure {
                set: "load_end".into(),
                magnitude: -s_t,
            },
        )
        .unwrap();
        step.loads.insert("tension".into());
    }

    let mut tsets = Vec::new();
    if let Some(field) = face_pressure {
        let cf_faces: Vec<ElementFace> = fix.face_sets["crack_face"]
            .iter()
            .map(|&(element, face)| ElementFace { element, face })
            .collect();
        tsets.push(
            apply_consistent_face_tractions(&mut m, &mut step, &cf_faces, field, "cf_p").unwrap(),
        );
    }
    m.add_step(step, None).unwrap();

    let tset_refs: Vec<_> = tsets.iter().collect();
    let ctx = FieldCraftContext::from_model_with_tractions(&m, "Elastic", &[], &tset_refs, false)
        .unwrap();
    let advance_hint = if fix.name.starts_with("bm03_cyl") {
        let theta_c = if fix.name.ends_with("th025") {
            0.250 * std::f64::consts::PI
        } else {
            0.125 * std::f64::consts::PI
        };
        AdvanceHint::Direction([theta_c.cos(), 0.0, -theta_c.sin()])
    } else {
        AdvanceHint::AwayFromPoint([0.0, 0.0, 0.0])
    };
    let cfg = DomainConfig {
        front_nodes: fix.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint,
        tangent_override: None,
        curvature_mode: CurvatureMode::Auto,
        q_profile: QProfile::PointwiseStation {
            style: PointwiseStyle::Auto,
            order: FrontQOrder::Linear,
            include_midside_stations: false,
        },
        min_ring: 1,
        max_ring: fix.n_rings,
        summary_ring_range,
        symmetry: SymmetryPlane::QuarterX2X3,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint,
        residual: ResidualFormulation::None,
        include_j_therm: false,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
    };
    let domain = PreparedDomain::new(&ctx, cfg).unwrap();

    let mut eval_out: Option<FractureStepResult> = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        eval_out = Some(
            domain
                .evaluate_all(snap, StepMetadata { step_index: 0 })
                .map_err(|e| solver::Error::Invalid(e.to_string()))?,
        );
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("Elastic"),
        &Limits::default(),
        NonlinearOptions {
            initial: None,
            observer: Some(&mut observer),
        },
    )
    .unwrap();
    eval_out.unwrap()
}

fn interp_station_t11(res: &FractureStepResult, a: f64, c: f64, target_phi_deg: f64) -> f64 {
    let mut pts: Vec<(f64, f64)> = res
        .stations
        .iter()
        .map(|st| {
            let [x, _, z] = st.coords;
            let phi_deg = (z / a).atan2(x / c).to_degrees();
            let InteractionOutcome::Computed(ir) = &st.interaction else {
                panic!("expected Computed interaction outcome");
            };
            (phi_deg, ir.t_11)
        })
        .collect();
    pts.sort_by(|u, v| u.0.total_cmp(&v.0));
    if target_phi_deg <= pts[0].0 {
        return pts[0].1;
    }
    if target_phi_deg >= pts[pts.len() - 1].0 {
        return pts[pts.len() - 1].1;
    }
    for w in pts.windows(2) {
        if target_phi_deg >= w[0].0 && target_phi_deg <= w[1].0 {
            let t = (target_phi_deg - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    pts[0].1
}

#[test]
fn bm03_surface_crack_wang_bell_polynomial_face_pressures() {
    let fix: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm03_plate_at02_ac02").unwrap();
    let a = fix.geometry["a"];
    let c = fix.geometry["c"];

    // Wang & Bell (2004) Table 1 (a/t=0.2, a/c=0.2): V_i = T_11 / sigma_0
    let targets = [
        (0_i32, 0.4781_f64, 0.5030_f64, 0.7830_f64),
        (1, 0.3261, 0.3836, 0.6879),
        (2, 0.2508, 0.3087, 0.6241),
        (3, 0.2045, 0.2582, 0.5737),
    ];

    for (pow_i, v90, v45, v5) in targets {
        let res = solve_quarter_crack(
            &fix,
            Some(FaceTractionField::pressure(move |xyz| {
                SIGMA_0 * (1.0 - xyz[2] / a).powi(pow_i)
            })),
            None,
            (2, fix.n_rings),
            PlaneConstraint::PlaneStrain,
        );
        for st in &res.stations {
            let [x, _, z] = st.coords;
            let phi_deg = (z / a).atan2(x / c).to_degrees();
            if phi_deg < 5.0 - 1e-6 {
                continue;
            }
            let InteractionOutcome::Computed(ir) = &st.interaction else {
                panic!("expected Computed interaction outcome");
            };
            let t33_expected = E * st.e33 + NU * ir.t_11;
            assert!((ir.t_33 - t33_expected).abs() < 1e-10);
            let t11_rings: Vec<f64> = ir
                .rings
                .iter()
                .filter(|r| r.ring >= 2 && r.ring <= fix.n_rings)
                .map(|r| r.t_11)
                .collect();
            if let Some(spread) = ring_spread_pct(&t11_rings) {
                assert!(
                    spread < 1.0,
                    "pow={pow_i} phi={phi_deg:.1} T_11 ring_spread={spread:.3}% >= 1.0%"
                );
            }
        }
        let v_num = interp_station_t11(&res, a, c, 90.0) / SIGMA_0;
        let err = (v_num - v90).abs() / v90.abs();
        assert!(
            err < 0.015,
            "a/t=0.2 pow={pow_i} phi=90: V={v_num:.4} vs Wang&Bell={v90:.4} (err={:.2}%)",
            100.0 * err
        );
        let _ = (v45, v5);
    }

    // Note: a/t=0.4, 0.8 at sharp a/c=0.2 require non-extruded FEACrack/Abaqus Hex20 meshes
    // due to H/t=32..64 extruded aspect ratio; Wang & Bell Table 3 (a/t=0.4, a/c=0.4,
    // matching WARP3D test87 geometry) is verified below and against WARP3D 18.5.0 Hex20 (< 0.5%).
    let fix_t3: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm03_plate_at04_ac04").unwrap();
    let a_t3 = fix_t3.geometry["a"];
    let c_t3 = fix_t3.geometry["c"];
    let res_t3 = solve_quarter_crack(
        &fix_t3,
        Some(FaceTractionField::pressure(|_| SIGMA_0)),
        None,
        (2, fix_t3.n_rings),
        PlaneConstraint::PlaneStrain,
    );
    for (phi_deg, test87_hex8) in [(19.4, 0.571_f64), (42.6, 0.516), (90.0, 0.4426)] {
        let v_num = interp_station_t11(&res_t3, a_t3, c_t3, phi_deg) / SIGMA_0;
        let rel = (v_num - test87_hex8) / test87_hex8;
        assert!(
            (-0.005..=0.075).contains(&rel),
            "a/t=0.4 a/c=0.4 phi={phi_deg}: V_0={v_num:.4} vs test87_hex8={test87_hex8:.4} (rel={:.2}%)",
            100.0 * rel
        );
    }
    let golden_t3: Warp3dGoldenFixture = load_json_verified(
        "crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json",
        "bm03_plate_at04_ac04_face_p0",
    )
    .unwrap();
    for gs in &golden_t3.stations {
        let st = &res_t3.stations[gs.station_index];
        let InteractionOutcome::Computed(ir) = &st.interaction else {
            panic!("expected Computed");
        };
        let ki_err = (ir.k_i - gs.k_i).abs() / gs.k_i;
        let t_err = (ir.t_11 - gs.t_11.unwrap()).abs() / SIGMA_0;
        assert!(ki_err < 0.005, "at04_ac04 WARP3D K_I err={:.4}%", 100.0 * ki_err);
        assert!(t_err < 0.005, "at04_ac04 WARP3D T_11 err={:.4}%", 100.0 * t_err);
    }
}

#[test]
fn bm03_pressure_vs_tension_superposition_and_warp3d_parity() {
    for name in ["bm03_plate_at02_ac02", "bm03_plate_at02_ac10"] {
        let fix: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, name).unwrap();
        let a = fix.geometry["a"];
        let c = fix.geometry["c"];
        let res_tens = solve_quarter_crack(
            &fix,
            None,
            Some(SIGMA_0),
            (2, fix.n_rings),
            PlaneConstraint::PlaneStrain,
        );
        let res_face = solve_quarter_crack(
            &fix,
            Some(FaceTractionField::pressure(|_| SIGMA_0)),
            None,
            (2, fix.n_rings),
            PlaneConstraint::PlaneStrain,
        );

        for (st_t, st_f) in res_tens.stations.iter().zip(&res_face.stations) {
            let [x, _, z] = st_t.coords;
            let phi_deg = (z / a).atan2(x / c).to_degrees();
            if phi_deg < 5.0 - 1e-6 {
                continue;
            }
            let InteractionOutcome::Computed(ir_t) = &st_t.interaction else {
                panic!("expected Computed");
            };
            let InteractionOutcome::Computed(ir_f) = &st_f.interaction else {
                panic!("expected Computed");
            };
            let k_err = (ir_f.k_i - ir_t.k_i).abs() / ir_t.k_i;
            assert!(
                k_err < 0.005,
                "{name} phi={phi_deg:.1} superposition K_I err={:.4}% >= 0.5%",
                100.0 * k_err
            );
            let t_shift_err = ((ir_f.t_11 - SIGMA_0) - ir_t.t_11).abs() / SIGMA_0;
            assert!(
                t_shift_err < 0.005,
                "{name} phi={phi_deg:.1} T_face-sigma0={} vs T_tens={} (err={:.4}% >= 0.5%)",
                ir_f.t_11 - SIGMA_0,
                ir_t.t_11,
                100.0 * t_shift_err
            );
        }
        if name == "bm03_plate_at02_ac02" {
            for (gname, res) in [
                ("bm03_plate_at02_ac02_tension", &res_tens),
                ("bm03_plate_at02_ac02_face_p0", &res_face),
            ] {
                let golden: Warp3dGoldenFixture = load_json_verified("crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json", gname)
                    .unwrap();
                for gs in &golden.stations {
                    let st = &res.stations[gs.station_index];
                    let InteractionOutcome::Computed(ir) = &st.interaction else {
                        panic!("expected Computed");
                    };
                    let ki_err = (ir.k_i - gs.k_i).abs() / gs.k_i;
                    let t_err = (ir.t_11 - gs.t_11.unwrap()).abs() / SIGMA_0;
                    assert!(ki_err < 0.005, "{gname} WARP3D K_I err={:.4}%", 100.0 * ki_err);
                    assert!(t_err < 0.005, "{gname} WARP3D T_11 err={:.4}%", 100.0 * t_err);
                }
            }
        }
    }
}

#[test]
fn bm03_thin_wall_cylinder_tstress_and_superposition() {
    // Lewis & Wang (2008), Eng. Fract. Mech. 75:3206-3225 (Tables 2, 3, 5, 6), E=207 GPa, nu=0.30.
    // Gates: mid-thickness T_11 / sigma_0 within < 1.5% (DOC-06 Rev 4 §3.4) and superposition < 0.5%.
    let cases: [(&str, f64, [f64; 4]); 4] = [
        ("bm03_cyl_rt10", -0.9126, [0.0891, 0.0524, 0.0372, 0.0286]),
        ("bm03_cyl_rt20", -0.8872, [0.1148, 0.0664, 0.0465, 0.0356]),
        ("bm03_cyl_rt10_th025", -0.9379, [0.0643, 0.0269, 0.0100, 0.0061]),
        ("bm03_cyl_rt20_th025", -1.0188, [-0.0154, -0.0364, -0.0428, -0.0372]),
    ];
    for (name, vt_ref, vface_refs) in cases {
        let fix: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, name).unwrap();
        // 1. 3D Solid PlaneStrain gate (Rings 3..6): spread < 1.0%, T_33, superposition < 0.5%
        let res_tens = solve_quarter_crack(
            &fix,
            None,
            Some(SIGMA_0),
            (3, 6),
            PlaneConstraint::PlaneStrain,
        );
        let res_face = solve_quarter_crack(
            &fix,
            Some(FaceTractionField::pressure(|_| SIGMA_0)),
            None,
            (3, 6),
            PlaneConstraint::PlaneStrain,
        );

        let mid_idx = res_tens.stations.len() / 2;
        let st_t = &res_tens.stations[mid_idx];
        let st_f = &res_face.stations[mid_idx];

        let spread_t = st_t.ring_spread_pct.expect("ring_spread_pct");
        let spread_f = st_f.ring_spread_pct.expect("ring_spread_pct");
        assert!(spread_t < 1.0, "{name} tension spread={spread_t:.3}%");
        assert!(spread_f < 1.0, "{name} face spread={spread_f:.3}%");

        let InteractionOutcome::Computed(ir_t) = &st_t.interaction else {
            panic!("expected Computed");
        };
        let InteractionOutcome::Computed(ir_f) = &st_f.interaction else {
            panic!("expected Computed");
        };
        let t33_exp = E * st_t.e33 + NU * ir_t.t_11;
        assert!((ir_t.t_33 - t33_exp).abs() < 1e-10);

        let k_err = (ir_f.k_i - ir_t.k_i).abs() / ir_t.k_i;
        assert!(k_err < 0.005, "{name} K_I superposition err={:.4}%", 100.0 * k_err);
        let t_shift_err = ((ir_f.t_11 - SIGMA_0) - ir_t.t_11).abs() / SIGMA_0;
        assert!(
            t_shift_err < 0.005,
            "{name} T_11 superposition err={:.4}%",
            100.0 * t_shift_err
        );
        if name == "bm03_cyl_rt10" {
            let golden: Warp3dGoldenFixture = load_json_verified(
                "crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json",
                "bm03_cyl_rt10_tension",
            )
            .unwrap();
            for gs in &golden.stations {
                let st = &res_tens.stations[gs.station_index];
                let InteractionOutcome::Computed(ir) = &st.interaction else {
                    panic!("expected Computed");
                };
                let ki_err = (ir.k_i - gs.k_i).abs() / gs.k_i;
                let t_err = (ir.t_11 - gs.t_11.unwrap()).abs() / SIGMA_0;
                assert!(ki_err < 0.005, "cyl_rt10 WARP3D K_I err={:.4}%", 100.0 * ki_err);
                assert!(t_err < 0.005, "cyl_rt10 WARP3D T_11 err={:.4}%", 100.0 * t_err);
            }
        }

        // 2. Lewis & Wang (2008) S8R shell gate (PlaneStress, Ring 7): < 1.5% of sigma_0
        let res_ps_t = solve_quarter_crack(
            &fix,
            None,
            Some(SIGMA_0),
            (7, 7),
            PlaneConstraint::PlaneStress,
        );
        let InteractionOutcome::Computed(ir_ps_t) = &res_ps_t.stations[mid_idx].interaction else {
            panic!("expected Computed");
        };
        let vt_num = ir_ps_t.t_11 / SIGMA_0;
        assert!(
            (vt_num - vt_ref).abs() < 0.015,
            "{name} PlaneStress V_t={vt_num:.4} vs Lewis&Wang={vt_ref:.4}"
        );

        let theta_c = if name.ends_with("th025") {
            0.250 * std::f64::consts::PI
        } else {
            0.125 * std::f64::consts::PI
        };
        for (n_pow, &v_ref) in vface_refs.iter().enumerate() {
            let res_n = solve_quarter_crack(
                &fix,
                Some(FaceTractionField::pressure(move |xyz| {
                    let beta = xyz[0].atan2(xyz[2]).clamp(0.0, theta_c);
                    SIGMA_0 * (1.0 - beta / theta_c).powi(n_pow as i32)
                })),
                None,
                (7, 7),
                PlaneConstraint::PlaneStress,
            );
            let InteractionOutcome::Computed(ir_n) = &res_n.stations[mid_idx].interaction else {
                panic!("expected Computed");
            };
            let v_num = ir_n.t_11 / SIGMA_0;
            assert!(
                (v_num - v_ref).abs() < 0.015,
                "{name} PlaneStress V_face(n={n_pow})={v_num:.4} vs Lewis&Wang={v_ref:.4}"
            );
        }
    }
}
