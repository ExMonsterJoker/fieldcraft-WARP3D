//! BM-01b (Tier 2 / Tier 3): Embedded closed-loop penny & elliptical cracks.
//!
//! Verifies:
//! - Exact circle curvature recovery `R = a` (`CurvatureMode::Circular`)
//! - Sneddon (1946) penny crack `K_I = 2 * sigma * sqrt(a / pi)` (`< 0.5%`)
//! - Irwin (1962) elliptical crack `K_I(phi)` (`< 0.5%`) for `a/c = 0.5, 0.2`
//! - Outer-ring spread (`< 0.5%`)
//! - Tier 3 (`#[ignore]`): 3-mesh `h`-refinement `p_obs` on the penny crack

mod common;

use std::f64::consts::PI;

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

use crate::common::{CrackMeshFixture, load_gzip_json_verified, observed_order_p, ring_spread_pct};

const E: f64 = 200_000.0;
const SIGMA_0: f64 = 100.0;
const MANIFEST_MESHES: &str = "crates/fracture_engine/tests/fixtures/meshes/manifest.json";

/// Complete elliptic integral of the second kind `E(k)` via AGM.
fn elliptic_e(k: f64) -> f64 {
    let mut a = 1.0_f64;
    let mut b = (1.0 - k * k).sqrt();
    let mut sum = 0.5 * k * k;
    let mut pow2 = 1.0_f64;
    for _ in 0..32 {
        let c = 0.5 * (a - b);
        sum += pow2 * c * c;
        pow2 *= 2.0;
        let a_next = 0.5 * (a + b);
        let b_next = (a * b).sqrt();
        a = a_next;
        b = b_next;
        if c.abs() < 1e-15 {
            break;
        }
    }
    (0.5 * PI / a) * (1.0 - sum)
}

fn irwin_ki(sigma: f64, a: f64, c: f64, phi: f64) -> f64 {
    let k = (1.0 - (a / c).powi(2)).sqrt();
    let e_k = elliptic_e(k);
    let (sp, cp) = phi.sin_cos();
    let factor = (sp * sp + (a / c).powi(2) * cp * cp).powf(0.25);
    (sigma * (PI * a).sqrt() / e_k) * factor
}

fn sneddon_ki(sigma: f64, a: f64) -> f64 {
    2.0 * sigma * (a / PI).sqrt()
}

fn solve_embedded_crack(
    fixture: &CrackMeshFixture,
    poisson: f64,
    curvature_mode: CurvatureMode,
    max_ring: usize,
    summary_ring_range: (usize, usize),
) -> FractureStepResult {
    let mat = Material {
        elastic: Some(Elastic::Isotropic {
            young: E,
            poisson,
        }),
        ..Material::default()
    };
    let mut m = fixture.to_model(mat);

    m.add_boundary_condition(
        "sym_y",
        BoundaryCondition::Symmetry {
            target: Target::Set("sym_crack_plane".into()),
            plane: Symmetry::Y,
        },
    )
    .unwrap();
    if fixture.closed_loop {
        m.add_boundary_condition(
            "fix_ux",
            BoundaryCondition::Displacement {
                target: Target::Set("fix_ux_nodes".into()),
                values: [Some(0.0), None, None, None, None, None],
            },
        )
        .unwrap();
        m.add_boundary_condition(
            "fix_uz",
            BoundaryCondition::Displacement {
                target: Target::Set("fix_uz_node".into()),
                values: [None, None, Some(0.0), None, None, None],
            },
        )
        .unwrap();
    } else {
        m.add_boundary_condition(
            "sym_x",
            BoundaryCondition::Symmetry {
                target: Target::Set("sym_x".into()),
                plane: Symmetry::X,
            },
        )
        .unwrap();
        m.add_boundary_condition(
            "sym_z",
            BoundaryCondition::Symmetry {
                target: Target::Set("sym_z".into()),
                plane: Symmetry::Z,
            },
        )
        .unwrap();
    }
    m.add_load(
        "tension",
        model::Load::Pressure {
            set: "load_end".into(),
            magnitude: -SIGMA_0,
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
    if fixture.closed_loop {
        step.boundary_conditions.insert("fix_ux".into());
        step.boundary_conditions.insert("fix_uz".into());
    } else {
        step.boundary_conditions.insert("sym_x".into());
        step.boundary_conditions.insert("sym_z".into());
    }
    step.loads.insert("tension".into());
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "Elastic", &[], false).unwrap();
    let cfg = DomainConfig {
        front_nodes: fixture.front_nodes.clone(),
        closed_loop: fixture.closed_loop,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::AwayFromPoint([0.0, 0.0, 0.0]),
        tangent_override: None,
        curvature_mode,
        q_profile: QProfile::PointwiseStation {
            style: PointwiseStyle::Auto,
            order: FrontQOrder::Linear,
            include_midside_stations: false,
        },
        min_ring: 1,
        max_ring,
        summary_ring_range,
        symmetry: SymmetryPlane::CrackPlaneX2,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::None,
        include_j_therm: false,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
    };
    let domain = PreparedDomain::new(&ctx, cfg).unwrap();

    let mut eval_out: Option<FractureStepResult> = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        eval_out = Some(
            domain
                .evaluate_all(
                    snap,
                    StepMetadata {
                        step_index: 0,
                    },
                )
                .map_err(|e| solver::Error::Invalid(e.to_string()))?,
        );
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("Elastic"),
        &Limits {
            max_factor_entries: 750_000_000,
            ..Limits::default()
        },
        NonlinearOptions {
            initial: None,
            observer: Some(&mut observer),
        },
    )
    .unwrap();
    eval_out.unwrap()
}

#[test]
fn bm01b_penny_crack_mode1_sneddon_and_exact_curvature() {
    assert!((elliptic_e(0.0) - 0.5 * PI).abs() < 1e-12);
    assert!((elliptic_e(0.75_f64.sqrt()) - 1.2110560276).abs() < 1e-9);
    assert!((elliptic_e(0.96_f64.sqrt()) - 1.0505022266).abs() < 1e-9);

    let fix: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm01b_penny").unwrap();
    let a = fix.geometry["a"];
    let k_exact = sneddon_ki(SIGMA_0, a);

    let nu = 0.30_f64;
    let warp3d_t11 = -81.46_f64;
    let res = solve_embedded_crack(&fix, nu, CurvatureMode::Circular, 6, (2, 6));
    let mut k_vals = Vec::with_capacity(res.stations.len());
    let mut t11_vals = Vec::with_capacity(res.stations.len());
    for st in &res.stations {
        let kappa_err = (st.kappa - 1.0 / a).abs() / (1.0 / a);
        assert!(
            kappa_err < 1e-10,
            "nu={nu} station {} kappa={} expected {} (err={kappa_err})",
            st.station_index,
            st.kappa,
            1.0 / a
        );
        let k_err = (st.k_j - k_exact).abs() / k_exact;
        assert!(
            k_err < 0.005,
            "nu={nu} station {} K_I={} expected {k_exact} (err={:.4}%)",
            st.station_index,
            st.k_j,
            100.0 * k_err
        );
        let spread = st.ring_spread_pct.expect("ring_spread_pct");
        assert!(
            spread < 0.5,
            "nu={nu} station {} ring_spread={spread:.4}% >= 0.5%",
            st.station_index
        );
        let InteractionOutcome::Computed(int_res) = &st.interaction else {
            panic!("expected Computed interaction outcome");
        };
        let int_k_err = (int_res.k_i - k_exact).abs() / k_exact;
        assert!(
            int_k_err < 0.005,
            "nu={nu} station {} interaction K_I={} expected {k_exact} (err={:.4}%)",
            st.station_index,
            int_res.k_i,
            100.0 * int_k_err
        );
        assert_eq!(int_res.k_ii, 0.0);
        assert_eq!(int_res.k_iii, 0.0);
        let ec_err = int_res.energy_consistency_rel_err.expect("energy_consistency_rel_err");
        assert!(
            ec_err < 0.005,
            "nu={nu} station {} energy consistency err={ec_err:.4e} >= 0.5%",
            st.station_index
        );
        // On the coarse ns=6 bm01b_penny mesh, WARP3D 18.5.0 (fixed-triad) produces
        // T_11 = -81.46 MPa at nu=0.30, whereas curvilinear I_extra moves T_11 closer
        // to exact Wang (2004) T_11 = -(1+2*nu)/2 * sigma_0 = -80.00 MPa (within 1.5%;
        // exact < 0.5% Wang 2004 parity is verified on bm01b_penny_tstress).
        let t11_wang = -0.5 * (1.0 + 2.0 * nu) * SIGMA_0;
        assert!(
            (int_res.t_11 - t11_wang).abs() < (warp3d_t11 - t11_wang).abs()
                && (int_res.t_11 - t11_wang).abs() / t11_wang.abs() < 0.015,
            "nu={nu} station {} T_11={} expected closer to Wang {t11_wang} than WARP3D {warp3d_t11}",
            st.station_index,
            int_res.t_11,
        );
        let t11_ring_vals: Vec<f64> = int_res
            .rings
            .iter()
            .filter(|r| r.ring >= 2 && r.ring <= 6)
            .map(|r| r.t_11)
            .collect();
        let t11_ring_spread = ring_spread_pct(&t11_ring_vals).expect("t11_ring_spread");
        assert!(
            t11_ring_spread < 0.5,
            "nu={nu} station {} T_11 ring_spread={t11_ring_spread:.4}% >= 0.5%",
            st.station_index
        );
        k_vals.push(st.k_j);
        t11_vals.push(int_res.t_11);
    }
    let az_spread = ring_spread_pct(&k_vals).unwrap();
    assert!(
        az_spread < 0.5,
        "nu={nu} azimuthal K_I spread {az_spread:.4}% >= 0.5%"
    );
    let t11_az_spread = ring_spread_pct(&t11_vals).unwrap();
    assert!(
        t11_az_spread < 0.5,
        "nu={nu} azimuthal T_11 spread {t11_az_spread:.4}% >= 0.5%"
    );
}

#[test]
fn bm01b_penny_tstress_wang_exact() {
    let fix: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm01b_penny_tstress").unwrap();
    let a = fix.geometry["a"];
    let k_exact = sneddon_ki(SIGMA_0, a);

    for nu in [0.30, 0.25] {
        let t11_exact = -0.5 * (1.0 + 2.0 * nu) * SIGMA_0;
        let res = solve_embedded_crack(&fix, nu, CurvatureMode::Circular, 10, (5, 10));
        let mut t11_vals = Vec::with_capacity(res.stations.len());
        for st in &res.stations {
            let kappa_err = (st.kappa - 1.0 / a).abs() / (1.0 / a);
            assert!(
                kappa_err < 1e-10,
                "nu={nu} station {} kappa={} expected {} (err={kappa_err})",
                st.station_index,
                st.kappa,
                1.0 / a
            );
            let k_err = (st.k_j - k_exact).abs() / k_exact;
            assert!(
                k_err < 0.005,
                "nu={nu} station {} K_I={} expected {k_exact} (err={:.4}%)",
                st.station_index,
                st.k_j,
                100.0 * k_err
            );
            let InteractionOutcome::Computed(int_res) = &st.interaction else {
                panic!("expected Computed interaction outcome");
            };
            let int_k_err = (int_res.k_i - k_exact).abs() / k_exact;
            assert!(
                int_k_err < 0.005,
                "nu={nu} station {} interaction K_I={} expected {k_exact} (err={:.4}%)",
                st.station_index,
                int_res.k_i,
                100.0 * int_k_err
            );
            assert_eq!(int_res.k_ii, 0.0);
            assert_eq!(int_res.k_iii, 0.0);
            let ec_err = int_res.energy_consistency_rel_err.expect("energy_consistency_rel_err");
            assert!(
                ec_err < 0.005,
                "nu={nu} station {} energy consistency err={ec_err:.4e} >= 0.5%",
                st.station_index
            );
            let t11_err = (int_res.t_11 - t11_exact).abs() / t11_exact.abs();
            assert!(
                t11_err < 0.005,
                "nu={nu} station {} T_11={} expected {t11_exact} (err={:.4}%)",
                st.station_index,
                int_res.t_11,
                100.0 * t11_err
            );
            let t11_ring_vals: Vec<f64> = int_res
                .rings
                .iter()
                .filter(|r| r.ring >= 5 && r.ring <= 10)
                .map(|r| r.t_11)
                .collect();
            let t11_ring_spread = ring_spread_pct(&t11_ring_vals).expect("t11_ring_spread");
            assert!(
                t11_ring_spread < 0.5,
                "nu={nu} station {} T_11 ring_spread={t11_ring_spread:.4}% >= 0.5%",
                st.station_index
            );
            t11_vals.push(int_res.t_11);
        }
        let t11_az_spread = ring_spread_pct(&t11_vals).unwrap();
        assert!(
            t11_az_spread < 0.5,
            "nu={nu} azimuthal T_11 spread {t11_az_spread:.4}% >= 0.5%"
        );
    }
}

#[test]
fn bm01b_elliptical_cracks_mode1_irwin() {
    for name in ["bm01b_ellip_ac05", "bm01b_ellip_ac02"] {
        let fix: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, name).unwrap();
        let a = fix.geometry["a"];
        let c = fix.geometry["c"];
        let r_box = fix.geometry["r_box"];
        assert!(
            r_box < a * a / c,
            "{name}: r_box={r_box} must be < a^2/c={}",
            a * a / c
        );

        let res = solve_embedded_crack(&fix, 0.30, CurvatureMode::Auto, 6, (2, 6));
        for st in &res.stations {
            let [x, _, z] = st.coords;
            let phi = (z / a).atan2(x / c);
            let k_ref = irwin_ki(SIGMA_0, a, c, phi);
            let k_err = (st.k_j - k_ref).abs() / k_ref;
            assert!(
                k_err < 0.005,
                "{name} station {} (phi={:.1} deg) K_I={} expected {k_ref} (err={:.4}%)",
                st.station_index,
                phi.to_degrees(),
                st.k_j,
                100.0 * k_err
            );
            let spread = st.ring_spread_pct.expect("ring_spread_pct");
            assert!(
                spread < 0.5,
                "{name} station {} ring_spread={spread:.4}% >= 0.5%",
                st.station_index
            );
            let InteractionOutcome::Computed(int_res) = &st.interaction else {
                panic!("expected Computed interaction outcome");
            };
            let int_k_err = (int_res.k_i - k_ref).abs() / k_ref;
            assert!(
                int_k_err < 0.005,
                "{name} station {} interaction K_I={} expected {k_ref} (err={:.4}%)",
                st.station_index,
                int_res.k_i,
                100.0 * int_k_err
            );
            assert_eq!(int_res.k_ii, 0.0);
            assert_eq!(int_res.k_iii, 0.0);
            let ec_err = int_res.energy_consistency_rel_err.expect("energy_consistency_rel_err");
            assert!(
                ec_err < 0.005,
                "{name} station {} energy consistency err={ec_err:.4e} >= 0.5%",
                st.station_index
            );
        }
    }
}

#[test]
#[ignore = "Tier 3: 3-mesh h-refinement observed order p_obs on embedded penny crack"]
fn bm01b_penny_three_mesh_observed_order_p_obs() {
    let k1: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm01b_penny_k1").unwrap();
    let k2: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm01b_penny_k2").unwrap();
    let k3: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, "bm01b_penny_k3").unwrap();

    let a = k1.geometry["a"];
    let k_exact = sneddon_ki(SIGMA_0, a);

    let mean_k = |res: &FractureStepResult| -> f64 {
        res.stations.iter().map(|s| s.k_j).sum::<f64>() / (res.stations.len() as f64)
    };

    let r1 = solve_embedded_crack(&k1, 0.30, CurvatureMode::Circular, 3, (2, 3));
    let r2 = solve_embedded_crack(&k2, 0.30, CurvatureMode::Circular, 6, (3, 6));
    let r3 = solve_embedded_crack(&k3, 0.30, CurvatureMode::Circular, 9, (4, 9));

    let w_coarse = mean_k(&r1);
    let w_med = mean_k(&r2);
    let w_fine = mean_k(&r3);

    let e_coarse = (w_coarse - k_exact).abs();
    let e_med = (w_med - k_exact).abs();
    let e_fine = (w_fine - k_exact).abs();
    assert!(
        e_fine < e_med && e_med < e_coarse,
        "non-monotonic convergence: e_coarse={e_coarse:.4e}, e_med={e_med:.4e}, e_fine={e_fine:.4e}"
    );

    let p_21 = observed_order_p(w_med, w_coarse, k_exact, 2.0);
    let p_32 = observed_order_p(w_fine, w_med, k_exact, 1.5);
    println!("BM-01b penny p_obs: k1->k2={p_21:.3}, k2->k3={p_32:.3}");
    assert!(
        p_32 > 0.85,
        "observed order p_32={p_32:.3} below expected singular convergence"
    );

    let mean_t11 = |res: &FractureStepResult| -> f64 {
        res.stations
            .iter()
            .map(|s| match &s.interaction {
                InteractionOutcome::Computed(int_res) => int_res.t_11,
                _ => panic!("expected Computed interaction outcome"),
            })
            .sum::<f64>()
            / (res.stations.len() as f64)
    };
    let t11_exact = -0.5 * (1.0 + 2.0 * 0.30) * SIGMA_0;
    let e_t_coarse = (mean_t11(&r1) - t11_exact).abs();
    let e_t_med = (mean_t11(&r2) - t11_exact).abs();
    let e_t_fine = (mean_t11(&r3) - t11_exact).abs();
    assert!(
        e_t_fine < e_t_med && e_t_med < e_t_coarse,
        "non-monotonic T_11 convergence: e_coarse={e_t_coarse:.4e}, e_med={e_t_med:.4e}, e_fine={e_t_fine:.4e}"
    );
}

/// Complete elliptic integral of the first kind `K(k)` via AGM.
fn elliptic_k(k: f64) -> f64 {
    let mut a = 1.0_f64;
    let mut b = (1.0 - k * k).sqrt();
    for _ in 0..32 {
        let a_next = 0.5 * (a + b);
        let b_next = (a * b).sqrt();
        if (a - b).abs() < 1e-15 {
            return 0.5 * PI / a_next;
        }
        a = a_next;
        b = b_next;
    }
    0.5 * PI / a
}

/// Solve a full 360-deg embedded crack fixture under arbitrary uniform remote stress
/// `[s_xx, s_yy, s_zz, s_xy, s_xz, s_yz]` applied on all 6 outer faces.
fn solve_full_3d_remote_stress(
    fixture: &CrackMeshFixture,
    poisson: f64,
    curvature_mode: CurvatureMode,
    stress: [f64; 6],
) -> FractureStepResult {
    let mat = Material {
        elastic: Some(Elastic::Isotropic {
            young: E,
            poisson,
        }),
        ..Material::default()
    };
    let mut m = fixture.to_model(mat);

    m.add_boundary_condition(
        "pin_0",
        BoundaryCondition::Displacement {
            target: Target::Set("pin_0".into()),
            values: [Some(0.0), Some(0.0), Some(0.0), None, None, None],
        },
    )
    .unwrap();
    m.add_boundary_condition(
        "pin_1",
        BoundaryCondition::Displacement {
            target: Target::Set("pin_1".into()),
            values: [None, Some(0.0), Some(0.0), None, None, None],
        },
    )
    .unwrap();
    m.add_boundary_condition(
        "pin_2",
        BoundaryCondition::Displacement {
            target: Target::Set("pin_2".into()),
            values: [None, Some(0.0), None, None, None, None],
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
    step.boundary_conditions.insert("pin_0".into());
    step.boundary_conditions.insert("pin_1".into());
    step.boundary_conditions.insert("pin_2".into());

    let [sxx, syy, szz, sxy, sxz, syz] = stress;
    let face_normals: [(&str, [f64; 3]); 6] = [
        ("outer_px", [1.0, 0.0, 0.0]),
        ("outer_nx", [-1.0, 0.0, 0.0]),
        ("outer_py", [0.0, 1.0, 0.0]),
        ("outer_ny", [0.0, -1.0, 0.0]),
        ("outer_pz", [0.0, 0.0, 1.0]),
        ("outer_nz", [0.0, 0.0, -1.0]),
    ];
    for (key, n) in face_normals {
        if let Some(faces) = fixture.face_sets.get(key) {
            let ef: Vec<ElementFace> = faces
                .iter()
                .map(|&(element, face)| ElementFace { element, face })
                .collect();
            if ef.is_empty() {
                continue;
            }
            let t = [
                sxx * n[0] + sxy * n[1] + sxz * n[2],
                sxy * n[0] + syy * n[1] + syz * n[2],
                sxz * n[0] + syz * n[1] + szz * n[2],
            ];
            let _ = apply_consistent_face_tractions(
                &mut m,
                &mut step,
                &ef,
                FaceTractionField::traction(move |_| t),
                key,
            )
            .unwrap();
        }
    }

    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "Elastic", &[], false).unwrap();
    let cfg = DomainConfig {
        front_nodes: fixture.front_nodes.clone(),
        closed_loop: true,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::AwayFromPoint([0.0, 0.0, 0.0]),
        tangent_override: None,
        curvature_mode,
        q_profile: QProfile::PointwiseStation {
            style: PointwiseStyle::Auto,
            order: FrontQOrder::Linear,
            include_midside_stations: false,
        },
        min_ring: 1,
        max_ring: fixture.n_rings,
        summary_ring_range: (2, fixture.n_rings),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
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
        &Limits {
            max_factor_entries: 750_000_000,
            ..Limits::default()
        },
        NonlinearOptions {
            initial: None,
            observer: Some(&mut observer),
        },
    )
    .unwrap();
    eval_out.unwrap()
}

#[test]
fn bm01b_tilted_penny_kassir_sih_mixed_mode() {
    let fix: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm01b_penny_full").unwrap();
    let a = fix.geometry["a"];
    let norm_k = SIGMA_0 * (PI * a).sqrt();

    for &(beta_deg, nu) in &[(45.0_f64, 0.25_f64), (45.0, 0.30), (30.0, 0.30), (60.0, 0.30)] {
        let beta = beta_deg.to_radians();
        let (sb, cb) = beta.sin_cos();
        let stress = [
            SIGMA_0 * cb * cb,
            SIGMA_0 * sb * sb,
            0.0,
            SIGMA_0 * sb * cb,
            0.0,
            0.0,
        ];
        let res = solve_full_3d_remote_stress(&fix, nu, CurvatureMode::Circular, stress);

        let ki_exact = (2.0 / PI) * norm_k * sb * sb;
        let kii_amp = (4.0 / (PI * (2.0 - nu))) * norm_k * sb * cb;
        let kiii_amp = (4.0 * (1.0 - nu) / (PI * (2.0 - nu))) * norm_k * sb * cb;

        let mut max_kii = 0.0_f64;
        let mut max_kiii = 0.0_f64;
        for st in &res.stations {
            let spread = st.ring_spread_pct.expect("ring_spread_pct");
            assert!(
                spread < 0.5,
                "beta={beta_deg} nu={nu} st={} ring_spread={spread:.4}% >= 0.5%",
                st.station_index
            );
            let InteractionOutcome::Computed(int_res) = &st.interaction else {
                panic!("expected Computed interaction outcome");
            };
            let ec_err = int_res
                .energy_consistency_rel_err
                .expect("energy_consistency_rel_err");
            assert!(
                ec_err < 0.005,
                "beta={beta_deg} nu={nu} st={} energy consistency err={ec_err:.4e} >= 0.5%",
                st.station_index
            );
            let ki_err = (int_res.k_i - ki_exact).abs() / ki_exact;
            assert!(
                ki_err < 0.01,
                "beta={beta_deg} nu={nu} st={} K_I={} expected {ki_exact} (err={:.3}%)",
                st.station_index,
                int_res.k_i,
                100.0 * ki_err
            );
            max_kii = max_kii.max(int_res.k_ii.abs());
            max_kiii = max_kiii.max(int_res.k_iii.abs());
        }
        let kii_err = (max_kii - kii_amp).abs() / kii_amp;
        let kiii_err = (max_kiii - kiii_amp).abs() / kiii_amp;
        assert!(
            kii_err < 0.01,
            "beta={beta_deg} nu={nu} K_II,max={max_kii} expected {kii_amp} (err={:.3}%)",
            100.0 * kii_err
        );
        assert!(
            kiii_err < 0.01,
            "beta={beta_deg} nu={nu} K_III,max={max_kiii} expected {kiii_amp} (err={:.3}%)",
            100.0 * kiii_err
        );
        if (beta_deg - 45.0).abs() < 1e-9 && (nu - 0.30).abs() < 1e-9 {
            let golden: crate::common::Warp3dGoldenFixture = crate::common::load_json_verified(
                "crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json",
                "bm01b_penny_tilted45",
            )
            .unwrap();
            for gs in &golden.stations {
                let st = &res.stations[gs.station_index];
                let InteractionOutcome::Computed(ir) = &st.interaction else {
                    panic!("expected Computed");
                };
                let j_err = (st.j_mean - gs.j_avg).abs() / gs.j_avg;
                let ki_err = (ir.k_i - gs.k_i).abs() / gs.k_i;
                assert!(j_err < 0.005, "WARP3D J err={:.4}%", 100.0 * j_err);
                assert!(ki_err < 0.005, "WARP3D K_I err={:.4}%", 100.0 * ki_err);
            }
        }
    }
}

#[test]
fn bm01b_elliptical_shear_he_hutchinson() {
    let fix: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm01b_ellip_ac05_full").unwrap();
    let a = fix.geometry["a"];
    let c = fix.geometry["c"];
    let nu = 0.30_f64;
    let kp = a / c;
    let k = (1.0 - kp * kp).sqrt();
    let e_k = elliptic_k(k);
    let e_e = elliptic_e(k);
    let d1 = (k * k - nu) * e_e + nu * kp * kp * e_k;
    let d2 = (k * k + nu * kp * kp) * e_e - nu * kp * kp * e_k;
    let tau_0 = 100.0_f64;
    let norm_k = tau_0 * (PI * a).sqrt();

    // Case 1: remote shear sigma_xy = tau_0 (parallel to major axis c)
    let res_xy = solve_full_3d_remote_stress(
        &fix,
        nu,
        CurvatureMode::Auto,
        [0.0, 0.0, 0.0, tau_0, 0.0, 0.0],
    );
    // Case 2: remote shear sigma_yz = tau_0 (parallel to minor axis a)
    let res_yz = solve_full_3d_remote_stress(
        &fix,
        nu,
        CurvatureMode::Auto,
        [0.0, 0.0, 0.0, 0.0, 0.0, tau_0],
    );

    for (label, res, is_major) in [("sigma_xy", &res_xy, true), ("sigma_yz", &res_yz, false)] {
        let mut max_kii_num = 0.0_f64;
        let mut max_kiii_num = 0.0_f64;
        let mut max_kii_ref = 0.0_f64;
        let mut max_kiii_ref = 0.0_f64;
        for st in &res.stations {
            let [x, _, z] = st.coords;
            let phi = (z / a).atan2(x / c);
            let (sp, cp) = phi.sin_cos();
            let denom = (kp * kp * cp * cp + sp * sp).powf(0.25);
            let (kii_ref, kiii_ref) = if is_major {
                (
                    norm_k * k * k * kp * cp.abs() / (d1 * denom),
                    norm_k * (1.0 - nu) * k * k * sp.abs() / (d1 * denom),
                )
            } else {
                (
                    norm_k * k * k * sp.abs() / (d2 * denom),
                    norm_k * (1.0 - nu) * k * k * kp * cp.abs() / (d2 * denom),
                )
            };
            max_kii_ref = max_kii_ref.max(kii_ref);
            max_kiii_ref = max_kiii_ref.max(kiii_ref);

            let spread = st.ring_spread_pct.expect("ring_spread_pct");
            assert!(
                spread < 0.5,
                "{label} st={} ring_spread={spread:.4}% >= 0.5%",
                st.station_index
            );
            let InteractionOutcome::Computed(int_res) = &st.interaction else {
                panic!("expected Computed interaction outcome");
            };
            let ec_err = int_res
                .energy_consistency_rel_err
                .expect("energy_consistency_rel_err");
            assert!(
                ec_err < 0.005,
                "{label} st={} energy consistency err={ec_err:.4e} >= 0.5%",
                st.station_index
            );
            let k_eff = (int_res.k_ii.powi(2) + int_res.k_iii.powi(2)).sqrt();
            assert!(
                int_res.k_i.abs() / k_eff.max(1.0) < 1e-3,
                "{label} st={} spurious K_I={}",
                st.station_index,
                int_res.k_i
            );
            max_kii_num = max_kii_num.max(int_res.k_ii.abs());
            max_kiii_num = max_kiii_num.max(int_res.k_iii.abs());
        }
        let err_ii = (max_kii_num - max_kii_ref).abs() / max_kii_ref;
        let err_iii = (max_kiii_num - max_kiii_ref).abs() / max_kiii_ref;
        assert!(
            err_ii < 0.01,
            "{label} K_II,max={max_kii_num} expected {max_kii_ref} (err={:.3}%)",
            100.0 * err_ii
        );
        assert!(
            err_iii < 0.01,
            "{label} K_III,max={max_kiii_num} expected {max_kiii_ref} (err={:.3}%)",
            100.0 * err_iii
        );
    }
}
