//! BM-01 (Tier 2 / Tier 3): Semi-elliptical surface crack in a flat plate under
//! remote tension and bending.
//!
//! Verifies:
//! - `r_box < a^2 / c` geometric curvature bound
//! - Rings 2–5 spread `< 1.0%` over `5 deg <= phi <= 90 deg`
//! - `< 1.5%` vs Raju & Newman (1979) FEA Table 1
//! - `< 3.0%` vs Newman & Raju (1981) empirical equation (excluding 4.8% overshoot at a/c=0.2, a/t=0.8)
//! - `< 0.5%` vs WARP3D 18.5.0 golden fixture (`bm01_plate_at05_ac05_tension`)
//! - Tier 3 (`#[ignore]`): 3-grid `GCI_fine <= 0.3%` (`F_s = 1.25`) at `(a/t=0.5, a/c=0.5)`

mod common;

use std::f64::consts::PI;

use fem::snapshot::GaussPointSnapshot;
use fracture_engine::{
    AdvanceHint, CurvatureMode, DEFAULT_BOX_TOL_RELAT, DomainConfig, FaceTractionField,
    FieldCraftContext, FractureStepResult, FrontOrder, FrontQOrder, KinematicsMode,
    PlaneConstraint, PointwiseStyle, PreparedDomain, QProfile, ResidualFormulation, StepMetadata,
    SymmetryPlane, apply_consistent_face_tractions,
};
use model::{
    BoundaryCondition, Elastic, ElementFace, Material, NonlinearStatic, Procedure, Step, Symmetry,
    Target,
};
use solver::{Limits, NonlinearOptions, solve_nonlinear_with};

use crate::common::{
    CrackMeshFixture, Warp3dGoldenFixture, load_gzip_json_verified, load_json_verified,
    three_grid_gci,
};

const E: f64 = 207_000.0;
const NU: f64 = 0.3;
const MANIFEST_MESHES: &str = "crates/fracture_engine/tests/fixtures/meshes/manifest.json";
const MANIFEST_WARP3D: &str = "crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json";

/// Newman & Raju (1981) empirical SIF for semi-elliptical surface crack in plate
/// under remote tension `s_t` and bending `s_b`.
fn newman_raju_1981_ki(
    a: f64,
    c: f64,
    t: f64,
    width: f64,
    phi: f64,
    s_t: f64,
    s_b: f64,
) -> f64 {
    let ac = a / c;
    let at = a / t;
    let cw = c / width;
    let q = 1.0 + 1.464 * ac.powf(1.65);

    let m1 = 1.13 - 0.09 * ac;
    let m2 = -0.54 + 0.89 / (0.2 + ac);
    let m3 = 0.5 - 1.0 / (0.65 + ac) + 14.0 * (1.0 - ac).powi(24);
    let g = 1.0 + (0.1 + 0.35 * at * at) * (1.0 - phi.sin()).powi(2);
    let f_phi = ((ac * ac) * phi.cos().powi(2) + phi.sin().powi(2)).powf(0.25);
    let f_w = (0.5 * PI * cw * at.sqrt()).cos().recip().sqrt();
    let f_s = (m1 + m2 * at * at + m3 * at.powi(4)) * f_phi * g * f_w;

    let p = 0.2 + ac + 0.6 * at;
    let g1 = -1.22 - 0.12 * ac;
    let g2 = 0.55 - 1.05 * ac.powf(0.75) + 0.47 * ac.powf(1.5);
    let h1 = 1.0 - 0.34 * at - 0.11 * ac * at;
    let h2 = 1.0 + g1 * at + g2 * at * at;
    let h = h1 + (h2 - h1) * phi.sin().powf(p);

    (s_t + h * s_b) * (PI * a / q).sqrt() * f_s
}

/// Raju & Newman (1979) Table 1 FEA `F_t(90 deg)` values.
fn raju_newman_1979_ft90(ac: f64, at: f64) -> Option<f64> {
    match ((ac * 10.0).round() as i32, (at * 10.0).round() as i32) {
        (2, 2) => Some(1.173),
        (2, 8) => Some(1.851),
        (10, 2) => Some(1.049),
        (10, 8) => Some(1.112),
        _ => None,
    }
}

fn raju_newman_1979_ki90(a: f64, c: f64, f_t90: f64, s_t: f64) -> f64 {
    let q = 1.0 + 1.464 * (a / c).powf(1.65);
    s_t * (PI * a / q).sqrt() * f_t90
}

fn solve_surface_crack(
    fixture: &CrackMeshFixture,
    s_t: f64,
    s_b: f64,
    max_ring: usize,
    summary_ring_range: (usize, usize),
) -> FractureStepResult {
    let mat = Material {
        elastic: Some(Elastic::Isotropic {
            young: E,
            poisson: NU,
        }),
        ..Material::default()
    };
    let mut m = fixture.to_model(mat);
    let t = fixture.geometry["t"];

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

    if s_b.abs() < 1e-12 {
        m.add_load(
            "tension",
            model::Load::Pressure {
                set: "load_end".into(),
                magnitude: -s_t,
            },
        )
        .unwrap();
        step.loads.insert("tension".into());
    } else {
        let faces: Vec<ElementFace> = fixture.face_sets["load_end"]
            .iter()
            .map(|&(element, face)| ElementFace { element, face })
            .collect();
        let _ = apply_consistent_face_tractions(
            &mut m,
            &mut step,
            &faces,
            FaceTractionField::pressure(move |x| -(s_t + s_b * (1.0 - 2.0 * x[2] / t))),
            "remote_bend",
        )
        .unwrap();
    }
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "Elastic", &[], false).unwrap();
    let cfg = DomainConfig {
        front_nodes: fixture.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::AwayFromPoint([0.0, 0.0, 0.0]),
        tangent_override: None,
        curvature_mode: CurvatureMode::Auto,
        q_profile: QProfile::PointwiseStation {
            style: PointwiseStyle::Auto,
            order: FrontQOrder::Linear,
            include_midside_stations: false,
        },
        min_ring: 1,
        max_ring,
        summary_ring_range,
        symmetry: SymmetryPlane::QuarterX2X3,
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
                .evaluate_j(snap, StepMetadata { step_index: 0 })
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

fn check_plate_case(name: &str, s_t: f64, s_b: f64) {
    let fix: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, name).unwrap();
    let a = fix.geometry["a"];
    let c = fix.geometry["c"];
    let t = fix.geometry["t"];
    let w = fix.geometry["width"];
    let r_box = fix.geometry["r_box"];
    assert!(
        r_box < a * a / c,
        "{name}: r_box={r_box} must be < a^2/c={}",
        a * a / c
    );

    let res = solve_surface_crack(&fix, s_t, s_b, fix.n_rings, (2, fix.n_rings.min(5)));
    let at = a / t;
    let ac = a / c;
    let skip_nr81_overshoot = (at - 0.8).abs() < 0.05 && (ac - 0.2).abs() < 0.05;

    for st in &res.stations {
        let [x, _, z] = st.coords;
        let phi = (z / a).atan2(x / c);
        let phi_deg = phi.to_degrees();
        if phi_deg < 5.0 - 1e-6 {
            continue;
        }
        let spread = st.ring_spread_pct.expect("ring_spread_pct");
        assert!(
            spread < 1.0,
            "{name} (s_t={s_t}, s_b={s_b}) phi={phi_deg:.1} deg ring_spread={spread:.4}% >= 1.0%"
        );

        if !skip_nr81_overshoot {
            let k_nr81 = newman_raju_1981_ki(a, c, t, w, phi, s_t, s_b);
            let err_nr81 = (st.k_j - k_nr81).abs() / k_nr81;
            assert!(
                err_nr81 < 0.03,
                "{name} (s_t={s_t}, s_b={s_b}) phi={phi_deg:.1} deg K_I={:.3} vs NR81={k_nr81:.3} (err={:.2}% >= 3.0%)",
                st.k_j,
                100.0 * err_nr81
            );
        }

        if (phi_deg - 90.0).abs() < 0.5 && s_b == 0.0
            && let Some(ft90) = raju_newman_1979_ft90(ac, at)
        {
            let k_rn79 = raju_newman_1979_ki90(a, c, ft90, s_t);
            let err_rn79 = (st.k_j - k_rn79).abs() / k_rn79;
            assert!(
                err_rn79 < 0.015,
                "{name} phi=90 deg K_I={:.3} vs RN79={k_rn79:.3} (err={:.2}% >= 1.5%)",
                st.k_j,
                100.0 * err_rn79
            );
        }
    }
}

fn check_plate_warp3d_golden(
    mesh_name: &str,
    golden_name: &str,
    s_t: f64,
    s_b: f64,
    check_nr81_phi90: bool,
) {
    let fix: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, mesh_name).unwrap();
    let golden: Warp3dGoldenFixture = load_json_verified(MANIFEST_WARP3D, golden_name).unwrap();
    let a = fix.geometry["a"];
    let c = fix.geometry["c"];
    let t = fix.geometry["t"];
    let w = fix.geometry["width"];
    let r_box = fix.geometry["r_box"];
    assert!(
        r_box < a * a / c,
        "{mesh_name}: r_box={r_box} must be < a^2/c={}",
        a * a / c
    );

    let res = solve_surface_crack(&fix, s_t, s_b, fix.n_rings, (2, fix.n_rings.min(5)));
    assert_eq!(res.stations.len(), golden.stations.len());
    let at = a / t;
    let ac = a / c;

    for (st, g) in res.stations.iter().zip(golden.stations.iter()) {
        if g.phi_deg < 5.0 - 1e-6 {
            continue;
        }
        let spread = st.ring_spread_pct.expect("ring_spread_pct");
        assert!(
            spread < 1.0,
            "{mesh_name} ({s_t}, {s_b}) phi={:.1} deg ring_spread={spread:.4}% >= 1.0%",
            g.phi_deg
        );
        let rel_k = (st.k_j - g.k_i).abs() / g.k_i;
        assert!(
            rel_k < 0.005,
            "{mesh_name} ({s_t}, {s_b}) station {} (phi={:.1} deg) K_I={:.4} vs WARP3D={:.4} (rel={:.4}% >= 0.5%)",
            st.station_index,
            g.phi_deg,
            st.k_j,
            g.k_i,
            100.0 * rel_k
        );

        if (g.phi_deg - 90.0).abs() < 0.5 {
            if check_nr81_phi90 {
                let k_nr81 = newman_raju_1981_ki(a, c, t, w, 0.5 * PI, s_t, s_b);
                let err_nr81 = (st.k_j - k_nr81).abs() / k_nr81;
                assert!(
                    err_nr81 < 0.03,
                    "{mesh_name} ({s_t}, {s_b}) phi=90 deg K_I={:.3} vs NR81={k_nr81:.3} (err={:.2}% >= 3.0%)",
                    st.k_j,
                    100.0 * err_nr81
                );
            }
            if s_b == 0.0
                && let Some(ft90) = raju_newman_1979_ft90(ac, at)
            {
                let k_rn79 = raju_newman_1979_ki90(a, c, ft90, s_t);
                let err_rn79 = (st.k_j - k_rn79).abs() / k_rn79;
                assert!(
                    err_rn79 < 0.015,
                    "{mesh_name} phi=90 deg K_I={:.3} vs RN79={k_rn79:.3} (err={:.2}% >= 1.5%)",
                    st.k_j,
                    100.0 * err_rn79
                );
            }
        }
    }
}

#[test]
fn bm01_core_tension_bending_and_raju_newman() {
    check_plate_case("bm01_plate_at05_ac05_gci_k3", 100.0, 0.0);
    check_plate_warp3d_golden(
        "bm01_plate_at05_ac05_gci_k2",
        "bm01_plate_at05_ac05_bending",
        0.0,
        100.0,
        false,
    );
    check_plate_warp3d_golden(
        "bm01_plate_at02_ac02",
        "bm01_plate_at02_ac02_tension",
        100.0,
        0.0,
        true,
    );
    check_plate_warp3d_golden(
        "bm01_plate_at02_ac02",
        "bm01_plate_at02_ac02_bending",
        0.0,
        100.0,
        true,
    );
    check_plate_case("bm01_plate_at02_ac10", 100.0, 0.0);
    check_plate_warp3d_golden(
        "bm01_plate_at02_ac10",
        "bm01_plate_at02_ac10_bending",
        0.0,
        100.0,
        true,
    );
    check_plate_case("bm01_plate_at08_ac02", 100.0, 0.0);
    check_plate_warp3d_golden(
        "bm01_plate_at08_ac02",
        "bm01_plate_at08_ac02_bending",
        100.0,
        100.0,
        false,
    );
    check_plate_case("bm01_plate_at08_ac10", 100.0, 0.0);
    check_plate_warp3d_golden(
        "bm01_plate_at08_ac10",
        "bm01_plate_at08_ac10_bending",
        100.0,
        100.0,
        false,
    );
}

#[test]
fn bm01_warp3d_golden_parity() {
    check_plate_warp3d_golden(
        "bm01_plate_at05_ac05_gci_k2",
        "bm01_plate_at05_ac05_tension",
        100.0,
        0.0,
        true,
    );
    check_plate_warp3d_golden(
        "bm01_plate_at05_ac05_gci_k2",
        "bm01_plate_at05_ac05_bending",
        0.0,
        100.0,
        false,
    );
}

#[test]
#[ignore = "Tier 3: 3-grid GCI at (a/t=0.5, a/c=0.5)"]
fn bm01_three_grid_gci_at05_ac05() {
    let k2: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm01_plate_at05_ac05_gci_k2").unwrap();
    let k3: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm01_plate_at05_ac05_gci_k3").unwrap();
    let k4: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm01_plate_at05_ac05_gci_k4").unwrap();

    let r2 = solve_surface_crack(&k2, 100.0, 0.0, 6, (3, 6));
    let r3 = solve_surface_crack(&k3, 100.0, 0.0, 9, (4, 9));
    let r4 = solve_surface_crack(&k4, 100.0, 0.0, 12, (5, 12));

    let a = k2.geometry["a"];
    let c = k2.geometry["c"];
    let k_at_phi = |res: &FractureStepResult, target_deg: f64| -> f64 {
        res.stations
            .iter()
            .min_by(|s1, s2| {
                let p1 = (s1.coords[2] / a).atan2(s1.coords[0] / c).to_degrees();
                let p2 = (s2.coords[2] / a).atan2(s2.coords[0] / c).to_degrees();
                (p1 - target_deg)
                    .abs()
                    .total_cmp(&(p2 - target_deg).abs())
            })
            .unwrap()
            .k_j
    };

    for target_deg in [15.0_f64, 90.0_f64] {
        let w2 = k_at_phi(&r2, target_deg);
        let w3 = k_at_phi(&r3, target_deg);
        let w4 = k_at_phi(&r4, target_deg);
        let gci = three_grid_gci(w4, w3, w2, 4.0 / 3.0, 1.5, 1.25).expect("GCI converged");
        println!(
            "BM-01 GCI at phi={target_deg:.0} deg: w2={w2:.4}, w3={w3:.4}, w4={w4:.4}, p={:.3}, GCI_fine={:.4}%",
            gci.p,
            100.0 * gci.gci_fine
        );
        assert!(
            gci.gci_fine <= 0.003,
            "phi={target_deg:.0} deg GCI_fine={:.4}% > 0.3%",
            100.0 * gci.gci_fine
        );
    }
}

#[test]
#[ignore = "Tier 3: full BM-01 parametric matrix"]
fn bm01_full_parametric_matrix_tension_and_bending() {
    check_plate_case("bm01_plate_at02_ac05", 100.0, 0.0);
    check_plate_case("bm01_plate_at02_ac05", 0.0, 100.0);
    check_plate_warp3d_golden(
        "bm01_plate_at05_ac02",
        "bm01_plate_at05_ac02_tension",
        100.0,
        0.0,
        true,
    );
    check_plate_warp3d_golden(
        "bm01_plate_at05_ac02",
        "bm01_plate_at05_ac02_bending",
        0.0,
        100.0,
        false,
    );
    check_plate_case("bm01_plate_at05_ac10", 100.0, 0.0);
    check_plate_warp3d_golden(
        "bm01_plate_at05_ac10",
        "bm01_plate_at05_ac10_bending",
        0.0,
        100.0,
        false,
    );
    check_plate_warp3d_golden(
        "bm01_plate_at08_ac05",
        "bm01_plate_at08_ac05_tension",
        100.0,
        0.0,
        false,
    );
    check_plate_warp3d_golden(
        "bm01_plate_at08_ac05",
        "bm01_plate_at08_ac05_bending",
        100.0,
        100.0,
        false,
    );
}
