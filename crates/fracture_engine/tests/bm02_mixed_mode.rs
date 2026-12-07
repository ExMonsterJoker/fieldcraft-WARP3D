//! BM-02 (Tier 2): 3D mixed-mode (I + II + III) & non-planar/curved cracks.
//!
//! Verifies:
//! - Slanted through-crack (`beta = 30, 45 deg`, `E = 200 GPa, nu = 0.25`)
//! - Inclined non-planar elliptical crack (`a/c = 0.5`, `beta = 45 deg`, `nu = 0.25`)
//! - Traction-loaded curved penny crack (Walters, Paulino & Dodds 2005): uniform & linear face pressure
//! - Energy consistency `J_total` vs `(K_I^2 + K_II^2)/E' + K_III^2/(2*mu)` `< 0.5%`
//! - Rings 2–5 spread `< 1.0%`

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

use crate::common::{CrackMeshFixture, Warp3dGoldenFixture, load_gzip_json_verified, load_json_verified};

const E: f64 = 200_000.0;
const NU: f64 = 0.25;
const SIGMA_0: f64 = 100.0;
const MANIFEST_MESHES: &str = "crates/fracture_engine/tests/fixtures/meshes/manifest.json";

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

#[test]
fn bm02_slanted_through_crack_beta30_beta45() {
    for &(name, beta_deg) in &[
        ("bm02_slanted_beta30", 30.0_f64),
        ("bm02_slanted_beta45", 45.0_f64),
    ] {
        let fix: CrackMeshFixture = load_gzip_json_verified(MANIFEST_MESHES, name).unwrap();
        let a = fix.geometry["a"];
        let beta = beta_deg.to_radians();
        let (sb, cb) = beta.sin_cos();

        let mat = Material {
            elastic: Some(Elastic::Isotropic {
                young: E,
                poisson: NU,
            }),
            ..Material::default()
        };
        let mut m = fix.to_model(mat);
        m.add_boundary_condition(
            "z_min",
            BoundaryCondition::Displacement {
                target: Target::Set("z_min".into()),
                values: [None, None, Some(0.0), None, None, None],
            },
        )
        .unwrap();
        m.add_boundary_condition(
            "z_max",
            BoundaryCondition::Displacement {
                target: Target::Set("z_max".into()),
                values: [None, None, Some(0.0), None, None, None],
            },
        )
        .unwrap();
        m.add_boundary_condition(
            "pin_0",
            BoundaryCondition::Displacement {
                target: Target::Set("pin_0".into()),
                values: [Some(0.0), Some(0.0), None, None, None, None],
            },
        )
        .unwrap();
        m.add_boundary_condition(
            "pin_1",
            BoundaryCondition::Displacement {
                target: Target::Set("pin_1".into()),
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
        step.boundary_conditions.insert("z_min".into());
        step.boundary_conditions.insert("z_max".into());
        step.boundary_conditions.insert("pin_0".into());
        step.boundary_conditions.insert("pin_1".into());

        // Remote uniaxial Y-tension: traction t = [0, sigma_0 * n_y, 0]
        // Outer faces have constant normal per side; apply via Model::add_load or consistent tractions.
        let rim_faces: Vec<ElementFace> = fix.face_sets["outer_rim"]
            .iter()
            .map(|&(element, face)| ElementFace { element, face })
            .collect();
        // Use consistent face tractions with outward normal approx: for a rotated square,
        // each face's outward normal is determined by its centroid relative to (0,0).
        let half_w = fix.geometry["half_w"];
        let tol = 1e-4 * half_w;
        let mut by_side: [Vec<ElementFace>; 4] = Default::default();
        for ef in rim_faces {
            let elem = m.element(ef.element).unwrap();
            let lf = elem.kind.faces()[usize::from(ef.face) - 1];
            let mut cx = 0.0_f64;
            let mut cy = 0.0_f64;
            for &li in &lf[..4] {
                let p = m.node(elem.nodes[li]).unwrap().xyz;
                cx += 0.25 * p[0];
                cy += 0.25 * p[1];
            }
            // Rotate back to local (x', y') to identify which of the 4 sides
            let xp = cx * cb + cy * sb;
            let yp = -cx * sb + cy * cb;
            if (xp - half_w).abs() < tol {
                by_side[0].push(ef);
            } else if (xp + half_w).abs() < tol {
                by_side[1].push(ef);
            } else if (yp - half_w).abs() < tol {
                by_side[2].push(ef);
            } else {
                by_side[3].push(ef);
            }
        }
        let side_normals_local = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]];
        for (i, faces) in by_side.iter().enumerate() {
            if faces.is_empty() {
                continue;
            }
            let [nlx, nly] = side_normals_local[i];
            let ny_global = nlx * sb + nly * cb;
            let ty = SIGMA_0 * ny_global;
            let _ = apply_consistent_face_tractions(
                &mut m,
                &mut step,
                faces,
                FaceTractionField::traction(move |_| [0.0, ty, 0.0]),
                &format!("rim_{i}"),
            )
            .unwrap();
        }
        m.add_step(step, None).unwrap();

        let ctx = FieldCraftContext::from_model(&m, "Elastic", &[], false).unwrap();
        let cfg = DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [-sb, cb, 0.0],
            advance_hint: AdvanceHint::Direction([cb, sb, 0.0]),
            tangent_override: None,
            curvature_mode: CurvatureMode::Auto,
            q_profile: QProfile::PointwiseStation {
                style: PointwiseStyle::Auto,
                order: FrontQOrder::Linear,
                include_midside_stations: false,
            },
            min_ring: 1,
            max_ring: 5,
            summary_ring_range: (2, 5),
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
            &Limits::default(),
            NonlinearOptions {
                initial: None,
                observer: Some(&mut observer),
            },
        )
        .unwrap();
        let res = eval_out.unwrap();

        // Infinite-plate slanted crack: K_I = sigma * sqrt(pi*a) * cos^2(beta_crack_to_load)
        // Here crack is at angle beta to X, load is along Y, so angle between crack and load is (90 - beta):
        // sigma_nn = sigma_0 * cos^2(beta), tau_nt = sigma_0 * sin(beta) * cos(beta).
        let k0 = SIGMA_0 * (PI * a).sqrt();
        let ki_ref = k0 * cb * cb;
        let kii_ref = k0 * sb * cb;

        for st in &res.stations {
            let spread = st.ring_spread_pct.expect("ring_spread_pct");
            assert!(
                spread < 1.0,
                "{name} st={} ring_spread={spread:.4}% >= 1.0%",
                st.station_index
            );
            let InteractionOutcome::Computed(int_res) = &st.interaction else {
                panic!("expected Computed interaction outcome");
            };
            let ec_err = int_res
                .energy_consistency_rel_err
                .expect("energy_consistency_rel_err");
            let is_interior =
                st.station_index > 0 && st.station_index + 1 < res.stations.len();
            if is_interior {
                assert!(
                    ec_err < 0.005,
                    "{name} st={} energy consistency err={ec_err:.4e} >= 0.5%",
                    st.station_index
                );
            }
            let ki_err = (int_res.k_i - ki_ref).abs() / ki_ref;
            let kii_err = (int_res.k_ii.abs() - kii_ref).abs() / kii_ref;
            assert!(
                ki_err < 0.01,
                "{name} st={} K_I={} expected {ki_ref} (err={:.3}%)",
                st.station_index,
                int_res.k_i,
                100.0 * ki_err
            );
            assert!(
                kii_err < 0.01,
                "{name} st={} |K_II|={} expected {kii_ref} (err={:.3}%)",
                st.station_index,
                int_res.k_ii.abs(),
                100.0 * kii_err
            );
        }
        if name == "bm02_slanted_beta45" {
            let golden: Warp3dGoldenFixture = load_json_verified(
                "crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json",
                "bm02_slanted_beta45",
            )
            .unwrap();
            for gs in &golden.stations {
                let st = &res.stations[gs.station_index];
                let InteractionOutcome::Computed(ir) = &st.interaction else {
                    panic!("expected Computed");
                };
                let j_err = (st.j_mean - gs.j_avg).abs() / gs.j_avg;
                let ki_err = (ir.k_i - gs.k_i).abs() / gs.k_i;
                let kii_err = (ir.k_ii.abs() - gs.k_ii.unwrap().abs()).abs() / gs.k_ii.unwrap().abs();
                assert!(j_err < 0.005, "WARP3D J err={:.4}%", 100.0 * j_err);
                assert!(ki_err < 0.005, "WARP3D K_I err={:.4}%", 100.0 * ki_err);
                assert!(kii_err < 0.005, "WARP3D K_II err={:.4}%", 100.0 * kii_err);
            }
        }
    }
}

#[test]
fn bm02_inclined_curved_elliptical_crack_gosz_moran() {
    let fix: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm01b_ellip_ac05_full").unwrap();
    let a = fix.geometry["a"];
    let c = fix.geometry["c"];
    let kp = a / c;
    let k = (1.0 - kp * kp).sqrt();
    let e_k = elliptic_k(k);
    let e_e = elliptic_e(k);
    let d1 = (k * k - NU) * e_e + NU * kp * kp * e_k;

    let mat = Material {
        elastic: Some(Elastic::Isotropic {
            young: E,
            poisson: NU,
        }),
        ..Material::default()
    };
    let mut m = fix.to_model(mat);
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

    // Tilted remote tension at beta = 45 deg: sigma_yy = sigma_xx = sigma_xy = 0.5 * SIGMA_0
    let s = 0.5 * SIGMA_0;
    let stress = [s, s, 0.0, s, 0.0, 0.0];
    let [sxx, syy, szz, sxy, sxz, syz] = stress;
    for (key, n) in [
        ("outer_px", [1.0, 0.0, 0.0]),
        ("outer_nx", [-1.0, 0.0, 0.0]),
        ("outer_py", [0.0, 1.0, 0.0]),
        ("outer_ny", [0.0, -1.0, 0.0]),
        ("outer_pz", [0.0, 0.0, 1.0]),
        ("outer_nz", [0.0, 0.0, -1.0]),
    ] {
        let ef: Vec<ElementFace> = fix.face_sets[key]
            .iter()
            .map(|&(element, face)| ElementFace { element, face })
            .collect();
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
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "Elastic", &[], false).unwrap();
    let cfg = DomainConfig {
        front_nodes: fix.front_nodes.clone(),
        closed_loop: true,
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
        max_ring: 5,
        summary_ring_range: (2, 5),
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
    let res = eval_out.unwrap();

    let norm_k = s * (PI * a).sqrt();
    let mut max_kii_num = 0.0_f64;
    let mut max_kiii_num = 0.0_f64;
    let mut max_kii_ref = 0.0_f64;
    let mut max_kiii_ref = 0.0_f64;
    for st in &res.stations {
        let [x, _, z] = st.coords;
        let phi = (z / a).atan2(x / c);
        let (sp, cp) = phi.sin_cos();
        let denom = (kp * kp * cp * cp + sp * sp).powf(0.25);
        let ki_ref = (norm_k / e_e) * denom;
        max_kii_ref = max_kii_ref.max(norm_k * k * k * kp * cp.abs() / (d1 * denom));
        max_kiii_ref = max_kiii_ref.max(norm_k * (1.0 - NU) * k * k * sp.abs() / (d1 * denom));

        let spread = st.ring_spread_pct.expect("ring_spread_pct");
        assert!(
            spread < 1.0,
            "st={} ring_spread={spread:.4}% >= 1.0%",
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
            "st={} energy consistency err={ec_err:.4e} >= 0.5%",
            st.station_index
        );
        let ki_err = (int_res.k_i - ki_ref).abs() / ki_ref;
        assert!(
            ki_err < 0.01,
            "st={} K_I={} expected {ki_ref} (err={:.3}%)",
            st.station_index,
            int_res.k_i,
            100.0 * ki_err
        );
        max_kii_num = max_kii_num.max(int_res.k_ii.abs());
        max_kiii_num = max_kiii_num.max(int_res.k_iii.abs());
    }
    assert!((max_kii_num - max_kii_ref).abs() / max_kii_ref < 0.01);
    assert!((max_kiii_num - max_kiii_ref).abs() / max_kiii_ref < 0.01);
    let golden: Warp3dGoldenFixture = load_json_verified(
        "crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json",
        "bm02_inclined_ellip45",
    )
    .unwrap();
    for gs in &golden.stations {
        let st = &res.stations[gs.station_index];
        let InteractionOutcome::Computed(ir) = &st.interaction else {
            panic!("expected Computed");
        };
        let j_err = (st.j_mean - gs.j_avg).abs() / gs.j_avg;
        let ki_err = (ir.k_i - gs.k_i).abs() / gs.k_i;
        assert!(j_err < 0.005, "ellip45 st={} WARP3D J err={:.4}%", gs.station_index, 100.0 * j_err);
        assert!(ki_err < 0.005, "ellip45 st={} WARP3D K_I err={:.4}%", gs.station_index, 100.0 * ki_err);
    }
}

#[test]
fn bm02_traction_loaded_curved_crack_walters2005() {
    let fix: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm01b_penny_tstress").unwrap();
    let a = fix.geometry["a"];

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
    step.boundary_conditions.insert("sym_z".into());

    let cf_faces: Vec<ElementFace> = fix.face_sets["crack_face"]
        .iter()
        .map(|&(element, face)| ElementFace { element, face })
        .collect();
    let tset = apply_consistent_face_tractions(
        &mut m,
        &mut step,
        &cf_faces,
        FaceTractionField::pressure(|_| SIGMA_0),
        "cf_p0",
    )
    .unwrap();
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model_with_tractions(&m, "Elastic", &[], &[&tset], false)
        .unwrap();
    let cfg = DomainConfig {
        front_nodes: fix.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::AwayFromPoint([0.0, 0.0, 0.0]),
        tangent_override: None,
        curvature_mode: CurvatureMode::Circular,
        q_profile: QProfile::PointwiseStation {
            style: PointwiseStyle::Auto,
            order: FrontQOrder::Linear,
            include_midside_stations: false,
        },
        min_ring: 1,
        max_ring: 10,
        summary_ring_range: (5, 10),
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
    let res = eval_out.unwrap();

    let k_exact = 2.0 * SIGMA_0 * (a / PI).sqrt();
    // Superposition: T_face = T_tension + p_0 = (-0.5*(1+2*nu) + 1) * p_0 = +25.0 MPa for nu=0.25
    let t11_exact = (1.0 - 0.5 * (1.0 + 2.0 * NU)) * SIGMA_0;
    for st in &res.stations {
        let spread = st.ring_spread_pct.expect("ring_spread_pct");
        assert!(
            spread < 1.0,
            "st={} ring_spread={spread:.4}% >= 1.0%",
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
            "st={} energy consistency err={ec_err:.4e} >= 0.5%",
            st.station_index
        );
        let k_err = (int_res.k_i - k_exact).abs() / k_exact;
        assert!(
            k_err < 0.005,
            "st={} K_I={} expected {k_exact} (err={:.3}%)",
            st.station_index,
            int_res.k_i,
            100.0 * k_err
        );
    let t_err = (int_res.t_11 - t11_exact).abs() / t11_exact.abs();
        assert!(
            t_err < 0.015,
            "st={} T_11={} expected {t11_exact} (err={:.3}%)",
            st.station_index,
            int_res.t_11,
            100.0 * t_err
        );
    }
    let golden_fp: Warp3dGoldenFixture = load_json_verified(
        "crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json",
        "bm02_penny_face_press",
    )
    .unwrap();
    for gs in &golden_fp.stations {
        let st = &res.stations[gs.station_index];
        let InteractionOutcome::Computed(ir) = &st.interaction else {
            panic!("expected Computed");
        };
        let ki_err = (ir.k_i - gs.k_i).abs() / gs.k_i;
        let t_err = (ir.t_11 - gs.t_11.unwrap()).abs() / SIGMA_0;
        assert!(ki_err < 0.005, "penny_fp WARP3D K_I err={:.4}%", 100.0 * ki_err);
        assert!(t_err < 0.005, "penny_fp WARP3D T_11 err={:.4}%", 100.0 * t_err);
    }

    // Linear crack-face pressure p(x) = p0 + p1 * (x / a) on full 360-deg penny crack
    // Analytical: K_I(theta) = (2/pi) * sqrt(pi*a) * (p0 + (2/3) * p1 * cos(theta))
    let fix_full: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm01b_penny_full").unwrap();
    let a_full = fix_full.geometry["a"];
    let p0 = 25.0_f64;
    let p1 = 10.0_f64;
    let mat_full = Material {
        elastic: Some(Elastic::Isotropic {
            young: E,
            poisson: NU,
        }),
        ..Material::default()
    };
    let mut m_full = fix_full.to_model(mat_full);
    m_full
        .add_boundary_condition(
            "pin_0",
            BoundaryCondition::Displacement {
                target: Target::Set("pin_0".into()),
                values: [Some(0.0), Some(0.0), Some(0.0), None, None, None],
            },
        )
        .unwrap();
    m_full
        .add_boundary_condition(
            "pin_1",
            BoundaryCondition::Displacement {
                target: Target::Set("pin_1".into()),
                values: [None, Some(0.0), Some(0.0), None, None, None],
            },
        )
        .unwrap();
    m_full
        .add_boundary_condition(
            "pin_2",
            BoundaryCondition::Displacement {
                target: Target::Set("pin_2".into()),
                values: [None, Some(0.0), None, None, None, None],
            },
        )
        .unwrap();
    let mut step_full = Step::new(
        "Elastic",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            ..NonlinearStatic::default()
        }),
    );
    step_full.output.clear();
    step_full.boundary_conditions.insert("pin_0".into());
    step_full.boundary_conditions.insert("pin_1".into());
    step_full.boundary_conditions.insert("pin_2".into());
    let cf_top: Vec<ElementFace> = fix_full.face_sets["crack_face_top"]
        .iter()
        .map(|&(element, face)| ElementFace { element, face })
        .collect();
    let cf_bot: Vec<ElementFace> = fix_full.face_sets["crack_face_bot"]
        .iter()
        .map(|&(element, face)| ElementFace { element, face })
        .collect();
    let ts_top = apply_consistent_face_tractions(
        &mut m_full,
        &mut step_full,
        &cf_top,
        FaceTractionField::pressure(move |xyz| p0 + p1 * xyz[0] / a_full),
        "cf_top",
    )
    .unwrap();
    let ts_bot = apply_consistent_face_tractions(
        &mut m_full,
        &mut step_full,
        &cf_bot,
        FaceTractionField::pressure(move |xyz| p0 + p1 * xyz[0] / a_full),
        "cf_bot",
    )
    .unwrap();
    m_full.add_step(step_full, None).unwrap();
    let ctx_full =
        FieldCraftContext::from_model_with_tractions(&m_full, "Elastic", &[], &[&ts_top, &ts_bot], false)
            .unwrap();
    let cfg_full = DomainConfig {
        front_nodes: fix_full.front_nodes.clone(),
        closed_loop: true,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::AwayFromPoint([0.0, 0.0, 0.0]),
        tangent_override: None,
        curvature_mode: CurvatureMode::Circular,
        q_profile: QProfile::PointwiseStation {
            style: PointwiseStyle::Auto,
            order: FrontQOrder::Linear,
            include_midside_stations: false,
        },
        min_ring: 1,
        max_ring: fix_full.n_rings,
        summary_ring_range: (2, fix_full.n_rings),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::None,
        include_j_therm: false,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
    };
    let domain_full = PreparedDomain::new(&ctx_full, cfg_full).unwrap();
    let mut eval_full: Option<FractureStepResult> = None;
    let mut obs_full = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        eval_full = Some(
            domain_full
                .evaluate_all(snap, StepMetadata { step_index: 0 })
                .map_err(|e| solver::Error::Invalid(e.to_string()))?,
        );
        Ok(())
    };
    solve_nonlinear_with(
        &m_full,
        Some("Elastic"),
        &Limits {
            max_factor_entries: 750_000_000,
            ..Limits::default()
        },
        NonlinearOptions {
            initial: None,
            observer: Some(&mut obs_full),
        },
    )
    .unwrap();
    let res_full = eval_full.unwrap();
    let norm_lin = (2.0 / PI) * (PI * a_full).sqrt();
    for st in &res_full.stations {
        let cos_th = (st.coords[0] / a_full).clamp(-1.0, 1.0);
        let ki_ana = norm_lin * (p0 + (2.0 / 3.0) * p1 * cos_th);
        let InteractionOutcome::Computed(ir) = &st.interaction else {
            panic!("expected Computed");
        };
        let err = (ir.k_i - ki_ana).abs() / ki_ana;
        assert!(
            err < 0.01,
            "linear p(x) st={} K_I={} expected {ki_ana} (err={:.3}%)",
            st.station_index,
            ir.k_i,
            100.0 * err
        );
    }
}
