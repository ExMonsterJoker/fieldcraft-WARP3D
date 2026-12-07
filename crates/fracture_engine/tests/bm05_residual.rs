//! BM-05 (Tier 2) & BM-05b (Tier 3): Self-equilibrated residual stress (`J_init` / `J7+J8`
//! vs `J_face`) and non-proportional elastic-plastic loading history.

mod common;

use std::collections::BTreeMap;
use std::f64::consts::PI;

use fem::initial::InitialFields;
use fem::snapshot::GaussPointSnapshot;
use fracture_engine::{
    AdvanceHint, DomainConfig, FaceTractionField, FieldCraftContext, FractureError,
    FractureStepResult, FrontOrder, FrontQOrder, InitialStateBaseline, InteractionOutcome,
    KinematicsMode, PlaneConstraint, PointwiseStyle, PreparedDomain, QProfile, ResidualFormulation,
    StepMetadata, SymmetryPlane, apply_consistent_face_tractions,
};
use model::{
    BoundaryCondition, Elastic, ElementFace, HardeningPoint, Material, NonlinearStatic, Plastic,
    Procedure, Step, Symmetry, Target,
};
use solver::{Limits, NonlinearOptions, solve_nonlinear_with};

use crate::common::{
    CrackMeshFixture, Warp3dGoldenFixture, build_secp_hex20, load_gzip_json_verified,
    load_json_verified,
};

const E: f64 = 206_000.0;
const NU: f64 = 0.30;
const SIGMA_0: f64 = 100.0;
const SIGMA_Y: f64 = 355.0;
const MANIFEST_MESHES: &str = "crates/fracture_engine/tests/fixtures/meshes/manifest.json";
const MANIFEST_WARP3D: &str = "crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json";

#[derive(Clone, Copy)]
enum SecpProfile {
    P2,
    Cosine,
}

impl SecpProfile {
    fn eval(self, x: f64, w: f64, sig0: f64) -> f64 {
        match self {
            Self::P2 => {
                let xw = x / w;
                sig0 * (1.0 - 6.0 * xw + 6.0 * xw * xw)
            }
            Self::Cosine => sig0 * (2.0 * PI * x / w).cos(),
        }
    }
}

fn secp_model_and_bcs(fix: &CrackMeshFixture, mat: Material) -> model::Model {
    let mut m = fix.to_model(mat);
    m.add_boundary_condition(
        "fix_z",
        BoundaryCondition::Displacement {
            target: Target::Set("all_z".into()),
            values: [None, None, Some(0.0), None, None, None],
        },
    )
    .unwrap();
    m.add_boundary_condition(
        "fix_lig",
        BoundaryCondition::Displacement {
            target: Target::Set("ligament".into()),
            values: [None, Some(0.0), None, None, None, None],
        },
    )
    .unwrap();
    m.add_boundary_condition(
        "fix_pin_x",
        BoundaryCondition::Displacement {
            target: Target::Set("pin_x".into()),
            values: [Some(0.0), None, None, None, None, None],
        },
    )
    .unwrap();
    m
}

fn secp_initial_fields(
    m: &model::Model,
    w: f64,
    sig0: f64,
    prof: SecpProfile,
    use_eigenstrain: bool,
) -> InitialFields {
    let pts = fem::quadrature::Rule::Hex(3).points();
    let mut stress_map = BTreeMap::new();
    let mut eig_map = BTreeMap::new();
    for (&elbl, el) in m.elements() {
        let mut xyz = [[0.0_f64; 3]; 20];
        for (a, &nid) in el.nodes.iter().enumerate() {
            xyz[a] = m.node(nid).unwrap().xyz;
        }
        let mut s_vals = Vec::with_capacity(pts.len());
        let mut e_vals = Vec::with_capacity(pts.len());
        for pt in &pts {
            let sh = fem::shape::hex20(pt.xi);
            let mut x_gp = 0.0;
            for (a, &n_a) in sh.values().iter().enumerate() {
                x_gp += n_a * xyz[a][0];
            }
            let syy = prof.eval(x_gp, w, sig0);
            s_vals.push([0.0, syy, NU * syy, 0.0, 0.0, 0.0]);
            if use_eigenstrain {
                e_vals.push([
                    NU * (1.0 + NU) / E * syy,
                    -(1.0 - NU * NU) / E * syy,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]);
            }
        }
        stress_map.insert(elbl, s_vals);
        if use_eigenstrain {
            eig_map.insert(elbl, e_vals);
        }
    }
    InitialFields {
        stress: Some(stress_map),
        eigenstrain: use_eigenstrain.then_some(eig_map),
    }
}

fn solve_secp_residual(
    fix: &CrackMeshFixture,
    prof: SecpProfile,
    use_eigenstrain: bool,
) -> FractureStepResult {
    let w = fix.geometry["w"];
    let mat = Material {
        elastic: Some(Elastic::Isotropic {
            young: E,
            poisson: NU,
        }),
        ..Material::default()
    };
    let mut m = secp_model_and_bcs(fix, mat);
    let mut step = Step::new(
        "Step0",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("fix_z".into());
    step.boundary_conditions.insert("fix_lig".into());
    step.boundary_conditions.insert("fix_pin_x".into());
    m.add_step(step, None).unwrap();

    let init = secp_initial_fields(&m, w, SIGMA_0, prof, use_eigenstrain);
    let ctx = FieldCraftContext::from_model(&m, "Step0", &[], !use_eigenstrain).unwrap();
    let residual = if use_eigenstrain {
        ResidualFormulation::EigenstrainGradient {
            include_j_init: true,
        }
    } else {
        ResidualFormulation::InitialStateJ7J8 {
            baseline: None,
            omit_j7_j8_front_elems: false,
        }
    };
    let domain = PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 6,
            summary_ring_range: if use_eigenstrain { (2, 5) } else { (3, 6) },
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            residual,
            include_j_therm: false,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let mut out: Option<FractureStepResult> = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        if out.is_none() {
            out = Some(
                domain
                    .evaluate_j(snap, StepMetadata { step_index: 0 })
                    .map_err(|e| solver::Error::Invalid(e.to_string()))?,
            );
        }
        Ok(())
    };
    let res = solve_nonlinear_with(
        &m,
        Some("Step0"),
        &Limits::default(),
        NonlinearOptions {
            initial: Some(&init),
            observer: Some(&mut observer),
        },
    )
    .unwrap();
    let step0 = res.nonlinear.as_ref().unwrap().step0.as_ref().unwrap();
    assert!(
        step0.iterations.last().unwrap().force < 1.0e-8,
        "Step-0 residual norm must be < 1e-8, got {}",
        step0.iterations.last().unwrap().force
    );
    out.unwrap()
}

fn solve_secp_face_pressure(fix: &CrackMeshFixture, prof: SecpProfile) -> FractureStepResult {
    let w = fix.geometry["w"];
    let mat = Material {
        elastic: Some(Elastic::Isotropic {
            young: E,
            poisson: NU,
        }),
        ..Material::default()
    };
    let mut m = secp_model_and_bcs(fix, mat);
    let mut step = Step::new(
        "Face",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("fix_z".into());
    step.boundary_conditions.insert("fix_lig".into());
    step.boundary_conditions.insert("fix_pin_x".into());
    let cf_faces: Vec<ElementFace> = fix.face_sets["crack_face"]
        .iter()
        .map(|&(element, face)| ElementFace { element, face })
        .collect();
    let tset = apply_consistent_face_tractions(
        &mut m,
        &mut step,
        &cf_faces,
        FaceTractionField::pressure(move |xyz| prof.eval(xyz[0], w, SIGMA_0)),
        "cf_res",
    )
    .unwrap();
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model_with_tractions(&m, "Face", &[], &[&tset], false)
        .unwrap();
    let domain = PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 5,
            summary_ring_range: (2, 5),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let mut out: Option<FractureStepResult> = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        out = Some(
            domain
                .evaluate_j(snap, StepMetadata { step_index: 0 })
                .map_err(|e| solver::Error::Invalid(e.to_string()))?,
        );
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("Face"),
        &Limits::default(),
        NonlinearOptions {
            initial: None,
            observer: Some(&mut observer),
        },
    )
    .unwrap();
    out.unwrap()
}

#[test]
fn bm05_secp_residual_p2_and_cosine_step0_and_superposition() {
    // Exact 3-term Glinka-Shen / Tada SECP weight-function targets
    let cases = [
        (0.1_f64, SecpProfile::P2, 0.7955_f64, "bm05_secp_aw01_p2"),
        (0.2_f64, SecpProfile::P2, 0.5700_f64, "bm05_secp_aw02_p2"),
        (0.1_f64, SecpProfile::Cosine, 1.0856_f64, "bm05_secp_aw01_cos"),
        (0.2_f64, SecpProfile::Cosine, 0.9517_f64, "bm05_secp_aw02_cos"),
        (0.3_f64, SecpProfile::Cosine, 0.7300_f64, "bm05_secp_aw03_cos"),
    ];

    for (aw, prof, y_exact, golden_name) in cases {
        let w = 100.0;
        let a = aw * w;
        let fix = build_secp_hex20(w, 200.0, 20.0, a, 8);

        let res_j78 = solve_secp_residual(&fix, prof, false);
        let res_eig = solve_secp_residual(&fix, prof, true);
        let res_face = solve_secp_face_pressure(&fix, prof);

        for (label, res) in [("J7+J8", &res_j78), ("Eigen", &res_eig)] {
            let spread = res.stations[0].ring_spread_pct.unwrap();
            assert!(
                spread < 1.5,
                "{golden_name} {label}: ring spread {spread:.3}% >= 1.5%"
            );
            let y_num = res.stations[0].k_j / (SIGMA_0 * (PI * a).sqrt());
            let err_wc = (y_num - y_exact).abs() / y_exact;
            assert!(
                err_wc < 0.015,
                "{golden_name} {label}: Y={y_num:.4} vs Wu&Carlsson={y_exact:.4} (err={:.2}%)",
                100.0 * err_wc
            );
            let err_face = (res.stations[0].k_j - res_face.stations[0].k_j).abs()
                / res_face.stations[0].k_j.abs();
            assert!(
                err_face < 0.015,
                "{golden_name} {label}: K_J={:.2} vs J_face={:.2} (err={:.2}%)",
                res.stations[0].k_j,
                res_face.stations[0].k_j,
                100.0 * err_face
            );
        }

        let golden: Warp3dGoldenFixture = load_json_verified(MANIFEST_WARP3D, golden_name).unwrap();
        let j_w3d = golden.stations[0].j_avg;
        let err_w3d = (res_j78.stations[0].j_mean - j_w3d).abs() / j_w3d.abs();
        assert!(
            err_w3d < 0.015,
            "{golden_name}: J={:.6} vs WARP3D={j_w3d:.6} (err={:.2}%)",
            res_j78.stations[0].j_mean,
            100.0 * err_w3d
        );
    }

    // Step-0 + Step-1 combined tension superposition (a/W = 0.2, cosine)
    let w = 100.0;
    let a = 20.0;
    let fix = build_secp_hex20(w, 200.0, 20.0, a, 6);
    let mat = Material {
        elastic: Some(Elastic::Isotropic {
            young: E,
            poisson: NU,
        }),
        ..Material::default()
    };
    let mut m = secp_model_and_bcs(&fix, mat);
    m.add_load(
        "tension",
        model::Load::Pressure {
            set: "load_end".into(),
            magnitude: -50.0,
        },
    )
    .unwrap();
    let mut step = Step::new(
        "Combined",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("fix_z".into());
    step.boundary_conditions.insert("fix_lig".into());
    step.boundary_conditions.insert("fix_pin_x".into());
    step.loads.insert("tension".into());
    m.add_step(step, None).unwrap();

    let init = secp_initial_fields(&m, w, SIGMA_0, SecpProfile::Cosine, false);
    let ctx = FieldCraftContext::from_model(&m, "Combined", &[], true).unwrap();
    let dom0 = PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 5,
            summary_ring_range: (2, 5),
            symmetry: SymmetryPlane::CrackPlaneX2,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            residual: ResidualFormulation::InitialStateJ7J8 {
                baseline: None,
                omit_j7_j8_front_elems: false,
            },
            include_j_therm: false,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let mut dom_with_base: Option<PreparedDomain> = None;
    let mut k_res = 0.0;
    let mut k_comb = 0.0;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        if snap.increment() == 0 {
            let r0 = dom0
                .evaluate_j(snap, StepMetadata { step_index: 0 })
                .map_err(|e| solver::Error::Invalid(e.to_string()))?;
            k_res = r0.stations[0].k_j;
            let b: InitialStateBaseline = dom0
                .capture_baseline(snap)
                .map_err(|e| solver::Error::Invalid(e.to_string()))?;
            dom_with_base = Some(
                dom0.with_residual(ResidualFormulation::InitialStateJ7J8 {
                    baseline: Some(b),
                    omit_j7_j8_front_elems: false,
                })
                .map_err(|e| solver::Error::Invalid(e.to_string()))?,
            );
        } else if let Some(ref db) = dom_with_base {
            let r1 = db
                .evaluate_j(snap, StepMetadata { step_index: 1 })
                .map_err(|e| solver::Error::Invalid(e.to_string()))?;
            k_comb = r1.stations[0].k_j;
        }
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("Combined"),
        &Limits::default(),
        NonlinearOptions {
            initial: Some(&init),
            observer: Some(&mut observer),
        },
    )
    .unwrap();

    // Pure mechanical tension K_I at a/W=0.2, sigma=50 MPa: Y_uni(0.2)=1.3673
    let k_mech_exact = 50.0 * 1.3673 * (PI * a).sqrt();
    let err_sup = (k_comb - (k_res + k_mech_exact)).abs() / k_comb.abs();
    assert!(
        err_sup < 0.015,
        "superposition K_comb={k_comb:.2} vs K_res+K_mech={:.2} (err={:.2}%)",
        k_res + k_mech_exact,
        100.0 * err_sup
    );
}

#[test]
fn bm05_butt_weld_surface_crack_gadallah_superposition() {
    let fix: CrackMeshFixture =
        load_gzip_json_verified(MANIFEST_MESHES, "bm03_plate_at02_ac02").unwrap();
    let t = fix.geometry["t"];
    let a = fix.geometry["a"];
    let c = fix.geometry["c"];

    let eval_plate = |mode: u8| -> FractureStepResult {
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
            "Weld",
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

        let mut tsets = Vec::new();
        if mode == 2 {
            let cf_faces: Vec<ElementFace> = fix.face_sets["crack_face"]
                .iter()
                .map(|&(element, face)| ElementFace { element, face })
                .collect();
            tsets.push(
                apply_consistent_face_tractions(
                    &mut m,
                    &mut step,
                    &cf_faces,
                    FaceTractionField::pressure(move |xyz| {
                        let zt = xyz[2] / t;
                        SIGMA_0 * (1.0 - 6.0 * zt + 6.0 * zt * zt)
                    }),
                    "cf_weld",
                )
                .unwrap(),
            );
        }
        m.add_step(step, None).unwrap();

        let init = if mode == 2 {
            None
        } else {
            let pts = fem::quadrature::Rule::Hex(3).points();
            let mut stress_map = BTreeMap::new();
            let mut eig_map = BTreeMap::new();
            for (&elbl, el) in m.elements() {
                let mut xyz = [[0.0_f64; 3]; 20];
                for (k, &nid) in el.nodes.iter().enumerate() {
                    xyz[k] = m.node(nid).unwrap().xyz;
                }
                let mut s_vals = Vec::with_capacity(pts.len());
                let mut e_vals = Vec::with_capacity(pts.len());
                for pt in &pts {
                    let sh = fem::shape::hex20(pt.xi);
                    let mut z_gp = 0.0;
                    for (k, &n_k) in sh.values().iter().enumerate() {
                        z_gp += n_k * xyz[k][2];
                    }
                    let zt = z_gp / t;
                    let syy = SIGMA_0 * (1.0 - 6.0 * zt + 6.0 * zt * zt);
                    s_vals.push([0.0, syy, 0.0, 0.0, 0.0, 0.0]);
                    if mode == 1 {
                        e_vals.push([NU / E * syy, -1.0 / E * syy, NU / E * syy, 0.0, 0.0, 0.0]);
                    }
                }
                stress_map.insert(elbl, s_vals);
                if mode == 1 {
                    eig_map.insert(elbl, e_vals);
                }
            }
            Some(InitialFields {
                stress: Some(stress_map),
                eigenstrain: (mode == 1).then_some(eig_map),
            })
        };

        let tset_refs: Vec<_> = tsets.iter().collect();
        let ctx = FieldCraftContext::from_model_with_tractions(
            &m,
            "Weld",
            &[],
            &tset_refs,
            mode == 0,
        )
        .unwrap();
        let residual = match mode {
            0 => ResidualFormulation::InitialStateJ7J8 {
                baseline: None,
                omit_j7_j8_front_elems: false,
            },
            1 => ResidualFormulation::EigenstrainGradient {
                include_j_init: true,
            },
            _ => ResidualFormulation::None,
        };
        let domain = PreparedDomain::new(
            &ctx,
            DomainConfig {
                front_nodes: fix.front_nodes.clone(),
                closed_loop: false,
                front_order: FrontOrder::Quadratic,
                crack_plane_normal: [0.0, 1.0, 0.0],
                advance_hint: AdvanceHint::AwayFromPoint([0.0, 0.0, 0.0]),
                q_profile: QProfile::PointwiseStation {
                    style: PointwiseStyle::Auto,
                    order: FrontQOrder::Linear,
                    include_midside_stations: false,
                },
                min_ring: 1,
                max_ring: fix.n_rings,
                summary_ring_range: (if mode == 0 { 3 } else { 2 }, fix.n_rings),
                symmetry: SymmetryPlane::QuarterX2X3,
                kinematics: KinematicsMode::SmallStrain,
                plane_constraint: PlaneConstraint::PlaneStrain,
                residual,
                include_j_therm: false,
                ..DomainConfig::default()
            },
        )
        .unwrap();

        let mut out = None;
        let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
            out = Some(
                domain
                    .evaluate_j(snap, StepMetadata { step_index: 0 })
                    .map_err(|e| solver::Error::Invalid(e.to_string()))?,
            );
            Ok(())
        };
        let res = solve_nonlinear_with(
            &m,
            Some("Weld"),
            &Limits::default(),
            NonlinearOptions {
                initial: init.as_ref(),
                observer: Some(&mut observer),
            },
        )
        .unwrap();
        if mode == 0 {
            let step0 = res.nonlinear.as_ref().unwrap().step0.as_ref().unwrap();
            assert!(step0.iterations.last().unwrap().force < 1.0e-8);
        }
        out.unwrap()
    };

    let r_eig = eval_plate(1);
    let r_face = eval_plate(2);

    for (seig, sface) in r_eig.stations.iter().zip(&r_face.stations) {
        let [x, _, z] = seig.coords;
        let phi_deg = (z / a).atan2(x / c).to_degrees();
        if phi_deg < 5.0 - 1.0e-6 {
            continue;
        }
        let err_eig = (seig.k_j - sface.k_j).abs() / sface.k_j.abs();
        assert!(
            err_eig < 0.015,
            "butt-weld phi={phi_deg:.1}: Eigen K={:.2} vs J_face={:.2} (err={:.2}%)",
            seig.k_j,
            sface.k_j,
            100.0 * err_eig
        );
    }
    let golden: Warp3dGoldenFixture =
        load_json_verified(MANIFEST_WARP3D, "bm05_butt_weld_at02_ac02_p2").unwrap();
    for gst in &golden.stations {
        let st = &r_eig.stations[gst.station_index];
        let err_w3d = (st.j_mean - gst.j_avg).abs() / gst.j_avg.abs();
        assert!(
            err_w3d < 0.015,
            "butt-weld station {}: J={:.6} vs WARP3D={:.6} (err={:.2}%)",
            gst.station_index,
            st.j_mean,
            gst.j_avg,
            100.0 * err_w3d
        );
    }
}

#[test]
#[ignore]
fn bm05b_nonproportional_cosine_epfm_history() {
    let w = 100.0;
    let a = 20.0;
    let fix = build_secp_hex20(w, 200.0, 20.0, a, 8);

    // 50-point log-spaced Ramberg-Osgood Flow::Table starting at 0.90 * sigma_y (n = 10)
    let s_start = 0.90 * SIGMA_Y;
    let sig_max = 2.50 * SIGMA_Y;
    let eps_0 = SIGMA_Y / E;
    let ep_start = (s_start / SIGMA_Y).powf(10.0);
    let mut points = Vec::with_capacity(51);
    points.push(HardeningPoint {
        strain: 0.0,
        stress: s_start,
    });
    for i in 1..=50 {
        let frac = (i as f64) / 50.0;
        let sig = s_start * (sig_max / s_start).powf(frac);
        let ep = eps_0 * ((sig / SIGMA_Y).powf(10.0) - ep_start);
        points.push(HardeningPoint {
            strain: ep,
            stress: sig,
        });
    }

    let mat = Material {
        elastic: Some(Elastic::Isotropic {
            young: E,
            poisson: NU,
        }),
        plastic: Some(Plastic::Table { points }),
        ..Material::default()
    };
    let mut m = secp_model_and_bcs(&fix, mat);

    // Miller plane-strain SECP limit load at L_r = 1.0
    let ab = a / (w - a);
    let eta = (1.0 + ab * ab).sqrt() - ab;
    let sigma_limit = 1.455 * eta * (1.0 - a / w) * SIGMA_Y;
    m.add_load(
        "tension",
        model::Load::Pressure {
            set: "load_end".into(),
            magnitude: -sigma_limit,
        },
    )
    .unwrap();

    let mut step = Step::new(
        "BM05b",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 0.01,
            max_increment: 0.01,
            max_increments: 120,
            load_path: Some(vec![[0.0, 0.0], [0.4, 1.0], [0.7, 0.5], [1.0, 1.1]]),
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("fix_z".into());
    step.boundary_conditions.insert("fix_lig".into());
    step.boundary_conditions.insert("fix_pin_x".into());
    step.loads.insert("tension".into());
    m.add_step(step, None).unwrap();

    let init = secp_initial_fields(&m, w, 0.8 * SIGMA_Y, SecpProfile::Cosine, false);
    let ctx = FieldCraftContext::from_model(&m, "BM05b", &[], true).unwrap();
    let make_dom = |include_j_init: bool| {
        PreparedDomain::new(
            &ctx,
            DomainConfig {
                front_nodes: fix.front_nodes.clone(),
                closed_loop: false,
                front_order: FrontOrder::Quadratic,
                crack_plane_normal: [0.0, 1.0, 0.0],
                advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
                q_profile: QProfile::UniformFrontAdvance,
                min_ring: 1,
                max_ring: if include_j_init { 6 } else { 10 },
                summary_ring_range: if include_j_init { (2, 6) } else { (1, 10) },
                symmetry: SymmetryPlane::CrackPlaneX2,
                kinematics: KinematicsMode::SmallStrain,
                plane_constraint: PlaneConstraint::PlaneStrain,
                residual: if include_j_init {
                    ResidualFormulation::InitialStateJ7J8 {
                        baseline: None,
                        omit_j7_j8_front_elems: false,
                    }
                } else {
                    ResidualFormulation::None
                },
                include_j_therm: false,
                ..DomainConfig::default()
            },
        )
        .unwrap()
    };
    let dom_on = make_dom(true);
    let dom_off = make_dom(false);

    let mut wp_peak = 0.0_f64;
    let mut wp_last = 0.0_f64;
    let mut prev_lf = 0.0_f64;
    let mut has_unloaded = false;
    let mut max_spread_off = 0.0_f64;
    let mut saw_step0_yield = false;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        let mut max_wp = 0.0_f64;
        for &elbl in dom_on.halo_elements() {
            for gp in snap.element_gauss_points(elbl)? {
                max_wp = max_wp.max(gp.w_plastic_0);
            }
        }
        let lf = snap.load_factor();
        if snap.increment() > 0 && lf < prev_lf - 1.0e-12 {
            has_unloaded = true;
        }
        let on_ramp = snap.increment() == 0 || (!has_unloaded && lf > prev_lf);
        prev_lf = lf;
        if snap.increment() == 0 {
            saw_step0_yield = max_wp > 0.0;
        }
        if on_ramp {
            let r_off = dom_off
                .evaluate_j(snap, StepMetadata { step_index: 0 })
                .map_err(|e| solver::Error::Invalid(e.to_string()))?;
            max_spread_off = max_spread_off.max(r_off.stations[0].ring_spread_pct.unwrap_or(0.0));
        }
        if lf <= 1.0 + 1.0e-12 {
            wp_peak = wp_peak.max(max_wp);
        }
        wp_last = max_wp;

        assert!(matches!(
            dom_on.evaluate_interaction(snap, StepMetadata { step_index: 0 }),
            Err(FractureError::MechanicalOnlyViolation(_))
        ));
        let all = dom_on
            .evaluate_all(snap, StepMetadata { step_index: 0 })
            .map_err(|e| solver::Error::Invalid(e.to_string()))?;
        assert!(matches!(
            all.stations[0].interaction,
            InteractionOutcome::Inapplicable(_)
        ));
        if on_ramp {
            let spread_on = all.stations[0].ring_spread_pct.unwrap();
            assert!(
                spread_on < 2.0,
                "BM-05b inc={} L_r={lf:.3}: J_mod spread {spread_on:.3}% >= 2.0%",
                snap.increment(),
            );
        }
        Ok(())
    };

    solve_nonlinear_with(
        &m,
        Some("BM05b"),
        &Limits::default(),
        NonlinearOptions {
            initial: Some(&init),
            observer: Some(&mut observer),
        },
    )
    .unwrap();

    assert!(saw_step0_yield, "Step 0 residual field must induce crack-tip yielding");
    assert!(
        max_spread_off > 30.0,
        "BM-05b omitting J_init must diverge > 30%, got {max_spread_off:.2}%"
    );
    assert!(wp_last > wp_peak, "reload to L_r=1.1 must grow plastic work");
}
