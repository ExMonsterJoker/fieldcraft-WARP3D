//! Stage 0 scaffolding, snapshot boundary, FieldCraft adapter, and verification utility tests.

mod common;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::Write;

use fem::snapshot::{GaussPointData, GaussPointSnapshot};
use flate2::Compression;
use flate2::write::GzEncoder;
use fracture_engine::{
    AdvanceHint, AnalyticalSnapshot, DomainConfig, DomainSubsetCache, FaceTractionField, FieldCraftContext, FractureError, FrontOrder,
    InitialStateBaseline, InteractionOutcome, KinematicsMode, PlaneConstraint, PreparedDomain, QProfile, ResidualFormulation, StepMetadata,
    SymmetryPlane, apply_consistent_face_tractions,
};
use model::{BoundaryCondition, Elastic, ElementFace, Load, Material, NonlinearStatic, Procedure, Set, Step, Target};
use sha2::{Digest, Sha256};
use solver::{Limits, NonlinearOptions, solve_nonlinear_with};

use crate::common::{build_hex8_block, build_single_hex20_brick, load_manifest, observed_order_p, ring_spread_pct, three_grid_gci, verify_sha256};

fn isotropic_steel() -> Material {
    Material { elastic: Some(Elastic::Isotropic { young: 210_000.0, poisson: 0.3 }), ..Material::default() }
}

fn zero_gp(xyz: [f64; 3]) -> GaussPointData {
    GaussPointData {
        xyz_ref: xyz,
        f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        sigma: [0.0; 6],
        w_elastic_0: 0.0,
        w_plastic_0: 0.0,
        plastic_strain: 0.0,
        eps_thermal: [0.0; 6],
        eps_initial: [0.0; 6],
    }
}

struct CountingSnapshot<'a> {
    inner: &'a dyn GaussPointSnapshot,
    elem_queries: RefCell<BTreeMap<u32, usize>>,
    node_queries: RefCell<BTreeMap<u32, usize>>,
}

impl<'a> CountingSnapshot<'a> {
    fn new(inner: &'a dyn GaussPointSnapshot) -> Self {
        Self { inner, elem_queries: RefCell::new(BTreeMap::new()), node_queries: RefCell::new(BTreeMap::new()) }
    }
}

impl GaussPointSnapshot for CountingSnapshot<'_> {
    fn load_factor(&self) -> f64 {
        self.inner.load_factor()
    }

    fn increment(&self) -> usize {
        self.inner.increment()
    }

    fn element_gauss_points(&self, elem_label: u32) -> fem::Result<Vec<GaussPointData>> {
        *self.elem_queries.borrow_mut().entry(elem_label).or_insert(0) += 1;
        self.inner.element_gauss_points(elem_label)
    }

    fn node_displacement(&self, node_label: u32) -> Option<[f64; 3]> {
        *self.node_queries.borrow_mut().entry(node_label).or_insert(0) += 1;
        self.inner.node_displacement(node_label)
    }
}

#[test]
fn domain_subset_cache_queries_each_element_and_node_once() {
    let (model, _) = build_hex8_block(2, 1, 1, 2.0, 1.0, 1.0, isotropic_steel());
    let ctx = FieldCraftContext::from_model(&model, "none", &[], false).unwrap_or_else(|_| {
        // Build directly when model has no step yet
        let mut m = model.clone();
        let step = Step::new("s1", Procedure::Static {});
        m.add_step(step, None).unwrap();
        FieldCraftContext::from_model(&m, "s1", &[], false).unwrap()
    });

    let snap = AnalyticalSnapshot::from_fields(&ctx, 1.0, 1, zero_gp, |xyz| xyz).unwrap();
    let counting = CountingSnapshot::new(&snap);

    // Pass duplicate element labels intentionally
    let cache = DomainSubsetCache::populate(&ctx, &[2, 1, 2, 1], &counting).unwrap();
    assert_eq!(cache.element_count(), 2);
    assert_eq!(cache.node_count(), 12);
    for count in counting.elem_queries.borrow().values() {
        assert_eq!(*count, 1, "each element must be queried strictly once");
    }
    for count in counting.node_queries.borrow().values() {
        assert_eq!(*count, 1, "each node must be queried strictly once");
    }
}

#[test]
fn domain_subset_cache_rejects_rule_point_count_mismatch() {
    let mut m = build_single_hex20_brick(1.0, 1.0, 1.0, isotropic_steel());
    m.add_step(Step::new("s1", Procedure::Static {}), None).unwrap();
    let ctx = FieldCraftContext::from_model(&m, "s1", &[], false).unwrap();

    let mut bad_snap = AnalyticalSnapshot::new(1.0, 1);
    bad_snap.insert_element(1, vec![zero_gp([0.5, 0.5, 0.5]); 8]); // Expected 27 for Hex20 Full
    for n in 1..=20 {
        bad_snap.insert_node_displacement(n, [0.0; 3]);
    }

    let err = DomainSubsetCache::populate(&ctx, &[1], &bad_snap).unwrap_err();
    assert_eq!(err, FractureError::RulePointCountMismatch { elem_label: 1, expected: 27, actual: 8 });
}

#[test]
fn analytical_snapshot_from_fields_interpolates_hex8_and_hex20_gps() {
    let mut m8 = build_hex8_block(1, 1, 1, 2.0, 3.0, 4.0, isotropic_steel()).0;
    m8.add_step(Step::new("s1", Procedure::Static {}), None).unwrap();
    let ctx8 = FieldCraftContext::from_model(&m8, "s1", &[], false).unwrap();
    let snap8 = AnalyticalSnapshot::from_fields(&ctx8, 0.5, 1, zero_gp, |xyz| xyz).unwrap();
    let pts8 = snap8.element_gauss_points(1).unwrap();
    assert_eq!(pts8.len(), 8);
    let centroid8 = pts8.iter().fold([0.0; 3], |acc, p| [acc[0] + p.xyz_ref[0], acc[1] + p.xyz_ref[1], acc[2] + p.xyz_ref[2]]);
    assert!((centroid8[0] / 8.0 - 1.0).abs() < 1e-12);
    assert!((centroid8[1] / 8.0 - 1.5).abs() < 1e-12);
    assert!((centroid8[2] / 8.0 - 2.0).abs() < 1e-12);

    let mut m20 = build_single_hex20_brick(2.0, 3.0, 4.0, isotropic_steel());
    m20.add_step(Step::new("s1", Procedure::Static {}), None).unwrap();
    let ctx20 = FieldCraftContext::from_model(&m20, "s1", &[], false).unwrap();
    let snap20 = AnalyticalSnapshot::from_fields(&ctx20, 0.5, 1, zero_gp, |xyz| xyz).unwrap();
    let pts20 = snap20.element_gauss_points(1).unwrap();
    assert_eq!(pts20.len(), 27);
    let centroid20 = pts20.iter().fold([0.0; 3], |acc, p| [acc[0] + p.xyz_ref[0], acc[1] + p.xyz_ref[1], acc[2] + p.xyz_ref[2]]);
    assert!((centroid20[0] / 27.0 - 1.0).abs() < 1e-12);
    assert!((centroid20[1] / 27.0 - 1.5).abs() < 1e-12);
    assert!((centroid20[2] / 27.0 - 2.0).abs() < 1e-12);
}

#[test]
fn initial_state_baseline_capture_and_validation() {
    let mut m = build_hex8_block(1, 1, 1, 1.0, 1.0, 1.0, isotropic_steel()).0;
    m.add_step(Step::new("s1", Procedure::Static {}), None).unwrap();
    let ctx = FieldCraftContext::from_model(&m, "s1", &[], false).unwrap();

    let snap0 = AnalyticalSnapshot::from_fields(
        &ctx,
        0.0,
        0,
        |xyz| {
            let mut gp = zero_gp(xyz);
            gp.w_plastic_0 = 12.5;
            gp
        },
        |_| [0.0; 3],
    )
    .unwrap();
    let baseline = InitialStateBaseline::capture(&ctx, &[1], &snap0).unwrap();
    assert_eq!(baseline.captured_increment(), 0);
    assert_eq!(baseline.w_plastic_0(1).unwrap(), &[12.5; 8]);

    // Same increment must be rejected
    let cache0 = DomainSubsetCache::populate(&ctx, &[1], &snap0).unwrap();
    assert_eq!(
        baseline.validate_against_cache(&cache0).unwrap_err(),
        FractureError::InvalidBaselineIncrement { baseline_increment: 0, snapshot_increment: 0 }
    );

    // Strictly later increment succeeds
    let snap1 = AnalyticalSnapshot::from_fields(&ctx, 1.0, 1, zero_gp, |_| [0.0; 3]).unwrap();
    let cache1 = DomainSubsetCache::populate(&ctx, &[1], &snap1).unwrap();
    baseline.validate_against_cache(&cache1).unwrap();
}

#[test]
fn consistent_face_tractions_quad4_and_quad8_exact_polynomial_resultants() {
    // Hex20 brick on [0, 2] x [0, 1] x [0, 1], face 1 is z = 0 (outward normal = [0, 0, -1])
    let mut m = build_single_hex20_brick(2.0, 1.0, 1.0, isotropic_steel());
    let mut step = Step::new("s1", Procedure::Static {});
    let faces = [ElementFace { element: 1, face: 1 }];

    // Cubic pressure p(x) = 10 + 3*x + 2*x^2 + 1.5*x^3 on x in [0, 2], y in [0, 1]
    // Exact total force along +z (since outward normal is -z, t = -p * n = +p * e_z):
    // ∫_0^2 (10 + 3x + 2x^2 + 1.5x^3) dx = [10x + 1.5x^2 + (2/3)x^3 + (1.5/4)x^4]_0^2
    // = 20 + 6 + 16/3 + 6 = 37.333333333333336
    let field = FaceTractionField::pressure(|xyz| {
        let x = xyz[0];
        10.0 + 3.0 * x + 2.0 * x * x + 1.5 * x * x * x
    });

    let token = apply_consistent_face_tractions(&mut m, &mut step, &faces, field, "cf").unwrap();
    assert_eq!(token.faces(), &[(1, 0)]);
    assert_eq!(token.registered_load_names().len(), 8);

    let mut total_fz = 0.0_f64;
    for load_name in token.registered_load_names() {
        if let Some(Load::Force { vector, .. }) = m.load(load_name) {
            total_fz += vector[2];
        }
    }
    let expected_fz = 20.0 + 6.0 + 16.0 / 3.0 + 6.0;
    assert!((total_fz - expected_fz).abs() < 1e-11, "total_fz={total_fz}, expected={expected_fz}");
}

#[test]
fn load_schedule_and_unsupported_load_paths_guard() {
    let mut m = build_hex8_block(1, 1, 1, 1.0, 1.0, 1.0, isotropic_steel()).0;
    m.add_set("cf_face", Set { faces: vec![ElementFace { element: 1, face: 1 }], ..Set::default() }).unwrap();
    m.add_load("p_cf", Load::Pressure { set: "cf_face".into(), magnitude: 10.0 }).unwrap();

    // Valid per-load load_paths without step load_path
    let mut nl = NonlinearStatic::default();
    nl.load_paths.insert("p_cf".into(), vec![[0.0, 0.0], [0.5, 1.0], [1.0, 1.0]]);
    let mut step = Step::new("s1", Procedure::NonlinearStatic(nl.clone()));
    step.loads.insert("p_cf".into());
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model(&m, "s1", &["p_cf"], false).unwrap();
    assert_eq!(ctx.crack_faces.len(), 1);
    assert!((ctx.crack_faces[0].schedule.evaluate(0.25) - 0.5).abs() < 1e-12);
    assert!((ctx.crack_faces[0].schedule.evaluate(0.75) - 1.0).abs() < 1e-12);

    // Invalid: model-level load amplitude on a crack-face load
    m.add_amplitude(
        "amp1",
        model::Amplitude::Tabular { points: vec![model::AmplitudePoint { time: 0.0, value: 0.0 }, model::AmplitudePoint { time: 1.0, value: 1.0 }].into() },
    )
    .unwrap();
    m.set_load_amplitude("p_cf", Some("amp1")).unwrap();
    let err = FieldCraftContext::from_model(&m, "s1", &["p_cf"], false).unwrap_err();
    assert!(matches!(err, FractureError::UnsupportedLoadSchedule { .. } | FractureError::ModelError(_)));
}

#[test]
fn verification_helpers_and_manifest_round_trip() {
    // observed_order_p: exact 2nd-order convergence (error drops by 4x when h halves)
    let p = observed_order_p(1.01, 1.04, 1.0, 2.0);
    assert!((p - 2.0).abs() < 1e-12);

    // three_grid_gci: 2nd-order sequence with r21 = r32 = 2.0
    let gci = three_grid_gci(1.01, 1.04, 1.16, 2.0, 2.0, 1.25).unwrap();
    assert!((gci.p - 2.0).abs() < 1e-10);
    assert!((gci.extrapolated - 1.0).abs() < 1e-10);

    // ring_spread_pct
    assert!(ring_spread_pct(&[10.0]).is_none());
    let spread = ring_spread_pct(&[9.9, 10.0, 10.1]).unwrap();
    assert!((spread - 2.0).abs() < 1e-12);

    // Populated fixture manifests parse cleanly and respect the 25 MiB budget
    let meshes = load_manifest("crates/fracture_engine/tests/fixtures/meshes/manifest.json").unwrap();
    assert_eq!(meshes.schema_version, 1);
    assert!(!meshes.entries.is_empty());
    let total_mesh_bytes: u64 = meshes.entries.iter().filter_map(|e| e.bytes).sum();
    let max_bytes = meshes.max_total_bytes.unwrap_or(26_214_400);
    assert!(total_mesh_bytes <= max_bytes, "mesh fixtures {total_mesh_bytes} exceed max_total_bytes {max_bytes}");

    let goldens = load_manifest("crates/fracture_engine/tests/fixtures/warp3d_golden/manifest.json").unwrap();
    assert_eq!(goldens.schema_version, 1);
    assert!(!goldens.entries.is_empty());

    // Gzip + SHA-256 verification round-trip
    let payload = br#"{"hello":"world"}"#;
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(payload).unwrap();
    let gz = enc.finish().unwrap();
    let digest = Sha256::digest(&gz);
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    verify_sha256(&gz, &hex).unwrap();
    assert!(verify_sha256(&gz, "0000").is_err());
}

#[test]
fn end_to_end_solver_with_consistent_face_tractions_and_cache() {
    let (mut m, nodes) = build_hex8_block(1, 1, 1, 1.0, 1.0, 1.0, isotropic_steel());
    let mut z0_nodes = Vec::new();
    for ix in 0..=1 {
        for iy in 0..=1 {
            z0_nodes.push(nodes[&(ix, iy, 0)]);
        }
    }
    m.add_set("fix_z0", Set { nodes: z0_nodes, ..Set::default() }).unwrap();
    m.add_boundary_condition(
        "bc_z0",
        BoundaryCondition::Displacement { target: Target::Set("fix_z0".into()), values: [Some(0.0), Some(0.0), Some(0.0), None, None, None] },
    )
    .unwrap();

    let mut step =
        Step::new("Step1", Procedure::NonlinearStatic(NonlinearStatic { initial_increment: 1.0, max_increments: 5, ..NonlinearStatic::default() }));
    step.output.clear();
    step.boundary_conditions.insert("bc_z0".into());

    // Apply uniform pressure p = 10.0 on top face (z = 1, face 2)
    let token =
        apply_consistent_face_tractions(&mut m, &mut step, &[ElementFace { element: 1, face: 2 }], FaceTractionField::pressure(|_| 10.0), "top_p")
            .unwrap();
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model_with_tractions(&m, "Step1", &[], &[&token], false).unwrap();

    let mut observed_steps = 0_usize;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        let cache = DomainSubsetCache::populate(&ctx, &[1], snap).map_err(|e| solver::Error::Invalid(e.to_string()))?;
        assert_eq!(cache.element_count(), 1);
        observed_steps += 1;
        Ok(())
    };

    let _res = solve_nonlinear_with(
        &m,
        Some("Step1"),
        &Limits::default(),
        NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() },
    )
    .unwrap();
    assert_eq!(observed_steps, 1);
}

#[test]
fn evaluate_all_queries_each_halo_element_once_under_combined_thermal_and_traction() {
    let fix = common::build_secp_hex20(100.0, 200.0, 20.0, 20.0, 6);
    let mut m = fix.to_model(isotropic_steel());
    let mut step =
        Step::new("Step1", Procedure::NonlinearStatic(NonlinearStatic { initial_increment: 1.0, max_increments: 1, ..NonlinearStatic::default() }));
    step.output.clear();
    let cf_faces: Vec<ElementFace> = fix.face_sets["crack_face"].iter().map(|&(element, face)| ElementFace { element, face }).collect();
    let token = apply_consistent_face_tractions(&mut m, &mut step, &cf_faces, FaceTractionField::pressure(|_| 25.0), "crack_face_p").unwrap();
    m.add_step(step, None).unwrap();

    let ctx = FieldCraftContext::from_model_with_tractions(&m, "Step1", &[], &[&token], false).unwrap();
    let dom = PreparedDomain::new(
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
            residual: ResidualFormulation::None,
            include_j_therm: true,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let snap = AnalyticalSnapshot::from_fields(
        &ctx,
        1.0,
        1,
        |xyz| {
            let mut gp = zero_gp(xyz);
            gp.eps_thermal = [1.0e-4 * (xyz[0] / 100.0), 1.0e-4 * (xyz[0] / 100.0), 0.0, 0.0, 0.0, 0.0];
            gp
        },
        |_| [0.0; 3],
    )
    .unwrap();
    let counting = CountingSnapshot::new(&snap);
    let res = dom.evaluate_all(&counting, StepMetadata { step_index: 0 }).unwrap();
    assert!(matches!(res.stations[0].interaction, InteractionOutcome::Computed(_)));

    let elem_queries = counting.elem_queries.borrow();
    assert_eq!(elem_queries.len(), dom.halo_elements().len());
    for &elbl in dom.halo_elements() {
        assert_eq!(elem_queries.get(&elbl).copied(), Some(1), "halo element {elbl} must be queried strictly once in evaluate_all()");
    }
}
