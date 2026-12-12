//! Integration tests for `fieldcraft_engine::native_fracture::run_native_fracture`.

use std::collections::BTreeMap;

use fieldcraft_engine::native_fracture::run_native_fracture;
use fieldcraft_mesh::crack::{CrackMesh, CrackParams, CrackTemplate, MidsidePosition, TipConnectivity, generate_uniform_crack_mesh};
use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Formulation, HardeningPoint, InitialField, Integration, Load, Material, Model,
    NonlinearStatic, Plastic, Procedure, Section, SectionKind, Set, Step, Symmetry, Target,
};
use fieldcraft_solver::Limits;
use fracture_engine::{CrackFrontSpec, CrackFunctionType};

const E_API579A: f64 = 206.843e9;
const NU_API579A: f64 = 0.30;
const SIGMA_YS_API579A: f64 = 413.685e6;
const N_API579A: f64 = 7.0;

fn api579a_steel_material() -> Material {
    let mut points = Vec::with_capacity(60);
    points.push(HardeningPoint { strain: 0.0, stress: 0.10 * SIGMA_YS_API579A });
    for i in 1..55 {
        let frac = 0.15 + (2.50 - 0.15) * ((i - 1) as f64) / 53.0;
        let sigma = frac * SIGMA_YS_API579A;
        let eps_p = 0.002 * frac.powf(N_API579A);
        points.push(HardeningPoint { strain: eps_p, stress: sigma });
    }
    for &frac in &[3.0_f64, 4.0, 5.0, 7.0, 10.0] {
        let sigma = frac * SIGMA_YS_API579A;
        let eps_p = 0.002 * frac.powf(N_API579A);
        points.push(HardeningPoint { strain: eps_p, stress: sigma });
    }
    Material {
        elastic: Some(Elastic::Isotropic { young: E_API579A, poisson: NU_API579A }),
        plastic: Some(Plastic::Table { points }),
        ..Default::default()
    }
}

fn crack_mesh_to_model(mesh: &CrackMesh, mat: Material) -> Model {
    let mut model = Model::default();
    for (idx, &xyz) in mesh.points.iter().enumerate() {
        model.set_node((idx + 1) as u32, xyz).unwrap();
    }
    for (idx, conn) in mesh.elements.iter().enumerate() {
        let nodes: Vec<u32> = conn.iter().map(|&nid| nid + 1).collect();
        model.set_element((idx + 1) as u32, ElementKind::Hex20, nodes).unwrap();
    }

    let mut sets: BTreeMap<String, Set> = BTreeMap::new();
    for (name, nodes) in &mesh.sets.node_sets {
        sets.entry(name.clone()).or_default().nodes = nodes.iter().map(|&n| n + 1).collect();
    }
    for (name, elems) in &mesh.sets.element_sets {
        sets.entry(name.clone()).or_default().elements = elems.iter().map(|&e| e + 1).collect();
    }
    for (name, faces) in &mesh.sets.face_sets {
        sets.entry(name.clone()).or_default().faces = faces.iter().map(|&(e, f)| ElementFace { element: e + 1, face: f }).collect();
    }
    for (name, set) in sets {
        model.add_set(&name, set).unwrap();
    }
    let all_elems: Vec<u32> = (1..=mesh.elements.len() as u32).collect();
    model.add_set("all", Set { elements: all_elems, ..Set::default() }).unwrap();

    model.add_material("Steel", mat).unwrap();
    model
        .add_section(
            "solid",
            Section {
                set: "all".into(),
                material: "Steel".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation { integration: Integration::Reduced, ..Default::default() },
                reference_point: None,
            },
        )
        .unwrap();

    model
        .add_boundary_condition("crack_sym_plane", BoundaryCondition::Symmetry { target: Target::Set("sym_crack_plane".into()), plane: Symmetry::Y })
        .unwrap();
    model
        .add_boundary_condition("crack_sym_midplane", BoundaryCondition::Symmetry { target: Target::Set("sym_midplane".into()), plane: Symmetry::X })
        .unwrap();
    model
        .add_boundary_condition(
            "crack_fix_rigid",
            BoundaryCondition::Displacement { target: Target::Set("fix_rigid_z".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
    model
}

fn plate_surface_model(nonlinear: bool, n_steps: usize) -> Model {
    let t = 0.0254_f64;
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
    let u = generate_uniform_crack_mesh(&params, 2).expect("PlateSurface level 2 mesh");
    let mat = if nonlinear {
        api579a_steel_material()
    } else {
        Material { elastic: Some(Elastic::Isotropic { young: E_API579A, poisson: NU_API579A }), ..Default::default() }
    };
    let mut model = crack_mesh_to_model(&u.mesh, mat);
    model.add_load("tension", Load::Pressure { set: "load_end".into(), magnitude: -0.5 * SIGMA_YS_API579A }).unwrap();
    let proc = if nonlinear {
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0 / (n_steps as f64),
            max_increment: 1.0 / (n_steps as f64),
            max_increments: n_steps as u32,
            max_iterations: 25,
            ..NonlinearStatic::default()
        })
    } else {
        Procedure::Static {}
    };
    let mut step = Step::new("Load", proc);
    step.boundary_conditions.insert("crack_sym_plane".into());
    step.boundary_conditions.insert("crack_sym_midplane".into());
    step.boundary_conditions.insert("crack_fix_rigid".into());
    step.loads.insert("tension".into());
    model.add_step(step, None).unwrap();
    model
}

#[test]
fn native_fracture_plate_surface_static_interaction() {
    let model = plate_surface_model(false, 1);
    let crack = CrackFrontSpec {
        set: "crack_front".into(),
        normal: None,
        symmetric: Some(true),
        rings: Some(3),
        ring_start: Some(1),
        interaction_integral: Some(true),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };

    let sol = run_native_fracture(&model, "Load", Some(&crack), None, &Limits::default()).expect("run_native_fracture static");
    assert_eq!(sol.step1_is_elastic, Some(true));
    assert!(sol.ancestor_results.is_empty());
    assert!(!sol.fracture.is_empty(), "expected non-empty fracture domains");

    let mut saw_free_surface = false;
    let mut interior_count = 0usize;
    for dom in &sol.fracture {
        assert!(dom.j_mean.is_finite() && dom.j_mean > 0.0);
        assert!(dom.ring_spread.is_finite() && dom.ring_spread < 0.15, "excessive ring spread: {}", dom.ring_spread);
        let kj = dom.k_j_plane_strain.expect("k_j_plane_strain");
        let ki = dom.k_i_mean.expect("k_i_mean");
        assert!(kj > 0.0 && ki > 0.0);
        let rel_diff = (ki - kj).abs() / kj;
        let is_free_surface = dom.front_nodes.first().and_then(|&nid| model.node(nid)).is_some_and(|n| n.xyz[2].abs() < 1.0e-9);
        if is_free_surface {
            saw_free_surface = true;
            assert!(rel_diff < 0.10, "free-surface {} K_I={ki} vs K_J={kj} rel_diff={rel_diff}", dom.domain_id);
        } else {
            interior_count += 1;
            assert!(rel_diff < 0.03, "interior {} K_I={ki} vs K_J={kj} rel_diff={rel_diff}", dom.domain_id);
        }
    }
    assert!(saw_free_surface, "expected at least one free-surface station");
    assert!(interior_count > 0, "expected at least one interior/deepest-point station");
}

#[test]
fn native_fracture_static_snapshot_matches_nonlinear_with_initial_stress() {
    let mut static_model = plate_surface_model(false, 1);
    let stress_map: BTreeMap<u32, [f64; 6]> = static_model.nodes().keys().map(|&nid| (nid, [25.0e6, 0.0, 0.0, 0.0, 0.0, 0.0])).collect();
    static_model.set_initial_field("s0", InitialField::Stress { values: stress_map.clone(), source: String::new() }).unwrap();

    let mut nl_model = static_model.clone();
    let mut nl_step = nl_model.step("Load").unwrap().clone();
    nl_step.procedure = Procedure::NonlinearStatic(NonlinearStatic {
        nonlinear_geometry: false,
        initial_increment: 1.0,
        max_increment: 1.0,
        max_increments: 1,
        max_iterations: 25,
        ..NonlinearStatic::default()
    });
    nl_model.remove_step("Load").unwrap();
    nl_model.add_step(nl_step, None).unwrap();

    let crack = CrackFrontSpec {
        set: "crack_front".into(),
        normal: None,
        symmetric: Some(true),
        rings: Some(3),
        ring_start: Some(1),
        interaction_integral: Some(false),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };

    let s_sol = run_native_fracture(&static_model, "Load", Some(&crack), None, &Limits::default()).expect("static with initial stress");
    let nl_sol = run_native_fracture(&nl_model, "Load", Some(&crack), None, &Limits::default()).expect("nl with initial stress");
    assert_eq!(s_sol.fracture.len(), nl_sol.fracture.len());
    for (a, b) in s_sol.fracture.iter().zip(&nl_sol.fracture) {
        let rel = (a.j_mean - b.j_mean).abs() / b.j_mean.abs().max(1.0e-12);
        // `NonlinearStatic` equilibrates non-self-equilibrated `InitialField::Stress` in `step0`,
        // whereas `StaticSnapshot` uses `u = 0` at `inc = 0` per design, so a small (~3%) difference is expected.
        assert!(rel < 0.05, "StaticSnapshot J={} vs Nonlinear J={} (rel={rel})", a.j_mean, b.j_mean);
    }
}

#[test]
fn native_fracture_nonlinear_increment_interval_anchors_first_and_last() {
    let model = plate_surface_model(true, 4);
    let crack = CrackFrontSpec {
        set: "crack_front".into(),
        normal: None,
        symmetric: Some(true),
        rings: Some(3),
        ring_start: Some(1),
        interaction_integral: Some(false),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: Some(2),
    };

    let sol = run_native_fracture(&model, "Load", Some(&crack), None, &Limits::default()).expect("run_native_fracture nonlinear");
    assert_eq!(sol.step_numbers, vec![1, 2, 3, 4]);
    let eval_steps: std::collections::BTreeSet<usize> = sol.fracture.iter().map(|d| d.step).collect();
    assert_eq!(eval_steps.into_iter().collect::<Vec<_>>(), vec![1, 2, 4]);
}

#[test]
fn native_fracture_continues_from_returns_ancestors_and_clears_step1_elastic() {
    let mut model = plate_surface_model(true, 1);
    let mut step2 = Step::new(
        "Step2",
        Procedure::NonlinearStatic(NonlinearStatic {
            continues_from: Some("Load".into()),
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increment: 1.0,
            max_increments: 1,
            max_iterations: 25,
            ..NonlinearStatic::default()
        }),
    );
    step2.boundary_conditions.insert("crack_sym_plane".into());
    step2.boundary_conditions.insert("crack_sym_midplane".into());
    step2.boundary_conditions.insert("crack_fix_rigid".into());
    step2.loads.insert("tension".into());
    model.add_step(step2, None).unwrap();

    let crack = CrackFrontSpec {
        set: "crack_front".into(),
        normal: None,
        symmetric: Some(true),
        rings: Some(3),
        ring_start: Some(1),
        interaction_integral: Some(false),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };

    let sol = run_native_fracture(&model, "Step2", Some(&crack), None, &Limits::default()).expect("chained nonlinear fracture");
    assert_eq!(sol.ancestor_results.len(), 1);
    assert_eq!(sol.ancestor_results[0].step, "Load");
    assert_eq!(sol.static_result.step, "Step2");
    assert_eq!(sol.step1_is_elastic, None);
    assert!(!sol.fracture.is_empty());
}
