//! Shared integration-test helpers for `fieldcraft-warp3d` fracture and V&V 10.1 suites.

#![allow(dead_code)]

use std::f64::consts::PI;

use fieldcraft_mesh::crack::{CrackMesh, CrackTemplate};
use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Formulation, HardeningPoint, Integration, Material, Model, Plastic, Section, SectionKind,
    Set, Symmetry, Target,
};

pub const E_API579A: f64 = 206.843e9;
pub const NU_API579A: f64 = 0.30;
pub const SIGMA_YS_API579A: f64 = 413.685e6;
pub const N_API579A: f64 = 7.0;

/// Sneddon (1946) pressurized penny-shaped crack of radius `a` under uniform pressure `p`:
/// $K_I = \frac{2}{\pi} p \sqrt{\pi a}$.
pub fn sneddon_penny_ki(pressure: f64, a: f64) -> f64 {
    (2.0 / PI) * pressure * (PI * a).sqrt()
}

#[cfg(not(target_arch = "wasm32"))]
pub fn bench_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get().min(8)).unwrap_or(4)
}

pub fn api579a_steel_material() -> Material {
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

pub fn crack_mesh_to_model(mesh: &CrackMesh, template: CrackTemplate, mat: Material) -> Model {
    let mut model = Model::default();
    for (idx, &xyz) in mesh.points.iter().enumerate() {
        model.set_node((idx + 1) as u32, xyz).unwrap();
    }
    for (idx, conn) in mesh.elements.iter().enumerate() {
        let nodes: Vec<u32> = conn.iter().map(|&nid| nid + 1).collect();
        model.set_element((idx + 1) as u32, ElementKind::Hex20, nodes).unwrap();
    }

    let mut sets: std::collections::BTreeMap<String, Set> = std::collections::BTreeMap::new();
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

    let (crack_plane, mid_plane, rigid_vals) = match template {
        CrackTemplate::PlateSurface | CrackTemplate::PipeAxial => (Symmetry::Y, Symmetry::X, [None, None, Some(0.0), None, None, None]),
        CrackTemplate::PipeCircumferential => (Symmetry::X, Symmetry::Y, [None, None, Some(0.0), None, None, None]),
        CrackTemplate::PlateThrough => (Symmetry::Y, Symmetry::Z, [Some(0.0), None, None, None, None, None]),
    };
    model
        .add_boundary_condition("crack_sym_plane", BoundaryCondition::Symmetry { target: Target::Set("sym_crack_plane".into()), plane: crack_plane })
        .unwrap();
    model
        .add_boundary_condition("crack_sym_midplane", BoundaryCondition::Symmetry { target: Target::Set("sym_midplane".into()), plane: mid_plane })
        .unwrap();
    model
        .add_boundary_condition("crack_fix_rigid", BoundaryCondition::Displacement { target: Target::Set("fix_rigid_z".into()), values: rigid_vals })
        .unwrap();
    model
}
