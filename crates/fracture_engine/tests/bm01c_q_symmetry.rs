//! BM-01c (Tier 1/2): Symmetry, q-function Type 4 vs Types 1-3, and Benthem vertex layer.

mod common;

use std::collections::BTreeMap;

use fem::snapshot::GaussPointSnapshot;
use fracture_engine::{
    AdvanceHint, DEFAULT_BOX_TOL_RELAT, DomainConfig, FaceTractionField, FieldCraftContext,
    FractureStepResult, FrontOrder, FrontQOrder, KinematicsMode, PlaneConstraint, PointwiseStyle,
    PreparedDomain, QProfile, ResidualFormulation, StepMetadata, SymmetryPlane,
    apply_consistent_face_tractions,
};
use model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Material, Model, NonlinearStatic,
    Procedure, Section, SectionKind, Set, Step, Target,
};
use solver::{Limits, NonlinearOptions, solve_nonlinear_with};

use crate::common::ring_spread_pct;

const E: f64 = 200_000.0;
const SIGMA_0: f64 = 100.0;

// Center-cracked plate: 2a / (2W) = 0.2, B / a = 0.5
const HALF_A: f64 = 10.0;
const HALF_H: f64 = 80.0;
const THICK_B: f64 = 5.0;

struct CcpMesh {
    model: Model,
    front_nodes: Vec<u32>,
}

fn push_hex20_brick(
    elems: &mut Vec<(u32, Vec<u32>)>,
    next_el: &mut u32,
    grid: &mut impl FnMut(usize, usize, usize) -> u32,
    ix0: usize,
    iy0: usize,
    iz0: usize,
) {
    let conn = vec![
        grid(ix0, iy0, iz0),
        grid(ix0 + 2, iy0, iz0),
        grid(ix0 + 2, iy0 + 2, iz0),
        grid(ix0, iy0 + 2, iz0),
        grid(ix0, iy0, iz0 + 2),
        grid(ix0 + 2, iy0, iz0 + 2),
        grid(ix0 + 2, iy0 + 2, iz0 + 2),
        grid(ix0, iy0 + 2, iz0 + 2),
        grid(ix0 + 1, iy0, iz0),
        grid(ix0 + 2, iy0 + 1, iz0),
        grid(ix0 + 1, iy0 + 2, iz0),
        grid(ix0, iy0 + 1, iz0),
        grid(ix0 + 1, iy0, iz0 + 2),
        grid(ix0 + 2, iy0 + 1, iz0 + 2),
        grid(ix0 + 1, iy0 + 2, iz0 + 2),
        grid(ix0, iy0 + 1, iz0 + 2),
        grid(ix0, iy0, iz0 + 1),
        grid(ix0 + 2, iy0, iz0 + 1),
        grid(ix0 + 2, iy0 + 2, iz0 + 1),
        grid(ix0, iy0 + 2, iz0 + 1),
    ];
    elems.push((*next_el, conn));
    *next_el += 1;
}

/// Compact mirrored Hex20 CCP mesh for 4-way symmetry parity (< 2 s).
fn build_ccp_hex20(sym: SymmetryPlane, poisson: f64, n_z_half: usize) -> CcpMesh {
    let mut m = Model::default();
    let y_min = match sym {
        SymmetryPlane::QuarterX2X3 | SymmetryPlane::CrackPlaneX2 => 0.0,
        _ => -HALF_H,
    };
    let z_min = match sym {
        SymmetryPlane::QuarterX2X3 | SymmetryPlane::FrontNormalX3 => 0.0,
        _ => -0.5 * THICK_B,
    };

    let x_coords: [f64; 7] = [0.0, 5.0, 8.5, 10.0, 11.5, 15.0, 50.0];
    let y_pos = [0.0, 1.5, 5.0, 20.0, 80.0];
    let y_coords: Vec<f64> = if y_min < 0.0 {
        let mut ys: Vec<f64> = y_pos.iter().skip(1).rev().map(|y| -y).collect();
        ys.extend_from_slice(&y_pos);
        ys
    } else {
        y_pos.to_vec()
    };
    let z_coords: Vec<f64> = if z_min < 0.0 {
        (-(n_z_half as isize)..=(n_z_half as isize))
            .map(|iz| 0.5 * THICK_B * (iz as f64) / (n_z_half as f64))
            .collect()
    } else {
        (0..=n_z_half)
            .map(|iz| 0.5 * THICK_B * (iz as f64) / (n_z_half as f64))
            .collect()
    };

    let nx = x_coords.len() - 1;
    let ny = y_coords.len() - 1;
    let nz = z_coords.len() - 1;
    let iy_zero = y_coords.iter().position(|&y| y.abs() < 1e-12).unwrap();
    let iz_zero = z_coords.iter().position(|&z| z.abs() < 1e-12).unwrap();

    let mut node_coords_map: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    let mut next_node = 1_u32;
    let mut node_grid: BTreeMap<(usize, usize, usize, u8), u32> = BTreeMap::new();
    let mut get_node = |ix2: usize, iy2: usize, iz2: usize, side: u8| -> u32 {
        let x_val = if ix2.is_multiple_of(2) {
            x_coords[ix2 / 2]
        } else {
            0.5 * (x_coords[ix2 / 2] + x_coords[ix2 / 2 + 1])
        };
        let y_val = if iy2.is_multiple_of(2) {
            y_coords[iy2 / 2]
        } else {
            0.5 * (y_coords[iy2 / 2] + y_coords[iy2 / 2 + 1])
        };
        let z_val = if iz2.is_multiple_of(2) {
            z_coords[iz2 / 2]
        } else {
            0.5 * (z_coords[iz2 / 2] + z_coords[iz2 / 2 + 1])
        };
        let eff_side = if y_min < 0.0 && y_val.abs() < 1e-12 && x_val < HALF_A - 1e-9 {
            side
        } else {
            0
        };
        if let Some(&id) = node_grid.get(&(ix2, iy2, iz2, eff_side)) {
            return id;
        }
        let id = next_node;
        next_node += 1;
        let _ = m.set_node(id, [x_val, y_val, z_val]);
        node_coords_map.insert(id, [x_val, y_val, z_val]);
        node_grid.insert((ix2, iy2, iz2, eff_side), id);
        id
    };

    let mut all_elems = Vec::new();
    let mut top_faces = Vec::new();
    let mut bot_faces = Vec::new();
    let mut elems_to_insert = Vec::new();
    let mut next_el = 1_u32;

    for ix in 0..nx {
        let ix2 = 2 * ix;
        for iy in 0..ny {
            let iy2 = 2 * iy;
            let side: u8 = if iy < iy_zero { 1 } else { 0 };
            for iz in 0..nz {
                let iz2 = 2 * iz;
                let mut g = |a, b, c| get_node(a, b, c, side);
                push_hex20_brick(&mut elems_to_insert, &mut next_el, &mut g, ix2, iy2, iz2);
                let el_id = next_el - 1;
                all_elems.push(el_id);
                if iy + 1 == ny {
                    top_faces.push(ElementFace {
                        element: el_id,
                        face: 5,
                    });
                }
                if y_min < 0.0 && iy == 0 {
                    bot_faces.push(ElementFace {
                        element: el_id,
                        face: 3,
                    });
                }
            }
        }
    }

    let ix_tip = x_coords.iter().position(|&x| (x - HALF_A).abs() < 1e-9).unwrap();
    let mut front_nodes = Vec::new();
    for iz2 in 0..=2 * nz {
        front_nodes.push(get_node(2 * ix_tip, 2 * iy_zero, iz2, 0));
    }
    let pin_edge_mid = get_node(2 * nx, 2 * iy_zero, 2 * iz_zero, 0);
    let pin_edge_end = get_node(2 * nx, 2 * iy_zero, 2 * nz, 0);
    drop(get_node);
    for (el_id, conn) in elems_to_insert {
        let _ = m.set_element(el_id, ElementKind::Hex20, conn);
    }

    let _ = m.add_set("all", Set { elements: all_elems, ..Set::default() });
    let _ = m.add_material(
        "Steel",
        Material {
            elastic: Some(Elastic::Isotropic { young: E, poisson }),
            ..Material::default()
        },
    );
    let _ = m.add_section(
        "solid",
        Section {
            set: "all".into(),
            material: "Steel".into(),
            kind: SectionKind::Solid {},
            formulation: model::Formulation::default(),
            reference_point: None,
        },
    );

    let mut x0_nodes = Vec::new();
    let mut y0_lig_nodes = Vec::new();
    let mut z0_nodes = Vec::new();
    for &nid in node_grid.values() {
        let xyz = node_coords_map[&nid];
        if xyz[0].abs() < 1e-12 {
            x0_nodes.push(nid);
        }
        if y_min >= 0.0 && xyz[1].abs() < 1e-12 && xyz[0] >= HALF_A - 1e-9 {
            y0_lig_nodes.push(nid);
        }
        if z_min >= 0.0 && xyz[2].abs() < 1e-12 {
            z0_nodes.push(nid);
        }
    }

    let mut step = Step::new(
        "load",
        Procedure::NonlinearStatic(NonlinearStatic {
            initial_increment: 1.0,
            max_increments: 5,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();

    let _ = m.add_set("x0", Set { nodes: x0_nodes, ..Set::default() });
    let _ = m.add_boundary_condition(
        "sym_x",
        BoundaryCondition::Displacement {
            target: Target::Set("x0".into()),
            values: [Some(0.0), None, None, None, None, None],
        },
    );
    step.boundary_conditions.insert("sym_x".into());

    if !y0_lig_nodes.is_empty() {
        let _ = m.add_set("y0_lig", Set { nodes: y0_lig_nodes, ..Set::default() });
        let _ = m.add_boundary_condition(
            "sym_y",
            BoundaryCondition::Displacement {
                target: Target::Set("y0_lig".into()),
                values: [None, Some(0.0), None, None, None, None],
            },
        );
        step.boundary_conditions.insert("sym_y".into());
    }
    if !z0_nodes.is_empty() {
        let _ = m.add_set("z0", Set { nodes: z0_nodes, ..Set::default() });
        let _ = m.add_boundary_condition(
            "sym_z",
            BoundaryCondition::Displacement {
                target: Target::Set("z0".into()),
                values: [None, None, Some(0.0), None, None, None],
            },
        );
        step.boundary_conditions.insert("sym_z".into());
    }

    if y_min < 0.0 && z_min < 0.0 {
        let _ = m.add_set("pin_mid", Set { nodes: vec![pin_edge_mid], ..Set::default() });
        let _ = m.add_set("pin_end", Set { nodes: vec![pin_edge_end], ..Set::default() });
        let _ = m.add_boundary_condition(
            "pin_mid_yz",
            BoundaryCondition::Displacement {
                target: Target::Set("pin_mid".into()),
                values: [None, Some(0.0), Some(0.0), None, None, None],
            },
        );
        let _ = m.add_boundary_condition(
            "pin_end_y",
            BoundaryCondition::Displacement {
                target: Target::Set("pin_end".into()),
                values: [None, Some(0.0), None, None, None, None],
            },
        );
        step.boundary_conditions.insert("pin_mid_yz".into());
        step.boundary_conditions.insert("pin_end_y".into());
    } else if y_min < 0.0 {
        let _ = m.add_set("pin_mid", Set { nodes: vec![pin_edge_mid], ..Set::default() });
        let _ = m.add_boundary_condition(
            "pin_mid_y",
            BoundaryCondition::Displacement {
                target: Target::Set("pin_mid".into()),
                values: [None, Some(0.0), None, None, None, None],
            },
        );
        step.boundary_conditions.insert("pin_mid_y".into());
    } else if z_min < 0.0 {
        let _ = m.add_set("pin_mid", Set { nodes: vec![pin_edge_mid], ..Set::default() });
        let _ = m.add_boundary_condition(
            "pin_mid_z",
            BoundaryCondition::Displacement {
                target: Target::Set("pin_mid".into()),
                values: [None, None, Some(0.0), None, None, None],
            },
        );
        step.boundary_conditions.insert("pin_mid_z".into());
    }

    let _ = apply_consistent_face_tractions(
        &mut m,
        &mut step,
        &top_faces,
        FaceTractionField::pressure(|_| -SIGMA_0),
        "tens_top",
    )
    .unwrap();
    if !bot_faces.is_empty() {
        let _ = apply_consistent_face_tractions(
            &mut m,
            &mut step,
            &bot_faces,
            FaceTractionField::pressure(|_| -SIGMA_0),
            "tens_bot",
        )
        .unwrap();
    }

    let _ = m.add_step(step, None);
    CcpMesh { model: m, front_nodes }
}

/// Focused 5-ring polar-to-square Quarter Hex20 CCP rosette mesh.
fn build_quarter_ccp_rosette(poisson: f64) -> CcpMesh {
    let mut m = Model::default();
    let r_box = 4.0_f64;
    let r_0 = 1.0e-4_f64;
    let s_r = [0.0_f64, 0.08, 0.20, 0.38, 0.64, 1.0];
    let z_coords = [0.0_f64, 1.0, 1.85, 2.5];
    let nz = z_coords.len() - 1;

    let mut coord_to_id: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut id_to_coord: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    let mut next_node = 1_u32;

    let mut get_or_insert_xyz = |xyz: [f64; 3]| -> u32 {
        let key = (
            (xyz[0] * 1.0e6).round() as i64,
            (xyz[1] * 1.0e6).round() as i64,
            (xyz[2] * 1.0e6).round() as i64,
        );
        if let Some(&id) = coord_to_id.get(&key) {
            return id;
        }
        let id = next_node;
        next_node += 1;
        let _ = m.set_node(id, xyz);
        coord_to_id.insert(key, id);
        id_to_coord.insert(id, xyz);
        id
    };

    // Perimeter parameterization t in [0, 8] -> (x_b, y_b) on [6, 14] x [0, 4]
    let perim_xy = |t: f64| -> (f64, f64) {
        if t <= 2.0 {
            (HALF_A + r_box, r_box * (t / 2.0))
        } else if t <= 6.0 {
            (HALF_A + r_box - 2.0 * r_box * ((t - 2.0) / 4.0), r_box)
        } else {
            (HALF_A - r_box, r_box * (1.0 - (t - 6.0) / 2.0))
        }
    };

    let rosette_xy = |ir2: usize, it2: usize| -> (f64, f64) {
        let s = if ir2.is_multiple_of(2) {
            s_r[ir2 / 2]
        } else {
            0.5 * (s_r[ir2 / 2] + s_r[ir2 / 2 + 1])
        };
        let t = 0.5 * (it2 as f64);
        let (xb, yb) = perim_xy(t);
        let theta_b = yb.atan2(xb - HALF_A);
        let x0 = HALF_A + r_0 * theta_b.cos();
        let y0 = r_0 * theta_b.sin();
        (x0 + s * (xb - x0), y0 + s * (yb - y0))
    };

    let z_at = |iz2: usize| -> f64 {
        if iz2.is_multiple_of(2) {
            z_coords[iz2 / 2]
        } else {
            0.5 * (z_coords[iz2 / 2] + z_coords[iz2 / 2 + 1])
        }
    };

    let mut elems_to_insert = Vec::new();
    let mut all_elems = Vec::new();
    let mut top_faces = Vec::new();
    let mut next_el = 1_u32;

    // 1. Rosette elements: 5 rings x 8 sectors x nz
    for ir in 0..5 {
        let ir2 = 2 * ir;
        for it in 0..8 {
            let it2 = 2 * it;
            for iz in 0..nz {
                let iz2 = 2 * iz;
                let mut g = |a, b, c| {
                    let (x, y) = rosette_xy(a, b);
                    get_or_insert_xyz([x, y, z_at(c)])
                };
                push_hex20_brick(&mut elems_to_insert, &mut next_el, &mut g, ir2, it2, iz2);
                all_elems.push(next_el - 1);
            }
        }
    }

    let mut front_nodes = Vec::new();
    for iz2 in 0..=2 * nz {
        let (x, y) = rosette_xy(0, 0);
        front_nodes.push(get_or_insert_xyz([x, y, z_at(iz2)]));
    }

    // 2. Conforming outer blocks: Left, Right, Top
    let add_rect_block = |elems: &mut Vec<(u32, Vec<u32>)>,
                          all: &mut Vec<u32>,
                          top: Option<&mut Vec<ElementFace>>,
                          nel: &mut u32,
                          xs: &[f64],
                          ys: &[f64],
                          get_xyz: &mut dyn FnMut([f64; 3]) -> u32| {
        let mut top_opt = top;
        let bnx = xs.len() - 1;
        let bny = ys.len() - 1;
        for ix in 0..bnx {
            let ix2 = 2 * ix;
            for iy in 0..bny {
                let iy2 = 2 * iy;
                for iz in 0..nz {
                    let iz2 = 2 * iz;
                    let mut g = |ax: usize, ay: usize, az: usize| {
                        let xv = if ax.is_multiple_of(2) { xs[ax / 2] } else { 0.5 * (xs[ax / 2] + xs[ax / 2 + 1]) };
                        let yv = if ay.is_multiple_of(2) { ys[ay / 2] } else { 0.5 * (ys[ay / 2] + ys[ay / 2 + 1]) };
                        get_xyz([xv, yv, z_at(az)])
                    };
                    push_hex20_brick(elems, nel, &mut g, ix2, iy2, iz2);
                    let eid = *nel - 1;
                    all.push(eid);
                    if let Some(tf) = top_opt.as_deref_mut()
                        && iy + 1 == bny
                    {
                        tf.push(ElementFace { element: eid, face: 5 });
                    }
                }
            }
        }
    };

    add_rect_block(
        &mut elems_to_insert,
        &mut all_elems,
        None,
        &mut next_el,
        &[0.0, 3.0, 6.0],
        &[0.0, 2.0, 4.0],
        &mut get_or_insert_xyz,
    );
    add_rect_block(
        &mut elems_to_insert,
        &mut all_elems,
        None,
        &mut next_el,
        &[14.0, 20.0, 32.0, 50.0],
        &[0.0, 2.0, 4.0],
        &mut get_or_insert_xyz,
    );
    add_rect_block(
        &mut elems_to_insert,
        &mut all_elems,
        Some(&mut top_faces),
        &mut next_el,
        &[0.0, 3.0, 6.0, 8.0, 10.0, 12.0, 14.0, 20.0, 32.0, 50.0],
        &[4.0, 12.0, 35.0, 80.0],
        &mut get_or_insert_xyz,
    );
    drop(get_or_insert_xyz);

    for (el_id, conn) in elems_to_insert {
        let _ = m.set_element(el_id, ElementKind::Hex20, conn);
    }

    let _ = m.add_set("all", Set { elements: all_elems, ..Set::default() });
    let _ = m.add_material(
        "Steel",
        Material {
            elastic: Some(Elastic::Isotropic { young: E, poisson }),
            ..Material::default()
        },
    );
    let _ = m.add_section(
        "solid",
        Section {
            set: "all".into(),
            material: "Steel".into(),
            kind: SectionKind::Solid {},
            formulation: model::Formulation::default(),
            reference_point: None,
        },
    );

    let mut x0_nodes = Vec::new();
    let mut y0_lig_nodes = Vec::new();
    let mut z0_nodes = Vec::new();
    for (&nid, &xyz) in &id_to_coord {
        if xyz[0].abs() < 1e-12 {
            x0_nodes.push(nid);
        }
        if xyz[1].abs() < 1e-12 && xyz[0] >= HALF_A + 0.5 * r_0 {
            y0_lig_nodes.push(nid);
        }
        if xyz[2].abs() < 1e-12 {
            z0_nodes.push(nid);
        }
    }

    let mut step = Step::new(
        "load",
        Procedure::NonlinearStatic(NonlinearStatic {
            initial_increment: 1.0,
            max_increments: 5,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();

    let _ = m.add_set("x0", Set { nodes: x0_nodes, ..Set::default() });
    let _ = m.add_set("y0_lig", Set { nodes: y0_lig_nodes, ..Set::default() });
    let _ = m.add_set("z0", Set { nodes: z0_nodes, ..Set::default() });
    let _ = m.add_boundary_condition(
        "sym_x",
        BoundaryCondition::Displacement {
            target: Target::Set("x0".into()),
            values: [Some(0.0), None, None, None, None, None],
        },
    );
    let _ = m.add_boundary_condition(
        "sym_y",
        BoundaryCondition::Displacement {
            target: Target::Set("y0_lig".into()),
            values: [None, Some(0.0), None, None, None, None],
        },
    );
    let _ = m.add_boundary_condition(
        "sym_z",
        BoundaryCondition::Displacement {
            target: Target::Set("z0".into()),
            values: [None, None, Some(0.0), None, None, None],
        },
    );
    step.boundary_conditions.insert("sym_x".into());
    step.boundary_conditions.insert("sym_y".into());
    step.boundary_conditions.insert("sym_z".into());

    let _ = apply_consistent_face_tractions(
        &mut m,
        &mut step,
        &top_faces,
        FaceTractionField::pressure(|_| -SIGMA_0),
        "tens_top",
    )
    .unwrap();
    let _ = m.add_step(step, None);

    CcpMesh { model: m, front_nodes }
}

fn solve_and_eval_many(
    mesh: &CcpMesh,
    sym: SymmetryPlane,
    max_ring: usize,
    summary_range: (usize, usize),
    box_tol_relat: f64,
    profiles: &[QProfile],
) -> Vec<FractureStepResult> {
    let mut results = Vec::new();
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        let ctx = FieldCraftContext::from_model(&mesh.model, "load", &[], false)
            .map_err(|e| solver::Error::Invalid(e.to_string()))?;
        for &qp in profiles {
            let cfg = DomainConfig {
                front_nodes: mesh.front_nodes.clone(),
                closed_loop: false,
                front_order: FrontOrder::Quadratic,
                crack_plane_normal: [0.0, 1.0, 0.0],
                advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
                q_profile: qp,
                min_ring: 1,
                max_ring,
                summary_ring_range: summary_range,
                symmetry: sym,
                kinematics: KinematicsMode::SmallStrain,
                plane_constraint: PlaneConstraint::PlaneStrain,
                residual: ResidualFormulation::None,
                include_j_therm: false,
                box_tol_relat,
                ..DomainConfig::default()
            };
            let dom = PreparedDomain::new(&ctx, cfg)
                .map_err(|e| solver::Error::Invalid(e.to_string()))?;
            results.push(
                dom.evaluate_j(snap, StepMetadata { step_index: 0 })
                    .map_err(|e| solver::Error::Invalid(e.to_string()))?,
            );
        }
        Ok(())
    };
    let _ = solve_nonlinear_with(
        &mesh.model,
        Some("load"),
        &Limits::default(),
        NonlinearOptions {
            initial: None,
            observer: Some(&mut observer),
        },
    )
    .unwrap();
    results
}

#[test]
fn bm01c_symmetry_parity() {
    let q_mesh = build_ccp_hex20(SymmetryPlane::QuarterX2X3, 0.3, 1);
    let hx2_mesh = build_ccp_hex20(SymmetryPlane::CrackPlaneX2, 0.3, 1);
    let hx3_mesh = build_ccp_hex20(SymmetryPlane::FrontNormalX3, 0.3, 1);
    let full_mesh = build_ccp_hex20(SymmetryPlane::None, 0.3, 1);

    let prof = [QProfile::UniformFrontAdvance];
    let j_q = solve_and_eval_many(&q_mesh, SymmetryPlane::QuarterX2X3, 3, (2, 3), DEFAULT_BOX_TOL_RELAT, &prof)[0].stations[0].j_mean;
    let j_hx2 = solve_and_eval_many(&hx2_mesh, SymmetryPlane::CrackPlaneX2, 3, (2, 3), DEFAULT_BOX_TOL_RELAT, &prof)[0].stations[0].j_mean;
    let j_hx3 = solve_and_eval_many(&hx3_mesh, SymmetryPlane::FrontNormalX3, 3, (2, 3), DEFAULT_BOX_TOL_RELAT, &prof)[0].stations[0].j_mean;
    let j_full = solve_and_eval_many(&full_mesh, SymmetryPlane::None, 3, (2, 3), DEFAULT_BOX_TOL_RELAT, &prof)[0].stations[0].j_mean;

    assert!((j_q - j_hx2).abs() / j_q < 1.0e-10, "Quarter vs Half-X2: {j_q} vs {j_hx2}");
    assert!((j_q - j_hx3).abs() / j_q < 1.0e-10, "Quarter vs Half-X3: {j_q} vs {j_hx3}");
    assert!((j_q - j_full).abs() / j_q < 1.0e-10, "Quarter vs Full: {j_q} vs {j_full}");
}

#[test]
fn bm01c_q_profiles_and_benthem_vertex() {
    let rosette_30 = build_quarter_ccp_rosette(0.3);
    let res_30 = solve_and_eval_many(
        &rosette_30,
        SymmetryPlane::QuarterX2X3,
        5,
        (2, 5),
        1.0e-3,
        &[
            QProfile::UniformFrontAdvance,
            QProfile::PointwiseStation {
                style: PointwiseStyle::Auto,
                order: FrontQOrder::Linear,
                include_midside_stations: false,
            },
            QProfile::PointwiseStation {
                style: PointwiseStyle::Auto,
                order: FrontQOrder::Quadratic,
                include_midside_stations: false,
            },
        ],
    );

    let res_t4 = &res_30[0];
    let res_pw_lin = &res_30[1];
    let res_pw_quad = &res_30[2];

    let j_t4 = res_t4.stations[0].j_mean;
    let mut sum_j_aq = 0.0_f64;
    let mut sum_aq = 0.0_f64;
    for st in &res_pw_lin.stations {
        let aq = st.rings[0].a_q;
        sum_j_aq += st.j_mean * aq;
        sum_aq += aq;
    }
    let aq_t4 = res_t4.stations[0].rings[0].a_q;
    assert!((sum_aq - aq_t4).abs() / aq_t4 < 1.0e-12, "A_q conservation failed");
    let j_pw_weighted = sum_j_aq / sum_aq;
    assert!(
        (j_pw_weighted - j_t4).abs() / j_t4 < 2.0e-3,
        "Type 4 vs A_q-weighted Types 1-3 diff: {j_pw_weighted} vs {j_t4}"
    );

    let j_mid_lin = res_pw_lin.stations[1].j_mean;
    let j_mid_quad = res_pw_quad.stations[1].j_mean;
    assert!(
        (j_mid_lin - j_mid_quad).abs() / j_mid_lin < 5.0e-3,
        "Linear vs Quadratic front q diff: {j_mid_lin} vs {j_mid_quad}"
    );

    let j_midplane = res_pw_lin.stations[0].j_mean;
    let j_surface = res_pw_lin.stations.last().unwrap().j_mean;
    assert!(
        j_surface < j_midplane * 0.95,
        "nu=0.30 should show Benthem corner-vertex attenuation: mid={j_midplane}, surf={j_surface}"
    );

    let rosette_00 = build_quarter_ccp_rosette(0.0);
    let res_00 = solve_and_eval_many(
        &rosette_00,
        SymmetryPlane::QuarterX2X3,
        5,
        (2, 5),
        1.0e-3,
        &[QProfile::PointwiseStation {
            style: PointwiseStyle::Auto,
            order: FrontQOrder::Linear,
            include_midside_stations: false,
        }],
    );
    let j_nu0: Vec<f64> = res_00[0].stations.iter().map(|s| s.j_mean).collect();
    let spread_nu0 = ring_spread_pct(&j_nu0).unwrap();
    assert!(spread_nu0 < 0.2, "nu=0.0 J(z) spread {spread_nu0:.4}% >= 0.2%");
}
