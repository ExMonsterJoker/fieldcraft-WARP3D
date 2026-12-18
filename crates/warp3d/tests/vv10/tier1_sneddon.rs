//! Tier 1: Analytical Code Verification on 1/8-symmetry Sneddon (1946) pressurized penny crack
//! (`Hex8`/`Wedge6`, `l3disop`, uniform 3-grid refinement `m in {2, 3, 4}`), plus live WARP3D 18.5.0
//! forced-cutback telemetry calibration.

use std::collections::BTreeSet;
use std::f64::consts::PI;

use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Load, Material, Model, NonlinearStatic, Procedure, Section, SectionKind, Set, Step,
    Symmetry, Target,
};
use fieldcraft_warp3d::{CrackFrontSpec, CrackFunctionType};

use crate::common::{SIGMA_YS_API579A, api579a_steel_material, sneddon_penny_ki};
use crate::gci::{ThreeGridInput, compute_three_grid_gci};
use crate::harness::{assert_clean_run, radial_width_weighted_j, run_serialized_warp3d};

const A_SNEDDON: f64 = 0.01;
const E_SNEDDON: f64 = 200.0e9;
const NU_SNEDDON: f64 = 0.30;
const P_SNEDDON: f64 = 100.0e6;

fn smooth_1d(start: f64, end: f64, n_elems: usize, alpha: f64, gamma: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(n_elems + 1);
    out.push(start);
    for i in 1..n_elems {
        let u = (i as f64) / (n_elems as f64);
        let s = alpha * u + (1.0 - alpha) * u.powf(gamma);
        out.push(start + (end - start) * s);
    }
    out.push(end);
    out
}

fn uniform_sneddon_ring_radii(r_circ_outer: f64, n_rings: usize) -> Vec<f64> {
    (1..=n_rings)
        .map(|i| {
            if i == n_rings {
                r_circ_outer
            } else {
                let u = (i as f64) / (n_rings as f64);
                r_circ_outer * (0.20 * u + 0.80 * u.powf(2.2))
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Elem2D {
    Tri { nodes: [usize; 3], crack_face_edge: bool },
    Quad { nodes: [usize; 4], crack_face_edge: Option<(usize, usize)> },
}

fn extruded_hex_face(edge: (usize, usize)) -> u8 {
    match edge {
        (0, 1) => 3,
        (1, 2) => 4,
        (2, 3) => 5,
        (3, 0) => 6,
        _ => panic!("unexpected 2D quad edge {edge:?}"),
    }
}

fn build_uniform_sneddon_model(m: usize, domain_ratio: f64) -> (Model, Vec<f64>) {
    assert!(m >= 2);
    let a = A_SNEDDON;
    let r_max = domain_ratio * a;
    let h_max = domain_ratio * a;
    let d_box = 0.35 * a;

    let n_rings = 3 * m;
    let n_trans = m;
    let n_ang = 4 * m;
    let n_v = m;
    let n_h = 2 * m;
    let n_left = 2 * m;
    let n_theta = 4 * m;

    let r_circ_outer = 0.46 * d_box;
    let ring_outer_radii = uniform_sneddon_ring_radii(r_circ_outer, n_rings);

    let mut uv: Vec<[f64; 2]> = Vec::new();
    let mut elems: Vec<Elem2D> = Vec::new();
    let tip_idx = 0usize;
    uv.push([a, 0.0]);

    let mut ring_nodes: Vec<Vec<usize>> = Vec::with_capacity(n_rings + n_trans);
    for &r in &ring_outer_radii {
        let mut row = Vec::with_capacity(n_ang + 1);
        for j in 0..=n_ang {
            let alpha = PI * (j as f64) / (n_ang as f64);
            let v = if j == 0 || j == n_ang { 0.0 } else { r * alpha.sin() };
            row.push(uv.len());
            uv.push([a + r * alpha.cos(), v]);
        }
        ring_nodes.push(row);
    }

    let mut box_perim = Vec::with_capacity(n_ang + 1);
    for t_idx in 1..=n_trans {
        let t = (t_idx as f64) / (n_trans as f64);
        let mut row = Vec::with_capacity(n_ang + 1);
        for j in 0..=n_ang {
            let alpha = PI * (j as f64) / (n_ang as f64);
            let ca = alpha.cos();
            let sa = alpha.sin();
            let s_box = d_box / ca.abs().max(sa);
            let r = r_circ_outer + t * (s_box - r_circ_outer);
            let mut u = a + r * ca;
            let mut v = r * sa;
            if j == 0 || j == n_ang {
                v = 0.0;
            }
            if t_idx == n_trans {
                if j <= n_v {
                    u = a + d_box;
                } else if j >= n_v + n_h {
                    u = a - d_box;
                }
                if j >= n_v && j <= n_v + n_h {
                    v = d_box;
                }
            }
            row.push(uv.len());
            uv.push([u, v]);
        }
        if t_idx == n_trans {
            box_perim = row.clone();
        }
        ring_nodes.push(row);
    }

    for j in 0..n_ang {
        elems.push(Elem2D::Tri { nodes: [tip_idx, ring_nodes[0][j], ring_nodes[0][j + 1]], crack_face_edge: j + 1 == n_ang });
    }
    for r_idx in 1..ring_nodes.len() {
        for j in 0..n_ang {
            elems.push(Elem2D::Quad {
                nodes: [ring_nodes[r_idx - 1][j], ring_nodes[r_idx][j], ring_nodes[r_idx][j + 1], ring_nodes[r_idx - 1][j + 1]],
                crack_face_edge: (j + 1 == n_ang).then_some((2, 3)),
            });
        }
    }

    // Exterior structured grid with matched interior [0, 30*a] grading so R/a = 30 vs 40
    // isolates pure finite-domain truncation bias.
    let u_left_rev = smooth_1d(0.0, a - d_box, n_left, 0.35, 1.5);
    let u_left: Vec<f64> = u_left_rev.into_iter().rev().map(|d| (a - d_box) - d).collect();
    let u_ctr: Vec<f64> = (0..=n_h).map(|i| uv[box_perim[n_v + n_h - i]][0]).collect();
    let mut u_right = smooth_1d(a + d_box, 30.0 * a, 3 * m, 0.02, 3.0);
    if domain_ratio > 30.0 + 1e-9 {
        let u_ext = smooth_1d(30.0 * a, r_max, m, 1.0, 1.0);
        u_right.extend_from_slice(&u_ext[1..]);
    }
    let n_right = u_right.len() - 1;

    let v_bot: Vec<f64> = (0..=n_v).map(|i| uv[box_perim[i]][1]).collect();
    let mut v_top = smooth_1d(d_box, 30.0 * a, 3 * m, 0.02, 3.0);
    if domain_ratio > 30.0 + 1e-9 {
        let v_ext = smooth_1d(30.0 * a, h_max, m, 1.0, 1.0);
        v_top.extend_from_slice(&v_ext[1..]);
    }
    let n_top = v_top.len() - 1;

    let nu_total = n_left + n_h + n_right;
    let nv_total = n_v + n_top;
    let mut grid = vec![vec![usize::MAX; nv_total + 1]; nu_total + 1];

    for i in 0..=n_v {
        grid[n_left][i] = box_perim[n_ang - i];
        grid[n_left + n_h][i] = box_perim[i];
    }
    for i in 0..=n_h {
        grid[n_left + i][n_v] = box_perim[n_v + n_h - i];
    }

    let u_all = |iu: usize| -> f64 {
        if iu <= n_left {
            u_left[iu]
        } else if iu <= n_left + n_h {
            u_ctr[iu - n_left]
        } else {
            u_right[iu - (n_left + n_h)]
        }
    };
    let v_all = |iv: usize| -> f64 { if iv <= n_v { v_bot[iv] } else { v_top[iv - n_v] } };

    for (iu, col) in grid.iter_mut().enumerate() {
        for (iv, cell) in col.iter_mut().enumerate() {
            let inside_box_u = iu > n_left && iu < n_left + n_h;
            let on_box_u = iu == n_left || iu == n_left + n_h;
            if iv < n_v && (inside_box_u || on_box_u) {
                continue;
            }
            if *cell == usize::MAX {
                *cell = uv.len();
                uv.push([u_all(iu), v_all(iv)]);
            }
        }
    }

    for iu in 0..nu_total {
        for iv in 0..nv_total {
            if iv < n_v && iu >= n_left && iu < n_left + n_h {
                continue;
            }
            let n0 = grid[iu][iv];
            let n1 = grid[iu + 1][iv];
            let n2 = grid[iu + 1][iv + 1];
            let n3 = grid[iu][iv + 1];
            let is_crack = iv == 0 && iu < n_left;
            elems.push(Elem2D::Quad { nodes: [n0, n1, n2, n3], crack_face_edge: is_crack.then_some((0, 1)) });
        }
    }

    let mut u_zero_nodes = BTreeSet::new();
    let mut ligament_nodes = BTreeSet::new();
    for (idx, &[u, v]) in uv.iter().enumerate() {
        if u.abs() < 1e-12 {
            u_zero_nodes.insert(idx);
        }
        if v.abs() < 1e-12 && u >= a - 1e-12 {
            ligament_nodes.insert(idx);
        }
    }

    let mut model = Model::default();
    let mut axis_labels: Vec<Option<u32>> = vec![None; uv.len()];
    let mut slice_labels: Vec<Vec<u32>> = vec![vec![0; uv.len()]; n_theta + 1];
    let mut next_nid = 1u32;

    for (i2, &[_r, y]) in uv.iter().enumerate() {
        if u_zero_nodes.contains(&i2) {
            let lbl = next_nid;
            next_nid += 1;
            model.set_node(lbl, [0.0, y, 0.0]).unwrap();
            axis_labels[i2] = Some(lbl);
            for row in &mut slice_labels {
                row[i2] = lbl;
            }
        }
    }
    for (k, row) in slice_labels.iter_mut().enumerate() {
        let theta = (PI * 0.5) * (k as f64) / (n_theta as f64);
        let (ct, st) = (theta.cos(), theta.sin());
        for (i2, &[r, y]) in uv.iter().enumerate() {
            if axis_labels[i2].is_some() {
                continue;
            }
            let lbl = next_nid;
            next_nid += 1;
            let x = if k == n_theta { 0.0 } else { r * ct };
            let z = if k == 0 { 0.0 } else { r * st };
            model.set_node(lbl, [x, y, z]).unwrap();
            row[i2] = lbl;
        }
    }

    let mut all_elems = Vec::new();
    let mut crack_faces = Vec::new();
    let mut next_eid = 1u32;
    for k in 0..n_theta {
        for e2 in &elems {
            match *e2 {
                Elem2D::Tri { nodes: [a0, a1, a2], crack_face_edge } => {
                    let conn = vec![
                        slice_labels[k][a0],
                        slice_labels[k][a1],
                        slice_labels[k][a2],
                        slice_labels[k + 1][a0],
                        slice_labels[k + 1][a1],
                        slice_labels[k + 1][a2],
                    ];
                    model.set_element(next_eid, ElementKind::Wedge6, conn).unwrap();
                    all_elems.push(next_eid);
                    if crack_face_edge {
                        crack_faces.push(ElementFace { element: next_eid, face: 5 });
                    }
                    next_eid += 1;
                }
                Elem2D::Quad { nodes: [q0, q1, q2, q3], crack_face_edge } => {
                    if axis_labels[q0].is_some() && axis_labels[q3].is_some() {
                        let a0 = axis_labels[q0].unwrap();
                        let b0 = axis_labels[q3].unwrap();
                        let a1_k = slice_labels[k][q1];
                        let a1_kp = slice_labels[k + 1][q1];
                        let b1_k = slice_labels[k][q2];
                        let b1_kp = slice_labels[k + 1][q2];
                        model.set_element(next_eid, ElementKind::Wedge6, vec![a0, a1_kp, a1_k, b0, b1_kp, b1_k]).unwrap();
                        all_elems.push(next_eid);
                        if crack_face_edge.is_some() {
                            crack_faces.push(ElementFace { element: next_eid, face: 1 });
                        }
                        next_eid += 1;
                    } else {
                        let conn = vec![
                            slice_labels[k][q0],
                            slice_labels[k][q1],
                            slice_labels[k][q2],
                            slice_labels[k][q3],
                            slice_labels[k + 1][q0],
                            slice_labels[k + 1][q1],
                            slice_labels[k + 1][q2],
                            slice_labels[k + 1][q3],
                        ];
                        model.set_element(next_eid, ElementKind::Hex8, conn).unwrap();
                        all_elems.push(next_eid);
                        if let Some(edge) = crack_face_edge {
                            crack_faces.push(ElementFace { element: next_eid, face: extruded_hex_face(edge) });
                        }
                        next_eid += 1;
                    }
                }
            }
        }
    }

    let mut sym_z = BTreeSet::new();
    let mut sym_x = BTreeSet::new();
    let mut ligament = BTreeSet::new();
    let mut front = Vec::with_capacity(n_theta + 1);
    for slice in &slice_labels {
        front.push(slice[tip_idx]);
        for &i2 in &ligament_nodes {
            ligament.insert(slice[i2]);
        }
    }
    for &lbl in &slice_labels[0] {
        sym_z.insert(lbl);
    }
    for &lbl in &slice_labels[n_theta] {
        sym_x.insert(lbl);
    }

    model
        .add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: E_SNEDDON, poisson: NU_SNEDDON }), ..Default::default() })
        .unwrap();
    model.add_set("all", Set { elements: all_elems, ..Set::default() }).unwrap();
    model.add_set("sym_z", Set { nodes: sym_z.into_iter().collect(), ..Set::default() }).unwrap();
    model.add_set("sym_x", Set { nodes: sym_x.into_iter().collect(), ..Set::default() }).unwrap();
    model.add_set("ligament", Set { nodes: ligament.into_iter().collect(), ..Set::default() }).unwrap();
    model.add_set("crack_front", Set { nodes: front, ..Set::default() }).unwrap();
    model.add_set("crack_faces", Set { faces: crack_faces, ..Set::default() }).unwrap();
    model
        .add_section("solid", Section { set: "all".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None })
        .unwrap();
    model.add_boundary_condition("bc_z", BoundaryCondition::Symmetry { target: Target::Set("sym_z".into()), plane: Symmetry::Z }).unwrap();
    model.add_boundary_condition("bc_x", BoundaryCondition::Symmetry { target: Target::Set("sym_x".into()), plane: Symmetry::X }).unwrap();
    model.add_boundary_condition("bc_y", BoundaryCondition::Symmetry { target: Target::Set("ligament".into()), plane: Symmetry::Y }).unwrap();
    model.add_load("cface", Load::Pressure { set: "crack_faces".into(), magnitude: P_SNEDDON }).unwrap();

    let mut step = Step::new("Load", Procedure::Static {});
    step.boundary_conditions.insert("bc_z".into());
    step.boundary_conditions.insert("bc_x".into());
    step.boundary_conditions.insert("bc_y".into());
    step.loads.insert("cface".into());
    model.add_step(step, None).unwrap();

    (model, ring_outer_radii)
}

fn mid_front_station(sol: &fieldcraft_warp3d::Warp3dSolution, expected_stations: usize) -> &fieldcraft_warp3d::DomainIntegralResult {
    assert_eq!(sol.fracture.len(), expected_stations, "unexpected crack-front station count");
    let mut ordered: Vec<&fieldcraft_warp3d::DomainIntegralResult> = sol.fracture.iter().collect();
    ordered.sort_by(|a, b| a.s_position.unwrap_or(0.0).total_cmp(&b.s_position.unwrap_or(0.0)));
    ordered[expected_stations / 2]
}

#[test]
#[ignore = "heavy: live WARP3D 18.5.0 V&V10 Tier 1"]
fn live_tier1_sneddon_code_verification() {
    let e_prime = E_SNEDDON / (1.0 - NU_SNEDDON * NU_SNEDDON);
    let kj_sneddon = sneddon_penny_ki(P_SNEDDON, A_SNEDDON);

    // 1. Finite-domain truncation bias check: R/a = 30 vs R/a = 40 at m = 2.
    let (m30, r30) = build_uniform_sneddon_model(2, 30.0);
    let crack2 = CrackFrontSpec {
        set: "crack_front".into(),
        normal: None,
        symmetric: None,
        rings: Some(6),
        ring_start: Some(1),
        interaction_integral: Some(false),
        interaction_stress_state: None,
        function_type: CrackFunctionType::Pointwise,
        every_step: None,
        increment_interval: None,
    };
    let Some((sol30, telem30)) = run_serialized_warp3d("tier1_sneddon_Ra30_m2", &m30, "Load", Some(&crack2), Some(4)) else {
        return;
    };
    assert_clean_run("tier1_sneddon_Ra30_m2", 1, &sol30, &telem30);
    let mid30 = mid_front_station(&sol30, 4 * 2 + 1);
    let kj30 = radial_width_weighted_j("tier1_sneddon_Ra30_m2", &mid30.rings, &r30, 2, A_SNEDDON, e_prime).k_j_weighted;

    // 2. Three-grid uniform refinement m in {2, 3, 4} at R/a = H/a = 40.
    let mut kj_grids = [0.0_f64; 3];
    for (idx, m) in [4usize, 3, 2].into_iter().enumerate() {
        let (model, ring_radii) = build_uniform_sneddon_model(m, 40.0);
        let crack = CrackFrontSpec { rings: Some(3 * m), ..crack2.clone() };
        let tag = format!("tier1_sneddon_Ra40_m{m}");
        let (sol, telem) = run_serialized_warp3d(&tag, &model, "Load", Some(&crack), Some(4)).expect("WARP3D Sneddon run");
        assert_clean_run(&tag, 1, &sol, &telem);
        let mid = mid_front_station(&sol, 4 * m + 1);
        let rep = radial_width_weighted_j(&tag, &mid.rings, &ring_radii, m, A_SNEDDON, e_prime);
        kj_grids[idx] = rep.k_j_weighted;
    }

    let trunc_bias = (kj_grids[2] - kj30).abs() / kj_grids[2];
    println!("[tier1_sneddon] R/a=30 vs 40 truncation bias = {:.5}% (limit < 0.02%)", trunc_bias * 100.0);
    assert!(trunc_bias < 2.0e-4, "truncation bias {:.5}% >= 0.02%", trunc_bias * 100.0);

    let gci = compute_three_grid_gci(ThreeGridInput { h: [1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0], f: kj_grids }).expect("Sneddon GCI failed");
    let err_sneddon = (gci.f_extrap - kj_sneddon).abs() / kj_sneddon;
    println!(
        "[tier1_sneddon] K_J=[{:.4}, {:.4}, {:.4}] MPa*sqrt(m), p={:.4}, GCI_21={:.4}%, AR={:.4}, K_extrap={:.4} vs Sneddon={:.4} (err={:.4}%)",
        kj_grids[0] / 1e6,
        kj_grids[1] / 1e6,
        kj_grids[2] / 1e6,
        gci.observed_order_p,
        gci.gci21 * 100.0,
        gci.asymptotic_ratio,
        gci.f_extrap / 1e6,
        kj_sneddon / 1e6,
        err_sneddon * 100.0
    );
    assert!(gci.gci21 <= 0.01, "Tier 1 Sneddon GCI_21 {:.4}% > 1.0%", gci.gci21 * 100.0);
    assert!(err_sneddon <= 0.005, "Tier 1 Sneddon |K_extrap - K_sneddon|/K_sneddon {:.4}% > 0.5%", err_sneddon * 100.0);
}

#[test]
#[ignore = "heavy: live WARP3D 18.5.0 V&V10 Tier 1"]
fn live_tier1_runner_forced_cutback_calibration() {
    // Small unit Hex8 elastic-plastic cube with an extreme load in 1 step and max_iterations=2
    // to force WARP3D 18.5.0 non-convergence / adaptive cutback notices.
    let mut model = Model::default();
    let coords = [
        (1, [0.0, 0.0, 0.0]),
        (2, [1.0, 0.0, 0.0]),
        (3, [1.0, 1.0, 0.0]),
        (4, [0.0, 1.0, 0.0]),
        (5, [0.0, 0.0, 1.0]),
        (6, [1.0, 0.0, 1.0]),
        (7, [1.0, 1.0, 1.0]),
        (8, [0.0, 1.0, 1.0]),
    ];
    for (id, xyz) in coords {
        model.set_node(id, xyz).unwrap();
    }
    model.set_element(1, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    model.add_material("Steel", api579a_steel_material()).unwrap();
    model.add_set("all", Set { elements: vec![1], ..Set::default() }).unwrap();
    model.add_set("fix_x", Set { nodes: vec![1, 4, 5, 8], ..Set::default() }).unwrap();
    model.add_set("fix_y", Set { nodes: vec![1, 5], ..Set::default() }).unwrap();
    model.add_set("fix_z", Set { nodes: vec![1], ..Set::default() }).unwrap();
    model.add_set("tip", Set { nodes: vec![2, 3, 6, 7], ..Set::default() }).unwrap();
    model
        .add_section("solid", Section { set: "all".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None })
        .unwrap();
    model
        .add_boundary_condition(
            "bx",
            BoundaryCondition::Displacement { target: Target::Set("fix_x".into()), values: [Some(0.0), None, None, None, None, None] },
        )
        .unwrap();
    model
        .add_boundary_condition(
            "by",
            BoundaryCondition::Displacement { target: Target::Set("fix_y".into()), values: [None, Some(0.0), None, None, None, None] },
        )
        .unwrap();
    model
        .add_boundary_condition(
            "bz",
            BoundaryCondition::Displacement { target: Target::Set("fix_z".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
    model
        .add_load(
            "pull",
            Load::Force { target: Target::Set("tip".into()), vector: [1.5 * SIGMA_YS_API579A, 0.0, 0.0], distribution: Default::default() },
        )
        .unwrap();

    let mut nl =
        NonlinearStatic { nonlinear_geometry: true, initial_increment: 0.05, max_increments: 20, max_iterations: 2, ..NonlinearStatic::default() };
    nl.tolerances.force = 1.0e-4;
    let mut step = Step::new("ForcedCut", Procedure::NonlinearStatic(nl));
    step.boundary_conditions.insert("bx".into());
    step.boundary_conditions.insert("by".into());
    step.boundary_conditions.insert("bz".into());
    step.loads.insert("pull".into());
    model.add_step(step, None).unwrap();

    let Some((sol, telem)) = run_serialized_warp3d("tier1_forced_cutback_calib", &model, "ForcedCut", None, Some(1)) else {
        return;
    };
    println!(
        "[tier1_forced_cutback_calib] cutbacks={}, nonconv={}, samples={:?}\n--- stdout_log tail ---\n{}",
        telem.adaptive_cutbacks, telem.non_convergence_notices, telem.sample_notices, sol.stdout_log
    );
    assert!(telem.adaptive_cutbacks > 0 || telem.non_convergence_notices > 0, "expected forced cutback/non-convergence telemetry > 0, got {telem:?}");
}
