//! Fork-only fast FEA invariant test binary emitting `FEA_METRIC ` JSONL lines.
//!
//! Run with `--test-threads=1 --nocapture` so `FEA_METRIC ` lines never interleave.
//! Exercises real `solver` + `fracture_engine` code paths (zero mocked solver outputs):
//! - `inv::j_ring_spread_pct` — ring-to-ring spread on a 3D `Hex20` CCP mesh (`assemble.rs:74` scale)
//! - `inv::crack_face_superposition` — remote tension vs internal crack-face pressure parity
//! - `inv::quarter_point_wedge_singularity` — `3x3x3` normalized `det(J)` and `eta = -1` edge slope
//! - `inv::unit_scaling_m_pa_vs_mm_mpa` — `(m, N, Pa)` vs `(mm, N, MPa)` invariance (exercises
//!   `face_j.rs:213` and `driver.rs:913-914`)

use std::collections::BTreeMap;
use std::time::Instant;

use fem::dense::inverse3;
use fem::quadrature::gauss_legendre;
use fem::shape::hex20;
use fem::snapshot::GaussPointSnapshot;
use fracture_engine::{
    AdvanceHint, CurvatureMode, DEFAULT_BOX_TOL_RELAT, DomainConfig, FaceTractionField, FieldCraftContext, FractureStepResult, FrontOrder,
    FrontQOrder, KinematicsMode, PlaneConstraint, PointwiseStyle, PreparedDomain, QProfile, ResidualFormulation, StepMetadata, SymmetryPlane,
    apply_consistent_face_tractions,
};
use model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Load, Material, Model, NonlinearStatic, Procedure, Section, SectionKind, Set, Step, Target,
};
use solver::{Limits, NonlinearOptions, solve_nonlinear_with};

fn emit_metric(id: &str, metrics: &[(&str, f64)], duration_ms: u64) {
    let mut map = serde_json::Map::new();
    for &(k, v) in metrics {
        map.insert(k.to_string(), serde_json::json!(v));
    }
    let payload = serde_json::json!({
        "id": id,
        "metrics": map,
        "duration_ms": duration_ms,
    });
    println!("\nFEA_METRIC {payload}");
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

/// Solve a compact quarter-symmetric 3D `Hex20` center-cracked plate with arbitrary consistent
/// length/stress scaling (`len_scale = 1.0` for `mm/MPa`, `1e-3` for `m/Pa`).
fn solve_quarter_ccp(len_scale: f64, stress_scale: f64, use_face_pressure: bool) -> FractureStepResult {
    let young = 200_000.0 * stress_scale;
    let sigma = 100.0 * stress_scale;
    let poisson = 0.30;
    let half_a = 10.0 * len_scale;
    let half_thick = 2.5 * len_scale;

    let x_coords: [f64; 7] = [0.0, 5.0, 8.5, 10.0, 11.5, 15.0, 50.0].map(|v| v * len_scale);
    let y_coords: [f64; 5] = [0.0, 1.5, 5.0, 20.0, 80.0].map(|v| v * len_scale);
    let z_coords: [f64; 3] = [0.0, 0.5 * half_thick, half_thick];

    let nx = x_coords.len() - 1;
    let ny = y_coords.len() - 1;
    let nz = z_coords.len() - 1;
    let tol = 1.0e-9 * len_scale;

    let mut m = Model::default();
    let mut next_node = 1_u32;
    let mut node_coords = BTreeMap::new();
    let mut node_grid = BTreeMap::new();

    let mut get_node = |ix2: usize, iy2: usize, iz2: usize| -> u32 {
        if let Some(&id) = node_grid.get(&(ix2, iy2, iz2)) {
            return id;
        }
        let x = if ix2.is_multiple_of(2) { x_coords[ix2 / 2] } else { 0.5 * (x_coords[ix2 / 2] + x_coords[ix2 / 2 + 1]) };
        let y = if iy2.is_multiple_of(2) { y_coords[iy2 / 2] } else { 0.5 * (y_coords[iy2 / 2] + y_coords[iy2 / 2 + 1]) };
        let z = if iz2.is_multiple_of(2) { z_coords[iz2 / 2] } else { 0.5 * (z_coords[iz2 / 2] + z_coords[iz2 / 2 + 1]) };
        let id = next_node;
        next_node += 1;
        let _ = m.set_node(id, [x, y, z]);
        node_coords.insert(id, [x, y, z]);
        node_grid.insert((ix2, iy2, iz2), id);
        id
    };

    let mut elems = Vec::new();
    let mut all_elems = Vec::new();
    let mut top_faces = Vec::new();
    let mut crack_faces = Vec::new();
    let mut next_el = 1_u32;

    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                push_hex20_brick(&mut elems, &mut next_el, &mut get_node, 2 * ix, 2 * iy, 2 * iz);
                let el_id = next_el - 1;
                all_elems.push(el_id);
                if iy + 1 == ny {
                    top_faces.push(ElementFace { element: el_id, face: 5 });
                }
                if iy == 0 && x_coords[ix + 1] <= half_a + tol {
                    crack_faces.push(ElementFace { element: el_id, face: 3 });
                }
            }
        }
    }

    let ix_tip = 3_usize; // x = 10.0 * len_scale
    let mut front_nodes = Vec::new();
    for iz2 in 0..=2 * nz {
        front_nodes.push(get_node(2 * ix_tip, 0, iz2));
    }
    drop(get_node);

    for (el_id, conn) in elems {
        let _ = m.set_element(el_id, ElementKind::Hex20, conn);
    }

    let _ = m.add_set("all", Set { elements: all_elems, ..Set::default() });
    let _ = m.add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young, poisson }), ..Material::default() });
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

    let mut x0 = Vec::new();
    let mut y0_lig = Vec::new();
    let mut z0 = Vec::new();
    for (&nid, &xyz) in &node_coords {
        if xyz[0].abs() <= tol {
            x0.push(nid);
        }
        if xyz[1].abs() <= tol && xyz[0] >= half_a - tol {
            y0_lig.push(nid);
        }
        if xyz[2].abs() <= tol {
            z0.push(nid);
        }
    }

    // Explicitly disable geometric nonlinearity (`NonlinearStatic::default()` enables finite strain
    // and follower pressure, which breaks linear-elastic superposition).
    let mut step = Step::new(
        "load",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();

    let _ = m.add_set("x0", Set { nodes: x0, ..Set::default() });
    let _ = m.add_boundary_condition(
        "sym_x",
        BoundaryCondition::Displacement { target: Target::Set("x0".into()), values: [Some(0.0), None, None, None, None, None] },
    );
    let _ = m.add_set("y0_lig", Set { nodes: y0_lig, ..Set::default() });
    let _ = m.add_boundary_condition(
        "sym_y",
        BoundaryCondition::Displacement { target: Target::Set("y0_lig".into()), values: [None, Some(0.0), None, None, None, None] },
    );
    let _ = m.add_set("z0", Set { nodes: z0, ..Set::default() });
    let _ = m.add_boundary_condition(
        "sym_z",
        BoundaryCondition::Displacement { target: Target::Set("z0".into()), values: [None, None, Some(0.0), None, None, None] },
    );
    step.boundary_conditions.insert("sym_x".into());
    step.boundary_conditions.insert("sym_y".into());
    step.boundary_conditions.insert("sym_z".into());

    let mut tsets = Vec::new();
    if use_face_pressure {
        let field = FaceTractionField::Pressure(std::sync::Arc::new(move |_| sigma));
        let tset = apply_consistent_face_tractions(&mut m, &mut step, &crack_faces, field, "cf_p").expect("apply crack-face pressure");
        tsets.push(tset);
    } else {
        let _ = m.add_set("top", Set { faces: top_faces, ..Set::default() });
        let _ = m.add_load("tension", Load::Pressure { set: "top".into(), magnitude: -sigma });
        step.loads.insert("tension".into());
    }
    let _ = m.add_step(step, None);

    let tset_refs: Vec<_> = tsets.iter().collect();
    let ctx = FieldCraftContext::from_model_with_tractions(&m, "load", &[], &tset_refs, false).expect("build fracture context");

    let cfg = DomainConfig {
        front_nodes,
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
        tangent_override: None,
        curvature_mode: CurvatureMode::Auto,
        q_profile: QProfile::PointwiseStation { style: PointwiseStyle::Auto, order: FrontQOrder::Linear, include_midside_stations: false },
        min_ring: 1,
        max_ring: 3,
        summary_ring_range: (2, 3),
        symmetry: SymmetryPlane::QuarterX2X3,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::None,
        include_j_therm: false,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
    };
    let domain = PreparedDomain::new(&ctx, cfg).expect("prepare domain");

    let mut result: Option<FractureStepResult> = None;
    let mut observer = |snap: &dyn GaussPointSnapshot| -> solver::Result<()> {
        result = Some(domain.evaluate_j(snap, StepMetadata { step_index: 0 }).map_err(|e| solver::Error::Invalid(e.to_string()))?);
        Ok(())
    };
    solve_nonlinear_with(
        &m,
        Some("load"),
        &Limits::default(),
        NonlinearOptions { initial: None, observer: Some(&mut observer), ..Default::default() },
    )
    .expect("solve quarter CCP");
    result.expect("observer produced fracture result")
}

#[test]
fn emit_j_ring_spread_and_superposition_and_unit_scaling() {
    let t0 = Instant::now();
    let r_tension_mm = solve_quarter_ccp(1.0, 1.0, false);
    let st_t = &r_tension_mm.stations[0];
    let spread_pct = st_t.ring_spread_pct.expect("ring_spread_pct present across rings 2..=3");
    let t0_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    emit_metric("inv::j_ring_spread_pct", &[("ring_spread_pct", spread_pct)], t0_ms);

    let t1 = Instant::now();
    let r_face_mm = solve_quarter_ccp(1.0, 1.0, true);
    let st_f = &r_face_mm.stations[0];
    let j_diff = (st_f.j_mean - st_t.j_mean).abs() / st_t.j_mean.abs().max(1.0e-30);
    let t1_ms = u64::try_from(t1.elapsed().as_millis()).unwrap_or(u64::MAX);
    emit_metric("inv::crack_face_superposition", &[("max_rel_diff", j_diff)], t1_ms);

    let t2 = Instant::now();
    let r_face_m_pa = solve_quarter_ccp(1.0e-3, 1.0e6, true);
    let st_si = &r_face_m_pa.stations[0];
    // J [N/mm] = 1e-3 * J [N/m]; K_J [MPa*sqrt(mm)] = sqrt(1000) * K_J [MPa*sqrt(m)].
    let j_scaled = 1.0e-3 * st_si.j_mean;
    let k_scaled = 1000.0_f64.sqrt() * 1.0e-6 * st_si.k_j;
    let j_err = (j_scaled - st_f.j_mean).abs() / st_f.j_mean.abs().max(1.0e-30);
    let k_err = (k_scaled - st_f.k_j).abs() / st_f.k_j.abs().max(1.0e-30);
    let max_rel_err = j_err.max(k_err);
    let t2_ms = u64::try_from(t2.elapsed().as_millis()).unwrap_or(u64::MAX);
    emit_metric("inv::unit_scaling_m_pa_vs_mm_mpa", &[("max_rel_err", max_rel_err)], t2_ms);

    assert!(st_t.j_mean > 0.0);
    assert!(st_f.j_mean > 0.0);
    assert!(max_rel_err.is_finite());
}

#[test]
fn emit_quarter_point_wedge_singularity() {
    let t0 = Instant::now();
    let r_len = 1.0_f64;
    let z_len = 1.0_f64;
    let alpha = std::f64::consts::FRAC_PI_4;
    let c = alpha.cos();
    let s = alpha.sin();

    // Collapsed quarter-point Hex20 wedge matching `ElementKind::Hex20` node ordering:
    // xi = -1 face (nodes 0, 3, 4, 7 and edge mids 11, 15, 16, 19) collapsed onto the crack front
    // along z; radial midside nodes placed at 0.25 * r_len.
    let mut coords = [[0.0_f64; 3]; 20];
    // Bottom face (z = 0)
    coords[0] = [0.0, 0.0, 0.0];
    coords[1] = [r_len, 0.0, 0.0];
    coords[2] = [r_len * c, r_len * s, 0.0];
    coords[3] = [0.0, 0.0, 0.0];
    // Top face (z = z_len)
    coords[4] = [0.0, 0.0, z_len];
    coords[5] = [r_len, 0.0, z_len];
    coords[6] = [r_len * c, r_len * s, z_len];
    coords[7] = [0.0, 0.0, z_len];
    // Bottom midsides
    coords[8] = [0.25 * r_len, 0.0, 0.0];
    coords[9] = [0.5 * r_len * (1.0 + c), 0.5 * r_len * s, 0.0];
    coords[10] = [0.25 * r_len * c, 0.25 * r_len * s, 0.0];
    coords[11] = [0.0, 0.0, 0.0];
    // Top midsides
    coords[12] = [0.25 * r_len, 0.0, z_len];
    coords[13] = [0.5 * r_len * (1.0 + c), 0.5 * r_len * s, z_len];
    coords[14] = [0.25 * r_len * c, 0.25 * r_len * s, z_len];
    coords[15] = [0.0, 0.0, z_len];
    // Vertical midsides
    coords[16] = [0.0, 0.0, 0.5 * z_len];
    coords[17] = [r_len, 0.0, 0.5 * z_len];
    coords[18] = [r_len * c, r_len * s, 0.5 * z_len];
    coords[19] = [0.0, 0.0, 0.5 * z_len];

    // 3x3x3 Gauss-point Jacobian ratio (dimensionless, unit-independent).
    let g3 = gauss_legendre(3);
    let mut min_det = f64::INFINITY;
    let mut max_det = 0.0_f64;
    for &(xi, _) in g3 {
        for &(eta, _) in g3 {
            for &(zeta, _) in g3 {
                let shape = hex20([xi, eta, zeta]);
                let mut jac = [[0.0_f64; 3]; 3];
                for (a, &dn) in shape.derivatives().iter().enumerate() {
                    for k in 0..3 {
                        for m in 0..3 {
                            jac[k][m] += coords[a][k] * dn[m];
                        }
                    }
                }
                let (_, det_j) = inverse3(&jac).expect("invertible quarter-point Jacobian");
                min_det = min_det.min(det_j);
                max_det = max_det.max(det_j);
            }
        }
    }
    let min_det_j_ratio = min_det / max_det;

    // Straight radial edge (eta = -1, zeta = -1): tied crack-tip displacement field u_x = s_param
    // produces du/dr = 1 / (2 sqrt(r)), log-log slope = -0.50000.
    // (Do NOT sample eta = 0 on serendipity Hex20, which lacks a mid-face node!)
    let mut u_x = [0.0_f64; 20];
    for (a, p) in coords.iter().enumerate() {
        let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
        u_x[a] = (r / r_len).sqrt();
    }
    let s_samples = [0.02_f64, 0.05, 0.10, 0.20];
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for &s_param in &s_samples {
        let xi = 2.0 * s_param - 1.0;
        let shape = hex20([xi, -1.0, -1.0]);
        let mut x = 0.0;
        let mut dx_dxi = 0.0;
        let mut du_dxi = 0.0;
        for a in 0..20 {
            x += shape.n[a] * coords[a][0];
            dx_dxi += shape.derivatives()[a][0] * coords[a][0];
            du_dxi += shape.derivatives()[a][0] * u_x[a];
        }
        let du_dr = (du_dxi / dx_dxi).abs();
        xs.push(x.ln());
        ys.push(du_dr.ln());
    }
    let mean_x = xs.iter().sum::<f64>() / (xs.len() as f64);
    let mean_y = ys.iter().sum::<f64>() / (ys.len() as f64);
    let num: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mean_x) * (y - mean_y)).sum();
    let den: f64 = xs.iter().map(|x| (x - mean_x) * (x - mean_x)).sum();
    let slope = num / den;
    let slope_err = (slope - (-0.5)).abs();

    let ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    emit_metric(
        "inv::quarter_point_wedge_singularity",
        &[("min_det_j_ratio", min_det_j_ratio), ("edge_r_inv_sqrt_slope_err", slope_err)],
        ms,
    );
    assert!(min_det_j_ratio > 0.0);
    assert!(slope_err < 0.05, "slope={slope}");
}
