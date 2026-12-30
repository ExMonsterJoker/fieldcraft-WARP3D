//! Stage 2 solver-free invariant verification suite using `AnalyticalSnapshot`.
//!
//! Zero `fieldcraft-solver` code executes in this test binary. Covers:
//! - 2.1: Complete `NaN` / `+Inf` / `-Inf` boundary rejection matrix across all 10
//!   boundary fields (`load_factor`, `displacement`, and all 8 `GaussPointData` fields).
//! - 2.2: 3D `SE(3)` rigid-body rotation & translation invariance (8 octant rotations +
//!   large offset), finite-strain `F' = R F R^T` objectivity, rigid-body displacement
//!   invariance, and scaling/sign homogeneity.
//! - 2.3: Mode orthogonality (pure Modes I, II, III) and straight-front pure `T`-stress
//!   discretization-calibrated quadrature convergence.

mod common;

use std::collections::BTreeMap;

use common::{
    TUBE_E, TUBE_NU, TubeFixture, build_hex20_tube, build_hex20_tube_with_radii, populate_williams_plus_t_snapshot, populate_williams_snapshot,
};
use fem::snapshot::GaussPointSnapshot;
use fracture_engine::{
    AdvanceHint, AnalyticalSnapshot, CrackFaceLoad, CurvatureMode, DEFAULT_BOX_TOL_RELAT, DomainConfig, FaceLoadKinematics, FractureContext,
    FractureError, FractureStepResult, FrontOrder, FrontQOrder, InteractionOutcome, InteractionStationResult, KinematicsMode, LoadSchedule,
    PlaneConstraint, PointwiseStyle, PreparedDomain, QProfile, ResidualFormulation, StationResult, StepMetadata, SymmetryPlane, TractionSpec,
};

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

// ============================================================================
// Independent SO(3) / SE(3) tensor & Voigt rotation helpers
// (intentionally independent of `fracture_engine` and `fem::rotation`)
// ============================================================================

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn mat3_transpose(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [[a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]]
}

fn mat3_det(a: &[[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Rodrigues' formula for a proper orthogonal `SO(3)` matrix from axis & angle (degrees).
fn rot_from_axis_angle(axis: [f64; 3], angle_deg: f64) -> [[f64; 3]; 3] {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    assert!(norm > 0.0, "rotation axis must be nonzero");
    let [kx, ky, kz] = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let (s, c) = angle_deg.to_radians().sin_cos();
    let omc = 1.0 - c;
    let r = [
        [c + kx * kx * omc, kx * ky * omc - kz * s, kx * kz * omc + ky * s],
        [ky * kx * omc + kz * s, c + ky * ky * omc, ky * kz * omc - kx * s],
        [kz * kx * omc - ky * s, kz * ky * omc + kx * s, c + kz * kz * omc],
    ];
    let rtr = mat3_mul(&mat3_transpose(&r), &r);
    for (i, row) in rtr.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((val - expected).abs() < 1e-14, "R^T R not identity at ({i},{j}): {val}");
        }
    }
    assert!((mat3_det(&r) - 1.0).abs() < 1e-14, "det(R) must be +1, got {}", mat3_det(&r));
    r
}

fn rot_vec(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

fn transform_pt(r: &[[f64; 3]; 3], d: [f64; 3], x: [f64; 3]) -> [f64; 3] {
    let rx = rot_vec(r, x);
    [rx[0] + d[0], rx[1] + d[1], rx[2] + d[2]]
}

fn rot_mat3(r: &[[f64; 3]; 3], m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    mat3_mul(&mat3_mul(r, m), &mat3_transpose(r))
}

/// Rotate canonical stress Voigt6 `(xx, yy, zz, xy, xz, yz)` as `R S R^T`.
fn rot_stress_voigt6(r: &[[f64; 3]; 3], s: &[f64; 6]) -> [f64; 6] {
    let mat = [[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]];
    let rot = rot_mat3(r, &mat);
    [rot[0][0], rot[1][1], rot[2][2], rot[0][1], rot[0][2], rot[1][2]]
}

/// Rotate canonical engineering strain Voigt6 `(exx, eyy, ezz, gamma_xy, gamma_xz, gamma_yz)`
/// respecting the factor of 2 on engineering shear components (`gamma_ij = 2 * eps_ij`).
fn rot_eng_strain_voigt6(r: &[[f64; 3]; 3], e: &[f64; 6]) -> [f64; 6] {
    let mat = [[e[0], 0.5 * e[3], 0.5 * e[4]], [0.5 * e[3], e[1], 0.5 * e[5]], [0.5 * e[4], 0.5 * e[5], e[2]]];
    let rot = rot_mat3(r, &mat);
    [rot[0][0], rot[1][1], rot[2][2], 2.0 * rot[0][1], 2.0 * rot[0][2], 2.0 * rot[1][2]]
}

fn verify_strain_rotation_helper(r: &[[f64; 3]; 3], e: &[f64; 6]) {
    let e_rot = rot_eng_strain_voigt6(r, e);
    let tr_orig = e[0] + e[1] + e[2];
    let tr_rot = e_rot[0] + e_rot[1] + e_rot[2];
    assert!((tr_orig - tr_rot).abs() < 1e-14 * tr_orig.abs().max(1.0));

    let frob_sq = |v: &[f64; 6]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 0.5 * (v[3] * v[3] + v[4] * v[4] + v[5] * v[5]);
    let f0 = frob_sq(e);
    let f1 = frob_sq(&e_rot);
    assert!((f0 - f1).abs() < 1e-14 * f0.max(1.0));

    let rt = mat3_transpose(r);
    let e_back = rot_eng_strain_voigt6(&rt, &e_rot);
    for c in 0..6 {
        assert!((e_back[c] - e[c]).abs() < 1e-14 * e[c].abs().max(1.0));
    }
}

fn se3_transform(
    ctx: &FractureContext,
    cfg: &DomainConfig,
    snap: &AnalyticalSnapshot,
    r: &[[f64; 3]; 3],
    d: [f64; 3],
) -> (FractureContext, DomainConfig, AnalyticalSnapshot) {
    let mut ctx_t = ctx.clone();
    for xyz in ctx_t.nodes.values_mut() {
        *xyz = transform_pt(r, d, *xyz);
    }
    for cf in &mut ctx_t.crack_faces {
        if let TractionSpec::UniformTraction(t) = cf.traction {
            cf.traction = TractionSpec::UniformTraction(rot_vec(r, t));
        }
    }

    let mut cfg_t = cfg.clone();
    cfg_t.crack_plane_normal = rot_vec(r, cfg.crack_plane_normal);
    cfg_t.advance_hint = match &cfg.advance_hint {
        AdvanceHint::Direction(dir) => AdvanceHint::Direction(rot_vec(r, *dir)),
        AdvanceHint::AwayFromPoint(pt) => AdvanceHint::AwayFromPoint(transform_pt(r, d, *pt)),
        AdvanceHint::PerStation(dirs) => AdvanceHint::PerStation(dirs.iter().map(|v| rot_vec(r, *v)).collect()),
    };

    let mut snap_t = AnalyticalSnapshot::new(snap.load_factor(), snap.increment());
    for &node_id in ctx.nodes.keys() {
        if let Some(u) = snap.node_displacement(node_id) {
            snap_t.insert_node_displacement(node_id, rot_vec(r, u));
        }
    }
    for &elem_label in ctx.elements.keys() {
        let mut pts = snap.element_gauss_points(elem_label).expect("baseline snapshot must contain every element");
        for gp in &mut pts {
            gp.xyz_ref = transform_pt(r, d, gp.xyz_ref);
            gp.f = rot_mat3(r, &gp.f);
            gp.sigma = rot_stress_voigt6(r, &gp.sigma);
            gp.eps_thermal = rot_eng_strain_voigt6(r, &gp.eps_thermal);
            gp.eps_initial = rot_eng_strain_voigt6(r, &gp.eps_initial);
        }
        snap_t.insert_element(elem_label, pts);
    }

    (ctx_t, cfg_t, snap_t)
}

/// Attach normal crack-face `UniformTraction` (`t = ±p * e_2` in the unrotated frame)
/// so tangential traction `t_tilde[0]` is identically zero on straight and curved fronts.
fn attach_normal_crack_face_tractions(fix: &mut TubeFixture, pressure: f64, radius_curv: Option<f64>) {
    let local_x = |p: [f64; 3]| -> f64 {
        if let Some(cap_r) = radius_curv {
            let phi = p[2].atan2(p[0] + cap_r);
            (p[0] + cap_r) * phi.cos() + p[2] * phi.sin() - cap_r
        } else {
            p[0]
        }
    };
    for (&el, entry) in &fix.ctx.elements {
        let centroid_y: f64 = entry.nodes.iter().map(|n| fix.ctx.nodes[n][1]).sum::<f64>() / (entry.nodes.len() as f64);
        // Upper body (y > 0) has outward crack-face normal [0, -1, 0] -> t = -p * n = [0, +p, 0].
        // Lower body (y < 0) has outward crack-face normal [0, +1, 0] -> t = -p * n = [0, -p, 0].
        let traction = if centroid_y >= 0.0 { [0.0, pressure, 0.0] } else { [0.0, -pressure, 0.0] };
        for (fi, f) in entry.kind.faces().iter().enumerate() {
            let ys: Vec<f64> = f.iter().map(|&li| fix.ctx.nodes[&entry.nodes[li]][1]).collect();
            let xs: Vec<f64> = f.iter().map(|&li| local_x(fix.ctx.nodes[&entry.nodes[li]])).collect();
            if ys.iter().all(|&y| y.abs() < 1e-12) && xs.iter().any(|&x| x < -1e-6) {
                fix.ctx.crack_faces.push(CrackFaceLoad {
                    elem_label: el,
                    face_idx: fi,
                    traction: TractionSpec::UniformTraction(traction),
                    schedule: LoadSchedule::GlobalLoadFactor,
                    kinematics: FaceLoadKinematics::ReferenceDead,
                });
            }
        }
    }
    assert!(!fix.ctx.crack_faces.is_empty(), "expected crack faces on tube fixture");
}

fn clone_snapshot_with_load_factor(ctx: &FractureContext, src: &AnalyticalSnapshot, load_factor: f64) -> AnalyticalSnapshot {
    let mut dst = AnalyticalSnapshot::new(load_factor, src.increment());
    for &node_id in ctx.nodes.keys() {
        if let Some(u) = src.node_displacement(node_id) {
            dst.insert_node_displacement(node_id, u);
        }
    }
    for &elem_label in ctx.elements.keys() {
        dst.insert_element(elem_label, src.element_gauss_points(elem_label).unwrap());
    }
    dst
}

fn add_eigenstrains(ctx: &FractureContext, snap: &mut AnalyticalSnapshot, radius_curv: Option<f64>) {
    let alpha = 1.2e-5_f64;
    for &elem_label in ctx.elements.keys() {
        let mut pts = snap.element_gauss_points(elem_label).unwrap();
        for gp in &mut pts {
            let (x1, x2) = if let Some(cap_r) = radius_curv {
                let phi = gp.xyz_ref[2].atan2(gp.xyz_ref[0] + cap_r);
                let xl = (gp.xyz_ref[0] + cap_r) * phi.cos() + gp.xyz_ref[2] * phi.sin() - cap_r;
                (xl, gp.xyz_ref[1])
            } else {
                (gp.xyz_ref[0], gp.xyz_ref[1])
            };
            let dt = 200.0 + 400.0 * x1;
            gp.eps_thermal = [alpha * dt, 1.1 * alpha * dt, 0.9 * alpha * dt, 0.0, 0.0, 0.0];
            gp.eps_initial = [
                2.0e-4 * (1.0 + 0.5 * x1),
                -1.0e-4 * (1.0 - 0.3 * x2),
                1.5e-4 * (1.0 + 0.2 * x1),
                4.0e-4 * (0.8 + 0.6 * x1),
                -3.0e-4 * (0.5 + 0.9 * x1 + 0.2 * x2),
                2.5e-4 * (0.7 - 0.4 * x2),
            ];
        }
        snap.insert_element(elem_label, pts);
    }
}

fn interaction_of(st: &StationResult) -> &InteractionStationResult {
    match &st.interaction {
        InteractionOutcome::Computed(res) => res,
        other => panic!("expected Computed interaction at front_node {}, got {other:?}", st.front_node),
    }
}

fn assert_rel_close(label: &str, actual: f64, expected: f64, rel_tol: f64) {
    let denom = expected.abs().max(1e-30);
    let rel_err = (actual - expected).abs() / denom;
    assert!(rel_err <= rel_tol, "{label}: actual={actual:.16e}, expected={expected:.16e}, rel_err={rel_err:.4e} > tol={rel_tol:.4e}");
}

fn stations_by_front_node(res: &FractureStepResult) -> BTreeMap<u32, &StationResult> {
    res.stations.iter().map(|s| (s.front_node, s)).collect()
}

fn assert_step_station_scalars_close(label: &str, base: &FractureStepResult, cand: &FractureStepResult, rel_tol: f64) {
    let b_map = stations_by_front_node(base);
    let c_map = stations_by_front_node(cand);
    assert_eq!(b_map.len(), c_map.len(), "{label}: station count mismatch");
    for (node_id, b_st) in b_map {
        let c_st = c_map.get(&node_id).unwrap_or_else(|| panic!("{label}: missing front_node {node_id} in rotated result"));
        assert_rel_close(&format!("{label}[n={node_id}].j_mean"), c_st.j_mean, b_st.j_mean, rel_tol);
        assert_rel_close(&format!("{label}[n={node_id}].k_j"), c_st.k_j, b_st.k_j, rel_tol);
        let b_int = interaction_of(b_st);
        let c_int = interaction_of(c_st);
        assert_rel_close(&format!("{label}[n={node_id}].k_i"), c_int.k_i, b_int.k_i, rel_tol);
        assert_rel_close(&format!("{label}[n={node_id}].k_ii"), c_int.k_ii, b_int.k_ii, rel_tol);
        assert_rel_close(&format!("{label}[n={node_id}].k_iii"), c_int.k_iii, b_int.k_iii, rel_tol);
        assert_rel_close(&format!("{label}[n={node_id}].t_11"), c_int.t_11, b_int.t_11, rel_tol);
        assert_rel_close(&format!("{label}[n={node_id}].t_33"), c_int.t_33, b_int.t_33, rel_tol);
    }
}

fn eight_octant_rotations() -> [(&'static str, [[f64; 3]; 3]); 8] {
    [
        ("+++", rot_from_axis_angle([1.0, 2.0, 3.0], 37.0)),
        ("-++", rot_from_axis_angle([-2.0, 1.0, 3.0], 113.0)),
        ("+-+", rot_from_axis_angle([3.0, -1.0, 2.0], 149.0)),
        ("--+", rot_from_axis_angle([-1.0, -3.0, 2.0], 211.0)),
        ("++-", rot_from_axis_angle([2.0, 3.0, -1.0], 253.0)),
        ("-+-", rot_from_axis_angle([-3.0, 2.0, -1.0], 71.0)),
        ("+--", rot_from_axis_angle([1.0, -2.0, -3.0], 127.0)),
        ("---", rot_from_axis_angle([-2.0, -1.0, -3.0], 293.0)),
    ]
}

// ============================================================================
// Stage 2.1 — Complete NaN / Inf Boundary Rejection Matrix (all 10 fields)
// ============================================================================

#[test]
fn stage2_1_nan_inf_boundary_rejection_matrix() {
    let k_i = 40.0 * 1000.0_f64.sqrt();
    let k_ii = 25.0 * 1000.0_f64.sqrt();
    let k_iii = 15.0 * 1000.0_f64.sqrt();

    let fix = build_hex20_tube(4, 8, 1, 1.0, 1.0, None, &IDENTITY);
    let base_snap = populate_williams_snapshot(&fix, &IDENTITY, None, k_i, k_ii, k_iii);
    let cfg = DomainConfig {
        front_nodes: fix.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
        q_profile: QProfile::UniformFrontAdvance,
        min_ring: 1,
        max_ring: 3,
        summary_ring_range: (2, 3),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::None,
        include_j_therm: false,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        ..DomainConfig::default()
    };
    let dom = PreparedDomain::new(&fix.ctx, cfg).unwrap();
    let meta = StepMetadata { step_index: 0 };

    // Confirm valid baseline passes evaluate_all with Computed interaction.
    let base_res = dom.evaluate_all(&base_snap, meta).unwrap();
    assert!(!base_res.stations.is_empty());
    let _ = interaction_of(&base_res.stations[0]);

    let target_elem = *fix.ctx.elements.keys().next().unwrap();
    let target_gp = 1_usize;
    let target_node = fix.ctx.elements[&target_elem].nodes[0];

    let assert_non_finite =
        |snap: &AnalyticalSnapshot, exp_elem: Option<u32>, exp_gp: Option<usize>, exp_node: Option<u32>, exp_field: &'static str, ctx_msg: &str| {
            let err = dom.evaluate_all(snap, meta).expect_err(&format!("expected NonFiniteSnapshotField for {ctx_msg}"));
            assert_eq!(
                err,
                FractureError::NonFiniteSnapshotField { elem_label: exp_elem, gp_idx: exp_gp, node_label: exp_node, field: exp_field },
                "wrong error for {ctx_msg}"
            );
        };

    for (val_name, bad) in [("NAN", f64::NAN), ("INFINITY", f64::INFINITY), ("NEG_INFINITY", f64::NEG_INFINITY)] {
        // 1. load_factor
        let bad_lf = clone_snapshot_with_load_factor(&fix.ctx, &base_snap, bad);
        assert_non_finite(&bad_lf, None, None, None, "load_factor", val_name);

        // 2. displacement (all 3 components)
        for k in 0..3 {
            let mut s = base_snap.clone();
            let mut u = s.node_displacement(target_node).unwrap();
            u[k] = bad;
            s.insert_node_displacement(target_node, u);
            assert_non_finite(&s, None, None, Some(target_node), "displacement", &format!("displacement[{k}]={val_name}"));
        }

        // Helper for single-GP field mutations via insert_element
        let check_gp_field = |field: &'static str, mutate: &dyn Fn(&mut fem::snapshot::GaussPointData), label: String| {
            let mut s = base_snap.clone();
            let mut pts = s.element_gauss_points(target_elem).unwrap();
            mutate(&mut pts[target_gp]);
            s.insert_element(target_elem, pts);
            assert_non_finite(&s, Some(target_elem), Some(target_gp), None, field, &label);
        };

        // 3. xyz_ref (mutated via insert_element; AnalyticalSnapshot::from_fields overwrites it)
        for c in 0..3 {
            check_gp_field("xyz_ref", &|gp| gp.xyz_ref[c] = bad, format!("xyz_ref[{c}]={val_name}"));
        }
        // 4. f (all 3x3 entries)
        for r in 0..3 {
            for c in 0..3 {
                check_gp_field("f", &|gp| gp.f[r][c] = bad, format!("f[{r}][{c}]={val_name}"));
            }
        }
        // 5. sigma (all 6 entries)
        for c in 0..6 {
            check_gp_field("sigma", &|gp| gp.sigma[c] = bad, format!("sigma[{c}]={val_name}"));
        }
        // 6. w_elastic_0
        check_gp_field("w_elastic_0", &|gp| gp.w_elastic_0 = bad, format!("w_elastic_0={val_name}"));
        // 7. w_plastic_0
        check_gp_field("w_plastic_0", &|gp| gp.w_plastic_0 = bad, format!("w_plastic_0={val_name}"));
        // 8. plastic_strain
        check_gp_field("plastic_strain", &|gp| gp.plastic_strain = bad, format!("plastic_strain={val_name}"));
        // 9. eps_thermal (all 6 entries)
        for c in 0..6 {
            check_gp_field("eps_thermal", &|gp| gp.eps_thermal[c] = bad, format!("eps_thermal[{c}]={val_name}"));
        }
        // 10. eps_initial (all 6 entries)
        for c in 0..6 {
            check_gp_field("eps_initial", &|gp| gp.eps_initial[c] = bad, format!("eps_initial[{c}]={val_name}"));
        }
    }

    // Explicit guard assertions: plastic_strain = NaN and eps_thermal = [NaN; 6] must fail loud
    // with NonFiniteSnapshotField rather than bypassing check_mechanical_only or ACTIVE_FIELD_TOL.
    {
        let mut s = base_snap.clone();
        let mut pts = s.element_gauss_points(target_elem).unwrap();
        pts[target_gp].plastic_strain = f64::NAN;
        s.insert_element(target_elem, pts);
        assert_non_finite(&s, Some(target_elem), Some(target_gp), None, "plastic_strain", "explicit plastic_strain=NaN");
    }
    {
        let mut s = base_snap;
        let mut pts = s.element_gauss_points(target_elem).unwrap();
        pts[target_gp].eps_thermal = [f64::NAN; 6];
        s.insert_element(target_elem, pts);
        assert_non_finite(&s, Some(target_elem), Some(target_gp), None, "eps_thermal", "explicit eps_thermal=[NaN;6]");
    }
}

// ============================================================================
// Stage 2.2 — 3D SE(3) Invariance (Straight, Curved, Finite-Strain F)
// ============================================================================

#[test]
fn stage2_2_se3_invariance_straight_and_curved() {
    let k_i = 40.0 * 1000.0_f64.sqrt();
    let k_ii = 25.0 * 1000.0_f64.sqrt();
    let k_iii = 15.0 * 1000.0_f64.sqrt();
    let t_11 = -80.0_f64;
    let e33 = 2.0e-4_f64;
    let offset = [1.25e4_f64, -2.5e4_f64, 7.5e3_f64];
    let rotations = eight_octant_rotations();
    let meta = StepMetadata { step_index: 0 };

    // Sanity-check independent engineering-strain Voigt rotation helper (factor-of-2 shear)
    let sample_strain = [2.0e-4, -1.0e-4, 1.5e-4, 4.0e-4, -3.0e-4, 2.5e-4];
    for (_, r) in &rotations {
        verify_strain_rotation_helper(r, &sample_strain);
    }

    // 1. Straight multi-station front with mixed-mode K + T + traction + thermal + shear eps_init
    // Macroscopic 10 mm scale (matching Test 3) so IEEE-754 storage rounding of X' = R X + d
    // at |d| = 2.5e4 stays well below the strict 1e-11 invariance tolerance.
    let straight_radii = [6.0, 6.8, 7.6, 8.4, 9.2, 10.0];
    let mut fix_s = build_hex20_tube_with_radii(6, 16, 2, 10.0, Some(&straight_radii), 20.0, None, &IDENTITY);
    attach_normal_crack_face_tractions(&mut fix_s, 15.0, None);
    let mut snap_s = populate_williams_plus_t_snapshot(&fix_s, &IDENTITY, None, k_i, k_ii, k_iii, t_11, e33);
    add_eigenstrains(&fix_s.ctx, &mut snap_s, None);
    let cfg_s = DomainConfig {
        front_nodes: fix_s.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
        q_profile: QProfile::PointwiseStation { style: PointwiseStyle::Auto, order: FrontQOrder::Quadratic, include_midside_stations: false },
        min_ring: 1,
        max_ring: 5,
        summary_ring_range: (2, 5),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::EigenstrainGradient { include_j_init: true },
        include_j_therm: true,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        ..DomainConfig::default()
    };
    let dom_s = PreparedDomain::new(&fix_s.ctx, cfg_s.clone()).unwrap();
    let base_s = dom_s.evaluate_all(&snap_s, meta).unwrap();
    assert!(base_s.stations.len() >= 2, "straight test should evaluate multiple stations");
    let mut saw_face = false;
    let mut saw_therm = false;
    let mut saw_init = false;
    for st in &base_s.stations {
        assert!(st.j_mean.abs() > 1e-3, "baseline j_mean too small: {}", st.j_mean);
        assert!(st.k_j.abs() > 1e-3, "baseline k_j too small: {}", st.k_j);
        let int = interaction_of(st);
        assert!(int.k_i.abs() > 1e-3);
        assert!(int.k_ii.abs() > 1e-3);
        assert!(int.k_iii.abs() > 1e-3);
        assert!(int.t_11.abs() > 1e-3);
        assert!(int.t_33.abs() > 1e-3);
        for ring in &st.rings {
            saw_face |= ring.j_face.abs() > 1e-12;
            saw_therm |= ring.j_therm.abs() > 1e-12;
            saw_init |= ring.j_init_or_j7_j8.abs() > 1e-12;
        }
    }
    assert!(saw_face && saw_therm && saw_init, "all J terms (face={saw_face}, therm={saw_therm}, init={saw_init}) must be active");

    for (oct, r) in &rotations {
        let (ctx_t, cfg_t, snap_t) = se3_transform(&fix_s.ctx, &cfg_s, &snap_s, r, offset);
        let dom_t = PreparedDomain::new(&ctx_t, cfg_t).unwrap();
        let res_t = dom_t.evaluate_all(&snap_t, meta).unwrap();
        assert_step_station_scalars_close(&format!("straight_se3[{oct}]"), &base_s, &res_t, 1e-11);
    }

    // 2. Curved front (R = 100.0) with mixed-mode K + T + traction + thermal + shear eps_init
    let r_curv = 100.0_f64;
    let curved_radii = [1.2, 1.36, 1.52, 1.68, 1.84, 2.0];
    let mut fix_c = build_hex20_tube_with_radii(6, 16, 4, 2.0, Some(&curved_radii), 2.0, Some(r_curv), &IDENTITY);
    attach_normal_crack_face_tractions(&mut fix_c, 15.0, Some(r_curv));
    let mut snap_c = populate_williams_plus_t_snapshot(&fix_c, &IDENTITY, Some(r_curv), k_i, k_ii, k_iii, t_11, e33);
    add_eigenstrains(&fix_c.ctx, &mut snap_c, Some(r_curv));
    let cfg_c = DomainConfig {
        front_nodes: fix_c.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::AwayFromPoint([-r_curv, 0.0, 0.0]),
        curvature_mode: CurvatureMode::Circular,
        q_profile: QProfile::PointwiseStation {
            style: PointwiseStyle::SingleStation(2),
            order: FrontQOrder::Quadratic,
            include_midside_stations: false,
        },
        min_ring: 1,
        max_ring: 5,
        summary_ring_range: (2, 5),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::EigenstrainGradient { include_j_init: true },
        include_j_therm: true,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        ..DomainConfig::default()
    };
    let dom_c = PreparedDomain::new(&fix_c.ctx, cfg_c.clone()).unwrap();
    let base_c = dom_c.evaluate_all(&snap_c, meta).unwrap();
    {
        let st = &base_c.stations[0];
        assert!(st.j_mean.abs() > 1e-3);
        assert!(st.k_j.abs() > 1e-3);
        let int = interaction_of(st);
        assert!(int.k_i.abs() > 1e-3);
        assert!(int.k_ii.abs() > 1e-3);
        assert!(int.k_iii.abs() > 1e-3);
        assert!(int.t_11.abs() > 1e-3);
        assert!(int.t_33.abs() > 1e-3);
    }
    for (oct, r) in &rotations {
        let (ctx_t, cfg_t, snap_t) = se3_transform(&fix_c.ctx, &cfg_c, &snap_c, r, offset);
        let dom_t = PreparedDomain::new(&ctx_t, cfg_t).unwrap();
        let res_t = dom_t.evaluate_all(&snap_t, meta).unwrap();
        assert_step_station_scalars_close(&format!("curved_se3[{oct}]"), &base_c, &res_t, 1e-10);
    }

    // 3. Finite-strain objectivity: F' = R F R^T with non-identity asymmetric F
    let mut fix_f = build_hex20_tube_with_radii(6, 16, 2, 10.0, Some(&straight_radii), 20.0, None, &IDENTITY);
    attach_normal_crack_face_tractions(&mut fix_f, 15.0, None);
    let mut snap_f = populate_williams_snapshot(&fix_f, &IDENTITY, None, k_i, k_ii, k_iii);
    for &elem_label in fix_f.ctx.elements.keys() {
        let mut pts = snap_f.element_gauss_points(elem_label).unwrap();
        for gp in &mut pts {
            let x1 = 0.1 * gp.xyz_ref[0];
            let x2 = 0.1 * gp.xyz_ref[1];
            let f_mat =
                [[1.04 + 0.01 * x1, 0.03 + 0.005 * x2, -0.02], [-0.01, 0.98 - 0.008 * x2, 0.025 + 0.004 * x1], [0.015, -0.02, 1.01 + 0.003 * x1]];
            assert!(mat3_det(&f_mat) > 0.9, "F must stay well-conditioned");
            gp.f = f_mat;
        }
        snap_f.insert_element(elem_label, pts);
    }
    let cfg_f = DomainConfig {
        front_nodes: fix_f.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
        q_profile: QProfile::UniformFrontAdvance,
        min_ring: 1,
        max_ring: 5,
        summary_ring_range: (2, 5),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::FiniteStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::None,
        include_j_therm: false,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        ..DomainConfig::default()
    };
    let dom_f = PreparedDomain::new(&fix_f.ctx, cfg_f.clone()).unwrap();
    let base_f = dom_f.evaluate_j(&snap_f, meta).unwrap();
    assert!(base_f.stations[0].j_mean.abs() > 1e-3);
    assert!(base_f.stations[0].k_j.abs() > 1e-3);
    for (oct, r) in &rotations {
        let (ctx_t, cfg_t, snap_t) = se3_transform(&fix_f.ctx, &cfg_f, &snap_f, r, offset);
        let dom_t = PreparedDomain::new(&ctx_t, cfg_t).unwrap();
        let res_t = dom_t.evaluate_j(&snap_t, meta).unwrap();
        let b_map = stations_by_front_node(&base_f);
        let c_map = stations_by_front_node(&res_t);
        for (node_id, b_st) in b_map {
            let c_st = c_map[&node_id];
            assert_rel_close(&format!("finite_strain_se3[{oct}][n={node_id}].j_mean"), c_st.j_mean, b_st.j_mean, 1e-11);
            assert_rel_close(&format!("finite_strain_se3[{oct}][n={node_id}].k_j"), c_st.k_j, b_st.k_j, 1e-11);
        }
    }
}

// ============================================================================
// Stage 2.2 — Rigid-Body Displacement Invariance & Scaling/Sign Homogeneity
// ============================================================================

#[test]
fn stage2_2_rigid_displacement_and_scaling_homogeneity() {
    let k_i = 40.0 * 1000.0_f64.sqrt();
    let k_ii = 25.0 * 1000.0_f64.sqrt();
    let k_iii = 15.0 * 1000.0_f64.sqrt();
    let t_11 = -80.0_f64;
    let e33 = 2.0e-4_f64;
    let meta = StepMetadata { step_index: 0 };

    // Larger scale (r_outer = 10.0) so |u| ~ O(1e-2) and adding u_0 = [100, -50, 25]
    // retains well over 11 digits of precision in du/dX.
    let radii = [6.0, 6.8, 7.6, 8.4, 9.2, 10.0];
    let mut fix = build_hex20_tube_with_radii(6, 16, 2, 10.0, Some(&radii), 20.0, None, &IDENTITY);
    attach_normal_crack_face_tractions(&mut fix, 15.0, None);
    let mut base_snap = populate_williams_plus_t_snapshot(&fix, &IDENTITY, None, k_i, k_ii, k_iii, t_11, e33);
    add_eigenstrains(&fix.ctx, &mut base_snap, None);

    let cfg = DomainConfig {
        front_nodes: fix.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
        q_profile: QProfile::UniformFrontAdvance,
        min_ring: 1,
        max_ring: 5,
        summary_ring_range: (2, 5),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::EigenstrainGradient { include_j_init: true },
        include_j_therm: true,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        ..DomainConfig::default()
    };
    let dom = PreparedDomain::new(&fix.ctx, cfg.clone()).unwrap();
    let base_res = dom.evaluate_all(&base_snap, meta).unwrap();

    // 1. Rigid-body displacement invariance: u' = u + u_0
    let u0 = [100.0_f64, -50.0_f64, 25.0_f64];
    let mut snap_rb = base_snap.clone();
    for &node_id in fix.ctx.nodes.keys() {
        let u = snap_rb.node_displacement(node_id).unwrap();
        snap_rb.insert_node_displacement(node_id, [u[0] + u0[0], u[1] + u0[1], u[2] + u0[2]]);
    }
    let res_rb = dom.evaluate_all(&snap_rb, meta).unwrap();
    assert_step_station_scalars_close("rigid_disp", &base_res, &res_rb, 1e-11);

    // 2. Scaling & sign homogeneity: (u, sigma, eps_th, eps_init, t) -> lambda*(...), w_e0 -> lambda^2*w_e0
    for lambda in [3.7_f64, -1.0_f64] {
        let mut ctx_s = fix.ctx.clone();
        for cf in &mut ctx_s.crack_faces {
            if let TractionSpec::UniformTraction(t) = cf.traction {
                cf.traction = TractionSpec::UniformTraction([lambda * t[0], lambda * t[1], lambda * t[2]]);
            }
        }
        let mut snap_s = base_snap.clone();
        for &node_id in ctx_s.nodes.keys() {
            let u = snap_s.node_displacement(node_id).unwrap();
            snap_s.insert_node_displacement(node_id, [lambda * u[0], lambda * u[1], lambda * u[2]]);
        }
        for &elem_label in ctx_s.elements.keys() {
            let mut pts = snap_s.element_gauss_points(elem_label).unwrap();
            for gp in &mut pts {
                for c in 0..6 {
                    gp.sigma[c] *= lambda;
                    gp.eps_thermal[c] *= lambda;
                    gp.eps_initial[c] *= lambda;
                }
                gp.w_elastic_0 *= lambda * lambda;
            }
            snap_s.insert_element(elem_label, pts);
        }

        let dom_s = PreparedDomain::new(&ctx_s, cfg.clone()).unwrap();
        let res_s = dom_s.evaluate_all(&snap_s, meta).unwrap();
        let b_st = &base_res.stations[0];
        let s_st = &res_s.stations[0];
        let b_int = interaction_of(b_st);
        let s_int = interaction_of(s_st);

        assert_rel_close(&format!("scale[{lambda}].j_mean"), s_st.j_mean, lambda * lambda * b_st.j_mean, 1e-11);
        assert_rel_close(&format!("scale[{lambda}].k_j"), s_st.k_j, lambda.abs() * b_st.k_j, 1e-11);
        assert_rel_close(&format!("scale[{lambda}].k_i"), s_int.k_i, lambda * b_int.k_i, 1e-11);
        assert_rel_close(&format!("scale[{lambda}].k_ii"), s_int.k_ii, lambda * b_int.k_ii, 1e-11);
        assert_rel_close(&format!("scale[{lambda}].k_iii"), s_int.k_iii, lambda * b_int.k_iii, 1e-11);
        assert_rel_close(&format!("scale[{lambda}].t_11"), s_int.t_11, lambda * b_int.t_11, 1e-11);
        assert_rel_close(&format!("scale[{lambda}].t_33"), s_int.t_33, lambda * b_int.t_33, 1e-11);
    }
}

// ============================================================================
// Stage 2.3 — Mode Orthogonality & Energy Consistency (Discretization-Calibrated)
// ============================================================================

#[test]
fn stage2_3_mode_orthogonality_and_energy_consistency() {
    let radii = [0.60, 0.68, 0.76, 0.84, 0.92, 1.00];
    let meta = StepMetadata { step_index: 0 };

    let eval_straight = |n_theta: usize, ki: f64, kii: f64, kiii: f64, t11: f64| {
        let fix = build_hex20_tube_with_radii(6, n_theta, 2, 1.0, Some(&radii), 2.0, None, &IDENTITY);
        let snap = if t11 == 0.0 {
            populate_williams_snapshot(&fix, &IDENTITY, None, ki, kii, kiii)
        } else {
            populate_williams_plus_t_snapshot(&fix, &IDENTITY, None, ki, kii, kiii, t11, 0.0)
        };
        let cfg = DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: [0.0, 1.0, 0.0],
            advance_hint: AdvanceHint::Direction([1.0, 0.0, 0.0]),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 5,
            summary_ring_range: (2, 5),
            symmetry: SymmetryPlane::None,
            kinematics: KinematicsMode::SmallStrain,
            plane_constraint: PlaneConstraint::PlaneStrain,
            residual: ResidualFormulation::None,
            include_j_therm: false,
            box_tol_relat: DEFAULT_BOX_TOL_RELAT,
            ..DomainConfig::default()
        };
        let dom = PreparedDomain::new(&fix.ctx, cfg).unwrap();
        let res = dom.evaluate_all(&snap, meta).unwrap();
        interaction_of(&res.stations[0]).clone()
    };

    // Pure Mode I
    let m1 = eval_straight(24, 1.0, 0.0, 0.0, 0.0);
    assert_rel_close("pure_mode1.k_i", m1.k_i, 1.0, 5e-4);
    assert!(m1.k_ii.abs() < 1e-10, "pure Mode I leaked k_ii={}", m1.k_ii);
    assert!(m1.k_iii.abs() < 1e-10, "pure Mode I leaked k_iii={}", m1.k_iii);
    assert!(m1.energy_consistency_rel_err.unwrap() < 5e-4, "pure Mode I energy_consistency_rel_err={:?}", m1.energy_consistency_rel_err);

    // Pure Mode II
    let m2 = eval_straight(24, 0.0, 1.0, 0.0, 0.0);
    assert_rel_close("pure_mode2.k_ii", m2.k_ii, 1.0, 5e-4);
    assert!(m2.k_i.abs() < 1e-10, "pure Mode II leaked k_i={}", m2.k_i);
    assert!(m2.k_iii.abs() < 1e-10, "pure Mode II leaked k_iii={}", m2.k_iii);
    assert!(m2.energy_consistency_rel_err.unwrap() < 5e-4, "pure Mode II energy_consistency_rel_err={:?}", m2.energy_consistency_rel_err);

    // Pure Mode III
    let m3 = eval_straight(24, 0.0, 0.0, 1.0, 0.0);
    assert_rel_close("pure_mode3.k_iii", m3.k_iii, 1.0, 5e-4);
    assert!(m3.k_i.abs() < 1e-10, "pure Mode III leaked k_i={}", m3.k_i);
    assert!(m3.k_ii.abs() < 1e-10, "pure Mode III leaked k_ii={}", m3.k_ii);
    assert!(m3.energy_consistency_rel_err.unwrap() < 5e-4, "pure Mode III energy_consistency_rel_err={:?}", m3.energy_consistency_rel_err);

    // Pure straight T-stress (T_11 = 100.0, K = 0):
    // Odd/even symmetry protects K_II and K_III to ~1e-10; I(T_11, K_I^aux) is even-in-y and
    // shrinks monotonically under circumferential refinement.
    let t_coarse = eval_straight(12, 0.0, 0.0, 0.0, 100.0);
    let t_fine = eval_straight(24, 0.0, 0.0, 0.0, 100.0);
    for (name, res) in [("coarse", &t_coarse), ("fine", &t_fine)] {
        assert!(res.k_ii.abs() < 1e-10, "pure T ({name}) leaked k_ii={}", res.k_ii);
        assert!(res.k_iii.abs() < 1e-10, "pure T ({name}) leaked k_iii={}", res.k_iii);
    }
    assert_rel_close("pure_t_fine.t_11", t_fine.t_11, 100.0, 5e-4);
    let t_k_i_bound = 1e-3 * 100.0 * std::f64::consts::PI.sqrt();
    assert!(t_fine.k_i.abs() < t_k_i_bound, "pure T (fine) |k_i|={} >= bound {t_k_i_bound}", t_fine.k_i.abs());
    assert!(
        t_fine.k_i.abs() < t_coarse.k_i.abs(),
        "expected pure T |k_i| to shrink under refinement: fine={} vs coarse={}",
        t_fine.k_i.abs(),
        t_coarse.k_i.abs()
    );

    // Confirm material constants stay consistent with the shared tube fixture
    assert_eq!(TUBE_E, 200_000.0);
    assert_eq!(TUBE_NU, 0.3);
}
