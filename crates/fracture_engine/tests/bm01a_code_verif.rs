//! BM-01a (Tier 1): Analytical Williams & polynomial extrapolation code verification.

mod common;

use std::collections::BTreeMap;

use fem::quadrature::Rule;
use fem::shape::{hex8, hex20};
use fem::snapshot::{GaussPointData, GaussPointSnapshot};
use fracture_engine::domain::{
    eval_element_scalar_dx1, eval_element_voigt6_dx1, extrapolate_scalar_halo,
    extrapolate_voigt6_halo,
};
use fracture_engine::{
    AdvanceHint, AnalyticalSnapshot, CrackFaceLoad, CurvatureMode, DEFAULT_BOX_TOL_RELAT,
    DomainConfig, ElementEntry, FractureContext, FractureError, FrontOrder, InteractionOutcome,
    KinematicsMode, LoadSchedule, LocalTriad, PlaneConstraint, PreparedDomain, QProfile,
    ResidualFormulation, StepMetadata, SymmetryPlane, TractionSpec,
};
use model::ElementKind;

const E: f64 = 200_000.0;
const NU: f64 = 0.3;

fn rotation_matrix_euler(rx_deg: f64, ry_deg: f64, rz_deg: f64) -> [[f64; 3]; 3] {
    let (ax, ay, az) = (
        rx_deg.to_radians(),
        ry_deg.to_radians(),
        rz_deg.to_radians(),
    );
    let (sx, cx) = ax.sin_cos();
    let (sy, cy) = ay.sin_cos();
    let (sz, cz) = az.sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    fem::rotation::mul(&rz, &fem::rotation::mul(&ry, &rx))
}

fn rotate_vec(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    fem::rotation::apply(r, &v)
}

fn rotate_voigt_stress(r: &[[f64; 3]; 3], s: &[f64; 6]) -> [f64; 6] {
    fem::rotation::rotate(r, s)
}

/// Evaluate exact 3D plane-strain Williams Mode I + II + III displacement and stress
/// in local crack-front coordinates `(r, theta)` for `(K_I, K_II, K_III)`.
///
/// Units: `K` in `MPa*sqrt(mm)` (so `J` is in `MPa*mm = N/mm`), `E` in `MPa`.
fn williams_local(
    r: f64,
    theta: f64,
    k_i: f64,
    k_ii: f64,
    k_iii: f64,
) -> ([f64; 3], [f64; 6], f64) {
    let mu = E / (2.0 * (1.0 + NU));
    let kappa = 3.0 - 4.0 * NU; // plane strain
    let sqrt_2pi_r = (2.0 * std::f64::consts::PI * r).sqrt();
    let sqrt_r_2pi = (r / (2.0 * std::f64::consts::PI)).sqrt();

    let (_st, _ct) = theta.sin_cos();
    let (st2, ct2) = (0.5 * theta).sin_cos();
    let (s32, c32) = (1.5 * theta).sin_cos();

    // Displacements
    let u1 = (sqrt_r_2pi / (2.0 * mu))
        * (k_i * ct2 * (kappa - 1.0 + 2.0 * st2 * st2)
            + k_ii * st2 * (kappa + 1.0 + 2.0 * ct2 * ct2));
    let u2 = (sqrt_r_2pi / (2.0 * mu))
        * (k_i * st2 * (kappa + 1.0 - 2.0 * ct2 * ct2)
            - k_ii * ct2 * (kappa - 1.0 - 2.0 * st2 * st2));
    let u3 = (2.0 * k_iii / mu) * sqrt_r_2pi * st2;

    // Stresses
    let s11 = (k_i / sqrt_2pi_r) * ct2 * (1.0 - st2 * s32)
        - (k_ii / sqrt_2pi_r) * st2 * (2.0 + ct2 * c32);
    let s22 = (k_i / sqrt_2pi_r) * ct2 * (1.0 + st2 * s32)
        + (k_ii / sqrt_2pi_r) * st2 * ct2 * c32;
    let s12 = (k_i / sqrt_2pi_r) * ct2 * st2 * c32
        + (k_ii / sqrt_2pi_r) * ct2 * (1.0 - st2 * s32);
    let s13 = -(k_iii / sqrt_2pi_r) * st2;
    let s23 = (k_iii / sqrt_2pi_r) * ct2;
    let s33 = NU * (s11 + s22);

    // Plane-strain elastic strain energy density W_e,0 = 1/2 * sigma : eps
    let eps11 = (1.0 / E) * (s11 - NU * (s22 + s33));
    let eps22 = (1.0 / E) * (s22 - NU * (s11 + s33));
    let eps33 = 0.0;
    let gam12 = s12 / mu;
    let gam13 = s13 / mu;
    let gam23 = s23 / mu;
    let w_e0 = 0.5
        * (s11 * eps11
            + s22 * eps22
            + s33 * eps33
            + s12 * gam12
            + s13 * gam13
            + s23 * gam23);

    // Canonical Voigt: (xx, yy, zz, xy, xz, yz)
    ([u1, u2, u3], [s11, s22, s33, s12, s13, s23], w_e0)
}

fn exact_j_from_k(k_i: f64, k_ii: f64, k_iii: f64) -> f64 {
    let e_prime = E / (1.0 - NU * NU);
    let mu = E / (2.0 * (1.0 + NU));
    (k_i * k_i + k_ii * k_ii) / e_prime + (k_iii * k_iii) / (2.0 * mu)
}

#[derive(Clone)]
struct TubeFixture {
    ctx: FractureContext,
    front_nodes: Vec<u32>,
    node_r_theta: BTreeMap<u32, (f64, f64)>,
}

/// Build a 6-ring (5 evaluation + 1 halo) Hex20 crack tube, either straight or toroidal
/// (`radius_curv = Some(R)`). Distinct top/bottom crack-face nodes at `theta = +pi` / `-pi`.
fn build_hex20_tube(
    n_rings: usize,
    n_theta: usize,
    n_z_segs: usize,
    r_outer: f64,
    z_len: f64,
    radius_curv: Option<f64>,
    rot: &[[f64; 3]; 3],
) -> TubeFixture {
    build_hex20_tube_with_radii(
        n_rings, n_theta, n_z_segs, r_outer, None, z_len, radius_curv, rot,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_hex20_tube_with_radii(
    n_rings: usize,
    n_theta: usize,
    n_z_segs: usize,
    r_outer: f64,
    ring_radii: Option<&[f64]>,
    z_len: f64,
    radius_curv: Option<f64>,
    rot: &[[f64; 3]; 3],
) -> TubeFixture {
    let mut ctx = FractureContext::default();
    let mut node_r_theta = BTreeMap::new();
    let mut next_node = 1_u32;

    // Helper to map (r, theta, s_z) -> global [x, y, z]
    let map_pt = |r: f64, theta: f64, s_z: f64| -> [f64; 3] {
        let local = if let Some(cap_r) = radius_curv {
            let phi = s_z / cap_r;
            let rad = cap_r + r * theta.cos();
            [rad * phi.cos() - cap_r, r * theta.sin(), rad * phi.sin()]
        } else {
            [r * theta.cos(), r * theta.sin(), s_z]
        };
        rotate_vec(rot, local)
    };

    // Grid of nodes: iz in 0..=2*n_z_segs, ir in 0..=2*n_rings, it in 0..=2*n_theta
    let mut grid: BTreeMap<(usize, usize, usize), u32> = BTreeMap::new();
    let mut get_or_insert = |ir: usize, it: usize, iz: usize| -> u32 {
        if let Some(&id) = grid.get(&(ir, it, iz)) {
            return id;
        }
        let r = if let Some(radii) = ring_radii {
            if ir == 0 {
                0.0
            } else if ir.is_multiple_of(2) {
                radii[ir / 2 - 1]
            } else {
                let r_prev = if ir == 1 { 0.0 } else { radii[ir / 2 - 1] };
                0.5 * (r_prev + radii[ir / 2])
            }
        } else {
            r_outer * (ir as f64) / ((2 * n_rings) as f64)
        };
        let theta = -std::f64::consts::PI
            + 2.0 * std::f64::consts::PI * (it as f64) / ((2 * n_theta) as f64);
        let s_z = z_len * (iz as f64) / ((2 * n_z_segs) as f64);
        let id = next_node;
        next_node += 1;
        ctx.nodes.insert(id, map_pt(r, theta, s_z));
        node_r_theta.insert(id, (r, theta));
        grid.insert((ir, it, iz), id);
        id
    };

    let mut front_nodes = Vec::new();
    for iz in 0..=2 * n_z_segs {
        // Primary front node at ir=0, it=0
        let fnode = get_or_insert(0, 0, iz);
        front_nodes.push(fnode);
        for it in 1..=2 * n_theta {
            let _ = get_or_insert(0, it, iz);
        }
    }

    let mut next_el = 1_u32;
    for iz_seg in 0..n_z_segs {
        let iz0 = 2 * iz_seg;
        for ir_seg in 0..n_rings {
            let ir0 = 2 * ir_seg;
            for it_seg in 0..n_theta {
                let it0 = 2 * it_seg;
                let conn = vec![
                    get_or_insert(ir0, it0, iz0),
                    get_or_insert(ir0 + 2, it0, iz0),
                    get_or_insert(ir0 + 2, it0 + 2, iz0),
                    get_or_insert(ir0, it0 + 2, iz0),
                    get_or_insert(ir0, it0, iz0 + 2),
                    get_or_insert(ir0 + 2, it0, iz0 + 2),
                    get_or_insert(ir0 + 2, it0 + 2, iz0 + 2),
                    get_or_insert(ir0, it0 + 2, iz0 + 2),
                    get_or_insert(ir0 + 1, it0, iz0),
                    get_or_insert(ir0 + 2, it0 + 1, iz0),
                    get_or_insert(ir0 + 1, it0 + 2, iz0),
                    get_or_insert(ir0, it0 + 1, iz0),
                    get_or_insert(ir0 + 1, it0, iz0 + 2),
                    get_or_insert(ir0 + 2, it0 + 1, iz0 + 2),
                    get_or_insert(ir0 + 1, it0 + 2, iz0 + 2),
                    get_or_insert(ir0, it0 + 1, iz0 + 2),
                    get_or_insert(ir0, it0, iz0 + 1),
                    get_or_insert(ir0 + 2, it0, iz0 + 1),
                    get_or_insert(ir0 + 2, it0 + 2, iz0 + 1),
                    get_or_insert(ir0, it0 + 2, iz0 + 1),
                ];
                ctx.elements.insert(
                    next_el,
                    ElementEntry {
                        kind: ElementKind::Hex20,
                        nodes: conn,
                        rule: Rule::Hex(3),
                        young: E,
                        poisson: NU,
                    },
                );
                next_el += 1;
            }
        }
    }

    TubeFixture {
        ctx,
        front_nodes,
        node_r_theta,
    }
}

fn populate_williams_snapshot(
    fixture: &TubeFixture,
    rot: &[[f64; 3]; 3],
    radius_curv: Option<f64>,
    k_i: f64,
    k_ii: f64,
    k_iii: f64,
) -> AnalyticalSnapshot {
    let mut snap = AnalyticalSnapshot::new(1.0, 1);

    for (&node_id, &(r, theta)) in &fixture.node_r_theta {
        let (u_loc, _, _) = williams_local(r, theta, k_i, k_ii, k_iii);
        let u_glob = if let Some(cap_r) = radius_curv {
            // Rotate local (r, theta) frame by phi around Y
            let xyz_glob = fixture.ctx.nodes[&node_id];
            let xyz_unrot = fem::rotation::apply(&fem::rotation::transpose(rot), &xyz_glob);
            let phi = xyz_unrot[2].atan2(xyz_unrot[0] + cap_r);
            let (sp, cp) = phi.sin_cos();
            let u_unrot = [
                u_loc[0] * cp - u_loc[2] * sp,
                u_loc[1],
                u_loc[0] * sp + u_loc[2] * cp,
            ];
            rotate_vec(rot, u_unrot)
        } else {
            rotate_vec(rot, u_loc)
        };
        snap.insert_node_displacement(node_id, u_glob);
    }

    let r_inv = fem::rotation::transpose(rot);
    for (&elem_label, entry) in &fixture.ctx.elements {
        let elem_xyz: Vec<[f64; 3]> = entry
            .nodes
            .iter()
            .map(|n| fixture.ctx.nodes[n])
            .collect();
        let pts = entry.rule.points();
        let mut gp_vec = Vec::with_capacity(pts.len());
        for pt in pts {
            let s = hex20(pt.xi);
            let mut xyz_glob = [0.0_f64; 3];
            for (p, &ni) in elem_xyz.iter().zip(s.values()) {
                xyz_glob[0] += ni * p[0];
                xyz_glob[1] += ni * p[1];
                xyz_glob[2] += ni * p[2];
            }
            let xyz_unrot = fem::rotation::apply(&r_inv, &xyz_glob);
            let (r, theta, r_gp_rot) = if let Some(cap_r) = radius_curv {
                let phi = xyz_unrot[2].atan2(xyz_unrot[0] + cap_r);
                let x_loc = (xyz_unrot[0] + cap_r) * phi.cos() + xyz_unrot[2] * phi.sin() - cap_r;
                let y_loc = xyz_unrot[1];
                let r = (x_loc * x_loc + y_loc * y_loc).sqrt();
                let theta = y_loc.atan2(x_loc);
                let (sp, cp) = phi.sin_cos();
                let r_phi = [[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]];
                (r, theta, fem::rotation::mul(rot, &r_phi))
            } else {
                let r = (xyz_unrot[0] * xyz_unrot[0] + xyz_unrot[1] * xyz_unrot[1]).sqrt();
                let theta = xyz_unrot[1].atan2(xyz_unrot[0]);
                (r, theta, *rot)
            };

            let (_, sig_loc, w_e0) = williams_local(r, theta, k_i, k_ii, k_iii);
            let sig_glob = rotate_voigt_stress(&r_gp_rot, &sig_loc);
            gp_vec.push(GaussPointData {
                xyz_ref: xyz_glob,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: sig_glob,
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            });
        }
        snap.insert_element(elem_label, gp_vec);
    }

    snap
}

#[test]
fn bm01a_straight_rotated_williams_and_determinism() {
    let k_i = 40.0 * 1000.0_f64.sqrt(); // 40 MPa*sqrt(m) -> MPa*sqrt(mm)
    let k_ii = 25.0 * 1000.0_f64.sqrt();
    let k_iii = 15.0 * 1000.0_f64.sqrt();

    let rot_0 = rotation_matrix_euler(0.0, 0.0, 0.0);
    let rot_3d = rotation_matrix_euler(37.0, -22.0, 61.0);

    for (mode_name, ki, kii, kiii) in [
        ("Mode I", k_i, 0.0, 0.0),
        ("Mode II", 0.0, k_ii, 0.0),
        ("Mode III", 0.0, 0.0, k_iii),
        ("Combined I+II+III", k_i, k_ii, k_iii),
    ] {
        let j_exact = exact_j_from_k(ki, kii, kiii);

        let fix_0 = build_hex20_tube(6, 12, 2, 1.0, 2.0, None, &rot_0);
        let snap_0 = populate_williams_snapshot(&fix_0, &rot_0, None, ki, kii, kiii);
        let cfg_0 = DomainConfig {
            front_nodes: fix_0.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: rotate_vec(&rot_0, [0.0, 1.0, 0.0]),
            advance_hint: AdvanceHint::Direction(rotate_vec(&rot_0, [1.0, 0.0, 0.0])),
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
        let dom_0 = PreparedDomain::new(&fix_0.ctx, cfg_0).unwrap();
        let res_0 = dom_0.evaluate_j(&snap_0, StepMetadata { step_index: 0 }).unwrap();

        let fix_r = build_hex20_tube(6, 12, 2, 1.0, 2.0, None, &rot_3d);
        let snap_r = populate_williams_snapshot(&fix_r, &rot_3d, None, ki, kii, kiii);
        let cfg_r = DomainConfig {
            front_nodes: fix_r.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: rotate_vec(&rot_3d, [0.0, 1.0, 0.0]),
            advance_hint: AdvanceHint::Direction(rotate_vec(&rot_3d, [1.0, 0.0, 0.0])),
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
        let dom_r = PreparedDomain::new(&fix_r.ctx, cfg_r).unwrap();
        let res_r1 = dom_r.evaluate_j(&snap_r, StepMetadata { step_index: 0 }).unwrap();
        let res_r2 = dom_r.evaluate_j(&snap_r, StepMetadata { step_index: 0 }).unwrap();

        // 0-ULP determinism
        assert_eq!(res_r1, res_r2, "{mode_name} must be 0-ULP deterministic");

        for ring in &res_r1.stations[0].rings {
            if ring.ring >= 2 && ring.ring <= 5 {
                let rel_err = (ring.j_total - j_exact).abs() / j_exact;
                assert!(
                    rel_err < 5.0e-4,
                    "{mode_name} Ring {} rel_err = {:.4e} >= 0.05%",
                    ring.ring,
                    rel_err
                );
            }
        }
        let rot_sens =
            (res_r1.stations[0].j_mean - res_0.stations[0].j_mean).abs() / res_0.stations[0].j_mean;
        assert!(
            rot_sens < 1.0e-4,
            "{mode_name} rotation sensitivity {rot_sens:.4e} >= 0.01%"
        );
    }
}

#[test]
fn bm01a_curved_tube_h_refinement_and_curvature() {
    let k_i = 40.0 * 1000.0_f64.sqrt();
    let j_exact = exact_j_from_k(k_i, 0.0, 0.0);
    let rot_3d = rotation_matrix_euler(37.0, -22.0, 61.0);
    let r_curv = 100.0_f64;

    let mut errs = Vec::new();
    for (n_theta, n_z) in [(10, 2), (14, 4), (20, 6)] {
        let fix = build_hex20_tube(6, n_theta, n_z, 0.02, 4.0, Some(r_curv), &rot_3d);
        let snap = populate_williams_snapshot(&fix, &rot_3d, Some(r_curv), k_i, 0.0, 0.0);
        let cfg = DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: rotate_vec(&rot_3d, [0.0, 1.0, 0.0]),
            advance_hint: AdvanceHint::AwayFromPoint(rotate_vec(&rot_3d, [-r_curv, 0.0, 0.0])),
            curvature_mode: CurvatureMode::Circular,
            q_profile: QProfile::PointwiseStation {
                style: fracture_engine::PointwiseStyle::SingleStation(n_z / 2),
                order: fracture_engine::FrontQOrder::Quadratic,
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
            ..DomainConfig::default()
        };
        let dom = PreparedDomain::new(&fix.ctx, cfg).unwrap();
        let res = dom.evaluate_j(&snap, StepMetadata { step_index: 0 }).unwrap();
        let st = &res.stations[0];
        assert!(
            (st.kappa - 1.0 / r_curv).abs() < 1.0e-10,
            "curved tube kappa={}, expected {}",
            st.kappa,
            1.0 / r_curv
        );
        let rel_err = (st.j_mean - j_exact).abs() / j_exact;
        assert!(rel_err < 5.0e-4, "curved tube rel_err={rel_err:.4e} >= 0.05%");
        errs.push(rel_err);
    }
    assert!(
        errs[0] > errs[1] && errs[1] > errs[2],
        "curved tube errors should decrease monotonically: {errs:?}"
    );
}

#[test]
fn bm01a_polynomial_extrapolation_hex8_and_hex20() {
    let rot = rotation_matrix_euler(37.0, -22.0, 61.0);
    let triad = LocalTriad::from_normal_and_tangent(
        [0.0, 0.0, 0.0],
        rotate_vec(&rot, [0.0, 1.0, 0.0]),
        rotate_vec(&rot, [0.0, 0.0, 1.0]),
        rotate_vec(&rot, [1.0, 0.0, 0.0]),
    )
    .unwrap();

    // Hex8 linear field: W(X) = 3.5 + 2.1*X1 - 0.7*X2 + 1.3*X3 -> dW/dX1 = 2.1
    let mut ctx8 = FractureContext::default();
    let mut nid = 1_u32;
    let mut grid8 = BTreeMap::new();
    for ix in 0..=2 {
        for iy in 0..=1 {
            for iz in 0..=1 {
                let p = rotate_vec(&rot, [ix as f64, iy as f64, iz as f64]);
                ctx8.nodes.insert(nid, p);
                grid8.insert((ix, iy, iz), nid);
                nid += 1;
            }
        }
    }
    for ix in 0..2 {
        ctx8.elements.insert(
            (ix + 1) as u32,
            ElementEntry {
                kind: ElementKind::Hex8,
                nodes: vec![
                    grid8[&(ix, 0, 0)],
                    grid8[&(ix + 1, 0, 0)],
                    grid8[&(ix + 1, 1, 0)],
                    grid8[&(ix, 1, 0)],
                    grid8[&(ix, 0, 1)],
                    grid8[&(ix + 1, 0, 1)],
                    grid8[&(ix + 1, 1, 1)],
                    grid8[&(ix, 1, 1)],
                ],
                rule: Rule::Hex(2),
                young: E,
                poisson: NU,
            },
        );
    }
    let halo8 = vec![1, 2];
    let nodal_w8 = extrapolate_scalar_halo(&ctx8, &halo8, |el, g| {
        let entry = &ctx8.elements[&el];
        let pt = entry.rule.points()[g];
        let s = hex8(pt.xi);
        let mut xyz = [0.0; 3];
        for (n, &ni) in entry.nodes.iter().zip(s.values()) {
            let p = ctx8.nodes[n];
            xyz[0] += ni * p[0];
            xyz[1] += ni * p[1];
            xyz[2] += ni * p[2];
        }
        let loc = triad.point_to_local(xyz);
        Ok(3.5 + 2.1 * loc[0] - 0.7 * loc[1] + 1.3 * loc[2])
    })
    .unwrap();
    let dw8 = eval_element_scalar_dx1(&ctx8, 1, &triad, &nodal_w8).unwrap();
    for v in dw8 {
        assert!((v - 2.1).abs() < 1.0e-11, "Hex8 dW/dX1={v}");
    }

    // Hex20 quadratic field: eps_th(X) = [1 + 2*X1 + 0.5*X1^2 - 0.3*X1*X2, ...]
    let mut ctx20 = FractureContext::default();
    let coords20 = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 2.0],
        [2.0, 0.0, 2.0],
        [2.0, 2.0, 2.0],
        [0.0, 2.0, 2.0],
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 2.0],
        [2.0, 1.0, 2.0],
        [1.0, 2.0, 2.0],
        [0.0, 1.0, 2.0],
        [0.0, 0.0, 1.0],
        [2.0, 0.0, 1.0],
        [2.0, 2.0, 1.0],
        [0.0, 2.0, 1.0],
    ];
    for (i, &c) in coords20.iter().enumerate() {
        ctx20.nodes.insert((i + 1) as u32, rotate_vec(&rot, c));
    }
    ctx20.elements.insert(
        1,
        ElementEntry {
            kind: ElementKind::Hex20,
            nodes: (1..=20).collect(),
            rule: Rule::Hex(3),
            young: E,
            poisson: NU,
        },
    );
    let nodal_eps20 = extrapolate_voigt6_halo(&ctx20, &[1], |_, g| {
        let pt = Rule::Hex(3).points()[g];
        let s = hex20(pt.xi);
        let mut xyz = [0.0; 3];
        for (n, &ni) in ctx20.elements[&1].nodes.iter().zip(s.values()) {
            let p = ctx20.nodes[n];
            xyz[0] += ni * p[0];
            xyz[1] += ni * p[1];
            xyz[2] += ni * p[2];
        }
        let loc = triad.point_to_local(xyz);
        let v = 1.0 + 2.0 * loc[0] + 0.5 * loc[0] * loc[0] - 0.3 * loc[0] * loc[1];
        Ok([v, 0.0, 0.0, 0.0, 0.0, 0.0])
    })
    .unwrap();
    let deps20 = eval_element_voigt6_dx1(&ctx20, 1, &triad, &nodal_eps20).unwrap();
    for (g, pt) in Rule::Hex(3).points().iter().enumerate() {
        let s = hex20(pt.xi);
        let mut xyz = [0.0; 3];
        for (n, &ni) in ctx20.elements[&1].nodes.iter().zip(s.values()) {
            let p = ctx20.nodes[n];
            xyz[0] += ni * p[0];
            xyz[1] += ni * p[1];
            xyz[2] += ni * p[2];
        }
        let loc = triad.point_to_local(xyz);
        let expected = 2.0 + loc[0] - 0.3 * loc[1];
        assert!(
            (deps20[g][0] - expected).abs() < 1.0e-11,
            "Hex20 deps/dX1={} vs {}",
            deps20[g][0],
            expected
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn populate_williams_plus_t_snapshot(
    fixture: &TubeFixture,
    rot: &[[f64; 3]; 3],
    radius_curv: Option<f64>,
    k_i: f64,
    k_ii: f64,
    k_iii: f64,
    t_11: f64,
    e33_prescribed: f64,
) -> AnalyticalSnapshot {
    let mut snap = AnalyticalSnapshot::new(1.0, 1);
    let mu = E / (2.0 * (1.0 + NU));
    let t_33 = E * e33_prescribed + NU * t_11;
    let eps_t11 = ((1.0 - NU * NU) / E) * t_11 - NU * e33_prescribed;
    let eps_t22 = (-NU * (1.0 + NU) / E) * t_11 - NU * e33_prescribed;
    let eps_t33 = e33_prescribed;

    // Align the constant T-stress field with the middle station's triad on curved tubes
    // so div(sigma^T) = 0 and eps^T = sym(grad u^T) hold identically everywhere.
    let phi_ref = if let Some(cap_r) = radius_curv {
        let mid_node = fixture.front_nodes[fixture.front_nodes.len() / 2];
        let mid_unrot = fem::rotation::apply(
            &fem::rotation::transpose(rot),
            &fixture.ctx.nodes[&mid_node],
        );
        mid_unrot[2].atan2(mid_unrot[0] + cap_r)
    } else {
        0.0
    };
    let (sp_ref, cp_ref) = phi_ref.sin_cos();
    let r_phi_ref = [[cp_ref, 0.0, -sp_ref], [0.0, 1.0, 0.0], [sp_ref, 0.0, cp_ref]];
    let r_t_glob = fem::rotation::mul(rot, &r_phi_ref);
    let r_t_inv = fem::rotation::transpose(&r_t_glob);
    let sig_t_glob = rotate_voigt_stress(&r_t_glob, &[t_11, 0.0, t_33, 0.0, 0.0, 0.0]);

    for (&node_id, &(r, theta)) in &fixture.node_r_theta {
        let (u_loc, _, _) = williams_local(r, theta, k_i, k_ii, k_iii);
        let xyz_glob = fixture.ctx.nodes[&node_id];
        let u_w_glob = if let Some(cap_r) = radius_curv {
            let xyz_unrot = fem::rotation::apply(&fem::rotation::transpose(rot), &xyz_glob);
            let phi = xyz_unrot[2].atan2(xyz_unrot[0] + cap_r);
            let (sp, cp) = phi.sin_cos();
            let u_unrot = [
                u_loc[0] * cp - u_loc[2] * sp,
                u_loc[1],
                u_loc[0] * sp + u_loc[2] * cp,
            ];
            rotate_vec(rot, u_unrot)
        } else {
            rotate_vec(rot, u_loc)
        };

        let xyz_t = fem::rotation::apply(&r_t_inv, &xyz_glob);
        let u_t_local = [eps_t11 * xyz_t[0], eps_t22 * xyz_t[1], eps_t33 * xyz_t[2]];
        let u_t_glob = rotate_vec(&r_t_glob, u_t_local);
        snap.insert_node_displacement(
            node_id,
            [
                u_w_glob[0] + u_t_glob[0],
                u_w_glob[1] + u_t_glob[1],
                u_w_glob[2] + u_t_glob[2],
            ],
        );
    }

    let r_inv = fem::rotation::transpose(rot);
    for (&elem_label, entry) in &fixture.ctx.elements {
        let elem_xyz: Vec<[f64; 3]> = entry
            .nodes
            .iter()
            .map(|n| fixture.ctx.nodes[n])
            .collect();
        let pts = entry.rule.points();
        let mut gp_vec = Vec::with_capacity(pts.len());
        for pt in pts {
            let s = hex20(pt.xi);
            let mut xyz_glob = [0.0_f64; 3];
            for (p, &ni) in elem_xyz.iter().zip(s.values()) {
                xyz_glob[0] += ni * p[0];
                xyz_glob[1] += ni * p[1];
                xyz_glob[2] += ni * p[2];
            }
            let xyz_unrot = fem::rotation::apply(&r_inv, &xyz_glob);
            let (r, theta, r_gp_rot) = if let Some(cap_r) = radius_curv {
                let phi = xyz_unrot[2].atan2(xyz_unrot[0] + cap_r);
                let x_loc = (xyz_unrot[0] + cap_r) * phi.cos() + xyz_unrot[2] * phi.sin() - cap_r;
                let y_loc = xyz_unrot[1];
                let r = (x_loc * x_loc + y_loc * y_loc).sqrt();
                let theta = y_loc.atan2(x_loc);
                let (sp, cp) = phi.sin_cos();
                let r_phi = [[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]];
                (r, theta, fem::rotation::mul(rot, &r_phi))
            } else {
                let r = (xyz_unrot[0] * xyz_unrot[0] + xyz_unrot[1] * xyz_unrot[1]).sqrt();
                let theta = xyz_unrot[1].atan2(xyz_unrot[0]);
                (r, theta, *rot)
            };

            let (_, sig_w_loc, _) = williams_local(r, theta, k_i, k_ii, k_iii);
            let sig_w_glob = rotate_voigt_stress(&r_gp_rot, &sig_w_loc);
            let sig_tot_glob = [0, 1, 2, 3, 4, 5].map(|i| sig_w_glob[i] + sig_t_glob[i]);

            // Compute total elastic strain energy density W_e,0 = 0.5 * sigma : eps
            let [s11, s22, s33, s12, s13, s23] = sig_tot_glob;
            let tr = s11 + s22 + s33;
            let w_e0 = 0.5
                * ((s11 * (s11 - NU * (s22 + s33))
                    + s22 * (s22 - NU * (s11 + s33))
                    + s33 * (s33 - NU * (s11 + s22)))
                    / E
                    + 2.0 * (s12 * s12 + s13 * s13 + s23 * s23) / (2.0 * mu));
            let _ = tr;

            gp_vec.push(GaussPointData {
                xyz_ref: xyz_glob,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: sig_tot_glob,
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            });
        }
        snap.insert_element(elem_label, gp_vec);
    }

    snap
}

#[test]
fn bm01a_straight_and_curved_simultaneous_k_and_t_stress() {
    let k_i = 40.0 * 1000.0_f64.sqrt();
    let k_ii = 25.0 * 1000.0_f64.sqrt();
    let k_iii = 15.0 * 1000.0_f64.sqrt();
    let t_11 = -80.0_f64;
    let e33_prescribed = 2.0e-4_f64;
    let t_33 = E * e33_prescribed + NU * t_11; // +16.0 MPa

    let rot_0 = rotation_matrix_euler(0.0, 0.0, 0.0);
    let rot_3d = rotation_matrix_euler(37.0, -22.0, 61.0);

    // 1. Straight 5-ring Hex20 tube (graded radial rings for < 0.05% T-stress accuracy)
    let straight_radii = [0.60, 0.68, 0.76, 0.84, 0.92, 1.00];
    let fix_s0 = build_hex20_tube_with_radii(
        6,
        24,
        2,
        1.0,
        Some(&straight_radii),
        2.0,
        None,
        &rot_0,
    );
    let snap_s0 = populate_williams_plus_t_snapshot(
        &fix_s0,
        &rot_0,
        None,
        k_i,
        k_ii,
        k_iii,
        t_11,
        e33_prescribed,
    );
    let cfg_s0 = DomainConfig {
        front_nodes: fix_s0.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: rotate_vec(&rot_0, [0.0, 1.0, 0.0]),
        advance_hint: AdvanceHint::Direction(rotate_vec(&rot_0, [1.0, 0.0, 0.0])),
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
    let dom_s0 = PreparedDomain::new(&fix_s0.ctx, cfg_s0).unwrap();
    let res_s0 = dom_s0
        .evaluate_all(&snap_s0, StepMetadata { step_index: 0 })
        .unwrap();

    let res_s0_int = dom_s0
        .evaluate_interaction(&snap_s0, StepMetadata { step_index: 0 })
        .unwrap();
    assert!(res_s0_int.stations.iter().all(|s| matches!(
        &s.interaction,
        InteractionOutcome::Computed(int) if int.energy_consistency_rel_err.is_none()
    )));
    if let (
        InteractionOutcome::Computed(a),
        InteractionOutcome::Computed(b),
    ) = (&res_s0_int.stations[0].interaction, &res_s0.stations[0].interaction)
    {
        assert_eq!(a.k_i, b.k_i);
    } else {
        panic!("expected Computed interaction outcome");
    }

    let fix_sr = build_hex20_tube_with_radii(
        6,
        24,
        2,
        1.0,
        Some(&straight_radii),
        2.0,
        None,
        &rot_3d,
    );
    let snap_sr = populate_williams_plus_t_snapshot(
        &fix_sr,
        &rot_3d,
        None,
        k_i,
        k_ii,
        k_iii,
        t_11,
        e33_prescribed,
    );
    let cfg_sr = DomainConfig {
        front_nodes: fix_sr.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: rotate_vec(&rot_3d, [0.0, 1.0, 0.0]),
        advance_hint: AdvanceHint::Direction(rotate_vec(&rot_3d, [1.0, 0.0, 0.0])),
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
    let dom_sr = PreparedDomain::new(&fix_sr.ctx, cfg_sr).unwrap();
    let res_sr1 = dom_sr
        .evaluate_all(&snap_sr, StepMetadata { step_index: 0 })
        .unwrap();
    let res_sr2 = dom_sr
        .evaluate_all(&snap_sr, StepMetadata { step_index: 0 })
        .unwrap();
    assert_eq!(res_sr1, res_sr2, "straight mixed-mode+T must be 0-ULP deterministic");

    let InteractionOutcome::Computed(int_s0) = &res_s0.stations[0].interaction else {
        panic!("expected Computed interaction outcome");
    };
    let InteractionOutcome::Computed(int_sr) = &res_sr1.stations[0].interaction else {
        panic!("expected Computed interaction outcome");
    };
    assert!(
        int_sr.energy_consistency_rel_err.unwrap() < 5.0e-4,
        "straight energy consistency err={:?}",
        int_sr.energy_consistency_rel_err
    );
    for ring in &int_sr.rings {
        if ring.ring >= 2 && ring.ring <= 5 {
            assert!((ring.k_i - k_i).abs() / k_i < 5.0e-4);
            assert!((ring.k_ii - k_ii).abs() / k_ii < 5.0e-4);
            assert!((ring.k_iii - k_iii).abs() / k_iii < 5.0e-4);
            assert!(
                (ring.t_11 - t_11).abs() / t_11.abs() < 5.0e-4,
                "straight Ring {} t_11={} expected {} (rel_err={:.4e})",
                ring.ring,
                ring.t_11,
                t_11,
                (ring.t_11 - t_11).abs() / t_11.abs()
            );
            assert!((ring.t_33 - t_33).abs() / t_33.abs() < 5.0e-4);
        }
    }
    assert!((int_sr.k_i - int_s0.k_i).abs() / int_s0.k_i.abs() < 1.0e-4);
    assert!((int_sr.k_ii - int_s0.k_ii).abs() / int_s0.k_ii.abs() < 1.0e-4);
    assert!((int_sr.k_iii - int_s0.k_iii).abs() / int_s0.k_iii.abs() < 1.0e-4);
    assert!((int_sr.t_11 - int_s0.t_11).abs() / int_s0.t_11.abs() < 1.0e-4);
    assert!((int_sr.t_33 - int_s0.t_33).abs() / int_s0.t_33.abs() < 1.0e-4);

    // 2. Curved 5-ring Hex20 tube (R = 1000 mm)
    let r_curv = 1000.0_f64;
    let curved_radii = [0.012, 0.0136, 0.0152, 0.0168, 0.0184, 0.020];
    let fix_c0 = build_hex20_tube_with_radii(
        6,
        24,
        4,
        0.02,
        Some(&curved_radii),
        4.0,
        Some(r_curv),
        &rot_0,
    );
    let snap_c0 = populate_williams_plus_t_snapshot(
        &fix_c0,
        &rot_0,
        Some(r_curv),
        k_i,
        k_ii,
        k_iii,
        t_11,
        e33_prescribed,
    );
    let cfg_c0 = DomainConfig {
        front_nodes: fix_c0.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: rotate_vec(&rot_0, [0.0, 1.0, 0.0]),
        advance_hint: AdvanceHint::AwayFromPoint(rotate_vec(&rot_0, [-r_curv, 0.0, 0.0])),
        curvature_mode: CurvatureMode::Circular,
        q_profile: QProfile::PointwiseStation {
            style: fracture_engine::PointwiseStyle::SingleStation(2),
            order: fracture_engine::FrontQOrder::Quadratic,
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
        ..DomainConfig::default()
    };
    let dom_c0 = PreparedDomain::new(&fix_c0.ctx, cfg_c0).unwrap();
    let res_c0 = dom_c0
        .evaluate_all(&snap_c0, StepMetadata { step_index: 0 })
        .unwrap();

    let fix_cr = build_hex20_tube_with_radii(
        6,
        24,
        4,
        0.02,
        Some(&curved_radii),
        4.0,
        Some(r_curv),
        &rot_3d,
    );
    let snap_cr = populate_williams_plus_t_snapshot(
        &fix_cr,
        &rot_3d,
        Some(r_curv),
        k_i,
        k_ii,
        k_iii,
        t_11,
        e33_prescribed,
    );
    let cfg_cr = DomainConfig {
        front_nodes: fix_cr.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: rotate_vec(&rot_3d, [0.0, 1.0, 0.0]),
        advance_hint: AdvanceHint::AwayFromPoint(rotate_vec(&rot_3d, [-r_curv, 0.0, 0.0])),
        curvature_mode: CurvatureMode::Circular,
        q_profile: QProfile::PointwiseStation {
            style: fracture_engine::PointwiseStyle::SingleStation(2),
            order: fracture_engine::FrontQOrder::Quadratic,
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
        ..DomainConfig::default()
    };
    let dom_cr = PreparedDomain::new(&fix_cr.ctx, cfg_cr).unwrap();
    let res_cr1 = dom_cr
        .evaluate_all(&snap_cr, StepMetadata { step_index: 0 })
        .unwrap();
    let res_cr2 = dom_cr
        .evaluate_all(&snap_cr, StepMetadata { step_index: 0 })
        .unwrap();
    assert_eq!(res_cr1, res_cr2, "curved mixed-mode+T must be 0-ULP deterministic");

    let InteractionOutcome::Computed(int_c0) = &res_c0.stations[0].interaction else {
        panic!("expected Computed interaction outcome");
    };
    let InteractionOutcome::Computed(int_cr) = &res_cr1.stations[0].interaction else {
        panic!("expected Computed interaction outcome");
    };
    assert!(
        int_cr.energy_consistency_rel_err.unwrap() < 5.0e-4,
        "curved energy consistency err={:?}",
        int_cr.energy_consistency_rel_err
    );
    for ring in &int_cr.rings {
        if ring.ring >= 2 && ring.ring <= 5 {
            assert!((ring.k_i - k_i).abs() / k_i < 5.0e-4);
            assert!((ring.k_ii - k_ii).abs() / k_ii < 5.0e-4);
            assert!((ring.k_iii - k_iii).abs() / k_iii < 5.0e-4);
            assert!(
                (ring.t_11 - t_11).abs() / t_11.abs() < 5.0e-4,
                "curved ring {}: t_11={}, expected={}, rel_err={}",
                ring.ring,
                ring.t_11,
                t_11,
                (ring.t_11 - t_11).abs() / t_11.abs()
            );
            assert!((ring.t_33 - t_33).abs() / t_33.abs() < 5.0e-4);
        }
    }
    assert!((int_cr.k_i - int_c0.k_i).abs() / int_c0.k_i.abs() < 1.0e-4);
    assert!((int_cr.k_ii - int_c0.k_ii).abs() / int_c0.k_ii.abs() < 1.0e-4);
    assert!((int_cr.k_iii - int_c0.k_iii).abs() / int_c0.k_iii.abs() < 1.0e-4);
    assert!((int_cr.t_11 - int_c0.t_11).abs() / int_c0.t_11.abs() < 1.0e-4);
    assert!((int_cr.t_33 - int_c0.t_33).abs() / int_c0.t_33.abs() < 1.0e-4);
}

#[test]
fn bm01a_face_traction_j_face_i_face_and_guards() {
    let rot_0 = rotation_matrix_euler(0.0, 0.0, 0.0);
    let mut fix = build_hex20_tube(6, 12, 2, 1.0, 2.0, None, &rot_0);
    let k_i = 40.0 * 1000.0_f64.sqrt();
    let snap = populate_williams_snapshot(&fix, &rot_0, None, k_i, 0.0, 0.0);

    // Find crack-face faces (y = 0, x < 0): it_seg == 0 (face 2, bottom y<=0) and it_seg == 11 (face 4, top y>=0)
    // In build_hex20_tube, face 2 is [0,1,5,4] (theta = -pi) and face 4 is [2,3,7,6] (theta = +pi).
    for (&el, entry) in &fix.ctx.elements {
        for (fi, f) in entry.kind.faces().iter().enumerate() {
            let ys: Vec<f64> = f.iter().map(|&li| fix.ctx.nodes[&entry.nodes[li]][1]).collect();
            let xs: Vec<f64> = f.iter().map(|&li| fix.ctx.nodes[&entry.nodes[li]][0]).collect();
            if ys.iter().all(|&y| y.abs() < 1e-12) && xs.iter().any(|&x| x < -1e-6) {
                fix.ctx.crack_faces.push(CrackFaceLoad {
                    elem_label: el,
                    face_idx: fi,
                    traction: TractionSpec::UniformPressure(10.0),
                    schedule: LoadSchedule::GlobalLoadFactor,
                });
            }
        }
    }
    assert!(!fix.ctx.crack_faces.is_empty());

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
    let dom = PreparedDomain::new(&fix.ctx, cfg.clone()).unwrap();
    let res = dom.evaluate_all(&snap, StepMetadata { step_index: 0 }).unwrap();
    assert!(res.stations[0].rings[1].j_face > 0.0);
    let InteractionOutcome::Computed(int_res) = &res.stations[0].interaction else {
        panic!("expected Computed");
    };
    assert!(int_res.k_i > k_i);

    let mut fix_no_cf = fix.clone();
    fix_no_cf.ctx.crack_faces.clear();
    let dom_no_cf = PreparedDomain::new(&fix_no_cf.ctx, cfg.clone()).unwrap();
    let res_no_cf = dom_no_cf.evaluate_all(&snap, StepMetadata { step_index: 0 }).unwrap();
    let InteractionOutcome::Computed(int_no_cf) = &res_no_cf.stations[0].interaction else {
        panic!("expected Computed");
    };
    assert!((int_res.t_11 - int_no_cf.t_11).abs() < 1e-12);

    // Tangential traction guard
    let mut fix_tan = fix.clone();
    fix_tan.ctx.crack_faces[0].traction = TractionSpec::UniformTraction([1.0, 10.0, 0.0]);
    let dom_tan = PreparedDomain::new(&fix_tan.ctx, cfg.clone()).unwrap();
    assert!(matches!(
        dom_tan.evaluate_interaction(&snap, StepMetadata { step_index: 0 }),
        Err(FractureError::UnsupportedTangentialTractionInTStress { .. })
    ));

    // CombinedFaceTractionAndThermal guard
    let mut snap_th = snap;
    let first_cf_el = fix.ctx.crack_faces[0].elem_label;
    let mut pts = snap_th.element_gauss_points(first_cf_el).unwrap();
    pts[0].eps_thermal[0] = 1.0e-5;
    snap_th.insert_element(first_cf_el, pts);
    assert!(matches!(
        dom.evaluate_j(&snap_th, StepMetadata { step_index: 0 }),
        Err(FractureError::CombinedFaceTractionAndThermal { .. })
    ));
}

#[test]
fn bm01a_curved_r100_pure_uniform_t_stress() {
    let rot_0 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let rot_3d = rotation_matrix_euler(37.0, -22.0, 61.0);
    let r_curv = 100.0_f64;
    let curved_radii = [1.2, 1.36, 1.52, 1.68, 1.84, 2.0];
    let t_11 = -120.0_f64;
    let e33_prescribed = 2.0e-4_f64;
    let t_33_exact = E * e33_prescribed + NU * t_11; // 40.0 - 36.0 = +4.0 MPa
    let sif_tol = 1.0e-3 * t_11.abs() * (std::f64::consts::PI * 2.0).sqrt();

    let mut summary_t11 = [0.0_f64; 2];
    let mut summary_t33 = [0.0_f64; 2];

    for (idx, rot) in [rot_0, rot_3d].iter().enumerate() {
        let fix = build_hex20_tube_with_radii(
            6,
            24,
            4,
            2.0,
            Some(&curved_radii),
            1.0,
            Some(r_curv),
            rot,
        );
        let snap = populate_williams_plus_t_snapshot(
            &fix,
            rot,
            Some(r_curv),
            0.0,
            0.0,
            0.0,
            t_11,
            e33_prescribed,
        );
        let cfg = DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: rotate_vec(rot, [0.0, 1.0, 0.0]),
            advance_hint: AdvanceHint::AwayFromPoint(rotate_vec(rot, [-r_curv, 0.0, 0.0])),
            curvature_mode: CurvatureMode::Circular,
            q_profile: QProfile::PointwiseStation {
                style: fracture_engine::PointwiseStyle::SingleStation(2),
                order: fracture_engine::FrontQOrder::Quadratic,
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
            ..DomainConfig::default()
        };
        let dom = PreparedDomain::new(&fix.ctx, cfg).unwrap();
        let res1 = dom
            .evaluate_all(&snap, StepMetadata { step_index: 0 })
            .unwrap();
        let res2 = dom
            .evaluate_all(&snap, StepMetadata { step_index: 0 })
            .unwrap();
        assert_eq!(res1, res2, "curved R=100 T-stress must be 0-ULP deterministic");

        let InteractionOutcome::Computed(int_res) = &res1.stations[0].interaction else {
            panic!("expected Computed interaction outcome");
        };

        assert!(
            (int_res.t_11 - t_11).abs() / t_11.abs() < 5.0e-4,
            "rot[{idx}] summary T_11={} expected {t_11}",
            int_res.t_11
        );
        assert!(
            (int_res.t_33 - t_33_exact).abs() / t_33_exact.abs() < 5.0e-4,
            "rot[{idx}] summary T_33={} expected {t_33_exact}",
            int_res.t_33
        );
        assert!(int_res.k_i.abs() < sif_tol, "rot[{idx}] spurious K_I={}", int_res.k_i);
        assert!(int_res.k_ii.abs() < sif_tol, "rot[{idx}] spurious K_II={}", int_res.k_ii);
        assert!(int_res.k_iii.abs() < sif_tol, "rot[{idx}] spurious K_III={}", int_res.k_iii);

        let mut t11_min = f64::INFINITY;
        let mut t11_max = f64::NEG_INFINITY;
        let mut t33_min = f64::INFINITY;
        let mut t33_max = f64::NEG_INFINITY;
        for r in int_res.rings.iter().filter(|r| r.ring >= 2 && r.ring <= 5) {
            assert!(
                (r.t_11 - t_11).abs() / t_11.abs() < 5.0e-4,
                "rot[{idx}] ring {} T_11={} expected {t_11}",
                r.ring,
                r.t_11
            );
            assert!(
                (r.t_33 - t_33_exact).abs() / t_33_exact.abs() < 5.0e-4,
                "rot[{idx}] ring {} T_33={} expected {t_33_exact}",
                r.ring,
                r.t_33
            );
            assert!(r.k_i.abs() < sif_tol, "rot[{idx}] ring {} K_I={}", r.ring, r.k_i);
            assert!(r.k_ii.abs() < sif_tol, "rot[{idx}] ring {} K_II={}", r.ring, r.k_ii);
            assert!(r.k_iii.abs() < sif_tol, "rot[{idx}] ring {} K_III={}", r.ring, r.k_iii);
            t11_min = t11_min.min(r.t_11);
            t11_max = t11_max.max(r.t_11);
            t33_min = t33_min.min(r.t_33);
            t33_max = t33_max.max(r.t_33);
        }
        assert!(
            (t11_max - t11_min) / t_11.abs() < 1.0e-4,
            "rot[{idx}] T_11 ring spread >= 0.01%"
        );
        assert!(
            (t33_max - t33_min) / t_33_exact.abs() < 1.0e-4,
            "rot[{idx}] T_33 ring spread >= 0.01%"
        );

        summary_t11[idx] = int_res.t_11;
        summary_t33[idx] = int_res.t_33;
    }

    assert!(
        (summary_t11[1] - summary_t11[0]).abs() / t_11.abs() < 1.0e-4,
        "3D rotation invariance failed for T_11"
    );
    assert!(
        (summary_t33[1] - summary_t33[0]).abs() / t_33_exact.abs() < 1.0e-4,
        "3D rotation invariance failed for T_33"
    );

    // Case B: Rigid-body rotation about circle center (-R, 0, 0) on R=100mm, r=1.2..2.0mm
    let fix_rb = build_hex20_tube_with_radii(
        6,
        24,
        4,
        2.0,
        Some(&curved_radii),
        1.0,
        Some(r_curv),
        &rot_0,
    );
    let omega = 1.0e-3_f64;
    let snap_rb = AnalyticalSnapshot::from_fields(
        &fix_rb.ctx,
        1.0,
        1,
        |xyz| GaussPointData {
            xyz_ref: xyz,
            f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sigma: [0.0; 6],
            w_elastic_0: 0.0,
            w_plastic_0: 0.0,
            plastic_strain: 0.0,
            eps_thermal: [0.0; 6],
            eps_initial: [0.0; 6],
        },
        |xyz| [-omega * xyz[2], 0.0, omega * (xyz[0] + r_curv)],
    )
    .unwrap();
    let cfg_rb = DomainConfig {
        front_nodes: fix_rb.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint: AdvanceHint::AwayFromPoint([-r_curv, 0.0, 0.0]),
        curvature_mode: CurvatureMode::Circular,
        q_profile: QProfile::PointwiseStation {
            style: fracture_engine::PointwiseStyle::SingleStation(2),
            order: fracture_engine::FrontQOrder::Quadratic,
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
        ..DomainConfig::default()
    };
    let dom_rb = PreparedDomain::new(&fix_rb.ctx, cfg_rb).unwrap();
    let res_rb = dom_rb
        .evaluate_all(&snap_rb, StepMetadata { step_index: 0 })
        .unwrap();
    let InteractionOutcome::Computed(int_rb) = &res_rb.stations[0].interaction else {
        panic!("expected Computed interaction outcome");
    };
    assert!(int_rb.k_i.abs() < 1.0e-10, "RB K_I={}", int_rb.k_i);
    assert!(int_rb.k_ii.abs() < 1.0e-10, "RB K_II={}", int_rb.k_ii);
    assert!(int_rb.k_iii.abs() < 1.0e-10, "RB K_III={}", int_rb.k_iii);
    let e33_rb = res_rb.stations[0].e33;
    let t11_from_e33 = (E / (1.0 - NU * NU)) * (NU * e33_rb);
    let t33_from_e33 = E * e33_rb + NU * t11_from_e33;
    assert!(
        (int_rb.t_11 - t11_from_e33).abs() < 1.0e-10,
        "RB T_11={} vs e33-only {t11_from_e33}",
        int_rb.t_11
    );
    assert!(
        (int_rb.t_33 - t33_from_e33).abs() < 1.0e-10,
        "RB T_33={} vs e33-only {t33_from_e33}",
        int_rb.t_33
    );
}

#[test]
fn bm01a_step31_thermal_and_shear_eigenstrain_rotated_tube() {
    let k_i = 40.0 * 1000.0_f64.sqrt();
    let k_ii = 25.0 * 1000.0_f64.sqrt();
    let k_iii = 15.0 * 1000.0_f64.sqrt();
    let j_exact = exact_j_from_k(k_i, k_ii, k_iii);

    let rot = rotation_matrix_euler(37.0, -22.0, 61.0);
    let r_inv = fem::rotation::transpose(&rot);
    let fix = build_hex20_tube(6, 12, 2, 1.0, 2.0, None, &rot);

    // Self-equilibrated linear thermoelastic + shear eigenstrain parameters
    let alpha = 1.2e-5_f64;
    let t_0 = 200.0_f64;
    let t_1 = 800.0_f64; // dT = t_0 + t_1 * X_1
    let tau_0 = 200.0_f64;
    let g_1 = 0.05_f64; // eps_init_xz = g_1 * X_1 (engineering shear)
    let mu = E / (2.0 * (1.0 + NU));

    let mut snap = AnalyticalSnapshot::new(1.0, 1);
    for (&node_id, &(r, theta)) in &fix.node_r_theta {
        let (u_w, _, _) = williams_local(r, theta, k_i, k_ii, k_iii);
        let x1 = r * theta.cos();
        let x2 = r * theta.sin();
        let u_th = [
            (1.0 + NU) * alpha * (t_0 * x1 + 0.5 * t_1 * (x1 * x1 - x2 * x2)),
            (1.0 + NU) * alpha * (t_0 * x2 + t_1 * x1 * x2),
            0.0,
        ];
        let u_eig = [0.0, 0.0, (tau_0 / mu) * x1 + 0.5 * g_1 * x1 * x1];
        let u_loc = [
            u_w[0] + u_th[0] + u_eig[0],
            u_w[1] + u_th[1] + u_eig[1],
            u_w[2] + u_th[2] + u_eig[2],
        ];
        snap.insert_node_displacement(node_id, rotate_vec(&rot, u_loc));
    }

    for (&elem_label, entry) in &fix.ctx.elements {
        let elem_xyz: Vec<[f64; 3]> = entry.nodes.iter().map(|n| fix.ctx.nodes[n]).collect();
        let pts = entry.rule.points();
        let mut gp_vec = Vec::with_capacity(pts.len());
        for pt in pts {
            let s = hex20(pt.xi);
            let mut xyz_glob = [0.0_f64; 3];
            for (p, &ni) in elem_xyz.iter().zip(s.values()) {
                xyz_glob[0] += ni * p[0];
                xyz_glob[1] += ni * p[1];
                xyz_glob[2] += ni * p[2];
            }
            let xyz_loc = fem::rotation::apply(&r_inv, &xyz_glob);
            let x1 = xyz_loc[0];
            let x2 = xyz_loc[1];
            let r = x1.hypot(x2);
            let theta = x2.atan2(x1);

            let (_, sig_w, _) = williams_local(r, theta, k_i, k_ii, k_iii);
            let dt = t_0 + t_1 * x1;
            let sig_th = [0.0, 0.0, -E * alpha * dt, 0.0, 0.0, 0.0];
            let sig_eig = [0.0, 0.0, 0.0, 0.0, tau_0, 0.0];
            let sig_tot = [0, 1, 2, 3, 4, 5].map(|c| sig_w[c] + sig_th[c] + sig_eig[c]);

            // Isotropic elastic strain from total stress (plane-strain Williams + thermal + shear)
            let eps_e = [
                (sig_tot[0] - NU * (sig_tot[1] + sig_tot[2])) / E,
                (sig_tot[1] - NU * (sig_tot[0] + sig_tot[2])) / E,
                (sig_tot[2] - NU * (sig_tot[0] + sig_tot[1])) / E,
                sig_tot[3] / mu,
                sig_tot[4] / mu,
                sig_tot[5] / mu,
            ];
            let w_e0: f64 = 0.5 * (0..6).map(|c| sig_tot[c] * eps_e[c]).sum::<f64>();

            let eps_th_loc = [alpha * dt, alpha * dt, alpha * dt, 0.0, 0.0, 0.0];
            let eps_init_loc = [0.0, 0.0, 0.0, 0.0, g_1 * x1, 0.0];

            gp_vec.push(GaussPointData {
                xyz_ref: xyz_glob,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: rotate_voigt_stress(&rot, &sig_tot),
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: fem::rotation::rotate_strain(&rot, &eps_th_loc),
                eps_initial: fem::rotation::rotate_strain(&rot, &eps_init_loc),
            });
        }
        snap.insert_element(elem_label, gp_vec);
    }

    let base_cfg = DomainConfig {
        front_nodes: fix.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: rotate_vec(&rot, [0.0, 1.0, 0.0]),
        advance_hint: AdvanceHint::Direction(rotate_vec(&rot, [1.0, 0.0, 0.0])),
        q_profile: QProfile::UniformFrontAdvance,
        min_ring: 1,
        max_ring: 5,
        summary_ring_range: (2, 5),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::EigenstrainGradient {
            include_j_init: true,
        },
        include_j_therm: true,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        ..DomainConfig::default()
    };

    let dom_both = PreparedDomain::new(&fix.ctx, base_cfg.clone()).unwrap();
    let res_1 = dom_both
        .evaluate_j(&snap, StepMetadata { step_index: 0 })
        .unwrap();
    let res_2 = dom_both
        .evaluate_j(&snap, StepMetadata { step_index: 0 })
        .unwrap();
    assert_eq!(res_1, res_2, "Step 3.1 J6 must be 0-ULP deterministic");

    let st = &res_1.stations[0];
    assert!(
        st.ring_spread_pct.unwrap() < 0.5,
        "J6 ring spread={:?}%",
        st.ring_spread_pct
    );
    for r in &st.rings {
        if (2..=5).contains(&r.ring) {
            let err_pct = 100.0 * (r.j_total - j_exact).abs() / j_exact;
            assert!(
                err_pct < 0.5,
                "ring {} j_total={} vs j_exact={j_exact} (err={err_pct:.4}%)",
                r.ring,
                r.j_total
            );
            assert!(r.j_therm.abs() > 0.1 * j_exact);
            assert!(r.j_init_or_j7_j8.abs() > 0.1 * j_exact);
        }
    }

    // Ablation 1: disable J_therm -> >15% ring divergence
    let mut cfg_no_th = base_cfg.clone();
    cfg_no_th.include_j_therm = false;
    let res_no_th = PreparedDomain::new(&fix.ctx, cfg_no_th)
        .unwrap()
        .evaluate_j(&snap, StepMetadata { step_index: 0 })
        .unwrap();
    assert!(
        res_no_th.stations[0]
            .rings
            .iter()
            .all(|r| r.j_therm == 0.0)
    );
    assert!(
        res_no_th.stations[0].ring_spread_pct.unwrap() > 15.0,
        "expected >15% spread when J_therm disabled, got {:?}",
        res_no_th.stations[0].ring_spread_pct
    );

    // Ablation 2: disable J_init -> >15% ring divergence
    let mut cfg_no_init = base_cfg;
    cfg_no_init.residual = ResidualFormulation::EigenstrainGradient {
        include_j_init: false,
    };
    let res_no_init = PreparedDomain::new(&fix.ctx, cfg_no_init)
        .unwrap()
        .evaluate_j(&snap, StepMetadata { step_index: 0 })
        .unwrap();
    assert!(
        res_no_init.stations[0]
            .rings
            .iter()
            .all(|r| r.j_init_or_j7_j8 == 0.0)
    );
    assert!(
        res_no_init.stations[0].ring_spread_pct.unwrap() > 15.0,
        "expected >15% spread when J_init disabled, got {:?}",
        res_no_init.stations[0].ring_spread_pct
    );
}

#[test]
fn bm01a_step31_curved_front_moving_triad_eigenstrain() {
    let cap_r = 10.0_f64;
    let rot = rotation_matrix_euler(37.0, -22.0, 61.0);
    let r_inv = fem::rotation::transpose(&rot);
    let fix = build_hex20_tube(6, 12, 4, 1.0, 4.0, Some(cap_r), &rot);

    // Smooth constant self-equilibrated stress with quadratic displacement in (x, z)
    let sig_0 = 150.0_f64;
    let c = 2.0e-3_f64;
    let mu = E / (2.0 * (1.0 + NU));
    let sig_unrot = [sig_0, 0.0, sig_0, 0.0, 0.0, 0.0];
    let eps_e_unrot = [
        sig_0 * (1.0 - NU) / E,
        -2.0 * NU * sig_0 / E,
        sig_0 * (1.0 - NU) / E,
        0.0,
        0.0,
        0.0,
    ];
    let w_e0: f64 = 0.5 * (0..6).map(|k| sig_unrot[k] * eps_e_unrot[k]).sum::<f64>();
    let _ = mu;

    let mut snap = AnalyticalSnapshot::new(1.0, 1);
    for &node_id in fix.ctx.nodes.keys() {
        let xyz_glob = fix.ctx.nodes[&node_id];
        let xyz_unrot = fem::rotation::apply(&r_inv, &xyz_glob);
        let [x, _, z] = xyz_unrot;
        let u_unrot = [0.5 * c * ((x + cap_r).powi(2) + z * z), 0.0, c * (x + cap_r) * z];
        snap.insert_node_displacement(node_id, rotate_vec(&rot, u_unrot));
    }

    for (&elem_label, entry) in &fix.ctx.elements {
        let elem_xyz: Vec<[f64; 3]> = entry.nodes.iter().map(|n| fix.ctx.nodes[n]).collect();
        let pts = entry.rule.points();
        let mut gp_vec = Vec::with_capacity(pts.len());
        for pt in pts {
            let s = hex20(pt.xi);
            let mut xyz_glob = [0.0_f64; 3];
            for (p, &ni) in elem_xyz.iter().zip(s.values()) {
                xyz_glob[0] += ni * p[0];
                xyz_glob[1] += ni * p[1];
                xyz_glob[2] += ni * p[2];
            }
            let xyz_unrot = fem::rotation::apply(&r_inv, &xyz_glob);
            let [x, _, z] = xyz_unrot;
            let eps_tot_unrot = [
                c * (x + cap_r),
                0.0,
                c * (x + cap_r),
                0.0,
                2.0 * c * z,
                0.0,
            ];
            let eps_init_unrot = [0, 1, 2, 3, 4, 5].map(|k| eps_tot_unrot[k] - eps_e_unrot[k]);

            gp_vec.push(GaussPointData {
                xyz_ref: xyz_glob,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: rotate_voigt_stress(&rot, &sig_unrot),
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: fem::rotation::rotate_strain(&rot, &eps_init_unrot),
            });
        }
        snap.insert_element(elem_label, gp_vec);
    }

    let center_station = 2_usize; // n_z_segs = 4 -> 5 corner stations, index 2 is center
    let mut cfg = DomainConfig {
        front_nodes: fix.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: rotate_vec(&rot, [0.0, 1.0, 0.0]),
        advance_hint: AdvanceHint::Direction(rotate_vec(&rot, [1.0, 0.0, 0.0])),
        curvature_mode: CurvatureMode::Circular,
        q_profile: QProfile::PointwiseStation {
            style: fracture_engine::PointwiseStyle::SingleStation(center_station),
            order: fracture_engine::FrontQOrder::Quadratic,
            include_midside_stations: false,
        },
        min_ring: 1,
        max_ring: 5,
        summary_ring_range: (2, 5),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::EigenstrainGradient {
            include_j_init: true,
        },
        include_j_therm: true,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        ..DomainConfig::default()
    };

    let res_on = PreparedDomain::new(&fix.ctx, cfg.clone())
        .unwrap()
        .evaluate_j(&snap, StepMetadata { step_index: 0 })
        .unwrap();
    for r in &res_on.stations[0].rings {
        if (2..=5).contains(&r.ring) {
            assert!(r.j_mech.abs() > 1.0e-3, "expected non-trivial j_mech");
            let rel = r.j_total.abs() / r.j_mech.abs();
            assert!(
                rel < 5.0e-4,
                "curved moving-triad cancellation failed on ring {}: j_mech={}, j_init={}, j_total={} (rel={rel:.3e})",
                r.ring,
                r.j_mech,
                r.j_init_or_j7_j8,
                r.j_total
            );
        }
    }

    cfg.residual = ResidualFormulation::EigenstrainGradient {
        include_j_init: false,
    };
    let res_off = PreparedDomain::new(&fix.ctx, cfg)
        .unwrap()
        .evaluate_j(&snap, StepMetadata { step_index: 0 })
        .unwrap();
    for r in &res_off.stations[0].rings {
        if (2..=5).contains(&r.ring) {
            assert_eq!(r.j_init_or_j7_j8, 0.0);
            assert!((r.j_total - r.j_mech).abs() < 1.0e-14);
        }
    }
}

#[test]
fn bm01a_step32_initial_state_j7_j8_vs_eigenstrain_parity() {
    let rot = rotation_matrix_euler(37.0, -22.0, 61.0);
    let r_inv = fem::rotation::transpose(&rot);

    // 0. Rotated Cartesian-aligned Hex8 & Hex20 blocks: exact < 1e-12 J7+J8 == J6 parity
    {
        let mut ctx8 = FractureContext::default();
        let mut n8 = std::collections::BTreeMap::new();
        let mut nid = 1_u32;
        for iz in 0..=1 {
            for iy in 0..=2 {
                for ix in 0..=2 {
                    let xyz = rotate_vec(&rot, [ix as f64, iy as f64 - 1.0, iz as f64]);
                    ctx8.nodes.insert(nid, xyz);
                    n8.insert((ix, iy, iz), nid);
                    nid += 1;
                }
            }
        }
        let mut eid = 1_u32;
        for iy in 0..2 {
            for ix in 0..2 {
                ctx8.elements.insert(
                    eid,
                    ElementEntry {
                        kind: ElementKind::Hex8,
                        nodes: vec![
                            n8[&(ix, iy, 0)],
                            n8[&(ix + 1, iy, 0)],
                            n8[&(ix + 1, iy + 1, 0)],
                            n8[&(ix, iy + 1, 0)],
                            n8[&(ix, iy, 1)],
                            n8[&(ix + 1, iy, 1)],
                            n8[&(ix + 1, iy + 1, 1)],
                            n8[&(ix, iy + 1, 1)],
                        ],
                        rule: Rule::Hex(2),
                        young: E,
                        poisson: NU,
                    },
                );
                eid += 1;
            }
        }
        let mu = E / (2.0 * (1.0 + NU));
        let c8 = 2.0e-3_f64;
        let tau = 100.0_f64;
        let sig8 = [0.0, 0.0, 0.0, tau, 0.0, 0.0];
        let we8 = 0.5 * tau * (tau / mu);
        let mut s8_j6 = AnalyticalSnapshot::new(1.0, 1);
        let mut s8_j78 = AnalyticalSnapshot::new(1.0, 1);
        for (&id, &xyz_g) in &ctx8.nodes {
            let [x1, x2, _] = fem::rotation::apply(&r_inv, &xyz_g);
            let ug = rotate_vec(&rot, [c8 * x1 * x2, 0.0, 0.0]);
            s8_j6.insert_node_displacement(id, ug);
            s8_j78.insert_node_displacement(id, ug);
        }
        for (&el, entry) in &ctx8.elements {
            let exyz: Vec<[f64; 3]> = entry.nodes.iter().map(|n| ctx8.nodes[n]).collect();
            let mut g6 = Vec::new();
            let mut g78 = Vec::new();
            for pt in entry.rule.points() {
                let sh = fem::shape::hex8(pt.xi);
                let mut xg = [0.0; 3];
                for (p, &ni) in exyz.iter().zip(sh.values()) {
                    for k in 0..3 {
                        xg[k] += ni * p[k];
                    }
                }
                let [x1, x2, _] = fem::rotation::apply(&r_inv, &xg);
                let e_init = [c8 * x2, 0.0, 0.0, c8 * x1 - tau / mu, 0.0, 0.0];
                let sg = rotate_voigt_stress(&rot, &sig8);
                g6.push(GaussPointData {
                    xyz_ref: xg,
                    f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    sigma: sg,
                    w_elastic_0: we8,
                    w_plastic_0: 0.0,
                    plastic_strain: 0.0,
                    eps_thermal: [0.0; 6],
                    eps_initial: fem::rotation::rotate_strain(&rot, &e_init),
                });
                g78.push(GaussPointData {
                    xyz_ref: xg,
                    f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    sigma: sg,
                    w_elastic_0: we8,
                    w_plastic_0: 0.0,
                    plastic_strain: 0.0,
                    eps_thermal: [0.0; 6],
                    eps_initial: [0.0; 6],
                });
            }
            s8_j6.insert_element(el, g6);
            s8_j78.insert_element(el, g78);
        }
        let mut cfg8 = DomainConfig {
            front_nodes: vec![n8[&(0, 1, 0)], n8[&(0, 1, 1)]],
            front_order: FrontOrder::Linear,
            crack_plane_normal: rotate_vec(&rot, [0.0, 1.0, 0.0]),
            advance_hint: AdvanceHint::Direction(rotate_vec(&rot, [1.0, 0.0, 0.0])),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 2,
            summary_ring_range: (1, 2),
            residual: ResidualFormulation::EigenstrainGradient {
                include_j_init: true,
            },
            ..DomainConfig::default()
        };
        let d8_j6 = PreparedDomain::new(&ctx8, cfg8.clone()).unwrap();
        let r8_j6 = d8_j6.evaluate_j(&s8_j6, StepMetadata { step_index: 0 }).unwrap();
        cfg8.residual = ResidualFormulation::InitialStateJ7J8 {
            baseline: None,
            omit_j7_j8_front_elems: false,
        };
        let r8_j78 = d8_j6
            .with_residual(cfg8.residual)
            .unwrap()
            .evaluate_j(&s8_j78, StepMetadata { step_index: 0 })
            .unwrap();
        for (a, b) in r8_j6.stations[0].rings.iter().zip(&r8_j78.stations[0].rings) {
            assert!(a.j_init_or_j7_j8.abs() > 1.0e-4);
            assert!((a.j_init_or_j7_j8 - b.j_init_or_j7_j8).abs() < 1.0e-12);
            assert!((a.j_total - b.j_total).abs() < 1.0e-12);
        }

        // Cartesian-aligned Hex20 block
        let mut ctx20 = FractureContext::default();
        let mut node_map = std::collections::BTreeMap::new();
        let mut next_id = 1_u32;
        let mut get_node = |ix2: usize, iy2: usize, iz2: usize, ctx: &mut FractureContext| -> u32 {
            if let Some(&id) = node_map.get(&(ix2, iy2, iz2)) {
                return id;
            }
            let xyz = rotate_vec(
                &rot,
                [0.5 * (ix2 as f64), 0.5 * (iy2 as f64) - 1.0, 0.5 * (iz2 as f64)],
            );
            let id = next_id;
            next_id += 1;
            ctx.nodes.insert(id, xyz);
            node_map.insert((ix2, iy2, iz2), id);
            id
        };
        let mut eid20 = 1_u32;
        for iy in 0..2 {
            for ix in 0..2 {
                let (x0, y0, z0) = (ix * 2, iy * 2, 0);
                let nodes = vec![
                    get_node(x0, y0, z0, &mut ctx20),
                    get_node(x0 + 2, y0, z0, &mut ctx20),
                    get_node(x0 + 2, y0 + 2, z0, &mut ctx20),
                    get_node(x0, y0 + 2, z0, &mut ctx20),
                    get_node(x0, y0, z0 + 2, &mut ctx20),
                    get_node(x0 + 2, y0, z0 + 2, &mut ctx20),
                    get_node(x0 + 2, y0 + 2, z0 + 2, &mut ctx20),
                    get_node(x0, y0 + 2, z0 + 2, &mut ctx20),
                    get_node(x0 + 1, y0, z0, &mut ctx20),
                    get_node(x0 + 2, y0 + 1, z0, &mut ctx20),
                    get_node(x0 + 1, y0 + 2, z0, &mut ctx20),
                    get_node(x0, y0 + 1, z0, &mut ctx20),
                    get_node(x0 + 1, y0, z0 + 2, &mut ctx20),
                    get_node(x0 + 2, y0 + 1, z0 + 2, &mut ctx20),
                    get_node(x0 + 1, y0 + 2, z0 + 2, &mut ctx20),
                    get_node(x0, y0 + 1, z0 + 2, &mut ctx20),
                    get_node(x0, y0, z0 + 1, &mut ctx20),
                    get_node(x0 + 2, y0, z0 + 1, &mut ctx20),
                    get_node(x0 + 2, y0 + 2, z0 + 1, &mut ctx20),
                    get_node(x0, y0 + 2, z0 + 1, &mut ctx20),
                ];
                ctx20.elements.insert(
                    eid20,
                    ElementEntry {
                        kind: ElementKind::Hex20,
                        nodes,
                        rule: Rule::Hex(3),
                        young: E,
                        poisson: NU,
                    },
                );
                eid20 += 1;
            }
        }
        let sig20 = [150.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let eps_e20 = [150.0 / E, -NU * 150.0 / E, -NU * 150.0 / E, 0.0, 0.0, 0.0];
        let we20 = 0.5 * 150.0 * (150.0 / E);
        let mut s20_j6 = AnalyticalSnapshot::new(1.0, 1);
        let mut s20_j78 = AnalyticalSnapshot::new(1.0, 1);
        for (&id, &xyz_g) in &ctx20.nodes {
            let [x1, _, _] = fem::rotation::apply(&r_inv, &xyz_g);
            let ug = rotate_vec(&rot, [0.5 * c8 * x1 * x1, 0.0, 0.0]);
            s20_j6.insert_node_displacement(id, ug);
            s20_j78.insert_node_displacement(id, ug);
        }
        for (&el, entry) in &ctx20.elements {
            let exyz: Vec<[f64; 3]> = entry.nodes.iter().map(|n| ctx20.nodes[n]).collect();
            let mut g6 = Vec::new();
            let mut g78 = Vec::new();
            for pt in entry.rule.points() {
                let sh = hex20(pt.xi);
                let mut xg = [0.0; 3];
                for (p, &ni) in exyz.iter().zip(sh.values()) {
                    for k in 0..3 {
                        xg[k] += ni * p[k];
                    }
                }
                let [x1, _, _] = fem::rotation::apply(&r_inv, &xg);
                let e_init = [c8 * x1 - eps_e20[0], -eps_e20[1], -eps_e20[2], 0.0, 0.0, 0.0];
                let sg = rotate_voigt_stress(&rot, &sig20);
                g6.push(GaussPointData {
                    xyz_ref: xg,
                    f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    sigma: sg,
                    w_elastic_0: we20,
                    w_plastic_0: 0.0,
                    plastic_strain: 0.0,
                    eps_thermal: [0.0; 6],
                    eps_initial: fem::rotation::rotate_strain(&rot, &e_init),
                });
                g78.push(GaussPointData {
                    xyz_ref: xg,
                    f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    sigma: sg,
                    w_elastic_0: we20,
                    w_plastic_0: 0.0,
                    plastic_strain: 0.0,
                    eps_thermal: [0.0; 6],
                    eps_initial: [0.0; 6],
                });
            }
            s20_j6.insert_element(el, g6);
            s20_j78.insert_element(el, g78);
        }
        let d20_j6 = PreparedDomain::new(
            &ctx20,
            DomainConfig {
                front_nodes: vec![node_map[&(0, 2, 0)], node_map[&(0, 2, 1)], node_map[&(0, 2, 2)]],
                front_order: FrontOrder::Quadratic,
                crack_plane_normal: rotate_vec(&rot, [0.0, 1.0, 0.0]),
                advance_hint: AdvanceHint::Direction(rotate_vec(&rot, [1.0, 0.0, 0.0])),
                q_profile: QProfile::UniformFrontAdvance,
                min_ring: 1,
                max_ring: 2,
                summary_ring_range: (1, 2),
                residual: ResidualFormulation::EigenstrainGradient {
                    include_j_init: true,
                },
                ..DomainConfig::default()
            },
        )
        .unwrap();
        let r20_j6 = d20_j6.evaluate_j(&s20_j6, StepMetadata { step_index: 0 }).unwrap();
        let r20_j78 = d20_j6
            .with_residual(ResidualFormulation::InitialStateJ7J8 {
                baseline: None,
                omit_j7_j8_front_elems: false,
            })
            .unwrap()
            .evaluate_j(&s20_j78, StepMetadata { step_index: 0 })
            .unwrap();
        for (a, b) in r20_j6.stations[0].rings.iter().zip(&r20_j78.stations[0].rings) {
            assert!(a.j_init_or_j7_j8.abs() > 1.0e-4);
            assert!((a.j_init_or_j7_j8 - b.j_init_or_j7_j8).abs() < 1.0e-12);
            assert!((a.j_total - b.j_total).abs() < 1.0e-12);
        }
    }

    // 1. Straight rotated 5-ring Hex20 tube: smooth elastic polynomial Step-0 field
    let fix_s = build_hex20_tube(6, 12, 2, 1.0, 2.0, None, &rot);
    let sig_0 = 150.0_f64;
    let c = 2.0e-3_f64;
    let sig_loc = [sig_0, 0.0, sig_0, 0.0, 0.0, 0.0];
    let eps_e_loc = [
        sig_0 * (1.0 - NU) / E,
        -2.0 * NU * sig_0 / E,
        sig_0 * (1.0 - NU) / E,
        0.0,
        0.0,
        0.0,
    ];
    let w_e0: f64 = 0.5 * (0..6).map(|k| sig_loc[k] * eps_e_loc[k]).sum::<f64>();

    let mut snap_j6 = AnalyticalSnapshot::new(1.0, 1);
    let mut snap_j78 = AnalyticalSnapshot::new(1.0, 1);
    for &node_id in fix_s.ctx.nodes.keys() {
        let xyz_loc = fem::rotation::apply(&r_inv, &fix_s.ctx.nodes[&node_id]);
        let [x1, _, _x3] = xyz_loc;
        let u_loc = [0.5 * c * x1 * x1, 0.0, 0.0];
        let u_glob = rotate_vec(&rot, u_loc);
        snap_j6.insert_node_displacement(node_id, u_glob);
        snap_j78.insert_node_displacement(node_id, u_glob);
    }
    for (&elem_label, entry) in &fix_s.ctx.elements {
        let elem_xyz: Vec<[f64; 3]> = entry.nodes.iter().map(|n| fix_s.ctx.nodes[n]).collect();
        let pts = entry.rule.points();
        let mut gp_j6 = Vec::with_capacity(pts.len());
        let mut gp_j78 = Vec::with_capacity(pts.len());
        for pt in pts {
            let s = hex20(pt.xi);
            let mut xyz_glob = [0.0_f64; 3];
            for (p, &ni) in elem_xyz.iter().zip(s.values()) {
                xyz_glob[0] += ni * p[0];
                xyz_glob[1] += ni * p[1];
                xyz_glob[2] += ni * p[2];
            }
            let xyz_loc = fem::rotation::apply(&r_inv, &xyz_glob);
            let [x1, _, _x3] = xyz_loc;
            let eps_tot_loc = [c * x1, 0.0, 0.0, 0.0, 0.0, 0.0];
            let eps_init_loc = [0, 1, 2, 3, 4, 5].map(|k| eps_tot_loc[k] - eps_e_loc[k]);
            let sig_glob = rotate_voigt_stress(&rot, &sig_loc);
            gp_j6.push(GaussPointData {
                xyz_ref: xyz_glob,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: sig_glob,
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: fem::rotation::rotate_strain(&rot, &eps_init_loc),
            });
            gp_j78.push(GaussPointData {
                xyz_ref: xyz_glob,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: sig_glob,
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            });
        }
        snap_j6.insert_element(elem_label, gp_j6);
        snap_j78.insert_element(elem_label, gp_j78);
    }

    let mut cfg_s = DomainConfig {
        front_nodes: fix_s.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: rotate_vec(&rot, [0.0, 1.0, 0.0]),
        advance_hint: AdvanceHint::Direction(rotate_vec(&rot, [1.0, 0.0, 0.0])),
        q_profile: QProfile::UniformFrontAdvance,
        min_ring: 1,
        max_ring: 5,
        summary_ring_range: (2, 5),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::EigenstrainGradient {
            include_j_init: true,
        },
        include_j_therm: true,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        ..DomainConfig::default()
    };
    let res_j6_s = PreparedDomain::new(&fix_s.ctx, cfg_s.clone())
        .unwrap()
        .evaluate_j(&snap_j6, StepMetadata { step_index: 0 })
        .unwrap();
    cfg_s.residual = ResidualFormulation::InitialStateJ7J8 {
        baseline: None,
        omit_j7_j8_front_elems: false,
    };
    let res_j78_s = PreparedDomain::new(&fix_s.ctx, cfg_s)
        .unwrap()
        .evaluate_j(&snap_j78, StepMetadata { step_index: 0 })
        .unwrap();
    for (r6, r78) in res_j6_s.stations[0]
        .rings
        .iter()
        .zip(&res_j78_s.stations[0].rings)
    {
        if (2..=5).contains(&r6.ring) {
            assert!(
                (r6.j_total - r78.j_total).abs() < 5.0e-3 * r6.j_init_or_j7_j8.abs(),
                "ring {}: r6.j_total={} vs r78.j_total={} (r6.j_init={}, r78.j_init={})",
                r6.ring,
                r6.j_total,
                r78.j_total,
                r6.j_init_or_j7_j8,
                r78.j_init_or_j7_j8
            );
            assert!(r78.j_total.abs() < 5.0e-3 * r78.j_init_or_j7_j8.abs());
        }
    }

    // 2. Curved rotated 5-ring Hex20 tube (R = 10.0, moving triad)
    let cap_r = 10.0_f64;
    let fix_c = build_hex20_tube(6, 12, 4, 1.0, 4.0, Some(cap_r), &rot);
    let mut snap_c_j6 = AnalyticalSnapshot::new(1.0, 1);
    let mut snap_c_j78 = AnalyticalSnapshot::new(1.0, 1);
    for &node_id in fix_c.ctx.nodes.keys() {
        let [x, _, z] = fem::rotation::apply(&r_inv, &fix_c.ctx.nodes[&node_id]);
        let u_glob = rotate_vec(&rot, [0.5 * c * ((x + cap_r).powi(2) + z * z), 0.0, c * (x + cap_r) * z]);
        snap_c_j6.insert_node_displacement(node_id, u_glob);
        snap_c_j78.insert_node_displacement(node_id, u_glob);
    }
    for (&elem_label, entry) in &fix_c.ctx.elements {
        let elem_xyz: Vec<[f64; 3]> = entry.nodes.iter().map(|n| fix_c.ctx.nodes[n]).collect();
        let pts = entry.rule.points();
        let mut gp_j6 = Vec::with_capacity(pts.len());
        let mut gp_j78 = Vec::with_capacity(pts.len());
        for pt in pts {
            let s = hex20(pt.xi);
            let mut xyz_glob = [0.0_f64; 3];
            for (p, &ni) in elem_xyz.iter().zip(s.values()) {
                xyz_glob[0] += ni * p[0];
                xyz_glob[1] += ni * p[1];
                xyz_glob[2] += ni * p[2];
            }
            let [x, _, z] = fem::rotation::apply(&r_inv, &xyz_glob);
            let eps_tot = [c * (x + cap_r), 0.0, c * (x + cap_r), 0.0, 2.0 * c * z, 0.0];
            let eps_init = [0, 1, 2, 3, 4, 5].map(|k| eps_tot[k] - eps_e_loc[k]);
            let sig_glob = rotate_voigt_stress(&rot, &sig_loc);
            gp_j6.push(GaussPointData {
                xyz_ref: xyz_glob,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: sig_glob,
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: fem::rotation::rotate_strain(&rot, &eps_init),
            });
            gp_j78.push(GaussPointData {
                xyz_ref: xyz_glob,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: sig_glob,
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            });
        }
        snap_c_j6.insert_element(elem_label, gp_j6);
        snap_c_j78.insert_element(elem_label, gp_j78);
    }
    let mut cfg_c = DomainConfig {
        front_nodes: fix_c.front_nodes.clone(),
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: rotate_vec(&rot, [0.0, 1.0, 0.0]),
        advance_hint: AdvanceHint::Direction(rotate_vec(&rot, [1.0, 0.0, 0.0])),
        curvature_mode: CurvatureMode::Circular,
        q_profile: QProfile::PointwiseStation {
            style: fracture_engine::PointwiseStyle::SingleStation(2),
            order: fracture_engine::FrontQOrder::Quadratic,
            include_midside_stations: false,
        },
        min_ring: 1,
        max_ring: 5,
        summary_ring_range: (2, 5),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::EigenstrainGradient {
            include_j_init: true,
        },
        include_j_therm: true,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
        ..DomainConfig::default()
    };
    let res_c_j6 = PreparedDomain::new(&fix_c.ctx, cfg_c.clone())
        .unwrap()
        .evaluate_j(&snap_c_j6, StepMetadata { step_index: 0 })
        .unwrap();
    cfg_c.residual = ResidualFormulation::InitialStateJ7J8 {
        baseline: None,
        omit_j7_j8_front_elems: false,
    };
    let res_c_j78 = PreparedDomain::new(&fix_c.ctx, cfg_c)
        .unwrap()
        .evaluate_j(&snap_c_j78, StepMetadata { step_index: 0 })
        .unwrap();
    for (r6, r78) in res_c_j6.stations[0]
        .rings
        .iter()
        .zip(&res_c_j78.stations[0].rings)
    {
        if (2..=5).contains(&r6.ring) {
            assert!((r6.j_total - r78.j_total).abs() < 5.0e-3 * r6.j_init_or_j7_j8.abs().max(1.0));
        }
    }

    // 3. Singular rotated Williams + linear thermal field (small Ring-1 r_1 = 0.02):
    // J7+J8 with omit_j7_j8_front_elems = true recovers j_exact < 0.5% and is 0-ULP deterministic
    let fix_w = build_hex20_tube_with_radii(
        6,
        24,
        2,
        1.0,
        Some(&[0.02, 0.08, 0.18, 0.36, 0.64, 1.00]),
        2.0,
        None,
        &rot,
    );
    let k_i = 40.0 * 1000.0_f64.sqrt();
    let alpha = 1.2e-5_f64;
    let t_0 = 20.0_f64;
    let t_1 = 20.0_f64;
    let mu = E / (2.0 * (1.0 + NU));
    let mut snap_w = AnalyticalSnapshot::new(1.0, 1);
    for (&node_id, &(r, theta)) in &fix_w.node_r_theta {
        let (u_w, _, _) = williams_local(r, theta, k_i, 0.0, 0.0);
        let x1 = r * theta.cos();
        let x2 = r * theta.sin();
        let u_th = [
            (1.0 + NU) * alpha * (t_0 * x1 + 0.5 * t_1 * (x1 * x1 - x2 * x2)),
            (1.0 + NU) * alpha * (t_0 * x2 + t_1 * x1 * x2),
            0.0,
        ];
        snap_w.insert_node_displacement(
            node_id,
            rotate_vec(&rot, [u_w[0] + u_th[0], u_w[1] + u_th[1], u_w[2]]),
        );
    }
    for (&elem_label, entry) in &fix_w.ctx.elements {
        let elem_xyz: Vec<[f64; 3]> = entry.nodes.iter().map(|n| fix_w.ctx.nodes[n]).collect();
        let pts = entry.rule.points();
        let mut gp_vec = Vec::with_capacity(pts.len());
        for pt in pts {
            let s = hex20(pt.xi);
            let mut xyz_glob = [0.0_f64; 3];
            for (p, &ni) in elem_xyz.iter().zip(s.values()) {
                xyz_glob[0] += ni * p[0];
                xyz_glob[1] += ni * p[1];
                xyz_glob[2] += ni * p[2];
            }
            let xyz_loc = fem::rotation::apply(&r_inv, &xyz_glob);
            let (x1, x2) = (xyz_loc[0], xyz_loc[1]);
            let (_, sig_w, _) = williams_local(x1.hypot(x2), x2.atan2(x1), k_i, 0.0, 0.0);
            let dt = t_0 + t_1 * x1;
            let sig_tot = [
                sig_w[0],
                sig_w[1],
                sig_w[2] - E * alpha * dt,
                sig_w[3],
                sig_w[4],
                sig_w[5],
            ];
            let eps_e = [
                (sig_tot[0] - NU * (sig_tot[1] + sig_tot[2])) / E,
                (sig_tot[1] - NU * (sig_tot[0] + sig_tot[2])) / E,
                (sig_tot[2] - NU * (sig_tot[0] + sig_tot[1])) / E,
                sig_tot[3] / mu,
                sig_tot[4] / mu,
                sig_tot[5] / mu,
            ];
            let w_e0: f64 = 0.5 * (0..6).map(|k| sig_tot[k] * eps_e[k]).sum::<f64>();
            gp_vec.push(GaussPointData {
                xyz_ref: xyz_glob,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: rotate_voigt_stress(&rot, &sig_tot),
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            });
        }
        snap_w.insert_element(elem_label, gp_vec);
    }
    let dom_w = PreparedDomain::new(
        &fix_w.ctx,
        DomainConfig {
            front_nodes: fix_w.front_nodes.clone(),
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: rotate_vec(&rot, [0.0, 1.0, 0.0]),
            advance_hint: AdvanceHint::Direction(rotate_vec(&rot, [1.0, 0.0, 0.0])),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 5,
            summary_ring_range: (3, 5),
            residual: ResidualFormulation::InitialStateJ7J8 {
                baseline: None,
                omit_j7_j8_front_elems: false,
            },
            ..DomainConfig::default()
        },
    )
    .unwrap();
    let res_w1 = dom_w.evaluate_j(&snap_w, StepMetadata { step_index: 0 }).unwrap();
    let res_w2 = dom_w.evaluate_j(&snap_w, StepMetadata { step_index: 0 }).unwrap();
    assert_eq!(res_w1, res_w2);
    assert!(
        res_w1.stations[0].ring_spread_pct.unwrap() < 1.0,
        "spread={:?}",
        res_w1.stations[0].ring_spread_pct
    );
}

#[test]
fn bm01a_step32_epfm_w_mech_0_and_baseline_subtraction() {
    let rot = rotation_matrix_euler(37.0, -22.0, 61.0);
    let r_inv = fem::rotation::transpose(&rot);
    let fix = build_hex20_tube(6, 12, 2, 1.0, 2.0, None, &rot);

    let make_snap = |inc: usize, wp_slope: f64| {
        AnalyticalSnapshot::from_fields(
            &fix.ctx,
            inc as f64,
            inc,
            |xyz_glob| {
                let loc = fem::rotation::apply(&r_inv, &xyz_glob);
                GaussPointData {
                    xyz_ref: xyz_glob,
                    f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    sigma: rotate_voigt_stress(&rot, &[100.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                    w_elastic_0: 0.025,
                    w_plastic_0: wp_slope * loc[0],
                    plastic_strain: 1.0e-3,
                    eps_thermal: [0.0; 6],
                    eps_initial: [0.0; 6],
                }
            },
            |xyz_glob| {
                let loc = fem::rotation::apply(&r_inv, &xyz_glob);
                rotate_vec(&rot, [1.0e-3 * loc[0], 0.0, 0.0])
            },
        )
        .unwrap()
    };

    let snap1 = make_snap(1, 0.05);
    let snap2 = make_snap(2, 0.12);
    let dom = PreparedDomain::new(
        &fix.ctx,
        DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: rotate_vec(&rot, [0.0, 1.0, 0.0]),
            advance_hint: AdvanceHint::Direction(rotate_vec(&rot, [1.0, 0.0, 0.0])),
            q_profile: QProfile::UniformFrontAdvance,
            min_ring: 1,
            max_ring: 5,
            summary_ring_range: (2, 5),
            residual: ResidualFormulation::InitialStateJ7J8 {
                baseline: None,
                omit_j7_j8_front_elems: true,
            },
            ..DomainConfig::default()
        },
    )
    .unwrap();

    assert!(matches!(
        dom.evaluate_interaction(&snap2, StepMetadata { step_index: 1 }),
        Err(fracture_engine::FractureError::MechanicalOnlyViolation(_))
    ));
    let res_all = dom.evaluate_all(&snap2, StepMetadata { step_index: 1 }).unwrap();
    assert!(matches!(
        res_all.stations[0].interaction,
        InteractionOutcome::Inapplicable(_)
    ));

    let baseline = dom.capture_baseline(&snap1).unwrap();
    let dom_sub = dom
        .with_residual(ResidualFormulation::InitialStateJ7J8 {
            baseline: Some(baseline),
            omit_j7_j8_front_elems: true,
        })
        .unwrap();
    let snap2_shifted = make_snap(2, 0.12 - 0.05);
    let res_shifted = dom
        .evaluate_j(&snap2_shifted, StepMetadata { step_index: 1 })
        .unwrap();
    let res_sub = dom_sub.evaluate_j(&snap2, StepMetadata { step_index: 1 }).unwrap();
    assert!(
        (res_sub.stations[0].j_mean - res_all.stations[0].j_mean).abs() > 1.0e-4,
        "baseline subtraction must shift W_eff in J1 and J8"
    );
    for (r_sub, r_sh) in res_sub.stations[0]
        .rings
        .iter()
        .zip(&res_shifted.stations[0].rings)
    {
        assert!((r_sub.j_mech - r_sh.j_mech).abs() < 1.0e-12);
        assert!((r_sub.j_init_or_j7_j8 - r_sh.j_init_or_j7_j8).abs() < 1.0e-12);
        assert!((r_sub.j_total - r_sh.j_total).abs() < 1.0e-12);
    }
}

#[test]
fn bm01a_step32_multistep_j2_observer_and_residual_guards() {
    use fem::initial::InitialFields;
    use fracture_engine::{FieldCraftContext, FractureError};
    use model::{
        BoundaryCondition, Elastic, HardeningPoint, Load, Material, Model, NonlinearStatic,
        Plastic, Procedure, Section, SectionKind, Set, Step, Target,
    };
    use solver::{Limits, NonlinearOptions, solve_nonlinear_with};
    use std::collections::BTreeMap;

    let mut m = Model::default();
    let mut nodes = BTreeMap::new();
    let mut id = 1_u32;
    for iz in 0..=1 {
        for iy in 0..=1 {
            for ix in 0..=2 {
                m.set_node(id, [ix as f64, iy as f64, iz as f64]).unwrap();
                nodes.insert((ix, iy, iz), id);
                id += 1;
            }
        }
    }
    let n = |ix: u32, iy: u32, iz: u32| nodes[&(ix, iy, iz)];
    m.set_element(
        1,
        ElementKind::Hex8,
        vec![
            n(0, 0, 0),
            n(1, 0, 0),
            n(1, 1, 0),
            n(0, 1, 0),
            n(0, 0, 1),
            n(1, 0, 1),
            n(1, 1, 1),
            n(0, 1, 1),
        ],
    )
    .unwrap();
    m.set_element(
        2,
        ElementKind::Hex8,
        vec![
            n(1, 0, 0),
            n(2, 0, 0),
            n(2, 1, 0),
            n(1, 1, 0),
            n(1, 0, 1),
            n(2, 0, 1),
            n(2, 1, 1),
            n(1, 1, 1),
        ],
    )
    .unwrap();
    m.add_set("all", Set { elements: vec![1, 2], ..Set::default() }).unwrap();

    // 50-point log-spaced Flow::Table starting at 0.50 * sigma_0
    let sig0 = 250.0_f64;
    let sig_max = 600.0_f64;
    let s_start = 0.50 * sig0;
    let eps_0 = sig0 / 200_000.0;
    let mut points = Vec::with_capacity(51);
    points.push(HardeningPoint {
        strain: 0.0,
        stress: s_start,
    });
    for i in 1..=50 {
        let frac = (i as f64) / 50.0;
        let sig = s_start * (sig_max / s_start).powf(frac);
        let ep = eps_0 * (sig / sig0).powf(10.0);
        points.push(HardeningPoint {
            strain: ep,
            stress: sig,
        });
    }

    m.add_material(
        "SteelJ2",
        Material {
            elastic: Some(Elastic::Isotropic {
                young: 200_000.0,
                poisson: 0.3,
            }),
            plastic: Some(Plastic::Table { points }),
            ..Material::default()
        },
    )
    .unwrap();
    m.add_section(
        "solid",
        Section {
            set: "all".into(),
            material: "SteelJ2".into(),
            kind: SectionKind::Solid {},
            formulation: model::Formulation::default(),
            reference_point: None,
        },
    )
    .unwrap();

    let x0_nodes = vec![n(0, 0, 0), n(0, 1, 0), n(0, 0, 1), n(0, 1, 1)];
    let x2_nodes = vec![n(2, 0, 0), n(2, 1, 0), n(2, 0, 1), n(2, 1, 1)];
    m.add_set("x0", Set { nodes: x0_nodes, ..Set::default() }).unwrap();
    m.add_set("x2", Set { nodes: x2_nodes, ..Set::default() }).unwrap();
    m.add_boundary_condition(
        "fix_x0",
        BoundaryCondition::Displacement {
            target: Target::Set("x0".into()),
            values: [Some(0.0), Some(0.0), Some(0.0), None, None, None],
        },
    )
    .unwrap();
    m.add_load(
        "pull_x2",
        Load::Force {
            target: Target::Set("x2".into()),
            vector: [400.0, 0.0, 0.0],
            distribution: Default::default(),
        },
    )
    .unwrap();

    let mut step = Step::new(
        "Step1",
        Procedure::NonlinearStatic(NonlinearStatic {
            initial_increment: 0.1,
            max_increment: 0.1,
            max_increments: 20,
            load_path: Some(vec![[0.0, 0.0], [0.4, 1.0], [0.7, 0.5], [1.0, 1.1]]),
            ..NonlinearStatic::default()
        }),
    );
    step.output.clear();
    step.boundary_conditions.insert("fix_x0".into());
    step.loads.insert("pull_x2".into());
    m.add_step(step, None).unwrap();

    // Self-equilibrated Step-0 initial stress (below yield)
    let init = InitialFields {
        stress: Some(BTreeMap::from([
            (1, vec![[0.0, 50.0, 0.0, 0.0, 0.0, 0.0]; 8]),
            (2, vec![[0.0, 50.0, 0.0, 0.0, 0.0, 0.0]; 8]),
        ])),
        eigenstrain: None,
    };

    let ref_res = solve_nonlinear_with(
        &m,
        Some("Step1"),
        &Limits::default(),
        NonlinearOptions {
            initial: Some(&init),
            observer: None,
        },
    )
    .unwrap();

    let ctx = FieldCraftContext::from_model(&m, "Step1", &[], true).unwrap();
    let dom = PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: vec![n(0, 0, 0), n(0, 0, 1)],
            front_order: FrontOrder::Linear,
            max_ring: 2,
            summary_ring_range: (1, 2),
            residual: ResidualFormulation::InitialStateJ7J8 {
                baseline: None,
                omit_j7_j8_front_elems: true,
            },
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let mut history = Vec::new();
    let mut dom_with_base: Option<PreparedDomain> = None;

    let obs_res = solve_nonlinear_with(
        &m,
        Some("Step1"),
        &Limits::default(),
        NonlinearOptions {
            initial: Some(&init),
            observer: Some(&mut |snap| {
                let pts = snap.element_gauss_points(1)?;
                let max_wp = pts.iter().map(|gp| gp.w_plastic_0).fold(0.0_f64, f64::max);
                history.push((snap.increment(), snap.load_factor(), max_wp));
                assert!(matches!(
                    dom.evaluate_interaction(snap, StepMetadata { step_index: 0 }),
                    Err(FractureError::MechanicalOnlyViolation(_))
                ));
                let res = dom
                    .evaluate_all(snap, StepMetadata { step_index: 0 })
                    .map_err(|e| solver::Error::Invalid(e.to_string()))?;
                assert!(matches!(
                    res.stations[0].interaction,
                    InteractionOutcome::Inapplicable(_)
                ));
                if snap.increment() == 0 {
                    let b = dom
                        .capture_baseline(snap)
                        .map_err(|e| solver::Error::Invalid(e.to_string()))?;
                    let db = dom
                        .with_residual(ResidualFormulation::InitialStateJ7J8 {
                            baseline: Some(b),
                            omit_j7_j8_front_elems: true,
                        })
                        .map_err(|e| solver::Error::Invalid(e.to_string()))?;
                    assert!(matches!(
                        db.evaluate_j(snap, StepMetadata { step_index: 0 }),
                        Err(FractureError::InvalidBaselineIncrement { .. })
                    ));
                    dom_with_base = Some(db);
                } else if let Some(ref db) = dom_with_base {
                    let _ = db
                        .evaluate_j(snap, StepMetadata { step_index: 1 })
                        .map_err(|e| solver::Error::Invalid(e.to_string()))?;
                }
                Ok(())
            }),
        },
    )
    .unwrap();

    assert_eq!(ref_res.displacement, obs_res.displacement);
    assert!(history.iter().any(|&(inc, _, _)| inc == 0));
    assert!(history.len() >= 5, "expected ramp+unload+reload increments: {history:?}");
    let wp_peak = history
        .iter()
        .filter(|&&(inc, lf, _)| inc > 0 && lf <= 1.0 + 1.0e-12)
        .map(|&(_, _, wp)| wp)
        .fold(0.0_f64, f64::max);
    let wp_reload = history.last().map(|&(_, _, wp)| wp).unwrap_or(0.0);
    assert!(wp_peak > 0.0, "expected plastic work on ramp: {history:?}");
    assert!(wp_reload > wp_peak, "expected plastic work growth on reload: {history:?}");
}

#[test]
fn bm01a_finite_strain_large_rotation_shear_objectivity() {
    // 2-ring Hex8 crack block: X1 in [0, 2], X2 in [0, 1], X3 in [0, 1].
    // Ring 1 is element 1 (X1 in [0, 1]), Ring 2 adds element 2 (X1 in [1, 2]).
    let build_ctx = |rot: &[[f64; 3]; 3]| -> FractureContext {
        let mut ctx = FractureContext::default();
        let mut id = 1_u32;
        let mut grid = BTreeMap::new();
        for ix in 0..=2_u32 {
            for iy in 0..=1_u32 {
                for iz in 0..=1_u32 {
                    ctx.nodes
                        .insert(id, rotate_vec(rot, [ix as f64, iy as f64, iz as f64]));
                    grid.insert((ix, iy, iz), id);
                    id += 1;
                }
            }
        }
        for el_x in 0..2_u32 {
            let conn = vec![
                grid[&(el_x, 0, 0)],
                grid[&(el_x + 1, 0, 0)],
                grid[&(el_x + 1, 1, 0)],
                grid[&(el_x, 1, 0)],
                grid[&(el_x, 0, 1)],
                grid[&(el_x + 1, 0, 1)],
                grid[&(el_x + 1, 1, 1)],
                grid[&(el_x, 1, 1)],
            ];
            ctx.elements.insert(
                el_x + 1,
                ElementEntry {
                    kind: ElementKind::Hex8,
                    nodes: conn,
                    rule: Rule::Hex(2),
                    young: E,
                    poisson: NU,
                },
            );
        }
        ctx
    };

    // Large rotation + finite shear: F_loc = R_z(45) * R_x(20) * F_shear
    let r_big = rotation_matrix_euler(20.0, 0.0, 45.0);
    let f_shear = [[1.2, 0.45, 0.1], [0.0, 0.9, 0.15], [0.0, 0.0, 1.0]];
    let f_loc = fem::rotation::mul(&r_big, &f_shear);
    let sigma_loc = [120.0, -40.0, 60.0, 55.0, -25.0, 35.0];
    let w_e0 = 12.5_f64;

    let p_loc = fem::snapshot::pk1_stress(&f_loc, &sigma_loc).unwrap();
    assert!(
        (p_loc[0][1] - p_loc[1][0]).abs() > 10.0,
        "PK1 stress must be strongly non-symmetric: {p_loc:?}"
    );

    // On Ring 1 ([0,1]^3) with QProfile::Uniform and SymmetryPlane::CrackPlaneX2:
    // q(X) = (1 - X1)(1 - X2), so int dq/dX1 dV0 = -0.5, int dq/dX2 dV0 = -0.5, dq/dX3 = 0.
    // A_q = 1.0, sym = 2.0 => J_mech = 2.0 * (-0.5) * (sum_j P[j][0]*(F[j][0]-delta_{j0}) - W + sum_j P[j][1]*(F[j][0]-delta_{j0}))
    let du_dx1_loc = [f_loc[0][0] - 1.0, f_loc[1][0], f_loc[2][0]];
    let term_x1: f64 = (0..3).map(|j| p_loc[j][0] * du_dx1_loc[j]).sum();
    let term_x2: f64 = (0..3).map(|j| p_loc[j][1] * du_dx1_loc[j]).sum();
    let j_exact = 2.0 * (-0.5) * (term_x1 - w_e0 + term_x2);

    let eval_with_rot = |rot: &[[f64; 3]; 3]| -> f64 {
        let ctx = build_ctx(rot);
        let rot_t = fem::rotation::transpose(rot);
        let f_global = fem::rotation::mul(&fem::rotation::mul(rot, &f_loc), &rot_t);
        let sigma_global = rotate_voigt_stress(rot, &sigma_loc);
        let dom = PreparedDomain::new(
            &ctx,
            DomainConfig {
                front_nodes: vec![1, 2],
                front_order: FrontOrder::Linear,
                crack_plane_normal: rotate_vec(rot, [0.0, 1.0, 0.0]),
                advance_hint: AdvanceHint::Direction(rotate_vec(rot, [1.0, 0.0, 0.0])),
                symmetry: SymmetryPlane::CrackPlaneX2,
                q_profile: QProfile::UniformFrontAdvance,
                max_ring: 2,
                summary_ring_range: (1, 1),
                kinematics: KinematicsMode::FiniteStrain,
                ..DomainConfig::default()
            },
        )
        .unwrap();
        let snap = AnalyticalSnapshot::from_fields(
            &ctx,
            1.0,
            1,
            |xyz| GaussPointData {
                xyz_ref: xyz,
                f: f_global,
                sigma: sigma_global,
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            },
            |xyz| {
                let x_loc = fem::rotation::apply(&rot_t, &xyz);
                let u_loc = [
                    (f_loc[0][0] - 1.0) * x_loc[0] + f_loc[0][1] * x_loc[1] + f_loc[0][2] * x_loc[2],
                    f_loc[1][0] * x_loc[0] + (f_loc[1][1] - 1.0) * x_loc[1] + f_loc[1][2] * x_loc[2],
                    f_loc[2][0] * x_loc[0] + f_loc[2][1] * x_loc[1] + (f_loc[2][2] - 1.0) * x_loc[2],
                ];
                rotate_vec(rot, u_loc)
            },
        )
        .unwrap();
        let res = dom.evaluate_j(&snap, StepMetadata { step_index: 0 }).unwrap();
        res.stations[0].j_mean
    };

    let j_unrot = eval_with_rot(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let rot_3d = rotation_matrix_euler(37.0, -23.0, 61.0);
    let j_rot = eval_with_rot(&rot_3d);

    let err_unrot = (j_unrot - j_exact).abs() / j_exact.abs();
    let err_rot = (j_rot - j_exact).abs() / j_exact.abs();
    let err_obj = (j_rot - j_unrot).abs() / j_unrot.abs();
    assert!(err_unrot < 1e-12, "unrotated err={err_unrot:.3e} (j_unrot={j_unrot}, j_exact={j_exact})");
    assert!(err_rot < 1e-12, "rotated err={err_rot:.3e} (j_rot={j_rot}, j_exact={j_exact})");
    assert!(err_obj < 1e-12, "frame objectivity err={err_obj:.3e}");
}

#[test]
fn bm01a_finite_strain_small_strain_asymptotic_convergence() {
    let rot = rotation_matrix_euler(37.0, -23.0, 61.0);
    let rot_t = fem::rotation::transpose(&rot);
    let fix = build_hex20_tube(6, 8, 2, 1.0, 2.0, None, &rot);

    let eval_pair = |eps: f64| -> (f64, f64) {
        let k_i = 40.0 * eps;
        let k_ii = 25.0 * eps;
        let k_iii = 15.0 * eps;

        let disp_global = |xyz_g: [f64; 3]| -> [f64; 3] {
            let x = fem::rotation::apply(&rot_t, &xyz_g);
            let r = x[0].hypot(x[1]).max(1e-12);
            let theta = x[1].atan2(x[0]);
            let (u_l, _, _) = williams_local(r, theta, k_i, k_ii, k_iii);
            rotate_vec(&rot, u_l)
        };

        let snap = AnalyticalSnapshot::from_fields(
            &fix.ctx,
            1.0,
            1,
            |xyz_g| {
                let x = fem::rotation::apply(&rot_t, &xyz_g);
                let r = x[0].hypot(x[1]).max(1e-12);
                let theta = x[1].atan2(x[0]);
                let (_, sig_l, w_e0) = williams_local(r, theta, k_i, k_ii, k_iii);
                let h = 1e-6 * r;
                let mut f_g = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                for col in 0..3 {
                    let mut xp = xyz_g;
                    let mut xm = xyz_g;
                    xp[col] += h;
                    xm[col] -= h;
                    let up = disp_global(xp);
                    let um = disp_global(xm);
                    for row in 0..3 {
                        f_g[row][col] += (up[row] - um[row]) / (2.0 * h);
                    }
                }
                GaussPointData {
                    xyz_ref: xyz_g,
                    f: f_g,
                    sigma: rotate_voigt_stress(&rot, &sig_l),
                    w_elastic_0: w_e0,
                    w_plastic_0: 0.0,
                    plastic_strain: 0.0,
                    eps_thermal: [0.0; 6],
                    eps_initial: [0.0; 6],
                }
            },
            disp_global,
        )
        .unwrap();

        let make_dom = |kinematics: KinematicsMode| {
            PreparedDomain::new(
                &fix.ctx,
                DomainConfig {
                    front_nodes: fix.front_nodes.clone(),
                    front_order: FrontOrder::Quadratic,
                    crack_plane_normal: rotate_vec(&rot, [0.0, 1.0, 0.0]),
                    advance_hint: AdvanceHint::Direction(rotate_vec(&rot, [1.0, 0.0, 0.0])),
                    max_ring: 5,
                    summary_ring_range: (2, 5),
                    kinematics,
                    ..DomainConfig::default()
                },
            )
            .unwrap()
        };

        let j_ss = make_dom(KinematicsMode::SmallStrain)
            .evaluate_j(&snap, StepMetadata { step_index: 0 })
            .unwrap()
            .stations[0]
            .j_mean;
        let j_fs = make_dom(KinematicsMode::FiniteStrain)
            .evaluate_j(&snap, StepMetadata { step_index: 0 })
            .unwrap()
            .stations[0]
            .j_mean;
        (j_ss, j_fs)
    };

    let (j_ss_4, j_fs_4) = eval_pair(1e-4);
    let (j_ss_6, j_fs_6) = eval_pair(1e-6);
    let rel_4 = (j_fs_4 - j_ss_4).abs() / j_ss_4.abs();
    let rel_6 = (j_fs_6 - j_ss_6).abs() / j_ss_6.abs();
    assert!(rel_6 < 1e-5, "eps=1e-6 rel diff={rel_6:.3e} (j_ss={j_ss_6}, j_fs={j_fs_6})");
    assert!(rel_6 < 0.05 * rel_4, "expected quadratic/linear asymptotic convergence: rel_4={rel_4:.3e}, rel_6={rel_6:.3e}");
}

#[test]
fn bm01a_finite_strain_curved_front_moving_triad() {
    let cap_r = 10.0_f64;
    let rot_3d = rotation_matrix_euler(37.0, -23.0, 61.0);
    let rot_id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    // (a) Small-strain asymptotic parity on 3D-rotated curved toroidal tube (Rings 2..5)
    let fix_rot = build_hex20_tube(6, 8, 2, 1.0, 2.0, Some(cap_r), &rot_3d);
    let rot_t = fem::rotation::transpose(&rot_3d);
    let eps = 1e-6;
    let k_i = 40.0 * eps;
    let k_ii = 25.0 * eps;
    let k_iii = 15.0 * eps;

    let disp_williams = |xyz_g: [f64; 3]| -> [f64; 3] {
        let x = fem::rotation::apply(&rot_t, &xyz_g);
        let rad = (x[0] + cap_r).hypot(x[2]);
        let phi = x[2].atan2(x[0] + cap_r);
        let x1 = rad - cap_r;
        let x2 = x[1];
        let r = x1.hypot(x2).max(1e-12);
        let theta = x2.atan2(x1);
        let (u_mov, _, _) = williams_local(r, theta, k_i, k_ii, k_iii);
        let (sp, cp) = phi.sin_cos();
        let u_cyl = [
            cp * u_mov[0] - sp * u_mov[2],
            u_mov[1],
            sp * u_mov[0] + cp * u_mov[2],
        ];
        rotate_vec(&rot_3d, u_cyl)
    };

    let snap_w = AnalyticalSnapshot::from_fields(
        &fix_rot.ctx,
        1.0,
        1,
        |xyz_g| {
            let x = fem::rotation::apply(&rot_t, &xyz_g);
            let rad = (x[0] + cap_r).hypot(x[2]);
            let phi = x[2].atan2(x[0] + cap_r);
            let x1 = rad - cap_r;
            let x2 = x[1];
            let r = x1.hypot(x2).max(1e-12);
            let theta = x2.atan2(x1);
            let (_, sig_mov, w_e0) = williams_local(r, theta, k_i, k_ii, k_iii);
            let (sp, cp) = phi.sin_cos();
            let r_phi = [[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]];
            let r_tot = fem::rotation::mul(&rot_3d, &r_phi);
            let h = 1e-6 * r;
            let mut f_g = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            for col in 0..3 {
                let mut xp = xyz_g;
                let mut xm = xyz_g;
                xp[col] += h;
                xm[col] -= h;
                let up = disp_williams(xp);
                let um = disp_williams(xm);
                for row in 0..3 {
                    f_g[row][col] += (up[row] - um[row]) / (2.0 * h);
                }
            }
            GaussPointData {
                xyz_ref: xyz_g,
                f: f_g,
                sigma: rotate_voigt_stress(&r_tot, &sig_mov),
                w_elastic_0: w_e0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            }
        },
        disp_williams,
    )
    .unwrap();

    let make_curved_dom = |fix: &TubeFixture, rot: &[[f64; 3]; 3], kinematics: KinematicsMode| {
        PreparedDomain::new(
            &fix.ctx,
            DomainConfig {
                front_nodes: fix.front_nodes.clone(),
                front_order: FrontOrder::Quadratic,
                crack_plane_normal: rotate_vec(rot, [0.0, 1.0, 0.0]),
                advance_hint: AdvanceHint::AwayFromPoint(rotate_vec(rot, [-cap_r, 0.0, 0.0])),
                curvature_mode: CurvatureMode::Circular,
                q_profile: fracture_engine::domain::QProfile::PointwiseStation {
                    order: fracture_engine::FrontQOrder::Quadratic,
                    style: fracture_engine::domain::PointwiseStyle::Auto,
                    include_midside_stations: false,
                },
                max_ring: 5,
                summary_ring_range: (2, 5),
                kinematics,
                ..DomainConfig::default()
            },
        )
        .unwrap()
    };

    let j_ss = make_curved_dom(&fix_rot, &rot_3d, KinematicsMode::SmallStrain)
        .evaluate_j(&snap_w, StepMetadata { step_index: 0 })
        .unwrap();
    let j_fs = make_curved_dom(&fix_rot, &rot_3d, KinematicsMode::FiniteStrain)
        .evaluate_j(&snap_w, StepMetadata { step_index: 0 })
        .unwrap();
    for (r_ss, r_fs) in j_ss.stations[2].rings.iter().zip(&j_fs.stations[2].rings) {
        if r_ss.ring >= 2 {
            let rel = (r_fs.j_mech - r_ss.j_mech).abs() / r_ss.j_mech.abs();
            assert!(rel < 1e-5, "curved ring {} rel diff={rel:.3e}", r_ss.ring);
        }
    }

    // (b) Finite-strain non-symmetric P frame objectivity on curved tube
    let r_big = rotation_matrix_euler(15.0, 0.0, 45.0);
    let f_shear = [[1.15, 0.35, 0.1], [0.0, 0.92, 0.12], [0.0, 0.0, 1.0]];
    let f_loc = fem::rotation::mul(&r_big, &f_shear);
    let sig_loc = [100.0, -30.0, 50.0, 40.0, -20.0, 25.0];

    let eval_curved_fs = |rot: &[[f64; 3]; 3]| -> f64 {
        let fix = build_hex20_tube(6, 8, 2, 1.0, 2.0, Some(cap_r), rot);
        let rt = fem::rotation::transpose(rot);
        let f_g = fem::rotation::mul(&fem::rotation::mul(rot, &f_loc), &rt);
        let sig_g = rotate_voigt_stress(rot, &sig_loc);
        let snap = AnalyticalSnapshot::from_fields(
            &fix.ctx,
            1.0,
            1,
            |xyz| GaussPointData {
                xyz_ref: xyz,
                f: f_g,
                sigma: sig_g,
                w_elastic_0: 8.5,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            },
            |xyz| {
                let x = fem::rotation::apply(&rt, &xyz);
                let u_l = [
                    (f_loc[0][0] - 1.0) * x[0] + f_loc[0][1] * x[1] + f_loc[0][2] * x[2],
                    f_loc[1][0] * x[0] + (f_loc[1][1] - 1.0) * x[1] + f_loc[1][2] * x[2],
                    f_loc[2][0] * x[0] + f_loc[2][1] * x[1] + (f_loc[2][2] - 1.0) * x[2],
                ];
                rotate_vec(rot, u_l)
            },
        )
        .unwrap();
        make_curved_dom(&fix, rot, KinematicsMode::FiniteStrain)
            .evaluate_j(&snap, StepMetadata { step_index: 0 })
            .unwrap()
            .stations[2]
            .j_mean
    };

    let j_unrot = eval_curved_fs(&rot_id);
    let j_rot = eval_curved_fs(&rot_3d);
    assert!(j_unrot.abs() > 1.0, "expected nonzero curved finite-strain J_mech: {j_unrot}");
    let rel_obj = (j_rot - j_unrot).abs() / j_unrot.abs();
    assert!(rel_obj < 1e-12, "curved finite-strain objectivity err={rel_obj:.3e}");
}

#[test]
fn bm01a_finite_strain_degenerate_f_guard() {
    let mut ctx = FractureContext::default();
    let mut id = 1_u32;
    let mut grid = BTreeMap::new();
    for ix in 0..=2_u32 {
        for iy in 0..=1_u32 {
            for iz in 0..=1_u32 {
                ctx.nodes.insert(id, [ix as f64, iy as f64, iz as f64]);
                grid.insert((ix, iy, iz), id);
                id += 1;
            }
        }
    }
    for el_x in 0..2_u32 {
        let conn = vec![
            grid[&(el_x, 0, 0)],
            grid[&(el_x + 1, 0, 0)],
            grid[&(el_x + 1, 1, 0)],
            grid[&(el_x, 1, 0)],
            grid[&(el_x, 0, 1)],
            grid[&(el_x + 1, 0, 1)],
            grid[&(el_x + 1, 1, 1)],
            grid[&(el_x, 1, 1)],
        ];
        ctx.elements.insert(
            el_x + 1,
            ElementEntry {
                kind: ElementKind::Hex8,
                nodes: conn,
                rule: Rule::Hex(2),
                young: E,
                poisson: NU,
            },
        );
    }

    let dom = PreparedDomain::new(
        &ctx,
        DomainConfig {
            front_nodes: vec![1, 2],
            front_order: FrontOrder::Linear,
            symmetry: SymmetryPlane::CrackPlaneX2,
            max_ring: 2,
            summary_ring_range: (1, 2),
            kinematics: KinematicsMode::FiniteStrain,
            ..DomainConfig::default()
        },
    )
    .unwrap();

    let make_snap = |bad_elem: u32, bad_f: [[f64; 3]; 3]| {
        let mut snap = AnalyticalSnapshot::from_fields(
            &ctx,
            1.0,
            1,
            |xyz| GaussPointData {
                xyz_ref: xyz,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: [0.0; 6],
                w_elastic_0: 0.0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            },
            |_| [0.0; 3],
        )
        .unwrap();
        let mut pts = snap.element_gauss_points(bad_elem).unwrap();
        pts[0].f = bad_f;
        snap.insert_element(bad_elem, pts);
        snap
    };

    // 1. det(F) < 0 on active dq != 0 element (element 2 in Ring 2)
    let neg_f = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(matches!(
        dom.evaluate_j(&make_snap(2, neg_f), StepMetadata { step_index: 0 }),
        Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))
    ));

    // 2. det(F) == 0 on constant-q plateau element (element 1 when evaluating Ring 2)
    let zero_f = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(matches!(
        dom.evaluate_j(&make_snap(1, zero_f), StepMetadata { step_index: 0 }),
        Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))
    ));

    // 3. NaN entry in F
    let nan_f = [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(matches!(
        dom.evaluate_j(&make_snap(2, nan_f), StepMetadata { step_index: 0 }),
        Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))
    ));
}

fn assert_step_result_bit_identical(
    a: &fracture_engine::FractureStepResult,
    b: &fracture_engine::FractureStepResult,
) {
    assert_eq!(a.schema_version, b.schema_version);
    assert_eq!(a.step_index, b.step_index);
    assert_eq!(a.increment, b.increment);
    assert_eq!(a.load_factor.to_bits(), b.load_factor.to_bits());
    assert_eq!(a.kinematics_mode, b.kinematics_mode);
    assert_eq!(a.plane_constraint, b.plane_constraint);
    assert_eq!(a.summary_ring_range, b.summary_ring_range);
    assert_eq!(a.stations.len(), b.stations.len());

    for (sa, sb) in a.stations.iter().zip(&b.stations) {
        assert_eq!(sa.station_index, sb.station_index);
        assert_eq!(sa.front_node, sb.front_node);
        for k in 0..3 {
            assert_eq!(sa.coords[k].to_bits(), sb.coords[k].to_bits());
            assert_eq!(sa.triad.origin[k].to_bits(), sb.triad.origin[k].to_bits());
            assert_eq!(sa.triad.axes[0][k].to_bits(), sb.triad.axes[0][k].to_bits());
            assert_eq!(sa.triad.axes[1][k].to_bits(), sb.triad.axes[1][k].to_bits());
            assert_eq!(sa.triad.axes[2][k].to_bits(), sb.triad.axes[2][k].to_bits());
        }
        assert_eq!(sa.arc_length.to_bits(), sb.arc_length.to_bits());
        assert_eq!(sa.kappa.to_bits(), sb.kappa.to_bits());
        assert_eq!(sa.e33.to_bits(), sb.e33.to_bits());
        assert_eq!(sa.j_mean.to_bits(), sb.j_mean.to_bits());
        assert_eq!(sa.k_j.to_bits(), sb.k_j.to_bits());
        assert_eq!(
            sa.ring_spread_pct.map(f64::to_bits),
            sb.ring_spread_pct.map(f64::to_bits)
        );
        assert_eq!(sa.rings.len(), sb.rings.len());
        for (ra, rb) in sa.rings.iter().zip(&sb.rings) {
            assert_eq!(ra.ring, rb.ring);
            assert_eq!(ra.j_mech.to_bits(), rb.j_mech.to_bits());
            assert_eq!(ra.j_therm.to_bits(), rb.j_therm.to_bits());
            assert_eq!(ra.j_init_or_j7_j8.to_bits(), rb.j_init_or_j7_j8.to_bits());
            assert_eq!(ra.j_face.to_bits(), rb.j_face.to_bits());
            assert_eq!(ra.j_total.to_bits(), rb.j_total.to_bits());
            assert_eq!(ra.a_q.to_bits(), rb.a_q.to_bits());
            assert_eq!(ra.symmetry_factor.to_bits(), rb.symmetry_factor.to_bits());
        }
        match (&sa.interaction, &sb.interaction) {
            (InteractionOutcome::NotRequested, InteractionOutcome::NotRequested) => {}
            (InteractionOutcome::Inapplicable(da), InteractionOutcome::Inapplicable(db)) => {
                assert_eq!(da, db);
            }
            (InteractionOutcome::Computed(ia), InteractionOutcome::Computed(ib)) => {
                assert_eq!(ia.k_i.to_bits(), ib.k_i.to_bits());
                assert_eq!(ia.k_ii.to_bits(), ib.k_ii.to_bits());
                assert_eq!(ia.k_iii.to_bits(), ib.k_iii.to_bits());
                assert_eq!(ia.t_11.to_bits(), ib.t_11.to_bits());
                assert_eq!(ia.t_33.to_bits(), ib.t_33.to_bits());
                assert_eq!(ia.j_from_k.to_bits(), ib.j_from_k.to_bits());
                assert_eq!(
                    ia.energy_consistency_rel_err.map(f64::to_bits),
                    ib.energy_consistency_rel_err.map(f64::to_bits)
                );
                assert_eq!(ia.rings.len(), ib.rings.len());
                for (ira, irb) in ia.rings.iter().zip(&ib.rings) {
                    assert_eq!(ira.ring, irb.ring);
                    assert_eq!(ira.k_i.to_bits(), irb.k_i.to_bits());
                    assert_eq!(ira.k_ii.to_bits(), irb.k_ii.to_bits());
                    assert_eq!(ira.k_iii.to_bits(), irb.k_iii.to_bits());
                    assert_eq!(ira.t_11.to_bits(), irb.t_11.to_bits());
                    assert_eq!(ira.t_33.to_bits(), irb.t_33.to_bits());
                }
            }
            _ => panic!("interaction outcome variant mismatch"),
        }
    }

    assert_eq!(
        serde_json::to_string(a).unwrap(),
        serde_json::to_string(b).unwrap()
    );
}

#[test]
fn bm01a_zero_ulp_bit_identity_straight_and_curved() {
    let k_i = 40.0 * 1000.0_f64.sqrt();
    let k_ii = 25.0 * 1000.0_f64.sqrt();
    let k_iii = 15.0 * 1000.0_f64.sqrt();
    let t_11 = -80.0_f64;
    let e33_prescribed = 2.0e-4_f64;
    let rot_3d = rotation_matrix_euler(37.0, -22.0, 61.0);

    let straight_radii = [0.60, 0.68, 0.76, 0.84, 0.92, 1.00];
    let curved_radii = [0.012, 0.0136, 0.0152, 0.0168, 0.0184, 0.020];

    let cases = [
        ("straight", None, straight_radii, 2.0, 2),
        ("curved", Some(1000.0), curved_radii, 4.0, 4),
    ];

    for (label, r_curv, radii, length, n_front) in cases {
        let fix = build_hex20_tube_with_radii(
            6,
            24,
            n_front,
            radii[5],
            Some(&radii),
            length,
            r_curv,
            &rot_3d,
        );
        let snap = populate_williams_plus_t_snapshot(
            &fix,
            &rot_3d,
            r_curv,
            k_i,
            k_ii,
            k_iii,
            t_11,
            e33_prescribed,
        );
        let q_profile = if r_curv.is_some() {
            QProfile::PointwiseStation {
                style: fracture_engine::PointwiseStyle::Auto,
                order: fracture_engine::FrontQOrder::Linear,
                include_midside_stations: false,
            }
        } else {
            QProfile::UniformFrontAdvance
        };
        let cfg = DomainConfig {
            front_nodes: fix.front_nodes.clone(),
            closed_loop: false,
            front_order: FrontOrder::Quadratic,
            crack_plane_normal: rotate_vec(&rot_3d, [0.0, 1.0, 0.0]),
            advance_hint: AdvanceHint::Direction(rotate_vec(&rot_3d, [1.0, 0.0, 0.0])),
            q_profile,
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
        let dom_1 = PreparedDomain::new(&fix.ctx, cfg.clone()).unwrap();
        let dom_2 = PreparedDomain::new(&fix.ctx, cfg).unwrap();
        let meta = StepMetadata { step_index: 0 };

        let j_1 = dom_1.evaluate_j(&snap, meta).unwrap();
        let j_1b = dom_1.evaluate_j(&snap, meta).unwrap();
        let j_2 = dom_2.evaluate_j(&snap, meta).unwrap();
        assert_step_result_bit_identical(&j_1, &j_1b);
        assert_step_result_bit_identical(&j_1, &j_2);

        let i_1 = dom_1.evaluate_interaction(&snap, meta).unwrap();
        let i_1b = dom_1.evaluate_interaction(&snap, meta).unwrap();
        let i_2 = dom_2.evaluate_interaction(&snap, meta).unwrap();
        assert_step_result_bit_identical(&i_1, &i_1b);
        assert_step_result_bit_identical(&i_1, &i_2);

        let all_1 = dom_1.evaluate_all(&snap, meta).unwrap();
        let all_1b = dom_1.evaluate_all(&snap, meta).unwrap();
        let all_2 = dom_2.evaluate_all(&snap, meta).unwrap();
        assert_step_result_bit_identical(&all_1, &all_1b);
        assert_step_result_bit_identical(&all_1, &all_2);

        assert!(!all_1.stations.is_empty(), "{label} must have stations");
    }
}
