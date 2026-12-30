//! Reusable straight and curved Hex20 analytical Williams crack-tube builders
//! shared between `bm01a_code_verif.rs` and `invariants_audit.rs`.

use std::collections::BTreeMap;

use fem::quadrature::Rule;
use fem::shape::hex20;
use fem::snapshot::GaussPointData;
use fracture_engine::{AnalyticalSnapshot, ElementEntry, FractureContext};
use model::ElementKind;

pub const TUBE_E: f64 = 200_000.0;
pub const TUBE_NU: f64 = 0.3;

#[derive(Clone)]
pub struct TubeFixture {
    pub ctx: FractureContext,
    pub front_nodes: Vec<u32>,
    pub node_r_theta: BTreeMap<u32, (f64, f64)>,
}

/// Evaluate exact 3D plane-strain Williams Mode I + II + III displacement and stress
/// in local crack-front coordinates `(r, theta)` for `(K_I, K_II, K_III)`.
///
/// Units: `K` in `MPa*sqrt(mm)` (so `J` is in `MPa*mm = N/mm`), `E` in `MPa`.
pub fn williams_local(r: f64, theta: f64, k_i: f64, k_ii: f64, k_iii: f64) -> ([f64; 3], [f64; 6], f64) {
    let mu = TUBE_E / (2.0 * (1.0 + TUBE_NU));
    let kappa = 3.0 - 4.0 * TUBE_NU; // plane strain
    let sqrt_2pi_r = (2.0 * std::f64::consts::PI * r).sqrt();
    let sqrt_r_2pi = (r / (2.0 * std::f64::consts::PI)).sqrt();

    let (_st, _ct) = theta.sin_cos();
    let (st2, ct2) = (0.5 * theta).sin_cos();
    let (s32, c32) = (1.5 * theta).sin_cos();

    // Displacements
    let u1 = (sqrt_r_2pi / (2.0 * mu)) * (k_i * ct2 * (kappa - 1.0 + 2.0 * st2 * st2) + k_ii * st2 * (kappa + 1.0 + 2.0 * ct2 * ct2));
    let u2 = (sqrt_r_2pi / (2.0 * mu)) * (k_i * st2 * (kappa + 1.0 - 2.0 * ct2 * ct2) - k_ii * ct2 * (kappa - 1.0 - 2.0 * st2 * st2));
    let u3 = (2.0 * k_iii / mu) * sqrt_r_2pi * st2;

    // Stresses
    let s11 = (k_i / sqrt_2pi_r) * ct2 * (1.0 - st2 * s32) - (k_ii / sqrt_2pi_r) * st2 * (2.0 + ct2 * c32);
    let s22 = (k_i / sqrt_2pi_r) * ct2 * (1.0 + st2 * s32) + (k_ii / sqrt_2pi_r) * st2 * ct2 * c32;
    let s12 = (k_i / sqrt_2pi_r) * ct2 * st2 * c32 + (k_ii / sqrt_2pi_r) * ct2 * (1.0 - st2 * s32);
    let s13 = -(k_iii / sqrt_2pi_r) * st2;
    let s23 = (k_iii / sqrt_2pi_r) * ct2;
    let s33 = TUBE_NU * (s11 + s22);

    // Plane-strain elastic strain energy density W_e,0 = 1/2 * sigma : eps
    let eps11 = (1.0 / TUBE_E) * (s11 - TUBE_NU * (s22 + s33));
    let eps22 = (1.0 / TUBE_E) * (s22 - TUBE_NU * (s11 + s33));
    let eps33 = 0.0;
    let gam12 = s12 / mu;
    let gam13 = s13 / mu;
    let gam23 = s23 / mu;
    let w_e0 = 0.5 * (s11 * eps11 + s22 * eps22 + s33 * eps33 + s12 * gam12 + s13 * gam13 + s23 * gam23);

    // Canonical Voigt: (xx, yy, zz, xy, xz, yz)
    ([u1, u2, u3], [s11, s22, s33, s12, s13, s23], w_e0)
}

pub fn exact_j_from_k(k_i: f64, k_ii: f64, k_iii: f64) -> f64 {
    let e_prime = TUBE_E / (1.0 - TUBE_NU * TUBE_NU);
    let mu = TUBE_E / (2.0 * (1.0 + TUBE_NU));
    (k_i * k_i + k_ii * k_ii) / e_prime + (k_iii * k_iii) / (2.0 * mu)
}

/// Build a 6-ring (5 evaluation + 1 halo) Hex20 crack tube, either straight or toroidal
/// (`radius_curv = Some(R)`). Distinct top/bottom crack-face nodes at `theta = +pi` / `-pi`.
pub fn build_hex20_tube(
    n_rings: usize,
    n_theta: usize,
    n_z_segs: usize,
    r_outer: f64,
    z_len: f64,
    radius_curv: Option<f64>,
    rot: &[[f64; 3]; 3],
) -> TubeFixture {
    build_hex20_tube_with_radii(n_rings, n_theta, n_z_segs, r_outer, None, z_len, radius_curv, rot)
}

#[allow(clippy::too_many_arguments)]
pub fn build_hex20_tube_with_radii(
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
        fem::rotation::apply(rot, &local)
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
        let theta = -std::f64::consts::PI + 2.0 * std::f64::consts::PI * (it as f64) / ((2 * n_theta) as f64);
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
                ctx.elements
                    .insert(next_el, ElementEntry { kind: ElementKind::Hex20, nodes: conn, rule: Rule::Hex(3), young: TUBE_E, poisson: TUBE_NU });
                next_el += 1;
            }
        }
    }

    TubeFixture { ctx, front_nodes, node_r_theta }
}

pub fn populate_williams_snapshot(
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
            let u_unrot = [u_loc[0] * cp - u_loc[2] * sp, u_loc[1], u_loc[0] * sp + u_loc[2] * cp];
            fem::rotation::apply(rot, &u_unrot)
        } else {
            fem::rotation::apply(rot, &u_loc)
        };
        snap.insert_node_displacement(node_id, u_glob);
    }

    let r_inv = fem::rotation::transpose(rot);
    for (&elem_label, entry) in &fixture.ctx.elements {
        let elem_xyz: Vec<[f64; 3]> = entry.nodes.iter().map(|n| fixture.ctx.nodes[n]).collect();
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
            let sig_glob = fem::rotation::rotate(&r_gp_rot, &sig_loc);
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

#[allow(clippy::too_many_arguments)]
pub fn populate_williams_plus_t_snapshot(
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
    let mu = TUBE_E / (2.0 * (1.0 + TUBE_NU));
    let t_33 = TUBE_E * e33_prescribed + TUBE_NU * t_11;
    let eps_t11 = ((1.0 - TUBE_NU * TUBE_NU) / TUBE_E) * t_11 - TUBE_NU * e33_prescribed;
    let eps_t22 = (-TUBE_NU * (1.0 + TUBE_NU) / TUBE_E) * t_11 - TUBE_NU * e33_prescribed;
    let eps_t33 = e33_prescribed;

    // Align the constant T-stress field with the middle station's triad on curved tubes
    // so div(sigma^T) = 0 and eps^T = sym(grad u^T) hold identically everywhere.
    let phi_ref = if let Some(cap_r) = radius_curv {
        let mid_node = fixture.front_nodes[fixture.front_nodes.len() / 2];
        let mid_unrot = fem::rotation::apply(&fem::rotation::transpose(rot), &fixture.ctx.nodes[&mid_node]);
        mid_unrot[2].atan2(mid_unrot[0] + cap_r)
    } else {
        0.0
    };
    let (sp_ref, cp_ref) = phi_ref.sin_cos();
    let r_phi_ref = [[cp_ref, 0.0, -sp_ref], [0.0, 1.0, 0.0], [sp_ref, 0.0, cp_ref]];
    let r_t_glob = fem::rotation::mul(rot, &r_phi_ref);
    let r_t_inv = fem::rotation::transpose(&r_t_glob);
    let sig_t_glob = fem::rotation::rotate(&r_t_glob, &[t_11, 0.0, t_33, 0.0, 0.0, 0.0]);

    for (&node_id, &(r, theta)) in &fixture.node_r_theta {
        let (u_loc, _, _) = williams_local(r, theta, k_i, k_ii, k_iii);
        let xyz_glob = fixture.ctx.nodes[&node_id];
        let u_w_glob = if let Some(cap_r) = radius_curv {
            let xyz_unrot = fem::rotation::apply(&fem::rotation::transpose(rot), &xyz_glob);
            let phi = xyz_unrot[2].atan2(xyz_unrot[0] + cap_r);
            let (sp, cp) = phi.sin_cos();
            let u_unrot = [u_loc[0] * cp - u_loc[2] * sp, u_loc[1], u_loc[0] * sp + u_loc[2] * cp];
            fem::rotation::apply(rot, &u_unrot)
        } else {
            fem::rotation::apply(rot, &u_loc)
        };

        let xyz_t = fem::rotation::apply(&r_t_inv, &xyz_glob);
        let u_t_local = [eps_t11 * xyz_t[0], eps_t22 * xyz_t[1], eps_t33 * xyz_t[2]];
        let u_t_glob = fem::rotation::apply(&r_t_glob, &u_t_local);
        snap.insert_node_displacement(node_id, [u_w_glob[0] + u_t_glob[0], u_w_glob[1] + u_t_glob[1], u_w_glob[2] + u_t_glob[2]]);
    }

    let r_inv = fem::rotation::transpose(rot);
    for (&elem_label, entry) in &fixture.ctx.elements {
        let elem_xyz: Vec<[f64; 3]> = entry.nodes.iter().map(|n| fixture.ctx.nodes[n]).collect();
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
            let sig_w_glob = fem::rotation::rotate(&r_gp_rot, &sig_w_loc);
            let sig_tot_glob = [0, 1, 2, 3, 4, 5].map(|i| sig_w_glob[i] + sig_t_glob[i]);

            // Compute total elastic strain energy density W_e,0 = 0.5 * sigma : eps
            let [s11, s22, s33, s12, s13, s23] = sig_tot_glob;
            let w_e0 = 0.5
                * ((s11 * (s11 - TUBE_NU * (s22 + s33)) + s22 * (s22 - TUBE_NU * (s11 + s33)) + s33 * (s33 - TUBE_NU * (s11 + s22))) / TUBE_E
                    + 2.0 * (s12 * s12 + s13 * s13 + s23 * s23) / (2.0 * mu));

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
