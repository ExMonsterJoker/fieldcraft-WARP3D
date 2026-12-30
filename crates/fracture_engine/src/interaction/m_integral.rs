//! Two-state mechanical interaction volume and surface integral (`dielem_b.f`).

use std::collections::{BTreeMap, BTreeSet};

use fem::dense::inverse3;
use fem::shape::{hex8, hex20};
use model::ElementKind;

use crate::domain::q_field::{FrontQOrder, element_q_values};
use crate::domain::rings::RingPlan;
use crate::error::{FractureError, Result};
use crate::frame::curvature::{CurvatureFit, rotate_mat3_to_moving_triad};
use crate::frame::front::CrackFront;
use crate::frame::triad::LocalTriad;
use crate::interaction::aux_fields::{ALL_AUX_MODES, AuxFieldPoint, eval_aux_field};
use crate::interaction::face_i::evaluate_interaction_face_bar;
use crate::interaction::polar::{PolarPoint, chord_polar_coords, is_straight_chord_front, polar_coords};
use crate::result::PlaneConstraint;
use crate::snapshot::context::{DomainSubsetCache, ElementEntry, FractureContext};

/// Unnormalized per-source interaction integrals `[ModeI, ModeII, ModeIII, TStress]`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InteractionBarTerms {
    pub i_mech_bar: [f64; 4],
    pub i_therm_bar: [f64; 4],
    pub i_init_bar: [f64; 4],
    pub i_face_bar: [f64; 4],
}

fn collect_nodal_voigt6(nodes: &[u32], map: Option<&BTreeMap<u32, [f64; 6]>>, field_name: &str) -> Result<Option<Vec<[f64; 6]>>> {
    let Some(map) = map else {
        return Ok(None);
    };
    let mut v = Vec::with_capacity(nodes.len());
    for &n in nodes {
        v.push(map.get(&n).copied().ok_or_else(|| FractureError::InvalidInput(format!("missing nodal {field_name} for node {n}")))?);
    }
    Ok(Some(v))
}

fn eval_deps_tilde(eps_nodes: &[[f64; 6]], dn_dx_tilde1: &[f64], triad: &LocalTriad, c_phi: f64, s_phi: f64) -> [[f64; 3]; 3] {
    let mut deps_glob = [0.0_f64; 6];
    for (a, &d1) in dn_dx_tilde1.iter().enumerate() {
        for c in 0..6 {
            deps_glob[c] += d1 * eps_nodes[a][c];
        }
    }
    // Halve engineering shears (`[3..6] = 2 * e_ij`) before converting to a 3x3 tensor.
    deps_glob[3] *= 0.5;
    deps_glob[4] *= 0.5;
    deps_glob[5] *= 0.5;
    let deps_loc = triad.mat3_to_local(&fem::rotation::tensor(&deps_glob));
    rotate_mat3_to_moving_triad(deps_loc, c_phi, s_phi)
}

/// Integrate unnormalized mechanical and thermoelastic/eigenstrain interaction integrals
/// for `[ModeI, ModeII, ModeIII, TStress]` over `ring_plan.elements` plus crack-face tractions.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_interaction_bar(
    ctx: &FractureContext,
    cache: &DomainSubsetCache,
    triad: &LocalTriad,
    front: &CrackFront,
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
    ring_plan: &RingPlan,
    ring1_elements: &BTreeSet<u32>,
    front_q_order: FrontQOrder,
    young: f64,
    poisson: f64,
    plane_constraint: PlaneConstraint,
    crack_faces_by_elem: &BTreeMap<u32, Vec<usize>>,
    nodal_eps_thermal: Option<&BTreeMap<u32, [f64; 6]>>,
    nodal_eps_initial: Option<&BTreeMap<u32, [f64; 6]>>,
) -> Result<InteractionBarTerms> {
    let mut i_mech_bar = [0.0_f64; 4];
    let mut i_therm_bar = [0.0_f64; 4];
    let mut i_init_bar = [0.0_f64; 4];
    let has_vol_q_terms = nodal_eps_thermal.is_some() || nodal_eps_initial.is_some();
    let use_chord_front = is_straight_chord_front(curvature, front_local_segments);

    for &elem_label in &ring_plan.elements {
        let entry =
            ctx.elements.get(&elem_label).ok_or_else(|| FractureError::InvalidInput(format!("ring plan references missing element {elem_label}")))?;
        let gp_slice = cache
            .gauss_points(elem_label)
            .ok_or_else(|| FractureError::InvalidInput(format!("cache missing Gauss points for element {elem_label}")))?;

        let (xyz_local, u_local) = collect_element_local_data(ctx, cache, triad, entry)?;

        let is_ring1 = ring1_elements.contains(&elem_label);
        let q_elem = element_q_values(entry, &xyz_local, ring_plan, front, is_ring1, front_q_order);

        if element_q_is_skippable(&q_elem, has_vol_q_terms, curvature) {
            continue;
        }
        let mapped_front_edge = if is_ring1 { detect_mapped_front_edge(entry, &xyz_local, front) } else { None };

        let elem_eps_th = collect_nodal_voigt6(&entry.nodes, nodal_eps_thermal, "eps_thermal")?;
        let elem_eps_init = collect_nodal_voigt6(&entry.nodes, nodal_eps_initial, "eps_initial")?;

        let rule_pts = entry.rule.points();
        for (pt, gp) in rule_pts.iter().zip(gp_slice.iter()) {
            let shape = match entry.kind {
                ElementKind::Hex8 => hex8(pt.xi),
                ElementKind::Hex20 => hex20(pt.xi),
                other => {
                    return Err(FractureError::InvalidInput(format!("unsupported element kind {other:?}")));
                }
            };

            let (xyz_gp_local, q_gp) = interpolate_gp_position(shape.values(), &xyz_local, &q_elem);
            let (jac_inv, det_j) = gp_jacobian(&xyz_local, shape.derivatives(), elem_label)?;
            let (grad_u, dq_dx, dn_dx0_vec, dn_dx2_vec) = grad_u_and_dq(shape.derivatives(), &jac_inv, &u_local, &q_elem, has_vol_q_terms);

            let sig = triad.voigt_stress_to_local_mat3(&gp.sigma);
            let polar = if let Some(ref edge) = mapped_front_edge {
                mapped_edge_polar(xyz_gp_local, edge.eval(pt.xi), curvature, front_local_segments, elem_label)?
            } else if use_chord_front {
                chord_polar_coords(xyz_gp_local, curvature, front_local_segments)?
            } else {
                polar_coords(xyz_gp_local, curvature, front_local_segments)?
            };
            let (s_phi, c_phi) = polar.phi.sin_cos();
            let dq_tilde = [c_phi * dq_dx[0] + s_phi * dq_dx[2], dq_dx[1], -s_phi * dq_dx[0] + c_phi * dq_dx[2]];
            let sig_tilde = rotate_mat3_to_moving_triad(sig, c_phi, s_phi);
            let grad_u_tilde = rotate_mat3_to_moving_triad(grad_u, c_phi, s_phi);

            let kappa_over_h3 = kappa_over_h3_value(&polar, elem_label)?;

            let sig_tilde_dq = [
                sig_tilde[0][0] * dq_tilde[0] + sig_tilde[0][1] * dq_tilde[1] + sig_tilde[0][2] * dq_tilde[2],
                sig_tilde[1][0] * dq_tilde[0] + sig_tilde[1][1] * dq_tilde[1] + sig_tilde[1][2] * dq_tilde[2],
                sig_tilde[2][0] * dq_tilde[0] + sig_tilde[2][1] * dq_tilde[1] + sig_tilde[2][2] * dq_tilde[2],
            ];
            let w = pt.weight * det_j;
            let (deps_th_tilde, deps_init_tilde) =
                deps_tilde_pair(elem_eps_th.as_deref(), elem_eps_init.as_deref(), triad, &dn_dx0_vec, &dn_dx2_vec, c_phi, s_phi);

            for mode in ALL_AUX_MODES {
                let aux = eval_aux_field(mode, polar.r, polar.theta, young, poisson, plane_constraint);
                accumulate_mode_contributions(
                    &mut i_mech_bar,
                    &mut i_therm_bar,
                    &mut i_init_bar,
                    mode as usize,
                    &aux,
                    &sig_tilde,
                    &grad_u_tilde,
                    &dq_tilde,
                    &sig_tilde_dq,
                    kappa_over_h3,
                    q_gp,
                    w,
                    deps_th_tilde,
                    deps_init_tilde,
                );
            }
        }
    }

    let i_face_bar = if crack_faces_by_elem.is_empty() {
        [0.0; 4]
    } else {
        evaluate_interaction_face_bar(
            ctx,
            cache,
            triad,
            front,
            curvature,
            front_local_segments,
            ring_plan,
            ring1_elements,
            front_q_order,
            young,
            poisson,
            plane_constraint,
            crack_faces_by_elem,
        )?
    };

    Ok(InteractionBarTerms { i_mech_bar, i_therm_bar, i_init_bar, i_face_bar })
}

struct MappedFrontEdge {
    axis: usize,
    flip: bool,
    p0: [f64; 3],
    p1: [f64; 3],
    p_mid: Option<[f64; 3]>,
}

impl MappedFrontEdge {
    fn eval(&self, xi: [f64; 3]) -> [f64; 3] {
        let t = if self.flip { -xi[self.axis] } else { xi[self.axis] };
        if let Some(pm) = self.p_mid {
            let n0 = -0.5 * t * (1.0 - t);
            let n1 = 0.5 * t * (1.0 + t);
            let n2 = 1.0 - t * t;
            [
                n0 * self.p0[0] + n1 * self.p1[0] + n2 * pm[0],
                n0 * self.p0[1] + n1 * self.p1[1] + n2 * pm[1],
                n0 * self.p0[2] + n1 * self.p1[2] + n2 * pm[2],
            ]
        } else {
            let n0 = 0.5 * (1.0 - t);
            let n1 = 0.5 * (1.0 + t);
            [n0 * self.p0[0] + n1 * self.p1[0], n0 * self.p0[1] + n1 * self.p1[1], n0 * self.p0[2] + n1 * self.p1[2]]
        }
    }
}

/// Detects the non-degenerate mapped crack-front edge on a Ring-1 element so volume `m_integral`
/// measures `r_eff` from the same mapped front edge as `face_i`, eliminating chord-sagitta
/// mismatch on `CollapsedQuarterPoint` wedges.
fn detect_mapped_front_edge(entry: &ElementEntry, xyz_local: &[[f64; 3]], front: &CrackFront) -> Option<MappedFrontEdge> {
    if !matches!(entry.kind, ElementKind::Hex8 | ElementKind::Hex20) {
        return None;
    }
    for edge in entry.kind.edges() {
        let (a, b, mid_opt) = match **edge {
            [a, b] => (a, b, None),
            [a, b, m] => (a, b, Some(m)),
            _ => continue,
        };
        let (Some(&na), Some(&nb)) = (entry.nodes.get(a), entry.nodes.get(b)) else { continue };
        if !front.all_front_nodes.contains(&na) || !front.all_front_nodes.contains(&nb) {
            continue;
        }
        if let Some(m) = mid_opt
            && !entry.nodes.get(m).is_some_and(|nm| front.all_front_nodes.contains(nm))
        {
            continue;
        }
        let (Some(&p0), Some(&p1)) = (xyz_local.get(a), xyz_local.get(b)) else { continue };
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let dz = p1[2] - p0[2];
        if dx * dx + dy * dy + dz * dz <= 1.0e-24 {
            continue;
        }
        let (Some(ca), Some(cb)) = (fem::shape::HEX_CORNERS.get(a), fem::shape::HEX_CORNERS.get(b)) else { continue };
        let axis = (0..3).find(|&k| (ca[k] - cb[k]).abs() > 1.0)?;
        let flip = ca[axis] > 0.0;
        let p_mid = mid_opt.and_then(|m| xyz_local.get(m).copied());
        return Some(MappedFrontEdge { axis, flip, p0, p1, p_mid });
    }
    None
}

fn mapped_edge_polar(
    xyz_gp_local: [f64; 3],
    xyz_front_l: [f64; 3],
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
    elem_label: u32,
) -> Result<PolarPoint> {
    let (_, phi, kappa_local) = curvature.project_local(xyz_gp_local, front_local_segments);
    let (s_phi, c_phi) = phi.sin_cos();
    let d = fem::frame::sub(xyz_gp_local, xyz_front_l);
    let x_eff = c_phi * d[0] + s_phi * d[2];
    let r_eff = x_eff.hypot(d[1]);
    if !r_eff.is_finite() || r_eff <= 1.0e-15 {
        return Err(FractureError::DegenerateFront(format!("singular front-edge radial distance r_eff={r_eff:.3e} in element {elem_label}")));
    }
    Ok(PolarPoint { r: r_eff, theta: d[1].atan2(x_eff), x_signed: x_eff, y_local: d[1], phi, kappa_local })
}

type LocalElementData = (Vec<[f64; 3]>, Vec<[f64; 3]>);
type DepsTildePair = (Option<[[f64; 3]; 3]>, Option<[[f64; 3]; 3]>);

fn collect_element_local_data(
    ctx: &FractureContext,
    cache: &DomainSubsetCache,
    triad: &LocalTriad,
    entry: &ElementEntry,
) -> Result<LocalElementData> {
    let n_nodes = entry.nodes.len();
    let mut xyz_local = Vec::with_capacity(n_nodes);
    let mut u_local = Vec::with_capacity(n_nodes);
    for &n in &entry.nodes {
        xyz_local.push(triad.point_to_local(ctx.node_coords(n)?));
        let u_g = cache.displacement(n).ok_or_else(|| FractureError::InvalidInput(format!("cache missing displacement for node {n}")))?;
        u_local.push(triad.vector_to_local(u_g));
    }
    Ok((xyz_local, u_local))
}

fn element_q_is_skippable(q_elem: &[f64], has_vol_q_terms: bool, curvature: &CurvatureFit) -> bool {
    let q_min = q_elem.iter().copied().fold(f64::INFINITY, f64::min);
    let q_max = q_elem.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let q_is_zero = q_max.abs() <= 1e-15 && q_min.abs() <= 1e-15;
    q_is_zero || (!has_vol_q_terms && (q_max - q_min).abs() <= 1e-15 && matches!(curvature, CurvatureFit::Straight))
}

fn interpolate_gp_position(values: &[f64], xyz_local: &[[f64; 3]], q_elem: &[f64]) -> ([f64; 3], f64) {
    let mut xyz_gp_local = [0.0_f64; 3];
    let mut q_gp = 0.0_f64;
    for (a, &ni) in values.iter().enumerate() {
        xyz_gp_local[0] += ni * xyz_local[a][0];
        xyz_gp_local[1] += ni * xyz_local[a][1];
        xyz_gp_local[2] += ni * xyz_local[a][2];
        q_gp += ni * q_elem[a];
    }
    (xyz_gp_local, q_gp)
}

fn gp_jacobian(xyz_local: &[[f64; 3]], derivatives: &[[f64; 3]], elem_label: u32) -> Result<([[f64; 3]; 3], f64)> {
    let mut jac = [[0.0_f64; 3]; 3];
    for (a, &dn) in derivatives.iter().enumerate() {
        for k in 0..3 {
            for m in 0..3 {
                jac[k][m] += xyz_local[a][k] * dn[m];
            }
        }
    }
    let Some((jac_inv, det_j)) = inverse3(&jac) else {
        return Err(FractureError::SnapshotError(fem::Error::Degenerate(format!("singular Jacobian in element {elem_label}"))));
    };
    if !det_j.is_finite() || det_j <= 0.0 || jac_inv.iter().flatten().any(|v| !v.is_finite()) {
        return Err(FractureError::SnapshotError(fem::Error::Degenerate(format!(
            "non-positive or non-finite det(J)={det_j:.3e} in element {elem_label}"
        ))));
    }
    Ok((jac_inv, det_j))
}

fn grad_u_and_dq(
    derivatives: &[[f64; 3]],
    jac_inv: &[[f64; 3]; 3],
    u_local: &[[f64; 3]],
    q_elem: &[f64],
    has_vol_q_terms: bool,
) -> ([[f64; 3]; 3], [f64; 3], Vec<f64>, Vec<f64>) {
    let n_nodes = derivatives.len();
    let mut grad_u = [[0.0_f64; 3]; 3];
    let mut dq_dx = [0.0_f64; 3];
    let mut dn_dx0_vec = Vec::with_capacity(if has_vol_q_terms { n_nodes } else { 0 });
    let mut dn_dx2_vec = Vec::with_capacity(if has_vol_q_terms { n_nodes } else { 0 });
    for (a, &dn) in derivatives.iter().enumerate() {
        let dn_dx = [
            dn[0] * jac_inv[0][0] + dn[1] * jac_inv[1][0] + dn[2] * jac_inv[2][0],
            dn[0] * jac_inv[0][1] + dn[1] * jac_inv[1][1] + dn[2] * jac_inv[2][1],
            dn[0] * jac_inv[0][2] + dn[1] * jac_inv[1][2] + dn[2] * jac_inv[2][2],
        ];

        for i in 0..3 {
            for k in 0..3 {
                grad_u[i][k] += dn_dx[k] * u_local[a][i];
            }
        }

        dq_dx[0] += dn_dx[0] * q_elem[a];
        dq_dx[1] += dn_dx[1] * q_elem[a];
        dq_dx[2] += dn_dx[2] * q_elem[a];
        if has_vol_q_terms {
            dn_dx0_vec.push(dn_dx[0]);
            dn_dx2_vec.push(dn_dx[2]);
        }
    }
    (grad_u, dq_dx, dn_dx0_vec, dn_dx2_vec)
}

fn kappa_over_h3_value(polar: &PolarPoint, elem_label: u32) -> Result<f64> {
    if polar.kappa_local == 0.0 {
        return Ok(0.0);
    }
    let h3 = 1.0 + polar.kappa_local * polar.x_signed;
    if !h3.is_finite() || h3 <= 1.0e-12 {
        return Err(FractureError::DegenerateFront(format!(
            "degenerate curvilinear metric h3={h3:.3e} (kappa={:.3e}, x_signed={:.3e}) in element {elem_label}",
            polar.kappa_local, polar.x_signed
        )));
    }
    Ok(polar.kappa_local / h3)
}

fn deps_tilde_pair(
    elem_eps_th: Option<&[[f64; 6]]>,
    elem_eps_init: Option<&[[f64; 6]]>,
    triad: &LocalTriad,
    dn_dx0_vec: &[f64],
    dn_dx2_vec: &[f64],
    c_phi: f64,
    s_phi: f64,
) -> DepsTildePair {
    if elem_eps_th.is_none() && elem_eps_init.is_none() {
        return (None, None);
    }
    let dn_dx_tilde1: Vec<f64> = dn_dx0_vec.iter().zip(dn_dx2_vec).map(|(&d0, &d2)| c_phi * d0 + s_phi * d2).collect();
    (
        elem_eps_th.map(|e| eval_deps_tilde(e, &dn_dx_tilde1, triad, c_phi, s_phi)),
        elem_eps_init.map(|e| eval_deps_tilde(e, &dn_dx_tilde1, triad, c_phi, s_phi)),
    )
}

#[allow(clippy::too_many_arguments)]
fn accumulate_mode_contributions(
    i_mech_bar: &mut [f64; 4],
    i_therm_bar: &mut [f64; 4],
    i_init_bar: &mut [f64; 4],
    mode_idx: usize,
    aux: &AuxFieldPoint,
    sig_tilde: &[[f64; 3]; 3],
    grad_u_tilde: &[[f64; 3]; 3],
    dq_tilde: &[f64; 3],
    sig_tilde_dq: &[f64; 3],
    kappa_over_h3: f64,
    q_gp: f64,
    w: f64,
    deps_th_tilde: Option<[[f64; 3]; 3]>,
    deps_init_tilde: Option<[[f64; 3]; 3]>,
) {
    let term1 = sig_tilde_dq[0] * aux.du_dx1[0] + sig_tilde_dq[1] * aux.du_dx1[1] + sig_tilde_dq[2] * aux.du_dx1[2];
    let mut term2 = 0.0_f64;
    let mut sig_dot_eps_aux = 0.0_f64;
    for j in 0..3 {
        let aux_dq_j = aux.stress[j][0] * dq_tilde[0] + aux.stress[j][1] * dq_tilde[1] + aux.stress[j][2] * dq_tilde[2];
        term2 += aux_dq_j * grad_u_tilde[j][0];
        for (&s, &e) in sig_tilde[j].iter().zip(aux.strain[j].iter()) {
            sig_dot_eps_aux += s * e;
        }
    }
    let term3 = -sig_dot_eps_aux * dq_tilde[0];
    let term_extra = if kappa_over_h3 == 0.0 {
        0.0
    } else {
        let compat = sig_tilde[2][2] * aux.du_dx1[0] - sig_tilde[0][2] * aux.du_dx1[2];
        let l33_rem =
            aux.stress[0][2] * grad_u_tilde[0][2] + aux.stress[1][2] * grad_u_tilde[1][2] + aux.stress[2][2] * grad_u_tilde[2][2] - sig_dot_eps_aux;
        let div_sig_aux = (aux.stress[0][0] - aux.stress[2][2]) * grad_u_tilde[0][0]
            + aux.stress[0][1] * grad_u_tilde[1][0]
            + 2.0 * aux.stress[0][2] * grad_u_tilde[2][0];
        kappa_over_h3 * q_gp * (compat + l33_rem + div_sig_aux)
    };
    i_mech_bar[mode_idx] += (term1 + term2 + term3 + term_extra) * w;

    if let Some(deps) = deps_th_tilde {
        let mut aux_dot_deps = 0.0_f64;
        for (aux_row, deps_row) in aux.stress.iter().zip(deps.iter()) {
            for (&s, &d) in aux_row.iter().zip(deps_row.iter()) {
                aux_dot_deps += s * d;
            }
        }
        i_therm_bar[mode_idx] += aux_dot_deps * q_gp * w;
    }
    if let Some(deps) = deps_init_tilde {
        let mut aux_dot_deps = 0.0_f64;
        for (aux_row, deps_row) in aux.stress.iter().zip(deps.iter()) {
            for (&s, &d) in aux_row.iter().zip(deps_row.iter()) {
                aux_dot_deps += s * d;
            }
        }
        i_init_bar[mode_idx] += aux_dot_deps * q_gp * w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gp_jacobian_rejects_nan_and_inverted_element() {
        let shape = hex8([0.0, 0.0, 0.0]);
        let mut xyz_nan =
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]];
        xyz_nan[2][1] = f64::NAN;
        assert!(matches!(gp_jacobian(&xyz_nan, shape.derivatives(), 1), Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))));

        let xyz_inv =
            [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(gp_jacobian(&xyz_inv, shape.derivatives(), 1), Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))));
    }
}
