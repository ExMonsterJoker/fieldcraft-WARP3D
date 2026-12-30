//! Crack-face surface `I`-integral quadrature with `L603` reordering and Duffy mapping (`dielem_c.f`).

use std::collections::{BTreeMap, BTreeSet};

use fem::frame::{cross, norm, sub};
use fem::quadrature::gauss_legendre;

use crate::domain::q_field::{FrontQOrder, element_q_values};
use crate::domain::rings::RingPlan;
use crate::error::{FractureError, Result};
use crate::frame::curvature::CurvatureFit;
use crate::frame::front::CrackFront;
use crate::frame::triad::LocalTriad;
use crate::interaction::aux_fields::{ALL_AUX_MODES, eval_aux_field};
use crate::interaction::polar::{PolarPoint, chord_polar_coords, is_straight_chord_front, polar_coords};
use crate::result::PlaneConstraint;
use crate::snapshot::context::{CrackFaceLoad, DomainSubsetCache, ElementEntry, FractureContext};
use crate::snapshot::quad_face_shape;

/// Reorder face local node indices (`L603` / `di_reorder_nodes`) so the edge closest
/// to the crack front lies on `eta = -1` (corners `0-1`), preserving face orientation.
pub fn reorder_face_nodes_l603(
    local_face: &[usize],
    xyz_local: &[[f64; 3]],
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
) -> Result<Vec<usize>> {
    if local_face.len() != 4 && local_face.len() != 8 {
        return Err(FractureError::InvalidInput(format!("quadrilateral face must have 4 or 8 nodes, got {}", local_face.len())));
    }

    let mut r = [0.0_f64; 4];
    for (i, &li) in local_face[..4].iter().enumerate() {
        let pt = xyz_local[li];
        r[i] = match polar_coords(pt, curvature, front_local_segments) {
            Ok(p) => p.r,
            Err(FractureError::DegenerateFront(_)) => 0.0,
            Err(e) => return Err(e),
        };
    }

    let mut best_pair = 0_usize;
    let mut best_sum = f64::INFINITY;
    for i in 0..4 {
        let sum = r[i] + r[(i + 1) % 4];
        if sum <= best_sum {
            best_sum = sum;
            best_pair = i;
        }
    }

    if best_pair == 0 {
        return Ok(local_face.to_vec());
    }

    let mut out = Vec::with_capacity(local_face.len());
    for i in 0..4 {
        out.push(local_face[(best_pair + i) % 4]);
    }
    if local_face.len() == 8 {
        for i in 0..4 {
            out.push(local_face[4 + ((best_pair + i) % 4)]);
        }
    }
    Ok(out)
}

/// Integrate unnormalized crack-face surface interaction integrals `I_face_bar`
/// for `[ModeI, ModeII, ModeIII, TStress]`.
///
/// For sharp/collapsed crack tips (`CollapsedQuarterPoint` and `CollapsedBluntingMidpoint`, where
/// both crack-face root edges `j = 0` and `j = n_t - 1` belong to `front.all_front_nodes`),
/// `is_front_face` computes the projected normal radial offset `r_eff` from the element's mapped
/// front edge `p(xi, -1)` so chord sagitta does not spoil `r^{-1/2} dr/deta` cancellation.
///
/// Note on `KeyholeRootRadius`: `fieldcraft_mesh::crack::block` adds only `j = 0` to
/// `<prefix>_front` and `frame::front` skips coincident-tip clustering for keyhole roots, so the
/// opposite face root is excluded from `all_front_nodes`; keyhole crack-face symmetry is tracked
/// separately.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_interaction_face_bar(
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
) -> Result<[f64; 4]> {
    let mut i_face_bar = [0.0_f64; 4];
    if crack_faces_by_elem.is_empty() {
        return Ok(i_face_bar);
    }

    let g4 = gauss_legendre(4);
    let load_factor = cache.load_factor();
    let sqrt_2 = 2.0_f64.sqrt();
    let use_chord_front = is_straight_chord_front(curvature, front_local_segments);

    for &elem_label in &ring_plan.elements {
        let Some(face_indices) = crack_faces_by_elem.get(&elem_label) else {
            continue;
        };
        let entry =
            ctx.elements.get(&elem_label).ok_or_else(|| FractureError::InvalidInput(format!("ring plan references missing element {elem_label}")))?;
        let (xyz_glob, xyz_local) = collect_face_element_coords(ctx, triad, entry)?;

        let is_ring1 = ring1_elements.contains(&elem_label);
        let q_elem = element_q_values(entry, &xyz_local, ring_plan, front, is_ring1, front_q_order);

        let n_nodes = entry.nodes.len();
        let ave_x2 = xyz_local.iter().map(|p| p[1]).sum::<f64>() / f64::from(u32::try_from(n_nodes).unwrap_or(u32::MAX));
        let on_top_face = ave_x2 >= 0.0;

        for &cf_idx in face_indices {
            let cf = &ctx.crack_faces[cf_idx];
            let scale = cf.schedule.evaluate(load_factor);
            if scale == 0.0 {
                continue;
            }

            let local_face = entry
                .kind
                .faces()
                .get(cf.face_idx)
                .ok_or_else(|| FractureError::InvalidInput(format!("face index {} out of range for element {elem_label}", cf.face_idx)))?;

            let reordered = reorder_face_nodes_l603(local_face, &xyz_local, curvature, front_local_segments)?;
            let q_face: Vec<f64> = reordered.iter().map(|&li| q_elem[li]).collect();
            if q_face.iter().all(|&qv| qv.abs() <= 1e-15) {
                continue;
            }

            let is_front_face =
                is_ring1 && front.all_front_nodes.contains(&entry.nodes[reordered[0]]) && front.all_front_nodes.contains(&entry.nodes[reordered[1]]);

            let qp_face = is_front_face && is_quarter_point_face(&xyz_local, &reordered);
            let apply_duffy = is_front_face && !qp_face;
            let face_xyz_g: Vec<[f64; 3]> = reordered.iter().map(|&li| xyz_glob[li]).collect();
            let face_xyz_l: Vec<[f64; 3]> = reordered.iter().map(|&li| xyz_local[li]).collect();

            for &(eta_g, w_eta) in g4 {
                let (eta, duffy_jac) = duffy_eta(eta_g, apply_duffy, sqrt_2);

                for &(xi, w_xi) in g4 {
                    let gp = face_gp_interpolation_i(&face_xyz_g, &face_xyz_l, reordered.len(), xi, eta, &q_face)?;
                    let (n_hat_g, area_jac) = face_outward_normal_i(triad, gp.t_xi_g, gp.t_eta_g, elem_label, cf.face_idx, ave_x2)?;
                    let (t_tilde, r, theta) = if is_front_face {
                        let xyz_front_l = front_edge_point_l(&face_xyz_l, xi)?;
                        front_face_traction_and_polar(
                            cf,
                            triad,
                            gp.xyz_g,
                            gp.xyz_l,
                            xyz_front_l,
                            n_hat_g,
                            scale,
                            on_top_face,
                            elem_label,
                            curvature,
                            front_local_segments,
                        )?
                    } else if use_chord_front {
                        let t_g = cf.traction.evaluate_traction(gp.xyz_g, n_hat_g).map(|c| c * scale);
                        let t_l = triad.vector_to_local(t_g);
                        let polar = chord_polar_coords(gp.xyz_l, curvature, front_local_segments)?;
                        let (s_phi, c_phi) = polar.phi.sin_cos();
                        let t_tilde = [c_phi * t_l[0] + s_phi * t_l[2], t_l[1], -s_phi * t_l[0] + c_phi * t_l[2]];
                        let theta = if on_top_face { polar.theta.abs() } else { -polar.theta.abs() };
                        (t_tilde, polar.r, theta)
                    } else {
                        let (t_tilde, polar) = traction_tilde(cf, triad, gp.xyz_g, gp.xyz_l, n_hat_g, scale, curvature, front_local_segments)?;
                        let theta = if on_top_face { polar.theta.abs() } else { -polar.theta.abs() };
                        (t_tilde, polar.r, theta)
                    };
                    validate_tangential_traction(cf, t_tilde, gp.gp_q)?;
                    let d_area = area_jac * w_xi * w_eta * duffy_jac;
                    accumulate_face_i_modes(&mut i_face_bar, t_tilde, r, theta, young, poisson, plane_constraint, gp.gp_q, d_area);
                }
            }
        }
    }

    Ok(i_face_bar)
}

type FaceElementCoords = (Vec<[f64; 3]>, Vec<[f64; 3]>);

fn collect_face_element_coords(ctx: &FractureContext, triad: &LocalTriad, entry: &ElementEntry) -> Result<FaceElementCoords> {
    let n_nodes = entry.nodes.len();
    let mut xyz_glob = Vec::with_capacity(n_nodes);
    let mut xyz_local = Vec::with_capacity(n_nodes);
    for &n in &entry.nodes {
        let p_g = ctx.node_coords(n)?;
        xyz_glob.push(p_g);
        xyz_local.push(triad.point_to_local(p_g));
    }
    Ok((xyz_glob, xyz_local))
}

fn is_quarter_point_face(xyz_local: &[[f64; 3]], reordered: &[usize]) -> bool {
    if reordered.len() != 8 {
        return false;
    }
    let d03 = norm(sub(xyz_local[reordered[3]], xyz_local[reordered[0]]));
    let d07 = norm(sub(xyz_local[reordered[7]], xyz_local[reordered[0]]));
    let d12 = norm(sub(xyz_local[reordered[2]], xyz_local[reordered[1]]));
    let d15 = norm(sub(xyz_local[reordered[5]], xyz_local[reordered[1]]));
    (d03 > 1e-15 && d07 / d03 < 0.4) || (d12 > 1e-15 && d15 / d12 < 0.4)
}

fn duffy_eta(eta_g: f64, apply_duffy: bool, sqrt_2: f64) -> (f64, f64) {
    if apply_duffy {
        let eta_shifted = (eta_g + 1.0) / sqrt_2;
        (eta_shifted * eta_shifted - 1.0, eta_shifted * sqrt_2)
    } else {
        (eta_g, 1.0)
    }
}

struct FaceIGp {
    xyz_g: [f64; 3],
    xyz_l: [f64; 3],
    t_xi_g: [f64; 3],
    t_eta_g: [f64; 3],
    gp_q: f64,
}

fn face_gp_interpolation_i(face_xyz_g: &[[f64; 3]], face_xyz_l: &[[f64; 3]], face_n: usize, xi: f64, eta: f64, q_face: &[f64]) -> Result<FaceIGp> {
    let (n_f, dxi_f, deta_f) = quad_face_shape(face_n, xi, eta)?;
    let mut xyz_g = [0.0_f64; 3];
    let mut xyz_l = [0.0_f64; 3];
    let mut t_xi_g = [0.0_f64; 3];
    let mut t_eta_g = [0.0_f64; 3];
    let mut gp_q = 0.0_f64;
    let p0 = face_xyz_g[0];
    for (i, ((&pg, &pl), (&ni, (&dxi_i, &deta_i)))) in face_xyz_g.iter().zip(face_xyz_l).zip(n_f.iter().zip(dxi_f.iter().zip(&deta_f))).enumerate() {
        gp_q += ni * q_face[i];
        for k in 0..3 {
            let dp = pg[k] - p0[k];
            xyz_g[k] += ni * pg[k];
            xyz_l[k] += ni * pl[k];
            t_xi_g[k] += dxi_i * dp;
            t_eta_g[k] += deta_i * dp;
        }
    }
    Ok(FaceIGp { xyz_g, xyz_l, t_xi_g, t_eta_g, gp_q })
}

fn face_outward_normal_i(
    triad: &LocalTriad,
    t_xi_g: [f64; 3],
    t_eta_g: [f64; 3],
    elem_label: u32,
    face_idx: usize,
    ave_x2: f64,
) -> Result<([f64; 3], f64)> {
    let cross_g = cross(t_xi_g, t_eta_g);
    let area_jac = norm(cross_g);
    if !area_jac.is_finite() || area_jac <= 0.0 {
        return Err(FractureError::InvalidInput(format!("degenerate crack-face Jacobian on element {elem_label} face {face_idx}")));
    }
    let n_hat_g = cross_g.map(|c| c / area_jac);
    let n_hat_l = triad.vector_to_local(n_hat_g);
    if n_hat_l[1].abs() < 1.0e-6 || (ave_x2.abs() > 1.0e-12 && ave_x2 * n_hat_l[1] >= 0.0) {
        return Err(FractureError::InvalidInput(format!(
            "inverted or non-crack-plane outward normal {n_hat_l:?} on element {elem_label} face {face_idx}"
        )));
    }
    Ok((n_hat_g, area_jac))
}

fn front_edge_point_l(face_xyz_l: &[[f64; 3]], xi: f64) -> Result<[f64; 3]> {
    match face_xyz_l {
        [p0, p1, _, _] => {
            let n0 = 0.5 * (1.0 - xi);
            let n1 = 0.5 * (1.0 + xi);
            Ok([n0 * p0[0] + n1 * p1[0], n0 * p0[1] + n1 * p1[1], n0 * p0[2] + n1 * p1[2]])
        }
        [p0, p1, _, _, p4, _, _, _] => {
            let n0 = -0.5 * xi * (1.0 - xi);
            let n1 = 0.5 * xi * (1.0 + xi);
            let n4 = 1.0 - xi * xi;
            Ok([n0 * p0[0] + n1 * p1[0] + n4 * p4[0], n0 * p0[1] + n1 * p1[1] + n4 * p4[1], n0 * p0[2] + n1 * p1[2] + n4 * p4[2]])
        }
        _ => Err(FractureError::InvalidInput(format!("quadrilateral face must have 4 or 8 nodes, got {}", face_xyz_l.len()))),
    }
}

#[allow(clippy::too_many_arguments)]
fn front_face_traction_and_polar(
    cf: &CrackFaceLoad,
    triad: &LocalTriad,
    xyz_g: [f64; 3],
    xyz_l: [f64; 3],
    xyz_front_l: [f64; 3],
    n_hat_g: [f64; 3],
    scale: f64,
    on_top_face: bool,
    elem_label: u32,
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
) -> Result<([f64; 3], f64, f64)> {
    let t_g = cf.traction.evaluate_traction(xyz_g, n_hat_g).map(|c| c * scale);
    if t_g.iter().any(|c| !c.is_finite()) {
        return Err(FractureError::InvalidInput(format!(
            "non-finite crack-face traction evaluated on element {} face {}",
            cf.elem_label, cf.face_idx
        )));
    }
    let t_l = triad.vector_to_local(t_g);
    let (_, phi, _) = curvature.project_local(xyz_l, front_local_segments);
    let (s_phi, c_phi) = phi.sin_cos();
    let t_tilde = [c_phi * t_l[0] + s_phi * t_l[2], t_l[1], -s_phi * t_l[0] + c_phi * t_l[2]];
    if t_tilde.iter().any(|c| !c.is_finite()) {
        return Err(FractureError::InvalidInput(format!(
            "non-finite crack-face traction evaluated on element {} face {}",
            cf.elem_label, cf.face_idx
        )));
    }

    let d = sub(xyz_l, xyz_front_l);
    let x_eff = c_phi * d[0] + s_phi * d[2];
    let r_eff = x_eff.hypot(d[1]);
    if !r_eff.is_finite() || r_eff <= 1.0e-15 {
        return Err(FractureError::DegenerateFront(format!(
            "singular front-edge radial distance r_eff={r_eff:.3e} on element {elem_label} face {}",
            cf.face_idx
        )));
    }

    let theta = if d[1].abs() <= 1.0e-12 * r_eff {
        if x_eff >= 0.0 {
            return Err(FractureError::InvalidInput(format!(
                "ahead-of-front or inverted planar crack face on element {elem_label} face {}: x_eff={x_eff:.3e}, r_eff={r_eff:.3e}",
                cf.face_idx
            )));
        }
        if on_top_face { std::f64::consts::PI } else { -std::f64::consts::PI }
    } else {
        let raw = d[1].atan2(x_eff).abs();
        if on_top_face { raw } else { -raw }
    };
    Ok((t_tilde, r_eff, theta))
}

#[allow(clippy::too_many_arguments)]
fn traction_tilde(
    cf: &CrackFaceLoad,
    triad: &LocalTriad,
    xyz_g: [f64; 3],
    xyz_l: [f64; 3],
    n_hat_g: [f64; 3],
    scale: f64,
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
) -> Result<([f64; 3], PolarPoint)> {
    let t_g = cf.traction.evaluate_traction(xyz_g, n_hat_g).map(|c| c * scale);
    if t_g.iter().any(|c| !c.is_finite()) {
        return Err(FractureError::InvalidInput(format!(
            "non-finite crack-face traction evaluated on element {} face {}",
            cf.elem_label, cf.face_idx
        )));
    }
    let t_l = triad.vector_to_local(t_g);
    let polar = polar_coords(xyz_l, curvature, front_local_segments)?;
    let (s_phi, c_phi) = polar.phi.sin_cos();
    let t_tilde = [c_phi * t_l[0] + s_phi * t_l[2], t_l[1], -s_phi * t_l[0] + c_phi * t_l[2]];
    if t_tilde.iter().any(|c| !c.is_finite()) {
        return Err(FractureError::InvalidInput(format!(
            "non-finite crack-face traction evaluated on element {} face {}",
            cf.elem_label, cf.face_idx
        )));
    }
    Ok((t_tilde, polar))
}

fn validate_tangential_traction(cf: &CrackFaceLoad, t_tilde: [f64; 3], gp_q: f64) -> Result<()> {
    let t_norm = norm(t_tilde);
    if gp_q.abs() > 1e-15 && t_tilde[0].abs() > 1.0e-12 * t_norm.max(1.0) {
        return Err(FractureError::UnsupportedTangentialTractionInTStress {
            elem_label: cf.elem_label,
            face_idx: cf.face_idx,
            tangential_norm: t_tilde[0].abs(),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accumulate_face_i_modes(
    i_face_bar: &mut [f64; 4],
    t_tilde: [f64; 3],
    r: f64,
    theta: f64,
    young: f64,
    poisson: f64,
    plane_constraint: PlaneConstraint,
    gp_q: f64,
    d_area: f64,
) {
    for mode in ALL_AUX_MODES {
        let aux = eval_aux_field(mode, r, theta, young, poisson, plane_constraint);
        let t_dot_du = t_tilde[0] * aux.du_dx1[0] + t_tilde[1] * aux.du_dx1[1] + t_tilde[2] * aux.du_dx1[2];
        i_face_bar[mode as usize] += -t_dot_du * gp_q * d_area;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::front::{DEFAULT_BOX_TOL_RELAT, FrontOrder, SymmetryPlane};
    use crate::snapshot::analytical::AnalyticalSnapshot;
    use crate::snapshot::context::{CrackFaceLoad, ElementEntry, FaceLoadKinematics, LoadSchedule, TractionSpec};
    use fem::quadrature::Rule;
    use fem::snapshot::GaussPointData;
    use model::ElementKind;
    use std::f64::consts::PI;

    #[test]
    fn l603_reordering_duffy_singularity_and_tangential_guard() -> Result<()> {
        // Non-quarter-point Hex20 brick on x in [-2, 0], y in [0, 1], z in [0, 1].
        let mut ctx = FractureContext::default();
        let coords = [
            [-2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-2.0, 1.0, 0.0],
            [-2.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [-2.0, 1.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [-1.0, 1.0, 0.0],
            [-2.0, 0.5, 0.0],
            [-1.0, 0.0, 1.0],
            [0.0, 0.5, 1.0],
            [-1.0, 1.0, 1.0],
            [-2.0, 0.5, 1.0],
            [-2.0, 0.0, 0.5],
            [0.0, 0.0, 0.5],
            [0.0, 1.0, 0.5],
            [-2.0, 1.0, 0.5],
        ];
        for (i, &c) in coords.iter().enumerate() {
            ctx.nodes.insert((i + 1) as u32, c);
        }
        ctx.elements
            .insert(1, ElementEntry { kind: ElementKind::Hex20, nodes: (1..=20).collect(), rule: Rule::Hex(3), young: 200_000.0, poisson: 0.3 });
        // Face 2 ([0, 1, 5, 4]) has crack-front edge 1-5 at eta = -1 already,
        // test cyclic permutation [5, 4, 0, 1, ...] as well.
        let face2 = ElementKind::Hex20.faces()[2];
        let permuted = [face2[2], face2[3], face2[0], face2[1], face2[6], face2[7], face2[4], face2[5]];
        let reordered = reorder_face_nodes_l603(&permuted, &coords, &CurvatureFit::Straight, &[])?;
        assert_eq!(reordered[0], 1);
        assert_eq!(reordered[1], 5);

        let p0 = 10.0_f64;
        ctx.crack_faces.push(CrackFaceLoad {
            elem_label: 1,
            face_idx: 2,
            traction: TractionSpec::UniformPressure(p0),
            schedule: LoadSchedule::GlobalLoadFactor,
            kinematics: FaceLoadKinematics::ReferenceDead,
        });
        let snap = AnalyticalSnapshot::from_fields(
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
        )?;
        let cache = DomainSubsetCache::populate(&ctx, &[1], &snap)?;
        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let front =
            CrackFront::build(&ctx, vec![2, 18, 6], false, FrontOrder::Quadratic, [0.0, 1.0, 0.0], SymmetryPlane::None, DEFAULT_BOX_TOL_RELAT)?;
        let ring_plan = RingPlan { ring: 1, elements: vec![1], peak_nodes: BTreeSet::from([2, 6]), zero_sheet_nodes: BTreeSet::new() };
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);

        let i_face = evaluate_interaction_face_bar(
            &ctx,
            &cache,
            &triad,
            &front,
            &CurvatureFit::Straight,
            &[],
            &ring_plan,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            200_000.0,
            0.3,
            PlaneConstraint::PlaneStrain,
            &by_elem,
        )?;

        // Exact Mode I integral:
        // -int_0^2 p0 * (-(kappa+1)/(4*mu*sqrt(2*pi*r))) * (1 - r/2) dr
        // = p0 * (kappa+1)/(4*mu*sqrt(2*pi)) * int_0^2 (r^{-1/2} - 0.5*r^{1/2}) dr
        // = p0 * (kappa+1)/(4*mu*sqrt(2*pi)) * (2*sqrt(2) - (1/3)*2^{3/2}) = ... * (4/3)*sqrt(2)
        let mu = 200_000.0 / 2.6;
        let kappa = 3.0 - 4.0 * 0.3;
        let expected_i1 = p0 * ((kappa + 1.0) / (4.0 * mu * (2.0 * PI).sqrt())) * (4.0 / 3.0) * 2.0_f64.sqrt();
        let rel_err = (i_face[0] - expected_i1).abs() / expected_i1;
        assert!(rel_err < 1e-11, "Duffy I_face Mode I rel_err={rel_err:.3e}");
        assert!(i_face[3].abs() < 1e-15, "TStress I_face must be 0 for normal pressure");

        // Tangential traction guard
        let mut ctx_tan = ctx;
        ctx_tan.crack_faces[0].traction = TractionSpec::UniformTraction([1.0, 10.0, 0.0]);
        let err = evaluate_interaction_face_bar(
            &ctx_tan,
            &cache,
            &triad,
            &front,
            &CurvatureFit::Straight,
            &[],
            &ring_plan,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            200_000.0,
            0.3,
            PlaneConstraint::PlaneStrain,
            &by_elem,
        );
        assert!(matches!(err, Err(FractureError::UnsupportedTangentialTractionInTStress { .. })));
        Ok(())
    }

    fn build_curved_ring1_ctx(
        center_xz: [f64; 2],
        radius: f64,
        r_tube: f64,
        phi0: f64,
        phi1: f64,
        qp: bool,
        top_face: bool,
        skew_angle: f64,
        traction: TractionSpec,
    ) -> (FractureContext, CurvatureFit, LocalTriad, CrackFront, RingPlan) {
        let mut ctx = FractureContext::default();
        // Curved arc lies in the local (X_1, X_3) plane passing through (0, 0, 0).
        // Convex: center_xz = [-R, 0], normal points outward along +X_1, crack face along -X_1.
        // Concave: center_xz = [+R, 0], normal points inward along -X_1, crack face along -X_1.
        let radial_sign = if center_xz[0] <= 0.0 { 1.0 } else { -1.0 };
        let front_pt =
            |phi: f64| -> [f64; 3] { [center_xz[0] + radial_sign * radius * phi.cos(), 0.0, center_xz[1] + radial_sign * radius * phi.sin()] };
        let back_pt = |phi: f64| -> [f64; 3] {
            let r_back = radius - radial_sign * r_tube;
            [center_xz[0] + radial_sign * r_back * phi.cos(), 0.0, center_xz[1] + radial_sign * r_back * phi.sin()]
        };
        let y_out = if top_face { 0.5 * r_tube } else { -0.5 * r_tube };
        let p0 = front_pt(phi0);
        let p1 = front_pt(phi1);
        let p_mid_f = [0.5 * (p0[0] + p1[0]), 0.0, 0.5 * (p0[2] + p1[2])]; // Straight chord sagitta!
        let p3_raw = back_pt(phi0 + skew_angle);
        let p2_raw = back_pt(phi1 + skew_angle);
        let p_mid_b = [0.5 * (p2_raw[0] + p3_raw[0]), 0.0, 0.5 * (p2_raw[2] + p3_raw[2])];
        let rad_frac = if qp { 0.25 } else { 0.5 };
        let lerp = |a: [f64; 3], b: [f64; 3], t: f64| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
        let shift_y = |p: [f64; 3], dy: f64| [p[0], p[1] + dy, p[2]];

        // Hex20 ordering with face 2 = [0, 1, 5, 4, 8, 17, 12, 16] on y = 0.
        // For top_face, we want t_xi x t_eta = -y (nodes 0-1 go -z -> +z, 1-5 goes -x).
        // For bottom_face, swap node pair so t_xi x t_eta = +y.
        // For convex (radial_sign > 0), phi increasing moves +z; for concave (radial_sign < 0),
        // phi increasing moves -z, so reverse (p0, p1) order on concave faces to keep outward normal
        // pointing -Y on top_face and +Y on bottom_face.
        let flip_xi = top_face != (radial_sign > 0.0);
        let (c0, c1, c5, c4, m8, m17, m12, m16) = if !flip_xi {
            (p0, p1, p2_raw, p3_raw, p_mid_f, lerp(p1, p2_raw, rad_frac), p_mid_b, lerp(p0, p3_raw, rad_frac))
        } else {
            (p1, p0, p3_raw, p2_raw, p_mid_f, lerp(p0, p3_raw, rad_frac), p_mid_b, lerp(p1, p2_raw, rad_frac))
        };
        let m9 = lerp(c1, shift_y(c1, y_out), 0.5);
        let m11 = lerp(c0, shift_y(c0, y_out), 0.5);
        let m18 = lerp(c4, shift_y(c4, y_out), 0.5);
        let m19 = lerp(c5, shift_y(c5, y_out), 0.5);

        // Place bottom/top layer corners at index 0,1,4,5 (on y=0) and 3,2,7,6 (at y=y_out)
        let coords = [
            c0,                  // 0
            c1,                  // 1
            shift_y(c1, y_out),  // 2
            shift_y(c0, y_out),  // 3
            c4,                  // 4
            c5,                  // 5
            shift_y(c5, y_out),  // 6
            shift_y(c4, y_out),  // 7
            m8,                  // 8  (0-1, front mid-side on straight chord)
            m9,                  // 9  (1-2)
            shift_y(m8, y_out),  // 10 (2-3)
            m11,                 // 11 (3-0)
            m12,                 // 12 (4-5, back mid-side)
            m19,                 // 13 (5-6)
            shift_y(m12, y_out), // 14 (6-7)
            m18,                 // 15 (7-4)
            m16,                 // 16 (0-4, radial)
            m17,                 // 17 (1-5, radial)
            shift_y(m17, y_out), // 18 (2-6)
            shift_y(m16, y_out), // 19 (3-7)
        ];
        for (i, &c) in coords.iter().enumerate() {
            ctx.nodes.insert((i + 1) as u32, c);
        }
        ctx.elements
            .insert(1, ElementEntry { kind: ElementKind::Hex20, nodes: (1..=20).collect(), rule: Rule::Hex(3), young: 195_000.0, poisson: 0.3 });
        ctx.crack_faces.push(CrackFaceLoad {
            elem_label: 1,
            face_idx: 2,
            traction,
            schedule: LoadSchedule::GlobalLoadFactor,
            kinematics: FaceLoadKinematics::ReferenceDead,
        });
        let kappa = radial_sign / radius;
        let curvature = CurvatureFit::Circle { center_xz, radius, kappa };
        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]).unwrap();
        let front = CrackFront::build(&ctx, vec![1, 9, 2], false, FrontOrder::Quadratic, [0.0, 1.0, 0.0], SymmetryPlane::None, DEFAULT_BOX_TOL_RELAT)
            .unwrap();
        let ring_plan = RingPlan { ring: 1, elements: vec![1], peak_nodes: BTreeSet::from([1, 2]), zero_sheet_nodes: BTreeSet::from([5, 6]) };
        (ctx, curvature, triad, front, ring_plan)
    }

    fn zero_cache(ctx: &FractureContext, elems: &[u32]) -> Result<DomainSubsetCache> {
        let snap = AnalyticalSnapshot::from_fields(
            ctx,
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
        )?;
        DomainSubsetCache::populate(ctx, elems, &snap)
    }

    fn reference_front_face_i1(
        ctx: &FractureContext,
        elem_label: u32,
        face_idx: usize,
        triad: &LocalTriad,
        curvature: &CurvatureFit,
        q_face: &[f64],
        p_fn: impl Fn([f64; 3]) -> f64,
        young: f64,
        poisson: f64,
        top_face: bool,
        qp: bool,
    ) -> Result<f64> {
        let entry = &ctx.elements[&elem_label];
        let local_face = entry.kind.faces()[face_idx];
        let face_xyz_g: Vec<[f64; 3]> = local_face.iter().map(|&li| ctx.nodes[&entry.nodes[li]]).collect();
        let face_xyz_l: Vec<[f64; 3]> = face_xyz_g.iter().map(|&p| triad.point_to_local(p)).collect();
        let g12 = gauss_legendre(12);
        let sqrt_2 = 2.0_f64.sqrt();
        let mut total = 0.0_f64;
        for &(eta_g, w_eta) in g12 {
            let (eta, dj) = duffy_eta(eta_g, !qp, sqrt_2);
            for &(xi, w_xi) in g12 {
                let gp = face_gp_interpolation_i(&face_xyz_g, &face_xyz_l, 8, xi, eta, q_face)?;
                let (n_hat_g, area_jac) =
                    face_outward_normal_i(triad, gp.t_xi_g, gp.t_eta_g, elem_label, face_idx, if top_face { 1.0 } else { -1.0 })?;
                let p = p_fn(gp.xyz_g);
                let t_g = n_hat_g.map(|c| -p * c);
                let t_l = triad.vector_to_local(t_g);
                let (_, phi, _) = curvature.project_local(gp.xyz_l, &[]);
                let (s_phi, c_phi) = phi.sin_cos();
                let t_tilde = [c_phi * t_l[0] + s_phi * t_l[2], t_l[1], -s_phi * t_l[0] + c_phi * t_l[2]];
                let xyz_front_l = front_edge_point_l(&face_xyz_l, xi)?;
                let d = sub(gp.xyz_l, xyz_front_l);
                let x_eff = c_phi * d[0] + s_phi * d[2];
                let r_eff = x_eff.hypot(d[1]);
                let theta = if top_face { PI } else { -PI };
                let aux = eval_aux_field(crate::interaction::aux_fields::AuxMode::ModeI, r_eff, theta, young, poisson, PlaneConstraint::PlaneStrain);
                let t_dot_du = t_tilde[0] * aux.du_dx1[0] + t_tilde[1] * aux.du_dx1[1] + t_tilde[2] * aux.du_dx1[2];
                total += -t_dot_du * gp.gp_q * area_jac * w_xi * w_eta * dj;
            }
        }
        Ok(total)
    }

    #[test]
    fn curved_qp_front_face_eliminates_chord_sagitta_bias() -> Result<()> {
        let a = 0.010_f64;
        let r_tube = 0.001_f64;
        let p0 = 100.0e6_f64;
        let young = 195_000.0e6_f64;
        let poisson = 0.3_f64;
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);

        for order in [FrontQOrder::Linear, FrontQOrder::Quadratic] {
            let mut per_len_vals = Vec::new();
            for n_phi in [12_usize, 16, 20] {
                let dphi = (0.5 * PI) / (n_phi as f64);
                let (ctx, curvature, triad, front, ring_plan) =
                    build_curved_ring1_ctx([-a, 0.0], a, r_tube, -0.5 * dphi, 0.5 * dphi, true, true, 0.0, TractionSpec::UniformPressure(p0));
                let cache = zero_cache(&ctx, &[1])?;
                let i_face = evaluate_interaction_face_bar(
                    &ctx,
                    &cache,
                    &triad,
                    &front,
                    &curvature,
                    &[],
                    &ring_plan,
                    &BTreeSet::from([1]),
                    order,
                    young,
                    poisson,
                    PlaneConstraint::PlaneStrain,
                    &by_elem,
                )?;
                let mu = young / (2.0 * (1.0 + poisson));
                let kappa = 3.0 - 4.0 * poisson;
                let chord = 2.0 * a * (0.5 * dphi).sin();
                let lx = r_tube * (0.5 * dphi).cos();
                // Exact analytical integral of r^{-1/2} (1 - r/L_x) over the tapered trapezoidal
                // Ring-1 circular sector (width chord * (1 - r/a) at distance r behind chord).
                let expected = p0 * ((kappa + 1.0) / (4.0 * mu * (2.0 * PI).sqrt())) * chord * lx.sqrt() * (4.0 / 3.0 - (4.0 / 15.0) * (r_tube / a));
                let rel_err = (i_face[0] - expected).abs() / expected;
                assert!(
                    rel_err < 1.0e-3,
                    "order={order:?} n_phi={n_phi}: i_face[0]={:.6e}, expected={expected:.6e}, rel_err={rel_err:.3e}",
                    i_face[0]
                );
                for (m, &val) in i_face.iter().enumerate().skip(1) {
                    assert!(val.abs() < 1.0e-12 * expected.max(1.0), "order={order:?} n_phi={n_phi} mode {m}: {val}");
                }
                per_len_vals.push(i_face[0] / (chord * lx.sqrt()));
            }
            let drift = (per_len_vals[2] - per_len_vals[0]).abs() / per_len_vals[2];
            assert!(drift < 5.0e-4, "order={order:?}: n_phi 12->20 normalized drift={drift:.3e}");
        }
        Ok(())
    }

    #[test]
    fn curved_duffy_front_face_eliminates_chord_sagitta_bias() -> Result<()> {
        let a = 0.010_f64;
        let r_tube = 0.001_f64;
        let p0 = 100.0e6_f64;
        let young = 195_000.0e6_f64;
        let poisson = 0.3_f64;
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);

        for n_phi in [12_usize, 16, 20] {
            let dphi = (0.5 * PI) / (n_phi as f64);
            let (ctx, curvature, triad, front, ring_plan) =
                build_curved_ring1_ctx([-a, 0.0], a, r_tube, -0.5 * dphi, 0.5 * dphi, false, true, 0.0, TractionSpec::UniformPressure(p0));
            let cache = zero_cache(&ctx, &[1])?;
            let i_face = evaluate_interaction_face_bar(
                &ctx,
                &cache,
                &triad,
                &front,
                &curvature,
                &[],
                &ring_plan,
                &BTreeSet::from([1]),
                FrontQOrder::Linear,
                young,
                poisson,
                PlaneConstraint::PlaneStrain,
                &by_elem,
            )?;
            let mu = young / (2.0 * (1.0 + poisson));
            let kappa = 3.0 - 4.0 * poisson;
            let chord = 2.0 * a * (0.5 * dphi).sin();
            let lx = r_tube * (0.5 * dphi).cos();
            let expected = p0 * ((kappa + 1.0) / (4.0 * mu * (2.0 * PI).sqrt())) * chord * lx.sqrt() * (4.0 / 3.0 - (4.0 / 15.0) * (r_tube / a));
            let rel_err = (i_face[0] - expected).abs() / expected;
            assert!(rel_err < 1.0e-3, "duffy n_phi={n_phi}: i_face[0]={:.6e}, expected={expected:.6e}, rel_err={rel_err:.3e}", i_face[0]);
            for (m, &val) in i_face.iter().enumerate().skip(1) {
                assert!(val.abs() < 1.0e-12 * expected.max(1.0), "duffy n_phi={n_phi} mode {m}: {val}");
            }
        }
        Ok(())
    }

    #[test]
    fn concave_curved_front_face_preserves_theta_sign() -> Result<()> {
        let a = 0.010_f64;
        let r_tube = 0.001_f64;
        let p0 = 100.0e6_f64;
        let young = 195_000.0e6_f64;
        let poisson = 0.3_f64;
        let dphi = (0.5 * PI) / 12.0;

        // Build both top and bottom concave faces in a single FractureContext/domain.
        let (mut ctx, curvature, triad, front_top, ring_top) =
            build_curved_ring1_ctx([a, 0.0], a, r_tube, -0.5 * dphi, 0.5 * dphi, true, true, 0.0, TractionSpec::UniformPressure(p0));
        let (ctx_bot, _, _, _, _) =
            build_curved_ring1_ctx([a, 0.0], a, r_tube, -0.5 * dphi, 0.5 * dphi, true, false, 0.0, TractionSpec::UniformPressure(p0));
        let node_offset = 100u32;
        for (&nid, &xyz) in &ctx_bot.nodes {
            ctx.nodes.insert(nid + node_offset, xyz);
        }
        let bot_nodes: Vec<u32> = ctx_bot.elements[&1].nodes.iter().map(|&n| n + node_offset).collect();
        ctx.elements.insert(2, ElementEntry { kind: ElementKind::Hex20, nodes: bot_nodes, rule: Rule::Hex(3), young, poisson });
        ctx.crack_faces.push(CrackFaceLoad {
            elem_label: 2,
            face_idx: 2,
            traction: TractionSpec::UniformPressure(p0),
            schedule: LoadSchedule::GlobalLoadFactor,
            kinematics: FaceLoadKinematics::ReferenceDead,
        });
        let front =
            CrackFront::build(&ctx, vec![1, 9, 2], false, FrontOrder::Quadratic, [0.0, 1.0, 0.0], SymmetryPlane::None, DEFAULT_BOX_TOL_RELAT)?;
        let _ = front_top;
        let mut peak = ring_top.peak_nodes.clone();
        peak.insert(1 + node_offset);
        peak.insert(2 + node_offset);
        let ring_plan = RingPlan { ring: 1, elements: vec![1, 2], peak_nodes: peak, zero_sheet_nodes: BTreeSet::from([5, 6, 105, 106]) };
        let cache = zero_cache(&ctx, &[1, 2])?;
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);
        by_elem.insert(2, vec![1]);

        let i_face = evaluate_interaction_face_bar(
            &ctx,
            &cache,
            &triad,
            &front,
            &curvature,
            &[],
            &ring_plan,
            &BTreeSet::from([1, 2]),
            FrontQOrder::Linear,
            young,
            poisson,
            PlaneConstraint::PlaneStrain,
            &by_elem,
        )?;
        let mu = young / (2.0 * (1.0 + poisson));
        let kappa = 3.0 - 4.0 * poisson;
        let chord = 2.0 * a * (0.5 * dphi).sin();
        let lx = r_tube * (0.5 * dphi).cos();
        // Concave sector widens radially by (1 + r/a) behind the chord; top + bottom = 2x single face.
        let expected = 2.0 * p0 * ((kappa + 1.0) / (4.0 * mu * (2.0 * PI).sqrt())) * chord * lx.sqrt() * (4.0 / 3.0 + (4.0 / 15.0) * (r_tube / a));
        let rel_err = (i_face[0] - expected).abs() / expected;
        assert!(i_face[0] > 0.0 && rel_err < 1.0e-3, "concave 2-face: i_face[0]={:.6e}, expected={expected:.6e}, rel_err={rel_err:.3e}", i_face[0]);
        assert!(i_face[1].abs() < 1.0e-12 * expected, "concave Mode II={}", i_face[1]);
        assert!(i_face[2].abs() < 1.0e-12 * expected, "concave Mode III={}", i_face[2]);
        Ok(())
    }

    #[test]
    fn skewed_elliptical_and_ahead_of_front_guard() -> Result<()> {
        let a = 0.010_f64;
        let r_tube = 0.001_f64;
        let young = 195_000.0e6_f64;
        let poisson = 0.3_f64;
        let dphi = (0.5 * PI) / 12.0;
        let skew_rad = 15.0_f64.to_radians();
        let p_fn = |xyz: [f64; 3]| 80.0e6 + 2.0e9 * xyz[0] + 1.5e9 * xyz[2];
        let traction = TractionSpec::Field(crate::snapshot::context::FaceTractionField::Pressure(std::sync::Arc::new(p_fn)));

        let (ctx, curvature, triad, front, ring_plan) =
            build_curved_ring1_ctx([-a, 0.0], a, r_tube, -0.5 * dphi, 0.5 * dphi, true, true, skew_rad, traction);
        let cache = zero_cache(&ctx, &[1])?;
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);

        let i_face = evaluate_interaction_face_bar(
            &ctx,
            &cache,
            &triad,
            &front,
            &curvature,
            &[],
            &ring_plan,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            young,
            poisson,
            PlaneConstraint::PlaneStrain,
            &by_elem,
        )?;
        let q_face = [1.0, 1.0, 0.0, 0.0, 1.0, 0.75, 0.0, 0.75];
        let expected = reference_front_face_i1(&ctx, 1, 2, &triad, &curvature, &q_face, p_fn, young, poisson, true, true)?;
        let rel_err = (i_face[0] - expected).abs() / expected.abs();
        assert!(rel_err < 2.0e-3, "skewed 15deg face: i_face[0]={:.6e}, expected={expected:.6e}, rel_err={rel_err:.3e}", i_face[0]);

        // Ahead-of-front / inverted planar face (x_eff >= 0.0) must return Err(InvalidInput).
        let (mut bad_ctx, bad_curv, bad_triad, bad_front, bad_ring) =
            build_curved_ring1_ctx([-a, 0.0], a, -r_tube, -0.5 * dphi, 0.5 * dphi, true, true, 0.0, TractionSpec::UniformPressure(10.0e6));
        // Swap nodes 0<->1 and 4<->5 so outward normal still passes face_outward_normal_i while x_eff > 0.
        let elem = bad_ctx.elements.get_mut(&1).unwrap();
        elem.nodes.swap(0, 1);
        elem.nodes.swap(4, 5);
        elem.nodes.swap(2, 3);
        elem.nodes.swap(6, 7);
        elem.nodes.swap(9, 11);
        elem.nodes.swap(13, 15);
        elem.nodes.swap(16, 17);
        elem.nodes.swap(18, 19);
        let bad_cache = zero_cache(&bad_ctx, &[1])?;
        let err = evaluate_interaction_face_bar(
            &bad_ctx,
            &bad_cache,
            &bad_triad,
            &bad_front,
            &bad_curv,
            &[],
            &bad_ring,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            young,
            poisson,
            PlaneConstraint::PlaneStrain,
            &by_elem,
        );
        assert!(matches!(err, Err(FractureError::InvalidInput(_))), "expected InvalidInput for ahead-of-front planar face, got {err:?}");
        Ok(())
    }

    #[test]
    fn curved_front_face_3d_rodrigues_rotation_invariance() -> Result<()> {
        let a = 0.010_f64;
        let r_tube = 0.001_f64;
        let p0 = 75.0e6_f64;
        let young = 195_000.0e6_f64;
        let poisson = 0.3_f64;
        let dphi = (0.5 * PI) / 12.0;

        let (ctx_flat, curvature, triad_flat, front_flat, ring_plan) =
            build_curved_ring1_ctx([-a, 0.0], a, r_tube, -0.5 * dphi, 0.5 * dphi, true, true, 0.0, TractionSpec::UniformPressure(p0));
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);
        let cache_flat = zero_cache(&ctx_flat, &[1])?;
        let i_flat = evaluate_interaction_face_bar(
            &ctx_flat,
            &cache_flat,
            &triad_flat,
            &front_flat,
            &curvature,
            &[],
            &ring_plan,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            young,
            poisson,
            PlaneConstraint::PlaneStrain,
            &by_elem,
        )?;

        // Arbitrary non-trivial 3D Rodrigues rotation.
        let axis = [1.0_f64 / 14.0_f64.sqrt(), 2.0 / 14.0_f64.sqrt(), 3.0 / 14.0_f64.sqrt()];
        let angle = 0.73_f64;
        let (sa, ca) = angle.sin_cos();
        let rot = |v: [f64; 3]| -> [f64; 3] {
            let kd = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
            let kc = cross(axis, v);
            [
                v[0] * ca + kc[0] * sa + axis[0] * kd * (1.0 - ca),
                v[1] * ca + kc[1] * sa + axis[1] * kd * (1.0 - ca),
                v[2] * ca + kc[2] * sa + axis[2] * kd * (1.0 - ca),
            ]
        };
        let mut ctx_rot = ctx_flat.clone();
        for xyz in ctx_rot.nodes.values_mut() {
            *xyz = rot(*xyz);
        }
        let triad_rot = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], rot([0.0, 1.0, 0.0]), rot([0.0, 0.0, 1.0]), rot([1.0, 0.0, 0.0]))?;
        let front_rot = CrackFront::build(
            &ctx_rot,
            vec![1, 9, 2],
            false,
            FrontOrder::Quadratic,
            rot([0.0, 1.0, 0.0]),
            SymmetryPlane::None,
            DEFAULT_BOX_TOL_RELAT,
        )?;
        let cache_rot = zero_cache(&ctx_rot, &[1])?;
        let i_rot = evaluate_interaction_face_bar(
            &ctx_rot,
            &cache_rot,
            &triad_rot,
            &front_rot,
            &curvature,
            &[],
            &ring_plan,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            young,
            poisson,
            PlaneConstraint::PlaneStrain,
            &by_elem,
        )?;
        for m in 0..4 {
            let scale = i_flat[0].abs().max(1.0);
            assert!((i_rot[m] - i_flat[m]).abs() / scale < 1.0e-12, "mode {m}: flat={:.15e}, rot={:.15e}", i_flat[m], i_rot[m]);
        }
        Ok(())
    }

    #[test]
    fn face_i_rejects_non_finite_traction_field() -> Result<()> {
        let mut ctx = FractureContext::default();
        let coords = [
            [-2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-2.0, 1.0, 0.0],
            [-2.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [-2.0, 1.0, 1.0],
        ];
        for (i, &c) in coords.iter().enumerate() {
            ctx.nodes.insert((i + 1) as u32, c);
        }
        ctx.elements
            .insert(1, ElementEntry { kind: ElementKind::Hex8, nodes: (1..=8).collect(), rule: Rule::Hex(2), young: 200_000.0, poisson: 0.3 });
        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let front = CrackFront::build(&ctx, vec![2, 6], false, FrontOrder::Linear, [0.0, 1.0, 0.0], SymmetryPlane::None, DEFAULT_BOX_TOL_RELAT)?;
        let ring_plan = RingPlan { ring: 1, elements: vec![1], peak_nodes: BTreeSet::from([2, 6]), zero_sheet_nodes: BTreeSet::new() };
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);

        for bad in [f64::NAN, f64::INFINITY] {
            let mut c = ctx.clone();
            c.crack_faces.push(CrackFaceLoad {
                elem_label: 1,
                face_idx: 2,
                traction: TractionSpec::Field(crate::snapshot::context::FaceTractionField::traction(move |_| [bad, 0.0, 0.0])),
                schedule: LoadSchedule::GlobalLoadFactor,
                kinematics: FaceLoadKinematics::ReferenceDead,
            });
            let snap = AnalyticalSnapshot::from_fields(
                &c,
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
            )?;
            let cache = DomainSubsetCache::populate(&c, &[1], &snap)?;
            assert!(matches!(
                evaluate_interaction_face_bar(
                    &c,
                    &cache,
                    &triad,
                    &front,
                    &CurvatureFit::Straight,
                    &[],
                    &ring_plan,
                    &BTreeSet::from([1]),
                    FrontQOrder::Linear,
                    200_000.0,
                    0.3,
                    PlaneConstraint::PlaneStrain,
                    &by_elem,
                ),
                Err(FractureError::InvalidInput(msg)) if msg.contains("non-finite")
            ));
        }
        Ok(())
    }
}
