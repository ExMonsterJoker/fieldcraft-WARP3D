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
use crate::interaction::polar::{PolarPoint, polar_coords};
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
        let ave_x2 = xyz_local.iter().map(|p| p[1]).sum::<f64>() / (n_nodes as f64);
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
                    let (t_tilde, polar) = traction_tilde(cf, triad, gp.xyz_g, gp.xyz_l, n_hat_g, scale, curvature, front_local_segments)?;
                    validate_tangential_traction(cf, t_tilde, gp.gp_q)?;
                    let theta = if on_top_face { polar.theta.abs() } else { -polar.theta.abs() };
                    let d_area = area_jac * w_xi * w_eta * duffy_jac;
                    accumulate_face_i_modes(&mut i_face_bar, t_tilde, polar.r, theta, young, poisson, plane_constraint, gp.gp_q, d_area);
                }
            }
        }
    }

    Ok(i_face_bar)
}

fn collect_face_element_coords(ctx: &FractureContext, triad: &LocalTriad, entry: &ElementEntry) -> Result<(Vec<[f64; 3]>, Vec<[f64; 3]>)> {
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
    for (i, ((&pg, &pl), (&ni, (&dxi_i, &deta_i)))) in face_xyz_g.iter().zip(face_xyz_l).zip(n_f.iter().zip(dxi_f.iter().zip(&deta_f))).enumerate() {
        gp_q += ni * q_face[i];
        for k in 0..3 {
            xyz_g[k] += ni * pg[k];
            xyz_l[k] += ni * pl[k];
            t_xi_g[k] += dxi_i * pg[k];
            t_eta_g[k] += deta_i * pg[k];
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
    let t_l = triad.vector_to_local(t_g);
    let polar = polar_coords(xyz_l, curvature, front_local_segments)?;
    let (s_phi, c_phi) = polar.phi.sin_cos();
    let t_tilde = [c_phi * t_l[0] + s_phi * t_l[2], t_l[1], -s_phi * t_l[0] + c_phi * t_l[2]];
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
}
