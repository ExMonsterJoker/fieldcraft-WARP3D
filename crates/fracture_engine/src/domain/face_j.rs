//! Crack-face surface `J`-integral quadrature (`dielem_c.f`).

use std::collections::{BTreeMap, BTreeSet};

use fem::dense::inverse3;
use fem::frame::{cross, norm};
use fem::quadrature::gauss_legendre;
use fem::shape::{hex8, hex20};
use model::ElementKind;

use crate::domain::q_field::{FrontQOrder, element_q_values};
use crate::domain::rings::RingPlan;
use crate::frame::curvature::CurvatureFit;
use crate::frame::front::CrackFront;
use crate::frame::triad::LocalTriad;
use crate::snapshot::context::{DomainSubsetCache, FractureContext};
use crate::snapshot::quad_face_shape;
use crate::{FractureError, Result};

/// Map 2D face natural coordinates `(xi_f, eta_f)` matching `ElementKind::Hex8/Hex20::faces()`
/// to 3D hexahedron natural coordinates `[xi, eta, zeta]`.
pub fn face_to_hex_xi(face_idx: usize, xi_f: f64, eta_f: f64) -> Result<[f64; 3]> {
    match face_idx {
        0 => Ok([eta_f, xi_f, -1.0]),
        1 => Ok([xi_f, eta_f, 1.0]),
        2 => Ok([xi_f, -1.0, eta_f]),
        3 => Ok([1.0, xi_f, eta_f]),
        4 => Ok([-xi_f, 1.0, eta_f]),
        5 => Ok([-1.0, -xi_f, eta_f]),
        _ => Err(FractureError::InvalidInput(format!(
            "hexahedron face_idx {face_idx} out of range 0..6"
        ))),
    }
}

/// Integrate unnormalized small-strain crack-face surface `J_face_bar`
/// over explicit `(elem_label, face_idx)` crack-face loads in `ring_plan.elements`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_small_strain_j_face_bar(
    ctx: &FractureContext,
    cache: &DomainSubsetCache,
    triad: &LocalTriad,
    front: &CrackFront,
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
    ring_plan: &RingPlan,
    ring1_elements: &BTreeSet<u32>,
    front_q_order: FrontQOrder,
    crack_faces_by_elem: &BTreeMap<u32, Vec<usize>>,
) -> Result<f64> {
    if crack_faces_by_elem.is_empty() {
        return Ok(0.0);
    }

    let g4 = gauss_legendre(4);
    let mut j_face_bar = 0.0_f64;
    let load_factor = cache.load_factor();

    for &elem_label in &ring_plan.elements {
        let Some(face_indices) = crack_faces_by_elem.get(&elem_label) else {
            continue;
        };
        let entry = ctx.elements.get(&elem_label).ok_or_else(|| {
            FractureError::InvalidInput(format!("ring plan references missing element {elem_label}"))
        })?;

        let n_nodes = entry.nodes.len();
        let mut xyz_glob = Vec::with_capacity(n_nodes);
        let mut xyz_local = Vec::with_capacity(n_nodes);
        let mut u_local = Vec::with_capacity(n_nodes);
        for &n in &entry.nodes {
            let p_g = ctx.node_coords(n)?;
            xyz_glob.push(p_g);
            xyz_local.push(triad.point_to_local(p_g));
            let u_g = cache.displacement(n).ok_or_else(|| {
                FractureError::InvalidInput(format!("cache missing displacement for node {n}"))
            })?;
            u_local.push(triad.vector_to_local(u_g));
        }

        let is_ring1 = ring1_elements.contains(&elem_label);
        let q_elem = element_q_values(
            entry,
            &xyz_local,
            ring_plan,
            front,
            is_ring1,
            front_q_order,
        );

        let ave_x2 = xyz_local.iter().map(|p| p[1]).sum::<f64>() / (n_nodes as f64);

        for &cf_idx in face_indices {
            let cf = &ctx.crack_faces[cf_idx];
            let scale = cf.schedule.evaluate(load_factor);
            if scale == 0.0 {
                continue;
            }

            let local_face = entry.kind.faces().get(cf.face_idx).ok_or_else(|| {
                FractureError::InvalidInput(format!(
                    "face index {} out of range for element {elem_label}",
                    cf.face_idx
                ))
            })?;

            let q_face: Vec<f64> = local_face.iter().map(|&li| q_elem[li]).collect();
            if q_face.iter().all(|&qv| qv.abs() <= 1e-15) {
                continue;
            }

            let face_xyz_g: Vec<[f64; 3]> = local_face.iter().map(|&li| xyz_glob[li]).collect();

            for &(eta_f, w_eta) in g4 {
                for &(xi_f, w_xi) in g4 {
                    let (n_f, dxi_f, deta_f) = quad_face_shape(local_face.len(), xi_f, eta_f)?;

                    let mut xyz_g = [0.0_f64; 3];
                    let mut t_xi_g = [0.0_f64; 3];
                    let mut t_eta_g = [0.0_f64; 3];
                    let mut gp_q = 0.0_f64;
                    for (i, ((&p, &ni), (&dxi_i, &deta_i))) in face_xyz_g
                        .iter()
                        .zip(&n_f)
                        .zip(dxi_f.iter().zip(&deta_f))
                        .enumerate()
                    {
                        gp_q += ni * q_face[i];
                        for k in 0..3 {
                            xyz_g[k] += ni * p[k];
                            t_xi_g[k] += dxi_i * p[k];
                            t_eta_g[k] += deta_i * p[k];
                        }
                    }

                    let cross_g = cross(t_xi_g, t_eta_g);
                    let area_jac = norm(cross_g);
                    if !area_jac.is_finite() || area_jac <= 0.0 {
                        return Err(FractureError::InvalidInput(format!(
                            "degenerate crack-face Jacobian on element {elem_label} face {}",
                            cf.face_idx
                        )));
                    }
                    let n_hat_g = cross_g.map(|c| c / area_jac);
                    let n_hat_l = triad.vector_to_local(n_hat_g);
                    if n_hat_l[1].abs() < 1.0e-6
                        || (ave_x2.abs() > 1.0e-12 && ave_x2 * n_hat_l[1] >= 0.0)
                    {
                        return Err(FractureError::InvalidInput(format!(
                            "inverted or non-crack-plane outward normal {:?} on element {elem_label} face {} (ave_x2={ave_x2:.3e})",
                            n_hat_l, cf.face_idx
                        )));
                    }

                    let t_g = cf.traction.evaluate_traction(xyz_g, n_hat_g).map(|c| c * scale);
                    let t_l = triad.vector_to_local(t_g);

                    let xi_3d = face_to_hex_xi(cf.face_idx, xi_f, eta_f)?;
                    let shape = match entry.kind {
                        ElementKind::Hex8 => hex8(xi_3d),
                        ElementKind::Hex20 => hex20(xi_3d),
                        other => {
                            return Err(FractureError::InvalidInput(format!(
                                "unsupported element kind {other:?}"
                            )));
                        }
                    };

                    let mut jac = [[0.0_f64; 3]; 3];
                    for (a, &dn) in shape.derivatives().iter().enumerate() {
                        for k in 0..3 {
                            for m in 0..3 {
                                jac[k][m] += xyz_local[a][k] * dn[m];
                            }
                        }
                    }
                    let Some((jac_inv, det_j)) = inverse3(&jac) else {
                        return Err(FractureError::SnapshotError(fem::Error::Degenerate(
                            format!("singular Jacobian in element {elem_label}"),
                        )));
                    };
                    if det_j <= 0.0 {
                        return Err(FractureError::SnapshotError(fem::Error::Degenerate(
                            format!("non-positive det(J)={det_j:.3e} in element {elem_label}"),
                        )));
                    }

                    let mut du_dx1 = [0.0_f64; 3];
                    let mut du_dx3 = [0.0_f64; 3];
                    for (a, &dn) in shape.derivatives().iter().enumerate() {
                        let dn_dx0 =
                            dn[0] * jac_inv[0][0] + dn[1] * jac_inv[1][0] + dn[2] * jac_inv[2][0];
                        du_dx1[0] += dn_dx0 * u_local[a][0];
                        du_dx1[1] += dn_dx0 * u_local[a][1];
                        du_dx1[2] += dn_dx0 * u_local[a][2];

                        if !matches!(curvature, CurvatureFit::Straight) {
                            let dn_dx2 = dn[0] * jac_inv[0][2]
                                + dn[1] * jac_inv[1][2]
                                + dn[2] * jac_inv[2][2];
                            du_dx3[0] += dn_dx2 * u_local[a][0];
                            du_dx3[1] += dn_dx2 * u_local[a][1];
                            du_dx3[2] += dn_dx2 * u_local[a][2];
                        }
                    }

                    let t_dot_du = if matches!(curvature, CurvatureFit::Straight) {
                        t_l[0] * du_dx1[0] + t_l[1] * du_dx1[1] + t_l[2] * du_dx1[2]
                    } else {
                        let xyz_l = triad.point_to_local(xyz_g);
                        let (_, phi, _) = curvature.project_local(xyz_l, front_local_segments);
                        let (s_phi, c_phi) = phi.sin_cos();
                        t_l[0] * (du_dx1[0] * c_phi + du_dx3[0] * s_phi)
                            + t_l[1] * (du_dx1[1] * c_phi + du_dx3[1] * s_phi)
                            + t_l[2] * (du_dx1[2] * c_phi + du_dx3[2] * s_phi)
                    };
                    j_face_bar += -t_dot_du * gp_q * area_jac * w_xi * w_eta;
                }
            }
        }
    }

    Ok(j_face_bar)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::front::{DEFAULT_BOX_TOL_RELAT, FrontOrder, SymmetryPlane};
    use crate::snapshot::analytical::AnalyticalSnapshot;
    use crate::snapshot::context::{CrackFaceLoad, ElementEntry, FaceTractionField, LoadSchedule, TractionSpec};
    use fem::quadrature::Rule;
    use fem::shape::HEX_CORNERS;
    use fem::snapshot::GaussPointData;

    #[test]
    fn face_to_hex_xi_matches_hex20_faces() -> Result<()> {
        let faces = ElementKind::Hex20.faces();
        let edges = ElementKind::Hex20.edges();
        let mut node_xi = [[0.0_f64; 3]; 20];
        node_xi[..8].copy_from_slice(&HEX_CORNERS);
        for edge in edges {
            let [a, b, mid] = **edge else { continue };
            for k in 0..3 {
                node_xi[mid][k] = 0.5 * (node_xi[a][k] + node_xi[b][k]);
            }
        }
        const FACE_2D: [(f64, f64); 8] = [
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (0.0, -1.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (-1.0, 0.0),
        ];
        for (fi, local_face) in faces.iter().enumerate() {
            for (k, &node_idx) in local_face.iter().enumerate() {
                let (xif, etaf) = FACE_2D[k];
                let mapped = face_to_hex_xi(fi, xif, etaf)?;
                let expected = node_xi[node_idx];
                for c in 0..3 {
                    assert!((mapped[c] - expected[c]).abs() < 1e-14);
                }
            }
        }
        Ok(())
    }

    fn single_hex20_crack_face_ctx(face_idx: usize, traction: TractionSpec) -> FractureContext {
        let mut ctx = FractureContext::default();
        // Brick on x in [-2, 0], y in [0, 1], z in [0, 1]; crack front at x=0, y=0, z in [0,1].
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
        ctx.elements.insert(
            1,
            ElementEntry {
                kind: ElementKind::Hex20,
                nodes: (1..=20).collect(),
                rule: Rule::Hex(3),
                young: 200_000.0,
                poisson: 0.3,
            },
        );
        ctx.crack_faces.push(CrackFaceLoad {
            elem_label: 1,
            face_idx,
            traction,
            schedule: LoadSchedule::GlobalLoadFactor,
        });
        ctx
    }

    #[test]
    fn j_face_exact_cubic_pressure_and_inverted_normal_guard() -> Result<()> {
        // Face 2 ([0,1,5,4]) is y = 0 with outward normal [0, -1, 0].
        // Pressure p(x) = 10 + 3*x + 2*x^2 + 1.5*x^3 -> t = [0, +p(x), 0].
        // u_y = 0.05 * x -> du_y/dx = 0.05.
        // q = 1 + x/2 on [-2, 0].
        // J_face_bar = -int_0^1 int_{-2}^0 p(x) * 0.05 * (1 + x/2) dx dz.
        let ctx = single_hex20_crack_face_ctx(
            2,
            TractionSpec::Field(FaceTractionField::pressure(|xyz| {
                let x = xyz[0];
                10.0 + 3.0 * x + 2.0 * x * x + 1.5 * x * x * x
            })),
        );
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
            |xyz| [0.0, 0.05 * xyz[0], 0.0],
        )?;
        let cache = DomainSubsetCache::populate(&ctx, &[1], &snap)?;
        let triad = LocalTriad::from_normal_and_tangent(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        )?;
        let front = CrackFront::build(
            &ctx,
            vec![2, 18, 6],
            false,
            FrontOrder::Quadratic,
            [0.0, 1.0, 0.0],
            SymmetryPlane::None,
            DEFAULT_BOX_TOL_RELAT,
        )?;
        let ring_plan = RingPlan {
            ring: 1,
            elements: vec![1],
            peak_nodes: BTreeSet::from([2, 6]),
            zero_sheet_nodes: BTreeSet::new(),
        };
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);

        let j_face = evaluate_small_strain_j_face_bar(
            &ctx,
            &cache,
            &triad,
            &front,
            &CurvatureFit::Straight,
            &[],
            &ring_plan,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            &by_elem,
        )?;
        // Exact: int_{-2}^0 (10 + 3x + 2x^2 + 1.5x^3)(1 + x/2) dx = 10 - 8/3 + 4/3 - 12/5 = 6.266666666666667?
        // Let's compute exact polynomial: (10 + 3x + 2x^2 + 1.5x^3)(1 + 0.5x) = 10 + 8x + 3.5x^2 + 2.5x^3 + 0.75x^4
        // Antiderivative at 0 minus at -2: -(10*(-2) + 4*4 + (3.5/3)*(-8) + (2.5/4)*16 + (0.75/5)*(-32))
        // = -(-20 + 16 - 28/3 + 10 - 4.8) = -(-8.133333333333333) = 8.133333333333333
        // Times -0.05 = -0.4066666666666667
        let expected = -0.05 * (20.0 - 16.0 + 28.0 / 3.0 - 10.0 + 4.8);
        assert!((j_face - expected).abs() < 1e-12, "j_face={j_face}, expected={expected}");

        // Inverted normal guard: face 4 (y = 1, outward normal +Y) on an element with ave_x2 > 0
        let ctx_bad = single_hex20_crack_face_ctx(4, TractionSpec::UniformPressure(10.0));
        let ring_plan_bad = RingPlan {
            ring: 1,
            elements: vec![1],
            peak_nodes: BTreeSet::from([3, 7]),
            zero_sheet_nodes: BTreeSet::new(),
        };
        let err = evaluate_small_strain_j_face_bar(
            &ctx_bad,
            &cache,
            &triad,
            &front,
            &CurvatureFit::Straight,
            &[],
            &ring_plan_bad,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            &by_elem,
        );
        assert!(matches!(err, Err(FractureError::InvalidInput(_))));
        Ok(())
    }
}
