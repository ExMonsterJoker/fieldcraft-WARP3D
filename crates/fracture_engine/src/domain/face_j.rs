//! Crack-face surface `J`-integral quadrature (`dielem_c.f`).

use std::collections::{BTreeMap, BTreeSet};

use fem::dense::inverse3;
use fem::frame::{cross, norm};
use fem::quadrature::gauss_legendre;
use fem::shape::{hex8, hex20};
use model::ElementKind;

use crate::domain::q_field::{FrontQOrder, element_q_values};
use crate::domain::rings::RingPlan;
use crate::error::{FractureError, Result};
use crate::frame::curvature::CurvatureFit;
use crate::frame::front::CrackFront;
use crate::frame::triad::LocalTriad;
use crate::result::KinematicsMode;
use crate::snapshot::context::{
    CrackFaceLoad, DomainSubsetCache, ElementEntry, FaceLoadKinematics, FaceTractionField, FractureContext, TractionSpec,
};
use crate::snapshot::quad_face_shape;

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
        _ => Err(FractureError::InvalidInput(format!("hexahedron face_idx {face_idx} out of range 0..6"))),
    }
}

/// Integrate unnormalized crack-face surface `J_face_bar` over explicit
/// `(elem_label, face_idx)` crack-face loads in `ring_plan.elements`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_j_face_bar(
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
    kinematics: KinematicsMode,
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
        let entry =
            ctx.elements.get(&elem_label).ok_or_else(|| FractureError::InvalidInput(format!("ring plan references missing element {elem_label}")))?;
        let elem_data = collect_face_element_data(ctx, cache, triad, entry)?;

        let is_ring1 = ring1_elements.contains(&elem_label);
        let q_elem = element_q_values(entry, &elem_data.xyz_local, ring_plan, front, is_ring1, front_q_order);

        let n_nodes = entry.nodes.len();
        let ave_x2 = elem_data.xyz_local.iter().map(|p| p[1]).sum::<f64>() / f64::from(u32::try_from(n_nodes).unwrap_or(u32::MAX));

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

            let q_face: Vec<f64> = local_face.iter().map(|&li| q_elem[li]).collect();
            if q_face.iter().all(|&qv| qv.abs() <= 1e-15) {
                continue;
            }

            let face_xyz_g: Vec<[f64; 3]> = local_face.iter().map(|&li| elem_data.xyz_glob[li]).collect();
            let follower_finite_strain = kinematics == KinematicsMode::FiniteStrain && cf.kinematics == FaceLoadKinematics::DeformedFollower;
            let face_xyz_def_g = deformed_face_positions(&elem_data.xyz_glob, &elem_data.u_glob, local_face, follower_finite_strain);

            for &(eta_f, w_eta) in g4 {
                for &(xi_f, w_xi) in g4 {
                    let gp = face_gp_interpolation(&face_xyz_g, local_face.len(), xi_f, eta_f, &q_face)?;
                    let (n_hat_g, area_jac) = face_outward_normal(triad, gp.t_xi_g, gp.t_eta_g, elem_label, cf.face_idx, ave_x2)?;
                    let t_da_g = face_traction_da(
                        follower_finite_strain,
                        &face_xyz_def_g,
                        &gp.dxi_f,
                        &gp.deta_f,
                        cf,
                        gp.xyz_g,
                        n_hat_g,
                        area_jac,
                        scale,
                        elem_label,
                    )?;
                    let t_da_l = triad.vector_to_local(t_da_g);
                    let (du_dx1, du_dx3) = displacement_gradients_at_face_gp(
                        entry.kind,
                        &elem_data.xyz_local,
                        &elem_data.u_local,
                        cf.face_idx,
                        xi_f,
                        eta_f,
                        elem_label,
                        curvature,
                    )?;
                    let t_dot_du = t_dot_du_dx1(t_da_l, du_dx1, du_dx3, curvature, triad, gp.xyz_g, front_local_segments);
                    j_face_bar += -t_dot_du * gp.gp_q * w_xi * w_eta;
                }
            }
        }
    }

    Ok(j_face_bar)
}

struct FaceElementData {
    xyz_glob: Vec<[f64; 3]>,
    xyz_local: Vec<[f64; 3]>,
    u_glob: Vec<[f64; 3]>,
    u_local: Vec<[f64; 3]>,
}

fn collect_face_element_data(ctx: &FractureContext, cache: &DomainSubsetCache, triad: &LocalTriad, entry: &ElementEntry) -> Result<FaceElementData> {
    let n_nodes = entry.nodes.len();
    let mut xyz_glob = Vec::with_capacity(n_nodes);
    let mut xyz_local = Vec::with_capacity(n_nodes);
    let mut u_glob = Vec::with_capacity(n_nodes);
    let mut u_local = Vec::with_capacity(n_nodes);
    for &n in &entry.nodes {
        let p_g = ctx.node_coords(n)?;
        xyz_glob.push(p_g);
        xyz_local.push(triad.point_to_local(p_g));
        let u_g = cache.displacement(n).ok_or_else(|| FractureError::InvalidInput(format!("cache missing displacement for node {n}")))?;
        u_glob.push(u_g);
        u_local.push(triad.vector_to_local(u_g));
    }
    Ok(FaceElementData { xyz_glob, xyz_local, u_glob, u_local })
}

fn deformed_face_positions(xyz_glob: &[[f64; 3]], u_glob: &[[f64; 3]], local_face: &[usize], follower_finite_strain: bool) -> Vec<[f64; 3]> {
    if !follower_finite_strain || local_face.is_empty() {
        return Vec::new();
    }
    let p0 = xyz_glob[local_face[0]];
    let u0 = u_glob[local_face[0]];
    local_face
        .iter()
        .map(|&li| {
            let p = xyz_glob[li];
            let u = u_glob[li];
            [(p[0] - p0[0]) + (u[0] - u0[0]), (p[1] - p0[1]) + (u[1] - u0[1]), (p[2] - p0[2]) + (u[2] - u0[2])]
        })
        .collect()
}

struct FaceGp {
    xyz_g: [f64; 3],
    t_xi_g: [f64; 3],
    t_eta_g: [f64; 3],
    gp_q: f64,
    dxi_f: Vec<f64>,
    deta_f: Vec<f64>,
}

fn face_gp_interpolation(face_xyz_g: &[[f64; 3]], face_n: usize, xi_f: f64, eta_f: f64, q_face: &[f64]) -> Result<FaceGp> {
    let (n_f, dxi_f, deta_f) = quad_face_shape(face_n, xi_f, eta_f)?;
    let mut xyz_g = [0.0_f64; 3];
    let mut t_xi_g = [0.0_f64; 3];
    let mut t_eta_g = [0.0_f64; 3];
    let mut gp_q = 0.0_f64;
    let p0 = face_xyz_g[0];
    for (i, ((&p, &ni), (&dxi_i, &deta_i))) in face_xyz_g.iter().zip(&n_f).zip(dxi_f.iter().zip(&deta_f)).enumerate() {
        gp_q += ni * q_face[i];
        for k in 0..3 {
            let dp = p[k] - p0[k];
            xyz_g[k] += ni * p[k];
            t_xi_g[k] += dxi_i * dp;
            t_eta_g[k] += deta_i * dp;
        }
    }
    Ok(FaceGp { xyz_g, t_xi_g, t_eta_g, gp_q, dxi_f: dxi_f.to_vec(), deta_f: deta_f.to_vec() })
}

fn face_outward_normal(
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
            "inverted or non-crack-plane outward normal {n_hat_l:?} on element {elem_label} face {face_idx} (ave_x2={ave_x2:.3e})"
        )));
    }
    Ok((n_hat_g, area_jac))
}

#[allow(clippy::too_many_arguments)]
fn face_traction_da(
    follower_finite_strain: bool,
    face_xyz_def_g: &[[f64; 3]],
    dxi_f: &[f64],
    deta_f: &[f64],
    cf: &CrackFaceLoad,
    xyz_g: [f64; 3],
    n_hat_g: [f64; 3],
    area_jac: f64,
    scale: f64,
    elem_label: u32,
) -> Result<[f64; 3]> {
    if follower_finite_strain {
        let mut t_xi_def = [0.0_f64; 3];
        let mut t_eta_def = [0.0_f64; 3];
        for (p_def, (&dxi_i, &deta_i)) in face_xyz_def_g.iter().zip(dxi_f.iter().zip(deta_f)) {
            for k in 0..3 {
                t_xi_def[k] += dxi_i * p_def[k];
                t_eta_def[k] += deta_i * p_def[k];
            }
        }
        let cross_def = cross(t_xi_def, t_eta_def);
        let area_def = norm(cross_def);
        if !area_def.is_finite() || area_def <= 0.0 {
            return Err(FractureError::SnapshotError(fem::Error::Degenerate(format!(
                "degenerate deformed crack-face Jacobian on element {elem_label} face {}",
                cf.face_idx
            ))));
        }
        let p_val = match &cf.traction {
            TractionSpec::UniformPressure(p) => *p,
            TractionSpec::Field(FaceTractionField::Pressure(p_fn)) => p_fn(xyz_g),
            _ => {
                return Err(FractureError::InvalidInput(format!(
                    "DeformedFollower crack-face load on element {elem_label} face {} requires scalar pressure",
                    cf.face_idx
                )));
            }
        };
        if !p_val.is_finite() {
            return Err(FractureError::InvalidInput(format!(
                "non-finite crack-face pressure evaluated on element {elem_label} face {}",
                cf.face_idx
            )));
        }
        let t_da = cross_def.map(|c| -scale * p_val * c);
        if t_da.iter().any(|c| !c.is_finite()) {
            return Err(FractureError::InvalidInput(format!(
                "non-finite crack-face traction evaluated on element {elem_label} face {}",
                cf.face_idx
            )));
        }
        Ok(t_da)
    } else {
        let t_g = cf.traction.evaluate_traction(xyz_g, n_hat_g).map(|c| c * scale);
        if t_g.iter().any(|c| !c.is_finite()) {
            return Err(FractureError::InvalidInput(format!(
                "non-finite crack-face traction evaluated on element {elem_label} face {}",
                cf.face_idx
            )));
        }
        let t_da = t_g.map(|c| c * area_jac);
        if t_da.iter().any(|c| !c.is_finite()) {
            return Err(FractureError::InvalidInput(format!(
                "non-finite crack-face traction evaluated on element {elem_label} face {}",
                cf.face_idx
            )));
        }
        Ok(t_da)
    }
}

#[allow(clippy::too_many_arguments)]
fn displacement_gradients_at_face_gp(
    kind: ElementKind,
    xyz_local: &[[f64; 3]],
    u_local: &[[f64; 3]],
    face_idx: usize,
    xi_f: f64,
    eta_f: f64,
    elem_label: u32,
    curvature: &CurvatureFit,
) -> Result<([f64; 3], [f64; 3])> {
    let xi_3d = face_to_hex_xi(face_idx, xi_f, eta_f)?;
    let shape = match kind {
        ElementKind::Hex8 => hex8(xi_3d),
        ElementKind::Hex20 => hex20(xi_3d),
        other => {
            return Err(FractureError::InvalidInput(format!("unsupported element kind {other:?}")));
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
        return Err(FractureError::SnapshotError(fem::Error::Degenerate(format!("singular Jacobian in element {elem_label}"))));
    };
    if !det_j.is_finite() || det_j <= 0.0 || jac_inv.iter().flatten().any(|v| !v.is_finite()) {
        return Err(FractureError::SnapshotError(fem::Error::Degenerate(format!(
            "non-positive or non-finite det(J)={det_j:.3e} in element {elem_label}"
        ))));
    }

    let mut du_dx1 = [0.0_f64; 3];
    let mut du_dx3 = [0.0_f64; 3];
    for (a, &dn) in shape.derivatives().iter().enumerate() {
        let dn_dx0 = dn[0] * jac_inv[0][0] + dn[1] * jac_inv[1][0] + dn[2] * jac_inv[2][0];
        du_dx1[0] += dn_dx0 * u_local[a][0];
        du_dx1[1] += dn_dx0 * u_local[a][1];
        du_dx1[2] += dn_dx0 * u_local[a][2];

        if !matches!(curvature, CurvatureFit::Straight) {
            let dn_dx2 = dn[0] * jac_inv[0][2] + dn[1] * jac_inv[1][2] + dn[2] * jac_inv[2][2];
            du_dx3[0] += dn_dx2 * u_local[a][0];
            du_dx3[1] += dn_dx2 * u_local[a][1];
            du_dx3[2] += dn_dx2 * u_local[a][2];
        }
    }
    Ok((du_dx1, du_dx3))
}

fn t_dot_du_dx1(
    t_da_l: [f64; 3],
    du_dx1: [f64; 3],
    du_dx3: [f64; 3],
    curvature: &CurvatureFit,
    triad: &LocalTriad,
    xyz_g: [f64; 3],
    front_local_segments: &[([f64; 3], [f64; 3])],
) -> f64 {
    if matches!(curvature, CurvatureFit::Straight) {
        t_da_l[0] * du_dx1[0] + t_da_l[1] * du_dx1[1] + t_da_l[2] * du_dx1[2]
    } else {
        let xyz_l = triad.point_to_local(xyz_g);
        let (_, phi, _) = curvature.project_local(xyz_l, front_local_segments);
        let (s_phi, c_phi) = phi.sin_cos();
        t_da_l[0] * (du_dx1[0] * c_phi + du_dx3[0] * s_phi)
            + t_da_l[1] * (du_dx1[1] * c_phi + du_dx3[1] * s_phi)
            + t_da_l[2] * (du_dx1[2] * c_phi + du_dx3[2] * s_phi)
    }
}

/// Deprecated small-strain wrapper; use [`evaluate_j_face_bar`].
#[deprecated(note = "use evaluate_j_face_bar(..., KinematicsMode::SmallStrain)")]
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
    evaluate_j_face_bar(
        ctx,
        cache,
        triad,
        front,
        curvature,
        front_local_segments,
        ring_plan,
        ring1_elements,
        front_q_order,
        crack_faces_by_elem,
        KinematicsMode::SmallStrain,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::front::{DEFAULT_BOX_TOL_RELAT, FrontOrder, SymmetryPlane};
    use crate::snapshot::analytical::AnalyticalSnapshot;
    use crate::snapshot::context::{CrackFaceLoad, ElementEntry, FaceLoadKinematics, FaceTractionField, LoadSchedule, TractionSpec};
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
            node_xi[mid] = [0.5 * (node_xi[a][0] + node_xi[b][0]), 0.5 * (node_xi[a][1] + node_xi[b][1]), 0.5 * (node_xi[a][2] + node_xi[b][2])];
        }
        const FACE_2D: [(f64, f64); 8] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)];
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
        ctx.elements
            .insert(1, ElementEntry { kind: ElementKind::Hex20, nodes: (1..=20).collect(), rule: Rule::Hex(3), young: 200_000.0, poisson: 0.3 });
        ctx.crack_faces.push(CrackFaceLoad {
            elem_label: 1,
            face_idx,
            traction,
            schedule: LoadSchedule::GlobalLoadFactor,
            kinematics: FaceLoadKinematics::ReferenceDead,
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
        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let front =
            CrackFront::build(&ctx, vec![2, 18, 6], false, FrontOrder::Quadratic, [0.0, 1.0, 0.0], SymmetryPlane::None, DEFAULT_BOX_TOL_RELAT)?;
        let ring_plan = RingPlan { ring: 1, elements: vec![1], peak_nodes: BTreeSet::from([2, 6]), zero_sheet_nodes: BTreeSet::new() };
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);

        let j_face = evaluate_j_face_bar(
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
            KinematicsMode::SmallStrain,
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
        let ring_plan_bad = RingPlan { ring: 1, elements: vec![1], peak_nodes: BTreeSet::from([3, 7]), zero_sheet_nodes: BTreeSet::new() };
        let err = evaluate_j_face_bar(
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
            KinematicsMode::SmallStrain,
        );
        assert!(matches!(err, Err(FractureError::InvalidInput(_))));
        Ok(())
    }

    #[test]
    fn finite_strain_j_face_reference_dead_deformed_follower_and_degenerate() -> Result<()> {
        let mut ctx_dead = single_hex20_crack_face_ctx(2, TractionSpec::UniformPressure(10.0));
        ctx_dead.crack_faces[0].kinematics = FaceLoadKinematics::ReferenceDead;

        let mut ctx_fol = single_hex20_crack_face_ctx(2, TractionSpec::UniformPressure(10.0));
        ctx_fol.crack_faces[0].kinematics = FaceLoadKinematics::DeformedFollower;

        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let front =
            CrackFront::build(&ctx_dead, vec![2, 18, 6], false, FrontOrder::Quadratic, [0.0, 1.0, 0.0], SymmetryPlane::None, DEFAULT_BOX_TOL_RELAT)?;
        let ring_plan = RingPlan { ring: 1, elements: vec![1], peak_nodes: BTreeSet::from([2, 6]), zero_sheet_nodes: BTreeSet::new() };
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);

        // Rotate/stretch the crack face: u = [0, 0.2 * x, 0.5 * z] -> t_xi_def = [1, 0.2, 0], t_eta_def = [0, 0, 1.5].
        // cross_def = t_xi_def x t_eta_def = [0.3, -1.5, 0] (vs reference [0, -1, 0]).
        // du_dx1 = [0, 0.2, 0] -> t_da_l . du_dx1 = (-10 * -1.5) * 0.2 = 3.0 (vs 2.0 for ReferenceDead).
        let snap = AnalyticalSnapshot::from_fields(
            &ctx_dead,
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
            |xyz| [0.0, 0.2 * xyz[0], 0.5 * xyz[2]],
        )?;
        let cache = DomainSubsetCache::populate(&ctx_dead, &[1], &snap)?;

        let j_dead = evaluate_j_face_bar(
            &ctx_dead,
            &cache,
            &triad,
            &front,
            &CurvatureFit::Straight,
            &[],
            &ring_plan,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            &by_elem,
            KinematicsMode::FiniteStrain,
        )?;
        let j_fol = evaluate_j_face_bar(
            &ctx_fol,
            &cache,
            &triad,
            &front,
            &CurvatureFit::Straight,
            &[],
            &ring_plan,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            &by_elem,
            KinematicsMode::FiniteStrain,
        )?;
        // int_0^1 int_{-2}^0 (1 + x/2) dx dz = 1.0
        assert!((j_dead - (-2.0)).abs() < 1e-12, "j_dead={j_dead}");
        assert!((j_fol - (-3.0)).abs() < 1e-12, "j_fol={j_fol}");

        // Degenerate deformed face Jacobian: u_z = -z collapses deformed face to zero area.
        let snap_deg = AnalyticalSnapshot::from_fields(
            &ctx_fol,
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
            |xyz| [0.0, 0.0, -xyz[2]],
        )?;
        let cache_deg = DomainSubsetCache::populate(&ctx_fol, &[1], &snap_deg)?;
        let err_deg = evaluate_j_face_bar(
            &ctx_fol,
            &cache_deg,
            &triad,
            &front,
            &CurvatureFit::Straight,
            &[],
            &ring_plan,
            &BTreeSet::from([1]),
            FrontQOrder::Linear,
            &by_elem,
            KinematicsMode::FiniteStrain,
        );
        assert!(matches!(err_deg, Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))));
        Ok(())
    }

    fn quarter_elliptical_hex20_ctx(
        a: f64,
        c: f64,
        rho_in: f64,
        theta0: f64,
        theta1: f64,
        h: f64,
        traction: TractionSpec,
        collapse_quarter_point: bool,
    ) -> FractureContext {
        let mut ctx = FractureContext::default();
        let rho_m = if collapse_quarter_point { 0.75 * 1.0 + 0.25 * rho_in } else { 0.5 * (rho_in + 1.0) };
        let theta_m = 0.5 * (theta0 + theta1);
        let pt = |rho: f64, y: f64, th: f64| [a * rho * th.cos(), y, c * rho * th.sin()];
        // For CollapsedQuarterPoint wedges, keep the outer circumferential mid-side at the
        // straight chord midpoint (delta = 0) per Doc B2's Ring-1 rule.
        let inner_mid = if collapse_quarter_point {
            let p0 = pt(rho_in, 0.0, theta0);
            let p1 = pt(rho_in, 0.0, theta1);
            [0.5 * (p0[0] + p1[0]), 0.0, 0.5 * (p0[2] + p1[2])]
        } else {
            pt(rho_in, 0.0, theta_m)
        };
        let inner_mid_top = [inner_mid[0], h, inner_mid[2]];

        let coords = [
            pt(rho_in, 0.0, theta0),  // 0
            pt(1.0, 0.0, theta0),     // 1
            pt(1.0, h, theta0),       // 2
            pt(rho_in, h, theta0),    // 3
            pt(rho_in, 0.0, theta1),  // 4
            pt(1.0, 0.0, theta1),     // 5
            pt(1.0, h, theta1),       // 6
            pt(rho_in, h, theta1),    // 7
            pt(rho_m, 0.0, theta0),   // 8
            pt(1.0, 0.5 * h, theta0), // 9
            pt(rho_m, h, theta0),     // 10
            pt(rho_in, 0.5 * h, theta0),
            pt(rho_m, 0.0, theta1),   // 12
            pt(1.0, 0.5 * h, theta1), // 13
            pt(rho_m, h, theta1),     // 14
            pt(rho_in, 0.5 * h, theta1),
            inner_mid,             // 16
            pt(1.0, 0.0, theta_m), // 17
            pt(1.0, h, theta_m),   // 18
            inner_mid_top,         // 19
        ];
        for (i, &xyz) in coords.iter().enumerate() {
            ctx.nodes.insert((i + 1) as u32, xyz);
        }
        ctx.elements
            .insert(1, ElementEntry { kind: ElementKind::Hex20, nodes: (1..=20).collect(), rule: Rule::Hex(3), young: 200_000.0, poisson: 0.3 });
        ctx.crack_faces.push(CrackFaceLoad {
            elem_label: 1,
            face_idx: 2,
            traction,
            schedule: LoadSchedule::GlobalLoadFactor,
            kinematics: FaceLoadKinematics::ReferenceDead,
        });
        ctx
    }

    fn reference_curved_face_j_bar(
        ctx: &FractureContext,
        triad: &LocalTriad,
        curvature: &CurvatureFit,
        front_local_segments: &[([f64; 3], [f64; 3])],
        q_face: &[f64],
        pressure: impl Fn([f64; 3]) -> f64,
        grad_u_y_global: [f64; 3],
    ) -> Result<f64> {
        let local_face = ElementKind::Hex20.faces()[2];
        let face_xyz_g: Vec<[f64; 3]> = local_face.iter().map(|&li| ctx.nodes[&(li as u32 + 1)]).collect();
        let g4 = gauss_legendre(4);
        let mut total = 0.0_f64;
        for &(eta_f, w_eta) in g4 {
            for &(xi_f, w_xi) in g4 {
                let gp = face_gp_interpolation(&face_xyz_g, local_face.len(), xi_f, eta_f, q_face)?;
                let cross_g = cross(gp.t_xi_g, gp.t_eta_g);
                let area_jac = norm(cross_g);
                let n_hat_g = cross_g.map(|v| v / area_jac);
                // Traction pushes into element: t_g = -p * n_hat_g.
                let p = pressure(gp.xyz_g);
                let t_g = n_hat_g.map(|v| -p * v);
                let xyz_l = triad.point_to_local(gp.xyz_g);
                let (_, phi, _) = curvature.project_local(xyz_l, front_local_segments);
                let (s_phi, c_phi) = phi.sin_cos();
                let e1_tilde_g = [0, 1, 2].map(|k| c_phi * triad.axes[0][k] + s_phi * triad.axes[2][k]);
                let du_y_dx1_tilde = grad_u_y_global[0] * e1_tilde_g[0] + grad_u_y_global[1] * e1_tilde_g[1] + grad_u_y_global[2] * e1_tilde_g[2];
                // u = [0, u_y, 0] in global coordinates, crack plane normal is +Y.
                let t_dot_du = t_g[1] * du_y_dx1_tilde;
                total += -t_dot_du * area_jac * gp.gp_q * w_xi * w_eta;
            }
        }
        Ok(total)
    }

    #[test]
    fn small_strain_j_face_bar_curved_quarter_elliptical_b21_faces() -> Result<()> {
        use crate::frame::curvature::{CurvatureMode, fit_station_curvature};
        use crate::frame::triad::compute_station_tangent;

        // B2.1-style quarter-elliptical front (a = 10 mm, c = 20 mm -> non-constant curvature).
        let a = 0.010;
        let c = 0.020;
        let theta0 = 0.35;
        let theta1 = 0.85;
        let theta_m = 0.5 * (theta0 + theta1);
        let h = 0.002;
        let grad_u = [0.03, 0.0, 0.02];

        let p_fn = |xyz: [f64; 3]| 1.0e6 * (1.0 + 40.0 * xyz[0] + 25.0 * xyz[2]);

        for (collapse_qp, rho_in, front_q_order) in [
            (false, 0.75, FrontQOrder::Linear),
            (false, 0.75, FrontQOrder::Quadratic),
            (true, 0.80, FrontQOrder::Linear),
            (true, 0.80, FrontQOrder::Quadratic),
        ] {
            let ctx =
                quarter_elliptical_hex20_ctx(a, c, rho_in, theta0, theta1, h, TractionSpec::Field(FaceTractionField::pressure(p_fn)), collapse_qp);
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
                |xyz| [0.0, grad_u[0] * xyz[0] + grad_u[2] * xyz[2], 0.0],
            )?;
            let cache = DomainSubsetCache::populate(&ctx, &[1], &snap)?;

            let front =
                CrackFront::build(&ctx, vec![2, 18, 6], false, FrontOrder::Quadratic, [0.0, 1.0, 0.0], SymmetryPlane::None, DEFAULT_BOX_TOL_RELAT)?;
            let origin = ctx.node_coords(18)?;
            let t_raw = compute_station_tangent(&front, &ctx, 1, None)?;
            let hint = [a * theta_m.cos(), 0.0, c * theta_m.sin()];
            let triad = LocalTriad::from_normal_and_tangent(origin, [0.0, 1.0, 0.0], t_raw, hint)?;

            let local_xz: Vec<[f64; 2]> = [2_u32, 18, 6]
                .into_iter()
                .map(|nid| {
                    let p_l = triad.point_to_local(ctx.nodes[&nid]);
                    [p_l[0], p_l[2]]
                })
                .collect();
            let curvature = fit_station_curvature(&local_xz, front.total_length, CurvatureMode::Auto);
            assert!(!matches!(curvature, CurvatureFit::Straight), "quarter-elliptical front must yield curved fit");

            let front_local_segments = vec![
                (triad.point_to_local(ctx.nodes[&2]), triad.point_to_local(ctx.nodes[&18])),
                (triad.point_to_local(ctx.nodes[&18]), triad.point_to_local(ctx.nodes[&6])),
            ];
            let ring_plan = RingPlan { ring: 1, elements: vec![1], peak_nodes: BTreeSet::from([2, 6]), zero_sheet_nodes: BTreeSet::new() };
            let ring1 = if collapse_qp { BTreeSet::from([1]) } else { BTreeSet::new() };
            let mut by_elem = BTreeMap::new();
            by_elem.insert(1, vec![0]);

            let j_face = evaluate_j_face_bar(
                &ctx,
                &cache,
                &triad,
                &front,
                &curvature,
                &front_local_segments,
                &ring_plan,
                &ring1,
                front_q_order,
                &by_elem,
                KinematicsMode::SmallStrain,
            )?;

            let entry = &ctx.elements[&1];
            let xyz_local: Vec<[f64; 3]> = entry.nodes.iter().map(|n| triad.point_to_local(ctx.nodes[n])).collect();
            let q_elem = element_q_values(entry, &xyz_local, &ring_plan, &front, collapse_qp, front_q_order);
            if collapse_qp {
                assert!((q_elem[8] - 0.75).abs() < 1e-12, "quarter-point radial mid-side 8 must have q=0.75");
                assert!((q_elem[12] - 0.75).abs() < 1e-12, "quarter-point radial mid-side 12 must have q=0.75");
            }
            let local_face = ElementKind::Hex20.faces()[2];
            let q_face: Vec<f64> = local_face.iter().map(|&li| q_elem[li]).collect();

            let expected = reference_curved_face_j_bar(&ctx, &triad, &curvature, &front_local_segments, &q_face, p_fn, grad_u)?;
            let rel_err = (j_face - expected).abs() / expected.abs().max(1e-30);
            assert!(
                rel_err < 1e-12,
                "collapse_qp={collapse_qp} order={front_q_order:?}: j_face={j_face:.15e}, expected={expected:.15e}, rel_err={rel_err:.3e}"
            );
            assert!(j_face.is_finite() && j_face.abs() > 0.0);
        }

        // Uniform pressure in an inclined 3D crack plane verifies triad rotation invariance.
        let p0 = 2.5e6;
        let rot_axis = [1.0_f64, 0.0, 0.0];
        let angle = 0.6_f64;
        let (sa, ca) = angle.sin_cos();
        let rot = |v: [f64; 3]| {
            let k = rot_axis;
            let k_dot_v = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
            let k_cross_v = cross(k, v);
            [
                v[0] * ca + k_cross_v[0] * sa + k[0] * k_dot_v * (1.0 - ca),
                v[1] * ca + k_cross_v[1] * sa + k[1] * k_dot_v * (1.0 - ca),
                v[2] * ca + k_cross_v[2] * sa + k[2] * k_dot_v * (1.0 - ca),
            ]
        };

        let ctx_flat = quarter_elliptical_hex20_ctx(a, c, 0.75, theta0, theta1, h, TractionSpec::UniformPressure(p0), false);
        let mut ctx_rot = quarter_elliptical_hex20_ctx(a, c, 0.75, theta0, theta1, h, TractionSpec::UniformPressure(p0), false);
        for xyz in ctx_rot.nodes.values_mut() {
            *xyz = rot(*xyz);
        }
        let inv_rot = |v: [f64; 3]| {
            let k = rot_axis;
            let k_dot_v = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
            let k_cross_v = cross(k, v);
            [
                v[0] * ca - k_cross_v[0] * sa + k[0] * k_dot_v * (1.0 - ca),
                v[1] * ca - k_cross_v[1] * sa + k[1] * k_dot_v * (1.0 - ca),
                v[2] * ca - k_cross_v[2] * sa + k[2] * k_dot_v * (1.0 - ca),
            ]
        };
        let eval_ctx = |ctx_in: &FractureContext, n_plane: [f64; 3], u_fn: &dyn Fn([f64; 3]) -> [f64; 3]| -> Result<f64> {
            let snap = AnalyticalSnapshot::from_fields(
                ctx_in,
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
                u_fn,
            )?;
            let cache = DomainSubsetCache::populate(ctx_in, &[1], &snap)?;
            let front = CrackFront::build(ctx_in, vec![2, 18, 6], false, FrontOrder::Quadratic, n_plane, SymmetryPlane::None, DEFAULT_BOX_TOL_RELAT)?;
            let origin = ctx_in.node_coords(18)?;
            let t_raw = compute_station_tangent(&front, ctx_in, 1, None)?;
            let hint_l = [a * theta_m.cos(), 0.0, c * theta_m.sin()];
            let hint = if n_plane[1] == 1.0 { hint_l } else { rot(hint_l) };
            let triad = LocalTriad::from_normal_and_tangent(origin, n_plane, t_raw, hint)?;
            let local_xz: Vec<[f64; 2]> = [2_u32, 18, 6]
                .into_iter()
                .map(|nid| {
                    let p_l = triad.point_to_local(ctx_in.nodes[&nid]);
                    [p_l[0], p_l[2]]
                })
                .collect();
            let curvature = fit_station_curvature(&local_xz, front.total_length, CurvatureMode::Auto);
            let front_local_segments = vec![
                (triad.point_to_local(ctx_in.nodes[&2]), triad.point_to_local(ctx_in.nodes[&18])),
                (triad.point_to_local(ctx_in.nodes[&18]), triad.point_to_local(ctx_in.nodes[&6])),
            ];
            let ring_plan = RingPlan { ring: 1, elements: vec![1], peak_nodes: BTreeSet::from([2, 6]), zero_sheet_nodes: BTreeSet::new() };
            let mut by_elem = BTreeMap::new();
            by_elem.insert(1, vec![0]);
            evaluate_j_face_bar(
                ctx_in,
                &cache,
                &triad,
                &front,
                &curvature,
                &front_local_segments,
                &ring_plan,
                &BTreeSet::new(),
                FrontQOrder::Quadratic,
                &by_elem,
                KinematicsMode::SmallStrain,
            )
        };
        let u_flat = |xyz: [f64; 3]| [0.0, grad_u[0] * xyz[0] + grad_u[2] * xyz[2], 0.0];
        let u_rot = |xyz: [f64; 3]| rot(u_flat(inv_rot(xyz)));
        let j_flat = eval_ctx(&ctx_flat, [0.0, 1.0, 0.0], &u_flat)?;
        let j_rot = eval_ctx(&ctx_rot, rot([0.0, 1.0, 0.0]), &u_rot)?;
        let rot_rel = (j_flat - j_rot).abs() / j_flat.abs().max(1e-30);
        assert!(rot_rel < 1e-12, "inclined crack-plane rotation mismatch: j_flat={j_flat:.15e}, j_rot={j_rot:.15e}, rel={rot_rel:.3e}");
        Ok(())
    }

    #[test]
    fn j_face_rejects_non_finite_traction_and_nan_jacobian() -> Result<()> {
        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let ring_plan = RingPlan { ring: 1, elements: vec![1], peak_nodes: BTreeSet::from([2, 6]), zero_sheet_nodes: BTreeSet::new() };
        let mut by_elem = BTreeMap::new();
        by_elem.insert(1, vec![0]);

        for (kin, mode) in
            [(FaceLoadKinematics::ReferenceDead, KinematicsMode::SmallStrain), (FaceLoadKinematics::DeformedFollower, KinematicsMode::FiniteStrain)]
        {
            let mut ctx = single_hex20_crack_face_ctx(2, TractionSpec::Field(FaceTractionField::pressure(|_| f64::NAN)));
            ctx.crack_faces[0].kinematics = kin;
            let front =
                CrackFront::build(&ctx, vec![2, 18, 6], false, FrontOrder::Quadratic, [0.0, 1.0, 0.0], SymmetryPlane::None, DEFAULT_BOX_TOL_RELAT)?;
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
            assert!(matches!(
                evaluate_j_face_bar(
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
                    mode,
                ),
                Err(FractureError::InvalidInput(msg)) if msg.contains("non-finite")
            ));
        }

        let mut xyz_nan = vec![[0.0_f64; 3]; 8];
        xyz_nan[0][0] = f64::NAN;
        let u_zero = vec![[0.0_f64; 3]; 8];
        assert!(matches!(
            displacement_gradients_at_face_gp(ElementKind::Hex8, &xyz_nan, &u_zero, 2, 0.0, 0.0, 1, &CurvatureFit::Straight),
            Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))
        ));
        Ok(())
    }
}
