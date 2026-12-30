//! Mechanical domain `J`-integral volume quadrature (`dielem_a.f`, small-strain & `geonl`).

use std::collections::{BTreeMap, BTreeSet};

use fem::dense::inverse3;
use fem::shape::{hex8, hex20};
use fem::snapshot::GaussPointData;
use model::ElementKind;

use crate::domain::q_field::{FrontQOrder, element_q_values};
use crate::domain::rings::RingPlan;
use crate::error::{FractureError, Result};
use crate::frame::curvature::{CurvatureFit, rotate_mat3_to_moving_triad};
use crate::frame::front::CrackFront;
use crate::frame::triad::LocalTriad;
use crate::result::KinematicsMode;
use crate::snapshot::baseline::InitialStateBaseline;
use crate::snapshot::context::{DomainSubsetCache, ElementEntry, FractureContext};

/// Pre-extrapolated inputs for WARP3D Appendix K `J7 + J8` (`ResidualFormulation::InitialStateJ7J8`).
pub struct J7J8Inputs<'a> {
    pub baseline: Option<&'a InitialStateBaseline>,
    pub nodal_w_eff: &'a BTreeMap<u32, f64>,
    pub nodal_total_strain: &'a BTreeMap<u32, [f64; 6]>,
    pub omit_front_elems: bool,
    pub front_elements: &'a BTreeSet<u32>,
}

/// Unnormalized small-strain volume `J`-integral contributions (`dielem_a.f`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SmallStrainVolumeJBar {
    pub j_mech_bar: f64,
    pub j_therm_bar: f64,
    pub j_init_bar: f64,
}

/// Integrate unnormalized small-strain mechanical domain integral `J_mech_bar`
/// over `ring_plan.elements` in deterministic sorted `elem_label` and GP order.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_small_strain_j_mech_bar(
    ctx: &FractureContext,
    cache: &DomainSubsetCache,
    triad: &LocalTriad,
    front: &CrackFront,
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
    ring_plan: &RingPlan,
    ring1_elements: &BTreeSet<u32>,
    front_q_order: FrontQOrder,
) -> Result<f64> {
    evaluate_small_strain_j_volume_bar(
        ctx,
        cache,
        triad,
        front,
        curvature,
        front_local_segments,
        ring_plan,
        ring1_elements,
        front_q_order,
        None,
        None,
        None,
    )
    .map(|v| v.j_mech_bar)
}

/// Integrate unnormalized finite-strain mechanical domain integral `J_mech_bar`
/// over `ring_plan.elements` in deterministic sorted `elem_label` and GP order
/// (`dielem_a.f` `geonl = true`, reference configuration `V_0` with PK1 stress `P`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_finite_strain_j_mech_bar(
    ctx: &FractureContext,
    cache: &DomainSubsetCache,
    triad: &LocalTriad,
    front: &CrackFront,
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
    ring_plan: &RingPlan,
    ring1_elements: &BTreeSet<u32>,
    front_q_order: FrontQOrder,
) -> Result<f64> {
    evaluate_j_volume_bar_inner(
        ctx,
        cache,
        triad,
        front,
        curvature,
        front_local_segments,
        ring_plan,
        ring1_elements,
        front_q_order,
        None,
        None,
        None,
        KinematicsMode::FiniteStrain,
    )
    .map(|v| v.j_mech_bar)
}

/// Integrate unnormalized small-strain volume domain integrals (`J_mech_bar`,
/// `J_therm_bar`, `J_init_bar`) over `ring_plan.elements` in deterministic sorted
/// `elem_label` and GP order (`dielem_a.f` `J1+J2`, `J6`, and `J7+J8`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_small_strain_j_volume_bar(
    ctx: &FractureContext,
    cache: &DomainSubsetCache,
    triad: &LocalTriad,
    front: &CrackFront,
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
    ring_plan: &RingPlan,
    ring1_elements: &BTreeSet<u32>,
    front_q_order: FrontQOrder,
    nodal_eps_thermal: Option<&BTreeMap<u32, [f64; 6]>>,
    nodal_eps_initial: Option<&BTreeMap<u32, [f64; 6]>>,
    j7_j8: Option<&J7J8Inputs<'_>>,
) -> Result<SmallStrainVolumeJBar> {
    evaluate_j_volume_bar_inner(
        ctx,
        cache,
        triad,
        front,
        curvature,
        front_local_segments,
        ring_plan,
        ring1_elements,
        front_q_order,
        nodal_eps_thermal,
        nodal_eps_initial,
        j7_j8,
        KinematicsMode::SmallStrain,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_j_volume_bar_inner(
    ctx: &FractureContext,
    cache: &DomainSubsetCache,
    triad: &LocalTriad,
    front: &CrackFront,
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
    ring_plan: &RingPlan,
    ring1_elements: &BTreeSet<u32>,
    front_q_order: FrontQOrder,
    nodal_eps_thermal: Option<&BTreeMap<u32, [f64; 6]>>,
    nodal_eps_initial: Option<&BTreeMap<u32, [f64; 6]>>,
    j7_j8: Option<&J7J8Inputs<'_>>,
    kinematics: KinematicsMode,
) -> Result<SmallStrainVolumeJBar> {
    let mut j_mech_bar = 0.0_f64;
    let mut j_therm_bar = 0.0_f64;
    let mut j_init_bar = 0.0_f64;
    let has_j6 = nodal_eps_thermal.is_some() || nodal_eps_initial.is_some();
    let has_vol_q_terms = has_j6 || j7_j8.is_some();

    for &elem_label in &ring_plan.elements {
        let entry =
            ctx.elements.get(&elem_label).ok_or_else(|| FractureError::InvalidInput(format!("ring plan references missing element {elem_label}")))?;
        let gp_slice = cache
            .gauss_points(elem_label)
            .ok_or_else(|| FractureError::InvalidInput(format!("cache missing Gauss points for element {elem_label}")))?;

        let (xyz_local, u_local) = collect_element_local_data(ctx, cache, triad, entry)?;

        let is_ring1 = ring1_elements.contains(&elem_label);
        let q_elem = element_q_values(entry, &xyz_local, ring_plan, front, is_ring1, front_q_order);

        let q_min = q_elem.iter().copied().fold(f64::INFINITY, f64::min);
        let q_max = q_elem.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let q_is_zero = q_max.abs() <= 1e-15 && q_min.abs() <= 1e-15;
        if q_is_zero {
            continue;
        }
        if !has_vol_q_terms && (q_max - q_min).abs() <= 1e-15 && matches!(curvature, CurvatureFit::Straight) {
            if kinematics == KinematicsMode::FiniteStrain {
                validate_det_f_positive(gp_slice, elem_label)?;
            }
            continue;
        }

        let baseline_wp0_slice = baseline_wp0_slice(j7_j8, elem_label, gp_slice.len())?;

        let skip_j78_elem = j7_j8.is_some_and(|j78| j78.omit_front_elems && j78.front_elements.contains(&elem_label));
        let (elem_w_eff, elem_tot_eps) = collect_j7j8_nodal(j7_j8, entry, skip_j78_elem)?;

        let elem_eps_th = collect_optional_nodal_fields(nodal_eps_thermal, &entry.nodes, "eps_thermal")?;
        let elem_eps_init = collect_optional_nodal_fields(nodal_eps_initial, &entry.nodes, "eps_initial")?;

        let rule_pts = entry.rule.points();
        for (gp_idx, (pt, gp)) in rule_pts.iter().zip(gp_slice.iter()).enumerate() {
            let shape = match entry.kind {
                ElementKind::Hex8 => hex8(pt.xi),
                ElementKind::Hex20 => hex20(pt.xi),
                other => {
                    return Err(FractureError::InvalidInput(format!("unsupported element kind {other:?}")));
                }
            };

            let (jac_inv, det_j) = gp_jacobian_inverse(&xyz_local, shape.derivatives(), elem_label)?;
            let sig = gp_local_stress(triad, gp, kinematics)?;
            let w_eff = if let Some(b_wp0) = baseline_wp0_slice { gp.w_elastic_0 + (gp.w_plastic_0 - b_wp0[gp_idx]) } else { gp.w_mech_0() };

            let (d_mech, d_therm, d_init_j6, d_init_j7j8) = if matches!(curvature, CurvatureFit::Straight) {
                straight_gp_j_contributions(
                    &sig,
                    w_eff,
                    shape.derivatives(),
                    &jac_inv,
                    &u_local,
                    &q_elem,
                    shape.values(),
                    &gp.sigma,
                    pt.weight,
                    det_j,
                    has_j6,
                    elem_eps_th.as_deref(),
                    elem_eps_init.as_deref(),
                    elem_w_eff.as_deref(),
                    elem_tot_eps.as_deref(),
                )
            } else {
                curved_gp_j_contributions(
                    &sig,
                    w_eff,
                    shape.derivatives(),
                    &jac_inv,
                    &u_local,
                    &xyz_local,
                    &q_elem,
                    shape.values(),
                    &gp.sigma,
                    pt.weight,
                    det_j,
                    curvature,
                    front_local_segments,
                    elem_label,
                    has_j6,
                    elem_eps_th.as_deref(),
                    elem_eps_init.as_deref(),
                    elem_w_eff.as_deref(),
                    elem_tot_eps.as_deref(),
                )?
            };
            j_mech_bar += d_mech;
            j_therm_bar += d_therm;
            j_init_bar += d_init_j6;
            j_init_bar += d_init_j7j8;
        }
    }

    Ok(SmallStrainVolumeJBar { j_mech_bar, j_therm_bar, j_init_bar })
}

type LocalElementData = (Vec<[f64; 3]>, Vec<[f64; 3]>);
type J7J8NodalFields = (Option<Vec<f64>>, Option<Vec<[f64; 6]>>);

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

fn validate_det_f_positive(gp_slice: &[GaussPointData], elem_label: u32) -> Result<()> {
    for gp in gp_slice {
        let det_f = fem::dense::det3(&gp.f);
        if !det_f.is_finite() || det_f <= 0.0 {
            return Err(FractureError::SnapshotError(fem::Error::Degenerate(format!(
                "non-positive or non-finite det(F)={det_f:.3e} in element {elem_label}"
            ))));
        }
    }
    Ok(())
}

fn baseline_wp0_slice<'a>(j7_j8: Option<&'a J7J8Inputs<'a>>, elem_label: u32, gp_count: usize) -> Result<Option<&'a [f64]>> {
    if let Some(j78) = j7_j8
        && let Some(b) = j78.baseline
    {
        let slice = b.w_plastic_0(elem_label).ok_or_else(|| FractureError::BaselineMismatch(format!("baseline missing element {elem_label}")))?;
        if slice.len() != gp_count {
            return Err(FractureError::BaselineMismatch(format!(
                "element {elem_label} GP count mismatch: baseline={}, snapshot={}",
                slice.len(),
                gp_count
            )));
        }
        Ok(Some(slice))
    } else {
        Ok(None)
    }
}

fn collect_j7j8_nodal(j7_j8: Option<&J7J8Inputs<'_>>, entry: &ElementEntry, skip_j78_elem: bool) -> Result<J7J8NodalFields> {
    if let Some(j78) = j7_j8
        && !skip_j78_elem
    {
        let n_nodes = entry.nodes.len();
        let mut w_vec = Vec::with_capacity(n_nodes);
        let mut eps_vec = Vec::with_capacity(n_nodes);
        for &n in &entry.nodes {
            w_vec.push(j78.nodal_w_eff.get(&n).copied().ok_or_else(|| FractureError::InvalidInput(format!("missing nodal w_eff for node {n}")))?);
            eps_vec.push(
                j78.nodal_total_strain
                    .get(&n)
                    .copied()
                    .ok_or_else(|| FractureError::InvalidInput(format!("missing nodal total_strain for node {n}")))?,
            );
        }
        Ok((Some(w_vec), Some(eps_vec)))
    } else {
        Ok((None, None))
    }
}

fn collect_optional_nodal_fields(map: Option<&BTreeMap<u32, [f64; 6]>>, nodes: &[u32], field_name: &str) -> Result<Option<Vec<[f64; 6]>>> {
    let Some(map) = map else {
        return Ok(None);
    };
    let mut v = Vec::with_capacity(nodes.len());
    for &n in nodes {
        v.push(map.get(&n).copied().ok_or_else(|| FractureError::InvalidInput(format!("missing nodal {field_name} for node {n}")))?);
    }
    Ok(Some(v))
}

fn gp_jacobian_inverse(xyz_local: &[[f64; 3]], derivatives: &[[f64; 3]], elem_label: u32) -> Result<([[f64; 3]; 3], f64)> {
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

fn gp_local_stress(triad: &LocalTriad, gp: &GaussPointData, kinematics: KinematicsMode) -> Result<[[f64; 3]; 3]> {
    Ok(match kinematics {
        KinematicsMode::SmallStrain => triad.voigt_stress_to_local_mat3(&gp.sigma),
        KinematicsMode::FiniteStrain => {
            let p_global = fem::snapshot::pk1_stress(&gp.f, &gp.sigma).map_err(FractureError::SnapshotError)?;
            triad.mat3_to_local(&p_global)
        }
    })
}

fn interp_q_gp(values: &[f64], q_elem: &[f64]) -> f64 {
    let mut q_gp = 0.0_f64;
    for (a, &ni) in values.iter().enumerate() {
        q_gp += ni * q_elem[a];
    }
    q_gp
}

fn voigt_grad_x1(derivatives: &[[f64; 3]], jac_inv: &[[f64; 3]; 3], eps_nodes: &[[f64; 6]]) -> [f64; 6] {
    let mut deps = [0.0_f64; 6];
    for (a, &dn) in derivatives.iter().enumerate() {
        let dn_dx0 = dn[0] * jac_inv[0][0] + dn[1] * jac_inv[1][0] + dn[2] * jac_inv[2][0];
        for c in 0..6 {
            deps[c] += dn_dx0 * eps_nodes[a][c];
        }
    }
    deps
}

fn voigt_grad_moving(derivatives: &[[f64; 3]], jac_inv: &[[f64; 3]; 3], eps_nodes: &[[f64; 6]], c_phi: f64, s_phi: f64) -> [f64; 6] {
    let mut deps = [0.0_f64; 6];
    for (a, &dn) in derivatives.iter().enumerate() {
        let dn_dx0 = dn[0] * jac_inv[0][0] + dn[1] * jac_inv[1][0] + dn[2] * jac_inv[2][0];
        let dn_dx2 = dn[0] * jac_inv[0][2] + dn[1] * jac_inv[1][2] + dn[2] * jac_inv[2][2];
        let dn_d = c_phi * dn_dx0 + s_phi * dn_dx2;
        for c in 0..6 {
            deps[c] += dn_d * eps_nodes[a][c];
        }
    }
    deps
}

fn sig_dot_voigt_deps(sigma_voigt: &[f64; 6], deps: &[f64; 6]) -> f64 {
    let mut sig_deps = 0.0_f64;
    for c in 0..6 {
        sig_deps += sigma_voigt[c] * deps[c];
    }
    sig_deps
}

#[allow(clippy::too_many_arguments)]
fn straight_gp_j_contributions(
    sig: &[[f64; 3]; 3],
    w_eff: f64,
    derivatives: &[[f64; 3]],
    jac_inv: &[[f64; 3]; 3],
    u_local: &[[f64; 3]],
    q_elem: &[f64],
    values: &[f64],
    gp_sigma: &[f64; 6],
    pt_weight: f64,
    det_j: f64,
    has_j6: bool,
    elem_eps_th: Option<&[[f64; 6]]>,
    elem_eps_init: Option<&[[f64; 6]]>,
    elem_w_eff: Option<&[f64]>,
    elem_tot_eps: Option<&[[f64; 6]]>,
) -> (f64, f64, f64, f64) {
    let mut du_dx1 = [0.0_f64; 3];
    let mut dq_dx = [0.0_f64; 3];
    for (a, &dn) in derivatives.iter().enumerate() {
        let dn_dx0 = dn[0] * jac_inv[0][0] + dn[1] * jac_inv[1][0] + dn[2] * jac_inv[2][0];
        let dn_dx1 = dn[0] * jac_inv[0][1] + dn[1] * jac_inv[1][1] + dn[2] * jac_inv[2][1];
        let dn_dx2 = dn[0] * jac_inv[0][2] + dn[1] * jac_inv[1][2] + dn[2] * jac_inv[2][2];

        du_dx1[0] += dn_dx0 * u_local[a][0];
        du_dx1[1] += dn_dx0 * u_local[a][1];
        du_dx1[2] += dn_dx0 * u_local[a][2];

        dq_dx[0] += dn_dx0 * q_elem[a];
        dq_dx[1] += dn_dx1 * q_elem[a];
        dq_dx[2] += dn_dx2 * q_elem[a];
    }

    let j1 = -w_eff * dq_dx[0];
    let mut j2 = 0.0_f64;
    for j in 0..3 {
        let sig_dq = sig[j][0] * dq_dx[0] + sig[j][1] * dq_dx[1] + sig[j][2] * dq_dx[2];
        j2 += sig_dq * du_dx1[j];
    }
    let d_mech = (j1 + j2) * pt_weight * det_j;

    let mut d_therm = 0.0_f64;
    let mut d_init_j6 = 0.0_f64;
    let mut d_init_j7j8 = 0.0_f64;
    if has_j6 {
        let q_gp = interp_q_gp(values, q_elem);
        if let Some(eps_nodes) = elem_eps_th {
            let deps = voigt_grad_x1(derivatives, jac_inv, eps_nodes);
            let sig_deps = sig_dot_voigt_deps(gp_sigma, &deps);
            d_therm = sig_deps * q_gp * pt_weight * det_j;
        }
        if let Some(eps_nodes) = elem_eps_init {
            let deps = voigt_grad_x1(derivatives, jac_inv, eps_nodes);
            let sig_deps = sig_dot_voigt_deps(gp_sigma, &deps);
            d_init_j6 = sig_deps * q_gp * pt_weight * det_j;
        }
    }
    if let (Some(w_nodes), Some(eps_nodes)) = (elem_w_eff, elem_tot_eps) {
        let q_gp = interp_q_gp(values, q_elem);
        let mut deps = [0.0_f64; 6];
        let mut dw_dx1 = 0.0_f64;
        for (a, &dn) in derivatives.iter().enumerate() {
            let dn_dx0 = dn[0] * jac_inv[0][0] + dn[1] * jac_inv[1][0] + dn[2] * jac_inv[2][0];
            dw_dx1 += dn_dx0 * w_nodes[a];
            for c in 0..6 {
                deps[c] += dn_dx0 * eps_nodes[a][c];
            }
        }
        let sig_deps = sig_dot_voigt_deps(gp_sigma, &deps);
        d_init_j7j8 = (sig_deps - dw_dx1) * q_gp * pt_weight * det_j;
    }
    (d_mech, d_therm, d_init_j6, d_init_j7j8)
}

#[allow(clippy::too_many_arguments)]
fn curved_gp_j_contributions(
    sig: &[[f64; 3]; 3],
    w_eff: f64,
    derivatives: &[[f64; 3]],
    jac_inv: &[[f64; 3]; 3],
    u_local: &[[f64; 3]],
    xyz_local: &[[f64; 3]],
    q_elem: &[f64],
    values: &[f64],
    gp_sigma: &[f64; 6],
    pt_weight: f64,
    det_j: f64,
    curvature: &CurvatureFit,
    front_local_segments: &[([f64; 3], [f64; 3])],
    elem_label: u32,
    has_j6: bool,
    elem_eps_th: Option<&[[f64; 6]]>,
    elem_eps_init: Option<&[[f64; 6]]>,
    elem_w_eff: Option<&[f64]>,
    elem_tot_eps: Option<&[[f64; 6]]>,
) -> Result<(f64, f64, f64, f64)> {
    let mut xyz_gp_local = [0.0_f64; 3];
    let mut q_gp = 0.0_f64;
    for (a, &ni) in values.iter().enumerate() {
        xyz_gp_local[0] += ni * xyz_local[a][0];
        xyz_gp_local[1] += ni * xyz_local[a][1];
        xyz_gp_local[2] += ni * xyz_local[a][2];
        q_gp += ni * q_elem[a];
    }

    let mut grad_u = [[0.0_f64; 3]; 3];
    let mut dq_dx = [0.0_f64; 3];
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
    }

    let (x_signed, phi, kappa_local) = curvature.project_local(xyz_gp_local, front_local_segments);
    let kappa_over_h3 = if kappa_local == 0.0 {
        0.0
    } else {
        let h3 = 1.0 + kappa_local * x_signed;
        if !h3.is_finite() || h3 <= 1.0e-12 {
            return Err(FractureError::DegenerateFront(format!(
                "degenerate curvilinear metric h3={h3:.3e} (kappa={kappa_local:.3e}, x_signed={x_signed:.3e}) in element {elem_label}"
            )));
        }
        kappa_local / h3
    };

    let (s_phi, c_phi) = phi.sin_cos();
    let dq_tilde = [c_phi * dq_dx[0] + s_phi * dq_dx[2], dq_dx[1], -s_phi * dq_dx[0] + c_phi * dq_dx[2]];
    let sig_tilde = rotate_mat3_to_moving_triad(*sig, c_phi, s_phi);
    let grad_u_tilde = rotate_mat3_to_moving_triad(grad_u, c_phi, s_phi);

    let j1 = -w_eff * dq_tilde[0];
    let mut j2 = 0.0_f64;
    for j in 0..3 {
        let sig_dq = sig_tilde[j][0] * dq_tilde[0] + sig_tilde[j][1] * dq_tilde[1] + sig_tilde[j][2] * dq_tilde[2];
        j2 += sig_dq * grad_u_tilde[j][0];
    }
    let j_curv = kappa_over_h3
        * q_gp
        * (sig_tilde[0][2] * grad_u_tilde[0][2] + sig_tilde[1][2] * grad_u_tilde[1][2] + sig_tilde[2][2] * grad_u_tilde[2][2] - w_eff);

    let d_mech = (j1 + j2 + j_curv) * pt_weight * det_j;

    let mut d_therm = 0.0_f64;
    let mut d_init_j6 = 0.0_f64;
    let mut d_init_j7j8 = 0.0_f64;
    if has_j6 {
        if let Some(eps_nodes) = elem_eps_th {
            let deps = voigt_grad_moving(derivatives, jac_inv, eps_nodes, c_phi, s_phi);
            let sig_deps = sig_dot_voigt_deps(gp_sigma, &deps);
            d_therm = sig_deps * q_gp * pt_weight * det_j;
        }
        if let Some(eps_nodes) = elem_eps_init {
            let deps = voigt_grad_moving(derivatives, jac_inv, eps_nodes, c_phi, s_phi);
            let sig_deps = sig_dot_voigt_deps(gp_sigma, &deps);
            d_init_j6 = sig_deps * q_gp * pt_weight * det_j;
        }
    }
    if let (Some(w_nodes), Some(eps_nodes)) = (elem_w_eff, elem_tot_eps) {
        let mut deps = [0.0_f64; 6];
        let mut dw_dx1 = 0.0_f64;
        for (a, &dn) in derivatives.iter().enumerate() {
            let dn_dx0 = dn[0] * jac_inv[0][0] + dn[1] * jac_inv[1][0] + dn[2] * jac_inv[2][0];
            let dn_dx2 = dn[0] * jac_inv[0][2] + dn[1] * jac_inv[1][2] + dn[2] * jac_inv[2][2];
            let dn_d = c_phi * dn_dx0 + s_phi * dn_dx2;
            dw_dx1 += dn_d * w_nodes[a];
            for c in 0..6 {
                deps[c] += dn_d * eps_nodes[a][c];
            }
        }
        let sig_deps = sig_dot_voigt_deps(gp_sigma, &deps);
        d_init_j7j8 = (sig_deps - dw_dx1) * q_gp * pt_weight * det_j;
    }
    Ok((d_mech, d_therm, d_init_j6, d_init_j7j8))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gp_jacobian_inverse_rejects_nan_and_inverted_element() {
        let shape = hex8([0.0, 0.0, 0.0]);
        let mut xyz_nan =
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]];
        xyz_nan[0][0] = f64::NAN;
        assert!(matches!(gp_jacobian_inverse(&xyz_nan, shape.derivatives(), 1), Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))));

        let xyz_inv =
            [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(gp_jacobian_inverse(&xyz_inv, shape.derivatives(), 1), Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))));
    }
}
