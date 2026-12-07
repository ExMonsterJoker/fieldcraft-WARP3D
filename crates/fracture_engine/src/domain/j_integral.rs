//! Mechanical domain `J`-integral volume quadrature (`dielem_a.f`, small-strain & `geonl`).

use std::collections::{BTreeMap, BTreeSet};

use fem::dense::inverse3;
use fem::shape::{hex8, hex20};
use model::ElementKind;

use crate::domain::q_field::{FrontQOrder, element_q_values};
use crate::domain::rings::RingPlan;
use crate::frame::curvature::{CurvatureFit, rotate_mat3_to_moving_triad};
use crate::frame::front::CrackFront;
use crate::frame::triad::LocalTriad;
use crate::result::KinematicsMode;
use crate::snapshot::baseline::InitialStateBaseline;
use crate::snapshot::context::{DomainSubsetCache, FractureContext};
use crate::{FractureError, Result};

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
        let entry = ctx.elements.get(&elem_label).ok_or_else(|| {
            FractureError::InvalidInput(format!("ring plan references missing element {elem_label}"))
        })?;
        let gp_slice = cache.gauss_points(elem_label).ok_or_else(|| {
            FractureError::InvalidInput(format!("cache missing Gauss points for element {elem_label}"))
        })?;

        let n_nodes = entry.nodes.len();
        let mut xyz_local = Vec::with_capacity(n_nodes);
        let mut u_local = Vec::with_capacity(n_nodes);
        for &n in &entry.nodes {
            xyz_local.push(triad.point_to_local(ctx.node_coords(n)?));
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

        let q_min = q_elem.iter().copied().fold(f64::INFINITY, f64::min);
        let q_max = q_elem.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let q_is_zero = q_max.abs() <= 1e-15 && q_min.abs() <= 1e-15;
        if q_is_zero {
            continue;
        }
        if !has_vol_q_terms
            && (q_max - q_min).abs() <= 1e-15
            && matches!(curvature, CurvatureFit::Straight)
        {
            if kinematics == KinematicsMode::FiniteStrain {
                for gp in gp_slice {
                    let det_f = fem::dense::det3(&gp.f);
                    if !det_f.is_finite() || det_f <= 0.0 {
                        return Err(FractureError::SnapshotError(fem::Error::Degenerate(
                            format!(
                                "non-positive or non-finite det(F)={det_f:.3e} in element {elem_label}"
                            ),
                        )));
                    }
                }
            }
            continue;
        }

        let baseline_wp0_slice = if let Some(j78) = j7_j8
            && let Some(b) = j78.baseline
        {
            let slice = b.w_plastic_0(elem_label).ok_or_else(|| {
                FractureError::BaselineMismatch(format!(
                    "baseline missing element {elem_label}"
                ))
            })?;
            if slice.len() != gp_slice.len() {
                return Err(FractureError::BaselineMismatch(format!(
                    "element {elem_label} GP count mismatch: baseline={}, snapshot={}",
                    slice.len(),
                    gp_slice.len()
                )));
            }
            Some(slice)
        } else {
            None
        };

        let skip_j78_elem = j7_j8.is_some_and(|j78| {
            j78.omit_front_elems && j78.front_elements.contains(&elem_label)
        });
        let (elem_w_eff, elem_tot_eps) = if let Some(j78) = j7_j8
            && !skip_j78_elem
        {
            let mut w_vec = Vec::with_capacity(n_nodes);
            let mut eps_vec = Vec::with_capacity(n_nodes);
            for &n in &entry.nodes {
                w_vec.push(j78.nodal_w_eff.get(&n).copied().ok_or_else(|| {
                    FractureError::InvalidInput(format!("missing nodal w_eff for node {n}"))
                })?);
                eps_vec.push(j78.nodal_total_strain.get(&n).copied().ok_or_else(|| {
                    FractureError::InvalidInput(format!("missing nodal total_strain for node {n}"))
                })?);
            }
            (Some(w_vec), Some(eps_vec))
        } else {
            (None, None)
        };

        let elem_eps_th = if let Some(map) = nodal_eps_thermal {
            let mut v = Vec::with_capacity(n_nodes);
            for &n in &entry.nodes {
                v.push(map.get(&n).copied().ok_or_else(|| {
                    FractureError::InvalidInput(format!(
                        "missing nodal eps_thermal for node {n}"
                    ))
                })?);
            }
            Some(v)
        } else {
            None
        };
        let elem_eps_init = if let Some(map) = nodal_eps_initial {
            let mut v = Vec::with_capacity(n_nodes);
            for &n in &entry.nodes {
                v.push(map.get(&n).copied().ok_or_else(|| {
                    FractureError::InvalidInput(format!(
                        "missing nodal eps_initial for node {n}"
                    ))
                })?);
            }
            Some(v)
        } else {
            None
        };

        let rule_pts = entry.rule.points();
        for (gp_idx, (pt, gp)) in rule_pts.iter().zip(gp_slice.iter()).enumerate() {
            let shape = match entry.kind {
                ElementKind::Hex8 => hex8(pt.xi),
                ElementKind::Hex20 => hex20(pt.xi),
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

            let sig = match kinematics {
                KinematicsMode::SmallStrain => triad.voigt_stress_to_local_mat3(&gp.sigma),
                KinematicsMode::FiniteStrain => {
                    let p_global = fem::snapshot::pk1_stress(&gp.f, &gp.sigma)
                        .map_err(FractureError::SnapshotError)?;
                    triad.mat3_to_local(&p_global)
                }
            };
            let w_eff = if let Some(b_wp0) = baseline_wp0_slice {
                gp.w_elastic_0 + (gp.w_plastic_0 - b_wp0[gp_idx])
            } else {
                gp.w_mech_0()
            };
            if matches!(curvature, CurvatureFit::Straight) {
                let mut du_dx1 = [0.0_f64; 3];
                let mut dq_dx = [0.0_f64; 3];
                for (a, &dn) in shape.derivatives().iter().enumerate() {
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

                j_mech_bar += (j1 + j2) * pt.weight * det_j;

                if has_j6 {
                    let mut q_gp = 0.0_f64;
                    for (a, &ni) in shape.values().iter().enumerate() {
                        q_gp += ni * q_elem[a];
                    }
                    if let Some(ref eps_nodes) = elem_eps_th {
                        let mut deps = [0.0_f64; 6];
                        for (a, &dn) in shape.derivatives().iter().enumerate() {
                            let dn_dx0 = dn[0] * jac_inv[0][0]
                                + dn[1] * jac_inv[1][0]
                                + dn[2] * jac_inv[2][0];
                            for c in 0..6 {
                                deps[c] += dn_dx0 * eps_nodes[a][c];
                            }
                        }
                        let mut sig_deps = 0.0_f64;
                        for c in 0..6 {
                            sig_deps += gp.sigma[c] * deps[c];
                        }
                        j_therm_bar += sig_deps * q_gp * pt.weight * det_j;
                    }
                    if let Some(ref eps_nodes) = elem_eps_init {
                        let mut deps = [0.0_f64; 6];
                        for (a, &dn) in shape.derivatives().iter().enumerate() {
                            let dn_dx0 = dn[0] * jac_inv[0][0]
                                + dn[1] * jac_inv[1][0]
                                + dn[2] * jac_inv[2][0];
                            for c in 0..6 {
                                deps[c] += dn_dx0 * eps_nodes[a][c];
                            }
                        }
                        let mut sig_deps = 0.0_f64;
                        for c in 0..6 {
                            sig_deps += gp.sigma[c] * deps[c];
                        }
                        j_init_bar += sig_deps * q_gp * pt.weight * det_j;
                    }
                }
                if let (Some(w_nodes), Some(eps_nodes)) = (&elem_w_eff, &elem_tot_eps) {
                    let mut q_gp = 0.0_f64;
                    for (a, &ni) in shape.values().iter().enumerate() {
                        q_gp += ni * q_elem[a];
                    }
                    let mut deps = [0.0_f64; 6];
                    let mut dw_dx1 = 0.0_f64;
                    for (a, &dn) in shape.derivatives().iter().enumerate() {
                        let dn_dx0 = dn[0] * jac_inv[0][0]
                            + dn[1] * jac_inv[1][0]
                            + dn[2] * jac_inv[2][0];
                        dw_dx1 += dn_dx0 * w_nodes[a];
                        for c in 0..6 {
                            deps[c] += dn_dx0 * eps_nodes[a][c];
                        }
                    }
                    let mut sig_deps = 0.0_f64;
                    for c in 0..6 {
                        sig_deps += gp.sigma[c] * deps[c];
                    }
                    j_init_bar += (sig_deps - dw_dx1) * q_gp * pt.weight * det_j;
                }
            } else {
                let mut xyz_gp_local = [0.0_f64; 3];
                let mut q_gp = 0.0_f64;
                for (a, &ni) in shape.values().iter().enumerate() {
                    xyz_gp_local[0] += ni * xyz_local[a][0];
                    xyz_gp_local[1] += ni * xyz_local[a][1];
                    xyz_gp_local[2] += ni * xyz_local[a][2];
                    q_gp += ni * q_elem[a];
                }

                let mut grad_u = [[0.0_f64; 3]; 3];
                let mut dq_dx = [0.0_f64; 3];
                for (a, &dn) in shape.derivatives().iter().enumerate() {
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

                let (x_signed, phi, kappa_local) =
                    curvature.project_local(xyz_gp_local, front_local_segments);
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
                let dq_tilde = [
                    c_phi * dq_dx[0] + s_phi * dq_dx[2],
                    dq_dx[1],
                    -s_phi * dq_dx[0] + c_phi * dq_dx[2],
                ];
                let sig_tilde = rotate_mat3_to_moving_triad(sig, c_phi, s_phi);
                let grad_u_tilde = rotate_mat3_to_moving_triad(grad_u, c_phi, s_phi);

                let j1 = -w_eff * dq_tilde[0];
                let mut j2 = 0.0_f64;
                for j in 0..3 {
                    let sig_dq = sig_tilde[j][0] * dq_tilde[0]
                        + sig_tilde[j][1] * dq_tilde[1]
                        + sig_tilde[j][2] * dq_tilde[2];
                    j2 += sig_dq * grad_u_tilde[j][0];
                }
                let j_curv = kappa_over_h3
                    * q_gp
                    * (sig_tilde[0][2] * grad_u_tilde[0][2]
                        + sig_tilde[1][2] * grad_u_tilde[1][2]
                        + sig_tilde[2][2] * grad_u_tilde[2][2]
                        - w_eff);

                j_mech_bar += (j1 + j2 + j_curv) * pt.weight * det_j;

                if has_j6 {
                    if let Some(ref eps_nodes) = elem_eps_th {
                        let mut deps = [0.0_f64; 6];
                        for (a, &dn) in shape.derivatives().iter().enumerate() {
                            let dn_dx0 = dn[0] * jac_inv[0][0]
                                + dn[1] * jac_inv[1][0]
                                + dn[2] * jac_inv[2][0];
                            let dn_dx2 = dn[0] * jac_inv[0][2]
                                + dn[1] * jac_inv[1][2]
                                + dn[2] * jac_inv[2][2];
                            let dn_d = c_phi * dn_dx0 + s_phi * dn_dx2;
                            for c in 0..6 {
                                deps[c] += dn_d * eps_nodes[a][c];
                            }
                        }
                        let mut sig_deps = 0.0_f64;
                        for c in 0..6 {
                            sig_deps += gp.sigma[c] * deps[c];
                        }
                        j_therm_bar += sig_deps * q_gp * pt.weight * det_j;
                    }
                    if let Some(ref eps_nodes) = elem_eps_init {
                        let mut deps = [0.0_f64; 6];
                        for (a, &dn) in shape.derivatives().iter().enumerate() {
                            let dn_dx0 = dn[0] * jac_inv[0][0]
                                + dn[1] * jac_inv[1][0]
                                + dn[2] * jac_inv[2][0];
                            let dn_dx2 = dn[0] * jac_inv[0][2]
                                + dn[1] * jac_inv[1][2]
                                + dn[2] * jac_inv[2][2];
                            let dn_d = c_phi * dn_dx0 + s_phi * dn_dx2;
                            for c in 0..6 {
                                deps[c] += dn_d * eps_nodes[a][c];
                            }
                        }
                        let mut sig_deps = 0.0_f64;
                        for c in 0..6 {
                            sig_deps += gp.sigma[c] * deps[c];
                        }
                        j_init_bar += sig_deps * q_gp * pt.weight * det_j;
                    }
                }
                if let (Some(w_nodes), Some(eps_nodes)) = (&elem_w_eff, &elem_tot_eps) {
                    let mut deps = [0.0_f64; 6];
                    let mut dw_dx1 = 0.0_f64;
                    for (a, &dn) in shape.derivatives().iter().enumerate() {
                        let dn_dx0 = dn[0] * jac_inv[0][0]
                            + dn[1] * jac_inv[1][0]
                            + dn[2] * jac_inv[2][0];
                        let dn_dx2 = dn[0] * jac_inv[0][2]
                            + dn[1] * jac_inv[1][2]
                            + dn[2] * jac_inv[2][2];
                        let dn_d = c_phi * dn_dx0 + s_phi * dn_dx2;
                        dw_dx1 += dn_d * w_nodes[a];
                        for c in 0..6 {
                            deps[c] += dn_d * eps_nodes[a][c];
                        }
                    }
                    let mut sig_deps = 0.0_f64;
                    for c in 0..6 {
                        sig_deps += gp.sigma[c] * deps[c];
                    }
                    j_init_bar += (sig_deps - dw_dx1) * q_gp * pt.weight * det_j;
                }
            }
        }
    }

    Ok(SmallStrainVolumeJBar {
        j_mech_bar,
        j_therm_bar,
        j_init_bar,
    })
}
