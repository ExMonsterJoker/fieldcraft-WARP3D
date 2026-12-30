//! Ring summation, symmetry scaling, `A_q` normalization, and mode decomposition (`dicmj.f`).

use std::collections::BTreeMap;

use crate::domain::SmallStrainVolumeJBar;
use crate::error::{FractureError, Result};
use crate::frame::front::{CrackFront, FrontOrder, SymmetryPlane};
use crate::frame::triad::LocalTriad;
use crate::interaction::InteractionBarTerms;
use crate::result::{InteractionOutcome, InteractionRingTerms, InteractionStationResult, PlaneConstraint, RingJTerms, StationResult};
use crate::snapshot::context::FractureContext;

/// Symmetry multiplier applied to domain `J` (`dicmj.f` / `DOC-01`).
///
/// Only crack-plane symmetry (`X_2 = 0`) doubles the integral; `FrontNormalX3`
/// (`X_3 = 0`) uses `1.0` because `A_q` is already integrated over the half-front.
pub fn symmetry_factor(symmetry: SymmetryPlane) -> f64 {
    match symmetry {
        SymmetryPlane::CrackPlaneX2 | SymmetryPlane::QuarterX2X3 => 2.0,
        SymmetryPlane::None | SymmetryPlane::FrontNormalX3 => 1.0,
    }
}

/// Effective elastic modulus `E'` for `K <-> J` conversions.
pub fn effective_modulus(young: f64, poisson: f64, constraint: PlaneConstraint) -> f64 {
    match constraint {
        PlaneConstraint::PlaneStrain => young / (1.0 - poisson * poisson),
        PlaneConstraint::PlaneStress => young,
    }
}

/// Assemble a [`StationResult`] from per-ring unnormalized volume and face `J` values.
#[allow(clippy::too_many_arguments)]
pub fn assemble_station_j(
    station_index: usize,
    front_node: u32,
    coords: [f64; 3],
    arc_length: f64,
    triad: LocalTriad,
    kappa: f64,
    e33: f64,
    ring_numbers: &[usize],
    j_vol_bars: &[SmallStrainVolumeJBar],
    j_face_bars: &[f64],
    a_qs: &[f64],
    sym_factor: f64,
    e_eff: f64,
    summary_ring_range: (usize, usize),
) -> StationResult {
    let mut rings = Vec::with_capacity(ring_numbers.len());
    let mut summary_vals = Vec::new();

    for (((&ring, &vol), &j_face_bar), &a_q) in ring_numbers.iter().zip(j_vol_bars).zip(j_face_bars).zip(a_qs) {
        let j_mech = sym_factor * vol.j_mech_bar / a_q;
        let j_therm = sym_factor * vol.j_therm_bar / a_q;
        let j_init_or_j7_j8 = sym_factor * vol.j_init_bar / a_q;
        let j_face = sym_factor * j_face_bar / a_q;
        let j_total = j_mech + j_therm + j_init_or_j7_j8 + j_face;
        if ring >= summary_ring_range.0 && ring <= summary_ring_range.1 {
            summary_vals.push(j_total);
        }
        rings.push(RingJTerms { ring, j_mech, j_therm, j_init_or_j7_j8, j_face, j_total, a_q, symmetry_factor: sym_factor });
    }

    let j_mean = if summary_vals.is_empty() {
        0.0
    } else {
        summary_vals.iter().sum::<f64>() / f64::from(u32::try_from(summary_vals.len()).unwrap_or(u32::MAX))
    };

    let k_j = if j_mean == 0.0 { 0.0 } else { j_mean.signum() * (j_mean.abs() * e_eff).sqrt() };

    let ring_spread_pct = if summary_vals.len() < 2 || !j_mean.is_finite() || j_mean.abs() <= crate::contract::MIN_J_DENOM {
        None
    } else {
        let min = summary_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let max = summary_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pct = 100.0 * (max - min) / j_mean.abs();
        pct.is_finite().then_some(pct)
    };

    StationResult {
        station_index,
        front_node,
        coords,
        arc_length,
        triad,
        kappa,
        e33,
        rings,
        j_mean,
        k_j,
        ring_spread_pct,
        interaction: InteractionOutcome::NotRequested,
    }
}

/// Compute front-averaged eigenstrain `(eps_star_11, eps_star_33)` in `triad`
/// along `active_segments` (matching `compute_e33`'s quadrature rule).
pub fn compute_front_eigenstrain(
    ctx: &FractureContext,
    front: &CrackFront,
    active_segments: &[usize],
    triad: &LocalTriad,
    nodal_eps_thermal: Option<&BTreeMap<u32, [f64; 6]>>,
    nodal_eps_initial: Option<&BTreeMap<u32, [f64; 6]>>,
) -> Result<(f64, f64)> {
    if active_segments.is_empty() || (nodal_eps_thermal.is_none() && nodal_eps_initial.is_none()) {
        return Ok((0.0, 0.0));
    }

    let node_eps_star = |n: u32| -> Result<[f64; 6]> {
        let th = match nodal_eps_thermal {
            Some(m) => m.get(&n).copied().ok_or_else(|| FractureError::InvalidInput(format!("missing nodal eps_thermal for front node {n}")))?,
            None => [0.0; 6],
        };
        let init = match nodal_eps_initial {
            Some(m) => m.get(&n).copied().ok_or_else(|| FractureError::InvalidInput(format!("missing nodal eps_initial for front node {n}")))?,
            None => [0.0; 6],
        };
        Ok([0, 1, 2, 3, 4, 5].map(|c| th[c] + init[c]))
    };

    let mut total_len = 0.0_f64;
    let mut weighted_voigt = [0.0_f64; 6];

    match front.front_order {
        FrontOrder::Linear => {
            for &seg in active_segments {
                let idx = front.segment_node_indices(seg);
                let n0 = front.front_nodes[idx[0]];
                let n1 = front.front_nodes[idx[1]];
                let p0 = ctx.node_coords(n0)?;
                let p1 = ctx.node_coords(n1)?;
                let seg_len = fem::frame::norm(fem::frame::sub(p1, p0));
                let e0 = node_eps_star(n0)?;
                let e1 = node_eps_star(n1)?;
                total_len += seg_len;
                for c in 0..6 {
                    weighted_voigt[c] += seg_len * 0.5 * (e0[c] + e1[c]);
                }
            }
        }
        FrontOrder::Quadratic => {
            let g4 = fem::quadrature::gauss_legendre(4);
            for &seg in active_segments {
                let idx = front.segment_node_indices(seg);
                let n0 = front.front_nodes[idx[0]];
                let n1 = front.front_nodes[idx[1]];
                let n2 = front.front_nodes[idx[2]];
                let p0 = ctx.node_coords(n0)?;
                let p1 = ctx.node_coords(n1)?;
                let p2 = ctx.node_coords(n2)?;
                let e0 = node_eps_star(n0)?;
                let e1 = node_eps_star(n1)?;
                let e2 = node_eps_star(n2)?;

                for &(xi, w) in g4 {
                    let sf = [0.5 * xi * (xi - 1.0), 1.0 - xi * xi, 0.5 * xi * (xi + 1.0)];
                    let dsf = [xi - 0.5, -2.0 * xi, xi + 0.5];
                    let dp = [0, 1, 2].map(|c| dsf[1] * (p1[c] - p0[c]) + dsf[2] * (p2[c] - p0[c]));
                    let ds = fem::frame::norm(dp) * w;
                    total_len += ds;
                    for c in 0..6 {
                        weighted_voigt[c] += ds * (sf[0] * e0[c] + sf[1] * e1[c] + sf[2] * e2[c]);
                    }
                }
            }
        }
    }

    if !total_len.is_finite() {
        return Err(FractureError::DegenerateFront("non-finite active front length in compute_front_eigenstrain".to_string()));
    }

    if total_len <= 1e-30 {
        return Ok((0.0, 0.0));
    }

    for v in &mut weighted_voigt {
        *v /= total_len;
    }
    weighted_voigt[3] *= 0.5;
    weighted_voigt[4] *= 0.5;
    weighted_voigt[5] *= 0.5;
    let loc = triad.mat3_to_local(&fem::rotation::tensor(&weighted_voigt));
    Ok((loc[0][0], loc[2][2]))
}

/// Assemble an [`InteractionStationResult`] from per-ring unnormalized `i_bars`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_station_interaction(
    ring_numbers: &[usize],
    i_bars: &[InteractionBarTerms],
    a_qs: &[f64],
    sym_factor: f64,
    symmetry: SymmetryPlane,
    young: f64,
    poisson: f64,
    plane_constraint: PlaneConstraint,
    e33: f64,
    front_eigenstrain: (f64, f64),
    summary_ring_range: (usize, usize),
    j_mean_opt: Option<f64>,
) -> InteractionStationResult {
    let e_eff = effective_modulus(young, poisson, plane_constraint);
    let mu = young / (2.0 * (1.0 + poisson));
    let is_crack_plane_sym = matches!(symmetry, SymmetryPlane::CrackPlaneX2 | SymmetryPlane::QuarterX2X3);

    let mut rings = Vec::with_capacity(ring_numbers.len());
    let mut sum_ki = 0.0_f64;
    let mut sum_kii = 0.0_f64;
    let mut sum_kiii = 0.0_f64;
    let mut sum_t11 = 0.0_f64;
    let mut sum_t33 = 0.0_f64;
    let mut count = 0_u32;

    for ((&ring, bar), &a_q) in ring_numbers.iter().zip(i_bars).zip(a_qs) {
        let scale = |arr: [f64; 4]| [0, 1, 2, 3].map(|m| sym_factor * arr[m] / a_q);
        let i_mech_norm = scale(bar.i_mech_bar);
        let i_therm_norm = scale(bar.i_therm_bar);
        let i_init_norm = scale(bar.i_init_bar);
        let i_face_norm = scale(bar.i_face_bar);
        let i_norm = [0, 1, 2, 3].map(|m| i_mech_norm[m] + i_therm_norm[m] + i_init_norm[m] + i_face_norm[m]);

        let k_i = 0.5 * e_eff * i_norm[0];
        let (k_ii, k_iii) = if is_crack_plane_sym { (0.0, 0.0) } else { (0.5 * e_eff * i_norm[1], mu * i_norm[2]) };
        let eps_11_el = i_norm[3] - front_eigenstrain.0;
        let eps_33_el = e33 - front_eigenstrain.1;
        let (t_11, t_33) = match plane_constraint {
            PlaneConstraint::PlaneStrain => {
                let t11 = (young / (1.0 - poisson * poisson)) * (eps_11_el + poisson * eps_33_el);
                let t33 = young * eps_33_el + poisson * t11;
                (t11, t33)
            }
            PlaneConstraint::PlaneStress => (young * eps_11_el, 0.0),
        };

        if ring >= summary_ring_range.0 && ring <= summary_ring_range.1 {
            sum_ki += k_i;
            sum_kii += k_ii;
            sum_kiii += k_iii;
            sum_t11 += t_11;
            sum_t33 += t_33;
            count = count.saturating_add(1);
        }

        let has_extra_sources = bar.i_therm_bar != [0.0; 4] || bar.i_init_bar != [0.0; 4] || bar.i_face_bar != [0.0; 4];
        rings.push(InteractionRingTerms {
            ring,
            k_i,
            k_ii,
            k_iii,
            t_11,
            t_33,
            i_mech: has_extra_sources.then_some(i_mech_norm),
            i_therm: has_extra_sources.then_some(i_therm_norm),
            i_init: has_extra_sources.then_some(i_init_norm),
            i_face: has_extra_sources.then_some(i_face_norm),
        });
    }

    let denom = if count == 0 { 1.0 } else { f64::from(count) };
    let k_i = sum_ki / denom;
    let k_ii = sum_kii / denom;
    let k_iii = sum_kiii / denom;
    let t_11 = sum_t11 / denom;
    let t_33 = sum_t33 / denom;
    let j_from_k = (k_i * k_i + k_ii * k_ii) / e_eff + (k_iii * k_iii) / (2.0 * mu);
    let energy_consistency_rel_err = j_mean_opt.filter(|j| j.abs() > f64::EPSILON).map(|j| (j_from_k - j).abs() / j.abs());

    InteractionStationResult { rings, k_i, k_ii, k_iii, t_11, t_33, j_from_k, energy_consistency_rel_err }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::front::DEFAULT_BOX_TOL_RELAT;
    use crate::snapshot::context::ElementEntry;
    use fem::quadrature::Rule;
    use model::ElementKind;

    #[test]
    fn compute_front_eigenstrain_rejects_missing_front_node() -> Result<()> {
        let mut ctx = FractureContext::default();
        for (i, z) in [0.0, 0.5, 1.0].into_iter().enumerate() {
            ctx.nodes.insert((i + 1) as u32, [0.0, 0.0, z]);
        }
        ctx.elements.insert(
            1,
            ElementEntry { kind: ElementKind::Hex8, nodes: vec![1, 2, 3, 1, 2, 3, 1, 2], rule: Rule::Hex(2), young: 200_000.0, poisson: 0.3 },
        );
        let front =
            CrackFront::build(&ctx, vec![1, 2, 3], false, FrontOrder::Quadratic, [0.0, 1.0, 0.0], SymmetryPlane::None, DEFAULT_BOX_TOL_RELAT)?;
        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let partial = BTreeMap::from([(1_u32, [1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0])]);
        assert!(matches!(
            compute_front_eigenstrain(&ctx, &front, &[0], &triad, Some(&partial), None),
            Err(FractureError::InvalidInput(msg)) if msg.contains("eps_thermal") && msg.contains("2")
        ));
        assert!(matches!(
            compute_front_eigenstrain(&ctx, &front, &[0], &triad, None, Some(&partial)),
            Err(FractureError::InvalidInput(msg)) if msg.contains("eps_initial") && msg.contains("2")
        ));
        let full = BTreeMap::from([
            (1_u32, [1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0]),
            (2_u32, [1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0]),
            (3_u32, [1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ]);
        let (e11, e33) = compute_front_eigenstrain(&ctx, &front, &[0], &triad, Some(&full), None)?;
        assert!((e11 - 1.0e-3).abs() < 1e-14);
        assert!(e33.abs() < 1e-14);
        Ok(())
    }
}
