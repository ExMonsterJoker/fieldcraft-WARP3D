//! Ring summation, symmetry scaling, `A_q` normalization, and mode decomposition (`dicmj.f`).

use crate::domain::SmallStrainVolumeJBar;
use crate::frame::front::SymmetryPlane;
use crate::frame::triad::LocalTriad;
use crate::result::{
    InteractionOutcome, InteractionRingTerms, InteractionStationResult, PlaneConstraint,
    RingJTerms, StationResult,
};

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

    for (((&ring, &vol), &j_face_bar), &a_q) in ring_numbers
        .iter()
        .zip(j_vol_bars)
        .zip(j_face_bars)
        .zip(a_qs)
    {
        let j_mech = sym_factor * vol.j_mech_bar / a_q;
        let j_therm = sym_factor * vol.j_therm_bar / a_q;
        let j_init_or_j7_j8 = sym_factor * vol.j_init_bar / a_q;
        let j_face = sym_factor * j_face_bar / a_q;
        let j_total = j_mech + j_therm + j_init_or_j7_j8 + j_face;
        if ring >= summary_ring_range.0 && ring <= summary_ring_range.1 {
            summary_vals.push(j_total);
        }
        rings.push(RingJTerms {
            ring,
            j_mech,
            j_therm,
            j_init_or_j7_j8,
            j_face,
            j_total,
            a_q,
            symmetry_factor: sym_factor,
        });
    }

    let j_mean = if summary_vals.is_empty() {
        0.0
    } else {
        summary_vals.iter().sum::<f64>() / (summary_vals.len() as f64)
    };

    let k_j = if j_mean == 0.0 {
        0.0
    } else {
        j_mean.signum() * (j_mean.abs() * e_eff).sqrt()
    };

    let ring_spread_pct = if summary_vals.len() < 2 || j_mean.abs() <= f64::EPSILON {
        None
    } else {
        let min = summary_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let max = summary_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Some(100.0 * (max - min) / j_mean.abs())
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

/// Assemble an [`InteractionStationResult`] from per-ring unnormalized `i_bars`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_station_interaction(
    ring_numbers: &[usize],
    i_bars: &[[f64; 4]],
    a_qs: &[f64],
    sym_factor: f64,
    symmetry: SymmetryPlane,
    young: f64,
    poisson: f64,
    plane_constraint: PlaneConstraint,
    e33: f64,
    summary_ring_range: (usize, usize),
    j_mean_opt: Option<f64>,
) -> InteractionStationResult {
    let e_eff = effective_modulus(young, poisson, plane_constraint);
    let mu = young / (2.0 * (1.0 + poisson));
    let is_crack_plane_sym = matches!(
        symmetry,
        SymmetryPlane::CrackPlaneX2 | SymmetryPlane::QuarterX2X3
    );

    let mut rings = Vec::with_capacity(ring_numbers.len());
    let mut sum_ki = 0.0_f64;
    let mut sum_kii = 0.0_f64;
    let mut sum_kiii = 0.0_f64;
    let mut sum_t11 = 0.0_f64;
    let mut sum_t33 = 0.0_f64;
    let mut count = 0_usize;

    for ((&ring, i_bar), &a_q) in ring_numbers.iter().zip(i_bars).zip(a_qs) {
        let i_norm = [0, 1, 2, 3].map(|m| sym_factor * i_bar[m] / a_q);
        let k_i = 0.5 * e_eff * i_norm[0];
        let (k_ii, k_iii) = if is_crack_plane_sym {
            (0.0, 0.0)
        } else {
            (0.5 * e_eff * i_norm[1], mu * i_norm[2])
        };
        let (t_11, t_33) = match plane_constraint {
            PlaneConstraint::PlaneStrain => {
                let t11 = (young / (1.0 - poisson * poisson)) * (i_norm[3] + poisson * e33);
                let t33 = young * e33 + poisson * t11;
                (t11, t33)
            }
            PlaneConstraint::PlaneStress => (young * i_norm[3], 0.0),
        };

        if ring >= summary_ring_range.0 && ring <= summary_ring_range.1 {
            sum_ki += k_i;
            sum_kii += k_ii;
            sum_kiii += k_iii;
            sum_t11 += t_11;
            sum_t33 += t_33;
            count += 1;
        }

        rings.push(InteractionRingTerms {
            ring,
            k_i,
            k_ii,
            k_iii,
            t_11,
            t_33,
        });
    }

    let denom = if count == 0 { 1.0 } else { count as f64 };
    let k_i = sum_ki / denom;
    let k_ii = sum_kii / denom;
    let k_iii = sum_kiii / denom;
    let t_11 = sum_t11 / denom;
    let t_33 = sum_t33 / denom;
    let j_from_k = (k_i * k_i + k_ii * k_ii) / e_eff + (k_iii * k_iii) / (2.0 * mu);
    let energy_consistency_rel_err = j_mean_opt
        .filter(|j| j.abs() > f64::EPSILON)
        .map(|j| (j_from_k - j).abs() / j.abs());

    InteractionStationResult {
        rings,
        k_i,
        k_ii,
        k_iii,
        t_11,
        t_33,
        j_from_k,
        energy_consistency_rel_err,
    }
}
