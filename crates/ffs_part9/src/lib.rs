//! Pure-Rust, solver-neutral API 579-1 / ASME FFS-1 Part 9 Level 3 Fitness-for-Service
//! evaluation crate (strictly SI units, deterministic via `libm`).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable))]

pub mod annex9d;
pub mod fad;
pub mod input;
pub mod mat;
pub mod profile;
pub mod report;
pub mod toughness;

pub use annex9d::{
    Annex9dOutput, GrooveKind, HeatInputSpec, HeatTreatment, LocalWeldStress, WeldJoint, WeldMaterial, WeldProcess, WeldSide, YieldInput,
    evaluate_annex9d,
};

pub use fad::curves::{FAD_CURVE_POINTS, Option2Evaluator, evaluate_fad_curve, table_9_3_xi, validate_table_points};
pub use fad::{
    FadConfig, FadOption, FadPoint, FadSummary, KrSource, LimitingMode, LrInput, MethodAPsf, Option2Curve, ReactionComponent, SecondaryMode,
    SecondaryOverride, SecondaryPhiConfig, SecondaryScaling, SecondarySource, StationSelection, TempSource, reserve_factor,
};
pub use input::{
    DrivingForceSeries, ElasticPairing, FfsAssessmentInput, IncrementSample, KinematicsMode, MAX_RING_EXCLUSION, MaterialInput, RingExclusion,
    RingSample, StationSample, StressState, StressStrainCurve,
};
pub use mat::{MatConfig, MatPoint, MatPointStatus, MatReport, eval_sigma_ys_curve, evaluate_mat};
pub use profile::{EvaluatedStep, SplitMode1, SpreadStatus, StationProfile, StepStationPoint, build_station_profiles};
pub use report::{
    DiagnosticSeverity, FfsDiagnostic, FfsError, FfsMaterialDefaults, FfsReport, MAX_DIAGNOSTICS, MAX_SAMPLE_IDS, finalize_diagnostics,
};
pub use toughness::{ConstraintConfig, ToughnessInput, Ucs66Curve, UpperShelfCap};

use crate::fad::curves::validate_table_points as validate_tbl;
use crate::profile::{aggregate_profiles, spread_rank};
use crate::report::push_diag;

fn is_option2_curve_supported(material: &MaterialInput) -> bool {
    let Some(young) = material.young else {
        return false;
    };
    if !young.is_finite() || young <= 0.0 {
        return false;
    }
    match &material.model_curve {
        Some(StressStrainCurve::Bilinear { yield_stress, hardening_modulus, .. }) => {
            yield_stress.is_finite() && *yield_stress > 0.0 && hardening_modulus.is_finite() && *hardening_modulus >= 0.0
        }
        Some(StressStrainCurve::Table { points, .. }) => validate_tbl(points).is_ok(),
        Some(StressStrainCurve::RambergOsgood { sigma_ys, alpha, n, .. }) => {
            sigma_ys.is_finite() && *sigma_ys > 0.0 && alpha.is_finite() && *alpha > 0.0 && n.is_finite() && *n > 1.0
        }
        None => false,
    }
}

/// Evaluate complete crack-front fracture profiles and optional API 579-1 Part 9 Option 1 /
/// Option 2 / Option 3 FAD assessment on SI inputs.
pub fn evaluate(input: &FfsAssessmentInput) -> Result<FfsReport, FfsError> {
    evaluate_with_profiles(input).map(|(report, _)| report)
}

/// Evaluate complete crack-front fracture profiles and FAD assessment, returning both the
/// `FfsReport` and the full `all_profiles` slice across all increments for CSV export reuse.
pub fn evaluate_with_profiles(input: &FfsAssessmentInput) -> Result<(FfsReport, Vec<StationProfile>), FfsError> {
    if let RingExclusion::Count { count } = input.ring_exclusion
        && count > MAX_RING_EXCLUSION
    {
        return Err(FfsError::param("exclude_inner_rings", format!("inner ring exclusion count must be at most {MAX_RING_EXCLUSION}, got {count}")));
    }

    if let Some(top_dom) = input.domain_id.as_deref()
        && let Some(fad) = &input.fad
        && let StationSelection::DomainId { domain_id: fad_dom } = &fad.station_selection
        && top_dom != fad_dom
    {
        return Err(FfsError::param(
            "domain_id",
            format!("conflicting `domain_id` (`{top_dom}`) and `fad/domain_id` (`{fad_dom}`); specify matching values or omit one"),
        ));
    }

    let mut diags = Vec::new();
    if input.series.domains_truncated {
        push_diag(
            &mut diags,
            DiagnosticSeverity::Warning,
            "ffs.domains_truncated",
            "fracture solver output limits were reached; some crack-front stations or increments may be missing",
        );
    }

    let defaults = FfsMaterialDefaults {
        young: input.material.young,
        poisson: input.material.poisson,
        sigma_ys: input.material.sigma_ys,
        has_plasticity: input.material.has_plasticity,
        option2_supported: is_option2_curve_supported(&input.material),
        material_names: input.material.material_names.clone(),
    };

    let elastic_override = if let Some(fad) = &input.fad {
        let e = fad.young.or(defaults.young).ok_or_else(|| {
            FfsError::param("fad/young", "Young's modulus could not be derived from an isotropic crack-zone material; specify `fad/young`")
        })?;
        if !e.is_finite() || e <= 0.0 {
            return Err(FfsError::param("fad/young", "Young's modulus must be a positive finite number"));
        }
        let nu = fad.poisson.or(defaults.poisson).ok_or_else(|| {
            FfsError::param("fad/poisson", "Poisson's ratio could not be derived from an isotropic crack-zone material; specify `fad/poisson`")
        })?;
        if !nu.is_finite() || !(nu > -1.0 && nu < 0.5) {
            return Err(FfsError::param("fad/poisson", "Poisson's ratio must satisfy -1.0 < poisson < 0.5"));
        }
        Some((e, nu))
    } else {
        None
    };

    let prep = aggregate_profiles(&input.series, &input.material, input.ring_exclusion, elastic_override);
    let all_profiles = prep.all_profiles;
    diags.extend(prep.diags);

    if let Some(top_dom) = input.domain_id.as_deref()
        && !all_profiles.iter().any(|p| p.domain_id == top_dom)
    {
        return Err(FfsError::param(
            "domain_id",
            format!("domain `{top_dom}` was not found in fracture results for step `{}`", input.series.step_name),
        ));
    }

    let (active_warp_step, active_frame, active_load_factor) = if let Some(frame_idx) = input.series.active_frame {
        if frame_idx == 0 && input.series.is_nonlinear {
            (0, Some(0), 0.0)
        } else if let Some(inc) = input.series.increments.iter().find(|m| m.frame_index == Some(frame_idx)) {
            (inc.increment, Some(frame_idx), inc.load_factor)
        } else {
            (frame_idx, Some(frame_idx), 0.0)
        }
    } else if let Some(last) = input.series.increments.last() {
        (last.increment, last.frame_index, last.load_factor)
    } else {
        (if input.series.is_nonlinear { 0 } else { 1 }, None, 1.0)
    };

    let active_profiles: Vec<StationProfile> =
        if active_warp_step == 0 { Vec::new() } else { all_profiles.iter().filter(|p| p.increment == active_warp_step).cloned().collect() };

    let evaluated_steps: Vec<EvaluatedStep> = input
        .series
        .increments
        .iter()
        .map(|ms| EvaluatedStep { increment: ms.increment, frame_index: ms.frame_index, load_factor: ms.load_factor })
        .collect();

    let step_history_domain_id: Option<String> = if let Some(dom) = &input.domain_id {
        Some(dom.clone())
    } else if let Some(fad) = &input.fad
        && let StationSelection::DomainId { domain_id } = &fad.station_selection
    {
        Some(domain_id.clone())
    } else {
        let latest_step = input.series.increments.last().map(|m| m.increment);
        let candidates: Vec<&StationProfile> = if !active_profiles.is_empty() {
            active_profiles.iter().collect()
        } else if let Some(ls) = latest_step {
            all_profiles.iter().filter(|p| p.increment == ls).collect()
        } else {
            Vec::new()
        };
        let mut best: Option<&StationProfile> = None;
        for &cand in &candidates {
            if cand.j_mean.is_finite() && best.is_none_or(|b| cand.j_mean > b.j_mean) {
                best = Some(cand);
            }
        }
        best.or_else(|| candidates.first().copied()).map(|p| p.domain_id.clone())
    };

    let step_history: Vec<StepStationPoint> = if let Some(target_id) = step_history_domain_id.as_deref() {
        input
            .series
            .increments
            .iter()
            .filter_map(|ms| {
                let prof = all_profiles.iter().find(|p| p.increment == ms.increment && p.domain_id == target_id)?;
                Some(StepStationPoint {
                    increment: ms.increment,
                    frame_index: ms.frame_index,
                    time_s: ms.time_s,
                    load_factor: ms.load_factor,
                    j_mean: prof.j_mean,
                    k_j_plane_strain: prof.k_j_plane_strain,
                    k_j_plane_stress: prof.k_j_plane_stress,
                    k_i_mean: prof.k_i_mean,
                    k_ii_mean: prof.k_ii_mean,
                    k_iii_mean: prof.k_iii_mean,
                    t_11_mean: prof.t_11_mean,
                    t_33_mean: prof.t_33_mean,
                    temperature_k: prof.temperature_k,
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    let max_ring_spread = active_profiles.iter().map(|p| p.ring_spread).filter(|v| v.is_finite()).fold(0.0_f64, f64::max);
    let worst_spread_status = active_profiles.iter().map(|p| p.spread_status).max_by_key(|&s| spread_rank(s)).unwrap_or(SpreadStatus::Unverified);

    let fad_summary = if let Some(fad) = &input.fad {
        Some(fad::evaluate_fad(
            fad,
            &input.series,
            &input.material,
            input.ring_exclusion,
            elastic_override,
            input.elastic_pairing.as_ref(),
            &all_profiles,
            &prep.stations,
            active_warp_step,
            active_frame,
            active_load_factor,
            &mut diags,
        )?)
    } else {
        None
    };

    finalize_diagnostics(&mut diags);

    Ok((
        FfsReport {
            step: input.series.step_name.clone(),
            active_warp_step,
            active_frame,
            active_load_factor,
            is_nonlinear: input.series.is_nonlinear,
            defaults,
            active_profiles,
            max_ring_spread,
            worst_spread_status,
            fad: fad_summary,
            diagnostics: diags,
            step_history,
            evaluated_steps,
            step_history_domain_id,
            step1_is_elastic: input.series.step1_is_elastic,
            planned_steps: input.series.planned_steps,
            completed_steps: input.series.completed_steps,
        },
        all_profiles,
    ))
}
