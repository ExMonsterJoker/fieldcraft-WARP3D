//! Crack-front station profile aggregation and ring-exclusion diagnostics.

use serde::{Deserialize, Serialize};

use crate::input::{DrivingForceSeries, MAX_RING_EXCLUSION, MIN_J_DENOM, MaterialInput, RingExclusion, RingSample, StressState};
use crate::report::{DiagnosticSeverity, FfsDiagnostic, MAX_SAMPLE_IDS, push_diag, sample_ids, sample_ids_with_extra};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpreadStatus {
    Good,    // kept_rings >= 2 && spread <= 0.05
    Caution, // kept_rings >= 2 && 0.05 < spread <= 0.10
    Poor,    // kept_rings >= 2 && spread > 0.10
    #[default]
    Unverified, // kept_rings < 2 || |j_mean| <= MIN_J_DENOM || non-finite
}

/// Ring-averaged Mode-I primary/secondary driving forces on a [`StationProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SplitMode1 {
    pub k_i_primary: f64,
    pub k_i_secondary: f64,
    pub t_11_primary: f64,
    pub t_11_secondary: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StationProfile {
    pub domain_id: String,
    #[serde(rename = "warp_step")]
    pub increment: usize,
    pub frame_index: Option<usize>,
    pub front_nodes: Vec<u32>,
    pub focus_node: Option<u32>,
    pub s_length: Option<f64>,
    pub s_norm: f64,
    pub total_rings: usize,
    pub kept_rings: usize,
    pub excluded_rings: Vec<usize>,
    pub j_mean: f64,
    pub j_min: f64,
    pub j_max: f64,
    #[serde(default)]
    pub ring_spread: Option<f64>,
    pub spread_status: SpreadStatus,
    pub k_i_mean: Option<f64>,
    pub k_ii_mean: Option<f64>,
    pub k_iii_mean: Option<f64>,
    pub k_j_plane_strain: Option<f64>,
    pub k_j_plane_stress: Option<f64>,
    pub t_11_mean: Option<f64>,
    pub t_33_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction_stress_state: Option<StressState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_s: Option<f64>,
    #[serde(default)]
    pub rings: Vec<RingSample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<SplitMode1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepStationPoint {
    #[serde(rename = "warp_step")]
    pub increment: usize,
    pub frame_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_s: Option<f64>,
    pub load_factor: f64,
    pub j_mean: f64,
    pub k_j_plane_strain: Option<f64>,
    pub k_j_plane_stress: Option<f64>,
    pub k_i_mean: Option<f64>,
    pub k_ii_mean: Option<f64>,
    pub k_iii_mean: Option<f64>,
    pub t_11_mean: Option<f64>,
    pub t_33_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_k: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedStep {
    #[serde(rename = "warp_step")]
    pub increment: usize,
    pub frame_index: Option<usize>,
    pub load_factor: f64,
}

fn focus_node_for_front(front_nodes: &[u32]) -> Option<u32> {
    if front_nodes.len() == 1 {
        front_nodes.first().copied()
    } else if front_nodes.len() >= 2 {
        front_nodes.get(front_nodes.len() / 2).copied()
    } else {
        None
    }
}

fn kept_ring_mean(kept: &[&RingSample], extract: fn(&RingSample) -> Option<f64>) -> Option<f64> {
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for r in kept {
        if let Some(v) = extract(r)
            && v.is_finite()
        {
            sum += v;
            cnt += 1;
        }
    }
    (cnt > 0).then(|| sum / (cnt as f64))
}

pub(crate) fn spread_rank(s: SpreadStatus) -> u8 {
    match s {
        SpreadStatus::Good => 0,
        SpreadStatus::Caution => 1,
        SpreadStatus::Unverified => 2,
        SpreadStatus::Poor => 3,
    }
}

pub(crate) fn auto_ring_skip(sorted_rings: &[RingSample]) -> usize {
    let total = sorted_rings.len();
    let min_skip = usize::from(total >= 3 && sorted_rings.first().is_some_and(|r| r.ring == 1));
    if total < 7 {
        return min_skip;
    }

    let min_kept = 3usize;
    let max_skip = total.saturating_sub(min_kept);
    if max_skip <= min_skip {
        return min_skip;
    }

    let window_metrics = |start: usize| -> Option<(f64, f64)> {
        let slice = sorted_rings.get(start..)?;
        if slice.len() < min_kept || slice.iter().any(|r| !r.j.is_finite()) {
            return None;
        }
        let mut sum = 0.0;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for r in slice {
            sum += r.j;
            lo = lo.min(r.j);
            hi = hi.max(r.j);
        }
        let mean = sum / (slice.len() as f64);
        let denom = mean.abs().max(MIN_J_DENOM);
        let spread = (hi - lo).abs() / denom;
        let max_step = slice.windows(2).map(|w| (w[1].j - w[0].j).abs() / denom).fold(0.0_f64, f64::max);
        Some((spread, max_step))
    };

    for (spread_tol, step_tol) in [(0.015, 0.010), (0.020, 0.015)] {
        for start in min_skip..=max_skip {
            if let Some((spread, max_step)) = window_metrics(start)
                && spread <= spread_tol
                && max_step <= step_tol
            {
                return start;
            }
        }
    }

    // Fallback in deep plasticity / free-surface oscillation: pick tightest outer window (>= 3..=4 rings).
    let outer_floor = total.saturating_sub(4).max(min_skip);
    let mut best_start = outer_floor;
    let mut best_spread = f64::INFINITY;
    for start in outer_floor..=max_skip {
        if let Some((spread, _)) = window_metrics(start)
            && spread <= best_spread
        {
            best_spread = spread;
            best_start = start;
        }
    }
    best_start
}

/// Build ring-filtered [`StationProfile`]s and path-independence spread diagnostics in SI.
pub fn build_station_profiles(
    series: &DrivingForceSeries,
    material: &MaterialInput,
    ring_exclusion: RingExclusion,
    elastic_override: Option<(f64, f64)>,
) -> (Vec<StationProfile>, Option<f64>, SpreadStatus, Vec<FfsDiagnostic>) {
    let mut diags = Vec::new();
    if material.material_names.len() > 1 {
        push_diag(
            &mut diags,
            DiagnosticSeverity::Warning,
            "ffs.multiple_crack_materials",
            format!(
                "crack front touches multiple solid materials ({}); using `{}`",
                sample_ids(&material.material_names),
                material.material_names.first().map(String::as_str).unwrap_or_default()
            ),
        );
    }

    let elastic = elastic_override.filter(|(e, nu)| e.is_finite() && *e > 0.0 && nu.is_finite() && *nu > -1.0 && *nu < 0.5).or_else(|| {
        match (material.young, material.poisson) {
            (Some(e), Some(nu)) if e.is_finite() && e > 0.0 && nu.is_finite() && nu > -1.0 && nu < 0.5 => Some((e, nu)),
            _ => None,
        }
    });

    let mut clamped_ids = Vec::new();
    let mut clamped_extra = 0usize;
    let mut insufficient_ids = Vec::new();
    let mut insufficient_extra = 0usize;
    let mut nonpositive_j_ids = Vec::new();
    let mut nonpositive_j_extra = 0usize;
    let mut partial_split_ids = Vec::new();
    let mut partial_split_extra = 0usize;
    let push_bounded = |ids: &mut Vec<String>, extra: &mut usize, id: &str| {
        if ids.len() < MAX_SAMPLE_IDS {
            ids.push(id.to_string());
        } else {
            *extra += 1;
        }
    };
    let total_stations: usize = series.increments.iter().map(|i| i.stations.len()).sum();
    let mut profiles = Vec::with_capacity(total_stations);

    for inc in &series.increments {
        for st in &inc.stations {
            let focus_node = st.focus_node.or_else(|| focus_node_for_front(&st.front_nodes));
            let mut sorted_rings = st.rings.clone();
            sorted_rings.sort_by_key(|r| r.ring);

            let (
                total_rings,
                kept_rings,
                excluded_rings,
                j_mean,
                j_min,
                j_max,
                ring_spread,
                spread_status,
                k_i_mean,
                k_ii_mean,
                k_iii_mean,
                k_j_plane_strain,
                k_j_plane_stress,
                t_11_mean,
                t_33_mean,
                split,
            ) = if sorted_rings.is_empty() {
                push_bounded(&mut insufficient_ids, &mut insufficient_extra, &st.domain_id);
                (
                    0usize,
                    0usize,
                    Vec::new(),
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    None,
                    SpreadStatus::Unverified,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            } else {
                let total = sorted_rings.len();
                let skip = match ring_exclusion {
                    RingExclusion::Auto => auto_ring_skip(&sorted_rings),
                    RingExclusion::Count { count } => {
                        let capped_count = count.min(MAX_RING_EXCLUSION);
                        let clamped = capped_count.min(total.saturating_sub(1));
                        if count > clamped {
                            push_bounded(&mut clamped_ids, &mut clamped_extra, &st.domain_id);
                        }
                        clamped
                    }
                };
                let excluded: Vec<usize> = sorted_rings.get(..skip).unwrap_or(&[]).iter().map(|r| r.ring).collect();
                let kept_slice = sorted_rings.get(skip..).unwrap_or(&[]);
                let kept_refs: Vec<&RingSample> = kept_slice.iter().collect();
                let kept_count = kept_refs.len();
                if kept_count < 2 {
                    push_bounded(&mut insufficient_ids, &mut insufficient_extra, &st.domain_id);
                }

                let mut j_sum = 0.0;
                let mut j_lo = f64::INFINITY;
                let mut j_hi = f64::NEG_INFINITY;
                let mut finite_j_cnt = 0usize;
                for r in &kept_refs {
                    if r.j.is_finite() {
                        j_sum += r.j;
                        j_lo = j_lo.min(r.j);
                        j_hi = j_hi.max(r.j);
                        finite_j_cnt += 1;
                    }
                }
                let (j_mean, j_min, j_max, ring_spread) = if finite_j_cnt > 0 && finite_j_cnt == kept_count {
                    let jm = j_sum / (finite_j_cnt as f64);
                    let spread = if kept_count >= 2 && jm.is_finite() && jm.abs() > MIN_J_DENOM {
                        let s = (j_hi - j_lo).abs() / jm.abs();
                        s.is_finite().then_some(s)
                    } else {
                        None
                    };
                    (jm, j_lo, j_hi, spread)
                } else {
                    (f64::NAN, f64::NAN, f64::NAN, None)
                };

                if j_mean.is_finite() && j_mean < -MIN_J_DENOM {
                    push_bounded(&mut nonpositive_j_ids, &mut nonpositive_j_extra, &st.domain_id);
                }

                let status = match ring_spread {
                    None => SpreadStatus::Unverified,
                    Some(s) if s <= 0.05 => SpreadStatus::Good,
                    Some(s) if s <= 0.10 => SpreadStatus::Caution,
                    Some(_) => SpreadStatus::Poor,
                };

                let k_i_mean = kept_ring_mean(&kept_refs, |r| r.k_i);
                let k_ii_mean = kept_ring_mean(&kept_refs, |r| r.k_ii);
                let k_iii_mean = kept_ring_mean(&kept_refs, |r| r.k_iii);
                let t_11_mean = kept_ring_mean(&kept_refs, |r| r.t_11);
                let t_33_mean = kept_ring_mean(&kept_refs, |r| r.t_33);

                let any_split = kept_refs
                    .iter()
                    .any(|r| r.k_i_primary.is_some() || r.k_i_secondary.is_some() || r.t_11_primary.is_some() || r.t_11_secondary.is_some());
                let all_split_finite = !kept_refs.is_empty()
                    && kept_refs.iter().all(|r| {
                        r.k_i_primary.is_some_and(f64::is_finite)
                            && r.k_i_secondary.is_some_and(f64::is_finite)
                            && r.t_11_primary.is_some_and(f64::is_finite)
                            && r.t_11_secondary.is_some_and(f64::is_finite)
                    });
                let split = if all_split_finite {
                    let n = kept_refs.len() as f64;
                    let mut kp_sum = 0.0;
                    let mut ksr_sum = 0.0;
                    let mut t11p_sum = 0.0;
                    let mut t11sr_sum = 0.0;
                    for r in &kept_refs {
                        kp_sum += r.k_i_primary.unwrap_or(0.0);
                        ksr_sum += r.k_i_secondary.unwrap_or(0.0);
                        t11p_sum += r.t_11_primary.unwrap_or(0.0);
                        t11sr_sum += r.t_11_secondary.unwrap_or(0.0);
                    }
                    Some(SplitMode1 {
                        k_i_primary: kp_sum / n,
                        k_i_secondary: ksr_sum / n,
                        t_11_primary: t11p_sum / n,
                        t_11_secondary: t11sr_sum / n,
                    })
                } else {
                    if any_split {
                        push_bounded(&mut partial_split_ids, &mut partial_split_extra, &st.domain_id);
                    }
                    None
                };

                let (k_j_pstrn, k_j_pstrs) = if let Some((e, nu)) = elastic
                    && j_mean.is_finite()
                {
                    let sgn = if j_mean < 0.0 {
                        -1.0
                    } else if j_mean > 0.0 {
                        1.0
                    } else {
                        0.0
                    };
                    let pstrn = sgn * (j_mean.abs() * e / (1.0 - nu * nu)).sqrt();
                    let pstrs = sgn * (j_mean.abs() * e).sqrt();
                    (Some(pstrn), Some(pstrs))
                } else {
                    (None, None)
                };

                (
                    total,
                    kept_count,
                    excluded,
                    j_mean,
                    j_min,
                    j_max,
                    ring_spread,
                    status,
                    k_i_mean,
                    k_ii_mean,
                    k_iii_mean,
                    k_j_pstrn,
                    k_j_pstrs,
                    t_11_mean,
                    t_33_mean,
                    split,
                )
            };

            profiles.push(StationProfile {
                domain_id: st.domain_id.clone(),
                increment: inc.increment,
                frame_index: inc.frame_index,
                front_nodes: st.front_nodes.clone(),
                focus_node,
                s_length: st.s_length,
                s_norm: st.s_norm,
                total_rings,
                kept_rings,
                excluded_rings,
                j_mean,
                j_min,
                j_max,
                ring_spread,
                spread_status,
                k_i_mean,
                k_ii_mean,
                k_iii_mean,
                k_j_plane_strain,
                k_j_plane_stress,
                t_11_mean,
                t_33_mean,
                interaction_stress_state: st.interaction_stress_state,
                temperature_k: st.temperature_k,
                time_s: inc.time_s,
                rings: sorted_rings,
                split,
            });
        }
    }

    if !clamped_ids.is_empty() {
        push_diag(
            &mut diags,
            DiagnosticSeverity::Warning,
            "ffs.rings_clamped",
            format!("inner ring exclusion clamped to retain at least 1 ring on: {}", sample_ids_with_extra(&clamped_ids, clamped_extra)),
        );
    }
    if !insufficient_ids.is_empty() {
        push_diag(
            &mut diags,
            DiagnosticSeverity::Warning,
            "ffs.insufficient_rings",
            format!(
                "fewer than 2 kept rings remain for path-independence verification on: {}",
                sample_ids_with_extra(&insufficient_ids, insufficient_extra)
            ),
        );
    }
    if !nonpositive_j_ids.is_empty() {
        push_diag(
            &mut diags,
            DiagnosticSeverity::Warning,
            "ffs.nonpositive_j",
            format!(
                "negative J-integral (possible crack closure/compression) on: {}",
                sample_ids_with_extra(&nonpositive_j_ids, nonpositive_j_extra)
            ),
        );
    }
    if !partial_split_ids.is_empty() {
        push_diag(
            &mut diags,
            DiagnosticSeverity::Warning,
            "ffs.split_rings.partial",
            format!("incomplete primary/secondary split ring data ignored on: {}", sample_ids_with_extra(&partial_split_ids, partial_split_extra)),
        );
    }

    let max_ring_spread = profiles.iter().filter_map(|p| p.ring_spread).filter(|v| v.is_finite()).reduce(f64::max);
    let worst_spread_status = profiles.iter().map(|p| p.spread_status).max_by_key(|&s| spread_rank(s)).unwrap_or(SpreadStatus::Unverified);

    (profiles, max_ring_spread, worst_spread_status, diags)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PreparedStation {
    pub profile_idx: usize,
    pub increment: usize,
    pub s_length: Option<f64>,
    pub j_mean: f64,
    pub k_i_mean: Option<f64>,
    pub k_ii_mean: Option<f64>,
    pub k_iii_mean: Option<f64>,
    pub k_j_plane_strain: Option<f64>,
    pub k_j_plane_stress: Option<f64>,
    pub t_11_mean: Option<f64>,
    pub temperature_k: Option<f64>,
    pub split: Option<SplitMode1>,
}

#[allow(dead_code)] // Fields used by PR A2 mat.rs.
#[derive(Debug, Clone)]
pub(crate) struct PreparedStep {
    pub increment: usize,
    pub frame_index: Option<usize>,
    pub converged_increment: usize,
    pub load_factor: f64,
    pub reaction_scalar: Option<f64>,
    pub station_range: std::ops::Range<usize>,
}

#[allow(dead_code)] // Fields used by PR A2 mat.rs.
#[derive(Debug, Clone)]
pub(crate) struct PreparedStationSet {
    pub all_profiles: Vec<StationProfile>,
    pub stations: Vec<PreparedStation>,
    pub steps: Vec<PreparedStep>,
    pub max_ring_spread: Option<f64>,
    pub worst_spread_status: SpreadStatus,
    pub diags: Vec<FfsDiagnostic>,
}

/// Aggregate station profiles and contiguous numeric station slices per increment.
pub(crate) fn aggregate_profiles(
    series: &DrivingForceSeries,
    material: &MaterialInput,
    ring_exclusion: RingExclusion,
    elastic_override: Option<(f64, f64)>,
) -> PreparedStationSet {
    let (all_profiles, max_ring_spread, worst_spread_status, diags) = build_station_profiles(series, material, ring_exclusion, elastic_override);
    let mut stations = Vec::with_capacity(all_profiles.len());
    let mut steps = Vec::with_capacity(series.increments.len());
    let mut profile_cursor = 0usize;
    for inc in &series.increments {
        let start = stations.len();
        for _ in &inc.stations {
            if let Some(p) = all_profiles.get(profile_cursor) {
                stations.push(PreparedStation {
                    profile_idx: profile_cursor,
                    increment: p.increment,
                    s_length: p.s_length,
                    j_mean: p.j_mean,
                    k_i_mean: p.k_i_mean,
                    k_ii_mean: p.k_ii_mean,
                    k_iii_mean: p.k_iii_mean,
                    k_j_plane_strain: p.k_j_plane_strain,
                    k_j_plane_stress: p.k_j_plane_stress,
                    t_11_mean: p.t_11_mean,
                    temperature_k: p.temperature_k,
                    split: p.split,
                });
            }
            profile_cursor += 1;
        }
        steps.push(PreparedStep {
            increment: inc.increment,
            frame_index: inc.frame_index,
            converged_increment: inc.converged_increment,
            load_factor: inc.load_factor,
            reaction_scalar: inc.reaction_scalar,
            station_range: start..stations.len(),
        });
    }
    PreparedStationSet { all_profiles, stations, steps, max_ring_spread, worst_spread_status, diags }
}
