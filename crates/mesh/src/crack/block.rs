//! Curve-swept `Hex20`/`Hex20R` crack-block assembly, Ring-1 straight-chord midpoint rule,
//! caller-prefixed set emission, outer-shell-only `relax::strong::morph()`, and bounded
//! post-morph `AnalyticSurface` mid-side projection.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use fieldcraft_model::{BiarcSeg2, CavityWallDescriptor, CavityWallGeometry, ElementKind, MAX_COORD, Model, TipMode};

use super::curves::{AnalyticSurface, CrackFrontCurve, add3, dot3, norm3, sample_curve_stations, scale3, sub3};
use super::envelope::{BoreSurfaceSpec, check_dual_buffer, classify_opposite_wall_breakthrough, normal_gap, project_onto_cavity_and_creases};
use super::sweep::{SweepFrame, build_sweep_frames};
use super::tube::{NodeInterner, TipRegistry, full_box_boundary_point, full_box_sector_split, hex20_from_3x3x3};
use super::{CrackSets, max_crack_elements};
use crate::quality::{Validity, certify_collapsed_hex20_wedge, element_validity};
use crate::relax::{Constraints, Freedom, MorphOptions, morph};
use crate::{Error, Result};

/// Maximum halving steps during post-morph mid-side analytic surface projection backoff.
pub const MAX_PROJECTION_BACKOFF_STEPS: usize = 8;
/// Minimum outer transfinite transition rings required in cavity-conformal box mode.
pub const MIN_TRANSITION_RINGS: usize = 2;
/// Minimum `r_core / r_box` ratio in cavity-conformal box mode.
pub const MIN_CORE_TO_BOX_RATIO: f64 = 0.70;
/// Maximum `r_core / r_box` ratio in cavity-conformal box mode.
pub const MAX_CORE_TO_BOX_RATIO: f64 = 0.75;

/// Optional multi-surface cavity-conformal outer box specification (Stage B2b).
///
/// When present on [`CrackBlockParams`], the inner `J`-integral rings stay circular inside
/// `r_core ∈ [0.70, 0.75] * r_box`, and `n_trans >= 2` linear transfinite transition rings map
/// outward to the full `2π` cavity box `[-r_box, +r_box]²` with `±eps_slit` rear-wall wake seam
/// corners at `j = 0` and `j = n_t`. Longitudinal stations are pinned at biarc knot arc-lengths
/// `{s_k}` so `relax::strong::morph()` cannot slide tie nodes across vertical cutter seams.
#[derive(Debug, Clone, PartialEq)]
pub struct CavityBoxSpec {
    /// Exact analytic wall descriptors for the stepped cavity walls.
    pub wall_descriptors: Vec<CavityWallDescriptor>,
    /// Compiled `G1` biarc segments defining axial knot planes `{s_k}`.
    pub biarcs: Vec<BiarcSeg2>,
    /// Outer cavity box half-width `r_box` (SI metres).
    pub r_box: f64,
    /// Inner circular `J`-integral core radius `r_core ∈ [0.70, 0.75] * r_box` (SI metres).
    pub r_core: f64,
    /// Number of linear transfinite transition rings from `r_core` to `r_box` (`>= 2`).
    pub n_trans: usize,
    /// Wake slit half-thickness `eps_slit` (SI metres), offsetting rear seam corners at `j = 0, n_t`.
    pub eps_slit: f64,
}

/// Input parameters for [`generate_crack_block`] (all lengths in SI metres).
#[derive(Debug, Clone, PartialEq)]
pub struct CrackBlockParams {
    pub prefix: String,
    pub crack_plane_normal: [f64; 3],
    pub tip_mode: TipMode,
    /// Target polar-core outer radius in SI metres (may be clamped by `kappa * r_tube < 0.75`).
    pub r_tube: f64,
    /// Total concentric hex rings from the tip/notch outward (`>= 3`).
    pub n_rings: usize,
    /// Geometric radial ring expansion ratio (`1.0..=3.0`).
    pub ring_grading: f64,
    /// Angular sectors around the full `2π` crack-tip tube (even integer `>= 4`).
    pub n_sectors: usize,
    /// Elements along the crack front (even integer `>= 4`).
    pub n_phi: usize,
    /// Endpoint grading exponent reusing `phi_knot` (`1.0..=3.0`).
    pub phi_clustering: f64,
    /// Number of frozen inner polar-core rings excluded from outer-shell `morph()`.
    pub core_rings: usize,
    /// Number of `q`-domain halo rings used for dual-buffer checks.
    pub halo_rings: usize,
    /// Host mesh characteristic edge length at the cavity wall, if anchored to a host cavity.
    pub host_cavity_edge_size: Option<f64>,
    /// Optional smooth analytic tied cavity wall for outer tie-skin projection & `morph()`.
    pub cavity_surface: Option<AnalyticSurface>,
    /// Optional multi-surface cavity-conformal outer box specification (Stage B2b).
    pub cavity_box: Option<CavityBoxSpec>,
    /// Optional 0–2 intersecting analytic free exterior bore surfaces.
    pub bore_faces: Vec<BoreSurfaceSpec>,
}

impl Default for CrackBlockParams {
    fn default() -> Self {
        Self {
            prefix: "cb".into(),
            crack_plane_normal: [0.0, 1.0, 0.0],
            tip_mode: TipMode::CollapsedQuarterPoint,
            r_tube: 0.002,
            n_rings: 6,
            ring_grading: 1.8,
            n_sectors: 8,
            n_phi: 12,
            phi_clustering: 1.75,
            core_rings: 2,
            halo_rings: 2,
            host_cavity_edge_size: None,
            cavity_surface: None,
            cavity_box: None,
            bore_faces: Vec::new(),
        }
    }
}

/// Structured diagnostics emitted by [`generate_crack_block`].
#[derive(Debug, Clone, PartialEq)]
pub struct CrackBlockDiagnostics {
    pub min_jacobian_ratio: f64,
    pub collapsed_wedge_multiplicity: Option<u8>,
    pub curvature_clamped: bool,
    pub max_kappa_r: f64,
    pub max_twist_deg: f64,
    pub used_bishop_fallback: bool,
    pub cavity_straightened: bool,
    pub opposite_wall_breakthrough: bool,
    pub max_normal_gap_over_h: f64,
    pub max_chord_separation_over_h: f64,
    pub min_ring_distance_to_tie: f64,
    pub estimated_elements: usize,
    pub elements_generated: usize,
}

/// Generated curve-swept `Hex20`/`Hex20R` crack-block mesh and caller-prefixed sets.
#[derive(Debug, Clone, PartialEq)]
pub struct CrackBlockMesh {
    pub points: Vec<[f64; 3]>,
    pub elements: Vec<[u32; 20]>,
    pub sets: CrackSets,
    pub diagnostics: CrackBlockDiagnostics,
    pub r_tube_used: f64,
}

/// Pre-allocation element count estimate checked against [`max_crack_elements`].
pub fn estimate_crack_block_elements(n_rings: usize, n_sectors: usize, n_phi: usize) -> Result<usize> {
    let est =
        n_rings.checked_mul(n_sectors).and_then(|v| v.checked_mul(n_phi)).ok_or_else(|| Error::Limit("crack block element count overflow".into()))?;
    let limit = max_crack_elements();
    if est > limit {
        return Err(Error::Limit(format!("estimated crack block element count ({est}) exceeds target limit ({limit})")));
    }
    Ok(est)
}

fn validate_block_params(curve: &dyn CrackFrontCurve, params: &CrackBlockParams) -> Result<()> {
    if params.prefix.trim().is_empty() {
        return Err(Error::Invalid("crack block prefix must not be empty".into()));
    }
    params.tip_mode.validate().map_err(|e| Error::Invalid(e.to_string()))?;
    if !params.r_tube.is_finite() || params.r_tube <= 0.0 || params.r_tube > MAX_COORD {
        return Err(Error::Invalid(format!("r_tube must be finite, positive, and <= {MAX_COORD}, got {}", params.r_tube)));
    }
    if let TipMode::KeyholeRootRadius(rho_0) = params.tip_mode
        && rho_0 >= 0.5 * params.r_tube
    {
        return Err(Error::Invalid(format!("keyhole root radius rho_0 ({rho_0}) must be < 0.5 * r_tube ({})", 0.5 * params.r_tube)));
    }
    if params.n_rings < 3 {
        return Err(Error::Invalid(format!("n_rings must be >= 3, got {}", params.n_rings)));
    }
    if params.n_sectors < 4 || !params.n_sectors.is_multiple_of(2) {
        return Err(Error::Invalid(format!("n_sectors must be an even integer >= 4, got {}", params.n_sectors)));
    }
    if params.n_phi < 4 || !params.n_phi.is_multiple_of(2) {
        return Err(Error::Invalid(format!("n_phi must be an even integer >= 4, got {}", params.n_phi)));
    }
    if !params.ring_grading.is_finite() || !(1.0..=3.0).contains(&params.ring_grading) {
        return Err(Error::Invalid(format!("ring_grading must be in 1.0..=3.0, got {}", params.ring_grading)));
    }
    if !params.phi_clustering.is_finite() || !(1.0..=3.0).contains(&params.phi_clustering) {
        return Err(Error::Invalid(format!("phi_clustering must be in 1.0..=3.0, got {}", params.phi_clustering)));
    }
    if params.bore_faces.len() > super::envelope::MAX_BORE_FACES {
        return Err(Error::Invalid(format!(
            "Stage B2a supports at most {} intersecting bore faces, got {}",
            super::envelope::MAX_BORE_FACES,
            params.bore_faces.len()
        )));
    }
    if let Some(h) = params.host_cavity_edge_size
        && (!h.is_finite() || h <= 0.0)
    {
        return Err(Error::Invalid(format!("host_cavity_edge_size must be finite and positive, got {h}")));
    }
    if !curve.arc_length().is_finite() || curve.arc_length() <= 0.0 {
        return Err(Error::Invalid("crack front curve arc_length must be finite and positive".into()));
    }
    if let Some(spec) = &params.cavity_box {
        full_box_sector_split(params.n_sectors)?;
        if spec.n_trans < MIN_TRANSITION_RINGS {
            return Err(Error::Invalid(format!("cavity_box n_trans ({}) must be >= {MIN_TRANSITION_RINGS}", spec.n_trans)));
        }
        if !spec.r_box.is_finite() || spec.r_box <= 0.0 || spec.r_box > MAX_COORD {
            return Err(Error::Invalid(format!("cavity_box r_box must be finite, positive, and <= {MAX_COORD}, got {}", spec.r_box)));
        }
        let min_core = MIN_CORE_TO_BOX_RATIO * spec.r_box;
        let max_core = MAX_CORE_TO_BOX_RATIO * spec.r_box;
        let tol = 1e-12 * spec.r_box;
        if !spec.r_core.is_finite() || spec.r_core < min_core - tol || spec.r_core > max_core + tol {
            return Err(Error::Invalid(format!(
                "cavity_box r_core ({:.3e}) must be in [{min_core:.3e}, {max_core:.3e}] ([0.70, 0.75] * r_box)",
                spec.r_core
            )));
        }
        if !spec.eps_slit.is_finite() || spec.eps_slit <= 0.0 || spec.eps_slit >= 0.5 * spec.r_box {
            return Err(Error::Invalid(format!(
                "cavity_box eps_slit ({:.3e}) must be finite, positive, and < 0.5 * r_box ({:.3e})",
                spec.eps_slit,
                0.5 * spec.r_box
            )));
        }
        if spec.biarcs.is_empty() {
            return Err(Error::Invalid("cavity_box biarcs must not be empty".into()));
        }
        for seg in &spec.biarcs {
            seg.validate().map_err(|e| Error::Invalid(e.to_string()))?;
        }
        for desc in &spec.wall_descriptors {
            desc.validate().map_err(|e| Error::Invalid(e.to_string()))?;
        }
    }
    Ok(())
}

/// Converts a pure L0 [`CavityWallGeometry`] descriptor into an [`AnalyticSurface`].
fn wall_geometry_to_surface(geom: CavityWallGeometry) -> AnalyticSurface {
    match geom {
        CavityWallGeometry::Plane { origin, normal } => AnalyticSurface::Plane { normal, point: origin },
        CavityWallGeometry::Cylinder { axis_origin, axis_dir, radius } => AnalyticSurface::Cylinder { origin: axis_origin, axis: axis_dir, radius },
    }
}

/// Relative proximity fraction of adjacent base station spacing for snapping interior
/// stations onto biarc knot planes without producing sliver slices.
const KNOT_SNAP_FRAC: f64 = 0.25;

fn arc_dist(a: f64, b: f64, curve_len: f64, closed: bool) -> f64 {
    let d = (a - b).abs();
    if closed { d.min((curve_len - d).abs()) } else { d }
}

/// Merges biarc knot arc-lengths `{s_k}` into `base_stations`, returning the sorted station
/// vector and the set of indices that sit exactly on biarc knot planes.
///
/// Runs two sequential passes so exact matches are claimed before proximity snapping (within
/// `KNOT_SNAP_FRAC * ds_local`) on non-endpoint, non-knot stations.
fn merge_biarc_knot_stations(base_stations: &[f64], biarcs: &[BiarcSeg2], curve_len: f64, closed: bool) -> (Vec<f64>, BTreeSet<usize>) {
    let biarc_s0 = biarcs.first().map_or(0.0, BiarcSeg2::s0);
    let biarc_len = biarcs.last().map_or(0.0, BiarcSeg2::s1) - biarc_s0;
    let scale = if biarc_len > 0.0 { curve_len / biarc_len } else { 1.0 };
    let exact_tol = 1e-9 * curve_len.max(1e-15);

    let mut raw_knots = Vec::with_capacity(biarcs.len() + 1);
    raw_knots.push(0.0);
    for seg in biarcs {
        let s_mapped = (seg.s1() - biarc_s0) * scale;
        if closed && (s_mapped - curve_len).abs() <= exact_tol {
            continue;
        }
        raw_knots.push(s_mapped.clamp(0.0, curve_len));
    }

    let n = base_stations.len();
    let mut merged: Vec<(f64, bool, bool, f64)> = Vec::with_capacity(n + raw_knots.len());
    for (i, &s) in base_stations.iter().enumerate() {
        let (is_fixed_endpoint, ds_local) = if !closed {
            let is_fixed = i == 0 || i + 1 == n;
            let ds = if is_fixed || n < 3 {
                0.0
            } else {
                let ds_prev = s - base_stations[i - 1];
                let ds_next = base_stations[i + 1] - s;
                ds_prev.min(ds_next).max(0.0)
            };
            (is_fixed, ds)
        } else {
            let is_fixed = i == 0;
            let ds = if is_fixed || n < 2 {
                0.0
            } else {
                let ds_prev = s - base_stations[i - 1];
                let ds_next = if i + 1 < n { base_stations[i + 1] - s } else { curve_len - s + base_stations[0] };
                ds_prev.min(ds_next).max(0.0)
            };
            (is_fixed, ds)
        };
        merged.push((s, false, is_fixed_endpoint, ds_local));
    }

    // Pass 1: claim exact matches across all knots before proximity snapping so an earlier
    // knot cannot steal a base station that matches a later knot exactly.
    let mut unmatched_knots = Vec::new();
    for k in raw_knots {
        if let Some(entry) = merged.iter_mut().find(|(s, _, _, _)| arc_dist(*s, k, curve_len, closed) <= exact_tol) {
            if !(closed && entry.0 <= exact_tol && k >= curve_len - exact_tol) {
                entry.0 = k;
            }
            entry.1 = true;
        } else {
            unmatched_knots.push(k);
        }
    }

    // Pass 2: snap remaining knots onto the closest unmatched interior base station within
    // `KNOT_SNAP_FRAC * ds_local`; otherwise insert the knot station verbatim.
    for k in unmatched_knots {
        let best = merged
            .iter()
            .enumerate()
            .filter_map(|(idx, &(s, is_knot, is_fixed, ds_local))| {
                if is_knot || is_fixed || ds_local <= 0.0 {
                    return None;
                }
                let d = arc_dist(s, k, curve_len, closed);
                (d <= KNOT_SNAP_FRAC * ds_local).then_some((idx, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        if let Some((idx, _)) = best {
            merged[idx].0 = k;
            merged[idx].1 = true;
        } else {
            merged.push((k, true, false, 0.0));
        }
    }

    merged.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut stations: Vec<f64> = Vec::with_capacity(merged.len());
    let mut knot_indices = BTreeSet::new();
    for (s, is_knot, _, _) in merged {
        if let Some(&last) = stations.last()
            && (s - last).abs() <= exact_tol
        {
            if is_knot {
                knot_indices.insert(stations.len() - 1);
            }
            continue;
        }
        if is_knot {
            knot_indices.insert(stations.len());
        }
        stations.push(s);
    }
    (stations, knot_indices)
}

/// Maps local cavity-box `(b, n)` coordinates into 3D space using `frame`.
fn cavity_box_point(frame: &SweepFrame, r_box: f64, eps_slit: f64, n_sectors: usize, s_pos: f64) -> [f64; 3] {
    let [b_coord, n_coord] = full_box_boundary_point(r_box, eps_slit, n_sectors, s_pos);
    add3(frame.origin, add3(scale3(frame.b, b_coord), scale3(frame.n, n_coord)))
}

/// Role of an outer tie-skin node or mid-side on the full `2π` cavity box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoxWallRole {
    /// Side wall (`+b` rear or `-b` front), matched against non-cap, non-wake descriptors.
    Side,
    /// Planar cap wall (`+n` top or `-n` bottom), matched against `:cap_pos` / `:cap_neg`.
    Cap,
    /// Longitudinal corner where a side wall intersects a planar cap wall.
    Corner,
}

/// Classifies fractional sector coordinate `s_pos` on the full `2π` cavity box into a wall role.
fn box_wall_role(n_sectors: usize, s_pos: f64) -> BoxWallRole {
    let n_h = n_sectors / 4;
    let rem = n_sectors - 2 * n_h;
    let n_r = (rem / 4).max(1);
    let n_v = rem - 2 * n_r;
    let s0 = n_r as f64;
    let s1 = (n_r + n_h) as f64;
    let s2 = (n_r + n_h + n_v) as f64;
    let s3 = (n_r + 2 * n_h + n_v) as f64;
    let eps = 1e-9;
    if (s_pos - s0).abs() <= eps || (s_pos - s1).abs() <= eps || (s_pos - s2).abs() <= eps || (s_pos - s3).abs() <= eps {
        BoxWallRole::Corner
    } else if (s_pos > s0 && s_pos < s1) || (s_pos > s2 && s_pos < s3) {
        BoxWallRole::Cap
    } else {
        BoxWallRole::Side
    }
}

/// Finds the closest side (`:pos`/`:neg`) and/or cap (`:cap_pos`/`:cap_neg`) [`AnalyticSurface`]
/// in `wall_descriptors` whose station span covers `s_biarc`.
fn match_cavity_box_surfaces(
    wall_descriptors: &[CavityWallDescriptor],
    s_biarc: f64,
    role: BoxWallRole,
    p: [f64; 3],
    tol: f64,
) -> (Option<AnalyticSurface>, Option<AnalyticSurface>) {
    let mut best_side: Option<(f64, AnalyticSurface)> = None;
    let mut best_cap: Option<(f64, AnalyticSurface)> = None;
    for desc in wall_descriptors {
        if desc.face_label.starts_with("crack_wake_") {
            continue;
        }
        let is_cap = desc.face_label.ends_with(":cap_pos") || desc.face_label.ends_with(":cap_neg");
        if is_cap {
            if role == BoxWallRole::Side {
                continue;
            }
            let surf = wall_geometry_to_surface(desc.geometry);
            if let Some(d) = normal_gap(p, &surf)
                && best_cap.is_none_or(|(bd, _)| d < bd)
            {
                best_cap = Some((d, surf));
            }
        } else {
            if role == BoxWallRole::Cap || s_biarc + tol < desc.s0 || s_biarc - tol > desc.s1 {
                continue;
            }
            let surf = wall_geometry_to_surface(desc.geometry);
            if let Some(d) = normal_gap(p, &surf)
                && best_side.is_none_or(|(bd, _)| d < bd)
            {
                best_side = Some((d, surf));
            }
        }
    }
    (best_side.map(|(_, s)| s), best_cap.map(|(_, s)| s))
}

/// Projects `p` onto the matched cavity-box wall(s) for `role`.
///
/// For longitudinal box corners (`BoxWallRole::Corner`), projects orthogonally onto the planar
/// cap wall first and then onto the extruded side wall; because the side-wall axis is parallel
/// to the cap normal, this lands on the exact intersection line/curve of both walls.
fn project_onto_cavity_box_wall(
    wall_descriptors: &[CavityWallDescriptor],
    s_biarc: f64,
    role: BoxWallRole,
    p: [f64; 3],
    tol: f64,
) -> Option<[f64; 3]> {
    let (side_surf, cap_surf) = match_cavity_box_surfaces(wall_descriptors, s_biarc, role, p, tol);
    match role {
        BoxWallRole::Side => side_surf.and_then(|s| s.project(p)),
        BoxWallRole::Cap => cap_surf.and_then(|c| c.project(p)),
        BoxWallRole::Corner => {
            let on_cap = cap_surf.and_then(|c| c.project(p)).unwrap_or(p);
            side_surf.and_then(|s| s.project(on_cap)).or_else(|| cap_surf.and_then(|c| c.project(p)))
        }
    }
}

/// Computes the maximum normal gap of `p` against its matched cavity-box wall(s) for `role`.
fn cavity_box_normal_gap(wall_descriptors: &[CavityWallDescriptor], s_biarc: f64, role: BoxWallRole, p: [f64; 3], tol: f64) -> Option<f64> {
    let (side_surf, cap_surf) = match_cavity_box_surfaces(wall_descriptors, s_biarc, role, p, tol);
    match role {
        BoxWallRole::Side => side_surf.and_then(|s| normal_gap(p, &s)),
        BoxWallRole::Cap => cap_surf.and_then(|c| normal_gap(p, &c)),
        BoxWallRole::Corner => match (side_surf.and_then(|s| normal_gap(p, &s)), cap_surf.and_then(|c| normal_gap(p, &c))) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        },
    }
}

/// Computes strictly increasing radial node positions `[r_0, r_1, ..., r_n]` for `n_rings`.
pub fn compute_ring_radii(r_start: f64, r_end: f64, n_rings: usize, ring_grading: f64) -> Vec<f64> {
    if n_rings == 0 {
        return vec![r_start];
    }
    let span = r_end - r_start;
    let mut widths = Vec::with_capacity(n_rings);
    let mut sum = 0.0;
    let mut w = 1.0;
    for _ in 0..n_rings {
        widths.push(w);
        sum += w;
        w *= ring_grading;
    }
    let mut radii = Vec::with_capacity(n_rings + 1);
    radii.push(r_start);
    let mut acc = 0.0;
    for dw in widths.iter().take(n_rings - 1) {
        acc += dw * (span / sum);
        radii.push(r_start + acc);
    }
    radii.push(r_end);
    radii
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])]
}

fn polar_point(frame: &SweepFrame, r: f64, theta: f64) -> [f64; 3] {
    let (s, c) = (libm::sin(theta), libm::cos(theta));
    let radial = add3(scale3(frame.b, c), scale3(frame.n, s));
    add3(frame.origin, scale3(radial, r))
}

fn interpolate_frame(curve: &dyn CrackFrontCurve, a: &SweepFrame, b: &SweepFrame, t: f64) -> SweepFrame {
    let mix = |u: [f64; 3], v: [f64; 3]| -> [f64; 3] {
        let p = lerp3(u, v, t);
        let l = norm3(p);
        if l > 0.0 { scale3(p, 1.0 / l) } else { u }
    };
    let len = curve.arc_length();
    let s_end = if curve.is_closed() && b.s < a.s { b.s + len } else { b.s };
    let s_raw = a.s + t * (s_end - a.s);
    let s_mid = if curve.is_closed() && s_raw >= len { s_raw - len } else { s_raw };
    SweepFrame {
        s: s_mid,
        origin: curve.eval(s_mid),
        t: mix(a.t, b.t),
        b: mix(a.b, b.b),
        n: mix(a.n, b.n),
        kappa: a.kappa + t * (b.kappa - a.kappa),
        tau_g: a.tau_g + t * (b.tau_g - a.tau_g),
    }
}

/// Returns the 1-based `Hex20` face index (`1..=6`) whose 4 corners match `corners`.
fn find_face_by_corners(conn: &[u32; 20], corners: [u32; 4]) -> Option<u8> {
    ElementKind::Hex20
        .faces()
        .iter()
        .enumerate()
        .find_map(|(fi, fc)| fc.iter().take(4).all(|&idx| corners.contains(&conn[idx])).then_some((fi + 1) as u8))
}

/// Propagates average endpoint displacements to edge mid-sides touching `outer_shell_corners`,
/// preserving curved-front and polar-arc sagitta instead of flattening edges to chords.
fn apply_midside_endpoint_displacements(
    points: &mut [[f64; 3]],
    old_points: &[[f64; 3]],
    elements: &[[u32; 20]],
    outer_shell_corners: &BTreeSet<u32>,
    skip_midsides: &BTreeSet<u32>,
) {
    let edges = ElementKind::Hex20.edges();
    let mut updated = BTreeSet::new();
    for conn in elements {
        if !conn.iter().take(8).any(|n| outer_shell_corners.contains(n)) {
            continue;
        }
        for edge in edges {
            if let [a, b, m] = edge {
                let (na, nb, nm) = (conn[*a], conn[*b], conn[*m]);
                if skip_midsides.contains(&nm) || !updated.insert(nm) {
                    continue;
                }
                if outer_shell_corners.contains(&na) || outer_shell_corners.contains(&nb) {
                    let da = sub3(points[na as usize], old_points[na as usize]);
                    let db = sub3(points[nb as usize], old_points[nb as usize]);
                    points[nm as usize] = add3(old_points[nm as usize], scale3(add3(da, db), 0.5));
                }
            }
        }
    }
}

/// Projects `tie_skin_corners` onto `cavity` (and bore creases) and linearly interpolates the
/// displacement through outer transition rings (`core_end < k < n_r`) while keeping the frozen
/// inner core (`k <= core_end`) untouched. Returns `true` if any corner projection failed.
#[allow(clippy::too_many_arguments)]
fn project_tie_skin_and_interpolate_outer_shell(
    points: &mut [[f64; 3]],
    elements: &[[u32; 20]],
    regular_corners: &BTreeMap<(usize, usize, usize), u32>,
    outer_shell_corners: &BTreeSet<u32>,
    radii: &[f64],
    core_end: usize,
    n_r: usize,
    cavity: &AnalyticSurface,
    bores: &[BoreSurfaceSpec],
    crease_tol: f64,
) -> bool {
    if core_end >= n_r {
        return false;
    }
    let tie_keys: Vec<(usize, usize)> = regular_corners.keys().copied().filter_map(|(k, j, i)| (k == n_r).then_some((j, i))).collect();
    let r_core = radii[core_end];
    let r_span = radii[n_r] - r_core;
    let old_points = points.to_vec();
    let mut any_failed = false;

    for (j, i) in tie_keys {
        let Some(&tie_id) = regular_corners.get(&(n_r, j, i)) else {
            continue;
        };
        let p_orig = points[tie_id as usize];
        let Some(p_proj) = project_onto_cavity_and_creases(p_orig, cavity, bores, crease_tol) else {
            any_failed = true;
            continue;
        };
        let disp = sub3(p_proj, p_orig);
        for (k, &r_k) in radii.iter().enumerate().take(n_r + 1).skip(core_end + 1) {
            if let Some(&cid) = regular_corners.get(&(k, j, i)) {
                points[cid as usize] = if k == n_r {
                    p_proj
                } else {
                    let frac =
                        if r_span > 0.0 { ((r_k - r_core) / r_span).clamp(0.0, 1.0) } else { ((k - core_end) as f64) / ((n_r - core_end) as f64) };
                    add3(points[cid as usize], scale3(disp, frac))
                };
            }
        }
    }

    let no_skip = BTreeSet::new();
    apply_midside_endpoint_displacements(points, &old_points, elements, outer_shell_corners, &no_skip);
    any_failed
}

struct CavityConstraints<'a> {
    surface: &'a AnalyticSurface,
    node_freedom: &'a BTreeMap<u32, Freedom>,
}

impl Constraints for CavityConstraints<'_> {
    fn freedom(&self, node: u32) -> Option<Freedom> {
        self.node_freedom.get(&node).copied()
    }

    fn slide_face(&self, _face: u32, p: [f64; 3], d: [f64; 3]) -> Option<[f64; 3]> {
        self.surface.slide(p, d)
    }

    fn slide_curve(&self, _curve: u32, _p: [f64; 3], _d: [f64; 3]) -> Option<[f64; 3]> {
        None
    }
}

/// Applies outer-shell-only `relax::strong::morph()` followed by bounded post-morph
/// `AnalyticSurface` mid-side projection (at most `MAX_PROJECTION_BACKOFF_STEPS` halving steps).
///
/// Returns `cavity_straightened = true` if any tie-skin mid-side remained at projection factor
/// `alpha < 1.0`.
#[allow(clippy::too_many_arguments)]
fn morph_outer_shell_and_project_midsides(
    points: &mut [[f64; 3]],
    elements: &[[u32; 20]],
    outer_shell_corners: &BTreeSet<u32>,
    tie_skin_corners: &BTreeSet<u32>,
    pinned_axial_nodes: &BTreeSet<u32>,
    tie_skin_midsides: &[(u32, u32, u32)],
    cavity: &AnalyticSurface,
    bores: &[BoreSurfaceSpec],
    crease_tol: f64,
) -> Result<bool> {
    if outer_shell_corners.is_empty() && tie_skin_midsides.is_empty() {
        return Ok(false);
    }

    // Build a lightweight Model for `relax::strong::morph()` using 1-based node/element labels.
    let mut model = Model::default();
    let mut needed_nodes = BTreeSet::new();
    let mut touched_elems = Vec::new();
    for (ei, conn) in elements.iter().enumerate() {
        if conn.iter().take(8).any(|n| outer_shell_corners.contains(n)) {
            touched_elems.push((ei, *conn));
            needed_nodes.extend(conn.iter().copied());
        }
    }
    if !outer_shell_corners.is_empty() && !touched_elems.is_empty() {
        for &nid in &needed_nodes {
            model.set_node(nid + 1, points[nid as usize])?;
        }
        for (ei, conn) in &touched_elems {
            let labels: Vec<u32> = conn.iter().map(|n| n + 1).collect();
            model.set_element((*ei as u32) + 1, ElementKind::Hex20, labels)?;
        }
        let movers: BTreeSet<u32> = outer_shell_corners.iter().filter(|n| !pinned_axial_nodes.contains(n)).map(|n| n + 1).collect();
        let mut node_freedom = BTreeMap::new();
        for &nid in &needed_nodes {
            if tie_skin_corners.contains(&nid) || pinned_axial_nodes.contains(&nid) {
                node_freedom.insert(nid + 1, Freedom::Fixed);
            } else if outer_shell_corners.contains(&nid) {
                node_freedom.insert(nid + 1, Freedom::Free);
            } else {
                node_freedom.insert(nid + 1, Freedom::Fixed);
            }
        }
        let constraints = CavityConstraints { surface: cavity, node_freedom: &node_freedom };
        let options = MorphOptions::default();
        let morphed = morph(&model, &movers, options, &constraints)?;
        let old_points = points.to_vec();
        for (label, pos) in morphed.positions {
            if let Some(slot) = points.get_mut((label - 1) as usize) {
                *slot = pos;
            }
        }
        let tie_mid_ids: BTreeSet<u32> = tie_skin_midsides.iter().map(|&(m, _, _)| m).collect();
        apply_midside_endpoint_displacements(points, &old_points, elements, outer_shell_corners, &tie_mid_ids);
    }

    // Build node -> incident element index map for fast local validity checking during backoff.
    let mut incident: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (ei, conn) in elements.iter().enumerate() {
        for &nid in conn {
            incident.entry(nid).or_default().push(ei);
        }
    }

    let mut straightened = false;
    for &(mid_id, a_id, b_id) in tie_skin_midsides {
        let chord_mid = lerp3(points[a_id as usize], points[b_id as usize], 0.5);
        let Some(target) = project_onto_cavity_and_creases(chord_mid, cavity, bores, crease_tol) else {
            straightened = true;
            continue;
        };
        let old_pos = points[mid_id as usize];
        let mut accepted_alpha = 0.0_f64;
        let mut alpha = 1.0_f64;
        let inc = incident.get(&mid_id).map(Vec::as_slice).unwrap_or(&[]);
        for _ in 0..MAX_PROJECTION_BACKOFF_STEPS {
            let candidate = lerp3(chord_mid, target, alpha);
            points[mid_id as usize] = candidate;
            let all_valid = inc.iter().all(|&ei| {
                let xyz: Vec<[f64; 3]> = elements[ei].iter().map(|&nid| points[nid as usize]).collect();
                element_validity(ElementKind::Hex20, &xyz).is_ok_and(|c| c.validity == Validity::Valid)
            });
            if all_valid {
                accepted_alpha = alpha;
                break;
            }
            alpha *= 0.5;
        }
        if accepted_alpha == 0.0 {
            points[mid_id as usize] = old_pos;
            straightened = true;
        } else if accepted_alpha < 1.0 {
            straightened = true;
        }
    }

    Ok(straightened)
}

/// Generates a deterministic, validated, curve-swept `Hex20`/`Hex20R` crack-block mesh along `curve`.
pub fn generate_crack_block(curve: &dyn CrackFrontCurve, params: &CrackBlockParams) -> Result<CrackBlockMesh> {
    validate_block_params(curve, params)?;
    let initial_est = estimate_crack_block_elements(params.n_rings, params.n_sectors, params.n_phi)?;

    let base_stations = sample_curve_stations(curve, params.n_phi, params.phi_clustering);
    let (stations, knot_station_indices) = if let Some(spec) = &params.cavity_box {
        merge_biarc_knot_stations(&base_stations, &spec.biarcs, curve.arc_length(), curve.is_closed())
    } else {
        (base_stations, BTreeSet::new())
    };
    let sweep = build_sweep_frames(curve, params.crack_plane_normal, &stations, params.r_tube)?;
    let n_elem_phi = if curve.is_closed() { sweep.frames.len() } else { sweep.frames.len() - 1 };
    let n_core_rings = params.n_rings;
    let n_trans = params.cavity_box.as_ref().map_or(0, |s| s.n_trans);
    let n_r = n_core_rings + n_trans;
    let estimated_elements = estimate_crack_block_elements(n_r, params.n_sectors, n_elem_phi)?;
    let _ = initial_est;

    let r_start = params.tip_mode.keyhole_radius().unwrap_or(0.0);
    let r_tube_used = if let Some(spec) = &params.cavity_box { spec.r_box } else { sweep.r_tube };
    let r_core_end = if let Some(spec) = &params.cavity_box { spec.r_core } else { r_tube_used };
    let mut radii = compute_ring_radii(r_start, r_core_end, n_core_rings, params.ring_grading);
    if let Some(spec) = &params.cavity_box {
        for t_idx in 1..=n_trans {
            let frac = (t_idx as f64) / (n_trans as f64);
            radii.push(r_core_end + frac * (spec.r_box - r_core_end));
        }
    }
    let rad_frac = params.tip_mode.radial_midside_fraction();
    let straight_ring1 = params.tip_mode == TipMode::CollapsedQuarterPoint;

    let n_t = params.n_sectors;
    let n_f = sweep.frames.len();
    let closed = curve.is_closed();
    let char_len = r_tube_used.min(curve.arc_length());

    let mut interner = NodeInterner::new(char_len);
    let mut tip_registry = TipRegistry::new();
    let mut tip_mid_registry = TipRegistry::new();

    // Place the crack-face seam (j = 0 / j = n_t, theta = 0 / 2*PI) along `+b = n x t`,
    // which points inward toward the ellipse center for CCW `EllipticFrontCurve` fronts
    // (`semi_elliptical_surface`, `quarter_elliptical_corner`, `embedded_elliptical`).
    let frame_at = |i: usize| -> &SweepFrame { &sweep.frames[i % n_f] };

    let mut elements = Vec::with_capacity(estimated_elements);
    let mut sets = CrackSets::default();
    let pfx = &params.prefix;
    let front_key = format!("{pfx}_front");
    let tip_tied_key = format!("{pfx}_tip_tied");
    let tie_nodes_key = format!("{pfx}_cavity_tie_nodes");
    let tie_faces_key = format!("{pfx}_cavity_tie_faces");
    let crack_face_key = format!("{pfx}_crack_face");
    let inner_core_key = format!("{pfx}_inner_core_nodes");
    let outer_shell_key = format!("{pfx}_outer_shell_nodes");

    let mut inner_core_corners = BTreeSet::new();
    let mut outer_shell_corners = BTreeSet::new();
    let mut tie_skin_corners = BTreeSet::new();
    let mut pinned_axial_nodes = BTreeSet::new();
    let mut tie_skin_midsides_map: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut tie_corner_stations: BTreeMap<u32, f64> = BTreeMap::new();
    let mut tie_corner_tangents: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    let mut tie_corner_roles: BTreeMap<u32, BoxWallRole> = BTreeMap::new();
    let mut tie_mid_roles: BTreeMap<u32, BoxWallRole> = BTreeMap::new();
    let mut front_nodes = BTreeSet::new();
    let mut tip_tied_nodes = BTreeSet::new();
    let mut ring1_elements = Vec::new();
    let mut non_ring1_elements = Vec::new();

    // Deterministic node allocation helpers that preserve crack-face seam separation (j=0 vs j=n_t).
    let mut regular_corners: BTreeMap<(usize, usize, usize), u32> = BTreeMap::new();
    let mut get_corner = |interner: &mut NodeInterner, tip_reg: &mut TipRegistry, k: usize, j: usize, i_raw: usize, xyz: [f64; 3]| -> u32 {
        let i = if closed { i_raw % n_f } else { i_raw };
        if k == 0 && params.tip_mode.is_collapsed() {
            tip_reg.get_or_insert(interner, i, j, xyz)
        } else {
            let key = (k, j, i);
            if let Some(&id) = regular_corners.get(&key) {
                id
            } else {
                let id = interner.push_distinct(xyz);
                regular_corners.insert(key, id);
                id
            }
        }
    };

    // Mid-side caches keyed by exact local slot tuples so shared edges reuse the same node ID.
    let mut mid_nodes: BTreeMap<(usize, usize, usize, u8), u32> = BTreeMap::new();
    let mut get_mid =
        |interner: &mut NodeInterner, tip_mid_reg: &mut TipRegistry, key: (usize, usize, usize, u8), is_tip: bool, xyz: [f64; 3]| -> u32 {
            if is_tip {
                // Keep distinct mid-side nodes along collapsed tip edges for each sector.
                let (k, j, i, kind) = key;
                tip_mid_reg.get_or_insert(interner, i * 2 + 1, j * 4 + usize::from(kind) + k, xyz)
            } else if let Some(&id) = mid_nodes.get(&key) {
                id
            } else {
                let id = interner.push_distinct(xyz);
                mid_nodes.insert(key, id);
                id
            }
        };

    for i_e in 0..n_elem_phi {
        let i0 = i_e;
        let i1 = if closed { (i_e + 1) % n_f } else { i_e + 1 };
        let f0 = frame_at(i0);
        let f1 = frame_at(i1);
        let fm = interpolate_frame(curve, f0, f1, 0.5);
        let chord_origin = lerp3(f0.origin, f1.origin, 0.5);
        let r_blend_span = r_core_end - radii[1];
        let sagitta = norm3(sub3(fm.origin, chord_origin));
        // Ring-by-ring axial origin blend fractions, keeping Ring 1 straight-chord (`blend[0..=1] = 0`)
        // and capping each outer ring's blend displacement at `<= 0.25 * (r_{k+1} - r_k)` so coarse
        // `n_phi` with small `r_tube` never inverts Ring 2+ while preserving exact inter-ring conformity.
        let mut ring_origin_blend = vec![0.0_f64; n_r + 1];
        if straight_ring1 && r_blend_span > 0.0 && sagitta > 0.0 {
            let mut disp = 0.0_f64;
            for k in 1..n_core_rings {
                let dr = radii[k + 1] - radii[k];
                let raw_step = (dr / r_blend_span) * sagitta;
                let max_step = 0.25 * dr;
                disp = (disp + raw_step.min(max_step)).min(sagitta);
                ring_origin_blend[k + 1] = disp / sagitta;
            }
            for k in n_core_rings..n_r {
                ring_origin_blend[k + 1] = ring_origin_blend[n_core_rings];
            }
        }

        // Helper mapping ring index `k` and sector coordinate `s_pos` into 3D space.
        // Inner core rings (`k <= n_core_rings`) stay strictly circular; outer transition rings
        // (`k > n_core_rings`) blend linearly to the cavity box wall with `±eps_slit` rear seam.
        let ring_point = |frame: &SweepFrame, k: usize, s_pos: f64| -> [f64; 3] {
            let theta = 2.0 * PI * s_pos / (n_t as f64);
            if k <= n_core_rings || params.cavity_box.is_none() {
                polar_point(frame, radii[k], theta)
            } else if let Some(spec) = &params.cavity_box {
                let frac = ((k - n_core_rings) as f64) / (n_trans as f64);
                let p_in = polar_point(frame, spec.r_core, theta);
                let p_out = cavity_box_point(frame, spec.r_box, spec.eps_slit, n_t, s_pos);
                lerp3(p_in, p_out, frac)
            } else {
                polar_point(frame, radii[k], theta)
            }
        };

        for j in 0..n_t {
            let s_j0 = j as f64;
            let s_j1 = (j + 1) as f64;
            let s_jm = s_j0 + 0.5;
            let is_seam_j0 = j == 0;
            let is_seam_j1 = j == n_t - 1;

            for k in 0..n_r {
                let is_ring1 = k == 0;
                let is_collapsed_ring1 = is_ring1 && params.tip_mode.is_collapsed();
                let is_transition = k >= n_core_rings;
                let is_outer_wall = k + 1 == n_r;

                // 8 corner positions (iu ∈ {0, 2}, iv ∈ {0, 2}, iw ∈ {0, 2}).
                let c000 = ring_point(f0, k, s_j0);
                let c200 = ring_point(f0, k + 1, s_j0);
                let c220 = ring_point(f0, k + 1, s_j1);
                let c020 = ring_point(f0, k, s_j1);
                let c002 = ring_point(f1, k, s_j0);
                let c202 = ring_point(f1, k + 1, s_j0);
                let c222 = ring_point(f1, k + 1, s_j1);
                let c022 = ring_point(f1, k, s_j1);

                // Mid-side positions. On CollapsedQuarterPoint Ring-1 wedges, keep ALL outer
                // circumferential and axial mid-sides at straight chord midpoints (`delta = 0`)
                // so `det J` retains exact `u^3` divisibility.
                let m100 = lerp3(c000, c200, if is_ring1 { rad_frac } else { 0.5 });
                let m120 = lerp3(c020, c220, if is_ring1 { rad_frac } else { 0.5 });
                let m102 = lerp3(c002, c202, if is_ring1 { rad_frac } else { 0.5 });
                let m122 = lerp3(c022, c222, if is_ring1 { rad_frac } else { 0.5 });

                let fm_outer = if straight_ring1 && r_blend_span > 0.0 {
                    let blend = ring_origin_blend[k + 1];
                    SweepFrame { origin: lerp3(chord_origin, fm.origin, blend), ..fm }
                } else {
                    fm
                };
                let fm_inner = if straight_ring1 && r_blend_span > 0.0 {
                    let blend = ring_origin_blend[k];
                    SweepFrame { origin: lerp3(chord_origin, fm.origin, blend), ..fm }
                } else {
                    fm
                };
                let m010 = if is_collapsed_ring1 { c000 } else { ring_point(f0, k, s_jm) };
                let m012 = if is_collapsed_ring1 { c002 } else { ring_point(f1, k, s_jm) };
                let m001 = if (straight_ring1 && is_collapsed_ring1) || (is_transition && is_seam_j0) {
                    lerp3(c000, c002, 0.5)
                } else {
                    ring_point(&fm_inner, k, s_j0)
                };
                let m021 = if (straight_ring1 && is_collapsed_ring1) || (is_transition && is_seam_j1) {
                    lerp3(c020, c022, 0.5)
                } else {
                    ring_point(&fm_inner, k, s_j1)
                };

                let m210 = if (straight_ring1 && is_collapsed_ring1) || (is_outer_wall && params.cavity_box.is_some()) {
                    lerp3(c200, c220, 0.5)
                } else {
                    ring_point(f0, k + 1, s_jm)
                };
                let m212 = if (straight_ring1 && is_collapsed_ring1) || (is_outer_wall && params.cavity_box.is_some()) {
                    lerp3(c202, c222, 0.5)
                } else {
                    ring_point(f1, k + 1, s_jm)
                };
                let m201 = if straight_ring1 && is_collapsed_ring1 || (is_transition && !is_outer_wall && is_seam_j0) {
                    lerp3(c200, c202, 0.5)
                } else {
                    ring_point(&fm_outer, k + 1, s_j0)
                };
                let m221 = if straight_ring1 && is_collapsed_ring1 || (is_transition && !is_outer_wall && is_seam_j1) {
                    lerp3(c220, c222, 0.5)
                } else {
                    ring_point(&fm_outer, k + 1, s_j1)
                };

                let mut g = [[[0u32; 3]; 3]; 3];
                g[0][0][0] = get_corner(&mut interner, &mut tip_registry, k, j, i0, c000);
                g[2][0][0] = get_corner(&mut interner, &mut tip_registry, k + 1, j, i0, c200);
                g[2][2][0] = get_corner(&mut interner, &mut tip_registry, k + 1, j + 1, i0, c220);
                g[0][2][0] = get_corner(&mut interner, &mut tip_registry, k, j + 1, i0, c020);
                g[0][0][2] = get_corner(&mut interner, &mut tip_registry, k, j, i1, c002);
                g[2][0][2] = get_corner(&mut interner, &mut tip_registry, k + 1, j, i1, c202);
                g[2][2][2] = get_corner(&mut interner, &mut tip_registry, k + 1, j + 1, i1, c222);
                g[0][2][2] = get_corner(&mut interner, &mut tip_registry, k, j + 1, i1, c022);

                // Radial edges (kind = 0).
                g[1][0][0] = get_mid(&mut interner, &mut tip_mid_registry, (k, j, i0, 0), false, m100);
                g[1][2][0] = get_mid(&mut interner, &mut tip_mid_registry, (k, j + 1, i0, 0), false, m120);
                g[1][0][2] = get_mid(&mut interner, &mut tip_mid_registry, (k, j, i1, 0), false, m102);
                g[1][2][2] = get_mid(&mut interner, &mut tip_mid_registry, (k, j + 1, i1, 0), false, m122);

                // Circumferential edges (kind = 1).
                g[0][1][0] = get_mid(&mut interner, &mut tip_mid_registry, (k, j, i0, 1), is_collapsed_ring1, m010);
                g[2][1][0] = get_mid(&mut interner, &mut tip_mid_registry, (k + 1, j, i0, 1), false, m210);
                g[0][1][2] = get_mid(&mut interner, &mut tip_mid_registry, (k, j, i1, 1), is_collapsed_ring1, m012);
                g[2][1][2] = get_mid(&mut interner, &mut tip_mid_registry, (k + 1, j, i1, 1), false, m212);

                // Axial (front-direction) edges (kind = 2).
                g[0][0][1] = get_mid(&mut interner, &mut tip_mid_registry, (k, j, i0, 2), is_collapsed_ring1, m001);
                g[2][0][1] = get_mid(&mut interner, &mut tip_mid_registry, (k + 1, j, i0, 2), false, m201);
                g[0][2][1] = get_mid(&mut interner, &mut tip_mid_registry, (k, j + 1, i0, 2), is_collapsed_ring1, m021);
                g[2][2][1] = get_mid(&mut interner, &mut tip_mid_registry, (k + 1, j + 1, i0, 2), false, m221);

                let conn = hex20_from_3x3x3(g, &interner.points);
                let eid = elements.len() as u32;
                elements.push(conn);

                sets.element_sets.entry(format!("{pfx}_ring_{}", k + 1)).or_default().push(eid);
                if is_collapsed_ring1 {
                    ring1_elements.push(eid);
                    // Record tip nodes for `<prefix>_front` and `<prefix>_tip_tied`.
                    for tip_n in [g[0][0][0], g[0][2][0], g[0][0][2], g[0][2][2], g[0][1][0], g[0][1][2], g[0][0][1], g[0][2][1]] {
                        tip_tied_nodes.insert(tip_n);
                    }
                    if j == 0 {
                        front_nodes.extend([g[0][0][0], g[0][0][1], g[0][0][2]]);
                    }
                } else {
                    non_ring1_elements.push(eid);
                    if k == 0 && j == 0 {
                        front_nodes.extend([g[0][0][0], g[0][0][1], g[0][0][2]]);
                    }
                }

                // Partition corners into frozen inner core vs outer shell (strictly >= 1 ring outside Ring 1).
                let corner_ids = [g[0][0][0], g[2][0][0], g[2][2][0], g[0][2][0], g[0][0][2], g[2][0][2], g[2][2][2], g[0][2][2]];
                if k < params.core_rings.max(1) {
                    inner_core_corners.extend(corner_ids);
                } else {
                    outer_shell_corners.extend(corner_ids);
                }

                // Pin axial coordinates on biarc knot planes `{s_k}` and seam faces in cavity-box mode.
                if params.cavity_box.is_some() {
                    if knot_station_indices.contains(&i0) {
                        pinned_axial_nodes.extend([g[0][0][0], g[2][0][0], g[2][2][0], g[0][2][0]]);
                    }
                    if knot_station_indices.contains(&i1) {
                        pinned_axial_nodes.extend([g[0][0][2], g[2][0][2], g[2][2][2], g[0][2][2]]);
                    }
                    if is_seam_j0 {
                        pinned_axial_nodes.extend([g[0][0][0], g[2][0][0], g[0][0][2], g[2][0][2]]);
                    } else if is_seam_j1 {
                        pinned_axial_nodes.extend([g[0][2][0], g[2][2][0], g[0][2][2], g[2][2][2]]);
                    }
                }

                // Crack-face seam (j == 0 lower face, j == n_t - 1 upper face), matched against
                // ElementKind::Hex20.faces() after orientation rather than hardcoded face numbers.
                if j == 0 {
                    let seam_lower = [g[0][0][0], g[2][0][0], g[0][0][2], g[2][0][2]];
                    let f = find_face_by_corners(&conn, seam_lower)
                        .ok_or_else(|| Error::Failed(format!("crack block `{pfx}` element {eid}: could not match j=0 seam face")))?;
                    sets.face_sets.entry(crack_face_key.clone()).or_default().push((eid, f));
                } else if j == n_t - 1 {
                    let seam_upper = [g[0][2][0], g[2][2][0], g[0][2][2], g[2][2][2]];
                    let f = find_face_by_corners(&conn, seam_upper)
                        .ok_or_else(|| Error::Failed(format!("crack block `{pfx}` element {eid}: could not match j=n_t-1 seam face")))?;
                    sets.face_sets.entry(crack_face_key.clone()).or_default().push((eid, f));
                }

                // Outer tie-skin boundary (k == n_r - 1).
                if k == n_r - 1 {
                    let role_j0 = box_wall_role(n_t, s_j0);
                    let role_j1 = box_wall_role(n_t, s_j1);
                    let role_jm = box_wall_role(n_t, s_jm);
                    tie_skin_corners.extend([g[2][0][0], g[2][2][0], g[2][0][2], g[2][2][2]]);
                    tie_corner_stations.entry(g[2][0][0]).or_insert(f0.s);
                    tie_corner_stations.entry(g[2][2][0]).or_insert(f0.s);
                    tie_corner_stations.entry(g[2][0][2]).or_insert(f1.s);
                    tie_corner_stations.entry(g[2][2][2]).or_insert(f1.s);
                    tie_corner_tangents.entry(g[2][0][0]).or_insert(f0.t);
                    tie_corner_tangents.entry(g[2][2][0]).or_insert(f0.t);
                    tie_corner_tangents.entry(g[2][0][2]).or_insert(f1.t);
                    tie_corner_tangents.entry(g[2][2][2]).or_insert(f1.t);
                    tie_corner_roles.entry(g[2][0][0]).or_insert(role_j0);
                    tie_corner_roles.entry(g[2][2][0]).or_insert(role_j1);
                    tie_corner_roles.entry(g[2][0][2]).or_insert(role_j0);
                    tie_corner_roles.entry(g[2][2][2]).or_insert(role_j1);
                    tie_skin_midsides_map.entry(g[2][1][0]).or_insert((g[2][0][0], g[2][2][0]));
                    tie_skin_midsides_map.entry(g[2][1][2]).or_insert((g[2][0][2], g[2][2][2]));
                    tie_skin_midsides_map.entry(g[2][0][1]).or_insert((g[2][0][0], g[2][0][2]));
                    tie_skin_midsides_map.entry(g[2][2][1]).or_insert((g[2][2][0], g[2][2][2]));
                    tie_mid_roles.entry(g[2][1][0]).or_insert(role_jm);
                    tie_mid_roles.entry(g[2][1][2]).or_insert(role_jm);
                    tie_mid_roles.entry(g[2][0][1]).or_insert(role_j0);
                    tie_mid_roles.entry(g[2][2][1]).or_insert(role_j1);
                    let outer_set = [g[2][0][0], g[2][2][0], g[2][0][2], g[2][2][2]];
                    if let Some(f) = find_face_by_corners(&conn, outer_set) {
                        sets.face_sets.entry(tie_faces_key.clone()).or_default().push((eid, f));
                    }
                }
            }
        }
    }

    // Never allow inner polar core / Ring-1 corners inside outer-shell `morph()`.
    outer_shell_corners.retain(|n| !inner_core_corners.contains(n));

    let mut points = interner.points;
    let mut cavity_straightened = false;
    let mut max_normal_gap_over_h = 0.0_f64;
    let mut max_chord_separation_over_h = 0.0_f64;
    let mut opposite_wall_breakthrough = false;

    if let Some(cavity) = &params.cavity_surface {
        let h_ref = params.host_cavity_edge_size.unwrap_or_else(|| r_tube_used / (n_r as f64));
        let crease_tol = 0.25 * h_ref;
        let core_end = params.core_rings.max(1).min(n_r);
        let corner_proj_failed = project_tie_skin_and_interpolate_outer_shell(
            &mut points,
            &elements,
            &regular_corners,
            &outer_shell_corners,
            &radii,
            core_end,
            n_r,
            cavity,
            &params.bore_faces,
            crease_tol,
        );
        let tie_mids: Vec<(u32, u32, u32)> = tie_skin_midsides_map.iter().map(|(&m, &(a, b))| (m, a, b)).collect();
        let mid_straightened = morph_outer_shell_and_project_midsides(
            &mut points,
            &elements,
            &outer_shell_corners,
            &tie_skin_corners,
            &pinned_axial_nodes,
            &tie_mids,
            cavity,
            &params.bore_faces,
            crease_tol,
        )?;
        cavity_straightened = corner_proj_failed || mid_straightened;
        let tie_pts: Vec<[f64; 3]> = tie_skin_corners.iter().map(|&n| points[n as usize]).collect();
        opposite_wall_breakthrough = classify_opposite_wall_breakthrough(&tie_pts, &params.bore_faces, 1e-4 * h_ref.max(1e-12));
        for &n in &tie_skin_corners {
            if let Some(g) = normal_gap(points[n as usize], cavity) {
                max_normal_gap_over_h = max_normal_gap_over_h.max(g / h_ref);
            }
        }
        for &(m, a, b) in &tie_mids {
            let chord_mid = lerp3(points[a as usize], points[b as usize], 0.5);
            let sep = norm3(sub3(points[m as usize], chord_mid));
            max_chord_separation_over_h = max_chord_separation_over_h.max(sep / h_ref);
            if let Some(g) = normal_gap(points[m as usize], cavity) {
                max_normal_gap_over_h = max_normal_gap_over_h.max(g / h_ref);
            }
        }
    } else if let Some(spec) = &params.cavity_box {
        // Project outer tie-skin corners (intersecting adjacent walls along the 4 longitudinal
        // box corners, respecting `pinned_axial_nodes` at `{s_k}`) and all outer mid-sides onto
        // their matched `wall_descriptors` with `MAX_PROJECTION_BACKOFF_STEPS` Bernstein backoff.
        let h_ref = params.host_cavity_edge_size.unwrap_or_else(|| spec.r_box / (n_r as f64));
        let curve_len = curve.arc_length();
        let biarc_s0 = spec.biarcs.first().map_or(0.0, BiarcSeg2::s0);
        let biarc_len = spec.biarcs.last().map_or(0.0, BiarcSeg2::s1) - biarc_s0;
        let to_biarc_s =
            |s_curve: f64| -> f64 { if curve_len > 0.0 && biarc_len > 0.0 { biarc_s0 + s_curve * (biarc_len / curve_len) } else { s_curve } };
        let span_tol = 1e-9 * biarc_len.max(1e-15);

        let tie_mids: Vec<(u32, u32, u32)> = tie_skin_midsides_map.iter().map(|(&m, &(a, b))| (m, a, b)).collect();
        let tie_mid_ids: BTreeSet<u32> = tie_mids.iter().map(|&(m, _, _)| m).collect();
        let core_end = n_core_rings.min(n_r);
        let r_core = radii[core_end];
        let r_span = radii[n_r] - r_core;
        let old_points = points.to_vec();

        // 1. Project outer tie-skin corners and linearly interpolate displacement into transition rings.
        let tie_keys: Vec<(usize, usize)> = regular_corners.keys().copied().filter_map(|(k, j, i)| (k == n_r).then_some((j, i))).collect();
        for (j, i) in tie_keys {
            let Some(&tie_id) = regular_corners.get(&(n_r, j, i)) else {
                continue;
            };
            let p_orig = points[tie_id as usize];
            let s_biarc = to_biarc_s(tie_corner_stations.get(&tie_id).copied().unwrap_or(0.0));
            let role = tie_corner_roles.get(&tie_id).copied().unwrap_or(BoxWallRole::Side);
            let Some(p_proj_raw) = project_onto_cavity_box_wall(&spec.wall_descriptors, s_biarc, role, p_orig, span_tol) else {
                cavity_straightened = true;
                continue;
            };
            let p_proj = if pinned_axial_nodes.contains(&tie_id)
                && let Some(&t_dir) = tie_corner_tangents.get(&tie_id)
            {
                let d = sub3(p_proj_raw, p_orig);
                sub3(p_proj_raw, scale3(t_dir, dot3(d, t_dir)))
            } else {
                p_proj_raw
            };
            let disp = sub3(p_proj, p_orig);
            for (k, &r_k) in radii.iter().enumerate().take(n_r + 1).skip(core_end + 1) {
                if let Some(&cid) = regular_corners.get(&(k, j, i)) {
                    points[cid as usize] = if k == n_r {
                        p_proj
                    } else {
                        let frac = if r_span > 0.0 {
                            ((r_k - r_core) / r_span).clamp(0.0, 1.0)
                        } else {
                            ((k - core_end) as f64) / ((n_r - core_end) as f64)
                        };
                        add3(points[cid as usize], scale3(disp, frac))
                    };
                }
            }
        }
        apply_midside_endpoint_displacements(&mut points, &old_points, &elements, &outer_shell_corners, &tie_mid_ids);

        // 2. Project all outer tie-skin mid-sides onto matched wall descriptors with Bernstein backoff.
        let mut incident: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (ei, conn) in elements.iter().enumerate() {
            for &nid in conn {
                incident.entry(nid).or_default().push(ei);
            }
        }
        for &(mid_id, a_id, b_id) in &tie_mids {
            let chord_mid = lerp3(points[a_id as usize], points[b_id as usize], 0.5);
            let sa = to_biarc_s(tie_corner_stations.get(&a_id).copied().unwrap_or(0.0));
            let sb = to_biarc_s(tie_corner_stations.get(&b_id).copied().unwrap_or(0.0));
            let sm = 0.5 * (sa + sb);
            let role = tie_mid_roles.get(&mid_id).copied().unwrap_or(BoxWallRole::Side);
            let Some(target) = project_onto_cavity_box_wall(&spec.wall_descriptors, sm, role, chord_mid, span_tol) else {
                cavity_straightened = true;
                continue;
            };
            let old_pos = points[mid_id as usize];
            let mut accepted_alpha = 0.0_f64;
            let mut alpha = 1.0_f64;
            let inc = incident.get(&mid_id).map(Vec::as_slice).unwrap_or(&[]);
            for _ in 0..MAX_PROJECTION_BACKOFF_STEPS {
                let candidate = lerp3(chord_mid, target, alpha);
                points[mid_id as usize] = candidate;
                let all_valid = inc.iter().all(|&ei| {
                    let xyz: Vec<[f64; 3]> = elements[ei].iter().map(|&nid| points[nid as usize]).collect();
                    element_validity(ElementKind::Hex20, &xyz).is_ok_and(|c| c.validity == Validity::Valid)
                });
                if all_valid {
                    accepted_alpha = alpha;
                    break;
                }
                alpha *= 0.5;
            }
            if accepted_alpha == 0.0 {
                points[mid_id as usize] = old_pos;
                cavity_straightened = true;
            } else if accepted_alpha < 1.0 {
                cavity_straightened = true;
            }
        }

        // 3. Measure normal gap against the matched wall descriptors using scaled `s_biarc`.
        for &n in &tie_skin_corners {
            let p = points[n as usize];
            let s_biarc = to_biarc_s(tie_corner_stations.get(&n).copied().unwrap_or(0.0));
            let role = tie_corner_roles.get(&n).copied().unwrap_or(BoxWallRole::Side);
            if let Some(g) = cavity_box_normal_gap(&spec.wall_descriptors, s_biarc, role, p, span_tol) {
                max_normal_gap_over_h = max_normal_gap_over_h.max(g / h_ref);
            }
        }
        for &(m, a, b) in &tie_mids {
            let chord_mid = lerp3(points[a as usize], points[b as usize], 0.5);
            let sep = norm3(sub3(points[m as usize], chord_mid));
            max_chord_separation_over_h = max_chord_separation_over_h.max(sep / h_ref);
            let sa = to_biarc_s(tie_corner_stations.get(&a).copied().unwrap_or(0.0));
            let sb = to_biarc_s(tie_corner_stations.get(&b).copied().unwrap_or(0.0));
            let sm = 0.5 * (sa + sb);
            let role = tie_mid_roles.get(&m).copied().unwrap_or(BoxWallRole::Side);
            let p = points[m as usize];
            if let Some(g) = cavity_box_normal_gap(&spec.wall_descriptors, sm, role, p, span_tol) {
                max_normal_gap_over_h = max_normal_gap_over_h.max(g / h_ref);
            }
        }
    }

    // Certify all Ring-1 collapsed wedges via multiplicity-aware factorized Bernstein certification.
    let require_k3 = params.tip_mode == TipMode::CollapsedQuarterPoint;
    let mut min_jacobian_ratio = f64::INFINITY;
    let mut collapsed_wedge_multiplicity: Option<u8> = None;

    for &eid in &ring1_elements {
        let xyz: Vec<[f64; 3]> = elements[eid as usize].iter().map(|&nid| points[nid as usize]).collect();
        let check = certify_collapsed_hex20_wedge(&xyz, require_k3)?;
        if check.validity != Validity::Valid {
            return Err(Error::Failed(format!(
                "crack block `{}` ring-1 collapsed wedge {eid} failed factorized Bernstein certification (multiplicity={:?}, ratio={})",
                params.prefix, check.collapsed_wedge_multiplicity, check.ratio
            )));
        }
        min_jacobian_ratio = min_jacobian_ratio.min(check.ratio);
        collapsed_wedge_multiplicity = match (collapsed_wedge_multiplicity, check.collapsed_wedge_multiplicity) {
            (None, m) => m,
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
        };
    }

    // Certify all non-collapsed Hex20 elements through standard Bernstein certification.
    for &eid in &non_ring1_elements {
        let xyz: Vec<[f64; 3]> = elements[eid as usize].iter().map(|&nid| points[nid as usize]).collect();
        let check = element_validity(ElementKind::Hex20, &xyz)?;
        if check.validity != Validity::Valid {
            return Err(Error::Failed(format!(
                "crack block `{}` element {eid} failed Bernstein Jacobian certification (ratio={})",
                params.prefix, check.ratio
            )));
        }
        min_jacobian_ratio = min_jacobian_ratio.min(check.ratio);
    }

    if !min_jacobian_ratio.is_finite() {
        min_jacobian_ratio = 0.0;
    }

    // Dual-buffer distance from outer boundary of `halo_rings` to the tie skin.
    let halo_idx = params.halo_rings.min(n_r);
    let d_buf = radii[n_r] - radii[halo_idx];
    if let Some(h_host) = params.host_cavity_edge_size {
        let status = check_dual_buffer(n_r, params.halo_rings, d_buf, h_host);
        if !status.satisfied {
            return Err(Error::Invalid(format!(
                "crack block `{}` violates B1 dual buffer invariant (outer_rings={}, d_buf={:.3e}, required={:.3e})",
                params.prefix, status.outer_ring_count, status.d_buf, status.required_d_buf
            )));
        }
    }

    // Populate caller-prefixed sets deterministically.
    sets.node_sets.insert(front_key, front_nodes.into_iter().collect());
    if params.tip_mode.emits_tip_tied() {
        sets.node_sets.insert(tip_tied_key, tip_tied_nodes.into_iter().collect());
    }
    sets.node_sets.insert(tie_nodes_key, tie_skin_corners.into_iter().collect());
    sets.node_sets.insert(inner_core_key, inner_core_corners.into_iter().collect());
    sets.node_sets.insert(outer_shell_key, outer_shell_corners.into_iter().collect());
    sets.face_sets.entry(tie_faces_key).or_default();

    for nodes in sets.node_sets.values_mut() {
        nodes.sort_unstable();
        nodes.dedup();
    }
    for elems in sets.element_sets.values_mut() {
        elems.sort_unstable();
        elems.dedup();
    }
    for faces in sets.face_sets.values_mut() {
        faces.sort_unstable();
        faces.dedup();
    }

    let elements_generated = elements.len();
    Ok(CrackBlockMesh {
        points,
        elements,
        sets,
        diagnostics: CrackBlockDiagnostics {
            min_jacobian_ratio,
            collapsed_wedge_multiplicity,
            curvature_clamped: sweep.curvature_clamped,
            max_kappa_r: sweep.max_kappa_r,
            max_twist_deg: sweep.max_twist_deg,
            used_bishop_fallback: sweep.used_bishop_fallback,
            cavity_straightened,
            opposite_wall_breakthrough,
            max_normal_gap_over_h,
            max_chord_separation_over_h,
            min_ring_distance_to_tie: d_buf,
            estimated_elements,
            elements_generated,
        },
        r_tube_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crack::biarc::compile_crack_cavity_curve;
    use crate::crack::curves::{embedded_elliptical, quarter_elliptical_corner};
    use fieldcraft_model::CrackCurveInput;

    fn min_station_spacing(stations: &[f64], curve_len: f64, closed: bool) -> f64 {
        if stations.len() < 2 {
            return curve_len;
        }
        let mut min_ds = f64::INFINITY;
        for w in stations.windows(2) {
            min_ds = min_ds.min(w[1] - w[0]);
        }
        if closed {
            min_ds = min_ds.min(curve_len - stations[stations.len() - 1] + stations[0]);
        }
        min_ds
    }

    fn min_edge_length_in_mesh(mesh: &CrackBlockMesh) -> f64 {
        let mut min_len = f64::INFINITY;
        for conn in &mesh.elements {
            for edge in ElementKind::Hex20.edges() {
                let [a, b, _] = **edge else { continue };
                let pa = mesh.points[conn[a] as usize];
                let pb = mesh.points[conn[b] as usize];
                let l = norm3(sub3(pb, pa));
                if l > 0.0 && l < min_len {
                    min_len = l;
                }
            }
        }
        min_len
    }

    fn make_seg(s0: f64, s1: f64) -> BiarcSeg2 {
        BiarcSeg2::Line { start: [s0, 0.0], end: [s1, 0.0], s0, s1 }
    }

    #[test]
    fn merge_biarc_knot_stations_adversarial_helper_sweep() {
        // 1. Open quarter-circle and a/c=0.125 ellipse across phi_clustering sweep.
        let qc = quarter_elliptical_corner(0.010, 0.010, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
        let el = quarter_elliptical_corner(0.005, 0.040, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
        let closed_el = embedded_elliptical(0.005, 0.020, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();

        for clustering in [1.0, 1.35, 1.75, 2.25] {
            // Open quarter-circle with 4 equal biarc knots.
            let len_qc = qc.arc_length();
            let base_qc = sample_curve_stations(&qc, 12, clustering);
            let biarcs_qc: Vec<BiarcSeg2> = (0..4).map(|i| make_seg(i as f64 * len_qc / 4.0, (i + 1) as f64 * len_qc / 4.0)).collect();
            let (st_qc, _) = merge_biarc_knot_stations(&base_qc, &biarcs_qc, len_qc, false);
            assert!((st_qc[0] - 0.0).abs() < 1e-15);
            assert!((st_qc[st_qc.len() - 1] - len_qc).abs() < 1e-12);
            let min_base_qc = min_station_spacing(&base_qc, len_qc, false);
            let min_st_qc = min_station_spacing(&st_qc, len_qc, false);
            assert!(
                min_st_qc >= KNOT_SNAP_FRAC * min_base_qc - 1e-12,
                "qc clustering={clustering}: min_st={min_st_qc:.3e} < 0.25 * {min_base_qc:.3e}"
            );

            // Closed ellipse: station[0] == 0.0, no duplicate curve_len, wrap-around spacing bound.
            let len_cl = closed_el.arc_length();
            let base_cl = sample_curve_stations(&closed_el, 16, clustering);
            let biarcs_cl: Vec<BiarcSeg2> = (0..4).map(|i| make_seg(i as f64 * len_cl / 4.0, (i + 1) as f64 * len_cl / 4.0)).collect();
            let (st_cl, _) = merge_biarc_knot_stations(&base_cl, &biarcs_cl, len_cl, true);
            assert_eq!(st_cl[0], 0.0);
            assert!(st_cl[st_cl.len() - 1] < len_cl - 1e-9 * len_cl);
            let min_base_cl = min_station_spacing(&base_cl, len_cl, true);
            let min_st_cl = min_station_spacing(&st_cl, len_cl, true);
            assert!(
                min_st_cl >= KNOT_SNAP_FRAC * min_base_cl - 1e-12,
                "closed clustering={clustering}: min_st={min_st_cl:.3e} < 0.25 * {min_base_cl:.3e}"
            );

            // Verify ellipse base stations keep endpoints exact.
            let len_el = el.arc_length();
            let base_el = sample_curve_stations(&el, 12, clustering);
            let biarcs_el: Vec<BiarcSeg2> = (0..4).map(|i| make_seg(i as f64 * len_el / 4.0, (i + 1) as f64 * len_el / 4.0)).collect();
            let (st_el, _) = merge_biarc_knot_stations(&base_el, &biarcs_el, len_el, false);
            assert_eq!(st_el[0], 0.0);
            assert!((st_el[st_el.len() - 1] - len_el).abs() < 1e-12);
        }

        // 2. Two distinct knots separated by 0.15 * ds_local must BOTH survive.
        let base = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let close_biarcs = vec![make_seg(0.0, 1.05), make_seg(1.05, 1.20), make_seg(1.20, 4.0)];
        let (st, knots) = merge_biarc_knot_stations(&base, &close_biarcs, 4.0, false);
        assert!(st.iter().any(|&s| (s - 1.05).abs() < 1e-12), "missing 1.05 in {st:?}");
        assert!(st.iter().any(|&s| (s - 1.20).abs() < 1e-12), "missing 1.20 in {st:?}");
        assert!(knots.len() >= 4, "expected both distinct knots in {knots:?}");

        // 3. Earlier knot within 0.25 * ds_local must NOT steal a base station that matches a later knot exactly.
        let steal_biarcs = vec![make_seg(0.0, 2.10), make_seg(2.10, 2.0), make_seg(2.0, 4.0)];
        let (st_steal, knots_steal) = merge_biarc_knot_stations(&base, &steal_biarcs, 4.0, false);
        assert!(st_steal.iter().any(|&s| (s - 2.0).abs() < 1e-12), "exact knot 2.0 was stolen: {st_steal:?}");
        assert!(st_steal.iter().any(|&s| (s - 2.10).abs() < 1e-12), "nearby knot 2.10 missing: {st_steal:?}");
        let idx_20 = st_steal.iter().position(|&s| (s - 2.0).abs() < 1e-12).unwrap();
        let idx_21 = st_steal.iter().position(|&s| (s - 2.10).abs() < 1e-12).unwrap();
        assert!(knots_steal.contains(&idx_20) && knots_steal.contains(&idx_21));
    }

    #[test]
    fn generate_crack_block_clustered_biarc_end_to_end() {
        let qc = quarter_elliptical_corner(0.010, 0.010, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
        let qc_in = CrackCurveInput::Constructor {
            curve_kind: "quarter_elliptical_corner".into(),
            a: 0.010,
            c: 0.010,
            t: 0.200,
            point: [0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            crack_normal: [0.0, 1.0, 0.0],
        };
        let compiled_qc = compile_crack_cavity_curve(&qc_in, Some(0.004), 1e-6).unwrap();

        for n_phi in [8_usize, 12, 16] {
            let params = CrackBlockParams {
                prefix: "qc".into(),
                crack_plane_normal: [0.0, 1.0, 0.0],
                r_tube: 0.004,
                n_rings: 3,
                n_sectors: 8,
                n_phi,
                ring_grading: 1.8,
                phi_clustering: 1.75,
                tip_mode: TipMode::CollapsedQuarterPoint,
                core_rings: 2,
                halo_rings: 2,
                bore_faces: Vec::new(),
                host_cavity_edge_size: None,
                cavity_surface: None,
                cavity_box: Some(CavityBoxSpec {
                    r_box: compiled_qc.r_box,
                    r_core: 0.75 * compiled_qc.r_box,
                    eps_slit: compiled_qc.eps_slit,
                    n_trans: MIN_TRANSITION_RINGS,
                    biarcs: compiled_qc.biarcs.clone(),
                    wall_descriptors: compiled_qc.wall_descriptors.clone(),
                }),
            };
            let mesh = generate_crack_block(&qc, &params).unwrap();
            let n_elem_phi = mesh.elements.len() / ((params.n_rings + MIN_TRANSITION_RINGS) * params.n_sectors);
            assert!(n_elem_phi >= n_phi, "qc n_phi={n_phi}: n_elem_phi={n_elem_phi}");
            if n_phi == 12 {
                assert_eq!(n_elem_phi, 12, "quarter-circle n_phi=12 phi_clustering=1.75 must emit exact 12 slices (no sliver)");
            }
            assert!(mesh.diagnostics.min_jacobian_ratio > 0.2, "qc n_phi={n_phi}: min_jac={}", mesh.diagnostics.min_jacobian_ratio);
            let min_edge = min_edge_length_in_mesh(&mesh);
            let base_qc = sample_curve_stations(&qc, n_phi, 1.75);
            let min_base = min_station_spacing(&base_qc, qc.arc_length(), false);
            assert!(min_edge >= 0.05 * min_base, "qc n_phi={n_phi}: min_edge={min_edge:.3e}, min_base={min_base:.3e}");
        }

        // B1-like a/c = 0.125 ellipse: inspect biarc knot placement near phi = 0 and verify valid mesh.
        let el = quarter_elliptical_corner(0.005, 0.040, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
        let el_in = CrackCurveInput::Constructor {
            curve_kind: "quarter_elliptical_corner".into(),
            a: 0.005,
            c: 0.040,
            t: 0.200,
            point: [0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            crack_normal: [0.0, 1.0, 0.0],
        };
        let compiled_el = compile_crack_cavity_curve(&el_in, Some(0.00028), 1e-7).unwrap();
        let el_len = el.arc_length();
        let knot_fracs: Vec<f64> = compiled_el.biarcs.iter().map(|s| s.s1() / el_len).collect();
        eprintln!("B1-like a/c=0.125 biarc knot count={} fracs={knot_fracs:.4?}", compiled_el.biarcs.len());
        for n_phi in [8_usize, 12, 16] {
            let params = CrackBlockParams {
                prefix: "el".into(),
                crack_plane_normal: [0.0, 1.0, 0.0],
                r_tube: compiled_el.r_box,
                n_rings: 3,
                n_sectors: 8,
                n_phi,
                ring_grading: 1.8,
                phi_clustering: 1.75,
                tip_mode: TipMode::CollapsedQuarterPoint,
                core_rings: 2,
                halo_rings: 2,
                bore_faces: Vec::new(),
                host_cavity_edge_size: None,
                cavity_surface: None,
                cavity_box: Some(CavityBoxSpec {
                    r_box: compiled_el.r_box,
                    r_core: 0.75 * compiled_el.r_box,
                    eps_slit: compiled_el.eps_slit,
                    n_trans: MIN_TRANSITION_RINGS,
                    biarcs: compiled_el.biarcs.clone(),
                    wall_descriptors: compiled_el.wall_descriptors.clone(),
                }),
            };
            let mesh = generate_crack_block(&el, &params).unwrap();
            let n_elem_phi = mesh.elements.len() / ((params.n_rings + MIN_TRANSITION_RINGS) * params.n_sectors);
            assert!(n_elem_phi >= n_phi, "el n_phi={n_phi}: n_elem_phi={n_elem_phi}");
            assert!(mesh.diagnostics.min_jacobian_ratio > 0.2, "el n_phi={n_phi}: min_jac={}", mesh.diagnostics.min_jacobian_ratio);
        }
    }
}
