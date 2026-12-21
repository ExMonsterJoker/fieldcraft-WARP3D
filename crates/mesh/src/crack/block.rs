//! Curve-swept `Hex20`/`Hex20R` crack-block assembly, Ring-1 straight-chord midpoint rule,
//! caller-prefixed set emission, outer-shell-only `relax::strong::morph()`, and bounded
//! post-morph `AnalyticSurface` mid-side projection.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use fieldcraft_model::{ElementKind, MAX_COORD, Model, TipMode};

use super::curves::{AnalyticSurface, CrackFrontCurve, add3, norm3, sample_curve_stations, scale3, sub3};
use super::envelope::{BoreSurfaceSpec, check_dual_buffer, classify_opposite_wall_breakthrough, normal_gap, project_onto_cavity_and_creases};
use super::sweep::{SweepFrame, build_sweep_frames};
use super::tube::{NodeInterner, TipRegistry, hex20_from_3x3x3};
use super::{CrackSets, max_crack_elements};
use crate::quality::{Validity, certify_collapsed_hex20_wedge, element_validity};
use crate::relax::{Constraints, Freedom, MorphOptions, morph};
use crate::{Error, Result};

/// Maximum halving steps during post-morph mid-side analytic surface projection backoff.
pub const MAX_PROJECTION_BACKOFF_STEPS: usize = 8;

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
    Ok(())
}

/// Computes strictly increasing radial node positions `[r_0, r_1, ..., r_n]` for `n_rings`.
fn compute_ring_radii(r_start: f64, r_end: f64, n_rings: usize, ring_grading: f64) -> Vec<f64> {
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
fn morph_outer_shell_and_project_midsides(
    points: &mut [[f64; 3]],
    elements: &[[u32; 20]],
    outer_shell_corners: &BTreeSet<u32>,
    tie_skin_corners: &BTreeSet<u32>,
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
        let movers: BTreeSet<u32> = outer_shell_corners.iter().map(|n| n + 1).collect();
        let mut node_freedom = BTreeMap::new();
        for &nid in &needed_nodes {
            if tie_skin_corners.contains(&nid) {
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

    let stations = sample_curve_stations(curve, params.n_phi, params.phi_clustering);
    let sweep = build_sweep_frames(curve, params.crack_plane_normal, &stations, params.r_tube)?;
    let n_elem_phi = if curve.is_closed() { sweep.frames.len() } else { sweep.frames.len() - 1 };
    let estimated_elements = estimate_crack_block_elements(params.n_rings, params.n_sectors, n_elem_phi)?;
    let _ = initial_est;

    let r_start = params.tip_mode.keyhole_radius().unwrap_or(0.0);
    let r_tube_used = sweep.r_tube;
    let radii = compute_ring_radii(r_start, r_tube_used, params.n_rings, params.ring_grading);
    let rad_frac = params.tip_mode.radial_midside_fraction();
    let straight_ring1 = params.tip_mode == TipMode::CollapsedQuarterPoint;

    let n_r = params.n_rings;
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
    let theta_at = |t_idx: usize| -> f64 { 2.0 * PI * (t_idx as f64) / (n_t as f64) };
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
    let mut tie_skin_midsides_map: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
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
        let r_blend_span = r_tube_used - radii[1];
        let sagitta = norm3(sub3(fm.origin, chord_origin));
        // Ring-by-ring axial origin blend fractions, keeping Ring 1 straight-chord (`blend[0..=1] = 0`)
        // and capping each outer ring's blend displacement at `<= 0.25 * (r_{k+1} - r_k)` so coarse
        // `n_phi` with small `r_tube` never inverts Ring 2+ while preserving exact inter-ring conformity.
        let mut ring_origin_blend = vec![0.0_f64; n_r + 1];
        if straight_ring1 && r_blend_span > 0.0 && sagitta > 0.0 {
            let mut disp = 0.0_f64;
            for k in 1..n_r {
                let dr = radii[k + 1] - radii[k];
                let raw_step = (dr / r_blend_span) * sagitta;
                let max_step = 0.25 * dr;
                disp = (disp + raw_step.min(max_step)).min(sagitta);
                ring_origin_blend[k + 1] = disp / sagitta;
            }
        }

        for j in 0..n_t {
            let th0 = theta_at(j);
            let th1 = theta_at(j + 1);
            let thm = 0.5 * (th0 + th1);

            for k in 0..n_r {
                let r0 = radii[k];
                let r1 = radii[k + 1];
                let rm = if k == 0 { r0 + rad_frac * (r1 - r0) } else { 0.5 * (r0 + r1) };
                let is_ring1 = k == 0;
                let is_collapsed_ring1 = is_ring1 && params.tip_mode.is_collapsed();

                // 8 corner positions (iu ∈ {0, 2}, iv ∈ {0, 2}, iw ∈ {0, 2}).
                let c000 = polar_point(f0, r0, th0);
                let c200 = polar_point(f0, r1, th0);
                let c220 = polar_point(f0, r1, th1);
                let c020 = polar_point(f0, r0, th1);
                let c002 = polar_point(f1, r0, th0);
                let c202 = polar_point(f1, r1, th0);
                let c222 = polar_point(f1, r1, th1);
                let c022 = polar_point(f1, r0, th1);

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
                let m010 = if is_collapsed_ring1 { c000 } else { polar_point(f0, r0, thm) };
                let m012 = if is_collapsed_ring1 { c002 } else { polar_point(f1, r0, thm) };
                let m001 = if straight_ring1 && is_collapsed_ring1 { lerp3(c000, c002, 0.5) } else { polar_point(&fm_inner, r0, th0) };
                let m021 = if straight_ring1 && is_collapsed_ring1 { lerp3(c020, c022, 0.5) } else { polar_point(&fm_inner, r0, th1) };

                let m210 = if straight_ring1 && is_collapsed_ring1 { lerp3(c200, c220, 0.5) } else { polar_point(f0, r1, thm) };
                let m212 = if straight_ring1 && is_collapsed_ring1 { lerp3(c202, c222, 0.5) } else { polar_point(f1, r1, thm) };
                let m201 = if straight_ring1 && is_collapsed_ring1 { lerp3(c200, c202, 0.5) } else { polar_point(&fm_outer, r1, th0) };
                let m221 = if straight_ring1 && is_collapsed_ring1 { lerp3(c220, c222, 0.5) } else { polar_point(&fm_outer, r1, th1) };
                let _ = rm;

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
                    tie_skin_corners.extend([g[2][0][0], g[2][2][0], g[2][0][2], g[2][2][2]]);
                    tie_skin_midsides_map.entry(g[2][1][0]).or_insert((g[2][0][0], g[2][2][0]));
                    tie_skin_midsides_map.entry(g[2][1][2]).or_insert((g[2][0][2], g[2][2][2]));
                    tie_skin_midsides_map.entry(g[2][0][1]).or_insert((g[2][0][0], g[2][0][2]));
                    tie_skin_midsides_map.entry(g[2][2][1]).or_insert((g[2][2][0], g[2][2][2]));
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
