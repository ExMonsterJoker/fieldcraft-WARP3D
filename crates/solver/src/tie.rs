//! Ties: non-matching meshes bonded by mortar constraints with dual shape functions.
//!
//! Each node A of a tie's secondary surface follows the main surface under it through the
//! mortar condition ∫ ψ_A (u_s − u_m) dA = 0 per direction, integrated over the overlaps of the
//! secondary faces with the main faces in the reference configuration
//! ([`fieldcraft_fem::mortar::integrate_faces_curved`], imported here as `integrate_faces`).
//! The multiplier space uses the dual shape functions of each secondary face, ψ_a = Σ_b A_ab Φ_b
//! with A = D M⁻¹ (M_ab = ∫ Φ_a Φ_b over the face, D = diag ∫ Φ_a), biorthogonal to the face's
//! transformed basis Φ, ∫ ψ_a Φ_b = δ_ab ∫ Φ_a (B. I. Wohlmuth, *A mortar finite element method
//! using dual spaces for the Lagrange multiplier*, SIAM J. Numer. Anal. 38(3):989–1012, 2000;
//! M. A. Puso, T. A. Laursen, J. Solberg, *A segment-to-segment mortar contact method for
//! quadratic elements and large deformations*, CMAME 197:555–566, 2008;
//! A. Popp, B. I. Wohlmuth, M. W. Gee, W. A. Wall, *Dual quadratic mortar finite element methods
//! for 3D finite deformation contact*, SIAM J. Sci. Comput. 34(4):B421–B446, 2012, §2.2–2.3).
//! On linear faces (tri3, quad4) the transformed basis Φ coincides with N; on quadratic faces
//! (tri6, quad8) Φ = T N is the positive-integral transformed basis (α = 1/4 for tri6, α = 3/8 for
//! quad8), so every corner and mid-side node receives a strictly positive diagonal entry D_aa
//! while preserving exact biorthogonality to Φ and exact pointwise constant reproduction
//! Σ_a ψ_a(ξ) = 1 (since M 1 = D 1 implies 1ᵀ A = 1ᵀ). Expanding the secondary field in Φ gives
//! the transformed nodal values û = T⁻ᵀ u (û_c = u_c at corners, û_m = (u_m − α(u_c1 + u_c2))/(1 − 2α)
//! at a mid-side node m between corners c1, c2). The mortar matrix of the secondary side is then
//! diagonal in û, giving
//!
//!   û_A = Σ_J w_AJ u_J,   w_AJ = M_AJ / Σ_K M_AK,   M_AJ = Σ_overlaps ∫ ψ_A N_J dA,
//!
//! i.e. u_c = Σ_J w_cJ u_J at corner and linear nodes, and
//! u_m = α(u_c1 + u_c2) + (1 − 2α) Σ_J w_mJ u_J at quadratic mid-side nodes,
//! a linear constraint row per direction that the constraint elimination takes like a coupling's
//! ([`crate::constraints`]): the secondary node is the intended dependent. Where a secondary
//! face is wholly covered, Σ_K M_AK = ∫ Φ_A, the plain mortar condition; dividing by the sum keeps
//! rigid motions exact at the surface's edges, where it is not. A uniform stress crosses a tie on
//! flat faces exactly (the tie patch test), because the dual mortar conditions are satisfied by
//! the linear field on both sides.
//!
//! **Nodes in several ties.** A node on the secondary surfaces of several ties (two secondary
//! surfaces meeting at an edge: a partition's cut faces and a body's outer faces, a chip's
//! underside and its sides) gets one constraint, over the main faces of all of them together, as
//! if they were one tie. Two constraints, one per tie, would nearly repeat each other, and
//! eliminating the second divides by round-off: the solution is then silently wrong (#389).
//! Two ties holding one interface both ways (a node following a node that follows it) are an
//! error naming them, and so are constraints that still nearly repeat each other (a tie and a
//! coupling on one node, longer loops; [`crate::constraints`]).
//!
//! **Pairing.** Each secondary face takes the main faces whose boxes, grown by the position
//! tolerance, overlap its own, and that it overlaps along its normal with a mean gap within the
//! tolerance (by default half the thickness of the main element). A secondary node with no main
//! face under it stays free, with a warning. The constraints are small-displacement (linear)
//! constraints in nonlinear steps too.
//!
//! **Temperature.** The same weights tie each secondary node's temperature to the main nodes'
//! (T_A = Σ_J w_AJ T_J) in heat transfer and in the heat part of coupled temperature–displacement
//! steps: the temperature analogue of the displacement tie, so a linear temperature field crosses
//! a flat tie exactly, and since the constraint is eliminated (no interface resistance), the heat
//! leaving one side enters the other.
//!
//! **Scope.** Linear and quadratic solid faces (tri3, quad4, tri6, quad8, including mixed
//! linear/quadratic pairs) in 3D models; explicit dynamics refuses ties by name.

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_fem::DofKind;
use fieldcraft_fem::contact::{Aabb, Grid, bounds};
use fieldcraft_fem::mortar::{FACE_NODES, alpha, area_vector, integrate_faces_curved as integrate_faces, reversed};
use fieldcraft_model::{Model, Resolved};

use crate::constraints::{Row, Source};
use crate::contact::faces;
use crate::system::Mesh;
use crate::{Error, Limits, Result};

type Vec3 = fieldcraft_fem::frame::Vec3;

/// Faces per main grid cell budget (the grid's cap is this times the faces).
const GRID_CELLS_PER_FACE: usize = 4;

/// A secondary coefficient below this fraction of its node's total is round-off.
const NEGLIGIBLE: f64 = 1e-12; // unit-factors: relative to the node's total

/// x = M⁻¹ b for a small symmetric positive definite M (Gauss–Jordan with partial pivoting);
/// `None` when it is singular.
fn solve(m: &[[f64; FACE_NODES]; FACE_NODES], n: usize, b: [f64; FACE_NODES]) -> Option<[f64; FACE_NODES]> {
    if n == 0 || n > FACE_NODES {
        return None;
    }
    let mut a = *m;
    let mut x = b;
    for c in 0..n {
        let p = (c..n).max_by(|i, j| a[*i][c].abs().total_cmp(&a[*j][c].abs()))?;
        if !(a[p][c].abs() > 0.0) {
            return None;
        }
        a.swap(c, p);
        x.swap(c, p);
        for r in 0..n {
            if r != c {
                let f = a[r][c] / a[c][c];
                for k in c..n {
                    a[r][k] -= f * a[c][k];
                }
                x[r] -= f * x[c];
            }
        }
    }
    for c in 0..n {
        x[c] /= a[c][c];
    }
    x.iter().take(n).all(|v| v.is_finite()).then_some(x)
}

/// Per-tie mortar pairing diagnostics computed by the shared pairing kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct TieStats {
    pub name: String,
    pub untied_nodes: usize,
    pub negative_total_nodes: usize,
    pub min_coverage_ratio: f64,
    pub max_coverage_ratio: f64,
    /// Maximum normal gap `|(x_m - x_s) · n|` over integrated overlap samples (SI metres).
    pub max_normal_gap: f64,
    /// Secondary node label associated with [`TieStats::max_normal_gap`], if any overlap was recorded.
    pub worst_normal_gap_node: Option<u32>,
    /// Coordinates of the overlap sample associated with [`TieStats::max_normal_gap`].
    pub worst_normal_gap_xyz: Option<[f64; 3]>,
    /// Secondary face index (0-based within the tie's secondary surface) for [`TieStats::max_normal_gap`].
    pub worst_normal_gap_face: Option<u32>,
    /// Minimum edge length `h_min` (SI metres) of the secondary face for [`TieStats::max_normal_gap`].
    pub worst_normal_gap_h_min: Option<f64>,
    /// Maximum full Euclidean separation `||x_m - x_s||` over integrated overlap samples (SI metres).
    pub max_chord_separation: f64,
    /// Maximum expanded constraint row term count per secondary node (including the pivot term).
    pub max_stencil_width: usize,
    pub has_explicit_position_tolerance: bool,
    /// Sorted, deduplicated secondary node labels paired to at least one main node (shared nodes
    /// are attributed to every tie sharing the node).
    pub tied_secondary_nodes: Vec<u32>,
    /// Sorted, deduplicated secondary node labels left untied (out of tolerance, cancelling/non-positive
    /// total, or invalid diagonal; shared nodes are attributed to every tie sharing the node).
    pub untied_secondary_nodes: Vec<u32>,
}

/// Collection of [`TieStats`] in deterministic `Model::ties()` order.
#[derive(Debug, Clone, PartialEq)]
pub struct TieDiagnostics {
    pub ties: Vec<TieStats>,
}

/// The dual coefficients A = D M⁻¹ of a face of 3, 4, 6 or 8 nodes (rows a: ψ_a = Σ_b A_ab Φ_b)
/// along with the diagonal integrals D_aa = ∫ Φ_a dA from the positive-integral transformed basis Φ
/// (Puso et al. 2008; Popp et al. 2012, §2.2–2.3).
fn dual(x: &[Vec3]) -> Option<([[f64; FACE_NODES]; FACE_NODES], [f64; FACE_NODES])> {
    let n = x.len();
    if !matches!(n, 3 | 4 | 6 | 8) {
        return None;
    }
    let mirror = reversed(x);
    let mut mass = [[0.0; FACE_NODES]; FACE_NODES];
    let mut diag = [0.0; FACE_NODES];
    integrate_faces(x, &mirror, |p| {
        for a in 0..n {
            diag[a] += p.weight * p.multiplier[a];
            for b in 0..n {
                mass[a][b] += p.weight * p.multiplier[a] * p.multiplier[b];
            }
        }
    })?;
    // A M = D, M symmetric: row a of A solves M (row a)ᵀ = D_aa e_a.
    let mut out = [[0.0; FACE_NODES]; FACE_NODES];
    for a in 0..n {
        if !(diag[a] > 0.0 && diag[a].is_finite()) {
            return None;
        }
        let mut e = [0.0; FACE_NODES];
        e[a] = diag[a];
        out[a] = solve(&mass, n, e)?;
    }
    Some((out, diag))
}

/// One face of a tie surface: its nodes (slots of the caller's numbering, in the face's order)
/// and the depth of the element under it (the default position tolerance is half of it).
pub(crate) struct TieFace {
    pub nodes: Vec<usize>,
    pub thickness: f64,
}

/// The nodes a tie works on: their coordinates and labels by slot, and the faces of a set
/// (`faces(owner, set)`, refusing what the analysis cannot tie).
pub(crate) struct TieNodes<'a, F> {
    pub xyz: &'a [Vec3],
    pub labels: &'a [u32],
    pub faces: F,
}

/// Internal result of pairing all ties in a model before row expansion.
struct PairedTies<'m> {
    follows: BTreeMap<usize, (Vec<&'m str>, Vec<(usize, f64)>)>,
    free: BTreeMap<&'m str, Vec<u32>>,
    shared: BTreeMap<Vec<&'m str>, Vec<u32>>,
    diagnostics: TieDiagnostics,
}

/// Minimum `|n_sec . n_main|` (`cos(60 deg) = 0.5`) required to pair two mortar tie faces.
///
/// Rejects perpendicular (90 deg) corner cross-pairing on cylinder-cap cavity rims where
/// `mortar::pieces` silently reverses negative-area projections, while preserving both
/// opposite-facing solid-to-solid ties (`dot ~ -1`) and coplanar same-facing shell-to-shell
/// ties (`dot ~ +1`).
const MIN_TIE_NORMAL_ALIGNMENT: f64 = 0.5;

fn unit_face_normal(x: &[Vec3]) -> Option<Vec3> {
    let corners = match x.len() {
        3 | 6 => 3,
        4 | 8 => 4,
        _ => return None,
    };
    let a = area_vector(x.get(..corners)?)?;
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    (len.is_finite() && len > 0.0).then(|| [a[0] / len, a[1] / len, a[2] / len])
}

/// Minimum corner-to-corner edge length of a secondary mortar face (`tri3`/`quad4`/`tri6`/`quad8`).
fn secondary_face_min_edge(xs: &[Vec3]) -> Option<f64> {
    let corners = match xs.len() {
        3 | 6 => 3,
        4 | 8 => 4,
        _ => return None,
    };
    let mut h_min = f64::INFINITY;
    for k in 0..corners {
        let (Some(a), Some(b)) = (xs.get(k), xs.get((k + 1) % corners)) else { continue };
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt();
        if len.is_finite() && len > 0.0 {
            h_min = h_min.min(len);
        }
    }
    (h_min.is_finite() && h_min > 0.0).then_some(h_min)
}

/// Shared mortar pairing kernel used by both [`rows_of`] and [`diagnose_structural`] so the
/// pre-solve gate and solved constraint system cannot drift.
fn pair_ties<'m, F>(model: &'m Model, nodes: &TieNodes<'_, F>) -> Result<PairedTies<'m>>
where
    F: Fn(&str, &str) -> Result<Vec<TieFace>>,
{
    // Per secondary node (slot): the ties it is a secondary node of, and its main nodes'
    // weights M_AJ summed over them.
    let mut held: BTreeMap<usize, (Vec<&'m str>, BTreeMap<usize, f64>)> = BTreeMap::new();
    // Per secondary node (slot): expected diagonal integral Σ ∫ Φ_a dA across its secondary faces.
    let mut expected_diag: BTreeMap<usize, f64> = BTreeMap::new();
    // Per secondary quadratic mid-side node (slot): its two corner slots (sorted) and face node
    // count (6 for tri6, 8 for quad8), which fixes the basis transformation parameter α.
    let mut mid_sides: BTreeMap<usize, (usize, usize, usize)> = BTreeMap::new();
    let mut stats_map: BTreeMap<&'m str, TieStats> = BTreeMap::new();
    let mut coverage_seen: BTreeMap<&'m str, bool> = BTreeMap::new();
    let mut tied_nodes_map: BTreeMap<&'m str, BTreeSet<u32>> = BTreeMap::new();
    let mut untied_nodes_map: BTreeMap<&'m str, BTreeSet<u32>> = BTreeMap::new();

    let corners = |f: &TieFace| -> Vec<Vec3> { f.nodes.iter().map(|n| nodes.xyz.get(*n).copied().unwrap_or_default()).collect() };
    let label = |n: usize| nodes.labels.get(n).copied().unwrap_or(0);
    for (name, tie) in model.ties() {
        let name_ref = name.as_str();
        stats_map.insert(
            name_ref,
            TieStats {
                name: name.clone(),
                untied_nodes: 0,
                negative_total_nodes: 0,
                min_coverage_ratio: f64::INFINITY,
                max_coverage_ratio: f64::NEG_INFINITY,
                max_normal_gap: 0.0,
                worst_normal_gap_node: None,
                worst_normal_gap_xyz: None,
                worst_normal_gap_face: None,
                worst_normal_gap_h_min: None,
                max_chord_separation: 0.0,
                max_stencil_width: 0,
                has_explicit_position_tolerance: tie.position_tolerance.is_some(),
                tied_secondary_nodes: Vec::new(),
                untied_secondary_nodes: Vec::new(),
            },
        );
        coverage_seen.insert(name_ref, false);
        tied_nodes_map.insert(name_ref, BTreeSet::new());
        untied_nodes_map.insert(name_ref, BTreeSet::new());

        let owner = format!("tie `{name}`");
        let secondary = (nodes.faces)(&owner, &tie.secondary)?;
        let main = (nodes.faces)(&owner, &tie.main)?;
        for f in secondary.iter().filter(|f| f.nodes.len() > 4) {
            let c = f.nodes.len() / 2;
            for k in 0..c {
                if let (Some(&m), Some(&a), Some(&b)) = (f.nodes.get(c + k), f.nodes.get(k), f.nodes.get((k + 1) % c)) {
                    let entry = (a.min(b), a.max(b), f.nodes.len());
                    let prev = *mid_sides.entry(m).or_insert(entry);
                    if prev.2 != entry.2 {
                        return Err(Error::NotSupported(format!(
                            "{owner}: mid-side node {} is shared by a tri6 face and a quad8 face of the secondary surface (their multiplier bases differ there); mesh that surface with one kind of quadratic face, or make the other surface secondary",
                            label(m)
                        )));
                    }
                    if prev.0 != entry.0 || prev.1 != entry.1 {
                        return Err(Error::Invalid(format!(
                            "{owner}: mid-side node {} lies on two different edges of the secondary surface",
                            label(m)
                        )));
                    }
                }
            }
        }
        let main_x: Vec<Vec<Vec3>> = main.iter().map(corners).collect();
        let reach = |f: &TieFace| tie.position_tolerance.unwrap_or(0.5 * f.thickness);
        let boxes: Vec<Aabb> = main.iter().zip(&main_x).map(|(f, x)| bounds(x, reach(f))).collect();
        let grid = Grid::new(&boxes, GRID_CELLS_PER_FACE * boxes.len() + 64);
        let mut candidates = Vec::new();
        for (sec_face_idx, f) in secondary.iter().enumerate() {
            let xs = corners(f);
            let face_h_min = secondary_face_min_edge(&xs);
            let first = f.nodes.first().map_or(0, |n| label(*n));
            let (coefficients, diag) = dual(&xs).ok_or_else(|| Error::Invalid(format!("{owner}: a secondary face at node {first} has no area")))?;
            // Partition of unity: sum(diag) == secondary face area. Ignore sub-picometer clipping dust
            // (e.g. two perpendicular faces touching at a corner) matching mortar's `NEGLIGIBLE = 1e-12`.
            let min_overlap_area = 1.0e-12 * diag.iter().sum::<f64>().abs();
            for (a, n) in f.nodes.iter().enumerate() {
                let (ties, _) = held.entry(*n).or_default();
                if ties.last() != Some(&name_ref) {
                    ties.push(name_ref);
                }
                if let Some(&d_a) = diag.get(a) {
                    *expected_diag.entry(*n).or_insert(0.0) += d_a;
                }
            }
            grid.candidates_in(&bounds(&xs, 0.0), &mut candidates);
            for &c in &candidates {
                let (Some(m), Some(xm)) = (main.get(c as usize), main_x.get(c as usize)) else { continue };
                if m.nodes.iter().any(|n| f.nodes.contains(n)) {
                    continue;
                }
                if let (Some(ns_hat), Some(nm_hat)) = (unit_face_normal(&xs), unit_face_normal(xm)) {
                    let dot_n = ns_hat[0] * nm_hat[0] + ns_hat[1] * nm_hat[1] + ns_hat[2] * nm_hat[2];
                    if dot_n.abs() < MIN_TIE_NORMAL_ALIGNMENT {
                        continue;
                    }
                }
                let (ns, nm) = (f.nodes.len().min(FACE_NODES), m.nodes.len().min(FACE_NODES));
                let mut local = [[0.0; FACE_NODES]; FACE_NODES];
                let (mut area, mut gap) = (0.0, 0.0);
                let (mut pair_max_normal_gap, mut pair_max_chord_sep) = (0.0_f64, 0.0_f64);
                let mut pair_worst_xyz: Option<[f64; 3]> = None;
                integrate_faces(&xs, xm, |p| {
                    area += p.weight;
                    let n_gap = p.gap().abs();
                    gap += p.weight * n_gap;
                    if n_gap.is_finite() && (pair_worst_xyz.is_none() || n_gap > pair_max_normal_gap) {
                        pair_max_normal_gap = n_gap;
                        pair_worst_xyz = Some(p.xs);
                    }
                    let dx = p.xm[0] - p.xs[0];
                    let dy = p.xm[1] - p.xs[1];
                    let dz = p.xm[2] - p.xs[2];
                    let chord = (dx * dx + dy * dy + dz * dz).sqrt();
                    if chord.is_finite() {
                        pair_max_chord_sep = pair_max_chord_sep.max(chord);
                    }
                    for a in 0..ns {
                        let psi: f64 = (0..ns).map(|b| coefficients[a][b] * p.multiplier[b]).sum();
                        for j in 0..nm {
                            local[a][j] += p.weight * psi * p.main[j];
                        }
                    }
                });
                if !(area > min_overlap_area) || gap / area > reach(m) {
                    continue;
                }
                if let Some(st) = stats_map.get_mut(name_ref) {
                    if let Some(xyz) = pair_worst_xyz
                        && (st.worst_normal_gap_node.is_none() || pair_max_normal_gap > st.max_normal_gap)
                    {
                        st.max_normal_gap = pair_max_normal_gap;
                        st.worst_normal_gap_xyz = Some(xyz);
                        st.worst_normal_gap_face = u32::try_from(sec_face_idx).ok();
                        st.worst_normal_gap_h_min = face_h_min;
                        st.worst_normal_gap_node = f
                            .nodes
                            .iter()
                            .zip(&xs)
                            .min_by(|(_, a), (_, b)| {
                                let da = (a[0] - xyz[0]).powi(2) + (a[1] - xyz[1]).powi(2) + (a[2] - xyz[2]).powi(2);
                                let db = (b[0] - xyz[0]).powi(2) + (b[1] - xyz[1]).powi(2) + (b[2] - xyz[2]).powi(2);
                                da.total_cmp(&db)
                            })
                            .map(|(&n, _)| label(n));
                    } else {
                        st.max_normal_gap = st.max_normal_gap.max(pair_max_normal_gap);
                    }
                    st.max_chord_separation = st.max_chord_separation.max(pair_max_chord_sep);
                }
                for (a, s) in f.nodes.iter().enumerate() {
                    let (_, row) = held.entry(*s).or_default();
                    for (j, mn) in m.nodes.iter().enumerate() {
                        *row.entry(*mn).or_insert(0.0) += local[a][j];
                    }
                }
            }
        }
    }
    // One constraint per secondary node, over the main faces of all its ties together: two ties
    // holding one node (secondary surfaces meeting at an edge) would otherwise give it two
    // constraints that nearly repeat each other (#389).
    let mut free: BTreeMap<&'m str, Vec<u32>> = BTreeMap::new();
    let mut shared: BTreeMap<Vec<&'m str>, Vec<u32>> = BTreeMap::new();
    // Per held node: its ties and the nodes it follows (main nodes, plus the two edge corners
    // with weight α at quadratic mid-side nodes from u_m = α(u_c1 + u_c2) + (1 − 2α) û_m).
    let mut follows: BTreeMap<usize, (Vec<&'m str>, Vec<(usize, f64)>)> = BTreeMap::new();
    for (node, (ties, row)) in &held {
        if ties.is_empty() {
            continue;
        }
        // Out-of-tolerance node (no overlapping main face within position_tolerance): untied,
        // distinct from a covered node whose α = 3/8 dual-basis total cancels or goes negative.
        if row.is_empty() {
            let nid = label(*node);
            for &tname in ties {
                free.entry(tname).or_default().push(nid);
                if let Some(st) = stats_map.get_mut(tname) {
                    st.untied_nodes += 1;
                }
                if let Some(set) = untied_nodes_map.get_mut(tname) {
                    set.insert(nid);
                }
            }
            continue;
        }
        let total: f64 = row.values().sum();
        let exp_d = expected_diag.get(node).copied().unwrap_or(0.0);
        // Guard against negative or cancelling totals produced by the α = 3/8 dual basis dipping
        // negative on partially covered faces.
        if !(total > 0.0 && total.is_finite()) {
            let nid = label(*node);
            for &tname in ties {
                free.entry(tname).or_default().push(nid);
                if let Some(st) = stats_map.get_mut(tname) {
                    st.untied_nodes += 1;
                    st.negative_total_nodes += 1;
                }
                if let Some(set) = untied_nodes_map.get_mut(tname) {
                    set.insert(nid);
                }
            }
            continue;
        }
        if !(exp_d > 0.0 && exp_d.is_finite()) {
            let nid = label(*node);
            for &tname in ties {
                free.entry(tname).or_default().push(nid);
                if let Some(st) = stats_map.get_mut(tname) {
                    st.untied_nodes += 1;
                    st.negative_total_nodes += 1;
                }
                if let Some(set) = untied_nodes_map.get_mut(tname) {
                    set.insert(nid);
                }
            }
            continue;
        }
        let cov = total / exp_d;
        for &tname in ties {
            if let Some(st) = stats_map.get_mut(tname) {
                if cov.is_finite() {
                    st.min_coverage_ratio = st.min_coverage_ratio.min(cov);
                    st.max_coverage_ratio = st.max_coverage_ratio.max(cov);
                    coverage_seen.insert(tname, true);
                } else {
                    st.negative_total_nodes += 1;
                }
            }
        }
        if ties.len() > 1 {
            shared.entry(ties.clone()).or_default().push(label(*node));
        }
        let terms: Vec<(usize, f64)> = if let Some(&(c1, c2, count)) = mid_sides.get(node) {
            let a = alpha(count);
            let scale = 1.0 - 2.0 * a;
            let mut merged: BTreeMap<usize, f64> = BTreeMap::new();
            for (j, w) in row {
                *merged.entry(*j).or_insert(0.0) += scale * (w / total);
            }
            *merged.entry(c1).or_insert(0.0) += a;
            *merged.entry(c2).or_insert(0.0) += a;
            merged.into_iter().filter(|(_, w)| w.abs() > NEGLIGIBLE).collect()
        } else {
            row.iter().map(|(j, w)| (*j, w / total)).filter(|(_, w)| w.abs() > NEGLIGIBLE).collect()
        };
        let stencil_width = 1 + terms.len();
        let nid = label(*node);
        for &tname in ties {
            if let Some(st) = stats_map.get_mut(tname) {
                st.max_stencil_width = st.max_stencil_width.max(stencil_width);
            }
            if let Some(set) = tied_nodes_map.get_mut(tname) {
                set.insert(nid);
            }
        }
        follows.insert(*node, (ties.clone(), terms));
    }

    let mut ties_out = Vec::with_capacity(stats_map.len());
    for (tname, mut st) in stats_map {
        if !coverage_seen.get(tname).copied().unwrap_or(false) {
            st.min_coverage_ratio = 0.0;
            st.max_coverage_ratio = 0.0;
        }
        if let Some(set) = tied_nodes_map.remove(tname) {
            st.tied_secondary_nodes = set.into_iter().collect();
        }
        if let Some(set) = untied_nodes_map.remove(tname) {
            st.untied_secondary_nodes = set.into_iter().collect();
        }
        ties_out.push(st);
    }

    Ok(PairedTies { follows, free, shared, diagnostics: TieDiagnostics { ties: ties_out } })
}

/// The constraint rows of the ties, one per secondary node (of one tie or several) and kind in
/// `kinds` (secondary nodes by slot, kinds in order); `dof(slot, kind)` numbers the degrees of
/// freedom. The same mortar weights tie displacements (the translations) and temperatures (one
/// scalar per node). Warnings name the secondary nodes left free and those several ties share.
pub(crate) fn rows_of<'m, F>(
    model: &'m Model,
    nodes: &TieNodes<'_, F>,
    kinds: &[DofKind],
    dof: impl Fn(usize, DofKind) -> Result<usize>,
    warnings: &mut Vec<String>,
) -> Result<Vec<Row<'m>>>
where
    F: Fn(&str, &str) -> Result<Vec<TieFace>>,
{
    let paired = pair_ties(model, nodes)?;
    let label = |n: usize| nodes.labels.get(n).copied().unwrap_or(0);
    // A node may not follow a node that follows it (a tie each way on one interface): the two
    // constraints would hold both twice.
    for (node, (ties, terms)) in &paired.follows {
        for (j, _) in terms {
            let Some((back, theirs)) = paired.follows.get(j) else { continue };
            if theirs.iter().any(|(k, _)| k == node) {
                let names = |t: &Vec<&str>| t.iter().map(|n| format!("tie `{n}`")).collect::<Vec<_>>().join(" and ");
                let at = nodes.xyz.get(*node).copied().unwrap_or_default();
                return Err(Error::Invalid(format!(
                    "{} and {} hold one interface both ways: node {} at ({:.6}, {:.6}, {:.6}) follows node {}, which follows it back, over-constraining both; tie each interface one way only",
                    names(ties),
                    names(back),
                    label(*node),
                    at[0],
                    at[1],
                    at[2],
                    label(*j)
                )));
            }
        }
    }
    let mut out = Vec::new();
    for (node, (ties, terms)) in &paired.follows {
        let Some(&name) = ties.first() else { continue };
        for &kind in kinds {
            let pivot = dof(*node, kind)?;
            let mut row = vec![(pivot, 1.0)];
            for (j, w) in terms {
                row.push((dof(*j, kind)?, -w));
            }
            out.push(Row { terms: row, pivot, value: 0.0, coupling: name, source: Source::Tie });
        }
    }
    for (name, list) in &paired.free {
        warnings.push(format!(
            "tie `{name}`: {} secondary node(s) have no main face within the position tolerance and stay free (node {} first)",
            list.len(),
            list.first().copied().unwrap_or(0)
        ));
    }
    for (ties, list) in &paired.shared {
        let names: Vec<String> = ties.iter().map(|t| format!("`{t}`")).collect();
        warnings.push(format!(
            "ties {}: {} node(s) are secondary nodes of each, and follow their main surfaces together (node {} first)",
            names.join(", "),
            list.len(),
            list.first().copied().unwrap_or(0)
        ));
    }
    Ok(out)
}

/// Standalone pre-solve structural mortar-tie diagnostics using the same [`pair_ties`] kernel
/// as [`rows`]. Resolves `model` with `step: None` (mesh and tie geometry are step-independent).
pub fn diagnose_structural(model: &Model, limits: &Limits) -> Result<TieDiagnostics> {
    if model.ties().is_empty() {
        return Ok(TieDiagnostics { ties: Vec::new() });
    }
    let resolved = model.resolve()?;
    let mesh = Mesh::new(model, &resolved, limits.max_dofs)?;
    if mesh.theory.is_some() {
        let name = model.ties().keys().next().map_or("", String::as_str);
        return Err(Error::NotSupported(format!("ties (tie `{name}`) in 2D models")));
    }
    let nodes = TieNodes {
        xyz: &mesh.xyz,
        labels: &mesh.labels,
        faces: |owner: &str, set: &str| -> Result<Vec<TieFace>> {
            Ok(faces(model, &resolved, &mesh, owner, set, true)?.into_iter().map(|f| TieFace { nodes: f.nodes, thickness: f.thickness }).collect())
        },
    };
    let paired = pair_ties(model, &nodes)?;
    Ok(paired.diagnostics)
}

/// Standalone pre-solve thermal mortar-tie diagnostics using the same [`pair_ties`] kernel
/// and [`crate::heat::tie_faces`] as heat transfer solves. Resolves `model` with `step: None`.
pub fn diagnose_heat(model: &Model, limits: &Limits) -> Result<TieDiagnostics> {
    if model.ties().is_empty() {
        return Ok(TieDiagnostics { ties: Vec::new() });
    }
    let resolved = model.resolve()?;
    let mesh = crate::heat::HeatMesh::new(model, &resolved, limits.max_dofs)?;
    let nodes = TieNodes {
        xyz: &mesh.xyz,
        labels: &mesh.labels,
        faces: |owner: &str, set: &str| crate::heat::tie_faces(model, &resolved, &mesh, owner, set),
    };
    let paired = pair_ties(model, &nodes)?;
    Ok(paired.diagnostics)
}

/// The displacement constraint rows of every tie in a structural analysis (three translations
/// per secondary node).
pub fn rows<'m>(model: &'m Model, resolved: &Resolved, mesh: &Mesh, warnings: &mut Vec<String>) -> Result<Vec<Row<'m>>> {
    if model.ties().is_empty() {
        return Ok(Vec::new());
    }
    if mesh.theory.is_some() {
        let name = model.ties().keys().next().map_or("", String::as_str);
        return Err(Error::NotSupported(format!("ties (tie `{name}`) in 2D models")));
    }
    let nodes = TieNodes {
        xyz: &mesh.xyz,
        labels: &mesh.labels,
        faces: |owner: &str, set: &str| -> Result<Vec<TieFace>> {
            Ok(faces(model, resolved, mesh, owner, set, true)?.into_iter().map(|f| TieFace { nodes: f.nodes, thickness: f.thickness }).collect())
        },
    };
    let translations = [DofKind::Ux, DofKind::Uy, DofKind::Uz];
    rows_of(model, &nodes, &translations, |slot, kind| mesh.dof(slot, kind), warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_functions_are_biorthogonal_to_the_face_s_own() {
        let quad4 = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.2, 1.0, 0.0], [0.1, 1.3, 0.0]];
        let tri6 = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.3, 1.5, 0.0], [1.0, 0.0, 0.0], [1.15, 0.75, 0.0], [0.15, 0.75, 0.0]];
        let quad8 = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.2, 1.0, 0.0],
            [0.1, 1.3, 0.0],
            [1.0, 0.0, 0.0],
            [2.1, 0.5, 0.0],
            [1.15, 1.15, 0.0],
            [0.05, 0.65, 0.0],
        ];
        for face in [&quad4[..3], &quad4[..], &tri6[..], &quad8[..]] {
            let n = face.len();
            // Linear faces solve a 3x3 / 4x4 mass matrix (cond ~ 10) to 1e-12; quadratic faces
            // solve a 6x6 / 8x8 transformed-basis mass matrix (cond ~ 10^2..10^3 on distorted
            // faces), losing ~1-2 digits in Gauss-Jordan elimination.
            let tol = if n <= 4 { 1e-12 } else { 1e-11 };
            let (a, _diag) = dual(face).unwrap();
            let mirror = reversed(face);
            let mut check = [[0.0; FACE_NODES]; FACE_NODES];
            let mut own = [0.0; FACE_NODES];
            let mut ones = [0.0; FACE_NODES];
            let mut max_pou_err = 0.0_f64;
            integrate_faces(face, &mirror, |p| {
                let mut psi_sum = 0.0;
                for i in 0..n {
                    own[i] += p.weight * p.multiplier[i];
                    let psi: f64 = (0..n).map(|b| a[i][b] * p.multiplier[b]).sum();
                    psi_sum += psi;
                    ones[i] += p.weight * psi;
                    for j in 0..n {
                        check[i][j] += p.weight * psi * p.multiplier[j];
                    }
                }
                max_pou_err = max_pou_err.max((psi_sum - 1.0).abs());
            });
            assert!(max_pou_err < tol, "n={n}: max pointwise |Σψ_a(ξ) − 1| = {max_pou_err:.3e} (tol {tol:.0e})");
            for i in 0..n {
                assert!(own[i] > 0.0, "n={n} node {i}: diagonal {} must be positive", own[i]);
                assert!((ones[i] - own[i]).abs() < tol, "n={n} node {i}: ∫ψ_i = {} vs {}", ones[i], own[i]);
                for j in 0..n {
                    let want = if i == j { own[i] } else { 0.0 };
                    assert!((check[i][j] - want).abs() < tol, "n={n} ({i},{j}): {} vs {want}", check[i][j]);
                }
            }
        }
        // Degenerate linear and quadratic faces must return None without panicking.
        assert!(dual(&[[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]).is_none());
        assert!(dual(&[[0.0; 3]; 6]).is_none());
        assert!(dual(&[[0.0; 3]; 8]).is_none());
        assert!(dual(&[[0.0; 3]; 5]).is_none());
    }

    #[test]
    fn shared_untied_secondary_node_is_reported_in_free_for_both_ties() {
        use fieldcraft_model::{Set, Tie};

        let mut model = Model::default();
        model.add_set("m", Set { nodes: vec![5, 6, 7, 8], ..Set::default() }).unwrap();
        model.add_set("s", Set { nodes: vec![1, 2, 3, 4], ..Set::default() }).unwrap();
        model.add_tie("tie_a", Tie { main: "m".into(), secondary: "s".into(), position_tolerance: Some(1.0e-3) }).unwrap();
        model.add_tie("tie_b", Tie { main: "m".into(), secondary: "s".into(), position_tolerance: Some(1.0e-3) }).unwrap();

        let xyz = vec![
            // Secondary quad far away from main quad (out of position_tolerance)
            [0.0, 0.0, 10.0],
            [1.0, 0.0, 10.0],
            [1.0, 1.0, 10.0],
            [0.0, 1.0, 10.0],
            // Main quad at z = 0
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let labels: Vec<u32> = (1..=8).collect();
        let faces = |_owner: &str, name: &str| -> Result<Vec<TieFace>> {
            if name == "s" {
                Ok(vec![TieFace { nodes: vec![0, 1, 2, 3], thickness: 1.0 }])
            } else {
                Ok(vec![TieFace { nodes: vec![4, 5, 6, 7], thickness: 1.0 }])
            }
        };
        let nodes = TieNodes { xyz: &xyz, labels: &labels, faces: &faces };
        let paired = pair_ties(&model, &nodes).unwrap();
        assert_eq!(paired.free.get("tie_a").map(Vec::as_slice), Some(&[1, 2, 3, 4][..]), "tie_a must list all untied shared nodes");
        assert_eq!(paired.free.get("tie_b").map(Vec::as_slice), Some(&[1, 2, 3, 4][..]), "tie_b must list all untied shared nodes");
    }

    #[test]
    fn normal_alignment_rejects_90deg_rim_cross_pairing_and_keeps_coplanar_ties() {
        use fieldcraft_model::{Set, Tie};

        let mut model = Model::default();
        model.add_set("m", Set { nodes: vec![5, 6, 7, 8], ..Set::default() }).unwrap();
        model.add_set("s", Set { nodes: vec![1, 2, 3, 4], ..Set::default() }).unwrap();
        model.add_tie("rim_tie", Tie { main: "m".into(), secondary: "s".into(), position_tolerance: Some(1.0e-3) }).unwrap();
        let labels: Vec<u32> = (1..=8).collect();
        let faces = |_owner: &str, name: &str| -> Result<Vec<TieFace>> {
            if name == "s" {
                Ok(vec![TieFace { nodes: vec![0, 1, 2, 3], thickness: 1.0 }])
            } else {
                Ok(vec![TieFace { nodes: vec![4, 5, 6, 7], thickness: 1.0 }])
            }
        };

        // 1. Nearly perpendicular (89.7 deg) side-wall face touching the cap edge must be rejected.
        let xyz_perp = vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0005, -0.1, 0.0],
            [0.0005, -0.1, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let paired_perp = pair_ties(&model, &TieNodes { xyz: &xyz_perp, labels: &labels, faces: &faces }).unwrap();
        let st_perp = paired_perp.diagnostics.ties.first().unwrap();
        assert_eq!(st_perp.untied_nodes, 4, "90-degree rim face must not pair with perpendicular cap face");
        assert_eq!(st_perp.max_normal_gap, 0.0);

        // 2. Coplanar same-facing shell-to-shell tie (dot = +1) must be preserved.
        let xyz_same = vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ];
        let paired_same = pair_ties(&model, &TieNodes { xyz: &xyz_same, labels: &labels, faces: &faces }).unwrap();
        assert_eq!(paired_same.diagnostics.ties[0].untied_nodes, 0, "coplanar same-facing tie must be preserved");

        // 3. Opposite-facing solid-to-solid tie (dot = -1) must be preserved.
        let xyz_opp = vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let paired_opp = pair_ties(&model, &TieNodes { xyz: &xyz_opp, labels: &labels, faces: &faces }).unwrap();
        assert_eq!(paired_opp.diagnostics.ties[0].untied_nodes, 0, "opposite-facing solid tie must be preserved");
    }
}
