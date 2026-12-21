//! Decoupled three-zone crack-block envelope, B1 dual buffer invariant, 1–2 intersecting
//! analytic bore creases, and opposite-wall outer-cavity breakthrough classification.

use super::curves::{AnalyticSurface, norm3, sub3};
use crate::{Error, Result};

/// Minimum topological hex rings outside `halo.elements` (Doc B1 dual buffer invariant).
pub const MIN_DUAL_BUFFER_RINGS: usize = 2;
/// Minimum physical buffer distance as a multiple of host element size at the cavity wall.
pub const MIN_DUAL_BUFFER_RATIO: f64 = 1.0; // unit-factors: dimensionless ratio
/// Maximum alternating-projection iterations when refining a cavity-to-bore intersection crease.
pub const MAX_CREASE_PROJECTION_ITERS: usize = 24;
/// Maximum intersecting free exterior bore faces supported in Stage B2a.
pub const MAX_BORE_FACES: usize = 2;

/// Analytic free exterior bore surface adjacent to the tied cavity wall.
#[derive(Debug, Clone, PartialEq)]
pub struct BoreSurfaceSpec {
    pub name: String,
    pub surface: AnalyticSurface,
}

/// Envelope specification pairing a smooth analytic tied cavity wall with 0–2 intersecting
/// analytic free exterior bore surfaces.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvelopeSpec {
    pub cavity_surface: AnalyticSurface,
    pub bore_faces: Vec<BoreSurfaceSpec>,
    pub host_cavity_edge_size: f64,
    pub core_rings: usize,
    pub transition_rings: usize,
    pub halo_rings: usize,
}

impl EnvelopeSpec {
    /// Validates envelope bounds and bore-face count before mesh assembly.
    pub fn validate(&self) -> Result<()> {
        if self.bore_faces.len() > MAX_BORE_FACES {
            return Err(Error::Invalid(format!(
                "Stage B2a supports at most {MAX_BORE_FACES} intersecting bore faces, got {}",
                self.bore_faces.len()
            )));
        }
        if !self.host_cavity_edge_size.is_finite() || self.host_cavity_edge_size <= 0.0 {
            return Err(Error::Invalid(format!("host_cavity_edge_size must be finite and positive, got {}", self.host_cavity_edge_size)));
        }
        if self.core_rings == 0 {
            return Err(Error::Invalid("core_rings must be >= 1".into()));
        }
        if self.transition_rings < MIN_DUAL_BUFFER_RINGS {
            return Err(Error::Invalid(format!(
                "transition_rings ({}) must be >= {MIN_DUAL_BUFFER_RINGS} to satisfy B1 dual buffer invariant",
                self.transition_rings
            )));
        }
        Ok(())
    }
}

/// Dual buffer check summary (topological rings + physical distance outside `halo.elements`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualBufferStatus {
    pub outer_ring_count: usize,
    pub d_buf: f64,
    pub required_d_buf: f64,
    pub satisfied: bool,
}

/// Checks the B1 dual buffer invariant:
/// - at least `MIN_DUAL_BUFFER_RINGS` (2) topological hex rings outward from `halo.elements`, and
/// - `d_buf >= MIN_DUAL_BUFFER_RATIO * host_cavity_edge_size`.
pub fn check_dual_buffer(n_total_rings: usize, halo_rings: usize, d_buf: f64, host_cavity_edge_size: f64) -> DualBufferStatus {
    let outer_ring_count = n_total_rings.saturating_sub(halo_rings);
    let required_d_buf = MIN_DUAL_BUFFER_RATIO * host_cavity_edge_size;
    let satisfied = outer_ring_count >= MIN_DUAL_BUFFER_RINGS && d_buf + 1e-12 * required_d_buf >= required_d_buf;
    DualBufferStatus { outer_ring_count, d_buf, required_d_buf, satisfied }
}

/// Refines a point near the transverse intersection curve of two analytic surfaces via bounded
/// alternating projections (von Neumann).
pub fn refine_intersection_crease(a: &AnalyticSurface, b: &AnalyticSurface, seed: [f64; 3], max_iters: usize, tol: f64) -> Option<[f64; 3]> {
    if !seed.iter().all(|c| c.is_finite()) || !tol.is_finite() || tol <= 0.0 {
        return None;
    }
    let mut p = seed;
    let iters = max_iters.min(MAX_CREASE_PROJECTION_ITERS);
    for _ in 0..iters {
        let pa = a.project(p)?;
        let pb = b.project(pa)?;
        let gap = norm3(sub3(pa, pb));
        p = pb;
        if gap <= tol {
            return Some(p);
        }
    }
    // Return final iterate only if it lies close to both surfaces.
    let da = norm3(sub3(p, a.project(p)?));
    let db = norm3(sub3(p, b.project(p)?));
    (da.max(db) <= 10.0 * tol).then_some(p)
}

/// Projects a tie-skin point onto `cavity`, snapping onto the exact cavity–bore trim crease (or
/// 2-bore intersection crease) when the point lies within `crease_tol` of bore face(s).
pub fn project_onto_cavity_and_creases(p: [f64; 3], cavity: &AnalyticSurface, bores: &[BoreSurfaceSpec], crease_tol: f64) -> Option<[f64; 3]> {
    let on_cavity = cavity.project(p)?;
    if bores.is_empty() || crease_tol <= 0.0 || !crease_tol.is_finite() {
        return Some(on_cavity);
    }
    let mut near: Vec<&AnalyticSurface> = Vec::new();
    for bore in bores {
        if let Some(pb) = bore.surface.project(on_cavity)
            && norm3(sub3(pb, on_cavity)) <= crease_tol
        {
            near.push(&bore.surface);
        }
    }
    match near.as_slice() {
        [] => Some(on_cavity),
        [b] => refine_intersection_crease(cavity, b, on_cavity, MAX_CREASE_PROJECTION_ITERS, 1e-12 * crease_tol.max(1.0)).or(Some(on_cavity)),
        [b0, b1, ..] => {
            // Two intersecting bore faces meeting the cavity: prioritize the crease nearest `on_cavity`.
            let c0 = refine_intersection_crease(cavity, b0, on_cavity, MAX_CREASE_PROJECTION_ITERS, 1e-12 * crease_tol.max(1.0));
            let c1 = refine_intersection_crease(cavity, b1, on_cavity, MAX_CREASE_PROJECTION_ITERS, 1e-12 * crease_tol.max(1.0));
            let corner = refine_intersection_crease(b0, b1, on_cavity, MAX_CREASE_PROJECTION_ITERS, 1e-12 * crease_tol.max(1.0))
                .and_then(|q| cavity.project(q));
            [corner, c0, c1]
                .into_iter()
                .flatten()
                .min_by(|&x, &y| norm3(sub3(x, on_cavity)).total_cmp(&norm3(sub3(y, on_cavity))))
                .or(Some(on_cavity))
        }
    }
}

/// Classifies whether any outer-cavity tie-skin point reaches an opposite free exterior wall
/// within `tol` (emitted separately from crack recategorization as `opposite_wall_breakthrough`).
pub fn classify_opposite_wall_breakthrough(points: &[[f64; 3]], bores: &[BoreSurfaceSpec], tol: f64) -> bool {
    if bores.is_empty() || !tol.is_finite() || tol <= 0.0 {
        return false;
    }
    bores.iter().any(|bore| points.iter().any(|&p| bore.surface.project(p).is_some_and(|proj| norm3(sub3(proj, p)) <= tol)))
}

/// Computes the signed normal distance from `p` to `cavity`'s closest point.
pub fn normal_gap(p: [f64; 3], cavity: &AnalyticSurface) -> Option<f64> {
    let q = cavity.project(p)?;
    Some(norm3(sub3(p, q)))
}
