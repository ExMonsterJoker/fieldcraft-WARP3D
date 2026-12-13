//! Crack-front ordering, coincident tip clustering, and symmetry validation (`distup.f`).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::{FractureError, Result};
use crate::snapshot::context::FractureContext;

/// Default relative box tolerance for coincident crack-tip node clustering (`indom.f:1193`).
pub const DEFAULT_BOX_TOL_RELAT: f64 = 3.0e-4;

/// 1D polynomial interpolation order along the crack front.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrontOrder {
    Linear,
    Quadratic,
}

/// Symmetry planes declared on the domain model (`distup.f` / `DOC-01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymmetryPlane {
    None,
    /// Symmetry across the crack plane (`X_2 = 0`), scaling domain `J` by `2.0`.
    CrackPlaneX2,
    /// Symmetry across a plane normal to the crack front (`X_3 = 0`), scaling by `1.0`.
    FrontNormalX3,
    /// Quarter symmetry (`X_2 = 0` and `X_3 = 0`), scaling domain `J` by `2.0`.
    QuarterX2X3,
}

/// Ordered crack-front geometry, coincident tip clusters, and cumulative arc length.
#[derive(Debug, Clone, PartialEq)]
pub struct CrackFront {
    pub front_nodes: Vec<u32>,
    pub closed_loop: bool,
    pub front_order: FrontOrder,
    pub coincident_nodes: Vec<Vec<u32>>,
    pub all_front_nodes: BTreeSet<u32>,
    pub arc_lengths: Vec<f64>,
    pub total_length: f64,
}

impl CrackFront {
    /// Build and validate a [`CrackFront`] from an ordered node list.
    pub fn build(
        ctx: &FractureContext,
        mut front_nodes: Vec<u32>,
        closed_loop: bool,
        front_order: FrontOrder,
        crack_plane_normal: [f64; 3],
        symmetry: SymmetryPlane,
        box_tol_relat: f64,
    ) -> Result<Self> {
        normalize_closed_loop_front(&mut front_nodes, closed_loop);
        validate_closed_loop_symmetry(symmetry, closed_loop)?;
        let _n = validate_front_node_count(&front_nodes, closed_loop, front_order)?;
        let coords = collect_front_coords(ctx, &front_nodes)?;
        validate_no_coincident_consecutive(&front_nodes, &coords, closed_loop)?;
        let (coincident_nodes, all_front_nodes) = cluster_coincident_tips(ctx, &front_nodes, &coords, box_tol_relat);

        let mut front = Self { front_nodes, closed_loop, front_order, coincident_nodes, all_front_nodes, arc_lengths: Vec::new(), total_length: 0.0 };

        let (arc_lengths, total_length) = compute_arc_lengths(ctx, &front)?;
        front.arc_lengths = arc_lengths;
        front.total_length = total_length;

        validate_crack_plane_symmetry(symmetry, crack_plane_normal, &coords, &front.front_nodes, total_length)?;

        Ok(front)
    }

    /// Number of 1D segments along the crack front.
    pub fn segment_count(&self) -> usize {
        let n = self.front_nodes.len();
        match (self.front_order, self.closed_loop) {
            (FrontOrder::Linear, false) => n - 1,
            (FrontOrder::Linear, true) => n,
            (FrontOrder::Quadratic, false) => (n - 1) / 2,
            (FrontOrder::Quadratic, true) => n / 2,
        }
    }

    /// Indices into `front_nodes` for segment `seg`.
    pub fn segment_node_indices(&self, seg: usize) -> Vec<usize> {
        let n = self.front_nodes.len();
        match self.front_order {
            FrontOrder::Linear => vec![seg, (seg + 1) % n],
            FrontOrder::Quadratic => vec![2 * seg, 2 * seg + 1, (2 * seg + 2) % n],
        }
    }

    /// Indices into `front_nodes` corresponding to element corner nodes along the front.
    pub fn corner_indices(&self) -> Vec<usize> {
        let n = self.front_nodes.len();
        match self.front_order {
            FrontOrder::Linear => (0..n).collect(),
            FrontOrder::Quadratic => (0..n).step_by(2).collect(),
        }
    }

    /// Check whether all front nodes are collinear within `rel_tol * total_length`.
    pub fn is_collinear(&self, ctx: &FractureContext, rel_tol: f64) -> Result<bool> {
        if self.closed_loop || self.front_nodes.len() < 2 {
            return Ok(false);
        }
        let p0 = ctx.node_coords(self.front_nodes[0])?;
        let p1 = ctx.node_coords(self.front_nodes[self.front_nodes.len() - 1])?;
        let chord = fem::frame::sub(p1, p0);
        let Some(dir) = fem::frame::unit(chord) else {
            return Ok(false);
        };
        let tol = rel_tol * self.total_length.max(1.0);
        for &node in &self.front_nodes {
            let p = ctx.node_coords(node)?;
            let v = fem::frame::sub(p, p0);
            let perp = fem::frame::norm(fem::frame::cross(v, dir));
            if perp > tol {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    fem::frame::norm(fem::frame::sub(a, b))
}

fn compute_arc_lengths(ctx: &FractureContext, front: &CrackFront) -> Result<(Vec<f64>, f64)> {
    let n = front.front_nodes.len();
    let mut s = vec![0.0_f64; n];
    let mut total = 0.0_f64;

    match front.front_order {
        FrontOrder::Linear => {
            let n_seg = front.segment_count();
            for seg in 0..n_seg {
                let idx = front.segment_node_indices(seg);
                let p0 = ctx.node_coords(front.front_nodes[idx[0]])?;
                let p1 = ctx.node_coords(front.front_nodes[idx[1]])?;
                let dl = dist3(p0, p1);
                total += dl;
                if seg + 1 < n {
                    s[seg + 1] = total;
                }
            }
        }
        FrontOrder::Quadratic => {
            let g3 = fem::quadrature::gauss_legendre(3);
            let n_seg = front.segment_count();
            for seg in 0..n_seg {
                let idx = front.segment_node_indices(seg);
                let p0 = ctx.node_coords(front.front_nodes[idx[0]])?;
                let p1 = ctx.node_coords(front.front_nodes[idx[1]])?;
                let p2 = ctx.node_coords(front.front_nodes[idx[2]])?;
                let mut seg_len = 0.0_f64;
                for &(xi, w) in g3 {
                    let dsf = [xi - 0.5, -2.0 * xi, xi + 0.5];
                    let dx = [0, 1, 2].map(|c| dsf[0] * p0[c] + dsf[1] * p1[c] + dsf[2] * p2[c]);
                    let dl = fem::frame::norm(dx);
                    seg_len += dl * w;
                }
                s[idx[1]] = total + 0.5 * seg_len;
                total += seg_len;
                if idx[2] != 0 {
                    s[idx[2]] = total;
                }
            }
        }
    }

    Ok((s, total))
}

fn normalize_closed_loop_front(front_nodes: &mut Vec<u32>, closed_loop: bool) {
    if closed_loop && front_nodes.len() > 1 && front_nodes.first() == front_nodes.last() {
        front_nodes.pop();
    }
}

fn validate_closed_loop_symmetry(symmetry: SymmetryPlane, closed_loop: bool) -> Result<()> {
    if matches!(symmetry, SymmetryPlane::FrontNormalX3 | SymmetryPlane::QuarterX2X3) && closed_loop {
        return Err(FractureError::DegenerateFront(
            "closed-loop crack front cannot be combined with FrontNormalX3 or QuarterX2X3 symmetry".to_string(),
        ));
    }
    Ok(())
}

fn validate_front_node_count(front_nodes: &[u32], closed_loop: bool, front_order: FrontOrder) -> Result<usize> {
    let n = front_nodes.len();
    match (front_order, closed_loop) {
        (FrontOrder::Linear, false) if n < 2 => {
            return Err(FractureError::DegenerateFront(format!("open linear crack front requires at least 2 nodes, got {n}")));
        }
        (FrontOrder::Linear, true) if n < 3 => {
            return Err(FractureError::DegenerateFront(format!("closed linear crack front requires at least 3 nodes, got {n}")));
        }
        (FrontOrder::Quadratic, false) if n < 3 || n.is_multiple_of(2) => {
            return Err(FractureError::DegenerateFront(format!("open quadratic crack front requires an odd node count >= 3, got {n}")));
        }
        (FrontOrder::Quadratic, true) if n < 4 || !n.is_multiple_of(2) => {
            return Err(FractureError::DegenerateFront(format!("closed quadratic crack front requires an even node count >= 4, got {n}")));
        }
        _ => {}
    }
    Ok(n)
}

fn collect_front_coords(ctx: &FractureContext, front_nodes: &[u32]) -> Result<Vec<[f64; 3]>> {
    let mut coords = Vec::with_capacity(front_nodes.len());
    for &node in front_nodes {
        coords.push(ctx.node_coords(node)?);
    }
    Ok(coords)
}

fn validate_no_coincident_consecutive(front_nodes: &[u32], coords: &[[f64; 3]], closed_loop: bool) -> Result<()> {
    let n = front_nodes.len();
    for i in 0..n {
        let next = (i + 1) % n;
        if !closed_loop && next == 0 {
            continue;
        }
        let d = dist3(coords[i], coords[next]);
        if d <= 1e-12 {
            return Err(FractureError::DegenerateFront(format!(
                "consecutive crack-front nodes {} and {} are coincident (dist={d:.3e})",
                front_nodes[i], front_nodes[next]
            )));
        }
    }
    Ok(())
}

fn cluster_coincident_tips(ctx: &FractureContext, front_nodes: &[u32], coords: &[[f64; 3]], box_tol_relat: f64) -> (Vec<Vec<u32>>, BTreeSet<u32>) {
    // Coincident tip clustering (distup.f:113-201).
    let n = front_nodes.len();
    let ref_dist = dist3(coords[0], coords[1]);
    let tol_rel = if box_tol_relat > 0.0 { box_tol_relat } else { DEFAULT_BOX_TOL_RELAT };
    let box_tol = tol_rel * ref_dist;

    let mut coincident_nodes = Vec::with_capacity(n);
    let mut all_front_nodes = BTreeSet::new();
    for (idx, &fnode) in front_nodes.iter().enumerate() {
        let [x0, y0, z0] = coords[idx];
        let mut cluster = vec![fnode];
        for (&snode, &[x, y, z]) in &ctx.nodes {
            if snode == fnode {
                continue;
            }
            if (x - x0).abs() <= box_tol && (y - y0).abs() <= box_tol && (z - z0).abs() <= box_tol {
                cluster.push(snode);
            }
        }
        cluster.sort_unstable();
        cluster.dedup();
        for &s in &cluster {
            all_front_nodes.insert(s);
        }
        coincident_nodes.push(cluster);
    }
    (coincident_nodes, all_front_nodes)
}

fn validate_crack_plane_symmetry(
    symmetry: SymmetryPlane,
    crack_plane_normal: [f64; 3],
    coords: &[[f64; 3]],
    front_nodes: &[u32],
    total_length: f64,
) -> Result<()> {
    if !matches!(symmetry, SymmetryPlane::CrackPlaneX2 | SymmetryPlane::QuarterX2X3) {
        return Ok(());
    }
    let n_norm =
        fem::frame::unit(crack_plane_normal).ok_or_else(|| FractureError::InvalidInput("crack_plane_normal must be non-zero".to_string()))?;
    let ref_pt = coords[0];
    let plane_tol = 1e-4 * total_length.max(1.0);
    for (idx, &pt) in coords.iter().enumerate() {
        let d = [pt[0] - ref_pt[0], pt[1] - ref_pt[1], pt[2] - ref_pt[2]];
        let off_plane = fem::frame::dot(d, n_norm).abs();
        if off_plane > plane_tol {
            return Err(FractureError::DegenerateFront(format!(
                "front node {} lies {off_plane:.3e} off the crack symmetry plane (tol={plane_tol:.3e})",
                front_nodes[idx]
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::context::ElementEntry;
    use fem::quadrature::Rule;
    use model::ElementKind;

    fn dummy_ctx(coords: Vec<(u32, [f64; 3])>) -> FractureContext {
        let mut ctx = FractureContext::default();
        for (id, xyz) in coords {
            ctx.nodes.insert(id, xyz);
        }
        ctx.elements
            .insert(1, ElementEntry { kind: ElementKind::Hex8, nodes: (1..=8).collect(), rule: Rule::Hex(2), young: 200_000.0, poisson: 0.3 });
        ctx
    }

    #[test]
    fn open_and_closed_front_clustering_and_collinearity() -> Result<()> {
        let mut nodes = vec![
            (1, [0.0, 0.0, 0.0]),
            (2, [0.0, 0.0, 0.5]),
            (3, [0.0, 0.0, 1.0]),
            (4, [0.0, 0.0, 1.5]),
            (5, [0.0, 0.0, 2.0]),
            (6, [1.0, 0.0, 0.0]),
            (7, [1.0, 0.0, 1.0]),
            (8, [1.0, 0.0, 2.0]),
            (9, [0.0, 1e-6, 0.0]), // coincident with node 1
        ];
        let ctx = dummy_ctx(std::mem::take(&mut nodes));
        let front = CrackFront::build(
            &ctx,
            vec![1, 2, 3, 4, 5],
            false,
            FrontOrder::Quadratic,
            [0.0, 1.0, 0.0],
            SymmetryPlane::CrackPlaneX2,
            DEFAULT_BOX_TOL_RELAT,
        )?;
        assert_eq!(front.segment_count(), 2);
        assert_eq!(front.coincident_nodes[0], vec![1, 9]);
        assert!((front.total_length - 2.0).abs() < 1e-12);
        assert!(front.is_collinear(&ctx, 1e-6)?);

        // Closed loop rejects FrontNormalX3 symmetry
        let err =
            CrackFront::build(&ctx, vec![1, 3, 5, 1], true, FrontOrder::Linear, [0.0, 1.0, 0.0], SymmetryPlane::FrontNormalX3, DEFAULT_BOX_TOL_RELAT);
        assert!(matches!(err, Err(FractureError::DegenerateFront(_))));
        Ok(())
    }
}
