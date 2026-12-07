//! `q`-function field generation and `dieliq` mid-side linearization (`diexp4.f`, `dielem_a.f`).

use serde::{Deserialize, Serialize};

use crate::domain::rings::RingPlan;
use crate::frame::front::CrackFront;
use crate::snapshot::context::ElementEntry;
use model::ElementKind;

/// Polynomial order of the virtual crack-front `q` profile along the front.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrontQOrder {
    Linear,
    Quadratic,
}

/// Station selection for pointwise `q`-function evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointwiseStyle {
    /// Automatically evaluate every corner station along the crack front.
    Auto,
    /// Evaluate only a single station index (0-based among corner stations).
    SingleStation(usize),
}

/// Virtual crack-extension `q(X)` profile (`diexp4.f` Type 4 vs Types 1–3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QProfile {
    /// WARP3D Type 4: uniform front advance (`q = 1` along entire straight front).
    UniformFrontAdvance,
    /// WARP3D Types 1–3: pointwise station advance.
    PointwiseStation {
        style: PointwiseStyle,
        order: FrontQOrder,
        include_midside_stations: bool,
    },
}

/// Compute element-local nodal `q` values for `entry`, applying `dieliq` mid-side
/// linearization and quarter-point `0.75` detection on Ring-1 front elements.
pub fn element_q_values(
    entry: &ElementEntry,
    elem_local_coords: &[[f64; 3]],
    ring_plan: &RingPlan,
    front: &CrackFront,
    is_ring1_front_elem: bool,
    front_q_order: FrontQOrder,
) -> Vec<f64> {
    let n_nodes = entry.nodes.len();
    let mut q = vec![0.0_f64; n_nodes];

    let corner_count = match entry.kind {
        ElementKind::Hex8 | ElementKind::Hex20 => 8,
        _ => n_nodes,
    };

    for i in 0..corner_count {
        if ring_plan.peak_nodes.contains(&entry.nodes[i]) {
            q[i] = 1.0;
        }
    }

    if entry.kind == ElementKind::Hex20 {
        for edge in ElementKind::Hex20.edges() {
            let [a, b, mid] = **edge else { continue };
            let na = entry.nodes[a];
            let nb = entry.nodes[b];
            let qa = q[a];
            let qb = q[b];

            if front_q_order == FrontQOrder::Quadratic
                && ((ring_plan.peak_nodes.contains(&na)
                    && ring_plan.zero_sheet_nodes.contains(&nb))
                    || (ring_plan.peak_nodes.contains(&nb)
                        && ring_plan.zero_sheet_nodes.contains(&na)))
            {
                q[mid] = 0.75;
            } else {
                q[mid] = 0.5 * (qa + qb);
            }
        }

        // Quarter-point detection (dielem_a.f::dieliq:1652-1724), curvature-invariant
        // via radial edge-length fraction along each Hex20 edge.
        if is_ring1_front_elem {
            for edge in ElementKind::Hex20.edges() {
                let [a, b, mid] = **edge else { continue };
                if front.all_front_nodes.contains(&entry.nodes[mid]) {
                    continue;
                }
                if (q[mid] - 0.5).abs() >= 1.0e-5 {
                    continue;
                }
                let (peak_corner, outer_corner) =
                    if (q[a] - 1.0).abs() < 1.0e-12 && q[b].abs() < 1.0e-12 {
                        (a, b)
                    } else if (q[b] - 1.0).abs() < 1.0e-12 && q[a].abs() < 1.0e-12 {
                        (b, a)
                    } else {
                        continue;
                    };
                if !front.all_front_nodes.contains(&entry.nodes[peak_corner]) {
                    continue;
                }
                let edge_len = dist3(
                    elem_local_coords[outer_corner],
                    elem_local_coords[peak_corner],
                );
                if edge_len > 1.0e-15 {
                    let mid_dist = dist3(
                        elem_local_coords[mid],
                        elem_local_coords[peak_corner],
                    );
                    if mid_dist / edge_len < 0.4 {
                        q[mid] = 0.75;
                    }
                }
            }
        }
    }

    q
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    fem::frame::norm(fem::frame::sub(a, b))
}

/// Compute `q` values at each node of `front.front_nodes` for `A_q` integration.
pub fn front_nodal_q_values(
    front: &CrackFront,
    ring_plan: &RingPlan,
    front_q_order: FrontQOrder,
) -> Vec<f64> {
    let n = front.front_nodes.len();
    let mut q = vec![0.0_f64; n];

    for &ci in &front.corner_indices() {
        if ring_plan.peak_nodes.contains(&front.front_nodes[ci]) {
            q[ci] = 1.0;
        }
    }

    if front.front_order == crate::frame::front::FrontOrder::Quadratic {
        for seg in 0..front.segment_count() {
            let idx = front.segment_node_indices(seg);
            let qa = q[idx[0]];
            let qb = q[idx[2]];
            if (qa - 1.0).abs() < 1e-12 && (qb - 1.0).abs() < 1e-12 {
                q[idx[1]] = 1.0;
            } else if front_q_order == FrontQOrder::Quadratic
                && ((qa - 1.0).abs() < 1e-12 || (qb - 1.0).abs() < 1e-12)
            {
                q[idx[1]] = 0.75;
            } else {
                q[idx[1]] = 0.5 * (qa + qb);
            }
        }
    }

    q
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::front::{DEFAULT_BOX_TOL_RELAT, FrontOrder, SymmetryPlane};
    use crate::snapshot::context::FractureContext;
    use fem::quadrature::Rule;
    use std::collections::BTreeSet;

    #[test]
    fn quarter_point_edge_fraction_invariant_to_curved_offset() -> crate::Result<()> {
        let mut ctx = FractureContext::default();
        // Hex20 displaced by X_1 = -50.0 (simulating curved-front offset from station origin).
        let dx = -50.0_f64;
        let coords = [
            [dx, 0.0, 0.0],
            [dx + 1.0, 0.0, 0.0],
            [dx + 1.0, 1.0, 0.0],
            [dx, 1.0, 0.0],
            [dx, 0.0, 1.0],
            [dx + 1.0, 0.0, 1.0],
            [dx + 1.0, 1.0, 1.0],
            [dx, 1.0, 1.0],
            // bottom edges (8..12): 0-1 (radial, quarter-point 0.25), 1-2, 2-3, 3-0 (radial, 0.50)
            [dx + 0.25, 0.0, 0.0],
            [dx + 1.0, 0.5, 0.0],
            [dx + 0.5, 1.0, 0.0],
            [dx, 0.5, 0.0],
            // top edges (12..16): 4-5 (radial, quarter-point 0.25), 5-6, 6-7, 7-4 (radial, 0.50)
            [dx + 0.25, 0.0, 1.0],
            [dx + 1.0, 0.5, 1.0],
            [dx + 0.5, 1.0, 1.0],
            [dx, 0.5, 1.0],
            // vertical edges (16..20): 0-4 (front), 1-5, 2-6, 3-7
            [dx, 0.0, 0.5],
            [dx + 1.0, 0.0, 0.5],
            [dx + 1.0, 1.0, 0.5],
            [dx, 1.0, 0.5],
        ];
        for (i, &xyz) in coords.iter().enumerate() {
            ctx.nodes.insert((i + 1) as u32, xyz);
        }
        let entry = ElementEntry {
            kind: ElementKind::Hex20,
            nodes: (1..=20).collect(),
            rule: Rule::Hex(3),
            young: 200_000.0,
            poisson: 0.3,
        };
        ctx.elements.insert(1, entry.clone());

        let front = CrackFront::build(
            &ctx,
            vec![1, 17, 5],
            false,
            FrontOrder::Quadratic,
            [0.0, 1.0, 0.0],
            SymmetryPlane::None,
            DEFAULT_BOX_TOL_RELAT,
        )?;

        let ring_plan = RingPlan {
            ring: 1,
            elements: vec![1],
            peak_nodes: BTreeSet::from([1, 5]),
            zero_sheet_nodes: BTreeSet::new(),
        };

        let q = element_q_values(&entry, &coords, &ring_plan, &front, true, FrontQOrder::Linear);
        // Edges 0-1 (idx 8) and 4-5 (idx 12) are quarter-point radial edges -> 0.75
        assert!((q[8] - 0.75).abs() < 1e-12);
        assert!((q[12] - 0.75).abs() < 1e-12);
        // Edges 3-0 (idx 11) and 7-4 (idx 15) are midpoint radial edges -> 0.50
        assert!((q[11] - 0.50).abs() < 1e-12);
        assert!((q[15] - 0.50).abs() < 1e-12);
        Ok(())
    }
}
