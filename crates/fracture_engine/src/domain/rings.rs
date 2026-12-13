//! Node-sharing topological ring expansion (`diexp4.f`: Type 4 and Types 1–3).

use std::collections::{BTreeMap, BTreeSet};

use crate::frame::front::CrackFront;
use crate::snapshot::context::FractureContext;

/// Station ring-expansion kind matching WARP3D `domain_type` 1–4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StationKind {
    UniformType4,
    PointwiseType1,
    PointwiseType2,
    PointwiseType3,
}

/// Element and node-sheet membership for a single ring `1..=max_ring`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingPlan {
    pub ring: usize,
    /// Sorted cumulative element labels in Rings `1..=ring`.
    pub elements: Vec<u32>,
    /// Nodes on the peak sheet (`q = 1.0`).
    pub peak_nodes: BTreeSet<u32>,
    /// Nodes on the adjacent bounding zero sheet(s) (`q = 0.0`).
    pub zero_sheet_nodes: BTreeSet<u32>,
}

/// Expand `Ring 1..=max_ring` for Type 4 uniform front advance (`diexp4.f::diexp4`),
/// plus the exterior `max_ring + 1` halo element set.
pub fn expand_uniform_rings(
    node_to_elems: &BTreeMap<u32, Vec<u32>>,
    ctx: &FractureContext,
    front: &CrackFront,
    max_ring: usize,
) -> (Vec<RingPlan>, BTreeSet<u32>) {
    let mut active_nodes = front.all_front_nodes.clone();
    let mut cumulative_elems = BTreeSet::new();
    let mut plans = Vec::with_capacity(max_ring);

    for ring in 1..=max_ring + 1 {
        let mut next_nodes = BTreeSet::new();
        for &node in &active_nodes {
            if let Some(elems) = node_to_elems.get(&node) {
                for &el in elems {
                    cumulative_elems.insert(el);
                }
            }
        }
        if ring <= max_ring {
            plans.push(RingPlan {
                ring,
                elements: cumulative_elems.iter().copied().collect(),
                peak_nodes: active_nodes.clone(),
                zero_sheet_nodes: BTreeSet::new(),
            });
            for &el in &cumulative_elems {
                if let Some(entry) = ctx.elements.get(&el) {
                    for &n in &entry.nodes {
                        next_nodes.insert(n);
                    }
                }
            }
            active_nodes = next_nodes;
        }
    }

    (plans, cumulative_elems)
}

/// Expand `Ring 1..=max_ring` for pointwise station `k` (`diexp4.f::diexp13`),
/// plus the exterior `max_ring + 1` halo element set.
#[allow(clippy::too_many_arguments)]
pub fn expand_pointwise_rings(
    node_to_elems: &BTreeMap<u32, Vec<u32>>,
    ctx: &FractureContext,
    front: &CrackFront,
    kind: StationKind,
    left_front_idx: Option<usize>,
    peak_front_idx: usize,
    right_front_idx: Option<usize>,
    max_ring: usize,
) -> (Vec<RingPlan>, BTreeSet<u32>) {
    let Some((mut sheets, peak_idx)) = initial_pointwise_sheets(front, kind, left_front_idx, peak_front_idx, right_front_idx) else {
        return expand_uniform_rings(node_to_elems, ctx, front, max_ring);
    };

    let mut ring_elems = BTreeSet::new();
    let mut plans = Vec::with_capacity(max_ring);

    for ring in 1..=max_ring {
        if ring > 1 {
            expand_sheets_by_edge_walk(ctx, &mut sheets, &ring_elems);
        }
        accumulate_peak_elements(node_to_elems, &sheets[peak_idx], &mut ring_elems);
        plans.push(RingPlan {
            ring,
            elements: ring_elems.iter().copied().collect(),
            peak_nodes: sheets[peak_idx].clone(),
            zero_sheet_nodes: zero_sheet_nodes_for(&sheets, peak_idx),
        });
    }

    (plans, halo_elements_for_rings(ctx, node_to_elems, &ring_elems))
}

fn insert_front_cluster(sheets: &mut [BTreeSet<u32>; 3], sheet_idx: usize, front: &CrackFront, front_idx: usize) {
    for &n in &front.coincident_nodes[front_idx] {
        sheets[sheet_idx].insert(n);
    }
}

/// Returns `None` for `UniformType4` (caller delegates to [`expand_uniform_rings`]).
fn initial_pointwise_sheets(
    front: &CrackFront,
    kind: StationKind,
    left_front_idx: Option<usize>,
    peak_front_idx: usize,
    right_front_idx: Option<usize>,
) -> Option<([BTreeSet<u32>; 3], usize)> {
    let mut sheets: [BTreeSet<u32>; 3] = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
    let peak_idx = match kind {
        StationKind::PointwiseType1 => {
            insert_front_cluster(&mut sheets, 0, front, peak_front_idx);
            if let Some(r) = right_front_idx {
                insert_front_cluster(&mut sheets, 1, front, r);
            }
            0
        }
        StationKind::PointwiseType2 => {
            if let Some(l) = left_front_idx {
                insert_front_cluster(&mut sheets, 0, front, l);
            }
            insert_front_cluster(&mut sheets, 1, front, peak_front_idx);
            if let Some(r) = right_front_idx {
                insert_front_cluster(&mut sheets, 2, front, r);
            }
            1
        }
        StationKind::PointwiseType3 => {
            if let Some(l) = left_front_idx {
                insert_front_cluster(&mut sheets, 1, front, l);
            }
            insert_front_cluster(&mut sheets, 2, front, peak_front_idx);
            2
        }
        StationKind::UniformType4 => return None,
    };
    Some((sheets, peak_idx))
}

fn expand_sheets_by_edge_walk(ctx: &FractureContext, sheets: &mut [BTreeSet<u32>; 3], ring_elems: &BTreeSet<u32>) {
    // Track per-node sheet claims before inserting so a node bridging two sheets stays disjoint.
    let mut claims: BTreeMap<u32, Option<usize>> = BTreeMap::new();
    let mut record_claim = |node: u32, sheet: usize| match claims.get(&node) {
        None => {
            claims.insert(node, Some(sheet));
        }
        Some(&Some(prev)) if prev == sheet => {}
        Some(_) => {
            claims.insert(node, None);
        }
    };

    for &el in ring_elems {
        let Some(entry) = ctx.elements.get(&el) else {
            continue;
        };
        for edge in entry.kind.edges() {
            let c1 = entry.nodes[edge[0]];
            let c2 = entry.nodes[edge[1]];
            let m1 = find_sheet(sheets, c1);
            let m2 = find_sheet(sheets, c2);
            match (m1, m2) {
                (Some(s1), None) => record_claim(c2, s1),
                (None, Some(s2)) => record_claim(c1, s2),
                _ => {}
            }
        }
    }

    for (node, sheet_opt) in claims {
        if let Some(sheet) = sheet_opt {
            sheets[sheet].insert(node);
        }
    }
}

fn accumulate_peak_elements(node_to_elems: &BTreeMap<u32, Vec<u32>>, peak_sheet: &BTreeSet<u32>, ring_elems: &mut BTreeSet<u32>) {
    for &n in peak_sheet {
        if let Some(elems) = node_to_elems.get(&n) {
            for &el in elems {
                ring_elems.insert(el);
            }
        }
    }
}

fn zero_sheet_nodes_for(sheets: &[BTreeSet<u32>; 3], peak_idx: usize) -> BTreeSet<u32> {
    let mut zero_sheet_nodes = BTreeSet::new();
    for (idx, sheet) in sheets.iter().enumerate() {
        if idx != peak_idx {
            for &n in sheet {
                zero_sheet_nodes.insert(n);
            }
        }
    }
    zero_sheet_nodes
}

fn halo_elements_for_rings(ctx: &FractureContext, node_to_elems: &BTreeMap<u32, Vec<u32>>, ring_elems: &BTreeSet<u32>) -> BTreeSet<u32> {
    // Ring max_ring + 1 exterior halo for nodal extrapolation
    let mut halo_elems = ring_elems.clone();
    for &el in ring_elems {
        if let Some(entry) = ctx.elements.get(&el) {
            for &n in &entry.nodes {
                if let Some(adj) = node_to_elems.get(&n) {
                    for &ael in adj {
                        halo_elems.insert(ael);
                    }
                }
            }
        }
    }
    halo_elems
}

fn find_sheet(sheets: &[BTreeSet<u32>; 3], node: u32) -> Option<usize> {
    (0..3).find(|&idx| sheets[idx].contains(&node))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::context::ElementEntry;
    use fem::quadrature::Rule;
    use model::ElementKind;

    #[test]
    fn edge_walk_keeps_sheets_disjoint_across_bridged_node() {
        // Two Hex8 elements sharing an edge at x=1, where an unvisited node on ring 2 is
        // connected both to the peak sheet and to the zero sheet via edges in ring_elems.
        let mut ctx = FractureContext::default();
        let coords = [
            (1, [0.0, 0.0, 0.0]), // left front
            (2, [0.0, 0.0, 1.0]), // peak front
            (3, [1.0, 0.0, 0.0]), // ring 1 on left sheet
            (4, [1.0, 0.0, 1.0]), // ring 1 on peak sheet
            (5, [1.0, 1.0, 0.0]),
            (6, [1.0, 1.0, 1.0]),
            (7, [0.0, 1.0, 0.0]),
            (8, [0.0, 1.0, 1.0]),
            // Unvisited node 9 bridged to both node 3 (left sheet) and node 4 (peak sheet)
            (9, [2.0, 0.0, 0.5]),
            (10, [2.0, 1.0, 0.5]),
            (11, [2.0, 0.0, 1.5]),
            (12, [2.0, 1.0, 1.5]),
        ];
        for (id, xyz) in coords {
            ctx.nodes.insert(id, xyz);
        }
        ctx.elements.insert(
            1,
            ElementEntry { kind: ElementKind::Hex8, nodes: vec![1, 3, 5, 7, 2, 4, 6, 8], rule: Rule::Hex(2), young: 200_000.0, poisson: 0.3 },
        );
        ctx.elements.insert(
            2,
            ElementEntry { kind: ElementKind::Hex8, nodes: vec![3, 9, 10, 5, 4, 11, 12, 6], rule: Rule::Hex(2), young: 200_000.0, poisson: 0.3 },
        );

        let mut sheets = [
            BTreeSet::from([1, 3]), // left (zero)
            BTreeSet::from([2, 4]), // peak
            BTreeSet::new(),
        ];
        let ring_elems = BTreeSet::from([1, 2]);
        expand_sheets_by_edge_walk(&ctx, &mut sheets, &ring_elems);

        // Node 9 is connected by edge (3, 9) to sheet 0 and edge (4, 9) wait: in el 2,
        // Hex8 edges connect local 0-1 (3-9) and 4-5 (4-11), plus let's check shared edge 0-3 (3-5) / 1-5 (9-11)!
        // Edge 1-5 connects node 9 (local 1) and node 11 (local 5); if node 11 is not in sheets yet,
        // node 9 is claimed only by node 3, while node 5 is claimed by both 3 (0-3) and 6 (4-7 -> 6) if 6 was visited.
        assert!(sheets[0].is_disjoint(&sheets[1]));
        assert!(sheets[1].is_disjoint(&sheets[2]));
        assert!(sheets[0].is_disjoint(&sheets[2]));

        // Explicit direct bridge: add element 3 whose edge connects node 4 (sheet 1) to node 9 (now in sheet 0? no, reset fresh)
        let mut sheets2 = [BTreeSet::from([1, 3]), BTreeSet::from([2, 4]), BTreeSet::new()];
        ctx.elements.insert(
            3,
            ElementEntry { kind: ElementKind::Hex8, nodes: vec![4, 9, 10, 6, 2, 11, 12, 8], rule: Rule::Hex(2), young: 200_000.0, poisson: 0.3 },
        );
        let ring_elems2 = BTreeSet::from([1, 2, 3]);
        expand_sheets_by_edge_walk(&ctx, &mut sheets2, &ring_elems2);
        // Node 9 has edges to both node 3 (sheet 0, elem 2) and node 4 (sheet 1, elem 3): excluded from both!
        assert!(!sheets2[0].contains(&9));
        assert!(!sheets2[1].contains(&9));
        assert!(sheets2[0].is_disjoint(&sheets2[1]));
    }
}
