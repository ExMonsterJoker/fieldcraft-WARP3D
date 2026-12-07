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
    let mut sheets: [BTreeSet<u32>; 3] = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
    let peak_idx: usize = match kind {
        StationKind::PointwiseType1 => {
            for &n in &front.coincident_nodes[peak_front_idx] {
                sheets[0].insert(n);
            }
            if let Some(r) = right_front_idx {
                for &n in &front.coincident_nodes[r] {
                    sheets[1].insert(n);
                }
            }
            0
        }
        StationKind::PointwiseType2 => {
            if let Some(l) = left_front_idx {
                for &n in &front.coincident_nodes[l] {
                    sheets[0].insert(n);
                }
            }
            for &n in &front.coincident_nodes[peak_front_idx] {
                sheets[1].insert(n);
            }
            if let Some(r) = right_front_idx {
                for &n in &front.coincident_nodes[r] {
                    sheets[2].insert(n);
                }
            }
            1
        }
        StationKind::PointwiseType3 => {
            if let Some(l) = left_front_idx {
                for &n in &front.coincident_nodes[l] {
                    sheets[1].insert(n);
                }
            }
            for &n in &front.coincident_nodes[peak_front_idx] {
                sheets[2].insert(n);
            }
            2
        }
        StationKind::UniformType4 => {
            return expand_uniform_rings(node_to_elems, ctx, front, max_ring);
        }
    };

    let mut ring_elems = BTreeSet::new();
    let mut plans = Vec::with_capacity(max_ring);

    for ring in 1..=max_ring {
        if ring > 1 {
            let mut new_sheets = sheets.clone();
            for &el in &ring_elems {
                let Some(entry) = ctx.elements.get(&el) else {
                    continue;
                };
                for edge in entry.kind.edges() {
                    let c1 = entry.nodes[edge[0]];
                    let c2 = entry.nodes[edge[1]];
                    let m1 = find_sheet(&sheets, c1);
                    let m2 = find_sheet(&sheets, c2);
                    match (m1, m2) {
                        (Some(s1), None) => {
                            new_sheets[s1].insert(c2);
                        }
                        (None, Some(s2)) => {
                            new_sheets[s2].insert(c1);
                        }
                        _ => {}
                    }
                }
            }
            sheets = new_sheets;
        }

        for &n in &sheets[peak_idx] {
            if let Some(elems) = node_to_elems.get(&n) {
                for &el in elems {
                    ring_elems.insert(el);
                }
            }
        }

        let mut zero_sheet_nodes = BTreeSet::new();
        for (idx, sheet) in sheets.iter().enumerate() {
            if idx != peak_idx {
                for &n in sheet {
                    zero_sheet_nodes.insert(n);
                }
            }
        }

        plans.push(RingPlan {
            ring,
            elements: ring_elems.iter().copied().collect(),
            peak_nodes: sheets[peak_idx].clone(),
            zero_sheet_nodes,
        });
    }

    // Ring max_ring + 1 exterior halo for nodal extrapolation
    let mut halo_elems = ring_elems.clone();
    for &el in &ring_elems {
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

    (plans, halo_elems)
}

fn find_sheet(sheets: &[BTreeSet<u32>; 3], node: u32) -> Option<usize> {
    (0..3).find(|&idx| sheets[idx].contains(&node))
}
