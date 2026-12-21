//! Deterministic hex halo extraction and dual-buffer validation for mixed-mesh fracture.

use std::collections::{BTreeMap, BTreeSet};

use model::{ElementKind, Model, TipMode};

use crate::frame::front::{DEFAULT_BOX_TOL_RELAT, coincident_tip_tolerance, should_cluster_coincident_tips};
use crate::{FractureError, Result};

/// Safety cap on BFS expansion when flood-filling a crack-block hex component.
const MAX_COMPONENT_ELEMENTS: usize = 10_000_000;

/// Expand `front_nodes` to include all coincident hex-element nodes within the shared
/// `frame::front::coincident_tip_tolerance`, so collapsed untied crack-tip wedges (distinct node
/// IDs sharing the same coordinate) seed BFS together across every angular sector around the front.
///
/// Explicitly skips expansion when `tip_mode` is `TipMode::KeyholeRootRadius(rho_0)` with
/// `rho_0 > 0.0` so distinct notch-root nodes are never clustered together.
fn expand_coincident_tip_nodes(model: &Model, front_nodes: &[u32], tip_mode: Option<TipMode>) -> BTreeSet<u32> {
    let mut seeds: BTreeSet<u32> = front_nodes.iter().copied().collect();
    if !should_cluster_coincident_tips(tip_mode) {
        return seeds;
    }
    let mut coords: Vec<[f64; 3]> = Vec::with_capacity(front_nodes.len());
    for &nid in front_nodes {
        if let Some(n) = model.node(nid) {
            coords.push(n.xyz);
        }
    }
    let Some(box_tol) = coincident_tip_tolerance(&coords, DEFAULT_BOX_TOL_RELAT, tip_mode) else {
        return seeds;
    };
    let mut raw_min = [f64::INFINITY; 3];
    let mut raw_max = [f64::NEG_INFINITY; 3];
    for &p in &coords {
        for k in 0..3 {
            raw_min[k] = raw_min[k].min(p[k]);
            raw_max[k] = raw_max[k].max(p[k]);
        }
    }

    let min_p = [raw_min[0] - box_tol, raw_min[1] - box_tol, raw_min[2] - box_tol];
    let max_p = [raw_max[0] + box_tol, raw_max[1] + box_tol, raw_max[2] + box_tol];

    for elem in model.elements().values() {
        if !matches!(elem.kind, ElementKind::Hex8 | ElementKind::Hex20) {
            continue;
        }
        for &nid in &elem.nodes {
            if seeds.contains(&nid) {
                continue;
            }
            let Some(p) = model.node(nid).map(|n| n.xyz) else { continue };
            if p[0] < min_p[0] || p[0] > max_p[0] || p[1] < min_p[1] || p[1] > max_p[1] || p[2] < min_p[2] || p[2] > max_p[2] {
                continue;
            }
            if coords.iter().any(|&c| (p[0] - c[0]).abs() <= box_tol && (p[1] - c[1]).abs() <= box_tol && (p[2] - c[2]).abs() <= box_tol) {
                seeds.insert(nid);
            }
        }
    }
    seeds
}

/// Subset of elements and nodes forming the hex crack-block halo passed to `fracture_engine`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HexHalo {
    pub elements: BTreeSet<u32>,
    pub nodes: BTreeSet<u32>,
}

/// Return the number of complete topological element rings reachable from `front_nodes`,
/// bounded by `max_depth`. Traversal is deterministic (`BTreeSet`-ordered).
pub fn topological_ring_depth(model: &Model, front_nodes: &[u32], max_depth: usize) -> usize {
    topological_ring_depth_with_tip_mode(model, front_nodes, max_depth, None)
}

/// Variant of [`topological_ring_depth`] that gates coincident-tip seed expansion on `tip_mode`
/// (`TipMode::KeyholeRootRadius(rho_0)` with `rho_0 > 0` disables expansion).
pub fn topological_ring_depth_with_tip_mode(model: &Model, front_nodes: &[u32], max_depth: usize, tip_mode: Option<TipMode>) -> usize {
    if front_nodes.is_empty() || max_depth == 0 {
        return 0;
    }
    let mut visited_nodes = expand_coincident_tip_nodes(model, front_nodes, tip_mode);
    let elems: Vec<&model::Element> = model.elements().values().collect();
    let mut visited_elems = vec![false; elems.len()];
    for depth in 1..=max_depth {
        let mut next_nodes = BTreeSet::new();
        for (idx, elem) in elems.iter().enumerate() {
            if visited_elems.get(idx).copied().unwrap_or(true) {
                continue;
            }
            if elem.nodes.iter().any(|n| visited_nodes.contains(n)) {
                if let Some(slot) = visited_elems.get_mut(idx) {
                    *slot = true;
                }
                for &n in &elem.nodes {
                    if !visited_nodes.contains(&n) {
                        next_nodes.insert(n);
                    }
                }
            }
        }
        if next_nodes.is_empty() {
            return depth - 1;
        }
        visited_nodes.extend(next_nodes);
    }
    max_depth
}

/// Extract the `max_ring + 1` hex element halo surrounding `front_nodes` and verify that:
/// 1. Every element in the halo is `Hex8` or `Hex20`.
/// 2. Zero nodes anywhere in the connected hex crack-block component are referenced by any
///    non-hex element in `model` (preventing conforming mixed-mesh coupling without a tie).
pub fn extract_hex_halo(model: &Model, front_nodes: &[u32], max_ring: usize) -> Result<HexHalo> {
    extract_hex_halo_with_tip_mode(model, front_nodes, max_ring, None)
}

/// Variant of [`extract_hex_halo`] that gates coincident-tip seed expansion on `tip_mode`
/// (`TipMode::KeyholeRootRadius(rho_0)` with `rho_0 > 0` disables expansion).
pub fn extract_hex_halo_with_tip_mode(model: &Model, front_nodes: &[u32], max_ring: usize, tip_mode: Option<TipMode>) -> Result<HexHalo> {
    if front_nodes.is_empty() {
        return Err(FractureError::InvalidInput("extract_hex_halo requires at least one front node".into()));
    }
    let total_rings = max_ring.checked_add(1).ok_or_else(|| FractureError::InvalidInput("max_ring overflow in extract_hex_halo".into()))?;

    let mut visited_nodes = expand_coincident_tip_nodes(model, front_nodes, tip_mode);
    let mut halo_elements: BTreeSet<u32> = BTreeSet::new();
    let mut halo_nodes: BTreeSet<u32> = visited_nodes.clone();

    let elems: Vec<(u32, &model::Element)> = model.elements().iter().map(|(&id, e)| (id, e)).collect();
    let mut visited_elems = vec![false; elems.len()];

    for _depth in 1..=total_rings {
        let mut next_nodes = BTreeSet::new();
        for (idx, &(elem_id, elem)) in elems.iter().enumerate() {
            if visited_elems.get(idx).copied().unwrap_or(true) {
                continue;
            }
            if elem.nodes.iter().any(|n| visited_nodes.contains(n)) {
                if !matches!(elem.kind, ElementKind::Hex8 | ElementKind::Hex20) {
                    return Err(FractureError::InvalidInput(format!(
                        "fracture halo element {elem_id} has unsupported kind {:?}; expected Hex8 or Hex20",
                        elem.kind
                    )));
                }
                if let Some(slot) = visited_elems.get_mut(idx) {
                    *slot = true;
                }
                halo_elements.insert(elem_id);
                for &n in &elem.nodes {
                    halo_nodes.insert(n);
                    if !visited_nodes.contains(&n) {
                        next_nodes.insert(n);
                    }
                }
            }
        }
        if next_nodes.is_empty() {
            break;
        }
        visited_nodes.extend(next_nodes);
    }

    if halo_elements.is_empty() {
        return Err(FractureError::InvalidInput("no Hex8/Hex20 elements touch the crack front nodes".into()));
    }

    let halo = HexHalo { elements: halo_elements, nodes: halo_nodes };
    let component = crack_block_hex_component(model, &halo);

    // Collect all nodes belonging to the crack-block connected hex component.
    let mut component_nodes: BTreeSet<u32> = BTreeSet::new();
    for &elem_id in &component {
        if let Some(elem) = model.element(elem_id) {
            component_nodes.extend(elem.nodes.iter().copied());
        }
    }

    // Reject if any non-hex element anywhere in the model shares a node with the hex component.
    for (&elem_id, elem) in model.elements() {
        if matches!(elem.kind, ElementKind::Hex8 | ElementKind::Hex20) {
            continue;
        }
        if let Some(&shared_node) = elem.nodes.iter().find(|n| component_nodes.contains(n)) {
            return Err(FractureError::InvalidInput(format!(
                "non-hex element {elem_id} ({:?}) shares node {shared_node} with the hex crack-block component; mixed meshes must couple via mortar ties with zero shared nodes",
                elem.kind
            )));
        }
    }

    Ok(halo)
}

/// Flood-fill outward from `halo.elements` through shared nodes across `Hex8`/`Hex20` elements
/// in deterministic `BTreeSet` order (capped at `MAX_COMPONENT_ELEMENTS`).
pub fn crack_block_hex_component(model: &Model, halo: &HexHalo) -> BTreeSet<u32> {
    let mut component: BTreeSet<u32> = BTreeSet::new();
    let mut frontier_nodes: BTreeSet<u32> = BTreeSet::new();

    for &elem_id in &halo.elements {
        if let Some(elem) = model.element(elem_id)
            && matches!(elem.kind, ElementKind::Hex8 | ElementKind::Hex20)
        {
            component.insert(elem_id);
            frontier_nodes.extend(elem.nodes.iter().copied());
        }
    }

    if component.is_empty() {
        return component;
    }

    // Build deterministic node -> hex element adjacency once so BFS is O(E_hex)
    // instead of scanning all model elements (including Tet10 hosts) on every wave.
    let mut node_to_hex: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut hex_count = 0usize;
    for (&elem_id, elem) in model.elements() {
        if !matches!(elem.kind, ElementKind::Hex8 | ElementKind::Hex20) {
            continue;
        }
        hex_count += 1;
        for &n in &elem.nodes {
            node_to_hex.entry(n).or_default().push(elem_id);
        }
    }

    let cap = hex_count.min(MAX_COMPONENT_ELEMENTS);
    let mut visited_nodes: BTreeSet<u32> = frontier_nodes.clone();

    while !frontier_nodes.is_empty() && component.len() < cap {
        let mut next_nodes: BTreeSet<u32> = BTreeSet::new();
        for node in frontier_nodes {
            let Some(adj_elems) = node_to_hex.get(&node) else { continue };
            for &elem_id in adj_elems {
                if component.len() >= cap {
                    break;
                }
                if component.insert(elem_id)
                    && let Some(elem) = model.element(elem_id)
                {
                    for &n in &elem.nodes {
                        if visited_nodes.insert(n) {
                            next_nodes.insert(n);
                        }
                    }
                }
            }
            if component.len() >= cap {
                break;
            }
        }
        frontier_nodes = next_nodes;
    }

    component
}

/// Verify the dual buffer invariant for a crack-block mortar tie:
/// 1. At least 2 complete topological hex element rings lie outward between `halo.elements`
///    and every crack-block tie node.
/// 2. The minimum Euclidean distance `d_buf` from `halo.nodes` to `crack_block_tie_nodes`
///    satisfies `d_buf >= 1.0 * host_cavity_edge_len`.
pub fn check_dual_buffer_invariant(model: &Model, halo: &HexHalo, crack_block_tie_nodes: &[u32], host_cavity_edge_len: f64) -> Result<()> {
    if crack_block_tie_nodes.is_empty() {
        return Err(FractureError::InvalidInput("check_dual_buffer_invariant requires at least one crack-block tie node".into()));
    }
    if !host_cavity_edge_len.is_finite() || host_cavity_edge_len <= 0.0 {
        return Err(FractureError::InvalidInput(format!("host_cavity_edge_len must be finite and positive, got {host_cavity_edge_len}")));
    }

    let tie_set: BTreeSet<u32> = crack_block_tie_nodes.iter().copied().collect();

    // 1. Check topological ring buffer: expand 0 and 1 ring outward from `halo.elements`.
    //    Ring 0 = nodes in `halo.elements` itself; Ring 1 = nodes in hex elements sharing a node
    //    with `halo.elements`. Any tie node present in ring 0 or ring 1 leaves < 2 buffer rings.
    if let Some(&bad) = halo.nodes.iter().find(|n| tie_set.contains(n)) {
        return Err(FractureError::InvalidInput(format!(
            "dual buffer invariant violated: crack-block tie node {bad} lies directly on the fracture halo (need >= 2 hex buffer rings outside the halo)"
        )));
    }

    let mut ring1_nodes: BTreeSet<u32> = BTreeSet::new();
    for (&elem_id, elem) in model.elements() {
        if !matches!(elem.kind, ElementKind::Hex8 | ElementKind::Hex20) || halo.elements.contains(&elem_id) {
            continue;
        }
        if elem.nodes.iter().any(|n| halo.nodes.contains(n)) {
            ring1_nodes.extend(elem.nodes.iter().copied());
        }
    }
    if let Some(&bad) = ring1_nodes.iter().find(|n| tie_set.contains(n)) {
        return Err(FractureError::InvalidInput(format!(
            "dual buffer invariant violated: crack-block tie node {bad} lies only 1 hex ring outside the fracture halo (need >= 2 hex buffer rings)"
        )));
    }

    // 2. Check geometric buffer distance: d_buf >= 1.0 * H_host,cavity.
    let mut min_dist_sq = f64::INFINITY;
    for &hn in &halo.nodes {
        let Some(hp) = model.node(hn).map(|n| n.xyz) else { continue };
        for &tn in &tie_set {
            let Some(tp) = model.node(tn).map(|n| n.xyz) else { continue };
            let dx = tp[0] - hp[0];
            let dy = tp[1] - hp[1];
            let dz = tp[2] - hp[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2.is_finite() && d2 < min_dist_sq {
                min_dist_sq = d2;
            }
        }
    }
    if !min_dist_sq.is_finite() {
        return Err(FractureError::InvalidInput("could not compute Euclidean buffer distance d_buf between halo and tie nodes".into()));
    }
    let d_buf = min_dist_sq.sqrt();
    if d_buf < host_cavity_edge_len {
        return Err(FractureError::InvalidInput(format!(
            "dual buffer invariant violated: Euclidean buffer distance d_buf ({d_buf:.6e} m) < host cavity edge length H_host,cavity ({host_cavity_edge_len:.6e} m)"
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add_unit_hex8(model: &mut Model, elem_id: u32, node_ids: [u32; 8], x0: f64, y0: f64) {
        let coords = [
            [x0, y0, 0.0],
            [x0 + 1.0, y0, 0.0],
            [x0 + 1.0, y0 + 1.0, 0.0],
            [x0, y0 + 1.0, 0.0],
            [x0, y0, 1.0],
            [x0 + 1.0, y0, 1.0],
            [x0 + 1.0, y0 + 1.0, 1.0],
            [x0, y0 + 1.0, 1.0],
        ];
        for (&nid, &xyz) in node_ids.iter().zip(&coords) {
            model.set_node(nid, xyz).unwrap();
        }
        model.set_element(elem_id, ElementKind::Hex8, node_ids.to_vec()).unwrap();
    }

    #[test]
    fn extract_hex_halo_expands_coincident_untied_tip_nodes() {
        let mut model = Model::default();
        // Two hexes meeting at x = 0, y = 0 with distinct node IDs sharing the front edge
        // coordinates (simulating TipConnectivity::Untied crack-tip wedges).
        add_unit_hex8(&mut model, 1, [1, 2, 3, 4, 5, 6, 7, 8], 0.0, 0.0);
        add_unit_hex8(&mut model, 2, [11, 12, 13, 14, 15, 16, 17, 18], -1.0, 0.0);
        // Move elem 2's nodes 12 and 16 to coincide with elem 1's front nodes 1 and 5.
        model.set_node(12, [0.0, 0.0, 0.0]).unwrap();
        model.set_node(16, [0.0, 0.0, 1.0]).unwrap();

        let halo = extract_hex_halo(&model, &[1, 5], 0).unwrap();
        assert!(halo.elements.contains(&1));
        assert!(halo.elements.contains(&2), "coincident untied tip sector must be included in ring 1");
        assert_eq!(topological_ring_depth(&model, &[1, 5], 2), 1);

        // Leading coincident untied tip nodes (coords[0] == coords[1]) must not skip expansion.
        let expanded = expand_coincident_tip_nodes(&model, &[1, 12, 5], None);
        assert!(expanded.contains(&16), "expansion must use full front extent when leading nodes coincide");
    }

    #[test]
    fn keyhole_root_radius_skips_coincident_tip_expansion() {
        let mut model = Model::default();
        add_unit_hex8(&mut model, 1, [1, 2, 3, 4, 5, 6, 7, 8], 0.0, 0.0);
        add_unit_hex8(&mut model, 2, [11, 12, 13, 14, 15, 16, 17, 18], -1.0, 0.0);
        // Place elem 2's nodes 12 and 16 within 3e-4 * bbox_diagonal (= 3e-4) of front nodes 1 and 5.
        model.set_node(12, [0.0, 1.0e-4, 0.0]).unwrap();
        model.set_node(16, [0.0, 1.0e-4, 1.0]).unwrap();

        let keyhole = Some(TipMode::KeyholeRootRadius(1.0e-4));
        let expanded = expand_coincident_tip_nodes(&model, &[1, 5], keyhole);
        assert_eq!(expanded, BTreeSet::from([1, 5]), "keyhole mode must not cluster distinct notch nodes");

        let halo = extract_hex_halo_with_tip_mode(&model, &[1, 5], 0, keyhole).unwrap();
        assert!(halo.elements.contains(&1));
        assert!(!halo.elements.contains(&2), "keyhole mode must not pull separate notch sector into halo");

        // Collapsed modes still expand using the shared bbox-diagonal tolerance.
        for mode in [None, Some(TipMode::CollapsedQuarterPoint), Some(TipMode::CollapsedBluntingMidpoint)] {
            let expanded_c = expand_coincident_tip_nodes(&model, &[1, 5], mode);
            assert!(expanded_c.contains(&12) && expanded_c.contains(&16), "expected expansion for {mode:?}");
        }
    }
}
