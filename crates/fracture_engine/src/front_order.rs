//! Topological crack-front ordering and crack-plane normal/symmetry resolution.

use std::collections::{BTreeMap, BTreeSet};

use model::{BoundaryCondition, ElementKind, Model, Resolved, Step, Target};

use crate::{CrackFrontSpec, FractureError, Result};

/// Axial edges `(bottom, top)` of a `Wedge6` element in FieldCraft node order.
const WEDGE6_AXIAL_EDGES: [(usize, usize); 3] = [(0, 3), (1, 4), (2, 5)];

/// Triangular end-cap edges of a `Wedge6` element in FieldCraft node order.
const WEDGE6_CAP_EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)];

/// Ordered crack front extracted from hex-element edge connectivity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderedFront {
    /// Ordered FieldCraft corner node labels along the crack front.
    pub corners: Vec<u32>,
    /// Ordered FieldCraft midside node labels for `Hex20` segments (empty for `Hex8`).
    /// For an open front of `M` edges (`corners.len() == M + 1`), `midsides.len() == M`.
    /// For a closed loop of `M` edges (`corners.len() == M`), `midsides.len() == M`.
    pub midsides: Vec<u32>,
    /// Whether the crack front forms a closed loop.
    pub is_closed: bool,
    /// Whether the crack-front elements are quadratic (`Hex20`) vs linear (`Hex8`).
    pub is_quadratic: bool,
}

/// Identify which of the three `Wedge6` axial edges `(0, 3)`, `(1, 4)`, `(2, 5)` have both
/// endpoints in `front_nodes`.
pub fn touching_axial_edges(nodes: &[u32], front_nodes: &BTreeSet<u32>) -> [bool; 3] {
    if nodes.len() < 6 || front_nodes.is_empty() {
        return [false; 3];
    }
    let mut touched = [false; 3];
    for (idx, &(i, j)) in WEDGE6_AXIAL_EDGES.iter().enumerate() {
        if let (Some(&ni), Some(&nj)) = (nodes.get(i), nodes.get(j))
            && ni != nj
            && front_nodes.contains(&ni)
            && front_nodes.contains(&nj)
            && let Some(slot) = touched.get_mut(idx)
        {
            *slot = true;
        }
    }
    touched
}

/// Return `true` if both endpoints of any triangular end-cap edge belong to `front_nodes`.
pub fn touches_cap_edge(nodes: &[u32], front_nodes: &BTreeSet<u32>) -> bool {
    if nodes.len() < 6 || front_nodes.is_empty() {
        return false;
    }
    WEDGE6_CAP_EDGES
        .iter()
        .any(|&(i, j)| nodes.get(i).is_some_and(|ni| front_nodes.contains(ni)) && nodes.get(j).is_some_and(|nj| front_nodes.contains(nj)))
}

/// Order the nodes of `front_set` along shared `Hex8`, `Hex20`, or (when `allow_wedge6` is
/// `true`) `Wedge6` element edges into a continuous open chain or closed loop.
///
/// Refuses tetrahedral (`Tet4`/`Tet10`) elements touching the crack front, mixed linear/quadratic
/// fronts, wedge cap/multi-axial front contacts, and branched or disconnected fronts.
/// Disconnected tetrahedral host elements coupled via mortar ties are allowed here; halo
/// extraction (`extract_hex_halo`) verifies zero shared nodes with the crack-block hex component.
pub fn order_crack_front(model: &Model, set_name: &str, front_set: &[u32], allow_wedge6: bool) -> Result<OrderedFront> {
    let in_front: BTreeSet<u32> = front_set.iter().copied().collect();
    if in_front.len() < 2 {
        return Err(FractureError::DegenerateFront(format!("crack front set `{set_name}` must contain at least 2 nodes along hex or wedge edges")));
    }

    let mut has_linear = false;
    let mut has_hex20 = false;
    // Key: (min(corner_a, corner_b), max(corner_a, corner_b)), value: optional Hex20 midside node.
    let mut segments: BTreeMap<(u32, u32), Option<u32>> = BTreeMap::new();

    for (elem_id, elem) in model.elements() {
        let touches_front = elem.nodes.iter().any(|n| in_front.contains(n));
        if !touches_front {
            continue;
        }
        match elem.kind {
            ElementKind::Tet4 | ElementKind::Tet10 => {
                let supported = if allow_wedge6 { "hex8, wedge6, or hex20" } else { "hex8 or hex20" };
                return Err(FractureError::InvalidInput(format!(
                    "domain integrals do not support tetrahedral (tet4/tet10) meshes; mesh with {supported}"
                )));
            }
            ElementKind::Hex8 => has_linear = true,
            ElementKind::Wedge6 if allow_wedge6 => {
                has_linear = true;
                let axial_count = touching_axial_edges(&elem.nodes, &in_front).into_iter().filter(|&t| t).count();
                if axial_count > 1 {
                    return Err(FractureError::DegenerateFront(format!(
                        "crack front wedge6 element {elem_id} touches more than one axial edge on `{set_name}`"
                    )));
                }
                if touches_cap_edge(&elem.nodes, &in_front) {
                    return Err(FractureError::DegenerateFront(format!(
                        "crack front wedge6 element {elem_id} has a triangular cap edge on `{set_name}`; crack front must follow axial wedge edges"
                    )));
                }
            }
            ElementKind::Hex20 => has_hex20 = true,
            other => {
                let supported = if allow_wedge6 { "Hex8, Wedge6, and Hex20" } else { "Hex8 and Hex20" };
                return Err(FractureError::InvalidInput(format!(
                    "crack front element {elem_id} has unsupported kind `{}` (only {supported} are supported for domain integrals)",
                    other.name()
                )));
            }
        }

        for edge in elem.kind.edges() {
            let Some(&n0) = edge.first().and_then(|&idx| elem.nodes.get(idx)) else {
                continue;
            };
            let Some(&n1) = edge.get(1).and_then(|&idx| elem.nodes.get(idx)) else {
                continue;
            };
            if n0 == n1 || !in_front.contains(&n0) || !in_front.contains(&n1) {
                continue;
            }
            let mid = edge.get(2).and_then(|&idx| elem.nodes.get(idx)).copied();
            if elem.kind == ElementKind::Hex20 {
                // Only accept the segment when its midside node (if present in the mesh) belongs
                // to the front set, or allow corner-only sets if all midsides are omitted consistently.
                if let Some(m) = mid {
                    let key = (n0.min(n1), n0.max(n1));
                    if in_front.contains(&m) {
                        segments.insert(key, Some(m));
                    } else {
                        segments.entry(key).or_insert(Some(m));
                    }
                }
            } else {
                segments.entry((n0.min(n1), n0.max(n1))).or_insert(None);
            }
        }
    }

    if has_linear && has_hex20 {
        return Err(FractureError::DegenerateFront(format!(
            "crack front set `{set_name}` mixes linear (Hex8/Wedge6) and quadratic (Hex20) elements along the front"
        )));
    }
    if segments.is_empty() {
        return Err(FractureError::DegenerateFront(format!(
            "crack front set `{set_name}` does not follow connected Hex8/Wedge6/Hex20 element edges"
        )));
    }

    let mut adj: BTreeMap<u32, Vec<(u32, Option<u32>)>> = BTreeMap::new();
    for (&(a, b), &mid) in &segments {
        adj.entry(a).or_default().push((b, mid));
        adj.entry(b).or_default().push((a, mid));
    }
    for neighbors in adj.values_mut() {
        neighbors.sort_by_key(|&(n, _)| n);
    }

    let mut endpoints = Vec::new();
    for (&node, neighbors) in &adj {
        if neighbors.len() > 2 {
            return Err(FractureError::DegenerateFront(format!("crack front set `{set_name}` is branched at node {node}")));
        }
        if neighbors.len() == 1 {
            endpoints.push(node);
        }
    }

    let is_closed = if endpoints.is_empty() {
        true
    } else if endpoints.len() == 2 {
        false
    } else {
        return Err(FractureError::DegenerateFront(format!("crack front set `{set_name}` is disconnected or has multiple open segments")));
    };

    let start = if is_closed { adj.keys().next().copied() } else { endpoints.iter().min().copied() }
        .ok_or_else(|| FractureError::DegenerateFront(format!("crack front set `{set_name}` is empty")))?;

    let mut corners = Vec::with_capacity(adj.len());
    let mut midsides = Vec::new();
    let mut visited_edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut visited_nodes: BTreeSet<u32> = BTreeSet::new();

    let mut curr = start;
    loop {
        corners.push(curr);
        visited_nodes.insert(curr);
        let next_step = adj.get(&curr).and_then(|neighbors| {
            neighbors.iter().copied().find(|&(nbr, _)| {
                let key = (curr.min(nbr), curr.max(nbr));
                !visited_edges.contains(&key)
            })
        });
        let Some((next, mid)) = next_step else {
            break;
        };
        let edge_key = (curr.min(next), curr.max(next));
        visited_edges.insert(edge_key);
        if let Some(m) = mid {
            midsides.push(m);
            visited_nodes.insert(m);
        }
        if is_closed && next == start {
            break;
        }
        curr = next;
    }

    // Verify all edges were traversed and every node specified in `in_front` belongs to the
    // single connected crack-front curve.
    if visited_edges.len() != segments.len() || !in_front.iter().all(|n| visited_nodes.contains(n)) {
        return Err(FractureError::DegenerateFront(format!("crack front set `{set_name}` is disconnected or contains isolated nodes")));
    }

    Ok(OrderedFront { corners, midsides, is_closed, is_quadratic: has_hex20 })
}

/// Resolve the unit crack-plane normal vector (`x2`) and half-symmetry flag (`symmetric`).
pub fn resolve_crack_normal_and_symmetry(
    model: &Model,
    resolved: &Resolved,
    step: &Step,
    spec: &CrackFrontSpec,
    front_nodes: &[u32],
) -> Result<([f64; 3], bool)> {
    if let Some(raw) = spec.normal {
        if !raw.iter().all(|c| c.is_finite()) {
            return Err(FractureError::InvalidInput("crack plane `normal` must contain finite numbers".into()));
        }
        let scale = raw.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
        if !scale.is_finite() || scale <= 1.0e-15 {
            return Err(FractureError::InvalidInput("crack plane `normal` must be non-zero".into()));
        }
        let scaled = raw.map(|c| c / scale);
        let norm = (scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2]).sqrt();
        if !norm.is_finite() || norm <= 1.0e-15 {
            return Err(FractureError::InvalidInput("crack plane `normal` must be non-zero".into()));
        }
        let unit = scaled.map(|c| c / norm);
        return Ok((unit, spec.symmetric.unwrap_or(false)));
    }

    for bc_name in &step.boundary_conditions {
        let Some(BoundaryCondition::Symmetry { target: Target::Set(bc_set), plane }) = model.boundary_condition(bc_name) else {
            continue;
        };
        let Some(rset) = resolved.sets.get(bc_set) else {
            continue;
        };
        let set_nodes: BTreeSet<u32> = rset.nodes.iter().copied().collect();
        if front_nodes.iter().all(|n| set_nodes.contains(n))
            && let Some(unit) = plane.unit_normal()
        {
            return Ok((unit, spec.symmetric.unwrap_or(true)));
        }
    }

    Err(FractureError::InvalidInput("specify crack plane `normal` [nx, ny, nz] or apply a symmetry boundary condition on the crack plane".into()))
}

#[cfg(test)]
mod tests {
    use model::{ElementKind, Model, Set};

    use super::*;

    #[test]
    fn order_crack_front_gates_wedge6_by_flag() {
        let mut model = Model::default();
        for (id, xyz) in
            [(1, [0.0, 0.0, 0.0]), (2, [1.0, 0.0, 0.0]), (3, [0.0, 1.0, 0.0]), (4, [0.0, 0.0, 1.0]), (5, [1.0, 0.0, 1.0]), (6, [0.0, 1.0, 1.0])]
        {
            model.set_node(id, xyz).unwrap();
        }
        model.set_element(1, ElementKind::Wedge6, vec![1, 2, 3, 4, 5, 6]).unwrap();
        model.add_set("front", Set { nodes: vec![1, 4], ..Set::default() }).unwrap();

        let ok = order_crack_front(&model, "front", &[1, 4], true).unwrap();
        assert_eq!(ok.corners, vec![1, 4]);
        assert!(!ok.is_closed);

        let err = order_crack_front(&model, "front", &[1, 4], false).unwrap_err();
        assert!(matches!(err, FractureError::InvalidInput(_)));
    }
}
