//! In-memory `GaussPointSnapshot` test double for `BM-01a` analytical field injection.

use std::collections::BTreeMap;

use fem::shape::{hex8, hex20};
use fem::snapshot::{GaussPointData, GaussPointSnapshot};
use model::ElementKind;

use crate::snapshot::context::FractureContext;
use crate::Result;

/// In-memory [`GaussPointSnapshot`] implementation for analytical code verification (`BM-01a`).
#[derive(Debug, Clone)]
pub struct AnalyticalSnapshot {
    load_factor: f64,
    increment: usize,
    elements: BTreeMap<u32, Vec<GaussPointData>>,
    displacements: BTreeMap<u32, [f64; 3]>,
}

impl AnalyticalSnapshot {
    /// Create an empty `AnalyticalSnapshot`.
    pub fn new(load_factor: f64, increment: usize) -> Self {
        Self {
            load_factor,
            increment,
            elements: BTreeMap::new(),
            displacements: BTreeMap::new(),
        }
    }

    /// Insert Gauss-point data for `elem_label`.
    pub fn insert_element(&mut self, elem_label: u32, pts: Vec<GaussPointData>) {
        self.elements.insert(elem_label, pts);
    }

    /// Insert displacement vector for `node_label`.
    pub fn insert_node_displacement(&mut self, node_label: u32, disp: [f64; 3]) {
        self.displacements.insert(node_label, disp);
    }

    /// Populate all elements and nodes of `ctx` by evaluating `gp_fn(xyz_ref)` at each
    /// element's quadrature points and `disp_fn(xyz_ref)` at each node.
    pub fn from_fields(
        ctx: &FractureContext,
        load_factor: f64,
        increment: usize,
        gp_fn: impl Fn([f64; 3]) -> GaussPointData,
        disp_fn: impl Fn([f64; 3]) -> [f64; 3],
    ) -> Result<Self> {
        ctx.validate()?;
        let mut snap = Self::new(load_factor, increment);

        for (&node_label, &xyz) in &ctx.nodes {
            snap.insert_node_displacement(node_label, disp_fn(xyz));
        }

        for (&elem_label, entry) in &ctx.elements {
            let mut elem_xyz = Vec::with_capacity(entry.nodes.len());
            for &n in &entry.nodes {
                elem_xyz.push(ctx.node_coords(n)?);
            }
            let rule_pts = entry.rule.points();
            let mut gp_data = Vec::with_capacity(rule_pts.len());
            for pt in rule_pts {
                let shape = match entry.kind {
                    ElementKind::Hex8 => hex8(pt.xi),
                    ElementKind::Hex20 => hex20(pt.xi),
                    other => {
                        return Err(crate::FractureError::InvalidInput(format!(
                            "unsupported element kind {other:?} in AnalyticalSnapshot::from_fields"
                        )));
                    }
                };
                let mut xyz_ref = [0.0_f64; 3];
                for (p, &ni) in elem_xyz.iter().zip(&shape.n[..elem_xyz.len()]) {
                    xyz_ref[0] += ni * p[0];
                    xyz_ref[1] += ni * p[1];
                    xyz_ref[2] += ni * p[2];
                }
                let mut gp = gp_fn(xyz_ref);
                gp.xyz_ref = xyz_ref;
                gp_data.push(gp);
            }
            snap.insert_element(elem_label, gp_data);
        }

        Ok(snap)
    }
}

impl GaussPointSnapshot for AnalyticalSnapshot {
    fn load_factor(&self) -> f64 {
        self.load_factor
    }

    fn increment(&self) -> usize {
        self.increment
    }

    fn element_gauss_points(&self, elem_label: u32) -> fem::Result<Vec<GaussPointData>> {
        self.elements.get(&elem_label).cloned().ok_or_else(|| {
            fem::Error::Invalid(format!("unknown element {elem_label} in AnalyticalSnapshot"))
        })
    }

    fn node_displacement(&self, node_label: u32) -> Option<[f64; 3]> {
        self.displacements.get(&node_label).copied()
    }
}
