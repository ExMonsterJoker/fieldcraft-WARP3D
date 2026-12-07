//! Concrete `BTreeMap`-backed `FractureContext` and ephemeral `DomainSubsetCache`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use fem::quadrature::Rule;
use fem::snapshot::{GaussPointData, GaussPointSnapshot};
use model::ElementKind;

use crate::{FractureError, Result};

/// Static element metadata required by `fracture_engine`.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementEntry {
    pub kind: ElementKind,
    pub nodes: Vec<u32>,
    pub rule: Rule,
    pub young: f64,
    pub poisson: f64,
}

impl ElementEntry {
    /// Expected number of Gauss points for this element's quadrature rule.
    pub fn expected_gp_count(&self) -> Result<usize> {
        match (self.kind, self.rule) {
            (ElementKind::Hex8, Rule::Hex(2)) => Ok(8),
            (ElementKind::Hex20, Rule::Hex(2)) => Ok(8),
            (ElementKind::Hex20, Rule::Hex(3)) => Ok(27),
            (kind, rule) => Err(FractureError::InvalidInput(format!(
                "unsupported element/rule pair: {kind:?} with {rule:?}"
            ))),
        }
    }
}

/// Spatially varying crack-face pressure or traction evaluator.
#[derive(Clone)]
pub enum FaceTractionField {
    /// Scalar pressure `p(xyz)` (positive pushing into the element: `t = -p * n_outward`).
    Pressure(Arc<dyn Fn([f64; 3]) -> f64 + Send + Sync>),
    /// Vector traction `t(xyz)` in global coordinates.
    Traction(Arc<dyn Fn([f64; 3]) -> [f64; 3] + Send + Sync>),
}

impl fmt::Debug for FaceTractionField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pressure(_) => f.write_str("FaceTractionField::Pressure(<fn>)"),
            Self::Traction(_) => f.write_str("FaceTractionField::Traction(<fn>)"),
        }
    }
}

impl FaceTractionField {
    /// Construct a scalar pressure field evaluator.
    pub fn pressure(f: impl Fn([f64; 3]) -> f64 + Send + Sync + 'static) -> Self {
        Self::Pressure(Arc::new(f))
    }

    /// Construct a vector traction field evaluator.
    pub fn traction(f: impl Fn([f64; 3]) -> [f64; 3] + Send + Sync + 'static) -> Self {
        Self::Traction(Arc::new(f))
    }

    /// Evaluate the global traction vector at `xyz` given the face's unit outward normal.
    pub fn evaluate_traction(&self, xyz: [f64; 3], outward_normal: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Pressure(p_fn) => {
                let p = p_fn(xyz);
                [
                    -p * outward_normal[0],
                    -p * outward_normal[1],
                    -p * outward_normal[2],
                ]
            }
            Self::Traction(t_fn) => t_fn(xyz),
        }
    }
}

/// Crack-face traction specification.
#[derive(Debug, Clone)]
pub enum TractionSpec {
    /// Uniform pressure `p` (positive pushing into the element).
    UniformPressure(f64),
    /// Uniform global traction vector `[tx, ty, tz]`.
    UniformTraction([f64; 3]),
    /// Spatially varying pressure or traction field.
    Field(FaceTractionField),
}

impl TractionSpec {
    /// Evaluate the unscaled global traction vector at `xyz` given the unit outward normal.
    pub fn evaluate_traction(&self, xyz: [f64; 3], outward_normal: [f64; 3]) -> [f64; 3] {
        match self {
            Self::UniformPressure(p) => [
                -*p * outward_normal[0],
                -*p * outward_normal[1],
                -*p * outward_normal[2],
            ],
            Self::UniformTraction(t) => *t,
            Self::Field(field) => field.evaluate_traction(xyz, outward_normal),
        }
    }
}

/// Load scaling schedule for a crack-face load.
#[derive(Debug, Clone, PartialEq)]
pub enum LoadSchedule {
    /// Scales with `snap.load_factor()`.
    GlobalLoadFactor,
    /// Piecewise-linear `[fraction, factor]` schedule (`NonlinearStatic::load_paths`).
    PiecewiseLinear(Vec<[f64; 2]>),
}

impl LoadSchedule {
    /// Evaluate the load scale factor at `snap_load_factor`.
    pub fn evaluate(&self, snap_load_factor: f64) -> f64 {
        match self {
            Self::GlobalLoadFactor => snap_load_factor,
            Self::PiecewiseLinear(pts) => {
                if pts.is_empty() {
                    return snap_load_factor;
                }
                if snap_load_factor <= pts[0][0] {
                    return pts[0][1];
                }
                for win in pts.windows(2) {
                    let [t0, f0] = win[0];
                    let [t1, f1] = win[1];
                    if snap_load_factor <= t1 {
                        let dt = t1 - t0;
                        if dt.abs() <= f64::EPSILON {
                            return f1;
                        }
                        let alpha = (snap_load_factor - t0) / dt;
                        return f0 + alpha * (f1 - f0);
                    }
                }
                pts[pts.len() - 1][1]
            }
        }
    }
}

/// Explicit crack-face load entry keyed by `(elem_label, face_idx)`.
#[derive(Debug, Clone)]
pub struct CrackFaceLoad {
    pub elem_label: u32,
    /// 0-based index into `ElementKind::faces()`.
    pub face_idx: usize,
    pub traction: TractionSpec,
    pub schedule: LoadSchedule,
}

/// Concrete, deterministic (`BTreeMap`-backed) static mesh, material, and crack-face context.
#[derive(Debug, Clone, Default)]
pub struct FractureContext {
    pub nodes: BTreeMap<u32, [f64; 3]>,
    pub elements: BTreeMap<u32, ElementEntry>,
    pub crack_faces: Vec<CrackFaceLoad>,
    pub initial_stress_active: bool,
}

impl FractureContext {
    /// Validate mesh, material, and crack-face invariants.
    pub fn validate(&self) -> Result<()> {
        for (&node_label, xyz) in &self.nodes {
            if xyz.iter().any(|c| !c.is_finite()) {
                return Err(FractureError::InvalidInput(format!(
                    "node {node_label} has non-finite coordinates"
                )));
            }
        }

        for (&elem_label, entry) in &self.elements {
            if !matches!(entry.kind, ElementKind::Hex8 | ElementKind::Hex20) {
                return Err(FractureError::InvalidInput(format!(
                    "element {elem_label} has unsupported kind {:?} (only Hex8 and Hex20 are supported)",
                    entry.kind
                )));
            }
            if entry.nodes.len() != entry.kind.node_count() {
                return Err(FractureError::InvalidInput(format!(
                    "element {elem_label} has {} nodes, expected {}",
                    entry.nodes.len(),
                    entry.kind.node_count()
                )));
            }
            for &n in &entry.nodes {
                if !self.nodes.contains_key(&n) {
                    return Err(FractureError::InvalidInput(format!(
                        "element {elem_label} references missing node {n}"
                    )));
                }
            }
            let _ = entry.expected_gp_count()?;
            if !entry.young.is_finite() || entry.young <= 0.0 {
                return Err(FractureError::InvalidInput(format!(
                    "element {elem_label} has invalid Young's modulus {}",
                    entry.young
                )));
            }
            if !entry.poisson.is_finite() || entry.poisson <= -1.0 || entry.poisson >= 0.5 {
                return Err(FractureError::InvalidInput(format!(
                    "element {elem_label} has invalid Poisson's ratio {}",
                    entry.poisson
                )));
            }
        }

        for cf in &self.crack_faces {
            let entry = self.elements.get(&cf.elem_label).ok_or_else(|| {
                FractureError::InvalidInput(format!(
                    "crack face references missing element {}",
                    cf.elem_label
                ))
            })?;
            let face_count = entry.kind.faces().len();
            if cf.face_idx >= face_count {
                return Err(FractureError::InvalidInput(format!(
                    "crack face index {} out of range for element {} ({:?})",
                    cf.face_idx, cf.elem_label, entry.kind
                )));
            }
        }

        Ok(())
    }

    /// Look up nodal coordinates by node label.
    pub fn node_coords(&self, node_label: u32) -> Result<[f64; 3]> {
        self.nodes.get(&node_label).copied().ok_or_else(|| {
            FractureError::InvalidInput(format!("missing node {node_label}"))
        })
    }

    /// Return the global node labels for face `face_idx` (0-based) of `elem_label`.
    pub fn element_face_nodes(&self, elem_label: u32, face_idx: usize) -> Result<Vec<u32>> {
        let entry = self.elements.get(&elem_label).ok_or_else(|| {
            FractureError::InvalidInput(format!("missing element {elem_label}"))
        })?;
        let faces = entry.kind.faces();
        let local_indices = faces.get(face_idx).ok_or_else(|| {
            FractureError::InvalidInput(format!(
                "face index {face_idx} out of range for element {elem_label}"
            ))
        })?;
        local_indices
            .iter()
            .map(|&idx| {
                entry.nodes.get(idx).copied().ok_or_else(|| {
                    FractureError::InvalidInput(format!(
                        "local face node index {idx} out of range for element {elem_label}"
                    ))
                })
            })
            .collect()
    }

    /// Build sorted node-to-element adjacency.
    pub fn node_to_elements(&self) -> BTreeMap<u32, Vec<u32>> {
        let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (&elem_label, entry) in &self.elements {
            for &node_label in &entry.nodes {
                adj.entry(node_label).or_default().push(elem_label);
            }
        }
        adj
    }
}

/// Ephemeral per-step cache querying each unique `Ring 1..=N+1` element and node at most once.
#[derive(Debug, Clone)]
pub struct DomainSubsetCache {
    load_factor: f64,
    increment: usize,
    gauss_points: BTreeMap<u32, Vec<GaussPointData>>,
    displacements: BTreeMap<u32, [f64; 3]>,
}

impl DomainSubsetCache {
    /// Populate the cache in sorted `elem_label` order, querying each unique element and node once.
    pub fn populate(
        ctx: &FractureContext,
        halo_elements: &[u32],
        snap: &dyn GaussPointSnapshot,
    ) -> Result<Self> {
        let unique_elements: BTreeSet<u32> = halo_elements.iter().copied().collect();
        let mut gauss_points = BTreeMap::new();
        let mut unique_nodes = BTreeSet::new();

        for elem_label in unique_elements {
            let entry = ctx.elements.get(&elem_label).ok_or_else(|| {
                FractureError::InvalidInput(format!(
                    "halo references missing element {elem_label}"
                ))
            })?;
            let expected = entry.expected_gp_count()?;
            let pts = snap.element_gauss_points(elem_label)?;
            if pts.len() != expected {
                return Err(FractureError::RulePointCountMismatch {
                    elem_label,
                    expected,
                    actual: pts.len(),
                });
            }
            gauss_points.insert(elem_label, pts);
            for &node_label in &entry.nodes {
                unique_nodes.insert(node_label);
            }
        }

        let mut displacements = BTreeMap::new();
        for node_label in unique_nodes {
            let u = snap.node_displacement(node_label).ok_or_else(|| {
                FractureError::InvalidInput(format!(
                    "snapshot missing displacement for halo node {node_label}"
                ))
            })?;
            displacements.insert(node_label, u);
        }

        Ok(Self {
            load_factor: snap.load_factor(),
            increment: snap.increment(),
            gauss_points,
            displacements,
        })
    }

    pub fn load_factor(&self) -> f64 {
        self.load_factor
    }

    pub fn increment(&self) -> usize {
        self.increment
    }

    pub fn gauss_points(&self, elem_label: u32) -> Option<&[GaussPointData]> {
        self.gauss_points.get(&elem_label).map(Vec::as_slice)
    }

    pub fn displacement(&self, node_label: u32) -> Option<[f64; 3]> {
        self.displacements.get(&node_label).copied()
    }

    pub fn element_labels(&self) -> impl Iterator<Item = u32> + '_ {
        self.gauss_points.keys().copied()
    }

    pub fn element_count(&self) -> usize {
        self.gauss_points.len()
    }

    pub fn node_count(&self) -> usize {
        self.displacements.len()
    }
}
