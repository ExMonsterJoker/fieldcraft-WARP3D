//! WARP3D v18.5.0 solver adapter for FieldCraft.
//!
//! Placed at Layer 2 alongside `fieldcraft-solver` rather than inside `fieldcraft-decks`
//! (L1) so a single crate can own deck generation, native subprocess execution, and
//! flat-file / domain-integral result parsing (see `docs/warp3d.md`).
//!
//! Current scope:
//! - Converts a resolved FieldCraft 3D solid `Model` into a unit-consistent WARP3D ASCII
//!   `.inp` deck, including section blocking, material curves, BCs/MPCs, loads, and
//!   optional crack-front `domain` J/interaction-integral definitions.
//! - Native subprocess execution (`runner`) with streaming drain, cancellation, timeout,
//!   and flat-file / domain-integral result parsing (`results`), plus wasm-safe stubs.
//! - Imports flat WARP3D 18.5.0 ASCII `.inp` model-data decks (`reader`) into SI `Model`s.
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod check;
pub mod deck;
pub mod ffs;
pub mod fracture;
pub mod native_runner;
pub mod reader;
pub mod results;
pub mod runner;
pub(crate) mod syntax;
pub(crate) mod wedge6;

use std::collections::BTreeMap;

use fieldcraft_model::units::Preset;
use fieldcraft_model::{ElementKind, Model, Resolved};
use fieldcraft_solver::StaticResult;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use check::{
    CheckScope, DiagnosticSeverity, Warp3dCheckReport, Warp3dDiagnostic, Warp3dQuickNote, quick_note, validate_model, validate_resolved,
};
pub use deck::write_deck;
pub use ffs::{
    ElasticReference, EvaluatedStep, FAD_CURVE_POINTS, FadConfig, FadOption, FadPoint, FadSummary, FfsDiagnostic, FfsError, FfsMaterialDefaults,
    FfsReport, FfsRequest, KrSource, LimitingMode, LrInput, MAX_RING_EXCLUSION, Option2Curve, Option2Evaluator, ReactionComponent, RingExclusion,
    SpreadStatus, StationProfile, StationSelection, StepStationPoint, ToughnessInput, build_station_profiles, evaluate_fad_curve, evaluate_step_ffs,
    evaluate_step_ffs_detailed, evaluate_step_ffs_with_elastic, extract_material_defaults, reserve_factor,
};
pub use native_runner::run_native_fracture;
pub use results::{parse_domain_integrals, read_results_dir};
pub use runner::{Warp3dBinarySource, Warp3dBinaryStatus, find_warp3d_binary, resolve_warp3d_binary, run_warp3d, run_warp3d_with_override};

/// Errors returned by the FieldCraft ↔ WARP3D adapter.
#[derive(Debug, Error)]
pub enum Warp3dError {
    #[error(transparent)]
    Model(#[from] fieldcraft_model::Error),

    #[error("native solver error: {0}")]
    NativeSolver(#[from] fieldcraft_solver::Error),

    #[error("WARP3D cannot express this model: {0}")]
    Unsupported(String),

    #[error(
        "WARP3D executable not found ({0}); set FIELDCRAFT_WARP3D_BIN or WARP3D_HOME, or use `deck.write` (format: \"warp3d\") and `results.read`"
    )]
    BinaryNotFound(String),

    #[error("WARP3D I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("WARP3D exited with status {code:?}:\n{log_tail}")]
    SolverFailed { code: Option<i32>, log_tail: String },

    #[error("WARP3D timed out after {seconds}s:\n{log_tail}")]
    Timeout { seconds: u64, log_tail: String },

    #[error("WARP3D analysis cancelled")]
    Cancelled,

    #[error("WARP3D result parse error: {0}")]
    Parse(String),
}

pub type Result<T> = std::result::Result<T, Warp3dError>;

/// Deterministic, bidirectional 1-based label mapping between sparse FieldCraft labels
/// and contiguous WARP3D 1..=N / 1..=E IDs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LabelMap {
    /// FieldCraft node label -> 1-based WARP3D node ID.
    pub fc_node_to_warp: BTreeMap<u32, u32>,
    /// 0-indexed lookup: `warp_node_to_fc[(warp_id - 1) as usize] == fc_label`.
    pub warp_node_to_fc: Vec<u32>,
    /// FieldCraft element label -> 1-based WARP3D element ID (sorted by `(ElementKind, section, label)`).
    pub fc_elem_to_warp: BTreeMap<u32, u32>,
    /// 0-indexed lookup: `warp_elem_to_fc[(warp_id - 1) as usize] == fc_label`.
    pub warp_elem_to_fc: Vec<u32>,
    /// Collapsed duplicate FieldCraft node label -> canonical `crack_front` FieldCraft node label.
    pub collapsed_to_canonical: BTreeMap<u32, u32>,
}

fn kind_rank(kind: ElementKind) -> u8 {
    match kind {
        ElementKind::Hex8 => 0,
        ElementKind::Wedge6 => 1,
        ElementKind::Hex20 => 2,
        ElementKind::Tet4 => 3,
        ElementKind::Tet10 => 4,
        _ => 5,
    }
}

impl LabelMap {
    /// Build a deterministic label mapping for `model`.
    ///
    /// Nodes are numbered 1..=N in ascending FieldCraft label order.
    /// Elements are grouped by `(kind_rank, section_name, fc_label)` so elements sharing a type
    /// and section form contiguous 1..=E ranges for WARP3D's `blocking automatic`.
    pub fn from_model(model: &Model) -> Self {
        Self::from_model_with_collapse(model, &BTreeMap::new())
    }

    /// Build a deterministic label mapping for `model`, collapsing duplicate FieldCraft nodes in
    /// `collapse_map` (`dup_fc -> canon_fc`) onto their canonical `crack_front` WARP3D node ID.
    ///
    /// Active (non-collapsed) nodes receive contiguous 1-based WARP3D IDs `1..=N_active`.
    pub fn from_model_with_collapse(model: &Model, collapse_map: &BTreeMap<u32, u32>) -> Self {
        let mut fc_node_to_warp = BTreeMap::new();
        let mut warp_node_to_fc = Vec::with_capacity(model.nodes().len());
        let mut collapsed_to_canonical = BTreeMap::new();

        // First pass: assign contiguous WARP3D IDs to active (non-collapsed) nodes, or nodes whose
        // canonical target is missing/self-referential.
        let mut deferred: Vec<(u32, u32)> = Vec::new();
        for &fc_label in model.nodes().keys() {
            if let Some(&canon_fc) = collapse_map.get(&fc_label)
                && canon_fc != fc_label
                && model.node(canon_fc).is_some()
                && !collapse_map.contains_key(&canon_fc)
            {
                deferred.push((fc_label, canon_fc));
                continue;
            }
            let warp_id = u32::try_from(warp_node_to_fc.len() + 1).unwrap_or(u32::MAX);
            fc_node_to_warp.insert(fc_label, warp_id);
            warp_node_to_fc.push(fc_label);
        }

        // Second pass: map collapsed duplicate nodes to their canonical node's WARP3D ID.
        for (dup_fc, canon_fc) in deferred {
            if let Some(&canon_warp) = fc_node_to_warp.get(&canon_fc) {
                fc_node_to_warp.insert(dup_fc, canon_warp);
                collapsed_to_canonical.insert(dup_fc, canon_fc);
            } else {
                let warp_id = u32::try_from(warp_node_to_fc.len() + 1).unwrap_or(u32::MAX);
                fc_node_to_warp.insert(dup_fc, warp_id);
                warp_node_to_fc.push(dup_fc);
            }
        }

        let mut elem_to_section: BTreeMap<u32, &str> = BTreeMap::new();
        for (sec_name, sec) in model.sections() {
            if let Some(resolved_set) = model.resolve_set_partial(&sec.set) {
                for elem_id in resolved_set.elements {
                    elem_to_section.entry(elem_id).or_insert(sec_name.as_str());
                }
            }
        }

        let mut sorted: Vec<(u8, &str, u32)> = model
            .elements()
            .iter()
            .map(|(&fc_label, elem)| {
                let sec = elem_to_section.get(&fc_label).copied().unwrap_or("");
                (kind_rank(elem.kind), sec, fc_label)
            })
            .collect();
        sorted.sort();

        let mut fc_elem_to_warp = BTreeMap::new();
        let mut warp_elem_to_fc = Vec::with_capacity(sorted.len());
        for (idx, (_, _, fc_label)) in sorted.into_iter().enumerate() {
            let warp_id = u32::try_from(idx + 1).unwrap_or(u32::MAX);
            fc_elem_to_warp.insert(fc_label, warp_id);
            warp_elem_to_fc.push(fc_label);
        }

        Self { fc_node_to_warp, warp_node_to_fc, fc_elem_to_warp, warp_elem_to_fc, collapsed_to_canonical }
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Compute the deterministic `dup_fc -> canon_fc` collapse map for WARP3D Fig. 4.8b tied-tip export.
///
/// Active whenever both canonical sets `crack_tip_tied` and `crack_front` exist and are non-empty,
/// regardless of whether `crack_front` domain output is requested. Coincident nodes in
/// `crack_tip_tied` within `1e-12 * L_edge` of a `crack_front` node are mapped onto that
/// canonical `crack_front` node.
pub fn compute_tied_tip_collapse(model: &Model, resolved: &Resolved) -> BTreeMap<u32, u32> {
    let (Some(tied_set), Some(front_set)) = (resolved.sets.get("crack_tip_tied"), resolved.sets.get("crack_front")) else {
        return BTreeMap::new();
    };
    if tied_set.nodes.is_empty() || front_set.nodes.is_empty() {
        return BTreeMap::new();
    }

    let front_unique: std::collections::BTreeSet<u32> = front_set.nodes.iter().copied().collect();
    let front_coords: Vec<(u32, [f64; 3])> = front_unique.iter().filter_map(|&nid| model.node(nid).map(|n| (nid, n.xyz))).collect();
    if front_coords.is_empty() {
        return BTreeMap::new();
    }

    // Minimum positive distance between distinct crack-front nodes; fall back to element edges
    // touching `crack_front` if the front has fewer than 2 distinct positions.
    let mut l_edge = f64::INFINITY;
    for i in 0..front_coords.len() {
        for j in (i + 1)..front_coords.len() {
            let d = dist3(front_coords[i].1, front_coords[j].1);
            if d.is_finite() && d > 0.0 && d < l_edge {
                l_edge = d;
            }
        }
    }
    if !l_edge.is_finite() {
        for elem in model.elements().values() {
            if elem.nodes.iter().any(|nid| front_unique.contains(nid)) {
                for i in 0..elem.nodes.len() {
                    let Some(pi) = model.node(elem.nodes[i]).map(|n| n.xyz) else {
                        continue;
                    };
                    for &nj in elem.nodes.iter().skip(i + 1) {
                        let Some(pj) = model.node(nj).map(|n| n.xyz) else {
                            continue;
                        };
                        let d = dist3(pi, pj);
                        if d.is_finite() && d > 0.0 && d < l_edge {
                            l_edge = d;
                        }
                    }
                }
            }
        }
    }
    if !l_edge.is_finite() || l_edge <= 0.0 {
        return BTreeMap::new();
    }

    /// Relative coincidence tolerance for tied-tip node collapse onto `crack_front`.
    const TIED_TIP_REL_TOL: f64 = 1.0e-12; // unit-factors: relative coincidence tolerance scaled by L_edge
    let tol = TIED_TIP_REL_TOL * l_edge;
    let mut collapse = BTreeMap::new();
    for &dup_fc in &tied_set.nodes {
        if front_unique.contains(&dup_fc) {
            continue;
        }
        let Some(dup_xyz) = model.node(dup_fc).map(|n| n.xyz) else {
            continue;
        };
        let mut best: Option<(u32, f64)> = None;
        for &(canon_fc, canon_xyz) in &front_coords {
            let d = dist3(dup_xyz, canon_xyz);
            if d.is_finite() && d <= tol {
                match best {
                    None => best = Some((canon_fc, d)),
                    Some((prev_fc, prev_d)) if d < prev_d || (d == prev_d && canon_fc < prev_fc) => {
                        best = Some((canon_fc, d));
                    }
                    _ => {}
                }
            }
        }
        if let Some((canon_fc, _)) = best {
            collapse.insert(dup_fc, canon_fc);
        }
    }
    collapse
}

/// Maximum rings allowed per WARP3D crack-front domain (`1..=64`).
pub(crate) const MAX_RINGS_PER_DOMAIN: usize = 64;

/// Auxiliary stress state for WARP3D interaction-integral (`II8`) evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InteractionStressState {
    #[default]
    PlaneStrain,
    PlaneStress,
}

/// q-function distribution type for WARP3D `domain` evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrackFunctionType {
    /// Pointwise evaluation along the crack front (WARP3D function types a/b/c per node).
    #[default]
    Pointwise,
    /// Single average evaluation over the entire front (WARP3D function type d).
    FrontAverage,
}

pub const DEFAULT_ELASTIC_DOMAIN_RINGS: (usize, usize) = (1, 4);
pub const DEFAULT_EPFM_DOMAIN_RINGS: (usize, usize) = (1, 10);

/// Optional 3D fracture-mechanics domain integral specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrackFrontSpec {
    /// Name of the FieldCraft node `Set` lying along the 3D crack front.
    pub set: String,
    /// Unit normal to the crack plane (WARP3D x2 direction); inferred from a symmetry BC if None.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<[f64; 3]>,
    /// Whether only half the crack geometry is modeled across a symmetry plane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetric: Option<bool>,
    /// Outer element ring to integrate (`1..=64`, default `4` for linear static, `10` for EPFM when mesh depth allows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rings: Option<usize>,
    /// Starting element ring to integrate (`1..=rings`, default `1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ring_start: Option<usize>,
    /// Also run `compute domain interaction integrals` for K_I, K_II, K_III, T11, T33.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction_integral: Option<bool>,
    /// Auxiliary stress state for interaction integrals (`plane_strain` default | `plane_stress`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction_stress_state: Option<InteractionStressState>,
    /// Pointwise (a/b/c per station) vs whole-front average (type d).
    #[serde(default)]
    pub function_type: CrackFunctionType,
    /// Backward-compatible flag to evaluate domain integrals after every nonlinear increment (`Some(true)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub every_step: Option<bool>,
    /// Evaluate domain integrals every `k` nonlinear increments, always anchoring Increment 1 and the final increment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub increment_interval: Option<usize>,
}

impl CrackFrontSpec {
    /// Configure explicit `(ring_start, rings)` domain-integral ring bounds.
    pub fn with_domain_rings(mut self, ring_start: usize, rings: usize) -> Self {
        self.ring_start = Some(ring_start);
        self.rings = Some(rings);
        self
    }

    /// Configured `(ring_start, rings)` pair, falling back to `DEFAULT_EPFM_DOMAIN_RINGS` for
    /// nonlinear steps or `DEFAULT_ELASTIC_DOMAIN_RINGS` for linear steps when unset.
    pub fn domain_rings(&self, is_nonlinear: bool) -> (usize, usize) {
        let default = if is_nonlinear { DEFAULT_EPFM_DOMAIN_RINGS } else { DEFAULT_ELASTIC_DOMAIN_RINGS };
        (self.ring_start.unwrap_or(default.0), self.rings.unwrap_or(default.1))
    }
}

/// Values extracted for one ring of a WARP3D domain integral evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RingIntegral {
    pub ring: usize,
    pub j: f64,
    pub k_i: Option<f64>,
    pub k_ii: Option<f64>,
    pub k_iii: Option<f64>,
    pub t_11: Option<f64>,
    pub t_33: Option<f64>,
}

/// Parsed J-integral and interaction-integral result for one WARP3D domain (one crack-front
/// station or whole front) in SI units after conversion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainIntegralResult {
    pub domain_id: String,
    pub step: usize,
    /// FieldCraft node label(s) on the crack front associated with this domain.
    pub front_nodes: Vec<u32>,
    /// Normalized position s in [0, 1] along the front (if applicable).
    pub s_position: Option<f64>,
    /// Crack plane normal unit vector (x2).
    pub normal: [f64; 3],
    /// Crack front tangent unit vector (x3).
    pub tangent: [f64; 3],
    /// Crack advance unit vector (x1 = normal x tangent).
    pub advance: [f64; 3],
    pub area_aq: f64,
    pub rings: Vec<RingIntegral>,
    pub j_mean: f64,
    pub j_min: f64,
    pub j_max: f64,
    /// Dimensionless path-independence spread: `(j_max - j_min).abs() / j_mean.abs().max(MIN_J_DENOM)`.
    pub ring_spread: f64,
    pub j_total: Option<f64>,
    pub k_j_plane_strain: Option<f64>,
    pub k_j_plane_stress: Option<f64>,
    pub k_i_mean: Option<f64>,
    pub k_ii_mean: Option<f64>,
    pub k_iii_mean: Option<f64>,
    pub t_11_mean: Option<f64>,
    pub t_33_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction_stress_state: Option<InteractionStressState>,
}

/// Result of translating a FieldCraft model step into a WARP3D `.inp` deck.
#[derive(Debug, Clone, PartialEq)]
pub struct WrittenDeck {
    pub text: String,
    pub label_map: LabelMap,
    pub step_name: String,
    pub step_count: usize,
    pub units: Preset,
    pub warnings: Vec<String>,
}

/// Complete WARP3D solution mapped back into FieldCraft types and SI units.
#[derive(Debug, Clone, PartialEq)]
pub struct Warp3dSolution {
    pub static_result: StaticResult,
    pub fracture: Vec<DomainIntegralResult>,
    /// Exact ascending WARP3D flat-file step numbers (`wnd*` keys) corresponding to solved
    /// increments (`history.increments[pos]` / `history.frames[pos + 1]`).
    pub step_numbers: Vec<usize>,
    /// True if stdout or domain-integral parser bounds truncated any fracture output.
    pub domains_truncated: bool,
    /// Tri-state Increment-1 elastic status from `wes00001*` (`Some(true)` = max peeq <= 1e-12,
    /// `Some(false)` = yielded at Increment 1, `None` = missing/incomplete Increment-1 `wes*`).
    pub step1_is_elastic: Option<bool>,
    pub warnings: Vec<String>,
    pub stdout_log: String,
}

#[cfg(test)]
mod tests {
    use fieldcraft_model::{ElementKind, Model, Section, SectionKind, Set};

    use super::*;

    #[test]
    fn label_map_groups_elements_by_kind_and_section() {
        let mut model = Model::default();
        // Sparse node labels inserted out of order.
        for (idx, label) in [10u32, 5, 42, 100, 12, 7, 88, 60, 101, 102, 103, 104].into_iter().enumerate() {
            model.set_node(label, [idx as f64, 0.0, 0.0]).unwrap();
        }
        // Elements with different sections and kinds inserted out of order.
        model.add_set("s_hex_b", Set { elements: vec![30], ..Set::default() }).unwrap();
        model.add_set("s_hex_a", Set { elements: vec![10], ..Set::default() }).unwrap();
        model.add_set("s_tet", Set { elements: vec![20], ..Set::default() }).unwrap();
        model.add_material("M", fieldcraft_model::Material::default()).ok();
        model
            .add_material(
                "Steel",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 2.1e11, poisson: 0.3 }),
                    ..Default::default()
                },
            )
            .unwrap();
        model
            .add_section(
                "sec_b",
                Section { set: "s_hex_b".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default() },
            )
            .unwrap();
        model
            .add_section(
                "sec_a",
                Section { set: "s_hex_a".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default() },
            )
            .unwrap();
        model
            .add_section(
                "sec_t",
                Section { set: "s_tet".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default() },
            )
            .unwrap();

        let h_nodes = vec![5, 7, 10, 12, 42, 60, 88, 100];
        model.set_element(30, ElementKind::Hex8, h_nodes.clone()).unwrap();
        model.set_element(20, ElementKind::Tet4, vec![5, 7, 10, 42]).unwrap();
        model.set_element(10, ElementKind::Hex8, h_nodes).unwrap();
        model.set_element(25, ElementKind::Wedge6, vec![5, 7, 10, 42, 60, 88]).unwrap();
        model.add_set("s_wedge", Set { elements: vec![25], ..Set::default() }).unwrap();
        model
            .add_section(
                "sec_w",
                Section { set: "s_wedge".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default() },
            )
            .unwrap();

        let map = LabelMap::from_model(&model);
        assert_eq!(map.warp_node_to_fc, vec![5, 7, 10, 12, 42, 60, 88, 100, 101, 102, 103, 104]);
        assert_eq!(map.fc_node_to_warp.get(&5), Some(&1));
        assert_eq!(map.fc_node_to_warp.get(&104), Some(&12));
        // Hex8 sec_a (10), Hex8 sec_b (30), Wedge6 sec_w (25), Tet4 sec_t (20).
        assert_eq!(map.warp_elem_to_fc, vec![10, 30, 25, 20]);
        assert_eq!(map.fc_elem_to_warp.get(&10), Some(&1));
        assert_eq!(map.fc_elem_to_warp.get(&30), Some(&2));
        assert_eq!(map.fc_elem_to_warp.get(&25), Some(&3));
        assert_eq!(map.fc_elem_to_warp.get(&20), Some(&4));
    }

    #[test]
    fn tied_tip_collapse_compacts_ids_and_maps_duplicates_to_canonical_front() {
        let mut model = Model::default();
        // Front nodes 1 (z=0), 2 (z=1); coincident duplicates 10 (at z=0), 20 (at z=1); non-tip nodes 30, 31.
        model.set_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.set_node(2, [0.0, 0.0, 1.0]).unwrap();
        model.set_node(10, [0.0, 0.0, 0.0]).unwrap();
        model.set_node(20, [0.0, 0.0, 1.0]).unwrap();
        model.set_node(30, [1.0, 0.0, 0.0]).unwrap();
        model.set_node(31, [0.0, 1.0, 0.0]).unwrap();
        model.set_element(1, ElementKind::Tet4, vec![1, 30, 31, 2]).unwrap();
        model.add_set("all", Set { elements: vec![1], ..Set::default() }).unwrap();
        model.add_set("crack_front", Set { nodes: vec![1, 2], ..Set::default() }).unwrap();
        model.add_set("crack_tip_tied", Set { nodes: vec![1, 2, 10, 20], ..Set::default() }).unwrap();
        model
            .add_material(
                "Steel",
                fieldcraft_model::Material {
                    elastic: Some(fieldcraft_model::Elastic::Isotropic { young: 2.0e11, poisson: 0.3 }),
                    ..Default::default()
                },
            )
            .unwrap();
        model
            .add_section(
                "solid",
                Section { set: "all".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default() },
            )
            .unwrap();
        model.add_step(fieldcraft_model::Step::new("Load", fieldcraft_model::Procedure::Static {}), None).unwrap();

        let resolved = model.resolve().unwrap();
        let collapse = compute_tied_tip_collapse(&model, &resolved);
        assert_eq!(collapse.get(&10), Some(&1));
        assert_eq!(collapse.get(&20), Some(&2));
        assert_eq!(collapse.len(), 2);

        let map = LabelMap::from_model_with_collapse(&model, &collapse);
        assert_eq!(map.warp_node_to_fc, vec![1, 2, 30, 31]);
        assert_eq!(map.fc_node_to_warp.get(&1), Some(&1));
        assert_eq!(map.fc_node_to_warp.get(&10), Some(&1));
        assert_eq!(map.fc_node_to_warp.get(&2), Some(&2));
        assert_eq!(map.fc_node_to_warp.get(&20), Some(&2));
        assert_eq!(map.fc_node_to_warp.get(&30), Some(&3));
        assert_eq!(map.fc_node_to_warp.get(&31), Some(&4));
        assert_eq!(map.collapsed_to_canonical, collapse);
    }
}
