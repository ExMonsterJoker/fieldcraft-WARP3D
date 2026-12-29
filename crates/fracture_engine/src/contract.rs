//! Solver-neutral 3D fracture-mechanics domain integral contracts.

use serde::{Deserialize, Serialize};

/// Maximum rings allowed per crack-front domain (`1..=64`).
pub const MAX_RINGS_PER_DOMAIN: usize = 64;

/// Default `(ring_start, rings)` for linear elastic domain integrals.
pub const DEFAULT_ELASTIC_DOMAIN_RINGS: (usize, usize) = (1, 4);

/// Default `(ring_start, rings)` for elastic-plastic (EPFM) domain integrals.
pub const DEFAULT_EPFM_DOMAIN_RINGS: (usize, usize) = (1, 10);

/// Auxiliary stress state for interaction-integral (`II8`) evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InteractionStressState {
    #[default]
    PlaneStrain,
    PlaneStress,
}

/// q-function distribution type for domain integral evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrackFunctionType {
    /// Pointwise evaluation along the crack front (function types a/b/c per node).
    #[default]
    Pointwise,
    /// Single average evaluation over the entire front (function type d).
    FrontAverage,
}

/// Optional 3D fracture-mechanics domain integral specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrackFrontSpec {
    /// Name of the FieldCraft node `Set` lying along the 3D crack front.
    pub set: String,
    /// Unit normal to the crack plane (x2 direction); inferred from a symmetry BC if None.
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
    /// Also compute interaction integrals for K_I, K_II, K_III, T11, T33.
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

/// Denominator floor for path-independence ring spread calculations.
pub const MIN_J_DENOM: f64 = 1.0e-12; // unit-factors: denominator floor for path-independence ring spread

/// Values extracted for one ring of a domain integral evaluation.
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

/// J-integral and interaction-integral result for one domain (one crack-front
/// station or whole front) in SI units.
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
    /// Dimensionless path-independence spread: `(j_max - j_min).abs() / j_mean.abs()`,
    /// or `None` when fewer than 2 summary rings are available or `|j_mean| <= MIN_J_DENOM`.
    #[serde(default)]
    pub ring_spread: Option<f64>,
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
