//! Versioned, deterministic `FractureStepResult` DTOs for Layer 2 (`crates/ffs_part9`) (Stage 1).

use serde::{Deserialize, Serialize};

use crate::error::MechanicalOnlyDiagnostic;
use crate::frame::triad::LocalTriad;

/// Schema version for [`FractureStepResult`].
pub const RESULT_SCHEMA_VERSION: u32 = 1;

/// Kinematics formulation for domain `J`-integral evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KinematicsMode {
    SmallStrain,
    FiniteStrain,
}

/// Plane constraint used for `K <-> J` conversions (`E'` selector).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaneConstraint {
    PlaneStrain,
    PlaneStress,
}

/// Caller-supplied step metadata attached to [`FractureStepResult`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepMetadata {
    pub step_index: usize,
}

/// Per-ring normalized domain `J`-integral breakdown at one crack-front station.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RingJTerms {
    pub ring: usize,
    pub j_mech: f64,
    pub j_therm: f64,
    pub j_init_or_j7_j8: f64,
    pub j_face: f64,
    pub j_total: f64,
    pub a_q: f64,
    pub symmetry_factor: f64,
}

/// Per-ring interaction-integral breakdown at one crack-front station (Stage 2/3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteractionRingTerms {
    pub ring: usize,
    pub k_i: f64,
    pub k_ii: f64,
    pub k_iii: f64,
    pub t_11: f64,
    pub t_33: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub i_mech: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub i_therm: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub i_init: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub i_face: Option<[f64; 4]>,
}

/// Summary interaction-integral results at one crack-front station (Stage 2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteractionStationResult {
    pub rings: Vec<InteractionRingTerms>,
    pub k_i: f64,
    pub k_ii: f64,
    pub k_iii: f64,
    pub t_11: f64,
    pub t_33: f64,
    pub j_from_k: f64,
    pub energy_consistency_rel_err: Option<f64>,
}

/// Outcome of interaction-integral evaluation at a station.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InteractionOutcome {
    NotRequested,
    Computed(InteractionStationResult),
    Inapplicable(MechanicalOnlyDiagnostic),
}

/// Per-station fracture mechanics output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StationResult {
    pub station_index: usize,
    pub front_node: u32,
    pub coords: [f64; 3],
    pub arc_length: f64,
    pub triad: LocalTriad,
    pub kappa: f64,
    pub e33: f64,
    pub rings: Vec<RingJTerms>,
    pub j_mean: f64,
    pub k_j: f64,
    pub ring_spread_pct: Option<f64>,
    pub interaction: InteractionOutcome,
}

/// Deterministic, versioned fracture output for a single converged load step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FractureStepResult {
    pub schema_version: u32,
    pub step_index: usize,
    pub increment: usize,
    pub load_factor: f64,
    pub kinematics_mode: KinematicsMode,
    pub plane_constraint: PlaneConstraint,
    pub summary_ring_range: (usize, usize),
    pub stations: Vec<StationResult>,
}
