//! Solver-neutral SI input contracts for API 579-1 / ASME FFS-1 Part 9 assessments.

use serde::{Deserialize, Serialize};

use crate::fad::FadConfig;

pub const MAX_RING_EXCLUSION: usize = 64;
pub(crate) const MIN_J_DENOM: f64 = 1e-12; // unit-factors: denominator floor for path-independence ring spread

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KinematicsMode {
    SmallStrain,
    FiniteStrain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StressState {
    #[default]
    PlaneStrain,
    PlaneStress,
}

/// Policy for excluding innermost singular crack-tip rings before computing mean `J`, `K_J`,
/// and `ring_spread`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum RingExclusion {
    /// Exclude innermost distorted/plastic-core rings automatically:
    /// - For <= 6 rings: exclude Ring 1 when total >= 3 and Ring 1 is present.
    /// - For >= 7 rings: select the widest outer plateau suffix (>= 3 rings) within < 1.5-2% spread.
    #[default]
    Auto,
    /// Exclude the innermost `count` sorted rings, clamped to keep at least 1 ring.
    Count { count: usize },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RingSample {
    pub ring: usize,
    pub j: f64,
    pub k_i: Option<f64>,
    pub k_ii: Option<f64>,
    pub k_iii: Option<f64>,
    pub t_11: Option<f64>,
    pub t_33: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_i_primary: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_i_secondary: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_11_primary: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_11_secondary: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StationSample {
    pub domain_id: String,
    pub front_nodes: Vec<u32>,
    pub focus_node: Option<u32>,
    pub s_norm: f64,
    pub s_length: Option<f64>,
    pub rings: Vec<RingSample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction_stress_state: Option<StressState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_k: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IncrementSample {
    /// Solver-neutral step/increment number; serialized as `warp_step` for `results.ffs` parity.
    #[serde(rename = "warp_step")]
    pub increment: usize,
    pub frame_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_s: Option<f64>,
    /// Matched converged solver increment ordinal (stored separately on `FadPoint`).
    pub converged_increment: usize,
    pub load_factor: f64,
    pub stations: Vec<StationSample>,
    /// Pre-summed scalar reaction at this increment (populated for `LrInput::ReactionRatio`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reaction_scalar: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrivingForceSeries {
    pub step_name: String,
    pub is_nonlinear: bool,
    pub kinematics: KinematicsMode,
    pub increments: Vec<IncrementSample>,
    pub active_frame: Option<usize>,
    pub domains_truncated: bool,
    pub step1_is_elastic: Option<bool>,
    pub planned_steps: Option<usize>,
    pub completed_steps: Option<usize>,
    pub reaction_truncated: bool,
    pub reaction_bc_has_mpc: bool,
    #[serde(default)]
    pub has_unsplit_secondary: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StressStrainCurve {
    /// Bilinear plasticity with plastic hardening modulus `hardening_modulus` (SI, Pa).
    Bilinear {
        young: f64,
        yield_stress: f64,
        hardening_modulus: f64,
    },
    /// Monotonic `(plastic_strain, true_stress)` pairs in SI.
    Table {
        young: f64,
        points: Vec<(f64, f64)>,
    },
    RambergOsgood {
        young: f64,
        sigma_ys: f64,
        alpha: f64,
        n: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialInput {
    pub young: Option<f64>,
    pub poisson: Option<f64>,
    pub sigma_ys: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_ys_curve: Option<Vec<[f64; 2]>>,
    pub sigma_uts: Option<f64>,
    pub has_plasticity: bool,
    pub model_curve: Option<StressStrainCurve>,
    pub material_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticPairing {
    pub series: DrivingForceSeries,
    pub load_scale: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FfsAssessmentInput {
    pub series: DrivingForceSeries,
    pub material: MaterialInput,
    pub ring_exclusion: RingExclusion,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fad: Option<FadConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elastic_pairing: Option<ElasticPairing>,
}
