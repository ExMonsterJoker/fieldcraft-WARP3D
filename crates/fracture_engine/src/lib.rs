//! Stateless 3D fracture mechanics post-processor (`crates/fracture_engine`).
//!
//! Consumes converged finite-element fields from Layer 1A (`fieldcraft-WARP3D`)
//! exclusively through the read-only [`fem::snapshot::GaussPointSnapshot`] trait
//! and produces deterministic, versioned fracture-mechanics results for Layer 2.

#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]

use std::fmt;

use serde::{Deserialize, Serialize};

pub mod snapshot;
pub mod frame;
pub mod domain;
pub mod interaction;
pub mod result;
pub mod driver;
mod assemble;

pub use driver::{DomainConfig, PreparedDomain, ResidualFormulation};
pub use fem::snapshot::GaussPointSnapshot;
pub use frame::{
    AdvanceHint, CrackFront, CurvatureFit, CurvatureMode, DEFAULT_BOX_TOL_RELAT, FrontOrder,
    LocalTriad, SymmetryPlane,
};
pub use domain::{FrontQOrder, PointwiseStyle, QProfile};
pub use result::{
    FractureStepResult, InteractionOutcome, InteractionRingTerms, InteractionStationResult,
    KinematicsMode, PlaneConstraint, RESULT_SCHEMA_VERSION, RingJTerms, StationResult,
    StepMetadata,
};
pub use snapshot::{
    AnalyticalSnapshot, CrackFaceLoad, CrackFaceTractionSet, DomainSubsetCache, ElementEntry,
    FaceTractionField, FieldCraftContext, FractureContext, InitialStateBaseline, LoadSchedule,
    TractionSpec, apply_consistent_face_tractions,
};

/// Conflicting capability or runtime state under [`KinematicsMode::FiniteStrain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FiniteStrainConflict {
    CrackFaceTractions,
    EigenstrainGradient,
    InitialStateJ7J8,
    ActiveThermalStrain,
    ActiveInitialEigenstrain,
    InteractionIntegral,
}

impl fmt::Display for FiniteStrainConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CrackFaceTractions => write!(f, "crack-face tractions"),
            Self::EigenstrainGradient => write!(f, "eigenstrain gradient (J6)"),
            Self::InitialStateJ7J8 => write!(f, "initial-state J7+J8"),
            Self::ActiveThermalStrain => write!(f, "active thermal strain"),
            Self::ActiveInitialEigenstrain => write!(f, "active initial eigenstrain"),
            Self::InteractionIntegral => write!(f, "mechanical interaction integral"),
        }
    }
}

/// Diagnostic payload recorded when a mechanical-only interaction integral is inapplicable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MechanicalOnlyDiagnostic {
    pub max_plastic_strain: f64,
    pub max_w_plastic_0: f64,
    pub max_thermal_strain: f64,
    pub max_initial_eigenstrain: f64,
    pub initial_stress_active: bool,
    pub baseline_present: bool,
}

/// Errors returned by `crates/fracture_engine`.
#[derive(Debug, Clone, PartialEq)]
pub enum FractureError {
    /// Elastic constants `(E, nu)` vary across `Ring 1..=N+1` elements beyond `1e-12`.
    InhomogeneousElasticDomain {
        elem_label: u32,
        expected_e: f64,
        expected_nu: f64,
        actual_e: f64,
        actual_nu: f64,
    },
    /// Unsupported combination with `KinematicsMode::FiniteStrain`.
    UnsupportedFiniteStrainCombination(FiniteStrainConflict),
    /// Simultaneous crack-face tractions and active thermal strain in one step.
    CombinedFaceTractionAndThermal {
        elem_label: u32,
        max_thermal_strain: f64,
    },
    /// Mechanical-only interaction integral called with non-mechanical fields active.
    MechanicalOnlyViolation(MechanicalOnlyDiagnostic),
    /// Baseline increment is not strictly earlier than the evaluated snapshot increment.
    InvalidBaselineIncrement {
        baseline_increment: usize,
        snapshot_increment: usize,
    },
    /// Baseline element set or Gauss-point count does not match the evaluated domain.
    BaselineMismatch(String),
    /// Unsupported or ambiguous load schedule on a crack-face load.
    UnsupportedLoadSchedule { load_name: String, reason: String },
    /// Adding consistent nodal forces would exceed `model::steps::MAX_STEP_ITEMS`.
    StepLoadLimitExceeded {
        existing: usize,
        adding: usize,
        limit: usize,
    },
    /// Nonzero tangential traction encountered during `T_11` `I_face` evaluation.
    UnsupportedTangentialTractionInTStress {
        elem_label: u32,
        face_idx: usize,
        tangential_norm: f64,
    },
    /// Fewer than the minimum required outer rings were requested.
    InsufficientRings { requested: usize, minimum: usize },
    /// Degenerate or discontinuous crack front.
    DegenerateFront(String),
    /// Snapshot Gauss-point count does not match the element's quadrature rule.
    RulePointCountMismatch {
        elem_label: u32,
        expected: usize,
        actual: usize,
    },
    /// Invalid input or configuration.
    InvalidInput(String),
    /// Error propagated from `fieldcraft-fem`.
    SnapshotError(fem::Error),
    /// Error propagated from `fieldcraft-model`.
    ModelError(model::Error),
}

impl fmt::Display for FractureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InhomogeneousElasticDomain {
                elem_label,
                expected_e,
                expected_nu,
                actual_e,
                actual_nu,
            } => write!(
                f,
                "inhomogeneous elastic domain at element {elem_label}: expected (E={expected_e}, nu={expected_nu}), got (E={actual_e}, nu={actual_nu})"
            ),
            Self::UnsupportedFiniteStrainCombination(conflict) => {
                write!(f, "unsupported finite-strain combination: {conflict}")
            }
            Self::CombinedFaceTractionAndThermal {
                elem_label,
                max_thermal_strain,
            } => write!(
                f,
                "combined crack-face traction and thermal strain ({max_thermal_strain:.3e}) on element {elem_label}"
            ),
            Self::MechanicalOnlyViolation(diag) => write!(
                f,
                "mechanical-only interaction integral violation (eps_p={:.3e}, w_p0={:.3e}, eps_th={:.3e}, eps_0={:.3e}, init_stress={}, baseline={})",
                diag.max_plastic_strain,
                diag.max_w_plastic_0,
                diag.max_thermal_strain,
                diag.max_initial_eigenstrain,
                diag.initial_stress_active,
                diag.baseline_present,
            ),
            Self::InvalidBaselineIncrement {
                baseline_increment,
                snapshot_increment,
            } => write!(
                f,
                "invalid baseline increment: baseline={baseline_increment}, snapshot={snapshot_increment} (expected snapshot > baseline)"
            ),
            Self::BaselineMismatch(msg) => write!(f, "baseline mismatch: {msg}"),
            Self::UnsupportedLoadSchedule { load_name, reason } => {
                write!(f, "unsupported load schedule for `{load_name}`: {reason}")
            }
            Self::StepLoadLimitExceeded {
                existing,
                adding,
                limit,
            } => write!(
                f,
                "step load limit exceeded: existing={existing}, adding={adding}, limit={limit}"
            ),
            Self::UnsupportedTangentialTractionInTStress {
                elem_label,
                face_idx,
                tangential_norm,
            } => write!(
                f,
                "unsupported tangential traction ({tangential_norm:.3e}) in T11 I_face on element {elem_label} face {face_idx}"
            ),
            Self::InsufficientRings { requested, minimum } => {
                write!(f, "insufficient rings: requested={requested}, minimum={minimum}")
            }
            Self::DegenerateFront(msg) => write!(f, "degenerate crack front: {msg}"),
            Self::RulePointCountMismatch {
                elem_label,
                expected,
                actual,
            } => write!(
                f,
                "Gauss-point count mismatch on element {elem_label}: expected {expected}, got {actual}"
            ),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::SnapshotError(err) => write!(f, "snapshot error: {err}"),
            Self::ModelError(err) => write!(f, "model error: {err}"),
        }
    }
}

impl std::error::Error for FractureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SnapshotError(err) => Some(err),
            Self::ModelError(err) => Some(err),
            _ => None,
        }
    }
}

impl From<fem::Error> for FractureError {
    fn from(err: fem::Error) -> Self {
        Self::SnapshotError(err)
    }
}

impl From<model::Error> for FractureError {
    fn from(err: model::Error) -> Self {
        Self::ModelError(err)
    }
}

/// Crate-wide `Result` alias.
pub type Result<T> = std::result::Result<T, FractureError>;
