//! Error types, diagnostics, and the crate-wide `Result` alias.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Conflicting capability or runtime state under [`crate::result::KinematicsMode::FiniteStrain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FiniteStrainConflict {
    #[deprecated(note = "crack-face tractions are now supported under FiniteStrain")]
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
            #[allow(deprecated)]
            Self::CrackFaceTractions => write!(f, "crack-face tractions"),
            Self::EigenstrainGradient => write!(f, "eigenstrain gradient (J6)"),
            Self::InitialStateJ7J8 => write!(f, "initial-state J7+J8"),
            Self::ActiveThermalStrain => write!(f, "active thermal strain"),
            Self::ActiveInitialEigenstrain => write!(f, "active initial eigenstrain"),
            Self::InteractionIntegral => write!(f, "mechanical interaction integral"),
        }
    }
}

/// Typed blocking reason for mechanical-only interaction-integral inapplicability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MechanicalOnlyReason {
    Plasticity,
    InitialStateJ7J8,
    #[deprecated(note = "linear-elastic initial stress is now supported in interaction integrals")]
    InitialStress,
    FiniteStrain,
}

impl fmt::Display for MechanicalOnlyReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plasticity => f.write_str("plasticity"),
            Self::InitialStateJ7J8 => f.write_str("initial_state_j7_j8"),
            #[allow(deprecated)]
            Self::InitialStress => f.write_str("initial_stress"),
            Self::FiniteStrain => f.write_str("finite_strain"),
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
    #[serde(default)]
    pub plasticity_active: bool,
    #[serde(default)]
    pub finite_strain_active: bool,
    #[serde(default)]
    pub initial_state_j7_j8_active: bool,
}

impl MechanicalOnlyDiagnostic {
    /// Typed blocking reasons active in this diagnostic.
    pub fn blocking_reasons(&self) -> Vec<MechanicalOnlyReason> {
        let mut reasons = Vec::new();
        if self.plasticity_active {
            reasons.push(MechanicalOnlyReason::Plasticity);
        }
        if self.baseline_present {
            reasons.push(MechanicalOnlyReason::InitialStateJ7J8);
        }
        if self.finite_strain_active {
            reasons.push(MechanicalOnlyReason::FiniteStrain);
        }
        reasons
    }
}

impl fmt::Display for MechanicalOnlyDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let reasons = self.blocking_reasons();
        if !reasons.is_empty() {
            f.write_str("reasons=[")?;
            for (i, r) in reasons.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{r}")?;
            }
            f.write_str("], ")?;
        }
        write!(
            f,
            "eps_p={:.3e}, w_p0={:.3e}, eps_th={:.3e}, eps_0={:.3e}, init_stress={}, baseline={}",
            self.max_plastic_strain,
            self.max_w_plastic_0,
            self.max_thermal_strain,
            self.max_initial_eigenstrain,
            self.initial_stress_active,
            self.baseline_present,
        )
    }
}

/// Errors returned by `crates/fracture_engine`.
#[derive(Debug, Clone, PartialEq)]
pub enum FractureError {
    /// Elastic constants `(E, nu)` vary across `Ring 1..=N+1` elements beyond `1e-12`.
    InhomogeneousElasticDomain { elem_label: u32, expected_e: f64, expected_nu: f64, actual_e: f64, actual_nu: f64 },
    /// Unsupported combination with `KinematicsMode::FiniteStrain`.
    UnsupportedFiniteStrainCombination(FiniteStrainConflict),
    /// Simultaneous crack-face tractions and active thermal strain in one step.
    #[deprecated(note = "no longer emitted; combined small-strain crack-face tractions and thermal strains are supported")]
    CombinedFaceTractionAndThermal { elem_label: u32, max_thermal_strain: f64 },
    /// Mechanical-only interaction integral called with non-mechanical fields active.
    MechanicalOnlyViolation(MechanicalOnlyDiagnostic),
    /// Baseline increment is not strictly earlier than the evaluated snapshot increment.
    InvalidBaselineIncrement { baseline_increment: usize, snapshot_increment: usize },
    /// Baseline element set or Gauss-point count does not match the evaluated domain.
    BaselineMismatch(String),
    /// Unsupported or ambiguous load schedule on a crack-face load.
    UnsupportedLoadSchedule { load_name: String, reason: String },
    /// Adding consistent nodal forces would exceed `model::steps::MAX_STEP_ITEMS`.
    StepLoadLimitExceeded { existing: usize, adding: usize, limit: usize },
    /// Nonzero tangential traction encountered during `T_11` `I_face` evaluation.
    UnsupportedTangentialTractionInTStress { elem_label: u32, face_idx: usize, tangential_norm: f64 },
    /// Fewer than the minimum required outer rings were requested.
    InsufficientRings { requested: usize, minimum: usize },
    /// Degenerate or discontinuous crack front.
    DegenerateFront(String),
    /// Snapshot Gauss-point count does not match the element's quadrature rule.
    RulePointCountMismatch { elem_label: u32, expected: usize, actual: usize },
    /// Non-finite (`NaN` or `±inf`) numeric field encountered in an upstream snapshot.
    NonFiniteSnapshotField { elem_label: Option<u32>, gp_idx: Option<usize>, node_label: Option<u32>, field: &'static str },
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
            Self::InhomogeneousElasticDomain { elem_label, expected_e, expected_nu, actual_e, actual_nu } => write!(
                f,
                "inhomogeneous elastic domain at element {elem_label}: expected (E={expected_e}, nu={expected_nu}), got (E={actual_e}, nu={actual_nu})"
            ),
            Self::UnsupportedFiniteStrainCombination(conflict) => {
                write!(f, "unsupported finite-strain combination: {conflict}")
            }
            #[allow(deprecated)]
            Self::CombinedFaceTractionAndThermal { elem_label, max_thermal_strain } => {
                write!(f, "combined crack-face traction and thermal strain ({max_thermal_strain:.3e}) on element {elem_label}")
            }
            Self::MechanicalOnlyViolation(diag) => {
                write!(f, "mechanical-only interaction integral violation ({diag})")
            }
            Self::InvalidBaselineIncrement { baseline_increment, snapshot_increment } => {
                write!(f, "invalid baseline increment: baseline={baseline_increment}, snapshot={snapshot_increment} (expected snapshot > baseline)")
            }
            Self::BaselineMismatch(msg) => write!(f, "baseline mismatch: {msg}"),
            Self::UnsupportedLoadSchedule { load_name, reason } => {
                write!(f, "unsupported load schedule for `{load_name}`: {reason}")
            }
            Self::StepLoadLimitExceeded { existing, adding, limit } => {
                write!(f, "step load limit exceeded: existing={existing}, adding={adding}, limit={limit}")
            }
            Self::UnsupportedTangentialTractionInTStress { elem_label, face_idx, tangential_norm } => {
                write!(f, "unsupported tangential traction ({tangential_norm:.3e}) in T11 I_face on element {elem_label} face {face_idx}")
            }
            Self::InsufficientRings { requested, minimum } => {
                write!(f, "insufficient rings: requested={requested}, minimum={minimum}")
            }
            Self::DegenerateFront(msg) => write!(f, "degenerate crack front: {msg}"),
            Self::RulePointCountMismatch { elem_label, expected, actual } => {
                write!(f, "Gauss-point count mismatch on element {elem_label}: expected {expected}, got {actual}")
            }
            Self::NonFiniteSnapshotField { elem_label, gp_idx, node_label, field } => match (elem_label, gp_idx, node_label) {
                (Some(el), Some(gp), _) => write!(f, "non-finite snapshot field `{field}` at element {el} Gauss point {gp}"),
                (Some(el), None, _) => write!(f, "non-finite snapshot field `{field}` at element {el}"),
                (_, _, Some(n)) => write!(f, "non-finite snapshot field `{field}` at node {n}"),
                _ => write!(f, "non-finite snapshot field `{field}`"),
            },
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mechanical_only_diagnostic_reasons_and_display() {
        let diag = MechanicalOnlyDiagnostic {
            max_plastic_strain: 1.0e-3,
            max_w_plastic_0: 2.0,
            max_thermal_strain: 0.0,
            max_initial_eigenstrain: 0.0,
            initial_stress_active: true,
            baseline_present: true,
            plasticity_active: true,
            finite_strain_active: true,
            initial_state_j7_j8_active: true,
        };
        assert_eq!(
            diag.blocking_reasons(),
            vec![MechanicalOnlyReason::Plasticity, MechanicalOnlyReason::InitialStateJ7J8, MechanicalOnlyReason::FiniteStrain,]
        );
        let msg = FractureError::MechanicalOnlyViolation(diag).to_string();
        assert!(msg.contains("reasons=[plasticity, initial_state_j7_j8, finite_strain]"));

        let elastic_init = MechanicalOnlyDiagnostic {
            max_plastic_strain: 0.0,
            max_w_plastic_0: 0.0,
            max_thermal_strain: 1.0e-5,
            max_initial_eigenstrain: 0.0,
            initial_stress_active: true,
            baseline_present: false,
            plasticity_active: false,
            finite_strain_active: false,
            initial_state_j7_j8_active: true,
        };
        assert!(elastic_init.blocking_reasons().is_empty());
        let elastic_msg = elastic_init.to_string();
        assert!(!elastic_msg.contains("reasons="));
        assert!(elastic_msg.starts_with("eps_p="));
    }
}
