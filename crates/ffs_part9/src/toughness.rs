//! Fracture toughness input and SI $K_{\text{mat}}$ / $J_{\text{mat}}$ conversion.

use serde::{Deserialize, Serialize};

use crate::report::FfsError;

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToughnessInput {
    KMat {
        value: f64,
    },
    JIc {
        value: f64,
        #[serde(default = "default_true")]
        plane_strain: bool,
    },
}

/// Resolve `(k_mat, j_mat, toughness_is_estimated, e_eff_toughness)` in SI units.
pub(crate) fn resolve_toughness(toughness: ToughnessInput, young: f64, poisson: f64) -> Result<(f64, Option<f64>, bool, f64), FfsError> {
    let e_prime = young / (1.0 - poisson * poisson);
    let e_eff_toughness = match toughness {
        ToughnessInput::JIc { plane_strain: false, .. } => young,
        _ => e_prime,
    };
    match toughness {
        ToughnessInput::KMat { value } => {
            if !value.is_finite() || value <= 0.0 {
                return Err(FfsError::param("fad/k_mat", "`k_mat` must be a positive finite number"));
            }
            Ok((value, Some(value * value / e_prime), false, e_eff_toughness))
        }
        ToughnessInput::JIc { value, .. } => {
            if !value.is_finite() || value <= 0.0 {
                return Err(FfsError::param("fad/j_ic", "`j_ic` must be a positive finite number"));
            }
            Ok(((value * e_eff_toughness).sqrt(), Some(value), false, e_eff_toughness))
        }
    }
}
