//! Per-Gauss-point initial stress (`σ^0`) and incompatible eigenstrain (`ε^0`) fields.

use std::collections::BTreeMap;

use crate::{Error, Result};

/// Per-element, per-Gauss-point initial fields keyed by element label.
///
/// Stresses and engineering-shear eigenstrains are ordered in FieldCraft's canonical
/// `(xx, yy, zz, xy, xz, yz)` Voigt order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InitialFields {
    pub stress: Option<BTreeMap<u32, Vec<[f64; 6]>>>,
    pub eigenstrain: Option<BTreeMap<u32, Vec<[f64; 6]>>>,
}

impl InitialFields {
    /// Whether both `stress` and `eigenstrain` are `None`.
    pub fn is_empty(&self) -> bool {
        self.stress.is_none() && self.eigenstrain.is_none()
    }

    /// Whether an initial stress map is present.
    pub fn has_stress(&self) -> bool {
        self.stress.is_some()
    }

    /// Per-Gauss-point initial stress for `elem_label`, if present.
    pub fn stress_for(&self, elem_label: u32) -> Option<&[[f64; 6]]> {
        self.stress.as_ref().and_then(|m| m.get(&elem_label)).map(Vec::as_slice)
    }

    /// Per-Gauss-point incompatible eigenstrain for `elem_label`, if present.
    pub fn eigenstrain_for(&self, elem_label: u32) -> Option<&[[f64; 6]]> {
        self.eigenstrain.as_ref().and_then(|m| m.get(&elem_label)).map(Vec::as_slice)
    }
}

/// Split a symmetric stress 6-vector into `(deviatoric, hydrostatic_pressure)`.
pub fn split_dev_hydro(sigma: &[f64; 6]) -> ([f64; 6], f64) {
    let p = (sigma[0] + sigma[1] + sigma[2]) / 3.0;
    let s = [sigma[0] - p, sigma[1] - p, sigma[2] - p, sigma[3], sigma[4], sigma[5]];
    (s, p)
}

/// Validate a per-Gauss-point 6-vector slice against `expected_points` and finiteness.
pub fn check_point_field(kind: &str, values: &[[f64; 6]], expected_points: usize) -> Result<()> {
    if values.len() != expected_points {
        return Err(Error::Invalid(format!(
            "{} {kind} values for a {expected_points}-point element",
            values.len()
        )));
    }
    if values.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::Invalid(format!("{kind} values must be finite")));
    }
    Ok(())
}
