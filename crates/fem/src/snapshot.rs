//! Read-only, element-addressed Gauss-point snapshot boundary for post-processing.

use crate::dense::inverse3;
use crate::rotation::{Mat3, mul, tensor, transpose};
use crate::{Error, Result};

/// Converged continuum fields at a single Gauss integration point.
///
/// Stress and strain 6-vectors use FieldCraft's canonical `(xx, yy, zz, xy, xz, yz)` order
/// (engineering shears for `eps_thermal` and `eps_initial`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussPointData {
    pub xyz_ref: [f64; 3],
    pub f: Mat3,
    pub sigma: [f64; 6],
    pub w_elastic_0: f64,
    pub w_plastic_0: f64,
    pub plastic_strain: f64,
    pub eps_thermal: [f64; 6],
    pub eps_initial: [f64; 6],
}

impl GaussPointData {
    /// Total reference-volume mechanical stress-work density `W_mech,0 = W_e,0 + W_p,0`.
    pub fn w_mech_0(&self) -> f64 {
        self.w_elastic_0 + self.w_plastic_0
    }
}

/// Non-symmetric first Piola–Kirchhoff stress `P = det(F) * sigma * F^{-T}`.
pub fn pk1_stress(f: &Mat3, sigma: &[f64; 6]) -> Result<Mat3> {
    let (inv_f, det) = inverse3(f)
        .filter(|(_, d)| *d > 0.0 && d.is_finite())
        .ok_or_else(|| Error::Degenerate("deformation gradient is singular or inverted".into()))?;
    let s = tensor(sigma);
    let inv_ft = transpose(&inv_f);
    let sf = mul(&s, &inv_ft);
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| det * sf[i][j])))
}

/// Lazy, read-only converged state view passed to `StepObserver` callbacks.
pub trait GaussPointSnapshot {
    fn load_factor(&self) -> f64;
    fn increment(&self) -> usize;
    fn element_gauss_points(&self, elem_label: u32) -> Result<Vec<GaussPointData>>;
    fn node_displacement(&self, node_label: u32) -> Option<[f64; 3]>;
}
