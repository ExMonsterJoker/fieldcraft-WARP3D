//! Pure-Rust ASME V&V 10.1-2012 §8 Approach 1 Normal CDF area metric and data-agnostic
//! Part A validation utilities (`eng_to_eng_plastic`, `extract_cmod_and_reaction`).

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::f64::consts::{PI, SQRT_2};
use std::fmt;

use fieldcraft_model::{HardeningPoint, Model};
use fieldcraft_warp3d::Warp3dSolution;

#[derive(Debug, Clone, PartialEq)]
pub enum StatsError {
    InvalidInput(String),
    InvalidCurve(String),
    ExtractionFailed(String),
}

impl fmt::Display for StatsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid stats input: {msg}"),
            Self::InvalidCurve(msg) => write!(f, "invalid constitutive curve: {msg}"),
            Self::ExtractionFailed(msg) => write!(f, "CMOD/reaction extraction failed: {msg}"),
        }
    }
}

impl std::error::Error for StatsError {}

/// Abramowitz & Stegun (1964) Eq. 7.1.26 rational approximation to `erf(x)` (max error `1.5e-7`).
pub fn erf_as7126(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

pub fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf_as7126(z / SQRT_2))
}

pub fn normal_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Approach1Input {
    /// Model prediction $\mu_m = w^{\text{mod}}$.
    pub w_mod: f64,
    /// Model half-width uncertainty $\Delta^{\text{mod}} = 3\sigma_m$.
    pub delta_mod: f64,
    /// Experimental mean $\mu_e = w^{\text{exp}}$.
    pub w_exp: f64,
    /// Experimental half-width uncertainty $\Delta^{\text{exp}} = 3\sigma_e$.
    pub delta_exp: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Approach1Result {
    pub area: f64,
    pub normalized_m: f64,
    pub sigma_mod: f64,
    pub sigma_exp: f64,
}

/// Closed-form Normal CDF area metric (ASME V&V 10.1-2012 §8.3, Eqs. 1, 13–14).
pub fn approach1_area_metric(input: Approach1Input) -> Result<Approach1Result, StatsError> {
    if ![input.w_mod, input.delta_mod, input.w_exp, input.delta_exp].iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidInput("all Approach 1 inputs must be finite".into()));
    }
    if input.delta_mod <= 0.0 || input.delta_exp <= 0.0 {
        return Err(StatsError::InvalidInput("uncertainty half-widths delta_mod and delta_exp must be > 0".into()));
    }
    if input.w_exp.abs() <= 1e-15 {
        return Err(StatsError::InvalidInput("w_exp must be non-zero for normalized metric M".into()));
    }

    let sigma_mod = input.delta_mod / 3.0;
    let sigma_exp = input.delta_exp / 3.0;
    let dm = input.w_mod - input.w_exp;
    let ds = sigma_exp - sigma_mod;

    let area = if ds.abs() <= 1e-12 * sigma_mod.max(sigma_exp) {
        dm.abs()
    } else {
        let z_star = dm / ds;
        (2.0 * ds * normal_pdf(z_star) + dm * (2.0 * normal_cdf(z_star) - 1.0)).abs()
    };

    Ok(Approach1Result { area, normalized_m: area / input.w_exp.abs(), sigma_mod, sigma_exp })
}

/// Converts small-strain engineering `(strain, stress)` pairs to `HardeningPoint` entries
/// via $\varepsilon_{p,\text{eng}} = \varepsilon_{\text{eng}} - \sigma_{\text{eng}} / E$,
/// clamping Point 0 to `strain = 0.0` within a `1e-5` rounding tolerance.
pub fn eng_to_eng_plastic(young: f64, eng_curve: &[(f64, f64)]) -> Result<Vec<HardeningPoint>, StatsError> {
    if !young.is_finite() || young <= 0.0 {
        return Err(StatsError::InvalidCurve(format!("Young's modulus must be finite and positive, got {young}")));
    }
    if eng_curve.len() < 2 {
        return Err(StatsError::InvalidCurve("engineering stress-strain curve must have at least 2 points".into()));
    }

    let mut out = Vec::with_capacity(eng_curve.len());
    for (idx, &(eps, sigma)) in eng_curve.iter().enumerate() {
        if !eps.is_finite() || !sigma.is_finite() || eps <= 0.0 || sigma <= 0.0 {
            return Err(StatsError::InvalidCurve(format!("point {idx} has non-finite or non-positive values: ({eps}, {sigma})")));
        }
        let mut eps_p = eps - sigma / young;
        if idx == 0 {
            if eps_p.abs() <= 1e-5 {
                eps_p = 0.0;
            } else {
                return Err(StatsError::InvalidCurve(format!("point 0 plastic strain ({eps_p:.6e}) exceeds 1e-5 elastic-onset rounding tolerance")));
            }
        } else {
            if eps_p < 0.0 {
                return Err(StatsError::InvalidCurve(format!("point {idx} has negative plastic strain {eps_p:.6e}")));
            }
            let prev: &HardeningPoint = &out[idx - 1];
            if eps_p <= prev.strain || sigma <= prev.stress {
                return Err(StatsError::InvalidCurve(format!(
                    "point {idx} is not strictly increasing: prev=({}, {}), curr=({eps_p}, {sigma})",
                    prev.strain, prev.stress
                )));
            }
        }
        out.push(HardeningPoint { strain: eps_p, stress: sigma });
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CmodSummary {
    pub corner_node: u32,
    pub uy_corner: f64,
    pub cmod: f64,
    pub full_plate_reaction_y: f64,
    pub rel_load_error: f64,
}

/// Extracts CMOD $= 2 u_y(0, 0, 0)$ from the guaranteed unconstrained `PlateSurface` crack-mouth
/// corner node and verifies quarter-symmetry full-plate axial equilibrium $2 |R_y| \approx F_{\text{full}}$
/// within `1e-4` for both uniform traction and displacement-controlled clamped grips.
pub fn extract_cmod_and_reaction(model: &Model, sol: &Warp3dSolution, expected_full_load: f64) -> Result<CmodSummary, StatsError> {
    if !expected_full_load.is_finite() || expected_full_load.abs() <= 1e-12 {
        return Err(StatsError::ExtractionFailed("expected_full_load must be finite and non-zero".into()));
    }

    let mut corner_node: Option<(u32, f64)> = None;
    for (&nid, node) in model.nodes() {
        let d = (node.xyz[0] * node.xyz[0] + node.xyz[1] * node.xyz[1] + node.xyz[2] * node.xyz[2]).sqrt();
        if d <= 1e-9 {
            match corner_node {
                None => corner_node = Some((nid, d)),
                Some((_, prev_d)) if d < prev_d => corner_node = Some((nid, d)),
                _ => {}
            }
        }
    }
    let (corner_nid, _) = corner_node.ok_or_else(|| StatsError::ExtractionFailed("no crack-mouth corner node near [0, 0, 0]".into()))?;

    let pos = sol
        .static_result
        .nodes
        .binary_search(&corner_nid)
        .or_else(|_| sol.static_result.nodes.iter().position(|&n| n == corner_nid).ok_or(()))
        .map_err(|()| StatsError::ExtractionFailed(format!("corner node {corner_nid} missing from StaticResult::nodes")))?;
    let uy_corner = sol.static_result.displacement[pos][1];
    let cmod = 2.0 * uy_corner;

    // For uniform traction, applied_total[1] is non-zero and reaction_total[1] holds the half-plate
    // reaction on sym_crack_plane. For displacement-controlled clamped grips, applied_total[1] == 0
    // and reactions on load_end and sym_crack_plane cancel in reaction_total[1]; sum sym_crack_plane
    // reactions directly in that case.
    let half_rx_y = if sol.static_result.applied_total[1].abs() > 1e-12 {
        sol.static_result.reaction_total[1].abs()
    } else {
        let sym_nodes: BTreeSet<u32> = model.resolve_set_partial("sym_crack_plane").map(|r| r.nodes.into_iter().collect()).unwrap_or_default();
        if sym_nodes.is_empty() {
            return Err(StatsError::ExtractionFailed("displacement-controlled equilibrium check requires non-empty `sym_crack_plane` set".into()));
        }
        let mut sum_ry = 0.0_f64;
        for (&nid, rx) in sol.static_result.nodes.iter().zip(sol.static_result.reaction.iter()) {
            if sym_nodes.contains(&nid) {
                sum_ry += rx[1];
            }
        }
        sum_ry.abs()
    };

    let full_plate_reaction_y = 2.0 * half_rx_y;
    let rel_load_error = (full_plate_reaction_y - expected_full_load.abs()).abs() / expected_full_load.abs();
    if rel_load_error > 1e-4 {
        return Err(StatsError::ExtractionFailed(format!(
            "quarter-symmetry equilibrium mismatch: 2*|R_y|={full_plate_reaction_y:.6e} N vs expected={expected_full_load:.6e} N (rel_err={rel_load_error:.6e} > 1e-4)"
        )));
    }

    Ok(CmodSummary { corner_node: corner_nid, uy_corner, cmod, full_plate_reaction_y, rel_load_error })
}
