//! Pure-Rust ASME V&V 10.1-2012 Three-Grid Richardson Extrapolation & GCI (`ThreeGridGci`).
//!
//! Uses strictly monotone bracketed bisection on $R(p) = r_{21}^p (r_{32}^p - 1)/(r_{21}^p - 1)$
//! with structured fail-loud diagnostics and zero silent 2-grid fallback.

#![allow(dead_code)]

use std::fmt;

const MIN_REFINEMENT_RATIO: f64 = 1.3;
const GCI_SAFETY_FACTOR: f64 = 1.25;
const P_MAX: f64 = 20.0;
const ZERO_REF_TOL: f64 = 1e-15;
const BISECTION_ITERS: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThreeGridInput {
    /// Characteristic grid spacings `[h1, h2, h3]` ordered fine-to-coarse (`h1 < h2 < h3`).
    pub h: [f64; 3],
    /// Scalar SRQs `[f1, f2, f3]` corresponding to `[h1, h2, h3]`.
    pub f: [f64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GciDiagnostics {
    pub h: [f64; 3],
    pub f: [f64; 3],
    pub r21: f64,
    pub r32: f64,
    pub eps21: f64,
    pub eps32: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GciError {
    NonFinite(GciDiagnostics),
    RatioTooSmall(GciDiagnostics),
    NearZeroReference(GciDiagnostics),
    ZeroDifference(GciDiagnostics),
    Oscillatory(GciDiagnostics),
    Divergent(GciDiagnostics),
    OrderOutOfBounds(GciDiagnostics),
}

impl GciError {
    pub fn diagnostics(&self) -> &GciDiagnostics {
        match self {
            Self::NonFinite(d)
            | Self::RatioTooSmall(d)
            | Self::NearZeroReference(d)
            | Self::ZeroDifference(d)
            | Self::Oscillatory(d)
            | Self::Divergent(d)
            | Self::OrderOutOfBounds(d) => d,
        }
    }
}

impl fmt::Display for GciError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let d = self.diagnostics();
        let kind = match self {
            Self::NonFinite(_) => "non-finite or non-positive input",
            Self::RatioTooSmall(_) => "refinement ratio <= 1.3",
            Self::NearZeroReference(_) => "fine-grid reference |f1| <= 1e-15",
            Self::ZeroDifference(_) => "zero difference between adjacent grids",
            Self::Oscillatory(_) => "oscillatory convergence (eps32 * eps21 < 0)",
            Self::Divergent(_) => "divergent triplet (eps32 / eps21 <= ln(r32) / ln(r21))",
            Self::OrderOutOfBounds(_) => "observed order p > 20.0",
        };
        write!(
            f,
            "ThreeGridGci failed ({kind}): h={:?}, f={:?}, r21={:.6}, r32={:.6}, eps21={:.6e}, eps32={:.6e}",
            d.h, d.f, d.r21, d.r32, d.eps21, d.eps32
        )
    }
}

impl std::error::Error for GciError {}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GciReport {
    pub r21: f64,
    pub r32: f64,
    pub eps21: f64,
    pub eps32: f64,
    pub observed_order_p: f64,
    pub f_extrap: f64,
    pub gci21: f64,
    pub gci32: f64,
    pub error_band: (f64, f64),
    pub asymptotic_ratio: f64,
}

fn ratio_fn(p: f64, r21: f64, r32: f64) -> f64 {
    let rp21 = r21.powf(p);
    let rp32 = r32.powf(p);
    rp21 * (rp32 - 1.0) / (rp21 - 1.0)
}

pub fn compute_three_grid_gci(input: ThreeGridInput) -> Result<GciReport, GciError> {
    let [h1, h2, h3] = input.h;
    let [f1, f2, f3] = input.f;
    let r21 = if h1 > 0.0 { h2 / h1 } else { f64::NAN };
    let r32 = if h2 > 0.0 { h3 / h2 } else { f64::NAN };
    let eps21 = f2 - f1;
    let eps32 = f3 - f2;
    let diag = GciDiagnostics { h: input.h, f: input.f, r21, r32, eps21, eps32 };

    if !input.h.iter().all(|v| v.is_finite() && *v > 0.0) || !input.f.iter().all(|v| v.is_finite()) {
        return Err(GciError::NonFinite(diag));
    }
    if !(r21 > MIN_REFINEMENT_RATIO && r32 > MIN_REFINEMENT_RATIO) {
        return Err(GciError::RatioTooSmall(diag));
    }
    if f1.abs() <= ZERO_REF_TOL || f2.abs() <= ZERO_REF_TOL {
        return Err(GciError::NearZeroReference(diag));
    }
    if eps21 == 0.0 || eps32 == 0.0 {
        return Err(GciError::ZeroDifference(diag));
    }
    if eps32 * eps21 < 0.0 {
        return Err(GciError::Oscillatory(diag));
    }

    let rho = eps32 / eps21;
    let r_limit_0 = r32.ln() / r21.ln();
    if !(rho > r_limit_0) {
        return Err(GciError::Divergent(diag));
    }
    if ratio_fn(P_MAX, r21, r32) < rho {
        return Err(GciError::OrderOutOfBounds(diag));
    }

    let mut lo = 1e-12_f64;
    let mut hi = P_MAX;
    for _ in 0..BISECTION_ITERS {
        let mid = 0.5 * (lo + hi);
        if ratio_fn(mid, r21, r32) < rho {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p = 0.5 * (lo + hi);

    let rp21 = r21.powf(p);
    let rp32 = r32.powf(p);
    let f_extrap = (rp21 * f1 - f2) / (rp21 - 1.0);
    let gci21 = GCI_SAFETY_FACTOR * (eps21 / f1).abs() / (rp21 - 1.0);
    let gci32 = GCI_SAFETY_FACTOR * (eps32 / f2).abs() / (rp32 - 1.0);
    let error_band = (f1 * (1.0 - gci21), f1 * (1.0 + gci21));
    let asymptotic_ratio = gci32 / (rp21 * gci21);

    Ok(GciReport { r21, r32, eps21, eps32, observed_order_p: p, f_extrap, gci21, gci32, error_band, asymptotic_ratio })
}
