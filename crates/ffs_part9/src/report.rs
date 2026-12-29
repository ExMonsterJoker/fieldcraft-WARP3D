//! Report, diagnostic, and error types for API 579-1 / ASME FFS-1 Part 9 assessments.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

use crate::fad::FadSummary;
use crate::profile::{EvaluatedStep, SpreadStatus, StationProfile, StepStationPoint};

pub const MAX_DIAGNOSTICS: usize = 100;
pub const MAX_SAMPLE_IDS: usize = 10;

/// Diagnostic severity shared across Part 9 evaluation and pre-flight validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    /// Blocks export or execution.
    Error,
    /// Non-blocking condition users should review.
    Warning,
    /// Informational provenance or clamping notice.
    Info,
}

/// Structured error returned by [`crate::evaluate`] so callers can attribute parameter failures
/// directly to exact form/request field paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfsError {
    pub path: Option<&'static str>,
    pub message: String,
}

impl FfsError {
    pub fn param(path: &'static str, message: impl Into<String>) -> Self {
        Self { path: Some(path), message: message.into() }
    }

    pub fn other(message: impl Into<String>) -> Self {
        Self { path: None, message: message.into() }
    }
}

impl std::fmt::Display for FfsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for FfsError {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FfsDiagnostic {
    pub severity: DiagnosticSeverity,
    pub code: Cow<'static, str>,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FfsMaterialDefaults {
    pub young: Option<f64>,
    pub poisson: Option<f64>,
    pub sigma_ys: Option<f64>,
    pub has_plasticity: bool,
    pub option2_supported: bool,
    pub material_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FfsReport {
    pub step: String,
    pub active_warp_step: usize,
    pub active_frame: Option<usize>,
    pub active_load_factor: f64,
    pub is_nonlinear: bool,
    pub defaults: FfsMaterialDefaults,
    pub active_profiles: Vec<StationProfile>,
    #[serde(default)]
    pub max_ring_spread: Option<f64>,
    pub worst_spread_status: SpreadStatus,
    pub fad: Option<FadSummary>,
    pub diagnostics: Vec<FfsDiagnostic>,
    #[serde(default)]
    pub step_history: Vec<StepStationPoint>,
    #[serde(default)]
    pub evaluated_steps: Vec<EvaluatedStep>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_history_domain_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step1_is_elastic: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned_steps: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_steps: Option<usize>,
}

pub(crate) fn push_diag(diags: &mut Vec<FfsDiagnostic>, severity: DiagnosticSeverity, code: &'static str, message: impl Into<String>) {
    diags.push(FfsDiagnostic { severity, code: Cow::Borrowed(code), message: message.into() });
}

/// Deduplicate diagnostics by `(severity, code)` (keeping first message), sort stably by
/// `Error < Warning < Info`, and cap at [`MAX_DIAGNOSTICS`] with `ffs.diagnostics_truncated`.
pub fn finalize_diagnostics(diags: &mut Vec<FfsDiagnostic>) {
    let mut seen: std::collections::BTreeSet<(DiagnosticSeverity, String)> = std::collections::BTreeSet::new();
    diags.retain(|d| seen.insert((d.severity, d.code.as_ref().to_string())));
    diags.sort_by_key(|d| d.severity);
    if diags.len() > MAX_DIAGNOSTICS {
        diags.truncate(MAX_DIAGNOSTICS - 1);
        diags.push(FfsDiagnostic {
            severity: DiagnosticSeverity::Info,
            code: Cow::Borrowed("ffs.diagnostics_truncated"),
            message: format!("diagnostic list truncated to {MAX_DIAGNOSTICS} entries"),
        });
    }
}

pub(crate) fn sample_ids(ids: &[String]) -> String {
    sample_ids_with_extra(ids, 0)
}

pub(crate) fn sample_ids_with_extra(ids: &[String], extra: usize) -> String {
    let shown: Vec<&str> = ids.iter().take(MAX_SAMPLE_IDS).map(String::as_str).collect();
    let total_more = ids.len().saturating_sub(shown.len()).saturating_add(extra);
    match total_more {
        0 => shown.join(", "),
        more => format!("{}, and {more} more", shown.join(", ")),
    }
}
