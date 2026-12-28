//! Strict JSON metric parser, ratchet grader, and `< 2 KB` summary formatter (fork-only).
//!
//! Enforces F-06 guarantees:
//! - `#[serde(deny_unknown_fields)]` on every manifest and emitted metric struct.
//! - Exact `FEA_METRIC ` line parsing with malformed JSON rejection.
//! - Duplicate metric `id` rejection.
//! - `is_finite()` check on every emitted numeric metric.
//! - Non-zero test process exit code rejection (even if metrics printed before failure/panic).
//! - Required ID completeness check for the active tier (`fast` vs `gate`).
//! - `effective_limit` precedence (`min(ratchet, tol)` for `lte`/`lt`; `max(ratchet, tol)` for `gte`/`gt`).
//! - `final_rel_residual` paired with `pcg_iters` and `baseline_nnz` for `max_nnz_growth_pct`.
//! - Monotonic-only `--update-ratchets` (refuses loosening without authorized human override).
//! - Full report output under `$CARGO_TARGET_DIR/fea-reports/` (never creating repo-local `target/`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::fea_guard::GuardConfig;

/// Prefix marking structured metric JSON lines in test stdout/JSONL files.
pub const METRIC_PREFIX: &str = "FEA_METRIC ";

/// Hard byte cap for the compact summary written to stdout.
pub const MAX_SUMMARY_BYTES: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Fast,
    Gate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Op {
    Lte,
    Lt,
    Gte,
    Gt,
    Eq,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExtraCheck {
    pub metric: String,
    pub op: Op,
    #[serde(default)]
    pub tol: Option<f64>,
    #[serde(default)]
    pub ratchet: Option<f64>,
    #[serde(default)]
    pub expected: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ConditioningSpec {
    #[serde(default)]
    pub max_pcg_iters: Option<f64>,
    #[serde(default)]
    pub max_final_rel_residual: Option<f64>,
    #[serde(default)]
    pub baseline_nnz: Option<f64>,
    #[serde(default)]
    pub max_nnz_growth_pct: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CheckSpec {
    pub id: String,
    pub tier: Tier,
    pub metric: String,
    pub op: Op,
    #[serde(default)]
    pub tol: Option<f64>,
    #[serde(default)]
    pub ratchet: Option<f64>,
    #[serde(default)]
    pub expected: Option<f64>,
    #[serde(default)]
    pub extra_checks: Vec<ExtraCheck>,
    #[serde(default)]
    pub conditioning: Option<ConditioningSpec>,
    #[serde(default)]
    pub provenance: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema_version: u32,
    pub default_base_branch: String,
    pub guard: GuardConfig,
    #[serde(default)]
    pub numeric_lint_crates: Vec<String>,
    pub checks: Vec<CheckSpec>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MetricRecord {
    pub id: String,
    pub metrics: BTreeMap<String, f64>,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GradeLine {
    pub id: String,
    pub passed: bool,
    pub summary: String,
}

#[derive(Debug, Clone)]
pub struct GradeOutcome {
    pub lines: Vec<GradeLine>,
    pub failures: usize,
}

/// Resolve the report directory: always prefer `$CARGO_TARGET_DIR/fea-reports/`.
pub fn reports_dir(root: &Path) -> PathBuf {
    if let Ok(target) = std::env::var("CARGO_TARGET_DIR")
        && !target.trim().is_empty()
    {
        return PathBuf::from(target.trim()).join("fea-reports");
    }
    root.join("target").join("fea-reports")
}

/// Load and validate the strict JSON manifest (`deny_unknown_fields`).
pub fn load_manifest(path: &Path) -> Result<Manifest, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("grader: read {}: {e}", path.display()))?;
    let manifest: Manifest = serde_json::from_str(&text).map_err(|e| format!("grader: invalid manifest {}: {e}", path.display()))?;
    let mut ids = BTreeSet::new();
    for check in &manifest.checks {
        if !ids.insert(check.id.as_str()) {
            return Err(format!("grader: duplicate check id `{}` in {}", check.id, path.display()));
        }
        if let Some(cond) = &check.conditioning {
            if cond.max_pcg_iters.is_some() && cond.max_final_rel_residual.is_none() {
                return Err(format!("grader: `{}` sets max_pcg_iters without max_final_rel_residual", check.id));
            }
            if cond.max_nnz_growth_pct.is_some() && !cond.baseline_nnz.is_some_and(|b| b.is_finite() && b > 0.0) {
                return Err(format!("grader: `{}` sets max_nnz_growth_pct without positive baseline_nnz", check.id));
            }
        }
    }
    Ok(manifest)
}

/// Parse all `FEA_METRIC ` lines from test output. Rejects malformed JSON, duplicate IDs,
/// and non-finite numeric values.
pub fn parse_metrics(output: &str) -> Result<BTreeMap<String, MetricRecord>, String> {
    let mut records = BTreeMap::new();
    for (idx, raw) in output.lines().enumerate() {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        let Some(json) = line.strip_prefix(METRIC_PREFIX) else {
            continue;
        };
        let rec: MetricRecord =
            serde_json::from_str(json).map_err(|e| format!("grader: malformed {METRIC_PREFIX}JSON at line {}: {e}", idx + 1))?;
        for (k, &v) in &rec.metrics {
            if !v.is_finite() {
                return Err(format!("grader: non-finite metric `{k}={v}` in `{}` at line {}", rec.id, idx + 1));
            }
        }
        if records.contains_key(&rec.id) {
            return Err(format!("grader: duplicate {METRIC_PREFIX}id `{}` at line {}", rec.id, idx + 1));
        }
        records.insert(rec.id.clone(), rec);
    }
    Ok(records)
}

/// Grade parsed metrics against `manifest` for `active_tier`, requiring `process_exit_ok == true`.
pub fn grade(manifest: &Manifest, active_tier: Tier, records: &BTreeMap<String, MetricRecord>, process_exit_ok: bool) -> GradeOutcome {
    let mut lines = Vec::new();
    let mut failures = 0usize;

    if !process_exit_ok {
        failures += 1;
        lines.push(GradeLine {
            id: "runner::process_exit".to_string(),
            passed: false,
            summary: "test process exited non-zero (fail-closed even if FEA_METRIC lines were emitted)".to_string(),
        });
    }

    for spec in &manifest.checks {
        if active_tier == Tier::Fast && spec.tier == Tier::Gate {
            continue;
        }
        let Some(rec) = records.get(&spec.id) else {
            failures += 1;
            lines.push(GradeLine { id: spec.id.clone(), passed: false, summary: "missing required FEA_METRIC line".to_string() });
            continue;
        };

        let mut errs = Vec::new();
        let mut primary_msg = String::new();
        match rec.metrics.get(&spec.metric).copied() {
            None => errs.push(format!("missing metric `{}`", spec.metric)),
            Some(val) => match evaluate_limit(spec.op, val, spec.ratchet, spec.tol, spec.expected) {
                Ok(desc) => primary_msg = format!("{}={val:.3e} ({desc})", spec.metric),
                Err(msg) => errs.push(format!("{}: {msg}", spec.metric)),
            },
        }

        for extra in &spec.extra_checks {
            match rec.metrics.get(&extra.metric).copied() {
                None => errs.push(format!("missing extra metric `{}`", extra.metric)),
                Some(val) => {
                    if let Err(msg) = evaluate_limit(extra.op, val, extra.ratchet, extra.tol, extra.expected) {
                        errs.push(format!("{}: {msg}", extra.metric));
                    }
                }
            }
        }

        if let Some(cond) = &spec.conditioning {
            if let Some(max_iters) = cond.max_pcg_iters {
                match rec.metrics.get("pcg_iters").copied() {
                    None => errs.push("missing conditioning metric `pcg_iters`".to_string()),
                    Some(iters) if iters > max_iters => {
                        errs.push(format!("pcg_iters={iters:.0} > max={max_iters:.0}"));
                    }
                    Some(_) => {}
                }
                match (rec.metrics.get("final_rel_residual").copied(), cond.max_final_rel_residual) {
                    (None, Some(_)) => errs.push("missing conditioning metric `final_rel_residual` (required with pcg_iters)".to_string()),
                    (Some(res), Some(max_res)) if res > max_res => {
                        errs.push(format!("final_rel_residual={res:.3e} > max={max_res:.3e}"));
                    }
                    _ => {}
                }
            }
            if let (Some(max_growth), Some(baseline)) = (cond.max_nnz_growth_pct, cond.baseline_nnz) {
                let growth_pct = if let Some(nnz) = rec.metrics.get("nnz").copied() {
                    Some(100.0 * (nnz - baseline) / baseline)
                } else {
                    rec.metrics.get("nnz_growth_pct").copied()
                };
                match growth_pct {
                    None => errs.push("missing conditioning metric `nnz` or `nnz_growth_pct`".to_string()),
                    Some(pct) if pct > max_growth => {
                        errs.push(format!("nnz_growth_pct={pct:.2}% > max={max_growth:.2}%"));
                    }
                    Some(_) => {}
                }
            }
        }

        if errs.is_empty() {
            lines.push(GradeLine { id: spec.id.clone(), passed: true, summary: format!("{primary_msg} ({}ms)", rec.duration_ms) });
        } else {
            failures += 1;
            lines.push(GradeLine { id: spec.id.clone(), passed: false, summary: errs.join("; ") });
        }
    }

    GradeOutcome { lines, failures }
}

/// Compute the effective limit (`min` for upper bounds, `max` for lower bounds) and check `val`.
pub fn evaluate_limit(op: Op, val: f64, ratchet: Option<f64>, tol: Option<f64>, expected: Option<f64>) -> Result<String, String> {
    if !val.is_finite() {
        return Err(format!("non-finite value {val}"));
    }
    match op {
        Op::Lte | Op::Lt => {
            let limit = match (ratchet, tol) {
                (Some(r), Some(t)) => r.min(t),
                (Some(r), None) => r,
                (None, Some(t)) => t,
                (None, None) => return Err("check has no ratchet or tol".to_string()),
            };
            let ok = if op == Op::Lte { val <= limit } else { val < limit };
            if ok {
                Ok(format!("limit={limit:.3e}"))
            } else {
                Err(format!("{val:.3e} exceeds limit {limit:.3e}"))
            }
        }
        Op::Gte | Op::Gt => {
            let limit = match (ratchet, tol) {
                (Some(r), Some(t)) => r.max(t),
                (Some(r), None) => r,
                (None, Some(t)) => t,
                (None, None) => return Err("check has no ratchet or tol".to_string()),
            };
            let ok = if op == Op::Gte { val >= limit } else { val > limit };
            if ok {
                Ok(format!("limit={limit:.3e}"))
            } else {
                Err(format!("{val:.3e} below limit {limit:.3e}"))
            }
        }
        Op::Eq => {
            let exp = expected.ok_or_else(|| "eq check missing `expected`".to_string())?;
            let eps = tol.unwrap_or(0.0);
            if (val - exp).abs() <= eps {
                Ok(format!("expected={exp:.3e}"))
            } else {
                Err(format!("{val:.3e} != {exp:.3e} (tol={eps:.3e})"))
            }
        }
    }
}

/// Apply monotonic ratchet tightening from `records` onto `manifest`.
///
/// Refuses loosening any existing ratchet unless `allow_loosening == true`.
pub fn update_ratchets_monotonic(
    manifest: &mut Manifest,
    records: &BTreeMap<String, MetricRecord>,
    allow_loosening: bool,
) -> Result<Vec<String>, String> {
    let mut changes = Vec::new();
    for spec in &mut manifest.checks {
        let Some(rec) = records.get(&spec.id) else { continue };
        let Some(&val) = rec.metrics.get(&spec.metric) else { continue };
        let Some(old) = spec.ratchet else { continue };
        if !val.is_finite() {
            return Err(format!("grader: refusing non-finite ratchet update for `{}`: {val}", spec.id));
        }
        let tighter = match spec.op {
            Op::Lte | Op::Lt => val < old,
            Op::Gte | Op::Gt => val > old,
            Op::Eq => continue,
        };
        let looser = match spec.op {
            Op::Lte | Op::Lt => val > old,
            Op::Gte | Op::Gt => val < old,
            Op::Eq => false,
        };
        if looser && !allow_loosening {
            return Err(format!(
                "grader: refusing non-monotonic ratchet loosening for `{}` ({old:.3e} -> {val:.3e}); pass --accept-ratchet-update with human authorization",
                spec.id
            ));
        }
        if tighter || (looser && allow_loosening) {
            spec.ratchet = Some(val);
            changes.push(format!("{}: {old:.3e} -> {val:.3e}", spec.id));
        }
    }
    Ok(changes)
}

/// Format a compact summary strictly under `MAX_SUMMARY_BYTES`.
pub fn format_summary(label: &str, outcome: &GradeOutcome, report_path: &Path) -> String {
    let mut out = format!("=== FEA VERIFICATION SUMMARY ({label}) ===\n");
    for line in &outcome.lines {
        let tag = if line.passed { "PASS" } else { "FAIL" };
        let entry = format!("[{tag}] {:<38} {}\n", line.id, line.summary);
        if out.len() + entry.len() + 128 > MAX_SUMMARY_BYTES {
            out.push_str(&format!("... (truncated; full log: {})\n", report_path.display()));
            return out;
        }
        out.push_str(&entry);
    }
    let footer = format!("failures={} report={}\n", outcome.failures, report_path.display());
    if out.len() + footer.len() <= MAX_SUMMARY_BYTES {
        out.push_str(&footer);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest() -> Manifest {
        Manifest {
            schema_version: 1,
            default_base_branch: "warp3d/develop".into(),
            guard: GuardConfig { protected_paths: vec![], no_modify_existing_paths: vec![], ratchet_override_allowed_paths: vec![] },
            numeric_lint_crates: vec![],
            checks: vec![CheckSpec {
                id: "inv::j_ring_spread".into(),
                tier: Tier::Fast,
                metric: "ring_spread_pct".into(),
                op: Op::Lte,
                tol: Some(1.0),
                ratchet: Some(0.35),
                expected: None,
                extra_checks: vec![],
                conditioning: Some(ConditioningSpec {
                    max_pcg_iters: Some(160.0),
                    max_final_rel_residual: Some(1.0e-8),
                    baseline_nnz: Some(1000.0),
                    max_nnz_growth_pct: Some(5.0),
                }),
                provenance: None,
                note: None,
            }],
        }
    }

    #[test]
    fn missing_metric_line_fails_closed() {
        let m = sample_manifest();
        let records = BTreeMap::new();
        let outcome = grade(&m, Tier::Gate, &records, true);
        assert_eq!(outcome.failures, 1);
        assert!(outcome.lines[0].summary.contains("missing required FEA_METRIC"));
    }

    #[test]
    fn nonzero_exit_fails_closed_even_with_passing_metrics() {
        let m = sample_manifest();
        let raw = r#"FEA_METRIC {"id":"inv::j_ring_spread","metrics":{"ring_spread_pct":0.10,"pcg_iters":120,"final_rel_residual":1e-10,"nnz":1000},"duration_ms":10}"#;
        let records = parse_metrics(raw).unwrap();
        let outcome = grade(&m, Tier::Gate, &records, false);
        assert_eq!(outcome.failures, 1);
        assert_eq!(outcome.lines[0].id, "runner::process_exit");
    }

    #[test]
    fn rejects_duplicate_id_and_non_finite_values() {
        let dup = r#"FEA_METRIC {"id":"a","metrics":{"x":1.0},"duration_ms":1}
FEA_METRIC {"id":"a","metrics":{"x":2.0},"duration_ms":1}"#;
        assert!(parse_metrics(dup).unwrap_err().contains("duplicate"));

        let bad_json = r#"FEA_METRIC {"id":"a","metrics":{"x":NaN},"duration_ms":1}"#;
        assert!(parse_metrics(bad_json).is_err());

        let inf = r#"FEA_METRIC {"id":"a","metrics":{"x":1e400},"duration_ms":1}"#;
        assert!(parse_metrics(inf).is_err());
    }

    #[test]
    fn pcg_iters_requires_final_rel_residual_and_effective_limit_takes_tighter() {
        let m = sample_manifest();
        // Passes tol=1.0 but exceeds ratchet=0.35, and omits final_rel_residual.
        let raw = r#"FEA_METRIC {"id":"inv::j_ring_spread","metrics":{"ring_spread_pct":0.50,"pcg_iters":100,"nnz":1000},"duration_ms":10}"#;
        let records = parse_metrics(raw).unwrap();
        let outcome = grade(&m, Tier::Gate, &records, true);
        assert_eq!(outcome.failures, 1);
        assert!(outcome.lines[0].summary.contains("0.35") || outcome.lines[0].summary.contains("3.500e-1"));
        assert!(outcome.lines[0].summary.contains("final_rel_residual"));
    }

    #[test]
    fn update_ratchets_enforces_monotonic_tightening() {
        let mut m = sample_manifest();
        let loose = parse_metrics(r#"FEA_METRIC {"id":"inv::j_ring_spread","metrics":{"ring_spread_pct":0.50},"duration_ms":1}"#).unwrap();
        assert!(update_ratchets_monotonic(&mut m, &loose, false).is_err());
        let tight = parse_metrics(r#"FEA_METRIC {"id":"inv::j_ring_spread","metrics":{"ring_spread_pct":0.20},"duration_ms":1}"#).unwrap();
        let changes = update_ratchets_monotonic(&mut m, &tight, false).unwrap();
        assert_eq!(changes.len(), 1);
        assert_eq!(m.checks[0].ratchet, Some(0.20));
    }

    #[test]
    fn deny_unknown_fields_rejects_typos() {
        let bad = r#"{"id":"a","metrics":{"x":1.0},"duration_ms":1,"extra":true}"#;
        assert!(serde_json::from_str::<MetricRecord>(bad).is_err());
    }
}
