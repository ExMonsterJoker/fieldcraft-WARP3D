//! `cargo xtask verify-fea`: fork-only FEA guard, numeric Clippy, and JSON metric grader.
//!
//! Full diagnostic logs and JSONL outputs go to `$CARGO_TARGET_DIR/fea-reports/` (never creating
//! an ad-hoc `target/` folder inside a Windows checkout).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::fea_grader::{self, Tier};
use crate::fea_guard;
use crate::{cargo, root};

const DEFAULT_MANIFEST: &str = "fork/fea_ratchets.json";

/// Numeric Clippy lints enforced as fatal errors on changed `.rs` files via JSON filtering.
///
/// We pass `--no-deps` and `-W` (not `-D`/`-F`) to `cargo clippy` so neither dependency crates
/// (such as `fieldcraft-model`) nor pre-existing findings in an upstream member (`ffs_part9`)
/// abort compilation before `fracture_engine` and `fieldcraft-warp3d` are checked.
/// `filter_clippy_json` promotes warnings for these lints in changed files to fatal errors while
/// suppressing them in untouched files.
const ENFORCED_NUMERIC_CLIPPY_LINTS: &[&str] = &[
    "clippy::lossy_float_literal",
    "clippy::cast_possible_truncation",
    "clippy::cast_precision_loss",
    "clippy::cast_sign_loss",
    "clippy::cast_possible_wrap",
    "clippy::approx_constant",
];

/// Advisory numeric Clippy lints emitted as warnings only (never promoted to fatal errors).
const WARN_NUMERIC_CLIPPY_LINTS: &[&str] = &["clippy::imprecise_flops"];

const NUMERIC_CLIPPY_ARGS: &[&str] = &[
    "-W",
    "clippy::lossy_float_literal",
    "-W",
    "clippy::cast_possible_truncation",
    "-W",
    "clippy::cast_precision_loss",
    "-W",
    "clippy::cast_sign_loss",
    "-W",
    "clippy::cast_possible_wrap",
    "-W",
    "clippy::approx_constant",
    "-W",
    "clippy::imprecise_flops",
];

struct Args {
    tier: Tier,
    base: Option<String>,
    manifest: PathBuf,
    metrics_file: Option<PathBuf>,
    with_guard: bool,
    with_clippy: bool,
    accept_ratchet_update: bool,
    update_ratchets: bool,
}

fn parse_args(root: &Path, rest: &[&str]) -> Result<Args, String> {
    let mut tier = Tier::Fast;
    let mut base = None;
    let mut manifest = root.join(DEFAULT_MANIFEST);
    let mut metrics_file = None;
    let mut with_guard = false;
    let mut with_clippy = false;
    let mut accept_ratchet_update = false;
    let mut update_ratchets = false;

    let mut i = 0usize;
    while i < rest.len() {
        match rest[i] {
            "--fast" => tier = Tier::Fast,
            "--gate" => {
                tier = Tier::Gate;
                with_guard = true;
                with_clippy = true;
            }
            "--with-guard" => with_guard = true,
            "--with-clippy" => with_clippy = true,
            "--accept-ratchet-update" => accept_ratchet_update = true,
            "--update-ratchets" => update_ratchets = true,
            "--base" => {
                i += 1;
                let v = rest.get(i).ok_or("verify-fea: --base requires a revision")?;
                base = Some((*v).to_string());
            }
            "--config" => {
                i += 1;
                let v = rest.get(i).ok_or("verify-fea: --config requires a path")?;
                manifest = PathBuf::from(v);
            }
            "--metrics-file" => {
                i += 1;
                let v = rest.get(i).ok_or("verify-fea: --metrics-file requires a path")?;
                metrics_file = Some(PathBuf::from(v));
            }
            other => return Err(format!("verify-fea: unknown flag `{other}`")),
        }
        i += 1;
    }

    Ok(Args { tier, base, manifest, metrics_file, with_guard, with_clippy, accept_ratchet_update, update_ratchets })
}

pub fn run(rest: &[&str]) -> Result<(), String> {
    let ws_root = root();
    let args = parse_args(&ws_root, rest)?;
    let mut manifest = fea_grader::load_manifest(&args.manifest)?;

    let report_dir = fea_grader::reports_dir(&ws_root);
    std::fs::create_dir_all(&report_dir).map_err(|e| format!("verify-fea: create {}: {e}", report_dir.display()))?;
    let summary_log = report_dir.join("summary.log");

    let override_ok = if args.accept_ratchet_update {
        fea_guard::verify_human_override()?;
        true
    } else {
        false
    };

    let resolved_base = if args.with_guard || args.with_clippy {
        Some(fea_guard::resolve_base_ref(&ws_root, args.base.as_deref(), &manifest.default_base_branch)?)
    } else {
        None
    };

    if args.with_guard
        && let Some(base) = resolved_base.as_deref()
    {
        let violations = fea_guard::run_guard_with_auth(&ws_root, &manifest.guard, base, override_ok)?;
        if !violations.is_empty() {
            let mut log = format!("guard failed against base {base} ({} violation(s)):\n", violations.len());
            for v in &violations {
                log.push_str(&format!("  - {v}\n"));
            }
            let _ = std::fs::write(&summary_log, &log);
            eprint!("{log}");
            return Err(format!("verify-fea guard: {} violation(s) (see {})", violations.len(), summary_log.display()));
        }
        eprintln!("[PASS] guard::anti_gaming_and_ast (base={})", &base[..base.len().min(12)]);
    }

    if args.with_clippy
        && !manifest.numeric_lint_crates.is_empty()
        && let Some(base) = resolved_base.as_deref()
    {
        let changed_rs = fea_guard::collect_changed_rust_paths(&ws_root, base)?;
        run_numeric_clippy(&ws_root, &manifest.numeric_lint_crates, &changed_rs, &report_dir)?;
    }

    let (raw_metrics, process_exit_ok, report_source) = if let Some(metrics_path) = &args.metrics_file {
        let raw = std::fs::read_to_string(metrics_path).map_err(|e| format!("verify-fea: read {}: {e}", metrics_path.display()))?;
        (raw, true, metrics_path.clone())
    } else if args.update_ratchets {
        return Err("verify-fea: --update-ratchets requires --metrics-file or a runnable metric source".to_string());
    } else {
        let (raw, ok, log_path) = run_fast_invariants(&report_dir)?;
        (raw, ok, log_path)
    };

    let records = fea_grader::parse_metrics(&raw_metrics)?;
    if args.update_ratchets {
        let changes = fea_grader::update_ratchets_monotonic(&mut manifest, &records, override_ok)?;
        if !changes.is_empty() {
            let encoded = serde_json::to_string_pretty(&manifest).map_err(|e| format!("verify-fea: encode manifest: {e}"))?;
            std::fs::write(&args.manifest, format!("{encoded}\n")).map_err(|e| format!("verify-fea: write manifest: {e}"))?;
            for c in &changes {
                println!("ratchet updated: {c}");
            }
        }
        return Ok(());
    }

    let outcome = fea_grader::grade(&manifest, args.tier, &records, process_exit_ok);
    let label = match args.tier {
        Tier::Fast => "--fast",
        Tier::Gate => "--gate",
    };
    let summary = fea_grader::format_summary(label, &outcome, &report_source);
    let _ = std::fs::write(&summary_log, &summary);
    print!("{summary}");
    if outcome.failures > 0 {
        return Err(format!("verify-fea grader: {} check(s) failed (see {})", outcome.failures, summary_log.display()));
    }

    Ok(())
}

/// Execute the fast `FEA_METRIC` test binary under `--profile ci` with `--test-threads=1` and
/// write full stdout/stderr to `$CARGO_TARGET_DIR/fea-reports/fea_fast_invariants.jsonl`.
fn run_fast_invariants(report_dir: &Path) -> Result<(String, bool, PathBuf), String> {
    let mut cmd = cargo();
    cmd.args(["test", "--profile", "ci", "-p", "fracture_engine", "--test", "fea_fast_invariants", "--", "--test-threads=1", "--nocapture"]);
    let out = cmd.output().map_err(|e| format!("verify-fea: spawn fea_fast_invariants: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr);
    let log_path = report_dir.join("fea_fast_invariants.jsonl");
    let combined = format!("{stdout}{stderr}");
    let _ = std::fs::write(&log_path, &combined);
    Ok((stdout, out.status.success(), log_path))
}

fn normalize_repo_rel(root: &Path, raw: &str) -> String {
    let norm = raw.replace('\\', "/");
    let root_norm = root.to_string_lossy().replace('\\', "/");
    let stripped = norm.strip_prefix(root_norm.trim_end_matches('/')).map(|s| s.trim_start_matches('/')).unwrap_or(norm.as_str());
    stripped.trim_start_matches("./").to_string()
}

/// Filter Clippy `--message-format=json` output to diagnostics affecting `changed_rs`:
/// - `error` entries for `ENFORCED_NUMERIC_CLIPPY_LINTS` / `WARN_NUMERIC_CLIPPY_LINTS` in untouched
///   files are suppressed; all other errors (including real compiler errors anywhere) are fatal.
/// - `warning` entries for `ENFORCED_NUMERIC_CLIPPY_LINTS` are promoted to fatal on `changed_rs`
///   and counted as suppressed on untouched files.
///
/// Returns `(fatal_messages, suppressed_preexisting_count)`.
pub fn filter_clippy_json(root: &Path, stdout: &str, changed_rs: &BTreeSet<String>) -> (Vec<String>, usize) {
    let mut fatal = Vec::new();
    let mut suppressed = 0usize;
    for line in stdout.lines() {
        let Ok(val) = serde_json::from_str::<Value>(line) else { continue };
        if val.get("reason").and_then(Value::as_str) != Some("compiler-message") {
            continue;
        }
        let Some(msg) = val.get("message") else { continue };
        let level = msg.get("level").and_then(Value::as_str).unwrap_or("");
        let code = msg.get("code").and_then(|c| c.get("code")).and_then(Value::as_str).unwrap_or("");
        let is_enforced_numeric = ENFORCED_NUMERIC_CLIPPY_LINTS.contains(&code);
        let is_warn_numeric = WARN_NUMERIC_CLIPPY_LINTS.contains(&code);
        if level != "error" && !(level == "warning" && is_enforced_numeric) {
            continue;
        }
        let spans = msg.get("spans").and_then(Value::as_array);
        let primary_files: Vec<String> = spans
            .into_iter()
            .flatten()
            .filter(|s| s.get("is_primary").and_then(Value::as_bool).unwrap_or(false))
            .filter_map(|s| s.get("file_name").and_then(Value::as_str))
            .map(|f| normalize_repo_rel(root, f))
            .collect();
        let hits_changed = primary_files.iter().any(|f| changed_rs.contains(f));
        if (is_enforced_numeric || is_warn_numeric) && !primary_files.is_empty() && !hits_changed {
            suppressed += 1;
            continue;
        }
        if level == "warning" && !hits_changed {
            continue;
        }
        let text = msg.get("rendered").and_then(Value::as_str).or_else(|| msg.get("message").and_then(Value::as_str)).unwrap_or(code);
        fatal.push(text.trim().to_string());
    }
    (fatal, suppressed)
}

fn clippy_build_finished_ok(stdout: &str) -> bool {
    stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .any(|val| val.get("reason").and_then(Value::as_str) == Some("build-finished") && val.get("success").and_then(Value::as_bool) == Some(true))
}

fn run_numeric_clippy(ws_root: &Path, crates: &[String], changed_rs: &BTreeSet<String>, report_dir: &Path) -> Result<(), String> {
    let mut cmd = cargo();
    cmd.args(["clippy", "--profile", "ci", "--lib", "--no-deps", "--message-format=json"]);
    for c in crates {
        cmd.args(["-p", c]);
    }
    cmd.arg("--").args(NUMERIC_CLIPPY_ARGS);
    let out = cmd.output().map_err(|e| format!("verify-fea: spawn clippy: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let (fatal, suppressed) = filter_clippy_json(ws_root, &stdout, changed_rs);
    let finished_ok = clippy_build_finished_ok(&stdout);

    let log_path = report_dir.join("numeric-clippy.log");
    let mut log = format!(
        "changed_rs={} suppressed_preexisting={} fatal={} status={} finished_ok={}\n--- fatal ---\n{}\n--- stderr ---\n{}\n",
        changed_rs.len(),
        suppressed,
        fatal.len(),
        out.status,
        finished_ok,
        fatal.join("\n\n"),
        stderr
    );
    if log.len() > 2 * 1024 * 1024 {
        log.truncate(2 * 1024 * 1024);
    }
    let _ = std::fs::write(&log_path, &log);

    if !fatal.is_empty() {
        return Err(format!("verify-fea: numeric clippy failed with {} error(s) in changed/fatal code (see {})", fatal.len(), log_path.display()));
    }
    if !out.status.success() || !finished_ok {
        return Err(format!(
            "verify-fea: clippy did not finish cleanly (status={}, finished_ok={}; see {})",
            out.status,
            finished_ok,
            log_path.display()
        ));
    }
    eprintln!("[PASS] lint::numeric_casts ({} crate(s), {} changed .rs, {} pre-existing suppressed)", crates.len(), changed_rs.len(), suppressed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_clippy_json_suppresses_untouched_numeric_lint_but_keeps_changed_and_real_errors() {
        let root = Path::new("/repo");
        let changed = BTreeSet::from(["crates/fracture_engine/src/domain/face_j.rs".to_string()]);
        let untouched_err = r#"{"reason":"compiler-message","message":{"level":"error","code":{"code":"clippy::cast_precision_loss"},"message":"loss","spans":[{"file_name":"crates\\ffs_part9\\src\\fad\\mod.rs","is_primary":true}]}}"#;
        let untouched_warn = r#"{"reason":"compiler-message","message":{"level":"warning","code":{"code":"clippy::cast_possible_truncation"},"message":"trunc","spans":[{"file_name":"crates/ffs_part9/src/fad/mod.rs","is_primary":true}]}}"#;
        let changed_err = r#"{"reason":"compiler-message","message":{"level":"error","code":{"code":"clippy::cast_precision_loss"},"message":"changed loss","rendered":"changed loss","spans":[{"file_name":"/repo/crates/fracture_engine/src/domain/face_j.rs","is_primary":true}]}}"#;
        let changed_warn = r#"{"reason":"compiler-message","message":{"level":"warning","code":{"code":"clippy::cast_sign_loss"},"message":"changed sign","rendered":"changed sign","spans":[{"file_name":"/repo/crates/fracture_engine/src/domain/face_j.rs","is_primary":true}]}}"#;
        let changed_advisory = r#"{"reason":"compiler-message","message":{"level":"warning","code":{"code":"clippy::imprecise_flops"},"message":"flop","rendered":"flop","spans":[{"file_name":"/repo/crates/fracture_engine/src/domain/face_j.rs","is_primary":true}]}}"#;
        let compile_err = r#"{"reason":"compiler-message","message":{"level":"error","code":{"code":"E0308"},"message":"mismatched types","rendered":"mismatched types","spans":[{"file_name":"crates/ffs_part9/src/fad/mod.rs","is_primary":true}]}}"#;
        let stdout = format!("{untouched_err}\n{untouched_warn}\n{changed_err}\n{changed_warn}\n{changed_advisory}\n{compile_err}\n");
        let (fatal, suppressed) = filter_clippy_json(root, &stdout, &changed);
        assert_eq!(suppressed, 2);
        assert_eq!(fatal.len(), 3);
        assert!(fatal.iter().any(|m| m.contains("changed loss")));
        assert!(fatal.iter().any(|m| m.contains("changed sign")));
        assert!(fatal.iter().any(|m| m.contains("mismatched types")));
        assert!(!fatal.iter().any(|m| m.contains("flop")));
    }

    #[test]
    fn clippy_build_finished_ok_requires_explicit_success() {
        assert!(!clippy_build_finished_ok(""));
        assert!(!clippy_build_finished_ok(r#"{"reason":"build-finished","success":false}"#));
        assert!(clippy_build_finished_ok(r#"{"reason":"build-finished","success":true}"#));
    }
}
