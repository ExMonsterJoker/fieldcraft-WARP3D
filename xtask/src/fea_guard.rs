//! Anti-gaming diff and AST guard for `cargo xtask verify-fea` (fork-only).
//!
//! Enforces:
//! - Fail-closed base revision resolution (never falls back to `HEAD~1`).
//! - Rename-aware diff (`git diff --name-status -M -z`) checking both old and new paths.
//! - Untracked file enumeration (`git ls-files --others --exclude-standard -z`).
//! - Protected governance paths and `no_modify_existing_paths`.
//! - `syn` AST attribute inspection on changed and untracked `.rs` files (catching multiline
//!   and obfuscated `#[ignore]`, `#[cfg_attr(all(), ignore)]`, `#[cfg(any())]`, `#[cfg(false)]`,
//!   `#[cfg(not(all()))]`, and diff-scoped numeric-lint `#[allow]`/`#[expect]`). Newly added
//!   `#[test]` functions may carry `#[ignore = "heavy: ..."]` (never bare, non-`heavy:`, or
//!   added to existing tests).
//! - Diff-scoped `shortcut:` / `ponytail:` comment detection (outside string literals).
//! - Hardened human-override check (`--accept-ratchet-update`) requiring either an interactive TTY
//!   confirmation or `GITHUB_ACTIONS == "true"` with `FEA_CI_RATCHET_APPROVED == "1"`.

use std::collections::BTreeSet;
use std::io::{IsTerminal, Write};
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use syn::punctuated::Punctuated;
use syn::visit::{self, Visit};
use syn::{Attribute, Expr, ExprLit, Lit, Meta, Token};

/// Exact typed confirmation required for interactive local ratchet overrides.
pub const TTY_CONFIRMATION_PHRASE: &str = "I APPROVE RATCHET UPDATE";

/// Numeric Clippy lints whose inline suppression (`#[allow]` / `#[expect]`) is blocked on
/// newly added lines. Non-numeric allows such as `#[allow(deprecated)]` or
/// `#[allow(clippy::too_many_arguments)]` are intentionally NOT listed here.
const BLOCKED_NUMERIC_LINTS: &[&str] = &[
    "clippy::cast_possible_truncation",
    "clippy::cast_precision_loss",
    "clippy::cast_sign_loss",
    "clippy::cast_possible_wrap",
    "clippy::lossy_float_literal",
    "clippy::approx_constant",
    "clippy::imprecise_flops",
];

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GuardConfig {
    pub protected_paths: Vec<String>,
    pub no_modify_existing_paths: Vec<String>,
    #[serde(default)]
    pub ratchet_override_allowed_paths: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChangeKind {
    Added,
    Modified,
    Deleted,
    TypeChanged,
    Renamed { old_path: String },
    Copied { old_path: String },
    Untracked,
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChangedEntry {
    pub kind: ChangeKind,
    pub path: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardViolation {
    pub rule: &'static str,
    pub path: String,
    pub line: Option<usize>,
    pub detail: String,
}

impl std::fmt::Display for GuardViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.line {
            Some(line) => write!(f, "[{}] {}:{}: {}", self.rule, self.path, line, self.detail),
            None => write!(f, "[{}] {}: {}", self.rule, self.path, self.detail),
        }
    }
}

/// Resolve the comparison base commit. Fails loudly if no valid base ref is available.
pub fn resolve_base_ref(root: &Path, explicit_base: Option<&str>, default_base_branch: &str) -> Result<String, String> {
    if let Some(base) = explicit_base {
        let rev = git_stdout(root, &["rev-parse", "--verify", &format!("{base}^{{commit}}")])?;
        return Ok(rev.trim().to_string());
    }
    if let Ok(pr_base) = std::env::var("GITHUB_BASE_REF")
        && !pr_base.trim().is_empty()
    {
        let remote = format!("origin/{}", pr_base.trim());
        return merge_base(root, &remote);
    }
    let origin_default = format!("origin/{default_base_branch}");
    if git_ok(root, &["rev-parse", "--verify", &format!("{origin_default}^{{commit}}")]) {
        return merge_base(root, &origin_default);
    }
    Err(format!(
        "guard: cannot resolve base ref: neither --base nor GITHUB_BASE_REF was set and `{origin_default}` does not exist (refusing to fall back to HEAD~1)"
    ))
}

fn merge_base(root: &Path, target: &str) -> Result<String, String> {
    let out = git_stdout(root, &["merge-base", "HEAD", target])?;
    let sha = out.trim();
    if sha.is_empty() {
        return Err(format!("guard: `git merge-base HEAD {target}` returned empty output"));
    }
    Ok(sha.to_string())
}

/// Return all added, modified, renamed (new path), or untracked `.rs` paths relative to `root`,
/// normalized with forward slashes.
pub fn collect_changed_rust_paths(root: &Path, base: &str) -> Result<BTreeSet<String>, String> {
    let mut paths = BTreeSet::new();
    for entry in collect_diff_entries(root, base)? {
        if !matches!(entry.kind, ChangeKind::Deleted) && entry.path.ends_with(".rs") {
            paths.insert(normalize_path(&entry.path));
        }
    }
    for path in collect_untracked_paths(root)? {
        if path.ends_with(".rs") {
            paths.insert(normalize_path(&path));
        }
    }
    Ok(paths)
}

/// Run all guard checks with pre-verified `override_ok` authorization.
pub fn run_guard_with_auth(root: &Path, config: &GuardConfig, base: &str, override_ok: bool) -> Result<Vec<GuardViolation>, String> {
    let mut entries = collect_diff_entries(root, base)?;
    let untracked = collect_untracked_paths(root)?;
    for path in untracked {
        entries.push(ChangedEntry { kind: ChangeKind::Untracked, path });
    }

    let mut violations = check_paths(config, &entries, override_ok);

    for entry in &entries {
        if !entry.path.ends_with(".rs") {
            continue;
        }
        match entry.kind {
            ChangeKind::Deleted => continue,
            ChangeKind::Untracked | ChangeKind::Added => {
                let full = root.join(&entry.path);
                if !full.is_file() {
                    continue;
                }
                let src = std::fs::read_to_string(&full).map_err(|e| format!("guard: read {}: {e}", entry.path))?;
                violations.extend(scan_rust_source(&entry.path, &src, None));
            }
            ChangeKind::Modified | ChangeKind::TypeChanged | ChangeKind::Renamed { .. } | ChangeKind::Copied { .. } | ChangeKind::Other(_) => {
                let full = root.join(&entry.path);
                if !full.is_file() {
                    continue;
                }
                let diff = git_stdout(root, &["diff", "-U0", "--no-color", base, "--", &entry.path])?;
                let added_lines = parse_added_lines(&diff);
                if added_lines.is_empty() {
                    continue;
                }
                let src = std::fs::read_to_string(&full).map_err(|e| format!("guard: read {}: {e}", entry.path))?;
                violations.extend(scan_rust_source(&entry.path, &src, Some(&added_lines)));
            }
        }
    }

    Ok(violations)
}

/// Verify authorization for `--accept-ratchet-update`.
///
/// Fails closed in non-interactive agent shells unless GitHub Actions explicitly injected
/// `FEA_CI_RATCHET_APPROVED=1`.
pub fn verify_human_override() -> Result<(), String> {
    let ci_flag = std::env::var("GITHUB_ACTIONS").ok();
    let approved = std::env::var("FEA_CI_RATCHET_APPROVED").ok();
    verify_human_override_with(ci_flag.as_deref(), approved.as_deref(), std::io::stdin().is_terminal(), || {
        let mut stdout = std::io::stdout();
        let _ = write!(stdout, "Type `{TTY_CONFIRMATION_PHRASE}` to authorize ratchet/protected-path override: ");
        let _ = stdout.flush();
        let mut buf = String::new();
        std::io::stdin().read_line(&mut buf).map_err(|e| format!("guard: failed reading confirmation from stdin: {e}"))?;
        Ok(buf)
    })
}

pub fn verify_human_override_with<F>(
    github_actions: Option<&str>,
    ci_ratchet_approved: Option<&str>,
    stdin_is_terminal: bool,
    read_confirmation: F,
) -> Result<(), String>
where
    F: FnOnce() -> Result<String, String>,
{
    if github_actions == Some("true") && ci_ratchet_approved == Some("1") {
        return Ok(());
    }
    if stdin_is_terminal {
        let typed = read_confirmation()?;
        if typed.trim() == TTY_CONFIRMATION_PHRASE {
            return Ok(());
        }
        return Err("guard: override rejected (confirmation phrase did not match)".to_string());
    }
    Err(
        "guard: `--accept-ratchet-update` refused in non-interactive shell (requires interactive TTY confirmation or GITHUB_ACTIONS=true with FEA_CI_RATCHET_APPROVED=1)"
            .to_string(),
    )
}

/// Check `protected_paths` and `no_modify_existing_paths` over collected diff entries.
pub fn check_paths(config: &GuardConfig, entries: &[ChangedEntry], override_ok: bool) -> Vec<GuardViolation> {
    let mut violations = Vec::new();
    for entry in entries {
        let norm_path = normalize_path(&entry.path);
        let override_applies = override_ok && matches_any(&config.ratchet_override_allowed_paths, &norm_path);

        if matches_any(&config.protected_paths, &norm_path) && !override_applies {
            violations.push(GuardViolation {
                rule: "protected_path",
                path: norm_path.clone(),
                line: None,
                detail: "protected governance/harness path modified without authorized override".to_string(),
            });
        }

        if let ChangeKind::Renamed { old_path } | ChangeKind::Copied { old_path } = &entry.kind {
            let norm_old = normalize_path(old_path);
            let old_override = override_ok && matches_any(&config.ratchet_override_allowed_paths, &norm_old);
            if matches!(entry.kind, ChangeKind::Renamed { .. }) && matches_any(&config.protected_paths, &norm_old) && !old_override {
                violations.push(GuardViolation {
                    rule: "protected_path_rename_source",
                    path: norm_old.clone(),
                    line: None,
                    detail: format!("protected path renamed to `{norm_path}` without authorized override"),
                });
            }
            if matches!(entry.kind, ChangeKind::Renamed { .. }) && matches_any(&config.no_modify_existing_paths, &norm_old) && !old_override {
                violations.push(GuardViolation {
                    rule: "no_modify_existing_rename_source",
                    path: norm_old,
                    line: None,
                    detail: format!("existing test/invariant file renamed to `{norm_path}`"),
                });
            }
        }

        let modifies_existing = matches!(
            entry.kind,
            ChangeKind::Modified | ChangeKind::Deleted | ChangeKind::TypeChanged | ChangeKind::Renamed { .. } | ChangeKind::Other(_)
        );
        if modifies_existing && matches_any(&config.no_modify_existing_paths, &norm_path) && !override_applies {
            violations.push(GuardViolation {
                rule: "no_modify_existing",
                path: norm_path,
                line: None,
                detail: format!("existing protected test/invariant path changed ({:?})", entry.kind),
            });
        }
    }
    violations
}

/// Parse `git diff --name-status -M -z` output into structured entries.
pub fn parse_name_status_z(bytes: &[u8]) -> Result<Vec<ChangedEntry>, String> {
    let mut parts = bytes.split(|&b| b == 0).filter(|s| !s.is_empty());
    let mut out = Vec::new();
    while let Some(status_raw) = parts.next() {
        let status = std::str::from_utf8(status_raw).map_err(|e| format!("guard: non-UTF8 status token: {e}"))?;
        let first = status.as_bytes().first().copied().unwrap_or(0);
        if first == b'R' || first == b'C' {
            let old_raw = parts.next().ok_or_else(|| format!("guard: truncated rename/copy entry for status `{status}`"))?;
            let new_raw = parts.next().ok_or_else(|| format!("guard: missing new path for status `{status}`"))?;
            let old_path = normalize_path(std::str::from_utf8(old_raw).map_err(|e| format!("guard: non-UTF8 path: {e}"))?);
            let path = normalize_path(std::str::from_utf8(new_raw).map_err(|e| format!("guard: non-UTF8 path: {e}"))?);
            let kind = if first == b'R' { ChangeKind::Renamed { old_path } } else { ChangeKind::Copied { old_path } };
            out.push(ChangedEntry { kind, path });
        } else {
            let path_raw = parts.next().ok_or_else(|| format!("guard: missing path for status `{status}`"))?;
            let path = normalize_path(std::str::from_utf8(path_raw).map_err(|e| format!("guard: non-UTF8 path: {e}"))?);
            let kind = match status {
                "A" => ChangeKind::Added,
                "M" => ChangeKind::Modified,
                "D" => ChangeKind::Deleted,
                "T" => ChangeKind::TypeChanged,
                other => ChangeKind::Other(other.to_string()),
            };
            out.push(ChangedEntry { kind, path });
        }
    }
    Ok(out)
}

/// Extract 1-based new-file line numbers added by a unified `-U0` diff.
pub fn parse_added_lines(diff_u0: &str) -> BTreeSet<usize> {
    let mut added = BTreeSet::new();
    let mut cur_line: Option<usize> = None;
    for line in diff_u0.lines() {
        if let Some(rest) = line.strip_prefix("@@ ") {
            // Format: @@ -a,b +c,d @@
            cur_line =
                rest.split_whitespace().find_map(|tok| tok.strip_prefix('+')).and_then(|plus| plus.split(',').next()).and_then(|n| n.parse().ok());
            continue;
        }
        if line.starts_with("+++ ") || line.starts_with("--- ") || line.starts_with("diff --git ") {
            cur_line = None;
            continue;
        }
        if let Some(n) = cur_line {
            if line.starts_with('+') {
                added.insert(n);
                cur_line = Some(n + 1);
            } else if line.starts_with(' ') {
                cur_line = Some(n + 1);
            }
        }
    }
    added
}

/// Scan a Rust file via `syn` for prohibited test-disabling or numeric-lint suppression
/// attributes and shortcut comments. When `added_lines` is `None`, the entire file is scanned.
pub fn scan_rust_source(path: &str, src: &str, added_lines: Option<&BTreeSet<usize>>) -> Vec<GuardViolation> {
    let mut violations = Vec::new();
    let ast = match syn::parse_file(src) {
        Ok(ast) => ast,
        Err(e) => {
            let at = e.span().start();
            violations.push(GuardViolation {
                rule: "rust_parse_error",
                path: path.to_string(),
                line: Some(at.line),
                detail: format!("cannot parse Rust file for anti-gaming check: {e}"),
            });
            return violations;
        }
    };

    let mut visitor = AttrScanner { path, added_lines, fn_ctx: None, violations: &mut violations };
    visitor.visit_file(&ast);

    for (line, comment) in extract_comments(src) {
        if !line_in_scope(line, line, added_lines) {
            continue;
        }
        // Skip outer/inner doc comments (`/// ...`, `//! ...`, `/** ... */`, `/*! ... */`)
        // so documentation describing the rule does not false-positive.
        if is_doc_comment(&comment) {
            continue;
        }
        let lower = comment.to_ascii_lowercase();
        if lower.contains("shortcut:") || lower.contains("ponytail:") {
            violations.push(GuardViolation {
                rule: "banned_shortcut_comment",
                path: path.to_string(),
                line: Some(line),
                detail: "disallowed `shortcut:` or `ponytail:` deferral comment".to_string(),
            });
        }
    }

    violations
}

fn is_doc_comment(comment: &str) -> bool {
    if let Some(rest) = comment.strip_prefix("//") {
        let is_outer = rest.starts_with('/') && !rest.starts_with("//");
        let is_inner = rest.starts_with('!');
        return is_outer || is_inner;
    }
    if let Some(rest) = comment.strip_prefix("/*") {
        let is_outer = rest.starts_with('*') && !rest.starts_with("*/") && !rest.starts_with("**");
        let is_inner = rest.starts_with('!');
        return is_outer || is_inner;
    }
    false
}

fn line_in_scope(start: usize, end: usize, added_lines: Option<&BTreeSet<usize>>) -> bool {
    match added_lines {
        None => true,
        Some(lines) => (start..=end).any(|l| lines.contains(&l)),
    }
}

#[derive(Clone, Copy)]
struct TestFnContext {
    test_line: usize,
    fn_line: usize,
    ident_line: usize,
}

struct AttrScanner<'a> {
    path: &'a str,
    added_lines: Option<&'a BTreeSet<usize>>,
    fn_ctx: Option<TestFnContext>,
    violations: &'a mut Vec<GuardViolation>,
}

impl<'ast> Visit<'ast> for AttrScanner<'_> {
    fn visit_item_fn(&mut self, item: &'ast syn::ItemFn) {
        let prev_ctx = self.fn_ctx.take();
        if let Some(test_attr) = item.attrs.iter().find(|a| a.path().segments.last().is_some_and(|s| s.ident == "test")) {
            self.fn_ctx = Some(TestFnContext {
                test_line: test_attr.pound_token.span.start().line,
                fn_line: item.sig.fn_token.span.start().line,
                ident_line: item.sig.ident.span().start().line,
            });
        }
        for attr in &item.attrs {
            self.visit_attribute(attr);
        }
        self.fn_ctx = None;
        visit::visit_signature(self, &item.sig);
        visit::visit_block(self, &item.block);
        self.fn_ctx = prev_ctx;
    }

    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        let start = attr.pound_token.span.start().line;
        let end = attr.bracket_token.span.close().end().line.max(start);
        if line_in_scope(start, end, self.added_lines) {
            self.inspect_meta(&attr.meta, start, end, false);
        }
        visit::visit_attribute(self, attr);
    }
}

fn is_allowed_heavy_ignore(
    meta: &Meta,
    attr_start: usize,
    attr_end: usize,
    via_cfg_attr: bool,
    fn_ctx: Option<TestFnContext>,
    added_lines: Option<&BTreeSet<usize>>,
) -> bool {
    if via_cfg_attr {
        return false;
    }
    let Meta::NameValue(nv) = meta else {
        return false;
    };
    let Expr::Lit(ExprLit { lit: Lit::Str(lit), .. }) = &nv.value else {
        return false;
    };
    if !lit.value().strip_prefix("heavy:").is_some_and(|rest| !rest.trim().is_empty()) {
        return false;
    }
    let Some(ctx) = fn_ctx else {
        return false;
    };
    match added_lines {
        None => true,
        Some(added) => {
            let lo = attr_start.min(ctx.test_line).min(ctx.fn_line);
            let hi = attr_end.max(ctx.test_line).max(ctx.fn_line).max(ctx.ident_line);
            (lo..=hi).all(|l| added.contains(&l))
        }
    }
}

impl AttrScanner<'_> {
    fn inspect_meta(&mut self, meta: &Meta, line: usize, end_line: usize, via_cfg_attr: bool) {
        let ident = meta.path().segments.last().map(|s| s.ident.to_string()).unwrap_or_default();
        if ident == "ignore" {
            if is_allowed_heavy_ignore(meta, line, end_line, via_cfg_attr, self.fn_ctx, self.added_lines) {
                return;
            }
            let detail = if via_cfg_attr {
                "disallowed obfuscated `#[cfg_attr(..., ignore)]` attribute".to_string()
            } else {
                "disallowed `#[ignore]` attribute".to_string()
            };
            self.violations.push(GuardViolation { rule: "banned_ignore_attr", path: self.path.to_string(), line: Some(line), detail });
            return;
        }

        if let Meta::List(list) = meta {
            if ident == "cfg" {
                if let Ok(inner) = list.parse_args::<Meta>()
                    && cfg_always_false(&inner)
                {
                    self.violations.push(GuardViolation {
                        rule: "banned_cfg_disable",
                        path: self.path.to_string(),
                        line: Some(line),
                        detail: "disallowed always-false `#[cfg(...)]` gate".to_string(),
                    });
                } else if let Ok(Expr::Lit(ExprLit { lit: Lit::Bool(b), .. })) = list.parse_args::<Expr>()
                    && !b.value
                {
                    self.violations.push(GuardViolation {
                        rule: "banned_cfg_disable",
                        path: self.path.to_string(),
                        line: Some(line),
                        detail: "disallowed `#[cfg(false)]` gate".to_string(),
                    });
                }
            } else if ident == "cfg_attr" {
                if let Ok(items) = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated) {
                    // First item is the predicate; subsequent items are applied attributes.
                    for applied in items.iter().skip(1) {
                        self.inspect_meta(applied, line, end_line, true);
                    }
                } else {
                    // Handle predicate expressions like `cfg_attr(all(), ignore)` or `cfg_attr(true, ...)`.
                    let raw = list.tokens.to_string();
                    if let Some((_, tail)) = raw.split_once(',') {
                        if let Ok(items) = syn::parse_str::<Meta>(tail.trim()) {
                            self.inspect_meta(&items, line, end_line, true);
                        } else if let Ok(items) = syn::parse::Parser::parse_str(Punctuated::<Meta, Token![,]>::parse_terminated, tail.trim()) {
                            for applied in &items {
                                self.inspect_meta(applied, line, end_line, true);
                            }
                        }
                    }
                }
            } else if ident == "allow" || ident == "expect" {
                let raw = list.tokens.to_string();
                let compact: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
                for lint in BLOCKED_NUMERIC_LINTS {
                    if compact.split(',').any(|tok| tok == *lint) {
                        self.violations.push(GuardViolation {
                            rule: "banned_numeric_lint_allow",
                            path: self.path.to_string(),
                            line: Some(line),
                            detail: format!("disallowed `#[{ident}({lint})]` suppression on numeric lint"),
                        });
                    }
                }
            }
        }
    }
}

/// Detect provably always-false `cfg(...)` predicates: `any()`, `not(all())`, `not(true)`.
fn cfg_always_false(meta: &Meta) -> bool {
    let Some(name) = meta.path().segments.last().map(|s| s.ident.to_string()) else {
        return false;
    };
    match (name.as_str(), meta) {
        ("any", Meta::List(list)) => list.tokens.is_empty(),
        ("not", Meta::List(list)) => {
            if let Ok(inner) = list.parse_args::<Meta>() {
                cfg_always_true(&inner)
            } else if let Ok(Expr::Lit(ExprLit { lit: Lit::Bool(b), .. })) = list.parse_args::<Expr>() {
                b.value
            } else {
                false
            }
        }
        _ => false,
    }
}

fn cfg_always_true(meta: &Meta) -> bool {
    let Some(name) = meta.path().segments.last().map(|s| s.ident.to_string()) else {
        return false;
    };
    match (name.as_str(), meta) {
        ("all", Meta::List(list)) => list.tokens.is_empty(),
        _ => false,
    }
}

/// Extract `(1-based line, comment text)` pairs from Rust source without matching string literals.
fn extract_comments(src: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();

        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        // Raw string literal: r#"..."#
        if b == b'r'
            && let Some(after) = skip_raw_string(bytes, i)
        {
            line += count_newlines(&bytes[i..after]);
            i = after;
            continue;
        }
        // Normal string literal
        if b == b'"' {
            i += 1;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'\n' {
                    line += 1;
                }
                if c == b'\\' {
                    i += 2;
                    continue;
                }
                if c == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        // Char literal (skip escaped quotes such as `'\''` and `'\n'`)
        if b == b'\''
            && next == Some(b'\\')
            && let Some(end_off) = bytes.get(i + 3..).and_then(|rest| rest.iter().position(|&c| c == b'\''))
        {
            i = i + 3 + end_off + 1;
            continue;
        }
        if b == b'\'' && bytes.get(i + 2) == Some(&b'\'') {
            i += 3;
            continue;
        }
        // Line comment
        if b == b'/' && next == Some(b'/') {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            let text = String::from_utf8_lossy(&bytes[start..i]).into_owned();
            out.push((line, text));
            continue;
        }
        // Block comment (supports nesting)
        if b == b'/' && next == Some(b'*') {
            let start_line = line;
            let start = i;
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                let cb = bytes[i];
                let cn = bytes.get(i + 1).copied();
                if cb == b'\n' {
                    line += 1;
                    i += 1;
                } else if cb == b'/' && cn == Some(b'*') {
                    depth += 1;
                    i += 2;
                } else if cb == b'*' && cn == Some(b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let text = String::from_utf8_lossy(&bytes[start..i.min(bytes.len())]).into_owned();
            out.push((start_line, text));
            continue;
        }
        i += 1;
    }

    out
}

fn skip_raw_string(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start + 1;
    let mut hashes = 0usize;
    while bytes.get(i) == Some(&b'#') {
        hashes += 1;
        i += 1;
    }
    if bytes.get(i) != Some(&b'"') {
        return None;
    }
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let mut matched = 0usize;
            while matched < hashes && bytes.get(i + 1 + matched) == Some(&b'#') {
                matched += 1;
            }
            if matched == hashes {
                return Some(i + 1 + hashes);
            }
        }
        i += 1;
    }
    Some(bytes.len())
}

fn count_newlines(slice: &[u8]) -> usize {
    slice.iter().filter(|&&b| b == b'\n').count()
}

fn normalize_path(path: &str) -> String {
    path.replace('\\', "/").trim_start_matches("./").to_string()
}

pub fn matches_any(patterns: &[String], path: &str) -> bool {
    patterns.iter().any(|p| glob_match(p, path))
}

/// Simple glob matcher supporting exact match, `*` (single segment), and `**` (any segments).
pub fn glob_match(pattern: &str, path: &str) -> bool {
    let pat = normalize_path(pattern);
    let path = normalize_path(path);
    let pat_segs: Vec<&str> = pat.split('/').collect();
    let path_segs: Vec<&str> = path.split('/').collect();
    glob_segs(&pat_segs, &path_segs)
}

fn glob_segs(pat: &[&str], path: &[&str]) -> bool {
    let Some((&first, rest_pat)) = pat.split_first() else {
        return path.is_empty();
    };
    if first == "**" {
        if glob_segs(rest_pat, path) {
            return true;
        }
        return path.split_first().is_some_and(|(_, rest_path)| glob_segs(pat, rest_path));
    }
    let Some((&seg, rest_path)) = path.split_first() else {
        return false;
    };
    seg_match(first, seg) && glob_segs(rest_pat, rest_path)
}

fn seg_match(pat: &str, text: &str) -> bool {
    if pat == "*" {
        return true;
    }
    let mut parts = pat.split('*');
    let Some(first) = parts.next() else {
        return pat == text;
    };
    let mut remaining = match text.strip_prefix(first) {
        Some(r) => r,
        None => return false,
    };
    let rest: Vec<&str> = parts.collect();
    if rest.is_empty() {
        return remaining.is_empty();
    }
    let Some((&last, middle)) = rest.split_last() else {
        return remaining.is_empty();
    };
    for part in middle {
        if part.is_empty() {
            continue;
        }
        match remaining.find(part) {
            Some(idx) => remaining = &remaining[idx + part.len()..],
            None => return false,
        }
    }
    remaining.ends_with(last)
}

fn git() -> Command {
    Command::new(std::env::var("GIT").unwrap_or_else(|_| "git".into()))
}

fn collect_diff_entries(root: &Path, base: &str) -> Result<Vec<ChangedEntry>, String> {
    let out =
        git().current_dir(root).args(["diff", "--name-status", "-M", "-z", base]).output().map_err(|e| format!("guard: spawn git diff: {e}"))?;
    if !out.status.success() {
        return Err(format!("guard: git diff failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    parse_name_status_z(&out.stdout)
}

fn collect_untracked_paths(root: &Path) -> Result<Vec<String>, String> {
    let out = git()
        .current_dir(root)
        .args(["ls-files", "--others", "--exclude-standard", "-z"])
        .output()
        .map_err(|e| format!("guard: spawn git ls-files: {e}"))?;
    if !out.status.success() {
        return Err(format!("guard: git ls-files failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    let mut paths = Vec::new();
    for raw in out.stdout.split(|&b| b == 0).filter(|s| !s.is_empty()) {
        let s = std::str::from_utf8(raw).map_err(|e| format!("guard: non-UTF8 untracked path: {e}"))?;
        paths.push(normalize_path(s));
    }
    Ok(paths)
}

fn git_stdout(root: &Path, args: &[&str]) -> Result<String, String> {
    let out = git().current_dir(root).args(args).output().map_err(|e| format!("guard: spawn git: {e}"))?;
    if !out.status.success() {
        return Err(format!("guard: git {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr)));
    }
    String::from_utf8(out.stdout).map_err(|e| format!("guard: git output not UTF-8: {e}"))
}

fn git_ok(root: &Path, args: &[&str]) -> bool {
    git().current_dir(root).args(args).output().is_ok_and(|o| o.status.success())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_matches_expected_paths() {
        assert!(glob_match("**/build.rs", "build.rs"));
        assert!(glob_match("**/build.rs", "crates/foo/build.rs"));
        assert!(glob_match("crates/fracture_engine/tests/**", "crates/fracture_engine/tests/bm01.rs"));
        assert!(glob_match("crates/fracture_engine/tests/**", "crates/fracture_engine/tests/sub/a.rs"));
        assert!(!glob_match("crates/fracture_engine/tests/**", "crates/fracture_engine/src/lib.rs"));
        assert!(glob_match(".cargo/**", ".cargo/config.toml"));
    }

    #[test]
    fn detects_obfuscated_ignore_and_cfg_disable_and_numeric_allows() {
        let src = r#"
#[cfg_attr(all(), ignore)]
#[test]
fn hidden_skip() {}

#[cfg(not(all()))]
fn vanished() {}

#[cfg(any())]
fn gone() {}

#[cfg(false)]
fn nope() {}

#[allow(clippy::cast_precision_loss)]
fn ok_if_old_but_blocked_if_added() -> f64 { 1usize as f64 }

#[allow(deprecated)]
fn allowed_non_numeric() {}

#[allow(clippy::too_many_arguments)]
fn allowed_sig() {}

/// doc comment saying #[ignore] and shortcut: must not trigger
fn documented() {
    let s = "shortcut: literal string";
    let _ = s;
}

// shortcut: real deferral comment
fn deferred() {}
"#;
        let v = scan_rust_source("tests/new.rs", src, None);
        let rules: Vec<(&str, Option<usize>)> = v.iter().map(|x| (x.rule, x.line)).collect();
        assert!(rules.contains(&("banned_ignore_attr", Some(2))), "{v:?}");
        assert!(rules.contains(&("banned_cfg_disable", Some(6))), "{v:?}");
        assert!(rules.contains(&("banned_cfg_disable", Some(9))), "{v:?}");
        assert!(rules.contains(&("banned_cfg_disable", Some(12))), "{v:?}");
        assert!(rules.contains(&("banned_numeric_lint_allow", Some(15))), "{v:?}");
        assert!(rules.contains(&("banned_shortcut_comment", Some(30))), "{v:?}");
        assert!(!v.iter().any(|x| x.detail.contains("deprecated")), "{v:?}");
        assert!(!v.iter().any(|x| x.detail.contains("too_many_arguments")), "{v:?}");
        assert!(!v.iter().any(|x| x.line == Some(24) || x.line == Some(26)), "{v:?}");
    }

    #[test]
    fn diff_scoping_ignores_preexisting_lines() {
        let src = "#[ignore]\nfn existing() {}\nfn untouched() {}\n";
        let mut added = BTreeSet::new();
        added.insert(3);
        let v = scan_rust_source("crates/warp3d/tests/corpus.rs", src, Some(&added));
        assert!(v.is_empty(), "{v:?}");
    }

    #[test]
    fn rename_checks_both_old_and_new_paths() {
        let raw = b"R100\0crates/fracture_engine/tests/bm01.rs\0tmp/moved.rs\0";
        let entries = parse_name_status_z(raw).unwrap();
        let cfg = GuardConfig {
            protected_paths: vec!["fork/fea_ratchets.json".into()],
            no_modify_existing_paths: vec!["crates/fracture_engine/tests/**".into()],
            ratchet_override_allowed_paths: vec!["fork/fea_ratchets.json".into()],
        };
        let v = check_paths(&cfg, &entries, false);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].rule, "no_modify_existing_rename_source");
    }

    #[test]
    fn override_rejects_noninteractive_shell_and_accepts_ci_or_tty() {
        assert!(verify_human_override_with(None, None, false, || Ok(TTY_CONFIRMATION_PHRASE.into())).is_err());
        assert!(verify_human_override_with(Some("false"), Some("1"), false, || Ok(TTY_CONFIRMATION_PHRASE.into())).is_err());
        assert!(verify_human_override_with(Some("true"), Some("1"), false, || Err("unused".into())).is_ok());
        assert!(verify_human_override_with(None, None, true, || Ok("wrong".into())).is_err());
        assert!(verify_human_override_with(None, None, true, || Ok(format!("{TTY_CONFIRMATION_PHRASE}\n"))).is_ok());
    }

    #[test]
    fn parse_added_lines_reads_u0_hunks() {
        let diff = "diff --git a/x.rs b/x.rs\n--- a/x.rs\n+++ b/x.rs\n@@ -10,0 +11,2 @@\n+line11\n+line12\n@@ -20 +22,0 @@\n-del\n";
        let lines = parse_added_lines(diff);
        assert_eq!(lines, BTreeSet::from([11, 12]));
    }

    #[test]
    fn allows_heavy_ignore_on_newly_added_file_both_orders() {
        let src = r#"
#[test]
#[ignore = "heavy: cargo xtask test --heavy (monthly heavy run)"]
fn test_first() {}

#[ignore = "heavy: slow convergence sweep"]
#[test]
fn ignore_first() {}
"#;
        let v = scan_rust_source("tests/new_heavy.rs", src, None);
        assert!(v.is_empty(), "{v:?}");
    }

    #[test]
    fn allows_heavy_ignore_on_newly_added_test_in_modified_file() {
        let src = "#[test]\nfn existing() {}\n\n#[test]\n#[ignore = \"heavy: convergence study\"]\nfn new_heavy() {}\n";
        let added = BTreeSet::from([4, 5, 6]);
        let v = scan_rust_source("tests/existing.rs", src, Some(&added));
        assert!(v.is_empty(), "{v:?}");
    }

    #[test]
    fn blocks_bare_non_heavy_empty_non_test_and_cfg_attr_ignore() {
        let src = r#"
#[test]
#[ignore]
fn bare_ignore() {}

#[test]
#[ignore = "flaky"]
fn flaky_ignore() {}

#[test]
#[ignore = "heavy:   "]
fn empty_heavy_reason() {}

#[ignore = "heavy: not a test fn"]
fn not_a_test() {}

#[test]
#[cfg_attr(all(), ignore = "heavy: obfuscated")]
fn obfuscated_heavy() {}
"#;
        let v = scan_rust_source("tests/bad.rs", src, None);
        let lines: Vec<Option<usize>> = v.iter().filter(|x| x.rule == "banned_ignore_attr").map(|x| x.line).collect();
        assert_eq!(lines, vec![Some(3), Some(7), Some(11), Some(14), Some(18)], "{v:?}");
    }

    #[test]
    fn blocks_adding_heavy_ignore_to_existing_test() {
        let src = "#[test]\n#[ignore = \"heavy: retrofitted\"]\nfn existing() {}\n";
        let added = BTreeSet::from([2]);
        let v = scan_rust_source("tests/existing.rs", src, Some(&added));
        assert_eq!(v.len(), 1, "{v:?}");
        assert_eq!(v[0].rule, "banned_ignore_attr");
        assert_eq!(v[0].line, Some(2));
    }
}
