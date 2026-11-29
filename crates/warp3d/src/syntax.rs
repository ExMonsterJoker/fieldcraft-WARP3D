//! WARP3D syntax utilities: 72-column record wrapping, UTF-8 boundary clamping,
//! single-line comment hygiene, and per-slot identifier allocation.

use std::collections::BTreeSet;

use crate::{Result, Warp3dError};

// WARP3D's fixed-format Fortran input reader truncates/rejects records past column ~80.
pub(crate) const MAX_WARP3D_LINE_LEN: usize = 72;
pub(crate) const MAX_WARP3D_COMMENT_LEN: usize = 80;
pub(crate) const MAX_IDENT_DEDUP: usize = 10_000;

/// 8-character keyword prefixes that collide in WARP3D `loading` / `step` sub-clauses.
const LOADING_RESERVED_PREFIXES: &[&str] = &["constrai", "nonlinea", "dynamic", "properti", "bilinear", "messages", "material", "elements"];

/// Exact bare keywords guarded in WARP3D `material` / `elements ... material <name>` slots.
const MATERIAL_RESERVED_EXACT: &[&str] = &["constraints", "nonlinear", "dynamic", "properties", "bilinear", "messages", "material", "elements"];

/// WARP3D statement namespace slot with distinct label length limits and keyword rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IdentSlot {
    Loading,
    Material,
}

impl IdentSlot {
    pub(crate) fn max_len(self) -> usize {
        match self {
            Self::Loading => 8,
            Self::Material => 24,
        }
    }

    pub(crate) fn empty_prefix(self) -> &'static str {
        match self {
            Self::Loading => "s_",
            Self::Material => "m_",
        }
    }
}

/// Record of an identifier rewritten (sanitized, truncated, escaped, or deduplicated) on export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IdentRewrite {
    pub orig: String,
    pub emitted: String,
}

/// Deterministic, case-insensitive identifier allocator for a single WARP3D symbol namespace.
#[derive(Debug, Clone)]
pub(crate) struct IdentNamespace {
    slot: IdentSlot,
    max_len_override: Option<usize>,
    used_lower: BTreeSet<String>,
    rewrites: Vec<IdentRewrite>,
}

impl IdentNamespace {
    pub(crate) fn new(slot: IdentSlot) -> Self {
        Self { slot, max_len_override: None, used_lower: BTreeSet::new(), rewrites: Vec::new() }
    }

    #[cfg(test)]
    pub(crate) fn with_max_len(slot: IdentSlot, max_len: usize) -> Self {
        Self { slot, max_len_override: Some(max_len), used_lower: BTreeSet::new(), rewrites: Vec::new() }
    }

    #[cfg(test)]
    pub(crate) fn rewrites(&self) -> &[IdentRewrite] {
        &self.rewrites
    }

    fn max_len(&self) -> usize {
        self.max_len_override.unwrap_or_else(|| self.slot.max_len())
    }

    /// Allocate a valid, case-insensitively unique WARP3D `<label>` for `raw` in this namespace.
    pub(crate) fn alloc(&mut self, raw: &str) -> Result<String> {
        let max_len = self.max_len();
        if max_len == 0 {
            return Err(Warp3dError::Unsupported("WARP3D identifier max length must be at least 1".into()));
        }

        let mut normalized = String::with_capacity(raw.len());
        let mut in_invalid_run = false;
        for ch in raw.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                normalized.push(ch);
                in_invalid_run = false;
            } else if !in_invalid_run {
                normalized.push('_');
                in_invalid_run = true;
            }
        }
        let trimmed = normalized.trim_matches('_');

        let prefixed = if trimmed.is_empty() || !trimmed.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) {
            format!("{}{}", self.slot.empty_prefix(), trimmed)
        } else {
            trimmed.to_owned()
        };

        let mut candidate = clamp_str_utf8(&prefixed, max_len).to_owned();
        if is_reserved_ident(self.slot, &candidate) {
            let escaped = format!("w_{candidate}");
            candidate = clamp_str_utf8(&escaped, max_len).to_owned();
            if is_reserved_ident(self.slot, &candidate) {
                return Err(Warp3dError::Unsupported(format!("WARP3D identifier `{raw}` still collides with a reserved keyword after escaping")));
            }
        }

        let final_ident = self.reserve_unique(&candidate)?;
        if final_ident != raw {
            self.rewrites.push(IdentRewrite { orig: raw.to_owned(), emitted: final_ident.clone() });
        }
        Ok(final_ident)
    }

    /// Reserve a load-pattern identifier inside the `Loading` namespace after `step_ident` has
    /// already been allocated, decoupling long step labels from `{step_ident}_l` 8-char collisions.
    pub(crate) fn alloc_load_pattern(&mut self, step_ident: &str) -> Result<String> {
        if step_ident.len() <= 6 {
            let cand = format!("{step_ident}_l");
            if !is_reserved_ident(self.slot, &cand) && self.used_lower.insert(cand.to_ascii_lowercase()) {
                return Ok(cand);
            }
        }
        if !is_reserved_ident(self.slot, "fc_load") && self.used_lower.insert("fc_load".to_owned()) {
            return Ok("fc_load".to_owned());
        }
        self.reserve_unique("fc_load")
    }

    fn reserve_unique(&mut self, base: &str) -> Result<String> {
        if !is_reserved_ident(self.slot, base) && self.used_lower.insert(base.to_ascii_lowercase()) {
            return Ok(base.to_owned());
        }
        let max_len = self.max_len();
        for n in 2..=MAX_IDENT_DEDUP {
            let tag = format!("_{n}");
            let Some(stem_len) = max_len.checked_sub(tag.len()).filter(|&s| s >= 1) else {
                return Err(Warp3dError::Unsupported(format!("cannot deduplicate WARP3D identifier `{base}` within {max_len} characters")));
            };
            let stem = clamp_str_utf8(base, stem_len.min(base.len()));
            let cand = format!("{stem}{tag}");
            if !is_reserved_ident(self.slot, &cand) && self.used_lower.insert(cand.to_ascii_lowercase()) {
                return Ok(cand);
            }
        }
        Err(Warp3dError::Unsupported(format!("exceeded {MAX_IDENT_DEDUP} unique WARP3D identifiers for stem `{base}`")))
    }

    /// Emit bounded single-line `! fieldcraft-ident: <orig> -> <emitted>` provenance comments.
    pub(crate) fn push_provenance_comments(&self, out: &mut String) {
        for rw in &self.rewrites {
            let sanitized_orig = sanitize_comment_body(&rw.orig);
            let overhead = 24usize.saturating_add(rw.emitted.len());
            let budget = MAX_WARP3D_COMMENT_LEN.saturating_sub(overhead);
            if sanitized_orig.len() <= budget {
                out.push_str(&format!("! fieldcraft-ident: {sanitized_orig} -> {}\n", rw.emitted));
            } else if budget >= 3 {
                let head = clamp_str_utf8(&sanitized_orig, budget - 3);
                out.push_str(&format!("! fieldcraft-ident: {head}... -> {}\n", rw.emitted));
            } else {
                let head = clamp_str_utf8(&sanitized_orig, budget);
                out.push_str(&format!("! fieldcraft-ident: {head} -> {}\n", rw.emitted));
            }
        }
    }
}

pub(crate) fn is_reserved_ident(slot: IdentSlot, ident: &str) -> bool {
    let lower = ident.to_ascii_lowercase();
    match slot {
        IdentSlot::Loading => LOADING_RESERVED_PREFIXES.iter().any(|p| lower.starts_with(p)),
        IdentSlot::Material => MATERIAL_RESERVED_EXACT.contains(&lower.as_str()),
    }
}

pub(crate) fn sanitize_comment_body(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_ctrl_run = false;
    for ch in raw.chars() {
        if ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}') {
            if !in_ctrl_run {
                out.push(' ');
                in_ctrl_run = true;
            }
        } else {
            out.push(ch);
            in_ctrl_run = false;
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

pub(crate) fn push_comment(out: &mut String, body: &str) {
    let sanitized = sanitize_comment_body(body);
    let line = format!("! {sanitized}");
    out.push_str(clamp_str_utf8(&line, MAX_WARP3D_COMMENT_LEN));
    out.push('\n');
}

pub(crate) fn is_comment_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed == "c" || trimmed == "C" || trimmed.starts_with("c ") || trimmed.starts_with("C ") || trimmed.starts_with('!') || trimmed.starts_with('*')
}

fn split_tokens_preserving_quotes(line: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes.get(i).is_some_and(|b| b.is_ascii_whitespace()) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut in_single_quote = false;
        while i < bytes.len() {
            let b = bytes.get(i).copied().unwrap_or(b' ');
            if b == b'\'' {
                in_single_quote = !in_single_quote;
                i += 1;
            } else if b.is_ascii_whitespace() && !in_single_quote {
                break;
            } else {
                i += 1;
            }
        }
        if let Some(tok) = line.get(start..i) {
            tokens.push(tok);
        }
    }
    tokens
}

/// Append `line` to `out`, wrapping non-comment lines with trailing ` ,` continuations so no
/// non-comment output line exceeds 72 characters (when tokens themselves fit).
pub fn push_wrapped(out: &mut String, line: &str) {
    if is_comment_line(line) || line.len() <= MAX_WARP3D_LINE_LEN {
        out.push_str(line);
        out.push('\n');
        return;
    }

    let leading_spaces = line.len().saturating_sub(line.trim_start().len());
    let indent: String = line.chars().take(leading_spaces).collect();
    let tokens = split_tokens_preserving_quotes(line);
    if tokens.is_empty() {
        out.push('\n');
        return;
    }

    let mut current = String::with_capacity(MAX_WARP3D_LINE_LEN);
    current.push_str(&indent);

    for (idx, tok) in tokens.iter().enumerate() {
        let is_first = current.len() == indent.len();
        let is_last = idx + 1 == tokens.len();
        // Reserve 2 chars for ` ,` whenever more tokens follow.
        let max_len = if is_last { MAX_WARP3D_LINE_LEN } else { MAX_WARP3D_LINE_LEN - 2 };
        let sep_len = usize::from(!is_first);
        if !is_first && current.len() + sep_len + tok.len() > max_len {
            out.push_str(&current);
            out.push_str(" ,\n");
            current.clear();
            current.push_str("  ");
            current.push_str(tok);
        } else {
            if !is_first {
                current.push(' ');
            }
            current.push_str(tok);
        }
    }

    if !current.is_empty() {
        out.push_str(&current);
        out.push('\n');
    }
}

pub(crate) fn clamp_str_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.get(..end).unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_valid_warp3d_label(s: &str, max_len: usize) -> bool {
        let bytes = s.as_bytes();
        !bytes.is_empty() && bytes.len() <= max_len && bytes[0].is_ascii_alphabetic() && bytes.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_')
    }

    #[test]
    fn label_grammar_caps_normalization_and_prefixes() {
        let mut loading = IdentNamespace::new(IdentSlot::Loading);
        assert_eq!(loading.alloc("123 Load").unwrap(), "s_123_Lo");
        assert_eq!(loading.alloc("___").unwrap(), "s_");
        assert_eq!(loading.alloc("日本語").unwrap(), "s__2");
        assert_eq!(loading.alloc("a__b").unwrap(), "a__b");
        assert_eq!(loading.alloc("_lead_trail_").unwrap(), "lead_tra");
        assert_eq!(loading.alloc("abcdefg_hi").unwrap(), "abcdefg_");

        for rw in loading.rewrites() {
            assert!(is_valid_warp3d_label(&rw.emitted, 8), "invalid loading label: {}", rw.emitted);
        }

        let mut mat = IdentNamespace::new(IdentSlot::Material);
        assert_eq!(mat.alloc("123 Steel").unwrap(), "m_123_Steel");
        assert_eq!(mat.alloc("___").unwrap(), "m_");
        assert_eq!(mat.alloc("日本語").unwrap(), "m__2");
        assert_eq!(mat.alloc("A__B").unwrap(), "A__B");
        assert_eq!(mat.alloc("0123456789_0123456789_extra").unwrap(), "m_0123456789_0123456789_");

        for rw in mat.rewrites() {
            assert!(is_valid_warp3d_label(&rw.emitted, 24), "invalid material label: {}", rw.emitted);
        }
    }

    #[test]
    fn preserves_safe_short_and_common_names() {
        for name in ["Load", "Step", "Pull", "NL", "Bend", "constra"] {
            let mut ns = IdentNamespace::new(IdentSlot::Loading);
            let step = ns.alloc(name).unwrap();
            assert_eq!(step, name);
            assert!(ns.rewrites().is_empty());
            let pat = ns.alloc_load_pattern(&step).unwrap();
            if name.len() <= 6 {
                assert_eq!(pat, format!("{name}_l"));
            } else {
                assert_eq!(pat, "fc_load");
            }
        }

        let mut ns = IdentNamespace::new(IdentSlot::Loading);
        let step = ns.alloc("Loading").unwrap();
        assert_eq!(step, "Loading");
        assert!(ns.rewrites().is_empty());
        assert_eq!(ns.alloc_load_pattern(&step).unwrap(), "fc_load");

        let mut mat_ns = IdentNamespace::new(IdentSlot::Material);
        assert_eq!(mat_ns.alloc("Steel").unwrap(), "Steel");
        assert!(mat_ns.rewrites().is_empty());
    }

    #[test]
    fn decouples_load_pattern_from_long_or_colliding_step_names() {
        let mut ns = IdentNamespace::new(IdentSlot::Loading);
        let step = ns.alloc("Pressurize").unwrap();
        assert_eq!(step, "Pressuri");
        assert_eq!(ns.alloc_load_pattern(&step).unwrap(), "fc_load");
        assert_eq!(ns.rewrites(), &[IdentRewrite { orig: "Pressurize".into(), emitted: "Pressuri".into() }]);

        let mut ns2 = IdentNamespace::new(IdentSlot::Loading);
        let step2 = ns2.alloc("DisplacementStep").unwrap();
        assert_eq!(step2, "Displace");
        assert_eq!(ns2.alloc_load_pattern(&step2).unwrap(), "fc_load");

        // When step itself resolves to `fc_load`, load pattern deduplicates internally without
        // pushing an extra user-name rewrite comment.
        let mut ns3 = IdentNamespace::new(IdentSlot::Loading);
        let step3 = ns3.alloc("fc_load").unwrap();
        assert_eq!(step3, "fc_load");
        assert_eq!(ns3.alloc_load_pattern(&step3).unwrap(), "fc_loa_2");
        assert!(ns3.rewrites().is_empty());
    }

    #[test]
    fn escapes_per_slot_keywords_without_false_positives() {
        for kw in ["constraints", "ConstraintsStep", "nonlinear", "dynamic", "properties", "bilinear", "messages", "material", "elements"] {
            let mut ns = IdentNamespace::new(IdentSlot::Loading);
            let emitted = ns.alloc(kw).unwrap();
            assert!(emitted.starts_with("w_"), "expected w_ escape for loading `{kw}`, got `{emitted}`");
            assert!(is_valid_warp3d_label(&emitted, 8));
            assert!(!is_reserved_ident(IdentSlot::Loading, &emitted));
        }
        let mut ns_constr = IdentNamespace::new(IdentSlot::Loading);
        assert_eq!(ns_constr.alloc("ConstraintsStep").unwrap(), "w_Constr");

        let mut mat_ns = IdentNamespace::new(IdentSlot::Material);
        assert_eq!(mat_ns.alloc("constraints").unwrap(), "w_constraints");
        assert_eq!(mat_ns.alloc("nonlinear").unwrap(), "w_nonlinear");
        assert_eq!(mat_ns.alloc("Dynamic_Seal").unwrap(), "Dynamic_Seal");
        assert_eq!(mat_ns.alloc("Material_304L").unwrap(), "Material_304L");
    }

    #[test]
    fn case_insensitive_dedup_and_independent_namespaces() {
        let mut loading = IdentNamespace::new(IdentSlot::Loading);
        let mut material = IdentNamespace::new(IdentSlot::Material);
        assert_eq!(loading.alloc("Steel").unwrap(), "Steel");
        assert_eq!(material.alloc("Steel").unwrap(), "Steel");
        assert!(loading.rewrites().is_empty());
        assert!(material.rewrites().is_empty());

        let mut mats = IdentNamespace::new(IdentSlot::Material);
        assert_eq!(mats.alloc("Aluminum_Alloy_Grade_2024_A").unwrap(), "Aluminum_Alloy_Grade_202");
        assert_eq!(mats.alloc("Aluminum_Alloy_Grade_2024_B").unwrap(), "Aluminum_Alloy_Grade_2_2");
        assert_eq!(mats.alloc("aluminum_alloy_grade_2024").unwrap(), "aluminum_alloy_grade_2_3");

        let mut mats2 = IdentNamespace::new(IdentSlot::Material);
        assert_eq!(mats2.alloc("Aluminum 6061-T6 (Plate) Extra Long Spec Name A").unwrap(), "Aluminum_6061_T6_Plate_E");
        assert_eq!(mats2.alloc("Aluminum 6061-T6 (Plate) Extra Long Spec Name B").unwrap(), "Aluminum_6061_T6_Plate_2");
        assert_eq!(mats2.alloc("aluminum_6061_t6_plate_e").unwrap(), "aluminum_6061_t6_plate_3");
    }

    #[test]
    fn bounded_dedup_exhaustion_returns_unsupported_error() {
        let mut ns = IdentNamespace::new(IdentSlot::Loading);
        ns.used_lower.insert("foo".into());
        for n in 2..=MAX_IDENT_DEDUP {
            let tag = format!("_{n}");
            let stem_len = 8 - tag.len();
            ns.used_lower.insert(format!("{}{tag}", &"foo"[..stem_len.min(3)]));
        }
        let err = ns.alloc("foo").unwrap_err();
        assert!(matches!(err, Warp3dError::Unsupported(_)));
    }

    #[test]
    fn bounded_dedup_stem_len_below_one_returns_unsupported_error() {
        let mut ns = IdentNamespace::with_max_len(IdentSlot::Loading, 2);
        assert_eq!(ns.alloc("a").unwrap(), "a");
        let err = ns.alloc("a").unwrap_err();
        assert!(matches!(err, Warp3dError::Unsupported(_)));
    }

    #[test]
    fn comment_and_provenance_hygiene() {
        let raw = "Step\r\nName\tWith\0Ctrl\u{0085}Line\u{2028}Sep\u{2029}  DoubleSpace   ";
        let sanitized = sanitize_comment_body(raw);
        assert_eq!(sanitized, "Step Name With Ctrl Line Sep   DoubleSpace");
        assert!(!sanitized.chars().any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}')));

        let mut out = String::new();
        let long_unicode = format!("fieldcraft-step: {}\n{}", "αβγδεζηθ".repeat(12), "injected_cmd");
        push_comment(&mut out, &long_unicode);
        assert_eq!(out.lines().count(), 1);
        let line = out.lines().next().unwrap();
        assert!(line.starts_with("! "));
        assert!(line.len() <= MAX_WARP3D_COMMENT_LEN);

        let mut ns = IdentNamespace::new(IdentSlot::Material);
        let long_name = format!("VeryLongMaterialName_{}_Suffix", "Δ".repeat(30));
        let emitted = ns.alloc(&long_name).unwrap();
        let mut prov = String::new();
        ns.push_provenance_comments(&mut prov);
        let prov_line = prov.lines().next().unwrap();
        assert!(prov_line.len() <= MAX_WARP3D_COMMENT_LEN, "provenance too long ({}): {prov_line}", prov_line.len());
        assert!(prov_line.ends_with(&format!(" -> {emitted}")), "emitted truncated: {prov_line}");
        assert!(prov_line.contains("... -> "));
    }

    #[test]
    fn constant_deck_identifiers_remain_valid_and_unreserved() {
        assert!(is_valid_warp3d_label("fc_model", 8));
        assert!(!is_reserved_ident(IdentSlot::Loading, "fc_model"));
        assert!(!is_reserved_ident(IdentSlot::Material, "fc_model"));

        for idx in [1u32, 2, 42, 9999] {
            let domain = format!("cf_{idx:04}");
            assert!(is_valid_warp3d_label(&domain, 8));
            assert_eq!(domain, domain.to_ascii_lowercase());
            assert!(!is_reserved_ident(IdentSlot::Loading, &domain));
            assert!(!is_reserved_ident(IdentSlot::Material, &domain));
        }
    }
}
