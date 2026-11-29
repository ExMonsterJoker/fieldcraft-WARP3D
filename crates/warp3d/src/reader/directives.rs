//! Consolidated WARP3D 18.5.0 keyword matching and top-level directive classification.

use super::lex::Record;

/// WARP3D prefix match (`token.len() >= min_len` and ASCII case-insensitive prefix equals `word`).
pub(crate) fn matchs(token: &str, word: &str, min_len: usize) -> bool {
    let Some(t_pref) = token.as_bytes().get(..min_len) else {
        return false;
    };
    let Some(w_pref) = word.as_bytes().get(..min_len) else {
        return false;
    };
    t_pref.eq_ignore_ascii_case(w_pref)
}

pub(crate) fn matchs_exact(token: &str, word: &str) -> bool {
    token.eq_ignore_ascii_case(word)
}

pub(crate) fn star_directive(rec: &Record) -> Option<(&str, usize)> {
    let first = rec.tok_obj(0)?;
    if first.quoted {
        return None;
    }
    let after = first.text.strip_prefix('*')?;
    if after.is_empty() {
        let second = rec.tok(1).unwrap_or("");
        Some((second, 2))
    } else {
        Some((after, 1))
    }
}

pub(crate) fn is_stress_strain_header(rec: &Record) -> bool {
    let Some(t0) = rec.tok_obj(0) else {
        return false;
    };
    if t0.quoted {
        return false;
    }
    if matchs_exact(&t0.text, "stress-strain") {
        return true;
    }
    matchs(&t0.text, "stress", 6) && rec.tok(1).is_some_and(|t1| matchs(t1, "strain", 6))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SkipMode {
    General,
    Parameters,
}

pub(crate) fn is_top_level_directive(rec: &Record) -> bool {
    let Some(t0_obj) = rec.tok_obj(0) else {
        return false;
    };
    if t0_obj.quoted {
        return false;
    }
    let t0 = t0_obj.text.as_str();
    let t1 = rec.tok(1);

    if is_stress_strain_header(rec) {
        return true;
    }
    if matchs(t0, "number", 3) {
        return t1.is_some_and(|t| matchs(t, "of", 2) || matchs(t, "nodes", 4) || matchs(t, "elements", 4));
    }
    if matchs(t0, "nonlinear", 7) || matchs(t0, "dynamic", 7) || matchs(t0, "solution", 4) {
        // Inside `loading <name>`, bare `nonlinear` or `dynamic` starts a driver step schedule,
        // and inside `nonlinear analysis parameters`, `solution technique ...` sets solver method.
        return t1.is_some_and(|t| matchs(t, "analysis", 5) || matchs(t, "parameters", 5));
    }
    if matchs(t0, "analysis", 5) {
        return t1.is_some_and(|t| matchs(t, "parameters", 5));
    }
    if matchs(t0, "tie", 3) {
        return t1.is_some_and(|t| matchs(t, "mesh", 4));
    }

    matchs(t0, "structure", 9)
        || matchs(t0, "material", 8)
        || matchs(t0, "elements", 8)
        || matchs(t0, "coordinates", 5)
        || matchs(t0, "incidences", 5)
        || matchs(t0, "blocking", 5)
        || matchs(t0, "constraints", 11)
        || matchs(t0, "loading", 7)
        || matchs(t0, "compute", 4)
        || matchs(t0, "list", 4)
        || matchs(t0, "parameters", 5)
        || matchs(t0, "output", 6)
        || matchs(t0, "save", 4)
        || matchs(t0, "restart", 4)
        || matchs(t0, "retrieve", 4)
        || matchs(t0, "release", 7)
        || matchs(t0, "delete", 6)
        || matchs(t0, "mesh", 4)
        || matchs(t0, "initial", 4)
        || matchs(t0, "contact", 4)
        || matchs(t0, "thermal", 4)
        || matchs(t0, "functionally", 4)
        || matchs(t0, "crystal", 7)
        || matchs(t0, "crack", 5)
        || matchs(t0, "domain", 5)
        || matchs(t0, "table", 5)
        || matchs(t0, "surface", 7)
        || matchs(t0, "stop", 4)
        || matchs(t0, "exit", 4)
        || matchs(t0, "quit", 4)
}

/// Phase-2-only terminator check for `domain` and multi-line `output` blocks, which may contain
/// sub-clauses beginning with `elements`, `list`, `surface`, `thermal`, `constraints`, `crack`
/// (without `growth`), and `material messages`.
pub(crate) fn is_domain_or_output_terminator(rec: &Record) -> bool {
    if rec.tok_obj(0).is_some_and(|t0| !t0.quoted && matchs(&t0.text, "multipoint", 10)) {
        return true;
    }
    if !is_top_level_directive(rec) {
        return false;
    }
    let Some(t0) = rec.tok(0) else {
        return false;
    };
    let t1_obj = rec.tok_obj(1);
    if matchs(t0, "elements", 8) || matchs(t0, "list", 4) || matchs(t0, "surface", 7) || matchs(t0, "thermal", 4) || matchs(t0, "constraints", 11) {
        return false;
    }
    if matchs(t0, "crack", 5) && !t1_obj.is_some_and(|t1| !t1.quoted && matchs(&t1.text, "growth", 6)) {
        return false;
    }
    if matchs(t0, "material", 8) && t1_obj.is_some_and(|t1| !t1.quoted && matchs(&t1.text, "messages", 4)) {
        return false;
    }
    true
}
