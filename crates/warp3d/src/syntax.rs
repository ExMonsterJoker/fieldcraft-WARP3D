//! WARP3D syntax utilities: 72-column record wrapping and UTF-8 boundary clamping.

// WARP3D's fixed-format Fortran input reader truncates/rejects records past column ~80.
pub(crate) const MAX_WARP3D_LINE_LEN: usize = 72;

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
