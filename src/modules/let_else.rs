//! Desugaring for modern Rust `let <pat> = <expr> else { <diverge> };` statements (RFC 3137).
//!
//! Runs right after module flattening and before iterator/combinator lowering so expressions in
//! `<expr>` and `<diverge>` participate fully in iterator chains, slice/str sugar, Option/Result
//! combinators, destructured `let` hoisting, and GPU Polonius borrow checking.

use super::flatten::is_rust_keyword_or_prim;
use super::pretok::{Delim, PreTok, PreTokKind, find_stmt_end, skip_balanced_group};

/// Rewrite all `let <pat> = <rhs> else { <diverge> };` statements into equivalent `match` forms.
pub(crate) fn desugar_let_else(tokens: &[PreTok]) -> Vec<PreTok> {
    if !tokens.iter().any(|t| t.is_ident("else")) {
        return tokens.to_vec();
    }
    rewrite_stream(tokens)
}

fn rewrite_stream(tokens: &[PreTok]) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(tokens.len());
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        if tokens[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(tokens, i);
            out.push(tokens[i].clone());
            out.extend(rewrite_stream(&tokens[i + 1..end - 1]));
            out.push(tokens[end - 1].clone());
            i = end;
            continue;
        }
        let prev_is_ctrl = i > 0 && (tokens[i - 1].is_ident("if") || tokens[i - 1].is_ident("while"));
        if !prev_is_ctrl && tokens[i].is_ident("let") {
            let st_end = find_stmt_end(tokens, i);
            if st_end < n && tokens[st_end].is_punct(";") {
                let stmt = &tokens[i..st_end];
                if let Some(rewritten) = try_lower_let_else_stmt(stmt) {
                    out.extend(rewritten);
                    i = st_end + 1;
                    continue;
                }
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

/// Find top-level `=` in `stmt[1..]` and split `rhs` from a trailing depth-0 `else { ... }`
/// that does NOT belong to an unmatched `if` inside `rhs`.
fn split_let_else(stmt: &[PreTok]) -> Option<(&[PreTok], &[PreTok], &[PreTok])> {
    let mut d = 0usize;
    let mut eq_pos = None;
    for (idx, t) in stmt.iter().enumerate().skip(1) {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 && t.is_punct("=") {
            eq_pos = Some(idx);
            break;
        }
    }
    let ep = eq_pos?;
    if ep <= 1 || ep + 3 >= stmt.len() {
        return None;
    }
    let pat = &stmt[1..ep];
    let rest = &stmt[ep + 1..];

    let mut open_ifs = 0usize;
    let mut p = 0usize;
    while p < rest.len() {
        if Delim::from_open(rest[p].kind).is_some() {
            p = skip_balanced_group(rest, p);
            continue;
        }
        if rest[p].is_ident("if") {
            open_ifs += 1;
            p += 1;
            continue;
        }
        if rest[p].is_ident("else") {
            if open_ifs > 0 {
                if p + 1 < rest.len() && rest[p + 1].is_ident("if") {
                    // `else if` closes one `if` and opens another -> `open_ifs` unchanged.
                    p += 2;
                    continue;
                }
                open_ifs -= 1;
                p += 1;
                continue;
            }
            if p > 0 && p + 1 < rest.len() && rest[p + 1].kind == PreTokKind::LBrace {
                let blk_end = skip_balanced_group(rest, p + 1);
                if blk_end == rest.len() {
                    return Some((pat, &rest[..p], &rest[p + 1..blk_end]));
                }
            }
        }
        p += 1;
    }
    None
}

/// Extract `(clean_pat, bindings)` from a refutable pattern `pat`.
/// Strips binding-level `mut` inside the `match` arm pattern and records `(name, is_mut)` so the
/// outer `let` carries the exact binding mutability.
fn extract_pat_bindings(pat: &[PreTok]) -> (Vec<PreTok>, Vec<(String, bool)>) {
    let mut clean = Vec::with_capacity(pat.len());
    let mut binds: Vec<(String, bool)> = Vec::new();
    let n = pat.len();
    let mut i = 0usize;
    while i < n {
        // Keep `&` and `&mut` reference patterns intact without confusing `&mut` for binding mutability.
        if pat[i].is_punct("&") {
            clean.push(pat[i].clone());
            i += 1;
            if i < n && pat[i].is_ident("mut") {
                clean.push(pat[i].clone());
                i += 1;
            }
            continue;
        }
        // `mut ident` binding (outside `&mut`)
        if pat[i].is_ident("mut") && i + 1 < n && pat[i + 1].kind == PreTokKind::Ident {
            let name = &pat[i + 1].text;
            let next_after = i + 2;
            let is_path_or_ctor = next_after < n
                && (pat[next_after].is_punct("::")
                    || pat[next_after].kind == PreTokKind::LParen
                    || pat[next_after].kind == PreTokKind::LBrace);
            if !is_path_or_ctor && name != "_" && !is_rust_keyword_or_prim(name) {
                binds.push((name.clone(), true));
                clean.push(pat[i + 1].clone());
                i += 2;
                continue;
            }
        }
        if pat[i].kind == PreTokKind::Ident {
            let name = &pat[i].text;
            let prev_cc = i > 0 && pat[i - 1].is_punct("::");
            let next_cc = i + 1 < n && pat[i + 1].is_punct("::");
            let next_ctor =
                i + 1 < n && (pat[i + 1].kind == PreTokKind::LParen || pat[i + 1].kind == PreTokKind::LBrace);
            let next_field_colon = i + 1 < n && pat[i + 1].is_punct(":");
            let is_upper = name.chars().next().is_some_and(|c| c.is_ascii_uppercase());
            let is_kw = name == "_"
                || name == "true"
                || name == "false"
                || name == "ref"
                || name == "mut"
                || is_rust_keyword_or_prim(name);
            if !prev_cc && !next_cc && !next_ctor && !next_field_colon && !is_upper && !is_kw {
                binds.push((name.clone(), false));
            }
        }
        clean.push(pat[i].clone());
        i += 1;
    }
    (clean, binds)
}

/// Lower `else { body }` recursively and ensure any trailing diverging call/stmt (e.g. `panic!("x")`
/// expanded to `__eris_trap(2)`) ends in `;` so `FE_CTRL_MATCH_ARM` never treats it as a tail value.
fn lower_else_block(else_blk: &[PreTok]) -> Vec<PreTok> {
    let inner = rewrite_stream(&else_blk[1..else_blk.len() - 1]);
    let mut out = Vec::with_capacity(inner.len() + 3);
    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    let needs_semi = inner.last().is_some_and(|t| !t.is_punct(";") && t.kind != PreTokKind::RBrace);
    out.extend(inner);
    if needs_semi {
        out.push(PreTok::punct(";"));
    }
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    out
}

fn try_lower_let_else_stmt(stmt: &[PreTok]) -> Option<Vec<PreTok>> {
    let (pat, rhs, else_blk) = split_let_else(stmt)?;
    let (clean_pat, binds) = extract_pat_bindings(pat);
    let rhs_l = rewrite_stream(rhs);
    let else_l = lower_else_block(else_blk);

    let mut out = Vec::with_capacity(stmt.len() + 16);
    if binds.is_empty() {
        out.push(PreTok::ident("match"));
        out.extend(rhs_l);
        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
        out.extend(clean_pat);
        out.push(PreTok::punct("=>"));
        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        out.push(PreTok::punct(","));
        out.push(PreTok::ident("_"));
        out.push(PreTok::punct("=>"));
        out.extend(else_l);
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        out.push(PreTok::punct(";"));
        return Some(out);
    }

    out.push(PreTok::ident("let"));
    if binds.len() == 1 {
        let (ref name, is_mut) = binds[0];
        if is_mut {
            out.push(PreTok::ident("mut"));
        }
        out.push(PreTok::ident(name));
    } else {
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        for (idx, (name, is_mut)) in binds.iter().enumerate() {
            if idx > 0 {
                out.push(PreTok::punct(","));
            }
            if *is_mut {
                out.push(PreTok::ident("mut"));
            }
            out.push(PreTok::ident(name));
        }
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
    }
    out.push(PreTok::punct("="));
    out.push(PreTok::ident("match"));
    out.extend(rhs_l);
    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    out.extend(clean_pat);
    out.push(PreTok::punct("=>"));
    if binds.len() == 1 {
        out.push(PreTok::ident(&binds[0].0));
    } else {
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        for (idx, (name, _)) in binds.iter().enumerate() {
            if idx > 0 {
                out.push(PreTok::punct(","));
            }
            out.push(PreTok::ident(name));
        }
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
    }
    out.push(PreTok::punct(","));
    out.push(PreTok::ident("_"));
    out.push(PreTok::punct("=>"));
    out.extend(else_l);
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    out.push(PreTok::punct(";"));
    Some(out)
}
