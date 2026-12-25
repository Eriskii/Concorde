//! `panic!`, `unreachable!`, `assert!`: rewritten to calls into `panicking` (edition 2021 semantics: the message is
//! always a `format_args`; before 2021 a lone message is displayed, not formatted, see `call_edition`). The library path is `$crate` of the macro's crate, so inside core it is core's own; std's
//! `panic!` goes through `$crate::rt::panic_fmt` (std has no `panicking::panic_fmt`; `rt` re-exports core's).

use super::emit::*;
use super::*;

/// The edition a `panic!` / `assert!` / `unreachable!` call is in: the one of the crate whose macro wrote its path
/// token, else the calling crate's (rustc reads it off the path's span, `use_panic_2021`). A macro allowed the unstable
/// `edition_panic` (core's and std's `panic!`, `assert!`, `debug_assert!`, `unreachable!`) is looked through to its
/// own call: `debug_assert!(c, "{}")` in a 2015 crate is a 2015 `assert!`.
fn call_edition(ex: &Expander, call: &Call) -> u16 {
    let mut ctx = ex.toks.ctx.get(call.path_tok as usize).copied().unwrap_or(0);
    // Each step goes to an outer expansion's call (bounded by the number of contexts).
    for _ in 0..ex.hyg.ctx.len() {
        let Some(m) = ex.hyg.dollar_crate_macro(ctx).filter(|&m| (m as usize) < ex.macros.len()) else { break };
        if !edition_panic(ex, m) {
            let cr = ex.macros[m as usize].crate_id as usize;
            return ex.crates.get(cr).map_or(2021, |c| c.edition);
        }
        let e = ex.hyg.ctx[ctx as usize].expn as usize;
        ctx = ex.hyg.expn[e].call_ctx;
    }
    let cr = if call.node == NONE { 0 } else { ex.crate_of(call.node) as usize };
    ex.crates.get(cr).map_or(2021, |c| c.edition)
}

/// Whether the definition of macro `m` carries `#[allow_internal_unstable(.., edition_panic, ..)]`.
fn edition_panic(ex: &Expander, m: u32) -> bool {
    let node = ex.macros[m as usize].def_node;
    if node == NONE || node as usize >= ex.arena.len() {
        return false;
    }
    let a = &ex.arena;
    a.children(node as usize).any(|c| {
        a.kind(c) == crate::arena::k::ATTR
            && ex.syms.text(&ex.src, a.payload[c]) == b"allow_internal_unstable"
            && {
                let (lo, hi) = ex.attr_content(c);
                (lo..hi).any(|i| {
                    ex.toks.kind[i] == kind::IDENT
                        && ex.syms.text(&ex.src, ex.toks.aux[i]) == b"edition_panic"
                })
            }
    })
}

/// If `lo..hi` (after trimming an optional trailing comma and invisible macro-arg parens) is a single string literal
/// with no `{` or `}` formatting characters, returns its token index so `panic!` / `assert!` / `unreachable!` can call
/// `$crate::panicking::panic` directly without a `const_format_args!` expansion round.
fn plain_no_brace_str(ex: &Expander, lo: usize, mut hi: usize) -> Option<usize> {
    let t = &ex.toks;
    if hi > lo + 1 && t.kind[hi - 1] == kind::PUNCT && t.aux[hi - 1] == b',' as u32 {
        hi -= 1;
    }
    let (lo, hi) = ex.strip_invis_parens(lo, hi);
    if hi != lo + 1 || !matches!(t.kind[lo], kind::LIT_STR | kind::LIT_RAW_STR) {
        return None;
    }
    let raw = ex.src.text(t.lo[lo], t.hi[lo]);
    if raw.contains(&b'{') || raw.contains(&b'}') {
        return None;
    }
    Some(lo)
}

/// Whether `tpl` contains only positional/escaped format placeholders (no implicit named captures like `{x}` or
/// `{:w$}` that depend on the template token's syntax context), and no malformed unmatched braces.
fn template_has_no_implicit_captures(tpl: &str) -> bool {
    let b = tpl.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'{' if b.get(i + 1) == Some(&b'{') => i += 2,
            b'}' if b.get(i + 1) == Some(&b'}') => i += 2,
            b'}' => return false,
            b'{' => {
                let Some(rel) = b[i + 1..].iter().position(|&c| c == b'}') else {
                    return false;
                };
                let body = &b[i + 1..i + 1 + rel];
                let (arg, spec) = match body.iter().position(|&c| c == b':') {
                    Some(c) => (&body[..c], &body[c + 1..]),
                    None => (body, &[][..]),
                };
                let arg = arg.trim_ascii();
                if (!arg.is_empty() && !arg.iter().all(|c| c.is_ascii_digit())) || spec.contains(&b'$') {
                    return false;
                }
                i += 2 + rel;
            }
            _ => i += 1,
        }
    }
    true
}

/// `panic!` before edition 2021 (std's and core's `panic_2015`): one argument is the payload itself, not a format
/// string (`panic!("{foo}")` panics with that text, `panic!(s)` with `s`), `("{}", x)` is `panic_display(&x)`.
/// Returns false for the other forms (formatted as in 2021).
fn panic_2015(ex: &Expander, p: &mut BuiltinPlan, m: u32, call: &Call, std: bool) -> bool {
    let (lo, hi) = call.args;
    let parts = split_exprs(&ex.toks, lo, hi);
    let t = &ex.toks;
    let is_lit = |(a, b): (usize, usize)| b == a + 1 && matches!(t.kind[a], kind::LIT_STR | kind::LIT_RAW_STR);
    let empty_braces = |(a, b): (usize, usize)| is_lit((a, b)) && ex.src.text(t.lo[a], t.hi[a]) == b"\"{}\"";
    let mut e = Emit::new(ex, p, call, m);
    match parts.as_slice() {
        [] if std => emit!(e; @crate::rt::begin_panic(@str("explicit panic"))),
        &[one] => {
            let path: &[&str] = if std {
                &["rt", "begin_panic"]
            } else if is_lit(one) {
                &["panicking", "panic"]
            } else {
                &["panicking", "panic_str_2015"]
            };
            emit!(e; { @{ e.crate_path(path); }(@copy(one.0, one.1)); });
        }
        &[fmt, arg] if empty_braces(fmt) => {
            let path = if std { &["rt", "panic_display"] } else { &["panicking", "panic_display"] };
            emit!(e; { @{ e.crate_path(path); }(&@copy(arg.0, arg.1)); });
        }
        _ => return false,
    }
    true
}

pub fn expand(ex: &Expander, p: &mut BuiltinPlan, m: u32, id: u32, call: &Call) -> Result<(), String> {
    let (lo, hi) = call.args;
    if matches!(id, BI_STD_PANIC | BI_CORE_PANIC)
        && call_edition(ex, call) < 2021
        && panic_2015(ex, p, m, call, id == BI_STD_PANIC)
    {
        return Ok(());
    }
    match id {
        BI_STD_PANIC => {
            let mut e = Emit::new(ex, p, call, m);
            if lo == hi {
                emit!(e; @crate::rt::panic_fmt(@crate::const_format_args!(@str("explicit panic"))));
            } else {
                // As core's `panic_2021!`: a block with the call as a statement.
                emit!(e; { @{ panic_fmt_at(&mut e, &["rt", "panic_fmt"], lo, hi, None); }; });
            }
        }
        BI_CORE_PANIC => {
            let mut e = Emit::new(ex, p, call, m);
            if lo == hi {
                emit!(e; @crate::panicking::panic(@str("explicit panic")));
            } else if let Some(lit) = plain_no_brace_str(ex, lo, hi) {
                emit!(e; @crate::panicking::panic(@copy(lit, lit + 1)));
            } else {
                panic_fmt(&mut e, lo, hi, None);
            }
        }
        BI_UNREACHABLE => {
            const PREFIX: &str = "internal error: entered unreachable code: ";
            let parts = split_exprs(&ex.toks, lo, hi);
            let mut e = Emit::new(ex, p, call, m);
            if parts.len() == 1 && call_edition(ex, call) < 2021 {
                // `unreachable_2015!($msg)`: the message is displayed, not a format string.
                emit!(e; { @crate::panicking::unreachable_display(&@copy(parts[0].0, parts[0].1)); });
            } else if lo == hi {
                emit!(e; @crate::panicking::panic(@str("internal error: entered unreachable code")));
            } else if parts.len() == 1
                && let Some(lit) = plain_no_brace_str(ex, parts[0].0, parts[0].1)
                && let Some(msg) = unquote(ex.src.text(ex.toks.lo[lit], ex.toks.hi[lit]), ex.toks.kind[lit])
            {
                emit!(e; @crate::panicking::panic(@str(&format!("{PREFIX}{msg}"))));
            } else if let Some(&(p0, p1)) = parts.first()
                && let (f0, f1) = ex.strip_invis_parens(p0, p1)
                && f1 == f0 + 1
                && matches!(ex.toks.kind[f0], kind::LIT_STR | kind::LIT_RAW_STR)
                && let Some(tpl) = unquote(ex.src.text(ex.toks.lo[f0], ex.toks.hi[f0]), ex.toks.kind[f0])
                && template_has_no_implicit_captures(&tpl)
            {
                // Fold the prefix directly into the template so `const_format_args!` does not wrap a nested
                // `$crate::format_args!` (eliminates the serial `eager_format_args` fallback and extra round).
                let combined = format!("{PREFIX}{tpl}");
                if parts.len() == 1 {
                    emit!(e; @crate::panicking::panic_fmt(@crate::const_format_args!(@str(&combined))));
                } else {
                    emit!(e; @crate::panicking::panic_fmt(@crate::const_format_args!(@str(&combined), @copy(parts[1].0, hi))));
                }
            } else {
                panic_fmt(&mut e, lo, hi, Some(PREFIX));
            }
        }
        BI_ASSERT => {
            let parts = split_exprs(&ex.toks, lo, hi);
            let cond = *parts.first().ok_or("macro requires a boolean expression as an argument")?;
            if parts.len() == 1 && super::asserting::enabled(ex, call) {
                super::asserting::expand(ex, p, m, call, cond, call_edition(ex, call) < 2021);
                return Ok(());
            }
            let mut e = Emit::new(ex, p, call, m);
            emit!(e; if !(@copy(cond.0, cond.1)) { @{
                if parts.len() == 1 {
                    let text = crate::print_expr::expr_to_string(&ex.toks, &ex.src, &ex.syms, cond.0, cond.1);
                    emit!(e; @crate::panicking::panic(@str(&format!("assertion failed: {text}"))));
                } else if call_edition(ex, call) < 2021 {
                    // Before 2021 the message goes to the `panic!` in scope at the call (std's or core's), which takes
                    // one argument as it is (`assert!(c, "{}",)` panics with `{}`).
                    e.ident_in("panic", e.call_ctx);
                    emit!(e; !(@copy(parts[1].0, hi)););
                } else if parts.len() == 2
                    && let Some(lit) = plain_no_brace_str(ex, parts[1].0, parts[1].1)
                {
                    emit!(e; @crate::panicking::panic(@copy(lit, lit + 1)));
                } else {
                    panic_fmt(&mut e, parts[1].0, hi, None);
                }
            } });
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// `$crate::panicking::panic_fmt($crate::const_format_args!(args))`, with an optional message prefix.
fn panic_fmt(e: &mut Emit, lo: usize, hi: usize, prefix: Option<&str>) {
    panic_fmt_at(e, &["panicking", "panic_fmt"], lo, hi, prefix)
}

/// `$crate::<path>($crate::const_format_args!(args))`, with an optional message prefix.
fn panic_fmt_at(e: &mut Emit, path: &[&str], lo: usize, hi: usize, prefix: Option<&str>) {
    emit!(e; @{ e.crate_path(path); }(@crate::const_format_args!(@{
        match prefix {
            Some(p) => emit!(e; @str(&format!("{p}{{}}")), @crate::format_args!(@copy(lo, hi))),
            None => e.copy(lo, hi),
        }
    })));
}
