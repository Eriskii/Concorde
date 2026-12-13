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
        a.kind(c) == crate::arena::k::ATTR && ex.sym_text(a.payload[c]) == "allow_internal_unstable" && {
            let (lo, hi) = ex.attr_content(c);
            (lo..hi).any(|i| ex.toks.kind[i] == kind::IDENT && ex.sym_text(ex.toks.aux[i]) == "edition_panic")
        }
    })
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
        [] if std => {
            e.crate_path(&["rt", "begin_panic"]);
            e.open('(');
            e.str_lit("explicit panic");
            e.close(')');
        }
        &[one] => {
            e.open('{');
            if std {
                e.crate_path(&["rt", "begin_panic"]);
            } else if is_lit(one) {
                e.crate_path(&["panicking", "panic"]);
            } else {
                e.crate_path(&["panicking", "panic_str_2015"]);
            }
            e.open('(');
            e.copy(one.0, one.1);
            e.close(')');
            e.punct(';', false);
            e.close('}');
        }
        &[fmt, arg] if empty_braces(fmt) => {
            e.open('{');
            e.crate_path(if std { &["rt", "panic_display"] } else { &["panicking", "panic_display"] });
            e.open('(');
            e.punct('&', false);
            e.copy(arg.0, arg.1);
            e.close(')');
            e.punct(';', false);
            e.close('}');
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
                e.crate_path(&["rt", "panic_fmt"]);
                e.open('(');
                e.dollar_crate();
                e.colons();
                e.ident("const_format_args");
                e.punct('!', false);
                e.open('(');
                e.str_lit("explicit panic");
                e.close(')');
                e.close(')');
            } else {
                // As core's `panic_2021!`: a block with the call as a statement.
                e.open('{');
                panic_fmt_at(&mut e, &["rt", "panic_fmt"], lo, hi, None);
                e.punct(';', false);
                e.close('}');
            }
        }
        BI_CORE_PANIC => {
            let mut e = Emit::new(ex, p, call, m);
            if lo == hi {
                e.crate_path(&["panicking", "panic"]);
                e.open('(');
                e.str_lit("explicit panic");
                e.close(')');
            } else {
                panic_fmt(&mut e, lo, hi, None);
            }
        }
        BI_UNREACHABLE => {
            let parts = split_exprs(&ex.toks, lo, hi);
            let mut e = Emit::new(ex, p, call, m);
            if parts.len() == 1 && call_edition(ex, call) < 2021 {
                // `unreachable_2015!($msg)`: the message is displayed, not a format string.
                e.open('{');
                e.crate_path(&["panicking", "unreachable_display"]);
                e.open('(');
                e.punct('&', false);
                e.copy(parts[0].0, parts[0].1);
                e.close(')');
                e.punct(';', false);
                e.close('}');
            } else if lo == hi {
                e.crate_path(&["panicking", "panic"]);
                e.open('(');
                e.str_lit("internal error: entered unreachable code");
                e.close(')');
            } else {
                panic_fmt(&mut e, lo, hi, Some("internal error: entered unreachable code: "));
            }
        }
        BI_ASSERT => {
            let parts = split_exprs(&ex.toks, lo, hi);
            let cond = *parts.first().ok_or("macro requires a boolean expression as an argument")?;
            if parts.len() == 1 && super::asserting::enabled(ex, call) {
                super::asserting::expand(ex, p, m, call, cond, call_edition(ex, call) < 2021);
                return Ok(());
            }
            let text = crate::print_expr::expr_to_string(&ex.toks, &ex.src, &ex.syms, cond.0, cond.1);
            let mut e = Emit::new(ex, p, call, m);
            e.ident("if");
            e.punct('!', false);
            e.open('(');
            e.copy(cond.0, cond.1);
            e.close(')');
            e.open('{');
            if parts.len() == 1 {
                e.crate_path(&["panicking", "panic"]);
                e.open('(');
                e.str_lit(&format!("assertion failed: {text}"));
                e.close(')');
            } else if call_edition(ex, call) < 2021 {
                // Before 2021 the message goes to the `panic!` in scope at the call (std's or core's), which takes
                // one argument as it is (`assert!(c, "{}",)` panics with `{}`).
                e.ident_in("panic", e.call_ctx);
                e.punct('!', false);
                e.open('(');
                e.copy(parts[1].0, hi);
                e.close(')');
                e.punct(';', false);
            } else {
                panic_fmt(&mut e, parts[1].0, hi, None);
            }
            e.close('}');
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
    e.crate_path(path);
    e.open('(');
    e.dollar_crate();
    e.colons();
    e.ident("const_format_args");
    e.punct('!', false);
    e.open('(');
    match prefix {
        Some(p) => {
            e.str_lit(&format!("{p}{{}}"));
            e.punct(',', false);
            e.dollar_crate();
            e.colons();
            e.ident("format_args");
            e.punct('!', false);
            e.open('(');
            e.copy(lo, hi);
            e.close(')');
        }
        None => e.copy(lo, hi),
    }
    e.close(')');
    e.close(')');
}
