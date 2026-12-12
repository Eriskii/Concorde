//! `panic!`, `unreachable!`, `assert!`: rewritten to calls into `panicking` (edition 2021 semantics: the message is
//! always a `format_args`). The library path is `$crate` of the macro's crate, so inside core it is core's own; std's
//! `panic!` goes through `$crate::rt::panic_fmt` (std has no `panicking::panic_fmt`; `rt` re-exports core's).

use super::emit::*;
use super::*;

pub fn expand(ex: &Expander, p: &mut BuiltinPlan, m: u32, id: u32, call: &Call) -> Result<(), String> {
    let (lo, hi) = call.args;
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
            let mut e = Emit::new(ex, p, call, m);
            if lo == hi {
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
            let text = crate::print::tokens_to_string(&ex.toks, &ex.src, &ex.syms, cond.0, cond.1);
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
