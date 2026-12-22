//! Item-position builtins: `cfg_select!`, `include!`, and the ones that only record (`global_asm!`, `asm!`).

use super::emit::*;
use super::*;
use crate::cfg::CfgCx;

/// Evaluates `cfg_select!(pred => { .. }, ...)` against the calling crate's `CfgSet` and returns the winning arm's
/// token range (read-only: safe to run in parallel during `plan_builtin`).
pub(crate) fn eval_cfg_select(ex: &Expander, call: &Call) -> Result<Option<std::ops::Range<usize>>, String> {
    let (lo, hi) = call.args;
    let t = &ex.toks;
    let cr = if call.node == NONE { 0 } else { ex.crate_of(call.node) as usize };
    let mut i = lo;
    while i < hi {
        // predicate `=>` { tokens }
        let mut j = i;
        while j < hi
            && !(t.kind[j] == kind::PUNCT
                && t.aux[j] == b'=' as u32
                && j + 1 < hi
                && t.aux[j + 1] == b'>' as u32)
        {
            j = if kind::is_open(t.kind[j]) { group_end(&t.view(), j, hi) + 1 } else { j + 1 };
        }
        if j + 2 >= hi {
            return Err("cfg_select!: expected `=> ..`".into());
        }
        // The arm is `{ tokens }` or, in expression/type position, an expression or type up to a depth-0 `,`.
        let (body, next) = if t.kind[j + 2] == kind::OPEN_BRACE {
            // A `,` may follow the braces (`a => { .. }, _ => { .. }`).
            let close = group_end(&t.view(), j + 2, hi);
            let comma = close + 1 < hi && t.kind[close + 1] == kind::PUNCT && t.aux[close + 1] == b',' as u32;
            (j + 3..close, close + 1 + comma as usize)
        } else {
            let rec = crate::frag::Rec { v: t.view(), end: hi };
            let at_comma_or_end = |e: u32| {
                e != NONE
                    && ((e as usize) == hi
                        || (t.kind[e as usize] == kind::PUNCT && t.aux[e as usize] == b',' as u32))
            };
            let e_expr = crate::frag::expr::skip_expr(&rec, j + 2);
            let e_ty = crate::frag::ty::skip_ty(&rec, j + 2);
            let end = match (at_comma_or_end(e_expr), at_comma_or_end(e_ty)) {
                (true, true) => e_expr.max(e_ty) as usize,
                (true, false) => e_expr as usize,
                (false, true) => e_ty as usize,
                (false, false) => {
                    let mut e = j + 2;
                    while e < hi && !(t.kind[e] == kind::PUNCT && t.aux[e] == b',' as u32) {
                        e = if kind::is_open(t.kind[e]) { group_end(&t.view(), e, hi) + 1 } else { e + 1 };
                    }
                    e
                }
            };
            (j + 2..end, (end + 1).min(hi))
        };
        let wildcard = j == i + 1
            && t.kind[i] == kind::IDENT
            && t.flags[i] & F_RAW == 0
            && t.aux[i] == concorde_lex::sym::UNDERSCORE;
        let cx = CfgCx { t, src: &ex.src, syms: &ex.syms };
        let holds = wildcard || cx.eval(&ex.crates[cr].cfg, i, j).map_err(|e| e.0)?;
        if holds {
            return Ok(Some(body));
        }
        i = next;
    }
    Ok(None)
}

/// Plans `cfg_select!` into `p` (allocating 0 hygiene contexts, matching `builtin_ctxs(BI_CFG_SELECT) == 0`).
pub(crate) fn plan_cfg_select(ex: &Expander, p: &mut BuiltinPlan, call: &Call) -> Result<(), String> {
    if let Some(body) = eval_cfg_select(ex, call)? {
        p.copy_range(body.start, body.end);
    }
    Ok(())
}

/// Plans `naked_asm!` (`loop { }`, allocating 0 hygiene contexts, matching `builtin_ctxs(BI_NAKED_ASM) == 0`).
pub(crate) fn plan_naked_asm(ex: &Expander, p: &mut BuiltinPlan, call: &Call) -> Result<(), String> {
    let t = call.path_tok as usize;
    let (sl, sh, ctx) = (ex.toks.lo[t], ex.toks.hi[t], ex.toks.ctx[t]);
    p.push_tok(kind::IDENT, 0, sl, sh, concorde_lex::sym::KW_LOOP, ctx);
    p.push_tok(kind::OPEN_BRACE, 0, sl, sh, b'{' as u32, 0);
    p.push_tok(kind::CLOSE_BRACE, 0, sl, sh, b'}' as u32, 0);
    Ok(())
}

/// Resolves and reads the file referenced by an `include!(...)` call (read-only: safe to run in parallel).
pub(crate) fn read_include(ex: &Expander, call: &Call) -> Result<(std::path::PathBuf, Vec<u8>), String> {
    let (lo, hi) = call.args;
    let parts = split_commas(&ex.toks, lo, hi);
    if parts.is_empty() {
        return Err("include! takes 1 argument".into());
    }
    let rel = lit::arg_string(ex, call, parts[0].0, parts[0].1)?;
    ex.read_relative(call.path_tok as usize, &rel)
}

pub fn expand(ex: &mut Expander, m: u32, id: u32, call: &Call) -> Result<(), String> {
    let _ = m;
    match id {
        BI_CFG_SELECT => {
            if let Some(body) = eval_cfg_select(ex, call)? {
                ex.toks.copy_range(body.start, body.end);
            }
            Ok(())
        }
        BI_INCLUDE => {
            let (path, bytes) = read_include(ex, call)?;
            let (a, b) = ex.add_source(path, bytes)?;
            // The included text is in the including crate's edition.
            let cr = if call.node == NONE { 0 } else { ex.crate_of(call.node) as usize };
            let edition = ex.crates[cr].edition;
            let t = &mut ex.toks;
            concorde_lex::mark_edition(&t.kind[a..b], &mut t.flags[a..b], &t.aux[a..b], edition);
            Ok(())
        }
        BI_ASM => super::asm::expand(ex, m, call),
        // Recorded by the driver, no output.
        BI_GLOBAL_ASM => Ok(()),
        // `naked_asm!` always diverges (`!`), e.g. `compiler_builtins::aarch64_outline_atomics` on Linux ARM64.
        BI_NAKED_ASM => {
            let t = call.path_tok as usize;
            let (sl, sh, ctx) = (ex.toks.lo[t], ex.toks.hi[t], ex.toks.ctx[t]);
            ex.toks.push(kind::IDENT, 0, sl, sh, concorde_lex::sym::KW_LOOP, ctx);
            ex.toks.push(kind::OPEN_BRACE, 0, sl, sh, b'{' as u32, 0);
            ex.toks.push(kind::CLOSE_BRACE, 0, sl, sh, b'}' as u32, 0);
            Ok(())
        }
        _ => unreachable!(),
    }
}
