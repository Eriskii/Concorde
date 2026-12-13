//! `assert!(cond)` under `#![feature(generic_assert)]` (rustc's `assert/context.rs`): the panic message names the
//! condition's single-segment paths with their values, "Assertion failed: {cond}\nWith captures:\n  x = {:?}\n",
//! captured through `core::asserting` (autoref specialization: a `Copy + Debug` value is copied, any other prints
//! `N/A`). Each captured path `x` becomes `__local_bindN` (`let __local_bindN = &x;` before the test), read as
//! `(*__local_bindN)` and captured after the test failed when an operator that does not consume its operands holds
//! it (comparisons, `&`, `*`), else as `(*{ try_capture; __local_bindN })` where it stands.
//!
//! The condition's tree is recovered from its tokens by a small precedence parser (`assert_tree.rs`) that knows only what
//! rustc's `manage_cond_expr` walks: which subexpressions it visits (not callees, method receivers, field bases,
//! closures, blocks, macro calls or `let` patterns) and whether each operator consumes its operands. A condition it
//! cannot follow gets the message without captures, which is still a correct program.

use super::assert_tree::Tree;
use super::emit::*;
use super::*;
use crate::frag::Rec;

/// A captured path: its tokens, its index, whether it is captured where it stands, and whether it is a shorthand field.
struct Site {
    lo: usize,
    hi: usize,
    idx: usize,
    consumed: bool,
    short: bool,
}

/// The captures of condition `lo..hi`, empty when the parser cannot follow it.
fn captures(ex: &Expander, lo: usize, hi: usize) -> Vec<Site> {
    let mut t = Tree { r: Rec { v: ex.toks.view(), end: hi }, nodes: vec![], depth: 0 };
    let Some((root, end)) = t.expr(lo, 0, false) else { return vec![] };
    if end != hi {
        return vec![];
    }
    // A name is captured once (rustc's `paths`, by identifier and hygiene); its other uses stay as written.
    let mut seen: Vec<(u32, u32)> = vec![];
    let mut sites = vec![];
    for (lo, hi, consumed, short) in t.walk(root) {
        let key = (ex.toks.aux[lo], ex.toks.ctx[lo]);
        if !seen.contains(&key) {
            seen.push(key);
            sites.push(Site { lo, hi, idx: sites.len(), consumed, short });
        }
    }
    sites
}

/// `(&$crate::asserting::Wrapper(__local_bindN)).try_capture(&mut __captureN);`
fn try_capture(e: &mut Emit, n: usize) {
    e.open('(');
    e.punct('&', false);
    e.crate_path(&["asserting", "Wrapper"]);
    e.open('(');
    e.ident(&format!("__local_bind{n}"));
    e.close(')');
    e.close(')');
    e.punct('.', false);
    e.ident("try_capture");
    e.open('(');
    e.punct('&', false);
    e.ident("mut");
    e.ident(&format!("__capture{n}"));
    e.close(')');
    e.punct(';', false);
}

/// Expands `assert!(cond)` with captures (`cond` = `lo..hi`, the call's only argument). `pre2021`: the message goes
/// to the `panic!` in scope at the call, as rustc's `panic_path` before 2021.
pub fn expand(ex: &Expander, p: &mut BuiltinPlan, m: u32, call: &Call, (lo, hi): (usize, usize), pre2021: bool) {
    let sites = captures(ex, lo, hi);
    let text = crate::print_expr::expr_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi);
    let mut msg = format!("Assertion failed: {}", text.replace('{', "{{").replace('}', "}}"));
    if !sites.is_empty() {
        msg.push_str("\nWith captures:\n");
        for s in &sites {
            msg.push_str(&format!("  {} = {{:?}}\n", ex.sym_text(ex.toks.aux[s.lo])));
        }
    }
    let mut e = Emit::new(ex, p, call, m);
    e.open('{');
    e.ident("use");
    e.crate_path(&["asserting"]);
    e.colons();
    e.open('{');
    e.ident("TryCaptureGeneric");
    e.punct(',', false);
    e.ident("TryCapturePrintable");
    e.close('}');
    e.punct(';', false);
    for s in &sites {
        e.ident("let");
        e.ident("mut");
        e.ident(&format!("__capture{}", s.idx));
        e.punct('=', false);
        e.crate_path(&["asserting", "Capture", "new"]);
        e.open('(');
        e.close(')');
        e.punct(';', false);
    }
    for s in &sites {
        e.ident("let");
        e.ident(&format!("__local_bind{}", s.idx));
        e.punct('=', false);
        e.punct('&', false);
        e.copy(s.lo, s.hi);
        e.punct(';', false);
    }
    e.ident("if");
    e.punct('!', false);
    e.open('(');
    let mut order: Vec<&Site> = sites.iter().collect();
    order.sort_by_key(|s| s.lo);
    let mut at = lo;
    for s in order {
        e.copy(at, s.lo);
        if s.short {
            e.copy(s.lo, s.hi);
            e.punct(':', false);
        }
        e.open('(');
        e.punct('*', false);
        if s.consumed {
            e.open('{');
            try_capture(&mut e, s.idx);
            e.ident(&format!("__local_bind{}", s.idx));
            e.close('}');
        } else {
            e.ident(&format!("__local_bind{}", s.idx));
        }
        e.close(')');
        at = s.hi;
    }
    e.copy(at, hi);
    e.close(')');
    e.open('{');
    for s in sites.iter().filter(|s| !s.consumed) {
        try_capture(&mut e, s.idx);
    }
    if pre2021 {
        e.ident_in("panic", e.call_ctx);
        e.punct('!', false);
        e.open('(');
    } else {
        e.crate_path(&["panicking", "panic_fmt"]);
        e.open('(');
        e.dollar_crate();
        e.colons();
        e.ident("const_format_args");
        e.punct('!', false);
        e.open('(');
    }
    e.str_lit(&msg);
    e.punct(',', false);
    for s in &sites {
        e.ident(&format!("__capture{}", s.idx));
        e.punct(',', false);
    }
    e.close(')');
    if !pre2021 {
        e.close(')');
    }
    e.punct(';', false);
    e.close('}');
    e.close('}');
}

/// Whether the crate of the call enables `generic_assert` (`#![feature(.., generic_assert, ..)]` on its root).
pub fn enabled(ex: &Expander, call: &Call) -> bool {
    if call.node == NONE {
        return false;
    }
    let flags = ex.generic_assert.get_or_init(|| {
        let Some(name) = ex.syms.peek(&ex.src, b"generic_assert") else { return vec![false; ex.crates.len()] };
        let feature = ex.syms.peek(&ex.src, b"feature");
        let a = &ex.arena;
        ex.crates
            .iter()
            .map(|c| {
                c.root != NONE
                    && (c.root as usize) < a.len()
                    && a.children(c.root as usize).any(|at| {
                        a.kind(at) == crate::arena::k::ATTR && Some(a.payload[at]) == feature && ex.dead[at] == 0 && {
                            let (lo, hi) = ex.attr_content(at);
                            (lo..hi).any(|i| ex.toks.kind[i] == kind::IDENT && ex.toks.aux[i] == name)
                        }
                    })
            })
            .collect()
    });
    flags.get(ex.crate_of(call.node) as usize).copied().unwrap_or(false)
}
