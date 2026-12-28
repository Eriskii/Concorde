//! The `#[rustc_builtin_macro]` set. A builtin is identified by the name of its definition in core/std (or the name
//! in the attribute: `core_panic`, `std_panic`, `unreachable`).
//!
//! Handlers append their result tokens to the token buffer, like a transcriber. Builtins whose result is not
//! tokens (`format_args!`) produce a dedicated node in the body pass instead; see `FORMAT.md`. All but the
//! item-position ones (`items.rs`) only read the expander and record what they do in a `BuiltinPlan`
//! (`plan_builtin`), which `Expander::apply_builtin` applies: so the calls of a round can be planned on the pool and
//! applied in call order (`driver/calls.rs`).

use crate::driver::Expander;
use crate::tok::*;

pub mod asm;
mod assert_tree;
mod asserting;
mod emit;
pub mod format;
mod items;
mod iter;
pub(crate) mod lit;
mod panics;
mod quote;
pub mod types;
pub use emit::{BuiltinPlan, Emit, PTok, split_commas, unquote};
pub(crate) use emit::{emit, push_quoted_str_bytes};
pub use format::FormatArgs;
pub(crate) use items::read_include;

macro_rules! builtins {
    ($($id:ident = $n:expr => $name:expr),* $(,)?) => {
        $(pub const $id: u32 = $n;)*
        pub fn builtin_id(name: &str) -> u32 {
            match name { $($name => $id,)* _ => 0 }
        }
        pub fn builtin_name(id: u32) -> &'static str {
            match id { $($id => $name,)* _ => "?" }
        }
    };
}

builtins! {
    BI_ASM = 1 => "asm", BI_GLOBAL_ASM = 2 => "global_asm", BI_NAKED_ASM = 3 => "naked_asm",
    BI_CFG = 4 => "cfg", BI_CFG_SELECT = 5 => "cfg_select", BI_COLUMN = 6 => "column",
    BI_COMPILE_ERROR = 7 => "compile_error", BI_CONCAT = 8 => "concat", BI_CONCAT_IDENTS = 9 => "concat_idents",
    BI_CONST_FORMAT_ARGS = 10 => "const_format_args", BI_ENV = 11 => "env", BI_FILE = 12 => "file",
    BI_FORMAT_ARGS = 13 => "format_args", BI_FORMAT_ARGS_NL = 14 => "format_args_nl", BI_INCLUDE = 15 => "include",
    BI_INCLUDE_BYTES = 16 => "include_bytes", BI_INCLUDE_STR = 17 => "include_str", BI_LINE = 18 => "line",
    BI_LOG_SYNTAX = 19 => "log_syntax", BI_MODULE_PATH = 20 => "module_path", BI_OPTION_ENV = 21 => "option_env",
    BI_STRINGIFY = 22 => "stringify", BI_TRACE_MACROS = 23 => "trace_macros", BI_UNREACHABLE = 24 => "unreachable",
    BI_CORE_PANIC = 25 => "core_panic", BI_STD_PANIC = 26 => "std_panic", BI_ASSERT = 27 => "assert",
    BI_PATTERN_TYPE = 28 => "pattern_type", BI_ITER = 29 => "iter", BI_VIEW_TYPE = 30 => "view_type",
    BI_CFG_ACCESSIBLE = 31 => "cfg_accessible", BI_CFG_EVAL = 32 => "cfg_eval", BI_DEFINE_OPAQUE = 33 => "define_opaque",
    BI_MATCHES = 34 => "matches", BI_CONCAT_BYTES = 35 => "concat_bytes", BI_QUOTE = 36 => "quote",
    BI_FIELD_OF = 37 => "field_of", BI_TYPE_ASCRIBE = 38 => "type_ascribe",
    // Attribute-like.
    BI_DERIVE = 50 => "derive", BI_DERIVE_CONST = 51 => "derive_const", BI_TEST = 52 => "test", BI_BENCH = 53 => "bench",
    BI_TEST_CASE = 54 => "test_case", BI_GLOBAL_ALLOCATOR = 55 => "global_allocator",
    BI_ALLOC_ERROR_HANDLER = 56 => "alloc_error_handler", BI_CONTRACTS_ENSURES = 57 => "contracts_ensures",
    BI_CONTRACTS_REQUIRES = 58 => "contracts_requires", BI_EII = 59 => "eii", BI_UNSAFE_EII = 60 => "unsafe_eii",
    BI_EII_DECLARATION = 61 => "eii_declaration", BI_AUTODIFF_FORWARD = 62 => "autodiff_forward",
    BI_AUTODIFF_REVERSE = 63 => "autodiff_reverse", BI_OFFLOAD_KERNEL = 64 => "offload_kernel",
    // Derives.
    BI_CLONE = 100 => "Clone", BI_COPY = 101 => "Copy", BI_DEBUG = 102 => "Debug", BI_PARTIAL_EQ = 103 => "PartialEq",
    BI_EQ = 104 => "Eq", BI_PARTIAL_ORD = 105 => "PartialOrd", BI_ORD = 106 => "Ord", BI_HASH = 107 => "Hash",
    BI_DEFAULT = 108 => "Default", BI_CONST_PARAM_TY = 109 => "ConstParamTy", BI_COERCE_POINTEE = 110 => "CoercePointee",
    BI_REBORROW = 111 => "Reborrow", BI_COERCE_SHARED = 112 => "CoerceShared", BI_FROM = 113 => "From",
}

/// Where a builtin call is.
#[derive(Clone, Copy, Debug)]
pub struct Call {
    /// The invocation node (`NONE` when expanding outside an arena, as the unit tests do).
    pub node: u32,
    /// Argument tokens (inside the delimiters).
    pub args: (usize, usize),
    /// First token of the macro path, and its context.
    pub path_tok: u32,
}

/// Expands a bang builtin of macro `m`: appends the result tokens to `ex.toks`.
pub fn expand_builtin(ex: &mut Expander, m: u32, id: u32, call: &Call) -> Result<(), String> {
    if is_item(id) {
        if id == BI_INCLUDE || id == BI_ASM {
            let mut call = *call;
            let scratch = ex.toks.len();
            let eager = if id == BI_INCLUDE { eager_args(ex, &call)? } else { eager_asm_args(ex, &call)? };
            if let Some(args) = eager {
                call.args = args;
            }
            let out = ex.toks.len();
            let r = items::expand(ex, m, id, &call);
            if out > scratch {
                ex.toks.move_down(out, scratch);
            }
            return r.map_err(|e| e.strip_prefix(EAGER).map(str::to_string).unwrap_or(e));
        }
        return items::expand(ex, m, id, call);
    }
    let mut call = *call;
    let scratch = ex.toks.len();
    if matches!(
        id,
        BI_CONCAT | BI_CONCAT_BYTES | BI_ENV | BI_OPTION_ENV | BI_INCLUDE_STR | BI_INCLUDE_BYTES | BI_COMPILE_ERROR
    ) && let Some(args) = eager_args(ex, &call)?
    {
        call.args = args;
    } else if matches!(id, BI_FORMAT_ARGS | BI_FORMAT_ARGS_NL | BI_CONST_FORMAT_ARGS)
        && let Some(args) = eager_format_args(ex, &call)?
    {
        call.args = args;
    }
    let out = ex.toks.len();
    let mut p = BuiltinPlan::new(ex.hyg.ctx.len() as u32);
    let r = plan_builtin(ex, m, id, &call, &mut p);
    ex.apply_builtin(&mut p);
    // The output follows the call's tokens directly: the eager expansions' tokens before it are dropped.
    if out > scratch {
        ex.toks.move_down(out, scratch);
    }
    r.map_err(|e| e.strip_prefix(EAGER).map(str::to_string).unwrap_or(e))
}

/// The start of the error of a builtin that found a call of a macro among its arguments: the callers expand it in
/// place (`expand_builtin`), which expands such calls first (`eager_args`), instead of using the plan.
pub const EAGER: &str = "eager: ";

/// Eagerly expands a single argument range `a..b` (a user macro or function-like proc macro call, repeatedly up to
/// 128 rounds, and any such macro nested inside an eager builtin call like `concat!(mac!(), ...)`). Returns `None`
/// when nothing expanded.
fn eager_one_arg(ex: &mut Expander, node: u32, a: usize, b: usize) -> Result<Option<(usize, usize)>, String> {
    let (mut x, mut y) = (a, b);
    let mut any = false;
    // A macro whose output is a call of itself expands at most this often here.
    for _ in 0..128 {
        let Some((m, inner)) = user_call(ex, node, x, y) else { break };
        if ex.pm_is(m) {
            if ex.pm.as_ref().is_some_and(|p| p.hold) {
                return Err("proc macro held".into());
            }
            (x, y) = ex.pm_bang(node, m, &inner)?;
        } else {
            let start = ex.toks.len();
            ex.expand_call(m, &inner, None, false)?;
            (x, y) = (start, ex.toks.len());
        }
        any = true;
    }
    // Also eagerly expand user-macro arguments nested inside `concat!(include_str!(mac!()), ...)`.
    if let Some((open, inner_call)) = eager_builtin_call(ex, node, x, y)
        && let Some((ia, ib)) = eager_args(ex, &inner_call)?
    {
        let start = ex.toks.len();
        let (xs, ys) = ex.strip_invis_parens(x, y);
        ex.toks.copy_range(xs, open + 1);
        ex.toks.copy_range(ia, ib);
        ex.toks.copy_range(ys - 1, ys);
        (x, y) = (start, ex.toks.len());
        any = true;
    }
    Ok(any.then_some((x, y)))
}

/// rustc expands the macro calls among the arguments of `concat!`, `env!`, `include_str!` and the like before it reads
/// them (`concat!(foo!(), "bar")` with `foo!()` expanding to `foo2!()`, which expands to `"foo"`): the arguments with
/// each call of a `macro_rules!` or `macro` replaced by its output, expanded again while that is such a call, appended
/// to the token buffer. `None` when no argument is one.
fn eager_args(ex: &mut Expander, call: &Call) -> Result<Option<(usize, usize)>, String> {
    let (lo, hi) = call.args;
    let parts = split_commas(&ex.toks, lo, hi);
    let mut ranges = Vec::with_capacity(parts.len());
    let mut any = false;
    for &(a, b) in &parts {
        if let Some(r) = eager_one_arg(ex, call.node, a, b)? {
            ranges.push(r);
            any = true;
        } else {
            ranges.push((a, b));
        }
    }
    ex.last = Default::default();
    if !any {
        return Ok(None);
    }
    let start = ex.toks.len();
    for (i, &(a, b)) in ranges.iter().enumerate() {
        if i > 0 {
            // The comma that ended the part before.
            ex.toks.copy_range(parts[i - 1].1, parts[i - 1].1 + 1);
        }
        ex.toks.copy_range(a, b);
    }
    Ok(Some((start, ex.toks.len())))
}

/// Eagerly expands the leading template arguments of an `asm!(...)` call (e.g. `num-bigint`'s `asm!(div!(), ...)`)
/// while leaving all operand expressions untouched.
fn eager_asm_args(ex: &mut Expander, call: &Call) -> Result<Option<(usize, usize)>, String> {
    let (lo, hi) = call.args;
    let parts = split_commas(&ex.toks, lo, hi);
    let mut ranges = Vec::with_capacity(parts.len());
    let mut any = false;
    let mut in_templates = true;
    for &(a, b) in &parts {
        if in_templates && asm::is_template_arg(ex, a, b) {
            if let Some(r) = eager_one_arg(ex, call.node, a, b)? {
                ranges.push(r);
                any = true;
                continue;
            }
        } else {
            in_templates = false;
        }
        ranges.push((a, b));
    }
    ex.last = Default::default();
    if !any {
        return Ok(None);
    }
    let start = ex.toks.len();
    for (i, &(a, b)) in ranges.iter().enumerate() {
        if i > 0 {
            ex.toks.copy_range(parts[i - 1].1, parts[i - 1].1 + 1);
        }
        ex.toks.copy_range(a, b);
    }
    Ok(Some((start, ex.toks.len())))
}
/// template of any nested `format_args!` argument that `format::flatten` will inline — while leaving normal value
/// arguments untouched (`write!(f, csi!("{};{}H"), self.1 + 1, self.0 + 1)`).
fn eager_format_args(ex: &mut Expander, call: &Call) -> Result<Option<(usize, usize)>, String> {
    let (lo, hi) = call.args;
    let parts = emit::split_exprs(&ex.toks, lo, hi);
    let Some(&(f0, f1)) = parts.first() else { return Ok(None) };
    let mut ranges = Vec::with_capacity(parts.len());
    let mut any = false;
    if let Some(r) = eager_one_arg(ex, call.node, f0, f1)? {
        ranges.push(r);
        any = true;
    } else {
        ranges.push((f0, f1));
    }
    for &(a, b) in &parts[1..] {
        let expr_lo = if b > a + 2
            && ex.toks.kind[a] == kind::IDENT
            && ex.toks.kind[a + 1] == kind::PUNCT
            && ex.toks.aux[a + 1] == b'=' as u32
            && ex.toks.flags[a + 1] & F_JOINT == 0
        {
            a + 2
        } else {
            a
        };
        if let Some((ilo, ihi, _)) = format::inner_call(ex, call, expr_lo, b) {
            let inner = Call { node: call.node, args: (ilo, ihi), path_tok: call.path_tok };
            if let Some((ea, eb)) = eager_format_args(ex, &inner)? {
                let start = ex.toks.len();
                ex.toks.copy_range(a, ilo);
                ex.toks.copy_range(ea, eb);
                ex.toks.copy_range(ihi, b);
                ranges.push((start, ex.toks.len()));
                any = true;
                continue;
            }
        }
        ranges.push((a, b));
    }
    ex.last = Default::default();
    if !any {
        return Ok(None);
    }
    let start = ex.toks.len();
    for (i, &(a, b)) in ranges.iter().enumerate() {
        if i > 0 && parts[i - 1].1 < hi {
            ex.toks.copy_range(parts[i - 1].1, parts[i - 1].1 + 1);
        }
        ex.toks.copy_range(a, b);
    }
    Ok(Some((start, ex.toks.len())))
}

/// A nested eager builtin call (`concat!`, `include_str!`, `include_bytes!`, `env!`, `concat_bytes!`) spanning `lo..hi`:
/// returns `(open_delim_tok, Call)`.
fn eager_builtin_call(ex: &Expander, node: u32, lo: usize, hi: usize) -> Option<(usize, Call)> {
    let (lo, hi) = ex.strip_invis_parens(lo, hi);
    let (segs, global, open) = lit::call_path(ex, lo, hi)?;
    let bid = if node == crate::arena::NONE {
        builtin_id(&ex.sym_text(segs.last()?.0))
    } else {
        let m = ex.resolve_path(node, &segs, global)?;
        ex.macros[m as usize].builtin
    };
    if !matches!(bid, BI_CONCAT | BI_CONCAT_BYTES | BI_ENV | BI_INCLUDE_STR | BI_INCLUDE_BYTES) {
        return None;
    }
    Some((open, Call { node, args: (open + 1, hi - 1), path_tok: segs[0].1 }))
}

/// The call `path ! (..)` that tokens `lo..hi` are (through invisible groups), when its macro is not a builtin: the
/// macro and the call.
fn user_call(ex: &Expander, node: u32, mut lo: usize, mut hi: usize) -> Option<(u32, Call)> {
    // A call outside an arena (the unit tests) has no scope to resolve a macro in.
    if node == crate::arena::NONE {
        return None;
    }
    let t = &ex.toks;
    while hi > lo + 1 && t.flags[lo] & F_INVIS != 0 && t.flags[hi - 1] & F_INVIS != 0 {
        lo += 1;
        hi -= 1;
    }
    let global = t.kind.get(lo) == Some(&kind::PUNCT) && t.aux[lo] == b':' as u32;
    let mut i = if global { lo + 2 } else { lo };
    let mut segs = vec![];
    while i < hi && t.kind[i] == kind::IDENT {
        segs.push((t.aux[i], i as u32));
        i += 1;
        if i + 1 < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32 && t.aux[i + 1] == b':' as u32 {
            i += 2;
        } else {
            break;
        }
    }
    if segs.is_empty() || i + 2 >= hi || t.kind[i] != kind::PUNCT || t.aux[i] != b'!' as u32 {
        return None;
    }
    let open = i + 1;
    if !kind::is_open(t.kind[open]) || group_end(&t.view(), open, hi) != hi - 1 {
        return None;
    }
    let m = ex.resolve_path(node, &segs, global)?;
    if ex.macros[m as usize].builtin != 0 {
        return None;
    }
    Some((m, Call { node, args: (open + 1, hi - 1), path_tok: segs[0].1 }))
}

/// Whether an eager builtin call (`include!`, `asm!`, `concat!`, `format_args!`, ...) has an argument that resolves
/// to a function-like proc macro (directly or nested inside an eager builtin). Called only while `pm_hold(true)` is
/// active so such calls wait alongside direct proc-macro invocations instead of firing the host early.
pub(crate) fn has_held_pm_arg(ex: &Expander, id: u32, call: &Call) -> bool {
    fn arg_has_pm(ex: &Expander, node: u32, a: usize, b: usize, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        if let Some((m, _)) = user_call(ex, node, a, b) {
            return ex.pm_is(m);
        }
        if let Some((_, inner)) = eager_builtin_call(ex, node, a, b) {
            return split_commas(&ex.toks, inner.args.0, inner.args.1)
                .into_iter()
                .any(|(ia, ib)| arg_has_pm(ex, node, ia, ib, depth - 1));
        }
        false
    }
    match id {
        BI_INCLUDE
        | BI_ASM
        | BI_CONCAT
        | BI_CONCAT_BYTES
        | BI_ENV
        | BI_OPTION_ENV
        | BI_INCLUDE_STR
        | BI_INCLUDE_BYTES
        | BI_COMPILE_ERROR => split_commas(&ex.toks, call.args.0, call.args.1)
            .into_iter()
            .any(|(a, b)| arg_has_pm(ex, call.node, a, b, 8)),
        BI_FORMAT_ARGS | BI_FORMAT_ARGS_NL | BI_CONST_FORMAT_ARGS => {
            let parts = split_commas(&ex.toks, call.args.0, call.args.1);
            let Some(&(f0, f1)) = parts.first() else { return false };
            arg_has_pm(ex, call.node, f0, f1, 8)
        }
        _ => false,
    }
}

/// The item-position builtins (`items.rs`) that mutate `Expander` in place and are never planned.
pub fn is_item(id: u32) -> bool {
    matches!(id, BI_INCLUDE | BI_ASM)
}

/// Plans a bang builtin of macro `m` that is not an item-position one, for the context base `p.base`. On an error,
/// `p` holds what the call did before it (applied all the same, as an expansion in place would have done it).
pub fn plan_builtin(ex: &Expander, m: u32, id: u32, call: &Call, p: &mut BuiltinPlan) -> Result<(), String> {
    match id {
        BI_CFG_SELECT => items::plan_cfg_select(ex, p, call),
        BI_GLOBAL_ASM => Ok(()),
        BI_NAKED_ASM => items::plan_naked_asm(ex, p, call),
        BI_STRINGIFY | BI_CONCAT | BI_CFG | BI_LINE | BI_COLUMN | BI_FILE | BI_MODULE_PATH | BI_ENV | BI_OPTION_ENV
        | BI_INCLUDE_STR | BI_INCLUDE_BYTES | BI_CONCAT_IDENTS | BI_COMPILE_ERROR | BI_CONCAT_BYTES => {
            lit::expand(ex, p, m, id, call)
        }
        BI_FORMAT_ARGS | BI_FORMAT_ARGS_NL | BI_CONST_FORMAT_ARGS => format::expand(ex, p, m, id, call),
        BI_CORE_PANIC | BI_STD_PANIC | BI_UNREACHABLE | BI_ASSERT => panics::expand(ex, p, m, id, call),
        BI_PATTERN_TYPE => types::expand(ex, p, m, id, call),
        BI_VIEW_TYPE => types::view(ex, p, call),
        BI_FIELD_OF => types::field_of(ex, p, call),
        BI_TYPE_ASCRIBE => types::type_ascribe(ex, p, m, call),
        BI_ITER => iter::expand(ex, p, m, call),
        // `trace_macros!(..)` and `log_syntax!(..)` print nothing here (rustc prints to its own output while
        // compiling); they expand to nothing as an item and to `()` elsewhere (rustc's `DummyResult::any_valid`).
        BI_TRACE_MACROS | BI_LOG_SYNTAX => {
            let item =
                call.node != crate::arena::NONE && ex.arena.kind(call.node as usize) == crate::arena::k::MACRO_CALL;
            let mut e = Emit::new(ex, p, call, m);
            if !item {
                e.open('(');
                e.close(')');
            }
            Ok(())
        }
        BI_QUOTE => quote::expand(ex, p, m, call),
        _ => Err(format!("builtin macro `{}` is not implemented yet", builtin_name(id))),
    }
}
