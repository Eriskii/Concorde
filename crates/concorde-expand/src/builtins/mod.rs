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

mod emit;
pub mod format;
mod items;
mod lit;
mod panics;
mod quote;
pub mod types;
pub use emit::{BuiltinPlan, Emit, PTok, split_commas, unquote};
pub use format::FormatArgs;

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
    BI_MATCHES = 34 => "matches", BI_QUOTE = 35 => "quote",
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
        return items::expand(ex, m, id, call);
    }
    let mut p = BuiltinPlan::new(ex.hyg.ctx.len() as u32);
    let r = plan_builtin(ex, m, id, call, &mut p);
    ex.apply_builtin(&mut p);
    r
}

/// The item-position builtins (`items.rs`): expanded in place, never planned.
pub fn is_item(id: u32) -> bool {
    matches!(id, BI_CFG_SELECT | BI_INCLUDE | BI_GLOBAL_ASM | BI_ASM | BI_NAKED_ASM)
}

/// Plans a bang builtin of macro `m` that is not an item-position one, for the context base `p.base`. On an error,
/// `p` holds what the call did before it (applied all the same, as an expansion in place would have done it).
pub fn plan_builtin(ex: &Expander, m: u32, id: u32, call: &Call, p: &mut BuiltinPlan) -> Result<(), String> {
    match id {
        BI_STRINGIFY | BI_CONCAT | BI_CFG | BI_LINE | BI_COLUMN | BI_FILE | BI_MODULE_PATH | BI_ENV | BI_OPTION_ENV
        | BI_INCLUDE_STR | BI_INCLUDE_BYTES | BI_CONCAT_IDENTS | BI_COMPILE_ERROR => lit::expand(ex, p, m, id, call),
        BI_FORMAT_ARGS | BI_FORMAT_ARGS_NL | BI_CONST_FORMAT_ARGS => format::expand(ex, p, m, id, call),
        BI_CORE_PANIC | BI_STD_PANIC | BI_UNREACHABLE | BI_ASSERT => panics::expand(ex, p, m, id, call),
        BI_PATTERN_TYPE => types::expand(ex, p, m, id, call),
        BI_QUOTE => quote::expand(ex, p, m, call),
        _ => Err(format!("builtin macro `{}` is not implemented yet", builtin_name(id))),
    }
}
