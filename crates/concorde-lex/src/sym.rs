//! Pre-seeded symbols with fixed ids. Every other symbol is numbered after these, by rank of first occurrence.
//! A lifetime's symbol is its name without the quote, so `'static` is `KW_STATIC`.

/// Pre-seeded symbol texts; a symbol's id is its index here. Keep in sync with `shaders/token_defs.h`.
pub const PRESEEDED: &[&str] = &[
    // Strict keywords (2024 edition).
    "as",
    "async",
    "await",
    "break",
    "const",
    "continue",
    "crate",
    "dyn",
    "else",
    "enum",
    "extern",
    "false",
    "fn",
    "for",
    "if",
    "impl",
    "in",
    "let",
    "loop",
    "match",
    "mod",
    "move",
    "mut",
    "pub",
    "ref",
    "return",
    "self",
    "Self",
    "static",
    "struct",
    "super",
    "trait",
    "true",
    "type",
    "unsafe",
    "use",
    "where",
    "while",
    // Reserved keywords.
    "abstract",
    "become",
    "box",
    "do",
    "final",
    "gen",
    "macro",
    "override",
    "priv",
    "try",
    "typeof",
    "unsized",
    "virtual",
    "yield",
    // Weak keywords and other names the parser needs.
    "_",
    "macro_rules",
    "raw",
    "safe",
    "union",
    "auto",
    "default",
    "builtin",
    // Names the resolver, expander and type stages compare against (not keywords: the parser sees plain identifiers).
    "std",
    "core",
    "prelude",
    "rust_2015",
    "rust_2018",
    "rust_2021",
    "rust_2024",
    "i8",
    "i16",
    "i32",
    "i64",
    "i128",
    "isize",
    "u8",
    "u16",
    "u32",
    "u64",
    "u128",
    "usize",
    "f16",
    "f32",
    "f64",
    "f128",
    "bool",
    "char",
    "str",
    "macro_export",
    "macro_use",
    "prelude_import",
    "non_exhaustive",
    "no_implicit_prelude",
    "rustc_builtin_macro",
    "$crate",
    "cfg",
    "cfg_attr",
    "derive",
    "path",
    "repr",
    "test",
    "inline",
    "no_mangle",
    "doc",
    "allow",
    "Output",
    "lang",
    "rustc_intrinsic",
    "rustc_allow_incoherent_impl",
    "rustc_nounwind",
    "rustc_inherit_overflow_checks",
    "rustc_legacy_const_generics",
    "rustc_reservation_impl",
    "rustc_comptime",
    "target_feature",
    "rustc_has_incoherent_inherent_impls",
    "rustc_coinductive",
    "rustc_paren_sugar",
    "rustc_deny_explicit_impl",
    "rustc_dyn_incompatible_trait",
    "rustc_specialization_trait",
    "rustc_unsafe_specialization_marker",
    "rustc_layout_scalar_valid_range_start",
    "rustc_layout_scalar_valid_range_end",
    "rustc_nonnull_optimization_guaranteed",
    "rustc_skip_during_method_dispatch",
    "rustc_must_implement_one_of",
    "rustc_intrinsic_const_stable_indirect",
    "rustc_force_inline",
    "rustc_insignificant_dtor",
    "rustc_std_internal_symbol",
    "rustc_do_not_const_check",
    "rustc_never_returns_null_ptr",
    "rustc_main",
    "rustc_pass_by_value",
    "rustc_diagnostic_item",
    "rustc_non_const_trait_method",
    // Contextual keywords the parser classifies (`concorde-syntax` classes `REUSE`, `PIN`, and Rust 1.101 `k#name`).
    "reuse",
    "pin",
    "k",
];

macro_rules! syms {
    ($($name:ident = $idx:expr),* $(,)?) => { $(pub const $name: u32 = $idx;)* };
}

syms! {
    KW_AS = 0, KW_ASYNC = 1, KW_AWAIT = 2, KW_BREAK = 3, KW_CONST = 4, KW_CONTINUE = 5, KW_CRATE = 6, KW_DYN = 7,
    KW_ELSE = 8, KW_ENUM = 9, KW_EXTERN = 10, KW_FALSE = 11, KW_FN = 12, KW_FOR = 13, KW_IF = 14, KW_IMPL = 15,
    KW_IN = 16, KW_LET = 17, KW_LOOP = 18, KW_MATCH = 19, KW_MOD = 20, KW_MOVE = 21, KW_MUT = 22, KW_PUB = 23,
    KW_REF = 24, KW_RETURN = 25, KW_SELF_LOWER = 26, KW_SELF_UPPER = 27, KW_STATIC = 28, KW_STRUCT = 29,
    KW_SUPER = 30, KW_TRAIT = 31, KW_TRUE = 32, KW_TYPE = 33, KW_UNSAFE = 34, KW_USE = 35, KW_WHERE = 36,
    KW_WHILE = 37,
    KW_ABSTRACT = 38, KW_BECOME = 39, KW_BOX = 40, KW_DO = 41, KW_FINAL = 42, KW_GEN = 43, KW_MACRO = 44,
    KW_OVERRIDE = 45, KW_PRIV = 46, KW_TRY = 47, KW_TYPEOF = 48, KW_UNSIZED = 49, KW_VIRTUAL = 50, KW_YIELD = 51,
    UNDERSCORE = 52, MACRO_RULES = 53, RAW = 54, SAFE = 55, UNION = 56, AUTO = 57, DEFAULT = 58, BUILTIN = 59,
    S_STD = 60, S_CORE = 61, S_PRELUDE = 62, S_RUST_2015 = 63, S_RUST_2018 = 64, S_RUST_2021 = 65, S_RUST_2024 = 66,
    S_I8 = 67, S_I16 = 68, S_I32 = 69, S_I64 = 70, S_I128 = 71, S_ISIZE = 72, S_U8 = 73, S_U16 = 74, S_U32 = 75,
    S_U64 = 76, S_U128 = 77, S_USIZE = 78, S_F16 = 79, S_F32 = 80, S_F64 = 81, S_F128 = 82, S_BOOL = 83, S_CHAR = 84,
    S_STR = 85, S_MACRO_EXPORT = 86, S_MACRO_USE = 87, S_PRELUDE_IMPORT = 88, S_NON_EXHAUSTIVE = 89,
    S_NO_IMPLICIT_PRELUDE = 90, S_RUSTC_BUILTIN_MACRO = 91, S_DOLLAR_CRATE = 92, S_CFG = 93, S_CFG_ATTR = 94,
    S_DERIVE = 95, S_PATH = 96, S_REPR = 97, S_TEST = 98, S_INLINE = 99, S_NO_MANGLE = 100, S_DOC = 101,
    S_ALLOW = 102, S_OUTPUT = 103, S_LANG = 104, S_RUSTC_INTRINSIC = 105, S_RUSTC_ALLOW_INCOHERENT_IMPL = 106,
    S_RUSTC_NOUNWIND = 107, S_RUSTC_INHERIT_OVERFLOW_CHECKS = 108, S_RUSTC_LEGACY_CONST_GENERICS = 109,
    S_RUSTC_RESERVATION_IMPL = 110, S_RUSTC_COMPTIME = 111, S_TARGET_FEATURE = 112,
    S_RUSTC_HAS_INCOHERENT_INHERENT_IMPLS = 113, S_RUSTC_COINDUCTIVE = 114, S_RUSTC_PAREN_SUGAR = 115,
    S_RUSTC_DENY_EXPLICIT_IMPL = 116, S_RUSTC_DYN_INCOMPATIBLE_TRAIT = 117, S_RUSTC_SPECIALIZATION_TRAIT = 118,
    S_RUSTC_UNSAFE_SPECIALIZATION_MARKER = 119, S_RUSTC_LAYOUT_SCALAR_VALID_RANGE_START = 120,
    S_RUSTC_LAYOUT_SCALAR_VALID_RANGE_END = 121, S_RUSTC_NONNULL_OPTIMIZATION_GUARANTEED = 122,
    S_RUSTC_SKIP_DURING_METHOD_DISPATCH = 123, S_RUSTC_MUST_IMPLEMENT_ONE_OF = 124,
    S_RUSTC_INTRINSIC_CONST_STABLE_INDIRECT = 125, S_RUSTC_FORCE_INLINE = 126, S_RUSTC_INSIGNIFICANT_DTOR = 127,
    S_RUSTC_STD_INTERNAL_SYMBOL = 128, S_RUSTC_DO_NOT_CONST_CHECK = 129, S_RUSTC_NEVER_RETURNS_NULL_PTR = 130,
    S_RUSTC_MAIN = 131, S_RUSTC_PASS_BY_VALUE = 132, S_RUSTC_DIAGNOSTIC_ITEM = 133,
    S_RUSTC_NON_CONST_TRAIT_METHOD = 134, S_REUSE = 135, S_PIN = 136, S_K = 137,
}

/// Number of pre-seeded symbols; the first dynamically numbered symbol gets this id.
pub const FIRST_DYNAMIC: u32 = 138;

/// Symbols below this id are the keyword classes of the parser (`concorde-syntax::classes`); the names after them are
/// ordinary identifiers to it.
pub const N_KEYWORD_SYMS: u32 = 60;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_match_table() {
        assert_eq!(PRESEEDED.len() as u32, FIRST_DYNAMIC);
        assert_eq!(PRESEEDED[KW_FN as usize], "fn");
        assert_eq!(PRESEEDED[KW_WHILE as usize], "while");
        assert_eq!(PRESEEDED[KW_YIELD as usize], "yield");
        assert_eq!(PRESEEDED[UNDERSCORE as usize], "_");
        assert_eq!(PRESEEDED[BUILTIN as usize], "builtin");
        assert_eq!(PRESEEDED[N_KEYWORD_SYMS as usize], "std");
        assert_eq!(PRESEEDED[S_DOLLAR_CRATE as usize], "$crate");
        assert_eq!(PRESEEDED[S_OUTPUT as usize], "Output");
    }
}
