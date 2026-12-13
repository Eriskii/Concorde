//! Constants shared by the host code and the shaders: type kinds, flags, preseeded ids, lowering ops. `msl_header`
//! renders them (after concorde-resolve's own header) as `#define`s that start every shader library of this crate.

pub use concorde_resolve::consts::{NONE, dk, pf, res};

/// "Not computed yet" in an `out` slot (all ones, like `NONE`; consts carry `CONST_TAG`, so it never collides).
pub const UNSET: u32 = u32::MAX;
/// Bit 31 of a generic-argument element or an `out` value marks a const (the rest is a list id); otherwise it is a
/// type id.
pub const CONST_TAG: u32 = 1 << 31;
/// The list with no elements (its header word is `pool[0]`).
pub const EMPTY_LIST: u32 = 1;

/// Type kinds (word 0 of an entry, bits 0..8). Payload words `a`, `b` per kind:
///
/// | kind | a | b |
/// | --- | --- | --- |
/// | `INT`, `UINT` | width index (i8 i16 i32 i64 i128 isize) | |
/// | `FLOAT` | width index (f16 f32 f64 f128) | |
/// | `TUPLE` | list of types | |
/// | `ARRAY` | element type | const (list id) |
/// | `SLICE`, `PTR_*`, `REF*` | pointee | |
/// | `FN_DEF` | DefId | args list |
/// | `FN_PTR` | list `[header, inputs.., output]` (`header`: `fnh::*`) | binder signature (`binder.rs`) or 0 |
/// | `ADT` | DefId | args list |
/// | `FOREIGN` | DefId | |
/// | `DYN` | list, see `dynl` | binder signature (`binder.rs`) or 0 |
/// | `PARAM` | index | name symbol |
/// | `ALIAS_PROJ` | assoc item DefId | args list `[Self, trait args.., own args..]` |
/// | `ALIAS_OPAQUE` | arena node of the `impl Trait` | args list |
/// | `ALIAS_INHERENT`, `ALIAS_FREE` | DefId | args list |
/// | `INFER` | variable | class |
/// | `ERROR` | reason (`err::*`) | |
pub mod tk {
    pub const BOOL: u32 = 1;
    pub const CHAR: u32 = 2;
    pub const STR: u32 = 3;
    pub const NEVER: u32 = 4;
    pub const INT: u32 = 5;
    pub const UINT: u32 = 6;
    pub const FLOAT: u32 = 7;
    pub const TUPLE: u32 = 8;
    pub const ARRAY: u32 = 9;
    pub const SLICE: u32 = 10;
    pub const PTR_CONST: u32 = 11;
    pub const PTR_MUT: u32 = 12;
    pub const REF: u32 = 13;
    pub const REF_MUT: u32 = 14;
    pub const FN_DEF: u32 = 15;
    pub const FN_PTR: u32 = 16;
    pub const CLOSURE: u32 = 17;
    pub const ADT: u32 = 18;
    pub const FOREIGN: u32 = 19;
    pub const DYN: u32 = 20;
    pub const PARAM: u32 = 21;
    pub const ALIAS_PROJ: u32 = 22;
    pub const ALIAS_OPAQUE: u32 = 23;
    pub const ALIAS_INHERENT: u32 = 24;
    pub const ALIAS_FREE: u32 = 25;
    pub const INFER: u32 = 26;
    pub const ERROR: u32 = 27;
    pub const N: u32 = 28;
    pub const NAMES: [&str; 28] = [
        "?",
        "bool",
        "char",
        "str",
        "never",
        "int",
        "uint",
        "float",
        "tuple",
        "array",
        "slice",
        "ptr_const",
        "ptr_mut",
        "ref",
        "ref_mut",
        "fn_def",
        "fn_ptr",
        "closure",
        "adt",
        "foreign",
        "dyn",
        "param",
        "alias_proj",
        "alias_opaque",
        "alias_inherent",
        "alias_free",
        "infer",
        "error",
    ];
}

/// Type flags (word 3 of an entry): the union of the children's flags plus the type's own.
pub mod tf {
    pub const HAS_PARAM: u32 = 1;
    pub const HAS_PROJ: u32 = 2;
    pub const HAS_ERROR: u32 = 4;
    pub const HAS_INFER: u32 = 8;
    pub const HAS_OPAQUE: u32 = 16;
    /// A construct this stage does not lower yet (an `ERROR` leaf with a reason other than 0).
    pub const HAS_UNSUPPORTED: u32 = 32;
    pub const HAS_FREE_ALIAS: u32 = 64;
}

/// Reasons of `ERROR` types (`a` payload). 0 is a real error (unresolved path, wrong arity).
pub mod err {
    pub const REAL: u32 = 0;
    pub const CONST_EXPR: u32 = 1;
    pub const ASSOC_SHORTHAND: u32 = 2;
    pub const DYN: u32 = 3;
    pub const IMPL_TRAIT: u32 = 4;
    pub const BARE_TRAIT: u32 = 5;
    pub const DEPTH: u32 = 6;
    pub const MACRO: u32 = 7;
    pub const SELF_ALIAS: u32 = 8;
    pub const ALIAS_PARAMS: u32 = 9;
    pub const DEFAULT_PARAMS: u32 = 10;
    pub const ASYNC: u32 = 11;
    pub const NAMES: [&str; 12] = [
        "error",
        "const-expr",
        "assoc-shorthand",
        "dyn",
        "impl-trait",
        "bare-trait",
        "depth",
        "macro",
        "self-alias",
        "alias-params",
        "default-params",
        "async",
    ];
}

/// Preseeded type ids: the first requests of every interner, so these are constants.
pub mod ty {
    pub const BOOL: u32 = 1;
    pub const CHAR: u32 = 2;
    pub const STR: u32 = 3;
    pub const NEVER: u32 = 4;
    /// `INT0 + i`: i8 i16 i32 i64 i128 isize.
    pub const INT0: u32 = 5;
    /// `UINT0 + i`: u8 u16 u32 u64 u128 usize.
    pub const UINT0: u32 = 11;
    /// `FLOAT0 + i`: f16 f32 f64 f128.
    pub const FLOAT0: u32 = 17;
    pub const ERROR: u32 = 21;
    pub const UNIT: u32 = 22;
    /// `Self` of a trait: `PARAM(0, "Self")`.
    pub const SELF_PARAM: u32 = 23;
    /// `ERR0 + r` is `ERROR(r)` for the reasons `1..err::NAMES.len()` (unsupported constructs).
    pub const ERR0: u32 = 23;
    pub const N_PRESEEDED: u32 = 35;
}

/// Coroutines are `CLOSURE(def, [parent args.., kind, sig, upvars])` types whose kind argument is the marker tuple
/// `(UINT0 + flavor, yield)` instead of a closure kind (`INT0 + 0..3`), and whose signature is `fn(resume) -> return`.
/// They implement `Coroutine<resume>` (`PLAIN`), `Future` (`ASYNC`), `Iterator` (`GEN`) or `AsyncIterator`
/// (`ASYNC_GEN`), never the `Fn*` traits, `Copy` or `Clone` (`Tcx::coro_of`).
/// An `async` closure's body has the marker `(UINT0 + ASYNC, (), INT0 + CL_BODY)`; the future an `FnOnce` /
/// `AsyncFnOnce` call of such a closure returns is `CL_MOVE` (the body's def and signature, upvars `(closure, args)`):
/// it owns the closure and calls the body on it (rustc's by-move body).
pub mod coro {
    pub const PLAIN: u32 = 0;
    pub const ASYNC: u32 = 1;
    pub const GEN: u32 = 2;
    pub const ASYNC_GEN: u32 = 3;
    pub const CL_BODY: u32 = 1;
    pub const CL_MOVE: u32 = 2;
}

/// Header word of a `FN_PTR` list: bit 0 `unsafe`, bit 1 C-variadic, bits 2..8 the `#[rustc_splat]` input (its index
/// + 1, 0 for none: a call passes that tuple's elements one by one), bits 8.. ABI code (`abi::*`).
pub mod fnh {
    pub const UNSAFE: u32 = 1;
    pub const VARIADIC: u32 = 2;
    pub const SPLAT_SHIFT: u32 = 2;
    pub const SPLAT_MASK: u32 = 0x3F << SPLAT_SHIFT;
    pub const ABI_SHIFT: u32 = 8;

    /// The index of the splatted input of a header, if any.
    pub fn splat(hdr: u32) -> Option<usize> {
        let s = (hdr & SPLAT_MASK) >> SPLAT_SHIFT;
        (s != 0).then(|| s as usize - 1)
    }
}

/// ABI codes (index into `ABI_NAMES`; 0 is the default `"Rust"`).
pub const ABI_NAMES: [&str; 22] = [
    "Rust",
    "C",
    "system",
    "rust-intrinsic",
    "unadjusted",
    "C-unwind",
    "cdecl",
    "stdcall",
    "fastcall",
    "vectorcall",
    "thiscall",
    "aapcs",
    "win64",
    "sysv64",
    "ptx-kernel",
    "msp430-interrupt",
    "x86-interrupt",
    "efiapi",
    "rust-call",
    "rust-cold",
    "system-unwind",
    "other",
];

/// Const lists `[kind, x, y, z]`.
pub mod ck {
    /// `[VALUE, type, lo32, hi32]`
    pub const VALUE: u32 = 1;
    /// `[PARAM, index, name, 0]`
    pub const PARAM: u32 = 2;
    /// `[UNEVAL, arena node of the expression, args list, 0]`
    pub const UNEVAL: u32 = 3;
    /// `[ERROR, reason, 0, 0]`
    pub const ERROR: u32 = 4;
    /// `[INFER, variable, 0, 0]`: a const inference variable of the body checker (bound in its variable table).
    pub const INFER: u32 = 5;
}

pub const INT_NAMES: [&str; 6] = ["i8", "i16", "i32", "i64", "i128", "isize"];
pub const UINT_NAMES: [&str; 6] = ["u8", "u16", "u32", "u64", "u128", "usize"];
pub const FLOAT_NAMES: [&str; 4] = ["f16", "f32", "f64", "f128"];

/// Lowering op of a W node (see `lower.rs`), derived from the arena kind and its context.
pub mod op {
    pub const NONE: u32 = 0;
    pub const NEVER: u32 = 1;
    pub const INFER: u32 = 2;
    pub const PAREN: u32 = 3;
    pub const REF: u32 = 4;
    pub const PTR: u32 = 5;
    pub const SLICE: u32 = 6;
    pub const TUPLE: u32 = 7;
    pub const ARRAY: u32 = 8;
    pub const FN_PTR: u32 = 9;
    pub const PATH: u32 = 10;
    pub const ARRAY_LEN: u32 = 11;
    pub const CONST_ARG: u32 = 12;
    pub const UNSUPPORTED: u32 = 13;
    pub const SIG: u32 = 14;
    pub const SELF_PARAM: u32 = 15;
    pub const TRAITREF: u32 = 16;
    pub const BOUND: u32 = 17;
    pub const PAREN_SEG: u32 = 18;
    pub const ASSOC_SELF: u32 = 19;
    pub const DYN: u32 = 20;
}

/// Attributes with a semantic effect on the middle stages (`docs/CENSUS.md`), one bit each in `abits[item node]`.
/// `lang` also records the token of its string literal in `lang_tok`.
pub mod attr {
    pub const NAMES: [&str; 32] = [
        "lang",
        "rustc_intrinsic",
        "rustc_allow_incoherent_impl",
        "rustc_nounwind",
        "rustc_inherit_overflow_checks",
        "rustc_legacy_const_generics",
        "rustc_builtin_macro",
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
    ];
    /// Index of `Output` in the symbol table the shaders get (after the attribute names).
    pub const SYM_OUTPUT: usize = 32;
    /// Indices of the lifetime names `static` and `_` (`'static`, `'_`; binder signatures, `binder.rs`).
    pub const SYM_STATIC: usize = 33;
    pub const SYM_ANON: usize = 34;
    pub const N_SYMS: usize = 35;
    pub const LANG: u32 = 0;
    pub const INTRINSIC: u32 = 1;
    pub const ALLOW_INCOHERENT_IMPL: u32 = 2;
    pub const RESERVATION_IMPL: u32 = 7;
    pub const COMPTIME: u32 = 8;
    pub const NON_CONST_TRAIT_METHOD: u32 = 31;
    pub const TARGET_FEATURE: u32 = 9;
    pub const HAS_INCOHERENT_INHERENT_IMPLS: u32 = 10;
    pub const SPECIALIZATION_TRAIT: u32 = 15;
}

/// Lang items the predicate stage needs by DefId: `lang[k]` is the def of `LANG_FIND[k]`.
pub const LANG_FIND: [&str; 3] = ["sized", "meta_sized", "pointee_sized"];

/// Clause kinds of predicate rows (`r0.y & 0xFF`).
pub mod pk {
    pub const TRAIT: u32 = 1;
    pub const PROJ: u32 = 2;
    pub const CONST: u32 = 3;
    pub const HOST: u32 = 4;
    /// Row tags (`r0.y >> 8 & 0xFF`): which dump record the row belongs to.
    pub const TAG_PRED: u32 = 1;
    pub const TAG_SUPER: u32 = 2;
    pub const TAG_BOUND: u32 = 4;
}
