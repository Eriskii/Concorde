//! Node kinds and flag bits of the AST arena. `AST.md` is the specification; this file is its machine form.
//!
//! A node's `head` word is `kind | flags << 16`. Flag bits 0..2 hold the visibility of item-like nodes, bits 3..9
//! the common qualifiers; the remaining bits are kind specific (see `AST.md`).

macro_rules! kinds {
    ($($name:ident = $val:expr),* $(,)?) => {
        $(pub const $name: u16 = $val;)*
        /// `(name, kind)` of every defined kind, for printers and docs.
        pub const ALL: &[(&str, u16)] = &[$((stringify!($name), $val)),*];
    };
}

kinds! {
    // 0 is never a node: it marks an unused pool slot.
    FILE = 1,
    // Items.
    MOD = 2, ITEM_LIST = 3, EXTERN_CRATE = 4, USE = 5, USE_TREE = 6, FN = 7, STRUCT = 8, UNION = 9, ENUM = 10,
    TRAIT = 11, IMPL = 12, TYPE_ALIAS = 13, CONST = 14, STATIC = 15, EXTERN_BLOCK = 16, MACRO_CALL = 17,
    MACRO_RULES = 18, MACRO2 = 19,
    // Item parts.
    ATTR = 21, VIS_PATH = 22, ABI = 23, IMPL_RESTRICT = 20, PARAMS = 24, PARAM = 25, SELF_PARAM = 26, FIELDS = 27, FIELD = 28,
    VARIANT = 29, GENERICS = 30, LIFETIME_PARAM = 31, TYPE_PARAM = 32, CONST_PARAM = 33, WHERE = 34,
    WHERE_LIFETIME = 35, WHERE_TYPE = 36, BINDER = 37, NAME = 38,
    // Paths and bounds.
    PATH_SEG = 40, LIFETIME = 41, ASSOC_BINDING = 42, GENERIC_ARGS = 43, TRAIT_BOUND = 44, LIFETIME_BOUND = 45,
    USE_BOUND = 46,
    // Types.
    TY_PATH = 50, TY_REF = 51, TY_PTR = 52, TY_SLICE = 53, TY_ARRAY = 54, TY_TUPLE = 55, TY_PAREN = 56, TY_FN = 57,
    TY_DYN = 58, TY_IMPL = 59, TY_NEVER = 60, TY_INFER = 61, TY_MACRO = 62, TY_TYPEOF = 63,
    // Patterns.
    PAT_WILD = 70, PAT_IDENT = 71, PAT_LIT = 72, PAT_RANGE = 73, PAT_PATH = 74, PAT_TUPLE_STRUCT = 75,
    PAT_STRUCT = 76, PAT_FIELD = 77, PAT_TUPLE = 78, PAT_SLICE = 79, PAT_REF = 80, PAT_BOX = 81, PAT_REST = 82,
    PAT_OR = 83, PAT_PAREN = 84, PAT_MACRO = 85, PAT_CONST = 86,
    // Opaque leaves covering a token range; each becomes a unit entry point when bodies are parsed on demand.
    FN_BODY = 90, CONST_INIT = 91, ARRAY_LEN = 92, DISCR = 93, CONST_ARG = 94, DELIM = 95, OPAQUE = 96,
}

// Common flag bits (before the `<< 16`).
pub const VIS_MASK: u32 = 7;
pub const VIS_PRIV: u32 = 0;
pub const VIS_PUB: u32 = 1;
pub const VIS_CRATE: u32 = 2;
pub const VIS_SELF: u32 = 3;
pub const VIS_SUPER: u32 = 4;
pub const VIS_IN: u32 = 5;
pub const F_CONST: u32 = 1 << 3;
pub const F_ASYNC: u32 = 1 << 4;
pub const F_UNSAFE: u32 = 1 << 5;
pub const F_SAFE: u32 = 1 << 6;
pub const F_EXTERN: u32 = 1 << 7;
pub const F_DEFAULT: u32 = 1 << 8;
pub const F_GEN: u32 = 1 << 9;
/// `final fn` (nightly final associated functions).
pub const F_FINAL: u32 = 1 << 13;
/// Set on every node that starts with a leading `::` (paths, use trees, macro calls).
pub const F_GLOBAL: u32 = 1 << 15;
/// `<T as Trait>::X` path: first child is the `T` type, payload counts the trait path segments.
pub const F_QSELF: u32 = 1 << 14;

// Kind specific bits.
pub const F_HAS_BODY: u32 = 1 << 10; // FN
pub const F_HAS_RET: u32 = 1 << 11; // FN, TY_FN, PATH_SEG (parenthesized)
pub const F_VARIADIC: u32 = 1 << 12; // FN param list marker on PARAM / TY_FN
pub const F_NAMED: u32 = 1 << 10; // STRUCT, UNION, FIELDS, VARIANT
pub const F_TUPLE: u32 = 1 << 11; // STRUCT, FIELDS, VARIANT
pub const F_AUTO: u32 = 1 << 10; // TRAIT
pub const F_ALIAS: u32 = 1 << 11; // TRAIT
pub const F_NEG: u32 = 1 << 10; // IMPL
pub const F_TRAIT: u32 = 1 << 11; // IMPL: first type child is the implemented trait
pub const F_INLINE: u32 = 1 << 10; // MOD with a body
pub const F_MUT: u32 = 1 << 10; // STATIC
pub const F_HAS_INIT: u32 = 1 << 11; // CONST, STATIC
pub const F_HAS_TYPE: u32 = 1 << 10; // TYPE_ALIAS
pub const F_INNER: u32 = 1 << 0; // ATTR
pub const F_ANGLE: u32 = 1 << 0; // PATH_SEG
pub const F_PAREN_ARGS: u32 = 1 << 1; // PATH_SEG
pub const F_TURBOFISH: u32 = 1 << 2; // PATH_SEG
pub const F_REF: u32 = 1 << 0; // SELF_PARAM
pub const F_SELF_MUT: u32 = 1 << 1; // SELF_PARAM
pub const F_TYPED: u32 = 1 << 2; // SELF_PARAM
pub const F_PTR_MUT: u32 = 1 << 0; // TY_REF, TY_PTR
pub const F_PTR_CONST: u32 = 1 << 1; // TY_PTR
pub const F_BARE: u32 = 1 << 0; // TY_DYN without `dyn`
pub const F_MAYBE: u32 = 1 << 0; // TRAIT_BOUND `?`
pub const F_TILDE_CONST: u32 = 1 << 1; // `~const`
pub const F_BRACKET_CONST: u32 = 1 << 2; // `[const]`
pub const F_BOUND_CONST: u32 = 1 << 3; // `const`
pub const F_BOUND_ASYNC: u32 = 1 << 4;
pub const F_BOUND_NEG: u32 = 1 << 5; // `!`
pub const F_BOUND_PAREN: u32 = 1 << 6;
pub const F_HAS_DEFAULT: u32 = 1 << 0; // TYPE_PARAM, CONST_PARAM
pub const F_GLOB: u32 = 1 << 0; // USE_TREE
pub const F_GROUP: u32 = 1 << 1; // USE_TREE
pub const F_ASSOC_BOUND: u32 = 1 << 0; // ASSOC_BINDING `Name: Bounds` (else `Name = Ty`)
pub const F_HAS_ARGS: u32 = 1 << 1; // ASSOC_BINDING with generic args of its own
pub const F_PAT_REF: u32 = 1 << 0; // PAT_IDENT, PAT_FIELD (shorthand)
pub const F_PAT_MUT: u32 = 1 << 1; // PAT_IDENT, PAT_FIELD, PAT_REF
pub const F_HAS_SUB: u32 = 1 << 2; // PAT_IDENT `x @ p`
pub const F_SHORTHAND: u32 = 1 << 3; // PAT_FIELD
pub const F_HAS_REST: u32 = 1 << 0; // PAT_STRUCT `..`
pub const F_RANGE_INCL: u32 = 1 << 0; // PAT_RANGE `..=` / `...`

pub fn kind_name(k: u16) -> &'static str {
    ALL.iter().find(|(_, v)| *v == k).map_or("?", |(n, _)| n)
}

pub fn kind_of(head: u32) -> u16 {
    (head & 0xFFFF) as u16
}

pub fn flags_of(head: u32) -> u32 {
    head >> 16
}
