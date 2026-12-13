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
    // Fn delegation (`reuse path [as name] [{ target }];`, `reuse prefix::{a, b as c}`, `reuse prefix::*`).
    REUSE = 39, REUSE_ITEM = 47,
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
    // After `parse_bodies` a parsed body leaf has one child: its block or expression.
    FN_BODY = 90, CONST_INIT = 91, ARRAY_LEN = 92, DISCR = 93, CONST_ARG = 94, DELIM = 95, OPAQUE = 96,
    // Statements (phase 2). Items inside blocks are plain item nodes, children of the block.
    STMT_LET = 100, STMT_EXPR = 101, STMT_SEMI = 102, STMT_MACRO = 103,
    // Expressions (phase 2).
    E_LIT = 110, E_PATH = 111, E_UNARY = 112, E_BINARY = 113, E_ASSIGN = 114, E_ASSIGN_OP = 115, E_CALL = 116,
    E_METHOD = 117, E_FIELD = 118, E_TUPLE_FIELD = 119, E_INDEX = 120, E_RANGE = 121, E_CAST = 122, E_REF = 123,
    E_TRY = 124, E_AWAIT = 125, E_BLOCK = 126, E_LOOP = 127, E_WHILE = 128, E_FOR = 129, E_IF = 130, E_LET = 131,
    E_MATCH = 132, ARM = 133, E_CLOSURE = 134, E_RETURN = 135, E_BREAK = 136, E_CONTINUE = 137, E_YIELD = 138,
    E_BECOME = 139, E_YEET = 140, E_STRUCT = 141, E_FIELD_INIT = 142, E_TUPLE = 143, E_ARRAY = 144, E_REPEAT = 145,
    E_PAREN = 146, E_MACRO = 147, E_BUILTIN = 148, E_INFER = 149,
    // `x.use` (ergonomic_clones): a clone if the type is `UseCloned`, else the value itself (moved or copied). The
    // expression kinds are `E_LIT..=E_USE`.
    E_USE = 151,
    // Reserved by concorde-expand: `format_args!` and friends, children = the argument expressions, payload = index of
    // its record. The parser never produces it; the expander rewrites the node of the argument array to it.
    E_FORMAT_ARGS = 150,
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
pub const F_TYPE_CONST: u32 = 1 << 12; // CONST written `type const` (min_generic_const_args)
pub const F_HAS_TYPE: u32 = 1 << 10; // TYPE_ALIAS
pub const F_INNER: u32 = 1 << 0; // ATTR
pub const F_ANGLE: u32 = 1 << 0; // PATH_SEG
pub const F_PAREN_ARGS: u32 = 1 << 1; // PATH_SEG
pub const F_TURBOFISH: u32 = 1 << 2; // PATH_SEG
/// PATH_SEG `method(..)`: return-type notation (return_type_notation), no children; also ASSOC_BINDING `m(..): B`.
pub const F_RTN: u32 = 1 << 4; // PATH_SEG
pub const F_ASSOC_RTN: u32 = 1 << 2; // ASSOC_BINDING `method(..): Bounds`
pub const F_REUSE_GLOB: u32 = 1 << 11; // REUSE `prefix::*` (bit 10 is `F_HAS_BODY`)
pub const F_REUSE_LIST: u32 = 1 << 12; // REUSE `prefix::{a, b as c}`: one REUSE_ITEM per suffix
pub const F_REUSE_IMPL: u32 = 1 << 12; // IMPL `reuse impl Trait for T { target }`
pub const F_REF: u32 = 1 << 0; // SELF_PARAM
pub const F_SELF_MUT: u32 = 1 << 1; // SELF_PARAM
pub const F_TYPED: u32 = 1 << 2; // SELF_PARAM
pub const F_SELF_PIN: u32 = 1 << 3; // SELF_PARAM `&pin mut self` / `&pin const self` (pin_ergonomics)
pub const F_PTR_MUT: u32 = 1 << 0; // TY_REF, TY_PTR
pub const F_TY_PIN: u32 = 1 << 2; // TY_REF `&pin mut T` / `&pin const T`: `Pin<&mut T>` / `Pin<&T>`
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
pub const F_PAT_DEREF: u32 = 1 << 0; // PAT_BOX written `builtin # deref(p)` (`deref!(p)`, deref_patterns)
pub const F_RANGE_INCL: u32 = 1 << 0; // PAT_RANGE `..=` / `...`

// Statements.
pub const F_HAS_TY: u32 = 1 << 10; // STMT_LET, PARAM (closure parameter with a type)
pub const F_LET_INIT: u32 = 1 << 11; // STMT_LET
pub const F_LET_ELSE: u32 = 1 << 12; // STMT_LET: `let .. else { .. }`
pub const F_SUPER: u32 = 1 << 13; // STMT_LET: `super let`
pub const F_STMT_SEMI: u32 = 1 << 10; // STMT_MACRO: followed by `;`
// Expressions.
pub const U_NEG: u32 = 0; // E_UNARY operator, flag bits 0..1
pub const U_NOT: u32 = 1;
pub const U_DEREF: u32 = 2;
/// E_BINARY / E_ASSIGN_OP operator, flag bits 0..4.
pub const B_ADD: u32 = 0;
pub const B_SUB: u32 = 1;
pub const B_MUL: u32 = 2;
pub const B_DIV: u32 = 3;
pub const B_REM: u32 = 4;
pub const B_SHL: u32 = 5;
pub const B_SHR: u32 = 6;
pub const B_BITAND: u32 = 7;
pub const B_BITXOR: u32 = 8;
pub const B_BITOR: u32 = 9;
pub const B_EQ: u32 = 10;
pub const B_NE: u32 = 11;
pub const B_LT: u32 = 12;
pub const B_LE: u32 = 13;
pub const B_GT: u32 = 14;
pub const B_GE: u32 = 15;
pub const B_AND: u32 = 16;
pub const B_OR: u32 = 17;
pub const F_OP_MASK: u32 = 31;
pub const F_RANGE_LO: u32 = 1 << 1; // E_RANGE (bit 0 is `F_RANGE_INCL`)
pub const F_RANGE_HI: u32 = 1 << 2; // E_RANGE
pub const F_REF_MUT: u32 = 1 << 0; // E_REF
pub const F_REF_RAW: u32 = 1 << 1; // E_REF `&raw const` / `&raw mut`
pub const F_REF_PIN: u32 = 1 << 2; // E_REF `&pin mut x` / `&pin const x` (pin_ergonomics)
/// E_PAREN: `type_ascribe!(e, T)`, made by `concorde-check`'s flattener (never the parser): the expression, then the
/// type it has (bit 0 is the expander's `F_PAREN_INVISIBLE`).
pub const F_ASCRIBE: u32 = 1 << 1;
pub const F_MOVE: u32 = 1 << 10; // E_BLOCK, E_CLOSURE
pub const F_BLOCK_LABEL: u32 = 1 << 11; // E_BLOCK: first child is the LIFETIME label
pub const F_TRY: u32 = 1 << 12; // E_BLOCK `try { }`
pub const F_LABEL: u32 = 1 << 0; // E_LOOP, E_WHILE, E_FOR, E_BREAK, E_CONTINUE: first child is the LIFETIME
pub const F_HAS_ELSE: u32 = 1 << 1; // E_IF: the last child is the else block
pub const F_FOR_AWAIT: u32 = 1 << 2; // E_FOR `for await pat in stream` (async_for_loop)
pub const F_HAS_VALUE: u32 = 1 << 1; // E_BREAK, E_RETURN, E_YIELD, E_BECOME, E_YEET
pub const F_HAS_GUARD: u32 = 1 << 0; // ARM
pub const F_CL_STATIC: u32 = 1 << 11; // E_CLOSURE
pub const F_CL_RET: u32 = 1 << 12; // E_CLOSURE: a return type precedes the body
pub const F_CL_BINDER: u32 = 1 << 13; // E_CLOSURE: starts with a `for<..>` BINDER
pub const F_CL_USE: u32 = 1 << 14; // E_CLOSURE `use || ..` (ergonomic_clones): captures by value, cloning `UseCloned`
pub const F_HAS_BASE: u32 = 1 << 0; // E_STRUCT: `..base`
pub const F_STRUCT_REST: u32 = 1 << 1; // E_STRUCT: bare `..`
pub const F_FI_SHORTHAND: u32 = 1 << 0; // E_FIELD_INIT `S { a }`
pub const F_FI_NUMERIC: u32 = 1 << 1; // E_FIELD_INIT name is an integer token; payload = token index
pub const F_TF_FIRST: u32 = 1 << 0; // E_TUPLE_FIELD: first half of a float token `x.0.1`
pub const F_TF_SECOND: u32 = 1 << 1; // E_TUPLE_FIELD: second half of a float token

pub fn kind_name(k: u16) -> &'static str {
    ALL.iter().find(|(_, v)| *v == k).map_or("?", |(n, _)| n)
}

pub fn kind_of(head: u32) -> u16 {
    (head & 0xFFFF) as u16
}

pub fn flags_of(head: u32) -> u32 {
    head >> 16
}

/// `#define`s of the kinds and operator ids the shader's native steps (operator decoding, statement
/// classification) refer to.
pub fn msl_defs() -> String {
    let mut s = String::new();
    for (name, v) in [
        ("E_BINARY", E_BINARY),
        ("E_ASSIGN", E_ASSIGN),
        ("E_ASSIGN_OP", E_ASSIGN_OP),
        ("E_RANGE", E_RANGE),
        ("E_CAST", E_CAST),
        ("PATH_SEG", PATH_SEG),
    ] {
        s.push_str(&format!("#define K_{name} {v}u\n"));
    }
    for (name, v) in [
        ("ADD", B_ADD),
        ("SUB", B_SUB),
        ("MUL", B_MUL),
        ("DIV", B_DIV),
        ("REM", B_REM),
        ("SHL", B_SHL),
        ("SHR", B_SHR),
        ("BITAND", B_BITAND),
        ("BITXOR", B_BITXOR),
        ("BITOR", B_BITOR),
        ("EQ", B_EQ),
        ("NE", B_NE),
        ("LT", B_LT),
        ("LE", B_LE),
        ("GT", B_GT),
        ("GE", B_GE),
        ("AND", B_AND),
        ("OR", B_OR),
    ] {
        s.push_str(&format!("#define BIN_{name} {v}u\n"));
    }
    s.push_str(&format!("#define F_GLOBAL {F_GLOBAL}u\n"));
    s.push_str(&format!(
        "#define F_RANGE_INCL {F_RANGE_INCL}u\n#define F_RANGE_LO {F_RANGE_LO}u\n#define F_RANGE_HI {F_RANGE_HI}u\n"
    ));
    s
}
