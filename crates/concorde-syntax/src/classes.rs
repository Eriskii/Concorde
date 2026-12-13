//! Terminal classes: the alphabet the parser machine works on. One `u8` per token, computed by `syn_classify`.
//!
//! Classes 0..60 are the pre-seeded symbol ids of `concorde_lex::sym` (keywords, `_`, `union`, ...), so a plain
//! identifier token with a pre-seeded symbol is its own class, unless it is flagged `TokenFlags::WEAK` (a keyword of
//! a later edition written in an older one: `IDENT`, or `DYN_2015` for `dyn`). Everything else is numbered here. Punctuation is
//! single-character in the token contract; the classifier glues the few multi-character terminals the item grammar
//! needs (`::`, `->`, `=>`, `..`, `..=`, `...`) and marks the trailing tokens of a glued group `GLUE2` so no rule
//! can match them by accident. Mirrored for shaders by `msl_defs`.

use concorde_lex::sym;

macro_rules! classes {
    ($($name:ident = $val:expr),* $(,)?) => {
        $(pub const $name: u8 = $val;)*
        /// All named non-keyword classes, for the shader header.
        pub const NAMED: &[(&str, u8)] = &[$((stringify!($name), $val)),*];
    };
}

classes! {
    IDENT = 60, LIFETIME = 61,
    LIT_INT = 62, LIT_FLOAT = 63, LIT_CHAR = 64, LIT_BYTE = 65, LIT_STR = 66, LIT_OTHER = 67,
    LPAREN = 68, RPAREN = 69, LBRACK = 70, RBRACK = 71, LBRACE = 72, RBRACE = 73,
    DOC_OUTER = 74, DOC_INNER = 75, ERROR = 76,
    PLUS = 77, MINUS = 78, STAR = 79, SLASH = 80, PERCENT = 81, CARET = 82, BANG = 83, AMP = 84, PIPE = 85,
    EQ = 86, LT = 87, GT = 88, AT = 89, DOT = 90, COMMA = 91, SEMI = 92, COLON = 93, HASH = 94, DOLLAR = 95,
    QUESTION = 96, TILDE = 97, PUNCT_OTHER = 98,
    GLUE2 = 99,
    COLONCOLON = 100, ARROW = 101, FATARROW = 102, DOTDOT = 103, DOTDOTEQ = 104, ELLIPSIS = 105,
    // `dyn` in a 2015 crate (`TokenFlags::WEAK`): an identifier, and in a type the start of a trait object when a
    // bound follows (`ty`, rustc's `can_begin_dyn_bound_in_edition_2015`).
    DYN_2015 = 106,
    // Contextual keywords that are pre-seeded names (`sym::S_REUSE`, `sym::S_PIN`), identifiers everywhere: `reuse`
    // starts a delegation item when a path or `impl` follows, `pin` makes `&pin mut T` / `&pin const T`.
    REUSE = 107, PIN = 108,
    EOF = 127,
}

/// Number of classes a set can hold.
pub const N_CLASSES: usize = 128;

macro_rules! kw {
    ($($name:ident),*) => { $(pub const $name: u8 = sym::$name as u8;)* };
}

kw!(
    KW_AS,
    KW_ASYNC,
    KW_AWAIT,
    KW_BREAK,
    KW_CONST,
    KW_CONTINUE,
    KW_CRATE,
    KW_DYN,
    KW_ELSE,
    KW_ENUM,
    KW_EXTERN,
    KW_FALSE,
    KW_FN,
    KW_FOR,
    KW_IF,
    KW_IMPL,
    KW_IN,
    KW_LET,
    KW_LOOP,
    KW_MATCH,
    KW_MOD,
    KW_MOVE,
    KW_MUT,
    KW_PUB,
    KW_REF,
    KW_RETURN,
    KW_SELF_LOWER,
    KW_SELF_UPPER,
    KW_STATIC,
    KW_STRUCT,
    KW_SUPER,
    KW_TRAIT,
    KW_TRUE,
    KW_TYPE,
    KW_UNSAFE,
    KW_USE,
    KW_WHERE,
    KW_WHILE,
    KW_ABSTRACT,
    KW_BECOME,
    KW_BOX,
    KW_DO,
    KW_FINAL,
    KW_GEN,
    KW_MACRO,
    KW_OVERRIDE,
    KW_PRIV,
    KW_TRY,
    KW_TYPEOF,
    KW_UNSIZED,
    KW_VIRTUAL,
    KW_YIELD,
    UNDERSCORE,
    MACRO_RULES,
    RAW,
    SAFE,
    UNION,
    AUTO,
    DEFAULT,
    BUILTIN
);

/// Number of tokens a terminal of class `c` covers (glued terminals cover 2 or 3 tokens).
pub fn glue_len(c: u8) -> u32 {
    match c {
        COLONCOLON | ARROW | FATARROW | DOTDOT => 2,
        DOTDOTEQ | ELLIPSIS => 3,
        _ => 1,
    }
}

/// `#define`s for the shader header.
pub fn msl_defs() -> String {
    let mut s = String::new();
    for (name, v) in NAMED {
        s.push_str(&format!("#define C_{name} {v}u\n"));
    }
    s.push_str(&format!("#define C_FIRST_DYNAMIC_SYM {}u\n", sym::N_KEYWORD_SYMS));
    for (i, name) in sym::PRESEEDED.iter().enumerate().take(sym::N_KEYWORD_SYMS as usize) {
        if name.chars().all(|ch| ch.is_ascii_alphabetic()) && *name != "self" && *name != "Self" {
            s.push_str(&format!("#define C_KW_{} {i}u\n", name.to_uppercase()));
        }
    }
    s.push_str(&format!("#define C_UNDERSCORE {UNDERSCORE}u\n#define C_MACRO_RULES {MACRO_RULES}u\n"));
    s.push_str(&format!("#define C_KW_SELF_LOWER {}u\n#define C_KW_SELF_UPPER {}u\n", KW_SELF_LOWER, KW_SELF_UPPER));
    s
}

/// Human-readable name of a class, for diagnostics.
pub fn class_name(c: u8) -> String {
    if (c as u32) < sym::N_KEYWORD_SYMS {
        return format!("`{}`", sym::PRESEEDED[c as usize]);
    }
    if let Some((n, _)) = NAMED.iter().find(|(_, v)| *v == c) {
        return n.to_lowercase();
    }
    format!("class{c}")
}
