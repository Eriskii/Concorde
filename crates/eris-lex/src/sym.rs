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
}

/// Number of pre-seeded symbols; the first dynamically numbered symbol gets this id.
pub const FIRST_DYNAMIC: u32 = 60;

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
    }
}
