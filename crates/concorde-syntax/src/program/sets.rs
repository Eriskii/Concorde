//! Class sets the assembler reserves and the grammar shares (path segments, items, statements).

use crate::classes;

/// Classes that can begin a path segment: identifiers (including contextual and tolerated reserved words) plus
/// `self`, `Self`, `crate` and `super`.
pub fn path_segment_classes() -> Vec<u8> {
    let mut v = ident_like_classes();
    v.extend([classes::KW_SELF_LOWER, classes::KW_SELF_UPPER, classes::KW_CRATE, classes::KW_SUPER]);
    v
}

/// Classes accepted where an identifier is required (mirrors which words `syn` accepts as identifiers), `dyn`
/// written in 2015 (`DYN_2015`) and the contextual keywords `reuse` and `pin`.
pub fn ident_like_classes() -> Vec<u8> {
    use classes::*;
    vec![IDENT, MACRO_RULES, RAW, SAFE, UNION, AUTO, DEFAULT, BUILTIN, DYN_2015, REUSE, PIN]
}

/// Classes after which a 2015 `dyn` starts a trait object type rather than a path (rustc's
/// `can_begin_dyn_bound_in_edition_2015`): a path segment (not `::` or `<`, so `dyn::x` and `dyn<X>` stay paths), a
/// lifetime, `?`, `for` and `(`.
pub fn dyn_2015_bound_classes() -> Vec<u8> {
    use classes::*;
    let mut v = path_segment_classes();
    v.extend([LIFETIME, QUESTION, KW_FOR, LPAREN]);
    v
}

/// Classes that can only begin a new statement when they directly follow a `{..}` group: identifiers, literals,
/// labels and the keywords that start statements. Not `else`, `as`, `.`, `?`, operators, `(`, `[` or `{`, which can
/// continue the expression the group belongs to.
pub fn stmt_after_brace_classes() -> Vec<u8> {
    use classes::*;
    let mut v = path_segment_classes();
    v.extend(LIT_INT..=LIT_OTHER);
    v.extend([
        LIFETIME,
        HASH,
        DOC_OUTER,
        KW_LET,
        KW_IF,
        KW_MATCH,
        KW_LOOP,
        KW_WHILE,
        KW_FOR,
        KW_RETURN,
        KW_BREAK,
        KW_CONTINUE,
        KW_FN,
        KW_STRUCT,
        KW_ENUM,
        KW_IMPL,
        KW_TRAIT,
        KW_TYPE,
        KW_STATIC,
        KW_MOD,
        KW_USE,
        KW_PUB,
        KW_UNSAFE,
        KW_CONST,
        KW_EXTERN,
        KW_ASYNC,
        KW_GEN,
        KW_MOVE,
        KW_YIELD,
        KW_BECOME,
        KW_DO,
        KW_MACRO,
        KW_TRUE,
        KW_FALSE,
        KW_TRY,
    ]);
    v
}

/// Classes that can start an item at list level (including macro invocations, which start with a path).
pub fn item_start_classes() -> Vec<u8> {
    use classes::*;
    let mut v = path_segment_classes();
    v.extend([
        HASH, DOC_OUTER, KW_PUB, KW_FN, KW_STRUCT, KW_ENUM, KW_TRAIT, KW_IMPL, KW_TYPE, KW_STATIC, KW_CONST, KW_MOD,
        KW_USE, KW_UNSAFE, KW_EXTERN, KW_ASYNC, KW_GEN, KW_MACRO, KW_FINAL, COLONCOLON,
    ]);
    v
}
