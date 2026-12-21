//! The kind numbers concorde-expand reads are the ones concorde-syntax produces.
use concorde_expand::arena::k;
use concorde_expand::parse as p;
use concorde_syntax::{ast, isa};

#[test]
fn kinds_match_concorde_syntax() {
    let pairs = [
        (k::FILE, ast::FILE),
        (k::MOD, ast::MOD),
        (k::ITEM_LIST, ast::ITEM_LIST),
        (k::FN, ast::FN),
        (k::STRUCT, ast::STRUCT),
        (k::UNION, ast::UNION),
        (k::ENUM, ast::ENUM),
        (k::IMPL, ast::IMPL),
        (k::MACRO_CALL, ast::MACRO_CALL),
        (k::MACRO_RULES, ast::MACRO_RULES),
        (k::MACRO2, ast::MACRO2),
        (k::ATTR, ast::ATTR),
        (k::FIELDS, ast::FIELDS),
        (k::FIELD, ast::FIELD),
        (k::VARIANT, ast::VARIANT),
        (k::GENERICS, ast::GENERICS),
        (k::LIFETIME_PARAM, ast::LIFETIME_PARAM),
        (k::TYPE_PARAM, ast::TYPE_PARAM),
        (k::CONST_PARAM, ast::CONST_PARAM),
        (k::WHERE, ast::WHERE),
        (k::PATH_SEG, ast::PATH_SEG),
        (k::TY_MACRO, ast::TY_MACRO),
        (k::PAT_MACRO, ast::PAT_MACRO),
        (k::FN_BODY, ast::FN_BODY),
        (k::CONST_INIT, ast::CONST_INIT),
        (k::DELIM, ast::DELIM),
        (k::STMT_MACRO, ast::STMT_MACRO),
        (k::PAT_TUPLE, ast::PAT_TUPLE),
        (k::STMT_LET, ast::STMT_LET),
        (k::STMT_EXPR, ast::STMT_EXPR),
        (k::STMT_SEMI, ast::STMT_SEMI),
        (k::E_CLOSURE, ast::E_CLOSURE),
        (k::E_BINARY, ast::E_BINARY),
        (k::E_ASSIGN, ast::E_ASSIGN),
        (k::E_ASSIGN_OP, ast::E_ASSIGN_OP),
        (k::E_CAST, ast::E_CAST),
        (k::E_LIT, ast::E_LIT),
        (k::E_ARRAY, ast::E_ARRAY),
        (k::E_BLOCK, ast::E_BLOCK),
        (k::E_MACRO, ast::E_MACRO),
        (k::E_FIELD_INIT, ast::E_FIELD_INIT),
        (k::E_TUPLE_FIELD, ast::E_TUPLE_FIELD),
    ];
    for (mine, theirs) in pairs {
        assert_eq!(mine, theirs);
    }
    // `format_args` has its kind reserved in concorde-syntax; the parser never makes it.
    assert_eq!(k::E_FORMAT_ARGS, ast::E_FORMAT_ARGS);
    assert!(ast::ALL.iter().any(|(_, v)| *v == k::E_FORMAT_ARGS));
    assert_eq!(concorde_expand::arena::F_GEN, ast::F_GEN);
    // Fragment entry points.
    assert_eq!(p::ENTRY_FILE, isa::ENTRY_FILE);
    assert_eq!(p::ENTRY_BLOCK, isa::ENTRY_BODY_BASE);
    assert_eq!(p::ENTRY_EXPR, isa::ENTRY_EXPR);
    assert_eq!(p::ENTRY_STMTS, isa::ENTRY_STMTS);
    assert_eq!(p::ENTRY_PAT, isa::ENTRY_PAT);
    assert_eq!(p::ENTRY_TYPE, isa::ENTRY_TYPE);
}
