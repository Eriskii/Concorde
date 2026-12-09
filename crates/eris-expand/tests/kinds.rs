//! The kind numbers eris-expand reads are the ones eris-syntax produces.
#![cfg(feature = "syntax")]
use eris_expand::arena::k;
use eris_syntax::ast;

#[test]
fn kinds_match_eris_syntax() {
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
        (k::DELIM, ast::DELIM),
        (k::STMT_MACRO, ast::STMT_MACRO),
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
    // The kind reserved for `format_args` must stay free.
    assert!(ast::ALL.iter().all(|(_, v)| *v != k::E_FORMAT_ARGS));
}
