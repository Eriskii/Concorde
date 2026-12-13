//! The payload table in `payload.rs` against the node kinds the parser defines: every kind must have been looked
//! at, so a new kind (phase 2 adds expression kinds) cannot silently be relocated as a plain number.

use concorde_load::payload::{Payload, of};
use concorde_syntax::ast;

const SYM: &[&str] = &[
    "MOD",
    "EXTERN_CRATE",
    "USE_TREE",
    "FN",
    "STRUCT",
    "UNION",
    "ENUM",
    "TRAIT",
    "TYPE_ALIAS",
    "CONST",
    "STATIC",
    "MACRO_RULES",
    "MACRO2",
    "ATTR",
    "FIELD",
    "VARIANT",
    "LIFETIME_PARAM",
    "TYPE_PARAM",
    "CONST_PARAM",
    "WHERE_LIFETIME",
    "NAME",
    "PATH_SEG",
    "LIFETIME",
    "ASSOC_BINDING",
    "LIFETIME_BOUND",
    "PAT_IDENT",
    "PAT_FIELD",
    "E_FIELD",
    "E_BUILTIN",
    // A delegation list's suffix (`reuse prefix::{a, b as c}`).
    "REUSE_ITEM",
];
/// Token index payloads (`E_FIELD_INIT` only with `F_FI_NUMERIC`, otherwise it is a symbol).
const TOK: &[&str] = &["ABI", "E_LIT", "E_TUPLE_FIELD"];
/// Kinds whose payload is a count, flag word, or always `NONE`; reviewed against `AST.md`.
const PLAIN: &[&str] = &[
    "FILE",
    "ITEM_LIST",
    "USE",
    "IMPL",
    "EXTERN_BLOCK",
    "MACRO_CALL",
    "IMPL_RESTRICT",
    "REUSE",
    "VIS_PATH",
    "PARAMS",
    "PARAM",
    "SELF_PARAM",
    "FIELDS",
    "GENERICS",
    "WHERE",
    "WHERE_TYPE",
    "BINDER",
    "GENERIC_ARGS",
    "TRAIT_BOUND",
    "USE_BOUND",
    "TY_PATH",
    "TY_REF",
    "TY_PTR",
    "TY_SLICE",
    "TY_ARRAY",
    "TY_TUPLE",
    "TY_PAREN",
    "TY_FN",
    "TY_DYN",
    "TY_IMPL",
    "TY_NEVER",
    "TY_INFER",
    "TY_MACRO",
    "TY_TYPEOF",
    "PAT_WILD",
    "PAT_LIT",
    "PAT_RANGE",
    "PAT_PATH",
    "PAT_TUPLE_STRUCT",
    "PAT_STRUCT",
    "PAT_TUPLE",
    "PAT_SLICE",
    "PAT_REF",
    "PAT_BOX",
    "PAT_REST",
    "PAT_OR",
    "PAT_PAREN",
    "PAT_MACRO",
    "PAT_CONST",
    "FN_BODY",
    "CONST_INIT",
    "ARRAY_LEN",
    "DISCR",
    "CONST_ARG",
    "DELIM",
    "OPAQUE",
    "STMT_LET",
    "STMT_EXPR",
    "STMT_SEMI",
    "STMT_MACRO",
    "E_PATH",
    "E_UNARY",
    "E_BINARY",
    "E_ASSIGN",
    "E_ASSIGN_OP",
    "E_CALL",
    "E_METHOD",
    "E_INDEX",
    "E_RANGE",
    "E_CAST",
    "E_REF",
    "E_TRY",
    "E_AWAIT",
    "E_BLOCK",
    "E_LOOP",
    "E_WHILE",
    "E_FOR",
    "E_IF",
    "E_LET",
    "E_MATCH",
    "ARM",
    "E_CLOSURE",
    "E_RETURN",
    "E_BREAK",
    "E_CONTINUE",
    "E_YIELD",
    "E_BECOME",
    "E_YEET",
    "E_STRUCT",
    "E_TUPLE",
    "E_ARRAY",
    "E_REPEAT",
    "E_PAREN",
    "E_MACRO",
    "E_INFER",
    "E_USE",
    // Reserved by concorde-expand; the payload is the index of its record (copied).
    "E_FORMAT_ARGS",
];

#[test]
fn every_node_kind_is_classified() {
    for &(name, kind) in ast::ALL {
        let want = if SYM.contains(&name) {
            Payload::Sym
        } else if TOK.contains(&name) {
            Payload::Tok
        } else if name == "E_FIELD_INIT" {
            assert_eq!(of(kind, 0), Payload::Sym);
            assert_eq!(of(kind, 1 << 1), Payload::Tok, "F_FI_NUMERIC");
            continue;
        } else if PLAIN.contains(&name) {
            Payload::Plain
        } else {
            panic!("node kind {name} is new: decide what its payload means and list it in payload.rs and here");
        };
        assert_eq!(of(kind, 0), want, "{name}");
    }
}
