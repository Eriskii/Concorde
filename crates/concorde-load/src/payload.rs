//! What an arena node's `payload` word means, per kind (`concorde-syntax/AST.md`), for relocation when a level is
//! placed in the global columns: symbol ids are renumbered, token indices are shifted, everything else is copied.
//! `tests/merge.rs` checks the table against a one-shot lex and parse of the same files.

use concorde_syntax::ast;

// Phase 2 kinds and flags (`AST.md`), spelled out here so this crate builds against a parser that only has phase 1.
// Bodies are not parsed by the loader, but the table covers them so a body parsed later can be placed the same way.
const E_FIELD: u16 = 118;
const E_LIT: u16 = 110;
const E_TUPLE_FIELD: u16 = 119;
const E_FIELD_INIT: u16 = 142;
const E_BUILTIN: u16 = 148;
const F_FI_NUMERIC: u32 = 1 << 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Payload {
    /// A count, a flag word, or `NONE`: copied.
    Plain,
    /// A symbol id (or `NONE`).
    Sym,
    /// A token index (or `NONE`).
    Tok,
}

/// The meaning of the payload of a node of `kind` with `flags` (the 16 flag bits, before `<< 16`).
pub fn of(kind: u16, flags: u32) -> Payload {
    use Payload::*;
    match kind {
        ast::MOD
        | ast::EXTERN_CRATE
        | ast::USE_TREE
        | ast::FN
        | ast::STRUCT
        | ast::UNION
        | ast::ENUM
        | ast::TRAIT
        | ast::TYPE_ALIAS
        | ast::CONST
        | ast::STATIC
        | ast::MACRO_RULES
        | ast::MACRO2
        | ast::ATTR
        | ast::FIELD
        | ast::VARIANT
        | ast::LIFETIME_PARAM
        | ast::TYPE_PARAM
        | ast::CONST_PARAM
        | ast::WHERE_LIFETIME
        | ast::NAME
        | ast::PATH_SEG
        | ast::LIFETIME
        | ast::ASSOC_BINDING
        | ast::LIFETIME_BOUND
        | ast::PAT_IDENT
        | ast::PAT_FIELD
        | ast::REUSE_ITEM
        | E_FIELD
        | E_BUILTIN => Sym,
        E_FIELD_INIT if flags & F_FI_NUMERIC == 0 => Sym,
        E_FIELD_INIT | ast::ABI | E_LIT | E_TUPLE_FIELD => Tok,
        _ => Plain,
    }
}

/// A 256-entry table of [`of`] for kinds with no flag dependence (index = kind, 0 plain, 1 symbol, 2 token), with
/// `E_FIELD_INIT` marked 3 (look at the flags).
pub fn table() -> [u8; 256] {
    let mut t = [0u8; 256];
    for kind in 0..256u16 {
        t[kind as usize] = match (of(kind, 0), of(kind, F_FI_NUMERIC)) {
            (a, b) if a != b => 3,
            (Payload::Plain, _) => 0,
            (Payload::Sym, _) => 1,
            (Payload::Tok, _) => 2,
        };
    }
    t
}

/// Payload class for a packed node `head` (0 plain, 1 symbol, 2 token), using `ptable`.
#[inline]
pub fn class_of(ptable: &[u8; 256], head: u32) -> u8 {
    match ptable[(head & 0xff) as usize] {
        3 => of((head & 0xffff) as u16, head >> 16) as u8,
        c => c,
    }
}
