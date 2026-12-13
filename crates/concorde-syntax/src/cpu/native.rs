//! Native steps of the parser machine on the CPU: statement and path classification and binary operator decoding.
//! Ports of `item_at`, `stmt_kind`, `path_kind` and `binop_decode` in `shaders/parse_look.metal`; like them they only
//! read tokens and never create nodes.

use super::look::{View, glue, is_close_c, is_open_c};
use crate::ast::{
    B_ADD, B_AND, B_BITAND, B_BITOR, B_BITXOR, B_DIV, B_EQ, B_GE, B_GT, B_LE, B_LT, B_MUL, B_NE, B_OR, B_REM, B_SHL,
    B_SHR, B_SUB, E_ASSIGN, E_ASSIGN_OP, E_BINARY, E_CAST, E_RANGE, F_RANGE_INCL, F_RANGE_LO,
};
use crate::classes as c;
use crate::isa::{CTX_NOSTRUCT, ERR_ENTER, ERR_EOF_NODE, Look, SET_PATHSEG};

/// A plain path found by `OP_PATH`: `[::] seg (:: seg)*`.
pub struct PlainPath {
    pub global: bool,
    /// First segment token and the number of segments; segments are 3 tokens apart (`seg :: seg`, `::` is two).
    pub first: u32,
    pub nseg: u32,
    /// Token after the path.
    pub end: u32,
}

/// `JOINT` bit of the token flags (`TF_JOINT`).
const TF_JOINT: u8 = concorde_lex::TokenFlags::JOINT;

/// A binary operator (or `as`, `..`, `..=`, assignment) decoded at a position. `kind == 0`: no operator here.
#[derive(Clone, Copy)]
pub struct BinOp {
    pub kind: u32,
    pub flags: u32,
    /// Tokens the operator covers.
    pub len: u32,
    /// Left and right binding power.
    pub lp: u32,
    pub rp: u32,
}

const NO_OP: BinOp = BinOp { kind: 0, flags: 0, len: 1, lp: 0, rp: 0 };

const fn bop(kind: u16, flags: u32, len: u32, lp: u32, rp: u32) -> BinOp {
    BinOp { kind: kind as u32, flags, len, lp, rp }
}

/// `+ - * / % ^ & |` and friends: `op=` is an assignment operator, plain `op` binds at `lp`.
const fn arith(op: u32, lp: u32, c1: u32) -> BinOp {
    if c1 == c::EQ as u32 { bop(E_ASSIGN_OP, op, 2, 2, 2) } else { bop(E_BINARY, op, 1, lp, lp + 1) }
}

impl View<'_> {
    /// `OP_SKIPX`: the end of an opaque expression starting at `pos`: before a depth-0 terminal in set `stop`, a
    /// closing delimiter or the end. With `angles`, commas inside turbofish `::<A, B>` do not stop it.
    pub fn skip_expr(&self, pos: u32, end: u32, stop: u16, angles: bool) -> u32 {
        let (mut p, mut ang) = (pos, 0u32);
        while p < end {
            let cl = self.cls(p);
            if is_open_c(cl) {
                p = self.tm(p).wrapping_add(1);
                continue;
            }
            if is_close_c(cl) || (ang == 0 && self.in_set(stop, cl)) {
                break;
            }
            if angles {
                if cl == c::COLONCOLON as u32 && self.at(p + 2, end) == c::LT as u32 {
                    ang += 1;
                    p += 3;
                    continue;
                }
                if ang > 0 {
                    if cl == c::LT as u32 {
                        ang += 1;
                    } else if cl == c::GT as u32 {
                        ang -= 1;
                    }
                }
            }
            p += glue(cl);
        }
        p
    }

    /// `OP_SWITCH` / `OP_SWITCHX`: the value the jump table is indexed by: the class at `pos`, or for `OP_SWITCHX` the
    /// classification selected by `sub` (anything else gives 0).
    #[inline(always)]
    pub fn switch_value(&self, is_x: bool, sub: u16, pos: u32, end: u32, ctx: u32) -> u32 {
        if !is_x {
            self.at(pos, end)
        } else if sub == Look::StmtKind as u16 {
            self.stmt_kind(pos, end)
        } else if sub == Look::PathKind as u16 {
            self.path_kind(pos, end, ctx)
        } else {
            0
        }
    }

    /// `OP_ATTR`: `#[..]` or `#![..]` at `pos`: whether it is an inner attribute and the position of its closing
    /// bracket, or the error code.
    pub fn attr_at(&self, pos: u32, end: u32) -> Result<(bool, u32), u32> {
        if pos >= end {
            return Err(ERR_EOF_NODE);
        }
        let inner = self.at(pos + 1, end) == c::BANG as u32;
        let lb = pos + 1 + inner as u32;
        if self.at(lb, end) != c::LBRACK as u32 {
            return Err(ERR_ENTER);
        }
        Ok((inner, self.tm(lb)))
    }

    /// `OP_SKIPSET`: the position after the terminals of set `set` that start at `pos`.
    #[inline(always)]
    pub fn skip_set(&self, mut pos: u32, end: u32, set: u16) -> u32 {
        while pos < end {
            let cl = self.cls(pos);
            if !self.in_set(set, cl) {
                break;
            }
            pos += glue(cl);
        }
        pos
    }

    /// `OP_PATH`: a plain path at `pos` (no `::` followed by `<` or by a non-segment). In type position
    /// (`ty`) the terminal after it must not be `<`, `(` or `!`.
    pub fn plain_path(&self, pos: u32, end: u32, ty: bool) -> Option<PlainPath> {
        let mut p = pos;
        let global = self.at(p, end) == c::COLONCOLON as u32;
        if global {
            p += 2;
        }
        let first = p;
        if !self.in_set(SET_PATHSEG, self.at(p, end)) {
            return None;
        }
        let mut nseg = 1;
        p += 1;
        while self.at(p, end) == c::COLONCOLON as u32 {
            if !self.in_set(SET_PATHSEG, self.at(p + 2, end)) {
                return None;
            }
            nseg += 1;
            p += 3;
        }
        if ty {
            let nc = self.at(p, end);
            if nc == c::LT as u32 || nc == c::LPAREN as u32 || nc == c::BANG as u32 {
                return None;
            }
        }
        Some(PlainPath { global, first, nseg, end: p })
    }

    /// Does an item start at the (attribute-free) terminal at `p`? Mirrors rustc's statement-level item detection.
    fn item_at(&self, p: u32, end: u32) -> bool {
        let (c0, c1) = (self.at(p, end) as u8, self.at(p + 1, end) as u8);
        let pathseg = |cl: u8| self.in_set(SET_PATHSEG, cl as u32);
        match c0 {
            c::KW_PUB
            | c::KW_FN
            | c::KW_STRUCT
            | c::KW_ENUM
            | c::KW_TRAIT
            | c::KW_IMPL
            | c::KW_TYPE
            | c::KW_MOD
            | c::KW_EXTERN
            | c::KW_MACRO
            | c::KW_FINAL => true,
            // Not `use || ..` / `use move |x| ..` (ergonomic_clones closures, rustc's `is_use_closure`).
            c::KW_USE => {
                let d = if matches!(c1, c::KW_MOVE | c::KW_ASYNC) { self.at(p + 2, end) as u8 } else { c1 };
                d != c::PIPE
            }
            // Fn delegation: `reuse path ..` (not `reuse::..`, a macro path) or `reuse impl ..` (`is_reuse_item`).
            c::REUSE => pathseg(c1) || c1 == c::LT || c1 == c::KW_IMPL,
            c::KW_STATIC => c1 == c::KW_MUT || c1 == c::UNDERSCORE || pathseg(c1),
            c::UNION => pathseg(c1),
            c::AUTO => c1 == c::KW_TRAIT,
            c::DEFAULT => matches!(
                c1,
                c::KW_FN
                    | c::KW_UNSAFE
                    | c::KW_IMPL
                    | c::KW_CONST
                    | c::KW_TYPE
                    | c::KW_ASYNC
                    | c::KW_EXTERN
                    | c::KW_STATIC
            ),
            c::SAFE => matches!(c1, c::KW_FN | c::KW_STATIC | c::KW_UNSAFE | c::KW_EXTERN),
            c::KW_CONST => {
                if matches!(c1, c::LBRACE | c::KW_STATIC | c::KW_MOVE | c::PIPE) {
                    return false;
                }
                if c1 == c::KW_ASYNC {
                    return matches!(self.at(p + 2, end) as u8, c::KW_UNSAFE | c::KW_EXTERN | c::KW_FN);
                }
                true
            }
            c::KW_UNSAFE => c1 != c::LBRACE,
            c::KW_ASYNC => matches!(c1, c::KW_UNSAFE | c::KW_EXTERN | c::KW_FN),
            c::KW_GEN => matches!(c1, c::KW_FN | c::KW_UNSAFE | c::KW_ASYNC | c::KW_EXTERN | c::KW_CONST),
            _ => false,
        }
    }

    /// Statement kind at `pos` (`Look::StmtKind`): 0 expression, 1 `let`, 2 item, 3 `;`, 4 macro statement,
    /// 5 `super let`.
    pub fn stmt_kind(&self, pos: u32, end: u32) -> u32 {
        let mut p = pos;
        loop {
            let cl = self.at(p, end);
            if cl == c::DOC_OUTER as u32 {
                p += 1;
                continue;
            }
            if cl == c::HASH as u32 && self.at(p + 1, end) == c::LBRACK as u32 {
                p = self.tm(p + 1).wrapping_add(1);
                continue;
            }
            break;
        }
        let c0 = self.at(p, end);
        if c0 == c::SEMI as u32 {
            return 3;
        }
        if c0 == c::KW_LET as u32 {
            return 1;
        }
        if c0 == c::KW_SUPER as u32 && self.at(p + 1, end) == c::KW_LET as u32 {
            return 5;
        }
        if self.item_at(p, end) {
            return 2;
        }
        if self.in_set(SET_PATHSEG, c0) || c0 == c::COLONCOLON as u32 {
            let c1 = self.at(p + 1, end);
            if c1 == c::BANG as u32 || c1 == c::COLONCOLON as u32 || c0 == c::COLONCOLON as u32 {
                let q = self.path_end(p, end);
                if self.at(q, end) == c::BANG as u32 {
                    let d = self.at(q + 1, end);
                    if self.in_set(SET_PATHSEG, d) || d == c::KW_TRY as u32 {
                        return 2; // `name! ident`: item macro
                    }
                    if super::look::is_open_c(d) {
                        let after = self.tm(q + 1).wrapping_add(1);
                        let ca = self.at(after, end);
                        if d == c::LBRACE as u32 {
                            return if ca == c::DOT as u32 || ca == c::QUESTION as u32 { 0 } else { 4 };
                        }
                        return if ca == c::SEMI as u32 { 4 } else { 0 };
                    }
                }
            }
        }
        0
    }

    /// Path expression kind at `pos` (`Look::PathKind`): 0 plain path, 1 macro invocation, 2 struct literal.
    pub fn path_kind(&self, pos: u32, end: u32, ctx: u32) -> u32 {
        let (c0, c1) = (self.at(pos, end), self.at(pos + 1, end));
        if self.in_set(SET_PATHSEG, c0) && c1 != c::COLONCOLON as u32 && c1 != c::BANG as u32 && c1 != c::LBRACE as u32
        {
            return 0;
        }
        let q = self.path_end(pos, end);
        let cl = self.at(q, end);
        if cl == c::BANG as u32 && super::look::is_open_c(self.at(q + 1, end)) {
            return 1;
        }
        if cl == c::LBRACE as u32 && ctx & CTX_NOSTRUCT as u32 == 0 {
            return 2;
        }
        0
    }

    /// The binary operator at `pos`. Multi-character operators are built from single-character terminals that are
    /// `JOINT`.
    #[inline(always)]
    pub fn binop_decode(&self, pos: u32, end: u32) -> BinOp {
        let c0 = self.at(pos, end);
        if c0 == c::EOF as u32 {
            return NO_OP;
        }
        let j0 = self.tf(pos) & TF_JOINT != 0;
        let c1 = if j0 { self.at(pos + 1, end) } else { c::EOF as u32 };
        match c0 as u8 {
            c::PLUS => arith(B_ADD, 11, c1),
            c::MINUS => arith(B_SUB, 11, c1),
            c::STAR => arith(B_MUL, 12, c1),
            c::SLASH => arith(B_DIV, 12, c1),
            c::PERCENT => arith(B_REM, 12, c1),
            c::CARET => arith(B_BITXOR, 8, c1),
            c::AMP => {
                if c1 == c::AMP as u32 {
                    bop(E_BINARY, B_AND, 2, 5, 6)
                } else {
                    arith(B_BITAND, 9, c1)
                }
            }
            c::PIPE => {
                if c1 == c::PIPE as u32 {
                    bop(E_BINARY, B_OR, 2, 4, 5)
                } else {
                    arith(B_BITOR, 7, c1)
                }
            }
            c::LT | c::GT => {
                let lt = c0 == c::LT as u32;
                if c1 == c0 {
                    let c2 = if self.tf(pos + 1) & TF_JOINT != 0 { self.at(pos + 2, end) } else { c::EOF as u32 };
                    let op = if lt { B_SHL } else { B_SHR };
                    if c2 == c::EQ as u32 { bop(E_ASSIGN_OP, op, 3, 2, 2) } else { bop(E_BINARY, op, 2, 10, 11) }
                } else if c1 == c::EQ as u32 {
                    bop(E_BINARY, if lt { B_LE } else { B_GE }, 2, 6, 7)
                } else {
                    bop(E_BINARY, if lt { B_LT } else { B_GT }, 1, 6, 7)
                }
            }
            c::EQ => {
                if c1 == c::EQ as u32 {
                    bop(E_BINARY, B_EQ, 2, 6, 7)
                } else {
                    bop(E_ASSIGN, 0, 1, 2, 2)
                }
            }
            c::BANG if c1 == c::EQ as u32 => bop(E_BINARY, B_NE, 2, 6, 7),
            c::DOTDOT => bop(E_RANGE, F_RANGE_LO, 2, 3, 4),
            c::DOTDOTEQ => bop(E_RANGE, F_RANGE_LO | F_RANGE_INCL, 3, 3, 4),
            c::KW_AS => bop(E_CAST, 0, 1, 13, 14),
            _ => NO_OP,
        }
    }
}

/// Kind ids the interpreter compares `BinOp::kind` against.
pub const K_E_CAST: u32 = E_CAST as u32;
pub const K_E_RANGE: u32 = E_RANGE as u32;
