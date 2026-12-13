//! The shape of an `assert!` condition, recovered from its tokens for `asserting.rs`: a small precedence parser that
//! knows only what rustc's `manage_cond_expr` walks: which subexpressions it visits (not callees, method receivers,
//! field bases, closures, blocks, macro calls or `let` patterns) and whether each operator consumes its operands.

use super::*;
use crate::frag::Rec;
use crate::frag::expr::skip_expr;
use crate::frag::item::skip_pat;
use crate::frag::ty::{skip_angle, skip_ty};
use concorde_lex::sym::*;

/// Node of the condition's shape.
pub(super) enum N {
    /// A single-segment path `lo..hi` (`x`, `f::<T>`); `true`: a struct literal's shorthand field (`S { x }`).
    Path(usize, usize, bool),
    /// Visits nothing (literals, blocks, closures, field accesses, macro calls, assignments, ...).
    Skip,
    /// Visits its children with the current consumption.
    Walk(Vec<usize>),
    /// Visits its children with consumption `.0` (binary and unary operators, borrows).
    Set(bool, Vec<usize>),
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Assign,
    Range,
    As,
    /// A binary operator; `true` when it consumes its operands (rustc's list: arithmetic, bit and logic operators).
    Bin(bool),
}

/// Recursion limit of the parser (deeper conditions get no captures).
const DEPTH: u32 = 64;

pub(super) struct Tree<'a> {
    pub r: Rec<'a>,
    pub nodes: Vec<N>,
    pub depth: u32,
}

impl Tree<'_> {
    fn push(&mut self, n: N) -> usize {
        self.nodes.push(n);
        self.nodes.len() - 1
    }

    /// The binary operator at `i`: (precedence, operator, tokens).
    fn binop(&self, i: usize) -> Option<(u8, Op, usize)> {
        let r = &self.r;
        if r.kw(i, KW_AS) {
            return Some((12, Op::As, 1));
        }
        if r.k(i) != kind::PUNCT {
            return None;
        }
        let c = r.v.aux[i] as u8;
        let j = |c2: u8| r.p2(i, c, c2);
        let j3 = |c2: u8, c3: u8| r.p2(i, c, c2) && r.p2(i + 1, c2, c3);
        Some(match c {
            b'=' if j(b'=') => (5, Op::Bin(false), 2),
            b'=' if j(b'>') => return None,
            b'=' => (1, Op::Assign, 1),
            b'!' if j(b'=') => (5, Op::Bin(false), 2),
            b'<' | b'>' if j3(c, b'=') => (1, Op::Assign, 3),
            b'<' | b'>' if j(c) => (9, Op::Bin(true), 2),
            b'<' | b'>' if j(b'=') => (5, Op::Bin(false), 2),
            b'<' | b'>' => (5, Op::Bin(false), 1),
            b'&' | b'|' if j(c) => (if c == b'&' { 4 } else { 3 }, Op::Bin(true), 2),
            b'&' | b'|' | b'^' | b'+' | b'-' | b'*' | b'/' | b'%' if j(b'=') => (1, Op::Assign, 2),
            b'&' => (8, Op::Bin(true), 1),
            b'|' => (6, Op::Bin(true), 1),
            b'^' => (7, Op::Bin(true), 1),
            b'+' | b'-' => (10, Op::Bin(true), 1),
            b'*' | b'/' | b'%' => (11, Op::Bin(true), 1),
            b'.' if j3(b'.', b'=') || j3(b'.', b'.') => (2, Op::Range, 3),
            b'.' if j(b'.') => (2, Op::Range, 2),
            _ => return None,
        })
    }

    /// Whether an operand can start at `i` (the optional end of a range).
    fn operand_at(&self, i: usize, ns: bool) -> bool {
        i < self.r.end && crate::frag::expr::can_begin_expr(&self.r, i) && !(ns && self.r.k(i) == kind::OPEN_BRACE)
    }

    /// An expression at `i` whose binary operators bind at least `min`; `ns`: no struct literal (an `if` or
    /// `match` head). Returns (node, end).
    pub fn expr(&mut self, i: usize, min: u8, ns: bool) -> Option<(usize, usize)> {
        self.depth += 1;
        if self.depth > DEPTH {
            return None;
        }
        let r = self.expr_in(i, min, ns);
        self.depth -= 1;
        r
    }

    fn expr_in(&mut self, i: usize, min: u8, ns: bool) -> Option<(usize, usize)> {
        let (mut lhs, mut i) = if min <= 2 && self.binop(i).is_some_and(|(_, op, _)| op == Op::Range) {
            // `..b`, `..=b`, `..`
            let (_, _, len) = self.binop(i)?;
            let j = i + len;
            if self.operand_at(j, ns) {
                let (rhs, e) = self.expr(j, 3, ns)?;
                (self.push(N::Walk(vec![rhs])), e)
            } else {
                (self.push(N::Skip), j)
            }
        } else {
            self.unary(i, ns)?
        };
        while let Some((prec, op, len)) = self.binop(i) {
            if prec < min {
                break;
            }
            let j = i + len;
            match op {
                Op::As => {
                    let e = skip_ty(&self.r, j);
                    if e == NONE {
                        return None;
                    }
                    lhs = self.push(N::Walk(vec![lhs]));
                    i = e as usize;
                }
                Op::Assign => {
                    let (_, e) = self.expr(j, prec, ns)?;
                    lhs = self.push(N::Skip);
                    i = e;
                }
                Op::Range => {
                    if self.operand_at(j, ns) {
                        let (rhs, e) = self.expr(j, 3, ns)?;
                        lhs = self.push(N::Walk(vec![lhs, rhs]));
                        i = e;
                    } else {
                        lhs = self.push(N::Walk(vec![lhs]));
                        i = j;
                    }
                }
                Op::Bin(consumed) => {
                    let (rhs, e) = self.expr(j, prec + 1, ns)?;
                    lhs = self.push(N::Set(consumed, vec![lhs, rhs]));
                    i = e;
                }
            }
        }
        Some((lhs, i))
    }

    /// Prefix operators, then a primary with its postfix operators.
    fn unary(&mut self, i: usize, ns: bool) -> Option<(usize, usize)> {
        self.depth += 1;
        if self.depth > DEPTH {
            return None;
        }
        let r = &self.r;
        let out = if r.p(i, b'-') || r.p(i, b'!') || r.p(i, b'*') {
            // `-x` and `!x` consume their operand, a dereference does not.
            let consumed = !r.p(i, b'*');
            self.unary(i + 1, ns).map(|(c, e)| (self.push(N::Set(consumed, vec![c])), e))
        } else if r.p(i, b'&') {
            // `&x` (not consumed), `&mut x` (consumed), `&raw const x`, `&raw mut x`.
            let (mut j, mut m) = (i + 1, false);
            if r.kw(j, KW_MUT) {
                (j, m) = (j + 1, true);
            } else if r.kw(j, RAW) && (r.kw(j + 1, KW_CONST) || r.kw(j + 1, KW_MUT)) {
                (j, m) = (j + 2, r.kw(j + 1, KW_MUT));
            }
            self.unary(j, ns).map(|(c, e)| (self.push(N::Set(m, vec![c])), e))
        } else {
            self.primary(i, ns).and_then(|(n, e)| self.postfix(n, e))
        };
        self.depth -= 1;
        out
    }

    fn postfix(&mut self, mut n: usize, mut i: usize) -> Option<(usize, usize)> {
        loop {
            let r = &self.r;
            if r.p(i, b'?') {
                (n, i) = (self.push(N::Skip), i + 1);
            } else if r.p(i, b'.') && !r.p2(i, b'.', b'.') {
                let j = i + 1;
                if r.ident(j) && !r.kw(j, KW_AWAIT) {
                    // A method call visits its arguments only, a field access nothing.
                    let mut k = j + 1;
                    if r.p2(k, b':', b':') && r.p(k + 2, b'<') {
                        let e = skip_angle(r, k + 2);
                        if e == NONE {
                            return None;
                        }
                        k = e as usize;
                    }
                    if r.k(k) == kind::OPEN_PAREN {
                        let (args, e, _) = self.list(k)?;
                        (n, i) = (self.push(N::Walk(args)), e);
                    } else {
                        (n, i) = (self.push(N::Skip), j + 1);
                    }
                } else if r.ident(j) || r.lit(j) {
                    // `.await`, `.0` (`.0.1` is one float token).
                    (n, i) = (self.push(N::Skip), j + 1);
                } else {
                    return None;
                }
            } else if r.k(i) == kind::OPEN_PAREN {
                // A call visits its arguments, not the callee.
                let (args, e, _) = self.list(i)?;
                (n, i) = (self.push(N::Walk(args)), e);
            } else if r.k(i) == kind::OPEN_BRACKET {
                let (idx, e, _) = self.list(i)?;
                if idx.len() != 1 {
                    return None;
                }
                (n, i) = (self.push(N::Walk(vec![n, idx[0]])), e);
            } else {
                return Some((n, i));
            }
        }
    }

    /// The comma-separated expressions of the group opened at `open` (a `;` once: `[x; n]`): (nodes, end, whether a
    /// comma ended it).
    fn list(&mut self, open: usize) -> Option<(Vec<usize>, usize, bool)> {
        let close = self.r.ge(open);
        if close >= self.r.end {
            return None;
        }
        let saved = self.r.end;
        self.r.end = close;
        let (mut v, mut i, mut comma) = (vec![], open + 1, false);
        while i < close {
            let (n, e) = self.expr(i, 0, false)?;
            v.push(n);
            comma = false;
            if e == close {
                i = e;
                break;
            }
            if !(self.r.p(e, b',') || self.r.p(e, b';') && self.r.k(open) == kind::OPEN_BRACKET && v.len() == 1) {
                return None;
            }
            (i, comma) = (e + 1, true);
        }
        self.r.end = saved;
        (i == close).then_some((v, close + 1, comma))
    }

    fn primary(&mut self, i: usize, ns: bool) -> Option<(usize, usize)> {
        let r = &self.r;
        let k = r.k(i);
        if k == kind::OPEN_PAREN || k == kind::OPEN_BRACKET {
            // Parentheses, invisible ones, tuples, arrays and `[x; n]` all visit their elements.
            let (v, e, _) = self.list(i)?;
            return Some((self.push(N::Walk(v)), e));
        }
        if k == kind::OPEN_BRACE {
            let e = r.after_group(i);
            return (e != NONE).then(|| (self.push(N::Skip), e as usize));
        }
        if r.lit(i) {
            return Some((self.push(N::Skip), i + 1));
        }
        let skip_whole = |t: &mut Self| {
            let e = skip_expr(&t.r, i);
            (e != NONE).then(|| (t.push(N::Skip), e as usize))
        };
        if k == kind::LIFETIME || r.p(i, b'|') {
            // A labeled block or loop, a closure.
            return skip_whole(self);
        }
        if k == kind::IDENT && !r.raw(i) {
            match r.v.aux[i] {
                KW_TRUE | KW_FALSE => return Some((self.push(N::Skip), i + 1)),
                KW_IF => return self.if_expr(i),
                KW_MATCH => {
                    let (s, e) = self.expr(i + 1, 0, true)?;
                    let after = self.r.after_group(e);
                    return (self.r.k(e) == kind::OPEN_BRACE && after != NONE)
                        .then(|| (self.push(N::Walk(vec![s])), after as usize));
                }
                KW_LET => {
                    let p = skip_pat(&self.r, i + 1, true);
                    if p == NONE || !self.r.p(p as usize, b'=') {
                        return None;
                    }
                    // The scrutinee binds tighter than `&&` (`let P = a && b` tests `a`).
                    let (s, e) = self.expr(p as usize + 1, 5, true)?;
                    return Some((self.push(N::Walk(vec![s])), e));
                }
                KW_SELF_LOWER | KW_SELF_UPPER | KW_SUPER | KW_CRATE => {}
                a if crate::frag::reserved(a) => return skip_whole(self),
                _ => {}
            }
        }
        if k == kind::IDENT || r.p2(i, b':', b':') || r.p(i, b'<') {
            return self.path(i, ns);
        }
        None
    }

    /// `if c {..} else if d {..} else {..}`: rustc visits the first condition only.
    fn if_expr(&mut self, i: usize) -> Option<(usize, usize)> {
        let (c, e) = self.expr(i + 1, 0, true)?;
        let mut j = self.r.after_group(e);
        if self.r.k(e) != kind::OPEN_BRACE || j == NONE {
            return None;
        }
        while self.r.kw(j as usize, KW_ELSE) {
            let k = j as usize + 1;
            if self.r.kw(k, KW_IF) {
                let (_, e) = self.expr(k + 1, 0, true)?;
                if self.r.k(e) != kind::OPEN_BRACE {
                    return None;
                }
                j = self.r.after_group(e);
            } else if self.r.k(k) == kind::OPEN_BRACE {
                j = self.r.after_group(k);
                break;
            } else {
                return None;
            }
            if j == NONE {
                return None;
            }
        }
        (j != NONE).then(|| (self.push(N::Walk(vec![c])), j as usize))
    }

    /// A path expression, a macro call or a struct literal.
    fn path(&mut self, i: usize, ns: bool) -> Option<(usize, usize)> {
        let r = &self.r;
        let (mut j, mut single) = (i, true);
        if r.p2(j, b':', b':') {
            (j, single) = (j + 2, false);
        }
        if r.p(j, b'<') {
            let e = skip_angle(r, j);
            if e == NONE || !r.p2(e as usize, b':', b':') {
                return None;
            }
            (j, single) = (e as usize + 2, false);
        }
        let mut segs = 0;
        loop {
            if !r.ident(j) {
                return None;
            }
            j += 1;
            segs += 1;
            if !r.p2(j, b':', b':') {
                break;
            }
            if r.p(j + 2, b'<') {
                let e = skip_angle(r, j + 2);
                if e == NONE {
                    return None;
                }
                j = e as usize;
                if !r.p2(j, b':', b':') {
                    break;
                }
            }
            j += 2;
        }
        if r.p(j, b'!') && r.open(j + 1) {
            let e = r.after_group(j + 1);
            return (e != NONE).then(|| (self.push(N::Skip), e as usize));
        }
        if !ns && r.k(j) == kind::OPEN_BRACE {
            return self.struct_lit(j);
        }
        let n = if single && segs == 1 { N::Path(i, j, false) } else { N::Skip };
        Some((self.push(n), j))
    }

    /// `{ a: x, b, ..base }`: the fields' expressions and the base.
    fn struct_lit(&mut self, open: usize) -> Option<(usize, usize)> {
        let close = self.r.ge(open);
        if close >= self.r.end {
            return None;
        }
        let saved = self.r.end;
        self.r.end = close;
        let (mut kids, mut i) = (vec![], open + 1);
        while i < close {
            let r = &self.r;
            if r.p2(i, b'.', b'.') {
                i += 2;
                if i < close {
                    let (b, e) = self.expr(i, 0, false)?;
                    kids.push(b);
                    i = e;
                }
                break;
            }
            if (r.ident(i) || r.lit(i)) && r.p(i + 1, b':') && !r.p2(i + 1, b':', b':') {
                let (v, e) = self.expr(i + 2, 0, false)?;
                kids.push(v);
                i = e;
            } else if r.ident(i) {
                kids.push(self.push(N::Path(i, i + 1, true)));
                i += 1;
            } else {
                return None;
            }
            if i == close {
                break;
            }
            if !self.r.p(i, b',') {
                return None;
            }
            i += 1;
        }
        self.r.end = saved;
        (i == close).then(|| (self.push(N::Walk(kids)), close + 1))
    }

    /// The paths rustc's walk captures, in its order: (lo, hi, consumed, shorthand).
    pub fn walk(&self, root: usize) -> Vec<(usize, usize, bool, bool)> {
        let mut out = vec![];
        let mut stack = vec![(root, true)];
        while let Some((n, consumed)) = stack.pop() {
            match &self.nodes[n] {
                N::Path(lo, hi, short) => out.push((*lo, *hi, consumed, *short)),
                N::Skip => {}
                N::Walk(v) => stack.extend(v.iter().rev().map(|&c| (c, consumed))),
                N::Set(b, v) => stack.extend(v.iter().rev().map(|&c| (c, *b))),
            }
        }
        out
    }
}
