//! Fragment recognizers: where does an `expr`, `ty`, `pat`, ... starting at a token end?
//!
//! These are not parsers. The parser's job is the tree; the matcher only needs the extent, and Rust's follow-set
//! rules make that cheap: an `expr` can only be followed by `=>`, `,` or `;`, a `pat` by `=>`, `,`, `=`, `if`, `in`
//! (and `|` for `pat_param`), a `ty` ends where the type grammar ends. So each recognizer is a flat scan with a small
//! amount of state (turbofish, closure parameters, `as` types, qualified paths, angle depth), no recursion and no
//! allocation, which is what lets `shaders/frag.metal` mirror it line by line.
//!
//! `NONE` (`u32::MAX`) means "no such fragment here". Every function takes the exclusive limit `end` (the end of the
//! invocation arguments) and never reads at or beyond it.

pub mod expr;
pub mod item;
pub mod ty;

use crate::isa::*;
use crate::tok::*;
use concorde_lex::sym::*;

pub struct Rec<'a> {
    pub v: TokView<'a>,
    pub end: usize,
}

#[inline]
pub(crate) fn reserved(s: u32) -> bool {
    s < UNDERSCORE
}

impl Rec<'_> {
    #[inline]
    pub fn k(&self, i: usize) -> u8 {
        if i < self.end { self.v.kind[i] } else { 255 }
    }
    #[inline]
    pub fn kw(&self, i: usize, s: u32) -> bool {
        i < self.end
            && self.v.kind[i] == kind::IDENT
            && self.v.aux[i] == s
            && self.v.flags[i] & (F_RAW | F_WEAK) == 0
    }
    #[inline]
    pub fn ident(&self, i: usize) -> bool {
        self.k(i) == kind::IDENT
    }
    /// A raw identifier (`r#struct`) or an older-edition keyword that is a plain identifier here (`F_WEAK`): never a keyword.
    #[inline]
    pub fn raw(&self, i: usize) -> bool {
        self.ident(i) && self.v.flags[i] & (F_RAW | F_WEAK) != 0
    }
    #[inline]
    pub fn p(&self, i: usize, c: u8) -> bool {
        i < self.end && self.v.kind[i] == kind::PUNCT && self.v.aux[i] == c as u32
    }
    #[inline]
    pub fn joint(&self, i: usize) -> bool {
        i < self.end && self.v.flags[i] & F_JOINT != 0
    }
    /// Two punctuation tokens `a b` written without a space.
    #[inline]
    pub fn p2(&self, i: usize, a: u8, b: u8) -> bool {
        self.p(i, a) && self.joint(i) && self.p(i + 1, b)
    }
    #[inline]
    pub fn open(&self, i: usize) -> bool {
        kind::is_open(self.k(i))
    }
    #[inline]
    pub fn ge(&self, i: usize) -> usize {
        group_end(&self.v, i, self.end)
    }
    /// Index after the group opened at `i`, or `NONE` if it does not close.
    #[inline]
    pub fn after_group(&self, i: usize) -> u32 {
        let c = self.ge(i);
        if c >= self.end { NONE } else { c as u32 + 1 }
    }
    /// Next token after the single token tree at `i`: a forwarded `$e:expr` stays one opaque `tt` even when its
    /// parser-invisible group was elided (`F_EXPR_OPEN`/`F_EXPR_CLOSE`), including nested forwarded expressions.
    #[inline]
    pub(crate) fn after_tt(&self, i: usize) -> u32 {
        let k = self.v.kind[i];
        if kind::is_open(k) {
            self.after_group(i)
        } else if self.v.flags[i] & F_EXPR_OPEN != 0 {
            let mut depth = 0u32;
            for j in i..self.end {
                let flags = self.v.flags[j];
                if flags & F_EXPR_OPEN != 0 {
                    depth += 1;
                }
                if flags & F_EXPR_CLOSE != 0 && self.v.kind[j] != kind::DOC {
                    depth -= 1;
                    if depth == 0 {
                        return j as u32 + 1;
                    }
                }
            }
            NONE
        } else if k == kind::PUNCT && self.v.flags[i] & F_JOINT != 0 {
            (i + glue_len(&self.v, i, self.end)) as u32
        } else {
            i as u32 + 1
        }
    }
    #[inline]
    pub fn lit(&self, i: usize) -> bool {
        kind::is_lit(self.k(i))
    }
    #[inline]
    pub fn lifetime(&self, i: usize) -> bool {
        self.k(i) == kind::LIFETIME
    }
}

/// Can a fragment of kind `fk` start at token `i` (`i < end`)? Mirrors rustc's `nonterminal_may_begin_with`.
pub fn may_begin(fk: u32, r: &Rec, i: usize) -> bool {
    let (k, a) = (r.k(i), if i < r.end { r.v.aux[i] } else { 0 });
    match fk {
        FK_IDENT => k == kind::IDENT && a != UNDERSCORE && r.v.flags[i] & F_EXPR_OPEN == 0,
        FK_LIFETIME => k == kind::LIFETIME,
        FK_TT => i < r.end && !kind::is_close(k),
        FK_BLOCK => k == kind::OPEN_BRACE,
        FK_LITERAL => {
            let boolean =
                |j: usize| j < r.end && r.k(j) == kind::IDENT && (r.v.aux[j] == KW_TRUE || r.v.aux[j] == KW_FALSE);
            // rustc's literal fragment: a literal or `true`/`false`, with an optional `-` (`-true` included). An
            // interpolated fragment (an invisible group) only when its first token can begin one (rustc's
            // `can_begin_literal_maybe_minus` of the metavariable: `$e:expr` = `MyError { .. }` is no literal, so
            // anyhow's `__anyhow!` takes its `$err:expr` arm, not `$msg:literal`).
            let invis = |j: usize| r.k(j) == kind::OPEN_PAREN && r.v.flags[j] & F_INVIS != 0;
            r.lit(i)
                || r.p(i, b'-') && (r.lit(i + 1) || boolean(i + 1))
                || k == kind::IDENT && (a == KW_TRUE || a == KW_FALSE)
                || invis(i) && (r.lit(i + 1) || r.p(i + 1, b'-') || boolean(i + 1) || invis(i + 1))
        }
        // rustc's `nonterminal_may_begin_with`: the follow set of `vis` (`,`, an identifier, which covers `priv` and
        // keywords) or a type. A repetition before `$v:vis` (`$(#[$m:meta])* $v:vis`) must not be ambiguous at `#`.
        FK_VIS => k == kind::IDENT || r.p(i, b',') || ty::can_begin_type(r, i),
        FK_META => k == kind::IDENT || r.p2(i, b':', b':'),
        FK_PATH => k == kind::IDENT || r.p2(i, b':', b':') || r.p(i, b'<'),
        FK_TY => ty::can_begin_type(r, i),
        FK_PAT | FK_PAT_PARAM => item::can_begin_pat(r, i),
        FK_EXPR => expr::can_begin_expr(r, i),
        FK_EXPR_2021 => expr::can_begin_expr_2021(r, i),
        // rustc's empty statement `;` too.
        FK_STMT => expr::can_begin_expr(r, i) || item::can_begin_item(r, i) || r.p(i, b';'),
        FK_ITEM => item::can_begin_item(r, i),
        FK_GUARD => r.kw(i, KW_IF),
        _ => false,
    }
}

/// End (exclusive) of the fragment of kind `fk` starting at `i`, or `NONE`. `i == end` is only valid for `vis`.
pub fn recognize(fk: u32, r: &Rec, i: usize) -> u32 {
    if i >= r.end {
        return if fk == FK_VIS { i as u32 } else { NONE };
    }
    match fk {
        FK_IDENT | FK_LIFETIME => i as u32 + 1,
        FK_TT => r.after_tt(i),
        FK_BLOCK => r.after_group(i),
        FK_LITERAL => {
            if r.open(i) {
                r.after_group(i)
            } else if r.p(i, b'-') {
                i as u32 + 2
            } else {
                i as u32 + 1
            }
        }
        FK_VIS => item::skip_vis(r, i),
        FK_META => item::skip_meta(r, i),
        FK_PATH => ty::skip_path(r, i),
        FK_TY => ty::skip_ty(r, i),
        FK_PAT => item::skip_pat(r, i, true),
        FK_PAT_PARAM => item::skip_pat(r, i, false),
        FK_EXPR => expr::skip_expr(r, i),
        FK_EXPR_2021 => expr::skip_expr_2021(r, i),
        FK_STMT => item::skip_stmt(r, i),
        FK_ITEM => item::skip_item(r, i),
        FK_GUARD => item::skip_guard(r, i),
        _ => NONE,
    }
}
