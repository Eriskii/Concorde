//! Lookahead predicates of the parser machine (`OP_IFX`), skipping helpers and class utilities: ports of the
//! corresponding functions in `shaders/parse.metal`, with the same wrapping `u32` arithmetic.

use super::program::CpuProgram;
use crate::classes as c;
use crate::isa::{CTX_INLINE, CTX_NOSTRUCT, Look, SET_PATHSEG, SET_RANGE_OPS};
use std::sync::atomic::{AtomicU32, Ordering};

/// Terminals covered by a class: glued terminals take 2 or 3 tokens.
const fn glue_table() -> [u8; 128] {
    let mut t = [1u8; 128];
    t[c::COLONCOLON as usize] = 2;
    t[c::ARROW as usize] = 2;
    t[c::FATARROW as usize] = 2;
    t[c::DOTDOT as usize] = 2;
    t[c::DOTDOTEQ as usize] = 3;
    t[c::ELLIPSIS as usize] = 3;
    t
}
static GLUE: [u8; 128] = glue_table();

#[inline(always)]
pub fn glue(cl: u32) -> u32 {
    GLUE[cl as usize & 127] as u32
}

const _: () = assert!(
    c::RPAREN == c::LPAREN + 1
        && c::LBRACK == c::LPAREN + 2
        && c::RBRACK == c::LPAREN + 3
        && c::LBRACE == c::LPAREN + 4
        && c::RBRACE == c::LPAREN + 5
);

#[inline(always)]
pub fn is_open_c(cl: u32) -> bool {
    let d = cl.wrapping_sub(c::LPAREN as u32);
    d < 6 && (d & 1) == 0
}

#[inline(always)]
pub fn is_close_c(cl: u32) -> bool {
    let d = cl.wrapping_sub(c::LPAREN as u32);
    d < 6 && (d & 1) != 0
}

/// The token-tree and class arrays a unit reads, as bare pointers (no lengths: the interpreter loop is short of
/// registers, and every access is in bounds by construction, see the methods).
#[derive(Clone, Copy)]
pub struct View<'a> {
    cls: *const u8,
    tf: *const u8,
    tm: *const AtomicU32,
    set_tab: *const u8,
    jump: *const u32,
    n: u32,
    _borrow: std::marker::PhantomData<&'a ()>,
}

impl<'a> View<'a> {
    pub fn new(cls: &'a [u8], tm: &'a [AtomicU32], flags: &'a [u8], prog: &'a CpuProgram) -> View<'a> {
        assert_eq!(cls.len(), tm.len());
        assert!(flags.len() >= cls.len());
        View {
            cls: cls.as_ptr(),
            tf: flags.as_ptr(),
            tm: tm.as_ptr(),
            set_tab: prog.set_tab.as_ptr(),
            jump: prog.jump.as_ptr(),
            n: cls.len() as u32,
            _borrow: std::marker::PhantomData,
        }
    }

    /// Number of tokens.
    #[inline(always)]
    pub fn n(&self) -> u32 {
        self.n
    }

    /// Class at `p`, or `EOF` at or after the unit's `end`. `end` never exceeds the token count (`run_unit` clamps
    /// the end it starts with and the end it takes from `tm`), so `p < end` is in bounds.
    #[inline(always)]
    pub fn at(&self, p: u32, end: u32) -> u32 {
        debug_assert!(end <= self.n);
        // SAFETY: see above.
        if p < end { unsafe { *self.cls.add(p as usize) as u32 } } else { c::EOF as u32 }
    }

    /// `OP_IF` condition: class(pos) in set `a`, and (if `b`) class(next terminal) in `b`, and (if `c`) the one after.
    #[inline(always)]
    pub fn cond(&self, a: u16, b: u16, c: u16, pos: u32, end: u32) -> bool {
        let c0 = self.at(pos, end);
        if !self.in_set(a, c0) {
            return false;
        }
        if b == 0 {
            return true;
        }
        let p1 = pos.wrapping_add(glue(c0));
        let c1 = self.at(p1, end);
        self.in_set(b, c1) && (c == 0 || self.in_set(c, self.at(p1.wrapping_add(glue(c1)), end)))
    }

    /// Class at `p < end` (the caller checked).
    #[inline(always)]
    pub fn cls(&self, p: u32) -> u32 {
        debug_assert!(p < self.n);
        // SAFETY: callers only pass `p < end <= n`.
        unsafe { *self.cls.add(p as usize) as u32 }
    }

    /// Token flags at `p` (`JOINT` ...). Callers pass a position they just read a class at, so it is inside the
    /// token arrays.
    #[inline(always)]
    pub fn tf(&self, p: u32) -> u8 {
        debug_assert!(p < self.n);
        // SAFETY: see above; `flags` has at least `n` entries (checked in `new`).
        unsafe { *self.tf.add(p as usize) }
    }

    /// The partner of the delimiter at `p`. `p` is a delimiter inside a unit, so it is in bounds.
    #[inline(always)]
    pub fn tm(&self, p: u32) -> u32 {
        debug_assert!(p < self.n);
        // SAFETY: callers pass the position of a delimiter class inside a unit (`p < end <= n`), or `pos + 1`
        // after checking that class is a delimiter.
        unsafe { (*self.tm.add(p as usize)).load(Ordering::Relaxed) }
    }

    /// Is `cl` in class set `set`? Set ids were checked when the program was decoded; the class is masked.
    #[inline(always)]
    pub fn in_set(&self, set: u16, cl: u32) -> bool {
        // SAFETY: `set < n_sets` (decode) and `cl & 127 < 128`.
        unsafe { *self.set_tab.add(((set as usize) << 7) | (cl as usize & 127)) != 0 }
    }

    /// Target of jump table `table` for the class `cl`. Table ids were checked when the program was decoded.
    #[inline(always)]
    pub fn jump_to(&self, table: u16, cl: u32) -> u32 {
        // SAFETY: `table < n_tables` (decode) and `cl & 127 < 128`.
        unsafe { *self.jump.add(((table as usize) << 7) | (cl as usize & 127)) }
    }

    /// Position after the matching `>` of the `<` at `p` (the stopper's position on failure).
    pub fn skip_angles(&self, mut p: u32, end: u32) -> u32 {
        let mut depth = 0u32;
        loop {
            let cl = self.at(p, end);
            if cl == c::EOF as u32 || cl == c::SEMI as u32 || is_close_c(cl) {
                return p;
            }
            if cl == c::LT as u32 {
                depth = depth.wrapping_add(1);
            } else if cl == c::GT as u32 {
                depth = depth.wrapping_sub(1);
                if depth == 0 {
                    return p.wrapping_add(1);
                }
            } else if is_open_c(cl) {
                p = self.tm(p);
            }
            p = p.wrapping_add(glue(cl));
        }
    }

    /// End of a path starting at `p`: `[::] seg (:: seg | ::<..>)*` or a qualified `<..>::seg...`.
    pub fn path_end(&self, mut p: u32, end: u32) -> u32 {
        let cl = self.at(p, end);
        if cl == c::LT as u32 {
            p = self.skip_angles(p, end);
            if self.at(p, end) != c::COLONCOLON as u32 {
                return p;
            }
            p += 2;
        } else if cl == c::COLONCOLON as u32 {
            p += 2;
        }
        loop {
            if !self.in_set(SET_PATHSEG, self.at(p, end)) {
                return p;
            }
            p += 1;
            if self.at(p, end) != c::COLONCOLON as u32 {
                return p;
            }
            let c2 = self.at(p + 2, end);
            if c2 == c::LT as u32 {
                p = self.skip_angles(p + 2, end);
                if self.at(p, end) == c::COLONCOLON as u32 {
                    p += 2;
                    continue;
                }
                return p;
            }
            if !self.in_set(SET_PATHSEG, c2) {
                return p;
            }
            p += 2;
        }
    }

    #[cold]
    #[inline(never)]
    pub fn lookahead(&self, sub: Look, setid: u16, pos: u32, end: u32, ctx: u32, blkpos: u32) -> bool {
        let c0 = self.at(pos, end);
        match sub {
            Look::AfterPath => self.in_set(setid, self.at(self.path_end(pos, end), end)),
            Look::Range => {
                let mut p = pos;
                let mut cl = c0;
                if cl == c::MINUS as u32 {
                    p += 1;
                    cl = self.at(p, end);
                }
                if cl >= c::LIT_INT as u32 && cl <= c::LIT_OTHER as u32 {
                    p += 1;
                } else if cl == c::LT as u32 || cl == c::COLONCOLON as u32 || self.in_set(SET_PATHSEG, cl) {
                    // A path bound, also a global one (`::NUM1 ..= ::m::NUM2`).
                    let q = self.path_end(p, end);
                    if q == p {
                        return false;
                    }
                    p = q;
                } else {
                    return false;
                }
                self.in_set(SET_RANGE_OPS, self.at(p, end))
            }
            Look::Pipe => {
                let mut p = pos;
                while p < end {
                    let cl = self.cls(p);
                    if cl == c::PIPE as u32 {
                        return true;
                    }
                    if matches!(cl as u8, c::COMMA | c::EQ | c::FATARROW | c::KW_IF | c::COLON | c::SEMI | c::KW_IN) {
                        return false;
                    }
                    if is_open_c(cl) {
                        p = self.tm(p);
                    }
                    p = p.wrapping_add(glue(cl));
                }
                false
            }
            Look::Assoc => {
                let mut p = pos + 1;
                let mut cl = self.at(p, end);
                if cl == c::LT as u32 {
                    p = self.skip_angles(p, end);
                    cl = self.at(p, end);
                } else if cl == c::LPAREN as u32 && self.at(p + 1, end) == c::DOTDOT as u32 && self.tm(p) == p + 3 {
                    // `method(..): Bounds` (return-type notation).
                    return self.at(p + 4, end) == c::COLON as u32;
                }
                cl == c::EQ as u32 || cl == c::COLON as u32
            }
            Look::SelfParam => {
                let mut p = pos;
                if c0 == c::AMP as u32 {
                    p += 1;
                    if self.at(p, end) == c::LIFETIME as u32 {
                        p += 1;
                    }
                    let pin_next = self.at(p + 1, end);
                    if self.at(p, end) == c::PIN as u32
                        && (pin_next == c::KW_MUT as u32 || pin_next == c::KW_CONST as u32)
                    {
                        p += 2;
                    } else if self.at(p, end) == c::KW_MUT as u32 {
                        p += 1;
                    }
                } else if c0 == c::KW_MUT as u32 {
                    p += 1;
                }
                if self.at(p, end) != c::KW_SELF_LOWER as u32 {
                    return false;
                }
                let cl = self.at(p + 1, end);
                cl == c::COMMA as u32 || cl == c::COLON as u32 || cl == c::EOF as u32
            }
            Look::VisParen => {
                if self.at(pos + 1, end) != c::LPAREN as u32 {
                    return false;
                }
                let m = self.tm(pos + 1);
                let c1 = self.at(pos + 2, end);
                if c1 == c::KW_IN as u32 {
                    return true;
                }
                m == pos + 3 && (c1 == c::KW_CRATE as u32 || c1 == c::KW_SELF_LOWER as u32 || c1 == c::KW_SUPER as u32)
            }
            Look::AfterFor => {
                if self.at(pos + 1, end) != c::LT as u32 {
                    return false;
                }
                self.in_set(setid, self.at(self.skip_angles(pos + 1, end), end))
            }
            Look::RangeRhs => self.in_set(setid, c0) && !(ctx & CTX_NOSTRUCT as u32 != 0 && c0 == c::LBRACE as u32),
            Look::BlkDone => pos == blkpos,
            Look::MacroPath => {
                let q = self.path_end(pos, end);
                self.at(q, end) == c::BANG as u32 && is_open_c(self.at(q + 1, end))
            }
            Look::ParamColon => {
                let mut p = pos;
                while p < end {
                    let cl = self.cls(p);
                    if cl == c::COLON as u32 {
                        return true;
                    }
                    if cl == c::COMMA as u32 {
                        return false;
                    }
                    if cl == c::LT as u32 {
                        let q = self.skip_angles(p, end);
                        if q <= p {
                            return false;
                        }
                        p = q;
                        continue;
                    }
                    if is_open_c(cl) {
                        p = self.tm(p);
                    }
                    p = p.wrapping_add(glue(cl));
                }
                false
            }
            Look::Inline => ctx & CTX_INLINE as u32 != 0,
            // Classifiers of `SWITCHX`, not predicates: the shader's `default` answers false.
            Look::StmtKind | Look::PathKind => false,
        }
    }
}
