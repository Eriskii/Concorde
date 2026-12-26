//! The per-file lexing loop. Tokens go to a worker's scratch (struct-of-arrays, same layout as the output) with
//! symbol-bearing tokens carrying a worker-local symbol id in `aux`; placement and the final ids come later.

use super::cls::*;
use super::merge::LOCAL_TAG;
use super::simd::{skip_ident_with, skip_ws_with};
use super::symtab::SymTab;
use super::token::*;
use crate::token::{NO_SYM, TokenFlags as TF};

/// Where a file's tokens are written: five arrays with room for at least one token per source byte of the file.
pub struct Out {
    pub kind: *mut u8,
    pub flags: *mut u8,
    pub lo: *mut u32,
    pub hi: *mut u32,
    pub aux: *mut u32,
    /// Tokens written so far.
    pub n: usize,
}

impl Out {
    #[inline(always)]
    fn push(&mut self, kind: u8, flags: u8, lo: usize, hi: usize, aux: u32) {
        // SAFETY: the caller sized the arrays for one token per source byte, and a token takes at least one byte.
        unsafe {
            *self.kind.add(self.n) = kind;
            *self.flags.add(self.n) = flags;
            *self.lo.add(self.n) = lo as u32;
            *self.hi.add(self.n) = hi as u32;
            *self.aux.add(self.n) = aux;
        }
        self.n += 1;
    }
}

/// A local symbol id as stored in a token: dynamic ids carry `LOCAL_TAG` (see `merge`), pre-seeded ones are final.
#[inline(always)]
fn tag(id: u32) -> u32 {
    if id >= crate::sym::FIRST_DYNAMIC { id | LOCAL_TAG } else { id }
}

/// Lexes the file `src.b[a..src.fe]`, appending its tokens to `out` and interning names in `tab`.
pub fn lex_file(src: Src, a: usize, out: &mut Out, tab: &mut SymTab) {
    lex_units(src, src.file_prologue(a), src.fe, out, tab);
}

/// Lexes the units (tokens, whitespace runs, comments) of the file `src` that start in `p..stop`, from `p`, which
/// must be a unit boundary; the last one may end after `stop`. Returns where it ended: `stop` exactly when `stop`
/// is a unit boundary too, so lexing from there gives the file's own tokens (lexing is context-free from a
/// boundary).
pub fn lex_units(src: Src, mut p: usize, stop: usize, out: &mut Out, tab: &mut SymTab) -> usize {
    let (b, fe) = (src.b, src.fe);
    let neon = concorde_cpu::Capabilities::global().has_neon();
    debug_assert!(stop <= fe);
    while p < stop {
        let c = src.at(p);
        match CLASS[c as usize] {
            C_WS => {
                p += 1;
                // ~75% of whitespace in Rust source is a single `' '` between tokens; avoid NEON setup on 1-byte gaps.
                if p < fe && CLASS[src.at(p) as usize] == C_WS {
                    p = skip_ws_with(b, p + 1, fe, neon);
                }
            }
            cl @ (C_IDENT | C_IDENT_RBC) if cl == C_IDENT || !special_prefix(&src, c, p) => {
                let mut e = skip_ident_with(b, p + 1, fe, neon);
                if e < fe && src.at(e) >= 0x80 {
                    e = src.eat_id_cont(e);
                    if src.emoji_at(e) {
                        let end = src.eat_id_or_emoji(e);
                        out.push(ERROR, 0, p, end, crate::token::error_code::BAD_IDENT);
                        p = end;
                        continue;
                    }
                }
                let id = tab.intern(b, p, e - p);
                out.push(IDENT, 0, p, e, tag(id));
                p = e;
            }
            C_PUNCT => {
                let joint = src.punct_start(p + 1) as u8;
                out.push(PUNCT, joint, p, p + 1, c as u32);
                p += 1;
            }
            C_DELIM => {
                // `(` is 0x28 and `)` 0x29; `[` and `]` 0x5B and 0x5D; `{` and `}` 0x7B and 0x7D.
                let kind = OPEN_PAREN
                    + match c {
                        b'(' => 0,
                        b')' => 1,
                        b'[' => 2,
                        b']' => 3,
                        b'{' => 4,
                        _ => 5,
                    };
                out.push(kind, 0, p, p + 1, c as u32);
                p += 1;
            }
            _ => {
                let t = src.lex_one(p);
                if t.kind != K_SKIP {
                    emit_slow(&src, out, tab, p, t);
                }
                p = t.end as usize;
            }
        }
    }
    p
}

/// Whether the `r`, `b` or `c` at `p` begins a raw identifier, a raw/byte/c string or a byte char, which
/// `Src::lex_one` handles.
#[inline(always)]
fn special_prefix(src: &Src, c: u8, p: usize) -> bool {
    let c1 = src.rd(p + 1);
    let q = |x: u8| c1 == x as u32;
    let raw_start = |src: &Src| {
        let c2 = src.rd(p + 2);
        q(b'r') && (c2 == b'"' as u32 || c2 == b'#' as u32)
    };
    match c {
        b'r' => q(b'#') || q(b'"'),
        b'b' => q(b'\'') || q(b'"') || raw_start(src),
        _ => q(b'"') || raw_start(src),
    }
}

/// Emits a token from the general path, interning its name (identifier, lifetime or literal suffix).
fn emit_slow(src: &Src, out: &mut Out, tab: &mut SymTab, p: usize, t: T) {
    let end = t.end as usize;
    let mut flags = t.flags;
    let mut aux = t.aux;
    match t.kind {
        PUNCT => {
            if src.punct_start(end) {
                flags |= TF::JOINT;
            }
        }
        IDENT | LIFETIME => aux = tag(tab.intern(src.b, aux as usize, end - aux as usize)),
        LIT_INT..=LIT_RAW_C_STR if aux != NO_SYM => aux = tag(tab.intern(src.b, aux as usize, end - aux as usize)),
        _ => {}
    }
    out.push(t.kind, flags, p, end, aux);
}
