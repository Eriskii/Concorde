//! Token trees on the CPU: the same `tree_match`, `file_tok` and `file_err` as `tree::encode_token_trees`.
//!
//! The GPU matches by depth over the whole concatenated token stream. That equals a plain stack over the stream
//! (an open at depth `d` matches the first later close that brings the depth below `d`; a close with an empty
//! stack matches nothing). The CPU runs one stack per file, in parallel. A file whose delimiters all match inside
//! the file ("perfect") is final. A file with leftovers (extra closes, then unclosed opens) is rare and always an
//! error file; its leftovers are resolved against neighbouring files serially by [`resolve_global`], which is the
//! stack semantics of the whole stream restricted to the leftovers.

use crate::classes as c;
use std::sync::atomic::{AtomicU32, Ordering};

pub const NONE: u32 = u32::MAX;

/// What matching one file inside itself leaves over.
#[derive(Default, Debug)]
pub struct Local {
    /// Smallest open delimiter whose partner has a different kind (`NONE` if none).
    pub bad: u32,
    /// Closes found with an empty stack.
    pub closes: Vec<u32>,
    /// Opens still on the stack at the end of the file.
    pub opens: Vec<u32>,
}

impl Local {
    pub fn perfect(&self) -> bool {
        self.closes.is_empty() && self.opens.is_empty()
    }
}

/// Matches the delimiters of tokens `lo..hi` among themselves. `cls` and `tm` hold exactly those tokens (`cls[i - lo]`
/// is the class of token `i`); writes `tm[i - lo]` for every token of the range. `stack` is scratch.
pub fn match_file(cls: &[u8], lo: usize, hi: usize, tm: &[AtomicU32], stack: &mut Vec<u32>) -> Local {
    assert!(tm.len() == hi - lo && cls.len() == hi - lo);
    stack.clear();
    let mut local = Local { bad: NONE, ..Default::default() };
    #[cfg(target_arch = "aarch64")]
    let mut i = if concorde_cpu::Capabilities::global().has_neon() {
        neon_blocks(cls, lo, hi, tm, stack, &mut local)
    } else {
        lo
    };
    #[cfg(not(target_arch = "aarch64"))]
    let mut i = lo;
    while i < hi {
        let cl = cls[i - lo];
        if cl.wrapping_sub(c::LPAREN) >= 6 {
            tm[i - lo].store(NONE, Ordering::Relaxed);
        } else {
            delimiter(cls, cl, i, lo, tm, stack, &mut local);
        }
        i += 1;
    }
    for &o in stack.iter() {
        tm[o as usize - lo].store(NONE, Ordering::Relaxed);
    }
    local.opens.extend_from_slice(stack);
    local
}

/// One delimiter token `i` of class `cl`: push an open, or match a close with the innermost open.
#[inline(always)]
fn delimiter(cls: &[u8], cl: u8, i: usize, lo: usize, tm: &[AtomicU32], stack: &mut Vec<u32>, local: &mut Local) {
    if (cl - c::LPAREN) & 1 == 0 {
        stack.push(i as u32);
    } else if let Some(o) = stack.pop() {
        tm[o as usize - lo].store(i as u32, Ordering::Relaxed);
        tm[i - lo].store(o, Ordering::Relaxed);
        if cls[o as usize - lo] + 1 != cl {
            local.bad = local.bad.min(o);
        }
    } else {
        tm[i - lo].store(NONE, Ordering::Relaxed);
        local.closes.push(i as u32);
    }
}

/// Whole blocks of 16 tokens: fill their `tm` entries with `NONE` with vector stores, find the delimiters of the
/// block with one compare, and handle only those. Returns the first token not handled.
#[cfg(target_arch = "aarch64")]
fn neon_blocks(cls: &[u8], lo: usize, hi: usize, tm: &[AtomicU32], stack: &mut Vec<u32>, local: &mut Local) -> usize {
    use std::arch::aarch64::*;
    let mut i = lo;
    // SAFETY: loads read `cls[i - lo..i - lo + 16]` and stores write `tm[i - lo..i - lo + 16]`, both inside the
    // `hi - lo` entries of each by the loop condition (checked by the caller). Nothing else touches this file's `tm`
    // entries while the file is matched, so the non-atomic stores do not race.
    unsafe {
        let none = vdupq_n_u32(NONE);
        let v_lparen = vdupq_n_u8(c::LPAREN);
        let v_six = vdupq_n_u8(6);
        let cls_p = cls.as_ptr();
        let base = tm.as_ptr().cast::<u32>() as *mut u32;
        while i + 16 <= hi {
            let off = i - lo;
            let o = base.add(off);
            vst1q_u32(o, none);
            vst1q_u32(o.add(4), none);
            vst1q_u32(o.add(8), none);
            vst1q_u32(o.add(12), none);
            let v = vld1q_u8(cls_p.add(off));
            let is_delim = vcltq_u8(vsubq_u8(v, v_lparen), v_six);
            let mut bits = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(is_delim))));
            while bits != 0 {
                let tz = bits.trailing_zeros();
                bits &= !(0xFu64 << tz);
                let lane = (tz >> 2) as usize;
                let idx = off + lane;
                let tok = i + lane;
                let cl = *cls_p.add(idx);
                if (cl - c::LPAREN) & 1 == 0 {
                    stack.push(tok as u32);
                } else if let Some(open) = stack.pop() {
                    let oidx = open as usize - lo;
                    *base.add(oidx) = tok as u32;
                    *base.add(idx) = open;
                    if *cls_p.add(oidx) + 1 != cl {
                        local.bad = local.bad.min(open);
                    }
                } else {
                    // `*base.add(idx)` is already `NONE` from the vector fill above.
                    local.closes.push(tok as u32);
                }
            }
            i += 16;
        }
    }
    i
}

/// Last `f` with `file_tok[f] <= i`, searched like `syn_tree_check` does.
fn file_of(file_tok: &[u32], n_files: usize, i: u32) -> usize {
    let (mut a, mut b) = (0, n_files);
    while b - a > 1 {
        let mid = (a + b) >> 1;
        if file_tok[mid] <= i {
            a = mid;
        } else {
            b = mid;
        }
    }
    a
}

/// Resolves the leftovers of the files that are not perfect, in file order, exactly as the stack over the whole
/// stream would, and fills in `file_err` for them. `deferred` holds `(file, local result)` sorted by file.
pub fn resolve_global(
    deferred: &[(usize, Local)],
    cls: &[u8],
    tm: &[AtomicU32],
    file_tok: &[u32],
    n_files: usize,
    file_err: &mut [u32],
) {
    let mut min_bad: Vec<(usize, u32)> = deferred.iter().map(|(f, l)| (*f, l.bad)).collect();
    let note = |mb: &mut Vec<(usize, u32)>, f: usize, tok: u32| {
        if let Some(e) = mb.iter_mut().find(|e| e.0 == f) {
            e.1 = e.1.min(tok);
        } else {
            mb.push((f, tok));
        }
    };
    let mut stack: Vec<u32> = Vec::new();
    for (f, local) in deferred {
        for &cl in &local.closes {
            if let Some(o) = stack.pop() {
                tm[o as usize].store(cl, Ordering::Relaxed);
                tm[cl as usize].store(o, Ordering::Relaxed);
                if cls[o as usize] + 1 != cls[cl as usize] {
                    note(&mut min_bad, file_of(file_tok, n_files, o), o);
                }
            } else {
                note(&mut min_bad, *f, cl);
            }
        }
        stack.extend_from_slice(&local.opens);
    }
    for &o in &stack {
        note(&mut min_bad, file_of(file_tok, n_files, o), o);
    }
    for (f, local) in deferred {
        let bad = min_bad.iter().find(|e| e.0 == *f).map_or(NONE, |e| e.1);
        file_err[*f] = if bad != NONE {
            bad
        } else if local.opens.len() != local.closes.len() {
            file_tok[*f] | 0x8000_0000
        } else {
            NONE
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::look::{is_close_c, is_open_c};

    #[test]
    fn wave142_open_close_class_and_neon_tree_match_parity() {
        for cl in 0u32..256 {
            assert_eq!(
                is_open_c(cl),
                cl == c::LPAREN as u32 || cl == c::LBRACK as u32 || cl == c::LBRACE as u32,
                "is_open_c({cl})"
            );
            assert_eq!(
                is_close_c(cl),
                cl == c::RPAREN as u32 || cl == c::RBRACK as u32 || cl == c::RBRACE as u32,
                "is_close_c({cl})"
            );
        }
        // Build a 73-token stream mixing matched, nested, mismatched, extra close, and unclosed opens across 16B lanes.
        let mut cls = vec![c::IDENT; 73];
        cls[0] = c::RPAREN; // extra close
        cls[1] = c::LBRACE;
        cls[15] = c::LPAREN;
        cls[16] = c::LBRACK;
        cls[17] = c::RBRACK;
        cls[31] = c::RPAREN;
        cls[32] = c::LPAREN;
        cls[47] = c::RBRACK; // mismatch with `(` at 32
        cls[63] = c::RBRACE; // matches `{` at 1
        cls[64] = c::LBRACK; // unclosed open
        let lo = 100usize;
        let hi = lo + cls.len();
        let tm_got: Vec<AtomicU32> = (0..cls.len()).map(|_| AtomicU32::new(0)).collect();
        let mut stk = Vec::new();
        let got = match_file(&cls, lo, hi, &tm_got, &mut stk);

        // Reference scalar match.
        let tm_ref: Vec<AtomicU32> = (0..cls.len()).map(|_| AtomicU32::new(0)).collect();
        let mut ref_stk = Vec::new();
        let mut exp = Local { bad: NONE, ..Default::default() };
        for i in lo..hi {
            let cl = cls[i - lo];
            if cl.wrapping_sub(c::LPAREN) >= 6 {
                tm_ref[i - lo].store(NONE, Ordering::Relaxed);
            } else {
                delimiter(&cls, cl, i, lo, &tm_ref, &mut ref_stk, &mut exp);
            }
        }
        for &o in &ref_stk {
            tm_ref[o as usize - lo].store(NONE, Ordering::Relaxed);
        }
        exp.opens.extend_from_slice(&ref_stk);

        assert_eq!(got.bad, exp.bad);
        assert_eq!(got.closes, exp.closes);
        assert_eq!(got.opens, exp.opens);
        let got_v: Vec<u32> = tm_got.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        let exp_v: Vec<u32> = tm_ref.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        assert_eq!(got_v, exp_v);
    }
}
