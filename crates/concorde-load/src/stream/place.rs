//! Placing a finished file in the global columns.
//!
//! A file's first token and first node are the sums of the token counts and the node counts of all files before it.
//! Each sum is resolved without waiting, by the look-back of a decoupled scan (as in `concorde_lex::cpu`): every file
//! publishes its own count (tokens right after lexing, nodes after parsing), and a file whose predecessors have all
//! published (or whose prefix is already complete) learns its place and publishes the inclusive prefix. The token
//! columns only need the token place, which is known early, so most of a file (80% of its bytes) is copied to its
//! final place at once; the arena and the `strip` marks wait for the node place, in a small dense copy.

use super::buf::FileBuf;
use crate::columns::Raw;
use crate::output::Columns;
use crate::payload;
use crate::toks::NONE;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{Acquire, Release};

const LOCAL: u64 = 1 << 62;
const INCLUSIVE: u64 = 2 << 62;
const VALUE: u64 = (1 << 62) - 1;

/// The look-back state of one sum over all files (index = file index in load order).
pub struct Chain {
    state: Vec<AtomicU64>,
}

/// A file waiting for its place in one chain.
pub struct Waiting {
    f: usize,
    v: u32,
    /// Files `walk_j..f` have published their counts, which sum to `walk_sum`.
    walk_j: usize,
    walk_sum: u64,
}

impl Chain {
    pub fn new(max_files: usize) -> Chain {
        // Zeroed memory (calloc: untouched pages stay free until files are published).
        let mut zeros = std::mem::ManuallyDrop::new(vec![0u64; max_files]);
        // SAFETY: `AtomicU64` has the size, alignment and bit validity of `u64`, and the buffer is not used otherwise.
        let state =
            unsafe { Vec::from_raw_parts(zeros.as_mut_ptr().cast::<AtomicU64>(), zeros.len(), zeros.capacity()) };
        Chain { state }
    }

    /// Publishes the count of file `f`.
    pub fn publish(&self, f: usize, v: u32) -> Waiting {
        self.state[f].store(LOCAL | v as u64, Release);
        Waiting { f, v, walk_j: f, walk_sum: 0 }
    }

    /// The sum of the counts of all earlier files, if every one has published; then publishes the inclusive prefix.
    /// States only move from unpublished to a count to an inclusive prefix, so a walk that got stuck resumes where it
    /// stopped.
    pub fn try_place(&self, w: &mut Waiting) -> Option<u32> {
        let excl = loop {
            if w.walk_j == 0 {
                break w.walk_sum;
            }
            let s = self.state[w.walk_j - 1].load(Acquire);
            match s & !VALUE {
                INCLUSIVE => break w.walk_sum + (s & VALUE),
                LOCAL => {
                    w.walk_sum += s & VALUE;
                    w.walk_j -= 1;
                }
                _ => return None,
            }
        };
        self.state[w.f].store(INCLUSIVE | (excl + w.v as u64), Release);
        Some(excl as u32)
    }
}

/// # Safety
/// The range is the caller's own place in the column, disjoint from every other file's.
unsafe fn out<'a, T: Copy>(c: Raw<T>, at: usize, len: usize) -> &'a mut [T] {
    unsafe { c.slice_mut(at, at + len) }
}

/// Copies `src` into `dst`, adding `delta` to each element (16-lane AArch64 NEON when enabled).
#[inline]
fn copy_add_u32(dst: &mut [u32], src: &[u32], delta: u32) {
    debug_assert_eq!(dst.len(), src.len());
    let n = src.len();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    if n >= 4 && concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` / `i + 4 <= n` keep all loads/stores in bounds and NEON is verified.
        unsafe {
            let vd = vdupq_n_u32(delta);
            while i + 16 <= n {
                vst1q_u32(dp.add(i), vaddq_u32(vld1q_u32(sp.add(i)), vd));
                vst1q_u32(dp.add(i + 4), vaddq_u32(vld1q_u32(sp.add(i + 4)), vd));
                vst1q_u32(dp.add(i + 8), vaddq_u32(vld1q_u32(sp.add(i + 8)), vd));
                vst1q_u32(dp.add(i + 12), vaddq_u32(vld1q_u32(sp.add(i + 12)), vd));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_u32(dp.add(i), vaddq_u32(vld1q_u32(sp.add(i)), vd));
                i += 4;
            }
        }
    }
    while i < n {
        dst[i] = src[i].wrapping_add(delta);
        i += 1;
    }
}

/// Copies `src` into `dst`, adding `delta` to every non-`NONE` element (16-lane AArch64 NEON when enabled).
#[inline]
fn copy_add_non_none_u32(dst: &mut [u32], src: &[u32], delta: u32) {
    debug_assert_eq!(dst.len(), src.len());
    let n = src.len();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    if n >= 4 && concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `i + 16 <= n` / `i + 4 <= n` keep all loads/stores in bounds and NEON is verified.
        unsafe {
            let vd = vdupq_n_u32(delta);
            let vnone = vdupq_n_u32(NONE);
            while i + 16 <= n {
                for off in [0usize, 4, 8, 12] {
                    let v = vld1q_u32(sp.add(i + off));
                    let is_none = vceqq_u32(v, vnone);
                    vst1q_u32(dp.add(i + off), vbslq_u32(is_none, vnone, vaddq_u32(v, vd)));
                }
                i += 16;
            }
            while i + 4 <= n {
                let v = vld1q_u32(sp.add(i));
                let is_none = vceqq_u32(v, vnone);
                vst1q_u32(dp.add(i), vbslq_u32(is_none, vnone, vaddq_u32(v, vd)));
                i += 4;
            }
        }
    }
    while i < n {
        let v = src[i];
        dst[i] = if v == NONE { NONE } else { v.wrapping_add(delta) };
        i += 1;
    }
}

/// Copies the token columns of the file (`kind`, `flags`, `lo`, `hi`, `aux`, `class`, `tree_match`) to token `tb`:
/// spans are global already, symbol ids still worker-local, delimiter matches shift.
pub fn place_tokens(cols: &Columns, b: &FileBuf, tb: usize) -> Result<(), String> {
    let n = b.n;
    if tb + n > cols.kind.cap() {
        return Err(format!("token capacity exceeded: {} tokens (LoadOptions::capacity.tokens)", tb + n));
    }
    // SAFETY: the source arrays hold `n` elements and are not written meanwhile; each destination range belongs to
    // this file alone (the look-back hands out disjoint places).
    unsafe {
        out(cols.kind.raw(), tb, n).copy_from_slice(b.kind());
        out(cols.flags.raw(), tb, n).copy_from_slice(b.flags());
        out(cols.lo.raw(), tb, n).copy_from_slice(b.lo());
        out(cols.hi.raw(), tb, n).copy_from_slice(b.hi());
        out(cols.aux.raw(), tb, n).copy_from_slice(b.aux());
        out(cols.class.raw(), tb, n).copy_from_slice(b.class());
        copy_add_non_none_u32(out(cols.tree_match.raw(), tb, n), b.tm(), tb as u32);
    }
    Ok(())
}

/// Copies the `strip` marks and the arena of the file to token `tb` and node `nb`: parents, token ranges and token
/// payloads shift; symbol payloads stay worker-local until the final merge.
pub fn place_arena(cols: &Columns, b: &FileBuf, tb: usize, nb: usize, ptable: &[u8; 256]) -> Result<(), String> {
    let (n, m) = (b.n, b.m);
    if nb + m > cols.head.cap() {
        return Err(format!("arena capacity exceeded: {} nodes (LoadOptions::capacity.nodes)", nb + m));
    }
    // SAFETY: as in `place_tokens`.
    unsafe {
        out(cols.strip.raw(), tb, n).copy_from_slice(b.strip());
        out(cols.head.raw(), nb, m).copy_from_slice(b.head());
        out(cols.size.raw(), nb, m).copy_from_slice(b.size());
        out(cols.mark.raw(), nb, m).copy_from_slice(b.mark());
        let (t, nbase) = (tb as u32, nb as u32);
        copy_add_non_none_u32(out(cols.parent.raw(), nb, m), b.parent(), nbase);
        copy_add_u32(out(cols.tok_lo.raw(), nb, m), b.tok_lo(), t);
        copy_add_u32(out(cols.tok_hi.raw(), nb, m), b.tok_hi(), t);
        let (heads, pay) = (b.head(), b.payload());
        for ((o, &v), &h) in out(cols.payload.raw(), nb, m).iter_mut().zip(pay).zip(heads) {
            *o = if v != NONE && payload::class_of(ptable, h) == 2 { v + t } else { v };
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave120_place_neon_copy_add_bit_exact() {
        for len in 0..=67usize {
            let src: Vec<u32> =
                (0..len as u32).map(|i| if i % 3 == 0 { NONE } else { i.wrapping_mul(2654435761) }).collect();
            let mut got_a = vec![0u32; len];
            copy_add_u32(&mut got_a, &src, 77_777);
            let exp_a: Vec<u32> = src.iter().map(|&x| x.wrapping_add(77_777)).collect();
            assert_eq!(got_a, exp_a, "copy_add_u32 len={len}");

            let mut got_p = vec![0u32; len];
            copy_add_non_none_u32(&mut got_p, &src, 88_888);
            let exp_p: Vec<u32> = src.iter().map(|&x| if x == NONE { NONE } else { x.wrapping_add(88_888) }).collect();
            assert_eq!(got_p, exp_p, "copy_add_non_none_u32 len={len}");
        }
    }
}
