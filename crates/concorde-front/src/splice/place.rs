//! The splice's walk takes clean subtrees as runs of old nodes (`dirty` says which), and its second pass writes the
//! rows and runs of each file in place (`place`).

use super::{Walked, flag};
use crate::cfgattr::{self, CfgAttrStats};
use crate::upload::Dst;
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;
use std::sync::atomic::{AtomicU8, Ordering};

/// Per old node, whether its subtree (`node..node + size`, contiguous in a parse) holds a node the walk does not copy
/// as it is: a dead node, an expanded one (a call, a type or body macro, an item with derives), a body leaf with a
/// parsed body, an item (in a body, the walk flags nodes by whether their subtree holds one; a delegation item becomes
/// an `FN`, `deleg.rs`), or one of size 0 (and whether there is a glob delegation). Each
/// such node and its ancestors are marked, on the pool (a thread stops at a node marked already: whoever marked it goes
/// on up). A clean node's subtree is emitted as one run of old nodes.
pub(super) fn dirty(ex: &Expander, exp_at: &[u32]) -> (Vec<AtomicU8>, bool) {
    use concorde_syntax::ast::CONST_INIT;
    let a = &ex.arena;
    let n = a.len();
    const { assert!(std::mem::size_of::<AtomicU8>() == 1 && std::mem::align_of::<AtomicU8>() == 1) };
    // Allocate via `vec![0u8; n]` (OS `calloc` zero pages) rather than a serial `n`-element init loop that page-faults
    // megabytes on one thread; parallel workers below fault touched pages concurrently.
    let mut raw = std::mem::ManuallyDrop::new(vec![0u8; n]);
    // SAFETY: `AtomicU8` has identical size, alignment, and zero bit-validity to `u8`, and `raw` is not dropped.
    let d: Vec<AtomicU8> =
        unsafe { Vec::from_raw_parts(raw.as_mut_ptr().cast::<AtomicU8>(), raw.len(), raw.capacity()) };
    let glob = std::sync::atomic::AtomicBool::new(false);
    ex.pool.for_each_claimed(n.div_ceil(DIRTY_BLOCK), 0, |b| {
        let lo = b * DIRTY_BLOCK;
        for j in lo..(lo + DIRTY_BLOCK).min(n) {
            let kd = a.kind(j);
            let split = ex.dead[j] != 0
                || exp_at[j] != NONE
                || a.size[j] == 0
                || ((k::MOD..=k::MACRO2).contains(&kd) && kd != k::FILE)
                || kd == k::MACRO_CALL
                || super::deleg::is_reuse(kd)
                || (matches!(kd, k::FN_BODY | CONST_INIT) && ex.body_root.contains_key(&(j as u32)));
            if !split {
                continue;
            }
            if super::deleg::is_glob(ex, j) {
                glob.store(true, Ordering::Relaxed);
            }
            d[j].store(1, Ordering::Relaxed);
            // Bounded by the arena size (parent links of a valid arena form a forest).
            let (mut x, mut steps) = (a.parent[j], 0);
            while x != NONE && steps < n {
                if d[x as usize].swap(1, Ordering::Relaxed) != 0 {
                    break;
                }
                x = a.parent[x as usize];
                steps += 1;
            }
        }
    });
    (d, glob.into_inner())
}

/// Old nodes per unit of work of `dirty`.
const DIRTY_BLOCK: usize = 1 << 15;

/// Writes one file's rows and runs at `b` of the columns `dst` (head, parent, size, tok_lo, tok_hi, payload, old,
/// flags), applying `cfg_attr` to each node (`c`: the file's crate).
///
/// # Safety
/// `b..b + w.n` of every column is in bounds and written by this call only.
pub(super) unsafe fn place(ex: &Expander, c: usize, w: &Walked, b: u32, dst: &[Dst<u32>; 8]) -> CfgAttrStats {
    let a = &ex.arena;
    let mut st = CfgAttrStats::default();
    let mut at = b as usize;
    for r in &w.rows {
        let local = (at - b as usize) as u32;
        for j in 0..r[8] {
            let o = (r[6] + j) as usize;
            let (head, parent, size) = if j == 0 {
                (r[0], if r[1] == NONE { NONE } else { r[1] + b }, r[2])
            } else {
                // A node of a run: its parent is in the run, at the same offset.
                (a.head[o], a.parent[o] - r[6] + local + b, a.size[o])
            };
            let (mut tok_lo, mut payload) = if j == 0 { (r[3], r[5]) } else { (a.tok_lo[o], a.payload[o]) };
            let tok_hi = if j == 0 { r[4] } else { a.tok_hi[o] };
            cfgattr::row(ex, c, head, tok_hi, &mut payload, &mut tok_lo, &mut st);
            // SAFETY: `at < b + w.n`, owned by this call.
            unsafe {
                for (col, v) in [head, parent, size, tok_lo, tok_hi, payload, o as u32, r[7]].into_iter().enumerate() {
                    *dst[col].0.add(at) = v;
                }
            }
            at += 1;
        }
    }
    st
}

/// The type paths and trait bounds of one file's nodes (`head`, `size`, `flags` of its placed range) that lie under
/// one of its body `leaves` (ascending local numbers) and are not flagged `NOT_HEADER`: every record the header pass
/// can write for the file's bodies is one of them (its walk visits the nodes of each body once and counts such nodes
/// only).
pub(super) fn head_paths(head: &[u32], size: &[u32], flags: &[u32], leaves: &[u32]) -> usize {
    use concorde_syntax::ast::{TRAIT_BOUND, TY_PATH};
    let (mut n, mut next, mut end) = (0, 0, 0);
    for j in 0..head.len() {
        while next < leaves.len() && leaves[next] as usize <= j {
            let l = leaves[next] as usize;
            end = end.max(l + size[l] as usize);
            next += 1;
        }
        let kd = (head[j] & 0xFFFF) as u16;
        if j < end && flags[j] & flag::NOT_HEADER == 0 && (kd == TY_PATH || kd == TRAIT_BOUND) {
            n += 1;
        }
    }
    n
}
