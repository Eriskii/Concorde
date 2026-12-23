//! The deferred template bodies of the first body round, parsed on the GPU while staging generates and lexes the derived
//! bodies (3-4 ms of CPU), instead of with the late pieces after staging.
//!
//! `Expander::plan_deferred_bodies` gives every deferred body's plan before the derived bodies are made. Their tokens are
//! written from those plans into GPU columns here (`plan::write_plan_raw`, what `write_stage` writes into the token
//! buffer afterwards) and their parse is committed at once. `Early::parse_staged` then takes a piece's nodes from this
//! batch when its staged tokens are the same (kind, flags and symbols compared token by token), and parses the others
//! with the late pieces: a piece's nodes depend on its tokens and entry only, so the arena is the one parse of the
//! staged range gives. On the std graph: 13,487 pieces, 321k of the round's 758k late tokens.

use crate::bodies::{GPU_MIN_TOKENS, Gpu};
use concorde_cpu::RawSlice;
use concorde_expand::driver::Expander;
use concorde_expand::parse::ENTRY_BLOCK;
use concorde_expand::plan::{PlanOut, write_plan_raw_kfa};
use concorde_syntax::frags::{FragTokens, PendingFrags};

/// The deferred bodies' batch: what it holds and the parse in flight.
pub struct Deferred {
    /// The leaf of each piece, in staged order.
    pub(crate) leaves: Vec<u32>,
    /// First token of each piece in the batch, and the end.
    pub(crate) at: Vec<u32>,
    /// The tokens written, for the check before a piece's nodes are taken.
    pub(crate) kind: Vec<u8>,
    pub(crate) flags: Vec<u8>,
    pub(crate) aux: Vec<u32>,
    pub(crate) pending: PendingFrags,
}

/// Deferred bodies longer than this many tokens are left for `Early::parse_staged`'s CPU twin instead of inflating
/// the GPU deferred batch's parse depth (which would otherwise stall `wait: deferred bodies' batch`).
const DEFERRED_GPU_MAX_TOKS: u32 = 256;

impl Deferred {
    /// Writes the tokens of the short/medium deferred bodies in `d` (`StagePart::deferred_with`: leaf and plan, in
    /// staged order) and commits their parse; `None` if they are too few for the GPU. Longer outlier bodies stay out
    /// of this batch and are routed to the CPU twin in `Early::parse_staged`.
    pub fn start(
        ex: &Expander,
        gpu: Gpu,
        d: &[(u32, &PlanOut)],
        after: Option<&concorde_gpu::GpuBuffer<u32>>,
    ) -> Result<Option<Deferred>, String> {
        let mut kept: Vec<(u32, &PlanOut)> = Vec::new();
        let mut n = 0usize;
        for &(leaf, plan) in d {
            if plan.n_tok <= DEFERRED_GPU_MAX_TOKS && n + plan.n_tok as usize <= crate::early::EARLY_GPU_MAX_TOKENS {
                n += plan.n_tok as usize;
                kept.push((leaf, plan));
            }
        }
        if n < GPU_MIN_TOKENS {
            return Ok(None);
        }
        let d = kept.as_slice();
        let _span = concorde_cpu::trace::span("bodies: deferred bodies' batch: write + commit");
        let mut at = Vec::with_capacity(d.len() + 1);
        let mut end = 0u32;
        for x in d {
            at.push(end);
            end += x.1.n_tok;
        }
        at.push(end);
        let mut toks = FragTokens::alloc(gpu.0, n)?;
        let (tkind, tflags, taux) = (
            RawSlice::new(toks.kind.as_mut_slice().as_mut_ptr(), n),
            RawSlice::new(toks.flags.as_mut_slice().as_mut_ptr(), n),
            RawSlice::new(toks.aux.as_mut_slice().as_mut_ptr(), n),
        );
        // Mirror `kind`/`flags`/`aux` in parallel while each piece is hot in L1 cache (skips allocating/writing
        // throwaway `lo`/`hi`/`ctx` columns and avoids a 2 MB serial readback from Metal buffers).
        let mut kind = Vec::<u8>::with_capacity(n);
        let mut flags = Vec::<u8>::with_capacity(n);
        let mut aux = Vec::<u32>::with_capacity(n);
        let (ckind, cflags, caux) = (
            RawSlice::new(kind.as_mut_ptr(), n),
            RawSlice::new(flags.as_mut_ptr(), n),
            RawSlice::new(aux.as_mut_ptr(), n),
        );
        const BLOCK: usize = 64;
        let (src, d_ref, at_ref) = (&ex.toks, d, &at);
        ex.pool.for_each_claimed(d.len().div_ceil(BLOCK), 2, |b| {
            for i in b * BLOCK..((b + 1) * BLOCK).min(d_ref.len()) {
                let lo = at_ref[i] as usize;
                let hi = at_ref[i + 1] as usize;
                // SAFETY: piece `i` owns `lo..hi` of the `n` tokens of every buffer.
                unsafe {
                    write_plan_raw_kfa(&d_ref[i].1.ops, src, tkind, tflags, taux, lo);
                    ckind.slice_mut(lo, hi).copy_from_slice(tkind.slice(lo, hi));
                    cflags.slice_mut(lo, hi).copy_from_slice(tflags.slice(lo, hi));
                    caux.slice_mut(lo, hi).copy_from_slice(taux.slice(lo, hi));
                }
            }
        });
        // SAFETY: every element in `0..n` was written by its piece above.
        unsafe {
            kind.set_len(n);
            flags.set_len(n);
            aux.set_len(n);
        }
        let leaves: Vec<u32> = d.iter().map(|x| x.0).collect();
        let entries = vec![ENTRY_BLOCK; leaves.len()];
        let starts = &at[..leaves.len()];
        let pending = gpu
            .1
            .begin_frags_after(gpu.0, toks, n, starts, &entries, None, after)?
            .ok_or("no deferred-body parse")?;
        Ok(Some(Deferred { leaves, at, kind, flags, aux, pending }))
    }

    /// Whether piece `p` of the batch is token for token the staged range `lo..hi` of `ex`'s buffer.
    pub(crate) fn same(&self, ex: &Expander, p: usize, lo: usize, hi: usize) -> bool {
        let (a, b) = (self.at[p] as usize, self.at[p + 1] as usize);
        let t = &ex.toks;
        b - a == hi - lo
            && self.kind[a..b] == t.kind[lo..hi]
            && self.flags[a..b] == t.flags[lo..hi]
            && self.aux[a..b] == t.aux[lo..hi]
    }
}
