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
use concorde_expand::plan::{Cols, PlanOut, write_plan_raw};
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

impl Deferred {
    /// Writes the tokens of the deferred bodies `d` (`StagePart::deferred_with`: leaf and plan, in staged order) and
    /// commits their parse; `None` if they are too few for the GPU.
    pub fn start(ex: &Expander, gpu: Gpu, d: &[(u32, &PlanOut)]) -> Result<Option<Deferred>, String> {
        let n: usize = d.iter().map(|x| x.1.n_tok as usize).sum();
        if n < GPU_MIN_TOKENS {
            return Ok(None);
        }
        let _span = concorde_cpu::trace::span("bodies: deferred bodies' batch: write + commit");
        let mut at = Vec::with_capacity(d.len() + 1);
        let mut end = 0u32;
        for x in d {
            at.push(end);
            end += x.1.n_tok;
        }
        at.push(end);
        let mut toks = FragTokens::alloc(gpu.0, n)?;
        // `write_plan_raw` only writes `lo`/`hi`/`ctx` (never reads them, and `begin_frags_in` does not use them),
        // so reserve uninitialized capacity instead of serially zero-faulting 3 * `n` words.
        let (mut lo, mut hi, mut cx) = (Vec::<u32>::with_capacity(n), Vec::<u32>::with_capacity(n), Vec::<u32>::with_capacity(n));
        let cols = Cols {
            kind: RawSlice::new(toks.kind.as_mut_slice().as_mut_ptr(), n),
            flags: RawSlice::new(toks.flags.as_mut_slice().as_mut_ptr(), n),
            lo: RawSlice::new(lo.as_mut_ptr(), n),
            hi: RawSlice::new(hi.as_mut_ptr(), n),
            aux: RawSlice::new(toks.aux.as_mut_slice().as_mut_ptr(), n),
            ctx: RawSlice::new(cx.as_mut_ptr(), n),
        };
        const BLOCK: usize = 64;
        let (src, d_ref, at_ref, cols_ref) = (&ex.toks, d, &at, &cols);
        ex.pool.for_each_claimed(d.len().div_ceil(BLOCK), 2, |b| {
            for i in b * BLOCK..((b + 1) * BLOCK).min(d_ref.len()) {
                // SAFETY: piece `i` owns `at[i]..at[i + 1]` of the `n` tokens of every column.
                unsafe { write_plan_raw(&d_ref[i].1.ops, src, cols_ref, at_ref[i] as usize) };
            }
        });
        let leaves: Vec<u32> = d.iter().map(|x| x.0).collect();
        let (kind, flags, aux) = (
            toks.kind.as_slice()[..n].to_vec(),
            toks.flags.as_slice()[..n].to_vec(),
            toks.aux.as_slice()[..n].to_vec(),
        );
        let entries = vec![ENTRY_BLOCK; leaves.len()];
        let starts = &at[..leaves.len()];
        let pending = gpu.1.begin_frags_in(gpu.0, toks, n, starts, &entries, None)?.ok_or("no deferred-body parse")?;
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
