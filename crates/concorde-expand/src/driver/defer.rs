//! Deferred function bodies.
//!
//! Most output tokens of item-position expansion are function bodies inside macro-generated impls, and almost none
//! of those bodies is reachable from a given program. The transcriber therefore leaves the bodies of functions that
//! a template writes literally (`T_BODY` regions, see `compile/transcriber.rs`) out of the output: the expansion
//! contains `{` `}` where the body would be (copies of the two brace tokens of the template, with their contexts),
//! the parser sees an ordinary opaque `FN_BODY` leaf over those two tokens, and a [`Deferred`] record says how to
//! produce the real tokens: the expansion (and with it macro, arm, argument tokens and hygiene contexts), the
//! region of the transcriber and the repetition indices it was reached with. [`Expander::materialize_bodies`]
//! produces and parses exactly the bodies asked for; the tokens are those eager expansion would have written, in
//! the same contexts, so everything downstream cannot tell the difference.

use super::*;
use crate::plan::DeferRec;

#[derive(Clone, Copy, Debug)]
pub enum DeferKind {
    /// A `T_BODY` region of the transcriber of the expansion's arm: first instruction, number of instructions,
    /// repetition depth, and the offset of its (index, count) pairs in `Expander::defer_stack`.
    Rules { pc: u32, n: u32, depth: u32, stack: u32 },
    /// The body of the derive `list_idx` (in the order of the item's effective `derive` attributes) of the item the
    /// expansion belongs to. The placeholder is `{ __concorde_body }`.
    Derive { item: u32, list_idx: u32 },
}

#[derive(Clone, Copy, Debug)]
pub struct Deferred {
    /// The expansion (`Expander::expansions`) whose output holds the placeholder.
    pub exp: u32,
    /// Token index of the placeholder `{`; its closing brace follows after `len - 1` more tokens.
    pub tok: u32,
    pub kind: DeferKind,
}

impl Deferred {
    /// Tokens of the placeholder: `{ }` for a template body, `{ __concorde_body }` for a derive.
    pub fn tokens(&self) -> u32 {
        match self.kind {
            DeferKind::Rules { .. } => 2,
            DeferKind::Derive { .. } => 3,
        }
    }
}

/// One token as `(kind, flags, lo, hi, aux, ctx)`.
pub type TokRow = (u8, u8, u32, u32, u32, u32);

impl Expander {
    /// Registers the bodies an expansion left out. `out_lo` is the first token of its output.
    pub(crate) fn push_defers(&mut self, exp: u32, out_lo: u32, recs: Vec<DeferRec>, stack: &[u32]) {
        for r in recs {
            let from = r.stack as usize;
            let off = self.defer_stack.len() as u32;
            self.defer_stack.extend_from_slice(&stack[from..from + 2 * r.depth as usize]);
            let kind = DeferKind::Rules { pc: r.pc, n: r.n, depth: r.depth, stack: off };
            self.deferred.push(Deferred { exp, tok: out_lo + r.out_off, kind });
        }
    }

    pub(crate) fn push_derive_defers(&mut self, exp: u32, item: u32, recs: &[(u32, u32)]) {
        for &(tok, list_idx) in recs {
            self.deferred.push(Deferred { exp, tok, kind: DeferKind::Derive { item, list_idx } });
        }
    }

    /// The deferred body whose placeholder starts at token `tok`.
    pub fn deferred_at(&self, tok: u32) -> Option<usize> {
        self.deferred.binary_search_by_key(&tok, |d| d.tok).ok()
    }

    /// Token range `(lo, hi)` of body `d`, `{ .. }` with both braces. A body that was not produced yet is
    /// transcribed and appended to the token buffer.
    pub fn body_tokens(&mut self, d: usize) -> Result<(usize, usize), String> {
        if let Some(&(lo, hi)) = self.materialized.get(&(d as u32)) {
            return Ok((lo as usize, hi as usize));
        }
        self.transcribe_body(d)
    }

    /// Transcribes body `d` at the end of the token buffer (even if it was produced before).
    pub(crate) fn transcribe_body(&mut self, d: usize) -> Result<(usize, usize), String> {
        let dr = self.deferred[d];
        let e = self.expansions[dr.exp as usize];
        let (lo, hi) = match dr.kind {
            DeferKind::Derive { item, list_idx } => self.derive_body_tokens(item, list_idx, e.ctx_base)?,
            DeferKind::Rules { pc, n, depth, stack } => {
                let rec = DeferRec { out_off: 0, pc, n, depth, stack: 0 };
                let st = &self.defer_stack[stack as usize..(stack + 2 * depth) as usize];
                crate::expand::expand_region_with(
                    &self.prog,
                    e.arm,
                    &mut self.toks,
                    &self.src,
                    (e.args.0 as usize, e.args.1 as usize),
                    e.ctx_base,
                    &mut self.scr,
                    &rec,
                    st,
                )
                .map_err(|err| format!("deferred body: {err:?}"))?
            }
        };
        self.materialized.insert(d as u32, (lo as u32, hi as u32));
        Ok((lo, hi))
    }

    /// The tokens of expansion `exp` as eager expansion would have produced them: every placeholder is replaced by
    /// its body.
    pub fn expansion_tokens(&mut self, exp: usize) -> Result<Vec<TokRow>, String> {
        let e = self.expansions[exp];
        let mut out = Vec::with_capacity((e.hi - e.lo) as usize);
        let mut i = e.lo;
        let row = |t: &Toks, i: usize| (t.kind[i], t.flags[i], t.lo[i], t.hi[i], t.aux[i], t.ctx[i]);
        while i < e.hi {
            if let Some(d) = self.deferred_at(i) {
                let (lo, hi) = self.body_tokens(d)?;
                out.extend((lo..hi).map(|k| row(&self.toks, k)));
                i += self.deferred[d].tokens();
            } else {
                out.push(row(&self.toks, i as usize));
                i += 1;
            }
        }
        Ok(out)
    }
}
