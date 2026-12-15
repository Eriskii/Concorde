//! Staging a batch of body leaves on all cores: every leaf's tokens are copied, transcribed (a deferred template
//! body) or generated (a deferred derived body) into one contiguous range, in leaf order, exactly as
//! `stage_bodies_serial` writes them one at a time.
//!
//! - Deferred template bodies are planned on the pool, grouped by expansion: the arguments are matched once for all
//!   the bodies an expansion left out (the serial path matches them again for every body).
//! - Derived bodies are generated on the pool and lexed in one call (a lexer call has a fixed cost of tens of
//!   microseconds). Their source text and new symbols are then added in leaf order, text by text, as the serial
//!   path adds them, so offsets and symbol ids come out the same.
//! - The layout is a scan of the piece sizes, and every piece is written into its own range in parallel.
//!
//! The token buffer, the source and the symbol table come out byte-identical to the serial path's
//! (`tests/defer.rs`).

use super::*;
use crate::bindings::Tables;
use crate::expand::{ExpandCaps, ExpandError, ExpandScratch, with_worker_scratch};
use crate::isa::{MS_OK, PS_OK};
use crate::matcher::match_arm;
use super::jobs::SyncSlotPtr;
use crate::plan::{Cols, DeferRec, Entry, PlanOut, plan_entry, write_plan_raw};
use concorde_lex::cpu::CpuLexer;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What one staged leaf is made of.
enum Piece {
    /// A copy of tokens `a..b`.
    Copy(u32, u32),
    /// The deferred template body `d`, from its plan.
    Plan(usize),
    /// The deferred derived body `d`, from text `text` (token rows `t0..t1` of `LexedStage::out`).
    Lexed { d: usize, text: usize, t0: usize, t1: usize },
}

/// A leaf staged as a piece with its parser entry, or `None` if it is not staged.
type Classified = Option<(u32, Piece)>;

/// Lexed derived bodies ready to be written directly into `Expander::toks` in `write_pieces` (avoids allocating and
/// copying an intermediate `Rows` buffer).
struct LexedStage {
    out: concorde_lex::cpu::CpuLexOutput,
    map: Vec<u32>,
    shift_ctx: Vec<(u32, u32)>,
    crate_sym: Option<u32>,
}

/// Generated derived-body texts (`Expander::derived_texts`), ready to be concatenated and lexed on a background thread
/// without contending on `Expander::pool`.
pub struct DerivedTexts {
    which: Vec<usize>,
    texts: Vec<String>,
}

impl DerivedTexts {
    pub fn is_empty(&self) -> bool {
        self.which.is_empty()
    }
}

/// The derived bodies of a batch, generated and lexed (`Expander::derived_lexed` / `Expander::lex_derived_texts`):
/// which pieces they are, their texts, the lexer's output, pre-resolved existing symbols, and per-text unknown symbols
/// in first-occurrence order.
pub struct DerivedLexed {
    which: Vec<usize>,
    n_texts: usize,
    bytes: Vec<u8>,
    fs: Vec<u32>,
    out: Option<concorde_lex::cpu::CpuLexOutput>,
    sym_known: Vec<Option<u32>>,
    unknowns: Vec<Vec<u32>>,
}

/// Pieces per unit of work in the parallel write.
const WRITE_BLOCK: usize = 64;

/// Threads of the lexer of the derived bodies: 2 threads lex 1.2 MB in ~2.6 ms (hidden behind `plan_deferred_bodies`
/// + `Deferred::start`) without oversubscribing `Expander::pool`.
const LEX_THREADS: usize = 2;

fn deferred_err(e: ExpandError) -> String {
    format!("deferred body: {e:?}")
}

/// A batch of leaves planned for staging (`Expander::plan_stage`): what each piece is made of and how many tokens it
/// takes, so that a caller can size the parser's buffers before the tokens are written (`Expander::write_stage`). The
/// token buffer must not change in between.
pub struct StagePlan {
    st: StagedBodies,
    pieces: Vec<Piece>,
    plans: Vec<Option<PlanOut>>,
    lexed: Option<LexedStage>,
    /// First token of each piece, and the end.
    at: Vec<usize>,
    /// The serial path staged everything already (a deferred body listed twice).
    done: bool,
}

impl StagePlan {
    /// Tokens the staged range will have.
    pub fn tokens(&self) -> usize {
        if self.done { self.st.hi - self.st.lo } else { self.at.last().map_or(0, |&e| e - self.st.lo) }
    }

    /// Pieces (parser units) it will have.
    pub fn units(&self) -> usize {
        self.st.order.len()
    }

    /// Piece by piece: its leaf, and the token range it copies if it is a plain copy of existing tokens (`None`
    /// for transcribed and generated pieces, and for all of them when the serial path staged them).
    pub fn copies(&self) -> Vec<(u32, Option<(u32, u32)>)> {
        let copy = |i: usize| match self.pieces.get(i) {
            Some(&Piece::Copy(a, b)) => Some((a, b)),
            _ => None,
        };
        self.st.order.iter().enumerate().map(|(i, &leaf)| (leaf, copy(i))).collect()
    }
}

/// A batch of leaves half planned (`Expander::plan_stage_part`): the pieces and the deferred template bodies' plans.
pub struct StagePart {
    st: StagedBodies,
    pieces: Vec<Piece>,
    plans: Vec<Option<PlanOut>>,
    /// The serial path staged everything already.
    done: Option<StagePlan>,
}

impl StagePart {
    /// Puts in the deferred template bodies' plans (`Expander::plan_deferred_bodies`).
    pub fn set_plans(&mut self, plans: Vec<Option<PlanOut>>) {
        self.plans = plans;
    }

    /// `deferred`, with the plans not put in yet.
    pub fn deferred_with<'a>(&'a self, plans: &'a [Option<PlanOut>]) -> Vec<(u32, &'a PlanOut)> {
        self.pieces
            .iter()
            .enumerate()
            .filter(|(_, p)| matches!(p, Piece::Plan(_)))
            .filter_map(|(i, _)| plans[i].as_ref().map(|plan| (self.st.order[i], plan)))
            .collect()
    }

    /// The deferred template bodies, in piece order: their leaf and plan (the tokens `write_stage` will write for
    /// them, `plan::write_plan_raw`).
    pub fn deferred(&self) -> Vec<(u32, &PlanOut)> {
        self.deferred_with(&self.plans)
    }
}

impl Expander {
    /// Appends a copy of the tokens of every leaf that was not parsed yet (transcribing deferred bodies first), one
    /// piece per leaf: a function body as a block, an initializer as an expression. See the module comment.
    pub fn stage_bodies(&mut self, leaves: &[u32]) -> Result<StagedBodies, String> {
        let plan = self.plan_stage(leaves)?;
        Ok(self.write_stage(plan))
    }

    /// The first half of `stage_bodies`: every piece planned (deferred bodies transcribed to plans, derived ones
    /// generated and lexed) and laid out; nothing is written to the token buffer yet.
    pub fn plan_stage(&mut self, leaves: &[u32]) -> Result<StagePlan, String> {
        self.plan_stage_settled(leaves, &mut || {})
    }

    /// `plan_stage`, calling `settle` before it writes the token buffer after all: when it falls back to the serial
    /// path (a deferred body listed twice), which stages everything at once. A caller
    /// that has another thread fault in the buffer's spare capacity meanwhile (`concorde-front`'s rooms) stops it there.
    pub fn plan_stage_settled(&mut self, leaves: &[u32], settle: &mut dyn FnMut()) -> Result<StagePlan, String> {
        let part = self.plan_stage_part(leaves, settle)?;
        self.plan_stage_rest(part)
    }

    /// The first half of `plan_stage_settled`: the pieces, and the plans of the deferred template bodies
    /// (`StagePart::deferred`), before the derived bodies are generated and lexed (`plan_stage_rest`). Nothing is
    /// written to the token buffer unless the serial path stages everything (then `StagePart::deferred` is empty).
    pub fn plan_stage_part(&mut self, leaves: &[u32], settle: &mut dyn FnMut()) -> Result<StagePart, String> {
        let mut part = self.stage_pieces(leaves, settle)?;
        if part.done.is_none() {
            part.plans = self.plan_deferred_bodies(&part)?;
        }
        Ok(part)
    }

    /// The deferred template bodies' plans of `part` (`stage_pieces`), for `StagePart::set_plans`: read-only, so the
    /// derived bodies can be generated and lexed meanwhile (`derived_lexed`).
    pub fn plan_deferred_bodies(&self, part: &StagePart) -> Result<Vec<Option<PlanOut>>, String> {
        if part.done.is_some() {
            return Ok(vec![]);
        }
        let _span = concorde_cpu::trace::span("stage: plan deferred bodies");
        self.plan_deferred(&part.pieces)
    }

    /// The pieces of `plan_stage_part`, without the deferred template bodies' plans (`plan_deferred_bodies`).
    pub fn stage_pieces(&mut self, leaves: &[u32], settle: &mut dyn FnMut()) -> Result<StagePart, String> {
        let serial = |st: StagedBodies| {
            let plan = StagePlan { st, pieces: vec![], plans: vec![], lexed: None, at: vec![], done: true };
            StagePart { st: StagedBodies::default(), pieces: vec![], plans: vec![], done: Some(plan) }
        };
        let span = concorde_cpu::trace::span("stage: pieces");
        let mut st = StagedBodies { lo: self.toks.len(), ..Default::default() };
        let has_body_roots = !self.body_root.is_empty();
        let first_def = self.deferred.first().map_or(u32::MAX, |d| d.tok);
        // Each leaf's entry and piece, found on the pool (lookups only); this thread keeps the order and checks that
        // no deferred body comes twice.
        let classify = |leaf: u32| -> Classified {
            if (has_body_roots && self.body_root.contains_key(&leaf)) || self.dead[leaf as usize] != 0 {
                return None;
            }
            let (kd, a, b) =
                (self.arena.kind(leaf as usize), self.arena.tok_lo[leaf as usize], self.arena.tok_hi[leaf as usize]);
            let entry = match kd {
                k::FN_BODY => crate::parse::ENTRY_BLOCK,
                // `CONST_INIT`, `ARRAY_LEN`, `DISCR`, `CONST_ARG` (the anonymous consts of item types), as in
                // `stage_bodies_serial`.
                91..=94 => crate::parse::ENTRY_EXPR,
                _ => return None,
            };
            let piece = if kd == k::FN_BODY && a >= first_def {
                match self.deferred_at(a) {
                    Some(d) => match self.materialized.get(&(d as u32)).copied() {
                        Some((x, y)) => Piece::Copy(x, y),
                        None => match self.deferred[d].kind {
                            DeferKind::Rules { .. } => Piece::Plan(d),
                            DeferKind::Derive { .. } => Piece::Lexed { d, text: 0, t0: 0, t1: 0 },
                        },
                    },
                    None => Piece::Copy(a, b),
                }
            } else {
                Piece::Copy(a, b)
            };
            Some((entry, piece))
        };
        const BLOCK: usize = 4096;
        let n_leaves = leaves.len();
        let mut found: Vec<Classified> = (0..n_leaves).map(|_| None).collect();
        let slot_ptr = SyncSlotPtr::new(found.as_mut_ptr());
        let n_blocks = n_leaves.div_ceil(BLOCK);
        self.par_each(n_blocks, n_leaves / 64, |b| {
            let lo = b * BLOCK;
            let hi = (lo + BLOCK).min(n_leaves);
            for i in lo..hi {
                let c = classify(leaves[i]);
                // SAFETY: block `b` exclusively owns `lo..hi` in `found`.
                unsafe { slot_ptr.write(i, c) };
            }
        });
        let mut pieces: Vec<Piece> = Vec::with_capacity(n_leaves);
        st.entries.reserve(n_leaves);
        st.order.reserve(n_leaves);
        let mut seen = vec![0u8; self.deferred.len()];
        for (&leaf, f) in leaves.iter().zip(found) {
            let Some((entry, piece)) = f else { continue };
            if let Piece::Plan(d) | Piece::Lexed { d, .. } = piece {
                if seen[d] != 0 {
                    // The same deferred body twice (a leaf listed twice): the serial path copies the second from the
                    // first.
                    settle();
                    return Ok(serial(self.stage_bodies_serial(leaves)?));
                }
                seen[d] = 1;
            }
            st.entries.push(entry);
            st.order.push(leaf);
            pieces.push(piece);
        }
        drop(span);
        Ok(StagePart { st, pieces, plans: vec![], done: None })
    }

    /// The second half of `plan_stage_settled`: the derived bodies generated and lexed, and the layout.
    pub fn plan_stage_rest(&mut self, part: StagePart) -> Result<StagePlan, String> {
        self.syms.prepare(&self.src);
        let lexed = self.derived_lexed(&part)?;
        self.plan_stage_rest_lexed(part, lexed)
    }

    /// `plan_stage_rest` with the derived bodies generated and lexed already (`derived_lexed`, which may run on
    /// another thread beside `plan_deferred_bodies`).
    pub fn plan_stage_rest_lexed(&mut self, part: StagePart, lexed: DerivedLexed) -> Result<StagePlan, String> {
        let StagePart { st, mut pieces, plans, done } = part;
        if let Some(plan) = done {
            return Ok(plan);
        }
        let span = concorde_cpu::trace::span("stage: derived bodies");
        let lexed = self.lex_derived(&mut pieces, lexed)?;
        drop(span);
        // Layout: piece sizes, scanned.
        let mut at: Vec<usize> = Vec::with_capacity(pieces.len() + 1);
        let mut end = st.lo;
        for (i, p) in pieces.iter().enumerate() {
            at.push(end);
            end += match *p {
                Piece::Copy(a, b) => (b - a) as usize,
                Piece::Plan(_) => plans[i].as_ref().map_or(0, |p| p.n_tok as usize),
                Piece::Lexed { t0, t1, .. } => t1 - t0,
            };
        }
        at.push(end);
        Ok(StagePlan { st, pieces, plans, lexed, at, done: false })
    }

    /// The second half of `stage_bodies`: writes the planned pieces (in parallel) and records the deferred bodies as
    /// produced.
    pub fn write_stage(&mut self, plan: StagePlan) -> StagedBodies {
        let StagePlan { mut st, pieces, plans, lexed, at, done } = plan;
        if done {
            return st;
        }
        assert_eq!(self.toks.len(), st.lo, "the token buffer changed between plan_stage and write_stage");
        let total = at[pieces.len()] - st.lo;
        let span = concorde_cpu::trace::span("stage: write");
        self.write_pieces(&pieces, &plans, lexed.as_ref(), &at, total);
        drop(span);
        let _span = concorde_cpu::trace::span("stage: record");
        st.starts.reserve(pieces.len());
        let n_def = pieces.iter().filter(|p| matches!(p, Piece::Plan(_) | Piece::Lexed { .. })).count();
        self.materialized.reserve(n_def);
        for (i, p) in pieces.iter().enumerate() {
            st.starts.push(at[i] as u32);
            if let Piece::Plan(d) | Piece::Lexed { d, .. } = *p {
                self.materialized.insert(d as u32, (at[i] as u32, at[i + 1] as u32));
            }
        }
        st.hi = self.toks.len();
        if (plans.len() >= 1024 || lexed.is_some()) && !concorde_cpu::is_beside() {
            self.push_bg_drop(std::thread::spawn(move || drop((plans, lexed))));
        }
        st
    }

    /// The plans of the deferred template bodies among `pieces` (`None` for the other pieces), on the pool: one job
    /// per expansion, which matches its arguments once and plans each of its bodies.
    fn plan_deferred(&self, pieces: &[Piece]) -> Result<Vec<Option<PlanOut>>, String> {
        let mut jobs: Vec<(u32, usize)> = pieces
            .iter()
            .enumerate()
            .filter_map(|(i, p)| match *p {
                Piece::Plan(d) => Some((self.deferred[d].exp, i)),
                _ => None,
            })
            .collect();
        jobs.sort_unstable();
        let mut groups: Vec<(usize, usize)> = vec![];
        for (j, &(exp, _)) in jobs.iter().enumerate() {
            match groups.last_mut() {
                Some(g) if jobs[g.0].0 == exp => g.1 = j + 1,
                _ => groups.push((j, j + 1)),
            }
        }
        const GROUP_BLOCK: usize = 32;
        let n_blocks = groups.len().div_ceil(GROUP_BLOCK);
        let mut blocks: Vec<Vec<(usize, Result<PlanOut, String>)>> = (0..n_blocks).map(|_| Vec::new()).collect();
        let blk_ptr = SyncSlotPtr::new(blocks.as_mut_ptr());
        let next = AtomicUsize::new(0);
        let work = |_id: usize| {
            with_worker_scratch(|scr| {
                loop {
                    let b = next.fetch_add(1, Ordering::Relaxed);
                    if b >= n_blocks {
                        break;
                    }
                    let g_lo = b * GROUP_BLOCK;
                    let g_hi = (g_lo + GROUP_BLOCK).min(groups.len());
                    let mut local = Vec::with_capacity(groups[g_hi - 1].1 - groups[g_lo].0);
                    for &(lo, hi) in &groups[g_lo..g_hi] {
                        let e = self.expansions[jobs[lo].0 as usize];
                        let tab = self.match_expansion(&e, scr);
                        for &(_, i) in &jobs[lo..hi] {
                            let Piece::Plan(d) = pieces[i] else { unreachable!() };
                            let r = match &tab {
                                Ok(()) => self.plan_region(d, &e, &scr.tab),
                                Err(msg) => Err(msg.clone()),
                            };
                            local.push((i, r));
                        }
                    }
                    // SAFETY: block `b` is claimed once and exclusively owns `blocks[b]`.
                    unsafe { blk_ptr.write(b, local) };
                }
            });
        };
        self.par(groups.len(), &work);
        let mut out: Vec<Option<PlanOut>> = (0..pieces.len()).map(|_| None).collect();
        let mut first_err: Option<(usize, String)> = None;
        for blk in blocks {
            for (i, r) in blk {
                match r {
                    Ok(p) => out[i] = Some(p),
                    Err(msg) => {
                        if first_err.as_ref().is_none_or(|f| i < f.0) {
                            first_err = Some((i, msg));
                        }
                    }
                }
            }
        }
        match first_err {
            Some((_, msg)) => Err(msg),
            None => Ok(out),
        }
    }

    /// The binding tables of expansion `e`'s arm on its arguments, built into `scr.tab` (reusing buffers across groups).
    fn match_expansion(&self, e: &Exp, scr: &mut ExpandScratch) -> Result<(), String> {
        let m = match_arm(&self.prog, e.arm, &self.toks, &self.src, e.args.0 as usize, e.args.1 as usize, &mut scr.matcher);
        if m.status != MS_OK {
            return Err(deferred_err(ExpandError::Match(m.status)));
        }
        scr.tab
            .build_into(&mut scr.order, &self.prog, e.arm, &scr.matcher.log, m.head, ExpandCaps::default().tab)
            .map_err(|s| deferred_err(ExpandError::Plan(s)))
    }

    /// The plan of deferred template body `d` of expansion `e`.
    fn plan_region(&self, d: usize, e: &Exp, tab: &Tables) -> Result<PlanOut, String> {
        let DeferKind::Rules { pc, n, depth, stack } = self.deferred[d].kind else { unreachable!() };
        let rec = DeferRec { out_off: 0, pc, n, depth, stack: 0 };
        let stk = &self.defer_stack[stack as usize..(stack + 2 * depth) as usize];
        let entry = Entry::region(&rec, stk);
        let caps = ExpandCaps::default();
        let plan = plan_entry(&self.prog, e.arm, tab, &self.toks, &self.src, e.ctx_base, caps.ops, None, false, &entry);
        if plan.status != PS_OK {
            return Err(deferred_err(ExpandError::Plan(plan.status)));
        }
        Ok(plan)
    }

    /// Generates the deferred derived bodies' source texts on `self.pool` (read-only), ready for `lex_derived_texts`.
    /// Splitting text generation from lexing lets callers overlap `lex_derived_texts` (which runs on `DERIVE_LEXER`
    /// with zero `self.pool` usage) against `plan_deferred_bodies` + `Deferred::start` on `self.pool`.
    pub fn derived_texts(&self, part: &StagePart) -> Result<DerivedTexts, String> {
        let pieces = &part.pieces;
        let which: Vec<usize> =
            pieces.iter().enumerate().filter(|(_, p)| matches!(p, Piece::Lexed { .. })).map(|(i, _)| i).collect();
        if which.is_empty() || part.done.is_some() {
            return Ok(DerivedTexts { which: vec![], texts: vec![] });
        }
        let _span = concorde_cpu::trace::span("stage: derived bodies, generate");
        // One job per item: its derive list and fields are looked at once for all its bodies.
        let mut jobs: Vec<(u32, u32, usize)> = which
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let Piece::Lexed { d, .. } = pieces[i] else { unreachable!() };
                let DeferKind::Derive { item, list_idx } = self.deferred[d].kind else { unreachable!() };
                (item, list_idx, j)
            })
            .collect();
        jobs.sort_unstable_by_key(|&(item, _, j)| (item, j));
        let mut groups: Vec<(usize, usize)> = vec![];
        for (x, &(item, _, _)) in jobs.iter().enumerate() {
            match groups.last_mut() {
                Some(g) if jobs[g.0].0 == item => g.1 = x + 1,
                _ => groups.push((x, x + 1)),
            }
        }
        const GROUP_BLOCK: usize = 32;
        let n_blocks = groups.len().div_ceil(GROUP_BLOCK);
        let mut ordered: Vec<Option<Result<String, String>>> = (0..which.len()).map(|_| None).collect();
        let ord_ptr = SyncSlotPtr::new(ordered.as_mut_ptr());
        self.par_each(n_blocks, groups.len(), |b| {
            let g_lo = b * GROUP_BLOCK;
            let g_hi = (g_lo + GROUP_BLOCK).min(groups.len());
            let mut idxs = Vec::new();
            for &(lo, hi) in &groups[g_lo..g_hi] {
                let js = &jobs[lo..hi];
                idxs.clear();
                idxs.extend(js.iter().map(|x| x.1));
                for (r, x) in self.derive_body_texts(js[0].0, &idxs).into_iter().zip(js) {
                    // SAFETY: each job in `jobs` has a distinct `x.2` in `0..which.len()`.
                    unsafe { ord_ptr.write(x.2, Some(r)) };
                }
            }
        });
        // The first failure in leaf order, as the serial path would report it.
        let mut texts: Vec<String> = Vec::with_capacity(which.len());
        for s in ordered {
            texts.push(s.expect("every text generated")?);
        }
        Ok(DerivedTexts { which, texts })
    }

    /// Concatenates and lexes `dtexts` (`derived_texts`) on `DERIVE_LEXER`, resolves existing symbols once per unique
    /// lexer symbol, and lists only genuinely new symbols per text in first-occurrence order (zero `self.pool` use).
    pub fn lex_derived_texts(&self, dtexts: DerivedTexts) -> Result<DerivedLexed, String> {
        let DerivedTexts { which, texts } = dtexts;
        if which.is_empty() {
            return Ok(DerivedLexed {
                which,
                n_texts: 0,
                bytes: vec![],
                fs: vec![],
                out: None,
                sym_known: vec![],
                unknowns: vec![],
            });
        }
        let _span = concorde_cpu::trace::span("stage: derived bodies, lex");
        let n_texts = texts.len();
        let mut bytes: Vec<u8> = Vec::with_capacity(texts.iter().map(|t| t.len()).sum());
        let mut fs = Vec::with_capacity(n_texts + 1);
        fs.push(0u32);
        for t in &texts {
            bytes.extend_from_slice(t.as_bytes());
            fs.push(bytes.len() as u32);
        }
        // Drop the per-body `String`s now on the background thread rather than on the critical path of `lex_derived`.
        drop(texts);
        let out = if self.pool.threads() <= 1 {
            CpuLexer::new(1).lex_blocking(&bytes, &fs)?
        } else {
            static DERIVE_LEXER: std::sync::OnceLock<CpuLexer> = std::sync::OnceLock::new();
            let lexer = DERIVE_LEXER.get_or_init(|| {
                let n = concorde_cpu::Capabilities::global().cpu_threads.div_ceil(2).clamp(1, LEX_THREADS);
                CpuLexer::new(n)
            });
            lexer.lex_blocking(&bytes, &fs)?
        };
        // Resolve every dynamic lexer symbol once against `self.syms` (`Symbols::peek`), then scan tokens once to
        // record only unknown symbols per text in first-occurrence order (avoids repeating `syms.peek` / `FxSet`
        // lookups across thousands of derived bodies and avoids contending on `self.pool`).
        let is_sym = |k: u8, a: u32| k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && a != NO_SYM);
        let first_dyn = concorde_lex::sym::FIRST_DYNAMIC;
        let n_syms = out.symbol_count();
        let mut sym_known: Vec<Option<u32>> = vec![None; n_syms];
        let (sym_lo, sym_hi) = (out.sym_lo(), out.sym_hi());
        let mut any_unknown = false;
        for a in (first_dyn as usize)..n_syms {
            let text = &bytes[sym_lo[a] as usize..sym_hi[a] as usize];
            let k = self.syms.peek(&self.src, text);
            if k.is_none() {
                any_unknown = true;
            }
            sym_known[a] = k;
        }
        let unknowns = if !any_unknown {
            Vec::new()
        } else {
            let (okind, oaux) = (out.kind(), out.aux());
            let mut seen_gen = vec![0u32; n_syms];
            let mut unknowns = Vec::with_capacity(n_texts);
            for j in 0..n_texts {
                let gen_id = (j + 1) as u32;
                let (t0, t1) = (out.file_token_start[j] as usize, out.file_token_start[j + 1] as usize);
                let mut u = Vec::new();
                for q in t0..t1 {
                    let a = oaux[q];
                    if a >= first_dyn
                        && a != NO_SYM
                        && is_sym(okind[q], a)
                        && sym_known[a as usize].is_none()
                        && seen_gen[a as usize] != gen_id
                    {
                        seen_gen[a as usize] = gen_id;
                        u.push(a);
                    }
                }
                unknowns.push(u);
            }
            unknowns
        };
        Ok(DerivedLexed { which, n_texts, bytes, fs, out: Some(out), sym_known, unknowns })
    }

    /// The deferred derived bodies of `part`'s pieces generated on the pool and lexed in one call (read-only), for
    /// `plan_stage_rest_lexed`.
    pub fn derived_lexed(&self, part: &StagePart) -> Result<DerivedLexed, String> {
        let dtexts = self.derived_texts(part)?;
        self.lex_derived_texts(dtexts)
    }

    /// Adds the derived bodies' text and new symbols in piece order (as `derive_body_tokens` does one body at a
    /// time) and prepares `LexedStage` so `write_pieces` writes tokens directly into `self.toks` with no intermediate
    /// copy. Sets the text and token range of each `Piece::Lexed`.
    fn lex_derived(&mut self, pieces: &mut [Piece], lexed: DerivedLexed) -> Result<Option<LexedStage>, String> {
        let DerivedLexed { which, n_texts, bytes, fs, out, sym_known, unknowns } = lexed;
        let Some(out) = out else { return Ok(None) };
        let n_syms = out.symbol_count();
        let mut map: Vec<u32> = (0..n_syms as u32).collect();
        let tok_range = |j: usize| (out.file_token_start[j] as usize, out.file_token_start[j + 1] as usize);
        // Per text: `(shift, ctx_base)` for the parallel write + edition-mark pass in `write_pieces`.
        let mut shift_ctx: Vec<(u32, u32)> = vec![(0, 0); n_texts];
        if unknowns.is_empty() {
            for (a, &known) in sym_known.iter().enumerate() {
                if let Some(id) = known {
                    map[a] = id;
                }
            }
            let (run_base, _) = self.src.add(&bytes);
            for j in 0..n_texts {
                let (t0, t1) = tok_range(j);
                let Piece::Lexed { d, .. } = pieces[which[j]] else { unreachable!() };
                let ctx_base = self.expansions[self.deferred[d].exp as usize].ctx_base;
                shift_ctx[j] = (run_base, ctx_base);
                pieces[which[j]] = Piece::Lexed { d, text: j, t0, t1 };
            }
        } else {
            let mut interned = vec![false; n_syms];
            for (a, &known) in sym_known.iter().enumerate() {
                if let Some(id) = known {
                    map[a] = id;
                    interned[a] = true;
                }
            }
            // Reserve once so `self.src.ext` never reallocates; batch contiguous runs of texts that intern no new
            // symbol into one `src.add`, preserving byte-for-byte identical source offsets and symbol ids.
            self.src.ext.reserve(bytes.len());
            let mut run_lo = 0usize;
            for j in 0..n_texts {
                let (t0, t1) = tok_range(j);
                let Piece::Lexed { d, .. } = pieces[which[j]] else { unreachable!() };
                let ctx_base = self.expansions[self.deferred[d].exp as usize].ctx_base;
                shift_ctx[j] = (0, ctx_base);
                pieces[which[j]] = Piece::Lexed { d, text: j, t0, t1 };
                let needs_intern = unknowns[j].iter().any(|&a| !interned[a as usize]);
                if !needs_intern {
                    continue;
                }
                let (run_base, _) = self.src.add(&bytes[fs[run_lo] as usize..fs[j + 1] as usize]);
                let run_shift = run_base - fs[run_lo];
                for s in &mut shift_ctx[run_lo..=j] {
                    s.0 = run_shift;
                }
                for &a in &unknowns[j] {
                    if !interned[a as usize] {
                        interned[a as usize] = true;
                        let s = &bytes[out.sym_lo()[a as usize] as usize..out.sym_hi()[a as usize] as usize];
                        map[a as usize] = self.syms.intern(&mut self.src, s);
                    }
                }
                run_lo = j + 1;
            }
            if run_lo < n_texts {
                let (run_base, _) = self.src.add(&bytes[fs[run_lo] as usize..fs[n_texts] as usize]);
                let run_shift = run_base - fs[run_lo];
                for s in &mut shift_ctx[run_lo..n_texts] {
                    s.0 = run_shift;
                }
            }
        }
        let crate_sym = self.syms.find(&self.src, b"__concorde_crate");
        Ok(Some(LexedStage { out, map, shift_ctx, crate_sym }))
    }

    /// Writes every piece at `at[i]` (`total` tokens from the end of the buffer on), in parallel.
    fn write_pieces(
        &mut self,
        pieces: &[Piece],
        plans: &[Option<PlanOut>],
        lexed: Option<&LexedStage>,
        at: &[usize],
        total: usize,
    ) {
        let base = self.toks.len();
        let (src, cols) = Cols::spare_with_src(&mut self.toks, total);
        let is_sym = |k: u8, a: u32| k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && a != NO_SYM);
        let n_blocks = pieces.len().div_ceil(WRITE_BLOCK);
        self.par_each(n_blocks, n_blocks, |blk| {
            for i in blk * WRITE_BLOCK..((blk + 1) * WRITE_BLOCK).min(pieces.len()) {
                let d = at[i] - base;
                // SAFETY: piece `i` owns `d..at[i + 1] - base` in `cols`, disjoint from `src` (`0..base`).
                unsafe {
                    match pieces[i] {
                        Piece::Copy(a, b) => {
                            let (a, b) = (a as usize, b as usize);
                            src.copy_to(&cols, a, d, b - a);
                        }
                        Piece::Plan(_) => {
                            if let Some(p) = &plans[i] {
                                write_plan_raw(&p.ops, src, &cols, d);
                            }
                        }
                        Piece::Lexed { d: def_idx, text, t0, t1 } => {
                            let ls = lexed.expect("lexed derived stage");
                            let (shift, c) = ls.shift_ctx[text];
                            let out = &ls.out;
                            let (okind, oflags, olo, ohi, oaux) =
                                (out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
                            let e = d + (t1 - t0);
                            cols.kind.slice_mut(d, e).copy_from_slice(&okind[t0..t1]);
                            let dst_flags = cols.flags.slice_mut(d, e);
                            dst_flags.copy_from_slice(&oflags[t0..t1]);
                            if let DeferKind::Derive { item, .. } = self.deferred[def_idx].kind {
                                let ed = self.crates.get(self.crate_of(item) as usize).map_or(2024, |cr| cr.edition);
                                concorde_lex::mark_edition(&okind[t0..t1], dst_flags, &oaux[t0..t1], ed);
                            }
                            cols.ctx.slice_mut(d, e).fill(c);
                            let map = &ls.map;
                            let crate_sym = ls.crate_sym;
                            let dlo = cols.lo.slice_mut(d, e);
                            let dhi = cols.hi.slice_mut(d, e);
                            let daux = cols.aux.slice_mut(d, e);
                            for (dst, &src_lo) in dlo.iter_mut().zip(&olo[t0..t1]) {
                                *dst = src_lo + shift;
                            }
                            for (dst, &src_hi) in dhi.iter_mut().zip(&ohi[t0..t1]) {
                                *dst = src_hi + shift;
                            }
                            for ((&kd, &a), dst) in okind[t0..t1].iter().zip(&oaux[t0..t1]).zip(daux.iter_mut()) {
                                let a = if is_sym(kd, a) { map[a as usize] } else { a };
                                *dst = if kd == kind::IDENT && Some(a) == crate_sym { DOLLAR_CRATE } else { a };
                            }
                        }
                    }
                }
            }
        });
        let t = &mut self.toks;
        // SAFETY: every token of `base..base + total` was written by exactly one piece.
        unsafe {
            t.kind.set_len(base + total);
            t.flags.set_len(base + total);
            t.lo.set_len(base + total);
            t.hi.set_len(base + total);
            t.aux.set_len(base + total);
            t.ctx.set_len(base + total);
        }
    }
}
