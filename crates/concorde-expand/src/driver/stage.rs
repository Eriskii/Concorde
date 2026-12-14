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
use crate::expand::{ExpandCaps, ExpandError, ExpandScratch};
use crate::isa::{MS_OK, PS_OK};
use crate::matcher::match_arm;
use crate::plan::{Cols, DeferRec, Entry, PlanOut, plan_entry, write_plan_raw};
use concorde_cpu::RawSlice;
use concorde_lex::cpu::CpuLexer;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What one staged leaf is made of.
enum Piece {
    /// A copy of tokens `a..b`.
    Copy(u32, u32),
    /// The deferred template body `d`, from its plan.
    Plan(usize),
    /// The deferred derived body `d`, from rows `lo..hi` of the lexed derive texts.
    Lexed(usize, usize, usize),
}

/// A leaf staged as a piece with its parser entry, or `None` if it is not staged.
type Classified = Option<(u32, Piece)>;

/// The lexed derived bodies: token rows ready to be written.
#[derive(Default)]
struct Rows {
    kind: Vec<u8>,
    flags: Vec<u8>,
    lo: Vec<u32>,
    hi: Vec<u32>,
    aux: Vec<u32>,
    ctx: Vec<u32>,
}

/// The derived bodies of a batch, generated and lexed (`Expander::derived_lexed`): which pieces they are, their texts
/// and the lexer's output over them.
pub struct DerivedLexed {
    which: Vec<usize>,
    n_texts: usize,
    bytes: Vec<u8>,
    fs: Vec<u32>,
    out: Option<concorde_lex::cpu::CpuLexOutput>,
    /// Per text, its symbols as `lex_derived`'s serial pass takes them.
    firsts: Vec<Firsts>,
}

/// Pieces per unit of work in the parallel write.
const WRITE_BLOCK: usize = 64;

/// Derived texts per unit of work when their symbols are listed (`lex_derived`).
const FIRSTS_BLOCK: usize = 16;

/// A derived text's symbols (lexer ids) in order of first occurrence, each with the id the symbol table has for its
/// text already, if any.
type Firsts = Vec<(u32, Option<u32>)>;

/// Threads of the lexer of the derived bodies (1.2 MB for the std graph: 4.8 ms on one thread, 2.0-2.5 on 4-8, about
/// 0.25 ms less on 16).
const LEX_THREADS: usize = 16;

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
    rows: Rows,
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
            let plan = StagePlan { st, pieces: vec![], plans: vec![], rows: Rows::default(), at: vec![], done: true };
            StagePart { st: StagedBodies::default(), pieces: vec![], plans: vec![], done: Some(plan) }
        };
        let span = concorde_cpu::trace::span("stage: pieces");
        let mut st = StagedBodies { lo: self.toks.len(), ..Default::default() };
        // Each leaf's entry and piece, found on the pool (lookups only); this thread keeps the order and checks that
        // no deferred body comes twice.
        let classify = |leaf: u32| -> Classified {
            if self.body_root.contains_key(&leaf) || self.dead[leaf as usize] != 0 {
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
            let piece = match self.deferred_at(a).filter(|_| kd == k::FN_BODY) {
                Some(d) => match self.materialized.get(&(d as u32)).copied() {
                    Some((x, y)) => Piece::Copy(x, y),
                    None => match self.deferred[d].kind {
                        DeferKind::Rules { .. } => Piece::Plan(d),
                        DeferKind::Derive { .. } => Piece::Lexed(d, 0, 0),
                    },
                },
                None => Piece::Copy(a, b),
            };
            Some((entry, piece))
        };
        const BLOCK: usize = 4096;
        let found: Vec<Mutex<Vec<Classified>>> =
            (0..leaves.len().div_ceil(BLOCK)).map(|_| Default::default()).collect();
        self.par_each(found.len(), leaves.len() / 64, |b| {
            *found[b].lock().unwrap() =
                leaves[b * BLOCK..((b + 1) * BLOCK).min(leaves.len())].iter().map(|&l| classify(l)).collect();
        });
        let mut pieces: Vec<Piece> = Vec::with_capacity(leaves.len());
        st.entries.reserve(leaves.len());
        st.order.reserve(leaves.len());
        let mut seen = vec![0u8; self.deferred.len()];
        for (&leaf, f) in leaves.iter().zip(found.into_iter().flat_map(|m| m.into_inner().unwrap())) {
            let Some((entry, piece)) = f else { continue };
            if let Piece::Plan(d) | Piece::Lexed(d, _, _) = piece {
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
        let rows = self.lex_derived(&mut pieces, lexed)?;
        drop(span);
        // Layout: piece sizes, scanned.
        let mut at: Vec<usize> = Vec::with_capacity(pieces.len() + 1);
        let mut end = st.lo;
        for (i, p) in pieces.iter().enumerate() {
            at.push(end);
            end += match *p {
                Piece::Copy(a, b) => (b - a) as usize,
                Piece::Plan(_) => plans[i].as_ref().map_or(0, |p| p.n_tok as usize),
                Piece::Lexed(_, lo, hi) => hi - lo,
            };
        }
        at.push(end);
        Ok(StagePlan { st, pieces, plans, rows, at, done: false })
    }

    /// The second half of `stage_bodies`: writes the planned pieces (in parallel) and records the deferred bodies as
    /// produced.
    pub fn write_stage(&mut self, plan: StagePlan) -> StagedBodies {
        let StagePlan { mut st, pieces, plans, rows, at, done } = plan;
        if done {
            return st;
        }
        assert_eq!(self.toks.len(), st.lo, "the token buffer changed between plan_stage and write_stage");
        let total = at[pieces.len()] - st.lo;
        let span = concorde_cpu::trace::span("stage: write");
        self.write_pieces(&pieces, &plans, &rows, &at, total);
        drop(span);
        let _span = concorde_cpu::trace::span("stage: record");
        st.starts.reserve(pieces.len());
        let n_def = pieces.iter().filter(|p| matches!(p, Piece::Plan(_) | Piece::Lexed(..))).count();
        self.materialized.reserve(n_def);
        for (i, p) in pieces.iter().enumerate() {
            st.starts.push(at[i] as u32);
            if let Piece::Plan(d) | Piece::Lexed(d, _, _) = *p {
                self.materialized.insert(d as u32, (at[i] as u32, at[i + 1] as u32));
            }
        }
        st.hi = self.toks.len();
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
        let blocks: Vec<Mutex<Vec<(usize, Result<PlanOut, String>)>>> =
            (0..n_blocks).map(|_| Mutex::new(Vec::new())).collect();
        let next = AtomicUsize::new(0);
        let work = |_id: usize| {
            let mut scr = ExpandScratch::default();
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
                    let tab = self.match_expansion(&e, &mut scr);
                    for &(_, i) in &jobs[lo..hi] {
                        let Piece::Plan(d) = pieces[i] else { unreachable!() };
                        let r = match &tab {
                            Ok(()) => self.plan_region(d, &e, &scr.tab),
                            Err(msg) => Err(msg.clone()),
                        };
                        local.push((i, r));
                    }
                }
                *blocks[b].lock().unwrap() = local;
            }
        };
        self.par(groups.len(), &work);
        let mut out: Vec<Option<PlanOut>> = (0..pieces.len()).map(|_| None).collect();
        let mut first_err: Option<(usize, String)> = None;
        for blk in blocks {
            for (i, r) in blk.into_inner().unwrap() {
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

    /// The deferred derived bodies of `part`'s pieces generated on the pool and lexed in one call (read-only), for
    /// `plan_stage_rest_lexed`.
    pub fn derived_lexed(&self, part: &StagePart) -> Result<DerivedLexed, String> {
        let pieces = &part.pieces;
        let which: Vec<usize> =
            pieces.iter().enumerate().filter(|(_, p)| matches!(p, Piece::Lexed(..))).map(|(i, _)| i).collect();
        if which.is_empty() || part.done.is_some() {
            return Ok(DerivedLexed { which, n_texts: 0, bytes: vec![], fs: vec![], out: None, firsts: vec![] });
        }
        let _span = concorde_cpu::trace::span("stage: derived bodies, generate and lex");
        // One job per item: its derive list and fields are looked at once for all its bodies.
        let mut jobs: Vec<(u32, u32, usize)> = which
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let Piece::Lexed(d, _, _) = pieces[i] else { unreachable!() };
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
        let blocks: Vec<Mutex<Vec<(usize, Result<String, String>)>>> =
            (0..n_blocks).map(|_| Mutex::new(Vec::new())).collect();
        self.par_each(n_blocks, groups.len(), |b| {
            let g_lo = b * GROUP_BLOCK;
            let g_hi = (g_lo + GROUP_BLOCK).min(groups.len());
            let mut local = Vec::with_capacity(groups[g_hi - 1].1 - groups[g_lo].0);
            for &(lo, hi) in &groups[g_lo..g_hi] {
                let js = &jobs[lo..hi];
                let idxs: Vec<u32> = js.iter().map(|x| x.1).collect();
                for (r, x) in self.derive_body_texts(js[0].0, &idxs).into_iter().zip(js) {
                    local.push((x.2, r));
                }
            }
            *blocks[b].lock().unwrap() = local;
        });
        let mut ordered: Vec<Option<Result<String, String>>> = (0..which.len()).map(|_| None).collect();
        for blk in blocks {
            for (j, r) in blk.into_inner().unwrap() {
                ordered[j] = Some(r);
            }
        }
        // The first failure in leaf order, as the serial path would report it.
        let mut texts: Vec<String> = Vec::with_capacity(which.len());
        for s in ordered {
            texts.push(s.expect("every text generated")?);
        }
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
        // A megabyte of text: lexed on a reusable per-process lexer pool (avoids spawning/joining OS threads and
        // remapping worker scratch memory per body round; falls back to a 1-thread lexer when single-threaded).
        let out = if self.pool.threads() <= 1 {
            CpuLexer::new(1).lex_blocking(&bytes, &fs)?
        } else {
            static DERIVE_LEXER: std::sync::OnceLock<CpuLexer> = std::sync::OnceLock::new();
            let lexer = DERIVE_LEXER.get_or_init(|| {
                let n = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, LEX_THREADS);
                CpuLexer::new(n)
            });
            lexer.lex_blocking(&bytes, &fs)?
        };
        // Each text's symbols in order of first occurrence in it, with the id of a symbol of that text the table has
        // already (`Symbols::peek`: none if its index is not built), found on the pool: the serial pass of
        // `lex_derived` adds each text and then interns just those the earlier texts have not, as the serial path does
        // token by token (`intern` gives an existing symbol's id and adds no text, so taking it from the lookup is the
        // same, and a symbol the lookup missed is found by `intern`).
        let is_sym = |k: u8, a: u32| k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && a != NO_SYM);
        let first_dyn = concorde_lex::sym::FIRST_DYNAMIC;
        let tok_range = |j: usize| (out.file_token_start[j] as usize, out.file_token_start[j + 1] as usize);
        let n_fblocks = n_texts.div_ceil(FIRSTS_BLOCK);
        let firsts_blocks: Vec<Mutex<Vec<Firsts>>> = (0..n_fblocks).map(|_| Mutex::new(Vec::new())).collect();
        let next = AtomicUsize::new(0);
        let (syms, src) = (&self.syms, &self.src);
        let work = |_id: usize| {
            let mut seen: concorde_cpu::FxSet<u32> = Default::default();
            loop {
                let b = next.fetch_add(1, Ordering::Relaxed);
                if b >= n_fblocks {
                    break;
                }
                let j0 = b * FIRSTS_BLOCK;
                let j1 = (j0 + FIRSTS_BLOCK).min(n_texts);
                let mut local = Vec::with_capacity(j1 - j0);
                for j in j0..j1 {
                    let (t0, t1) = tok_range(j);
                    seen.clear();
                    let mut f = vec![];
                    for q in t0..t1 {
                        let (kd, a) = (out.kind()[q], out.aux()[q]);
                        if is_sym(kd, a) && a >= first_dyn && seen.insert(a) {
                            let text = &bytes[out.sym_lo()[a as usize] as usize..out.sym_hi()[a as usize] as usize];
                            f.push((a, syms.peek(src, text)));
                        }
                    }
                    local.push(f);
                }
                *firsts_blocks[b].lock().unwrap() = local;
            }
        };
        self.par(n_fblocks, &work);
        let mut firsts = Vec::with_capacity(n_texts);
        for blk in firsts_blocks {
            firsts.extend(blk.into_inner().unwrap());
        }
        Ok(DerivedLexed { which, n_texts, bytes, fs, out: Some(out), firsts })
    }

    /// Adds the derived bodies' text and new symbols in piece order (as `derive_body_tokens` does one body at a
    /// time) and makes their token rows. Sets the row range of each `Piece::Lexed`.
    fn lex_derived(&mut self, pieces: &mut [Piece], lexed: DerivedLexed) -> Result<Rows, String> {
        let DerivedLexed { which, n_texts, bytes, fs, out, firsts } = lexed;
        let mut rows = Rows::default();
        let Some(out) = out else { return Ok(rows) };
        let is_sym = |k: u8, a: u32| k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && a != NO_SYM);
        let mut map: Vec<u32> = (0..out.symbol_count() as u32).collect();
        let mut interned = vec![false; out.symbol_count()];
        let n = out.token_count();
        let tok_range = |j: usize| (out.file_token_start[j] as usize, out.file_token_start[j + 1] as usize);
        // Reserve once so `self.src.ext` never reallocates; batch contiguous runs of texts that intern no new symbol
        // into one `src.add`, preserving byte-for-byte identical source offsets and symbol ids.
        self.src.ext.reserve(bytes.len());
        // Per text: `(shift, ctx_base, deferred_idx)` for the parallel row-build + edition-mark pass below.
        let mut shift_ctx: Vec<(u32, u32, usize)> = vec![(0, 0, 0); n_texts];
        let mut run_lo = 0usize;
        for j in 0..n_texts {
            let (t0, t1) = tok_range(j);
            let Piece::Lexed(d, _, _) = pieces[which[j]] else { unreachable!() };
            let ctx_base = self.expansions[self.deferred[d].exp as usize].ctx_base;
            shift_ctx[j] = (0, ctx_base, d);
            pieces[which[j]] = Piece::Lexed(d, t0, t1);
            let needs_intern = firsts[j].iter().any(|&(a, known)| !interned[a as usize] && known.is_none());
            if !needs_intern {
                for &(a, known) in &firsts[j] {
                    if !interned[a as usize] {
                        interned[a as usize] = true;
                        map[a as usize] = known.unwrap();
                    }
                }
                continue;
            }
            let (run_base, _) = self.src.add(&bytes[fs[run_lo] as usize..fs[j + 1] as usize]);
            let run_shift = run_base - fs[run_lo];
            for s in &mut shift_ctx[run_lo..=j] {
                s.0 = run_shift;
            }
            for &(a, known) in &firsts[j] {
                if !interned[a as usize] {
                    interned[a as usize] = true;
                    map[a as usize] = match known {
                        Some(id) => id,
                        None => {
                            let s = &bytes[out.sym_lo()[a as usize] as usize..out.sym_hi()[a as usize] as usize];
                            self.syms.intern(&mut self.src, s)
                        }
                    };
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
        let crate_sym = self.syms.find(&self.src, b"__concorde_crate");
        rows.kind.reserve(n);
        rows.flags.reserve(n);
        rows.lo.reserve(n);
        rows.hi.reserve(n);
        rows.aux.reserve(n);
        rows.ctx.reserve(n);
        // `n` elements of each column were reserved; the texts' token ranges tile `0..n`, each written by the one
        // worker that claims the text (including `kind`, `flags`, and edition marking).
        let (rk, rf, lo, hi, aux, ctx) = (
            RawSlice::new(rows.kind.as_mut_ptr(), n),
            RawSlice::new(rows.flags.as_mut_ptr(), n),
            RawSlice::new(rows.lo.as_mut_ptr(), n),
            RawSlice::new(rows.hi.as_mut_ptr(), n),
            RawSlice::new(rows.aux.as_mut_ptr(), n),
            RawSlice::new(rows.ctx.as_mut_ptr(), n),
        );
        let (map, next) = (&map, AtomicUsize::new(0));
        let work = |_id: usize| {
            let (okind, oflags, olo, ohi, oaux) = (out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
            loop {
                let j0 = next.fetch_add(FIRSTS_BLOCK, Ordering::Relaxed);
                if j0 >= n_texts {
                    break;
                }
                for (j, &(shift, c, d)) in
                    shift_ctx.iter().enumerate().take((j0 + FIRSTS_BLOCK).min(n_texts)).skip(j0)
                {
                    let (t0, t1) = tok_range(j);
                    // SAFETY: `t0..t1` belongs exclusively to text `j`.
                    unsafe {
                        rk.slice_mut(t0, t1).copy_from_slice(&okind[t0..t1]);
                        let dst_flags = rf.slice_mut(t0, t1);
                        dst_flags.copy_from_slice(&oflags[t0..t1]);
                        if let DeferKind::Derive { item, .. } = self.deferred[d].kind {
                            let ed = self.crates.get(self.crate_of(item) as usize).map_or(2024, |cr| cr.edition);
                            concorde_lex::mark_edition(&okind[t0..t1], dst_flags, &oaux[t0..t1], ed);
                        }
                        for q in t0..t1 {
                            let (kd, a) = (okind[q], oaux[q]);
                            let a = if is_sym(kd, a) { map[a as usize] } else { a };
                            let a = if kd == kind::IDENT && Some(a) == crate_sym { DOLLAR_CRATE } else { a };
                            lo.set(q, olo[q] + shift);
                            hi.set(q, ohi[q] + shift);
                            aux.set(q, a);
                            ctx.set(q, c);
                        }
                    }
                }
            }
        };
        self.par(n_texts / FIRSTS_BLOCK, &work);
        // SAFETY: every row was written above.
        unsafe {
            rows.kind.set_len(n);
            rows.flags.set_len(n);
            rows.lo.set_len(n);
            rows.hi.set_len(n);
            rows.aux.set_len(n);
            rows.ctx.set_len(n);
        }
        Ok(rows)
    }

    /// Writes every piece at `at[i]` (`total` tokens from the end of the buffer on), in parallel.
    fn write_pieces(&mut self, pieces: &[Piece], plans: &[Option<PlanOut>], rows: &Rows, at: &[usize], total: usize) {
        let base = self.toks.len();
        let t = &mut self.toks;
        t.kind.reserve(total);
        t.flags.reserve(total);
        t.lo.reserve(total);
        t.hi.reserve(total);
        t.aux.reserve(total);
        t.ctx.reserve(total);
        // SAFETY: the capacity was reserved above, the pieces write disjoint ranges of the spare capacity, and the
        // tokens they read (below `base`) are not written while they run.
        let cols = unsafe {
            Cols {
                kind: RawSlice::new(t.kind.as_mut_ptr().add(base), total),
                flags: RawSlice::new(t.flags.as_mut_ptr().add(base), total),
                lo: RawSlice::new(t.lo.as_mut_ptr().add(base), total),
                hi: RawSlice::new(t.hi.as_mut_ptr().add(base), total),
                aux: RawSlice::new(t.aux.as_mut_ptr().add(base), total),
                ctx: RawSlice::new(t.ctx.as_mut_ptr().add(base), total),
            }
        };
        let n_blocks = pieces.len().div_ceil(WRITE_BLOCK);
        let src = &self.toks;
        self.par_each(n_blocks, n_blocks, |blk| {
            for i in blk * WRITE_BLOCK..((blk + 1) * WRITE_BLOCK).min(pieces.len()) {
                let d = at[i] - base;
                // SAFETY: piece `i` owns `d..at[i + 1] - base`.
                unsafe {
                    match pieces[i] {
                        Piece::Copy(a, b) => {
                            let (a, b) = (a as usize, b as usize);
                            let e = d + b - a;
                            cols.kind.slice_mut(d, e).copy_from_slice(&src.kind[a..b]);
                            cols.flags.slice_mut(d, e).copy_from_slice(&src.flags[a..b]);
                            cols.lo.slice_mut(d, e).copy_from_slice(&src.lo[a..b]);
                            cols.hi.slice_mut(d, e).copy_from_slice(&src.hi[a..b]);
                            cols.aux.slice_mut(d, e).copy_from_slice(&src.aux[a..b]);
                            cols.ctx.slice_mut(d, e).copy_from_slice(&src.ctx[a..b]);
                        }
                        Piece::Plan(_) => {
                            if let Some(p) = &plans[i] {
                                write_plan_raw(&p.ops, src, &cols, d);
                            }
                        }
                        Piece::Lexed(_, lo, hi) => {
                            let e = d + hi - lo;
                            cols.kind.slice_mut(d, e).copy_from_slice(&rows.kind[lo..hi]);
                            cols.flags.slice_mut(d, e).copy_from_slice(&rows.flags[lo..hi]);
                            cols.lo.slice_mut(d, e).copy_from_slice(&rows.lo[lo..hi]);
                            cols.hi.slice_mut(d, e).copy_from_slice(&rows.hi[lo..hi]);
                            cols.aux.slice_mut(d, e).copy_from_slice(&rows.aux[lo..hi]);
                            cols.ctx.slice_mut(d, e).copy_from_slice(&rows.ctx[lo..hi]);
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
