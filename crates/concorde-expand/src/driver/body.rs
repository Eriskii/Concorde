//! Expansion inside bodies, on demand: the bodies a caller asks for are parsed (a copy of their tokens, as a block or
//! an expression unit: no wrapper tokens), the macro invocations found in them (expression, statement, pattern and
//! type position, and items inside blocks) are expanded in rounds, and every output is parsed with the entry point of
//! its position and linked under the invocation.
//!
//! Results: `body_root[leaf]` is the root of the parsed body (`E_BLOCK` for a function body, the expression for an
//! initializer; its parent is the leaf), and for an expanded macro node `exp_of[node]` is its expansion, whose `root`
//! is the first root of the parsed output (every root has the macro node as its parent):
//!
//! | position   | entry (`concorde_syntax::isa`) | the roots are                                |
//! | ---------- | -------------------------- | -------------------------------------------- |
//! | expression | `ENTRY_EXPR`               | one expression                               |
//! | statement  | `ENTRY_STMTS`              | the statements (a tail macro too: see below) |
//! | pattern    | `ENTRY_PAT`                | one pattern                                  |
//! | type       | `ENTRY_TYPE`               | one type                                     |
//!
//! A macro that is a whole statement or the tail of a block (`E_MACRO` directly under a `STMT_EXPR`/`STMT_SEMI`) may
//! expand to statements, so it is parsed as a statement list.

use super::*;
use crate::parse::FragParser;

/// Nodes per unit of work of `roots_from`.
const ROOTS_RANGE: usize = 1 << 13;

/// The piece a root belongs to: the last one starting at or before its first token. Roots come in token order, so
/// a cursor finds it; a root before the cursor (none in a valid parse) is looked up.
#[derive(Default)]
pub(super) struct Piece(usize);

impl Piece {
    pub(super) fn of(&mut self, starts: &[u32], tok: u32) -> usize {
        if starts[self.0] <= tok {
            while self.0 + 1 < starts.len() && starts[self.0 + 1] <= tok {
                self.0 += 1;
            }
        } else {
            self.0 = starts.partition_point(|&s| s <= tok) - 1;
        }
        self.0
    }
}

#[derive(Clone, Debug, Default)]
pub struct BodyStats {
    pub bodies: usize,
    pub invocations: usize,
    pub rounds: usize,
    pub failed: usize,
    /// Wall ms of the parts: staging the bodies' tokens, parsing them, linking the parse into the arena (set by the
    /// caller that does these), the item rounds of blocks (`run`), and the macro calls in bodies: planning them on
    /// the pool (`rules_ms`), committing them in order and writing their outputs (`builtin_ms`), parsing the outputs,
    /// linking them.
    pub stage_ms: f64,
    pub parse_ms: f64,
    pub attach_ms: f64,
    pub items_ms: f64,
    pub rules_ms: f64,
    pub builtin_ms: f64,
    pub out_parse_ms: f64,
    pub link_ms: f64,
    /// Passes that planned `macro_rules!` calls on the pool, and calls expanded on the calling thread instead
    /// (`calls.rs`).
    pub planned_passes: usize,
    pub serial_rules: usize,
}

impl BodyStats {
    /// Adds the counts and times of `o`.
    pub fn add(&mut self, o: &BodyStats) {
        self.bodies += o.bodies;
        self.invocations += o.invocations;
        self.rounds += o.rounds;
        self.failed += o.failed;
        self.stage_ms += o.stage_ms;
        self.parse_ms += o.parse_ms;
        self.attach_ms += o.attach_ms;
        self.items_ms += o.items_ms;
        self.rules_ms += o.rules_ms;
        self.builtin_ms += o.builtin_ms;
        self.out_parse_ms += o.out_parse_ms;
        self.link_ms += o.link_ms;
        self.planned_passes += o.planned_passes;
        self.serial_rules += o.serial_rules;
    }

    /// One line of the times, for reports.
    pub fn times(&self) -> String {
        format!(
            "stage {:.1} | parse {:.1} | attach {:.1} | items {:.1} | plan {:.1} | commit {:.1} | parse outputs {:.1} \
             | link {:.1} ({} planning passes, {} rules calls on one thread)",
            self.stage_ms,
            self.parse_ms,
            self.attach_ms,
            self.items_ms,
            self.rules_ms,
            self.builtin_ms,
            self.out_parse_ms,
            self.link_ms,
            self.planned_passes,
            self.serial_rules
        )
    }
}

/// The token copies of a batch of body leaves, ready for one parser call (`Expander::stage_bodies`): tokens
/// `lo..hi` of the expander's buffer, cut at `starts` (global token indices), piece `i` with entry `entries[i]`
/// belonging to leaf `order[i]`.
#[derive(Clone, Debug, Default)]
pub struct StagedBodies {
    pub lo: usize,
    pub hi: usize,
    pub starts: Vec<u32>,
    pub entries: Vec<u32>,
    pub order: Vec<u32>,
}

/// A lazy, macro-free, item-free `FN_BODY` or `CONST_INIT` parsed on demand from an immutable `&Expander` (100%
/// lock-free across all worker shards). When `toks` is `None`, `arena.tok_lo`/`tok_hi` and token payloads index
/// `&ex.toks` directly; when `toks` is `Some(t)` (deferred `DeferKind::Rules` or `DeferKind::Derive`), they index `t`
/// (`0..t.len()`). When `src` is `None`, `toks.lo`/`toks.hi` index `&ex.src`; when `src` is `Some(b)`
/// (`DeferKind::Derive`), they index `b` (`0..b.len()`).
pub struct LazyBody {
    pub arena: Arena,
    pub toks: Option<Toks>,
    pub src: Option<Vec<u8>>,
}

impl Expander {
    /// Lock-free read-only parser for a lazy macro-free `FN_BODY` or `CONST_INIT` leaf (`Options::lazy_std_bodies`).
    /// Parses plain leaves directly from `&self.toks[lo..hi]` (shifting node token indices by `+lo`), deferred
    /// `DeferKind::Rules` leaves via `expand_region_into_local`, and deferred `DeferKind::Derive` leaves via
    /// `derive_body_text` + single-thread streaming lexing.
    pub fn parse_lazy_body_ro(
        &self,
        syn: &mut crate::syntax_glue::Syn,
        scr: &mut crate::expand::ExpandScratch,
        leaf: u32,
    ) -> Result<Option<LazyBody>, String> {
        let i = leaf as usize;
        if self.dead[i] != 0 {
            return Ok(None);
        }
        let kd = self.arena.kind(i);
        let entry = match kd {
            k::FN_BODY => crate::parse::ENTRY_BLOCK,
            91 => crate::parse::ENTRY_EXPR, // `CONST_INIT`
            _ => return Ok(None),
        };
        let (lo, hi) = (self.arena.tok_lo[i] as usize, self.arena.tok_hi[i] as usize);
        if kd == k::FN_BODY
            && let Some(d) = self.deferred_at(lo as u32)
        {
            let dr = self.deferred[d];
            let e = self.expansions[dr.exp as usize];
            match dr.kind {
                DeferKind::Rules { pc, n, depth, stack } => {
                    let rec = crate::plan::DeferRec { out_off: 0, pc, n, depth, stack: 0 };
                    let st = &self.defer_stack[stack as usize..(stack + 2 * depth) as usize];
                    let mut local = Toks::default();
                    crate::expand::expand_region_into_local(
                        &self.prog,
                        e.arm,
                        &self.toks,
                        &self.src,
                        (e.args.0 as usize, e.args.1 as usize),
                        e.ctx_base,
                        scr,
                        &rec,
                        st,
                        &mut local,
                    )
                    .map_err(|err| format!("lazy deferred body: {err:?}"))?;
                    let parsed = syn.parse_cols(
                        &local.kind,
                        &local.flags,
                        &local.aux,
                        &[0],
                        &[crate::parse::ENTRY_BLOCK],
                        true,
                    )?;
                    if !parsed.errors.is_empty() {
                        return Ok(None);
                    }
                    let arena = parsed.arena.into_arena();
                    if arena.is_empty() {
                        return Ok(None);
                    }
                    return Ok(Some(LazyBody { arena, toks: Some(local), src: None }));
                }
                DeferKind::Derive { item, list_idx } => {
                    use concorde_lex::cpu::stream::{LOCAL_TAG, TokenOut, Worker as LexWorker, lex_file_into};
                    use concorde_lex::sym::FIRST_DYNAMIC;
                    use std::cell::RefCell;
                    thread_local! {
                        static DERIVE_LEX: RefCell<LexWorker> = RefCell::new(LexWorker::new());
                    }
                    let bytes = self.derive_body_text(item, list_idx)?.into_bytes();
                    let cap = bytes.len() + 1;
                    let mut local = Toks {
                        kind: vec![0; cap],
                        flags: vec![0; cap],
                        lo: vec![0; cap],
                        hi: vec![0; cap],
                        aux: vec![0; cap],
                        ctx: Vec::new(),
                    };
                    let n = DERIVE_LEX.with(|cell| {
                        let mut w = cell.borrow_mut();
                        w.tab.init_small();
                        let mut out = TokenOut {
                            kind: local.kind.as_mut_ptr(),
                            flags: local.flags.as_mut_ptr(),
                            lo: local.lo.as_mut_ptr(),
                            hi: local.hi.as_mut_ptr(),
                            aux: local.aux.as_mut_ptr(),
                            n: 0,
                        };
                        let n = lex_file_into(&mut w, &bytes, 0, bytes.len(), &mut out);
                        let n_syms = w.tab.keys.len();
                        let mut map = vec![0u32; n_syms];
                        let mut next_synth = 0u32;
                        for (id, key) in w.tab.keys.iter().enumerate().skip(FIRST_DYNAMIC as usize) {
                            let s = &bytes[key.lo as usize..(key.lo + key.len) as usize];
                            map[id] = if s == b"__concorde_crate" {
                                DOLLAR_CRATE
                            } else if let Some(g) = self.syms.peek(&self.src, s) {
                                g
                            } else {
                                let sid = 0x1000_0000u32 | next_synth;
                                next_synth += 1;
                                sid
                            };
                        }
                        for (&kd, a) in local.kind[..n].iter().zip(&mut local.aux[..n]) {
                            let is_sym = kd == kind::IDENT
                                || kd == kind::LIFETIME
                                || (kind::is_lit(kd) && *a != NO_SYM);
                            if is_sym && (*a & LOCAL_TAG) != 0 {
                                *a = map[(*a & !LOCAL_TAG) as usize];
                            }
                        }
                        n
                    });
                    local.kind.truncate(n);
                    local.flags.truncate(n);
                    local.lo.truncate(n);
                    local.hi.truncate(n);
                    local.aux.truncate(n);
                    local.ctx = vec![e.ctx_base; n];
                    let ed = self.crates.get(self.crate_of(item) as usize).map_or(2024, |c| c.edition);
                    concorde_lex::mark_edition(&local.kind, &mut local.flags, &local.aux, ed);
                    let parsed = syn.parse_cols(
                        &local.kind,
                        &local.flags,
                        &local.aux,
                        &[0],
                        &[crate::parse::ENTRY_BLOCK],
                        true,
                    )?;
                    if !parsed.errors.is_empty() {
                        return Ok(None);
                    }
                    let arena = parsed.arena.into_arena();
                    if arena.is_empty() {
                        return Ok(None);
                    }
                    return Ok(Some(LazyBody { arena, toks: Some(local), src: Some(bytes) }));
                }
            }
        }
        let parsed = syn.parse_cols(
            &self.toks.kind[lo..hi],
            &self.toks.flags[lo..hi],
            &self.toks.aux[lo..hi],
            &[0],
            &[entry],
            true,
        )?;
        if !parsed.errors.is_empty() {
            return Ok(None);
        }
        let mut arena = parsed.arena.into_arena();
        if arena.is_empty() {
            return Ok(None);
        }
        let dt = lo as u32;
        if dt != 0 {
            for v in &mut arena.tok_lo {
                *v = v.wrapping_add(dt);
            }
            for v in &mut arena.tok_hi {
                *v = v.wrapping_add(dt);
            }
            for (h, pl) in arena.head.iter().zip(arena.payload.iter_mut()) {
                if Arena::payload_is_token_of(*h, *pl) {
                    *pl = pl.wrapping_add(dt);
                }
            }
        }
        Ok(Some(LazyBody { arena, toks: None, src: None }))
    }

    /// Parses the body leaves (`FN_BODY`, `CONST_INIT`) that were not parsed yet into segments under them. A leaf
    /// whose tokens were left out of an expansion (`defer`) is transcribed first: this is `materialize_bodies`.
    /// It is `stage_bodies`, one `parse_fragments` call, then `attach_bodies`.
    pub fn materialize_bodies(&mut self, syn: &mut dyn FragParser, leaves: &[u32]) -> Result<usize, String> {
        let st = self.stage_bodies(leaves)?;
        if st.order.is_empty() {
            return Ok(0);
        }
        let parsed = syn.parse_fragments(&self.toks, st.lo, st.hi, &st.starts, &st.entries)?;
        self.attach_bodies(&st, &parsed);
        Ok(st.order.len())
    }

    /// Parses and macro-expands a single lazy body leaf on demand (serial staging, zero pool wakeups, hitting
    /// `Syn`'s zero-`PageBuf` `FileParser::parse_pieces` fast path), returning its body root node.
    pub fn materialize_body_one(&mut self, syn: &mut dyn FragParser, leaf: u32) -> Result<Option<u32>, String> {
        if let Some(&root) = self.body_root.get(&leaf) {
            return Ok(Some(root));
        }
        if self.dead[leaf as usize] != 0 {
            return Ok(None);
        }
        let first_seg = self.arena.len();
        let st = self.stage_bodies_serial(&[leaf])?;
        if st.order.is_empty() {
            return Ok(self.body_root.get(&leaf).copied());
        }
        let parsed = syn.parse_fragments(&self.toks, st.lo, st.hi, &st.starts, &st.entries)?;
        self.attach_bodies(&st, &parsed);
        self.expand_in_bodies(first_seg, syn, BodyStats::default())?;
        Ok(self.body_root.get(&leaf).copied())
    }

    /// `stage_bodies` one leaf at a time on this thread: the twin the parallel version (`stage.rs`) must equal.
    pub fn stage_bodies_serial(&mut self, leaves: &[u32]) -> Result<StagedBodies, String> {
        let mut st = StagedBodies { lo: self.toks.len(), ..Default::default() };
        for &leaf in leaves {
            if self.body_root.contains_key(&leaf) || self.dead[leaf as usize] != 0 {
                continue;
            }
            let (kd, a, b) =
                (self.arena.kind(leaf as usize), self.arena.tok_lo[leaf as usize], self.arena.tok_hi[leaf as usize]);
            let entry = match kd {
                k::FN_BODY => crate::parse::ENTRY_BLOCK,
                // `CONST_INIT`, `ARRAY_LEN`, `DISCR`, `CONST_ARG`.
                91..=94 => crate::parse::ENTRY_EXPR,
                _ => continue,
            };
            st.starts.push(self.toks.len() as u32);
            st.entries.push(entry);
            match self.deferred_at(a).filter(|_| kd == k::FN_BODY) {
                Some(d) => match self.materialized.get(&(d as u32)).copied() {
                    // Produced before (`body_tokens`): copy it. Otherwise it is written right here.
                    Some((x, y)) => self.toks.copy_range(x as usize, y as usize),
                    None => {
                        self.transcribe_body(d)?;
                    }
                },
                None => self.toks.copy_range(a as usize, b as usize),
            }
            st.order.push(leaf);
        }
        st.hi = self.toks.len();
        Ok(st)
    }

    /// Links the parse of staged bodies into the arena: the roots of piece `i` go under leaf `order[i]`; parse
    /// errors become diagnostics on the leaf.
    pub fn attach_bodies(&mut self, st: &StagedBodies, parsed: &crate::parse::Parsed) {
        let (base, roots) = self.append_parsed_roots(parsed.arena.seg(), st.lo as u32, NONE);
        self.link_bodies_with_roots(st, base, &parsed.errors, roots);
    }

    /// The rest of `attach_bodies` for nodes appended to the arena from `base` on (global token indices, roots without
    /// a parent) by some other means: `errors` (relative to `st.lo`) become diagnostics, the roots go under their
    /// leaves, and the new nodes are scanned.
    pub fn link_bodies(&mut self, st: &StagedBodies, base: usize, errors: &[crate::parse::SynError]) {
        let roots = self.roots_from(base);
        self.link_bodies_with_roots(st, base, errors, roots);
    }

    fn link_bodies_with_roots(
        &mut self,
        st: &StagedBodies,
        base: usize,
        errors: &[crate::parse::SynError],
        roots: Vec<u32>,
    ) {
        let lo = st.lo;
        for e in errors {
            let node = st.order.get(e.file).copied().unwrap_or(NONE);
            self.syntax_errors.push(SyntaxError { token: e.token + lo as u32, call: NONE, message: e.message.clone() });
            self.diags.push(Diag {
                node,
                msg: format!("parse error in body: {} (token {})", e.message, e.token + lo as u32),
            });
        }
        // The roots are the nodes the parser gave no parent. (Stepping from root to root by `size` would go wrong
        // after a unit with a parse error, whose sizes need not be consistent, and lose the roots of later units.)
        let span = concorde_cpu::trace::span("link: roots");
        let mut piece = Piece::default();
        // One entry per staged leaf at most: reserved at once rather than grown (and rehashed) as the roots come.
        self.body_root.reserve(st.order.len());
        for i in roots {
            let j = piece.of(&st.starts, self.arena.tok_lo[i as usize]);
            self.arena.parent[i as usize] = st.order[j];
            self.body_root.entry(st.order[j]).or_insert(i);
        }
        drop(span);
        let _span = concorde_cpu::trace::span("link: kill and scan");
        self.kill_scan(vec![(base, self.arena.len())]);
    }

    /// Fast path of `link_bodies` when the assembler already linked every piece's root parent to `st.order[i]` and
    /// recorded each piece's first root node (`NONE` for empty pieces), avoiding a full-arena `roots_from` scan.
    pub fn link_bodies_fast(
        &mut self,
        st: &StagedBodies,
        base: usize,
        errors: &[crate::parse::SynError],
        first_roots: &[u32],
    ) {
        let lo = st.lo;
        for e in errors {
            let node = st.order.get(e.file).copied().unwrap_or(NONE);
            self.syntax_errors.push(SyntaxError { token: e.token + lo as u32, call: NONE, message: e.message.clone() });
            self.diags.push(Diag {
                node,
                msg: format!("parse error in body: {} (token {})", e.message, e.token + lo as u32),
            });
        }
        let span = concorde_cpu::trace::span("link: roots");
        self.body_root.reserve(st.order.len());
        for (&leaf, &root) in st.order.iter().zip(first_roots) {
            if root != NONE {
                self.body_root.entry(leaf).or_insert(root);
            }
        }
        drop(span);
        let _span = concorde_cpu::trace::span("link: kill and scan");
        self.kill_scan(vec![(base, self.arena.len())]);
    }

    /// The nodes from `base` on that have no parent (the roots of a parse appended there), in order: found on the pool
    /// (a scan of millions of nodes after a body round), or directly on the calling thread for small segments.
    pub(super) fn roots_from(&self, base: usize) -> Vec<u32> {
        const _: () = assert!(NONE == u32::MAX);
        #[inline]
        fn has_none_16(slice: &[u32], idx: usize) -> bool {
            #[cfg(target_arch = "aarch64")]
            if concorde_cpu::Capabilities::global().has_neon() {
                use std::arch::aarch64::*;
                // SAFETY: caller ensures `idx + 16 <= slice.len()`; NEON is standard on aarch64.
                unsafe {
                    let p = slice.as_ptr().add(idx);
                    let m0 = vmaxq_u32(vld1q_u32(p), vld1q_u32(p.add(4)));
                    let m1 = vmaxq_u32(vld1q_u32(p.add(8)), vld1q_u32(p.add(12)));
                    return vmaxvq_u32(vmaxq_u32(m0, m1)) == NONE;
                }
            }
            let mut any = false;
            for &x in &slice[idx..idx + 16] {
                any |= x == NONE;
            }
            any
        }
        let parent = &self.arena.parent;
        let n = parent.len().saturating_sub(base);
        if n <= 2 * ROOTS_RANGE {
            return (base..parent.len()).filter(|&i| parent[i] == NONE).map(|i| i as u32).collect();
        }
        let ranges = n.div_ceil(ROOTS_RANGE);
        let mut found: Vec<Vec<u32>> = vec![vec![]; ranges];
        let slot_ptr = super::jobs::SyncSlotPtr::new(found.as_mut_ptr());
        self.pool.for_each_claimed(ranges, 2, |r| {
            let (lo, hi) = (base + r * ROOTS_RANGE, (base + (r + 1) * ROOTS_RANGE).min(parent.len()));
            let slice = &parent[lo..hi];
            let mut out = vec![];
            let mut idx = 0;
            while idx + 16 <= slice.len() {
                if has_none_16(slice, idx) {
                    for k in idx..idx + 16 {
                        if slice[k] == NONE {
                            out.push((lo + k) as u32);
                        }
                    }
                }
                idx += 16;
            }
            while idx < slice.len() {
                if slice[idx] == NONE {
                    out.push((lo + idx) as u32);
                }
                idx += 1;
            }
            // SAFETY: range `r` is claimed once and exclusively owns `found[r]`.
            unsafe { slot_ptr.write(r, out) };
        });
        let total: usize = found.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for v in found {
            out.extend(v);
        }
        out
    }

    /// Parses the given body leaves and expands every macro invocation in them, transitively.
    pub fn expand_bodies(&mut self, syn: &mut dyn FragParser, leaves: &[u32]) -> Result<BodyStats, String> {
        self.expand_bodies_with(None, syn, leaves)
    }

    /// `expand_bodies` with the leaves themselves parsed by `bodies` (one batch call, the GPU parser say) instead of
    /// `syn`, which still parses the macro outputs.
    pub fn expand_bodies_with(
        &mut self,
        bodies: Option<&mut dyn FragParser>,
        syn: &mut dyn FragParser,
        leaves: &[u32],
    ) -> Result<BodyStats, String> {
        let first_seg = self.arena.len();
        let n = match bodies {
            Some(b) => self.materialize_bodies(b, leaves)?,
            None => self.materialize_bodies(syn, leaves)?,
        };
        self.expand_in_bodies(first_seg, syn, BodyStats { bodies: n, ..Default::default() })
    }

    /// The macro calls of the bodies materialized since the arena had `first_seg` nodes (`stage_bodies` +
    /// `attach_bodies`, or `materialize_bodies`): expanded in rounds, transitively, with `syn` parsing the outputs.
    pub fn expand_in_bodies(
        &mut self,
        first_seg: usize,
        syn: &mut dyn FragParser,
        mut st: BodyStats,
    ) -> Result<BodyStats, String> {
        const MAX_BODY_ROUNDS: usize = 512;
        let mut stuck = 0;
        let mut round = 0;
        while round < MAX_BODY_ROUNDS {
            round += 1;
            // Items in blocks and their derives go through the ordinary rounds.
            let t = std::time::Instant::now();
            let span = concorde_cpu::trace::span("bodies: item rounds of blocks");
            self.run(syn, 64)?;
            drop(span);
            st.items_ms += t.elapsed().as_secs_f64() * 1e3;
            let todo = if self.body_pending.is_empty() {
                break;
            } else if first_seg == 0 || self.body_pending.iter().all(|&n| n as usize >= first_seg) {
                std::mem::take(&mut self.body_pending)
            } else {
                let (todo, keep): (Vec<u32>, Vec<u32>) =
                    std::mem::take(&mut self.body_pending).into_iter().partition(|&n| n as usize >= first_seg);
                self.body_pending = keep;
                todo
            };
            if todo.is_empty() {
                break;
            }
            let before = self.expansions.len();
            self.expand_macro_nodes(syn, todo, &mut st)?;
            st.rounds += 1;
            // Nodes whose macro is not defined yet go back to the queue: stop when a round makes no progress.
            if self.expansions.len() == before {
                stuck += 1;
                if stuck > 1 {
                    break;
                }
            }
        }
        if round >= MAX_BODY_ROUNDS
            && let Some(&node) = self.body_pending.iter().find(|&&n| n as usize >= first_seg)
        {
            self.diags.push(Diag {
                node,
                msg: format!("recursion limit reached while expanding macro in body ({MAX_BODY_ROUNDS} rounds)"),
            });
        }
        Ok(st)
    }

    /// The type-position macro calls of item headers (`type RawOsError = cfg_select! { .. };`, a field of type
    /// `pattern_type!(u32 is 1..)`): the scan queues them with the calls of bodies, but they sit outside every body
    /// leaf, so no body round takes them. Each is expanded and its output parsed as a type under its node; an output
    /// holding further type macros takes another round (at most `max_rounds`). Calls whose macro is not found stay
    /// queued. Returns what was expanded.
    pub fn expand_header_types(&mut self, syn: &mut dyn FragParser, max_rounds: usize) -> Result<BodyStats, String> {
        let mut st = BodyStats::default();
        for _ in 0..max_rounds {
            let (todo, keep): (Vec<u32>, Vec<u32>) = std::mem::take(&mut self.body_pending)
                .into_iter()
                .partition(|&n| self.arena.kind(n as usize) == k::TY_MACRO && !self.under_body_leaf(n));
            self.body_pending = keep;
            if todo.is_empty() {
                break;
            }
            let before = self.expansions.len();
            self.expand_macro_nodes(syn, todo, &mut st)?;
            st.rounds += 1;
            if self.expansions.len() == before {
                break;
            }
        }
        Ok(st)
    }

    /// Whether `n` lies inside an opaque leaf of a header (`FN_BODY`, `CONST_INIT`, `ARRAY_LEN`, `DISCR`,
    /// `CONST_ARG`): code, not a header type. The walk up is bounded by the arena size.
    fn under_body_leaf(&self, n: u32) -> bool {
        let mut p = self.arena.parent[n as usize];
        for _ in 0..self.arena.len() {
            if p == NONE {
                break;
            }
            if (k::FN_BODY..=94).contains(&self.arena.kind(p as usize)) {
                return true;
            }
            p = self.arena.parent[p as usize];
        }
        false
    }

    /// The `FN_BODY` and `CONST_INIT` leaves among the descendants of `node` (what a caller usually wants to expand).
    pub fn body_leaves(&self, node: u32) -> Vec<u32> {
        (node as usize..self.arena.end(node as usize))
            .filter(|&i| matches!(self.arena.kind(i), k::FN_BODY | 91) && self.dead[i] == 0)
            .map(|i| i as u32)
            .collect()
    }
}
