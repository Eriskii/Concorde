//! The bodies of the files the crates link before any macro expands, parsed on the GPU while the items expand.
//!
//! Right after `Expander::start`, every body leaf that is live and linked already (`bodies::unparsed_leaves`) is a
//! plain copy of tokens the loader read. Their tokens are gathered and parsed in one deep fragment batch, committed
//! at once (`Parser::begin_frags`) and waited for by the first body round, after item expansion. That round stages its
//! leaves as any round does (same token buffer, same order); a piece that copies the same tokens for the same leaf
//! takes its nodes from the early batch, the others are parsed then (the longest ~30% of their tokens by the CPU twin
//! while the GPU parses the rest: the GPU parse is bound by the depth of its longest units), and the outputs are put
//! together piece by piece into the arena that one parse of the whole staged range gives: a unit's nodes are
//! contiguous, ordered by token, and depend on its tokens and entry only.

use crate::bodies::{GPU_MIN_TOKENS, Gpu, unparsed_leaves_but};
use crate::upload::Dst;
use concorde_cpu::{FxMap, RawSlice};
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::{Expander, StagedBodies};
use concorde_expand::parse::{ENTRY_BLOCK, ENTRY_EXPR, Parsed, SynError};
use concorde_expand::syntax_glue::Syn;
use concorde_syntax::frags::{FragTokens, PendingFrags};

/// Completed GPU parse results and staging vectors moved to a tracked `Qos::Utility` drop thread (`ex.push_bg_drop`).
struct SendDrop<T>(T);
// SAFETY: every GPU command buffer has completed via `.finish()`, no other thread touches these values, and Metal
// buffers may be released on any thread (same invariant as `world::Part`).
unsafe impl<T> Send for SendDrop<T> {}

/// Percent of `early` body tokens routed to the background CPU twin (the longest functions) so GPU deep parse depth
/// drops dramatically and finishes well before `deferred` / `late` body batches submit.
const EARLY_CPU_SHARE: usize = 32;

/// Upper bound on tokens submitted in a single Metal GPU fragment-parse batch (Rule-0 safety cap: keeps every GPU
/// body parse under ~15–20 ms even on 80-crate `rustc-main` graphs while overflow pieces parse cleanly on CPU).
pub(crate) const EARLY_GPU_MAX_TOKENS: usize = 1_600_000;
pub(crate) const LATE_GPU_MAX_TOKENS: usize = 1_600_000;
/// Upper bound on early background CPU body tokens queued during item expansion.
const EARLY_CPU_MAX_TOKENS: usize = 3_000_000;

/// Background CPU twin half of the early batch (the longest `EARLY_CPU_SHARE`% of early body tokens).
enum EarlyCpu {
    Queued {
        kind: Vec<u8>,
        flags: Vec<u8>,
        aux: Vec<u32>,
        starts: Vec<u32>,
        entries: Vec<u32>,
    },
    Running(std::thread::JoinHandle<Result<Parsed, String>>),
}

/// The early batch: what it holds and the parses in flight (GPU short/medium bodies + optional CPU long bodies).
pub struct Early {
    /// `(leaf, on_cpu, its piece index in that batch, the token range the piece copies)`, by leaf.
    pieces: Vec<(u32, bool, u32, (u32, u32))>,
    /// First token of each piece in the GPU batch, and the end.
    at: Vec<u32>,
    /// First token of each piece in the CPU batch, and the end.
    cpu_at: Vec<u32>,
    pending: PendingFrags,
    cpu: Option<EarlyCpu>,
    /// Wall ms of `start` (finding the leaves, gathering their tokens, the upload and the commit).
    start_ms: f64,
}

/// The parser entry of a body leaf (as staging picks it), if it is one.
fn entry_of(ex: &Expander, leaf: u32) -> Option<u32> {
    match ex.arena.kind(leaf as usize) {
        k::FN_BODY => Some(ENTRY_BLOCK),
        concorde_syntax::ast::CONST_INIT => Some(ENTRY_EXPR),
        _ => None,
    }
}

impl Early {
    /// Gathers the tokens of the leaves that are live and linked now, commits the short/medium majority to the GPU,
    /// and prepares the longest ~32% for `start_cpu`. `None` if there are too few tokens or if expansion already
    /// deferred bodies.
    pub fn start(ex: &Expander, gpu: Gpu) -> Result<Option<Early>, String> {
        if !ex.deferred.is_empty() {
            return Ok(None);
        }
        Self::start_filtered(ex, gpu, &[], None)
    }

    /// Like [`start`](Self::start), skipping crates marked in `skip_crates` and leaves `< before` in `done_before`
    /// crates (so `lazy_std_bodies` and `FrontSnapshot` builds pre-parse non-std / downstream crate bodies on GPU +
    /// background CPU during item expansion), skipping any deferred placeholder leaf, and capping GPU/CPU token counts
    /// for GPU Safety Rule 0.
    pub fn start_filtered(
        ex: &Expander,
        gpu: Gpu,
        skip_crates: &[bool],
        done_before: Option<(usize, &[bool])>,
    ) -> Result<Option<Early>, String> {
        Self::start_filtered_with_cpu_share(ex, gpu, skip_crates, done_before, EARLY_CPU_SHARE)
    }

    /// Like [`start_filtered`](Self::start_filtered), letting callers choose the percentage of tokens routed to
    /// `EarlyCpu` (e.g. a higher share when overlapping against a long proc-macro host turn).
    pub fn start_filtered_with_cpu_share(
        ex: &Expander,
        gpu: Gpu,
        skip_crates: &[bool],
        done_before: Option<(usize, &[bool])>,
        cpu_share_pct: usize,
    ) -> Result<Option<Early>, String> {
        Self::start_filtered_with_budget(ex, gpu, skip_crates, done_before, cpu_share_pct, EARLY_CPU_MAX_TOKENS)
    }

    /// Like [`start_filtered_with_cpu_share`](Self::start_filtered_with_cpu_share), with an explicit `cpu_max_tokens`
    /// cap for `EarlyCpu` (keeping Metal GPU strictly bounded by `EARLY_GPU_MAX_TOKENS`, Rule-0 safe).
    pub fn start_filtered_with_budget(
        ex: &Expander,
        gpu: Gpu,
        skip_crates: &[bool],
        done_before: Option<(usize, &[bool])>,
        cpu_share_pct: usize,
        cpu_max_tokens: usize,
    ) -> Result<Option<Early>, String> {
        Self::start_filtered_from_with_budget(ex, gpu, 0, skip_crates, done_before, cpu_share_pct, cpu_max_tokens)
    }

    pub(crate) fn start_filtered_from(
        ex: &Expander,
        gpu: Gpu,
        from: usize,
        skip_crates: &[bool],
        done_before: Option<(usize, &[bool])>,
    ) -> Result<Option<Early>, String> {
        Self::start_filtered_from_with_budget(ex, gpu, from, skip_crates, done_before, EARLY_CPU_SHARE, EARLY_CPU_MAX_TOKENS)
    }

    fn start_filtered_from_with_budget(
        ex: &Expander,
        gpu: Gpu,
        from: usize,
        skip_crates: &[bool],
        done_before: Option<(usize, &[bool])>,
        cpu_share_pct: usize,
        cpu_max_tokens: usize,
    ) -> Result<Option<Early>, String> {
        let t0 = std::time::Instant::now();
        let _span = concorde_cpu::trace::span("early body batch: gather + commit");
        let leaves = unparsed_leaves_but(ex, from, skip_crates, done_before, None);
        let first_def = ex.deferred.first().map_or(u32::MAX, |d| d.tok);
        let last_def = ex.deferred.last().map_or(0, |d| d.tok);
        let mut all: Vec<(u32, u32, (u32, u32))> = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            let Some(entry) = entry_of(ex, leaf) else { continue };
            let (a, b) = (ex.arena.tok_lo[leaf as usize], ex.arena.tok_hi[leaf as usize]);
            if a >= first_def && a <= last_def && ex.deferred_at(a).is_some() {
                continue;
            }
            all.push((leaf, entry, (a, b)));
        }
        let total: usize = all.iter().map(|x| (x.2.1 - x.2.0) as usize).sum();
        if total < GPU_MIN_TOKENS {
            return Ok(None);
        }
        let workers = concorde_cpu::Capabilities::global().default_worker_threads();
        let to_cpu: Vec<bool> = if total >= GPU_MIN_TOKENS * 2 && workers >= 8 {
            let cpu_budget = (total * cpu_share_pct / 100).min(cpu_max_tokens);
            cpu_share_budget_n(all.len(), |i| (all[i].2.1 - all[i].2.0) as usize, total, cpu_budget)
        } else {
            vec![false; all.len()]
        };
        let gpu_cand_toks: usize =
            all.iter().enumerate().filter(|&(i, _)| !to_cpu[i]).map(|(_, x)| (x.2.1 - x.2.0) as usize).sum();
        let to_gpu_cap: Option<Vec<bool>> = if gpu_cand_toks <= EARLY_GPU_MAX_TOKENS {
            None
        } else {
            // Take shortest bodies first up to `EARLY_GPU_MAX_TOKENS` so Metal GPU finishes in < 20 ms (Rule 0).
            let mut by_short: Vec<u64> = all
                .iter()
                .enumerate()
                .filter(|&(i, _)| !to_cpu[i])
                .map(|(i, x)| ((x.2.1 - x.2.0) as u64) << 32 | i as u64)
                .collect();
            by_short.sort_unstable();
            let mut sel = vec![false; all.len()];
            let mut taken = 0usize;
            for key in by_short {
                let (i, l) = ((key & 0xFFFF_FFFF) as usize, (key >> 32) as usize);
                if taken + l > EARLY_GPU_MAX_TOKENS {
                    break;
                }
                taken += l;
                sel[i] = true;
            }
            Some(sel)
        };
        let (mut gpu_ranges, mut gpu_entries) = (Vec::with_capacity(all.len()), Vec::with_capacity(all.len()));
        let (mut cpu_ranges, mut cpu_entries) = (vec![], vec![]);
        let mut pieces = Vec::with_capacity(all.len());
        for (i, &(leaf, entry, range)) in all.iter().enumerate() {
            if to_cpu[i] {
                pieces.push((leaf, true, cpu_ranges.len() as u32, range));
                cpu_ranges.push(range);
                cpu_entries.push(entry);
            } else if to_gpu_cap.as_ref().is_none_or(|sel| sel[i]) {
                pieces.push((leaf, false, gpu_ranges.len() as u32, range));
                gpu_ranges.push(range);
                gpu_entries.push(entry);
            }
        }
        drop((all, to_cpu, to_gpu_cap));
        if gpu_ranges.is_empty() {
            return Ok(None);
        }
        // In arena order already (`unparsed_leaves`).
        if !pieces.is_sorted_by_key(|p| p.0) {
            pieces.sort_by_key(|p| p.0);
        }
        let (toks, at, n) = gather(ex, gpu.0, &gpu_ranges)?;
        let gpu_starts = &at[..gpu_ranges.len()];
        // Overlap CPU-side early-body gather (`gather_cpu`, reading immutable `&ex.toks`) with GPU command-buffer
        // encoding and submission (`begin_frags_in`).
        let (pending, cpu_gathered) = if cpu_ranges.is_empty() {
            (gpu.1.begin_frags_in(gpu.0, toks, n, gpu_starts, &gpu_entries, None), None)
        } else {
            std::thread::scope(|s| {
                let h = s.spawn(|| gather_cpu(ex, &cpu_ranges));
                let p = gpu.1.begin_frags_in(gpu.0, toks, n, gpu_starts, &gpu_entries, None);
                let cg = h.join().expect("early gather_cpu thread panicked");
                (p, Some(cg))
            })
        };
        let Some(pending) = pending? else { return Ok(None) };
        let (cpu, cpu_at) = match cpu_gathered {
            Some((kind, flags, aux, cat, _)) => {
                let starts = cat[..cpu_ranges.len()].to_vec();
                (Some(EarlyCpu::Queued { kind, flags, aux, starts, entries: cpu_entries }), cat)
            }
            None => (None, vec![0u32]),
        };
        Ok(Some(Early { pieces, at, cpu_at, pending, cpu, start_ms: t0.elapsed().as_secs_f64() * 1e3 }))
    }

    /// A buffer written by the early batch's last GPU kernel, for serializing subsequent GPU fragment parses after it.
    pub(crate) fn done_buf(&self) -> Option<&concorde_gpu::GpuBuffer<u32>> {
        self.pending.done_buf()
    }

    /// Launches the background CPU parse of the longest early bodies once heavy item round 0 has finished, overlapping
    /// it with the lightly-loaded later item rounds and `body::stage`.
    pub fn start_cpu(&mut self, syn: &Syn) {
        let workers = concorde_cpu::Capabilities::global().default_worker_threads();
        self.start_cpu_with_threads(syn, (workers / 3).clamp(3, 6));
    }

    /// Like [`start_cpu`](Self::start_cpu), with an explicit background thread count (e.g. wider parallelism while
    /// overlapping against a long proc-macro host turn where our process's cores are otherwise idle).
    pub fn start_cpu_with_threads(&mut self, syn: &Syn, threads: usize) {
        self.start_cpu_with_threads_qos(syn, threads, None);
    }

    /// Like [`start_cpu_with_threads`](Self::start_cpu_with_threads), optionally pinning the background pool's QoS
    /// class (e.g. `Some(Qos::Utility)` so Pass-2 `EarlyCpu` runs on E-cores without contending with a concurrent
    /// proc-macro host build's P-core lowering).
    pub fn start_cpu_with_threads_qos(&mut self, syn: &Syn, threads: usize, qos: Option<concorde_cpu::Qos>) {
        let Some(EarlyCpu::Queued { kind, flags, aux, starts, entries }) = self.cpu.take() else { return };
        self.cpu =
            Some(EarlyCpu::Running(syn.parse_cols_bg_qos(kind, flags, aux, starts, entries, threads.max(1), qos)));
    }

    /// Parses the pieces staged in `st` (`ranges[i]` is piece `i`'s global `(lo, hi)` token range in `ex.toks`,
    /// `copies` from `StagePlan::copies`) and appends their nodes to the arena, in staged order: the early batch's
    /// where a piece copies the same tokens for the same leaf, a parse of the others now (on the GPU if there are
    /// enough). Returns `(first new arena index, first root per piece, global parse errors, stats)` for
    /// `Expander::link_bodies_fast`. `room` (faulting in the arena's next pages) is joined before the nodes are appended.
    #[allow(clippy::too_many_arguments)]
    pub fn parse_staged(
        self,
        ex: &mut Expander,
        syn: &mut Syn,
        gpu: Gpu,
        st: &StagedBodies,
        ranges: &[(u32, u32)],
        copies: &[(u32, Option<(u32, u32)>)],
        room: Option<crate::adapt::Room>,
        deferred: Option<crate::deferred::Deferred>,
    ) -> Result<(usize, Vec<u32>, Vec<SynError>, EarlyStats), String> {
        let n = st.order.len();
        debug_assert_eq!(n, ranges.len());
        // Which piece comes from where: `(0, early piece)`, `(1, late piece on the GPU)`, `(2, late piece on the CPU)` or
        // `(3, piece of the deferred bodies' batch)`.
        let mut src: Vec<(usize, usize)> = Vec::with_capacity(n);
        let mut late = vec![];
        // The batch's leaves and the staged ones both come in arena order: a cursor finds them, a search the others.
        let ep = &self.pieces;
        let mut cur = 0;
        // The deferred bodies' batch holds pieces in staged order: a cursor.
        let mut dcur = 0;
        for (i, &(leaf, copy)) in copies.iter().enumerate() {
            while cur < ep.len() && ep[cur].0 < leaf {
                cur += 1;
            }
            let hit = if cur < ep.len() && ep[cur].0 == leaf {
                Some(cur)
            } else {
                ep.binary_search_by_key(&leaf, |p| p.0).ok()
            };
            if let Some((_, on_cpu, p, range)) = hit.map(|h| ep[h])
                && copy == Some(range)
                && st.order[i] == leaf
            {
                src.push((if on_cpu { 4 } else { 0 }, p as usize));
                continue;
            }
            if let Some(dfr) = deferred.as_ref()
                && dcur < dfr.leaves.len()
                && dfr.leaves[dcur] == leaf
                && st.order[i] == leaf
            {
                dcur += 1;
                if dfr.same(ex, dcur - 1, ranges[i].0 as usize, ranges[i].1 as usize) {
                    src.push((3, dcur - 1));
                    continue;
                }
            }
            src.push((1, late.len()));
            late.push(i);
        }
        let late_n: usize = late.iter().map(|&i| (ranges[i].1 - ranges[i].0) as usize).sum();
        // The CPU twin parses the longest late pieces while the GPU parses the others: the GPU parse is bound by the
        // depth of its longest units, which the CPU runs at native speed. Also cap `on_gpu` to `LATE_GPU_MAX_TOKENS`
        // (Rule-0 safety bound) so multi-million-token late rounds keep GPU dispatches < 20 ms.
        let share = late_cpu_share_pct(dcur > 0);
        let mut to_cpu = cpu_share(&late, |i| (ranges[i].1 - ranges[i].0) as usize, late_n, share);
        let mut late_gpu_toks: usize = late
            .iter()
            .enumerate()
            .filter(|&(k, _)| !to_cpu[k])
            .map(|(_, &i)| (ranges[i].1 - ranges[i].0) as usize)
            .sum();
        if late_gpu_toks > LATE_GPU_MAX_TOKENS {
            let mut by_long: Vec<u64> = late
                .iter()
                .enumerate()
                .filter(|&(k, _)| !to_cpu[k])
                .map(|(k, &i)| (!(ranges[i].1 - ranges[i].0) as u64) << 32 | k as u64)
                .collect();
            by_long.sort_unstable();
            for key in by_long {
                if late_gpu_toks <= LATE_GPU_MAX_TOKENS {
                    break;
                }
                let (k, l) = ((key & 0xFFFF_FFFF) as usize, !(key >> 32) as u32 as usize);
                to_cpu[k] = true;
                late_gpu_toks = late_gpu_toks.saturating_sub(l);
            }
        }
        let (mut on_gpu, mut on_cpu) = ((vec![], vec![]), (vec![], vec![]));
        for (k, &i) in late.iter().enumerate() {
            let (side, part) = if to_cpu[k] { (&mut on_cpu, 2) } else { (&mut on_gpu, 1) };
            src[i] = (part, side.0.len());
            side.0.push(ranges[i]);
            side.1.push(st.entries[i]);
        }
        drop(to_cpu);
        let t = std::time::Instant::now();
        let mut es =
            EarlyStats { start_ms: self.start_ms, reused: n - late.len(), late_tokens: late_n, ..Default::default() };
        let after_gpu = deferred.as_ref().and_then(|d| d.pending.done_buf()).or_else(|| self.pending.done_buf());
        let (gpu_at, pending, (ckind, cflags, caux, cpu_at, cpu_n)) = if !on_gpu.0.is_empty() {
            let (toks, gpu_at, gpu_n) = gather(ex, gpu.0, &on_gpu.0)?;
            let gpu_starts = &gpu_at[..on_gpu.0.len()];
            // Overlap CPU late-piece gathering (`gather_cpu`) with GPU command-buffer encoding (`begin_frags_after`),
            // while serializing the GPU late batch after `deferred` (via `after_gpu`) so Metal never overlaps them.
            let begin_gpu = || -> Result<Option<PendingFrags>, String> {
                if gpu_n > 0 {
                    Ok(Some(
                        gpu.1
                            .begin_frags_after(gpu.0, toks, gpu_n, gpu_starts, &on_gpu.1, None, after_gpu)?
                            .ok_or("no late parse")?,
                    ))
                } else {
                    Ok(None)
                }
            };
            let (pending, cpu_gathered) = if on_cpu.0.is_empty() {
                (begin_gpu()?, (vec![], vec![], vec![], vec![0u32], 0))
            } else {
                let (p, cg) = std::thread::scope(|s| {
                    let h = s.spawn(|| gather_cpu(ex, &on_cpu.0));
                    (begin_gpu(), h.join().expect("late gather_cpu thread panicked"))
                });
                (p?, cg)
            };
            (gpu_at, pending, cpu_gathered)
        } else {
            (vec![0u32], None, gather_cpu(ex, &on_cpu.0))
        };
        es.late_cpu_tokens = cpu_n;
        let span = concorde_cpu::trace::span("late pieces on the CPU twin");
        let late_cpu = if cpu_n > 0 {
            Some(syn.parse_cols(&ckind, &cflags, &caux, &cpu_at[..on_cpu.0.len()], &on_cpu.1, true)?)
        } else {
            None
        };
        // Release gathered CPU input buffers immediately after `parse_cols` (3 `free()` calls) so tens of MiB are
        // reclaimed BEFORE `assemble` expands all 6 `ex.arena` columns.
        drop((ckind, cflags, caux));
        es.late_cpu_ms = t.elapsed().as_secs_f64() * 1e3;
        drop(span);
        // Compute CPU late piece blocks immediately so CPU work overlaps any remaining GPU time on the deferred batch.
        let ta_cpu = std::time::Instant::now();
        let lc = late_cpu.as_ref().map_or_else(|| Part::empty(&cpu_at), |p| Part::cpu(p, &cpu_at));
        let bc = lc.blocks(ex.pool);
        let early_cpu = match self.cpu {
            Some(EarlyCpu::Running(h)) => Some(h.join().map_err(|_| "early CPU body parse thread panicked")??),
            Some(EarlyCpu::Queued { kind, flags, aux, starts, entries }) => {
                Some(syn.parse_cols(&kind, &flags, &aux, &starts, &entries, true)?)
            }
            None => None,
        };
        let pe_cpu = early_cpu.as_ref().map_or_else(|| Part::empty(&self.cpu_at), |p| Part::cpu(p, &self.cpu_at));
        let be_cpu = pe_cpu.blocks(ex.pool);
        let assemble_cpu = ta_cpu.elapsed().as_secs_f64() * 1e3;
        // Wait for the early batch (committed before item expansion, already done) and scan its piece blocks BEFORE
        // waiting on the deferred batch so that CPU work overlaps any remaining GPU time on `deferred` and `late_gpu`.
        let tw = std::time::Instant::now();
        let span = concorde_cpu::trace::span("wait: early batch");
        let (early, fs) = self.pending.finish(gpu.1, gpu.0)?;
        drop(span);
        let early_wait = tw.elapsed().as_secs_f64() * 1e3;
        es.early_gpu_ms = fs.gpu_ms;
        let ta = std::time::Instant::now();
        let span = concorde_cpu::trace::span("assemble: blocks of the early batch");
        let pe = Part::gpu(&early, &self.at);
        let be = pe.blocks(ex.pool);
        drop(span);
        let mut assemble_early = assemble_cpu + ta.elapsed().as_secs_f64() * 1e3;
        let tw2 = std::time::Instant::now();
        let span = concorde_cpu::trace::span("wait: deferred bodies' batch");
        let dparsed = match deferred {
            Some(d) => {
                let (r, _) = d.pending.finish(gpu.1, gpu.0)?;
                Some((r, d.at))
            }
            None => None,
        };
        drop(span);
        es.wait_ms = early_wait + tw2.elapsed().as_secs_f64() * 1e3;
        let ta2 = std::time::Instant::now();
        let span = concorde_cpu::trace::span("assemble: blocks of the deferred batch");
        let no_at = [0u32];
        let ld = dparsed.as_ref().map_or_else(|| Part::empty(&no_at), |(r, at)| Part::gpu(r, at));
        let bd = ld.blocks(ex.pool);
        drop(span);
        assemble_early += ta2.elapsed().as_secs_f64() * 1e3;
        let span = concorde_cpu::trace::span("wait: late GPU pieces");
        let late_gpu = match pending {
            Some(p) => {
                let (res, fs) = p.finish(gpu.1, gpu.0)?;
                es.late_gpu_ms = fs.gpu_ms;
                Some(res)
            }
            None => None,
        };
        es.late_ms = t.elapsed().as_secs_f64() * 1e3;
        drop(span);
        // Under burst-locked `CONCORDE_DEFER_GPU_LOCK=1`, all body-parse GPU command buffers (`early`, `deferred`,
        // `late_gpu`) have now completed and retired: release the cross-process GPU lock immediately so other processes
        // can use the GPU while this process assembles bodies, expands body macros, and splices.
        if std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1") {
            concorde_gpu::release_lock_when_idle();
        }
        let _span = concorde_cpu::trace::span("assemble parsed pieces");
        let t = std::time::Instant::now();
        let lg = late_gpu.as_ref().map_or_else(|| Part::empty(&gpu_at), |r| Part::gpu(r, &gpu_at));
        let bg = lg.blocks(ex.pool);
        let parts = [pe, lg, lc, ld, pe_cpu];
        if let Some(r) = room {
            r.join();
        }
        let blocks = [be, bg, bc, bd, be_cpu];
        let (base, first_roots) = assemble(ex, st, ranges, &src, &parts, &blocks);
        let errs = errors(ranges, &src, &parts);
        es.assemble_ms = assemble_early + t.elapsed().as_secs_f64() * 1e3;
        drop(parts);
        if !concorde_cpu::is_beside() {
            // Drop `early_cpu` and `late_cpu` FIRST on the background thread so their `PageBuf`s return to
            // `concorde_cpu::recycle` concurrently with `link_bodies_fast` + body macro planning instead of blocking
            // the main thread on ~60 MB of serial page zeroing.
            let bg_free = SendDrop((
                early_cpu,
                late_cpu,
                early,
                dparsed,
                late_gpu,
                blocks,
                src,
                self.pieces,
                self.at,
                self.cpu_at,
                gpu_at,
                cpu_at,
                on_gpu,
                on_cpu,
                late,
            ));
            ex.push_bg_drop(std::thread::spawn(move || {
                concorde_cpu::Qos::Utility.set_current();
                drop(bg_free);
            }));
        } else {
            drop((early_cpu, late_cpu));
        }
        Ok((base, first_roots, errs, es))
    }
}

/// Zero-copy non-`early` body parser for `bodies::expand_round` (CPU twin, `no-gpu`, nested body rounds, and small
/// crates): parses each piece `ranges[i]` directly (zero gather when already contiguous, else 6 B/tok temporary
/// gather via 16-core `gather`/`gather_cpu`), rebasing AST nodes straight to `ranges[i].0` without duplicating plain
/// body tokens into `ex.toks`. Returns `(base, first_roots, global_errors, parse_ms, attach_ms)`.
pub(crate) fn parse_ranges(
    ex: &mut Expander,
    syn: &mut Syn,
    gpu: Option<Gpu>,
    st: &StagedBodies,
    ranges: &[(u32, u32)],
    room: Option<crate::adapt::Room>,
    on_gpu_idle: &mut dyn FnMut() -> Result<(), String>,
) -> Result<(usize, Vec<u32>, Vec<SynError>, f64, f64), String> {
    let n = st.order.len();
    debug_assert_eq!(n, ranges.len());
    if n == 0 {
        if let Some(r) = room {
            r.join();
        }
        return Ok((ex.arena.len(), vec![], vec![], 0.0, 0.0));
    }
    // Non-overlapped `parse_ranges` rounds parse at ~350-400K tok/ms on 8+ core CPU `Syn` (e.g. 2.17M tokens in
    // 5.6 ms on 16 cores), beating synchronous GPU `parse_ranges` (~110K tok/ms + ~15-29 ms Metal/residency floor)
    // across the entire `<= LATE_GPU_MAX_TOKENS` band while avoiding ~50 MB of GPU staging RSS. Keep GPU
    // `parse_ranges` only on narrower CPU hosts (`< 8` threads) above 512K tokens.
    const PARSE_RANGES_GPU_MIN_TOKENS: usize = 512 << 10;
    let total_toks: usize = ranges.iter().map(|&(a, b)| (b - a) as usize).sum();
    let use_gpu = gpu.filter(|_| {
        ex.pool.threads() < 8 && total_toks >= PARSE_RANGES_GPU_MIN_TOKENS && total_toks <= LATE_GPU_MAX_TOKENS
    });
    let src: Vec<(usize, usize)> = (0..n).map(|i| (0, i)).collect();
    if let Some((ctx, parser)) = use_gpu {
        let t = std::time::Instant::now();
        let _span = concorde_cpu::trace::span_with(|| format!("bodies: parse round ({total_toks} tokens)"));
        let (toks, at, gpu_n) = gather(ex, ctx, ranges)?;
        let pending =
            parser.begin_frags_in(ctx, toks, gpu_n, &at[..ranges.len()], &st.entries, None)?.ok_or("no body parse")?;
        let (res, fs) = pending.finish(parser, ctx)?;
        if std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1") {
            concorde_gpu::release_lock_when_idle();
        }
        let parse_ms = t.elapsed().as_secs_f64() * 1e3;
        if concorde_cpu::trace::front("") {
            eprintln!("[front] gpu parse {fs:?}, {total_toks} tokens");
        }
        on_gpu_idle()?;
        let ta = std::time::Instant::now();
        let parts = [Part::gpu(&res, &at)];
        let blk = parts[0].blocks(ex.pool);
        if let Some(r) = room {
            r.join();
        }
        let (base, first_roots) = assemble(ex, st, ranges, &src, &parts, &[blk]);
        let errs = errors(ranges, &src, &parts);
        drop(parts);
        let attach_ms = ta.elapsed().as_secs_f64() * 1e3;
        if res.ast.n_nodes >= (1 << 17) && !concorde_cpu::is_beside() {
            let bg = SendDrop((res, at));
            ex.push_bg_drop(std::thread::spawn(move || {
                concorde_cpu::Qos::Utility.set_current();
                drop(bg);
            }));
        }
        return Ok((base, first_roots, errs, parse_ms, attach_ms));
    }
    let t = std::time::Instant::now();
    let _span = concorde_cpu::trace::span_with(|| format!("bodies: parse round ({total_toks} tokens)"));
    let contiguous = ranges.windows(2).all(|w| w[0].1 == w[1].0);
    let (parsed, at) = if contiguous {
        let lo = ranges[0].0 as usize;
        let hi = ranges[n - 1].1 as usize;
        let mut at = Vec::with_capacity(ranges.len() + 1);
        for &(a, _) in ranges {
            at.push(a - ranges[0].0);
        }
        at.push((hi - lo) as u32);
        let p = syn.parse_cols(
            &ex.toks.kind[lo..hi],
            &ex.toks.flags[lo..hi],
            &ex.toks.aux[lo..hi],
            &at[..ranges.len()],
            &st.entries,
            true,
        )?;
        (p, at)
    } else {
        let (ckind, cflags, caux, at, _) = gather_cpu(ex, ranges);
        let p = syn.parse_cols(&ckind, &cflags, &caux, &at[..ranges.len()], &st.entries, true)?;
        // Free gathered token columns before `assemble` expands `ex.arena` to cut peak RSS.
        drop((ckind, cflags, caux));
        (p, at)
    };
    let parse_ms = t.elapsed().as_secs_f64() * 1e3;
    on_gpu_idle()?;
    let ta = std::time::Instant::now();
    let parts = [Part::cpu(&parsed, &at)];
    let blk = parts[0].blocks(ex.pool);
    if let Some(r) = room {
        r.join();
    }
    let (base, first_roots) = assemble(ex, st, ranges, &src, &parts, &[blk]);
    let errs = errors(ranges, &src, &parts);
    drop(parts);
    let attach_ms = ta.elapsed().as_secs_f64() * 1e3;
    if (parsed.arena.len() >= (1 << 17) || total_toks >= (1 << 18)) && !concorde_cpu::is_beside() {
        let bg = SendDrop((parsed, at));
        ex.push_bg_drop(std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            drop(bg);
        }));
    }
    Ok((base, first_roots, errs, parse_ms, attach_ms))
}

/// Which of the late pieces `late` (lengths `len`, `total` tokens in all) the CPU twin parses: the longest ones, up to
/// `pct` percent of the tokens; all of them when the GPU would not be used.
fn cpu_share(late: &[usize], len: impl Fn(usize) -> usize, total: usize, pct: usize) -> Vec<bool> {
    cpu_share_budget(late, len, total, total * pct / 100)
}

/// Like `cpu_share`, taking the longest pieces up to `max_tokens` (all of them if `total < GPU_MIN_TOKENS`).
fn cpu_share_budget(late: &[usize], len: impl Fn(usize) -> usize, total: usize, max_tokens: usize) -> Vec<bool> {
    cpu_share_budget_n(late.len(), |k| len(late[k]), total, max_tokens)
}

/// Index-direct variant of [`cpu_share_budget`] avoiding an intermediate `(0..n).collect()` allocation.
fn cpu_share_budget_n(n: usize, len: impl Fn(usize) -> usize, total: usize, max_tokens: usize) -> Vec<bool> {
    if total < GPU_MIN_TOKENS {
        return vec![true; n];
    }
    // Longest first, ties in list order: one key per piece, sorted as integers.
    let mut by_len: Vec<u64> = (0..n).map(|k| (!(len(k) as u32) as u64) << 32 | k as u64).collect();
    by_len.sort_unstable();
    let (mut out, mut taken) = (vec![false; n], 0usize);
    for key in by_len {
        let (k, l) = ((key & 0xFFFF_FFFF) as usize, !(key >> 32) as u32 as usize);
        if taken + l > max_tokens {
            break;
        }
        taken += l;
        out[k] = true;
    }
    out
}

/// Baseline percent of late tokens the CPU twin takes (the longest pieces) on machines with >= 12 worker threads.
const CPU_SHARE: usize = 85;

/// Baseline percent once the deferred bodies' batch took its pieces (`deferred.rs`): on >= 12 worker threads the
/// 16-core CPU twin parses all remaining late pieces faster than a GPU fragment-parse dispatch round-trip (~9 ms vs
/// ~22 ms), eliminating `wait: late GPU pieces`.
const CPU_SHARE_DEFERRED: usize = 100;

/// Capability-aware percent of late tokens routed to the CPU twin so both the GPU and CPU workers finish together.
fn late_cpu_share_pct(has_deferred: bool) -> usize {
    let caps = concorde_cpu::Capabilities::global();
    if !caps.has_gpu() {
        return 100;
    }
    let workers = caps.default_worker_threads();
    let base = if has_deferred { CPU_SHARE_DEFERRED } else { CPU_SHARE };
    if workers >= 12 { base } else { (base * workers / 12).clamp(15, base) }
}

fn gather_starts(ranges: &[(u32, u32)]) -> (Vec<u32>, usize) {
    let mut at = Vec::with_capacity(ranges.len() + 1);
    let mut n = 0usize;
    for &(a, b) in ranges {
        at.push(n as u32);
        n += (b - a) as usize;
    }
    at.push(n as u32);
    (at, n)
}

/// Copies `ranges` into the three freshly-allocated destination columns (`kind`, `flags`, `aux`), partitioning ranges
/// across up to 16 balanced chunks when `n >= 131_072` so all 3 columns (6 B/tok) page-fault and copy in parallel
/// across all `ex.pool` cores with one pass over `ranges`.
fn gather_into(
    ex: &Expander,
    ranges: &[(u32, u32)],
    starts: &[u32],
    n: usize,
    kind: RawSlice<u8>,
    flags: RawSlice<u8>,
    aux: RawSlice<u32>,
) {
    fn copy_three(
        t: &concorde_expand::tok::Toks,
        kind: RawSlice<u8>,
        flags: RawSlice<u8>,
        aux: RawSlice<u32>,
        ranges: &[(u32, u32)],
        mut d: usize,
    ) {
        for &(a, b) in ranges {
            let (a, b) = (a as usize, b as usize);
            let len = b - a;
            if len == 0 {
                continue;
            }
            let e = d + len;
            // SAFETY: caller gives exclusive range ownership and total length equals each column's length.
            unsafe {
                kind.slice_mut(d, e).copy_from_slice(&t.kind[a..b]);
                flags.slice_mut(d, e).copy_from_slice(&t.flags[a..b]);
                aux.slice_mut(d, e).copy_from_slice(&t.aux[a..b]);
            }
            d = e;
        }
    }
    let t = &ex.toks;
    let max_parts = (ex.pool.threads() * 2).clamp(2, 32);
    if n < 16_384 || ranges.len() < 4 || ex.pool.threads() <= 1 {
        copy_three(t, kind, flags, aux, ranges, 0);
        return;
    }
    // 32K tokens (~192 KiB) per chunk saturates all 16 cores on medium gathers and improves work-stealing balance.
    let n_parts = (n / 32_768).clamp(2, max_parts).min(ranges.len());
    let starts = &starts[..ranges.len()];
    let mut cuts = [0usize; 33];
    cuts[0] = 0;
    for p in 1..n_parts {
        let target = (n * p / n_parts) as u32;
        cuts[p] = starts.partition_point(|&s| s < target).min(ranges.len());
    }
    cuts[n_parts] = ranges.len();
    ex.pool.for_each_claimed(n_parts, 1, |task| {
        let (r0, r1) = (cuts[task], cuts[task + 1]);
        if r0 < r1 {
            copy_three(t, kind, flags, aux, &ranges[r0..r1], starts[r0] as usize);
        }
    });
}

/// The tokens `ranges` of the expander's buffer gathered into plain CPU vectors in parallel on `ex.pool`.
fn gather_cpu(ex: &Expander, ranges: &[(u32, u32)]) -> (Vec<u8>, Vec<u8>, Vec<u32>, Vec<u32>, usize) {
    let (starts, n) = gather_starts(ranges);
    if n == 0 {
        return (vec![], vec![], vec![], starts, 0);
    }
    let (mut kind_v, mut flags_v, mut aux_v) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    gather_into(
        ex,
        ranges,
        &starts,
        n,
        RawSlice::new(kind_v.as_mut_ptr(), n),
        RawSlice::new(flags_v.as_mut_ptr(), n),
        RawSlice::new(aux_v.as_mut_ptr(), n),
    );
    // SAFETY: every element in `0..n` was written by exactly one range above.
    unsafe {
        kind_v.set_len(n);
        flags_v.set_len(n);
        aux_v.set_len(n);
    }
    (kind_v, flags_v, aux_v, starts, n)
}

/// The tokens `ranges` of the expander's buffer one after another in GPU-visible columns (copied on the pool), where
/// each range starts there, and how many tokens there are.
fn gather(
    ex: &Expander,
    ctx: &concorde_gpu::MetalContext,
    ranges: &[(u32, u32)],
) -> Result<(FragTokens, Vec<u32>, usize), String> {
    let (starts, n) = gather_starts(ranges);
    let mut toks = FragTokens::alloc(ctx, n)?;
    gather_into(
        ex,
        ranges,
        &starts,
        n,
        RawSlice::new(toks.kind.as_mut_slice().as_mut_ptr(), n),
        RawSlice::new(toks.flags.as_mut_slice().as_mut_ptr(), n),
        RawSlice::new(toks.aux.as_mut_slice().as_mut_ptr(), n),
    );
    Ok((toks, starts, n))
}

/// What the first round did with the early batch.
#[derive(Clone, Debug, Default)]
pub struct EarlyStats {
    /// Wall ms of `Early::start` (before the items expand); pieces taken from the early batch, tokens parsed in the
    /// round, and wall ms of that parse, of waiting for the early batch and of putting the two together; GPU ms of both
    /// parses.
    pub start_ms: f64,
    pub reused: usize,
    pub late_tokens: usize,
    /// Late tokens the CPU twin parsed beside the GPU, and wall ms until it was done.
    pub late_cpu_tokens: usize,
    pub late_cpu_ms: f64,
    pub late_ms: f64,
    pub wait_ms: f64,
    pub assemble_ms: f64,
    pub early_gpu_ms: f64,
    pub late_gpu_ms: f64,
}

/// The nodes and errors of one parse, where they are (the GPU result's shared memory, or vectors), with the first token
/// of each of its pieces (and the end).
struct Part<'a> {
    cols: [&'a [u32]; 6],
    errors: Vec<(usize, u32, &'a str)>,
    at: &'a [u32],
}

impl<'a> Part<'a> {
    fn gpu(r: &'a concorde_syntax::parse::ParseResult, at: &'a [u32]) -> Part<'a> {
        let (a, n) = (&r.ast, r.ast.n_nodes);
        let cols = [
            &a.head.as_slice()[..n],
            &a.parent.as_slice()[..n],
            &a.size.as_slice()[..n],
            &a.tok_lo.as_slice()[..n],
            &a.tok_hi.as_slice()[..n],
            &a.payload.as_slice()[..n],
        ];
        let errors = r.errors.iter().map(|e| (e.file, e.token, e.message.as_str())).collect();
        Part { cols, errors, at }
    }

    fn cpu(p: &'a Parsed, at: &'a [u32]) -> Part<'a> {
        let a = p.arena.seg();
        let cols = [a.head, a.parent, a.size, a.tok_lo, a.tok_hi, a.payload];
        let errors = p.errors.iter().map(|e| (e.file, e.token, e.message.as_str())).collect();
        Part { cols, errors, at }
    }

    fn empty(at: &'a [u32]) -> Part<'a> {
        Part { cols: [&[]; 6], errors: vec![], at }
    }

    /// The node range of each piece: from its first root (a node without parent; a root's piece is the last one
    /// starting at or before its first token) to the next piece's first root. Uses an O(roots) self-verifying
    /// `size`-jump fast path on error-free parses (skipping ~99.7% of inner nodes without waking `pool`), falling back
    /// to a full parallel NEON scan of `parent` on syntax errors or any unexpected size.
    fn blocks(&self, pool: &concorde_cpu::Pool) -> Vec<(u32, u32)> {
        let (parent, size, tok_lo) = (self.cols[1], self.cols[2], self.cols[3]);
        let pieces = self.at.len() - 1;
        let n = parent.len();
        if n == 0 || pieces == 0 {
            return vec![(0, 0); pieces];
        }
        let piece_of = |cur: &mut usize, tok: u32| -> usize {
            if self.at[*cur] <= tok {
                while *cur + 1 < pieces && self.at[*cur + 1] <= tok {
                    *cur += 1;
                }
            } else {
                *cur = self.at.partition_point(|&s| s <= tok).saturating_sub(1).min(pieces - 1);
            }
            *cur
        };
        if self.errors.is_empty() {
            let mut out = vec![(u32::MAX, 0u32); pieces];
            let mut cur = 0usize;
            let mut i = 0usize;
            let mut ok = true;
            while i < n {
                let sz = size[i] as usize;
                if parent[i] != NONE || sz == 0 || i + sz > n {
                    ok = false;
                    break;
                }
                let p = piece_of(&mut cur, tok_lo[i]);
                if out[p].0 == u32::MAX {
                    out[p].0 = i as u32;
                }
                i += sz;
            }
            if ok {
                let mut next = n as u32;
                for p in (0..pieces).rev() {
                    if out[p].0 == u32::MAX {
                        out[p] = (next, next);
                    } else {
                        let lo = out[p].0;
                        out[p].1 = next;
                        next = lo;
                    }
                }
                return out;
            }
        }
        // Per range of nodes, the first root of each piece met in it (pieces come in node order).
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
        let ranges = n.div_ceil(BLOCKS_RANGE);
        let mut firsts: Vec<Vec<(usize, u32)>> = vec![vec![]; ranges];
        let slot_ptr = Dst(firsts.as_mut_ptr());
        pool.for_each_claimed(ranges, 2, |r| {
            let mut out = vec![];
            let lo = r * BLOCKS_RANGE;
            let hi = (lo + BLOCKS_RANGE).min(n);
            let mut cur = self.at.partition_point(|&s| s <= tok_lo[lo]).saturating_sub(1).min(pieces - 1);
            let slice = &parent[lo..hi];
            let mut record = |k: usize| {
                if slice[k] == NONE {
                    let p = piece_of(&mut cur, tok_lo[lo + k]);
                    if out.last().is_none_or(|&(q, _)| q != p) {
                        out.push((p, (lo + k) as u32));
                    }
                }
            };
            let mut idx = 0;
            while idx + 16 <= slice.len() {
                if has_none_16(slice, idx) {
                    for k in idx..idx + 16 {
                        record(k);
                    }
                }
                idx += 16;
            }
            for k in idx..slice.len() {
                record(k);
            }
            // SAFETY: range `r` is claimed once and exclusively owns `firsts[r]`.
            unsafe { slot_ptr.write(r, out) };
        });
        let mut first = vec![u32::MAX; pieces];
        for f in firsts {
            for (p, i) in f {
                if first[p] == u32::MAX {
                    first[p] = i;
                }
            }
        }
        // Each piece runs to the first root of the next piece that has one.
        let mut out = vec![(0, 0); pieces];
        let mut next = parent.len() as u32;
        for p in (0..pieces).rev() {
            if first[p] == u32::MAX {
                out[p] = (next, next);
            } else {
                out[p] = (first[p], next);
                next = first[p];
            }
        }
        out
    }
}

/// Nodes per unit of work of `Part::blocks`.
const BLOCKS_RANGE: usize = 1 << 13;

/// Appends the staged pieces' nodes to the arena in staged order (`src[i]`: which part and which of its pieces; `blk`:
/// each part's `Part::blocks`), with token indices moved to the staged range, root parents linked directly to
/// `st.order[i]`, and inner parents shifted to their new positions; returns `(first new index, first root per piece)`.
fn assemble(
    ex: &mut Expander,
    st: &StagedBodies,
    ranges: &[(u32, u32)],
    src: &[(usize, usize)],
    parts: &[Part],
    blk: &[Vec<(u32, u32)>],
) -> (usize, Vec<u32>) {
    let span = concorde_cpu::trace::span("assemble: reserve");
    // Where each piece's nodes go.
    let mut dst = Vec::with_capacity(src.len());
    let mut total = 0usize;
    for &(w, p) in src {
        dst.push(total);
        total += (blk[w][p].1 - blk[w][p].0) as usize;
    }
    let base = ex.arena.len();
    let a = &mut ex.arena;
    let cols = [&mut a.head, &mut a.parent, &mut a.size, &mut a.tok_lo, &mut a.tok_hi, &mut a.payload];
    let out = cols.map(|v| {
        v.reserve(total);
        // SAFETY: `total` elements of spare capacity were just reserved past `base`.
        RawSlice::new(unsafe { v.as_mut_ptr().add(base) }, total)
    });
    let mut first_roots = vec![NONE; src.len()];
    let roots_out = RawSlice::new(first_roots.as_mut_ptr(), src.len());
    drop(span);
    let _span = concorde_cpu::trace::span("assemble: write");
    const BLOCK: usize = 32;
    let n_blocks = src.len().div_ceil(BLOCK);
    // Schedule heaviest node blocks first so mega-function blocks never tail-straggle at the end of `assemble`.
    let order: Option<Vec<usize>> = if n_blocks >= 4 && total >= 4096 {
        let mut v: Vec<usize> = (0..n_blocks).collect();
        v.sort_unstable_by_key(|&b| {
            let lo = b * BLOCK;
            let hi = (lo + BLOCK).min(src.len());
            let end_dst = if hi < src.len() { dst[hi] } else { total };
            std::cmp::Reverse(end_dst - dst[lo])
        });
        Some(v)
    } else {
        None
    };
    let run_block = |k: usize| {
        let b = order.as_ref().map_or(k, |v| v[k]);
        for i in b * BLOCK..((b + 1) * BLOCK).min(src.len()) {
            let (w, p) = src[i];
            let [head, parent, size, tok_lo, tok_hi, payload] = parts[w].cols;
            let (n0, n1) = blk[w][p];
            let len = (n1 - n0) as usize;
            if len == 0 {
                // SAFETY: piece `i` owns slot `i` of `first_roots`.
                unsafe { roots_out.set_unchecked(i, NONE) };
                continue;
            }
            let leaf = st.order[i];
            let d0 = dst[i];
            let d1 = d0 + len;
            let (s0, s1) = (n0 as usize, n1 as usize);
            // Tokens to global indices (`ranges[i].0`), parents to arena indices (roots directly under their leaf).
            let dt = ranges[i].0.wrapping_sub(parts[w].at[p]);
            let dn = ((base + d0) as u32).wrapping_sub(n0);
            // SAFETY: piece `i` owns `d0..d1` of each reserved column and slot `i` of `first_roots`.
            unsafe {
                out[0].slice_mut(d0, d1).copy_from_slice(&head[s0..s1]);
                out[2].slice_mut(d0, d1).copy_from_slice(&size[s0..s1]);
                if dt == 0 {
                    out[3].slice_mut(d0, d1).copy_from_slice(&tok_lo[s0..s1]);
                    out[4].slice_mut(d0, d1).copy_from_slice(&tok_hi[s0..s1]);
                    out[5].slice_mut(d0, d1).copy_from_slice(&payload[s0..s1]);
                } else {
                    concorde_expand::driver::copy_add_u32(out[3].slice_mut(d0, d1), &tok_lo[s0..s1], dt);
                    concorde_expand::driver::copy_add_u32(out[4].slice_mut(d0, d1), &tok_hi[s0..s1], dt);
                    concorde_expand::driver::copy_rebase_payload_u32(
                        out[5].slice_mut(d0, d1),
                        &head[s0..s1],
                        &payload[s0..s1],
                        dt,
                    );
                }
                let src_par = &parent[s0..s1];
                let dst_par = out[1].slice_mut(d0, d1);
                // Every valid parsed piece starts with a root (`src_par[0] == NONE`): hoist `first_root` and
                // NEON-vectorize the parent rewrite across all remaining nodes.
                let first_root = if src_par[0] == NONE {
                    dst_par[0] = leaf;
                    concorde_expand::driver::copy_shift_parents_u32(&mut dst_par[1..], &src_par[1..], dn, leaf);
                    (base + d0) as u32
                } else {
                    let mut fr = NONE;
                    for (off, (&par, dst_v)) in src_par.iter().zip(dst_par.iter_mut()).enumerate() {
                        *dst_v = if par == NONE {
                            if fr == NONE {
                                fr = (base + d0 + off) as u32;
                            }
                            leaf
                        } else {
                            par.wrapping_add(dn)
                        };
                    }
                    fr
                };
                roots_out.set_unchecked(i, first_root);
            }
        }
    };
    if n_blocks <= 1 || total < 4096 || ex.pool.threads() <= 1 {
        for k in 0..n_blocks {
            run_block(k);
        }
    } else {
        ex.pool.for_each_claimed(n_blocks, 1, run_block);
    }
    let a = &mut ex.arena;
    // SAFETY: every element of `base..base + total` was written above (the blocks tile the reserved range).
    unsafe {
        for v in [&mut a.head, &mut a.parent, &mut a.size, &mut a.tok_lo, &mut a.tok_hi, &mut a.payload] {
            v.set_len(base + total);
        }
    }
    (base, first_roots)
}

/// The parse errors of the staged pieces, with global token indices (matching `st.lo == 0`) and named by staged piece,
/// sorted as one parse sorts them.
fn errors(ranges: &[(u32, u32)], src: &[(usize, usize)], parts: &[Part]) -> Vec<SynError> {
    if parts.iter().all(|p| p.errors.is_empty()) {
        return vec![];
    }
    let mut back = vec![FxMap::default(); parts.len()];
    for (i, &(w, p)) in src.iter().enumerate() {
        back[w].insert(p, i);
    }
    let mut out = vec![];
    for (w, part) in parts.iter().enumerate() {
        for &(file, token, msg) in &part.errors {
            let Some(&i) = back[w].get(&file) else { continue };
            let dt = ranges[i].0.wrapping_sub(part.at[file]);
            out.push(SynError { file: i, token: token.wrapping_add(dt), message: msg.to_string() });
        }
    }
    out.sort_by_key(|e| (e.file, e.token));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_cpu_budget_and_rule0_caps_bound_huge_batches() {
        // 10,000 bodies with lengths 200..=1200 (~7M total tokens, rustc-main scale).
        let lens: Vec<usize> = (0..10_000).map(|i| 200 + (i % 1001)).collect();
        let total: usize = lens.iter().sum();
        let idxs: Vec<usize> = (0..lens.len()).collect();
        for share in [EARLY_CPU_SHARE, 45] {
            let cpu_budget = (total * share / 100).min(EARLY_CPU_MAX_TOKENS);
            let to_cpu = cpu_share_budget(&idxs, |i| lens[i], total, cpu_budget);
            let cpu_toks: usize = lens.iter().enumerate().filter(|&(i, _)| to_cpu[i]).map(|(_, &l)| l).sum();
            assert!(cpu_toks <= EARLY_CPU_MAX_TOKENS, "cpu_toks {cpu_toks} exceeded cap {EARLY_CPU_MAX_TOKENS}");
            assert!(cpu_toks <= cpu_budget, "cpu_toks {cpu_toks} exceeded budget {cpu_budget}");
            assert!(cpu_toks >= cpu_budget - 1200, "cpu_toks {cpu_toks} underutilized budget {cpu_budget}");
            // Verify CPU takes the longest bodies first (min CPU len >= max non-CPU len).
            let min_cpu = lens.iter().enumerate().filter(|&(i, _)| to_cpu[i]).map(|(_, &l)| l).min().unwrap();
            let max_rem = lens.iter().enumerate().filter(|&(i, _)| !to_cpu[i]).map(|(_, &l)| l).max().unwrap();
            assert!(min_cpu >= max_rem, "min_cpu {min_cpu} < max_rem {max_rem}");
        }
    }

    #[test]
    fn part_blocks_size_jump_matches_full_scan_with_empty_and_multi_root_pieces() {
        // 4 pieces: piece 0 (1 root, size 3), piece 1 (empty), piece 2 (2 roots, sizes 2 & 1), piece 3 (1 root, size 2).
        let at = [0u32, 10, 10, 20, 30];
        let head = [1u32; 8];
        let parent = [NONE, 0, 0, NONE, 3, NONE, NONE, 6];
        let size = [3, 1, 1, 2, 1, 1, 2, 1];
        let tok_lo = [0, 1, 2, 10, 11, 15, 20, 21];
        let tok_hi = [10, 2, 3, 15, 12, 20, 30, 22];
        let payload = [0u32; 8];
        let cols = [&head[..], &parent[..], &size[..], &tok_lo[..], &tok_hi[..], &payload[..]];
        let pool = concorde_cpu::Pool::new(2);

        let fast = Part { cols, errors: vec![], at: &at };
        let slow = Part { cols, errors: vec![(0, 0, "force full scan")], at: &at };
        let b_fast = fast.blocks(&pool);
        let b_slow = slow.blocks(&pool);
        assert_eq!(b_fast, vec![(0, 3), (3, 3), (3, 6), (6, 8)]);
        assert_eq!(b_fast, b_slow);

        // Corrupt size[0] == 0 forces fallback to full NEON scan even when `errors` is empty.
        let bad_size = [0, 1, 1, 2, 1, 1, 2, 1];
        let bad_cols = [&head[..], &parent[..], &bad_size[..], &tok_lo[..], &tok_hi[..], &payload[..]];
        let fallback = Part { cols: bad_cols, errors: vec![], at: &at };
        assert_eq!(fallback.blocks(&pool), b_slow);
    }

    #[test]
    fn wave124_gather_cpu_wider_chunking_matches_serial() {
        use concorde_expand::driver::ExpandInput;
        use concorde_expand::tok::{Source, Symbols, Toks};

        let n_toks = 120_000usize;
        let toks = Toks {
            kind: (0..n_toks).map(|i| (i & 0xFF) as u8).collect(),
            flags: (0..n_toks).map(|i| ((i * 7) & 0xFF) as u8).collect(),
            lo: vec![0; n_toks].into(),
            hi: vec![0; n_toks].into(),
            aux: (0..n_toks).map(|i| (i as u32).wrapping_mul(2654435761)).collect(),
            ctx: vec![0; n_toks],
        };
        let ex = Expander::new(ExpandInput {
            toks,
            src: Source::new(vec![]),
            syms: Symbols::default(),
            arena: concorde_expand::arena::Arena::default(),
            crates: vec![],
        });
        // Mix empty, tiny, medium, and giant ranges totaling > 64K tokens to trigger multi-chunk `gather_into`.
        let mut ranges = Vec::new();
        let mut cur = 0u32;
        for i in 0..300u32 {
            let len = match i % 7 {
                0 => 0,
                1 => 1,
                2 => 37,
                3 => 256,
                4 => 1500,
                _ => 120,
            };
            if cur + len <= n_toks as u32 {
                ranges.push((cur, cur + len));
                cur += len + 5;
            }
        }
        let (k, f, a, starts, n) = gather_cpu(&ex, &ranges);
        let mut ek = Vec::with_capacity(n);
        let mut ef = Vec::with_capacity(n);
        let mut ea = Vec::with_capacity(n);
        let mut es = Vec::with_capacity(ranges.len() + 1);
        for &(lo, hi) in &ranges {
            es.push(ek.len() as u32);
            ek.extend_from_slice(&ex.toks.kind[lo as usize..hi as usize]);
            ef.extend_from_slice(&ex.toks.flags[lo as usize..hi as usize]);
            ea.extend_from_slice(&ex.toks.aux[lo as usize..hi as usize]);
        }
        es.push(ek.len() as u32);
        assert_eq!(n, ek.len());
        assert_eq!(starts, es);
        assert_eq!(k, ek);
        assert_eq!(f, ef);
        assert_eq!(a, ea);
    }
}
