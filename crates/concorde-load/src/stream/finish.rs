//! The end of a streaming load: merging the workers' symbol tables into one numbering and rewriting the local
//! symbol ids of tokens and arena payloads (every worker in turn, between barriers), then the tables.

use super::Shared;
use super::StreamError;
use super::graph::Graph;
use super::worker::{FileResult, LoadWorker};
use crate::output::*;
use crate::toks::NONE;
use concorde_lex::cpu::stream::{
    LOCAL_TAG, MergeEnv, Owned, Worker as LexWorker, alloc_ranked, assign, distinct_symbols, fill_maps, merge_part,
    place_ranked, preseeded_spans, remap, scatter,
};
use concorde_lex::sym::FIRST_DYNAMIC;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Maps a worker-local id (dynamic ones tagged) through the worker's table of final ids.
fn final_id(map: &[u32], v: u32) -> u32 {
    let k = v.wrapping_sub(LOCAL_TAG + FIRST_DYNAMIC);
    if (k as usize) < map.len() { map[k as usize] } else { v }
}

/// Run by every worker after the file loop and its barrier.
pub fn merge_symbols(sh: &Shared, id: usize) {
    let threads = sh.pool.threads();
    let n_src = sh.graph.lock().unwrap().src_len;
    let env = MergeEnv {
        workers: &sh.lexw,
        src: sh.src_all(),
        n_src,
        sym_cap: sh.syms.cap(),
        sym_lo: sh.syms.sym_lo.as_ptr(),
        sym_hi: sh.syms.sym_hi.as_ptr(),
        ranked: &sh.ranked,
    };
    let cut = u32::MAX;
    // SAFETY: after the barrier each worker touches only its own table until the next one.
    scatter(unsafe { sh.lexw[id].get() }, threads);
    // Only a pool failure (a panic) makes a barrier return false, and then every wait returns at once. `sh.abort` is
    // read only at the one barrier that follows its only write (worker 0's capacity check below): reading it after
    // the others would let a worker that is slow to look see a flag set in the step after the barrier, leave early,
    // and strand the rest at the next barrier.
    let sync = || sh.pool.barrier();
    if !sync() {
        return;
    }
    merge_part(&env, id, cut);
    if id == 0 {
        alloc_ranked(&env);
    }
    if !sync() {
        return;
    }
    place_ranked(&env, id, cut);
    if !sync() {
        return;
    }
    assign(&env, id);
    if !sync() {
        return;
    }
    fill_maps(&env, id);
    if id == 0 {
        preseeded_spans(&env, cut);
        let distinct = distinct_symbols(&env);
        sh.new_symbols.store(distinct, Ordering::Relaxed);
        if distinct > sh.syms.cap() - FIRST_DYNAMIC as usize {
            sh.fail(StreamError::Fail(format!(
                "symbol capacity exceeded: {} symbols do not fit in {} (LoadOptions::capacity.symbols)",
                distinct + FIRST_DYNAMIC as usize,
                sh.syms.cap()
            )));
        }
    }
    if !sync() || sh.abort.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: the tokens of the ranges this worker placed are its own to rewrite (the barrier above ends all other
    // writes).
    unsafe { remap(&env, sh.cols.aux.as_ptr(), id) };
    // Symbol payloads of the arena nodes this worker placed.
    // SAFETY: as above; the worker owns its map and its placed ranges.
    let (w, lw) = unsafe { (sh.lexw[id].get(), sh.load_w[id].get()) };
    let map = &w.map;
    if !map.is_empty() {
        let map_len = map.len() as u32;
        let base = LOCAL_TAG + FIRST_DYNAMIC;
        let (head, payload) = (sh.cols.head.raw(), sh.cols.payload.raw());
        for &(nb, m) in &lw.placed_nodes {
            let (nb, m) = (nb as usize, m as usize);
            // SAFETY: this worker wrote these nodes and nobody else touches them in this phase.
            let (heads, pay) = unsafe { (head.slice(nb, nb + m), payload.slice_mut(nb, nb + m)) };
            let mut i = 0usize;
            // Skip 4-node quads without `LOCAL_TAG` (~85% of arena payloads are token offsets/flags) without reading
            // `heads`.
            while i + 4 <= m {
                let (v0, v1, v2, v3) = (pay[i], pay[i + 1], pay[i + 2], pay[i + 3]);
                if (v0 | v1 | v2 | v3) & LOCAL_TAG != 0 {
                    for off in 0..4 {
                        let v = pay[i + off];
                        let k = v.wrapping_sub(base);
                        if k < map_len && crate::payload::class_of(&sh.ptable, heads[i + off]) == 1 {
                            pay[i + off] = map[k as usize];
                        }
                    }
                }
                i += 4;
            }
            while i < m {
                let v = pay[i];
                let k = v.wrapping_sub(base);
                if k < map_len && crate::payload::class_of(&sh.ptable, heads[i]) == 1 {
                    pay[i] = map[k as usize];
                }
                i += 1;
            }
        }
    }
    sh.merged.store(true, Ordering::Release);
}

/// The tables of a finished run, built from the graph and the per-file results.
pub(super) fn tables(
    ld: &mut Loaded,
    g: Graph,
    lexw: &[Owned<LexWorker>],
    load_w: &mut [Owned<LoadWorker>],
    new_symbols: usize,
) -> Result<Vec<(f64, f64)>, StreamError> {
    let n_files = g.files.len();
    let mut results: Vec<FileResult> = Vec::with_capacity(n_files);
    for lw in load_w {
        // SAFETY: the job is over, nothing runs on the workers.
        results.extend(unsafe { lw.get() }.results.drain(..));
    }
    results.sort_unstable_by_key(|r| r.idx);
    if results.len() != n_files || results.iter().enumerate().any(|(i, r)| r.idx as usize != i) {
        return Err(StreamError::Fail(format!("internal: {} of {} files were placed", results.len(), n_files)));
    }
    ld.syms.add_count(new_symbols);
    let mut modules = g.modules;
    let mut branches = Vec::new();
    let mut diags = Vec::new();
    ld.file_tok = Vec::with_capacity(n_files + 1);
    ld.file_tok.push(0);
    ld.file_node.reserve(n_files);
    ld.file_err.reserve(n_files);
    for r in &results {
        let (tb, nb) = (r.tb, r.nb);
        ld.file_tok.push(tb + r.n);
        ld.file_node.push(if r.root { nb } else { NONE });
        ld.file_err.push(if r.err == NONE { NONE } else { r.err + tb });
        let first = g.first_module[r.idx as usize] as usize;
        for (k, &node) in r.mod_nodes.iter().enumerate() {
            let row = &mut modules[first + k];
            row.decl_tok += tb;
            row.decl_node = if node == NONE { NONE } else { node + nb };
        }
        for b in &r.branches {
            // A call with no selected branch has the empty range 0..0.
            let (lo, hi) = if b.lo == b.hi { (0, 0) } else { (b.lo + tb, b.hi + tb) };
            branches.push(BranchRow {
                call_node: if b.call_node == NONE { NONE } else { b.call_node + nb },
                tok_lo: lo,
                tok_hi: hi,
            });
        }
        for (tok, message) in &r.diags {
            diags.push(Diag { file: r.idx, token: tok + tb, message: message.clone() });
        }
        ld.stats.cfg_errors += r.cfg_errors;
        ld.stats.doc_includes_skipped += r.doc_skipped;
    }
    let (total_tokens, total_nodes) = results.last().map_or((0, 0), |r| (r.tb + r.n, r.nb + r.m));
    ld.n_tokens = total_tokens as usize;
    ld.n_nodes = total_nodes as usize;
    // Names of the modules: the declaring worker's final id of the name token's symbol.
    for &(m, w, lid) in &g.mod_names {
        // SAFETY: the job is over, nothing runs on the workers.
        let map = unsafe { &lexw[w as usize].get().map };
        modules[m as usize].name = if lid & LOCAL_TAG == 0 { lid } else { final_id(map, lid) };
    }
    ld.modules = modules;
    ld.branches = branches;
    ld.diags = diags;
    ld.missing_mods = g.missing_mods;
    ld.files = g.files;
    ld.file_start = g.file_start;
    ld.src_len = g.src_len as usize;
    ld.data = g.data;
    ld.st.file_cx = g.file_cx.into_iter().map(|a| Arc::try_unwrap(a).unwrap_or_else(|a| (*a).clone())).collect();
    ld.st.name_fixups = g.name_fixups;
    for (c, f) in g.root_files {
        ld.crates[c as usize].root_file = f;
    }
    ld.resolve_names_by_scan();
    let n_levels = g.level_sizes.len();
    let mut level_stats: Vec<LevelStats> = g
        .level_sizes
        .iter()
        .enumerate()
        .map(|(l, &(files, bytes))| LevelStats { level: l, files, bytes, ..Default::default() })
        .collect();
    let mut bounds = vec![(u64::MAX, 0u64); n_levels];
    for r in &results {
        let l = ld.files[r.idx as usize].level as usize;
        if l < n_levels {
            level_stats[l].tokens += r.n as usize;
            level_stats[l].nodes += r.m as usize;
            bounds[l].0 = bounds[l].0.min(r.span.0);
            bounds[l].1 = bounds[l].1.max(r.span.1);
        }
    }
    let spans: Vec<(f64, f64)> =
        bounds.into_iter().map(|(first, last)| (super::clock::ms(first), super::clock::ms(last))).collect();
    ld.stats.levels.extend(level_stats);
    Ok(spans)
}

impl Loaded {
    /// Gives macro-declared modules their name symbols by searching the symbol spans (a handful of names, so a scan
    /// is cheaper than building the hash index).
    fn resolve_names_by_scan(&mut self) {
        let fixups = std::mem::take(&mut self.st.name_fixups);
        if fixups.is_empty() {
            return;
        }
        let mut left = Vec::new();
        if fixups.len() <= 4 {
            for (m, name) in fixups {
                let found = (0..self.syms.count() as u32).find(|&id| self.symbol_text(id) == name.as_bytes());
                match found {
                    Some(id) => self.modules[m as usize].name = id,
                    None => left.push((m, name)),
                }
            }
        } else {
            let mut want: concorde_cpu::FxMap<&[u8], Vec<usize>> =
                concorde_cpu::FxMap::with_capacity_and_hasher(fixups.len(), Default::default());
            for (idx, (_, name)) in fixups.iter().enumerate() {
                want.entry(name.as_bytes()).or_default().push(idx);
            }
            let mut resolved = vec![NONE; fixups.len()];
            let mut remaining = want.len();
            for id in 0..self.syms.count() as u32 {
                if let Some(indices) = want.remove(self.symbol_text(id)) {
                    for idx in indices {
                        resolved[idx] = id;
                    }
                    remaining -= 1;
                    if remaining == 0 {
                        break;
                    }
                }
            }
            drop(want);
            for ((m, name), id) in fixups.into_iter().zip(resolved) {
                if id != NONE {
                    self.modules[m as usize].name = id;
                } else {
                    left.push((m, name));
                }
            }
        }
        self.st.name_fixups = left;
    }
}
