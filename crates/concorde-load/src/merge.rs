//! Placing one level's lex and parse output into the global columns, in parallel.
//!
//! Tokens and symbol spans already carry global byte offsets (the level was lexed inside the global source
//! buffer). What changes: token indices (delimiter matches, arena `tok_lo`/`tok_hi`, token payloads), arena indices
//! (`parent`), and symbol ids (token `aux`, symbol payloads), which are renumbered through `SymTab`.

use crate::columns::Raw;
use crate::output::Columns;
use crate::parser::Parsed;
use crate::payload;
use crate::symbols::{NEW, SymTab};
use crate::toks::NONE;
use concorde_lex::cpu::{CpuLexOutput, Pool};
use concorde_lex::sym::FIRST_DYNAMIC;
use concorde_lex::token::NO_SYM;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize};

pub struct MergeIn<'a> {
    pub lex: &'a CpuLexOutput,
    pub parsed: &'a dyn Parsed,
    pub src: &'a [u8],
    pub tok_base: usize,
    pub node_base: usize,
}

/// The symbol renumbering of one level: `map[local id]` is the global id.
pub struct SymMap(pub Vec<AtomicU32>);

impl SymMap {
    #[inline]
    pub fn get(&self, local: u32) -> u32 {
        self.0[local as usize].load(Relaxed)
    }
}

fn span(id: usize, threads: usize, len: usize) -> (usize, usize) {
    (len * id / threads, len * (id + 1) / threads)
}

/// Batches below this many tokens are placed by the calling thread alone: waking the pool costs more.
pub const SMALL_TOKENS: usize = 100_000;

/// Where parallel work runs: the lexer's pool or the parser's.
pub trait Runner: Sync {
    fn threads(&self) -> usize;
    /// Runs `f(id)` on every thread.
    fn run(&self, f: &(dyn Fn(usize) + Sync));
}

impl Runner for Pool {
    fn threads(&self) -> usize {
        Pool::threads(self)
    }
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        Pool::run(self, f)
    }
}

impl Runner for dyn crate::parser::HeaderParser {
    fn threads(&self) -> usize {
        crate::parser::HeaderParser::threads(self)
    }
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        crate::parser::HeaderParser::run(self, f)
    }
}

/// Runs `f` on `threads` threads of `r`, or inline when `threads` is 1.
pub fn par(r: &dyn Runner, threads: usize, f: &(dyn Fn(usize) + Sync)) {
    if threads <= 1 { f(0) } else { r.run(f) }
}

/// A spin barrier among the threads of one `run`.
pub struct SpinBarrier {
    n: usize,
    count: AtomicUsize,
    generation: AtomicUsize,
}

impl SpinBarrier {
    pub fn new(n: usize) -> Self {
        Self { n, count: AtomicUsize::new(0), generation: AtomicUsize::new(0) }
    }

    pub fn wait(&self) {
        if self.n <= 1 {
            return;
        }
        let g = self.generation.load(Acquire);
        if self.count.fetch_add(1, AcqRel) + 1 == self.n {
            self.count.store(0, Relaxed);
            self.generation.fetch_add(1, Release);
            return;
        }
        let mut spins = 0u32;
        while self.generation.load(Acquire) == g {
            spins += 1;
            if spins < 1 << 12 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

/// Phase A and B of the symbol merge (call between barriers): look up the level's symbols in the global table,
/// number the new ones and insert them. `new_counts` has one slot per thread; `map` has one slot per local symbol.
#[allow(clippy::too_many_arguments)]
fn symbols(
    id: usize,
    threads: usize,
    barrier: &SpinBarrier,
    inp: &MergeIn,
    syms: &SymTab,
    map: &SymMap,
    hashes: &[AtomicU64],
    new_counts: &[AtomicU32],
) {
    let (lo, hi) = (inp.lex.sym_lo(), inp.lex.sym_hi());
    let n_dyn = lo.len() - FIRST_DYNAMIC as usize;
    let (a, b) = span(id, threads, n_dyn);
    if id == 0 {
        for s in 0..FIRST_DYNAMIC as usize {
            map.0[s].store(s as u32, Relaxed);
        }
    }
    let mut new = 0u32;
    for (s, hash) in hashes.iter().enumerate().take(b).skip(a) {
        let l = FIRST_DYNAMIC as usize + s;
        let text = &inp.src[lo[l] as usize..hi[l] as usize];
        let (g, h) = syms.lookup(inp.src, text);
        map.0[l].store(g, Relaxed);
        hash.store(h, Relaxed);
        new += (g == NEW) as u32;
    }
    new_counts[id].store(new, Relaxed);
    barrier.wait();
    let mut next = syms.count() as u32 + (0..id).map(|i| new_counts[i].load(Relaxed)).sum::<u32>();
    for (s, hash) in hashes.iter().enumerate().take(b).skip(a) {
        let l = FIRST_DYNAMIC as usize + s;
        if map.0[l].load(Relaxed) == NEW {
            map.0[l].store(next, Relaxed);
            syms.insert_new(next, hash.load(Relaxed), lo[l], hi[l]);
            next += 1;
        }
    }
    if id == 0 {
        // Pre-seeded symbols keep their first occurrence.
        for s in 0..FIRST_DYNAMIC as usize {
            // SAFETY: only thread 0 touches these entries.
            unsafe {
                if *syms.sym_lo.as_ptr().add(s) == NONE && lo[s] != NONE {
                    *syms.sym_lo.as_ptr().add(s) = lo[s];
                    *syms.sym_hi.as_ptr().add(s) = hi[s];
                }
            }
        }
    }
}

/// Places the level and counts its new symbols into `syms`. Returns the symbol map (needed to translate module
/// names) and the number of new symbols. Levels must be placed one after the other.
pub fn merge(run: &dyn Runner, cols: &Columns, syms: &SymTab, inp: &MergeIn) -> Result<(SymMap, usize), String> {
    let n_tok = inp.lex.token_count();
    let n_nodes = inp.parsed.n_nodes();
    let n_syms = inp.lex.symbol_count();
    let n_dyn = n_syms - FIRST_DYNAMIC as usize;
    let (tb, nb) = (inp.tok_base, inp.node_base);
    if tb + n_tok > cols.kind.cap() {
        return Err(format!("token capacity exceeded: {} tokens (LoadOptions::capacity.tokens)", tb + n_tok));
    }
    if nb + n_nodes > cols.head.cap() {
        return Err(format!("arena capacity exceeded: {} nodes (LoadOptions::capacity.nodes)", nb + n_nodes));
    }
    syms.reserve_more(n_dyn)?;
    let threads = if n_tok < SMALL_TOKENS { 1 } else { run.threads() };
    let barrier = SpinBarrier::new(threads);
    let map = SymMap((0..n_syms).map(|_| AtomicU32::new(0)).collect());
    let hashes: Vec<AtomicU64> = (0..n_dyn).map(|_| AtomicU64::new(0)).collect();
    let new_counts: Vec<AtomicU32> = (0..threads).map(|_| AtomicU32::new(0)).collect();
    let ptable = payload::table();
    let (lx, ps) = (inp.lex, inp.parsed);
    par(run, threads, &|id| {
        symbols(id, threads, &barrier, inp, syms, &map, &hashes, &new_counts);
        barrier.wait();
        // Tokens.
        let (a, b) = span(id, threads, n_tok);
        let (dk, df, dl, dh, da, dc, dm) = (
            cols.kind.raw(),
            cols.flags.raw(),
            cols.lo.raw(),
            cols.hi.raw(),
            cols.aux.raw(),
            cols.class.raw(),
            cols.tree_match.raw(),
        );
        // SAFETY (all `slice_mut` below): threads write disjoint ranges of the level's own place in each column.
        unsafe {
            dk.slice_mut(tb + a, tb + b).copy_from_slice(&lx.kind()[a..b]);
            df.slice_mut(tb + a, tb + b).copy_from_slice(&lx.flags()[a..b]);
            dl.slice_mut(tb + a, tb + b).copy_from_slice(&lx.lo()[a..b]);
            dh.slice_mut(tb + a, tb + b).copy_from_slice(&lx.hi()[a..b]);
            dc.slice_mut(tb + a, tb + b).copy_from_slice(&ps.class()[a..b]);
            let (aux_out, kinds, aux_in) = (da.slice_mut(tb + a, tb + b), &lx.kind()[a..b], &lx.aux()[a..b]);
            for ((o, &k), &x) in aux_out.iter_mut().zip(kinds).zip(aux_in) {
                *o = if k <= 11 && x != NO_SYM { map.get(x) } else { x };
            }
            let (tm_out, tm_in) = (dm.slice_mut(tb + a, tb + b), &ps.tree_match()[a..b]);
            for (o, &v) in tm_out.iter_mut().zip(tm_in) {
                *o = if v == NONE { NONE } else { v + tb as u32 };
            }
        }
        // Arena.
        let (a, b) = span(id, threads, n_nodes);
        copy_arena(cols, ps, &map, &ptable, (a, b), (tb as u32, nb as u32));
    });
    let new_syms = new_counts.iter().map(|c| c.load(Relaxed) as usize).sum();
    syms.add_count(new_syms);
    Ok((map, new_syms))
}

fn copy_arena(
    cols: &Columns,
    ps: &dyn Parsed,
    map: &SymMap,
    ptable: &[u8; 256],
    (a, b): (usize, usize),
    bases: (u32, u32),
) {
    let (tb, nb) = bases;
    let out = |c: &crate::columns::Col<u32>| -> Raw<u32> { c.raw() };
    // SAFETY: disjoint ranges per thread, inside the level's own place.
    unsafe {
        let o = nb as usize;
        out(&cols.head).slice_mut(o + a, o + b).copy_from_slice(&ps.head()[a..b]);
        out(&cols.size).slice_mut(o + a, o + b).copy_from_slice(&ps.size()[a..b]);
        let pdst = out(&cols.parent).slice_mut(o + a, o + b);
        for (d, &v) in pdst.iter_mut().zip(&ps.parent()[a..b]) {
            *d = if v == NONE { NONE } else { v + nb };
        }
        let (ldst, hdst) = (out(&cols.tok_lo).slice_mut(o + a, o + b), out(&cols.tok_hi).slice_mut(o + a, o + b));
        for ((l, h), (&x, &y)) in
            ldst.iter_mut().zip(hdst.iter_mut()).zip(ps.tok_lo()[a..b].iter().zip(&ps.tok_hi()[a..b]))
        {
            *l = x + tb;
            *h = y + tb;
        }
        let ydst = out(&cols.payload).slice_mut(o + a, o + b);
        for (i, d) in ydst.iter_mut().enumerate() {
            let (head, v) = (ps.head()[a + i], ps.payload()[a + i]);
            let class = match ptable[(head & 0xff) as usize] {
                3 => payload::of((head & 0xffff) as u16, head >> 16) as u8,
                c => c,
            };
            // `payload::of` numbers Plain, Sym, Tok as 0, 1, 2 like the table.
            *d = match class {
                1 if v != NONE => map.get(v),
                2 if v != NONE => v + tb,
                _ => v,
            };
        }
    }
}
