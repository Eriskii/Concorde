//! One lex: allocates the output, runs the phases on the pool, and assembles the result.

use std::sync::atomic::Ordering::*;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize};
use std::time::Instant;

use super::merge;
use super::out::{CpuLexOutput, LexTiming, Regions};
use super::place;
use super::pool::Pool;
use super::region::PageRegion;
use super::shared::{Ctx, Owned, RECORD_BYTES, Scratch, Worker};
use crate::lexer::LexLimits;

/// Threads that read files first when the caller has files to read, while the others lex what is ready. Reading is
/// syscall-bound and stops scaling early on the M5 Pro (1077 files took 3.0 to 4.3 ms with 4 to 18 threads), and
/// the time varies from run to run; 8 readers gave the best median of the few settings tried (readers 0, 3, 5, 8:
/// 6.3, 7.8, 6.0 and 5.7 ms for read+lex with the device being created at the same time).
const READERS: usize = 8;

/// Inputs smaller than this skip the prefaulting of the output.
const PREFAULT_MIN_SRC: usize = 1 << 20;

/// Validates the inputs like the GPU lexer does.
pub fn check_input(src_len: usize, file_start: &[u32]) -> Result<(), String> {
    if file_start.is_empty() || file_start.windows(2).any(|w| w[0] > w[1]) {
        return Err("file_start must be non-empty and non-decreasing".into());
    }
    let n_src = *file_start.last().unwrap() as usize;
    if n_src > src_len {
        return Err(format!("file_start ends at {n_src} but src has {src_len} bytes"));
    }
    Ok(())
}

/// The order files are lexed in: big ones first, largest first, then the rest in file order.
fn file_order(file_start: &[u32]) -> Vec<u32> {
    let len = |f: usize| (file_start[f + 1] - file_start[f]) as usize;
    let n = file_start.len() - 1;
    let mut big: Vec<u32> = (0..n as u32).filter(|&f| len(f as usize) + 1 > place::BIG_FILE).collect();
    big.sort_by_key(|&f| std::cmp::Reverse(len(f as usize)));
    big.extend((0..n as u32).filter(|&f| len(f as usize) < place::BIG_FILE));
    big
}

/// Locks, ignoring poisoning (a panicking lex leaves the caches consistent: they only hold memory).
fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records of one worker's scratch arena (for files below `place::BIG_FILE`).
pub const ARENA_RECORDS: usize = 1 << 19;

/// Memory a `CpuLexer` keeps between lexes: scratch mappings (so a second lex starts with warm pages and a lex
/// never maps or unmaps memory while other threads are faulting, which stalls them all), and the spent state of
/// the last lex, freed later instead of on the critical path.
pub struct Cache {
    /// Records of each worker's arena.
    arena_records: usize,
    arenas: std::sync::Mutex<Vec<PageRegion>>,
    big: std::sync::Mutex<Option<PageRegion>>,
    spent: std::sync::Mutex<Vec<Box<dyn std::any::Any + Send>>>,
}

impl Default for Cache {
    fn default() -> Self {
        Cache::with_arena_records(ARENA_RECORDS)
    }
}

impl Cache {
    /// A cache whose arenas hold `arena_records` records (files that do not fit get memory of their own: tests use
    /// tiny arenas to make that path the common one).
    pub fn with_arena_records(arena_records: usize) -> Cache {
        Cache { arena_records, arenas: Default::default(), big: Default::default(), spent: Default::default() }
    }

    /// Maps the per-worker scratch arenas for `threads` workers (a no-op when they exist).
    pub fn prepare(&self, threads: usize) -> Result<(), String> {
        let mut a = lock(&self.arenas);
        while a.len() < threads {
            a.push(PageRegion::new(self.arena_records * RECORD_BYTES)?);
        }
        Ok(())
    }

    /// Frees the state of earlier lexes.
    pub fn reap(&self) {
        lock(&self.spent).clear();
    }
}

/// Lexes the files of `src` described by `file_start` on `pool`. Before a thread lexes file `f` it calls
/// `prepare(f)`, which may fill that file's bytes (reading it from disk) if the caller has not already.
pub fn lex(
    pool: &Pool,
    cache: &Cache,
    src: &[u8],
    file_start: &[u32],
    limits: LexLimits,
    prepare: Option<&(dyn Fn(usize) + Sync)>,
) -> Result<CpuLexOutput, String> {
    let t0 = Instant::now();
    check_input(src.len(), file_start)?;
    let n_files = file_start.len() - 1;
    let n_src = *file_start.last().unwrap() as usize;
    let sym_cap = limits.symbol_table_capacity.next_power_of_two().max(1024);
    let token_cap = limits.token_capacity.max(1);
    let regions = Regions::new(token_cap, sym_cap)?;
    let threads = pool.threads();
    cache.reap();
    cache.prepare(threads)?;
    let arena_guard = lock(&cache.arenas);
    let arenas: Vec<Scratch> =
        arena_guard[..threads].iter().map(|r| Scratch::at(r.as_ptr(), cache.arena_records)).collect();
    // A slot for every big file.
    let order = file_order(file_start);
    let mut big_off = vec![usize::MAX; n_files];
    let mut big_bytes = 0;
    for &f in &order {
        let len = (file_start[f as usize + 1] - file_start[f as usize]) as usize + 1;
        if len > place::BIG_FILE {
            big_off[f as usize] = big_bytes;
            big_bytes += len.next_multiple_of(64) * RECORD_BYTES;
        }
    }
    let mut big_guard = lock(&cache.big);
    if big_guard.as_ref().is_none_or(|r| r.len() < big_bytes) {
        *big_guard = Some(PageRegion::new(big_bytes)?);
    }
    let big_base = big_guard.as_ref().unwrap().as_ptr();
    let cx = Ctx {
        src,
        file_start,
        n_files,
        prepare,
        readers: if prepare.is_some() && threads >= 2 { READERS.min(threads / 2) } else { 0 },
        ready: (0..if prepare.is_some() { n_files } else { 0 }).map(|_| AtomicBool::new(false)).collect(),
        next_read: AtomicUsize::new(0),
        poison: pool.poisoned(),
        read_done: AtomicU64::new(0),
        token_cap,
        sym_cap,
        out: &regions,
        arenas,
        big_base,
        big_off,
        prefault_tokens: if threads > 1 && n_src >= PREFAULT_MIN_SRC { (n_src / 6).min(token_cap) } else { 0 },
        order,
        next_file: AtomicUsize::new(0),
        state: (0..n_files).map(|_| AtomicU64::new(0)).collect(),
        starts: (0..n_files).map(|_| AtomicU32::new(0)).collect(),
        cut_lo: AtomicU32::new(u32::MAX),
        workers: (0..threads).map(|_| Owned::new(Worker::new())).collect(),
        ranked: Owned::new(Vec::new()),
        total_tokens: AtomicU64::new(0),
        t0,
        trace: std::env::var_os("CONCORDE_LEX_TRACE").is_some(),
    };
    let setup_ms = t0.elapsed().as_secs_f64() * 1e3;
    let trace = cx.trace;
    let marks: Vec<std::sync::Mutex<[f64; 6]>> =
        (0..if trace { threads } else { 0 }).map(|_| std::sync::Mutex::new([0.0; 6])).collect();
    let mark = |id: usize, k: usize| {
        if trace {
            marks[id].lock().unwrap()[k] = t0.elapsed().as_secs_f64() * 1e3;
        }
    };
    let lex_done = std::sync::Mutex::new(0.0f64);
    pool.run(&|id| {
        mark(id, 0);
        let w = unsafe { cx.workers[id].get() };
        place::read_files(&cx, id);
        place::prefault(&cx, id, threads);
        place::lex_files(&cx, id, w);
        mark(id, 1);
        pool.barrier();
        mark(id, 2);
        let total = if n_files == 0 { 0 } else { (cx.state[n_files - 1].load(Acquire) & ((1 << 62) - 1)) as usize };
        let cut = cx.cut_lo.load(Relaxed);
        if id == 0 {
            *lex_done.lock().unwrap() = t0.elapsed().as_secs_f64() * 1e3;
            cx.total_tokens.store(total as u64, Relaxed);
        }
        let env = cx.merge_env();
        merge::merge_part(&env, id, cut);
        if id == 0 {
            merge::alloc_ranked(&env);
        }
        pool.barrier();
        mark(id, 3);
        merge::place_ranked(&env, id, cut);
        pool.barrier();
        merge::assign(&env, id);
        pool.barrier();
        mark(id, 4);
        merge::fill_maps(&env, id);
        if id == 0 {
            merge::write_header(&cx, total, cut);
        }
        pool.barrier();
        // SAFETY: the tokens of the ranges this worker placed are its own to rewrite.
        unsafe { merge::remap(&env, cx.aux_ptr(), id) };
        mark(id, 5);
    });
    if trace {
        eprintln!("last file read at {:.3} ms (readers: {})", cx.read_done.load(Relaxed) as f64 / 1e6, cx.readers);
        eprintln!("worker: start, lexed, merged, assigned, filled, remapped (ms from lex start)");
        for (i, m) in marks.iter().enumerate() {
            let m = m.lock().unwrap();
            let w = unsafe { cx.workers[i].get() };
            eprintln!(
                "  w{i:02}: {:.3} {:.3} {:.3} {:.3} {:.3} {:.3}  | files-done {:.3} scattered {:.3} placed {:.3} | {} files, {} keys",
                m[0],
                m[1],
                m[2],
                m[3],
                m[4],
                m[5],
                w.marks[0],
                w.marks[1],
                w.marks[2],
                w.files,
                w.tab.keys.len()
            );
        }
    }
    let lex_ms = *lex_done.lock().unwrap();
    let total_ms = t0.elapsed().as_secs_f64() * 1e3;
    let n = (cx.total_tokens.load(Relaxed) as usize).min(token_cap);
    let mut file_token_start: Vec<u32> = cx.starts.iter().map(|s| s.load(Relaxed).min(n as u32)).collect();
    file_token_start.push(n as u32);
    // Freed on the next lex or when the lexer is dropped, not now.
    let Ctx { workers, ranked, state, starts, order, big_off, arenas, ready, .. } = cx;
    let spent: Box<dyn std::any::Any + Send> = Box::new((workers, ranked, state, starts, order, big_off, ready));
    let _ = arenas;
    lock(&cache.spent).push(spent);
    Ok(CpuLexOutput {
        regions,
        token_capacity: token_cap,
        symbol_table_capacity: sym_cap,
        file_token_start,
        timing: LexTiming { setup_ms, lex_ms: lex_ms - setup_ms, symbols_ms: total_ms - lex_ms, total_ms },
    })
}
