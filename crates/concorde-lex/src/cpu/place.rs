//! Phase 1: every thread takes files from a shared list, lexes each into its private scratch, and copies the
//! tokens into the output at their final position as soon as that is known.
//!
//! A file's first output index is the sum of the token counts of all earlier files. It is resolved without
//! waiting, by the look-back of a decoupled scan: each file publishes its own count when lexed, and a file whose
//! predecessors have all published (or whose prefix is already complete) learns its offset and publishes the
//! inclusive prefix. A thread whose file is not resolvable yet goes on lexing the next one and retries later, so
//! one slow file never idles the others; the cost is that its tokens stay in scratch until placed.
//!
//! Files are handed out largest first (those over `BIG_FILE`), then in file order. The big ones are the only
//! source of imbalance at the end of the run, and having their counts published early lets the small files behind
//! them place at once. A big file's tokens live in a scratch of their own, so they do not pin the small-file arena.
//!
//! **Rule: a thread never waits while it holds a claimed file whose count is not published.** Every wait here
//! (`drain`, the reader hand-over) is for counts of files other threads hold, and a thread that waits with a file
//! claimed but unlexed is a link in a possible cycle (the files placed after it need its count). So a file that finds
//! the arena full is lexed into memory of its own (`Loc::Heap`) instead of waiting for room; `drain` runs only
//! after the thread's last file is lexed and published. `tests/cpu_stress.rs` has the regression tests.

use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering::*;

use super::cls::Src;
use super::file::{Out, lex_file};
use super::merge;
use super::shared::{Ctx, RECORD_BYTES, Scratch, Worker};

const LOCAL: u64 = 1 << 62;
const INCLUSIVE: u64 = 2 << 62;
const VALUE: u64 = (1 << 62) - 1;

/// Files of at least this many bytes are lexed first and keep their tokens in a scratch of their own.
pub const BIG_FILE: usize = 48 << 10;

/// Where a lexed file's tokens wait for placement.
enum Loc {
    /// In the worker's shared arena, at this record offset.
    Arena(usize),
    /// In the file's own scratch slot.
    Own,
    /// In memory of its own, taken because the arena had no room: the records, and the memory (`u32` words, so that
    /// the arrays are aligned).
    Heap(usize, Vec<u32>),
}

struct Pending {
    f: usize,
    n: usize,
    loc: Loc,
    /// Progress of the look-back: files `walk_j..f` have published their counts, summing to `walk_sum`.
    walk_j: usize,
    walk_sum: u64,
}

impl Pending {
    fn scratch(&self, cx: &Ctx, arena: Scratch) -> (Scratch, usize) {
        match &self.loc {
            Loc::Arena(off) => (arena, *off),
            Loc::Own => (cx.big_scratch(self.f, big_records(cx, self.f)), 0),
            Loc::Heap(records, mem) => (Scratch::at(mem.as_ptr() as *mut u8, *records), 0),
        }
    }
}

/// Look-back: the number of tokens before the file of `p`, if every earlier file has published; then publishes the
/// file's inclusive prefix. States only ever move from unpublished to a count to an inclusive prefix, so a walk
/// that got stuck resumes where it stopped.
fn try_place(cx: &Ctx, p: &mut Pending) -> Option<usize> {
    let excl = loop {
        if p.walk_j == 0 {
            break p.walk_sum;
        }
        let s = cx.state[p.walk_j - 1].load(Acquire);
        match s & !VALUE {
            INCLUSIVE => break p.walk_sum + (s & VALUE),
            LOCAL => {
                p.walk_sum += s & VALUE;
                p.walk_j -= 1;
            }
            _ => return None,
        }
    };
    cx.state[p.f].store(INCLUSIVE | (excl + p.n as u64), Release);
    Some(excl as usize)
}

/// Records of the scratch slot of big file `f`.
fn big_records(cx: &Ctx, f: usize) -> usize {
    ((cx.file_start[f + 1] - cx.file_start[f]) as usize + 1).next_multiple_of(64)
}

fn copy_out(cx: &Ctx, w: &mut Worker, sc: Scratch, off: usize, f: usize, n: usize, excl: usize) {
    let cap = cx.token_cap;
    let keep = n.min(cap.saturating_sub(excl));
    if excl <= cap && cap < excl + n {
        // The token at index `cap` is the first that does not fit.
        cx.cut_lo.store(unsafe { *sc.lo().add(off + cap - excl) }, Relaxed);
    }
    // SAFETY: `excl..excl + keep` is this file's range, disjoint from every other file's, inside the capacity.
    unsafe {
        std::ptr::copy_nonoverlapping(sc.kind().add(off), cx.kind_ptr().add(excl), keep);
        std::ptr::copy_nonoverlapping(sc.flags().add(off), cx.flags_ptr().add(excl), keep);
        std::ptr::copy_nonoverlapping(sc.lo().add(off), cx.lo_ptr().add(excl), keep);
        std::ptr::copy_nonoverlapping(sc.hi().add(off), cx.hi_ptr().add(excl), keep);
        std::ptr::copy_nonoverlapping(sc.aux().add(off), cx.aux_ptr().add(excl), keep);
    }
    cx.starts[f].store(excl.min(u32::MAX as usize) as u32, Relaxed);
    w.placed.push((excl as u32, keep as u32));
}

/// Places every pending file that can be placed; returns how many arena records are still in use.
fn place_ready(cx: &Ctx, w: &mut Worker, arena: Scratch, pending: &mut Vec<Pending>) -> usize {
    let mut live = 0;
    let mut i = 0;
    while i < pending.len() {
        match try_place(cx, &mut pending[i]) {
            Some(excl) => {
                let p = pending.swap_remove(i);
                let (sc, off) = p.scratch(cx, arena);
                copy_out(cx, w, sc, off, p.f, p.n, excl);
            }
            None => {
                if let Loc::Arena(off) = pending[i].loc {
                    live = live.max(off + pending[i].n);
                }
                i += 1;
            }
        }
    }
    live
}

/// Waits until everything pending is placed.
fn drain(cx: &Ctx, w: &mut Worker, arena: Scratch, pending: &mut Vec<Pending>) {
    let mut spins = 0u32;
    let started = std::time::Instant::now();
    while !pending.is_empty() {
        place_ready(cx, w, arena, pending);
        if pending.is_empty() {
            return;
        }
        spin_wait(cx, &mut spins);
        if spins.is_multiple_of(1024) && started.elapsed() > STUCK {
            panic!("{}", stuck_report(cx, pending));
        }
    }
}

/// A wait for other threads that lasts this long is a bug (a lex takes milliseconds, and a machine would have to be
/// unusable for a minute for a starved thread to hold it up): the wait panics and says what it is waiting for.
const STUCK: std::time::Duration = std::time::Duration::from_secs(60);

/// What a stuck `drain` is waiting for: per pending file, the earlier file whose count is not published.
fn stuck_report(cx: &Ctx, pending: &[Pending]) -> String {
    let claimed = cx.next_file.load(Relaxed).min(cx.n_files);
    let mut s = format!("lexer stuck in drain: {claimed} of {} files claimed; waiting for:", cx.n_files);
    for p in pending.iter().take(8) {
        let j = p.walk_j.saturating_sub(1);
        let st = cx.state.get(j).map_or(0, |a| a.load(Acquire));
        let state = match st & !VALUE {
            INCLUSIVE => "inclusive",
            LOCAL => "published",
            _ => "unpublished",
        };
        s += &format!(" [file {} ({} tokens) needs file {j}: {state}]", p.f, p.n);
    }
    s
}

/// One step of a wait for another thread (`concorde_cpu::spin_or_yield`: pauses, yields, then short sleeps; a long wait
/// raises the class of the waiting threads, see there); panics if another thread panicked.
fn spin_wait(cx: &Ctx, spins: &mut u32) {
    if *spins % 64 == 63 && cx.poison.load(Relaxed) {
        panic!("a lexer thread panicked");
    }
    concorde_cpu::spin_or_yield(spins);
}

/// Reader threads (`id < cx.readers`): prepare every file, in lexing order, and publish it as ready. Threads that
/// are not readers have nothing to do here.
pub fn read_files(cx: &Ctx, id: usize) {
    let (Some(prepare), true) = (cx.prepare, id < cx.readers) else { return };
    loop {
        let i = cx.next_read.fetch_add(1, Relaxed);
        if i >= cx.n_files {
            return;
        }
        let f = cx.order[i] as usize;
        prepare(f);
        cx.ready[f].store(true, Release);
        if cx.trace {
            cx.read_done.fetch_max((cx.t0.elapsed().as_nanos() as u64).max(1), Relaxed);
        }
    }
}

/// Faults in the first `prefault_tokens` entries of the token arrays before lexing starts, so the page faults of the
/// copy-outs (which contend in the kernel when all threads take them at once) are mostly gone. One task per
/// array, in separate mappings, run by the first few threads; the others start lexing at once. Each page is
/// touched with an atomic `fetch_or(0)`, a write that cannot change data another thread already stored there.
pub fn prefault(cx: &Ctx, id: usize, threads: usize) {
    let tokens = cx.prefault_tokens;
    if tokens == 0 {
        return;
    }
    let page = super::region::page_size();
    let touch = |r: &super::region::PageRegion, bytes: usize| {
        let mut o = 0;
        while o < bytes.min(r.len()) {
            // SAFETY: inside the mapping; `AtomicU8` has the layout of `u8`.
            unsafe { AtomicU8::from_ptr(r.as_ptr().add(o)) }.fetch_or(0, Relaxed);
            o += page;
        }
    };
    // The tasks go to the threads after the readers (which are busy reading), wrapping around.
    let me = (id + threads - cx.readers) % threads;
    for task in (me..4).step_by(threads) {
        match task {
            0 => touch(&cx.out.lo, tokens * 4),
            1 => touch(&cx.out.hi, tokens * 4),
            2 => touch(&cx.out.aux, tokens * 4),
            _ => {
                touch(&cx.out.kind, tokens);
                touch(&cx.out.flags, tokens);
            }
        }
    }
}

/// The lexing loop of one worker: lexes and places files until none are left, buckets its symbols by merge
/// partitioned for the merge, and waits until its tokens are all placed.
pub fn lex_files(cx: &Ctx, id: usize, w: &mut Worker) {
    w.tab.init();
    let arena = cx.arena(id);
    let mut pending: Vec<Pending> = Vec::new();
    let mut top = 0;
    loop {
        let i = cx.next_file.fetch_add(1, Relaxed);
        if i >= cx.n_files {
            break;
        }
        let f = cx.order[i] as usize;
        match cx.prepare {
            Some(prepare) if cx.readers == 0 => prepare(f),
            Some(_) => {
                let mut spins = 0u32;
                let started = std::time::Instant::now();
                while !cx.ready[f].load(Acquire) {
                    spin_wait(cx, &mut spins);
                    if spins.is_multiple_of(1024) && started.elapsed() > STUCK {
                        panic!("lexer stuck: file {f} was claimed but never read (readers: {})", cx.readers);
                    }
                }
            }
            None => {}
        }
        let (a, fe) = (cx.file_start[f] as usize, cx.file_start[f + 1] as usize);
        let need = fe - a + 1;
        let big = cx.big_off[f] != usize::MAX;
        // Where the tokens wait. A file this thread has claimed must be lexed, and its count published, before this
        // thread waits for anything: the files placed after it (the big ones this thread may still hold, whose
        // places depend on every file before them) cannot be placed until it is published, so waiting for room in
        // the arena here ("drain") deadlocks a thread with itself, or two threads with each other, as soon as the
        // arena is full while others are slow (an oversubscribed machine). Without room the file gets memory of its own.
        let (sc, base, mut loc) = if big {
            (cx.big_scratch(f, big_records(cx, f)), 0, Loc::Own)
        } else if top + need <= arena.records {
            (arena, top, Loc::Arena(top))
        } else {
            let records = need.next_multiple_of(64);
            let mem = vec![0u32; (records * RECORD_BYTES).div_ceil(4)];
            (Scratch::at(mem.as_ptr() as *mut u8, records), 0, Loc::Heap(records, mem))
        };
        // SAFETY: `base + need <= records`, and a file has at most one token per byte.
        let mut out = unsafe {
            Out {
                kind: sc.kind().add(base),
                flags: sc.flags().add(base),
                lo: sc.lo().add(base),
                hi: sc.hi().add(base),
                aux: sc.aux().add(base),
                n: 0,
            }
        };
        lex_file(Src { b: cx.src, fe }, a, &mut out, &mut w.tab);
        w.files += 1;
        let n = out.n;
        cx.state[f].store(LOCAL | n as u64, Release);
        if let Loc::Arena(_) = loc {
            top += n;
        }
        pending.push(Pending { f, n, loc: std::mem::replace(&mut loc, Loc::Own), walk_j: f, walk_sum: 0 });
        if place_ready(cx, w, arena, &mut pending) == 0 {
            top = 0;
        }
    }
    if cx.trace {
        w.marks[0] = cx.t0.elapsed().as_secs_f64() * 1e3;
    }
    merge::scatter(w, cx.workers.len());
    if cx.trace {
        w.marks[1] = cx.t0.elapsed().as_secs_f64() * 1e3;
    }
    drain(cx, w, arena, &mut pending);
    if cx.trace {
        w.marks[2] = cx.t0.elapsed().as_secs_f64() * 1e3;
    }
}
