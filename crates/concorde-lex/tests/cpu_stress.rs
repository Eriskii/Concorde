//! The CPU lexer when threads are slow or the arena is small: it must neither deadlock nor change its output.
//!
//! The bug these tests pin down: a worker that had claimed a file but not yet lexed it, with its arena full, waited
//! ("drain") for its pending files to be placed. A pending file is placed only when every file before it has
//! published its token count, and the claimed file, not lexed yet, is one of those: a thread waiting for itself, or
//! several waiting in a ring (A holds a file that B's pending file needs and B one that A's needs). It needs the arena
//! to fill (2^19 records, megabytes of source whose predecessors are held by slower threads), so it showed up only
//! when threads were descheduled for long, as on a machine with more runnable threads than cores. A worker now lexes
//! such a file into memory of its own and never waits before it has published its count.
//!
//! The CPU lexer on a machine that is much busier than it has cores: several lexes at once (each on a pool of its
//! own) while spinning threads of the default class hog every core. Every lex must finish, in bounded time, with the
//! output a lone lex gives. A lexer thread that is waited for but starved by spinners (the look-back placement, the
//! barriers of the symbol merge and the reader hand-over are all waits on other threads) shows up here as a stall.
//!
//! `cargo test --release -p concorde-lex --test cpu_stress -- --nocapture`

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use concorde_lex::cpu::{CpuLexOutput, CpuLexer};

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        let md = std::fs::symlink_metadata(&p).unwrap();
        if md.is_dir() {
            collect(&p, out);
        } else if md.is_file() && p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

/// core + alloc + std concatenated.
fn corpus() -> (Vec<u8>, Vec<u32>) {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().unwrap();
    let lib = PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library");
    let mut paths = Vec::new();
    for c in ["core", "alloc", "std"] {
        collect(&lib.join(c), &mut paths);
    }
    let mut src = Vec::new();
    let mut file_start = vec![0u32];
    for p in paths {
        src.extend_from_slice(&std::fs::read(p).unwrap());
        file_start.push(src.len() as u32);
    }
    (src, file_start)
}

/// A digest of every array of an output.
fn digest(o: &CpuLexOutput) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |w: u32| h = (h ^ w as u64).wrapping_mul(0x0100_0000_01b3);
    for i in 0..o.token_count() {
        mix(o.kind()[i] as u32);
        mix(o.flags()[i] as u32);
        mix(o.lo()[i]);
        mix(o.hi()[i]);
        mix(o.aux()[i]);
    }
    for i in 0..o.symbol_count() {
        mix(o.sym_lo()[i]);
        mix(o.sym_hi()[i]);
    }
    h
}

/// Runs `f` on a thread and fails the test, instead of hanging it, if it takes longer than `limit`.
fn within<T: Send + 'static>(limit: Duration, what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(f()).ok());
    rx.recv_timeout(limit).unwrap_or_else(|_| panic!("{what}: no result after {limit:?}"))
}

/// A tiny arena makes "no room for the next file" the common case: with the old drain this deadlocked at once, on
/// an idle machine too.
#[test]
fn a_full_arena_neither_deadlocks_nor_changes_the_output() {
    let (src, file_start) = corpus();
    let reference = digest(&CpuLexer::new(4).lex_blocking(&src, &file_start).unwrap());
    for (threads, arena) in [(1usize, 1 << 12), (2, 1 << 12), (8, 1 << 12), (17, 1 << 12), (8, 1 << 15), (16, 64)] {
        let (src, file_start) = (src.clone(), file_start.clone());
        let got = within(Duration::from_secs(120), &format!("{threads} threads, arena of {arena}"), move || {
            digest(&CpuLexer::with_arena_records(threads, arena).lex_blocking(&src, &file_start).unwrap())
        });
        assert_eq!(got, reference, "{threads} threads, arena of {arena} records");
    }
}

#[test]
fn concurrent_lexes_on_an_overloaded_machine_finish_and_agree() {
    let (src, file_start) = corpus();
    let reference = digest(&CpuLexer::new(4).lex_blocking(&src, &file_start).unwrap());
    let cores = std::thread::available_parallelism().map_or(8, |n| n.get());
    let (lexes, rounds) = (4usize, 12usize);

    // Spinning threads of the default class: twice as many as there are cores.
    let stop = AtomicBool::new(false);
    let (tx, rx) = mpsc::channel::<(usize, usize, f64)>();
    std::thread::scope(|s| {
        for _ in 0..cores * 2 {
            s.spawn(|| {
                let mut x = 1u64;
                while !stop.load(Ordering::Relaxed) {
                    x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
                }
            });
        }
        for k in 0..lexes {
            let (tx, src, file_start) = (tx.clone(), &src, &file_start);
            s.spawn(move || {
                let lexer = CpuLexer::new(12);
                for r in 0..rounds {
                    let t = Instant::now();
                    let out = lexer.lex_blocking(src, file_start).unwrap();
                    assert_eq!(digest(&out), reference, "lexer {k}, round {r}");
                    tx.send((k, r, t.elapsed().as_secs_f64() * 1e3)).unwrap();
                }
            });
        }
        drop(tx);
        // Every lex must complete; a stall is reported instead of hanging the test run.
        let (mut done, mut worst) = (0, 0.0f64);
        let deadline = Duration::from_secs(120);
        let started = Instant::now();
        while done < lexes * rounds {
            match rx.recv_timeout(deadline.saturating_sub(started.elapsed()).max(Duration::from_millis(1))) {
                Ok((_, _, ms)) => {
                    done += 1;
                    worst = worst.max(ms);
                }
                Err(_) => {
                    stop.store(true, Ordering::Relaxed);
                    panic!("{done} of {} lexes done after {deadline:?}: the lexer stalls under load", lexes * rounds);
                }
            }
        }
        stop.store(true, Ordering::Relaxed);
        eprintln!(
            "{} lexes ({lexes} at once, {} spinners) in {:.2} s, slowest {worst:.1} ms",
            lexes * rounds,
            cores * 2,
            started.elapsed().as_secs_f64()
        );
    });
}
