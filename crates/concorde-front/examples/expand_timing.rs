//! The front's item-position expansion alone, on the CPU (no Metal context): the load, the adapter, the expander's
//! start and its rounds on the whole std graph, each round's breakdown, in a fresh process. For measuring the
//! expansion without the GPU stages around it (`front_timing` times the whole front).
//! `cargo run --release -p concorde-front --example expand_timing [-- --runs N]` (`--runs`: fresh processes, medians;
//! `CONCORDE_TRACE=<file>` with one run writes the timeline, for `concorde-driver/tools/timeline.py`).

use concorde_expand::syntax_glue::Syn;
use concorde_front::adapt::{self, CrateMap};
use concorde_load::{LoadOptions, Loader};
use std::time::Instant;

/// The driver's allocator (large blocks grown in place, adopted loader columns), so the stages behave as in a build.
#[global_allocator]
static ALLOC: concorde_cpu::mem::Counting = concorde_cpu::mem::Counting;

fn library() -> std::path::PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    std::path::PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// One measurement; prints `RESULT key=value ...`.
fn once(lib: std::path::PathBuf) {
    use concorde_cpu::trace;
    trace::mark("main");
    trace::start_sampler();
    let syn_thread = std::thread::spawn(Syn::shared);
    let span = trace::span("front");
    let t = Instant::now();
    let sp = trace::span("front: load");
    let loader = Loader::new(0).expect("loader");
    let mut ld = loader.load(LoadOptions::new(&lib)).expect("load");
    let load = ms(t);
    drop(sp);
    let t = Instant::now();
    let sp = trace::span("front: adapt");
    let map = CrateMap::new(&ld);
    let mut ex = adapt::expander(&mut ld, &map);
    let adapt = ms(t);
    drop(sp);
    let mut syn = syn_thread.join().unwrap().expect("parser");
    // As `run` does once the device is up (`CONCORDE_POOL_QOS=utility` leaves them).
    if std::env::var_os("CONCORDE_POOL_QOS").is_none_or(|v| v != "utility") {
        concorde_cpu::shared_pool().set_qos_others(concorde_cpu::Qos::UserInitiated);
        syn.set_qos(concorde_cpu::Qos::UserInitiated);
    }
    // As `run` does (`CONCORDE_FRONT_ROOM=0` leaves it out).
    let room = std::env::var_os("CONCORDE_FRONT_ROOM")
        .is_none_or(|v| v != "0")
        .then(|| adapt::room(&mut ex, ld.n_tokens / 2, ld.n_nodes * 7 / 10));
    let t = Instant::now();
    let sp = trace::span("front: expander start");
    ex.start();
    let start = ms(t);
    drop(sp);
    let t = Instant::now();
    let sp = trace::span("front: item expansion round 0");
    // As `run` does (`CONCORDE_FRONT_PREFAULT_PARSE=0` leaves it out).
    if std::env::var_os("CONCORDE_FRONT_PREFAULT_PARSE").is_none_or(|v| v != "0") {
        let tokens = ld.n_tokens * 2 / 5;
        drop(std::thread::spawn(syn.prefault_job(tokens, tokens / 250, 1)));
    }
    if let Some(r) = room {
        r.join();
    }
    ex.round(&mut syn).expect("round 0");
    let round0 = ms(t);
    drop(sp);
    let t = Instant::now();
    let sp = trace::span("front: item expansion rounds 1..");
    let rounds = ex.run(&mut syn, 199).expect("rounds");
    let rest = ms(t);
    drop(sp);
    let t = Instant::now();
    ex.expand_header_types(&mut syn, 8).expect("header types");
    let types = ms(t);
    drop(span);
    let r = &ex.stats[0];
    // A digest of what the rounds made (the token kinds and symbols, the arena's kinds and payloads), to check that a
    // change leaves it the same (as a number below 2^50, which the medians below read like any other).
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| h = (h ^ v).wrapping_mul(0x100_0000_01b3);
    ex.toks.kind.iter().for_each(|&k| mix(k as u64));
    ex.toks.aux.iter().for_each(|&a| mix(a as u64));
    ex.arena.head.iter().for_each(|&x| mix(x as u64));
    ex.arena.payload.iter().for_each(|&x| mix(x as u64));
    let digest = h >> 14;
    println!(
        "RESULT load={load:.2} adapt={adapt:.2} start={start:.2} round0={round0:.2} rest={rest:.2} types={types:.2} \
         rules={:.2} builtin={:.2} derive={:.2} parse={:.2} scan={:.2} rounds={} expansions={} tokens={} nodes={} \
         digest={digest}",
        r.rules_ms,
        r.builtin_ms,
        r.derive_ms,
        r.parse_ms,
        r.scan_ms,
        rounds + 1,
        ex.expansions.len(),
        ex.toks.len(),
        ex.arena.len()
    );
    trace::finish();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let lib = library();
    if args.iter().any(|a| a == "--once") {
        once(lib);
        return;
    }
    let runs: usize = args.iter().position(|a| a == "--runs").and_then(|i| args.get(i + 1)?.parse().ok()).unwrap_or(1);
    let exe = std::env::current_exe().unwrap();
    let mut all: Vec<Vec<(String, f64)>> = vec![];
    for _ in 0..runs {
        let out = std::process::Command::new(&exe).arg("--once").output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        let line = text.lines().find(|l| l.starts_with("RESULT")).unwrap_or_else(|| {
            panic!("no RESULT line: {}", String::from_utf8_lossy(&out.stderr));
        });
        if runs == 1 {
            println!("{line}");
        }
        all.push(
            line.split_whitespace()
                .skip(1)
                .filter_map(|kv| kv.split_once('=').and_then(|(k, v)| Some((k.to_string(), v.parse().ok()?))))
                .collect(),
        );
    }
    if runs > 1 {
        let mut line = format!("medians of {runs}:");
        for (k, (name, _)) in all[0].iter().enumerate() {
            let mut v: Vec<f64> = all.iter().map(|r| r[k].1).collect();
            v.sort_by(f64::total_cmp);
            line += &format!(" {name}={:.2}", v[v.len() / 2]);
        }
        println!("{line}");
    }
}
