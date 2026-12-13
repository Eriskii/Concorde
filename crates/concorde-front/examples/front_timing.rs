//! Runs the whole front half on the std graph in a fresh process and prints the per-stage wall time since process
//! start, ending with the CPU solver's world. The Metal device is created by the boot constructor while the loader
//! runs.
//!
//! `cargo run --release -p concorde-front --example front_timing -- [--lazy] [--library DIR] [--bodies [--defer]]
//! [--digest] [--repeat N] [--unresolved N] [--diags]`
//!
//! - `--lazy` leaves `core_arch` and `core_simd` out (for comparisons only);
//! - `--defer` makes every body's paths after the front (`Options::defer_body_paths`);
//! - `--digest` prints a hash of every output the later stages read, to check that a change leaves them identical;
//! - `--repeat N` runs the front N times and counts the distinct digests (gates.sh's determinism line);
//! - `--unresolved N` lists the N most common texts of the header paths left unresolved;
//! - `--diags` prints every diagnostic of the expander (else the first five).
//!
//! With `CONCORDE_FRONT_TRACE` it also prints every item round's stats, with `CONCORDE_TY_FUEL_STATS=1` the loop
//! maxima of the type stage's kernels, the most steps one thread of each kernel took, and the steps each command
//! buffer took from its pool (`concorde_ty::fuel::report`).

use concorde_front::{Options, run};
use concorde_resolve::consts::{slot, st};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::World as SWorld;
use std::time::Instant;

concorde_gpu::boot_at_start!(concorde_front::specs);

fn library() -> std::path::PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    std::path::PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

fn main() {
    concorde_gpu::boot::main_entered();
    let args: Vec<String> = std::env::args().collect();
    let lib = args.iter().position(|a| a == "--library").map(|i| args[i + 1].clone().into()).unwrap_or_else(library);
    // The sysroot lookup above is not part of the measurement (a driver knows its library path).
    let t0 = Instant::now();
    let mut o = Options::new(lib);
    o.lazy = args.iter().any(|a| a == "--lazy");
    o.bodies = args.iter().any(|a| a == "--bodies");
    o.defer_body_paths = args.iter().any(|a| a == "--defer");
    // `--repeat N`: the front N times in this process first, each run's digest printed with its number and the
    // distinct digests counted at the end (a nondeterministic stage shows as a second digest).
    let repeat = args.iter().position(|a| a == "--repeat").and_then(|i| args.get(i + 1)?.parse::<usize>().ok());
    if let Some(n) = repeat {
        let mut seen: Vec<Vec<String>> = vec![];
        for i in 0..n {
            let t = Instant::now();
            let f = run(&o, t).unwrap_or_else(|e| panic!("front failed: {e}"));
            let mut d = f.digest();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let w = f.into_world().unwrap();
            if let Some(b) = w.body_paths().unwrap_or_else(|e| panic!("body paths failed: {e}")) {
                d.push(concorde_front::digest::body_paths_line(&b));
            }
            let k = seen.iter().position(|x| *x == d).unwrap_or_else(|| {
                seen.push(d.clone());
                seen.len() - 1
            });
            println!("repeat {i}: {ms:.1} ms, digest #{k}");
            if k > 0 && seen.len() == k + 1 {
                for (a, b) in seen[0].iter().zip(&d) {
                    if a != b {
                        println!("  #0 {a}\n  #{k} {b}");
                    }
                }
            }
        }
        println!("repeat: {n} runs, {} distinct digests", seen.len());
        return;
    }
    let f = run(&o, t0).unwrap_or_else(|e| panic!("front failed: {e}"));
    println!("{}", f.timings.report());
    let r = &f.resolved;
    println!(
        "nodes {} (loaded {}, dead subtrees dropped {}), expansions {} in {} rounds, unresolved calls {}, diags {}, cfg_attr {:?}",
        f.merged.n,
        f.ld.n_nodes,
        f.merged.n_dead_dropped,
        f.ex.expansions.len(),
        f.rounds,
        f.unresolved_calls,
        f.diags.len(),
        f.cfg_attr
    );
    println!(
        "defs {} imports {} paths {} unresolved-imports {} ambiguous {} duplicates {} overflow {}",
        r.n(slot::DEFS),
        r.n(slot::IMPORTS),
        r.n(slot::PATHS),
        r.status.as_slice()[st::UNRESOLVED],
        r.status.as_slice()[st::AMBIGUOUS],
        r.status.as_slice()[st::DUPLICATES],
        r.status.as_slice()[st::OVERFLOW]
    );
    {
        // Header paths left unresolved (not counting type-relative remainders), and those of bodies no record replaced;
        // `--unresolved N` lists the N most common texts.
        use concorde_resolve::consts::pf;
        let st = &f.staged;
        let text = |nd: u32| {
            let (a, b) = (st.tok_lo.as_slice()[nd as usize] as usize, st.tok_hi.as_slice()[nd as usize] as usize);
            (a..b.min(a + 24))
                .map(|i| String::from_utf8_lossy(f.ex.src.text(f.ex.toks.lo[i], f.ex.toks.hi[i])))
                .collect()
        };
        let bad: Vec<(u32, u32)> =
            r.paths().into_iter().filter(|p| p.2 & (pf::UNRESOLVED | pf::IN_BODY) != 0).map(|p| (p.0, p.2)).collect();
        let in_body = bad.iter().filter(|p| p.1 & pf::IN_BODY != 0).count();
        println!("header paths unresolved: {} ({in_body} in bodies without a record)", bad.len());
        if let Some(top) = args.iter().position(|a| a == "--unresolved").and_then(|i| args.get(i + 1)?.parse().ok()) {
            let mut hist: std::collections::HashMap<String, usize> = Default::default();
            for &(nd, _) in &bad {
                *hist.entry(text(nd)).or_default() += 1;
            }
            let mut v: Vec<(String, usize)> = hist.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            for (t, c) in v.iter().take(top) {
                println!("  unresolved {c:>5} {t}");
            }
        }
    }
    if concorde_cpu::trace::front("") {
        for r in &f.ex.stats {
            println!("round {r:?}");
        }
    }
    println!(
        "tokens {} (loaded {}), src base {} ext {}, arena {} (loaded {})",
        f.ex.toks.len(),
        f.ld.n_tokens,
        f.ex.src.base.len(),
        f.ex.src.ext.len(),
        f.ex.arena.len(),
        f.ld.n_nodes
    );
    println!(
        "resolve counts (limit at 1x nodes): items {} paths {} defs {} conts {} imports {} entries {} of {} nodes",
        r.n(slot::ITEMS),
        r.n(slot::PATHS),
        r.n(slot::DEFS),
        r.n(slot::CONTS),
        r.n(slot::IMPORTS),
        r.n(slot::ENTRIES),
        f.merged.n
    );
    println!("scratch after collect: {:?}", f.ctx.scratch_stats());
    println!("resolve stats: {:?}", f.resolved.stats);
    println!("collect stats: {:?}", f.lowered.stats);
    let kinds = |k: concorde_load::output::FileKind| f.ld.files.iter().filter(|x| x.kind == k).count();
    use concorde_load::output::FileKind::*;
    println!(
        "files loaded: {} roots, {} modules, {} includes; emitted {} (mod files linked {})",
        kinds(Root),
        kinds(Module),
        kinds(Include),
        f.merged.files.len(),
        f.merged.mod_files.len()
    );
    if args.iter().any(|a| a == "--digest") {
        let td = Instant::now();
        let d = f.digest();
        let td = td.elapsed().as_secs_f64() * 1e3;
        d.iter().for_each(|l| println!("{l}"));
        eprintln!("[digest] {td:.2} ms");
    }
    if concorde_ty::FuelOpts::from_env().stats {
        // `CONCORDE_TY_FUEL_STATS=1`: the most steps one thread took in each loop and in each kernel of the type
        // stage, and each command buffer's pool (its worst case is in `collect stats`, `bound_ms`).
        println!(
            "fuel: site, class, most steps, budget, margin\n{}",
            concorde_ty::fuel::report(f.lowered.interner.fuel.as_slice())
        );
    }
    let front_ms = f.timings.total;
    // The solver's world: the harness `Corpus` (buffers moved), the decoded defs, the tables.
    let w = f.into_world().unwrap();
    if let Some(b) = w.body_paths().unwrap_or_else(|e| panic!("body paths failed: {e}")) {
        // `--defer`: every body's paths after the front (`World::body_paths`).
        if args.iter().any(|a| a == "--digest") {
            println!("{}", concorde_front::digest::body_paths_line(&b));
        }
    }
    let t = Instant::now();
    let d = Dump::new(&w.corpus, &w.resolved, &w.lowered, Default::default());
    let decode_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let sw = SWorld::build(&d);
    let build_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "solver world: corpus {:.1} + defs {:.1} + tables {:.1} ms ({} impls, {} defs); everything {:.1} ms since process start \
         (front half {:.1})",
        w.compat_ms,
        decode_ms,
        build_ms,
        sw.impls.len(),
        sw.defs.len(),
        t0.elapsed().as_secs_f64() * 1e3,
        front_ms
    );
    // `--diags`: every diagnostic with the source position of its node.
    let all = args.iter().any(|a| a == "--diags");
    for dg in w.ex.diags.iter().take(if all { usize::MAX } else { 5 }) {
        let at = w.ex.arena.tok_lo.get(dg.node as usize).and_then(|&t| w.ex.locate(t as usize));
        let at = at.map_or(String::new(), |(p, l, c)| format!(" at {}:{l}:{c}", p.display()));
        println!("diag node {}{at}: {}", dg.node, dg.msg);
    }
}
