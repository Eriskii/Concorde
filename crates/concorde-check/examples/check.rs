//! Runs the T4 prototype: the std world through the front half (GPU, once), the bodies the oracle's `typeck` dump
//! selects, the checker on 1 and N threads, and the comparison with the oracle.
//!
//! `cargo run --release -p concorde-check --example check -- [--max-nodes N] [--limit N] [--threads N] [--oracle DIR]`

use concorde_check::{compare::Report, exec, oracle, prep};
use concorde_front::{Options, run};
use std::collections::HashSet;
use std::time::Instant;

fn arg(name: &str, default: usize) -> usize {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| {
        if !i.location().is_some_and(|l| l.file().ends_with("print.rs")) {
            prev(i);
            eprintln!("{}", std::backtrace::Backtrace::force_capture());
        }
    }));
    let h = std::thread::Builder::new().stack_size(512 << 20).spawn(real_main).unwrap();
    h.join().unwrap();
}

fn real_main() {
    let args: Vec<String> = std::env::args().collect();
    let max_nodes = arg("--max-nodes", 60);
    let limit = arg("--limit", 300);
    let threads = arg("--threads", 16);
    let dir = args
        .iter()
        .position(|x| x == "--oracle")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .or_else(|| std::env::var("CONCORDE_CHECK_ORACLE").ok())
        .expect("pass --oracle NAME=DIR or set CONCORDE_CHECK_ORACLE to a concorde-oracle dump directory");
    let t0 = Instant::now();
    let sysroot =
        String::from_utf8(std::process::Command::new("rustc").args(["--print", "sysroot"]).output().unwrap().stdout)
            .unwrap();
    let sysroot = sysroot.trim().to_string();
    let library = format!("{sysroot}/lib/rustlib/src/rust/library");
    let strip = format!("{sysroot}/lib/rustlib/src/rust/");
    // Oracle dumps: `--oracle NAME=DIR` (repeatable); `--prog FILE` loads that file as the user crate.
    let mut dumps: Vec<(String, String)> = vec![];
    for (i, a) in args.iter().enumerate() {
        if a == "--oracle" {
            let (n, d) = args[i + 1].split_once('=').expect("--oracle NAME=DIR");
            dumps.push((n.to_string(), d.to_string()));
        }
    }
    if dumps.is_empty() {
        dumps.push(("core".into(), dir.clone()));
    }
    let prog = args.iter().position(|x| x == "--prog").map(|i| args[i + 1].clone());
    let mut typeck = String::new();
    let mut items = vec![];
    let mut strips = vec![strip.clone()];
    if let Some(p) = &prog {
        let d = std::path::Path::new(p).parent().unwrap().to_string_lossy().to_string();
        strips.push(format!("{d}/"));
    }
    for (n, d) in &dumps {
        typeck += &std::fs::read_to_string(format!("{d}/typeck.txt")).expect("typeck.txt");
        let it = std::fs::read_to_string(format!("{d}/items.txt"))
            .expect("items.txt")
            .replace("library/core/src/../../", "library/");
        let st =
            if prog.is_some() && n != "core" && n != "alloc" && n != "std" { strips[1].clone() } else { strip.clone() };
        items.push((n.as_str(), it, st));
    }
    let items: Vec<(&str, String, String)> = items.into_iter().map(|(n, i, s)| (n, i, s)).collect();
    let mut sel = oracle::select(&typeck, max_nodes);
    sel.retain(|x| !x.0.starts_with("core::core_arch::") && !x.0.starts_with("core::simd::"));
    sel.sort();
    if let Some(i) = args.iter().position(|x| x == "--only") {
        let pat = args[i + 1].clone();
        sel.retain(|x| x.0.contains(&pat));
    }
    // Spread the selection over the whole crate.
    let step = (sel.len() / limit.max(1)).max(1);
    let want: Vec<String> = sel.iter().step_by(step).take(limit).map(|x| x.0.clone()).collect();
    eprintln!("[check] oracle: {} candidate bodies, {} wanted ({:?})", sel.len(), want.len(), t0.elapsed());

    let mut opts = Options::new(&library);
    opts.lazy = false;
    // Body paths from the front's GPU body resolver (`--no-bodies`: the old CPU walk and query sets).
    opts.bodies = !args.iter().any(|a| a == "--no-bodies");
    if let Some(p) = &prog {
        let abs = std::fs::canonicalize(p).unwrap();
        let name = abs.file_stem().unwrap().to_string_lossy().to_string();
        opts.user = Some(concorde_load::UserCrate {
            name,
            root: abs,
            edition: 2024,
            debug: true,
            features: vec![],
            cfgs: vec![],
        });
    }
    let front = run(&opts, Instant::now()).expect("front");
    eprintln!("[check] front: {}", front.timings.report());
    let mut world = front.into_world().expect("world");
    let mut p = prep::prepare(&mut world, &items, &strips, &want).expect("prepare");
    drop(world);
    eprintln!("[check] prep: {:?} ({:?})", p.stats, t0.elapsed());
    let wanted: HashSet<String> = p.body_paths.iter().cloned().collect();
    let ob = oracle::parse(&typeck, &wanted);
    drop(typeck);

    let mut cpu_runs = vec![];
    for threads in [1, threads] {
        let r = exec::run(&p.facts, &p.sworld, &p.tcx, &p.bodies, threads, 4000, arg("--bodies-per-chunk", 64));
        let nodes: usize = p.bodies.iter().map(|b| b.len()).sum();
        eprintln!(
            "[check] {threads} threads: {:.1} ms wall ({:.1} ms solver setup summed), {} bodies, {:.0} bodies/s, {:.0} nodes/s",
            r.wall_ms,
            r.setup_ms,
            p.bodies.len(),
            p.bodies.len() as f64 / (r.wall_ms / 1e3),
            nodes as f64 / (r.wall_ms / 1e3)
        );
        if concorde_check::gpu::t3probe::enabled() {
            let lang = concorde_check::cx::Lang::new(&p.facts);
            let log = concorde_check::gpu::t3probe::take();
            eprint!("[check] {threads} threads\n{}", concorde_check::gpu::t3probe::report(&log, lang.deref_target));
        }
        if concorde_check::gpu::prof::enabled() {
            let pr = concorde_check::gpu::prof::take();
            eprintln!("[check] {threads} threads {}", pr.report());
            eprintln!(
                "[check] {}",
                pr.goal_report(25, &|d| p.facts.paths.get(d as usize).cloned().unwrap_or_default())
            );
        }
        if threads != 1 || arg("--threads", 16) == 1 {
            report(&p, &r, &ob);
        }
        cpu_runs.push((threads, r.results));
    }
    // History independence: which chunks a worker's solver saw before must not change any result.
    if args.iter().any(|x| x == "--sweep") {
        for t in [2, 3, 5, 6, 7, 9, 12, 16, 17, 31] {
            let r = exec::run(&p.facts, &p.sworld, &p.tcx, &p.bodies, t, 4000, 64);
            let d = concorde_check::gpu::run::diff(&cpu_runs[0].1, &r.results);
            eprintln!(
                "[sweep] {t} threads vs 1: {} bodies differ {:?}",
                d.len(),
                d.iter().take(3).map(|&i| &p.body_paths[i]).collect::<Vec<_>>()
            );
        }
    }
    // Body independence (docs/TYPES.md, "The GPU-resident round"): every body checked as a chunk of its own must give
    // the results of the 64-body chunks.
    if args.iter().any(|x| x == "--per-body") {
        let r = exec::run(&p.facts, &p.sworld, &p.tcx, &p.bodies, threads, 4000, 1);
        let base = &cpu_runs[cpu_runs.len() - 1].1;
        let d = concorde_check::gpu::run::diff(base, &r.results);
        eprintln!(
            "[per-body] {threads} threads, one body per chunk vs 64: {} bodies differ ({:.1} ms)",
            d.len(),
            r.wall_ms
        );
        for &i in d.iter().take(5) {
            eprintln!("  differs: {}\n    chunked  {:?}\n    per body {:?}", p.body_paths[i], base[i], r.results[i]);
        }
    }
    if args.iter().any(|x| x == "--twin") {
        gpu_twin(&p, &cpu_runs);
    }
    if args.iter().any(|x| x == "--lockstep") {
        lockstep(&p);
    }
    if args.iter().any(|x| x == "--gpu") {
        gpu_metal(&p, &cpu_runs[0].1);
    }
    if args.iter().any(|x| x == "--envs") {
        envs_ahead(&mut p, &cpu_runs);
    }
    p.stats.ms.clear();
}

fn report(p: &prep::Prepared, r: &exec::Run, ob: &std::collections::HashMap<String, oracle::OBody>) {
    let mut rep = Report::default();
    if std::env::args().any(|x| x == "--dump") {
        for (i, b) in p.bodies.iter().enumerate() {
            let r = &r.results[i];
            println!("--- {} unsupported={:?}", p.body_paths[i], r.unsupported);
            let o = ob.get(&p.body_paths[i]);
            for (n, t) in &r.tys {
                if !concorde_check::compare::comparable(b, *n) {
                    continue;
                }
                let key = p.file_of.key(b.span[*n as usize]).unwrap_or_default();
                let theirs: Vec<String> = o
                    .and_then(|o| o.recs.get(&key))
                    .map(|v| v.iter().map(|x| x.ty.clone()).collect())
                    .unwrap_or_default();
                let flag = if theirs.contains(t) { "ok " } else { "BAD" };
                println!(
                    "  {flag} {:<16} {key} ours `{t}` theirs {:?}",
                    concorde_check::ast::k::kind_name(b.kind[*n as usize]),
                    theirs
                );
            }
        }
    }
    for (i, b) in p.bodies.iter().enumerate() {
        if let Some(o) = ob.get(&p.body_paths[i]) {
            rep.body(&p.body_paths[i], b, &p.file_of, &r.results[i], o);
        }
    }
    println!("{}", rep.print());
    for (c, ex) in &rep.examples {
        println!("== {c}");
        for e in ex {
            println!("   {e}");
        }
    }
    for e in &rep.callee_examples {
        println!("callee: {e}");
    }
    println!("bodies that panicked the solver even alone: {}", r.panics);
    let s = &r.stats;
    println!(
        "waves: {} chunks; rounds max {} (total with fallback {}); unify steps {}, passes {}, max chain {}, max pass {}; solver calls {}; budget overflow {}",
        r.chunk_stats.len(),
        s.rounds,
        s.rounds_total,
        s.unify_steps,
        s.unify_passes,
        s.max_chain,
        s.max_pass_len,
        s.solver_calls,
        s.budget_overflow
    );
    println!("pending per round (max over chunks): {:?}", &s.pending_per_round[..s.pending_per_round.len().min(40)]);
    println!(
        "items created: {} | stuck: {}",
        concorde_check::stats::WaveStats::kinds(&s.created),
        concorde_check::stats::WaveStats::kinds(&s.stuck)
    );
    println!(
        "per chunk maxima: unify steps {} | unify passes {} | solver calls {} | pending {} | nodes {}",
        r.chunk_stats.iter().map(|c| c.unify_steps).max().unwrap_or(0),
        r.chunk_stats.iter().map(|c| c.unify_passes).max().unwrap_or(0),
        r.chunk_stats.iter().map(|c| c.solver_calls).max().unwrap_or(0),
        r.chunk_stats.iter().map(|c| c.max_pending).max().unwrap_or(0),
        r.chunk_stats.iter().map(|c| c.nodes).max().unwrap_or(0)
    );
    let mut dist = std::collections::BTreeMap::new();
    for c in &r.chunk_stats {
        *dist.entry(c.rounds).or_insert(0) += 1;
    }
    println!("round-count distribution over chunks (rounds before fallback -> chunks): {dist:?}");
}

/// The hybrid checker with the kernels' CPU twin, against `exec::run` on the same thread count.
fn gpu_twin(p: &prep::Prepared, cpu_runs: &[(usize, Vec<concorde_check::result::BodyResult>)]) {
    use concorde_check::gpu::{driver::Twin, flat::Statics, run};
    let lang = concorde_check::cx::Lang::new(&p.facts);
    let st = Statics::new(&p.facts, &p.sworld, &lang);
    let e = run::Env { f: &p.facts, w: &p.sworld, tcx: &p.tcx, lang: &lang, st: &st, bodies: &p.bodies };
    if cpu_runs.len() == 2 {
        let d = run::diff(&cpu_runs[0].1, &cpu_runs[1].1);
        eprintln!("[twin] exec::run on 1 vs {} threads: {} bodies differ", cpu_runs[1].0, d.len());
        for &i in d.iter().take(3) {
            eprintln!("  differs: {}", p.body_paths[i]);
        }
    }
    for (threads, cpu) in cpu_runs {
        let (r, rec) = run::run(&e, *threads, 4000, 64, &|| Twin);
        let d = run::diff(cpu, &r.results);
        eprintln!(
            "[twin] {threads} threads: {:.1} ms wall, {} bodies differ from exec::run, {} panics\n  {}",
            r.wall_ms,
            d.len(),
            r.panics,
            rec.report()
        );
        for &i in d.iter().take(5) {
            eprintln!("  differs: {}\n    cpu  {:?}\n    twin {:?}", p.body_paths[i], cpu[i], r.results[i]);
        }
    }
}

/// The hybrid checker with the Metal kernels (one worker, every dispatch verified against the twin), against
/// `exec::run` on one thread.
fn gpu_metal(p: &prep::Prepared, cpu: &[concorde_check::result::BodyResult]) {
    use concorde_check::gpu::{flat::Statics, metal::Metal, run};
    let lang = concorde_check::cx::Lang::new(&p.facts);
    let st = Statics::new(&p.facts, &p.sworld, &lang);
    let e = run::Env { f: &p.facts, w: &p.sworld, tcx: &p.tcx, lang: &lang, st: &st, bodies: &p.bodies };
    let verify = std::env::var_os("CONCORDE_CHECK_GPU_VERIFY").is_none_or(|v| v != "0");
    let (r, rec) = run::run(&e, 1, 4000, 64, &|| Metal::new(&p.tcx, &st, verify).expect("Metal backend"));
    let d = run::diff(cpu, &r.results);
    eprintln!(
        "[gpu] 1 thread: {:.1} ms wall, {} bodies differ from exec::run, {} panics\n  {}",
        r.wall_ms,
        d.len(),
        r.panics,
        rec.report()
    );
    for &i in d.iter().take(5) {
        eprintln!("  differs: {}\n    cpu {:?}\n    gpu {:?}", p.body_paths[i], cpu[i], r.results[i]);
    }
}

/// Param envs built ahead of time for every body (`gpu::env`), then `exec::run` again: results must not change.
fn envs_ahead(p: &mut prep::Prepared, cpu_runs: &[(usize, Vec<concorde_check::result::BodyResult>)]) {
    use concorde_check::gpu::{env, prof, run};
    let mut all: Vec<u32> = (0..p.sworld.defs.len() as u32)
        .filter(|&d| {
            matches!(p.sworld.kind(d), concorde_resolve::consts::dk::FN | concorde_resolve::consts::dk::ASSOC_FN)
        })
        .collect();
    // What every fn of the std graph would cost (on a copy, so the run below sees only the bodies' table).
    let mut tcx_all = p.tcx.clone();
    let t_all = env::build(&p.sworld, &mut tcx_all, &all, 1);
    eprintln!("[envs] all {} fns of the world, 1 thread: {:?}", all.len(), t_all.stats);
    let mut tcx_all = p.tcx.clone();
    let t_all = env::build(&p.sworld, &mut tcx_all, &all, arg("--threads", 8));
    eprintln!("[envs] all {} fns of the world: {:?}", all.len(), t_all.stats);
    drop((tcx_all, t_all));
    all.clear();
    let defs: Vec<u32> = p.bodies.iter().map(|b| b.def).collect();
    let t = env::build(&p.sworld, &mut p.tcx, &defs, arg("--threads", 8));
    let st = env::install(&mut p.sworld, t);
    eprintln!("[envs] the {} bodies: {:?}", defs.len(), st);
    for (threads, cpu) in cpu_runs {
        let r = exec::run(&p.facts, &p.sworld, &p.tcx, &p.bodies, *threads, 4000, 64);
        let d = run::diff(cpu, &r.results);
        eprintln!(
            "[envs] exec::run {threads} threads with the table: {:.1} ms wall, {} bodies differ",
            r.wall_ms,
            d.len()
        );
        for &i in d.iter().take(3) {
            eprintln!("  differs: {}", p.body_paths[i]);
            let (a, b) = (format!("{:?}", cpu[i]), format!("{:?}", r.results[i]));
            let (a, b): (Vec<&str>, Vec<&str>) = (a.split("), (").collect(), b.split("), (").collect());
            for (x, y) in a.iter().zip(&b).filter(|(x, y)| x != y).take(4) {
                eprintln!("    before {x}\n    after  {y}");
            }
        }
        if prof::enabled() {
            eprintln!("[envs] {}", prof::take().report());
        }
    }
}

/// `run_typed` with the item rules on the GPU (`gpu::lockstep`) against `run_typed` on the CPU, both on `--threads`.
fn lockstep(p: &prep::Prepared) {
    use concorde_check::gpu::lockstep::{Opts, no_def_digits, run_typed_gpu, typed_text};
    let threads = arg("--threads", 8);
    let mut tc = p.tcx.clone();
    let cpu = exec::run_typed(&p.facts, &p.sworld, &mut tc, p.bodies.clone(), threads, 4000, 64);
    let mut tg = p.tcx.clone();
    let opts = Opts::from_env();
    let (gpu, rec, gs) = run_typed_gpu(&p.facts, &p.sworld, &mut tg, p.bodies.clone(), threads, 4000, 64, opts)
        .map_err(|e| e.1)
        .expect("GPU checker");
    let diff: Vec<usize> = (0..p.bodies.len())
        .filter(|&i| {
            typed_text(&cpu.typed[i]) != typed_text(&gpu.typed[i])
                || no_def_digits(&format!("{:?}", cpu.verdicts[i])) != no_def_digits(&format!("{:?}", gpu.verdicts[i]))
        })
        .collect();
    eprintln!(
        "[lockstep] {threads} threads, window {}: CPU check {:.1} ms, GPU path check {:.1} ms (setup {:.1} ms); {} bodies \
         differ; interners equal: {}\n  {:?}\n  {}",
        opts.window,
        cpu.check_ms,
        gpu.check_ms,
        gs.setup_ms,
        diff.len(),
        tc.ents == tg.ents && tc.pool == tg.pool,
        gs,
        rec.report()
    );
    for &i in diff.iter().take(3) {
        let (a, b) = (typed_text(&cpu.typed[i]), typed_text(&gpu.typed[i]));
        let k = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
        let lo = k.saturating_sub(80);
        eprintln!(
            "  differs: {} (verdicts {:?} / {:?})\n    cpu ..{}\n    gpu ..{}",
            p.body_paths[i],
            cpu.verdicts[i],
            gpu.verdicts[i],
            &a[lo..(k + 80).min(a.len())],
            &b[lo..(k + 80).min(b.len())]
        );
    }
    let fe = (0..tc.ents.len().min(tg.ents.len())).find(|&i| tc.ents[i] != tg.ents[i]);
    let fp = (0..tc.pool.len().min(tg.pool.len())).find(|&i| tc.pool[i] != tg.pool[i]);
    eprintln!(
        "  interners: ents {} / {} (first difference {:?}), pool {} / {} (first difference {:?}), base {} / {}",
        tc.ents.len(),
        tg.ents.len(),
        fe,
        tc.pool.len(),
        tg.pool.len(),
        fp,
        p.tcx.ents.len(),
        p.tcx.pool.len()
    );
    let d: Vec<_> = (0..tc.ents.len().min(tg.ents.len())).filter(|&i| tc.ents[i] != tg.ents[i]).collect();
    for &i in d.iter().take(4) {
        eprintln!("  ent {i}: cpu {:?} gpu {:?}", tc.ents[i], tg.ents[i]);
    }
    eprintln!("  {} entries differ", d.len());
}
