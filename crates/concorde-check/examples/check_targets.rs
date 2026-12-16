//! Multi-target `std` / `core`+`alloc` body type-check verification across Concorde 1.0 triples.
//!
//! Runs the full front half (`concorde-front`) + table/body preparation (`concorde-check::prep`) +
//! parallel typed body checker (`concorde-check::exec::run_typed_beside`) on every body-bearing item
//! in the loaded sysroot graph and verifies `100.00%` `Verdict::Clean` (`0` errors, `0` panics).
//!
//! Usage:
//!   `cargo run --release -p concorde-check --example check_targets`
//!   `cargo run --release -p concorde-check --example check_targets -- --all`
//!   `cargo run --release -p concorde-check --example check_targets -- --target aarch64-unknown-linux-gnu --threads 8`

use concorde_check::exec::{EnvLater, Verdict, join_bg_drops, run_typed_beside};
use concorde_check::gpu::env;
use concorde_check::prep::{self, BodySrc, WorldRefs};
use concorde_front::{Options, TargetSpec, run};
use concorde_resolve::consts::dk;
use std::time::Instant;

const DEFAULT_TARGETS: &[TargetSpec] = &[
    TargetSpec::AARCH64_UNKNOWN_LINUX_GNU,
    TargetSpec::AARCH64_UNKNOWN_LINUX_MUSL,
    TargetSpec::AARCH64_UNKNOWN_NONE,
    TargetSpec::X86_64_APPLE_DARWIN,
    TargetSpec::X86_64_UNKNOWN_LINUX_GNU,
];

fn sysroot_library() -> (String, String) {
    let sysroot = std::env::var("CONCORDE_SYSROOT").unwrap_or_else(|_| {
        let out = std::process::Command::new("rustc")
            .args(["--print", "sysroot"])
            .output()
            .expect("rustc --print sysroot");
        assert!(out.status.success(), "rustc --print sysroot failed");
        String::from_utf8(out.stdout).expect("utf8 sysroot").trim().to_string()
    });
    let library = format!("{sysroot}/lib/rustlib/src/rust/library");
    let strip = format!("{sysroot}/lib/rustlib/src/rust/");
    (library, strip)
}

fn check_one(library: &str, strip: &str, target: TargetSpec, threads: usize, dump_limit: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let mut opts = Options::new(library);
    opts.target = target;
    opts.bodies = true;
    opts.threads = threads;
    let front = run(&opts, t0)?;
    let mut world = front.into_world()?;
    let dump = prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let strips = vec![strip.to_string()];
    let p = prep::prepare_world(&world, &dump, &strips, threads);
    let mut src = BodySrc::new(&world)?;
    let defs: Vec<u32> = (0..p.sworld.defs.len() as u32)
        .filter(|&d| {
            matches!(p.sworld.kind(d), dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC)
                && p.sworld.kind(p.sworld.parent(d)) != dk::FOREIGN_MOD
        })
        .collect();
    let refs = WorldRefs {
        corpus: &world.corpus,
        resolved: &world.resolved,
        ctx: &world.ctx,
        bodies: world.bodies.as_ref(),
        merged_old: &world.merged_old,
    };
    let batch = prep::prepare_batch(&mut world.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &defs, threads)?;
    drop(src);
    drop(dump);
    drop(world);

    let body_defs: Vec<u32> = batch.bodies.iter().map(|b| b.def).collect();
    let later = EnvLater::new();
    let env_threads = threads.clamp(1, 4);
    let (typed_run, _tcx) = std::thread::scope(|sc| {
        let (sw, tcx, defs_r, later_r) = (&p.sworld, &p.tcx, &body_defs, &later);
        sc.spawn(move || {
            env::build_beside_then(sw, tcx, defs_r, env_threads, &|| false, &|t, e| {
                let _ = later_r.set(Some((t, e)));
            });
        });
        run_typed_beside(&p.facts, &p.sworld, &p.tcx, batch.bodies, threads, 4000, 64, Some(&later))
    });

    let total = typed_run.verdicts.len();
    let clean = typed_run.verdicts.iter().filter(|v| matches!(v, Verdict::Clean)).count();
    let non_clean = total - clean;
    let prep_fails = batch.fails.len();
    let panics = typed_run.panics;
    let pct = if total == 0 { 0.0 } else { clean as f64 * 100.0 / total as f64 };
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "[check-targets] {:<28} {clean}/{total} clean ({pct:.2}%), {non_clean} non-clean, {panics} panics, {prep_fails} prep-fails, {wall_ms:.0} ms (check {:.0} ms)",
        target.triple, typed_run.check_ms
    );

    if non_clean > 0 || panics > 0 || prep_fails > 0 {
        for &(d, why) in batch.fails.iter().take(dump_limit) {
            let path = p.facts.paths.get(d as usize).map_or("?", String::as_str);
            eprintln!("  prep-fail {path}: {why}");
        }
        let mut shown = 0usize;
        for (tb, v) in typed_run.typed.iter().zip(&typed_run.verdicts) {
            if !matches!(v, Verdict::Clean) {
                if shown < dump_limit {
                    let path = p.facts.paths.get(tb.def as usize).map_or("?", String::as_str);
                    eprintln!("  fail {path}: {v:?}");
                }
                shown += 1;
            }
        }
        return Err(format!(
            "{}: {clean}/{total} clean ({non_clean} non-clean, {panics} panics, {prep_fails} prep-fails)",
            target.triple
        ));
    }
    Ok(())
}

fn real_main() {
    let args: Vec<String> = std::env::args().collect();
    let mut targets: Vec<TargetSpec> = Vec::new();
    let mut all = false;
    let mut threads = concorde_cpu::Capabilities::global().cpu_threads.max(1);
    let mut dump_limit = 25usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--all" => all = true,
            "--target" => {
                i += 1;
                let s = args.get(i).expect("--target requires a triple");
                let t = TargetSpec::from_triple(s).unwrap_or_else(|| panic!("unknown target triple: {s}"));
                targets.push(t);
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).expect("--threads requires N").parse().expect("valid thread count");
            }
            "--dump-limit" => {
                i += 1;
                dump_limit = args.get(i).expect("--dump-limit requires N").parse().expect("valid dump limit");
            }
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }
    if targets.is_empty() {
        targets.extend_from_slice(if all { TargetSpec::ALL } else { DEFAULT_TARGETS });
    }

    let (library, strip) = sysroot_library();
    let mut failures = Vec::new();
    for target in targets {
        if let Err(e) = check_one(&library, &strip, target, threads, dump_limit) {
            eprintln!("[check-targets] FAIL: {e}");
            failures.push(e);
        }
    }
    join_bg_drops();
    if !failures.is_empty() {
        eprintln!("[check-targets] {} target(s) failed:", failures.len());
        for f in &failures {
            eprintln!("  - {f}");
        }
        std::process::exit(1);
    }
    println!("[check-targets] ALL TARGETS 100.00% CLEAN");
}

fn main() {
    let h = std::thread::Builder::new().stack_size(512 << 20).spawn(real_main).unwrap();
    h.join().unwrap();
}
