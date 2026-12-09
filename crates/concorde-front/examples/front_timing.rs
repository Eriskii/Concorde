//! Runs the whole front half on the std graph in a fresh process and prints the per-stage wall time since process
//! start, ending with the CPU solver's world. `cargo run --release -p concorde-front --example front_timing --
//! [--lazy] [--library DIR]` (`--lazy` leaves `core_arch` and `core_simd` out, for comparisons only). The Metal device is created by the boot constructor while the loader runs.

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
    let args: Vec<String> = std::env::args().collect();
    let lib = args.iter().position(|a| a == "--library").map(|i| args[i + 1].clone().into()).unwrap_or_else(library);
    // The sysroot lookup above is not part of the measurement (a driver knows its library path).
    let t0 = Instant::now();
    let mut o = Options::new(lib);
    o.lazy = args.iter().any(|a| a == "--lazy");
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
    if std::env::var_os("CONCORDE_FRONT_ROUNDS").is_some() {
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
    let front_ms = f.timings.total;
    // The solver's world: the harness `Corpus` (buffers moved), the decoded defs, the tables.
    let w = f.into_world().unwrap();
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
    for dg in w.ex.diags.iter().take(5) {
        println!("diag node {}: {}", dg.node, dg.msg);
    }
}
