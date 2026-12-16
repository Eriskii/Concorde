//! Multi-target sysroot borrow-check verification across all 7 Concorde 1.0 triples,
//! plus multi-chip thread-count determinism (`threads = 1, 2, 4, 8, 12, 16`).

use concorde_borrowck::{Cx, check_all, sig, tyq};
use concorde_check::exec::{EnvLater, Verdict, join_bg_drops, run_typed_beside};
use concorde_check::gpu::env;
use concorde_check::prep::{self, BodySrc, WorldRefs};
use concorde_front::{Options, TargetSpec, run};
use concorde_resolve::consts::dk;
use concorde_ty::solve_cpu::consts::lk;
use std::sync::Arc;
use std::time::Instant;

fn sysroot_library() -> (String, String) {
    let sysroot = std::env::var("CONCORDE_SYSROOT").unwrap_or_else(|_| {
        let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
        let out = std::process::Command::new(rustc)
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

fn borrowck_target(library: &str, strip: &str, target: TargetSpec, threads: usize) -> (usize, usize, usize) {
    let t0 = Instant::now();
    let mut opts = Options::new(library);
    opts.target = target;
    opts.bodies = true;
    opts.threads = threads;
    let front = run(&opts, t0).unwrap_or_else(|e| panic!("{}: front failed: {e}", target.triple));
    let mut world = front.into_world().unwrap_or_else(|e| panic!("{}: world failed: {e}", target.triple));
    let dump = prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let strips = vec![strip.to_string()];
    let mut p = prep::prepare_world(&world, &dump, &strips, threads);
    let mut src = BodySrc::new(&world).unwrap_or_else(|e| panic!("{}: BodySrc failed: {e}", target.triple));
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
    let batch = prep::prepare_batch(&mut world.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &defs, threads)
        .unwrap_or_else(|e| panic!("{}: prepare_batch failed: {e}", target.triple));
    assert!(batch.fails.is_empty(), "{}: {} prep failures", target.triple, batch.fails.len());
    drop(src);

    let body_defs: Vec<u32> = batch.bodies.iter().map(|b| b.def).collect();
    let later = EnvLater::new();
    let env_threads = threads.clamp(1, 4);
    let _ = later.set(Some(env::build_beside(&p.sworld, &p.tcx, &body_defs, env_threads)));
    let (typed_run, tcx) =
        run_typed_beside(&p.facts, &p.sworld, &p.tcx, batch.bodies, threads, 4000, 64, Some(&later));
    if let Some(Some((_, et))) = later.into_inner() {
        env::install(&mut p.sworld, et);
    }

    let total = typed_run.verdicts.len();
    let clean = typed_run.verdicts.iter().filter(|v| matches!(v, Verdict::Clean)).count();
    if clean != total {
        for (tb, v) in
            typed_run.typed.iter().zip(&typed_run.verdicts).filter(|(_, v)| !matches!(v, Verdict::Clean)).take(20)
        {
            let path = p.facts.paths.get(tb.def as usize).map_or("?", String::as_str);
            eprintln!("  typeck fail [{}] {path}: {v:?}", target.triple);
        }
    }
    assert_eq!(typed_run.panics, 0, "{}: {} typeck panics", target.triple, typed_run.panics);
    assert_eq!(clean, total, "{}: typeck {clean}/{total} clean", target.triple);

    let tb0 = Instant::now();
    let snap = tyq::Snapshot::from_tcx(&tcx);
    let (ents, pool) = (snap.ents(), snap.pool());
    let copy_impls = tyq::copy_impls(&p.sworld, ents);
    let drop_adts = tyq::drop_adts(&p.sworld, ents, &p.facts.lifetimes);
    let boxed = p.facts.def("alloc::boxed::Box").unwrap_or(u32::MAX);
    let tys = tyq::Tys {
        ents,
        pool,
        w: &p.sworld,
        lifetimes: &p.facts.lifetimes,
        boxed,
        copy_trait: p.sworld.lang_def[lk::COPY as usize - 1],
        copy_impls: &copy_impls,
        drop_adts: &drop_adts,
    };
    let ast = &dump.c.parsed.ast;
    let ar = sig::Arena {
        head: ast.head.as_slice(),
        size: ast.size.as_slice(),
        payload: ast.payload.as_slice(),
        sym_static: p.facts.sym_static,
        sym_anon: p.facts.sym_anon,
        sym_self: sig::SYM_SELF,
    };
    let cx = Cx { tys, f: &p.facts, w: &p.sworld, ar, show: None, fn_calls: Cx::fn_calls(&p.facts), timing: false };
    let bodies: Vec<Arc<_>> = typed_run.typed.into_iter().map(Arc::new).collect();
    let which = vec![true; bodies.len()];
    let (errors, stats) = check_all(&cx, &bodies, &which, threads);
    let bck_ms = tb0.elapsed().as_secs_f64() * 1e3;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

    if !errors.is_empty() {
        for be in errors.iter().take(20) {
            let path = p.facts.paths.get(be.def as usize).map_or("?", String::as_str);
            for e in &be.errors {
                eprintln!("  borrowck fail [{}] {path}: E{:04} {}", target.triple, e.code, e.msg);
            }
        }
    }
    eprintln!(
        "[borrowck-targets] {:<28} {}/{} bodies checked, 0 errors ({} gave_up, {} loans), {wall_ms:.0} ms (bck {bck_ms:.0} ms)",
        target.triple, stats.bodies, total, stats.gave_up, stats.loans
    );
    assert!(
        errors.is_empty(),
        "{}: {} borrowck body error(s) out of {total} bodies",
        target.triple,
        errors.len()
    );
    assert_eq!(stats.bodies + stats.gave_up, total, "{}: body count mismatch", target.triple);
    drop(dump);
    drop(world);
    join_bg_drops();
    (total, stats.bodies, stats.gave_up)
}

#[test]
fn borrowck_all_seven_targets_zero_errors() {
    let (library, strip) = sysroot_library();
    let threads = concorde_cpu::Capabilities::global().default_worker_threads().clamp(1, 8);
    let mut sum_total = 0usize;
    let mut sum_checked = 0usize;
    let mut sum_gave_up = 0usize;
    for &target in TargetSpec::ALL {
        let (total, checked, gave_up) = borrowck_target(&library, &strip, target, threads);
        sum_total += total;
        sum_checked += checked;
        sum_gave_up += gave_up;
    }
    eprintln!(
        "[borrowck-targets] ALL 7/7 TARGETS CLEAN: {sum_checked}/{sum_total} bodies checked ({sum_gave_up} gave_up), 0 errors"
    );
    assert!(sum_total >= 350_000, "expected >= 350k sysroot bodies across 7 targets, got {sum_total}");
}

#[test]
fn borrowck_deterministic_across_multi_chip_thread_counts() {
    let (library, strip) = sysroot_library();
    let t0 = Instant::now();
    let mut opts = Options::new(&library);
    opts.target = TargetSpec::AARCH64_UNKNOWN_NONE;
    opts.bodies = true;
    opts.threads = 4;
    let front = run(&opts, t0).expect("front");
    let mut world = front.into_world().expect("world");
    let dump = prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let strips = vec![strip];
    let mut p = prep::prepare_world(&world, &dump, &strips, 4);
    let mut src = BodySrc::new(&world).expect("BodySrc");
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
    let batch = prep::prepare_batch(&mut world.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &defs, 4).expect("batch");
    drop(src);

    let body_defs: Vec<u32> = batch.bodies.iter().map(|b| b.def).collect();
    let later = EnvLater::new();
    let _ = later.set(Some(env::build_beside(&p.sworld, &p.tcx, &body_defs, 4)));
    let (typed_run, tcx) = run_typed_beside(&p.facts, &p.sworld, &p.tcx, batch.bodies, 4, 4000, 64, Some(&later));
    if let Some(Some((_, et))) = later.into_inner() {
        env::install(&mut p.sworld, et);
    }
    assert_eq!(typed_run.panics, 0);

    let snap = tyq::Snapshot::from_tcx(&tcx);
    let (ents, pool) = (snap.ents(), snap.pool());
    let copy_impls = tyq::copy_impls(&p.sworld, ents);
    let drop_adts = tyq::drop_adts(&p.sworld, ents, &p.facts.lifetimes);
    let boxed = p.facts.def("alloc::boxed::Box").unwrap_or(u32::MAX);
    let tys = tyq::Tys {
        ents,
        pool,
        w: &p.sworld,
        lifetimes: &p.facts.lifetimes,
        boxed,
        copy_trait: p.sworld.lang_def[lk::COPY as usize - 1],
        copy_impls: &copy_impls,
        drop_adts: &drop_adts,
    };
    let ast = &dump.c.parsed.ast;
    let ar = sig::Arena {
        head: ast.head.as_slice(),
        size: ast.size.as_slice(),
        payload: ast.payload.as_slice(),
        sym_static: p.facts.sym_static,
        sym_anon: p.facts.sym_anon,
        sym_self: sig::SYM_SELF,
    };
    let cx = Cx { tys, f: &p.facts, w: &p.sworld, ar, show: None, fn_calls: Cx::fn_calls(&p.facts), timing: false };
    let bodies: Vec<Arc<_>> = typed_run.typed.into_iter().map(Arc::new).collect();
    let which = vec![true; bodies.len()];

    let mut baseline: Option<(usize, usize, usize, usize, usize, usize)> = None;
    for &threads in &[1usize, 2, 4, 8, 12, 16] {
        let (errors, st) = check_all(&cx, &bodies, &which, threads);
        assert!(errors.is_empty(), "threads={threads}: {} borrowck errors", errors.len());
        let sig = (st.bodies, st.blocks, st.loans, st.vals, st.paths, st.gave_up);
        match baseline {
            None => baseline = Some(sig),
            Some(want) => assert_eq!(sig, want, "borrowck nondeterminism at threads={threads}"),
        }
    }
    drop(dump);
    drop(world);
    join_bg_drops();
}
