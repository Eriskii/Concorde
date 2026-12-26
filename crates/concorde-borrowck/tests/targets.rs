//! Multi-target sysroot borrow-check verification across all 7 Concorde 1.0 triples,
//! plus multi-chip thread-count determinism (`threads = 1, 2, 4, 8, 12, 16`).

use concorde_borrowck::{Cx, check_all, sig, tyq};
use concorde_check::exec::{EnvLater, Verdict, join_bg_drops, run_typed_beside};
use concorde_check::gpu::env;
use concorde_check::prep::{self, BodySrc, WorldRefs};
use concorde_front::{Options, TargetSpec, run};
use concorde_load::UserCrate;
use concorde_resolve::consts::dk;
use concorde_ty::solve_cpu::consts::lk;
use std::collections::BTreeMap;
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
    let cx = Cx {
        tys,
        f: &p.facts,
        w: &p.sworld,
        ar,
        show: std::env::var("CONCORDE_BORROWCK_SHOW").ok(),
        fn_calls: Cx::fn_calls(&p.facts),
        timing: false,
    };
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
    let cx = Cx {
        tys,
        f: &p.facts,
        w: &p.sworld,
        ar,
        show: std::env::var("CONCORDE_BORROWCK_SHOW").ok(),
        fn_calls: Cx::fn_calls(&p.facts),
        timing: false,
    };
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

#[test]
fn option_copied_and_predicate_iter_adapters_precision_and_soundness() {
    let src_code = r#"
#[derive(Copy, Clone)]
pub struct RegionCand<'a> {
    pub v: &'a i32,
    pub weight: u32,
}

pub struct BsaFile {
    pub hash: u64,
}

pub struct BsaDir {
    pub hash: u64,
    pub files: Vec<BsaFile>,
}

// 1. Valid (fnvrust encounter.rs:702): `Option<&T>::copied()` drops the outer `&pool` borrow.
pub fn valid_vec_get_copied<'a>(pool: Vec<&'a i32>, idx: usize) -> Option<&'a i32> {
    pool.get(idx).copied()
}

// 2. Unsound: `Option<&T>::copied()` MUST preserve inner `&local` loans -> E0515.
pub fn invalid_vec_get_copied_local<'a>() -> Option<&'a i32> {
    let local = 42i32;
    let pool = vec![&local];
    pool.get(0).copied()
}

// 3. Valid (fnvrust region.rs:681): `matching.first().copied()?` releases `matching` before move.
pub fn valid_first_copied_then_move_vec<'a>(matching: Vec<RegionCand<'a>>) -> Option<&'a i32> {
    let top = matching.first().copied()?;
    let mut sum = 0u32;
    for c in matching {
        sum += c.weight;
    }
    if sum > 0 { Some(top.v) } else { Some(top.v) }
}

// 4. Unsound: `matching.first()?` without `.copied()` keeps `matching` borrowed -> E0505.
pub fn invalid_first_ref_then_move_vec<'a>(matching: Vec<RegionCand<'a>>) -> Option<u32> {
    let top = matching.first()?;
    let mut sum = 0u32;
    for c in matching {
        sum += c.weight;
    }
    Some(top.weight + sum)
}

// 5. Valid (fnvrust bsa.rs:851,865): nested `.take_while(|d| d.hash == local_hash)` yielding `&'a`.
pub fn valid_nested_take_while_bsa<'a>(
    dirs: &'a [BsaDir],
    start_dir: usize,
    dir_hash: u64,
    file_hash: u64,
) -> Option<(&'a BsaDir, &'a BsaFile)> {
    for dir in dirs.get(start_dir..)?.iter().take_while(|d| d.hash == dir_hash) {
        for file in dir.files.iter().take_while(|f| f.hash == file_hash) {
            return Some((dir, file));
        }
    }
    None
}

// 6. Valid: chained predicate adapters (`.filter().take_while()`) + transparent wrapper (`.take()`).
pub fn valid_chained_filter_take_while_take<'a>(
    dirs: &'a [BsaDir],
    dir_hash: u64,
    min_len: usize,
) -> Option<&'a BsaDir> {
    for dir in dirs
        .iter()
        .filter(|d| d.files.len() >= min_len)
        .take_while(|d| d.hash == dir_hash)
        .take(4)
    {
        return Some(dir);
    }
    None
}

// 7. Unsound: returning item borrowed from local `Vec` through `.take_while()` -> E0515.
pub fn invalid_take_while_local_vec<'a>(dir_hash: u64) -> Option<&'a u64> {
    let local = vec![1u64, 2u64];
    for x in local.iter().take_while(|v| **v == dir_hash) {
        return Some(x);
    }
    None
}

// 8. Unsound: mutating a local captured by `.take_while()` predicate inside the loop -> E0506.
pub fn invalid_take_while_mutate_captured_local(dirs: &[BsaDir]) -> u64 {
    let mut dir_hash = 7u64;
    let mut acc = 0u64;
    for dir in dirs.iter().take_while(|d| d.hash == dir_hash) {
        dir_hash = dir.hash;
        acc += dir_hash;
    }
    acc
}

// 9. Unsound: `.by_ref().take_while()` on local `Vec` must still flow item loans -> E0515.
pub fn invalid_by_ref_take_while_local<'a>(dir_hash: u64) -> Option<&'a u64> {
    let local = vec![1u64, 2u64];
    let mut it = local.iter();
    for x in it.by_ref().take_while(|v| **v == dir_hash) {
        return Some(x);
    }
    None
}

// 10. Unsound: returning a `TakeWhile` iterator whose predicate borrows a local -> E0515.
pub fn invalid_return_take_while_borrowing_local<'a>(
    dirs: &'a [BsaDir],
) -> impl Iterator<Item = &'a BsaDir> + 'a {
    let local_hash = 7u64;
    dirs.iter().take_while(|d| d.hash == local_hash)
}

// 11. Valid: `it.by_ref().take_while(...)` yielding `&'a` does not tie yielded items to `&mut it`.
pub fn valid_by_ref_take_while<'a>(dirs: &'a [BsaDir], dir_hash: u64) -> Option<&'a BsaDir> {
    let mut it = dirs.iter();
    for x in it.by_ref().take_while(|d| d.hash == dir_hash) {
        return Some(x);
    }
    None
}

fn next_item<'a>(it: &mut dyn Iterator<Item = &'a u8>) -> Option<&'a u8> {
    it.next()
}

pub fn valid_dyn_filter(xs: &[u8]) -> Option<&u8> {
    let mut seen = false;
    let mut it = xs.iter().filter(|_| {
        seen = true;
        true
    });
    let item = next_item(&mut it);
    if seen { item } else { None }
}

pub fn invalid_dyn_filter_source<'a>() -> Option<&'a u8> {
    let xs = [1u8];
    next_item(&mut xs.iter().filter(|_| true))
}

pub fn invalid_dyn_filter_live(xs: &[u8]) -> bool {
    let mut seen = false;
    let mut it = xs.iter().filter(|_| {
        seen = true;
        true
    });
    let _ = next_item(&mut it);
    let result = seen;
    let _ = it.next();
    result
}

pub fn valid_take_twice<'a>(xs: &mut [Option<&'a u8>]) -> Option<&'a u8> {
    let x = xs.iter_mut().find(|x| x.is_some()).and_then(Option::take);
    x.or_else(|| xs.first_mut().and_then(Option::take))
}

pub fn invalid_taken_pointee<'a>() -> Option<&'a u8> {
    let v = 1;
    let mut xs = [Some(&v)];
    xs.iter_mut().find(|x| x.is_some()).and_then(Option::take)
}

// `Filter::next` merges its `Item` slot, so `and_then(Option::take)` cannot split outer slot borrow from stored ref.
pub fn invalid_unsplit_taken_pointee() -> u8 {
    let mut xs;
    let taken;
    {
        let v = 1;
        xs = [Some(&v)];
        taken = xs.iter_mut().filter(|_| true).next().and_then(Option::take);
    }
    *taken.unwrap()
}

enum State<'a: 'b, 'b, T> {
    Input(&'a T),
    Scratch(&'b T),
}

pub fn valid_split_state<'a>(input: &'a u8, mut n: u8) -> Option<&'a u8> {
    let mut slot;
    let mut state: State<'a, '_, u8> = State::Input(input);
    while n > 0 {
        n -= 1;
        state = match state {
            State::Input(x) => {
                slot = *x;
                State::Scratch(&slot)
            }
            State::Scratch(x) => {
                slot = *x + 1;
                State::Scratch(&slot)
            }
        };
    }
    match state {
        State::Input(x) => Some(x),
        State::Scratch(_) => None,
    }
}

pub fn invalid_scratch_escape<'a>(input: &'a u8, b: bool) -> &'a u8 {
    let slot = 1;
    let state = if b { State::Input(input) } else { State::Scratch(&slot) };
    match state {
        State::Input(x) => x,
        State::Scratch(x) => x,
    }
}

pub fn invalid_outlives_bound(input: &u8, b: bool) -> Option<&u8> {
    let slot = 1;
    let state = if b { State::Input(&slot) } else { State::Scratch(input) };
    match state {
        State::Input(_) => None,
        State::Scratch(x) => Some(x),
    }
}

pub fn invalid_scratch_reuse(input: &u8, mut n: u8) -> u8 {
    let mut slot = 0;
    let mut state = State::Input(input);
    while n > 0 {
        n -= 1;
        state = match state {
            State::Input(_) => State::Scratch(&slot),
            State::Scratch(x) => {
                slot = 1;
                State::Scratch(x)
            }
        };
    }
    match state {
        State::Input(x) => *x,
        State::Scratch(x) => *x,
    }
}
"#;

    let tmp_dir = std::env::temp_dir().join(format!("concorde_bck_reg_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp crate dir");
    let root = tmp_dir.join("lib.rs");
    std::fs::write(&root, src_code).expect("write temp lib.rs");

    let (library, strip) = sysroot_library();
    let t0 = Instant::now();
    let mut opts = Options::new(&library);
    opts.target = TargetSpec::HOST;
    opts.bodies = true;
    opts.threads = 4;
    opts.user = Some(UserCrate {
        name: "fnvrust_bck_reg".into(),
        root: root.clone(),
        edition: 2021,
        ..UserCrate::default()
    });
    let front = run(&opts, t0).expect("front");
    let mut world = front.into_world().expect("world");
    let dump = prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let strips = vec![strip];
    let mut p = prep::prepare_world(&world, &dump, &strips, 4);
    let mut src = BodySrc::new(&world).expect("BodySrc");
    let defs: Vec<u32> = (0..p.sworld.defs.len() as u32)
        .filter(|&d| {
            p.sworld.kind(d) == dk::FN
                && p.facts.paths.get(d as usize).is_some_and(|s| s.starts_with("fnvrust_bck_reg::"))
        })
        .collect();

    let refs = WorldRefs {
        corpus: &world.corpus,
        resolved: &world.resolved,
        ctx: &world.ctx,
        bodies: world.bodies.as_ref(),
        merged_old: &world.merged_old,
    };
    let batch = prep::prepare_batch(&mut world.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &defs, 4)
        .expect("prepare_batch");
    assert!(batch.fails.is_empty(), "prep failures: {:?}", batch.fails);
    drop(src);

    let body_defs: Vec<u32> = batch.bodies.iter().map(|b| b.def).collect();
    let later = EnvLater::new();
    let _ = later.set(Some(env::build_beside(&p.sworld, &p.tcx, &body_defs, 2)));
    let (typed_run, tcx) =
        run_typed_beside(&p.facts, &p.sworld, &p.tcx, batch.bodies, 4, 4000, 64, Some(&later));
    if let Some(Some((_, et))) = later.into_inner() {
        env::install(&mut p.sworld, et);
    }
    assert_eq!(typed_run.panics, 0);
    for (tb, v) in typed_run.typed.iter().zip(&typed_run.verdicts) {
        let path = p.facts.paths.get(tb.def as usize).map_or("?", String::as_str);
        assert!(matches!(v, Verdict::Clean), "typeck failed for {path}: {v:?}");
    }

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
    let cx = Cx {
        tys,
        f: &p.facts,
        w: &p.sworld,
        ar,
        show: std::env::var("CONCORDE_BORROWCK_SHOW").ok(),
        fn_calls: Cx::fn_calls(&p.facts),
        timing: false,
    };
    let bodies: Vec<Arc<_>> = typed_run.typed.into_iter().map(Arc::new).collect();
    let which = vec![true; bodies.len()];
    let (errors, _stats) = check_all(&cx, &bodies, &which, 4);

    let mut got: BTreeMap<String, Vec<u16>> = BTreeMap::new();
    for be in &errors {
        let path = p.facts.paths.get(be.def as usize).cloned().unwrap_or_default();
        let entry = got.entry(path).or_default();
        for e in &be.errors {
            entry.push(e.code);
        }
    }

    let expected: &[(&str, &[u16])] = &[
        ("fnvrust_bck_reg::valid_vec_get_copied", &[]),
        ("fnvrust_bck_reg::invalid_vec_get_copied_local", &[515]),
        ("fnvrust_bck_reg::valid_first_copied_then_move_vec", &[]),
        ("fnvrust_bck_reg::invalid_first_ref_then_move_vec", &[505]),
        ("fnvrust_bck_reg::valid_nested_take_while_bsa", &[]),
        ("fnvrust_bck_reg::valid_chained_filter_take_while_take", &[]),
        ("fnvrust_bck_reg::invalid_take_while_local_vec", &[515]),
        ("fnvrust_bck_reg::invalid_take_while_mutate_captured_local", &[506]),
        ("fnvrust_bck_reg::invalid_by_ref_take_while_local", &[515]),
        ("fnvrust_bck_reg::invalid_return_take_while_borrowing_local", &[515]),
        ("fnvrust_bck_reg::valid_by_ref_take_while", &[]),
        ("fnvrust_bck_reg::next_item", &[]),
        ("fnvrust_bck_reg::valid_dyn_filter", &[]),
        ("fnvrust_bck_reg::invalid_dyn_filter_source", &[515]),
        ("fnvrust_bck_reg::invalid_dyn_filter_live", &[503]),
        ("fnvrust_bck_reg::valid_take_twice", &[]),
        ("fnvrust_bck_reg::invalid_taken_pointee", &[515]),
        ("fnvrust_bck_reg::invalid_unsplit_taken_pointee", &[597]),
        ("fnvrust_bck_reg::valid_split_state", &[]),
        ("fnvrust_bck_reg::invalid_scratch_escape", &[515]),
        ("fnvrust_bck_reg::invalid_outlives_bound", &[515]),
        ("fnvrust_bck_reg::invalid_scratch_reuse", &[506]),
    ];
    assert_eq!(defs.len(), expected.len(), "missing regression test function");
    for &(name, want) in expected {
        let actual = got.get(name).map_or(&[][..], Vec::as_slice);
        assert_eq!(actual, want, "borrowck mismatch for {name}: got {actual:?}, want {want:?} (all errors: {got:?})");
    }

    drop(dump);
    drop(world);
    join_bg_drops();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}


/// Wave 52O precision + soundness regressions covering the patterns fixed while driving
/// stock `rustc 1.99.1 --features llvm` borrowck false positives from 672 to 0.
#[test]
fn wave_52o_precision_and_soundness_regressions() {
    let src_code = r#"
use std::cell::RefCell;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

pub struct Pair {
    pub a: u32,
    pub b: String,
}

pub struct Body<'tcx> {
    pub tcx: &'tcx i32,
    pub count: u32,
}

pub struct Patch<'tcx> {
    pub tcx: &'tcx i32,
}

impl<'tcx> Patch<'tcx> {
    pub fn new(body: &Body<'tcx>) -> Self {
        Self { tcx: body.tcx }
    }
    pub fn apply(self, body: &mut Body<'tcx>) {
        body.count += *self.tcx as u32;
    }
}

pub struct Cursor<'a, 'tcx> {
    pub body: &'a Body<'tcx>,
    pub tcx: &'tcx i32,
}

impl<'a, 'tcx> Cursor<'a, 'tcx> {
    pub fn new(body: &'a Body<'tcx>) -> Self {
        Self { body, tcx: body.tcx }
    }
    pub fn touch(&self) -> u32 {
        self.body.count + *self.tcx as u32
    }
}

pub struct ElabCtxt<'a, 'tcx> {
    pub body: &'a Body<'tcx>,
    pub cursor: Cursor<'a, 'tcx>,
    pub patch: Patch<'tcx>,
}

impl<'a, 'tcx> ElabCtxt<'a, 'tcx> {
    pub fn elaborate(self) -> Patch<'tcx> {
        let _ = self.body.count + self.cursor.touch();
        self.patch
    }
}

pub struct Folder<'a, 'tcx> {
    pub tcx: &'tcx i32,
    pub f: &'a mut (dyn FnMut() -> &'tcx i32 + 'a),
}

pub struct TableView<'a, V> {
    pub map: &'a HashMap<u32, V>,
}

impl<'a, V> TableView<'a, V> {
    pub fn get(&self, k: u32) -> Option<&'a V> {
        self.map.get(&k)
    }
}

pub struct ResultsHolder<'tcx> {
    pub map: HashMap<u32, &'tcx i32>,
}

impl<'tcx> ResultsHolder<'tcx> {
    pub fn table(&self) -> TableView<'_, &'tcx i32> {
        TableView { map: &self.map }
    }
}

impl<'a, 'tcx> Folder<'a, 'tcx> {
    pub fn tcx_only(&mut self) -> &'tcx i32 {
        let _ = (self.f)();
        self.tcx
    }
}

fn helper_compute_dead<'a, 'tcx>(body: &'a Body<'tcx>, cursor: &mut Cursor<'a, 'tcx>) -> u32 {
    body.count + cursor.touch()
}

fn helper_take_cb<R>(mut f: impl FnMut() -> R) -> R {
    f()
}

fn helper_extract_tcx<'a, 'tcx>(xs: &mut [&'a Body<'tcx>]) -> &'tcx i32 {
    xs[0].tcx
}

fn helper_extract_outer<'a, 'tcx>(xs: &[&'a Body<'tcx>]) -> &'a Body<'tcx> {
    xs[0]
}

fn helper_make_iter<'a, 'tcx>(local: &'a i32, data: &'tcx [i32]) -> impl Iterator<Item = &'tcx i32> + 'a {
    data.iter().filter(move |&&x| x != *local)
}

pub struct PairFut<F1, F2>(pub F1, pub F2);
impl<T, F1: Future<Output = T>, F2: Future<Output = T>> Future for PairFut<F1, F2> {
    type Output = T;
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<T> {
        Poll::Pending
    }
}

pub struct ZipFut<F1, F2>(pub F1, pub F2);
impl<F1: Future, F2: Future> Future for ZipFut<F1, F2> {
    type Output = (F1::Output, F2::Output);
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Pending
    }
}

pub trait FutExt: Future + Sized {
    fn or_else_fut<F: Future<Output = Self::Output>>(self, other: F) -> PairFut<Self, F> {
        PairFut(self, other)
    }
}
impl<T: Future> FutExt for T {}

fn helper_race<T, F1: Future<Output = T>, F2: Future<Output = T>>(a: F1, b: F2) -> PairFut<F1, F2> {
    PairFut(a, b)
}

fn helper_zip<F1: Future, F2: Future>(a: F1, b: F2) -> ZipFut<F1, F2> {
    ZipFut(a, b)
}

async fn helper_async_unit(x: u32) {
    let _ = x;
}

pub struct PollFnFut<F>(pub F);
impl<T, F: FnMut(&mut Context<'_>) -> Poll<T> + Unpin> Future for PollFnFut<F> {
    type Output = T;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<T> {
        (self.0)(cx)
    }
}

fn helper_poll_fn<T, F: FnMut(&mut Context<'_>) -> Poll<T>>(f: F) -> PollFnFut<F> {
    PollFnFut(f)
}

pub struct DoneSlot<T>(pub Option<T>);
impl<T> DoneSlot<T> {
    pub fn take_out(&mut self) -> T {
        self.0.take().unwrap()
    }
    pub fn take_out_pin(self: Pin<&mut Self>) -> T {
        unsafe { self.get_unchecked_mut() }.0.take().unwrap()
    }
}

// 1. Valid: `x @ Pat { copy_field, .. }` binds `copy_field` without moving `x`.
pub fn valid_at_pat_copy_sub() -> (Pair, u32) {
    let p = Pair { a: 7, b: String::new() };
    let whole @ Pair { a, .. } = p;
    (whole, a)
}

// 2. Unsound: `x @ Pat { non_copy_field, .. }` moves `b` out of `p` -> E0382.
pub fn invalid_at_pat_non_copy_sub() -> (Pair, String) {
    let p = Pair { a: 7, b: String::new() };
    let whole @ Pair { b, .. } = p;
    (whole, b)
}

// 3. Valid: `ref mut r @ Some(n)` copies `n` before binding `ref mut r`.
pub fn valid_ref_mut_at_some_copy(o: &mut Option<u32>) {
    if let ref mut r @ Some(n) = *o {
        *r = Some(n + 1);
    }
}

// 4. Valid: double-deref `if let Some(&r) = cell.borrow().get(&k)` releases the `Ref` guard.
pub fn valid_refcell_map_get_double_deref<'a>(
    cell: &RefCell<HashMap<u32, &'a i32>>,
    k: u32,
) -> Option<&'a i32> {
    if let Some(&r) = cell.borrow().get(&k) {
        return Some(r);
    }
    None
}

// 5. Unsound: returning `&local` stored in `RefCell<HashMap<..>>` -> E0515.
pub fn invalid_refcell_map_get_local<'a>(k: u32) -> Option<&'a i32> {
    let local = 42i32;
    let mut m = HashMap::new();
    m.insert(k, &local);
    let cell = RefCell::new(m);
    if let Some(&r) = cell.borrow().get(&k) {
        return Some(r);
    }
    None
}

// 6. Valid: `Result::as_ref` pattern peel (`Ok(&v)`) drops outer local borrow.
pub fn valid_result_as_ref_peel<'a>(res: Result<&'a i32, u32>) -> Option<&'a i32> {
    if let Ok(&v) = res.as_ref() {
        Some(v)
    } else {
        None
    }
}

// 7. Valid: `impl FnMut() -> R` with non-escaping local capture (direct and via `&mut f`).
pub fn valid_cb_non_escaping_capture<'a>(out: &'a i32) -> &'a i32 {
    let local = 10i32;
    let mut f = || {
        let _ = &local;
        out
    };
    let a = helper_take_cb(&mut f);
    let b = helper_take_cb(|| {
        let _ = &local;
        a
    });
    b
}

// 8. Unsound: `impl FnMut() -> R` returning `&local` -> E0515.
pub fn invalid_cb_returning_local<'a>() -> &'a i32 {
    let local = 10i32;
    helper_take_cb(|| &local)
}

// 9. Valid (`elaborate_drops` pattern): `&mut Cursor<'a, 'tcx>` write-back writes `'a` only to `TOP`,
//    so `ElabCtxt::elaborate() -> Patch<'tcx>` releases `body` for `patch.apply(body)`.
pub fn valid_multi_region_elaborate<'tcx>(body: &mut Body<'tcx>) {
    let patch = {
        let mut cursor = Cursor::new(body);
        let _ = helper_compute_dead(body, &mut cursor);
        ElabCtxt { body, cursor, patch: Patch::new(body) }.elaborate()
    };
    patch.apply(body);
}

// 10. Unsound: mutably borrowing `body` via `apply(body)` while `cursor` (holding `'a` from `helper_compute_dead`) is still live -> E0502.
pub fn invalid_multi_region_mutate_while_cursor_live<'tcx>(body: &mut Body<'tcx>, other: &'tcx Body<'tcx>) -> u32 {
    let mut cursor = Cursor::new(other);
    let _ = helper_compute_dead(body, &mut cursor);
    Patch::new(other).apply(body);
    cursor.touch()
}

// 11. Unsound: returning `Cursor<'a, 'tcx>` after writing `&local_body` into it -> E0515.
pub fn invalid_multi_region_return_local_cursor<'a, 'tcx>(other: &'a Body<'tcx>) -> Cursor<'a, 'tcx> {
    let local_body = Body { tcx: other.tcx, count: 0 };
    let mut cursor = Cursor::new(other);
    let _ = helper_compute_dead(&local_body, &mut cursor);
    cursor
}

// 12. Valid: `&'a mut (dyn FnMut() -> &'tcx i32 + 'a)` field keeps `&local` in `TOP` and `'tcx` in `INNER`.
pub fn valid_dyn_fn_field_struct<'tcx>(tcx: &'tcx i32) -> &'tcx i32 {
    let local = 5i32;
    let mut cb = || {
        let _ = &local;
        tcx
    };
    let mut folder = Folder { tcx, f: &mut cb };
    folder.tcx_only()
}

// 13. Valid: `Vec<&'a Body<'tcx>>` push + `&mut vec` coercion into `&mut [&'a Body<'tcx>]` returning `'tcx`.
pub fn valid_vec_ref_elem_extract_tcx<'tcx>(tcx: &'tcx i32) -> &'tcx i32 {
    let local_body = Body { tcx, count: 1 };
    let mut v: Vec<&Body<'tcx>> = Vec::new();
    v.push(&local_body);
    helper_extract_tcx(&mut v)
}

// 14. Unsound: returning `&'a Body<'tcx>` borrowed from `local_body` via `Vec<&Body<'tcx>>` -> E0515.
pub fn invalid_vec_ref_elem_extract_outer<'a, 'tcx>(tcx: &'tcx i32) -> &'a Body<'tcx> {
    let local_body = Body { tcx, count: 1 };
    let mut v: Vec<&Body<'tcx>> = Vec::new();
    v.push(&local_body);
    helper_extract_outer(&v)
}

// 15. Valid (`generics.rs:239` pattern): `Option<&'a [i32]>::iter().flat_map(|s| s.iter()).peekable()` + `match (a.peek(), b.peek())`.
pub fn valid_option_iter_flat_map_peekable<'a>(
    a: Option<&'a [i32]>,
    b: Option<&'a [i32]>,
) -> Option<(&'a i32, &'a i32)> {
    let mut it1 = a.iter().flat_map(|s| s.iter()).peekable();
    let mut it2 = b.iter().flat_map(|s| s.iter()).peekable();
    match (it1.peek(), it2.peek()) {
        (Some(&x), Some(&y)) => Some((x, y)),
        _ => None,
    }
}

// 16. Unsound: `Option<&[i32]>::iter().flat_map(|s| s.iter()).peekable()` over local `Vec` -> E0515.
pub fn invalid_option_iter_flat_map_peekable_local<'a>() -> Option<&'a i32> {
    let local = vec![1i32, 2i32];
    let opt = Some(local.as_slice());
    let mut it = opt.iter().flat_map(|s| s.iter()).peekable();
    if let Some(&x) = it.peek() {
        return Some(x);
    }
    None
}

// 17. Valid: `Vec::drain(..)` yields `T` (`INNER`) without borrowing `vec` after `drain` drops.
pub fn valid_drain_releases_vec<'a>(mut v: Vec<&'a i32>) -> Option<&'a i32> {
    let first = v.drain(..).next();
    drop(v);
    first
}

// 18. Valid: `impl Iterator<Item = &'tcx i32> + 'a` splits `Item` (`'tcx`) from capture bound (`'a`).
pub fn valid_impl_iter_split_return<'tcx>(data: &'tcx [i32]) -> Option<&'tcx i32> {
    let local = 3i32;
    helper_make_iter(&local, data).next()
}

// 19. Valid: `for (a, b) in local.iter().zip(out.iter())` keeps tuple components separate.
pub fn valid_for_zip_destructure<'a>(out: &'a [i32]) -> Option<&'a i32> {
    let local = [1i32, 2i32];
    for (a, b) in local.iter().zip(out.iter()) {
        if *a > 0 {
            return Some(b);
        }
    }
    None
}

// 20. Unsound: returning `a` from `local.iter().zip(out.iter())` -> E0515.
pub fn invalid_for_zip_return_local<'a>(out: &'a [i32]) -> Option<&'a i32> {
    let local = [1i32, 2i32];
    for (a, _b) in local.iter().zip(out.iter()) {
        return Some(a);
    }
    None
}

// 21. Valid: `let (a, b) = match flag { ... => { (&local, out) } }` destructures per-slot across match blocks.
pub fn valid_let_tuple_match_block<'a>(flag: bool, out: &'a i32) -> &'a i32 {
    let local = 9i32;
    let (a, b) = match flag {
        true => {
            (&local, out)
        }
        false => {
            (&local, out)
        }
    };
    let _ = *a;
    b
}

// 22. Unsound: returning `a` (`&local`) from `let (a, b) = match ... { ... => { (&local, out) } }` -> E0515.
pub fn invalid_let_tuple_match_block_local<'a>(flag: bool, out: &'a i32) -> &'a i32 {
    let local = 9i32;
    let (a, _b) = match flag {
        true => {
            (&local, out)
        }
        false => {
            (&local, out)
        }
    };
    a
}

// 23. Valid (`node_ty` pattern): `RefCell<ResultsHolder<'tcx>>::borrow().table().get(k)` splits `'ref` (`TOP`) from `'tcx` (`INNER`).
pub fn valid_refcell_table_view_get<'tcx>(
    cell: &RefCell<ResultsHolder<'tcx>>,
    k: u32,
) -> Option<&'tcx i32> {
    match cell.borrow().table().get(k) {
        Some(&v) => Some(v),
        None => None,
    }
}

// 24. Unsound: returning `&'a &'tcx i32` without peeling the outer `&` borrowed from temp `Ref` -> E0515.
pub fn invalid_refcell_table_view_get_outer_ref<'a, 'tcx>(
    cell: &'a RefCell<ResultsHolder<'tcx>>,
    k: u32,
) -> Option<&'a &'tcx i32> {
    cell.borrow().table().get(k)
}

// 25. Valid (`suggestions.rs:861` pattern): `[&[a, b], tail].concat()` clones `&'tcx i32` without borrowing temp array.
pub fn valid_slice_concat_ref_elem<'tcx>(a: &'tcx i32, b: &'tcx i32, tail: &[&'tcx i32]) -> Vec<&'tcx i32> {
    [&[a, b][..], tail].concat()
}

// 26. Unsound: `[&[&local][..]].concat()` returning `Vec<&'a i32>` referencing local -> E0515.
pub fn invalid_slice_concat_local_elem<'a>() -> Vec<&'a i32> {
    let local = 42i32;
    [&[&local][..]].concat()
}

// 27. Valid (`makima` `tool_dispatch.rs:394` & `tickets.rs:278`): `race(async { .. }, async { .. deadline .. }).await`
//     keeps `&deadline` in `INNER` and does not leak it out of `.await` into `Result<&'a i32, &'static str>`.
pub async fn valid_async_block_race_local_capture<'a>(
    out: &'a i32,
    deadline: Option<u64>,
) -> Result<&'a i32, &'static str> {
    match deadline {
        Some(deadline) => {
            helper_race(
                async { Ok(out) },
                async {
                    let _ = &deadline;
                    Err("timeout")
                },
            )
            .await
        }
        None => Ok(out),
    }
}

// 28. Valid (`makima` `async_task.rs:224` & `server.rs:252,259`): `let` async blocks composed with `or`/`zip`
//     release non-escaping `IMM` captures when `.await` finishes, before the inner block exits.
pub async fn valid_async_block_let_or_zip<'a>(out: &'a i32) -> (&'a i32, u64) {
    let cancel = 1u64;
    let cancelled = async {
        let _ = &cancel;
        "cancelled"
    };
    let timed_out = async { "timeout" };
    let _msg = helper_race(timed_out, cancelled).await;
    {
        let generation = 7u64;
        let reader_ended = 9u64;
        let reader = async {
            let _ = &generation;
            out
        };
        let writer = helper_async_unit(3).or_else_fut(async {
            let _ = &reader_ended;
        });
        let (res, ()) = helper_zip(reader, writer).await;
        (res, generation)
    }
}

// 29. Unsound: awaiting an `async` block that returns `&local` -> E0515.
pub async fn invalid_async_block_await_return_local<'a>() -> &'a i32 {
    let local = 42i32;
    async { &local }.await
}

// 30. Unsound: `race` where one `async` block returns `&local` -> E0515.
pub async fn invalid_async_block_race_return_local<'a>(out: &'a i32) -> &'a i32 {
    let local = 42i32;
    helper_race(async { out }, async { &local }).await
}

// 31. Unsound: dropping a variable captured by an `async` block before `.await` -> E0505.
pub async fn invalid_async_block_drop_captured_before_await() -> i32 {
    let x = String::new();
    let f = async {
        let _ = &x;
        42
    };
    drop(x);
    f.await
}

// 32. Unsound: mutating a variable captured by an `async` block inside `race` before `.await` -> E0506.
pub async fn invalid_async_block_mutate_captured_before_await() -> i32 {
    let mut x = 1i32;
    let f = helper_race(async { 1 }, async {
        let _ = &x;
        2
    });
    x = 2;
    f.await
}

// 33. Unsound: returning an unawaited `async` block that borrows a local -> E0515.
pub fn invalid_async_block_escape_unawaited() -> impl Future<Output = i32> {
    let local = 1i32;
    async {
        let _ = &local;
        42
    }
}

// 34. Valid (`makima` `async_task.rs:224-232`): outer `let cancelled = async { .. }` captured by a later
//     sibling `async { Err(or(timed_out, cancelled).await) }` preserves the split across nested awaits.
pub async fn valid_async_block_captured_sibling_nested_or<'a>(
    out: &'a i32,
) -> Result<&'a i32, &'static str> {
    let cancel = 1u64;
    let timed_out = async { "timeout" };
    let cancelled = async {
        let _ = &cancel;
        "cancelled"
    };
    helper_race(
        async { Ok(out) },
        async { Err(helper_race(timed_out, cancelled).await) },
    )
    .await
}

// 35. Unsound: captured sibling `let cancelled = async { &cancel }` returning `&cancel` through nested `or` -> E0515.
pub async fn invalid_async_block_captured_sibling_return_local<'a>(
    out: &'a i32,
) -> Result<&'a i32, &'a u64> {
    let cancel = 1u64;
    let timed_out = async { &cancel };
    let cancelled = async { &cancel };
    helper_race(
        async { Ok(out) },
        async { Err(helper_race(timed_out, cancelled).await) },
    )
    .await
}

// 36. Valid (`tokio::join!` / `c76_tokio` pattern): `poll_fn(move |cx| ...)` capturing `Pin<&mut futures>`
//     releases `&mut futures` when `.await` completes while preserving inner `&'a i32` output.
pub async fn valid_poll_fn_tokio_join_pattern<'a>(out: &'a i32) -> &'a i32 {
    let res = {
        let mut futures = (DoneSlot(Some(out)),);
        let mut futures = unsafe { Pin::new_unchecked(&mut futures) };
        helper_poll_fn(move |_cx| {
            let slot = unsafe { &mut futures.as_mut().get_unchecked_mut().0 };
            Poll::Ready(slot.take_out())
        })
        .await
    };
    res
}

// 37. Unsound: `poll_fn` returning `&local` -> E0515.
pub async fn invalid_poll_fn_return_local<'a>() -> &'a i32 {
    let local = 42i32;
    helper_poll_fn(|_cx| Poll::Ready(&local)).await
}

// 38. Unsound: mutating a local captured by `poll_fn` before `.await` -> E0506.
pub async fn invalid_poll_fn_mutate_before_await() -> i32 {
    let mut local = 1i32;
    let f = helper_poll_fn(|_cx| Poll::Ready(local));
    local = 2;
    f.await
}

// 39. Valid (exact `tokio::join!` / `c76_tokio` macro expansion): `let (fut, ..) = &mut futures;` where
//     `futures: &mut (DoneSlot<&'a i32>,)` cancels the outer `&mut` against `padj = 2` so `'futures` stays in `TOP`.
pub async fn valid_tokio_join_exact_double_ref_pat<'a>(out: &'a i32) -> &'a i32 {
    let res = {
        let mut futures = (DoneSlot(Some(out)),);
        let mut futures = &mut futures;
        helper_poll_fn(move |_cx| {
            let (fut, ..) = &mut futures;
            let fut = unsafe { Pin::new_unchecked(fut) };
            Poll::Ready(fut.take_out_pin())
        })
        .await
    };
    res
}

// 40. Unsound: returning `&mut DoneSlot` projected via `let (fut, ..) = &mut futures;` out of `poll_fn` -> E0515.
pub async fn invalid_tokio_join_double_ref_pat_escape<'a>(out: &'a i32) -> &'a mut DoneSlot<&'a i32> {
    let mut futures = (DoneSlot(Some(out)),);
    let mut futures = &mut futures;
    helper_poll_fn(move |_cx| {
        let (fut, ..) = &mut futures;
        Poll::Ready(fut)
    })
    .await
}

pub struct Tick {
    pub val: i32,
}
impl Tick {
    pub fn read(&self) -> i32 { self.val }
    pub fn mutate(&mut self) { self.val += 1; }
}

pub trait HelperTryFuture {
    type Ok;
    type Error;
}
impl<F, T, E> HelperTryFuture for F
where
    F: Future<Output = Result<T, E>>,
{
    type Ok = T;
    type Error = E;
}

pub struct HelperJoinAll<F: Future>(Vec<F>);
impl<F: Future> Future for HelperJoinAll<F> {
    type Output = Vec<F::Output>;
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Pending
    }
}
pub fn helper_join_all<I>(iter: I) -> HelperJoinAll<I::Item>
where
    I: IntoIterator,
    I::Item: Future,
{
    HelperJoinAll(iter.into_iter().collect())
}

pub struct HelperTryJoinAll<F: HelperTryFuture>(Vec<F>);
impl<F: HelperTryFuture> Future for HelperTryJoinAll<F> {
    type Output = Result<Vec<F::Ok>, F::Error>;
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Pending
    }
}
pub fn helper_try_join_all<I>(iter: I) -> HelperTryJoinAll<I::Item>
where
    I: IntoIterator,
    I::Item: HelperTryFuture,
{
    HelperTryJoinAll(iter.into_iter().collect())
}

pub struct HelperSelectAll<F: Future>(Vec<F>);
impl<F: Future> Future for HelperSelectAll<F> {
    type Output = (F::Output, usize, Vec<F>);
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Pending
    }
}
pub fn helper_select_all<I>(iter: I) -> HelperSelectAll<I::Item>
where
    I: IntoIterator,
    I::Item: Future,
{
    HelperSelectAll(iter.into_iter().collect())
}

pub async fn helper_async_work(item: i32, base: &Tick) -> i32 {
    item + base.read()
}

// 41. Valid (exact `coda-session` `join_all` pattern): `join_all(items.into_iter().map(|item| async move { ... base ... })).await`
//     releases `base = &tick` once `.await` completes so `tick.mutate()` succeeds.
pub async fn valid_join_all_map_async_move_releases_base(items: Vec<i32>) -> Vec<i32> {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let out = helper_join_all(items.into_iter().map(|item| async move { item + base.read() })).await;
    tick.mutate();
    let _ = tick.val;
    out
}

// 42. Valid: `try_join_all` over `.map(|item| async move { Ok(base.read()) }).await` releases `base`.
pub async fn valid_try_join_all_map_async_move_releases_base(items: Vec<i32>) -> Result<Vec<i32>, u32> {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let out = helper_try_join_all(items.into_iter().map(|item| async move { Ok::<i32, u32>(item + base.read()) })).await?;
    tick.mutate();
    Ok(out)
}

// 43. Valid: `join_all(items.iter().map(|item| async move { *item + 1 })).await` releases `items` borrow.
pub async fn valid_join_all_iter_map_releases_items(mut items: Vec<i32>) -> Vec<i32> {
    let out = helper_join_all(items.iter().map(|item| async move { *item + 1 })).await;
    items.push(42);
    out
}

// 44. Valid: `let futs: Vec<_> = items.into_iter().map(|item| async move { ... base ... }).collect(); join_all(futs).await`.
pub async fn valid_join_all_collected_vec_releases_base(items: Vec<i32>) -> Vec<i32> {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let futs: Vec<_> = items.into_iter().map(|item| async move { item + base.read() }).collect();
    let out = helper_join_all(futs).await;
    tick.mutate();
    out
}

// 45. Valid: `Vec::push` of `async move` blocks passed to `join_all(futs).await` releases `base`.
pub async fn valid_join_all_pushed_vec_releases_base(items: Vec<i32>) -> Vec<i32> {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let mut futs = Vec::new();
    for item in items {
        futs.push(async move { item + base.read() });
    }
    let out = helper_join_all(futs).await;
    tick.mutate();
    out
}

// 46. Valid: chained `.take(2)` on `.map(|item| async move { ... base ... })` passed to `join_all`.
pub async fn valid_join_all_map_take_releases_base(items: Vec<i32>) -> Vec<i32> {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let out = helper_join_all(items.into_iter().map(|item| async move { item + base.read() }).take(2)).await;
    tick.mutate();
    out
}

// 47. Valid: array of `async move` blocks passed to `join_all([f1, f2]).await` releases `base`.
pub async fn valid_join_all_array_releases_base() -> Vec<i32> {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let f1 = async move { base.read() };
    let out = helper_join_all([f1]).await;
    tick.mutate();
    out
}

// 48. Valid: `join_all(items.into_iter().map(|item| helper_async_work(item, base))).await` (`async fn`) releases `base`.
pub async fn valid_join_all_map_async_fn_releases_base(items: Vec<i32>) -> Vec<i32> {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let out = helper_join_all(items.into_iter().map(|item| helper_async_work(item, base))).await;
    tick.mutate();
    out
}

// 49. Unsound: `async move` returns `base` (`&Tick`) in `Output`, then `tick.mutate()` while `out` is live -> E0502.
pub async fn invalid_join_all_map_returns_base(items: Vec<i32>) -> i32 {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let out = helper_join_all(items.into_iter().map(|_| async move { base })).await;
    tick.mutate();
    out[0].read()
}

// 50. Unsound: `tick.mutate()` before `join_all(...)` is awaited -> E0502.
pub async fn invalid_join_all_mutate_before_await(items: Vec<i32>) -> Vec<i32> {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let fut = helper_join_all(items.into_iter().map(|item| async move { item + base.read() }));
    tick.mutate();
    fut.await
}

// 51. Unsound: taking an unawaited future via `.next()` and mutating `tick` before `f.await` -> E0502.
pub async fn invalid_map_async_next_mutate_before_await(items: Vec<i32>) -> i32 {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let mut it = items.into_iter().map(|item| async move { item + base.read() });
    let f = it.next().unwrap();
    tick.mutate();
    f.await
}

// 52. Unsound: `join_all(items.iter().map(|item| async move { item })).await` returns `&i32` borrowing `items` -> E0502.
pub async fn invalid_join_all_iter_map_returns_item(mut items: Vec<i32>) -> i32 {
    let out = helper_join_all(items.iter().map(|item| async move { item })).await;
    items.push(42);
    *out[0]
}

// 53. Unsound: `select_all` returns `(F::Output, usize, Vec<F>)` containing unawaited futures borrowing `tick` -> E0502.
pub async fn invalid_select_all_returns_unawaited_futures(items: Vec<i32>) -> usize {
    let mut tick = Tick { val: 1 };
    let base = &tick;
    let out = helper_select_all(items.into_iter().map(|item| async move { item + base.read() })).await;
    tick.mutate();
    out.2.len()
}

// 54. Unsound: mutating `tick` while an `async fn` future borrowing `&tick` is still unawaited -> E0502.
pub async fn invalid_async_fn_mutate_before_await() -> i32 {
    let mut tick = Tick { val: 1 };
    let f = helper_async_work(1, &tick);
    tick.mutate();
    f.await
}

// 55. Valid (`pin_mut!` pattern): `Pin::new_unchecked(&mut fut).await` releases both `&mut fut` and `&tick`
//     captures while returning unrelated `&'a i32`.
pub async fn valid_pin_mut_await_releases_local<'a>(out_ref: &'a i32) -> &'a i32 {
    let mut tick = Tick { val: 1 };
    let res = {
        let mut fut = async {
            let _ = tick.read();
            out_ref
        };
        let fut = unsafe { Pin::new_unchecked(&mut fut) };
        fut.await
    };
    tick.mutate();
    res
}

// 56. Valid (`tokio::pin!` + `as_mut().await`): `fut.as_mut().await` releases `&mut fut` and `&tick`.
pub async fn valid_pin_as_mut_await_releases_local<'a>(out_ref: &'a i32) -> &'a i32 {
    let mut tick = Tick { val: 1 };
    let res = {
        let mut fut = async {
            let _ = tick.read();
            out_ref
        };
        let mut fut = unsafe { Pin::new_unchecked(&mut fut) };
        fut.as_mut().await
    };
    tick.mutate();
    res
}

// 57. Unsound: `Pin::new_unchecked(&mut fut).await` where `async` returns `&tick` -> E0515.
pub async fn invalid_pin_mut_await_returns_local<'a>() -> &'a i32 {
    let tick = Tick { val: 1 };
    let mut fut = async { &tick.val };
    let fut = unsafe { Pin::new_unchecked(&mut fut) };
    fut.await
}

// 58. Unsound: mutating `tick` before `Pin::new_unchecked(&mut fut).await` -> E0502.
pub async fn invalid_pin_mut_mutate_before_await<'a>(out_ref: &'a i32) -> &'a i32 {
    let mut tick = Tick { val: 1 };
    let mut fut = async {
        let _ = tick.read();
        out_ref
    };
    let fut = unsafe { Pin::new_unchecked(&mut fut) };
    tick.mutate();
    fut.await
}

pub struct Pair2 {
    pub a: i32,
    pub b: i32,
}

#[repr(C)]
pub union PairUnion {
    pub a: i32,
    pub b: i32,
}

// 59. Valid (Rust 2021 disjoint closure captures): `&mut s.a` in closure while mutating `s.b` outside.
pub fn valid_disjoint_field_mut_closure_capture() -> i32 {
    let mut s = Pair2 { a: 1, b: 2 };
    let mut f = || {
        s.a += 1;
    };
    s.b += 10;
    f();
    s.a + s.b
}

// 60. Unsound: `&mut s.a` in closure while reading `s.a` outside before calling `f()` -> E0503.
pub fn invalid_same_field_mut_closure_capture() -> i32 {
    let mut s = Pair2 { a: 1, b: 2 };
    let mut f = || {
        s.a += 1;
    };
    let x = s.a;
    f();
    x
}

// 61. Unsound: closure captures `u.a` mutably while outside reads `u.b` on the same union -> E0503.
pub fn invalid_union_field_mut_closure_capture() -> i32 {
    let mut u = PairUnion { a: 1 };
    let mut f = || unsafe {
        u.a += 1;
    };
    let x = unsafe { u.b };
    f();
    x
}

// 62. Valid: `Ref::map(cell.borrow(), |p| &p.a)` with non-escaping local read in closure.
pub fn valid_ref_map_releases_closure_capture() -> i32 {
    let cell = RefCell::new(Pair2 { a: 7, b: 8 });
    let local = 10i32;
    let r = core::cell::Ref::map(cell.borrow(), |p| {
        let _ = &local;
        &p.a
    });
    drop(local);
    *r
}

pub struct BorrowGuard<'a>(pub &'a String);
impl Drop for BorrowGuard<'_> {
    fn drop(&mut self) {
        let _ = self.0.len();
    }
}

// 63. Valid: two-phase borrow `v.push(v.len())`.
pub fn valid_two_phase_vec_push_len() -> usize {
    let mut v = Vec::new();
    v.push(v.len());
    v.len()
}

// 64. Unsound: nested `&mut` inside two-phase call `v.push({ v.push(1); 2 })` -> E0499.
pub fn invalid_two_phase_nested_mut() -> usize {
    let mut v = Vec::new();
    v.push({
        v.push(1);
        2
    });
    v.len()
}

// 65. Valid: `slice::split_at_mut` splits outer `'a` (`TOP`) from inner `&'tcx` (`INNER`).
pub fn valid_split_at_mut_releases_slice<'a>(outer: &'a i32) -> &'a i32 {
    let mut arr = [outer, outer];
    let (l, r) = arr.split_at_mut(1);
    let _ = r[0];
    let out = l[0];
    arr[0] = outer;
    out
}

// 66. Unsound: `slice::split_at_mut` returning `&local` read through `l[0]` -> E0515.
pub fn invalid_split_at_mut_returns_local<'a>() -> &'a i32 {
    let local = 42i32;
    let mut arr = [&local, &local];
    let (l, _) = arr.split_at_mut(1);
    l[0]
}

// 67. Valid: `RefMut::map_split` allows independent mutable access to disjoint fields.
pub fn valid_ref_mut_map_split_disjoint() -> i32 {
    let cell = RefCell::new(Pair2 { a: 1, b: 2 });
    let (mut a, mut b) = core::cell::RefMut::map_split(cell.borrow_mut(), |p| (&mut p.a, &mut p.b));
    *a += 10;
    *b += 20;
    *a + *b
}

// 68. Unsound: `RefMut::map_split` leaking `&local` stored in `RefCell` -> E0515.
pub fn invalid_ref_mut_map_split_returns_local<'a>() -> &'a i32 {
    let local = 42i32;
    let cell = RefCell::new((&local, &local));
    let (a, _) = core::cell::RefMut::map_split(cell.borrow_mut(), |p| (&mut p.0, &mut p.1));
    *a
}

// 69. Unsound: `Option::map` forwarding `&local` through its parameter -> E0515.
pub fn invalid_option_map_returns_local_param<'a>() -> Option<&'a i32> {
    let local = 42i32;
    Some(&local).map(|x| x)
}

// 70. Valid: `Option::map` whose closure ignores its `&local` parameter (`param_mask == 0`).
pub fn valid_option_map_ignores_local_param<'a>(outer: &'a i32) -> Option<&'a i32> {
    let local = 42i32;
    let out = Some(&local).map(|_| outer);
    drop(local);
    out
}

// 71. Unsound: `Result::map` returning captured `&local` -> E0515.
pub fn invalid_result_map_returns_local_capture<'a>() -> Result<&'a i32, ()> {
    let local = 42i32;
    Result::<i32, ()>::Ok(1).map(|_| &local)
}

// 72. Unsound: `Ref::map` forwarding `&local` stored in `RefCell` -> E0515.
pub fn invalid_ref_map_returns_local<'a>() -> &'a i32 {
    let local = 42i32;
    let cell = RefCell::new(&local);
    let r = core::cell::Ref::map(cell.borrow(), |x| x);
    *r
}

// 73. Valid: match guard reading `&opt` while arm binds `ref mut v`.
pub fn valid_match_guard_borrows_scrutinee(mut opt: Option<i32>) -> i32 {
    match opt {
        Some(ref mut v) if opt.is_some() => {
            *v += 1;
            *v
        }
        _ => 0,
    }
}

// 74. Unsound: match guard mutating scrutinee `opt = None` while `opt` is matched -> E0506.
pub fn invalid_match_guard_mutates_scrutinee(mut opt: Option<i32>) -> i32 {
    match opt {
        Some(ref v) if {
            opt = None;
            true
        } => *v,
        _ => 0,
    }
}

// 75. Unsound: `Option<BorrowGuard<'_>>` drops `BorrowGuard` at scope exit after `drop(s)` -> E0505.
pub fn invalid_option_drop_guard_borrows_moved() {
    let s = String::new();
    let _g = Some(BorrowGuard(&s));
    drop(s);
}

// 76. Valid: `ManuallyDrop<BorrowGuard<'_>>` does not run `Drop`, so `drop(s)` is legal.
pub fn valid_manually_drop_guard_allows_move() {
    let s = String::new();
    let _g = core::mem::ManuallyDrop::new(BorrowGuard(&s));
    drop(s);
}

// 77. Valid: `async` + `let-else` releasing local borrow before mutating.
pub async fn valid_async_let_else_releases_local(opt: Option<i32>) -> i32 {
    let mut tick = Tick { val: 1 };
    let v = {
        let base = &tick;
        let Some(x) = opt else { return 0 };
        async move { x + base.read() }.await
    };
    tick.mutate();
    v + tick.val
}

// 78. Valid: nested `FnMut` closures mutating disjoint struct fields.
pub fn valid_nested_fn_mut_disjoint_fields() -> i32 {
    let mut s = Pair2 { a: 1, b: 2 };
    let mut f = || {
        s.a += 1;
    };
    let mut g = || {
        s.b += 2;
    };
    f();
    g();
    s.a + s.b
}

pub struct VersionTable<'data>(pub &'data [u8]);
pub struct VersionEntry<'svt, 'data> {
    pub _table: &'svt VersionTable<'data>,
    pub file: Option<&'data [u8]>,
}
impl<'data> VersionTable<'data> {
    pub fn version<'svt>(&'svt self) -> Option<VersionEntry<'svt, 'data>> {
        Some(VersionEntry { _table: self, file: Some(self.0) })
    }
}
impl<'data> VersionEntry<'_, 'data> {
    pub fn file(&self) -> Option<&'data [u8]> {
        self.file
    }
}

// 79. Valid (`object::read::elf::file::imports` pattern): `svt.version().and_then(|v| v.file())`
//     extracts `'data` (`INNER`) only without keeping local `versions` (`TOP`) borrowed.
pub fn valid_option_and_then_inner_only<'data>(data: &'data [u8]) -> Option<&'data [u8]> {
    let versions = Some(VersionTable(data));
    if let Some(svt) = versions.as_ref() {
        svt.version().and_then(|v| v.file())
    } else {
        None
    }
}

// 80. Unsound: `svt.version().and_then(|v| Some(v))` returns `VersionEntry` borrowing local `versions` -> E0515.
pub fn invalid_option_and_then_returns_outer<'data>(data: &'data [u8]) -> Option<VersionEntry<'data, 'data>> {
    let versions = Some(VersionTable(data));
    if let Some(svt) = versions.as_ref() {
        svt.version().and_then(|v| Some(v))
    } else {
        None
    }
}

// 81. Unsound: `async` + `let-else` returning reference to local in `else` branch -> E0515.
pub async fn invalid_async_let_else_returns_local<'a>(opt: Option<&'a i32>) -> &'a i32 {
    let local = 7i32;
    let Some(x) = opt else { return &local };
    x
}

// 82. Valid (`tokio::select!`-style loop): borrowing `tick` across `.await`, then mutating `tick` each iteration.
pub async fn valid_loop_await_releases_mut_borrow() -> i32 {
    let mut tick = Tick { val: 0 };
    let mut i = 0;
    while i < 3 {
        let v = helper_async_work(i, &tick).await;
        tick.mutate();
        i = v + 1;
    }
    tick.val
}

// 83. Unsound: holding an unawaited future borrowing `tick` across a loop mutation -> E0502.
pub async fn invalid_loop_held_future_mutates_across_iter() -> i32 {
    let mut tick = Tick { val: 0 };
    let pending = helper_async_work(1, &tick);
    for _ in 0..2 {
        tick.mutate();
    }
    pending.await
}

pub struct DropCtxt<'tcx>(pub &'tcx i32);
impl Drop for DropCtxt<'_> {
    fn drop(&mut self) {
        let _ = *self.0;
    }
}
pub struct NormFolder<'a, Ctx, F> {
    pub ctx: &'a Ctx,
    pub universes: Vec<Option<u32>>,
    pub normalize: F,
}
impl<'a, Ctx, F: FnMut(i32)> NormFolder<'a, Ctx, F> {
    pub fn new(ctx: &'a Ctx, universes: Vec<Option<u32>>, normalize: F) -> Self {
        Self { ctx, universes, normalize }
    }
    pub fn run(&mut self, x: i32) {
        (self.normalize)(x);
    }
}
pub struct OwningFolder<G, F> {
    pub guard: Option<G>,
    pub normalize: F,
}

// 84. Valid (`rustc_trait_selection::solve::normalize` `NormalizationFolder` pattern): `NormFolder<'a, DropCtxt<'tcx>, F>`
//     holds `&'a DropCtxt<'tcx>` by reference (not owned), a `Vec<Option<u32>>`, and a closure capturing `&mut stalled_goals`;
//     dropping `folder` runs no borrowing `Drop`, so `stalled_goals` can be moved right after `folder.run(...)`.
pub fn valid_ref_drop_adt_folder_releases_closure_capture<'tcx>(ctx: &DropCtxt<'tcx>) -> Vec<i32> {
    let mut stalled_goals = vec![];
    let mut folder = NormFolder::new(ctx, vec![None], |x| {
        stalled_goals.push(x + *ctx.0);
    });
    folder.run(1);
    stalled_goals.into_iter().collect()
}

// 85. Unsound: `OwningFolder<BorrowGuard<'s>, F>` owns `Option<BorrowGuard<'s>>` in a struct field, so
//     dropping `f` at scope exit accesses `&s` -> E0505 on moving `s`.
pub fn invalid_owned_drop_guard_folder_blocks_move() -> String {
    let s = String::from("hello");
    let mut out = vec![];
    let mut f = OwningFolder {
        guard: Some(BorrowGuard(&s)),
        normalize: |x: i32| out.push(x),
    };
    (f.normalize)(1);
    s
}

// 86. Valid: interior mutability via multiple shared `&Cell<i32>` references mutating via `set`.
pub fn valid_cell_shared_refs_mutate() -> i32 {
    let cell = core::cell::Cell::new(1i32);
    let r1 = &cell;
    let r2 = &cell;
    r1.set(r2.get() + 10);
    r2.get()
}

// 87. Unsound: shared `&Cell<i32>` + exclusive `&mut Cell<i32>` still conflicts -> E0502.
pub fn invalid_cell_shared_and_mut_conflict() -> i32 {
    let mut cell = core::cell::Cell::new(1i32);
    let r = &cell;
    let m = cell.get_mut();
    *m += r.get();
    *m
}

// 88. Unsound: `Cell::set` writing `&local` into `&Cell<&'a i32>` parameter -> E0597.
pub fn invalid_cell_set_local_param<'a>(cell: &core::cell::Cell<&'a i32>) {
    let local = 42i32;
    cell.set(&local);
}

// 89. Unsound: `Cell::set` writing `&local` into outer local `Cell<&i32>` read after block -> E0597.
pub fn invalid_cell_set_local_escapes_block() -> i32 {
    let outer = 1i32;
    let cell = core::cell::Cell::new(&outer);
    {
        let local = 42i32;
        cell.set(&local);
    }
    *cell.get()
}

// 90. Unsound: `RefCell::replace` writing `&local` into outer `RefCell<&i32>` read after block -> E0597.
pub fn invalid_refcell_replace_local_escapes() -> i32 {
    let outer = 1i32;
    let cell = RefCell::new(&outer);
    {
        let local = 42i32;
        let _ = cell.replace(&local);
    }
    **cell.borrow()
}

// 91. Unsound: `OnceCell::set` writing `&local` into outer `OnceCell<&i32>` read after block -> E0597.
pub fn invalid_once_cell_set_local_escapes() -> i32 {
    let cell = core::cell::OnceCell::new();
    {
        let local = 42i32;
        let _ = cell.set(&local);
    }
    **cell.get().unwrap()
}

// 92. Valid: slice-pattern split mutable borrow `if let [a, b @ .., c] = slice`.
pub fn valid_slice_pat_split_mut_head_mid_tail(s: &mut [i32]) -> usize {
    if let [a, b @ .., c] = s {
        *a += 1;
        *c += 2;
        b.len() + (*a + *c) as usize
    } else {
        0
    }
}

// 93. Valid: array-pattern split mutable borrow `let [a, b @ .., c] = &mut arr`.
pub fn valid_array_pat_split_mut_head_mid_tail() -> i32 {
    let mut arr = [1, 2, 3, 4];
    let [a, b @ .., c] = &mut arr;
    *a += 10;
    *c += 20;
    b[0] += *a + *c;
    arr[1]
}

// 94. Unsound: two separate slice patterns `[a, ..]` and `[.., c]` can overlap when `s.len() == 1` -> E0499.
pub fn invalid_two_slice_pats_overlap_head_tail(s: &mut [i32]) -> i32 {
    if let [a, ..] = &mut *s {
        if let [.., c] = &mut *s {
            *a += *c;
            return *a;
        }
    }
    0
}

// 95. Valid: two-phase borrow on overloaded `IndexMut` (`v[v.len() - 1] = 42`).
pub fn valid_vec_index_mut_two_phase_len() -> i32 {
    let mut v = vec![1, 2, 3];
    v[v.len() - 1] = 42;
    v[2]
}

// 96. Unsound: nested `&mut v` inside `IndexMut` index expression `v[{ v.push(4); 0 }] = 42` -> E0499.
pub fn invalid_vec_index_mut_nested_push() -> i32 {
    let mut v = vec![1, 2, 3];
    v[{
        v.push(4);
        0
    }] = 42;
    v[0]
}

// 97. Valid: closure reborrowing `&mut i32` arg and two-phase method chain.
pub fn valid_closure_reborrow_mut_arg() -> i32 {
    let mut v = vec![10i32, 20];
    let mut add = |x: &mut i32, d: i32| *x += d;
    let n = v.len() as i32;
    add(&mut v[0], n);
    v[0]
}

// 98. Valid: `BorrowGuard` declared after `s` drops before `s` (reverse declaration order).
pub fn valid_drop_guard_declaration_order() {
    let s = String::from("ok");
    let _g = BorrowGuard(&s);
}

// 99. Unsound: `BorrowGuard` declared BEFORE `s` drops after `s` -> E0597.
pub fn invalid_drop_guard_reverse_declaration_order() {
    let _g;
    let s = String::from("bad");
    _g = BorrowGuard(&s);
}

// 100. Unsound: `Pin<Box<BorrowGuard<'_>>>` declared BEFORE `s` drops `BorrowGuard` after `s` -> E0597.
pub fn invalid_pin_box_drop_guard_reverse_order() {
    let _p;
    let s = String::from("bad");
    _p = Pin::new(Box::new(BorrowGuard(&s)));
}

// 101. Valid: `Pin<&String>` declared BEFORE `s` has no borrowing `Drop`, so NLL allows it.
pub fn valid_pin_ref_reverse_order() {
    let _p;
    let s = String::from("ok");
    _p = Pin::new(&s);
}

// 102. Valid: writing through `*mut i32` behind a shared `&*mut i32` inside `unsafe`.
pub fn valid_raw_mut_write_through_shared_ref() -> i32 {
    let mut x = 1i32;
    let p: *mut i32 = &mut x;
    let r: &*mut i32 = &p;
    unsafe {
        **r = 2;
    }
    x
}

// 103. Unsound: writing through `*const i32` inside `unsafe` -> E0594.
pub fn invalid_raw_const_write() -> i32 {
    let x = 1i32;
    let p: *const i32 = &x;
    unsafe {
        *p = 2;
    }
    x
}

// 104. Unsound: `&raw mut x` while shared borrow `&x` is still live -> E0502.
pub fn invalid_raw_mut_while_shared_borrow_live() -> i32 {
    let mut x = 1i32;
    let r = &x;
    let _p = &raw mut x;
    *r
}

// 105. Unsound: storing `&local` through `&mut &'a i32` parameter -> E0597.
pub fn invalid_mut_ref_param_store_local<'a>(out: &mut &'a i32) {
    let local = 42i32;
    *out = &local;
}

// 106. Valid (`rustc_hir_typeck::expr_use_visitor::cat_pattern` pattern): reassigning covariant by-value
//      `mut` parameters (`mut r: &'a i32`, `mut body: Body<'tcx>`) with a shorter local borrow that ends
//      before the local is dropped does NOT escape back to the caller.
pub fn valid_covariant_mut_param_reassign_shorter_ref<'tcx>(mut r: &'tcx i32, mut body: Body<'tcx>) -> i32 {
    let local = 99i32;
    r = &local;
    body = Body { tcx: &local, count: body.count };
    let out = *r + *body.tcx;
    drop(local);
    out
}

pub struct MutRefHolder<'a, 'b> {
    pub out: &'a mut &'b i32,
}

// 107. Unsound: storing `&local` through struct-wrapped `&mut &'b i32` parameter -> E0597.
pub fn invalid_struct_wrapped_mut_ref_param_store_local<'a, 'b>(h: MutRefHolder<'a, 'b>) {
    let local = 42i32;
    *h.out = &local;
}

#[derive(Clone, Copy)]
pub struct PairNum<U, B>(pub U, pub B);

// 108. Valid (`typenum 1.20.1` `GetBit`/`PrivateDivIf` pattern): `where PairNum<Ui, Bi>: Copy`
//      makes `PairNum<Ui, Bi>` `Copy` even when `Ui`/`Bi` are unconstrained type params.
pub fn valid_typenum_compound_adt_copy_where_bound<Ui, Bi>(i: &PairNum<Ui, Bi>) -> (PairNum<Ui, Bi>, PairNum<Ui, Bi>)
where
    PairNum<Ui, Bi>: Copy,
{
    let a = *i;
    (a, a)
}

// 109. Unsound: without `where PairNum<Ui, Bi>: Copy`, deref-moving `*i` fails -> E0507.
pub fn invalid_typenum_compound_adt_deref_without_copy<Ui, Bi>(i: &PairNum<Ui, Bi>) -> PairNum<Ui, Bi> {
    *i
}

// 110. Unsound: without `where PairNum<Ui, Bi>: Copy`, reusing `i` after move fails -> E0382.
pub fn invalid_typenum_compound_adt_reuse_without_copy<Ui, Bi>(i: PairNum<Ui, Bi>) -> (PairNum<Ui, Bi>, PairNum<Ui, Bi>) {
    (i, i)
}

pub enum ChainState<'a> {
    Linked { next: Option<&'a str> },
    Buffered { rest: std::vec::IntoIter<&'a str> },
}

pub struct Chain<'a> {
    pub state: ChainState<'a>,
}

// 111. Valid (`anyhow 1.0.105` `Chain::next_back` pattern): `match &mut c.state { Linked { mut next } => ... }`
//      binds `next` by value in edition 2021, releasing `&mut c.state` before `c.state = Buffered { rest }`.
pub fn valid_anyhow_chain_next_back_mut_field_rebind<'a>(c: &mut Chain<'a>) -> Option<&'a str> {
    match &mut c.state {
        ChainState::Linked { mut next } => {
            let mut rest = Vec::new();
            while let Some(s) = next {
                next = s.strip_prefix("a");
                rest.push(s);
            }
            let mut rest = rest.into_iter();
            let last = rest.next_back();
            c.state = ChainState::Buffered { rest };
            last
        }
        ChainState::Buffered { rest } => rest.next_back(),
    }
}

// 112. Unsound: without `mut`, `Linked { next }` binds `ref mut` on `c.state`, so assigning `c.state` while
//      `next` is still used afterwards must fail -> E0506.
pub fn invalid_match_mut_ref_field_assign_while_borrowed<'a>(c: &mut Chain<'a>) -> Option<&'a str> {
    match &mut c.state {
        ChainState::Linked { next } => {
            c.state = ChainState::Buffered { rest: Vec::new().into_iter() };
            *next
        }
        ChainState::Buffered { rest } => rest.next_back(),
    }
}
"#;

    let tmp_dir = std::env::temp_dir().join(format!("concorde_bck_52o_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp crate dir");
    let root = tmp_dir.join("lib.rs");
    std::fs::write(&root, src_code).expect("write temp lib.rs");

    let (library, strip) = sysroot_library();
    let t0 = Instant::now();
    let mut opts = Options::new(&library);
    opts.target = TargetSpec::HOST;
    opts.bodies = true;
    opts.threads = 4;
    opts.user = Some(UserCrate {
        name: "wave52o_bck_reg".into(),
        root: root.clone(),
        edition: 2021,
        ..UserCrate::default()
    });
    let front = run(&opts, t0).expect("front");
    let mut world = front.into_world().expect("world");
    let dump = prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let strips = vec![strip];
    let mut p = prep::prepare_world(&world, &dump, &strips, 4);
    let mut src = BodySrc::new(&world).expect("BodySrc");
    let defs: Vec<u32> = (0..p.sworld.defs.len() as u32)
        .filter(|&d| {
            matches!(p.sworld.kind(d), dk::FN | dk::ASSOC_FN)
                && p.facts.paths.get(d as usize).is_some_and(|s| s.starts_with("wave52o_bck_reg::"))
        })
        .collect();

    let refs = WorldRefs {
        corpus: &world.corpus,
        resolved: &world.resolved,
        ctx: &world.ctx,
        bodies: world.bodies.as_ref(),
        merged_old: &world.merged_old,
    };
    let batch = prep::prepare_batch(&mut world.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &defs, 4)
        .expect("prepare_batch");
    assert!(batch.fails.is_empty(), "prep failures: {:?}", batch.fails);
    drop(src);

    let body_defs: Vec<u32> = batch.bodies.iter().map(|b| b.def).collect();
    let later = EnvLater::new();
    let _ = later.set(Some(env::build_beside(&p.sworld, &p.tcx, &body_defs, 2)));
    let (typed_run, tcx) =
        run_typed_beside(&p.facts, &p.sworld, &p.tcx, batch.bodies, 4, 4000, 64, Some(&later));
    if let Some(Some((_, et))) = later.into_inner() {
        env::install(&mut p.sworld, et);
    }
    assert_eq!(typed_run.panics, 0);
    for (tb, v) in typed_run.typed.iter().zip(&typed_run.verdicts) {
        let path = p.facts.paths.get(tb.def as usize).map_or("?", String::as_str);
        assert!(matches!(v, Verdict::Clean), "typeck failed for {path}: {v:?}");
    }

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
    let cx = Cx {
        tys,
        f: &p.facts,
        w: &p.sworld,
        ar,
        show: std::env::var("CONCORDE_BORROWCK_SHOW").ok(),
        fn_calls: Cx::fn_calls(&p.facts),
        timing: false,
    };
    let bodies: Vec<Arc<_>> = typed_run.typed.into_iter().map(Arc::new).collect();
    let which = vec![true; bodies.len()];
    let (errors, _stats) = check_all(&cx, &bodies, &which, 4);

    let mut got: BTreeMap<String, Vec<u16>> = BTreeMap::new();
    for be in &errors {
        let path = p.facts.paths.get(be.def as usize).cloned().unwrap_or_default();
        let entry = got.entry(path).or_default();
        for e in &be.errors {
            entry.push(e.code);
        }
    }

    let expected: &[(&str, &[u16])] = &[
        ("wave52o_bck_reg::valid_at_pat_copy_sub", &[]),
        ("wave52o_bck_reg::invalid_at_pat_non_copy_sub", &[382]),
        ("wave52o_bck_reg::valid_ref_mut_at_some_copy", &[]),
        ("wave52o_bck_reg::valid_refcell_map_get_double_deref", &[]),
        ("wave52o_bck_reg::invalid_refcell_map_get_local", &[515]),
        ("wave52o_bck_reg::valid_result_as_ref_peel", &[]),
        ("wave52o_bck_reg::valid_cb_non_escaping_capture", &[]),
        ("wave52o_bck_reg::invalid_cb_returning_local", &[515]),
        ("wave52o_bck_reg::valid_multi_region_elaborate", &[]),
        ("wave52o_bck_reg::invalid_multi_region_mutate_while_cursor_live", &[502]),
        ("wave52o_bck_reg::invalid_multi_region_return_local_cursor", &[515]),
        ("wave52o_bck_reg::valid_dyn_fn_field_struct", &[]),
        ("wave52o_bck_reg::valid_vec_ref_elem_extract_tcx", &[]),
        ("wave52o_bck_reg::invalid_vec_ref_elem_extract_outer", &[515]),
        ("wave52o_bck_reg::valid_option_iter_flat_map_peekable", &[]),
        ("wave52o_bck_reg::invalid_option_iter_flat_map_peekable_local", &[515]),
        ("wave52o_bck_reg::valid_drain_releases_vec", &[]),
        ("wave52o_bck_reg::valid_impl_iter_split_return", &[]),
        ("wave52o_bck_reg::valid_for_zip_destructure", &[]),
        ("wave52o_bck_reg::invalid_for_zip_return_local", &[515]),
        ("wave52o_bck_reg::valid_let_tuple_match_block", &[]),
        ("wave52o_bck_reg::invalid_let_tuple_match_block_local", &[515]),
        ("wave52o_bck_reg::valid_refcell_table_view_get", &[]),
        ("wave52o_bck_reg::invalid_refcell_table_view_get_outer_ref", &[515]),
        ("wave52o_bck_reg::valid_slice_concat_ref_elem", &[]),
        ("wave52o_bck_reg::invalid_slice_concat_local_elem", &[515]),
        ("wave52o_bck_reg::valid_async_block_race_local_capture", &[]),
        ("wave52o_bck_reg::valid_async_block_let_or_zip", &[]),
        ("wave52o_bck_reg::invalid_async_block_await_return_local", &[515]),
        ("wave52o_bck_reg::invalid_async_block_race_return_local", &[515]),
        ("wave52o_bck_reg::invalid_async_block_drop_captured_before_await", &[505]),
        ("wave52o_bck_reg::invalid_async_block_mutate_captured_before_await", &[506]),
        ("wave52o_bck_reg::invalid_async_block_escape_unawaited", &[515]),
        ("wave52o_bck_reg::valid_async_block_captured_sibling_nested_or", &[]),
        ("wave52o_bck_reg::invalid_async_block_captured_sibling_return_local", &[515]),
        ("wave52o_bck_reg::valid_poll_fn_tokio_join_pattern", &[]),
        ("wave52o_bck_reg::invalid_poll_fn_return_local", &[515]),
        ("wave52o_bck_reg::invalid_poll_fn_mutate_before_await", &[506]),
        ("wave52o_bck_reg::valid_tokio_join_exact_double_ref_pat", &[]),
        ("wave52o_bck_reg::invalid_tokio_join_double_ref_pat_escape", &[515]),
        ("wave52o_bck_reg::valid_join_all_map_async_move_releases_base", &[]),
        ("wave52o_bck_reg::valid_try_join_all_map_async_move_releases_base", &[]),
        ("wave52o_bck_reg::valid_join_all_iter_map_releases_items", &[]),
        ("wave52o_bck_reg::valid_join_all_collected_vec_releases_base", &[]),
        ("wave52o_bck_reg::valid_join_all_pushed_vec_releases_base", &[]),
        ("wave52o_bck_reg::valid_join_all_map_take_releases_base", &[]),
        ("wave52o_bck_reg::valid_join_all_array_releases_base", &[]),
        ("wave52o_bck_reg::valid_join_all_map_async_fn_releases_base", &[]),
        ("wave52o_bck_reg::invalid_join_all_map_returns_base", &[502]),
        ("wave52o_bck_reg::invalid_join_all_mutate_before_await", &[502]),
        ("wave52o_bck_reg::invalid_map_async_next_mutate_before_await", &[502]),
        ("wave52o_bck_reg::invalid_join_all_iter_map_returns_item", &[502]),
        ("wave52o_bck_reg::invalid_select_all_returns_unawaited_futures", &[502]),
        ("wave52o_bck_reg::invalid_async_fn_mutate_before_await", &[502]),
        ("wave52o_bck_reg::valid_pin_mut_await_releases_local", &[]),
        ("wave52o_bck_reg::valid_pin_as_mut_await_releases_local", &[]),
        ("wave52o_bck_reg::invalid_pin_mut_await_returns_local", &[515]),
        ("wave52o_bck_reg::invalid_pin_mut_mutate_before_await", &[502]),
        ("wave52o_bck_reg::valid_disjoint_field_mut_closure_capture", &[]),
        ("wave52o_bck_reg::invalid_same_field_mut_closure_capture", &[503]),
        ("wave52o_bck_reg::invalid_union_field_mut_closure_capture", &[503]),
        ("wave52o_bck_reg::valid_ref_map_releases_closure_capture", &[]),
        ("wave52o_bck_reg::valid_two_phase_vec_push_len", &[]),
        ("wave52o_bck_reg::invalid_two_phase_nested_mut", &[499, 499]),
        ("wave52o_bck_reg::valid_split_at_mut_releases_slice", &[]),
        ("wave52o_bck_reg::invalid_split_at_mut_returns_local", &[515]),
        ("wave52o_bck_reg::valid_ref_mut_map_split_disjoint", &[]),
        ("wave52o_bck_reg::invalid_ref_mut_map_split_returns_local", &[515]),
        ("wave52o_bck_reg::invalid_option_map_returns_local_param", &[515]),
        ("wave52o_bck_reg::valid_option_map_ignores_local_param", &[]),
        ("wave52o_bck_reg::invalid_result_map_returns_local_capture", &[515]),
        ("wave52o_bck_reg::invalid_ref_map_returns_local", &[515]),
        ("wave52o_bck_reg::valid_match_guard_borrows_scrutinee", &[]),
        ("wave52o_bck_reg::invalid_match_guard_mutates_scrutinee", &[506]),
        ("wave52o_bck_reg::invalid_option_drop_guard_borrows_moved", &[505]),
        ("wave52o_bck_reg::valid_manually_drop_guard_allows_move", &[]),
        ("wave52o_bck_reg::valid_async_let_else_releases_local", &[]),
        ("wave52o_bck_reg::valid_nested_fn_mut_disjoint_fields", &[]),
        ("wave52o_bck_reg::valid_option_and_then_inner_only", &[]),
        ("wave52o_bck_reg::invalid_option_and_then_returns_outer", &[515]),
        ("wave52o_bck_reg::invalid_async_let_else_returns_local", &[515]),
        ("wave52o_bck_reg::valid_loop_await_releases_mut_borrow", &[]),
        ("wave52o_bck_reg::invalid_loop_held_future_mutates_across_iter", &[502]),
        ("wave52o_bck_reg::valid_ref_drop_adt_folder_releases_closure_capture", &[]),
        ("wave52o_bck_reg::invalid_owned_drop_guard_folder_blocks_move", &[505]),
        ("wave52o_bck_reg::valid_cell_shared_refs_mutate", &[]),
        ("wave52o_bck_reg::invalid_cell_shared_and_mut_conflict", &[502]),
        ("wave52o_bck_reg::invalid_cell_set_local_param", &[597]),
        ("wave52o_bck_reg::invalid_cell_set_local_escapes_block", &[597]),
        ("wave52o_bck_reg::invalid_refcell_replace_local_escapes", &[597]),
        ("wave52o_bck_reg::invalid_once_cell_set_local_escapes", &[597]),
        ("wave52o_bck_reg::valid_slice_pat_split_mut_head_mid_tail", &[]),
        ("wave52o_bck_reg::valid_array_pat_split_mut_head_mid_tail", &[]),
        ("wave52o_bck_reg::invalid_two_slice_pats_overlap_head_tail", &[499]),
        ("wave52o_bck_reg::valid_vec_index_mut_two_phase_len", &[]),
        ("wave52o_bck_reg::invalid_vec_index_mut_nested_push", &[499, 499]),
        ("wave52o_bck_reg::valid_closure_reborrow_mut_arg", &[]),
        ("wave52o_bck_reg::valid_drop_guard_declaration_order", &[]),
        ("wave52o_bck_reg::invalid_drop_guard_reverse_declaration_order", &[597]),
        ("wave52o_bck_reg::invalid_pin_box_drop_guard_reverse_order", &[597]),
        ("wave52o_bck_reg::valid_pin_ref_reverse_order", &[]),
        ("wave52o_bck_reg::valid_raw_mut_write_through_shared_ref", &[]),
        ("wave52o_bck_reg::invalid_raw_const_write", &[594]),
        ("wave52o_bck_reg::invalid_raw_mut_while_shared_borrow_live", &[502]),
        ("wave52o_bck_reg::invalid_mut_ref_param_store_local", &[597]),
        ("wave52o_bck_reg::valid_covariant_mut_param_reassign_shorter_ref", &[]),
        ("wave52o_bck_reg::invalid_struct_wrapped_mut_ref_param_store_local", &[597]),
        ("wave52o_bck_reg::valid_typenum_compound_adt_copy_where_bound", &[]),
        ("wave52o_bck_reg::invalid_typenum_compound_adt_deref_without_copy", &[507]),
        ("wave52o_bck_reg::invalid_typenum_compound_adt_reuse_without_copy", &[382]),
        ("wave52o_bck_reg::valid_anyhow_chain_next_back_mut_field_rebind", &[]),
        ("wave52o_bck_reg::invalid_match_mut_ref_field_assign_while_borrowed", &[506]),
    ];
    for &(name, want) in expected {
        let actual = got.get(name).map_or(&[][..], Vec::as_slice);
        assert_eq!(actual, want, "borrowck mismatch for {name}: got {actual:?}, want {want:?} (all errors: {got:?})");
    }

    drop(dump);
    drop(world);
    join_bg_drops();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// Full regression suite for all 6 Clori Nushell borrowck cases (`filter`, `members`, `variants`,
/// `callback`, `iterator`, `outlives`), the positive loan-relation controls, AND all 14 negative
/// rejections (`reject.rs`) + both `outlives` rejections!
#[test]
fn clori_six_borrowck_cases_and_fourteen_negative_rejections() {
    let src_code = r#"
use std::ops::ControlFlow;

// --- 1. filter ---
fn select<'a>(it: &mut dyn Iterator<Item = &'a u8>) -> Option<&'a u8> {
    it.next()
}

pub fn probe_filter(xs: &[u8]) -> Option<&u8> {
    let mut seen = false;
    let mut iter = xs.iter().filter(|_| {
        let take = seen;
        seen = true;
        take
    });
    let value = select(&mut iter);
    if seen { value } else { None }
}

// --- 2. members ---
pub fn probe_members<'a>(mut members: &mut [Option<&'a u8>]) -> Option<&'a u8> {
    loop {
        while let Some(None) = members.first() {
            members = &mut members[1..];
        }
        let member = members.iter_mut().find(|x| **x == Some(&2)).and_then(Option::take);
        let found = member.or_else(|| members.first_mut().and_then(Option::take))?;
        if *found != 2 { return Some(found); }
    }
}

// --- 3. variants ---
enum Either<'a, 'b, T> where 'a: 'b {
    First(&'a T),
    Second(&'b T),
}

pub fn probe_store<'a>(input: &'a u8, mut n: u8) -> Option<&'a u8> {
    let mut slot;
    let mut state: Either<'a, '_, u8> = Either::First(input);
    while n != 0 {
        n -= 1;
        state = match state {
            Either::First(x) => { slot = *x; Either::Second(&slot) }
            Either::Second(x) => { slot = *x + 1; Either::Second(&slot) }
        };
    }
    match state {
        Either::First(x) => Some(x),
        Either::Second(_) => None,
    }
}

// --- 4. callback ---
pub struct Node(pub i32);
pub trait Visit {
    fn visit<'a, T, F>(&'a self, fallback: &'a Node, f: &F) -> Option<T>
    where F: Fn(&'a Node) -> ControlFlow<Option<T>>;
}
impl Visit for Node {
    fn visit<'a, T, F>(&'a self, fallback: &'a Node, f: &F) -> Option<T>
    where F: Fn(&'a Node) -> ControlFlow<Option<T>> {
        match f(self) {
            ControlFlow::Break(x) => x,
            ControlFlow::Continue(()) => f(fallback).break_value().flatten(),
        }
    }
}
fn choose<'a>(n: &'a Node, fallback: &'a Node, cutoff: i32) -> ControlFlow<Option<&'a Node>> {
    ControlFlow::Break(Some(if n.0 >= cutoff { n } else { fallback }))
}
pub fn cb_inline<'a>(x: &'a Node, y: &'a Node, cutoff: i32) -> Option<&'a Node> {
    x.visit(y, &|n| choose(n, y, cutoff))
}
pub fn cb_saved<'a>(x: &'a Node, y: &'a Node, cutoff: i32) -> Option<&'a Node> {
    let item = x.visit(y, &|n: &Node| choose(n, y, cutoff)).or_else(|| Some(x));
    item
}
pub fn cb_nested<'a>(xs: &'a [Node], y: &'a Node, cutoff: i32) -> Option<&'a Node> {
    let cb = |n| choose(n, y, cutoff);
    xs.iter().find_map(|x| Some(x).and_then(|n| n.visit(y, &cb)))
}

// --- 5. iterator ---
pub struct Frame(pub Vec<i32>);
impl Frame {
    pub fn visible<'s, 'f>(&'f self, scratch: &'s mut Vec<i32>) -> impl DoubleEndedIterator<Item = &'f i32> + 's
    where 'f: 's {
        scratch.push(0);
        self.0.iter().filter(move |x| !scratch.contains(x))
    }
    pub fn base<'s, 'f>(&'f self, scratch: &'s [i32]) -> impl DoubleEndedIterator<Item = &'f i32> + 's
    where 'f: 's {
        self.0.iter().filter(move |x| !scratch.contains(x))
    }
}
pub fn iter_last(f: &Frame) -> Option<&i32> {
    let mut scratch = vec![];
    f.visible(&mut scratch).next_back()
}
pub fn iter_find(fs: &[Frame]) -> Option<&i32> {
    let mut scratch = vec![];
    for f in fs {
        let found = f.visible(&mut scratch).rev().find_map(|x| Some(x));
        if found.is_some() { return found; }
    }
    fs[0].base(&scratch).rev().find_map(|x| Some(x))
}
pub fn iter_gather(fs: &[Frame]) -> Vec<&i32> {
    let mut scratch = vec![];
    let mut out = vec![];
    for f in fs {
        for item in f.visible(&mut scratch).rev() { out.push(item); }
    }
    for item in fs[0].base(&scratch).rev() { out.push(item); }
    out
}

// --- 6. outlives (both MUST reject with E0515) ---
enum Earlier<'a: 'b, 'b> { First(&'a u8), Second(&'b u8) }
enum Later<'a, 'b: 'a> { First(&'a u8), Second(&'b u8) }
pub fn outlives_forward(x: &u8, b: bool) -> Option<&u8> {
    let slot = 1;
    let state = if b { Earlier::First(&slot) } else { Earlier::Second(x) };
    match state { Earlier::First(_) => None, Earlier::Second(x) => Some(x) }
}
pub fn outlives_backward(x: &u8, b: bool) -> Option<&u8> {
    let slot = 1;
    let state = if b { Later::First(x) } else { Later::Second(&slot) };
    match state { Later::First(x) => Some(x), Later::Second(_) => None }
}

// --- Positive controls ---
fn invoke<T, F: Fn() -> T>(f: &F) -> T { f() }
pub fn ctrl_returned(x: &i32) -> &i32 { invoke(&|| x) }
pub fn ctrl_used(x: &i32) -> i32 {
    let y = invoke(&|| x);
    *y
}
fn run_mut<T, F: FnMut() -> T>(f: &mut F) -> T { f() }
pub fn ctrl_counted(x: &i32) -> &i32 {
    let mut n = 0;
    let y = run_mut(&mut || { n += 1; x });
    let _ = n;
    y
}
fn selected<'s, 'f: 's>(xs: &'f [i32], n: &'s i32) -> impl DoubleEndedIterator<Item = &'f i32> + 's {
    xs.iter().filter(move |x| **x != *n)
}
pub fn ctrl_back(xs: &[i32], n: i32) -> Option<&i32> { selected(xs, &n).next_back() }
pub fn ctrl_reversed(xs: &[i32], n: i32) -> Option<&i32> { selected(xs, &n).rev().next() }
pub fn ctrl_wrapped(xs: &[i32], n: i32) -> Option<&i32> {
    let it = selected(xs, &n);
    it.rev().skip(1).take(2).next()
}
pub fn ctrl_independent<'a>(f: impl Fn(&i32) -> &'a i32) -> &'a i32 {
    let local = 3;
    f(&local)
}
pub fn ctrl_ignores(x: &i32) -> &i32 {
    let local = 4;
    let f = |_: &i32| x;
    f(&local)
}
pub fn ctrl_flag(seed: &str, long: String) -> Result<&str, String> {
    let lookup = |name: &str| (name == seed).then_some(seed);
    lookup(&long).ok_or(long)
}

// --- All 14 negative rejections from loan-relations/reject.rs ---
fn call_cb<T, F: Fn() -> T>(f: &F) -> T { f() }
fn alias_cb<'a, T, F: Fn() -> T>(f: &'a F) -> (&'a F, T) { (f, f()) }
pub fn rej_01_dangling_capture<'a>() -> &'a i32 {
    let local = 1;
    call_cb(&|| &local)
}
pub fn rej_02_dangling_nested<'a>(xs: &[i32]) -> Option<&'a i32> {
    let local = 2;
    let f = || &local;
    xs.iter().find_map(|_| Some(call_cb(&f)))
}
pub fn rej_03_escaping_closure<'a>() -> (&'a impl Fn() -> i32, i32) {
    let f = || 3;
    alias_cb(&f)
}
pub fn rej_04_temporary_borrow(n: i32) -> i32 {
    let pair = alias_cb(&|| n);
    pair.0()
}
fn source_cb<'a, T, F: Fn(&'a i32) -> T>(x: &'a i32, f: &F) -> T { f(x) }
pub fn rej_05_dangling_parameter<'a>() -> &'a i32 {
    let local = 4;
    source_cb(&local, &|x| x)
}
fn vis_iter<'s, 'f: 's>(xs: &'f [i32], scratch: &'s mut Vec<i32>) -> impl DoubleEndedIterator<Item = &'f i32> + 's {
    xs.iter().filter(move |x| !scratch.contains(x))
}
pub fn rej_06_dangling_item<'a>() -> Option<&'a i32> {
    let local = [1, 2];
    vis_iter(&local, &mut vec![]).rev().find_map(|x| Some(x))
}
pub fn rej_07_dangling_back<'a>() -> Option<&'a i32> {
    let local = [3];
    vis_iter(&local, &mut vec![]).next_back()
}
pub fn rej_08_escaping_iterator(xs: &[i32]) -> impl Iterator<Item = &i32> {
    let mut scratch = vec![];
    vis_iter(xs, &mut scratch).rev()
}
pub fn rej_09_overlapping(xs: &[i32]) -> Option<&i32> {
    let mut scratch = vec![];
    let mut it = vis_iter(xs, &mut scratch).rev();
    scratch.push(9);
    it.next()
}
pub fn rej_10_conflicting(xs: &[i32]) -> Option<&i32> {
    let mut scratch = vec![];
    let mut it = vis_iter(xs, &mut scratch).rev();
    let _ = scratch.len();
    it.next()
}
fn tied_iter<'a>(xs: &'a [i32], scratch: &'a mut Vec<i32>) -> impl DoubleEndedIterator<Item = &'a i32> + 'a {
    xs.iter().chain(scratch.iter())
}
pub fn rej_11_dangling_tied(xs: &[i32]) -> Option<&i32> {
    let mut scratch = vec![1];
    tied_iter(xs, &mut scratch).rev().next()
}
fn into_first<'a>(xs: impl IntoIterator<Item = &'a i32>) -> Option<&'a i32> { xs.into_iter().next() }
pub fn rej_12_dangling_collection<'a>() -> Option<&'a i32> {
    let local = [1, 2, 3];
    into_first(&local)
}
pub fn rej_13_dangling_pointer<'a>(id: fn(&i32) -> &i32) -> &'a i32 {
    let local = 5;
    call_cb(&|| id(&local))
}
pub fn rej_14_dangling_indirect<'a>() -> &'a i32 {
    let local = 6;
    let g = || &local;
    call_cb(&|| g())
}

// --- 3 rustc-main regression patterns (Wave 120 / #3154 §2) ---
struct LowerCx<'hir> { arena: &'hir [i32] }
impl<'hir> LowerCx<'hir> {
    fn lower_body<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T { f(self) }
    fn generate_param(&mut self) -> (&'hir i32, u32) { (&self.arena[0], 0) }
    fn generate_arg(&mut self) -> &'hir i32 { &self.arena[0] }
    fn finalize(&mut self, args: Vec<&'hir i32>) -> &'hir i32 { args[0] }
}
pub fn rustc_delegation_lower_body<'hir>(cx: &mut LowerCx<'hir>, opt: Option<&'hir i32>) -> &'hir i32 {
    cx.lower_body(|this| {
        let generate_arg = |this: &mut LowerCx<'hir>| this.generate_arg();
        let mut params = Vec::new();
        let mut args = Vec::new();
        for _ in 0..2 {
            let (p, _) = this.generate_param();
            params.push(p);
            let a = opt.unwrap_or_else(|| generate_arg(this));
            args.push(a);
        }
        let _ = params;
        this.finalize(args)
    })
}

pub fn rustc_bound_region_errors<'tcx>(
    xs: &[(&'tcx u32, u32)],
    mut universe_of_region: impl FnMut(u32) -> u32,
) -> Option<(&'tcx u32, u32)> {
    let mut check = |c: &'tcx u32, cause: &u32, exact: bool| -> Option<(&'tcx u32, u32)> {
        let u = universe_of_region(*c);
        if exact || u > 0 { Some((c, *cause)) } else { None }
    };
    let mut find_culprit = |exact: bool| xs.iter().find_map(|(c, cause)| check(*c, cause, exact));
    let (sub, cause) = find_culprit(true).or_else(|| find_culprit(false))?;
    let _ = universe_of_region(*sub);
    Some((sub, cause))
}

struct ProbeEnv<'tcx> { tcx: &'tcx str }
impl<'tcx> ProbeEnv<'tcx> {
    fn probe<R>(&self, f: impl FnOnce(&Self) -> R) -> R { f(self) }
}
struct ProbeCx<'a, 'tcx> { _env: &'a ProbeEnv<'tcx>, _orig: &'a u32, _tcx: &'tcx str }
impl<'a, 'tcx> ProbeCx<'a, 'tcx> {
    fn new(env: &'a ProbeEnv<'tcx>, orig: &'a u32) -> Self { ProbeCx { _env: env, _orig: orig, _tcx: env.tcx } }
}
pub fn rustc_probe_op_hrtb<'a, 'tcx, OP, R>(env: &'a ProbeEnv<'tcx>, op: OP) -> Result<R, &'tcx str>
where
    OP: FnOnce(ProbeCx<'_, 'tcx>) -> Result<R, &'tcx str>,
{
    let orig_values = 0u32;
    env.probe(|_| {
        let probe_cx = ProbeCx::new(env, &orig_values);
        op(probe_cx)
    })
}
"#;

    let tmp_dir = std::env::temp_dir().join(format!("concorde_clori_bck_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp crate dir");
    let root = tmp_dir.join("lib.rs");
    std::fs::write(&root, src_code).expect("write temp lib.rs");

    let (library, strip) = sysroot_library();
    let t0 = Instant::now();
    let mut opts = Options::new(&library);
    opts.target = TargetSpec::HOST;
    opts.bodies = true;
    opts.threads = 4;
    opts.user = Some(UserCrate {
        name: "clori_bck".into(),
        root: root.clone(),
        edition: 2024,
        ..UserCrate::default()
    });
    let front = run(&opts, t0).expect("front");
    let mut world = front.into_world().expect("world");
    let dump = prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let strips = vec![strip];
    let mut p = prep::prepare_world(&world, &dump, &strips, 4);
    let mut src = BodySrc::new(&world).expect("BodySrc");
    let defs: Vec<u32> = (0..p.sworld.defs.len() as u32)
        .filter(|&d| {
            matches!(p.sworld.kind(d), dk::FN | dk::ASSOC_FN)
                && p.facts.paths.get(d as usize).is_some_and(|s| s.starts_with("clori_bck::"))
        })
        .collect();

    let refs = WorldRefs {
        corpus: &world.corpus,
        resolved: &world.resolved,
        ctx: &world.ctx,
        bodies: world.bodies.as_ref(),
        merged_old: &world.merged_old,
    };
    let batch = prep::prepare_batch(&mut world.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &defs, 4)
        .expect("prepare_batch");
    assert!(batch.fails.is_empty(), "prep failures: {:?}", batch.fails);
    drop(src);

    let body_defs: Vec<u32> = batch.bodies.iter().map(|b| b.def).collect();
    let later = EnvLater::new();
    let _ = later.set(Some(env::build_beside(&p.sworld, &p.tcx, &body_defs, 2)));
    let (typed_run, tcx) = run_typed_beside(&p.facts, &p.sworld, &p.tcx, batch.bodies, 4, 4000, 64, Some(&later));
    if let Some(Some((_, et))) = later.into_inner() {
        env::install(&mut p.sworld, et);
    }
    assert_eq!(typed_run.panics, 0);
    for (tb, v) in typed_run.typed.iter().zip(&typed_run.verdicts) {
        let path = p.facts.paths.get(tb.def as usize).map_or("?", String::as_str);
        assert!(matches!(v, Verdict::Clean), "typeck failed for {path}: {v:?}");
    }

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
    let cx = Cx {
        tys,
        f: &p.facts,
        w: &p.sworld,
        ar,
        show: std::env::var("CONCORDE_BORROWCK_SHOW").ok(),
        fn_calls: Cx::fn_calls(&p.facts),
        timing: false,
    };
    let bodies: Vec<Arc<_>> = typed_run.typed.into_iter().map(Arc::new).collect();
    let which = vec![true; bodies.len()];
    let (errors, _stats) = check_all(&cx, &bodies, &which, 4);

    let mut got: BTreeMap<String, Vec<u16>> = BTreeMap::new();
    for be in &errors {
        let path = p.facts.paths.get(be.def as usize).cloned().unwrap_or_default();
        let entry = got.entry(path).or_default();
        for e in &be.errors {
            entry.push(e.code);
        }
    }

    let expected: &[(&str, &[u16])] = &[
        // All 6 positive cases + controls:
        ("clori_bck::probe_filter", &[]),
        ("clori_bck::probe_members", &[]),
        ("clori_bck::probe_store", &[]),
        ("clori_bck::cb_inline", &[]),
        ("clori_bck::cb_saved", &[]),
        ("clori_bck::cb_nested", &[]),
        ("clori_bck::iter_last", &[]),
        ("clori_bck::iter_find", &[]),
        ("clori_bck::iter_gather", &[]),
        ("clori_bck::ctrl_returned", &[]),
        ("clori_bck::ctrl_used", &[]),
        ("clori_bck::ctrl_counted", &[]),
        ("clori_bck::ctrl_back", &[]),
        ("clori_bck::ctrl_reversed", &[]),
        ("clori_bck::ctrl_wrapped", &[]),
        ("clori_bck::ctrl_independent", &[]),
        ("clori_bck::ctrl_ignores", &[]),
        ("clori_bck::ctrl_flag", &[]),
        // Both `outlives` negative rejections:
        ("clori_bck::outlives_forward", &[515]),
        ("clori_bck::outlives_backward", &[515]),
        // All 14 `loan-relations/reject.rs` negative rejections:
        ("clori_bck::rej_01_dangling_capture", &[515]),
        ("clori_bck::rej_02_dangling_nested", &[515]),
        ("clori_bck::rej_03_escaping_closure", &[515]),
        ("clori_bck::rej_04_temporary_borrow", &[716]),
        ("clori_bck::rej_05_dangling_parameter", &[515]),
        ("clori_bck::rej_06_dangling_item", &[515]),
        ("clori_bck::rej_07_dangling_back", &[515]),
        ("clori_bck::rej_08_escaping_iterator", &[515]),
        ("clori_bck::rej_09_overlapping", &[499]),
        ("clori_bck::rej_10_conflicting", &[502]),
        ("clori_bck::rej_11_dangling_tied", &[515]),
        ("clori_bck::rej_12_dangling_collection", &[515]),
        ("clori_bck::rej_13_dangling_pointer", &[515]),
        ("clori_bck::rej_14_dangling_indirect", &[515]),
        // All 3 rustc-main Wave 120 regression cases (must compile with 0 errors!):
        ("clori_bck::rustc_delegation_lower_body", &[]),
        ("clori_bck::rustc_bound_region_errors", &[]),
        ("clori_bck::rustc_probe_op_hrtb", &[]),
    ];
    for &(name, want) in expected {
        let actual = got.get(name).map_or(&[][..], Vec::as_slice);
        if want.is_empty() {
            assert!(actual.is_empty(), "false positive on {name}: got {actual:?}");
        } else {
            for &code in want {
                assert!(
                    actual.contains(&code),
                    "missing E0{code} rejection for {name}: got {actual:?} (all errors: {got:?})"
                );
            }
        }
    }

    drop(dump);
    drop(world);
    join_bg_drops();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
