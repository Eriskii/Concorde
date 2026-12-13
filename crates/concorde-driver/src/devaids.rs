//! Development aids of the build (docs/SPEED.md, "Knobs"): hashes of the stages' results (`CONCORDE_BODY_HASH`), the
//! check and lowering timed alone (`CONCORDE_CHECK_REPEAT`, `CONCORDE_LOWER_REPEAT`), typed bodies printed
//! (`CONCORDE_SHOW`), failed expansions (`CONCORDE_EXPAND_DIAGS`), the lowered module dumped (`CONCORDE_DUMP_MODULE`).

use crate::check::{WAVE_BODIES, WAVE_NODES};
use crate::pipeline::{LOWER_CAPS, ms};
use crate::rss::cpu_ms;
use concorde_check::exec::{Verdict, run_typed_shared};
use concorde_check::session::{Provider, Session};
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::ModuleBuf;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Instant;

/// Whether the build prints hashes of its stages' outputs (`CONCORDE_BODY_HASH=1`): `tools/determinism.py` compares
/// them between builds of one input to find the stage where two builds part.
pub(crate) fn body_hash() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CONCORDE_BODY_HASH").is_some())
}

/// Development aid (`CONCORDE_BODY_HASH=1`): a hash of a lowered module (its ops, data and counts; the hash
/// `CONCORDE_LOWER_REPEAT` prints).
pub(crate) fn module_fingerprint(at: &str, m: &concorde_codegen::ir::ModuleBuf) {
    if at == "lower" {
        module_dump(m);
    }
    if body_hash() {
        eprintln!("[hash] {at}: ops {} funcs {} hash {:016x}", m.n_ops, m.n_funcs, module_hash(m));
        solver_overflows(at);
    }
}

/// Development aid (`CONCORDE_DUMP_MODULE=<file>`): the lowered module's ops and the first op of every function and
/// block, raw, for `concorde-hw`'s probes on real control flow (`examples/hw_proof.rs`). Layout: `b"CCMOD1\0\0"`, the
/// op, function and block counts (u64 each), the ops (16 bytes each), the functions' first ops, the blocks' first ops
/// (u32 each), little-endian.
fn module_dump(m: &concorde_codegen::ir::ModuleBuf) {
    let Some(path) = std::env::var_os("CONCORDE_DUMP_MODULE") else { return };
    let ops = m.ops();
    let funcs = &m.func_first_op.as_slice()[..m.n_funcs];
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];
    let mut out = Vec::with_capacity(32 + ops.len() * 16 + (funcs.len() + blocks.len()) * 4);
    out.extend_from_slice(b"CCMOD1\0\0");
    for n in [ops.len(), funcs.len(), blocks.len()] {
        out.extend_from_slice(&(n as u64).to_le_bytes());
    }
    for op in ops {
        out.extend_from_slice(&[op.code, op.ty]);
        out.extend_from_slice(&op.flags.to_le_bytes());
        for w in [op.d, op.a, op.b] {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    for &w in funcs.iter().chain(blocks) {
        out.extend_from_slice(&w.to_le_bytes());
    }
    if let Err(e) = std::fs::write(&path, out) {
        eprintln!("CONCORDE_DUMP_MODULE: {e}");
    }
}

/// The solvers' overflows so far (`concorde_ty::solve_cpu::overflow_counts`): a root goal that overflows may be
/// answered differently by solvers whose caches hold different goals, so they are printed beside the hashes.
pub(crate) fn solver_overflows(at: &str) {
    let (budget, depth, deepest) = concorde_ty::solve_cpu::overflow_counts();
    eprintln!(
        "[solver] after {at}: step budget overflows {budget}, depth overflows {depth}, deepest goal stack {deepest}"
    );
}

/// A hash of a lowered module's ops, data and counts: digests of the ops (16-byte plain records), the data images and
/// the counts (`concorde_cpu::digest`, AES rounds: about 1 ms where SipHash over every field of every op took 20-40).
pub(crate) fn module_hash(m: &concorde_codegen::ir::ModuleBuf) -> u64 {
    use concorde_cpu::digest::column;
    let parts = [column(m.ops()), column(&m.rodata), column(&m.data), m.n_funcs as u64, m.n_blocks as u64];
    column(&parts)
}

/// Development aid (`CONCORDE_BODY_HASH=1`, beside prep's hashes of the bodies): hashes of the interner, the installed
/// param envs and the typed results, to check that a change to the scheduling of the env table or the check leaves
/// them byte-identical.
pub(crate) fn fingerprint<'a>(
    at: &str,
    tcx: &concorde_ty::solve_cpu::Tcx,
    w: &concorde_ty::solve_cpu::World,
    typed: impl Iterator<Item = &'a TypedBody>,
) {
    if !body_hash() {
        return;
    }
    let h = |f: &dyn Fn(&mut DefaultHasher)| {
        let mut s = DefaultHasher::new();
        f(&mut s);
        s.finish()
    };
    let ents = h(&|s| tcx.ents.hash(s));
    let pool = h(&|s| tcx.pool.hash(s));
    let mut env_of: Vec<(u32, u32)> = w.env_of.iter().map(|(&k, &v)| (k, v)).collect();
    env_of.sort_unstable();
    let envs = h(&|s| (&w.envs, &env_of).hash(s));
    let (mut n, mut s) = (0, DefaultHasher::new());
    for tb in typed {
        n += 1;
        hash_typed(tb, &mut s);
    }
    let res = s.finish();
    solver_overflows(at);
    eprintln!(
        "[hash] {at}: types {} {ents:016x} pool {} {pool:016x} envs {} {envs:016x} typed {} {res:016x}",
        tcx.ents.len(),
        tcx.pool.len(),
        w.envs.len(),
        n
    );
}

/// A typed body's types, callees and coercions into `s` (`fingerprint`; `results_hash` adds the rest). A message counts
/// by its presence only: messages name closure stand-in defs by a process-wide counter (timing-dependent).
fn hash_typed(tb: &TypedBody, s: &mut DefaultHasher) {
    (tb.def, &tb.ty, &tb.pexp, &tb.bm, &tb.params, tb.ret, tb.unsupported.is_some()).hash(s);
    hash_sorted(tb.callee.iter(), s);
    hash_sorted(tb.coerce_to.iter(), s);
}

/// The items of a map, in key order, into `s`.
fn hash_sorted<T: Ord + Hash>(items: impl Iterator<Item = T>, s: &mut DefaultHasher) {
    let mut v: Vec<T> = items.collect();
    v.sort_unstable();
    v.hash(s);
}

/// `N[,k..]` of a repeat knob `var`: N runs for each count k given, else for `default`.
fn repeat_spec(var: &str, default: usize) -> Option<(usize, Vec<usize>)> {
    let v = std::env::var(var).ok()?;
    let mut it = v.split(',').map(|x| x.trim().parse::<usize>().unwrap_or(0));
    let n = it.next().unwrap_or(0);
    let mut counts: Vec<usize> = it.filter(|&k| k > 0).collect();
    if counts.is_empty() {
        counts.push(default);
    }
    Some((n, counts))
}

/// The minimum, median and maximum of the times `v` (not empty).
fn spread(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[0], v[v.len() / 2], v[v.len() - 1])
}

/// Development aid (`CONCORDE_CHECK_REPEAT=N[,threads..]` with `CONCORDE_ENV_TABLE=first`, so the check starts on the
/// final world): before the real check, checks copies of `bodies` N times per thread count (default the build's) and
/// prints each run's wall time and a hash of everything the results hold (every field of every typed body, the
/// interner they are in), so a change to the checker's machinery can be timed alone and shown to give the same results.
pub(crate) fn check_repeat(
    f: &concorde_check::facts::Facts,
    w: &concorde_ty::solve_cpu::World,
    tcx: &concorde_ty::solve_cpu::Tcx,
    bodies: &[concorde_check::ast::Body],
    threads: usize,
) {
    let Some((n, ts)) = repeat_spec("CONCORDE_CHECK_REPEAT", threads) else { return };
    for &t in &ts {
        let (mut walls, mut cpus) = (vec![], vec![]);
        for i in 0..n {
            let copy = bodies.to_vec();
            let c0 = cpu_ms();
            let t0 = Instant::now();
            let (tr, sh, dst) = run_typed_shared(f, w, tcx, copy, t, WAVE_NODES, WAVE_BODIES, None, None);
            let wall = ms(t0);
            let cpu = cpu_ms() - c0;
            walls.push(wall);
            cpus.push(cpu);
            let hash = results_hash(&tr, &sh, &dst);
            eprintln!(
                "[repeat] threads {t} run {i}: {wall:.2} ms (check {:.2}, cpu {cpu:.1}), {} results, types {} pool {}, \
                 hash {:016x}",
                tr.check_ms,
                sh.ordered.len(),
                dst.ents.len(),
                dst.pool.len(),
                hash
            );
            drop((tr, sh, dst));
            // The check's own leftovers (the interner it replaced, the emptied bodies) are freed on threads of their own.
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        if n > 0 {
            let ((w0, wm, w1), (c0, cm, _)) = (spread(&mut walls), spread(&mut cpus));
            eprintln!(
                "[repeat] threads {t}: wall min {w0:.2} median {wm:.2} max {w1:.2} ms, cpu min {c0:.1} median {cm:.1} ms, \
                 {n} runs"
            );
        }
    }
}

/// A hash of everything a check's results hold (every field of every typed body, the verdicts, the interner they are
/// in): `check_repeat` and `check_repeat_beside`.
fn results_hash(
    tr: &concorde_check::exec::TypedRun,
    sh: &concorde_check::exec::Shared,
    dst: &concorde_ty::solve_cpu::Tcx,
) -> u64 {
    let mut s = DefaultHasher::new();
    (&dst.ents, &dst.pool).hash(&mut s);
    for tb in &sh.ordered {
        hash_typed(tb, &mut s);
        hash_sorted(tb.padj.iter(), &mut s);
        hash_sorted(tb.pderef.iter(), &mut s);
        hash_sorted(tb.adj.iter().map(|(k, a)| (*k, format!("{a:?}"))), &mut s);
        for cl in &tb.closures {
            (cl.def, cl.node, cl.kind, cl.ty, &cl.params, cl.ret).hash(&mut s);
            for cap in &cl.caps {
                (cap.var, format!("{:?}", cap.projs), cap.kind, cap.place_ty, cap.field_ty).hash(&mut s);
            }
        }
        tb.body.len().hash(&mut s);
    }
    for v in &tr.verdicts {
        format!("{v:?}").hash(&mut s);
    }
    s.finish()
}

/// Development aid (`CONCORDE_CHECK_REPEAT=N[,threads..]` on the default path, where the check starts before the param
/// env table is built and its workers take the table at their next chunk once it is: `typed_run.rs`): before the real
/// check, waits for the table, then checks copies of `bodies` N times per thread count with the table handed over at
/// a different moment each run (before the start in run 0, then after 1, 4, 9, .. ms, cycling through 0-63 ms) and
/// prints each run's hash (`results_hash`). Every run must print the same hash: the results and the interner are meant
/// to be those of building the table first, whenever it comes.
pub(crate) fn check_repeat_beside(
    f: &concorde_check::facts::Facts,
    w: &concorde_ty::solve_cpu::World,
    tcx: &concorde_ty::solve_cpu::Tcx,
    bodies: &[concorde_check::ast::Body],
    threads: usize,
    later: &concorde_check::exec::EnvLater,
) {
    let Some((n, ts)) = repeat_spec("CONCORDE_CHECK_REPEAT", threads) else { return };
    let Some((etcx, table)) = later.wait().as_ref() else {
        eprintln!("[repeat beside] no env table");
        return;
    };
    let mut seen: Vec<u64> = vec![];
    for &t in &ts {
        for i in 0..n {
            let copy = bodies.to_vec();
            let delay_ms = if i == 0 { None } else { Some((i * i) as u64 % 64) };
            let l2: concorde_check::exec::EnvLater = std::sync::OnceLock::new();
            let give = || {
                let tab = concorde_check::gpu::env::EnvTable {
                    envs: table.envs.clone(),
                    env_of: table.env_of.clone(),
                    stats: table.stats.clone(),
                };
                let _ = l2.set(Some((etcx.clone(), tab)));
            };
            if delay_ms.is_none() {
                give();
            }
            let t0 = Instant::now();
            let (tr, sh, dst) = std::thread::scope(|sc| {
                if let Some(d) = delay_ms {
                    sc.spawn(move || {
                        std::thread::sleep(std::time::Duration::from_millis(d));
                        give();
                    });
                }
                run_typed_shared(f, w, tcx, copy, t, WAVE_NODES, WAVE_BODIES, Some(&l2), None)
            });
            let wall = ms(t0);
            let hash = results_hash(&tr, &sh, &dst);
            let new = !seen.contains(&hash);
            if new {
                seen.push(hash);
            }
            eprintln!(
                "[repeat beside] threads {t} run {i}: table {}, {wall:.2} ms, {} results, types {} pool {}, hash \
                 {hash:016x}{}",
                delay_ms.map_or("first".to_string(), |d| format!("after {d} ms")),
                sh.ordered.len(),
                dst.ents.len(),
                dst.pool.len(),
                if new && seen.len() > 1 { " DIFFERENT" } else { "" }
            );
            drop((tr, sh, dst));
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
    eprintln!("[repeat beside] {} distinct hashes", seen.len());
}

/// Development aid (`CONCORDE_SHOW=path-substring`): the typed bodies whose def path contains the pattern, node by
/// node with their types.
pub(crate) fn show<'a>(
    f: &concorde_check::facts::Facts,
    tcx: &concorde_ty::solve_cpu::Tcx,
    typed: impl Iterator<Item = &'a TypedBody>,
    verdicts: &[Verdict],
    pat: &str,
) {
    let pr = concorde_ty::print::Printer::new(tcx.view(), f);
    for (tb, v) in typed.zip(verdicts) {
        let path = f.paths.get(tb.def as usize).map_or("", |s| s.as_str());
        if !path.contains(pat) {
            continue;
        }
        eprintln!("== {path}: {v:?}");
        for n in 0..tb.body.len() {
            let mut depth = 0;
            let mut a = tb.body.parent[n];
            while a != u32::MAX && depth < 64 {
                depth += 1;
                a = tb.body.parent[a as usize];
            }
            let t = tb.ty.get(n).copied().unwrap_or(0);
            let ts = if t == 0 || t == u32::MAX { String::new() } else { pr.ty(t) };
            eprintln!("  {n:4} {:w$}{} : {ts}", "", concorde_syntax::ast::kind_name(tb.body.kind[n]), w = depth * 2);
        }
    }
}

/// `CONCORDE_EXPAND_DIAGS=1` (a dev aid): every failed macro expansion of the front, with the crate it is in.
pub(crate) fn expand_diags(front: &concorde_front::Front) {
    if std::env::var_os("CONCORDE_EXPAND_DIAGS").is_some() {
        for d in &front.diags {
            let cr = if d.node == u32::MAX { 0 } else { front.ex.crate_of(d.node) as usize };
            // The node's tokens (the first 24).
            let ex = &front.ex;
            let text = (d.node != u32::MAX)
                .then(|| (ex.arena.tok_lo[d.node as usize] as usize, ex.arena.tok_hi[d.node as usize] as usize))
                .filter(|&(lo, hi)| lo < hi && hi <= ex.toks.len())
                .map(|(lo, hi)| {
                    let toks: Vec<String> = (lo..hi.min(lo + 24))
                        .map(|i| String::from_utf8_lossy(ex.src.text(ex.toks.lo[i], ex.toks.hi[i])).into_owned())
                        .collect();
                    format!(" at `{}`", toks.join(" "))
                })
                .unwrap_or_default();
            eprintln!("expand: crate {cr}: {}{text}", d.msg);
        }
    }
}

/// Development aid (`CONCORDE_LOWER_REPEAT=N[,shards..]`): before the real lowering, lowers everything N times from
/// copies of its inputs (N times per shard count given, else with the build's) and prints each run's wall and process
/// CPU time, the shards' part of it, and a hash of the merged module's ops, so a change to lowering's machinery can be
/// timed alone and shown to give the same module, for any shard count (which shard lowers what, and with what in its
/// caches, depends on timing and on the count). Each run leaks what lowering leaves to the process's end (a few
/// hundred MB).
pub(crate) fn lower_repeat(
    env: &concorde_lower::Env<'_>,
    sess: &Session<'_>,
    prov: Provider<'_>,
    ctx: &concorde_gpu::MetalContext,
    lo: &concorde_lower::Opts,
) {
    let Some((n, counts)) = repeat_spec("CONCORDE_LOWER_REPEAT", lo.shards) else { return };
    let (mut walls, mut cpus) = (vec![], vec![]);
    let mut seen: Vec<u64> = vec![];
    for (i, shards) in counts.iter().flat_map(|&s| std::iter::repeat_n(s, n)).enumerate() {
        let e = concorde_lower::Env {
            facts: env.facts,
            sworld: env.sworld,
            dump: env.dump,
            tcx: env.tcx.clone(),
            user_krate: env.user_krate,
            user_file: env.user_file.clone(),
            libs: env.libs.clone(),
            panic_abort: env.panic_abort,
            overflow_checks: env.overflow_checks,
            ctx: env.ctx,
            adts: env.adts.clone(),
            prior: None,
            ahead: None,
        };
        let Ok(m) = ModuleBuf::new(ctx, LOWER_CAPS) else { return };
        let o = concorde_lower::Opts {
            roots: lo.roots.clone(),
            keep_going: lo.keep_going,
            shards,
            threads: lo.threads,
            import_check: lo.import_check,
            keep: false,
        };
        let c0 = cpu_ms();
        let t0 = Instant::now();
        let r = concorde_lower::lower_all(e, sess.share(), prov, m, &o);
        let wall = t0.elapsed().as_secs_f64() * 1e3;
        let cpu = cpu_ms() - c0;
        let Ok((m, ls)) = r else {
            eprintln!("[lower repeat] run {i} failed");
            return;
        };
        let shard = ls.stages.iter().find(|x| x.0.contains("shards")).map_or(0.0, |x| x.1);
        let hash = module_hash(&m);
        let new = !seen.contains(&hash);
        if new {
            seen.push(hash);
        }
        eprintln!(
            "[lower repeat] run {i} ({shards} shards): {wall:.2} ms (shards {shard:.2}), cpu {cpu:.1} ms, {} ops, hash \
             {hash:016x}{}",
            m.n_ops,
            if new && seen.len() > 1 { " DIFFERENT" } else { "" }
        );
        walls.push(wall);
        cpus.push(cpu);
        std::mem::forget(m);
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    if !walls.is_empty() {
        let ((w0, wm, _), (c0, cm, _)) = (spread(&mut walls), spread(&mut cpus));
        eprintln!(
            "[lower repeat] wall min {w0:.2} median {wm:.2} ms, cpu min {c0:.1} median {cm:.1} ms, {} runs, {} distinct \
             hashes",
            walls.len(),
            seen.len()
        );
    }
}
