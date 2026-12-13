//! Development aids of the build: hashes of the check's results (`CONCORDE_BODY_HASH`), repeated check runs
//! (`CONCORDE_CHECK_REPEAT`), typed bodies printed (`CONCORDE_SHOW`), failed expansions (`CONCORDE_EXPAND_DIAGS`), whether a
//! macro host's lowering's interner extends its check's (`CONCORDE_PM_SHARE_CHECK`).

use crate::check::{cpu_ms, wave_sizes};
use crate::pipeline::ms;
use concorde_check::exec::{Verdict, run_typed_shared};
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
    typed: impl Iterator<Item = &'a concorde_check::typed::TypedBody>,
) {
    use std::hash::{Hash, Hasher};
    if !body_hash() {
        return;
    }
    let h = |f: &dyn Fn(&mut std::collections::hash_map::DefaultHasher)| {
        let mut s = std::collections::hash_map::DefaultHasher::new();
        f(&mut s);
        s.finish()
    };
    let ents = h(&|s| tcx.ents.hash(s));
    let pool = h(&|s| tcx.pool.hash(s));
    let mut env_of: Vec<(u32, u32)> = w.env_of.iter().map(|(&k, &v)| (k, v)).collect();
    env_of.sort_unstable();
    let envs = h(&|s| (&w.envs, &env_of).hash(s));
    let (mut n, mut s) = (0, std::collections::hash_map::DefaultHasher::new());
    for tb in typed {
        n += 1;
        // Messages name closure stand-in defs by a process-wide counter (timing-dependent): only their presence.
        (tb.def, &tb.ty, &tb.pexp, &tb.bm, &tb.params, tb.ret, tb.unsupported.is_some()).hash(&mut s);
        let mut c: Vec<_> = tb.callee.iter().collect();
        c.sort_unstable();
        c.hash(&mut s);
        let mut c: Vec<_> = tb.coerce_to.iter().collect();
        c.sort_unstable();
        c.hash(&mut s);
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
    let Ok(v) = std::env::var("CONCORDE_CHECK_REPEAT") else { return };
    let mut it = v.split(',').map(|x| x.trim().parse::<usize>().unwrap_or(0));
    let n = it.next().unwrap_or(0);
    let mut ts: Vec<usize> = it.filter(|&t| t > 0).collect();
    if ts.is_empty() {
        ts.push(threads);
    }
    let (wn, wb) = wave_sizes();
    for &t in &ts {
        let (mut walls, mut cpus) = (vec![], vec![]);
        for i in 0..n {
            let copy = bodies.to_vec();
            let c0 = cpu_ms();
            let t0 = Instant::now();
            let (tr, sh, dst) = run_typed_shared(f, w, tcx, copy, t, wn, wb, None, None);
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
        walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        cpus.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if !walls.is_empty() {
            eprintln!(
                "[repeat] threads {t}: wall min {:.2} median {:.2} max {:.2} ms, cpu min {:.1} median {:.1} ms, {} runs",
                walls[0],
                walls[walls.len() / 2],
                walls[walls.len() - 1],
                cpus[0],
                cpus[cpus.len() / 2],
                walls.len()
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
    use std::hash::{Hash, Hasher};
    let mut s = std::collections::hash_map::DefaultHasher::new();
    (&dst.ents, &dst.pool).hash(&mut s);
    for tb in &sh.ordered {
        (tb.def, &tb.ty, &tb.pexp, &tb.bm, &tb.params, tb.ret, tb.unsupported.is_some()).hash(&mut s);
        let mut c: Vec<_> = tb.callee.iter().collect();
        c.sort_unstable();
        c.hash(&mut s);
        let mut c: Vec<_> = tb.coerce_to.iter().collect();
        c.sort_unstable();
        c.hash(&mut s);
        let mut c: Vec<_> = tb.padj.iter().collect();
        c.sort_unstable();
        c.hash(&mut s);
        let mut c: Vec<_> = tb.pderef.iter().collect();
        c.sort_unstable();
        c.hash(&mut s);
        let mut c: Vec<(u32, String)> = tb.adj.iter().map(|(k, a)| (*k, format!("{a:?}"))).collect();
        c.sort_unstable();
        c.hash(&mut s);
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
    let Ok(v) = std::env::var("CONCORDE_CHECK_REPEAT") else { return };
    let mut it = v.split(',').map(|x| x.trim().parse::<usize>().unwrap_or(0));
    let n = it.next().unwrap_or(0);
    let mut ts: Vec<usize> = it.filter(|&t| t > 0).collect();
    if ts.is_empty() {
        ts.push(threads);
    }
    let Some((etcx, table)) = later.wait().as_ref() else {
        eprintln!("[repeat beside] no env table");
        return;
    };
    let (wn, wb) = wave_sizes();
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
                run_typed_shared(f, w, tcx, copy, t, wn, wb, Some(&l2), None)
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
    typed: impl Iterator<Item = &'a concorde_check::typed::TypedBody>,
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

/// `CONCORDE_PM_SHARE_CHECK=1`: whether the macro host's lowering's interner (`prior`) extends its check's (`check`):
/// the program's remap of the host's typed bodies reads it as the check's.
pub(crate) fn prior_extends(check: &concorde_ty::solve_cpu::Tcx, prior: &concorde_ty::solve_cpu::Tcx) {
    use std::hash::{Hash, Hasher};
    let n = check.ents.len().min(prior.ents.len());
    let same = n == check.ents.len() && prior.pool.starts_with(&check.pool) && check.ents[..n] == prior.ents[..n];
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (&prior.ents, &prior.pool).hash(&mut h);
    eprintln!(
        "[pm share] the host's lowering's interner extends its check's: {same}; {} types, {} pool words, hash {:016x}",
        prior.ents.len(),
        prior.pool.len(),
        h.finish()
    );
}
