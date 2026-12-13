//! Development aid: lowering timed alone (`CONCORDE_LOWER_REPEAT`, docs/SPEED.md "How to measure").

use crate::check::cpu_ms;
use crate::pipeline::LOWER_CAPS;
use concorde_check::session::{Provider, Session};
use concorde_codegen::ir::ModuleBuf;
use std::time::Instant;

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
    let Ok(v) = std::env::var("CONCORDE_LOWER_REPEAT") else { return };
    let mut it = v.split(',').map(|x| x.trim().parse::<usize>().unwrap_or(0));
    let n = it.next().unwrap_or(0);
    let mut counts: Vec<usize> = it.filter(|&s| s > 0).collect();
    if counts.is_empty() {
        counts.push(lo.shards);
    }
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
        let hash = crate::devaids::module_hash(&m);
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
    walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
    cpus.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !walls.is_empty() {
        eprintln!(
            "[lower repeat] wall min {:.2} median {:.2} ms, cpu min {:.1} median {:.1} ms, {} runs, {} distinct hashes",
            walls[0],
            walls[walls.len() / 2],
            cpus[0],
            cpus[cpus.len() / 2],
            walls.len(),
            seen.len()
        );
    }
}
