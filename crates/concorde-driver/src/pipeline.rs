//! The stages of one build, with a wall-clock breakdown.

use concorde_check::prep::{BodySrc, WorldRefs, dump_with_items, prepare_world};
use concorde_check::session::{Provider, Session};
use concorde_codegen::cpu::CpuBackend;
use concorde_codegen::ir::{Caps, ModuleBuf};
use concorde_front::{Options, run};
use concorde_load::UserCrate;
use std::time::Instant;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

pub fn build(file: &str, out: &str, timings: bool, dump_ir: bool, t0: Instant) -> Result<(), String> {
    let mut tm: Vec<(&str, f64)> = vec![];
    let library = format!("{}/lib/rustlib/src/rust/library", env!("CONCORDE_SYSROOT"));
    let strip = format!("{}/lib/rustlib/src/rust/", env!("CONCORDE_SYSROOT"));
    let abs = std::fs::canonicalize(file).map_err(|e| format!("{file}: {e}"))?;
    let name = abs.file_stem().unwrap().to_string_lossy().to_string();
    let mut opts = Options::new(&library);
    // The whole std graph, `core_arch` included (core calls NEON intrinsics, e.g. in `is_ascii`).
    opts.lazy = false;
    opts.user = Some(UserCrate { name, root: abs.clone(), edition: 2021, debug: true, features: vec![], cfgs: vec![] });
    let t = Instant::now();
    let front = run(&opts, t0)?;
    tm.push(("front (load..collect)", ms(t)));
    if timings {
        eprintln!("  front: {}", front.timings.report());
    }
    let t = Instant::now();
    let mut world = front.into_world()?;
    tm.push(("world", ms(t)));

    let t = Instant::now();
    let strips = vec![strip, format!("{}/", abs.parent().unwrap().to_string_lossy())];
    let dump = dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let p = prepare_world(&world, &dump, &strips);
    let src = BodySrc::new(&world)?;
    tm.push(("tables (solver world, facts)", ms(t)));
    if timings {
        for (k, v) in &p.stats.ms {
            eprintln!("    tables: {k:<10} {v:8.2} ms");
        }
    }
    let refs = WorldRefs { corpus: &world.corpus, resolved: &world.resolved, ctx: &world.ctx };
    let prov = Provider { ex: &mut world.ex, refs, dump: &dump, src };
    let sess = Session::new(&p.facts, &p.sworld);

    let t = Instant::now();
    let m = ModuleBuf::new(&world.ctx, Caps { ops: 1 << 22, funcs: 1 << 16, blocks: 1 << 21 })?;
    tm.push(("module alloc", ms(t)));
    let t = Instant::now();
    let user = user_crate(&dump)?;
    let env = concorde_lower::Env {
        facts: &p.facts,
        sworld: &p.sworld,
        dump: &dump,
        tcx: p.tcx,
        user_krate: user,
        user_file: file.to_string(),
    };
    let (m, lstats) = concorde_lower::lower_program(env, sess, prov, m)?;
    tm.push(("check+lower (demand-driven)", ms(t)));
    for (k, v) in &lstats.stages {
        tm.push((k, *v));
    }
    if dump_ir {
        eprintln!("ops {} funcs {} blocks {}", m.n_ops, m.n_funcs, m.n_blocks);
    }
    let t = Instant::now();
    let _ = std::fs::remove_file(out);
    CpuBackend::new().compile(&m, out).map_err(|e| {
        // "codegen error at op N": name the function that contains op N.
        let n = e
            .split("at op ")
            .nth(1)
            .and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|x| x.parse::<u32>().ok());
        match n {
            Some(n) => {
                let fo = &m.func_first_op.as_slice()[..m.n_funcs];
                let f = (0..m.n_funcs).filter(|&f| fo[f] <= n).max_by_key(|&f| fo[f]).unwrap_or(0);
                format!("{e} (in {})", lstats.names.get(f).cloned().unwrap_or_default())
            }
            None => e,
        }
    })?;
    tm.push(("codegen + link + sign (cpu)", ms(t)));
    if timings {
        eprintln!("concorde build {file}: total {:.1} ms", ms(t0));
        for (k, v) in &tm {
            eprintln!("  {k:<34} {v:8.2} ms");
        }
        eprintln!("  funcs {} ops {} bodies checked {}", m.n_funcs, m.n_ops, lstats.bodies);
    }
    Ok(())
}

/// The crate index of the user crate: the last one the loader added.
fn user_crate(dump: &concorde_ty::dump::Dump<'_>) -> Result<u32, String> {
    let n = dump.c.specs.len();
    if n == 0 {
        return Err("no crates".into());
    }
    Ok(n as u32 - 1)
}
