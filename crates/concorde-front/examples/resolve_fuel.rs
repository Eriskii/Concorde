//! The fuel in time of the resolver's kernels, measured with no GPU work (GPU safety): the front on the std graph and
//! one user crate as `concorde_front::replay` runs it (CPU only, buffers nothing is submitted with), the header
//! resolution's CPU version written into a `Resolved` (`CpuResult::to_resolved`), and then what every thread of every
//! kernel would charge its fuel (`concorde_resolve::twin::steps`): the most one thread takes against its cap, and what
//! each command buffer takes of its pool. `consts::cap` and `consts::pool` come from these numbers.
//! `cargo run --release -p concorde-front --example resolve_fuel -- [file.rs]` (default: an empty `main`).

use concorde_front::adapt::{self, CrateMap};
use concorde_front::{inputs, splice, upload};
use concorde_gpu::MetalContext;
use concorde_gpu::safety::{BRANCHY_DERATE, STEP_NS, STEPS_PER_US};
use concorde_load::{LoadOptions, Loader, UserCrate};
use concorde_resolve::consts::{cap, pool};
use concorde_resolve::twin::{self, steps::Steps};
use std::collections::HashMap;

fn library() -> std::path::PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    std::path::PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

fn main() -> Result<(), String> {
    let root = match std::env::args().nth(1) {
        Some(f) => std::fs::canonicalize(&f).map_err(|e| format!("{f}: {e}"))?,
        None => {
            let dir = std::env::temp_dir().join(format!("resolve-fuel-{}", std::process::id()));
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let f = dir.join("main.rs");
            std::fs::write(&f, "fn main() {}\n").map_err(|e| e.to_string())?;
            f
        }
    };
    let t0 = std::time::Instant::now();
    let mut lo = LoadOptions::new(library());
    lo.user = Some(UserCrate {
        name: root.file_stem().unwrap().to_string_lossy().into(),
        root: root.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let mut ld = Loader::new(0)?.load(lo)?;
    let map = CrateMap::new(&ld);
    let mut ex = adapt::expander(&mut ld, &map);
    let mut syn = concorde_expand::syntax_glue::Syn::shared()?;
    ex.start();
    ex.round(&mut syn)?;
    ex.run(&mut syn, 199)?;
    ex.expand_header_types(&mut syn, 8)?;
    concorde_front::bodies::expand_all(&mut ex, &mut syn, None, None, None)?;
    // Buffers only: creating the device and allocating submit nothing.
    let ctx = MetalContext::empty()?;
    let nm = inputs::intern_names(&mut ex);
    let cols = splice::Cols::alloc(&ctx, ex.arena.len())?;
    let mut tb = upload::TokBufs::alloc(&ctx, &ex)?;
    upload::par(tb.tasks(&ex));
    let (merged, cols) = splice::splice(&ex, &ld, &map, cols, None)?;
    let staged = inputs::stage(&ctx, &ex, &nm, &merged, cols, tb)?;
    let input = staged.resolve_input();
    eprintln!(
        "front (CPU): {:.0} ms, {} nodes, {} bodies",
        t0.elapsed().as_secs_f64() * 1e3,
        staged.n_nodes,
        merged.body_leaves.len()
    );

    let t1 = std::time::Instant::now();
    let c = concorde_resolve::cpu::resolve_cpu(&input, true);
    let r = c.to_resolved(&ctx, &input)?;
    let view = staged.arena();
    let ta = twin::arena(&view, input.hygiene);
    let flags = &staged.node_flags.as_slice()[..staged.n_nodes];
    let mut all = twin::steps::header_steps(&r, &input, &ta);
    all.extend(twin::steps::body_steps(&r, &ta, flags, &merged.body_leaves));
    eprintln!("steps counted in {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
    let body_nodes: u64 = merged.body_leaves.iter().map(|&b| view.size.as_slice()[b as usize] as u64).sum();
    println!("{} body nodes", body_nodes);

    let caps: HashMap<&str, u32> = [
        ("res_sel_count/emit", cap::SEL),
        ("res_classify", cap::CLASSIFY),
        ("res_def_scatter", cap::DEF_SCATTER),
        ("res_def_parent", cap::DEF_PARENT),
        ("res_def_module", cap::DEF_MODULE),
        ("res_croot", cap::CROOT),
        ("res_def_vis", cap::DEF_VIS),
        ("res_ent_items", cap::ENT_ITEMS),
        ("res_imp_count", cap::IMP_COUNT),
        ("res_imp_emit", cap::IMP_EMIT),
        ("res_synth_entries", cap::SYNTH),
        ("res_import_round", cap::ROUND),
        ("res_paths", cap::PATHS),
        ("res_body_count", cap::BODY_COUNT),
        ("res_body_paths", cap::BODY_PATHS),
        ("res_body_merge", cap::MERGE),
        ("res_head_count", cap::HEAD_COUNT),
        ("res_head_paths", cap::HEAD_PATHS),
    ]
    .into_iter()
    .collect();
    println!(
        "{:<20} {:>9} {:>8} {:>8} {:>6} {:>11} {:>11}",
        "kernel", "threads", "max", "cap", "cap/max", "total", "pool"
    );
    let by: HashMap<&str, Steps> = all.iter().copied().collect();
    for (name, s) in &all {
        let c = caps[name];
        println!(
            "{name:<20} {:>9} {:>8} {:>8} {:>6.1}x {:>11} {:>11}",
            s.threads,
            s.max,
            c,
            c as f64 / s.max.max(1) as f64,
            s.total,
            s.pool
        );
    }
    // What each kernel's threads take of the pools (prepaid), against the shares `consts::pool` gives them on this
    // arena (`share`: `MARGIN` times std's, scaled by the nodes; the body passes by their nodes).
    let p = |n: &str| by[n].pool;
    let nodes = view.head.len() as u64;
    let body = |steps: u64| (pool::MARGIN * steps).saturating_mul(body_nodes.max(1)).div_ceil(pool::BODY_NODES);
    let rows = [
        ("res_classify", p("res_classify"), pool::share(pool::CLASSIFY, nodes)),
        ("res_def_scatter", p("res_def_scatter"), pool::share(pool::DEF_SCATTER, nodes)),
        ("res_def_parent", p("res_def_parent"), pool::share(pool::DEF_PARENT, nodes)),
        ("res_def_module", p("res_def_module"), pool::share(pool::DEF_MODULE, nodes)),
        ("res_imp_emit", p("res_imp_emit"), pool::share(pool::IMP_EMIT, nodes)),
        ("res_import_round", p("res_import_round"), pool::round(nodes)),
        ("res_paths", p("res_paths"), pool::share(pool::PATHS, nodes)),
        ("res_body_count", p("res_body_count"), body(pool::BODY_COUNT)),
        ("res_body_paths", p("res_body_paths"), body(pool::BODY_PATHS)),
        ("res_head_count", p("res_head_count"), body(pool::HEAD_COUNT)),
        ("res_head_paths", p("res_head_paths"), body(pool::HEAD_PATHS)),
    ];
    println!("\n{:<20} {:>11} {:>11} {:>7} {:>9}", "kernel", "takes", "share", "share/x", "share ms");
    for (name, used, share) in rows {
        println!(
            "{name:<20} {used:>11} {share:>11} {:>6.1}x {:>9.1}",
            share as f64 / used.max(1) as f64,
            share as f64 * BRANCHY_DERATE / STEPS_PER_US / 1e3
        );
    }
    println!("(a cap of N steps is N x {STEP_NS} ns of latency: 2^14 = {:.1} ms)", 16384.0 * STEP_NS / 1e6);
    // Every body's records and status words, hashed (the twin is deterministic: a change that must not alter them).
    let tw = twin::resolve_bodies(&r, &ta, &merged.body_leaves, 8);
    let hw = twin::resolve_heads(&r, &ta, flags, &merged.body_leaves, 8);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&(&tw.recs, &tw.off, &tw.status, &hw.recs, &hw.off, &hw.status), &mut h);
    println!(
        "twin records: {} body, {} header pass, digest {:016x}",
        tw.recs.len(),
        hw.recs.len(),
        std::hash::Hasher::finish(&h)
    );
    // The longest body thread, by class.
    let b = merged.body_leaves[by["res_body_paths"].at as usize];
    let one = twin::resolve_bodies(&r, &ta, &[b], 1);
    let m = &one.meters[0];
    let v: Vec<String> = twin::class::NAMES.iter().zip(m.sum).map(|(c, x)| format!("{c} {x}")).collect();
    println!(
        "longest body (node {b}, {} nodes, {} records): {}",
        view.size.as_slice()[b as usize],
        one.recs.len(),
        v.join(", ")
    );
    Ok(())
}
