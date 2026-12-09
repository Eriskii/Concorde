//! Parses rust-src's `core`+`alloc`+`std` (or any directories given) and reports errors, GPU and wall times.
//! Tokens come from the TEMPORARY proc-macro2 scaffolding in `tests/support`, not from the GPU lexer.
//!
//! `cargo run --release -p concorde-syntax --example bench_library -- [--all] [--errors N] [--runs N] [dir..]`

#[path = "../tests/support/mod.rs"]
mod support;

use concorde_gpu::MetalContext;
use concorde_syntax::parse::{ParseLimits, Parser};
use concorde_syntax::{ast, tree};
use std::collections::BTreeMap;
use std::time::Instant;
use support::{Corpus, Uploaded};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut show_errors = 10usize;
    let mut runs = 5usize;
    let mut bodies = false;
    let mut dirs = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--errors" => {
                show_errors = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--runs" => {
                runs = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--all" => dirs.push(support::library_dir()),
            "--bodies" => bodies = true,
            d => dirs.push(d.into()),
        }
        i += 1;
    }
    if dirs.is_empty() {
        let lib = support::library_dir();
        dirs = ["core/src", "alloc/src", "std/src"].iter().map(|d| lib.join(d)).collect();
    }
    let mut paths = Vec::new();
    for d in &dirs {
        support::lexer::collect_rs_files(d, &mut paths);
    }
    let t = Instant::now();
    let corpus = Corpus::from_files(&paths);
    println!(
        "{} files ({} rejected by proc-macro2), {:.1} MB, {} tokens; scaffolding lex {:.0} ms",
        corpus.n_files(),
        corpus.lex_rejected.len(),
        corpus.src.len() as f64 / 1e6,
        corpus.n_tokens(),
        t.elapsed().as_secs_f64() * 1e3
    );

    let t = Instant::now();
    let mut ctx = MetalContext::empty().unwrap();
    if std::env::var_os("COLD_SHADERS").is_some() {
        // Renames the kernels so Metal's on-disk shader cache cannot hit: compile times are truly cold.
        ctx.set_source_salt(Some(format!(
            "c{}",
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        )));
    }
    concorde_syntax::register(&mut ctx).unwrap();
    let parser = Parser::new(&ctx).unwrap();
    println!("cold shader registration + grammar assembly: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    println!("{}", ctx.report());

    // Experiment: does burning the GPU for a few ms first (as if during file I/O) raise its clocks for run 0?
    if let Some(iters) = std::env::var("WARMUP_ITERS").ok().and_then(|v| v.parse::<u32>().ok()) {
        const BURN: &str = "#include <metal_stdlib>\nusing namespace metal;\nkernel void burn(device uint* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint t [[thread_position_in_grid]]) { uint x = t + 1; for (uint i = 0; i < n; i++) { x = x * 1664525u + 1013904223u; } out[t] = x; }\n";
        ctx.add_library("burn", &[("burn", BURN)], &["burn"]).unwrap();
        let out = ctx.alloc_zeroed::<u32>(65536).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.bind_pipeline(ctx.pipeline("burn"));
        b.set_buffer(0, &out);
        b.set_bytes(1, &iters);
        b.dispatch_threads(65536, 256);
        println!("warm-up kernel: {:.1} ms gpu", b.commit_and_wait().unwrap());
    }
    let t = Instant::now();
    let up = Uploaded::new(&ctx, &corpus);
    println!("upload {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    let mut last = None;
    for run in 0..runs {
        let wall = Instant::now();
        let batch = ctx.begin_batch().unwrap();
        let trees = tree::encode_token_trees(&ctx, &batch, &up.input()).unwrap();
        let tree_ms = batch.commit_and_wait().unwrap();
        let lim = ParseLimits::for_tokens(corpus.n_tokens(), corpus.n_files());
        let res = parser.parse(&ctx, &trees, &up.input(), lim).unwrap();
        let wall_ms = wall.elapsed().as_secs_f64() * 1e3;
        println!(
            "run {run}: trees {tree_ms:.2} ms gpu, parse {:.2} ms gpu, wall {wall_ms:.2} ms; {} nodes, {} units, {} levels, retries {}",
            res.stats.gpu_ms, res.ast.n_nodes, res.stats.units, res.stats.levels_used, res.stats.retries
        );
        last = Some((trees, res));
    }
    let (trees, mut res) = last.unwrap();
    if bodies {
        let t = Instant::now();
        let (r, passes) = parser.parse_all_bodies(&ctx, &trees, &up.input(), res).unwrap();
        res = r;
        println!(
            "bodies: {passes} passes, {:.1} ms wall, {} nodes, last pass gpu {:.2} ms",
            t.elapsed().as_secs_f64() * 1e3,
            res.ast.n_nodes,
            res.stats.gpu_ms
        );
    }
    if std::env::var_os("CHECK_TREES").is_some() {
        // test helper only: plain stack matching on the CPU
        let cls = trees.class.as_slice();
        let m = trees.tree_match.as_slice();
        let (mut stack, mut bad) = (Vec::new(), 0);
        for i in 0..corpus.n_tokens() {
            match cls[i] {
                concorde_syntax::classes::LPAREN
                | concorde_syntax::classes::LBRACK
                | concorde_syntax::classes::LBRACE => stack.push(i),
                concorde_syntax::classes::RPAREN
                | concorde_syntax::classes::RBRACK
                | concorde_syntax::classes::RBRACE => {
                    if let Some(o) = stack.pop()
                        && (m[o] as usize != i || m[i] as usize != o)
                    {
                        {
                            bad += 1;
                            if bad < 5 {
                                println!(
                                    "tree mismatch open {o} close {i}: gpu says {} / {}",
                                    m[o] as i64, m[i] as i64
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        println!("tree check: {bad} mismatches");
    }
    println!("level bounds {:?}", res.stats.level_bounds);
    {
        let steps = &res.stats.unit_steps;
        let total: u64 = steps.iter().map(|s| s.0 as u64).sum();
        let lb = &res.stats.level_bounds;
        for l in 0..lb.len() - 1 {
            if lb[l + 1] <= lb[l] {
                break;
            }
            let lv = &steps[lb[l] as usize..lb[l + 1] as usize];
            let (mx, sum) = (lv.iter().map(|s| s.0).max().unwrap(), lv.iter().map(|s| s.0 as u64).sum::<u64>());
            println!(
                "  level {l}: {} units, {} instrs total, max unit {} instrs, mean {}",
                lv.len(),
                sum,
                mx,
                sum / lv.len() as u64
            );
        }
        let mut top: Vec<_> = steps.iter().enumerate().collect();
        top.sort_by_key(|(_, s)| std::cmp::Reverse(s.0));
        for (u, s) in top.iter().take(5) {
            println!("  unit {u}: {} instrs, tokens {}..{} ({} tokens)", s.0, s.1, s.2, s.2 - s.1);
        }
        println!("  deepest explicit stack: {} words", res.stats.max_stack_words);
        println!("  total {total} instrs, {:.2} per token", total as f64 / corpus.n_tokens() as f64);
    }
    println!(
        "nodes/token {:.3}, pool used {} records",
        res.ast.n_nodes as f64 / corpus.n_tokens() as f64,
        res.stats.pool_used
    );
    println!("{} errors in {} files", res.errors.len(), {
        let mut f: Vec<_> = res.errors.iter().map(|e| e.file).collect();
        f.dedup();
        f.len()
    });
    let mut by_msg: BTreeMap<String, usize> = BTreeMap::new();
    for e in &res.errors {
        *by_msg.entry(e.message.clone()).or_default() += 1;
    }
    let mut v: Vec<_> = by_msg.into_iter().collect();
    v.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    for (m, n) in v.iter().take(25) {
        println!("  {n:5}  {m}");
    }
    for e in res.errors.iter().take(show_errors) {
        let tok = e.token as usize;
        let lo = corpus.toks.lo[tok] as usize;
        let file = &corpus.files[e.file];
        let text = std::str::from_utf8(
            &corpus.src[corpus.file_start[e.file] as usize..corpus.file_start[e.file + 1] as usize],
        )
        .unwrap();
        let line = text[..lo - corpus.file_start[e.file] as usize].matches('\n').count() + 1;
        let ctx_toks: Vec<&str> =
            (tok.saturating_sub(6)..(tok + 3).min(corpus.n_tokens())).map(|t| corpus.text(t)).collect();
        let line_text = text.lines().nth(line - 1).unwrap_or("").trim();
        let short = file.to_string_lossy().replace(&support::library_dir().to_string_lossy().to_string(), "");
        println!(
            "{short}:{line}: unit {} {:?} {} | near: {} | line: {}",
            e.unit,
            e.unit_range,
            e.message,
            ctx_toks.join(" "),
            &line_text[..line_text.len().min(90)]
        );
    }
    let _ = (trees, ast::ALL);
}
