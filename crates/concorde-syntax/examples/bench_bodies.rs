//! Times the body pass: (a) a sample of 3,000 function bodies, (b) every body of core+alloc+std.
//! Tokens come from the TEMPORARY proc-macro2 scaffolding in `tests/support`, not from the GPU lexer.
//!
//! `cargo run --release -p concorde-syntax --example bench_bodies -- [--runs N] [--sample K] [--idle MS] [--profile] [dir..]`
//! `--idle MS` sleeps before run 0 of each variant so the GPU clocks are low (cold-clock first run).
//!
//! Each run starts from a fresh header parse (not timed here) and times only `Parser::parse_bodies`: `gpu` is the
//! command buffer's GPU time (units of every level, scan, relocation), `wall` the whole call on the host
//! (allocations, queue setup, the batch, the readback of counts and errors). The body table build is timed
//! separately. Run 0 is the first GPU work after the header parse of a fresh process (cold clocks).

#[path = "../tests/support/mod.rs"]
mod support;

use concorde_gpu::MetalContext;
use concorde_syntax::ast;
use concorde_syntax::bodies::{Select, build_body_table};
use concorde_syntax::parse::{ParseLimits, ParseResult, Parser};
use concorde_syntax::tree;
use std::time::Instant;
use support::{Corpus, Uploaded};

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Critical path of a pass in machine instructions: the longest unit of every level, summed.
fn critical(res: &ParseResult) -> (u64, Vec<(usize, u32, u64)>) {
    let steps = &res.stats.unit_steps;
    let lb = &res.stats.level_bounds;
    let mut total = 0u64;
    let mut per_level = Vec::new();
    for l in 0..lb.len() - 1 {
        if lb[l + 1] <= lb[l] {
            break;
        }
        let lv = &steps[lb[l] as usize..lb[l + 1] as usize];
        let mx = lv.iter().map(|s| s.0).max().unwrap();
        per_level.push((lv.len(), mx, lv.iter().map(|s| s.0 as u64).sum()));
        total += mx as u64;
    }
    (total, per_level)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut runs, mut sample, mut profile, mut idle_ms) = (5usize, 3000usize, false, 0u64);
    let mut dirs = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--runs" => {
                runs = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--sample" => {
                sample = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--profile" => profile = true,
            "--idle" => {
                idle_ms = args[i + 1].parse().unwrap();
                i += 1;
            }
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
    let corpus = Corpus::from_files(&paths);
    println!("{} files, {} tokens (scaffolding lexer)", corpus.n_files(), corpus.n_tokens());
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let parser = Parser::new(&ctx).unwrap();
    let up = Uploaded::new(&ctx, &corpus);
    let batch = ctx.begin_batch().unwrap();
    let trees = tree::encode_token_trees(&ctx, &batch, &up.input()).unwrap();
    batch.commit_and_wait().unwrap();
    println!("program: {} instructions", parser.program.len());

    let headers = || {
        let lim = ParseLimits::for_tokens(corpus.n_tokens(), corpus.n_files());
        parser.parse(&ctx, &trees, &up.input(), lim).unwrap()
    };
    for (name, all) in [("(a) sample", false), ("(b) all bodies", true)] {
        let mut gpu = Vec::new();
        let mut wall = Vec::new();
        let mut table_ms = Vec::new();
        let mut last = None;
        for run in 0..runs {
            let res = headers();
            let t = Instant::now();
            let (table, tms) = build_body_table(&ctx, &res.ast).unwrap();
            table_ms.push(tms);
            let n = table.len();
            let heads = res.ast.head.as_slice();
            let nodes = table.nodes.as_slice();
            let units = table.units.as_slice();
            let fn_entries: Vec<u32> =
                (0..n as u32).filter(|&e| ast::kind_of(heads[nodes[e as usize] as usize]) == ast::FN_BODY).collect();
            let idx: Vec<u32> = if all {
                vec![]
            } else {
                let stride = (fn_entries.len() / sample).max(1);
                fn_entries.iter().copied().step_by(stride).take(sample).collect()
            };
            let (k, toks) = if all {
                (n, units[..n].iter().map(|u| (u[1] - u[0]) as usize).sum::<usize>())
            } else {
                (idx.len(), idx.iter().map(|&e| (units[e as usize][1] - units[e as usize][0]) as usize).sum())
            };
            let sel = if all { Select::All } else { Select::Indices(&idx) };
            if run == 0 && idle_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(idle_ms));
            }
            let t1 = Instant::now();
            let out = parser.parse_bodies(&ctx, &trees, &up.input(), res, &table, sel, None).unwrap();
            let w = t1.elapsed().as_secs_f64() * 1e3;
            let _ = t;
            gpu.push(out.stats.gpu_ms);
            wall.push(w);
            println!(
                "{name} run {run}: {k} bodies, {toks} tokens ({:.1}/body): table {tms:.2} ms gpu | parse_bodies gpu {:.2} ms, wall {w:.2} ms | {} units, {} levels, {} retries, {} errors",
                toks as f64 / k as f64,
                out.stats.gpu_ms,
                out.stats.units,
                out.stats.levels_used,
                out.stats.retries,
                out.errors.len()
            );
            last = Some(out);
        }
        let out = last.unwrap();
        let (crit, per_level) = critical(&out);
        println!(
            "{name}: first run gpu {:.2} ms wall {:.2} ms | warm median gpu {:.2} ms wall {:.2} ms | critical path {crit} instrs",
            gpu[0],
            wall[0],
            median(&mut gpu[1..].to_vec().tap_nonempty(&gpu)),
            median(&mut wall[1..].to_vec().tap_nonempty(&wall)),
        );
        for (l, (n, mx, sum)) in per_level.iter().enumerate() {
            println!("    level {l}: {n} units, max {mx} instrs, total {sum}");
        }
        println!("    limits {:?}", out.stats.limits);
        println!("    deepest stack {} words, nodes {}", out.stats.max_stack_words, out.ast.n_nodes);
        let mut top: Vec<_> = out.stats.unit_steps.iter().collect();
        top.sort_by_key(|s| std::cmp::Reverse(s.0));
        for s in top.iter().take(if std::env::var_os("SHOW_UNITS").is_some() { 12 } else { 4 }) {
            println!("    longest unit: {} instrs over {} tokens (tokens {}..{})", s.0, s.2 - s.1, s.1, s.2);
            if std::env::var_os("SHOW_UNITS").is_some() {
                let txt: Vec<&str> = (s.1..s.2.min(s.1 + 90)).map(|t| corpus.text(t as usize)).collect();
                println!("        {}", txt.join(" "));
            }
        }
        if profile {
            unsafe { std::env::set_var("CONCORDE_SYN_PROFILE", "1") };
            let res = headers();
            let (table, _) = build_body_table(&ctx, &res.ast).unwrap();
            let _ = parser.parse_bodies(&ctx, &trees, &up.input(), res, &table, Select::All, None).unwrap();
            unsafe { std::env::remove_var("CONCORDE_SYN_PROFILE") };
        }
    }
}

trait TapNonEmpty {
    fn tap_nonempty(self, fallback: &[f64]) -> Vec<f64>;
}
impl TapNonEmpty for Vec<f64> {
    fn tap_nonempty(self, fallback: &[f64]) -> Vec<f64> {
        if self.is_empty() { fallback.to_vec() } else { self }
    }
}
