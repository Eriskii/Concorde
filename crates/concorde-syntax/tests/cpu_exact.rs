//! The CPU parser's output must be byte-identical to the GPU parser's: every buffer, the error list and the body
//! table. Tokens come from the GPU lexer. Run with `cargo test --release -p concorde-syntax --test cpu_exact`.

mod cpu_support;

use concorde_syntax::cpu::{CpuOptions, CpuParser, CpuSyntax, Pool};
use concorde_syntax::grammar;
use concorde_syntax::parse::ParseLimits;
use cpu_support::{Gpu, Host, compare, core_alloc_std, library_dir, rs_files};
use std::time::Instant;

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

fn cpu_run(parser: &CpuParser, pool: &Pool, h: &Host, opts: &CpuOptions) -> CpuSyntax {
    parser.parse(pool, &h.tokens(), opts).unwrap()
}

#[test]
fn tiny_sources_match() {
    let gpu = Gpu::new();
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(4);
    let srcs: [&[u8]; 4] = [
        b"pub fn add<T: Copy>(a: T, b: &mut [u8; 3]) -> Vec<T> where T: Sized { 1 + 2 }",
        b"#![allow(x)]\n/// doc\n#[derive(Debug)] pub struct S<'a, T: 'a>(&'a T, pub u8); impl<T> S<'_, T> { const C: u8 = 3; }",
        b"mod m { pub(crate) mod n { fn f() {} } use a::{b, c::*}; } extern \"C\" { fn g(x: u8, ...); }",
        b"",
    ];
    let host = gpu.lex_sources(&srcs);
    let g = gpu.parse(&host, None);
    for (opts, exact) in [(CpuOptions::exact(), true), (CpuOptions::coarse(), false)] {
        let c = cpu_run(&parser, &pool, &host, &opts);
        compare(&g, &c, exact).unwrap();
        assert!(c.errors.is_empty(), "{:?}", c.errors);
    }
}

#[test]
fn bare_trait_objects_match_gpu_and_cpu() {
    let gpu = Gpu::new();
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(4);
    let srcs: [&[u8]; 2] = [
        b"type Result<T> = result::Result<T, Box<error::Error + Send + Sync>>;\n\
          fn f(a: Box<Any + 'static>, b: &(Fn(u8) -> u8 + Send)) -> Box<::std::error::Error + Send> { let _ = (a as Box<Any + 'static>); let _ = 1 as usize + 2; }",
        b"fn g() { let _ = Box::<error::Error + Send + Sync>::from(0); }",
    ];
    let host = gpu.lex_sources(&srcs);
    let g = gpu.parse(&host, None);
    assert!(g.errors.is_empty(), "GPU errors: {:?}", g.errors);
    for (opts, exact) in [(CpuOptions::exact(), true), (CpuOptions::coarse(), false)] {
        let c = cpu_run(&parser, &pool, &host, &opts);
        compare(&g, &c, exact).unwrap();
        assert!(c.errors.is_empty(), "CPU errors: {:?}", c.errors);
    }
}

#[test]
fn core_alloc_std_batch_matches() {
    let gpu = Gpu::new();
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(threads());
    let paths = core_alloc_std();
    let host = gpu.lex_paths(&paths);
    println!("{} files, {} tokens", host.n_files(), host.n());
    let g = gpu.parse(&host, None);
    assert!(g.errors.is_empty(), "GPU reports {:?}", g.errors.first());
    println!("{} nodes, {} units, {} bodies", g.n_nodes, g.units, g.body_nodes.len());
    // The default (the GPU's own decomposition: every status word must match), then the coarse one (valid input).
    let exact = cpu_run(&parser, &pool, &host, &CpuOptions::exact());
    assert_eq!(exact.stats.reruns, 0);
    compare(&g, &exact, true).unwrap();
    let coarse = cpu_run(&parser, &pool, &host, &CpuOptions::coarse());
    compare(&g, &coarse, false).unwrap();
    // The decompositions the split test uses (and chunk = 1, the most extreme).
    for (split_big, chunk) in [(u32::MAX, 512), (2048, 512), (256, 64), (64, 16), (16, 1)] {
        let mut lim = ParseLimits::for_tokens(host.n(), host.n_files());
        lim.split_big = split_big;
        lim.chunk = chunk;
        let g2 = gpu.parse(&host, Some(lim.clone()));
        let c2 = cpu_run(&parser, &pool, &host, &CpuOptions::from_limits(&lim));
        compare(&g2, &c2, true).unwrap_or_else(|e| panic!("split_big {split_big} chunk {chunk}: {e}"));
        compare(&g, &c2, false).unwrap_or_else(|e| panic!("vs default, split_big {split_big} chunk {chunk}: {e}"));
    }
}

#[test]
fn deterministic_across_runs_and_thread_counts() {
    let gpu = Gpu::new();
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let lib = library_dir();
    let paths = rs_files(&lib.join("core/src"));
    let host = gpu.lex_paths(&paths);
    let lim = ParseLimits::for_tokens(host.n(), host.n_files());
    let g = gpu.parse(&host, Some(lim.clone()));
    for t in [1, 3, threads(), 2 * threads()] {
        let pool = Pool::new(t);
        for (opts, exact) in [(CpuOptions::coarse(), false), (CpuOptions::from_limits(&lim), true)] {
            for _ in 0..3 {
                let c = cpu_run(&parser, &pool, &host, &opts);
                compare(&g, &c, exact).unwrap_or_else(|e| panic!("{t} threads: {e}"));
            }
        }
    }
}

/// Every `.rs` file under the toolchain's `library` directory, one corpus each, with the GPU's decomposition
/// (every status word identical) and the coarse one (arena identical).
#[test]
fn every_library_file_matches_per_file() {
    let gpu = Gpu::new();
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(threads());
    let paths = rs_files(&library_dir());
    let host = gpu.lex_paths(&paths);
    // Token ranges per file come from the batch lex (the GPU lexer's tokens do not depend on the other files).
    let file_tok: Vec<u32> =
        host.file_start.iter().map(|&start| host.lo.partition_point(|&l| l < start) as u32).collect();
    let started = Instant::now();
    let (mut checked, mut with_errors, mut skipped_empty) = (0, 0, 0);
    for (f, path) in paths.iter().enumerate() {
        let file_len = host.file_start[f + 1] - host.file_start[f];
        let one = host.single_file(f, file_len, &file_tok);
        if one.n() == 0 {
            skipped_empty += 1;
            continue;
        }
        let g = gpu.parse(&one, None);
        let exact = cpu_run(&parser, &pool, &one, &CpuOptions::exact());
        compare(&g, &exact, true).unwrap_or_else(|e| panic!("{} (exact): {e}", path.display()));
        let coarse = cpu_run(&parser, &pool, &one, &CpuOptions::coarse());
        compare(&g, &coarse, false).unwrap_or_else(|e| panic!("{} (coarse): {e}", path.display()));
        with_errors += !g.errors.is_empty() as usize;
        checked += 1;
    }
    println!(
        "{checked} files identical ({with_errors} of them with parse errors, {skipped_empty} empty skipped) in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    // And the whole library as one corpus (55 MB).
    let g = gpu.parse(&host, None);
    let c = cpu_run(&parser, &pool, &host, &CpuOptions::exact());
    compare(&g, &c, true).unwrap_or_else(|e| panic!("whole library: {e}"));
}
