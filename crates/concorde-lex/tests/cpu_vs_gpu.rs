//! The CPU lexer against the GPU lexer: the buffers must be byte-identical (token arrays, symbol ids and table,
//! counts, status words), on all of rust-src, on the fuzz corpus, on degenerate inputs and on the overflow paths.
//! Run with `cargo test --release -p concorde-lex --test cpu_vs_gpu -- --nocapture`.

mod common;

use common::cpu::{assert_same, concat, gpu_lex, lexer};
use common::fuzzgen::{Rng, random_file};
use common::{library_dir, rs_files};
use concorde_lex::LexLimits;
use concorde_lex::cpu::CpuLexer;

/// Lexes with both lexers under the same limits and asserts identical output.
fn same(label: &str, files: &[&[u8]], limits: Option<LexLimits>) {
    let (src, file_start) = concat(files);
    let limits = limits.unwrap_or_else(|| LexLimits::for_source(src.len()));
    let cpu = lexer().lex_with(&src, &file_start, limits).unwrap();
    let gpu = gpu_lex(&src, &file_start, limits, 256);
    assert_same(label, &cpu, &gpu);
}

#[test]
fn rust_src_every_file_identical() {
    let paths = rs_files(&library_dir());
    let contents: Vec<Vec<u8>> = paths.iter().map(|p| std::fs::read(p).unwrap()).collect();
    let files: Vec<&[u8]> = contents.iter().map(|c| c.as_slice()).collect();
    let (src, file_start) = concat(&files);
    let limits = LexLimits::for_source(src.len());
    let gpu = gpu_lex(&src, &file_start, limits, 256);
    gpu.check().unwrap();
    println!(
        "{} files, {} bytes, {} tokens, {} symbols",
        paths.len(),
        src.len(),
        gpu.token_count(),
        gpu.symbol_count()
    );
    // Several thread counts: the output must not depend on scheduling.
    for threads in [1, 2, 7, 18] {
        let cpu = CpuLexer::new(threads).lex_with(&src, &file_start, limits).unwrap();
        assert_same(&format!("rust-src, {threads} threads"), &cpu, &gpu);
        let want: Vec<u32> = (0..=paths.len()).map(|f| file_start[f]).collect();
        assert_eq!(want, file_start);
        // File boundaries in token indices: every token of file f starts inside file f.
        let (lo, fts) = (cpu.lo(), &cpu.file_token_start);
        for f in 0..paths.len() {
            for &t in &lo[fts[f] as usize..fts[f + 1] as usize] {
                assert!(t >= file_start[f] && t < file_start[f + 1].max(file_start[f] + 1));
            }
        }
    }
    // Also every file on its own (different symbol ids, different token positions).
    for (i, p) in paths.iter().enumerate().step_by(7) {
        same(&p.display().to_string(), &[files[i]], None);
    }
}

#[test]
fn fuzz_corpus_identical() {
    let batches: u64 = std::env::var("FUZZ_BATCHES").ok().and_then(|v| v.parse().ok()).unwrap_or(150);
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let chunk_sizes = [1u32, 2, 3, 5, 13, 100, 256];
    let mut total_tokens = 0usize;
    for batch in 0..batches {
        let files: Vec<String> = (0..48).map(|_| random_file(&mut rng)).collect();
        let bytes: Vec<&[u8]> = files.iter().map(|f| f.as_bytes()).collect();
        let (src, file_start) = concat(&bytes);
        let limits = LexLimits::for_source(src.len());
        let chunk = chunk_sizes[batch as usize % chunk_sizes.len()];
        let gpu = gpu_lex(&src, &file_start, limits, chunk);
        let cpu = lexer().lex_with(&src, &file_start, limits).unwrap();
        assert_same(&format!("fuzz batch {batch} (gpu chunk {chunk})"), &cpu, &gpu);
        total_tokens += cpu.token_count();
    }
    println!("fuzz: {batches} batches, {total_tokens} tokens identical");
}

/// Invalid UTF-8, overlong sequences, surrogates and truncated sequences at the end of files: the GPU decoder's
/// answers are the reference.
#[test]
fn malformed_utf8_identical() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let pieces: &[&[u8]] = &[
        b"\xC0\x80",
        b"\xE0\x80\x80",
        b"\xED\xA0\x80",
        b"\xF4\x90\x80\x80",
        b"\xF8",
        b"\xFF",
        b"\x80",
        b"\xC2",
        b"\xE2\x82",
        b"\xF0\x9F\x98",
        b"\xE2\x80\xA8",
        b"\xC2\x85",
        "é".as_bytes(),
        "😀".as_bytes(),
        b"a",
        b" ",
        b"'",
        b"\"",
        b"/*",
        b"//",
        b"\n",
        b"r#",
        b"b'",
        b"1",
        b"x",
    ];
    for batch in 0..200 {
        let files: Vec<Vec<u8>> = (0..16)
            .map(|_| (0..1 + rng.below(40)).flat_map(|_| pieces[rng.below(pieces.len())].to_vec()).collect())
            .collect();
        let refs: Vec<&[u8]> = files.iter().map(|f| f.as_slice()).collect();
        same(&format!("malformed batch {batch}"), &refs, None);
    }
}

#[test]
fn degenerate_inputs_identical() {
    same("no files", &[], None);
    same("one empty file", &[b""], None);
    same("three empty files", &[b"", b"", b""], None);
    same("whitespace", &[b"\n\n\n   \t\r\n"], None);
    same("mixed", &[b"x", b"", b"y", b"\n", b"z"], None);
    same("bom and shebang", &[b"\xEF\xBB\xBF#!/bin/x\nfn a(){}", b"#![a]\n", b"#! /* c */ [b]", b"#!x"], None);
    // Within the per-thread GPU bounds (< 64 KiB): pure GPU matches the CPU twin byte for byte.
    let mid_line = "a + ".repeat(10_000);
    same("medium long line", &[mid_line.as_bytes()], None);
    let mid_comment = format!("/* {} */ x", "word ".repeat(10_000));
    same("medium long comment", &[mid_comment.as_bytes(), mid_comment.as_bytes()], None);
    let mid_str = format!("\"{}\" y", "line\n".repeat(10_000));
    same("medium long string", &[mid_str.as_bytes()], None);
    // Past the per-thread GPU bounds: encode_with reports fuel_exhausted fast, and lex_blocking falls back cleanly.
    let long_line = "a + ".repeat(50_000);
    let comment = format!("/* {} */ x", "word ".repeat(40_000));
    let big_str = format!("\"{}\" y", "line\n".repeat(30_000));
    let huge_ident = format!("{} + 1", "a".repeat(20_000));
    let huge_prologue = format!("#!{}[attr]\nfn f() {{}}", " ".repeat(20_000));
    for (label, data) in [
        ("long line", long_line.as_bytes()),
        ("long comment", comment.as_bytes()),
        ("long string", big_str.as_bytes()),
        ("huge ident", huge_ident.as_bytes()),
        ("huge prologue", huge_prologue.as_bytes()),
    ] {
        let (src, file_start) = concat(&[data]);
        let limits = LexLimits::for_source(src.len());
        let raw = gpu_lex(&src, &file_start, limits, 256);
        assert!(raw.fuel_exhausted(), "{label}: expected GPU bound flag");
        let (out, _) = common::with_gpu(256, |ctx, lex| {
            let buf = ctx.upload_slice(&src).unwrap();
            lex.lex_blocking(ctx, &buf, &file_start).unwrap()
        });
        let cpu = lexer().lex_blocking(&src, &file_start).unwrap();
        assert_eq!(cpu.token_count(), out.token_count(), "{label}: token count");
        assert_eq!(cpu.kind(), &out.kind.as_slice()[..out.token_count()], "{label}: kind");
        assert_eq!(cpu.aux(), &out.aux.as_slice()[..out.token_count()], "{label}: aux");
    }
    let many: Vec<String> = (0..2000).map(|i| format!("fn f{i}() {{ let x{i} = {i}u{}; }}", i % 7)).collect();
    let refs: Vec<&[u8]> = many.iter().map(|f| f.as_bytes()).collect();
    same("many small files", &refs, None);
}

#[test]
fn token_overflow_identical() {
    // Dense input: one token per byte; cut at several capacities, including inside and between files.
    let a = ";".repeat(3000);
    let b = "ident1 ident2 'x' 5u8 r#fn ".repeat(300);
    let c = "later_symbol only_here".to_string();
    let files: Vec<&[u8]> = vec![a.as_bytes(), b.as_bytes(), c.as_bytes()];
    let (src, _) = concat(&files);
    for token_capacity in [1, 5, 100, 2999, 3000, 3001, 3002, 3010, 4000, 5000, src.len() / 2] {
        let limits = LexLimits { token_capacity, symbol_table_capacity: 4096 };
        same(&format!("token capacity {token_capacity}"), &files, Some(limits));
    }
    // The overflow report, and a blocking lex that grows the limits and reruns.
    let (src, file_start) = concat(&files);
    let out =
        lexer().lex_with(&src, &file_start, LexLimits { token_capacity: 100, symbol_table_capacity: 4096 }).unwrap();
    assert!(out.check().unwrap_err().contains("token buffer"));
    assert!(out.token_overflow().is_some());
    let full = lexer().lex_blocking(&src, &file_start).unwrap();
    assert_eq!(full.token_count(), out.token_overflow().unwrap());
}

#[test]
fn symbol_overflow_status_identical() {
    // More distinct symbols than three quarters of the smallest table (1024 slots). Which symbols get slots when
    // the GPU's table overflows depends on thread timing, so only the status words and the token arrays other
    // than `aux` are compared.
    let src: String = (0..3600).map(|i| format!("a{i} ")).collect();
    let (bytes, file_start) = concat(&[src.as_bytes()]);
    let limits = LexLimits { token_capacity: 8192, symbol_table_capacity: 1024 };
    let cpu = lexer().lex_with(&bytes, &file_start, limits).unwrap();
    let gpu = gpu_lex(&bytes, &file_start, limits, 256);
    let st = gpu.status.as_slice();
    assert_eq!(st[0] & 1, 1);
    assert_eq!(cpu.status()[0], st[0]);
    assert_eq!(cpu.token_count(), gpu.token_count());
    assert_eq!(cpu.kind(), &gpu.kind.as_slice()[..gpu.token_count()]);
    assert_eq!(cpu.lo(), &gpu.lo.as_slice()[..gpu.token_count()]);
    assert_eq!(cpu.hi(), &gpu.hi.as_slice()[..gpu.token_count()]);
    assert!(cpu.check().unwrap_err().contains("symbol table"));
    // Just under the limit (768 of 1024) does not overflow and must be identical.
    let ok: String = (0..768).map(|i| format!("a{i} ")).collect();
    same(
        "symbols at the limit",
        &[ok.as_bytes()],
        Some(LexLimits { token_capacity: 8192, symbol_table_capacity: 1024 }),
    );
    let over: String = (0..769).map(|i| format!("a{i} ")).collect();
    let (bytes, fs) = concat(&[over.as_bytes()]);
    let limits = LexLimits { token_capacity: 8192, symbol_table_capacity: 1024 };
    assert!(lexer().lex_with(&bytes, &fs, limits).unwrap().symbol_overflow());
    assert!(gpu_lex(&bytes, &fs, limits, 256).symbol_overflow());
}

#[test]
fn lex_paths_matches_lex_of_the_loaded_bytes() {
    let root = library_dir().join("core/src/num");
    let paths = rs_files(&root);
    let loaded = lexer().lex_paths(&paths).unwrap();
    let contents: Vec<Vec<u8>> = paths.iter().map(|p| std::fs::read(p).unwrap()).collect();
    let files: Vec<&[u8]> = contents.iter().map(|c| c.as_slice()).collect();
    let (src, file_start) = concat(&files);
    assert_eq!(loaded.src.bytes(), &src[..]);
    assert_eq!(loaded.file_start, file_start);
    let gpu = gpu_lex(&src, &file_start, LexLimits::for_source(src.len()), 256);
    assert_same("lex_paths", &loaded.lex, &gpu);
    assert!(lexer().lex_paths(&[root.join("does-not-exist.rs")]).err().unwrap().contains("does-not-exist"));
}

/// The CPU lexer's output and source live in page-aligned memory the GPU reads in place (`wrap_pages`, no copy).
#[test]
fn output_wraps_without_copy() {
    let files: Vec<&[u8]> = vec![b"fn main() { let x = 1; }", b"struct S<'a>(&'a str);"];
    let (src, file_start) = concat(&files);
    let out = lexer().lex_blocking(&src, &file_start).unwrap();
    let ctx = concorde_gpu::MetalContext::empty().unwrap();
    let wrap = |region: &std::sync::Arc<concorde_lex::cpu::PageRegion>| {
        // SAFETY: a page-aligned mapping of `len()` bytes, kept alive by the `Arc` the buffer holds.
        unsafe { ctx.wrap_pages(region.as_ptr(), region.len(), region.clone()) }.unwrap()
    };
    let r = out.regions();
    let (kind, aux, head) = (wrap(&r.kind), wrap(&r.aux), wrap(&r.head));
    assert_eq!(kind.as_slice().as_ptr(), r.kind.as_ptr() as *const u8);
    assert_eq!(aux.as_slice().as_ptr(), r.aux.as_ptr() as *const u8);
    let region = concorde_lex::cpu::SrcRegion::from_bytes(&src).unwrap();
    assert_eq!(&wrap(region.region()).as_slice()[..src.len()], &src[..]);
    // The wrapped buffer keeps the memory alive after the output is dropped.
    let (n, kinds) = (out.token_count(), out.kind().to_vec());
    drop(out);
    assert_eq!(head.reinterpret::<u32>().as_slice()[0] as usize, n);
    assert_eq!(&kind.as_slice()[..n], &kinds[..]);
}

#[test]
fn a_panic_in_a_reader_ends_the_lex_instead_of_hanging_it() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let lexer = CpuLexer::new(6);
        let files: Vec<Vec<u8>> = (0..200).map(|i| format!("fn f{i}() {{}}\n").into_bytes()).collect();
        let refs: Vec<&[u8]> = files.iter().map(|f| f.as_slice()).collect();
        let (src, file_start) = concat(&refs);
        let region = concorde_lex::cpu::SrcRegion::from_bytes(&src).unwrap();
        let limits = LexLimits::for_source(src.len());
        let prepare = |f: usize| assert_ne!(f, 17, "injected failure");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            lexer.lex_region(&region, &file_start, limits, Some(&prepare)).map(|_| ())
        }));
        // The lexer is still usable afterwards.
        let again = lexer.lex_region(&region, &file_start, limits, Some(&|_| {})).unwrap();
        tx.send((r.is_err(), again.token_count())).unwrap();
    });
    let (panicked, tokens) = rx.recv_timeout(std::time::Duration::from_secs(20)).expect("the lex hung");
    assert!(panicked);
    assert_eq!(tokens, 200 * 6);
}

#[test]
fn lex_auto_routes_by_size_and_matches_twin() {
    // Small batch (< GPU_MIN_BYTES) routes to CPU even when a GPU lexer is provided.
    let small_files: Vec<String> = (0..16).map(|i| format!("pub fn f{i}(x: u32) -> u32 {{ x + {i} }}\n")).collect();
    let small_refs: Vec<&[u8]> = small_files.iter().map(|s| s.as_bytes()).collect();
    let (small_src, small_fs) = concat(&small_refs);
    assert!(small_src.len() < concorde_lex::GPU_MIN_BYTES);
    let small_ref = lexer().lex_blocking(&small_src, &small_fs).unwrap();
    common::with_gpu(256, |ctx, gpu| {
        let out = concorde_lex::lex_auto(Some((ctx, gpu)), lexer(), &small_src, &small_fs).unwrap();
        assert!(!out.is_gpu(), "small batch should stay on CPU");
        assert_eq!(out.token_count(), small_ref.token_count());
        assert_eq!(out.kind(), small_ref.kind());
        assert_eq!(out.aux(), small_ref.aux());
    });

    // Large multi-file batch (>= GPU_MIN_BYTES) routes to GPU when available and matches CpuLexer byte for byte.
    let big_files: Vec<String> = (0..64)
        .map(|f| {
            let mut s = format!("pub mod m{f} {{\n");
            for i in 0..250 {
                s.push_str(&format!("    pub fn f{f}_{i}(x: u32) -> u32 {{ x + {i}u32 }}\n"));
            }
            s.push_str("}\n");
            s
        })
        .collect();
    let big_refs: Vec<&[u8]> = big_files.iter().map(|s| s.as_bytes()).collect();
    let (big_src, big_fs) = concat(&big_refs);
    assert!(big_src.len() >= concorde_lex::GPU_MIN_BYTES);
    let big_ref = lexer().lex_blocking(&big_src, &big_fs).unwrap();
    common::with_gpu(256, |ctx, gpu| {
        let out = concorde_lex::lex_auto(Some((ctx, gpu)), lexer(), &big_src, &big_fs).unwrap();
        assert_eq!(out.is_gpu(), concorde_cpu::Capabilities::global().has_gpu());
        assert_eq!(out.token_count(), big_ref.token_count());
        assert_eq!(out.symbol_count(), big_ref.symbol_count());
        assert_eq!(out.kind(), big_ref.kind());
        assert_eq!(out.flags(), big_ref.flags());
        assert_eq!(out.lo(), big_ref.lo());
        assert_eq!(out.hi(), big_ref.hi());
        assert_eq!(out.aux(), big_ref.aux());
        assert_eq!(out.sym_lo(), big_ref.sym_lo());
        assert_eq!(out.sym_hi(), big_ref.sym_hi());
        assert_eq!(out.status(), big_ref.status());
    });
    let cpu_only = concorde_lex::lex_auto(None, lexer(), &big_src, &big_fs).unwrap();
    assert!(!cpu_only.is_gpu());
    assert_eq!(cpu_only.token_count(), big_ref.token_count());
    assert_eq!(cpu_only.aux(), big_ref.aux());
}
