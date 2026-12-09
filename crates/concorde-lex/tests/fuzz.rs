//! Differential fuzzing of the GPU and CPU lexers against `rustc_lexer`: random token soup built from fragments that stress
//! strings, raw strings, comments, chars, lifetimes, numbers and Unicode, at tiny chunk sizes so tokens cross chunk
//! boundaries constantly. Set FUZZ_BATCHES to run longer.

mod common;

use common::canon::from_gpu;
use common::cmp::{Report, compare};
use common::fuzzgen::{Rng, random_file};
use common::{lex_files_chunked, refl};

#[test]
fn fuzz_against_rustc_lexer() {
    let batches: u64 = std::env::var("FUZZ_BATCHES").ok().and_then(|v| v.parse().ok()).unwrap_or(150);
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let chunk_sizes = [1u32, 2, 3, 4, 5, 8, 13, 32, 100];
    let mut total_files = 0u64;
    let mut total_tokens = 0u64;
    let mut errors = 0u64;
    let mut rep = Report::default();
    for batch in 0..batches {
        let files: Vec<String> = (0..48).map(|_| random_file(&mut rng)).collect();
        let chunk = chunk_sizes[(batch as usize) % chunk_sizes.len()];
        let bytes: Vec<&[u8]> = files.iter().map(|f| f.as_bytes()).collect();
        let l = lex_files_chunked(&bytes, chunk);
        let c = common::cpu::lex_files_cpu(&bytes);
        for (i, src) in files.iter().enumerate() {
            let mine = from_gpu(&l.toks, &l.sym_text, &l.file_start, i);
            let cpu_mine = from_gpu(&c.toks, &c.sym_text, &c.file_start, i);
            let reference = refl::lex(src);
            errors += reference.iter().filter(|t| t.kind == concorde_lex::TokenKind::Error).count() as u64;
            total_tokens += reference.len() as u64;
            let before = rep.disagreements();
            compare(&format!("batch{batch}/chunk{chunk}/file{i}"), src, &mine, &reference, &mut rep);
            if rep.disagreements() > before {
                println!("MISMATCH batch {batch} chunk {chunk} file {i}: {src:?}");
            }
            let before = rep.disagreements();
            compare(&format!("cpu/batch{batch}/file{i}"), src, &cpu_mine, &reference, &mut rep);
            if rep.disagreements() > before {
                println!("CPU MISMATCH batch {batch} file {i}: {src:?}");
            }
            total_files += 1;
        }
    }
    println!("fuzz: {total_files} files, {total_tokens} reference tokens ({errors} error tokens)");
    rep.print("GPU and CPU lexers vs rustc_lexer, fuzz");
    assert_eq!(rep.disagreements(), 0);
}
