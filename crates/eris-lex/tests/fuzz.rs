//! Differential fuzzing of the GPU lexer against `rustc_lexer`: random token soup built from fragments that stress
//! strings, raw strings, comments, chars, lifetimes, numbers and Unicode, at tiny chunk sizes so tokens cross chunk
//! boundaries constantly. Set FUZZ_BATCHES to run longer.

mod common;

use common::canon::from_gpu;
use common::cmp::{Report, compare};
use common::{lex_files_chunked, refl};

const FRAGMENTS: &[&str] = &[
    "\"", "'", "\\", "#", "##", "r#\"", "r\"", "r##\"", "\"#", "\"##", "/*", "*/", "//", "///", "//!", "/**", "/*!",
    "\n", "\n\n", " ", "\t", "\r\n", "b'", "b\"", "br\"", "br#\"", "c\"", "cr#\"", "r#", "r#a", "'a", "'r#a", "'\\n'",
    "'x'", "0x", "0b", "0o", "1.", ".", "..", "e", "E", "+", "-", "1e", "1", "0", "_", "x", "foo", "é", "日", "😀",
    "\u{2028}", "\u{85}", "\u{a0}", "(", ")", "[", "]", "{", "}", ";", ",", ":", "=", "<", ">", "!", "&", "|", "*",
    "/", "%", "^", "~", "?", "@", "$", "`", "#!", "u8", "f32", "\u{feff}", "\0", "\u{7f}", "'\n'", "\\\n", "\"\\\"",
    "'\\'", "//\n", "/*\n*/",
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn random_file(rng: &mut Rng) -> String {
    let n = 1 + rng.below(120);
    let mut s = String::new();
    // A per-file bias towards a few fragments makes long coherent constructs more likely.
    let favourites: Vec<&str> = (0..4).map(|_| FRAGMENTS[rng.below(FRAGMENTS.len())]).collect();
    for _ in 0..n {
        if rng.below(3) == 0 {
            s.push_str(favourites[rng.below(4)]);
        } else {
            s.push_str(FRAGMENTS[rng.below(FRAGMENTS.len())]);
        }
        if rng.below(8) == 0 {
            s.push_str(&"x".repeat(rng.below(30)));
        }
    }
    s
}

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
        for (i, src) in files.iter().enumerate() {
            let mine = from_gpu(&l.toks, &l.sym_text, &l.file_start, i);
            let reference = refl::lex(src);
            errors += reference.iter().filter(|t| t.kind == eris_lex::TokenKind::Error).count() as u64;
            total_tokens += reference.len() as u64;
            let before = rep.disagreements();
            compare(&format!("batch{batch}/chunk{chunk}/file{i}"), src, &mine, &reference, &mut rep);
            if rep.disagreements() > before {
                println!("MISMATCH batch {batch} chunk {chunk} file {i}: {src:?}");
            }
            total_files += 1;
        }
    }
    println!("fuzz: {total_files} files, {total_tokens} reference tokens ({errors} error tokens)");
    rep.print("GPU vs rustc_lexer, fuzz");
    assert_eq!(rep.disagreements(), 0);
}
