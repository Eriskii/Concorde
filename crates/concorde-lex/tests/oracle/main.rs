//! Token-by-token comparison of the GPU lexer with `proc-macro2` and `rustc_lexer` over the toolchain's rust-src
//! library directory. Run with `cargo test --release -p concorde-lex --test oracle -- --nocapture`.

#[path = "../common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};

use common::canon::{CTok, from_gpu};
use common::cmp::{Report, compare};
use common::{lex_files, pm2, refl};
use concorde_lex::TokenKind;

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        let md = std::fs::symlink_metadata(&p).unwrap();
        if md.is_dir() {
            collect(&p, out);
        } else if md.is_file() && p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

fn library_dir() -> PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().unwrap();
    let sysroot = String::from_utf8(out.stdout).unwrap();
    PathBuf::from(sysroot.trim()).join("lib/rustlib/src/rust/library")
}

struct FileResult {
    pm2: Report,
    refl: Report,
    pm2_rejected: Option<String>,
    pm2_joint: Vec<(String, u64)>,
}

fn check_file(label: &str, src: &str, mine: &[CTok]) -> FileResult {
    let mut res =
        FileResult { pm2: Report::default(), refl: Report::default(), pm2_rejected: None, pm2_joint: Vec::new() };
    let reference = refl::lex(src);
    compare(label, src, mine, &reference, &mut res.refl);
    match pm2::tokens(src) {
        Err(e) => res.pm2_rejected = Some(e.0),
        Ok(mut toks) => {
            for t in &mut toks {
                if t.tok.kind == TokenKind::DocComment {
                    let text = &src[t.tok.lo..t.tok.hi];
                    let want = pm2::doc_literal(text, t.tok.flags & concorde_lex::TokenFlags::DOC_BLOCK != 0);
                    if t.tok.name.as_deref() != Some(&want) {
                        res.pm2.miss("doc comment text".into(), || format!("{label}:{}", t.tok.lo));
                    }
                    t.tok.name = None;
                }
                if t.tok.kind == TokenKind::Punct && t.pm_joint != t.tok.joint {
                    let next = src[t.tok.hi..].chars().next().unwrap_or(' ');
                    let cat = if next == '\'' { "before a quote" } else { "other" };
                    res.pm2_joint.push((format!("proc-macro2 spacing differs from rustc rule, next char {cat}"), 1));
                }
            }
            let oracle: Vec<CTok> = toks.into_iter().map(|t| t.tok).collect();
            compare(label, src, mine, &oracle, &mut res.pm2);
        }
    }
    res
}

fn load_sources() -> Vec<(String, String)> {
    let root = library_dir();
    let mut paths = Vec::new();
    collect(&root, &mut paths);
    let mut sources: Vec<(String, String)> = Vec::new();
    let mut non_utf8 = 0;
    for p in &paths {
        match String::from_utf8(std::fs::read(p).unwrap()) {
            Ok(s) => sources.push((p.strip_prefix(&root).unwrap().display().to_string(), s)),
            Err(_) => non_utf8 += 1,
        }
    }
    let total_bytes: usize = sources.iter().map(|s| s.1.len()).sum();
    let total_lines: usize = sources.iter().map(|s| s.1.matches('\n').count()).sum();
    println!(
        "corpus: {} files ({} not UTF-8, skipped), {} bytes, {} lines under {}",
        sources.len(),
        non_utf8,
        total_bytes,
        total_lines,
        root.display()
    );
    sources
}

/// Checks the tokens of one lexer (given as flat arrays over all files) against both oracles, file by file.
fn run_oracle(who: &str, sources: &[(String, String)], toks: &[common::Tok], sym_text: &[Vec<u8>], file_start: &[u32]) {
    println!("{who} tokens: {}, symbols: {}", toks.len(), sym_text.len());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per = sources.len().div_ceil(threads);
    let results: Vec<FileResult> = std::thread::scope(|s| {
        let handles: Vec<_> = sources
            .chunks(per)
            .enumerate()
            .map(|(ci, chunk)| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .enumerate()
                        .map(|(k, (label, src))| {
                            let f = ci * per + k;
                            let mine = from_gpu(toks, sym_text, file_start, f);
                            check_file(label, src, &mine)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });

    let (mut pm2, mut refl_rep) = (Report::default(), Report::default());
    let mut rejected = Vec::new();
    let mut joint: std::collections::BTreeMap<String, u64> = Default::default();
    for (r, (label, _)) in results.into_iter().zip(sources) {
        pm2.merge(r.pm2);
        refl_rep.merge(r.refl);
        if let Some(e) = r.pm2_rejected {
            rejected.push(format!("{label}: {e}"));
        }
        for (k, n) in r.pm2_joint {
            *joint.entry(k).or_default() += n;
        }
    }
    refl_rep.print(&format!("{who} vs rustc_lexer (ra-ap-rustc_lexer 0.174.0)"));
    pm2.print(&format!("{who} vs proc-macro2 (fallback lexer)"));
    println!("files rejected by proc-macro2: {}", rejected.len());
    for r in rejected.iter().take(10) {
        println!("    {r}");
    }
    for (k, n) in &joint {
        println!("informational: {n} puncts: {k}");
    }
    assert_eq!(refl_rep.disagreements(), 0, "{who} disagrees with rustc_lexer");
    assert_eq!(pm2.disagreements(), 0, "{who} disagrees with proc-macro2");
}

#[test]
fn rust_src_oracle() {
    let sources = load_sources();
    let files: Vec<&[u8]> = sources.iter().map(|s| s.1.as_bytes()).collect();
    let l = lex_files(&files);
    run_oracle("GPU lexer", &sources, &l.toks, &l.sym_text, &l.file_start);
}

#[test]
fn rust_src_oracle_cpu() {
    let sources = load_sources();
    let files: Vec<&[u8]> = sources.iter().map(|s| s.1.as_bytes()).collect();
    let l = common::cpu::lex_files_cpu(&files);
    run_oracle("CPU lexer", &sources, &l.toks, &l.sym_text, &l.file_start);
}
