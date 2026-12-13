//! Parses files with the CPU parser (header pass and every body, `CpuParser::parse_deep`) and lists the parse errors
//! with their line and the tokens around them: a grammar check over a set rustc accepts (the tests/ui run-pass
//! files), where every error is a gap in the grammar. CPU only.
//!
//! `cargo run --release -p concorde-syntax --example grammar_check -- [--root DIR] [--edition N] FILE...` or `--list
//! FILE` (one path per line, relative to `--root`; a `#revision` suffix is dropped). Each file is parsed in the
//! edition of its first `//@ edition:` directive (a range's lower bound, as the testkit), else `--edition` (default
//! 2015, compiletest's). Macro bodies and arguments are token trees here, as in the loader: what macros make is not
//! checked.

use concorde_lex::cpu::CpuLexer;
use concorde_syntax::cpu::{CpuOptions, CpuParser, Pool, Tokens};
use concorde_syntax::grammar;
use std::collections::BTreeSet;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut root = String::new();
    if let Some(i) = args.iter().position(|a| a == "--root") {
        root = args[i + 1].clone();
        args.drain(i..i + 2);
    }
    let mut default_edition = 2015u16;
    if let Some(i) = args.iter().position(|a| a == "--edition") {
        default_edition = args[i + 1].parse().expect("--edition N");
        args.drain(i..i + 2);
    }
    let mut files: Vec<String> = vec![];
    if let Some(i) = args.iter().position(|a| a == "--list") {
        let list = std::fs::read_to_string(&args[i + 1]).expect("list");
        files.extend(list.lines().filter(|l| !l.is_empty()).map(|l| l.split('#').next().unwrap().to_string()));
        args.drain(i..i + 2);
    }
    files.extend(args);
    let files: BTreeSet<String> = files.into_iter().collect();
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(1);
    let lexer = CpuLexer::new(1);
    let (mut bad, mut n) = (0, 0);
    for f in &files {
        let path = if root.is_empty() { f.clone() } else { format!("{root}/{f}") };
        let Ok(src) = std::fs::read(&path) else { continue };
        n += 1;
        let out = match lexer.lex_blocking(&src, &[0, src.len() as u32]) {
            Ok(o) => o,
            Err(e) => {
                println!("{f}:0: lex error: {e}");
                bad += 1;
                continue;
            }
        };
        let nt = out.token_count();
        let iota: Vec<u32> = (0..nt as u32).collect();
        let mut flags = out.flags().to_vec();
        concorde_lex::mark_edition(out.kind(), &mut flags, out.aux(), edition_of(&src).unwrap_or(default_edition));
        let toks =
            Tokens { kind: out.kind(), flags: &flags, lo: &iota, aux: out.aux(), file_start: &out.file_token_start };
        let r = match parser.parse_deep(&pool, &toks, &CpuOptions::exact()) {
            Ok(r) => r.0,
            Err(e) => {
                println!("{f}:0: parser failed: {e}");
                bad += 1;
                continue;
            }
        };
        if r.errors.is_empty() {
            continue;
        }
        bad += 1;
        for e in r.errors.iter().take(3) {
            let t = (e.token as usize).min(nt.saturating_sub(1));
            let byte = out.lo().get(t).copied().unwrap_or(0) as usize;
            let line = 1 + src[..byte.min(src.len())].iter().filter(|&&b| b == b'\n').count();
            let ctx: Vec<String> = (t.saturating_sub(3)..(t + 3).min(nt))
                .map(|i| String::from_utf8_lossy(&src[out.lo()[i] as usize..out.hi()[i] as usize]).into_owned())
                .collect();
            println!("{f}:{line}: {} | {}", e.message, ctx.join(" "));
        }
    }
    eprintln!("{n} files, {bad} with parse errors");
}

/// The edition of a test's first `//@ edition:` (or `//@[rev] edition:`) directive: the year, or a range's lower
/// bound.
fn edition_of(src: &[u8]) -> Option<u16> {
    let text = String::from_utf8_lossy(src);
    text.lines().find_map(|l| {
        let rest = l.trim_start().strip_prefix("//@")?;
        let rest = if rest.starts_with('[') { &rest[rest.find(']')? + 1..] } else { rest };
        let v = rest.trim_start().strip_prefix("edition")?.trim_start().strip_prefix(':')?.trim();
        v.get(..4)?.parse().ok()
    })
}
