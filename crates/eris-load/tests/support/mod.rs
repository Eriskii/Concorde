//! Shared helpers of the integration tests.
#![allow(dead_code)]

use eris_lex::cpu::CpuLexer;
use eris_load::{LoadOptions, Loaded, Loader};
use eris_syntax::cpu::{CpuOptions, CpuParser, Pool, Tokens};
use eris_syntax::grammar;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// `<sysroot>/lib/rustlib/src/rust/library` of the toolchain on PATH.
pub fn library() -> PathBuf {
    static LIB: OnceLock<PathBuf> = OnceLock::new();
    LIB.get_or_init(|| {
        let out = Command::new(std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into()))
            .args(["--print", "sysroot"])
            .output()
            .expect("rustc on PATH");
        PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
    })
    .clone()
}

pub fn loader(threads: usize) -> Loader {
    Loader::new(threads).expect("loader")
}

pub fn load(threads: usize, f: impl FnOnce(&mut LoadOptions)) -> Loaded {
    let mut opts = LoadOptions::new(library());
    f(&mut opts);
    loader(threads).load(opts).expect("load")
}

/// Strips `..` and `.` components lexically.
pub fn normalize(p: &Path) -> PathBuf {
    eris_load::modpath::normalize(p)
}

/// A scratch directory under the target tmp dir, emptied first.
pub fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn first_diff<T: PartialEq + std::fmt::Debug>(name: &str, a: &[T], b: &[T]) {
    assert_eq!(a.len(), b.len(), "{name}: length");
    if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
        panic!("{name}: first difference at {i}: global {:?} vs one-shot {:?}", a[i], b[i]);
    }
}

/// Lexes and parses all of `ld`'s files in one batch and compares every column and table with `ld`'s.
pub fn assert_equals_one_shot(ld: &Loaded) {
    let paths: Vec<&std::path::Path> = ld.files.iter().map(|f| f.path.as_path()).collect();
    let lexer = CpuLexer::new(8);
    let one = lexer.lex_paths(&paths).unwrap();
    one.lex.check().unwrap();
    assert_eq!(one.src.bytes(), ld.src(), "source bytes");
    assert_eq!(one.file_start, ld.file_start, "file_start");
    let lx = &one.lex;
    first_diff("kind", ld.kind(), lx.kind());
    first_diff("flags", ld.flags(), lx.flags());
    first_diff("lo", ld.lo(), lx.lo());
    first_diff("hi", ld.hi(), lx.hi());
    first_diff("aux", ld.aux(), lx.aux());
    first_diff("sym_lo", ld.sym_lo(), lx.sym_lo());
    first_diff("sym_hi", ld.sym_hi(), lx.sym_hi());
    first_diff("file_tok", &ld.file_tok, &lx.file_token_start);

    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(8);
    let toks = Tokens { kind: lx.kind(), flags: lx.flags(), lo: lx.lo(), aux: lx.aux(), file_start: &one.file_start };
    let out = parser.parse(&pool, &toks, &CpuOptions::exact()).unwrap();
    assert!(out.errors.is_empty());
    first_diff("class", ld.class(), out.trees.class.as_slice());
    first_diff("tree_match", ld.tree_match(), out.trees.tree_match.as_slice());
    first_diff("file_err", &ld.file_err, out.trees.file_err.as_slice());
    assert_eq!(ld.n_nodes, out.ast.n_nodes, "node count");
    first_diff("head", ld.head(), out.ast.head.as_slice());
    first_diff("parent", ld.parent(), out.ast.parent.as_slice());
    first_diff("size", ld.size(), out.ast.size.as_slice());
    first_diff("tok_lo", ld.tok_lo(), out.ast.tok_lo.as_slice());
    first_diff("tok_hi", ld.tok_hi(), out.ast.tok_hi.as_slice());
    first_diff("payload", ld.payload(), out.ast.payload.as_slice());
    eprintln!(
        "{} files, {} tokens, {} nodes, {} symbols identical to a one-shot lex and parse",
        ld.n_files(),
        ld.n_tokens,
        ld.n_nodes,
        ld.syms.count()
    );
}
