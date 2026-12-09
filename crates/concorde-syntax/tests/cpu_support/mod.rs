//! Scaffolding for the CPU-vs-GPU exactness tests: tokens come from the GPU lexer (`concorde_lex::Lexer`) and are read
//! back to host memory (`gpu.rs`); the GPU parser's results are copied out and compared with the CPU path's
//! (`compare.rs`). `soup*.rs` generate random token streams.
#![allow(dead_code)]

pub mod compare;
pub mod gpu;
pub mod lockstep;
pub mod soup;
pub mod soup_ctl;
pub mod soup_expr;
pub mod soup_items;
#[allow(unused_imports)]
pub use soup_items::corpus;

#[allow(unused_imports)]
pub use compare::{compare, compare_tables};
#[allow(unused_imports)]
pub use gpu::{Gpu, GpuOut, Session};
#[allow(unused_imports)]
pub use lockstep::{Choice, Config, lockstep};

use concorde_syntax::cpu::Tokens;
use std::path::{Path, PathBuf};

/// Token contract arrays on the host.
#[derive(Clone, Default)]
pub struct Host {
    pub kind: Vec<u8>,
    pub flags: Vec<u8>,
    pub lo: Vec<u32>,
    pub aux: Vec<u32>,
    pub file_start: Vec<u32>,
}

impl Host {
    pub fn tokens(&self) -> Tokens<'_> {
        Tokens { kind: &self.kind, flags: &self.flags, lo: &self.lo, aux: &self.aux, file_start: &self.file_start }
    }

    pub fn n(&self) -> usize {
        self.kind.len()
    }

    pub fn n_files(&self) -> usize {
        self.file_start.len() - 1
    }

    /// File `f` alone: its tokens with `lo` rebased to the file start, `file_start = [0, len]`.
    pub fn single_file(&self, f: usize, file_len: u32, file_tok: &[u32]) -> Host {
        let (a, b) = (file_tok[f] as usize, file_tok[f + 1] as usize);
        let base = self.file_start[f];
        Host {
            kind: self.kind[a..b].to_vec(),
            flags: self.flags[a..b].to_vec(),
            lo: self.lo[a..b].iter().map(|&l| l - base).collect(),
            aux: self.aux[a..b].to_vec(),
            file_start: vec![0, file_len],
        }
    }
}

pub fn library_dir() -> PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

pub fn rs_files(dir: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
    let mut v = Vec::new();
    walk(dir, &mut v);
    v
}

/// The `core`, `alloc` and `std` sources (~14 MB, ~1000 files).
pub fn core_alloc_std() -> Vec<PathBuf> {
    let lib = library_dir();
    ["core/src", "alloc/src", "std/src"].iter().flat_map(|d| rs_files(&lib.join(d))).collect()
}
