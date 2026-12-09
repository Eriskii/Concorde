//! Shared test scaffolding. `lexer` is TEMPORARY (proc-macro2 in place of concorde-lex); the rest is permanent.
#![allow(dead_code)]

pub mod dump;
pub mod lexer;
pub mod oracle;
pub mod ours;
pub mod ours_expr;
pub mod ours_items;
pub mod sx;
pub mod synp;
pub mod synp_expr;
pub mod synp_items;

use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_syntax::tree::TokenInput;
pub use lexer::Corpus;

/// A corpus uploaded as token-contract buffers.
pub struct Uploaded {
    pub kind: GpuBuffer<u8>,
    pub flags: GpuBuffer<u8>,
    pub lo: GpuBuffer<u32>,
    pub hi: GpuBuffer<u32>,
    pub aux: GpuBuffer<u32>,
    pub file_start: GpuBuffer<u32>,
    pub n: usize,
    pub n_files: usize,
}

impl Uploaded {
    pub fn new(ctx: &MetalContext, c: &Corpus) -> Uploaded {
        Uploaded {
            kind: ctx.upload_slice(&c.toks.kind).unwrap(),
            flags: ctx.upload_slice(&c.toks.flags).unwrap(),
            lo: ctx.upload_slice(&c.toks.lo).unwrap(),
            hi: ctx.upload_slice(&c.toks.hi).unwrap(),
            aux: ctx.upload_slice(&c.toks.aux).unwrap(),
            file_start: ctx.upload_slice(&c.file_start).unwrap(),
            n: c.n_tokens(),
            n_files: c.n_files(),
        }
    }

    pub fn input(&self) -> TokenInput<'_> {
        TokenInput {
            kind: &self.kind,
            flags: &self.flags,
            lo: &self.lo,
            aux: &self.aux,
            n: self.n,
            file_start: &self.file_start,
            n_files: self.n_files,
        }
    }
}

pub fn library_dir() -> std::path::PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let root = String::from_utf8(out.stdout).unwrap().trim().to_string();
    std::path::PathBuf::from(root).join("lib/rustlib/src/rust/library")
}

pub fn rs_files_under(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    lexer::collect_rs_files(dir, &mut v);
    v
}
