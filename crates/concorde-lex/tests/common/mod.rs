//! Shared helpers: run the GPU lexer on in-memory files and read the result back.
#![allow(dead_code)]

use std::cell::RefCell;

pub mod canon;
pub mod cmp;
pub mod cpu;
pub mod fuzzgen;
pub mod lit;
pub mod pm2;
pub mod refl;

use std::path::{Path, PathBuf};

use concorde_gpu::MetalContext;
use concorde_lex::{LexOutput, Lexer, TokenKind};

/// The toolchain's rust-src `library` directory.
pub fn library_dir() -> PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().unwrap();
    PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

/// The `.rs` files under `dir`, in sorted order (symlinks not followed).
pub fn rs_files(dir: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        entries.sort();
        for p in entries {
            let md = std::fs::symlink_metadata(&p).unwrap();
            if md.is_dir() {
                walk(&p, out);
            } else if md.is_file() && p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
    let mut v = Vec::new();
    walk(dir, &mut v);
    v
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tok {
    pub kind: TokenKind,
    pub flags: u8,
    pub lo: u32,
    pub hi: u32,
    pub aux: u32,
}

pub struct Lexed {
    pub src: Vec<u8>,
    pub file_start: Vec<u32>,
    pub toks: Vec<Tok>,
    pub sym_text: Vec<Vec<u8>>,
    pub out: LexOutput,
}

impl Lexed {
    pub fn text(&self, t: &Tok) -> &str {
        std::str::from_utf8(&self.src[t.lo as usize..t.hi as usize]).unwrap_or("<invalid utf8>")
    }

    pub fn sym(&self, id: u32) -> &str {
        std::str::from_utf8(&self.sym_text[id as usize]).unwrap_or("<invalid utf8>")
    }
}

thread_local! {
    static GPU: RefCell<Option<MetalContext>> = const { RefCell::new(None) };
}

/// Runs `f` with this thread's context and a lexer using chunks of `chunk_bytes` bytes.
pub fn with_gpu<R>(chunk_bytes: u32, f: impl FnOnce(&MetalContext, &Lexer) -> R) -> R {
    GPU.with(|g| {
        let mut g = g.borrow_mut();
        let ctx = g.get_or_insert_with(|| MetalContext::empty().unwrap());
        let lexer = Lexer::with_chunk_bytes(ctx, chunk_bytes).unwrap();
        f(ctx, &lexer)
    })
}

/// Whether the GPU lexer is gated (`CONCORDE_GPU_UNBOUNDED` unset, docs/GPU-SAFETY.md): tests of the GPU lexer itself
/// skip, and `lex_files` runs the CPU lexer (its twin) instead.
pub fn gpu_lexer_gated() -> bool {
    let gated = concorde_gpu::safety::unbounded("the GPU lexer").is_err();
    if gated {
        static NOTE: std::sync::Once = std::sync::Once::new();
        NOTE.call_once(|| eprintln!("the GPU lexer is gated (set CONCORDE_GPU_UNBOUNDED=1): testing the CPU lexer"));
    }
    gated
}

pub fn lex_files(files: &[&[u8]]) -> Lexed {
    lex_files_chunked(files, 2048)
}

pub fn lex_files_chunked(files: &[&[u8]], chunk_bytes: u32) -> Lexed {
    let mut src = Vec::new();
    let mut file_start = vec![0u32];
    for f in files {
        src.extend_from_slice(f);
        file_start.push(src.len() as u32);
    }
    if gpu_lexer_gated() {
        return cpu_lexed(src, file_start);
    }
    with_gpu(chunk_bytes, |ctx, lexer| {
        let buf = ctx.upload_slice(&src).unwrap();
        let (out, _) = lexer.lex_blocking(ctx, &buf, &file_start).unwrap();
        let n = out.token_count();
        let mut toks = Vec::with_capacity(n);
        for i in 0..n {
            toks.push(Tok {
                kind: TokenKind::from_u8(out.kind.as_slice()[i]).expect("valid kind"),
                flags: out.flags.as_slice()[i],
                lo: out.lo.as_slice()[i],
                hi: out.hi.as_slice()[i],
                aux: out.aux.as_slice()[i],
            });
        }
        let sym_text = (0..out.symbol_count() as u32).map(|id| out.symbol_text(&src, id).to_vec()).collect();
        Lexed { src, file_start, toks, sym_text, out }
    })
}

pub fn lex(src: &str) -> Lexed {
    lex_files(&[src.as_bytes()])
}

pub fn lex_chunked(src: &str, chunk_bytes: u32) -> Lexed {
    lex_files_chunked(&[src.as_bytes()], chunk_bytes)
}

/// `lex_files` on the CPU lexer, its output wrapped as a `LexOutput`.
fn cpu_lexed(src: Vec<u8>, file_start: Vec<u32>) -> Lexed {
    let c = cpu::lexer().lex_blocking(&src, &file_start).unwrap();
    let toks = cpu::tokens_of(&c);
    let sym_text = (0..c.symbol_count() as u32).map(|id| c.symbol_text(&src, id).to_vec()).collect();
    let out = GPU.with(|g| {
        let mut g = g.borrow_mut();
        let ctx = g.get_or_insert_with(|| MetalContext::empty().unwrap());
        let up32 = |v: &[u32]| ctx.upload_slice(v).unwrap();
        LexOutput::from_columns(
            ctx.upload_slice(c.kind()).unwrap(),
            ctx.upload_slice(c.flags()).unwrap(),
            up32(c.lo()),
            up32(c.hi()),
            up32(c.aux()),
            up32(&[c.token_count() as u32]),
            up32(c.sym_lo()),
            up32(c.sym_hi()),
            up32(&c.status()),
        )
    });
    Lexed { src, file_start, toks, sym_text, out }
}
