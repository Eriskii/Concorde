//! Real std data for the probes, from one load of the std graph as a build loads it (`concorde-load`: every file of
//! `core`, `alloc`, `std` and their dependencies, `core_arch` and `core_simd` included, lexed and header-parsed):
//! the source bytes, every identifier and lifetime occurrence the lexer interns, the distinct symbols, and the header
//! nodes' byte ranges.

use concorde_lex::token::TokenKind;
use concorde_load::{LoadOptions, Loader};

pub struct StdData {
    pub src: Vec<u8>,
    /// Every `Ident` and `Lifetime` token: `(byte offset, length)`, in token order.
    pub idents: Vec<(u32, u32)>,
    /// The distinct symbols (the loader's global table, pre-seeded ones that never occur left out): `(lo, len)`.
    pub symbols: Vec<(u32, u32)>,
    /// Every header node: byte range `lo..hi` and its depth in the tree (files at 0). Pre-order, so a node's
    /// descendants follow it.
    pub nodes: Vec<Node>,
    pub n_tokens: usize,
    pub n_files: usize,
    pub load_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Node {
    pub lo: u32,
    pub hi: u32,
    pub depth: u32,
}

/// `rust-src`'s library directory of the toolchain (`rustc --print sysroot`).
pub fn library() -> Result<std::path::PathBuf, String> {
    let out = std::process::Command::new("rustc")
        .args(["--print", "sysroot"])
        .output()
        .map_err(|e| format!("rustc --print sysroot: {e}"))?;
    let root = String::from_utf8(out.stdout).map_err(|e| e.to_string())?;
    Ok(std::path::PathBuf::from(root.trim()).join("lib/rustlib/src/rust/library"))
}

/// Loads the std graph on `threads` threads and copies out what the probes use.
pub fn load(threads: usize) -> Result<StdData, String> {
    let loader = Loader::new(threads)?;
    let mut opts = LoadOptions::new(library()?);
    opts.lazy = false;
    let t = std::time::Instant::now();
    let ld = loader.load(opts)?;
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    let src = ld.src.bytes()[..ld.src_len].to_vec();
    let nt = ld.n_tokens;
    let c = &ld.cols;
    // SAFETY: the loader wrote the first `n_tokens` / `n_nodes` elements of every column and is done with them.
    let col = |p: *mut u32, n: usize| unsafe { std::slice::from_raw_parts(p as *const u32, n) };
    let kind = unsafe { std::slice::from_raw_parts(c.kind.as_ptr() as *const u8, nt) };
    let (lo, hi) = (col(c.lo.as_ptr(), nt), col(c.hi.as_ptr(), nt));
    let idents = (0..nt)
        .filter(|&i| kind[i] == TokenKind::Ident as u8 || kind[i] == TokenKind::Lifetime as u8)
        .map(|i| (lo[i], hi[i] - lo[i]))
        .collect();

    let s = &ld.syms;
    let (slo, shi) = (col(s.sym_lo.as_ptr(), s.count()), col(s.sym_hi.as_ptr(), s.count()));
    let symbols =
        (0..s.count()).filter(|&i| slo[i] != u32::MAX && shi[i] > slo[i]).map(|i| (slo[i], shi[i] - slo[i])).collect();

    let nn = ld.n_nodes;
    let (parent, tlo, thi) = (col(c.parent.as_ptr(), nn), col(c.tok_lo.as_ptr(), nn), col(c.tok_hi.as_ptr(), nn));
    let mut depth = vec![0u32; nn];
    let mut nodes = Vec::with_capacity(nn);
    for i in 0..nn {
        let p = parent[i] as usize;
        // Pre-order: a parent precedes its children.
        depth[i] = if p < i { depth[p] + 1 } else { 0 };
        let (a, b) = (tlo[i] as usize, thi[i] as usize);
        if a >= b || b > nt {
            continue;
        }
        nodes.push(Node { lo: lo[a], hi: hi[b - 1], depth: depth[i] });
    }
    Ok(StdData { src, idents, symbols, nodes, n_tokens: nt, n_files: ld.files.len(), load_ms })
}
