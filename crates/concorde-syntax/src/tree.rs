//! Token classes and token trees on the GPU: `class: [u8]`, `tree_match: [u32]`, per-file token ranges and errors.

use crate::shaderdefs::{self, NONE};
use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext, scan};

pub(crate) const KERNELS: &[&str] = &[
    "syn_classify",
    "syn_tree_delta",
    "syn_files_init",
    "syn_files_balance",
    "syn_tree_leaf",
    "syn_tree_up",
    "syn_tree_match",
    "syn_tree_check",
];
const TG: usize = 256;
const MAX_LEVELS: usize = 8;

/// Compiles the token-tree library. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    scan::register(ctx)?;
    let header = shaderdefs::header();
    ctx.add_library(
        "concorde-syntax/tokens",
        &[("header", &header), ("tokens.metal", include_str!("../shaders/tokens.metal"))],
        KERNELS,
    )
}

/// The lexer's output (token contract buffers) plus file boundaries.
pub struct TokenInput<'a> {
    pub kind: &'a GpuBuffer<u8>,
    pub flags: &'a GpuBuffer<u8>,
    pub lo: &'a GpuBuffer<u32>,
    pub aux: &'a GpuBuffer<u32>,
    pub n: usize,
    /// `n_files + 1` byte offsets into the shared source buffer.
    pub file_start: &'a GpuBuffer<u32>,
    pub n_files: usize,
}

/// Output of `encode_token_trees`. Valid after the batch completed.
pub struct TokenTrees {
    pub n: usize,
    pub n_files: usize,
    /// Terminal class per token (see `classes`).
    pub class: GpuBuffer<u8>,
    /// Matching delimiter index for delimiter tokens, `NONE` otherwise.
    pub tree_match: GpuBuffer<u32>,
    /// `n_files + 1` entries: first token of each file, then `n`.
    pub file_tok: GpuBuffer<u32>,
    /// Per file: `NONE`, or the token index of the first delimiter error (bit 31 set: the file's delimiters do not
    /// balance, value is the file's first token).
    pub file_err: GpuBuffer<u32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TreeParams {
    n: u32,
    levels: u32,
    off: [u32; MAX_LEVELS],
    len: [u32; MAX_LEVELS],
}

/// Encodes classification, delimiter matching and validation of one token stream into `batch`.
pub fn encode_token_trees(ctx: &MetalContext, batch: &CommandBatch, t: &TokenInput) -> Result<TokenTrees, String> {
    let n = t.n;
    let n32 = n as u32;
    // Eight bytes of padding: the parser reads classes in aligned 8-byte words.
    let class = ctx.alloc_buffer::<u8>(n + 8)?;
    let tree_match = ctx.alloc_buffer::<u32>(n)?;
    let dep = ctx.alloc_buffer::<u32>(n + 1)?;
    let file_tok = ctx.alloc_buffer::<u32>(t.n_files + 1)?;
    let file_err = ctx.alloc_buffer::<u32>(t.n_files)?;

    let mut params = TreeParams { n: n32, levels: 1, off: [0; MAX_LEVELS], len: [0; MAX_LEVELS] };
    params.len[0] = n32;
    let mut total_mins = 0usize;
    while params.len[params.levels as usize - 1] > 1 {
        let l = params.levels as usize;
        if l >= MAX_LEVELS {
            return Err("token stream too long for the delimiter min-tree".into());
        }
        params.len[l] = params.len[l - 1].div_ceil(32);
        params.off[l] = total_mins as u32;
        total_mins += (params.len[l] as usize).next_multiple_of(4);
        params.levels += 1;
    }
    let mins = ctx.alloc_buffer::<i32>(total_mins.max(4))?;

    let tg = |b: &CommandBatch, name: &str, threads: usize| {
        b.bind_pipeline(ctx.pipeline(name));
        let _ = threads;
    };
    // classify
    tg(batch, "syn_classify", n);
    batch.set_buffer(0, t.kind);
    batch.set_buffer(1, t.flags);
    batch.set_buffer(2, t.aux);
    batch.set_buffer(3, &class);
    batch.set_bytes(4, &n32);
    batch.dispatch_threads(n, TG);
    // delta + scan
    tg(batch, "syn_tree_delta", n);
    batch.set_buffer(0, &class);
    batch.set_buffer(1, &dep);
    batch.set_bytes(2, &n32);
    batch.dispatch_threads(n + 1, TG);
    scan::encode_scan_u32(ctx, batch, &dep, &dep, n + 1)?;
    // files
    let nf = t.n_files as u32;
    tg(batch, "syn_files_init", n);
    batch.set_buffer(0, t.lo);
    batch.set_buffer(1, t.file_start);
    batch.set_buffer(2, &file_tok);
    batch.set_buffer(3, &file_err);
    batch.set_bytes(4, &n32);
    batch.set_bytes(5, &nf);
    batch.dispatch_threads(t.n_files + 1, 64);
    tg(batch, "syn_files_balance", n);
    batch.set_buffer(0, &dep);
    batch.set_buffer(1, &file_tok);
    batch.set_buffer(2, &file_err);
    batch.set_bytes(3, &nf);
    batch.dispatch_threads(t.n_files, 64);
    // min tree
    tg(batch, "syn_tree_leaf", n);
    batch.set_buffer(0, &class);
    batch.set_buffer(1, &dep);
    batch.set_buffer(2, &mins);
    batch.set_buffer(3, &tree_match);
    batch.set_bytes(4, &n32);
    batch.dispatch_threads(n, TG);
    // `leaf` wrote level 1 at offset 0 of `mins`; deeper levels follow `off`.
    for l in 1..params.levels as usize - 1 {
        tg(batch, "syn_tree_up", n);
        batch.set_buffer_offset(0, &mins, params.off[l] as usize * 4);
        batch.set_buffer_offset(1, &mins, params.off[l + 1] as usize * 4);
        batch.set_bytes(2, &params.len[l]);
        batch.dispatch_threads(params.len[l] as usize, TG);
    }
    tg(batch, "syn_tree_match", n);
    batch.set_buffer(0, &dep);
    batch.set_buffer(1, &mins);
    batch.set_buffer(2, &class);
    batch.set_buffer(3, &tree_match);
    batch.set_bytes(4, &params);
    batch.dispatch_threads(n, TG);
    tg(batch, "syn_tree_check", n);
    batch.set_buffer(0, &class);
    batch.set_buffer(1, &tree_match);
    batch.set_buffer(2, &file_tok);
    batch.set_buffer(3, &file_err);
    batch.set_bytes(4, &n32);
    batch.set_bytes(5, &nf);
    batch.dispatch_threads(n, TG);
    Ok(TokenTrees { n, n_files: t.n_files, class, tree_match, file_tok, file_err })
}

impl TokenTrees {
    /// `(file, token index, bit-31 balance flag)` for every file with a delimiter error. Call after completion.
    pub fn errors(&self) -> Vec<(usize, u32, bool)> {
        let mut v = Vec::new();
        for (f, &e) in self.file_err.as_slice().iter().enumerate() {
            if e != NONE {
                v.push((f, e & 0x7FFF_FFFF, e & 0x8000_0000 != 0));
            }
        }
        v
    }
}
