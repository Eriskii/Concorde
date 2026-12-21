//! Token classes and token trees on the GPU: `class: [u8]`, `tree_match: [u32]`, per-file token ranges and errors.

use crate::shaderdefs::NONE;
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

    let nf = t.n_files as u32;
    use crate::pass::bind;
    batch.bind_pipeline(ctx.pipeline("syn_classify"));
    bind!(batch; t.kind, t.flags, t.aux, &class, (bytes &n32));
    batch.dispatch_threads(n, TG);
    batch.bind_pipeline(ctx.pipeline("syn_tree_delta"));
    bind!(batch; &class, &dep, (bytes &n32));
    batch.dispatch_threads(n + 1, TG);
    scan::encode_scan_u32(ctx, batch, &dep, &dep, n + 1)?;
    batch.bind_pipeline(ctx.pipeline("syn_files_init"));
    bind!(batch; t.lo, t.file_start, &file_tok, &file_err, (bytes &n32), (bytes &nf));
    batch.dispatch_threads(t.n_files + 1, 64);
    batch.bind_pipeline(ctx.pipeline("syn_files_balance"));
    bind!(batch; &dep, &file_tok, &file_err, (bytes &nf));
    batch.dispatch_threads(t.n_files, 64);
    batch.bind_pipeline(ctx.pipeline("syn_tree_leaf"));
    bind!(batch; &class, &dep, &mins, &tree_match, (bytes &n32));
    batch.dispatch_threads(n, TG);
    // `leaf` wrote level 1 at offset 0 of `mins`; deeper levels follow `off`. WebGPU forbids the same buffer
    // in two storage slots of one dispatch, so the whole `mins` buffer is bound once and the offsets are passed
    // as scalar words `[in, out, len]`.
    for l in 1..params.levels as usize - 1 {
        batch.bind_pipeline(ctx.pipeline("syn_tree_up"));
        batch.set_buffer(0, &mins);
        batch.set_bytes(1, &[params.off[l], params.off[l + 1], params.len[l]]);
        batch.dispatch_threads(params.len[l] as usize, TG);
    }
    batch.bind_pipeline(ctx.pipeline("syn_tree_match"));
    bind!(batch; &dep, &mins, &class, &tree_match, (bytes &params));
    batch.dispatch_threads(n, TG);
    batch.bind_pipeline(ctx.pipeline("syn_tree_check"));
    bind!(batch; &class, &tree_match, &file_tok, &file_err, (bytes &n32), (bytes &nf));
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
