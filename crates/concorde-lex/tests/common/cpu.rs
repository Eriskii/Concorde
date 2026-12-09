//! Helpers to run the CPU lexer and compare its output with the GPU lexer's, byte for byte.

use std::sync::OnceLock;

use concorde_lex::cpu::{CpuLexOutput, CpuLexer};
use concorde_lex::{LexLimits, LexOutput, TokenKind};

use super::{Tok, with_gpu};

/// One shared pool (runs from different test threads are serialized by the pool).
pub fn lexer() -> &'static CpuLexer {
    static L: OnceLock<CpuLexer> = OnceLock::new();
    L.get_or_init(|| CpuLexer::new(0))
}

pub fn concat(files: &[&[u8]]) -> (Vec<u8>, Vec<u32>) {
    let mut src = Vec::new();
    let mut file_start = vec![0u32];
    for f in files {
        src.extend_from_slice(f);
        file_start.push(src.len() as u32);
    }
    (src, file_start)
}

pub struct CpuLexed {
    pub src: Vec<u8>,
    pub file_start: Vec<u32>,
    pub toks: Vec<Tok>,
    pub sym_text: Vec<Vec<u8>>,
    pub out: CpuLexOutput,
}

/// The tokens of a CPU output in the form the oracle comparisons use.
pub fn tokens_of(out: &CpuLexOutput) -> Vec<Tok> {
    (0..out.token_count())
        .map(|i| Tok {
            kind: TokenKind::from_u8(out.kind()[i]).expect("valid kind"),
            flags: out.flags()[i],
            lo: out.lo()[i],
            hi: out.hi()[i],
            aux: out.aux()[i],
        })
        .collect()
}

pub fn lex_files_cpu(files: &[&[u8]]) -> CpuLexed {
    let (src, file_start) = concat(files);
    let out = lexer().lex_blocking(&src, &file_start).unwrap();
    let toks = tokens_of(&out);
    let sym_text = (0..out.symbol_count() as u32).map(|id| out.symbol_text(&src, id).to_vec()).collect();
    CpuLexed { src, file_start, toks, sym_text, out }
}

pub fn lex_cpu(src: &str) -> CpuLexed {
    lex_files_cpu(&[src.as_bytes()])
}

/// The GPU lexer's output for the same input and limits, with the CPU-comparable parts copied out.
pub fn gpu_lex(src: &[u8], file_start: &[u32], limits: LexLimits, chunk: u32) -> LexOutput {
    with_gpu(chunk, |ctx, lexer| {
        let buf = ctx.upload_slice(src).unwrap();
        let batch = ctx.begin_batch().unwrap();
        let out = lexer.encode_with(ctx, &batch, &buf, file_start, limits).unwrap();
        batch.commit_and_wait().unwrap();
        out
    })
}

fn first_diff<T: PartialEq + std::fmt::Debug>(what: &str, label: &str, cpu: &[T], gpu: &[T]) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: {what} length");
    if let Some(i) = (0..cpu.len()).find(|&i| cpu[i] != gpu[i]) {
        let lo = i.saturating_sub(2);
        let hi = (i + 3).min(cpu.len());
        panic!("{label}: {what} differs first at index {i}: cpu {:?} gpu {:?}", &cpu[lo..hi], &gpu[lo..hi]);
    }
}

/// Asserts that the CPU and GPU outputs are identical: token count, every token array over the valid tokens, the
/// symbol arrays over the valid symbols, and all four status words.
pub fn assert_same(label: &str, cpu: &CpuLexOutput, gpu: &LexOutput) {
    let n = gpu.token_count();
    assert_eq!(cpu.token_count(), n, "{label}: token count");
    assert_eq!(cpu.symbol_count(), gpu.symbol_count(), "{label}: symbol count");
    let st = gpu.status.as_slice();
    assert_eq!(cpu.status(), [st[0], st[1], st[2], st[3]], "{label}: status");
    assert_eq!(cpu.token_capacity, gpu.token_capacity, "{label}: token capacity");
    assert_eq!(cpu.symbol_table_capacity, gpu.symbol_table_capacity, "{label}: symbol table capacity");
    first_diff("kind", label, cpu.kind(), &gpu.kind.as_slice()[..n]);
    first_diff("flags", label, cpu.flags(), &gpu.flags.as_slice()[..n]);
    first_diff("lo", label, cpu.lo(), &gpu.lo.as_slice()[..n]);
    first_diff("hi", label, cpu.hi(), &gpu.hi.as_slice()[..n]);
    first_diff("aux", label, cpu.aux(), &gpu.aux.as_slice()[..n]);
    let s = gpu.symbol_count();
    first_diff("sym_lo", label, cpu.sym_lo(), &gpu.sym_lo.as_slice()[..s]);
    first_diff("sym_hi", label, cpu.sym_hi(), &gpu.sym_hi.as_slice()[..s]);
    assert_eq!(*cpu.file_token_start.last().unwrap() as usize, n, "{label}: last file_token_start");
}
