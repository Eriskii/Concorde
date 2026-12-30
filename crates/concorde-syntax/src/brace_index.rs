//! `gpucc`-style stably-sorted `(file_id, brace_depth)` parallel radix-sort `O(1)` brace-jump table.
//!
//! Matches delimiter pairs across all files in a batch simultaneously without a stack or cross-file leakage:
//!
//! 1. Compact delimiter tokens (`()`, `[]`, `{}` or `{}` only) and compute per-file relative depth `rel_dep`.
//! 2. Assign every open delimiter `pair_dep = rel_dep` (transition `d -> d + 1`) and every close delimiter
//!    `pair_dep = rel_dep - 1` (transition `d + 1 -> d`). By the discrete Intermediate Value Theorem, delimiters at
//!    any fixed `(file_id, pair_dep)` strictly alternate between open and close in token order.
//! 3. Stably LSD radix-sort `(key = (file_id << depth_bits) | (pair_dep + depth_bias), tok)` pairs.
//! 4. Every open at sorted index `s` matches `s + 1` iff `keys[s + 1] == keys[s]`; every close at `s` with
//!    `s == 0 || keys[s - 1] != keys[s]` is an unmatched extra close.
//!
//! Provides both a Metal compute pipeline ([`encode_brace_index`], zero CPU readbacks) and a bit-identical parallel
//! CPU twin ([`build_brace_index_cpu`]).

use crate::shaderdefs::NONE;
use concorde_gpu::{CommandBatch, GpuBuffer, Len, MetalContext, compact, radix, scan};
use concorde_lex::TokenKind;
use std::sync::atomic::{AtomicU32, Ordering};

pub(crate) const KERNELS: &[&str] = &[
    "brace_mark_and_init",
    "brace_plan_indirect",
    "brace_build_keys_u32",
    "brace_build_keys_u64",
    "brace_pair_u32",
    "brace_pair_u64",
];

const TG: usize = 256;
const PAR_RADIX_MIN: usize = 16_384;
const PAR_SCAN_MIN_FILES: usize = 8;
const PAR_SCAN_MIN_TOKENS: usize = 8_192;

/// Which delimiter kinds participate in the brace-jump index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelimScope {
    /// Match all three Rust delimiter pairs: `()`, `[]`, and `{}`.
    All,
    /// Match curly braces `{}` only (ignoring parentheses and brackets).
    BracesOnly,
}

impl DelimScope {
    #[inline]
    fn is_open(self, k: u8) -> bool {
        match self {
            DelimScope::All => {
                k == TokenKind::OpenParen as u8
                    || k == TokenKind::OpenBracket as u8
                    || k == TokenKind::OpenBrace as u8
            }
            DelimScope::BracesOnly => k == TokenKind::OpenBrace as u8,
        }
    }

    #[inline]
    fn is_close(self, k: u8) -> bool {
        match self {
            DelimScope::All => {
                k == TokenKind::CloseParen as u8
                    || k == TokenKind::CloseBracket as u8
                    || k == TokenKind::CloseBrace as u8
            }
            DelimScope::BracesOnly => k == TokenKind::CloseBrace as u8,
        }
    }
}

/// GPU inputs for [`encode_brace_index`].
pub struct BraceIndexInput<'a> {
    /// Token kinds (`concorde_lex::TokenKind as u8`), at least `n` entries.
    pub kind: &'a GpuBuffer<u8>,
    /// Number of tokens in the batch.
    pub n: usize,
    /// `n_files + 1` monotonically non-decreasing token boundaries (`0 ..= n`).
    pub file_tok: &'a GpuBuffer<u32>,
    /// Number of files in the batch.
    pub n_files: usize,
    /// Delimiter scope (`All` or `BracesOnly`).
    pub scope: DelimScope,
}

/// GPU output of [`encode_brace_index`]. Valid after the batch completes.
pub struct BraceIndex {
    pub n: usize,
    pub n_files: usize,
    /// `O(1)` matching partner token index for every matched delimiter, `NONE` otherwise.
    pub jump: GpuBuffer<u32>,
    /// Per-file smallest delimiter error token index (unmatched open/close or kind mismatch), or `NONE`.
    pub file_err: GpuBuffer<u32>,
    /// Element 0 holds the compacted delimiter count `m`.
    pub n_delims: GpuBuffer<u32>,
}

impl BraceIndex {
    /// Number of delimiter tokens indexed. Call after batch completion.
    pub fn delim_count(&self) -> usize {
        self.n_delims.as_slice()[0] as usize
    }

    /// `(file_index, first_bad_token)` for every file with a delimiter error. Call after completion.
    pub fn errors(&self) -> Vec<(usize, u32)> {
        self.file_err
            .as_slice()
            .iter()
            .take(self.n_files)
            .enumerate()
            .filter_map(|(f, &e)| (e != NONE).then_some((f, e)))
            .collect()
    }
}

/// CPU twin output of [`build_brace_index_cpu`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuBraceIndex {
    /// `O(1)` matching partner token index for every matched delimiter, `NONE` otherwise.
    pub jump: Vec<u32>,
    /// Per-file smallest delimiter error token index, or `NONE`.
    pub file_err: Vec<u32>,
    /// Number of compacted delimiter tokens sorted.
    pub n_delims: usize,
}

impl CpuBraceIndex {
    /// Returns the matching partner token index in `O(1)`, or `None` if not a matched delimiter.
    #[inline]
    pub fn matching(&self, tok: u32) -> Option<u32> {
        let m = *self.jump.get(tok as usize)?;
        (m != NONE).then_some(m)
    }

    /// `(file_index, first_bad_token)` for every file with a delimiter error.
    pub fn errors(&self) -> Vec<(usize, u32)> {
        self.file_err
            .iter()
            .enumerate()
            .filter_map(|(f, &e)| (e != NONE).then_some((f, e)))
            .collect()
    }

    /// True if every file has balanced, kind-matched delimiters.
    #[inline]
    pub fn is_clean(&self) -> bool {
        self.file_err.iter().all(|&e| e == NONE)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BraceParams {
    n: u32,
    n_files: u32,
    depth_bits: u32,
    depth_bias: u32,
    braces_only: u32,
}

/// Computes `(depth_bits, file_bits, total_bits)` for packing `(file_id, pair_dep + n)` without overflow.
#[inline]
fn key_layout(n: usize, n_files: usize) -> (u32, u32, u32) {
    let depth_bits = (n.saturating_mul(2).max(2)).next_power_of_two().trailing_zeros();
    let file_bits = n_files.max(1).next_power_of_two().trailing_zeros();
    (depth_bits, file_bits, depth_bits + file_bits)
}

/// Builds `file_tok[0..=n_files]` from token byte offsets `lo` and file byte starts `file_start`.
pub fn file_tok_from_starts(lo: &[u32], file_start: &[u32]) -> Vec<u32> {
    file_start.iter().map(|&start| lo.partition_point(|&l| l < start) as u32).collect()
}

/// Encodes the GPU stably-sorted `(file_id, brace_depth)` radix-sort brace-jump index into `batch`.
pub fn encode_brace_index(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: &BraceIndexInput<'_>,
) -> Result<BraceIndex, String> {
    encode_brace_index_inner(ctx, batch, input, false)
}

fn encode_brace_index_inner(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: &BraceIndexInput<'_>,
    force_u64: bool,
) -> Result<BraceIndex, String> {
    let n = input.n;
    let n_files = input.n_files;
    if n > (1usize << 29) {
        return Err(format!("brace_index: token count {n} exceeds supported 2^29 limit"));
    }
    if n > 0 && n_files == 0 {
        return Err("brace_index: non-empty token stream requires at least 1 file".into());
    }
    if input.kind.len() < n {
        return Err(format!("brace_index: kind buffer len {} < n ({n})", input.kind.len()));
    }
    if input.file_tok.len() < n_files + 1 {
        return Err(format!("brace_index: file_tok len {} < n_files + 1 ({})", input.file_tok.len(), n_files + 1));
    }

    let jump = ctx.alloc_buffer::<u32>(n.max(1))?;
    let mut file_err = ctx.alloc_buffer::<u32>(n_files.max(1))?;
    let mut n_delims = ctx.alloc_buffer::<u32>(1)?;
    if n == 0 {
        n_delims.as_mut_slice()[0] = 0;
        for slot in &mut file_err.as_mut_slice()[..n_files] {
            *slot = NONE;
        }
        return Ok(BraceIndex { n, n_files, jump, file_err, n_delims });
    }

    let (depth_bits, _file_bits, total_bits) = key_layout(n, n_files);
    if total_bits > 64 {
        return Err(format!("brace_index: key width {total_bits} exceeds 64 bits"));
    }
    let use_u64 = force_u64 || total_bits > 32;
    let params = BraceParams {
        n: n as u32,
        n_files: n_files as u32,
        depth_bits,
        depth_bias: n as u32,
        braces_only: u32::from(input.scope == DelimScope::BracesOnly),
    };

    let flags = ctx.scratch::<u32>(batch, n)?;
    let dep = ctx.scratch::<u32>(batch, n + 1)?;
    let delim_pos = ctx.scratch::<u32>(batch, n)?;
    let indirect = ctx.scratch::<u32>(batch, 3)?;

    use crate::pass::bind;
    // 1. Mark delimiters, emit +1/-1 depth deltas, and initialize `jump` and `file_err` to `NONE`.
    batch.bind_pipeline(ctx.pipeline("brace_mark_and_init"));
    bind!(batch; input.kind, &flags, &dep, &jump, &file_err, (bytes &params));
    batch.dispatch_threads((n + 1).max(n_files), TG);

    // 2. Exclusive depth prefix scan (`dep[0..=n]`) and stream compaction (`delim_pos[0..m]`, `n_delims[0] = m`).
    scan::encode_scan_u32(ctx, batch, &dep, &dep, n + 1)?;
    compact::encode_select_indices(ctx, batch, &flags, &delim_pos, &n_delims, n)?;

    // 3. Plan indirect dispatch over the compacted `m` delimiters (zero CPU readback).
    batch.bind_pipeline(ctx.pipeline("brace_plan_indirect"));
    bind!(batch; &n_delims, &indirect);
    batch.dispatch_threads(1, 1);

    let m_len = Len::device(&n_delims, n);
    if use_u64 {
        let keys = ctx.scratch::<u64>(batch, n)?;
        batch.bind_pipeline(ctx.pipeline("brace_build_keys_u64"));
        bind!(batch; input.kind, &dep, input.file_tok, &delim_pos, &n_delims, &keys, (bytes &params));
        batch.dispatch_threadgroups_indirect(&indirect, 0, TG);

        radix::encode_radix_sort_u64(ctx, batch, &keys, &delim_pos, m_len, total_bits)?;

        batch.bind_pipeline(ctx.pipeline("brace_pair_u64"));
        bind!(batch; input.kind, &keys, &delim_pos, &n_delims, &jump, &file_err, (bytes &params));
        batch.dispatch_threadgroups_indirect(&indirect, 0, TG);
    } else {
        let keys = ctx.scratch::<u32>(batch, n)?;
        batch.bind_pipeline(ctx.pipeline("brace_build_keys_u32"));
        bind!(batch; input.kind, &dep, input.file_tok, &delim_pos, &n_delims, &keys, (bytes &params));
        batch.dispatch_threadgroups_indirect(&indirect, 0, TG);

        radix::encode_radix_sort_u32(ctx, batch, &keys, &delim_pos, m_len, total_bits)?;

        batch.bind_pipeline(ctx.pipeline("brace_pair_u32"));
        bind!(batch; input.kind, &keys, &delim_pos, &n_delims, &jump, &file_err, (bytes &params));
        batch.dispatch_threadgroups_indirect(&indirect, 0, TG);
    }

    Ok(BraceIndex { n, n_files, jump, file_err, n_delims })
}

/// Parallel CPU twin of [`encode_brace_index`]: exact stably-sorted `(file_id, brace_depth)` LSD radix sort.
pub fn build_brace_index_cpu(kind: &[u8], file_tok: &[u32], scope: DelimScope) -> Result<CpuBraceIndex, String> {
    build_brace_index_cpu_inner(kind, file_tok, scope, false)
}

fn build_brace_index_cpu_inner(
    kind: &[u8],
    file_tok: &[u32],
    scope: DelimScope,
    force_u64: bool,
) -> Result<CpuBraceIndex, String> {
    let n = kind.len();
    if n > (1usize << 29) {
        return Err(format!("brace_index: token count {n} exceeds supported 2^29 limit"));
    }
    if file_tok.is_empty() {
        if n == 0 {
            return Ok(CpuBraceIndex { jump: Vec::new(), file_err: Vec::new(), n_delims: 0 });
        }
        return Err("brace_index: non-empty token stream requires at least 1 file".into());
    }
    let n_files = file_tok.len() - 1;
    if file_tok[0] != 0 || file_tok[n_files] as usize != n {
        return Err(format!(
            "brace_index: file_tok endpoints [{}, {}] must span [0, {n}]",
            file_tok[0], file_tok[n_files]
        ));
    }
    for w in file_tok.windows(2) {
        if w[0] > w[1] {
            return Err("brace_index: file_tok must be monotonically non-decreasing".into());
        }
    }
    if n == 0 {
        return Ok(CpuBraceIndex { jump: Vec::new(), file_err: vec![NONE; n_files], n_delims: 0 });
    }

    let (depth_bits, _file_bits, total_bits) = key_layout(n, n_files);
    let depth_bias = n as u32;
    let use_u64 = force_u64 || total_bits > 32;

    // 1. Compact `(key, tok)` pairs per file (in parallel for large multi-file batches).
    let (keys_u32, keys_u64, mut vals) = collect_delim_keys(kind, file_tok, scope, depth_bits, depth_bias, use_u64);
    let m = vals.len();
    let mut jump = vec![NONE; n];
    let mut file_err = vec![NONE; n_files];
    if m == 0 {
        return Ok(CpuBraceIndex { jump, file_err, n_delims: 0 });
    }

    // 2. Stable LSD radix sort on `(key, tok)` + 3. O(1) adjacent pair scatter.
    if use_u64 {
        let mut keys = keys_u64;
        radix_sort_u64(&mut keys, &mut vals, total_bits);
        pair_sorted_u64(kind, &keys, &vals, scope, depth_bits, &mut jump, &mut file_err);
    } else {
        let mut keys = keys_u32;
        radix_sort_u32(&mut keys, &mut vals, total_bits);
        pair_sorted_u32(kind, &keys, &vals, scope, depth_bits, &mut jump, &mut file_err);
    }

    Ok(CpuBraceIndex { jump, file_err, n_delims: m })
}

fn collect_delim_keys(
    kind: &[u8],
    file_tok: &[u32],
    scope: DelimScope,
    depth_bits: u32,
    depth_bias: u32,
    use_u64: bool,
) -> (Vec<u32>, Vec<u64>, Vec<u32>) {
    let n = kind.len();
    let n_files = file_tok.len() - 1;
    let pool = concorde_cpu::shared_pool();
    if n_files >= PAR_SCAN_MIN_FILES && n >= PAR_SCAN_MIN_TOKENS && pool.threads() > 1 {
        let mut per_file_k32: Vec<Vec<u32>> = if use_u64 { Vec::new() } else { vec![Vec::new(); n_files] };
        let mut per_file_k64: Vec<Vec<u64>> = if use_u64 { vec![Vec::new(); n_files] } else { Vec::new() };
        let mut per_file_val: Vec<Vec<u32>> = vec![Vec::new(); n_files];
        let k32_ptr = per_file_k32.as_mut_ptr() as usize;
        let k64_ptr = per_file_k64.as_mut_ptr() as usize;
        let val_ptr = per_file_val.as_mut_ptr() as usize;
        pool.for_each_claimed(n_files, 1, |f| {
            let lo = file_tok[f] as usize;
            let hi = file_tok[f + 1] as usize;
            let mut rel_dep = 0u32;
            let mut lv = Vec::new();
            if use_u64 {
                let mut lk = Vec::new();
                for (off, &k) in kind[lo..hi].iter().enumerate() {
                    if scope.is_open(k) {
                        let biased = rel_dep.wrapping_add(depth_bias);
                        lk.push(((f as u64) << depth_bits) | (biased as u64));
                        lv.push((lo + off) as u32);
                        rel_dep = rel_dep.wrapping_add(1);
                    } else if scope.is_close(k) {
                        let pair_dep = rel_dep.wrapping_sub(1);
                        let biased = pair_dep.wrapping_add(depth_bias);
                        lk.push(((f as u64) << depth_bits) | (biased as u64));
                        lv.push((lo + off) as u32);
                        rel_dep = pair_dep;
                    }
                }
                // SAFETY: each `f` in `0..n_files` is claimed strictly once.
                unsafe {
                    *(k64_ptr as *mut Vec<u64>).add(f) = lk;
                    *(val_ptr as *mut Vec<u32>).add(f) = lv;
                }
            } else {
                let mut lk = Vec::new();
                for (off, &k) in kind[lo..hi].iter().enumerate() {
                    if scope.is_open(k) {
                        let biased = rel_dep.wrapping_add(depth_bias);
                        lk.push(((f as u32) << depth_bits) | biased);
                        lv.push((lo + off) as u32);
                        rel_dep = rel_dep.wrapping_add(1);
                    } else if scope.is_close(k) {
                        let pair_dep = rel_dep.wrapping_sub(1);
                        let biased = pair_dep.wrapping_add(depth_bias);
                        lk.push(((f as u32) << depth_bits) | biased);
                        lv.push((lo + off) as u32);
                        rel_dep = pair_dep;
                    }
                }
                // SAFETY: each `f` in `0..n_files` is claimed strictly once.
                unsafe {
                    *(k32_ptr as *mut Vec<u32>).add(f) = lk;
                    *(val_ptr as *mut Vec<u32>).add(f) = lv;
                }
            }
        });
        let total: usize = per_file_val.iter().map(Vec::len).sum();
        let mut vals = Vec::with_capacity(total);
        for v in per_file_val {
            vals.extend_from_slice(&v);
        }
        if use_u64 {
            let mut k64 = Vec::with_capacity(total);
            for v in per_file_k64 {
                k64.extend_from_slice(&v);
            }
            return (Vec::new(), k64, vals);
        } else {
            let mut k32 = Vec::with_capacity(total);
            for v in per_file_k32 {
                k32.extend_from_slice(&v);
            }
            return (k32, Vec::new(), vals);
        }
    }

    let est = (n / 5).max(16);
    let mut vals = Vec::with_capacity(est);
    let mut k32 = if use_u64 { Vec::new() } else { Vec::with_capacity(est) };
    let mut k64 = if use_u64 { Vec::with_capacity(est) } else { Vec::new() };
    for f in 0..n_files {
        let lo = file_tok[f] as usize;
        let hi = file_tok[f + 1] as usize;
        let mut rel_dep = 0u32;
        for (off, &k) in kind[lo..hi].iter().enumerate() {
            if scope.is_open(k) {
                let biased = rel_dep.wrapping_add(depth_bias);
                if use_u64 {
                    k64.push(((f as u64) << depth_bits) | (biased as u64));
                } else {
                    k32.push(((f as u32) << depth_bits) | biased);
                }
                vals.push((lo + off) as u32);
                rel_dep = rel_dep.wrapping_add(1);
            } else if scope.is_close(k) {
                let pair_dep = rel_dep.wrapping_sub(1);
                let biased = pair_dep.wrapping_add(depth_bias);
                if use_u64 {
                    k64.push(((f as u64) << depth_bits) | (biased as u64));
                } else {
                    k32.push(((f as u32) << depth_bits) | biased);
                }
                vals.push((lo + off) as u32);
                rel_dep = pair_dep;
            }
        }
    }
    (k32, k64, vals)
}

/// Stable parallel 8-bit LSD radix sort of `(u32, u32)` pairs over the low `key_bits` bits.
fn radix_sort_u32(keys: &mut Vec<u32>, vals: &mut Vec<u32>, key_bits: u32) {
    let m = keys.len();
    if m <= 1 || key_bits == 0 {
        return;
    }
    let passes = key_bits.div_ceil(8).min(4);
    let mut tmp_k = vec![0u32; m];
    let mut tmp_v = vec![0u32; m];
    let pool = concorde_cpu::shared_pool();
    let use_par = m >= PAR_RADIX_MIN && pool.threads() > 1;
    let mut src_in_orig = true;

    for pass in 0..passes {
        let shift = pass * 8;
        let (sk, sv, dk, dv) = if src_in_orig {
            (keys.as_slice(), vals.as_slice(), tmp_k.as_mut_slice(), tmp_v.as_mut_slice())
        } else {
            (tmp_k.as_slice(), tmp_v.as_slice(), keys.as_mut_slice(), vals.as_mut_slice())
        };
        if use_par {
            radix_pass_par(sk, sv, dk, dv, |k| ((k >> shift) & 0xFF) as usize);
        } else {
            radix_pass_serial(sk, sv, dk, dv, |k| ((k >> shift) & 0xFF) as usize);
        }
        src_in_orig = !src_in_orig;
    }
    if !src_in_orig {
        std::mem::swap(keys, &mut tmp_k);
        std::mem::swap(vals, &mut tmp_v);
    }
}

/// Stable parallel 8-bit LSD radix sort of `(u64, u32)` pairs over the low `key_bits` bits.
fn radix_sort_u64(keys: &mut Vec<u64>, vals: &mut Vec<u32>, key_bits: u32) {
    let m = keys.len();
    if m <= 1 || key_bits == 0 {
        return;
    }
    let passes = key_bits.div_ceil(8).min(8);
    let mut tmp_k = vec![0u64; m];
    let mut tmp_v = vec![0u32; m];
    let pool = concorde_cpu::shared_pool();
    let use_par = m >= PAR_RADIX_MIN && pool.threads() > 1;
    let mut src_in_orig = true;

    for pass in 0..passes {
        let shift = pass * 8;
        let (sk, sv, dk, dv) = if src_in_orig {
            (keys.as_slice(), vals.as_slice(), tmp_k.as_mut_slice(), tmp_v.as_mut_slice())
        } else {
            (tmp_k.as_slice(), tmp_v.as_slice(), keys.as_mut_slice(), vals.as_mut_slice())
        };
        if use_par {
            radix_pass_par(sk, sv, dk, dv, |k| ((k >> shift) & 0xFF) as usize);
        } else {
            radix_pass_serial(sk, sv, dk, dv, |k| ((k >> shift) & 0xFF) as usize);
        }
        src_in_orig = !src_in_orig;
    }
    if !src_in_orig {
        std::mem::swap(keys, &mut tmp_k);
        std::mem::swap(vals, &mut tmp_v);
    }
}

fn radix_pass_serial<K: Copy>(
    sk: &[K],
    sv: &[u32],
    dk: &mut [K],
    dv: &mut [u32],
    digit: impl Fn(K) -> usize,
) {
    let mut counts = [0usize; 256];
    for &k in sk {
        counts[digit(k)] += 1;
    }
    let mut sum = 0usize;
    let mut off = [0usize; 256];
    for b in 0..256 {
        off[b] = sum;
        sum += counts[b];
    }
    for (&k, &v) in sk.iter().zip(sv) {
        let b = digit(k);
        let pos = off[b];
        off[b] = pos + 1;
        dk[pos] = k;
        dv[pos] = v;
    }
}

fn radix_pass_par<K: Copy + Send + Sync>(
    sk: &[K],
    sv: &[u32],
    dk: &mut [K],
    dv: &mut [u32],
    digit: impl Fn(K) -> usize + Sync,
) {
    let m = sk.len();
    let pool = concorde_cpu::shared_pool();
    let n_chunks = (pool.threads() * 2).min(m.div_ceil(4096)).max(1);
    let chunk_sz = m.div_ceil(n_chunks);
    let mut hists = vec![[0usize; 256]; n_chunks];
    let hists_ptr = hists.as_mut_ptr() as usize;
    pool.for_each_claimed(n_chunks, 1, |ci| {
        let lo = ci * chunk_sz;
        let hi = (lo + chunk_sz).min(m);
        let mut local = [0usize; 256];
        for &k in &sk[lo..hi] {
            local[digit(k)] += 1;
        }
        // SAFETY: each chunk `ci` writes exclusively to `hists[ci]`.
        unsafe { *(hists_ptr as *mut [usize; 256]).add(ci) = local };
    });

    // Prefix sum across `(digit, chunk)` so equal digits preserve chunk order (100% stable).
    let mut cursor = 0usize;
    for b in 0..256 {
        for h in &mut hists {
            let c = h[b];
            h[b] = cursor;
            cursor += c;
        }
    }

    let dk_ptr = dk.as_mut_ptr() as usize;
    let dv_ptr = dv.as_mut_ptr() as usize;
    pool.for_each_claimed(n_chunks, 1, |ci| {
        let lo = ci * chunk_sz;
        let hi = (lo + chunk_sz).min(m);
        let mut off = hists[ci];
        let dk_p = dk_ptr as *mut K;
        let dv_p = dv_ptr as *mut u32;
        for i in lo..hi {
            let k = sk[i];
            let b = digit(k);
            let pos = off[b];
            off[b] = pos + 1;
            // SAFETY: prefix-summed bucket intervals `[hists[ci][b]..]` are strictly disjoint across chunks.
            unsafe {
                *dk_p.add(pos) = k;
                *dv_p.add(pos) = sv[i];
            }
        }
    });
}

fn pair_sorted_u32(
    kind: &[u8],
    keys: &[u32],
    vals: &[u32],
    scope: DelimScope,
    depth_bits: u32,
    jump: &mut [u32],
    file_err: &mut [u32],
) {
    pair_sorted_generic(kind, keys, vals, scope, |k| (k >> depth_bits) as usize, jump, file_err);
}

fn pair_sorted_u64(
    kind: &[u8],
    keys: &[u64],
    vals: &[u32],
    scope: DelimScope,
    depth_bits: u32,
    jump: &mut [u32],
    file_err: &mut [u32],
) {
    pair_sorted_generic(kind, keys, vals, scope, |k| (k >> depth_bits) as usize, jump, file_err);
}

fn pair_sorted_generic<K: Copy + Eq + Sync>(
    kind: &[u8],
    keys: &[K],
    vals: &[u32],
    scope: DelimScope,
    file_of_key: impl Fn(K) -> usize + Sync,
    jump: &mut [u32],
    file_err: &mut [u32],
) {
    let m = vals.len();
    let pool = concorde_cpu::shared_pool();
    if m >= PAR_RADIX_MIN && pool.threads() > 1 {
        let jump_ptr = jump.as_mut_ptr() as usize;
        let errs: Vec<AtomicU32> = (0..file_err.len()).map(|_| AtomicU32::new(NONE)).collect();
        let n_chunks = (pool.threads() * 2).min(m.div_ceil(4096)).max(1);
        let chunk_sz = m.div_ceil(n_chunks);
        pool.for_each_claimed(n_chunks, 1, |ci| {
            let lo = ci * chunk_sz;
            let hi = (lo + chunk_sz).min(m);
            let jp = jump_ptr as *mut u32;
            for s in lo..hi {
                let tok = vals[s];
                let k = kind[tok as usize];
                let my_key = keys[s];
                let f = file_of_key(my_key);
                if scope.is_open(k) {
                    if s + 1 < m && keys[s + 1] == my_key {
                        let partner = vals[s + 1];
                        // SAFETY: every matched `(tok, partner)` pair is unique across all `s in 0..m`.
                        unsafe {
                            *jp.add(tok as usize) = partner;
                            *jp.add(partner as usize) = tok;
                        }
                        if kind[partner as usize] != k + 1 {
                            errs[f].fetch_min(tok, Ordering::Relaxed);
                        }
                    } else {
                        errs[f].fetch_min(tok, Ordering::Relaxed);
                    }
                } else if s == 0 || keys[s - 1] != my_key {
                    errs[f].fetch_min(tok, Ordering::Relaxed);
                }
            }
        });
        for (dst, src) in file_err.iter_mut().zip(&errs) {
            *dst = src.load(Ordering::Relaxed);
        }
        return;
    }

    for s in 0..m {
        let tok = vals[s];
        let k = kind[tok as usize];
        let my_key = keys[s];
        let f = file_of_key(my_key);
        if scope.is_open(k) {
            if s + 1 < m && keys[s + 1] == my_key {
                let partner = vals[s + 1];
                jump[tok as usize] = partner;
                jump[partner as usize] = tok;
                if kind[partner as usize] != k + 1 {
                    file_err[f] = file_err[f].min(tok);
                }
            } else {
                file_err[f] = file_err[f].min(tok);
            }
        } else if s == 0 || keys[s - 1] != my_key {
            file_err[f] = file_err[f].min(tok);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sequential per-file stack reference oracle (independent algorithm for bit-exact verification).
    fn stack_oracle(kind: &[u8], file_tok: &[u32], scope: DelimScope) -> CpuBraceIndex {
        let n = kind.len();
        let n_files = file_tok.len().saturating_sub(1);
        let mut jump = vec![NONE; n];
        let mut file_err = vec![NONE; n_files];
        let mut n_delims = 0usize;
        let mut stack: Vec<u32> = Vec::new();
        for f in 0..n_files {
            stack.clear();
            let lo = file_tok[f] as usize;
            let hi = file_tok[f + 1] as usize;
            for (off, &k) in kind[lo..hi].iter().enumerate() {
                let tok = (lo + off) as u32;
                if scope.is_open(k) {
                    n_delims += 1;
                    stack.push(tok);
                } else if scope.is_close(k) {
                    n_delims += 1;
                    if let Some(open) = stack.pop() {
                        jump[open as usize] = tok;
                        jump[tok as usize] = open;
                        if kind[open as usize] + 1 != k {
                            file_err[f] = file_err[f].min(open);
                        }
                    } else {
                        file_err[f] = file_err[f].min(tok);
                    }
                }
            }
            for &unclosed in &stack {
                file_err[f] = file_err[f].min(unclosed);
            }
        }
        CpuBraceIndex { jump, file_err, n_delims }
    }

    fn verify_case(label: &str, kind: &[u8], file_tok: &[u32]) {
        for scope in [DelimScope::All, DelimScope::BracesOnly] {
            let oracle = stack_oracle(kind, file_tok, scope);
            let got32 = build_brace_index_cpu_inner(kind, file_tok, scope, false).expect(label);
            let got64 = build_brace_index_cpu_inner(kind, file_tok, scope, true).expect(label);
            assert_eq!(got32, oracle, "{label} ({scope:?}, u32) mismatch vs stack oracle");
            assert_eq!(got64, oracle, "{label} ({scope:?}, u64) mismatch vs stack oracle");
        }
    }

    #[test]
    fn wave136_brace_index_cpu_radix_matches_stack_oracle() {
        let id = TokenKind::Ident as u8;
        let lp = TokenKind::OpenParen as u8;
        let rp = TokenKind::CloseParen as u8;
        let lb = TokenKind::OpenBracket as u8;
        let rb = TokenKind::CloseBracket as u8;
        let lc = TokenKind::OpenBrace as u8;
        let rc = TokenKind::CloseBrace as u8;

        // 1. Edge cases: empty batch, empty files, zero-delim file, single open/close.
        verify_case("empty_batch", &[], &[0]);
        verify_case("only_empty_files", &[], &[0, 0, 0, 0]);
        verify_case("no_delims", &[id; 32], &[0, 0, 12, 12, 32]);
        verify_case("single_open", &[lc], &[0, 1]);
        verify_case("single_close", &[rc], &[0, 1]);
        verify_case("double_close", &[rc, rc], &[0, 2]);
        verify_case("double_open", &[lc, lc], &[0, 2]);

        // 2. Strict per-file isolation: file 1 has unclosed `{`, file 2 has extra `}` -> MUST NOT pair across files!
        let mut multi = Vec::new();
        let mut ftok = vec![0u32];
        // File 0: clean nested + siblings
        multi.extend_from_slice(&[id, lp, id, rp, lc, lc, lb, rb, rc, lp, rp, rc]);
        ftok.push(multi.len() as u32);
        // File 1: empty
        ftok.push(multi.len() as u32);
        // File 2: unclosed `{`
        multi.extend_from_slice(&[id, lc, lp, id, rp]);
        ftok.push(multi.len() as u32);
        // File 3: extra `}` followed by valid `{}` and negative depth dip `)))(())`
        multi.extend_from_slice(&[rc, lc, rc, rp, rp, rp, lp, lp, rp, rp]);
        ftok.push(multi.len() as u32);
        // File 4: kind mismatch `(` closed by `]` inside valid `{ ... }`
        multi.extend_from_slice(&[lc, lp, id, rb, rc]);
        ftok.push(multi.len() as u32);
        // File 5: empty at tail
        ftok.push(multi.len() as u32);
        verify_case("multi_file_isolation_and_errors", &multi, &ftok);

        let isolated = build_brace_index_cpu(&multi, &ftok, DelimScope::All).unwrap();
        assert_eq!(isolated.file_err[0], NONE, "file 0 clean");
        assert_eq!(isolated.file_err[1], NONE, "empty file 1 clean");
        assert_eq!(isolated.file_err[2], ftok[2] + 1, "file 2 unclosed open");
        assert_eq!(isolated.file_err[3], ftok[3], "file 3 extra close");
        assert_eq!(isolated.file_err[4], ftok[4] + 1, "file 4 kind mismatch");
        assert_eq!(isolated.file_err[5], NONE, "empty file 5 clean");
        assert_eq!(isolated.matching(ftok[2] + 1), None, "unclosed open must NOT match next file's extra close");
        assert_eq!(isolated.matching(ftok[3]), None, "extra close must NOT match prior file's unclosed open");

        // 3. Deep nesting (depth 2000).
        let mut deep = Vec::with_capacity(4001);
        deep.extend(std::iter::repeat_n(lp, 2000));
        deep.push(id);
        deep.extend(std::iter::repeat_n(rp, 2000));
        verify_case("deep_2000", &deep, &[0, deep.len() as u32]);

        // 4. Large parallel batch (> 65k tokens, 64 files, triggers parallel scan + parallel LSD radix sort).
        let mut big = Vec::with_capacity(70_000);
        let mut big_ftok = vec![0u32];
        let mut rng = 0x1234_5678_9abc_def0u64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (*s >> 32) as u32
        };
        let delims = [lp, rp, lb, rb, lc, rc];
        for f in 0..64usize {
            if f % 11 == 3 {
                big_ftok.push(big.len() as u32); // interleaved empty file
                continue;
            }
            if f % 4 == 0 {
                // Balanced structured file with nested blocks/parens/brackets.
                for _ in 0..160 {
                    big.extend_from_slice(&[id, lp, id, lb, id, rb, rp, lc, id, lc, id, rc, rc]);
                }
            } else {
                // Adversarial random delimiter soup (unbalanced, negative depths, kind mismatches).
                for _ in 0..1000 {
                    let r = next_u32(&mut rng);
                    if r % 3 == 0 {
                        big.push(delims[(r as usize >> 3) % 6]);
                    } else {
                        big.push(id);
                    }
                }
            }
            big_ftok.push(big.len() as u32);
        }
        assert!(big.len() > 60_000);
        verify_case("large_parallel_64_files", &big, &big_ftok);
    }

    #[test]
    fn wave136_brace_index_metal_gpu_matches_cpu_bit_exact() {
        if !concorde_cpu::Capabilities::global().has_gpu() {
            return;
        }
        let mut ctx = MetalContext::empty().expect("MetalContext");
        crate::register(&mut ctx).expect("concorde_syntax::register");

        // Lex real Rust multi-file batch via `concorde_lex::cpu`, then inject adversarial unbalanced/empty files.
        let src_a = b"pub fn alpha(x: [u32; 4]) -> (u32, u32) { let y = { (x[0] + x[1]) }; (y, y) }\n";
        let src_b = b"struct Beta<T> { items: Vec<(T, [u8; 2])> }\nimpl<T> Beta<T> { fn f(&self) { {} {} } }\n";
        let src_c = b"fn gamma() { { ( [ ] ) } }";
        let mut raw = Vec::new();
        let mut fstart = vec![0u32];
        for s in [&src_a[..], b"", &src_b[..], &src_c[..], b""] {
            raw.extend_from_slice(s);
            fstart.push(raw.len() as u32);
        }
        let lexed = concorde_lex::cpu::CpuLexer::new(1).lex_blocking(&raw, &fstart).expect("lex_blocking");
        let mut kind = lexed.kind().to_vec();
        let mut file_tok = file_tok_from_starts(lexed.lo(), &fstart);

        // Append two synthetic adversarial files: unclosed `{` + extra `}` + kind mismatch + deep 128 nesting.
        let lp = TokenKind::OpenParen as u8;
        let rp = TokenKind::CloseParen as u8;
        let lb = TokenKind::OpenBracket as u8;
        let rb = TokenKind::CloseBracket as u8;
        let lc = TokenKind::OpenBrace as u8;
        let rc = TokenKind::CloseBrace as u8;
        let id = TokenKind::Ident as u8;
        kind.extend_from_slice(&[lc, lp, lb, rb, rp]); // file 5: unclosed `{` wrapping matched `([])`
        file_tok.push(kind.len() as u32);
        kind.extend_from_slice(&[rc, rc, lc, lp, rb, rc]); // file 6: extra `}` + mismatch `(`/`]`
        file_tok.push(kind.len() as u32);
        kind.extend(std::iter::repeat_n(lc, 128));
        kind.push(id);
        kind.extend(std::iter::repeat_n(rc, 128)); // file 7: deep 128 braces
        file_tok.push(kind.len() as u32);

        let n = kind.len();
        let n_files = file_tok.len() - 1;
        let kind_buf = ctx.upload_slice(&kind).expect("upload kind");
        let ftok_buf = ctx.upload_slice(&file_tok).expect("upload file_tok");

        for (scope, force_u64) in [
            (DelimScope::All, false),
            (DelimScope::BracesOnly, false),
            (DelimScope::All, true),
        ] {
            let cpu = build_brace_index_cpu_inner(&kind, &file_tok, scope, force_u64).expect("cpu");
            let batch = ctx.begin_batch().expect("begin_batch");
            let gpu = encode_brace_index_inner(
                &ctx,
                &batch,
                &BraceIndexInput { kind: &kind_buf, n, file_tok: &ftok_buf, n_files, scope },
                force_u64,
            )
            .expect("encode_brace_index");
            batch.commit_and_wait().expect("commit_and_wait");

            assert_eq!(gpu.delim_count(), cpu.n_delims, "n_delims ({scope:?}, u64={force_u64})");
            assert_eq!(&gpu.jump.as_slice()[..n], &cpu.jump[..], "jump ({scope:?}, u64={force_u64})");
            assert_eq!(&gpu.file_err.as_slice()[..n_files], &cpu.file_err[..], "file_err ({scope:?}, u64={force_u64})");
        }
    }
}
