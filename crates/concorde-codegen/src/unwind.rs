//! Unwind tables (`IR.md`, "Unwinding"): `__TEXT,__unwind_info`, the compact unwind table libunwind reads to step
//! through our frames, and one LSDA per function with landing pads (`__TEXT,__gcc_except_tab`, the GCC format std's
//! `rust_eh_personality` parses).
//!
//! Every function has a standard frame (x29 chain, nothing callee-saved), so one `UNWIND_ARM64_MODE_FRAME` encoding
//! describes all of them; a function with landing pads adds the LSDA flag and personality 1 (`ModuleBuf::personality`).
//! Consecutive functions without landing pads share one entry. Both tables are built here from the ops alone, before
//! layout, with sizes that do not depend on the code: each field that holds a code offset is a record that
//! `cg_unwind` (twin: `apply`) fills in once the op offsets are known, and each field that holds a section offset is
//! an image patch (`Image::patches`).
//!
//! LSDA of a function: `lpstart` omitted (landing pads are relative to the function's start), no type table, call
//! sites in `uleb128` padded to a width `w` that holds any offset inside the function (from its size bound), then the
//! action table (one record, type index 1: "catch", for the `catch_unwind` call sites). Call sites partition the
//! function from its first call op on: a new one starts at each call op whose landing pad (`Op::b`, see
//! `ir::LPAD_CATCH`) differs from the previous call op's, and extends to the next one's start (the last one to the
//! function's end). Every call is covered, those without a landing pad by an entry with none (the personality then
//! continues unwinding: `_Unwind_Resume` itself is such a call).

use concorde_cpu::{FxMap, shared_pool};

use crate::cpu::par_chunks;
use crate::ir::{LPAD_CATCH, ModuleBuf, Op, op_bound, with_far_call};
use crate::opcodes::*;
use crate::strip::Funcs;

/// `UNWIND_ARM64_MODE_FRAMELESS` (stack_size = 0), `UNWIND_ARM64_MODE_FRAME`, callee-saved pair bits
/// (`UNWIND_ARM64_FRAME_X19_X20_PAIR..X25_X26_PAIR`), `UNWIND_HAS_LSDA`, personality index 1
/// (`UNWIND_PERSONALITY_MASK`).
pub const ENC_FRAMELESS: u32 = 0x0200_0000;
pub const ENC_FRAME: u32 = 0x0400_0000;
pub const ENC_FRAME_X19_X20: u32 = 0x0000_0001;
pub const ENC_FRAME_X21_X22: u32 = 0x0000_0002;
pub const ENC_FRAME_X23_X24: u32 = 0x0000_0004;
pub const ENC_FRAME_X25_X26: u32 = 0x0000_0008;
pub const ENC_LSDA: u32 = 0x4000_0000;
pub const ENC_PERSONALITY1: u32 = 0x1000_0000;
/// Entries per regular second-level page (ld64's: a 4 KiB page of 8-byte entries after the 8-byte header).
const PAGE_ENTRIES: usize = 511;
const UNWIND_SECOND_LEVEL_REGULAR: u32 = 2;

/// Record kinds (`Plan::recs`, `{pos, kind | width << 8, x, y}`; `off(i)` is op `i`'s word offset, the code's total
/// for `i == n_ops`):
/// - `R_ABS`: little-endian `u32` at `pos` = `L[LF_TEXT_OFF] + 4 * off(x)`, the image offset of op `x`;
/// - `R_DIFF`: `4 * (off(x) - off(y))` as a `uleb128` of exactly `width` bytes;
/// - `R_SYM`: as `R_ABS`, but `pos` is relative to `L[LF_LE_OFF]`: the low half of a symbol's `n_value` in the symbol
///   table (`macho.rs`; the high half, `VM_BASE >> 32`, is in the template);
/// - `R_EXPORT`: `L[LF_TEXT_OFF] + 4 * off(x)` as a `uleb128` of exactly `width` bytes at `L[LF_LE_OFF] + pos`, an
///   exported function's image offset in `LC_DYLD_EXPORTS_TRIE` (`macho.rs`);
/// - `R_EXPORT_DATA`: as `R_EXPORT`, an exported static's: the image offset of byte `x` of the data.
pub const R_ABS: u32 = 0;
pub const R_DIFF: u32 = 1;
pub const R_SYM: u32 = 2;
pub const R_EXPORT: u32 = 3;
pub const R_EXPORT_DATA: u32 = 4;

/// The two sections, laid out at `base` (a byte offset from `L[LF_RO_OFF]`): `__unwind_info` (`info_len` bytes), then
/// the LSDAs.
pub struct Plan {
    pub bytes: Vec<u8>,
    pub info_len: u32,
    /// Image patches (`{offset into bytes, width, field, addend}`), for section offsets.
    pub patches: Vec<[u32; 4]>,
    /// Code-offset records, `pos` relative to `L[LF_RO_OFF]`.
    pub recs: Vec<[u32; 4]>,
    /// A landing pad that names a block that does not exist (the first such call op).
    pub bad_pad: Option<u32>,
}

/// Bytes of a `uleb128` of `v`, minimal.
fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// `v` as a `uleb128` of exactly `w` bytes (continuation bits on all but the last).
pub fn uleb_fixed(out: &mut [u8], v: u64, w: usize) {
    for (i, b) in out[..w].iter_mut().enumerate() {
        *b = ((v >> (7 * i)) & 0x7F) as u8 | if i + 1 < w { 0x80 } else { 0 };
    }
}

/// The ops that call (and may have a landing pad in `b`).
fn is_call(code: u8) -> bool {
    matches!(code, OP_CALL | OP_CALLIND | OP_CALLEXT)
}

/// Computes a single function's upper-bound word count (sum of `op_bound`) and whether any call in `ops` carries a
/// landing pad (`op.b & !LPAD_CATCH != 0`), in one L1-hot linear pass.
#[inline]
pub fn measure_fn_words_and_pads(ops: &[Op]) -> (u32, bool) {
    let mut words = 0u32;
    let mut pads = false;
    for op in ops {
        words = words.saturating_add(op_bound(op));
        if is_call(op.code) && (op.b & !LPAD_CATCH) != 0 {
            pads = true;
        }
    }
    (words, pads)
}

/// Ops per piece of the parallel scans.
const CHUNK: usize = 1 << 15;

/// A piece's function starts, their landing-pad flags, and whether a landing pad comes before its first start.
type Piece = (Vec<u32>, Vec<bool>, bool);

/// The function starts (op indices of `Prologue`s, in order) and, per function, whether a call in it has a landing pad:
/// pieces of the ops scanned in parallel, then joined in order.
pub(crate) fn functions(ops: &[Op]) -> (Vec<u32>, Vec<bool>) {
    let pieces = ops.len().div_ceil(CHUNK);
    let mut out: Vec<Piece> = (0..pieces).map(|_| (Vec::new(), Vec::new(), false)).collect();
    let out_base = out.as_mut_ptr() as usize;
    par_chunks(shared_pool(), pieces, 1, &|lo, hi| {
        for c in lo..hi {
            let (mut st, mut fl, mut lead) = (Vec::new(), Vec::new(), false);
            let first = c * CHUNK;
            for (i, op) in ops[first..(first + CHUNK).min(ops.len())].iter().enumerate() {
                if op.code == OP_PROLOGUE {
                    st.push((first + i) as u32);
                    fl.push(false);
                } else if op.b != 0 && is_call(op.code) {
                    match fl.last_mut() {
                        Some(l) => *l = true,
                        None => lead = true,
                    }
                }
            }
            // SAFETY: chunk index `c` is uniquely owned by this worker.
            unsafe { *(out_base as *mut Piece).add(c) = (st, fl, lead) };
        }
    });
    let total_f: usize = out.iter().map(|p| p.0.len()).sum();
    let mut starts = Vec::with_capacity(total_f);
    let mut lsda = Vec::with_capacity(total_f);
    for (st, fl, lead) in out {
        if lead && let Some(l) = lsda.last_mut() {
            *l = true;
        }
        starts.extend(st);
        lsda.extend(fl);
    }
    (starts, lsda)
}

/// Appends the LSDA of the function of ops `s..e` into `lsda` and its code-offset records (relative to `lsda`'s start
/// before this call, shifted by `rel_base`) into `recs`, returning the first call op whose landing pad names a block
/// that does not exist (if any). Reuses `sites` across functions in a chunk to avoid per-function heap churn.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_lsda_of(
    ops: &[Op],
    blocks: &[u32],
    s: u32,
    e: u32,
    end: u32,
    may_be_far: bool,
    sites: &mut Vec<(u32, u32)>,
    lsda: &mut Vec<u8>,
    recs: &mut Vec<[u32; 4]>,
) -> Option<u32> {
    push_lsda_bounded(ops, blocks, s, e, end, may_be_far, 0, sites, lsda, recs)
}

/// Same as [`push_lsda_of`], ensuring the fixed ULEB128 width can hold at least `min_byte_bound` bytes (used by
/// variable-byte backends like `x86_64` where a single IR op can exceed its ARM64 word bound).
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_lsda_bounded(
    ops: &[Op],
    blocks: &[u32],
    s: u32,
    e: u32,
    end: u32,
    may_be_far: bool,
    min_byte_bound: u64,
    sites: &mut Vec<(u32, u32)>,
    lsda: &mut Vec<u8>,
    recs: &mut Vec<[u32; 4]>,
) -> Option<u32> {
    sites.clear();
    let mut bound = 0u64;
    for i in s..e {
        let op = &ops[i as usize];
        bound += op_bound(&with_far_call(*op, may_be_far)) as u64;
        if is_call(op.code) && sites.last().is_none_or(|x| x.1 != op.b) {
            sites.push((i, op.b));
        }
    }
    let byte_bound = (4 * bound).max(min_byte_bound).max(1);
    let bits = 64 - byte_bound.leading_zeros();
    let w = bits.div_ceil(7).max(1) as usize;
    let catch = sites.iter().any(|x| x.1 & LPAD_CATCH != 0);
    let bad = sites.iter().find(|x| x.1 & !LPAD_CATCH != 0 && (x.1 & !LPAD_CATCH) as usize > blocks.len()).map(|x| x.0);
    lsda.extend_from_slice(&[0xFF, 0xFF, 0x01]);
    uleb(lsda, (sites.len() * (3 * w + 1)) as u64);
    for (k, &(op0, v)) in sites.iter().enumerate() {
        let end = sites.get(k + 1).map_or(end, |x| x.0);
        let pos = lsda.len();
        lsda.resize(pos + 3 * w + 1, 0);
        let width = (w as u32) << 8;
        recs.push([pos as u32, R_DIFF | width, op0, s]);
        recs.push([(pos + w) as u32, R_DIFF | width, end, op0]);
        let pad = v & !LPAD_CATCH;
        if pad != 0 {
            // (A block that does not exist: `plan` reports the op; the record names the function's start.)
            recs.push([(pos + 2 * w) as u32, R_DIFF | width, blocks.get(pad as usize - 1).copied().unwrap_or(s), s]);
        } else {
            uleb_fixed(&mut lsda[pos + 2 * w..], 0, w);
        }
        lsda[pos + 3 * w] = (pad != 0 && v & LPAD_CATCH != 0) as u8;
    }
    if catch {
        lsda.extend_from_slice(&[0x01, 0x00]);
    }
    bad
}

/// Normalized op tuple for provably width-identical LSDA deduplication (`compact_eh` / `-Oz`):
/// preserves every field that can affect emitted code size, forwarding, or call-site/landing-pad offsets while
/// abstracting away callee/symbol ids and absolute block ids (replaced by function-relative op offsets).
#[inline]
fn norm_lsda_op(op: &Op, s: u32, blocks: &[u32]) -> (u8, u8, u16, u32, u32, u32) {
    let rel_blk = |bid: u32| -> u32 {
        blocks.get(bid as usize).map_or(u32::MAX, |&o| o.wrapping_sub(s))
    };
    let rel_pad = |b: u32| -> u32 {
        let pad = b & !LPAD_CATCH;
        if pad == 0 {
            0
        } else {
            let r = blocks.get(pad as usize - 1).map_or(u32::MAX, |&o| o.wrapping_sub(s));
            (r & !LPAD_CATCH) | (b & LPAD_CATCH)
        }
    };
    match op.code {
        OP_CALL | OP_CALLIND | OP_CALLEXT => (op.code, op.ty, op.flags, op.d, 0, rel_pad(op.b)),
        OP_TAILCALL | OP_FUNCADDR | OP_GLOBALADDR => (op.code, op.ty, op.flags, op.d, 0, op.b),
        OP_BR => (op.code, op.ty, op.flags, op.d, rel_blk(op.a), op.b),
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => (op.code, op.ty, op.flags, op.d, op.a, rel_blk(op.b)),
        OP_JMP_EQ..=OP_JMP_SLE => (op.code, op.ty, op.flags, rel_blk(op.d), op.a, op.b),
        OP_RAW_A64 => (op.code, op.ty, op.flags, op.d, 0, op.b),
        _ => (op.code, op.ty, op.flags, op.d, op.a, op.b),
    }
}

/// Fast 64-bit structural hash of a function's normalized ops for LSDA deduplication (`compact_eh`).
pub(crate) fn lsda_shape_hash(ops: &[Op], blocks: &[u32], s: u32, e: u32) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ ((e - s) as u64);
    for op in &ops[s as usize..e as usize] {
        let (c, ty, fl, d, a, b) = norm_lsda_op(op, s, blocks);
        let w0 = (c as u64) | ((ty as u64) << 8) | ((fl as u64) << 16) | ((d as u64) << 32);
        let w1 = (a as u64) | ((b as u64) << 32);
        h = (h ^ w0).wrapping_mul(0x100_0000_01B3);
        h = (h ^ w1).wrapping_mul(0x100_0000_01B3);
    }
    h
}

/// Exact structural verification that two functions emit byte-for-byte identical call-site & landing-pad LSDA offsets.
pub(crate) fn lsda_shape_eq(ops: &[Op], blocks: &[u32], s1: u32, e1: u32, s2: u32, e2: u32) -> bool {
    let len = (e1 - s1) as usize;
    if len != (e2 - s2) as usize {
        return false;
    }
    let a = &ops[s1 as usize..e1 as usize];
    let b = &ops[s2 as usize..e2 as usize];
    for k in 0..len {
        if norm_lsda_op(&a[k], s1, blocks) != norm_lsda_op(&b[k], s2, blocks) {
            return false;
        }
    }
    true
}

pub fn plan_with_far(m: &ModuleBuf, base: u32, pers_at: u32, funcs: &Funcs, may_be_far: bool) -> Plan {
    let ops = m.ops();
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];
    plan_raw(ops, blocks, base, pers_at, funcs, may_be_far, m.compact_eh, true)
}

#[allow(clippy::too_many_arguments)]
fn plan_raw(
    ops: &[Op],
    blocks: &[u32],
    base: u32,
    pers_at: u32,
    funcs: &Funcs,
    may_be_far: bool,
    compact_eh: bool,
    parallel: bool,
) -> Plan {
    let n = ops.len() as u32;
    let (starts, has, live) = (&funcs.starts, &funcs.pads, &funcs.live);
    let end_of = |i: usize| starts.get(i + 1).copied().unwrap_or(n);
    // Where each function ends in the image: the first op of the next function it keeps.
    let mut kept_end = vec![n; starts.len()];
    let mut next = n;
    for i in (0..starts.len()).rev() {
        kept_end[i] = next;
        if live[i] {
            next = starts[i];
        }
    }

    // Second-level entries: (first op, encoding); runs of functions without an LSDA and with the same encoding share
    // one entry. Functions the image leaves out have none.
    let mut ents: Vec<(u32, u32)> = Vec::new();
    for (i, &s) in starts.iter().enumerate().filter(|&(i, _)| live[i]) {
        let (ty, sub) = ops
            .get(s as usize)
            .filter(|op| op.code == OP_PROLOGUE)
            .map_or((TY_I64, 0u16), |op| (op.ty, op.flags & 7));
        let base_enc = match (ty, sub) {
            (TY_I64, 4) if !has[i] => ENC_FRAMELESS,
            (TY_I64, 5) | (TY_PTR, 3) => ENC_FRAME | ENC_FRAME_X19_X20,
            (TY_I64, 6 | 7) => ENC_FRAME | ENC_FRAME_X19_X20 | ENC_FRAME_X21_X22,
            (TY_PTR, 4 | 5) => ENC_FRAME | ENC_FRAME_X19_X20 | ENC_FRAME_X21_X22 | ENC_FRAME_X23_X24,
            (TY_PTR, 6 | 7) => {
                ENC_FRAME | ENC_FRAME_X19_X20 | ENC_FRAME_X21_X22 | ENC_FRAME_X23_X24 | ENC_FRAME_X25_X26
            }
            _ => ENC_FRAME,
        };
        if has[i] {
            ents.push((s, base_enc | ENC_LSDA | ENC_PERSONALITY1));
        } else if ents.last().is_none_or(|e| e.1 != base_enc) {
            ents.push((s, base_enc));
        }
    }
    let lsda_funcs: Vec<usize> = (0..starts.len()).filter(|&i| has[i] && live[i]).collect();
    let n_pages = ents.len().div_ceil(PAGE_ENTRIES);

    // __unwind_info: header, personalities, first-level index (+ sentinel), LSDA index, pages.
    let pers_off = 28u32;
    let index_off = pers_off + 4;
    let lsda_index_off = index_off + 12 * (n_pages as u32 + 1);
    let pages_off = lsda_index_off + 8 * lsda_funcs.len() as u32;
    let mut page_offs = Vec::with_capacity(n_pages);
    let mut info_len = pages_off;
    for p in 0..n_pages {
        page_offs.push(info_len);
        let cnt = (ents.len() - p * PAGE_ENTRIES).min(PAGE_ENTRIES) as u32;
        info_len += 8 + 8 * cnt;
    }

    // When `compact_eh` (`-Oz` / `--compact-eh`) is enabled and calls are uniform (`!may_be_far`), deduplicate
    // structurally-identical LSDAs so duplicate cleanup/catch functions share a single `__gcc_except_tab` entry.
    let (emit_lsda_funcs, lsda_canon): (Vec<usize>, Option<Vec<usize>>) = if compact_eh && !may_be_far && lsda_funcs.len() > 1 {
        let mut by_key: FxMap<(u64, u32), Vec<usize>> =
            FxMap::with_capacity_and_hasher(lsda_funcs.len(), Default::default());
        let mut unique: Vec<usize> = Vec::with_capacity(lsda_funcs.len());
        let mut map: Vec<usize> = Vec::with_capacity(lsda_funcs.len());
        for &fi in &lsda_funcs {
            let (s, e) = (starts[fi], end_of(fi));
            let key = (lsda_shape_hash(ops, blocks, s, e), e - s);
            let cands = by_key.entry(key).or_default();
            if let Some(&u_idx) = cands
                .iter()
                .find(|&&u| lsda_shape_eq(ops, blocks, starts[unique[u]], end_of(unique[u]), s, e))
            {
                map.push(u_idx);
            } else {
                let u_idx = unique.len();
                unique.push(fi);
                cands.push(u_idx);
                map.push(u_idx);
            }
        }
        (unique, Some(map))
    } else {
        (lsda_funcs.clone(), None)
    };

    // The LSDAs, after the info: built lock-free in chunks of 256 functions in parallel, then copied directly into `b`
    // and `recs` (avoiding per-function `Mutex`es, per-function `Vec` churn, and an intermediate `lsda` buffer).
    #[derive(Default)]
    struct LsdaChunk {
        bytes: Vec<u8>,
        recs: Vec<[u32; 4]>,
        rel_at: Vec<u32>,
        bad_pad: Option<u32>,
    }
    const LSDA_CHUNK: usize = 256;
    let n_chunks = emit_lsda_funcs.len().div_ceil(LSDA_CHUNK);
    let mut chunks: Vec<LsdaChunk> = (0..n_chunks).map(|_| LsdaChunk::default()).collect();
    if n_chunks > 0 {
        let chunks_base = chunks.as_mut_ptr() as usize;
        let run_lsda = |lo_c: usize, hi_c: usize| {
            let mut sites = Vec::with_capacity(16);
            for c in lo_c..hi_c {
                let f_lo = c * LSDA_CHUNK;
                let f_hi = (f_lo + LSDA_CHUNK).min(emit_lsda_funcs.len());
                let cnt = f_hi - f_lo;
                let mut bytes = Vec::with_capacity(cnt * 24);
                let mut recs = Vec::with_capacity(cnt * 6);
                let mut rel_at = Vec::with_capacity(cnt);
                let mut bad_pad = None;
                for &fi in &emit_lsda_funcs[f_lo..f_hi] {
                    rel_at.push(bytes.len() as u32);
                    let bad = push_lsda_of(
                        ops,
                        blocks,
                        starts[fi],
                        end_of(fi),
                        kept_end[fi],
                        may_be_far,
                        &mut sites,
                        &mut bytes,
                        &mut recs,
                    );
                    bad_pad = bad_pad.or(bad);
                }
                // SAFETY: chunk index `c` is uniquely owned by this worker.
                unsafe {
                    *(chunks_base as *mut LsdaChunk).add(c) = LsdaChunk { bytes, recs, rel_at, bad_pad };
                }
            }
        };
        if parallel && n_chunks >= 8 {
            par_chunks(shared_pool(), n_chunks, 1, &run_lsda);
        } else {
            run_lsda(0, n_chunks);
        }
    }
    let mut byte_bases = Vec::with_capacity(n_chunks);
    let mut rec_bases = Vec::with_capacity(n_chunks);
    let mut total_lsda = 0usize;
    let mut total_lsda_recs = 0usize;
    let mut bad_pad = None;
    for ch in &chunks {
        bad_pad = bad_pad.or(ch.bad_pad);
        byte_bases.push(total_lsda);
        rec_bases.push(total_lsda_recs);
        total_lsda += ch.bytes.len();
        total_lsda_recs += ch.recs.len();
    }

    let mut b = Vec::with_capacity(info_len as usize + total_lsda);
    let mut patches = Vec::with_capacity(1 + lsda_funcs.len());
    let mut recs = Vec::with_capacity(total_lsda_recs + n_pages + 1 + lsda_funcs.len() + ents.len());
    if total_lsda_recs > 0 {
        recs.resize(total_lsda_recs, [0; 4]);
        let recs_base = recs.as_mut_ptr() as usize;
        if parallel && n_chunks >= 4 {
            par_chunks(shared_pool(), n_chunks, 1, &|lo_c, hi_c| {
                for c in lo_c..hi_c {
                    let ch = &chunks[c];
                    let shift = base + info_len + byte_bases[c] as u32;
                    let rb = rec_bases[c];
                    // SAFETY: `[rb..rb + ch.recs.len())` is disjoint across chunks.
                    unsafe {
                        let dst = (recs_base as *mut [u32; 4]).add(rb);
                        for (j, &r) in ch.recs.iter().enumerate() {
                            *dst.add(j) = [shift + r[0], r[1], r[2], r[3]];
                        }
                    }
                }
            });
        } else {
            for (c, ch) in chunks.iter().enumerate() {
                let shift = base + info_len + byte_bases[c] as u32;
                let rb = rec_bases[c];
                for (j, &r) in ch.recs.iter().enumerate() {
                    recs[rb + j] = [shift + r[0], r[1], r[2], r[3]];
                }
            }
        }
    }
    let put = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    let abs = |recs: &mut Vec<[u32; 4]>, b: &mut Vec<u8>, op: u32| {
        recs.push([base + b.len() as u32, R_ABS, op, 0]);
        b.extend_from_slice(&[0; 4]);
    };
    for v in [1, pers_off, 0, pers_off, 1, index_off, n_pages as u32 + 1] {
        put(&mut b, v);
    }
    // The personality: the image offset of the pointer to it in `__DATA`.
    patches.push([b.len() as u32, 4, LF_DATA_OFF as u32, pers_at]);
    put(&mut b, 0);
    let mut lsda_before = 0u32;
    for p in 0..n_pages {
        let page = &ents[p * PAGE_ENTRIES..((p + 1) * PAGE_ENTRIES).min(ents.len())];
        abs(&mut recs, &mut b, page[0].0);
        put(&mut b, page_offs[p]);
        put(&mut b, lsda_index_off + 8 * lsda_before);
        lsda_before += page.iter().filter(|e| e.1 & ENC_LSDA != 0).count() as u32;
    }
    abs(&mut recs, &mut b, n);
    put(&mut b, 0);
    put(&mut b, lsda_index_off + 8 * lsda_before);
    if let Some(canon) = &lsda_canon {
        let mut unique_ro_off = Vec::with_capacity(emit_lsda_funcs.len());
        for (c, ch) in chunks.iter().enumerate() {
            let b_base = base + info_len + byte_bases[c] as u32;
            for &rel in &ch.rel_at {
                unique_ro_off.push(b_base + rel);
            }
        }
        for (&fi, &u_idx) in lsda_funcs.iter().zip(canon) {
            abs(&mut recs, &mut b, starts[fi]);
            patches.push([b.len() as u32, 4, LF_RO_OFF as u32, unique_ro_off[u_idx]]);
            put(&mut b, 0);
        }
    } else {
        for (c, ch) in chunks.iter().enumerate() {
            let f_lo = c * LSDA_CHUNK;
            let b_base = base + info_len + byte_bases[c] as u32;
            for (j, &rel) in ch.rel_at.iter().enumerate() {
                let fi = lsda_funcs[f_lo + j];
                abs(&mut recs, &mut b, starts[fi]);
                patches.push([b.len() as u32, 4, LF_RO_OFF as u32, b_base + rel]);
                put(&mut b, 0);
            }
        }
    }
    for p in 0..n_pages {
        let page = &ents[p * PAGE_ENTRIES..((p + 1) * PAGE_ENTRIES).min(ents.len())];
        put(&mut b, UNWIND_SECOND_LEVEL_REGULAR);
        b.extend_from_slice(&8u16.to_le_bytes());
        b.extend_from_slice(&(page.len() as u16).to_le_bytes());
        for &(op, enc) in page {
            abs(&mut recs, &mut b, op);
            put(&mut b, enc);
        }
    }
    assert_eq!(b.len() as u32, info_len);
    if total_lsda > 0 {
        let tail_start = b.len();
        b.resize(tail_start + total_lsda, 0);
        if parallel && n_chunks >= 4 && total_lsda >= (256 << 10) {
            let dst_base = b.as_mut_ptr() as usize;
            par_chunks(shared_pool(), n_chunks, 1, &|lo_c, hi_c| {
                for c in lo_c..hi_c {
                    let ch = &chunks[c];
                    if !ch.bytes.is_empty() {
                        // SAFETY: `[tail_start + byte_bases[c]..]` is disjoint across chunks.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                ch.bytes.as_ptr(),
                                (dst_base as *mut u8).add(tail_start + byte_bases[c]),
                                ch.bytes.len(),
                            );
                        }
                    }
                }
            });
        } else {
            for (c, ch) in chunks.iter().enumerate() {
                let off = tail_start + byte_bases[c];
                b[off..off + ch.bytes.len()].copy_from_slice(&ch.bytes);
            }
        }
    }
    Plan { bytes: b, info_len, patches, recs, bad_pad }
}

/// Twin of `cg_unwind`: fills in the code offsets of `recs` in the output (`out`, the file), after layout and the emit;
/// `off(i)` is op `i`'s word offset (the code's total for `i == n_ops`).
pub(crate) fn apply(recs: &[[u32; 4]], off: impl Fn(u32) -> u32 + Sync, l: &[u64], out: *mut u8) {
    let off = |i: u32| off(i) as u64;
    let (ro, le) = (l[LF_RO_OFF as usize], l[LF_LE_OFF as usize]);
    let out_addr = out as usize;
    let run_range = |lo: usize, hi: usize| {
        let out = out_addr as *mut u8;
        for r in &recs[lo..hi] {
            let kind = r[1] & 0xFF;
            let dest = (if kind >= R_SYM { le } else { ro } + r[0] as u64) as usize;
            let w = (r[1] >> 8) as usize;
            if kind == R_ABS || kind == R_SYM {
                let v = (l[LF_TEXT_OFF as usize] + 4 * off(r[2])) as u32;
                // SAFETY: each record writes a disjoint byte range in the output image.
                unsafe { std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), out.add(dest), 4) };
            } else {
                let v = match kind {
                    R_DIFF => 4u64.wrapping_mul(off(r[2]).wrapping_sub(off(r[3]))),
                    R_EXPORT_DATA => {
                        l[LF_DATA_VM as usize] - l[LF_TEXT_VM as usize] + l[LF_TEXT_OFF as usize] + r[2] as u64
                    }
                    _ => l[LF_TEXT_OFF as usize] + 4 * off(r[2]),
                };
                let mut b = [0u8; 8];
                uleb_fixed(&mut b, v, w);
                // SAFETY: each record writes a disjoint byte range in the output image.
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), out.add(dest), w) };
            }
        }
    };
    if recs.len() >= 2048 {
        par_chunks(shared_pool(), recs.len(), 2048, &run_range);
    } else {
        run_range(0, recs.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_unwind_plan_matches_serial_reference_bit_for_bit() {
        let n_funcs = 2_400usize;
        let mut ops = Vec::with_capacity(n_funcs * 24);
        let mut blocks = Vec::with_capacity(n_funcs * 4);
        let mut starts = Vec::with_capacity(n_funcs);
        let mut pads = Vec::with_capacity(n_funcs);
        let mut live = Vec::with_capacity(n_funcs);

        for i in 0..n_funcs {
            let s = ops.len() as u32;
            starts.push(s);
            let (pty, psub) = match i % 5 {
                0 => (TY_I64, 4u16),
                1 => (TY_I64, 5),
                2 => (TY_I64, 6),
                3 => (TY_PTR, 5),
                _ => (TY_PTR, 6),
            };
            ops.push(Op { code: OP_PROLOGUE, ty: pty, flags: psub, d: 0, a: 64, b: 0 });
            let has_pad = i % 8 != 0;
            pads.push(has_pad);
            live.push(i % 9 != 0);
            if has_pad {
                // 24 alternating call sites (cleanup, no-pad, catch) -> >320 KiB total LSDA bytes across 8+ chunks.
                let pad_clean = blocks.len() as u32 + 1;
                blocks.push(s + 1);
                let pad_catch = (blocks.len() as u32 + 1) | LPAD_CATCH;
                blocks.push(s + 2);
                for k in 0..24u32 {
                    let b = match k % 3 {
                        0 => pad_clean,
                        1 => 0,
                        _ => pad_catch,
                    };
                    ops.push(Op { code: OP_CALL, ty: TY_I64, flags: 0, d: 0, a: 0, b });
                }
            } else {
                ops.push(Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 });
            }
            ops.push(Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 });
        }

        let (f_starts, f_pads) = functions(&ops);
        assert_eq!(f_starts, starts);
        assert_eq!(f_pads, pads);

        let mut fs = Funcs::default();
        fs.starts = starts;
        fs.pads = pads;
        fs.live = live;

        for may_be_far in [false, true] {
            let par = plan_raw(&ops, &blocks, 0x2000, 0x100, &fs, may_be_far, false, true);
            let ser = plan_raw(&ops, &blocks, 0x2000, 0x100, &fs, may_be_far, false, false);
            assert!(par.bytes.len() - par.info_len as usize >= (256 << 10), "must exercise parallel LSDA copy");
            assert_eq!(par.info_len, ser.info_len);
            assert_eq!(par.bad_pad, ser.bad_pad);
            assert_eq!(par.patches, ser.patches);
            assert_eq!(par.recs, ser.recs);
            assert_eq!(par.bytes, ser.bytes);
        }

        // Verify compact_eh LSDA deduplication shrinks identical LSDAs and stays parallel == serial bit-exact!
        let cmp_par = plan_raw(&ops, &blocks, 0x2000, 0x100, &fs, false, true, true);
        let cmp_ser = plan_raw(&ops, &blocks, 0x2000, 0x100, &fs, false, true, false);
        let full = plan_raw(&ops, &blocks, 0x2000, 0x100, &fs, false, false, false);
        assert_eq!(cmp_par.bytes, cmp_ser.bytes);
        assert_eq!(cmp_par.patches, cmp_ser.patches);
        assert_eq!(cmp_par.recs, cmp_ser.recs);
        assert!(
            cmp_par.bytes.len() < full.bytes.len() / 2,
            "compact_eh must shrink duplicate LSDAs significantly ({} vs {})",
            cmp_par.bytes.len(),
            full.bytes.len()
        );

        let bad_idx = ops.iter().position(|op| op.code == OP_CALL && op.b != 0).unwrap();
        let orig_b = ops[bad_idx].b;
        ops[bad_idx].b = (blocks.len() as u32) + 99;
        let par_bad = plan_raw(&ops, &blocks, 0x2000, 0x100, &fs, false, false, true);
        let ser_bad = plan_raw(&ops, &blocks, 0x2000, 0x100, &fs, false, false, false);
        assert_eq!(par_bad.bad_pad, ser_bad.bad_pad);
        assert!(par_bad.bad_pad.is_some());
        ops[bad_idx].b = orig_b;
    }
}
