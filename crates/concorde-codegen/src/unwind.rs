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

use std::sync::Mutex;

use concorde_cpu::shared_pool;

use crate::cpu::par_chunks;
use crate::ir::{FAR_CALL_WORDS, LPAD_CATCH, ModuleBuf, Op, op_bound, with_far_call};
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
///   exported function's image offset in `LC_DYLD_EXPORTS_TRIE` (`macho.rs`).
pub const R_ABS: u32 = 0;
pub const R_DIFF: u32 = 1;
pub const R_SYM: u32 = 2;
pub const R_EXPORT: u32 = 3;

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
/// One function's LSDA bytes and records.
/// An LSDA's bytes, its records and the first call op whose landing pad names a block that does not exist.
type Lsda = (Vec<u8>, Vec<[u32; 4]>, Option<u32>);

/// The function starts (op indices of `Prologue`s, in order) and, per function, whether a call in it has a landing pad:
/// pieces of the ops scanned in parallel, then joined in order.
pub(crate) fn functions(ops: &[Op]) -> (Vec<u32>, Vec<bool>) {
    let pieces = ops.len().div_ceil(CHUNK);
    let out: Vec<Mutex<Piece>> = (0..pieces).map(|_| Mutex::default()).collect();
    par_chunks(shared_pool(), pieces, 1, &|lo, hi| {
        for (c, slot) in out.iter().enumerate().take(hi).skip(lo) {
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
            *slot.lock().unwrap() = (st, fl, lead);
        }
    });
    let (mut starts, mut lsda) = (Vec::new(), Vec::<bool>::new());
    for p in out {
        let (st, fl, lead) = p.into_inner().unwrap();
        if lead && let Some(l) = lsda.last_mut() {
            *l = true;
        }
        starts.extend(st);
        lsda.extend(fl);
    }
    (starts, lsda)
}

/// The LSDA of the function of ops `s..e`, at offset 0 (record positions relative to it). Its last call site ends at op
/// `end`, where the function ends in the image (the next function the image keeps, `strip.rs`).
fn lsda_of(ops: &[Op], blocks: &[u32], s: u32, e: u32, end: u32, may_be_far: bool) -> Lsda {
    // Call sites: (first op, landing pad word of `Op::b`).
    let mut sites: Vec<(u32, u32)> = Vec::new();
    let mut bound = 0u64;
    for i in s..e {
        let op = &ops[i as usize];
        bound += op_bound(&with_far_call(*op, may_be_far)) as u64;
        if is_call(op.code) && sites.last().is_none_or(|x| x.1 != op.b) {
            sites.push((i, op.b));
        }
    }
    let bits = 64 - (4 * bound).max(1).leading_zeros();
    let w = bits.div_ceil(7).max(1) as usize;
    let catch = sites.iter().any(|x| x.1 & LPAD_CATCH != 0);
    let bad = sites.iter().find(|x| x.1 & !LPAD_CATCH != 0 && (x.1 & !LPAD_CATCH) as usize > blocks.len()).map(|x| x.0);
    let mut lsda = vec![0xFF, 0xFF, 0x01];
    let mut recs = Vec::with_capacity(3 * sites.len());
    uleb(&mut lsda, (sites.len() * (3 * w + 1)) as u64);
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
    (lsda, recs, bad)
}

/// Builds the tables for `m` (which has a personality: `pers_at`, the data offset of the pointer to it), for the functions
/// `funcs` keeps (`strip.rs`).
pub fn plan(m: &ModuleBuf, base: u32, pers_at: u32, funcs: &Funcs) -> Plan {
    plan_with_far(m, base, pers_at, funcs, m.bound_words >= FAR_CALL_WORDS as u64)
}

pub(crate) fn plan_with_far(m: &ModuleBuf, base: u32, pers_at: u32, funcs: &Funcs, may_be_far: bool) -> Plan {
    let ops = m.ops();
    let n = ops.len() as u32;
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];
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

    // The LSDAs, after the info: built in parallel, then laid out in order.
    let built: Vec<Mutex<Lsda>> = lsda_funcs.iter().map(|_| Mutex::default()).collect();
    par_chunks(shared_pool(), lsda_funcs.len(), 64, &|lo, hi| {
        for (slot, &fi) in built[lo..hi].iter().zip(&lsda_funcs[lo..hi]) {
            *slot.lock().unwrap() = lsda_of(ops, blocks, starts[fi], end_of(fi), kept_end[fi], may_be_far);
        }
    });
    let mut lsda = Vec::new();
    let mut lsda_at = Vec::with_capacity(lsda_funcs.len());
    let mut recs = Vec::new();
    let mut bad_pad = None;
    for x in built {
        let (bytes, rs, bad) = x.into_inner().unwrap();
        bad_pad = bad_pad.or(bad);
        let at = lsda.len() as u32;
        lsda_at.push(at);
        recs.extend(rs.into_iter().map(|r| [base + info_len + at + r[0], r[1], r[2], r[3]]));
        lsda.extend_from_slice(&bytes);
    }

    let mut b = Vec::with_capacity(info_len as usize + lsda.len());
    let mut patches = Vec::new();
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
    for (k, &fi) in lsda_funcs.iter().enumerate() {
        abs(&mut recs, &mut b, starts[fi]);
        patches.push([b.len() as u32, 4, LF_RO_OFF as u32, base + info_len + lsda_at[k]]);
        put(&mut b, 0);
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
    b.extend_from_slice(&lsda);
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
            let dest = (if kind == R_SYM || kind == R_EXPORT { le } else { ro } + r[0] as u64) as usize;
            let w = (r[1] >> 8) as usize;
            if kind == R_ABS || kind == R_SYM {
                let v = (l[LF_TEXT_OFF as usize] + 4 * off(r[2])) as u32;
                // SAFETY: each record writes a disjoint byte range in the output image.
                unsafe { std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), out.add(dest), 4) };
            } else {
                let v = if kind == R_DIFF {
                    4u64.wrapping_mul(off(r[2]).wrapping_sub(off(r[3])))
                } else {
                    l[LF_TEXT_OFF as usize] + 4 * off(r[2])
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
