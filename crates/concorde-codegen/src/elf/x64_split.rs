//! Linux ELF64 x86_64 basic-block `.text.cold` tail splitting (mirroring ARM64 `COLD_SPLIT_MARKER`).
//!
//! Parses the self-validating 20B + `4 * n_cross` inline split boundary emitted by `concorde-opt::x64::emit`:
//! - `[hot_end .. hot_end + 8]`: `X64_COLD_SPLIT_NOP` (`nop dword ptr [rax + rax*1 + 0x444C4F43]`, `"COLD"`)
//! - `[hot_end + 8 .. hot_end + 12]`: `"SPLT"`
//! - `[hot_end + 12 .. hot_end + 16]`: `cold_start: u32` (`hot_end + 20 + 4 * n_cross`)
//! - `[hot_end + 16 .. hot_end + 20]`: `n_cross: u32`
//! - `[hot_end + 20 .. cold_start]`: `[disp_off: u32; n_cross]` (cross-boundary `rel32` displacements)
//!
//! Splits hot blocks into `.text`, relocates cold/landing-pad tails into `.text.cold` (stripping the header!),
//! patches cross-boundary `rel32` branches, shifts cold `NativeReloc::X64*` relocations, splits `.gcc_except_table`
//! LSDAs (remapping hot->cold landing pad offsets), and appends strictly sorted `.eh_frame`/`.eh_frame_hdr` FDEs
//! with `COLD_TAIL_FID_BIT` so `.symtab` emits `<name>.cold` inside `.text.cold`.

use concorde_cpu::FxMap;

use crate::cpu::{CompileError, par_chunks};
use crate::ir::{LPAD_CATCH, ModuleBuf, NativeCallSite, NativeFn, NativeReloc, Op};
use crate::native::{X64NativeLayout, stencil_op_range, x86_cfi_for_native};
use crate::opcodes::*;
use crate::strip::Funcs;

/// 12-byte magic (`X64_COLD_SPLIT_NOP` + `"SPLT"`) separating hot basic blocks from a splittable cold tail.
pub(super) const X64_COLD_SPLIT_MAGIC12: [u8; 12] = [
    0x0F, 0x1F, 0x84, 0x00, 0x43, 0x4F, 0x4C, 0x44, b'S', b'P', b'L', b'T',
];

const X64_ALIGN16_MIN_BYTES: u32 = 16;
const TLV_DESC_BYTES: u64 = 24;

/// Parsed & 5-point self-validated x86_64 basic-block cold-split boundary inside `NativeFn::bytes`.
#[derive(Clone, Copy)]
pub(super) struct X64ColdSplit {
    pub hot_end: usize,
    pub cold_start: usize,
}

/// Scans `bytes` for a strictly self-validated x86_64 basic-block cold-split boundary header.
pub(super) fn parse_x64_cold_split(bytes: &[u8]) -> Option<X64ColdSplit> {
    if bytes.len() < 22 {
        return None;
    }
    let limit = bytes.len() - 20;
    let mut pos = 1usize;
    while pos <= limit {
        if bytes[pos] == 0x0F && bytes[pos..pos + 12] == X64_COLD_SPLIT_MAGIC12 {
            let cold_start = u32::from_le_bytes(bytes[pos + 12..pos + 16].try_into().ok()?) as usize;
            let n_cross = u32::from_le_bytes(bytes[pos + 16..pos + 20].try_into().ok()?) as usize;
            let expected_cold = pos.checked_add(20)?.checked_add(n_cross.checked_mul(4)?)?;
            if n_cross <= 65_536 && cold_start == expected_cold && cold_start < bytes.len() {
                let cross_raw = &bytes[pos + 20..cold_start];
                let mut ok = true;
                for chunk in cross_raw.chunks_exact(4) {
                    let d = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                    let is_hot = d.checked_add(4).is_some_and(|e| e <= pos);
                    let is_cold = d >= cold_start && d.checked_add(4).is_some_and(|e| e <= bytes.len());
                    if !is_hot && !is_cold {
                        ok = false;
                        break;
                    }
                    let rel = i32::from_le_bytes(bytes[d..d + 4].try_into().ok()?) as i64;
                    let tgt = (d as i64 + 4) + rel;
                    if is_hot {
                        if tgt < cold_start as i64 || tgt >= bytes.len() as i64 {
                            ok = false;
                            break;
                        }
                    } else if tgt < 0 || tgt >= pos as i64 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return Some(X64ColdSplit { hot_end: pos, cold_start });
                }
            }
        }
        pos += 1;
    }
    None
}

#[derive(Clone, Copy)]
pub(super) struct X64SplitTail {
    pub fid: u32,
    pub hot_end: u32,
    pub cold_start: u32,
    pub cold_off: u32,
    pub cold_len: u32,
}

pub(super) struct X64SplitElfLayout {
    pub order: Vec<u32>,
    pub fn_byte_off: Vec<u32>,
    pub fn_byte_len: Vec<u32>,
    pub reloc_func_off: Vec<u32>,
    pub op_byte_off: Vec<u32>,
    pub align_pads: Vec<(u32, u8)>,
    pub split_tails: Vec<X64SplitTail>,
    pub fn_split_tail: Vec<u32>,
    pub hot_bytes: u32,
    pub cold_start_byte: u32,
    pub cold_bytes: u32,
    pub total_bytes: u32,
    pub entry_off: u32,
    pub live_ids: Vec<bool>,
}

/// Checks whether any hot x86_64 `NativeFn` in `base` contains a valid basic-block cold-split header,
/// and if so repacks `.text` and `.text.cold` with stripped headers and split cold tails!
/// Returns `Ok(None)` immediately (zero overhead) when no hot function has a split boundary.
pub(super) fn plan_x64_elf_split_layout(
    m: &ModuleBuf,
    fr: Option<&Funcs>,
    base: &X64NativeLayout,
) -> Result<Option<X64SplitElfLayout>, String> {
    let n_funcs = m.n_funcs;
    let hot_count = if base.cold_bytes > 0 {
        base.order
            .iter()
            .position(|&fid| {
                let off = base.fn_byte_off[fid as usize];
                off != u32::MAX && off >= base.cold_start_byte
            })
            .unwrap_or(base.order.len())
    } else {
        base.order.len()
    };

    // Fast pre-scan: detect splittable hot functions (with sound cold-tail LSDA & reloc invariants).
    let mut split_meta: Vec<Option<(u32, u32)>> = vec![None; hot_count];
    let mut any_split = false;
    for k in 0..hot_count {
        let fid = base.order[k] as usize;
        if let Some(Some(nf)) = m.native_fns.get(fid)
            && nf.is_byte_code()
            && let Some(sp) = parse_x64_cold_split(&nf.bytes)
        {
            let hot_end = sp.hot_end as u32;
            let cold_start = sp.cold_start as u32;
            // Verify every `call_site` in cold tail targets a cold landing pad (unsigned ULEB128 LSDA invariant)
            // and no relocation falls inside the split header.
            let cs_ok = nf
                .call_sites
                .iter()
                .all(|cs| cs.call_word < hot_end || (cs.call_word >= cold_start && cs.lpad_word >= cold_start));
            let reloc_ok = nf.relocs.iter().all(|&r| {
                x64_reloc_off(r).is_some_and(|o| (o as usize + 4) <= sp.hot_end || (o as usize) >= sp.cold_start)
            });
            if cs_ok && reloc_ok {
                split_meta[k] = Some((hot_end, cold_start));
                any_split = true;
            }
        }
    }
    if !any_split {
        return Ok(None);
    }

    // Map old canonical byte offsets -> canonical `fid` to faithfully update ICF aliases after repacking.
    let mut old_off_to_canon: FxMap<u32, u32> = FxMap::default();
    for &fid in &base.order {
        let i = fid as usize;
        if base.fn_byte_len[i] > 0 && base.fn_byte_off[i] != u32::MAX {
            old_off_to_canon.insert(base.fn_byte_off[i], fid);
        }
    }

    let n_ops = m.n_ops;
    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..n_funcs];
    let tab = crate::x86::table::X86Tables::global();

    let mut fn_byte_off = vec![u32::MAX; n_funcs];
    let mut fn_byte_len = vec![0u32; n_funcs];
    let mut op_byte_off = vec![0u32; n_ops];
    let mut align_pads: Vec<(u32, u8)> = Vec::new();
    let mut split_tails: Vec<X64SplitTail> = Vec::new();
    let mut fn_split_tail = vec![u32::MAX; n_funcs];
    let mut acc = 0u32;

    let mut align_if_needed = |len: u32, acc: &mut u32| -> Result<(), String> {
        if len >= X64_ALIGN16_MIN_BYTES {
            let pad = (16 - (*acc & 15)) & 15;
            if pad > 0 {
                align_pads.push((*acc, pad as u8));
                *acc = acc.checked_add(pad).ok_or("x86_64 split code size exceeds 4 GiB")?;
            }
        }
        Ok(())
    };

    // 1. Place hot prefix `[0..hot_count)` in `.text` (split fns emit ONLY `[0..hot_end)`!).
    for k in 0..hot_count {
        let fid = base.order[k];
        let i = fid as usize;
        if let Some(Some(nf)) = m.native_fns.get(i) {
            let len = if let Some((hot_end, _)) = split_meta[k] { hot_end } else { nf.bytes.len() as u32 };
            align_if_needed(len, &mut acc)?;
            fn_byte_off[i] = acc;
            fn_byte_len[i] = len;
            acc = acc.checked_add(len).ok_or("x86_64 split hot code size exceeds 4 GiB")?;
        } else if n_ops > 0
            && let Some((s, e)) = stencil_op_range(ffo, ops, n_ops, fr, i)
        {
            fn_byte_off[i] = acc;
            let start = acc;
            for idx in s..e {
                op_byte_off[idx] = acc;
                let sz = crate::x86::emit::measure_op(tab, &ops[idx]);
                acc = acc.checked_add(sz).ok_or("x86_64 split stencil code size exceeds 4 GiB")?;
            }
            fn_byte_len[i] = acc - start;
        }
    }
    let hot_bytes = acc;

    // 2. Start `.text.cold` (4 KiB page-aligned when `hot_bytes >= 4096`, else 16B-aligned).
    let cold_start_byte = if hot_bytes >= 4096 {
        acc.checked_add(4095).ok_or("x86_64 cold section overflow")? & !4095
    } else {
        acc.checked_add(15).ok_or("x86_64 cold section overflow")? & !15
    };
    acc = cold_start_byte;

    // 3. Place whole cold functions `[hot_count..order.len())` in `.text.cold`.
    for k in hot_count..base.order.len() {
        let fid = base.order[k];
        let i = fid as usize;
        if let Some(Some(nf)) = m.native_fns.get(i) {
            let len = nf.bytes.len() as u32;
            align_if_needed(len, &mut acc)?;
            fn_byte_off[i] = acc;
            fn_byte_len[i] = len;
            acc = acc.checked_add(len).ok_or("x86_64 split cold code size exceeds 4 GiB")?;
        } else if n_ops > 0
            && let Some((s, e)) = stencil_op_range(ffo, ops, n_ops, fr, i)
        {
            fn_byte_off[i] = acc;
            let start = acc;
            for idx in s..e {
                op_byte_off[idx] = acc;
                let sz = crate::x86::emit::measure_op(tab, &ops[idx]);
                acc = acc.checked_add(sz).ok_or("x86_64 split cold stencil code size exceeds 4 GiB")?;
            }
            fn_byte_len[i] = acc - start;
        }
    }

    // 4. Append split cold tails sequentially in `.text.cold` (strictly ascending PCs after `base.order`!).
    for (k, meta) in split_meta.iter().enumerate() {
        let Some((hot_end, cold_start)) = *meta else { continue };
        let fid = base.order[k];
        let i = fid as usize;
        let nf = m.native_fns[i].as_ref().unwrap();
        let cold_len = (nf.bytes.len() as u32) - cold_start;
        align_if_needed(cold_len, &mut acc)?;
        let cold_off = acc;
        acc = acc.checked_add(cold_len).ok_or("x86_64 split cold tail size exceeds 4 GiB")?;
        let st_idx = split_tails.len() as u32;
        split_tails.push(X64SplitTail { fid, hot_end, cold_start, cold_off, cold_len });
        fn_split_tail[i] = st_idx;
    }

    let cold_bytes = acc - cold_start_byte;

    // 5. Remap every ICF alias `i` to its canonical function's new offset.
    for i in 0..n_funcs {
        if fn_byte_off[i] == u32::MAX && base.fn_byte_off[i] != u32::MAX {
            if let Some(&canon) = old_off_to_canon.get(&base.fn_byte_off[i]) {
                fn_byte_off[i] = fn_byte_off[canon as usize];
            }
        }
    }

    let reloc_func_off: Vec<u32> = fn_byte_off.iter().map(|&o| if o == u32::MAX { 0 } else { o }).collect();
    let entry_off = fn_byte_off.get(m.entry_func as usize).copied().filter(|&o| o != u32::MAX).unwrap_or(0);

    Ok(Some(X64SplitElfLayout {
        order: base.order.clone(),
        fn_byte_off,
        fn_byte_len,
        reloc_func_off,
        op_byte_off,
        align_pads,
        split_tails,
        fn_split_tail,
        hot_bytes,
        cold_start_byte,
        cold_bytes,
        total_bytes: acc,
        entry_off,
        live_ids: base.live_ids.clone(),
    }))
}

#[inline]
fn x64_reloc_off(r: NativeReloc) -> Option<u32> {
    match r {
        NativeReloc::X64Rel32Func { off, .. }
        | NativeReloc::X64GotRel32Ext { off, .. }
        | NativeReloc::X64Rel32Rodata { off, .. }
        | NativeReloc::X64Rel32Data { off, .. }
        | NativeReloc::X64Rel32JumpTable { off, .. }
        | NativeReloc::X64TlsLocalExec { off, .. }
        | NativeReloc::X64TlsDescGot { off, .. }
        | NativeReloc::X64TlvDesc { off, .. } => Some(off),
        _ => None,
    }
}

#[inline]
fn push_uleb(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if v == 0 {
            break;
        }
    }
}

fn build_x64_lsda_bytes(bytes_len: u32, call_sites: &[NativeCallSite]) -> Vec<u8> {
    let fn_bytes = bytes_len as u64;
    let owned;
    let sorted: &[NativeCallSite] = if call_sites.is_sorted_by_key(|c| c.call_word) {
        call_sites
    } else {
        let mut v = call_sites.to_vec();
        v.sort_unstable_by_key(|c| c.call_word);
        owned = v;
        &owned
    };
    let any_catch = sorted.iter().any(|c| c.is_catch);

    let mut cs_buf = Vec::with_capacity(sorted.len() * 12 + 16);
    let mut cur = 0u64;
    for &cs in sorted {
        let start = cs.call_word as u64;
        if start > cur {
            push_uleb(&mut cs_buf, cur);
            push_uleb(&mut cs_buf, start - cur);
            push_uleb(&mut cs_buf, 0);
            cs_buf.push(0);
            cur = start;
        }
        let end = (start + 1).min(fn_bytes);
        if end > cur {
            push_uleb(&mut cs_buf, cur);
            push_uleb(&mut cs_buf, end - cur);
            push_uleb(&mut cs_buf, cs.lpad_word as u64);
            cs_buf.push(u8::from(cs.is_catch));
            cur = end;
        }
    }
    if cur < fn_bytes {
        push_uleb(&mut cs_buf, cur);
        push_uleb(&mut cs_buf, fn_bytes - cur);
        push_uleb(&mut cs_buf, 0);
        cs_buf.push(0);
    }

    let mut out = Vec::with_capacity(cs_buf.len() + 8);
    out.extend_from_slice(&[0xFF, 0xFF, 0x01]);
    push_uleb(&mut out, cs_buf.len() as u64);
    out.extend_from_slice(&cs_buf);
    if any_catch {
        out.extend_from_slice(&[0x01, 0x00]);
    }
    out
}

fn build_x64_stencil_lsda(
    m: &ModuleBuf,
    op_byte_off: &[u32],
    s: usize,
    e: usize,
    fn_start_b: u32,
    fn_bytes: u32,
) -> Result<Option<Vec<u8>>, String> {
    let ops = m.ops();
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];
    if !ops[s..e].iter().any(|op| matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && (op.b & !LPAD_CATCH) != 0) {
        return Ok(None);
    }
    let mut sites: Vec<(u32, u32)> = Vec::new();
    for idx in s..e {
        let op = &ops[idx];
        if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && sites.last().is_none_or(|x| x.1 != op.b) {
            sites.push((op_byte_off[idx].saturating_sub(fn_start_b), op.b));
        }
    }
    let fn_len = fn_bytes as u64;
    let any_catch = sites.iter().any(|x| (x.1 & LPAD_CATCH) != 0);
    let mut cs_buf = Vec::new();
    for (k, &(b_start_u32, v)) in sites.iter().enumerate() {
        let b_start = b_start_u32 as u64;
        let b_end = sites.get(k + 1).map_or(fn_len, |next| next.0 as u64);
        let pad = v & !LPAD_CATCH;
        let lp_bytes = if pad != 0 {
            let bop = *blocks
                .get(pad as usize - 1)
                .ok_or_else(|| format!("x86_64 split stencil landing pad block {pad} OOB"))? as usize;
            if bop < s || bop >= e {
                return Err(format!("x86_64 split stencil landing pad block {pad} outside function"));
            }
            op_byte_off[bop].saturating_sub(fn_start_b) as u64
        } else {
            0
        };
        push_uleb(&mut cs_buf, b_start);
        push_uleb(&mut cs_buf, b_end.saturating_sub(b_start));
        push_uleb(&mut cs_buf, lp_bytes);
        cs_buf.push(u8::from(pad != 0 && (v & LPAD_CATCH) != 0));
    }
    let mut out = Vec::with_capacity(cs_buf.len() + 8);
    out.extend_from_slice(&[0xFF, 0xFF, 0x01]);
    push_uleb(&mut out, cs_buf.len() as u64);
    out.extend_from_slice(&cs_buf);
    if any_catch {
        out.extend_from_slice(&[0x01, 0x00]);
    }
    Ok(Some(out))
}

/// Builds strictly PC-sorted `(byte_off, byte_len, cfi, lsda_off, fid)` entries + `.gcc_except_table`
/// for a split x86_64 ELF layout (hot & whole-cold functions first, then split `.cold` tails with `cold_tail_bit`).
pub(super) fn build_x64_split_eh_tables(
    m: &ModuleBuf,
    fr: Option<&Funcs>,
    layout: &X64SplitElfLayout,
    cold_tail_bit: u32,
    mut visit: impl FnMut(Result<&NativeFn, &[Op]>),
) -> Result<(Vec<(u64, u64, Vec<u8>, u32, u32)>, Vec<u8>), String> {
    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let has_pers = m.personality.is_some();
    let mut table: Vec<u8> = Vec::new();
    let mut dedup: FxMap<Vec<u8>, u32> = FxMap::default();
    let mut push_lsda = |lsda_opt: Option<Vec<u8>>| -> u32 {
        let Some(bytes) = lsda_opt else { return u32::MAX };
        if m.compact_eh {
            if let Some(&at) = dedup.get(&bytes) {
                return at;
            }
            let at = table.len() as u32;
            table.extend_from_slice(&bytes);
            dedup.insert(bytes, at);
            at
        } else {
            let at = table.len() as u32;
            table.extend_from_slice(&bytes);
            at
        }
    };

    let mut native_eh: Vec<(u64, u64, Vec<u8>, u32, u32)> =
        Vec::with_capacity(layout.order.len() + layout.split_tails.len());
    let mut hot_cs: Vec<NativeCallSite> = Vec::new();

    for &fid in &layout.order {
        let i = fid as usize;
        let off = layout.fn_byte_off[i];
        let len = layout.fn_byte_len[i];
        if len == 0 {
            continue;
        }
        let (cfi, lsda_opt) = if let Some(Some(nf)) = m.native_fns.get(i) {
            visit(Ok(nf));
            let st_idx = layout.fn_split_tail[i];
            let lsda = if has_pers && !nf.call_sites.is_empty() {
                if st_idx != u32::MAX {
                    let st = layout.split_tails[st_idx as usize];
                    hot_cs.clear();
                    for &cs in &nf.call_sites {
                        if cs.call_word < st.hot_end {
                            let mapped_lpad = if cs.lpad_word >= st.cold_start {
                                (st.cold_off - off) + (cs.lpad_word - st.cold_start)
                            } else {
                                cs.lpad_word
                            };
                            hot_cs.push(NativeCallSite {
                                call_word: cs.call_word,
                                lpad_word: mapped_lpad,
                                is_catch: cs.is_catch,
                            });
                        }
                    }
                    (!hot_cs.is_empty()).then(|| build_x64_lsda_bytes(len, &hot_cs))
                } else {
                    Some(build_x64_lsda_bytes(len, &nf.call_sites))
                }
            } else {
                None
            };
            (x86_cfi_for_native(nf.unwind), lsda)
        } else if m.n_ops > 0
            && let Some((s, e)) = stencil_op_range(ffo, ops, m.n_ops, fr, i)
        {
            visit(Err(&ops[s..e]));
            let lsda = if has_pers {
                build_x64_stencil_lsda(m, &layout.op_byte_off, s, e, off, len)?
            } else {
                None
            };
            (crate::x86::macho_x86::x86_cfi_for_prologue(ops[s]).to_vec(), lsda)
        } else {
            continue;
        };
        let lsda_off = push_lsda(lsda_opt);
        native_eh.push((off as u64, len as u64, cfi, lsda_off, fid));
    }

    // Append FDE + LSDA entries for split x86_64 cold tails (strictly sorted in `.text.cold` after `layout.order`!).
    let mut cold_cs: Vec<NativeCallSite> = Vec::new();
    for st in &layout.split_tails {
        let Some(Some(nf)) = m.native_fns.get(st.fid as usize) else {
            continue;
        };
        cold_cs.clear();
        if has_pers {
            for &cs in &nf.call_sites {
                if cs.call_word >= st.cold_start && cs.lpad_word >= st.cold_start {
                    cold_cs.push(NativeCallSite {
                        call_word: cs.call_word - st.cold_start,
                        lpad_word: cs.lpad_word - st.cold_start,
                        is_catch: cs.is_catch,
                    });
                }
            }
        }
        let lsda_opt = (!cold_cs.is_empty()).then(|| build_x64_lsda_bytes(st.cold_len, &cold_cs));
        let lsda_off = push_lsda(lsda_opt);
        native_eh.push((
            st.cold_off as u64,
            st.cold_len as u64,
            x86_cfi_for_native(nf.unwind),
            lsda_off,
            st.fid | cold_tail_bit,
        ));
    }

    Ok((native_eh, table))
}

#[inline]
fn patch_x64_rel32(out: &mut [u8], off: u32, target: u64, fn_vaddr: u64) -> Result<(), String> {
    let at = off as usize;
    if at + 4 > out.len() {
        return Err(format!("x86_64 NativeReloc disp32 offset {at} OOB (len {})", out.len()));
    }
    let pc_next = fn_vaddr + at as u64 + 4;
    let diff = (target as i64).wrapping_sub(pc_next as i64);
    if !((i32::MIN as i64)..=(i32::MAX as i64)).contains(&diff) {
        return Err(format!("x86_64 NativeReloc rel32 out of ±2 GiB range (pc_next={pc_next:#x}, target={target:#x})"));
    }
    out[at..at + 4].copy_from_slice(&(diff as i32).to_le_bytes());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_one_x64_reloc(
    r: NativeReloc,
    byte_shift: u32,
    fn_vaddr: u64,
    fn_byte_off: &[u32],
    text_vm: u64,
    rodata_vm: u64,
    got_vm: u64,
    data_vm: u64,
    tvars_vm: u64,
    tls_tpoffs: &[u32],
    tlsdesc_slot_of: &[Option<usize>],
    dst: &mut [u8],
) -> Result<(), String> {
    match r {
        NativeReloc::X64Rel32Func { off, func, .. } => {
            let co = fn_byte_off
                .get(func as usize)
                .copied()
                .filter(|&o| o != u32::MAX)
                .ok_or_else(|| format!("X64Rel32Func references dead/unknown func {func}"))?;
            patch_x64_rel32(dst, off - byte_shift, text_vm + co as u64, fn_vaddr)
        }
        NativeReloc::X64GotRel32Ext { off, import, .. } => {
            patch_x64_rel32(dst, off - byte_shift, got_vm + 8 * import as u64, fn_vaddr)
        }
        NativeReloc::X64Rel32Rodata { off, ro_off } | NativeReloc::X64Rel32JumpTable { off, jmptab: ro_off } => {
            patch_x64_rel32(dst, off - byte_shift, rodata_vm + ro_off as u64, fn_vaddr)
        }
        NativeReloc::X64Rel32Data { off, data_off } => {
            patch_x64_rel32(dst, off - byte_shift, data_vm + data_off as u64, fn_vaddr)
        }
        NativeReloc::X64TlsLocalExec { off, tlv } => {
            let at = (off - byte_shift) as usize;
            if at + 4 > dst.len() {
                Err(format!("X64TlsLocalExec offset {at} OOB (len {})", dst.len()))
            } else if let Some(&tp) = tls_tpoffs.get(tlv as usize) {
                let neg_tp = (tp as i32).wrapping_neg();
                dst[at..at + 4].copy_from_slice(&neg_tp.to_le_bytes());
                Ok(())
            } else {
                Err(format!("X64TlsLocalExec tlv {tlv} OOB"))
            }
        }
        NativeReloc::X64TlsDescGot { off, tlv } => {
            if let Some(Some(slot)) = tlsdesc_slot_of.get(tlv as usize).copied() {
                patch_x64_rel32(dst, off - byte_shift, got_vm + 8 * slot as u64, fn_vaddr)
            } else {
                Err(format!("X64TlsDescGot tlv {tlv} has no GOT descriptor"))
            }
        }
        NativeReloc::X64TlvDesc { off, tlv } => {
            patch_x64_rel32(dst, off - byte_shift, tvars_vm + TLV_DESC_BYTES * tlv as u64, fn_vaddr)
        }
        other => Err(format!("unsupported non-x86_64 NativeReloc {other:?} in x86_64 split linker")),
    }
}

/// Emits all hot & cold x86_64 functions + split `.text.cold` basic-block tails in parallel into `out_text`,
/// patching cross-boundary `rel32` branches and shifting cold-tail relocations.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_x64_split_bytes(
    pool: &concorde_cpu::Pool,
    m: &ModuleBuf,
    fr: Option<&Funcs>,
    layout: &X64SplitElfLayout,
    l: &[u64; N_LAYOUT],
    tls_tpoffs: &[u32],
    tlsdesc_slot_of: &[Option<usize>],
    out_text: &mut [u8],
) -> Result<(), CompileError> {
    let text_vm = l[LF_TEXT_VM as usize];
    let rodata_vm = l[LF_RODATA_VM as usize];
    let got_vm = l[LF_GOT_VM as usize];
    let data_vm = l[LF_DATA_VM as usize];
    let tvars_vm = data_vm + l[LF_TVARS_REL as usize];
    let ops = m.ops();
    let n_ops = m.n_ops;
    let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
    let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
    let native_fns = &m.native_fns;
    let tab = crate::x86::table::X86Tables::global();
    let out_base = out_text.as_mut_ptr() as usize;
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let bad_ops: std::sync::Mutex<Vec<(u32, &'static str)>> = std::sync::Mutex::new(Vec::new());

    par_chunks(pool, layout.order.len(), 64, &|lo, hi| {
        let ctx = crate::x86::emit::X86EmitCtx {
            t: tab,
            op_byte_off: &layout.op_byte_off,
            block_first,
            func_first,
            layout: l,
            func_byte_off: Some(&layout.reloc_func_off),
        };
        for &fid in &layout.order[lo..hi] {
            let i = fid as usize;
            let b0 = layout.fn_byte_off[i] as usize;
            let nb = layout.fn_byte_len[i] as usize;
            if nb == 0 {
                continue;
            }
            let fn_vaddr = text_vm + b0 as u64;
            // SAFETY: every function in `layout.order` owns a disjoint slice `[b0..b0 + nb)` of `out_text`.
            let dst = unsafe { std::slice::from_raw_parts_mut((out_base as *mut u8).add(b0), nb) };
            if let Some(Some(nf)) = native_fns.get(i) {
                let st_idx = layout.fn_split_tail[i];
                let res: Result<(), String> = if st_idx != u32::MAX {
                    let st = layout.split_tails[st_idx as usize];
                    let hot_end = st.hot_end as usize;
                    let cold_start = st.cold_start as usize;
                    let cold_off = st.cold_off as usize;
                    let cold_len = st.cold_len as usize;
                    let cold_vaddr = text_vm + cold_off as u64;
                    // SAFETY: each split cold tail owns a disjoint slice `[cold_off..cold_off + cold_len)` in `.text.cold`.
                    let dst_cold =
                        unsafe { std::slice::from_raw_parts_mut((out_base as *mut u8).add(cold_off), cold_len) };

                    dst.copy_from_slice(&nf.bytes[..hot_end]);
                    dst_cold.copy_from_slice(&nf.bytes[cold_start..cold_start + cold_len]);

                    // Patch every cross-boundary `rel32` branch recorded in the split header.
                    let delta = (cold_off as i64 - b0 as i64) - (cold_start as i64);
                    let mut patch_res = Ok(());
                    for chunk in nf.bytes[hot_end + 20..cold_start].chunks_exact(4) {
                        let d = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                        if d + 4 <= hot_end {
                            let orig_rel = i32::from_le_bytes(dst[d..d + 4].try_into().unwrap()) as i64;
                            let new_rel = orig_rel + delta;
                            match i32::try_from(new_rel) {
                                Ok(v) => dst[d..d + 4].copy_from_slice(&v.to_le_bytes()),
                                Err(_) => {
                                    patch_res = Err(format!("split hot->cold rel32 out of range: {new_rel}"));
                                    break;
                                }
                            }
                        } else if d >= cold_start {
                            let cd = d - cold_start;
                            let orig_rel = i32::from_le_bytes(dst_cold[cd..cd + 4].try_into().unwrap()) as i64;
                            let new_rel = orig_rel - delta;
                            match i32::try_from(new_rel) {
                                Ok(v) => dst_cold[cd..cd + 4].copy_from_slice(&v.to_le_bytes()),
                                Err(_) => {
                                    patch_res = Err(format!("split cold->hot rel32 out of range: {new_rel}"));
                                    break;
                                }
                            }
                        }
                    }
                    if patch_res.is_ok() {
                        for &r in &nf.relocs {
                            let Some(off) = x64_reloc_off(r) else {
                                patch_res = Err(format!("non-x86_64 reloc {r:?} in split x64 fn"));
                                break;
                            };
                            let rr = if (off as usize) + 4 <= hot_end {
                                apply_one_x64_reloc(
                                    r,
                                    0,
                                    fn_vaddr,
                                    &layout.fn_byte_off,
                                    text_vm,
                                    rodata_vm,
                                    got_vm,
                                    data_vm,
                                    tvars_vm,
                                    tls_tpoffs,
                                    tlsdesc_slot_of,
                                    dst,
                                )
                            } else {
                                apply_one_x64_reloc(
                                    r,
                                    st.cold_start,
                                    cold_vaddr,
                                    &layout.fn_byte_off,
                                    text_vm,
                                    rodata_vm,
                                    got_vm,
                                    data_vm,
                                    tvars_vm,
                                    tls_tpoffs,
                                    tlsdesc_slot_of,
                                    dst_cold,
                                )
                            };
                            if let Err(e) = rr {
                                patch_res = Err(e);
                                break;
                            }
                        }
                    }
                    patch_res
                } else {
                    dst.copy_from_slice(&nf.bytes);
                    let mut patch_res = Ok(());
                    for &r in &nf.relocs {
                        if let Err(e) = apply_one_x64_reloc(
                            r,
                            0,
                            fn_vaddr,
                            &layout.fn_byte_off,
                            text_vm,
                            rodata_vm,
                            got_vm,
                            data_vm,
                            tvars_vm,
                            tls_tpoffs,
                            tlsdesc_slot_of,
                            dst,
                        ) {
                            patch_res = Err(e);
                            break;
                        }
                    }
                    patch_res
                };
                if let Err(e) = res {
                    let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                    if g.is_none() {
                        *g = Some(format!("func {fid}: {e}"));
                    }
                    return;
                }
            } else if let Some((s, e)) = stencil_op_range(func_first, ops, n_ops, fr, i) {
                for idx in s..e {
                    let op = &ops[idx];
                    let sz = crate::x86::emit::measure_op(tab, op) as usize;
                    let op_b = layout.op_byte_off[idx] as usize - b0;
                    let pc = fn_vaddr + op_b as u64;
                    let st = crate::x86::emit::emit_op(&ctx, op, &mut dst[op_b..op_b + sz], pc);
                    let why = if st.bad_id {
                        "references a function, block, or import that does not exist"
                    } else if st.no_stencil {
                        "has no stencil for this target"
                    } else if st.bad {
                        "target out of branch range"
                    } else {
                        continue;
                    };
                    bad_ops.lock().unwrap_or_else(|e| e.into_inner()).push((idx as u32, why));
                }
            }
        }
    });

    if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(CompileError::Other(e));
    }
    let mut bad = bad_ops.into_inner().unwrap_or_else(|e| e.into_inner());
    if !bad.is_empty() {
        bad.sort_unstable();
        return Err(CompileError::Ops(bad));
    }

    for &(b0, pad) in &layout.align_pads {
        let s = b0 as usize;
        out_text[s..s + pad as usize].fill(0x90);
    }
    if layout.cold_bytes > 0 && layout.cold_start_byte > layout.hot_bytes {
        out_text[layout.hot_bytes as usize..layout.cold_start_byte as usize].fill(0x90);
    }
    Ok(())
}
