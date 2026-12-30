//! Pass D1.5: Oversized (`>= 1 KiB`) clean scalar stack-frame compaction via exact CFG cross-BB bitset liveness
//! and per-BB linear scan, plus zero-allocation outgoing-arg trimming for smaller frames.

use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;

use super::classify::{classify_slots, is_slotless_op, op_accesses, reach, slot_mut, slot_of, target_block_of, tsz};
use super::{MAX_SLOT_TABLE, Scratch};

/// Metadata for one live clean scalar slot during Pass D1.5 frame compaction.
#[derive(Clone, Copy)]
struct SlotInfo {
    orig_off: u32,
    sz: u8,
    first_bb: u32,
    multi_bb: bool,
    first_op: u32,
    last_op: u32,
    read_before_write: bool,
    has_write: bool,
    cross_id: u32,
    new_off: u32,
}

/// Reusable per-worker scratch buffers for `compact_clean_scalar_slots` (zero per-function heap allocations).
#[derive(Default)]
pub(super) struct CompactScratch {
    bb_starts: Vec<usize>,
    bb_of: Vec<u32>,
    succs: Vec<[u32; 2]>,
    orig_pinned: Vec<u64>,
    pinned: Vec<u64>,
    occ: Vec<u64>,
    clusters: Vec<(usize, usize, u32)>,
    slot_id: Vec<u32>,
    slots: Vec<SlotInfo>,
    cross_slots: Vec<usize>,
    local_head: Vec<u32>,
    local_next: Vec<u32>,
    local_tmp: Vec<usize>,
    bb_live: Vec<u64>,
    use_s: Vec<u64>,
    def_s: Vec<u64>,
    touch_s: Vec<u64>,
    live_in: Vec<u64>,
    live_out: Vec<u64>,
    cross_bb_bits: Vec<u64>,
    bb_span: Vec<(usize, usize)>,
    order: Vec<usize>,
    placed: Vec<(usize, usize, u64, usize, usize)>,
    active: Vec<(u32, usize, u64)>,
    slot_remap: Vec<u32>,
}

/// Exact outgoing stack-argument reservation (multiple of 16 B) actually written by `OP_ARGSTK`, or `None` if `body`
/// contains raw machine ops (`OP_INSN` / `OP_RAW_A64`) that prevent frame sliding.
#[inline]
fn used_out_args_checked(body: &[Op]) -> Option<usize> {
    let mut out = 0usize;
    for op in body {
        match op.code {
            OP_INSN | OP_RAW_A64 => return None,
            OP_ARGSTK => {
                let sz = if (op.flags & 7) == 1 { tsz(op.ty) as usize } else { (tsz(op.ty) as usize).max(8) };
                let end = (op.b as usize).saturating_add(sz);
                if end > out {
                    out = end;
                }
            }
            _ => {}
        }
    }
    Some(out.next_multiple_of(16))
}

/// Zero-allocation O(n_ops) pass for sub-compaction frames: reclaims unused outgoing stack-argument space
/// (`[used_out_args, min_slot)`) by sliding every frame slot, `OP_FRAMEADDR`, and `OP_COPYN` down by an exact
/// multiple of `far_align.max(16)`, shrinking `OP_PROLOGUE.a` by up to `192 B` (ARM64) / `256 B` (x86_64) per frame
/// and shifting `sc.slots`/`sc.clean_heads` in-place without re-running `classify_slots`.
pub(super) fn trim_unused_out_args(
    sc: &mut Scratch,
    ops: &mut [Op],
    new_len: usize,
    max_off: usize,
    far_align: u32,
) -> usize {
    let orig_frame = ops[0].a as usize;
    if orig_frame == 0 || orig_frame > MAX_SLOT_TABLE {
        return max_off;
    }
    let step = (far_align as usize).max(16);
    debug_assert!(step.is_power_of_two());
    let mut out_raw = 0usize;
    let mut min_slot = usize::MAX;
    for op in &ops[1..new_len] {
        match op.code {
            OP_INSN | OP_RAW_A64 => return max_off,
            c if is_slotless_op(c) => continue,
            OP_ARGSTK => {
                let sz = if (op.flags & 7) == 1 { tsz(op.ty) as usize } else { (tsz(op.ty) as usize).max(8) };
                out_raw = out_raw.max((op.b as usize).saturating_add(sz));
            }
            OP_FRAMEADDR => {
                min_slot = min_slot.min(op.a as usize);
            }
            OP_COPYN => {
                min_slot = min_slot.min(op.d as usize).min(op.a as usize);
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            min_slot = min_slot.min(slot_of(op, a.field) as usize);
        }
    }
    let out_args = out_raw.next_multiple_of(16);
    let (new_frame, delta) = if min_slot == usize::MAX {
        if out_args >= orig_frame {
            return max_off;
        }
        (out_args, 0usize)
    } else {
        if min_slot < out_args {
            return max_off;
        }
        let d = (min_slot - out_args) & !(step - 1);
        if d == 0 || d > orig_frame {
            return max_off;
        }
        (orig_frame - d, d)
    };
    ops[0].a = new_frame as u32;
    ops[0].b = 0;
    ops[0].flags = if (new_frame as u64) >= concorde_codegen::builder::PROBE_MIN { 1 } else { 0 };
    if min_slot == usize::MAX {
        sc.clean_heads.clear();
        return 0;
    }
    if delta == 0 {
        return max_off;
    }
    let d32 = delta as u32;
    for op in &mut ops[1..new_len] {
        if is_slotless_op(op.code) {
            continue;
        }
        match op.code {
            OP_FRAMEADDR => op.a -= d32,
            OP_COPYN => {
                op.d -= d32;
                op.a -= d32;
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            *slot_mut(op, a.field) -= d32;
        }
    }
    let new_max = max_off.saturating_sub(delta);
    if delta < max_off {
        sc.slots.copy_within(delta..max_off, 0);
    }
    for sm in &mut sc.slots[new_max..max_off] {
        sm.epoch = 0;
    }
    sc.clean_heads.retain_mut(|s| {
        if *s >= d32 {
            *s -= d32;
            true
        } else {
            false
        }
    });
    new_max
}

/// Compacts clean non-aliased scalar slots (`1, 2, 4, 8` B) on frames `>= 1024 B` via exact CFG cross-BB
/// bitset liveness + intra-BB linear scan. Keeps `Base::Fr` `OP_FRAMEADDR`/`OP_COPYN`/poisoned ranges pinned at their
/// original offsets (packed down toward `used_out_args`), and when `far_base > 0` slides the contiguous `Base::Far`
/// block `[far_base, orig_frame)` down onto the compacted scalar top (updating `OP_FRAMEADDR.a >= far_base`).
/// Re-runs Pass A slot classification + `reads`/`writes` when the frame shrinks and returns the updated `max_off`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compact_clean_scalar_slots(
    sc: &mut Scratch,
    ops: &mut [Op],
    new_len: usize,
    block_first_ops: &[u32],
    fn_start: usize,
    max_off: usize,
    far_base: u32,
    far_align: u32,
) -> usize {
    let mut cs = std::mem::take(&mut sc.compact);
    let res = compact_clean_scalar_slots_inner(
        sc,
        &mut cs,
        ops,
        new_len,
        block_first_ops,
        fn_start,
        max_off,
        far_base,
        far_align,
    );
    sc.compact = cs;
    res
}

#[allow(clippy::too_many_arguments)]
fn compact_clean_scalar_slots_inner(
    sc: &mut Scratch,
    cs: &mut CompactScratch,
    ops: &mut [Op],
    new_len: usize,
    block_first_ops: &[u32],
    fn_start: usize,
    max_off: usize,
    far_base: u32,
    far_align: u32,
) -> usize {
    let orig_frame = ops[0].a as usize;
    let has_far = far_base > 0;
    let scalar_lim = if has_far { far_base as usize } else { orig_frame };
    if orig_frame > MAX_SLOT_TABLE || (has_far && scalar_lim >= orig_frame) {
        return max_off;
    }
    let Some(out_args) = used_out_args_checked(&ops[1..new_len]) else {
        return max_off;
    };
    if orig_frame <= out_args || scalar_lim <= out_args {
        return max_off;
    }

    // 1. Partition `ops[1..new_len]` into basic blocks and build exact CFG successors (at most 2 per BB).
    cs.bb_starts.clear();
    cs.bb_of.clear();
    cs.bb_of.resize(new_len, 0);
    for i in 1..new_len {
        if i == 1 || sc.is_head[i] {
            cs.bb_starts.push(i);
        }
        cs.bb_of[i] = (cs.bb_starts.len() - 1) as u32;
    }
    let n_bb = cs.bb_starts.len();
    if n_bb == 0 {
        return max_off;
    }
    let resolve_blk = |bid: u32| -> Option<Option<u32>> {
        let r = sc.resolve_block_op(bid, block_first_ops)? as usize;
        if r < fn_start || r > fn_start + new_len {
            return None;
        }
        let rel = r - fn_start;
        if rel == new_len {
            Some(None)
        } else if rel >= 1 {
            Some(Some(cs.bb_of[rel]))
        } else {
            None
        }
    };
    cs.succs.clear();
    cs.succs.resize(n_bb, [u32::MAX; 2]);
    for b in 0..n_bb {
        let hi = cs.bb_starts.get(b + 1).copied().unwrap_or(new_len);
        let last = ops[hi - 1];
        let mut n_s = 0usize;
        if !matches!(last.code, OP_BR | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND) && b + 1 < n_bb {
            cs.succs[b][0] = (b + 1) as u32;
            n_s = 1;
        }
        if let Some(bid) = target_block_of(&last) {
            let Some(res) = resolve_blk(bid) else {
                return max_off;
            };
            if let Some(tb) = res
                && (n_s == 0 || cs.succs[b][0] != tb)
            {
                cs.succs[b][n_s] = tb;
            }
        }
    }

    // 2. Build original aliased/poisoned byte occupancy in `[0, scalar_lim)` (`[0, out_args)`, `Base::Fr` `OP_FRAMEADDR`,
    //    `OP_COPYN`, poisoned), then rigidly compact maximal pinned clusters down toward `out_args` by exact multiples
    //    of 16 bytes (preserving all internal offsets, alignments <= 16, and direct reach).
    let n_byte_words = scalar_lim.div_ceil(64);
    cs.orig_pinned.clear();
    cs.orig_pinned.resize(n_byte_words, 0);
    let set_range = |bits: &mut [u64], lo: usize, hi: usize| {
        for k in lo..hi {
            bits[k >> 6] |= 1u64 << (k & 63);
        }
    };
    let is_set = |bits: &[u64], lo: usize, hi: usize| -> bool {
        (lo..hi).any(|k| (bits[k >> 6] & (1u64 << (k & 63))) != 0)
    };
    set_range(&mut cs.orig_pinned, 0, out_args);
    let ep = sc.epoch;
    for k in out_args..max_off.min(scalar_lim) {
        let sm = sc.slots[k];
        if sm.epoch == ep && sm.sz == 0xFF {
            cs.orig_pinned[k >> 6] |= 1u64 << (k & 63);
        }
    }
    for op in &ops[1..new_len] {
        if is_slotless_op(op.code) {
            continue;
        }
        match op.code {
            OP_FRAMEADDR => {
                let lo = op.a as usize;
                if has_far && lo >= scalar_lim {
                    if lo > orig_frame {
                        return max_off;
                    }
                } else {
                    if lo < out_args || lo >= scalar_lim {
                        return max_off;
                    }
                    let hi = lo.saturating_add(64).min(scalar_lim);
                    set_range(&mut cs.orig_pinned, lo, hi);
                }
            }
            OP_COPYN => {
                let n = op.b.max(1) as usize;
                for base in [op.d as usize, op.a as usize] {
                    let hi = base.saturating_add(n);
                    if base < out_args || hi > scalar_lim {
                        return max_off;
                    }
                    set_range(&mut cs.orig_pinned, base, hi);
                }
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let off = slot_of(op, a.field) as usize;
            let sz = a.size as usize;
            let hi = off.saturating_add(sz);
            if off < out_args || hi > scalar_lim {
                return max_off;
            }
            if sc.clean_size(off as u32, max_off) != sz as u8 {
                set_range(&mut cs.orig_pinned, off, hi);
            }
        }
    }
    // Extract maximal contiguous pinned clusters `(orig_lo, orig_hi, delta)` in `[out_args, scalar_lim)` and pack them
    // rigidly toward `out_args` preserving `mod 16` phase (`delta % 16 == 0`).
    cs.clusters.clear();
    cs.pinned.clear();
    cs.pinned.resize(n_byte_words, 0);
    set_range(&mut cs.pinned, 0, out_args);
    let mut cursor = out_args;
    let mut k = out_args;
    while k < scalar_lim {
        if (cs.orig_pinned[k >> 6] & (1u64 << (k & 63))) == 0 {
            if cs.orig_pinned[k >> 6] == 0 {
                k = ((k >> 6) + 1) << 6;
            } else {
                k += 1;
            }
            continue;
        }
        let lo = k;
        while k < scalar_lim && (cs.orig_pinned[k >> 6] & (1u64 << (k & 63))) != 0 {
            k += 1;
        }
        let hi = k;
        let phase = lo & 15;
        let base16 = cursor & !15;
        let target = if (cursor & 15) <= phase { base16 + phase } else { base16 + 16 + phase };
        let (new_lo, delta) = if target < lo { (target, (lo - target) as u32) } else { (lo, 0u32) };
        let new_hi = new_lo + (hi - lo);
        set_range(&mut cs.pinned, new_lo, new_hi);
        cs.clusters.push((lo, hi, delta));
        cursor = new_hi;
    }
    let max_pinned = cursor.max(out_args);

    // 3. Collect live clean scalar slots and classify intra-BB-local vs cross-BB.
    cs.slot_id.clear();
    cs.slot_id.resize(max_off, u32::MAX);
    cs.slots.clear();
    for i in 1..new_len {
        if is_slotless_op(ops[i].code) {
            continue;
        }
        let b = cs.bb_of[i];
        let (acc, n) = op_accesses(&ops[i]);
        // Inspect inputs before outputs so read-modify-write ops record `read_before_write = true`.
        for want_input in [true, false] {
            for a in &acc[..n] {
                if a.input != want_input {
                    continue;
                }
                let off = slot_of(&ops[i], a.field) as usize;
                let sz = a.size as usize;
                if off < out_args || off >= max_off || sc.clean_size(off as u32, max_off) != sz as u8 {
                    continue;
                }
                if is_set(&cs.orig_pinned, off, off + sz) {
                    continue;
                }
                let id = if cs.slot_id[off] != u32::MAX {
                    cs.slot_id[off] as usize
                } else {
                    let nid = cs.slots.len();
                    cs.slot_id[off] = nid as u32;
                    cs.slots.push(SlotInfo {
                        orig_off: off as u32,
                        sz: sz as u8,
                        first_bb: b,
                        multi_bb: false,
                        first_op: i as u32,
                        last_op: i as u32,
                        read_before_write: a.input,
                        has_write: !a.input,
                        cross_id: u32::MAX,
                        new_off: u32::MAX,
                    });
                    nid
                };
                let s = &mut cs.slots[id];
                if b != s.first_bb {
                    s.multi_bb = true;
                }
                s.last_op = i as u32;
                if !a.input {
                    s.has_write = true;
                }
            }
        }
    }

    cs.cross_slots.clear();
    let mut has_locals = false;
    cs.local_head.clear();
    cs.local_next.clear();
    let n_slots = cs.slots.len();
    for id in 0..n_slots {
        let s = &mut cs.slots[id];
        if !s.multi_bb && !s.read_before_write && s.has_write {
            if !has_locals {
                has_locals = true;
                cs.local_head.resize(n_bb, u32::MAX);
                cs.local_next.resize(n_slots, u32::MAX);
            }
            let b = s.first_bb as usize;
            cs.local_next[id] = cs.local_head[b];
            cs.local_head[b] = id as u32;
        } else {
            s.cross_id = cs.cross_slots.len() as u32;
            cs.cross_slots.push(id);
        }
    }

    // 4. Exact backward CFG bitset liveness on cross-BB slots only.
    let n_cross = cs.cross_slots.len();
    let cw = n_cross.div_ceil(64);
    let bb_words = n_bb * cw;
    cs.bb_live.clear();
    cs.bb_live.resize(bb_words, 0);
    if n_cross > 0 {
        cs.use_s.clear();
        cs.use_s.resize(bb_words, 0);
        cs.def_s.clear();
        cs.def_s.resize(bb_words, 0);
        cs.touch_s.clear();
        cs.touch_s.resize(bb_words, 0);
        for b in 0..n_bb {
            let lo = cs.bb_starts[b];
            let hi = cs.bb_starts.get(b + 1).copied().unwrap_or(new_len);
            let base = b * cw;
            for i in lo..hi {
                if is_slotless_op(ops[i].code) {
                    continue;
                }
                let (acc, n) = op_accesses(&ops[i]);
                for want_input in [true, false] {
                    for a in &acc[..n] {
                        if a.input != want_input {
                            continue;
                        }
                        let off = slot_of(&ops[i], a.field) as usize;
                        if off >= max_off || cs.slot_id[off] == u32::MAX {
                            continue;
                        }
                        let cid = cs.slots[cs.slot_id[off] as usize].cross_id;
                        if cid == u32::MAX {
                            continue;
                        }
                        let (w, bit) = ((cid as usize) >> 6, 1u64 << (cid & 63));
                        cs.touch_s[base + w] |= bit;
                        if a.input {
                            if (cs.def_s[base + w] & bit) == 0 {
                                cs.use_s[base + w] |= bit;
                            }
                        } else if (cs.use_s[base + w] & bit) == 0 {
                            cs.def_s[base + w] |= bit;
                        }
                    }
                }
            }
        }
        cs.live_in.clear();
        cs.live_in.resize(bb_words, 0);
        cs.live_out.clear();
        cs.live_out.resize(bb_words, 0);
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..n_bb).rev() {
                let base = b * cw;
                for &sb in &cs.succs[b] {
                    if sb == u32::MAX {
                        break;
                    }
                    let sbase = sb as usize * cw;
                    for w in 0..cw {
                        cs.live_out[base + w] |= cs.live_in[sbase + w];
                    }
                }
                for w in 0..cw {
                    let nin = cs.use_s[base + w] | (cs.live_out[base + w] & !cs.def_s[base + w]);
                    if nin != cs.live_in[base + w] {
                        cs.live_in[base + w] = nin;
                        changed = true;
                    }
                }
            }
        }
        for i in 0..bb_words {
            cs.bb_live[i] = cs.live_in[i] | cs.live_out[i] | cs.touch_s[i];
        }
    }

    let sz_mask = |sz: usize| if sz == 8 { 0xFFu64 } else { (1u64 << sz) - 1 };
    let find_free = |occ: &[u64], sz: usize| -> Option<usize> {
        let lim = scalar_lim.min(reach(sz as u32) as usize);
        let mask = sz_mask(sz);
        let mut off = out_args.next_multiple_of(sz);
        while off + sz <= lim {
            let w = occ[off >> 6];
            if w == u64::MAX {
                off = (((off >> 6) + 1) << 6).next_multiple_of(sz);
                continue;
            }
            if (w & (mask << (off & 63))) == 0 {
                return Some(off);
            }
            off += sz;
        }
        None
    };

    // 5. Assign cross-BB slots (size descending, then original offset) using per-BB interference bitsets.
    let mut highest_byte = max_pinned;
    if n_cross > 0 {
        let bw = n_bb.div_ceil(64);
        cs.cross_bb_bits.clear();
        cs.cross_bb_bits.resize(n_cross * bw, 0);
        for b in 0..n_bb {
            let base = b * cw;
            for w in 0..cw {
                let mut v = cs.bb_live[base + w];
                while v != 0 {
                    let tz = v.trailing_zeros() as usize;
                    let cid = (w << 6) + tz;
                    cs.cross_bb_bits[cid * bw + (b >> 6)] |= 1u64 << (b & 63);
                    v &= v - 1;
                }
            }
        }
        cs.bb_span.clear();
        cs.bb_span.resize(n_cross, (bw, 0));
        for cid in 0..n_cross {
            let bits = &cs.cross_bb_bits[cid * bw..(cid + 1) * bw];
            let mut lo = bw;
            let mut hi = 0;
            for (w, &v) in bits.iter().enumerate() {
                if v != 0 {
                    if lo == bw {
                        lo = w;
                    }
                    hi = w;
                }
            }
            cs.bb_span[cid] = (lo, hi);
        }
        cs.order.clear();
        cs.order.extend(0..n_cross);
        cs.order.sort_unstable_by(|&a, &b| {
            let (sa, sb) = (&cs.slots[cs.cross_slots[a]], &cs.slots[cs.cross_slots[b]]);
            sb.sz.cmp(&sa.sz).then_with(|| sa.orig_off.cmp(&sb.orig_off))
        });
        // `(pcid, word_idx, shifted_mask, first_bb_word, last_bb_word)` — skip any `pcid` whose bits are already
        // set in `occ` (`(occ[w] & m) == m`) without touching `cross_bb_bits[pcid]`, and only intersect non-zero spans.
        cs.placed.clear();
        cs.occ.clear();
        cs.occ.resize(n_byte_words, 0);
        for oi in 0..cs.order.len() {
            let cid = cs.order[oi];
            let occ_words = highest_byte.div_ceil(64).min(n_byte_words);
            cs.occ[..occ_words].copy_from_slice(&cs.pinned[..occ_words]);
            let (a_lo, a_hi) = cs.bb_span[cid];
            if a_lo <= a_hi {
                let a_bits = &cs.cross_bb_bits[cid * bw..(cid + 1) * bw];
                for &(pcid, pw, pm, b_lo, b_hi) in &cs.placed {
                    if (cs.occ[pw] & pm) == pm || a_hi < b_lo || b_hi < a_lo {
                        continue;
                    }
                    let lo = a_lo.max(b_lo);
                    let hi = a_hi.min(b_hi);
                    let b_bits = &cs.cross_bb_bits[pcid * bw..(pcid + 1) * bw];
                    if (lo..=hi).any(|w| (a_bits[w] & b_bits[w]) != 0) {
                        cs.occ[pw] |= pm;
                    }
                }
            }
            let sz = cs.slots[cs.cross_slots[cid]].sz as usize;
            let Some(off) = find_free(&cs.occ, sz) else {
                return max_off;
            };
            cs.slots[cs.cross_slots[cid]].new_off = off as u32;
            let new_hi = off + sz;
            if new_hi > highest_byte {
                let old_w = highest_byte.div_ceil(64).min(n_byte_words);
                let new_w = new_hi.div_ceil(64).min(n_byte_words);
                if new_w > old_w {
                    cs.occ[old_w..new_w].copy_from_slice(&cs.pinned[old_w..new_w]);
                }
                highest_byte = new_hi;
            }
            cs.placed.push((cid, off >> 6, sz_mask(sz) << (off & 63), a_lo, a_hi));
        }
    }

    // 6. Assign intra-BB local slots independently per BB via linear scan (incremental `occ` bitset updates).
    if has_locals {
        cs.occ.clear();
        cs.occ.resize(n_byte_words, 0);
        for b in 0..n_bb {
            let mut cur = cs.local_head[b];
            if cur == u32::MAX {
                continue;
            }
            cs.local_tmp.clear();
            while cur != u32::MAX {
                cs.local_tmp.push(cur as usize);
                cur = cs.local_next[cur as usize];
            }
            cs.occ.copy_from_slice(&cs.pinned);
            if n_cross > 0 {
                let base = b * cw;
                for w in 0..cw {
                    let mut v = cs.bb_live[base + w];
                    while v != 0 {
                        let tz = v.trailing_zeros() as usize;
                        let s = &cs.slots[cs.cross_slots[(w << 6) + tz]];
                        let o = s.new_off as usize;
                        cs.occ[o >> 6] |= sz_mask(s.sz as usize) << (o & 63);
                        v &= v - 1;
                    }
                }
            }
            cs.local_tmp.sort_unstable_by(|&a, &b| {
                let (sa, sb) = (&cs.slots[a], &cs.slots[b]);
                sa.first_op.cmp(&sb.first_op).then_with(|| sb.sz.cmp(&sa.sz)).then_with(|| sa.orig_off.cmp(&sb.orig_off))
            });
            cs.active.clear();
            for li in 0..cs.local_tmp.len() {
                let id = cs.local_tmp[li];
                let (first_op, last_op, sz) = (cs.slots[id].first_op, cs.slots[id].last_op, cs.slots[id].sz as usize);
                cs.active.retain(|&(end, aw, am)| {
                    if end >= first_op {
                        true
                    } else {
                        cs.occ[aw] &= !am;
                        false
                    }
                });
                let Some(off) = find_free(&cs.occ, sz) else {
                    return max_off;
                };
                cs.slots[id].new_off = off as u32;
                highest_byte = highest_byte.max(off + sz);
                let mask = sz_mask(sz) << (off & 63);
                cs.occ[off >> 6] |= mask;
                cs.active.push((last_op, off >> 6, mask));
            }
        }
    }

    let compacted_end = highest_byte.max(out_args);
    let (new_frame, far_delta) = if has_far {
        let new_far_base = compacted_end.next_multiple_of((far_align as usize).max(16));
        let far_len = orig_frame - scalar_lim;
        let nf = (new_far_base + far_len).next_multiple_of(16);
        if new_far_base > scalar_lim || nf >= orig_frame {
            return max_off;
        }
        (nf, (scalar_lim - new_far_base) as u32)
    } else {
        let nf = compacted_end.next_multiple_of(16);
        if nf >= orig_frame {
            return max_off;
        }
        (nf, 0u32)
    };

    // 7. Apply clean scalar remap, rigid pinned-cluster shifts, `Base::Far` slide, and shrink `OP_PROLOGUE`.
    let cluster_delta = |off: usize| -> u32 {
        let i = cs.clusters.partition_point(|&(lo, _, _)| lo <= off);
        if i > 0 {
            let (lo, hi, delta) = cs.clusters[i - 1];
            if off >= lo && off < hi {
                return delta;
            }
        }
        0
    };
    cs.slot_remap.clear();
    cs.slot_remap.resize(max_off, u32::MAX);
    for s in &cs.slots {
        if s.new_off != u32::MAX {
            cs.slot_remap[s.orig_off as usize] = s.new_off;
        }
    }
    for op in &mut ops[1..new_len] {
        if is_slotless_op(op.code) {
            continue;
        }
        match op.code {
            OP_FRAMEADDR => {
                let lo = op.a as usize;
                if has_far && lo >= scalar_lim {
                    op.a -= far_delta;
                } else {
                    op.a -= cluster_delta(lo);
                }
            }
            OP_COPYN => {
                op.d -= cluster_delta(op.d as usize);
                op.a -= cluster_delta(op.a as usize);
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let old = slot_of(op, a.field) as usize;
            if old < max_off && cs.slot_remap[old] != u32::MAX {
                *slot_mut(op, a.field) = cs.slot_remap[old];
            } else {
                let d = cluster_delta(old);
                if d != 0 {
                    *slot_mut(op, a.field) -= d;
                }
            }
        }
    }
    ops[0].a = new_frame as u32;
    ops[0].b = 0;
    ops[0].flags = if (new_frame as u64) >= concorde_codegen::builder::PROBE_MIN { 1 } else { 0 };

    // 8. Refresh Pass A slot classification + exact `reads`/`writes` on the compacted frame for Passes D2–G.
    sc.reset_epoch(0);
    classify_slots(sc, &ops[1..new_len])
}
