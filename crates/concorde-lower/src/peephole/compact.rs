//! Pass D1.5: Oversized (`>= 4 KiB`) clean scalar stack-frame compaction via exact CFG cross-BB bitset liveness
//! and per-BB linear scan.

use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;

use super::classify::{classify_slots, op_accesses, reach, slot_mut, slot_of, target_block_of};
use super::{MAX_SLOT_TABLE, Scratch};

/// Exact outgoing stack-argument reservation (multiple of 16 B) actually written by `OP_ARGSTK` in `body`.
#[inline]
fn used_out_args(body: &[Op]) -> usize {
    let mut out = 0usize;
    for op in body {
        if op.code == OP_ARGSTK {
            let sz = if (op.flags & 7) == 1 {
                crate::peephole::classify::tsz(op.ty) as usize
            } else {
                (crate::peephole::classify::tsz(op.ty) as usize).max(8)
            };
            let end = (op.b as usize).saturating_add(sz);
            if end > out {
                out = end;
            }
        }
    }
    out.next_multiple_of(16)
}

/// Zero-allocation O(n_ops) pass for sub-compaction frames: reclaims unused outgoing stack-argument space
/// (`[used_out_args, min_slot)`) by sliding every frame slot, `OP_FRAMEADDR`, and `OP_COPYN` down by an exact
/// multiple of `far_align.max(16)`, shrinking `OP_PROLOGUE.a` by up to `192 B` (ARM64) / `256 B` (x86_64) per frame.
pub(super) fn trim_unused_out_args(
    sc: &mut Scratch,
    ops: &mut [Op],
    new_len: usize,
    max_off: usize,
    far_align: u32,
) -> usize {
    let orig_frame = ops[0].a as usize;
    let body = &ops[1..new_len];
    if orig_frame == 0
        || orig_frame > MAX_SLOT_TABLE
        || body.iter().any(|o| matches!(o.code, OP_INSN | OP_RAW_A64))
    {
        return max_off;
    }
    let out_args = used_out_args(body);
    let step = (far_align as usize).max(16);
    debug_assert!(step.is_power_of_two());
    let mut min_slot = usize::MAX;
    for op in body {
        match op.code {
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
    if delta > 0 {
        let d32 = delta as u32;
        for op in &mut ops[1..new_len] {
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
    }
    ops[0].a = new_frame as u32;
    ops[0].b = 0;
    ops[0].flags = if (new_frame as u64) >= concorde_codegen::builder::PROBE_MIN { 1 } else { 0 };
    sc.reset_epoch(0);
    classify_slots(sc, &ops[1..new_len])
}

/// Compacts clean non-aliased scalar slots (`1, 2, 4, 8` B) on frames `>= 1024 B` via exact CFG cross-BB
/// bitset liveness + intra-BB linear scan. Keeps `Base::Fr` `OP_FRAMEADDR`/`OP_COPYN`/poisoned ranges pinned at their
/// original offsets (packed down toward `used_out_args`), and when `far_base > 0` slides the contiguous `Base::Far`
/// block `[far_base, orig_frame)` down onto the compacted scalar top (updating `OP_FRAMEADDR.a >= far_base`).
/// Re-runs Pass A slot classification + `reads`/`writes` when the frame shrinks and returns the updated `max_off`.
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
    let orig_frame = ops[0].a as usize;
    let out_args = used_out_args(&ops[1..new_len]);
    let has_far = far_base > 0;
    let scalar_lim = if has_far { far_base as usize } else { orig_frame };
    if orig_frame <= out_args
        || orig_frame > MAX_SLOT_TABLE
        || scalar_lim <= out_args
        || (has_far && scalar_lim >= orig_frame)
        || ops[1..new_len].iter().any(|o| matches!(o.code, OP_INSN | OP_RAW_A64))
    {
        return max_off;
    }

    // 1. Partition `ops[1..new_len]` into basic blocks and build exact CFG successors (including landing pads).
    let mut bb_starts: Vec<usize> = Vec::with_capacity(64);
    let mut bb_of = vec![0u32; new_len];
    for i in 1..new_len {
        if i == 1 || sc.is_head[i] {
            bb_starts.push(i);
        }
        bb_of[i] = (bb_starts.len() - 1) as u32;
    }
    let n_bb = bb_starts.len();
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
            Some(Some(bb_of[rel]))
        } else {
            None
        }
    };
    let mut succs: Vec<Vec<u32>> = vec![Vec::new(); n_bb];
    for b in 0..n_bb {
        let hi = bb_starts.get(b + 1).copied().unwrap_or(new_len);
        let last = ops[hi - 1];
        if !matches!(last.code, OP_BR | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND) && b + 1 < n_bb {
            succs[b].push((b + 1) as u32);
        }
        if let Some(bid) = target_block_of(&last) {
            let Some(res) = resolve_blk(bid) else {
                return max_off;
            };
            if let Some(tb) = res
                && !succs[b].contains(&tb)
            {
                succs[b].push(tb);
            }
        }
    }

    // 2. Build original aliased/poisoned byte occupancy in `[0, scalar_lim)` (`[0, out_args)`, `Base::Fr` `OP_FRAMEADDR`,
    //    `OP_COPYN`, poisoned), then rigidly compact maximal pinned clusters down toward `out_args` by exact multiples
    //    of 16 bytes (preserving all internal offsets, alignments <= 16, and direct reach).
    let n_byte_words = scalar_lim.div_ceil(64);
    let mut orig_pinned = vec![0u64; n_byte_words];
    let set_range = |bits: &mut [u64], lo: usize, hi: usize| {
        for k in lo..hi {
            bits[k >> 6] |= 1u64 << (k & 63);
        }
    };
    let is_set = |bits: &[u64], lo: usize, hi: usize| -> bool {
        (lo..hi).any(|k| (bits[k >> 6] & (1u64 << (k & 63))) != 0)
    };
    set_range(&mut orig_pinned, 0, out_args);
    let ep = sc.epoch;
    for k in out_args..max_off.min(scalar_lim) {
        let sm = sc.slots[k];
        if sm.epoch == ep && sm.sz == 0xFF {
            orig_pinned[k >> 6] |= 1u64 << (k & 63);
        }
    }
    for op in &ops[1..new_len] {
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
                    set_range(&mut orig_pinned, lo, hi);
                }
            }
            OP_COPYN => {
                let n = op.b.max(1) as usize;
                for base in [op.d as usize, op.a as usize] {
                    let hi = base.saturating_add(n);
                    if base < out_args || hi > scalar_lim {
                        return max_off;
                    }
                    set_range(&mut orig_pinned, base, hi);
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
                set_range(&mut orig_pinned, off, hi);
            }
        }
    }
    // Extract maximal contiguous pinned clusters `(orig_lo, orig_hi, delta)` in `[out_args, scalar_lim)` and pack them
    // rigidly toward `out_args` preserving `mod 16` phase (`delta % 16 == 0`).
    let mut clusters: Vec<(usize, usize, u32)> = Vec::new();
    let mut pinned = vec![0u64; n_byte_words];
    set_range(&mut pinned, 0, out_args);
    let mut cursor = out_args;
    let mut k = out_args;
    while k < scalar_lim {
        if (orig_pinned[k >> 6] & (1u64 << (k & 63))) == 0 {
            if orig_pinned[k >> 6] == 0 {
                k = ((k >> 6) + 1) << 6;
            } else {
                k += 1;
            }
            continue;
        }
        let lo = k;
        while k < scalar_lim && (orig_pinned[k >> 6] & (1u64 << (k & 63))) != 0 {
            k += 1;
        }
        let hi = k;
        let phase = lo & 15;
        let base16 = cursor & !15;
        let target = if (cursor & 15) <= phase { base16 + phase } else { base16 + 16 + phase };
        let (new_lo, delta) = if target < lo { (target, (lo - target) as u32) } else { (lo, 0u32) };
        let new_hi = new_lo + (hi - lo);
        set_range(&mut pinned, new_lo, new_hi);
        clusters.push((lo, hi, delta));
        cursor = new_hi;
    }
    let max_pinned = cursor.max(out_args);

    // 3. Collect live clean scalar slots and classify intra-BB-local vs cross-BB.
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
    let mut slot_id = vec![u32::MAX; max_off];
    let mut slots: Vec<SlotInfo> = Vec::with_capacity(256);
    for i in 1..new_len {
        let b = bb_of[i];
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
                if is_set(&orig_pinned, off, off + sz) {
                    continue;
                }
                let id = if slot_id[off] != u32::MAX {
                    slot_id[off] as usize
                } else {
                    let nid = slots.len();
                    slot_id[off] = nid as u32;
                    slots.push(SlotInfo {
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
                let s = &mut slots[id];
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

    let mut cross_slots: Vec<usize> = Vec::new();
    let mut local_by_bb: Vec<Vec<usize>> = Vec::new();
    for (id, s) in slots.iter_mut().enumerate() {
        if !s.multi_bb && !s.read_before_write && s.has_write {
            if local_by_bb.is_empty() {
                local_by_bb.resize_with(n_bb, Vec::new);
            }
            local_by_bb[s.first_bb as usize].push(id);
        } else {
            s.cross_id = cross_slots.len() as u32;
            cross_slots.push(id);
        }
    }

    // 4. Exact backward CFG bitset liveness on cross-BB slots only.
    let n_cross = cross_slots.len();
    let cw = n_cross.div_ceil(64);
    let mut bb_live = vec![0u64; n_bb * cw];
    if n_cross > 0 {
        let mut use_s = vec![0u64; n_bb * cw];
        let mut def_s = vec![0u64; n_bb * cw];
        let mut touch_s = vec![0u64; n_bb * cw];
        for b in 0..n_bb {
            let lo = bb_starts[b];
            let hi = bb_starts.get(b + 1).copied().unwrap_or(new_len);
            let base = b * cw;
            for i in lo..hi {
                let (acc, n) = op_accesses(&ops[i]);
                for want_input in [true, false] {
                    for a in &acc[..n] {
                        if a.input != want_input {
                            continue;
                        }
                        let off = slot_of(&ops[i], a.field) as usize;
                        if off >= max_off || slot_id[off] == u32::MAX {
                            continue;
                        }
                        let cid = slots[slot_id[off] as usize].cross_id;
                        if cid == u32::MAX {
                            continue;
                        }
                        let (w, bit) = ((cid as usize) >> 6, 1u64 << (cid & 63));
                        touch_s[base + w] |= bit;
                        if a.input {
                            if (def_s[base + w] & bit) == 0 {
                                use_s[base + w] |= bit;
                            }
                        } else if (use_s[base + w] & bit) == 0 {
                            def_s[base + w] |= bit;
                        }
                    }
                }
            }
        }
        let mut live_in = vec![0u64; n_bb * cw];
        let mut live_out = vec![0u64; n_bb * cw];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..n_bb).rev() {
                let base = b * cw;
                for &sb in &succs[b] {
                    let sbase = sb as usize * cw;
                    for w in 0..cw {
                        live_out[base + w] |= live_in[sbase + w];
                    }
                }
                for w in 0..cw {
                    let nin = use_s[base + w] | (live_out[base + w] & !def_s[base + w]);
                    if nin != live_in[base + w] {
                        live_in[base + w] = nin;
                        changed = true;
                    }
                }
            }
        }
        for i in 0..bb_live.len() {
            bb_live[i] = live_in[i] | live_out[i] | touch_s[i];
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
        let mut cross_bb_bits = vec![0u64; n_cross * bw];
        for b in 0..n_bb {
            let base = b * cw;
            for w in 0..cw {
                let mut v = bb_live[base + w];
                while v != 0 {
                    let tz = v.trailing_zeros() as usize;
                    let cid = (w << 6) + tz;
                    cross_bb_bits[cid * bw + (b >> 6)] |= 1u64 << (b & 63);
                    v &= v - 1;
                }
            }
        }
        let mut bb_span: Vec<(usize, usize)> = vec![(bw, 0); n_cross];
        for cid in 0..n_cross {
            let bits = &cross_bb_bits[cid * bw..(cid + 1) * bw];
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
            bb_span[cid] = (lo, hi);
        }
        let mut order: Vec<usize> = (0..n_cross).collect();
        order.sort_unstable_by(|&a, &b| {
            let (sa, sb) = (&slots[cross_slots[a]], &slots[cross_slots[b]]);
            sb.sz.cmp(&sa.sz).then_with(|| sa.orig_off.cmp(&sb.orig_off))
        });
        // `(pcid, word_idx, shifted_mask, first_bb_word, last_bb_word)` — skip any `pcid` whose bits are already
        // set in `occ` (`(occ[w] & m) == m`) without touching `cross_bb_bits[pcid]`, and only intersect non-zero spans.
        let mut placed: Vec<(usize, usize, u64, usize, usize)> = Vec::with_capacity(n_cross);
        let mut occ = vec![0u64; n_byte_words];
        for &cid in &order {
            let occ_words = highest_byte.div_ceil(64).min(n_byte_words);
            occ[..occ_words].copy_from_slice(&pinned[..occ_words]);
            let (a_lo, a_hi) = bb_span[cid];
            if a_lo <= a_hi {
                let a_bits = &cross_bb_bits[cid * bw..(cid + 1) * bw];
                for &(pcid, pw, pm, b_lo, b_hi) in &placed {
                    if (occ[pw] & pm) == pm || a_hi < b_lo || b_hi < a_lo {
                        continue;
                    }
                    let lo = a_lo.max(b_lo);
                    let hi = a_hi.min(b_hi);
                    let b_bits = &cross_bb_bits[pcid * bw..(pcid + 1) * bw];
                    if (lo..=hi).any(|w| (a_bits[w] & b_bits[w]) != 0) {
                        occ[pw] |= pm;
                    }
                }
            }
            let sz = slots[cross_slots[cid]].sz as usize;
            let Some(off) = find_free(&occ, sz) else {
                return max_off;
            };
            slots[cross_slots[cid]].new_off = off as u32;
            let new_hi = off + sz;
            if new_hi > highest_byte {
                let old_w = highest_byte.div_ceil(64).min(n_byte_words);
                let new_w = new_hi.div_ceil(64).min(n_byte_words);
                if new_w > old_w {
                    occ[old_w..new_w].copy_from_slice(&pinned[old_w..new_w]);
                }
                highest_byte = new_hi;
            }
            placed.push((cid, off >> 6, sz_mask(sz) << (off & 63), a_lo, a_hi));
        }
    }

    // 6. Assign intra-BB local slots independently per BB via linear scan (incremental `occ` bitset updates).
    if !local_by_bb.is_empty() {
        let mut occ = vec![0u64; n_byte_words];
        let mut active: Vec<(u32, usize, u64)> = Vec::new();
        for (b, locals) in local_by_bb.iter_mut().enumerate() {
            if locals.is_empty() {
                continue;
            }
            occ.copy_from_slice(&pinned);
            if n_cross > 0 {
                let base = b * cw;
                for w in 0..cw {
                    let mut v = bb_live[base + w];
                    while v != 0 {
                        let tz = v.trailing_zeros() as usize;
                        let s = &slots[cross_slots[(w << 6) + tz]];
                        let o = s.new_off as usize;
                        occ[o >> 6] |= sz_mask(s.sz as usize) << (o & 63);
                        v &= v - 1;
                    }
                }
            }
            locals.sort_unstable_by(|&a, &b| {
                let (sa, sb) = (&slots[a], &slots[b]);
                sa.first_op.cmp(&sb.first_op).then_with(|| sb.sz.cmp(&sa.sz)).then_with(|| sa.orig_off.cmp(&sb.orig_off))
            });
            active.clear();
            for &id in locals.iter() {
                let (first_op, last_op, sz) = (slots[id].first_op, slots[id].last_op, slots[id].sz as usize);
                active.retain(|&(end, aw, am)| {
                    if end >= first_op {
                        true
                    } else {
                        occ[aw] &= !am;
                        false
                    }
                });
                let Some(off) = find_free(&occ, sz) else {
                    return max_off;
                };
                slots[id].new_off = off as u32;
                highest_byte = highest_byte.max(off + sz);
                let mask = sz_mask(sz) << (off & 63);
                occ[off >> 6] |= mask;
                active.push((last_op, off >> 6, mask));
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
        let i = clusters.partition_point(|&(lo, _, _)| lo <= off);
        if i > 0 {
            let (lo, hi, delta) = clusters[i - 1];
            if off >= lo && off < hi {
                return delta;
            }
        }
        0
    };
    let mut slot_remap = vec![u32::MAX; max_off];
    for s in &slots {
        if s.new_off != u32::MAX {
            slot_remap[s.orig_off as usize] = s.new_off;
        }
    }
    for op in &mut ops[1..new_len] {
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
            if old < max_off && slot_remap[old] != u32::MAX {
                *slot_mut(op, a.field) = slot_remap[old];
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

