//! Pruned SSA construction (`mem2reg`) using Cooper-Harvey-Kennedy dominators and dominance frontiers.
//!
//! Promotes every non-escaping scalar `StackSlot` (`1, 2, 4, 8, 16` B, accessed only at offset 0 with matching width)
//! directly into SSA values and minimal pruned `Phi` nodes, inserting `Inst::Bitcast` cleanly when a slot is
//! type-punned across same-width types (e.g. `I64` <-> `F64`, `I64` <-> `Ptr`, `I32` <-> `F32`).

use crate::ir::*;

/// Promotes all eligible scalar `StackSlot`s in `f` to pruned SSA form. Returns the number of promoted slots.
pub fn run(f: &mut SsaFn) -> usize {
    crate::check::pass(f, "mem2reg", run_pass)
}

fn run_pass(f: &mut SsaFn) -> usize {
    if f.slots.is_empty() || f.blocks.is_empty() {
        return 0;
    }

    let ns = f.slots.len();
    let nb = f.blocks.len();

    // Step 1: Identify promotable slots and their canonical SSA `Ty`.
    // Also supports full-width `SlotStore` + narrower offset-0 `SlotLoad` (e.g. `OP_TRUNC` reading low `u16`/`u32`
    // from an `I64` slot on little-endian ARM64), forwarding directly to `Inst::Trunc` with zero stack spills!
    let mut eligible = vec![true; ns];
    let mut canon_ty: Vec<Option<Ty>> = vec![None; ns];
    let mut has_access = vec![false; ns];
    let mut has_narrow_load = vec![false; ns];

    for (si, s) in f.slots.iter().enumerate() {
        if s.dead || s.escaped || !matches!(s.size, 1 | 2 | 4 | 8 | 16) {
            eligible[si] = false;
        }
    }

    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::StackAddr { slot, .. } => {
                    eligible[slot.index()] = false;
                }
                Inst::SlotCopy { dst_slot, src_slot, .. } => {
                    eligible[dst_slot.index()] = false;
                    eligible[src_slot.index()] = false;
                }
                Inst::SlotLoad { ty, slot, off, .. } => {
                    let si = slot.index();
                    has_access[si] = true;
                    let ssz = f.slots[si].size;
                    if off != 0 || ty.bytes() > ssz {
                        eligible[si] = false;
                    } else if ty.bytes() < ssz {
                        if ssz <= 8 && ty.is_scalar_gpr() {
                            has_narrow_load[si] = true;
                        } else {
                            eligible[si] = false;
                        }
                    } else if canon_ty[si].is_none() {
                        canon_ty[si] = Some(ty);
                    }
                }
                Inst::SlotStore { ty, slot, off, .. } => {
                    let si = slot.index();
                    has_access[si] = true;
                    if off != 0 || ty.bytes() != f.slots[si].size {
                        eligible[si] = false;
                    } else {
                        // Prefer store type as canonical (especially `Ptr`/`F64`/`F32` over generic `I64`/`I32`).
                        match canon_ty[si] {
                            None => canon_ty[si] = Some(ty),
                            Some(Ty::I64) if matches!(ty, Ty::Ptr | Ty::F64) => canon_ty[si] = Some(ty),
                            Some(Ty::I32) if ty == Ty::F32 => canon_ty[si] = Some(ty),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut slot_to_prom = vec![u32::MAX; ns];
    let mut prom_slots: Vec<SlotId> = Vec::new();
    let mut prom_tys: Vec<Ty> = Vec::new();
    for si in 0..ns {
        if eligible[si] && has_access[si] {
            // If only narrow loads existed (uninitialized read), default canonical type to integer of `s.size`.
            let ty = canon_ty[si].or_else(|| {
                if has_narrow_load[si] {
                    match f.slots[si].size {
                        2 => Some(Ty::I16),
                        4 => Some(Ty::I32),
                        8 => Some(Ty::I64),
                        _ => None,
                    }
                } else {
                    None
                }
            });
            if let Some(ty) = ty {
                slot_to_prom[si] = prom_slots.len() as u32;
                prom_slots.push(SlotId(si as u32));
                prom_tys.push(ty);
            }
        }
    }
    let np = prom_slots.len();
    if np == 0 {
        return 0;
    }

    // Fast path for single-block functions (no dominators, no preds, no phis!).
    if nb == 1 {
        let mut cur_val: Vec<Option<Val>> = vec![None; np];
        let mut undef_zero: Vec<Option<Val>> = vec![None; np];
        let mut entry_inits: Vec<Inst> = Vec::new();
        let mut val_remap: Vec<Val> = vec![Val::INVALID; f.val_ty.len()];
        let old_insts = std::mem::take(&mut f.blocks[0].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for inst in old_insts {
            match inst {
                Inst::SlotStore { ty, slot, val, .. } if slot_to_prom[slot.index()] != u32::MAX => {
                    let pi = slot_to_prom[slot.index()] as usize;
                    let cty = prom_tys[pi];
                    let v = if ty != cty {
                        let cast = f.new_val(cty);
                        val_remap.push(Val::INVALID);
                        new_insts.push(Inst::Bitcast { dst: cast, dst_ty: cty, src: val });
                        cast
                    } else {
                        val
                    };
                    cur_val[pi] = Some(v);
                }
                Inst::SlotLoad { dst, ty, slot, .. } if slot_to_prom[slot.index()] != u32::MAX => {
                    let pi = slot_to_prom[slot.index()] as usize;
                    let cty = prom_tys[pi];
                    let cur = if let Some(v) = cur_val[pi] {
                        v
                    } else if let Some(z) = undef_zero[pi] {
                        z
                    } else {
                        let z = f.new_val(cty);
                        val_remap.push(Val::INVALID);
                        if cty == Ty::I128 {
                            entry_inits.push(Inst::Const128 { dst: z, lo: 0, hi: 0 });
                        } else {
                            entry_inits.push(Inst::Const { dst: z, ty: cty, val: 0 });
                        }
                        undef_zero[pi] = Some(z);
                        z
                    };
                    if ty.bytes() < cty.bytes() {
                        let (src_v, src_int_ty) = if cty.is_float() {
                            let ity = if cty == Ty::F64 { Ty::I64 } else { Ty::I32 };
                            let cast = f.new_val(ity);
                            val_remap.push(Val::INVALID);
                            new_insts.push(Inst::Bitcast { dst: cast, dst_ty: ity, src: cur });
                            (cast, ity)
                        } else {
                            (cur, cty)
                        };
                        new_insts.push(Inst::Trunc { dst, dst_ty: ty, src_ty: src_int_ty, src: src_v });
                    } else if ty != cty {
                        new_insts.push(Inst::Bitcast { dst, dst_ty: ty, src: cur });
                    } else {
                        val_remap[dst.index()] = cur;
                    }
                }
                other => new_insts.push(other),
            }
        }
        if !entry_inits.is_empty() {
            let insert_at = new_insts.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
            new_insts.splice(insert_at..insert_at, entry_inits);
        }
        let remap_val = |v: &mut Val| {
            let r = resolve_remap(&val_remap, *v);
            if r != *v {
                *v = r;
            }
        };
        for inst in &mut new_insts {
            inst.remap_uses(remap_val);
        }
        f.blocks[0].insts = new_insts;
        f.blocks[0].term.remap_uses(remap_val);
        for sid in prom_slots {
            f.slots[sid.index()].dead = true;
        }
        return np;
    }

    // Step 2: Compute dominators, predecessors, and per-slot def blocks + upward-exposed use blocks.
    let (dom, preds) = DomTree::compute_with_preds(f);

    let mut def_blocks: Vec<Vec<BlockId>> = vec![Vec::new(); np];
    let mut up_use_blocks: Vec<Vec<BlockId>> = vec![Vec::new(); np];
    let mut def_stamp = vec![u32::MAX; np];
    let mut use_stamp = vec![u32::MAX; np];

    for &bb in &dom.rpo {
        let bi = bb.index();
        let tag = bi as u32;
        for inst in &f.blocks[bi].insts {
            match *inst {
                Inst::SlotLoad { slot, .. } => {
                    let p = slot_to_prom[slot.index()];
                    if p != u32::MAX {
                        let pi = p as usize;
                        if def_stamp[pi] != tag && use_stamp[pi] != tag {
                            use_stamp[pi] = tag;
                            up_use_blocks[pi].push(bb);
                        }
                    }
                }
                Inst::SlotStore { slot, .. } => {
                    let p = slot_to_prom[slot.index()];
                    if p != u32::MAX {
                        let pi = p as usize;
                        if def_stamp[pi] != tag {
                            def_stamp[pi] = tag;
                            def_blocks[pi].push(bb);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Only compute dominance frontiers if at least one promoted slot actually has cross-block upward-exposed uses!
    let needs_any_phi = up_use_blocks.iter().any(|u| !u.is_empty());
    let df = if needs_any_phi { dom.frontiers_with_preds(nb, &preds) } else { Vec::new() };

    // Step 3: Insert minimal pruned `Phi` nodes using exact backward liveness per cross-block slot.
    // `new_phis[bi]` records `(phi_index_in_block, prom_idx)` for each `Phi` inserted in this pass.
    let mut new_phis: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nb];
    if needs_any_phi {
        let mut has_phi = vec![u32::MAX; nb];
        let mut in_work = vec![u32::MAX; nb];
        let mut live_in = vec![u32::MAX; nb];
        let mut def_in_bb = vec![u32::MAX; nb];
        let mut work: Vec<BlockId> = Vec::new();
        let mut live_q: Vec<BlockId> = Vec::new();

        for pi in 0..np {
            if up_use_blocks[pi].is_empty() {
                continue;
            }
            let stamp = pi as u32;

            // Mark blocks that define `pi`.
            for &db in &def_blocks[pi] {
                def_in_bb[db.index()] = stamp;
            }

            // Compute exact `live_in` set for `pi` via backward walk from upward-exposed uses.
            live_q.clear();
            for &ub in &up_use_blocks[pi] {
                if live_in[ub.index()] != stamp {
                    live_in[ub.index()] = stamp;
                    live_q.push(ub);
                }
            }
            while let Some(cur) = live_q.pop() {
                for &pr in &preds[cur.index()] {
                    if !dom.is_reachable(pr) {
                        continue;
                    }
                    let pri = pr.index();
                    // If `pr` defines `pi` without an upward-exposed use, `pi` is NOT live-in to `pr`.
                    if def_in_bb[pri] == stamp && live_in[pri] != stamp {
                        continue;
                    }
                    if live_in[pri] != stamp {
                        live_in[pri] = stamp;
                        live_q.push(pr);
                    }
                }
            }

            // Iterated dominance frontier worklist, pruned by `live_in`.
            work.clear();
            for &db in &def_blocks[pi] {
                in_work[db.index()] = stamp;
                work.push(db);
            }
            while let Some(b) = work.pop() {
                for &y in &df[b.index()] {
                    let yi = y.index();
                    if has_phi[yi] != stamp && live_in[yi] == stamp {
                        has_phi[yi] = stamp;
                        let ty = prom_tys[pi];
                        let dst = f.new_val(ty);
                        let phi_idx = f.blocks[yi].phis.len();
                        f.blocks[yi].phis.push(Phi { dst, ty, args: Vec::new() });
                        new_phis[yi].push((phi_idx, pi));
                        if in_work[yi] != stamp {
                            in_work[yi] = stamp;
                            work.push(y);
                        }
                    }
                }
            }
        }
    }

    // Step 4: Iterative dominator-tree DFS renaming (zero call-stack recursion, safe on 50k+ block CFGs).
    let mut stacks: Vec<Vec<Val>> = vec![Vec::new(); np];
    let mut undef_zero: Vec<Option<Val>> = vec![None; np];
    let mut entry_inits: Vec<Inst> = Vec::new();
    let mut val_remap: Vec<Val> = vec![Val::INVALID; f.val_ty.len()];

    fn get_or_zero(
        pi: usize,
        stacks: &[Vec<Val>],
        undef_zero: &mut [Option<Val>],
        prom_tys: &[Ty],
        f: &mut SsaFn,
        val_remap: &mut Vec<Val>,
        entry_inits: &mut Vec<Inst>,
    ) -> Val {
        if let Some(&v) = stacks[pi].last() {
            return v;
        }
        if let Some(z) = undef_zero[pi] {
            return z;
        }
        let ty = prom_tys[pi];
        let z = f.new_val(ty);
        val_remap.push(Val::INVALID);
        if ty == Ty::I128 {
            entry_inits.push(Inst::Const128 { dst: z, lo: 0, hi: 0 });
        } else {
            entry_inits.push(Inst::Const { dst: z, ty, val: 0 });
        }
        undef_zero[pi] = Some(z);
        z
    }

    enum DfsStep {
        Enter(BlockId),
        Exit(usize),
    }

    let mut pushed_pool: Vec<usize> = Vec::with_capacity(np.saturating_mul(2).min(256));
    let mut succs: Vec<BlockId> = Vec::with_capacity(8);
    let mut dfs = Vec::with_capacity(dom.rpo.len().min(64) * 2);
    dfs.push(DfsStep::Enter(BlockId::ENTRY));

    while let Some(step) = dfs.pop() {
        match step {
            DfsStep::Exit(base_len) => {
                for pi in pushed_pool.drain(base_len..) {
                    stacks[pi].pop();
                }
            }
            DfsStep::Enter(bb) => {
                let bi = bb.index();
                let base_len = pushed_pool.len();

                // 4a. Push newly inserted `Phi` definitions for this block.
                for &(phi_idx, pi) in &new_phis[bi] {
                    let dst = f.blocks[bi].phis[phi_idx].dst;
                    stacks[pi].push(dst);
                    pushed_pool.push(pi);
                }

                // 4b. Rewrite `SlotLoad` and `SlotStore` on promoted slots in this block (skip blocks with none!).
                let has_prom = f.blocks[bi].insts.iter().any(|inst| match *inst {
                    Inst::SlotStore { slot, .. } | Inst::SlotLoad { slot, .. } => {
                        slot_to_prom[slot.index()] != u32::MAX
                    }
                    _ => false,
                });
                if has_prom {
                    let old_insts = std::mem::take(&mut f.blocks[bi].insts);
                    let mut new_insts = Vec::with_capacity(old_insts.len());
                    for inst in old_insts {
                        match inst {
                            Inst::SlotStore { ty, slot, val, .. } if slot_to_prom[slot.index()] != u32::MAX => {
                                let pi = slot_to_prom[slot.index()] as usize;
                                let cty = prom_tys[pi];
                                let v = if ty != cty {
                                    let cast = f.new_val(cty);
                                    val_remap.push(Val::INVALID);
                                    new_insts.push(Inst::Bitcast { dst: cast, dst_ty: cty, src: val });
                                    cast
                                } else {
                                    val
                                };
                                stacks[pi].push(v);
                                pushed_pool.push(pi);
                            }
                            Inst::SlotLoad { dst, ty, slot, .. } if slot_to_prom[slot.index()] != u32::MAX => {
                                let pi = slot_to_prom[slot.index()] as usize;
                                let cur = get_or_zero(
                                    pi,
                                    &stacks,
                                    &mut undef_zero,
                                    &prom_tys,
                                    f,
                                    &mut val_remap,
                                    &mut entry_inits,
                                );
                                let cty = prom_tys[pi];
                                if ty.bytes() < cty.bytes() {
                                    // Little-endian narrow read at offset 0 of a wider full-store slot -> `Inst::Trunc`.
                                    let (src_v, src_int_ty) = if cty.is_float() {
                                        let ity = if cty == Ty::F64 { Ty::I64 } else { Ty::I32 };
                                        let cast = f.new_val(ity);
                                        val_remap.push(Val::INVALID);
                                        new_insts.push(Inst::Bitcast { dst: cast, dst_ty: ity, src: cur });
                                        (cast, ity)
                                    } else {
                                        (cur, cty)
                                    };
                                    new_insts.push(Inst::Trunc { dst, dst_ty: ty, src_ty: src_int_ty, src: src_v });
                                } else if ty != cty {
                                    new_insts.push(Inst::Bitcast { dst, dst_ty: ty, src: cur });
                                } else {
                                    val_remap[dst.index()] = cur;
                                }
                            }
                            other => new_insts.push(other),
                        }
                    }
                    f.blocks[bi].insts = new_insts;
                }

                // 4c. Populate outgoing `Phi` operands on all CFG successors (including `Call` landing pads).
                if needs_any_phi {
                    succs.clear();
                    f.blocks[bi].for_each_succ(|s| {
                        if !succs.contains(&s) {
                            succs.push(s);
                        }
                    });
                    for &succ in &succs {
                        let si = succ.index();
                        for &(phi_idx, pi) in &new_phis[si] {
                            let v = get_or_zero(
                                pi,
                                &stacks,
                                &mut undef_zero,
                                &prom_tys,
                                f,
                                &mut val_remap,
                                &mut entry_inits,
                            );
                            f.blocks[si].phis[phi_idx].args.push((bb, v));
                        }
                    }
                }

                // 4d. Schedule `Exit` and push dominator children in reverse order.
                dfs.push(DfsStep::Exit(base_len));
                for &child in dom.children[bi].iter().rev() {
                    dfs.push(DfsStep::Enter(child));
                }
            }
        }
    }

    // Prepend any zero-initializers for uninitialized promoted-slot reads at the start of entry (after `Param`s).
    if !entry_inits.is_empty() {
        let b0 = &mut f.blocks[0];
        let insert_at = b0.insts.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
        b0.insts.splice(insert_at..insert_at, entry_inits);
    }

    // Step 5: Fixed-point trivial `Phi` elimination (collapses `phi(v, v)` and `phi(v, self)` chains).
    let mut phi_changed = true;
    while phi_changed {
        phi_changed = false;
        for &bb in &dom.rpo {
            let bi = bb.index();
            let mut i = 0usize;
            while i < f.blocks[bi].phis.len() {
                let phi = &f.blocks[bi].phis[i];
                let dst = phi.dst;
                let mut unique: Option<Val> = None;
                let mut trivial = true;
                for &(_, mut v) in &phi.args {
                    v = resolve_remap(&val_remap, v);
                    if v == dst {
                        continue;
                    }
                    match unique {
                        None => unique = Some(v),
                        Some(u) if u == v => {}
                        Some(_) => {
                            trivial = false;
                            break;
                        }
                    }
                }
                if trivial && let Some(u) = unique {
                    val_remap[dst.index()] = u;
                    f.blocks[bi].phis.remove(i);
                    phi_changed = true;
                } else {
                    i += 1;
                }
            }
        }
    }

    // Step 6: Apply `val_remap` everywhere (with transitive resolution) and mark promoted slots dead.
    let remap_val = |v: &mut Val| {
        let r = resolve_remap(&val_remap, *v);
        if r != *v {
            *v = r;
        }
    };
    for (bi, b) in f.blocks.iter_mut().enumerate() {
        if !dom.is_reachable(BlockId(bi as u32)) {
            b.phis.clear();
            b.insts.clear();
            b.term = Terminator::Unreachable;
            continue;
        }
        for phi in &mut b.phis {
            for (_, v) in &mut phi.args {
                remap_val(v);
            }
        }
        for inst in &mut b.insts {
            inst.remap_uses(remap_val);
        }
        b.term.remap_uses(remap_val);
    }

    for sid in prom_slots {
        f.slots[sid.index()].dead = true;
    }

    np
}

#[inline]
fn resolve_remap(remap: &[Val], mut v: Val) -> Val {
    let mut steps = 0usize;
    while v.index() < remap.len() {
        let next = remap[v.index()];
        if !next.is_valid() || next == v {
            break;
        }
        v = next;
        steps += 1;
        if steps > remap.len() {
            break;
        }
    }
    v
}
