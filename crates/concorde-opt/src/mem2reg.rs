//! Pruned SSA construction (`mem2reg`) using Cooper-Harvey-Kennedy dominators and dominance frontiers.
//!
//! Promotes every non-escaping `StackSlot` accessed only at offset 0 to SSA values and minimal pruned `Phi` nodes, as
//! long as every store writes at least as many bytes as the widest load reads. The value has the width of that load,
//! whatever the slot's size: a wider store keeps its low bytes (`Trunc`), a narrower load reads them, and an access of
//! another type of the same width is a `Bitcast` (`convert`). So a float that a generic call passes in an `I64` slot
//! stays a float.

use crate::ir::*;

/// How a slot is read and written.
#[derive(Clone, Default)]
struct Accesses {
    /// Its address is taken, it is copied as a whole, or an access is not at offset 0.
    other: bool,
    /// A store writes 16 bytes.
    store16: bool,
    /// Types of the widest load and of the narrowest store: of several, a float or a pointer before an integer.
    load: Option<Ty>,
    store: Option<Ty>,
}

/// The more telling of two types of one width.
fn prefer(a: Ty, b: Ty) -> Ty {
    if matches!(a, Ty::I32 | Ty::I64) { b } else { a }
}

impl Accesses {
    fn load(&mut self, ty: Ty, off: u32) {
        self.other |= off != 0;
        self.load = Some(match self.load {
            Some(t) if t.bytes() > ty.bytes() => t,
            Some(t) if t.bytes() == ty.bytes() => prefer(t, ty),
            _ => ty,
        });
    }

    fn store(&mut self, ty: Ty, off: u32) {
        self.other |= off != 0;
        self.store16 |= ty.bytes() == 16;
        self.store = Some(match self.store {
            Some(t) if t.bytes() < ty.bytes() => t,
            Some(t) if t.bytes() == ty.bytes() => prefer(t, ty),
            _ => ty,
        });
    }

    /// The type to give the value of a slot of `size` bytes, if it can live in registers.
    fn value_ty(&self, size: u32) -> Option<Ty> {
        let ty = match (self.load, self.store) {
            (Some(l), Some(s)) if l.bytes() > s.bytes() => return None,
            (Some(l), Some(s)) if l.bytes() == s.bytes() => prefer(s, l),
            (l, s) => l.or(s)?,
        };
        // `Trunc` has no 16-byte source.
        let ok = !self.other && ty.bytes() <= size && (ty.bytes() == 16 || !self.store16);
        ok.then_some(ty)
    }
}

/// Appends to `out` what reads the low bytes of `v`, of type `from`, as a `to` (not wider), and returns the result: `dst`
/// if given (the types must differ then), else `v` itself or a new value.
fn convert(
    f: &mut SsaFn,
    remap: &mut Vec<Val>,
    out: &mut Vec<Inst>,
    v: Val,
    from: Ty,
    to: Ty,
    dst: Option<Val>,
) -> Val {
    if from == to {
        return v;
    }
    let mut new = |ty: Ty| {
        remap.push(Val::INVALID);
        f.new_val(ty)
    };
    let dst = dst.unwrap_or_else(|| new(to));
    if from.bytes() == to.bytes() {
        out.push(Inst::Bitcast { dst, dst_ty: to, src: v });
        return dst;
    }
    let int = |ty: Ty| match ty {
        Ty::F32 => Ty::I32,
        Ty::F64 | Ty::Ptr => Ty::I64,
        t => t,
    };
    let (src_ty, low_ty) = (int(from), int(to));
    let src = if src_ty == from { v } else { new(src_ty) };
    if src != v {
        out.push(Inst::Bitcast { dst: src, dst_ty: src_ty, src: v });
    }
    let low = if low_ty == to { dst } else { new(low_ty) };
    out.push(Inst::Trunc { dst: low, dst_ty: low_ty, src_ty, src });
    if low != dst {
        out.push(Inst::Bitcast { dst, dst_ty: to, src: low });
    }
    dst
}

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

    // Step 1: the slots to promote and the type of each one's value.
    let mut acc = vec![Accesses::default(); ns];
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::StackAddr { slot, .. } => acc[slot.index()].other = true,
                Inst::SlotCopy { dst_slot, src_slot, .. } => {
                    acc[dst_slot.index()].other = true;
                    acc[src_slot.index()].other = true;
                }
                Inst::SlotLoad { ty, slot, off, .. } => acc[slot.index()].load(ty, off),
                Inst::SlotStore { ty, slot, off, .. } => acc[slot.index()].store(ty, off),
                _ => {}
            }
        }
    }

    let mut slot_to_prom = vec![u32::MAX; ns];
    let mut prom_slots: Vec<SlotId> = Vec::new();
    let mut prom_tys: Vec<Ty> = Vec::new();
    for (si, (s, a)) in f.slots.iter().zip(&acc).enumerate() {
        if !s.dead
            && !s.escaped
            && let Some(ty) = a.value_ty(s.size)
        {
            slot_to_prom[si] = prom_slots.len() as u32;
            prom_slots.push(SlotId(si as u32));
            prom_tys.push(ty);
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
                    cur_val[pi] = Some(convert(f, &mut val_remap, &mut new_insts, val, ty, cty, None));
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
                    if ty == cty {
                        val_remap[dst.index()] = cur;
                    } else {
                        convert(f, &mut val_remap, &mut new_insts, cur, cty, ty, Some(dst));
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
                                let v = convert(f, &mut val_remap, &mut new_insts, val, ty, cty, None);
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
                                if ty == cty {
                                    val_remap[dst.index()] = cur;
                                } else {
                                    convert(f, &mut val_remap, &mut new_insts, cur, cty, ty, Some(dst));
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

#[cfg(test)]
mod tests {
    use super::*;

    const S: SlotId = SlotId(0);

    fn func(size: u32, vals: &[Ty], blocks: Vec<(Vec<Inst>, Terminator)>) -> SsaFn {
        let mut f = SsaFn::new(0, "f".into());
        f.slots.push(StackSlot { size, align: 8, orig_off: u32::MAX, escaped: false, dead: false });
        f.val_ty = vals.to_vec();
        f.blocks = blocks.into_iter().map(|(insts, term)| Block { insts, term, ..Block::empty() }).collect();
        f
    }

    fn param(dst: u32, ty: Ty, reg: AbiReg) -> Inst {
        Inst::Param { dst: Val(dst), ty, reg }
    }
    fn store(ty: Ty, off: u32, val: u32) -> Inst {
        Inst::SlotStore { ty, slot: S, off, val: Val(val) }
    }
    fn load(dst: u32, ty: Ty) -> Inst {
        Inst::SlotLoad { dst: Val(dst), ty, slot: S, off: 0 }
    }
    fn reg(ty: Ty) -> AbiReg {
        match ty {
            Ty::F32 | Ty::F64 | Ty::V128 => AbiReg::Fpr(0),
            Ty::I128 => AbiReg::Stack { off: 0, packed: false },
            _ => AbiReg::Gpr(0),
        }
    }
    fn ret(ty: Ty, v: u32) -> Terminator {
        Terminator::Ret(vec![(reg(ty), ty, Val(v))])
    }
    fn casts(f: &SsaFn) -> usize {
        let cast = |i: &&Inst| matches!(i, Inst::Bitcast { .. } | Inst::Trunc { .. } | Inst::ZExt { .. });
        f.blocks.iter().flat_map(|b| &b.insts).filter(cast).count()
    }

    /// `f32` parameters stored as `zext(bits(x))` in an 8-byte slot and read back as `f32`, in one block and in a loop.
    #[test]
    fn a_float_passed_in_an_integer_slot_stays_a_float() {
        use Ty::{F32, I32, I64};
        let widen = |x: u32, bits: u32, wide: u32| {
            [
                Inst::Bitcast { dst: Val(bits), dst_ty: I32, src: Val(x) },
                Inst::ZExt { dst: Val(wide), dst_ty: I64, src_ty: I32, src: Val(bits) },
                store(I64, 0, wide),
            ]
        };
        let mut insts = vec![param(0, F32, AbiReg::Fpr(0))];
        insts.extend(widen(0, 1, 2));
        insts.push(load(3, F32));
        let mut f = func(8, &[F32, I32, I64, F32], vec![(insts, ret(F32, 3))]);
        assert_eq!(run(&mut f), 1);
        f.verify().unwrap();
        crate::gvn::run(&mut f, 3);
        assert_eq!(casts(&f), 0, "{}", crate::dump::text(&f));

        // bb1: x = load; x += p; store x; while p < x.
        let mut entry = vec![param(0, F32, AbiReg::Fpr(0))];
        entry.extend(widen(0, 1, 2));
        let sum = Inst::FltBin { dst: Val(4), ty: F32, op: FltBinOp::FAdd, lhs: Val(3), rhs: Val(0) };
        let mut body = vec![load(3, F32), sum];
        body.extend(widen(4, 5, 6));
        body.push(Inst::FCmp { dst: Val(7), ty: F32, op: FCmpOp::Lt, lhs: Val(0), rhs: Val(4) });
        let again = Terminator::BrIf { cond: Val(7), then_bb: BlockId(1), else_bb: BlockId(2) };
        let tys = [F32, I32, I64, F32, F32, I32, I64, Ty::I8, F32];
        let exit = (vec![load(8, F32)], ret(F32, 8));
        let mut f = func(8, &tys, vec![(entry, Terminator::Jump(BlockId(1))), (body, again), exit]);
        assert_eq!(run(&mut f), 1);
        f.verify().unwrap();
        assert_eq!(f.blocks[1].phis[0].ty, F32);
        crate::gvn::run(&mut f, 3);
        assert_eq!(casts(&f), 0, "{}", crate::dump::text(&f));
    }

    /// Each store/load pair of types, and whether the slot leaves the stack.
    #[test]
    fn widths_that_fit_are_promoted_and_no_others() {
        use Ty::{F32, F64, I8, I16, I32, I64, I128, Ptr, V128};
        let one = |size: u32, st: Ty, ld: Ty| {
            let insts = vec![param(0, st, reg(st)), store(st, 0, 0), load(1, ld)];
            let mut f = func(size, &[st, ld], vec![(insts, ret(ld, 1))]);
            let n = run(&mut f);
            f.verify().unwrap();
            n == 1
        };
        let fit = [(I64, F32), (I64, I8), (F64, F32), (F64, I16), (Ptr, I32), (Ptr, F64), (F32, I8), (I128, V128)];
        for (st, ld) in fit {
            assert!(one(st.bytes(), st, ld), "{st:?} read as {ld:?}");
        }
        assert!(one(40, I64, F32), "a slot larger than its accesses");
        for (st, ld) in [(I32, I64), (F32, F64), (I8, I16), (I64, I128), (I128, I64), (V128, F32)] {
            assert!(!one(16, st, ld), "{st:?} read as {ld:?}");
        }
    }

    #[test]
    fn slots_with_other_accesses_stay_in_memory() {
        use Ty::{I64, I128, Ptr};
        let base = |extra: Inst| {
            let insts = vec![param(0, I64, AbiReg::Gpr(0)), store(I64, 0, 0), extra, load(1, I64)];
            func(16, &[I64, I64, Ptr, I128], vec![(insts, ret(I64, 1))])
        };
        let addr = Inst::StackAddr { dst: Val(2), slot: S, off: 0 };
        for extra in [addr, store(I64, 8, 0), store(I128, 0, 3), store(Ty::I32, 0, 0)] {
            assert_eq!(run(&mut base(extra.clone())), 0, "{extra:?}");
        }
        let mut f = base(store(I64, 0, 0));
        f.slots[0].escaped = true;
        assert_eq!(run(&mut f), 0, "an escaped slot");
    }

    #[test]
    fn a_slot_read_before_any_store_reads_as_zero() {
        let mut f = func(8, &[Ty::F32], vec![(vec![load(0, Ty::F32)], ret(Ty::F32, 0))]);
        assert_eq!(run(&mut f), 1);
        f.verify().unwrap();
        assert!(matches!(f.blocks[0].insts[..], [Inst::Const { ty: Ty::F32, val: 0, .. }]));
    }
}
