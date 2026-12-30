//! Loops that look for something ([`Search`]): `any`, `all`, `position`, a byte in a string.
//!
//! The loop may stop at any element, and nothing says that the memory behind that element can be read. A block of
//! [`Gen::lanes`] elements that starts at a multiple of its own size lies within one page, though, so it can be read if
//! one of its elements can. The vector loop reads such blocks, each only once it is known that the loop itself gets to
//! an element in it. What a block has besides, elements in front of the first one or behind the last, does not count.
//!
//! Most searches end soon, and then the original loop is as fast as anything. It therefore starts, with a limit of
//! [`FIRST`] iterations; a copy of it ends the search, from the iteration on that finds something or is the last:
//!
//! ```text
//! entry:  limit = n > FIRST + WORTH ? value after FIRST iterations : the real one
//!         the original loop until `limit`; a hit leaves it as before
//!         if limit is the real one: leave
//!         block with iteration FIRST; hits before iteration 0 do not count
//!         blocks until one has a hit or iteration n is reached
//!         the copy, from the iteration of the hit or n
//! ```

use super::*;
use crate::clone::{clone_blocks, definitions, repair};
use crate::vectorize::legal::Search;

/// Iterations of the original loop before the vector loop starts (single-load aligned search).
const FIRST: u64 = 16;
/// The vector loop only starts if at least as many would be left.
const WORTH: u64 = 24;
/// Bytes read at once at most. Any page is larger.
const BLOCK: u32 = 128;
/// Smallest OS memory page size on any supported target (bytes).
const PAGE: u64 = 4096;

pub(super) fn generate(
    f: &mut SsaFn,
    p: &Plan,
    s: &Search,
    preds: &[Vec<BlockId>],
    target: OptTarget,
    force: Option<u32>,
) -> Result<(), &'static str> {
    let first_load = &p.accesses[s.loads[0]];
    if s.loads.len() >= 2
        || first_load.bundle.is_some()
        || p.groups[first_load.group as usize].step != (first_load.elem.bits() / 8) as i64
    {
        return generate_multi(f, p, s, preds, target, force);
    }
    let seen = p.needed();
    let load = &p.accesses[s.loads[0]];
    let size = load.elem.bits() / 8;
    let vf = 128 / narrowest(p, &seen);
    let (pre, outside) = preheader(f, p, preds)?;
    let is_lut = supports(target, VecOp::Tbl, VecElem::I8) && byte_set_mask(&p.graph, s.stop).is_some();
    let ops = if is_lut { 5 } else { p.graph.nodes.iter().zip(&seen).filter(|n| *n.1 && elem_or_mask(*n.0)).count() };
    let arm = !target.is_x86_64();
    let mut uf = force.unwrap_or(match ops {
        0..=4 if arm => 8,
        0..=4 => 4,
        5..=6 if arm => 4,
        5..=9 => 2,
        _ => 1,
    });
    while uf > 1 && (uf * vf * size > BLOCK || uf * vf > p.max_lanes) {
        uf /= 2;
    }
    let lanes = uf * vf;
    if lanes * size > BLOCK || lanes > p.max_lanes {
        return Err("a search with too many vectors");
    }
    let block = (lanes * size) as u64;
    // Scale scalar warmup & minimum trip count by element size so `u16`/`u32`/`u64` `slice::contains` enters SIMD
    // at 48–96 bytes instead of waiting for 160–320 bytes!
    let first_iters = (FIRST / size as u64).max(4);
    let worth = (WORTH / size as u64).max(vf as u64 * 2);
    let known = p.counts.iter().try_fold(u64::MAX, |m, c| Some(m.min(c.konst?)));
    if let Some(c_konst) = known
        && c_konst <= first_iters + worth
    {
        if p.counts.len() == 1
            && p.checks.is_empty()
            && p.keep == 0
            && p.direct.is_none()
            && p.counts[0].guard.is_none()
            && p.counts[0].block == s.limit.count.block
            && p.counts[0].exit == s.limit.count.exit
            && p.counts[0].stay == s.limit.count.stay
        {
            let bottom = s.limit.count.stay == p.header;
            // For search loops (`Plan::direct == None`), bottom-tested `Count::konst` is the backedge count
            // (`total_iters - 1`), whereas top-tested `Count::konst` is `total_iters`!
            if let Some(total_iters) = c_konst.checked_add(u64::from(bottom))
                && total_iters >= vf as u64
                && total_iters % vf as u64 == 0
                && total_iters * size as u64 <= 64
                && generate_short_fixed(f, p, s, preds, target, total_iters, bottom, size, vf, &seen, is_lut).is_ok()
            {
                return Ok(());
            }
        }
        return Err("too few iterations");
    }

    // ── The original loop, with its limit ──
    let entry = new_block(f);
    let mut g = Gen::new(f, p, target, vf, entry);
    g.init_entry_vals(&outside);
    let (n, _) = g.iterations();
    let ty = s.limit.ty;
    let real = g.lin(&s.limit.rhs, ty);
    let early = s.limit.after(first_iters).ok_or("a limit of too many terms")?;
    let early = g.lin(&early, ty);
    let more =
        g.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::UGt, lhs: n, imm: first_iters + worth });
    let limit = g.push(ty, |dst| Inst::Select { dst, ty, cond: more, tval: early, fval: real });
    let left = new_block(g.f);

    // ── Where the first block is ──
    let first = new_block(g.f);
    g.first = first;
    g.cur = first;
    g.find_fixed(&seen);
    if !g.ivs.is_empty() {
        return Err("a search for something that depends on the counter");
    }
    let at = load.start.add(&Lin::konst_of(64, first_iters * size as u64)).ok_or("an address of too many terms")?;
    let at = g.lin(&at, Ty::I64);
    let into = g.int_imm(IntBinOp::And, at, block - 1);
    let into = match size {
        1 => into,
        _ => g.int_imm(IntBinOp::LShr, into, size.trailing_zeros() as u64),
    };
    let ptr = g.int_imm(IntBinOp::And, at, !(block - 1));
    let ptr = g.int_imm(IntBinOp::Sub, ptr, load.off as u64);
    let ptr = g.push(Ty::Ptr, |dst| Inst::Bitcast { dst, dst_ty: Ty::Ptr, src: ptr });
    let from = g.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: first_iters });
    let index = g.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs: from, rhs: into });

    // ── The first block ──
    let e = if is_lut { VecElem::I8 } else { p.graph.elem(s.stop).ok_or("a search that always ends")?.to_int() };
    let parts = g.parts_of(lanes, e);
    let whole = new_block(g.f);
    g.cur = whole;
    let mut hits = g.hits(s.stop, e, lanes, load.group, ptr);
    let (found, on) = (new_block(g.f), new_block(g.f));
    let mut from_first = whole;
    // The original loop has found nothing in the last `first_iters` elements before; what lies before those is not its.
    if lanes as u64 > first_iters + 1 {
        from_first = new_block(g.f);
        g.any(&hits, from_first, on);
        g.cur = from_first;
        let lane = e.scalar_ty();
        let into = match lane {
            Ty::I64 => into,
            _ => g.push(lane, |dst| Inst::Trunc { dst, dst_ty: lane, src_ty: Ty::I64, src: into }),
        };
        let into = g.splat(e, into);
        for (k, h) in hits.iter_mut().enumerate() {
            // Use unsigned comparison so lane 127 (`next = 128 = 0x80` in `I8` for 128B/iter searches!) never wraps negative!
            let next = g.lanes_const(e, |i| i + 1 + k as u64 * e.lanes() as u64);
            let ours = g.bin(e, VecBinOp::CmGtU, next, into);
            *h = g.bin(e, VecBinOp::And, *h, ours);
        }
    }
    g.any(&hits, found, on);
    g.cur = on;
    let index1 = g.int_imm(IntBinOp::Add, index, lanes as u64);
    let ptr1 = g.push(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, imm: block });

    // ── The loop ──
    let (head, step, back) = (new_block(g.f), new_block(g.f), new_block(g.f));
    let below =
        |lhs: Val| Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs, rhs: n, then_bb: head, else_bb: back };
    g.f.blocks[on.index()].term = below(index1);
    let (index2, ptr2) = (g.phi(head, on, index1), g.phi(head, on, ptr1));
    g.cur = head;
    let more_hits = g.hits(s.stop, e, lanes, load.group, ptr2);
    g.any(&more_hits, found, step);
    g.cur = step;
    let index3 = g.int_imm(IntBinOp::Add, index2, lanes as u64);
    let ptr3 = g.push(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr2, imm: block });
    g.f.blocks[step.index()].term = below(index3);
    for (phi, v) in g.f.blocks[head.index()].phis.iter_mut().zip([index3, ptr3]) {
        phi.args.push((step, v));
    }
    let cost = g.cost(&[head, step]).weight;
    if force.is_none() && cost >= 0.7 * p.scalar_cost as f64 * lanes as f64 {
        return Err("vectors are not faster");
    }

    // ── Which element it was ──
    let index4 = g.phi(found, from_first, index);
    g.f.blocks[found.index()].phis[0].args.push((head, index2));
    let which: Vec<Val> = (0..parts as usize)
        .map(|k| {
            let v = g.phi(found, from_first, hits[k]);
            g.f.blocks[found.index()].phis[k + 1].args.push((head, more_hits[k]));
            v
        })
        .collect();
    g.cur = found;
    let masks = if ne_xor(&p.graph, s.stop, e).is_some() { g.diffs_to_masks(&which, e) } else { which };
    let lane = g.first_lane(&masks, e, lanes);
    let hit = g.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: index4, rhs: lane });
    // It may be behind the end.
    let inside = g.push(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op: ICmpOp::ULt, lhs: hit, rhs: n });
    let hit = g.push(Ty::I64, |dst| Inst::Select { dst, ty: Ty::I64, cond: inside, tval: hit, fval: n });
    g.f.blocks[found.index()].term = Terminator::Jump(back);

    // ── Back to the original loop ──
    let done = g.phi(back, on, n);
    g.f.blocks[back.index()].phis[0].args.extend([(step, n), (found, hit)]);
    if size > 1 {
        // An array that is not aligned has elements in two blocks.
        g.cur = first;
        let odd = g.int_imm(IntBinOp::And, at, size as u64 - 1);
        g.f.blocks[first.index()].term = br_imm(ICmpOp::Ne, odd, 0, back, whole);
        g.f.blocks[back.index()].phis[0].args.push((first, from));
    } else {
        g.f.blocks[first.index()].term = Terminator::Jump(whole);
    }
    g.cur = back;
    let header_phis = g.f.blocks[p.header.index()].phis.clone();
    let rec = |v: Val| p.header_ivs.iter().find(|i| i.phi == v).map(|i| i.rec);
    // On entry and after the vector loop.
    let mut values: Vec<(Val, Val)> = Vec::new();
    for h in &header_phis {
        let rec = rec(h.dst).ok_or("a header phi that is no recurrence")?;
        let init = g.entry_value(h.dst);
        values.push((init, g.advance(init, &rec, done)));
    }
    if g.bad {
        return Err("an operation the target does not have");
    }

    // ── From here on nothing can fail ──
    let f = g.f;
    let copy = clone_blocks(f, &p.blocks);
    let copied = copy.block(p.header);
    f.blocks[entry.index()].term = Terminator::Jump(p.header);
    f.blocks[back.index()].term = Terminator::Jump(copied);
    let (test, l) = (&s.limit.count, &s.limit);
    f.blocks[test.block.index()].term =
        Terminator::BrICmp { ty, op: l.op, lhs: l.lhs, rhs: limit, then_bb: test.stay, else_bb: left };
    for a in f.blocks[test.exit.index()].phis.iter_mut().flat_map(|p| &mut p.args) {
        if a.0 == test.block {
            a.0 = left;
        }
    }
    f.blocks[left.index()].term =
        Terminator::BrICmp { ty, op: ICmpOp::Eq, lhs: limit, rhs: real, then_bb: test.exit, else_bb: first };
    for (i, (init, resumed)) in values.into_iter().enumerate() {
        let h = &mut f.blocks[p.header.index()].phis[i];
        h.args.retain(|a| !outside.contains(&a.0));
        h.args.push((entry, init));
        f.blocks[copied.index()].phis[i].args.push((back, resumed));
    }
    for b in [p.header, copied, head] {
        let phis = f.blocks[b.index()].phis.iter().map(|p| p.dst);
        f.vec_done.extend(phis);
    }
    enter(f, p, pre, &outside, entry);
    repair(f, &definitions(&[copy]));
    Ok(())
}

/// Page-safe straight-line vectorization for short exact fixed-count early-exit searches
/// (`encoding_rs::ascii::is_ascii(&[u8; 16])`, `is_basic_latin(&[u16; 16])`, `is_utf16_latin1(&[u16; 16])`,
/// 1..=4 vectors = 16..=64 bytes): checks `(start_ptr & (PAGE - 1)) <= PAGE - bytes`, runs `total_iters / vf`
/// `VecLoad`s + `VecAnyTrue`, and jumps directly to `test.exit` on miss (and directly to the unique early-exit block
/// on hit when it has no loop-defined live-outs — zero scalar fallback on either hit or miss except at page edges!).
#[allow(clippy::too_many_arguments)]
fn generate_short_fixed(
    f: &mut SsaFn,
    p: &Plan,
    s: &Search,
    preds: &[Vec<BlockId>],
    target: OptTarget,
    total_iters: u64,
    bottom: bool,
    size: u32,
    vf: u32,
    seen: &[bool],
    is_lut: bool,
) -> Result<(), &'static str> {
    let (pre, outside) = preheader(f, p, preds)?;
    let load = &p.accesses[s.loads[0]];
    let test = &s.limit.count;
    let mut loop_defs = vec![false; f.val_ty.len()];
    for &b in &p.blocks {
        for phi in &f.blocks[b.index()].phis {
            loop_defs[phi.dst.index()] = true;
        }
        for inst in &f.blocks[b.index()].insts {
            inst.for_each_def(|v| loop_defs[v.index()] = true);
        }
    }
    let in_loop = |bb: BlockId| p.blocks.contains(&bb);
    for (bi, blk) in f.blocks.iter().enumerate() {
        let bb = BlockId(bi as u32);
        if in_loop(bb) {
            continue;
        }
        let mut bad = false;
        for phi in &blk.phis {
            if bb == test.exit {
                for &(pr, v) in &phi.args {
                    if pr != test.block && loop_defs[v.index()] {
                        bad = true;
                    }
                }
            } else {
                for &(_, v) in &phi.args {
                    if loop_defs[v.index()] {
                        bad = true;
                    }
                }
            }
        }
        for inst in &blk.insts {
            inst.for_each_use(|v| {
                if loop_defs[v.index()] {
                    bad = true;
                }
            });
        }
        blk.term.for_each_use(|v| {
            if loop_defs[v.index()] {
                bad = true;
            }
        });
        if bad {
            return Err("loop-defined live-out in short search");
        }
    }
    let rec = |v: Val| p.header_ivs.iter().find(|i| i.phi == v).map(|i| i.rec);
    let exit_phis = f.blocks[test.exit.index()].phis.clone();
    for phi in &exit_phis {
        let Some(&(_, v)) = phi.args.iter().find(|&&(pr, _)| pr == test.block) else {
            return Err("exit phi missing test.block arg");
        };
        if loop_defs[v.index()] && (bottom || rec(v).is_none()) {
            return Err("exit phi uses non-IV or bottom-tested loop value");
        }
    }

    // Check if ALL early exits jump to a single block with loop-invariant phis (e.g. `is_ascii` returning `false`):
    // if so, jump directly to `hit_exit` on hit without running the scalar loop!
    let mut early_exits: Vec<(BlockId, BlockId)> = Vec::new();
    for &b in &p.blocks {
        f.blocks[b.index()].term.for_each_succ(|succ| {
            if !in_loop(succ) && !(b == test.block && succ == test.exit) {
                early_exits.push((b, succ));
            }
        });
    }
    let direct_hit: Option<(BlockId, Vec<Val>)> =
        if !early_exits.is_empty() && early_exits.iter().all(|&(_, dst)| dst == early_exits[0].1) {
            let hit_exit = early_exits[0].1;
            let mut hvals = Vec::with_capacity(f.blocks[hit_exit.index()].phis.len());
            let mut ok = true;
            for phi in &f.blocks[hit_exit.index()].phis {
                let mut chosen: Option<Val> = None;
                for &(src, _) in &early_exits {
                    let Some(&(_, v)) = phi.args.iter().find(|&&(pr, _)| pr == src) else {
                        ok = false;
                        break;
                    };
                    if loop_defs[v.index()] || chosen.is_some_and(|c| c != v) {
                        ok = false;
                        break;
                    }
                    chosen = Some(v);
                }
                if !ok {
                    break;
                }
                hvals.push(chosen.unwrap());
            }
            ok.then_some((hit_exit, hvals))
        } else {
            None
        };

    let const_val_in_fn = |f: &SsaFn, v: Val| -> Option<u64> {
        for blk in &f.blocks {
            for inst in &blk.insts {
                if let Inst::Const { dst, ty, val } = *inst
                    && dst == v
                {
                    return Some(val & ty.mask_u64());
                }
            }
        }
        None
    };
    let resolve_pure_ret =
        |f: &SsaFn, bb: BlockId, phi_vals: &[Val]| -> Option<(AbiReg, Ty, Option<u64>, Option<Val>)> {
            let blk = &f.blocks[bb.index()];
            if !blk.insts.iter().all(|i| matches!(i, Inst::Const { .. })) {
                return None;
            }
            let Terminator::Ret(rv) = &blk.term else { return None };
            if rv.len() != 1 {
                return None;
            }
            let (reg, rty, r) = rv[0];
            if let Some(&Inst::Const { ty, val, .. }) = blk.insts.iter().find(|i| i.dst() == Some(r)) {
                return (ty == rty).then_some((reg, rty, Some(val & ty.mask_u64()), None));
            }
            if let Some(k) = blk.phis.iter().position(|p| p.dst == r) {
                let v = *phi_vals.get(k)?;
                if loop_defs[v.index()] || f.val_ty(v) != rty {
                    return None;
                }
                return Some((reg, rty, const_val_in_fn(f, v), Some(v)));
            }
            if loop_defs[r.index()] || f.val_ty(r) != rty {
                return None;
            }
            Some((reg, rty, const_val_in_fn(f, r), Some(r)))
        };
    // Branchless direct return for `is_ascii` / `is_basic_latin` / `all` / `any`: when both `hit_exit` and `test.exit`
    // are pure 1-value `Ret` blocks returning loop-invariant values (typically `0` and `1`), fold `VecAnyTrue` straight
    // into `ICmpImm(Eq/Ne, any, 0)` (or `Select`) + `Ret` inside `vec_bb` with ZERO branch!
    let branchless_ret: Option<(AbiReg, Ty, (Option<u64>, Option<Val>), (Option<u64>, Option<Val>))> =
        if let Some((hit_exit, ref hvals)) = direct_hit {
            let miss_inv_phis: Vec<Val> = exit_phis
                .iter()
                .filter_map(|phi| phi.args.iter().find(|&&(pr, _)| pr == test.block).map(|a| a.1))
                .collect();
            if miss_inv_phis.len() == exit_phis.len()
                && let Some((hreg, hty, hc, hv)) = resolve_pure_ret(f, hit_exit, hvals)
                && let Some((mreg, mty, mc, mv)) = resolve_pure_ret(f, test.exit, &miss_inv_phis)
                && hreg == mreg
                && hty == mty
            {
                Some((hreg, hty, (hc, hv), (mc, mv)))
            } else {
                None
            }
        } else {
            None
        };

    let orig_blocks = f.blocks.len();
    let orig_vals = f.val_ty.len();
    let res = (|| -> Result<(), &'static str> {
        let entry = new_block(f);
        let vec_bb = new_block(f);
        let to_scalar = new_block(f);
        let miss_bb = branchless_ret.is_none().then(|| new_block(f));
        let hit_bb = (branchless_ret.is_none() && direct_hit.is_some()).then(|| new_block(f));
        let mut g = Gen::new(f, p, target, vf, entry);
        g.init_entry_vals(&outside);
        let start_ptr = g.lin(&load.start, Ty::I64);
        let bytes = total_iters * size as u64;
        let page_off = g.int_imm(IntBinOp::And, start_ptr, PAGE - 1);
        g.f.blocks[entry.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: page_off,
            imm: PAGE - bytes,
            then_bb: vec_bb,
            else_bb: to_scalar,
        };

        g.cur = vec_bb;
        g.first = vec_bb;
        g.find_fixed(seen);
        if !g.ivs.is_empty() {
            return Err("a search for something that depends on the counter");
        }
        let base_i = if load.off == 0 { start_ptr } else { g.int_imm(IntBinOp::Sub, start_ptr, load.off as u64) };
        let ptr = g.push(Ty::Ptr, |dst| Inst::Bitcast { dst, dst_ty: Ty::Ptr, src: base_i });
        let e = if is_lut { VecElem::I8 } else { p.graph.elem(s.stop).ok_or("a search that always ends")?.to_int() };
        let hits = g.hits(s.stop, e, total_iters as u32, load.group, ptr);
        let mut miss_phi_vals: Vec<Val> = Vec::new();
        if let Some((rreg, rty, (hc, hv), (mc, mv))) = branchless_ret {
            let any = g.any_val(&hits);
            let ret_v = if rty == Ty::I8 && hc == Some(0) && mc == Some(1) {
                g.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Eq, lhs: any, imm: 0 })
            } else if rty == Ty::I8 && hc == Some(1) && mc == Some(0) {
                g.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Ne, lhs: any, imm: 0 })
            } else {
                let tval = match hv {
                    Some(v) => v,
                    None => g.push(rty, |dst| Inst::Const { dst, ty: rty, val: hc.unwrap() }),
                };
                let fval = match mv {
                    Some(v) => v,
                    None => g.push(rty, |dst| Inst::Const { dst, ty: rty, val: mc.unwrap() }),
                };
                let is_hit = g.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Ne, lhs: any, imm: 0 });
                g.push(rty, |dst| Inst::Select { dst, ty: rty, cond: is_hit, tval, fval })
            };
            g.f.blocks[vec_bb.index()].term = Terminator::Ret(vec![(rreg, rty, ret_v)]);
        } else {
            let mbb = miss_bb.unwrap();
            g.any(&hits, hit_bb.unwrap_or(to_scalar), mbb);
            g.cur = mbb;
            miss_phi_vals.reserve(exit_phis.len());
            let n_val = (!exit_phis.is_empty() && !bottom)
                .then(|| g.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: total_iters }));
            for phi in &exit_phis {
                let v = phi.args.iter().find(|&&(pr, _)| pr == test.block).unwrap().1;
                if loop_defs[v.index()] {
                    let r = rec(v).unwrap();
                    let init = g.entry_value(v);
                    miss_phi_vals.push(g.advance(init, &r, n_val.unwrap()));
                } else {
                    miss_phi_vals.push(v);
                }
            }
        }
        let header_inits: Vec<Val> = g.f.blocks[p.header.index()].phis.iter().map(|h| g.entry_value(h.dst)).collect();
        if g.bad {
            return Err("an operation the target does not have");
        }

        // Commit CFG rewiring (infallible from here).
        let f = g.f;
        f.blocks[to_scalar.index()].term = Terminator::Jump(p.header);
        for (i, init) in header_inits.into_iter().enumerate() {
            let h = &mut f.blocks[p.header.index()].phis[i];
            h.args.retain(|a| !outside.contains(&a.0));
            h.args.push((to_scalar, init));
        }
        if let Some(mbb) = miss_bb {
            f.blocks[mbb.index()].term = Terminator::Jump(test.exit);
            for (i, mv) in miss_phi_vals.into_iter().enumerate() {
                f.blocks[test.exit.index()].phis[i].args.push((mbb, mv));
            }
            if let (Some(hbb), Some((hit_exit, hvals))) = (hit_bb, direct_hit) {
                f.blocks[hbb.index()].term = Terminator::Jump(hit_exit);
                for (i, hv) in hvals.into_iter().enumerate() {
                    f.blocks[hit_exit.index()].phis[i].args.push((hbb, hv));
                }
            }
        }
        let phis = f.blocks[p.header.index()].phis.iter().map(|p| p.dst);
        f.vec_done.extend(phis);
        enter(f, p, pre, &outside, entry);
        Ok(())
    })();
    if res.is_err() {
        f.blocks.truncate(orig_blocks);
        f.val_ty.truncate(orig_vals);
    }
    res
}

/// Multi-array early-exit search (`memcmp`, `slice::eq`, `str::eq`, `zip().position()`): reads strictly within the
/// current 4 KiB page for every array so no vector load can ever cross onto an unmapped page. When a pointer approaches
/// a 4 KiB page boundary, steps `lanes` iterations across the boundary in the cloned scalar loop and re-enters the
/// vector loop on the new page.
fn generate_multi(
    f: &mut SsaFn,
    p: &Plan,
    s: &Search,
    preds: &[Vec<BlockId>],
    target: OptTarget,
    force: Option<u32>,
) -> Result<(), &'static str> {
    if s.loads.iter().any(|&i| p.groups[p.accesses[i].group as usize].step <= 0) {
        return Err("non-positive stride in search");
    }
    let seen = p.needed();
    let vf = 128 / narrowest(p, &seen);
    let bundle_id = s
        .loads
        .first()
        .and_then(|&i| p.accesses[i].bundle)
        .filter(|&bid| s.loads.iter().all(|&i| p.accesses[i].bundle == Some(bid)));
    let max_size = match bundle_id {
        Some(bid) => {
            let b = &p.bundles[bid as usize];
            let step = p.groups[b.group as usize].step as u32;
            step.max(b.n as u32 * (b.elem.bits() / 8))
        }
        None => s
            .loads
            .iter()
            .map(|&i| {
                let a = &p.accesses[i];
                let step = p.groups[a.group as usize].step as u32;
                let span = a.bundle.map_or(a.elem.bits() / 8, |bid| {
                    let b = &p.bundles[bid as usize];
                    b.n as u32 * (b.elem.bits() / 8)
                });
                step.max(span)
            })
            .max()
            .unwrap_or(1),
    };
    let (pre, outside) = preheader(f, p, preds)?;
    let is_lut = supports(target, VecOp::Tbl, VecElem::I8) && byte_set_mask(&p.graph, s.stop).is_some();
    let ops = if is_lut { 5 } else { p.graph.nodes.iter().zip(&seen).filter(|n| *n.1 && elem_or_mask(*n.0)).count() };
    let arm = !target.is_x86_64();
    let max_bytes = if bundle_id.is_some() {
        if target.is_x86_64() && max_size >= 32 { 64 } else { 128 }
    } else if arm && s.loads.len() == 2 && ops <= 4 {
        128
    } else if s.loads.len() == 2 && (ops <= 4 || (arm && ops <= 6)) {
        64
    } else {
        32
    };
    let mut uf = force.unwrap_or(if bundle_id.is_some() {
        if target.is_x86_64() && max_size >= 32 { 1 } else { 2 }
    } else if arm && s.loads.len() == 2 && ops <= 4 {
        8
    } else if s.loads.len() == 2 && (ops <= 4 || (arm && ops <= 6)) {
        4
    } else if ops <= 5 {
        2
    } else {
        1
    });
    let known = p.counts.iter().try_fold(u64::MAX, |m, c| Some(m.min(c.konst?)));
    while uf > 1
        && (uf * vf * max_size > max_bytes
            || uf * vf > p.max_lanes
            || (force.is_none() && known.is_some_and(|n| n < (uf * vf) as u64)))
    {
        uf /= 2;
    }
    let lanes = uf * vf;
    if lanes * max_size > 128 || lanes > p.max_lanes {
        return Err("a search with too many vectors");
    }
    let bottom = s.limit.count.stay == p.header;
    let inclusive = matches!(s.limit.op, ICmpOp::ULe | ICmpOp::SLe | ICmpOp::UGe | ICmpOp::SGe);
    let bias = bottom as u64 + inclusive as u64;
    // For narrow elements (`u8`/`u16`/`u32`, `vf >= 4`), enter SIMD directly at `n >= vf` (16B).
    // For wide 8B elements (`u64`/`Ptr`/`GenericArg`, `vf == 2`), skip the 4 KiB page-math setup on short
    // `n < 8` (< 64B) slices (e.g. `rustc`'s `TyCtxt::mk_args` `GenericArgs` comparisons) where scalar wins!
    let min_entry = if vf <= 2 { (vf as u64) * 4 } else { vf as u64 };
    if force.is_none() && known.is_some_and(|n| n < min_entry) {
        return Err("too few iterations");
    }

    // ── Entry: jump straight to SIMD when `n >= min_entry` ──
    let entry = new_block(f);
    let mut g = Gen::new(f, p, target, vf, entry);
    g.init_entry_vals(&outside);
    let (n, _) = g.iterations();
    let ty = s.limit.ty;
    let real = g.lin(&s.limit.rhs, ty);
    let mut go_vec = g.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::UGe, lhs: n, imm: min_entry });
    for c in &p.checks {
        let ok = g.check(c, vf, lanes, n);
        let prev = go_vec;
        go_vec = g.push(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: prev, rhs: ok });
    }

    // ── `first`: runs ONCE on entry to the two-tier (`uf*vf` 64B/iter + `vf` 16B/iter) page-safe SIMD path ──
    let first = new_block(g.f);
    g.first = first;
    g.cur = first;
    g.find_fixed(&seen);
    if !g.ivs.is_empty() {
        return Err("a search for something that depends on the counter");
    }
    let e = if is_lut { VecElem::I8 } else { p.graph.elem(s.stop).ok_or("a search that always ends")?.to_int() };
    let parts = g.parts_of(lanes, e);
    let used_groups: Vec<usize> =
        (0..p.groups.len()).filter(|&gi| s.loads.iter().any(|&li| p.accesses[li].group as usize == gi)).collect();
    let group_starts: Vec<Val> = used_groups.iter().map(|&gi| g.lin(&p.groups[gi].start, Ty::Ptr)).collect();
    let lim_start = g.lin(&s.limit.start, ty);
    let lim_rec = Rec { start: s.limit.start, step: s.limit.step, nuw: false, nsw: false };
    let zero_idx = g.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: 0 });
    let one_i8 = g.push(Ty::I8, |dst| Inst::Const { dst, ty: Ty::I8, val: 1 });

    // ── `outer`: computes how many complete chunks fit on the current 4 KiB page for ALL arrays ──
    let (outer, cross, vhead, vstep, vdone, found, back, copied_left) = (
        new_block(g.f),
        new_block(g.f),
        new_block(g.f),
        new_block(g.f),
        new_block(g.f),
        new_block(g.f),
        new_block(g.f),
        new_block(g.f),
    );
    let has_tail_vec = uf > 1;
    let tail_blks =
        has_tail_vec.then(|| (new_block(g.f), new_block(g.f), new_block(g.f), new_block(g.f), new_block(g.f)));
    g.f.blocks[first.index()].term = Terminator::Jump(outer);
    g.cur = outer;
    let idx_o = g.phi(outer, first, zero_idx);
    let rem = g.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, rhs: idx_o });
    let outer_check = new_block(g.f);
    g.f.blocks[outer.index()].term = br_imm(ICmpOp::ULt, rem, vf as u64, back, outer_check);

    g.cur = outer_check;
    let mut ptrs_o: Vec<Val> = Vec::with_capacity(used_groups.len());
    let mut step_offs: Vec<(u64, Val)> = Vec::new();
    for (&gi, &start_p) in used_groups.iter().zip(&group_starts) {
        let step = p.groups[gi].step as u64;
        let byte_off = if let Some(&(_, v)) = step_offs.iter().find(|&&(s, _)| s == step) {
            v
        } else {
            let v = match step {
                1 => idx_o,
                k if k.is_power_of_two() => g.int_imm(IntBinOp::Shl, idx_o, k.trailing_zeros() as u64),
                k => g.int_imm(IntBinOp::Mul, idx_o, k),
            };
            step_offs.push((step, v));
            v
        };
        let ptr_g =
            g.push(Ty::Ptr, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: start_p, rhs: byte_off });
        ptrs_o.push(ptr_g);
    }
    // Group page-boundary checks by element-size shift: since `(PAGE - w) >> shift` is monotonically non-increasing
    // in `w in 0..PAGE`, `min_k((PAGE - w_k) >> s) == (PAGE - max_k(w_k)) >> s`, cutting 4–5 insns per extra array!
    let mut by_shift: Vec<(u64, Val)> = Vec::new();
    let mut seen_addr: Vec<(usize, i64, u64)> = Vec::new();
    let mut record_page = |g: &mut Gen<'_>, pos: usize, off: i64, shift: u64| {
        if seen_addr.contains(&(pos, off, shift)) {
            return;
        }
        seen_addr.push((pos, off, shift));
        let base_p = ptrs_o[pos];
        let addr = if off == 0 { base_p } else { g.int_imm(IntBinOp::Add, base_p, off as u64) };
        let within = g.int_imm(IntBinOp::And, addr, PAGE - 1);
        if let Some((_, cur_max)) = by_shift.iter_mut().find(|(s, _)| *s == shift) {
            let gt = g.push(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op: ICmpOp::UGt, lhs: within, rhs: *cur_max });
            *cur_max = g.push(Ty::I64, |dst| Inst::Select { dst, ty: Ty::I64, cond: gt, tval: within, fval: *cur_max });
        } else {
            by_shift.push((shift, within));
        }
    };
    if let Some(bid) = bundle_id {
        let b = &p.bundles[bid as usize];
        let pos = used_groups.iter().position(|&gi| gi == b.group as usize).expect("used group");
        // Use `next_power_of_two()` so non-power-of-two strides (e.g. 12B/24B 3-field structs) conservatively
        // under-approximate `elems_left` and never read past the 4 KiB page boundary!
        record_page(&mut g, pos, b.off, max_size.next_power_of_two().trailing_zeros() as u64);
    } else {
        for &li in &s.loads {
            let a = &p.accesses[li];
            let pos = used_groups.iter().position(|&gi| gi == a.group as usize).expect("used group");
            let off = a.bundle.map_or(a.off, |bid| p.bundles[bid as usize].off);
            let step = p.groups[a.group as usize].step as u32;
            let span = a.bundle.map_or(a.elem.bits() / 8, |bid| {
                let b = &p.bundles[bid as usize];
                b.n as u32 * (b.elem.bits() / 8)
            });
            record_page(&mut g, pos, off, step.max(span).next_power_of_two().trailing_zeros() as u64);
        }
    }
    let page_c = g.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: PAGE });
    let mut safe = rem;
    for (shift, max_within) in by_shift {
        let bytes_left =
            g.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs: page_c, rhs: max_within });
        let elems_left = if shift == 0 { bytes_left } else { g.int_imm(IntBinOp::LShr, bytes_left, shift) };
        let lt = g.push(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op: ICmpOp::ULt, lhs: elems_left, rhs: safe });
        safe = g.push(Ty::I64, |dst| Inst::Select { dst, ty: Ty::I64, cond: lt, tval: elems_left, fval: safe });
    }
    let chunk = g.int_imm(IntBinOp::And, safe, !(lanes as u64 - 1));
    let end_idx = g.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: idx_o, rhs: chunk });
    let on_zero_chunk = tail_blks.map_or(cross, |tb| tb.0);
    g.f.blocks[outer_check.index()].term = br_imm(ICmpOp::Eq, chunk, 0, on_zero_chunk, vhead);

    // ── `cross`: one array is within `vf` elems of a 4 KiB page boundary; run `vf` scalar iters in `copied` ──
    g.cur = cross;
    let cross_idx = g.int_imm(IntBinOp::Add, idx_o, vf as u64);
    let cross_fin = g.push(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op: ICmpOp::UGe, lhs: cross_idx, rhs: n });
    let cross_k = if bias == 0 { cross_idx } else { g.int_imm(IntBinOp::Sub, cross_idx, bias) };
    let cross_lim_raw = g.advance(lim_start, &lim_rec, cross_k);
    let cross_lim = g.push(ty, |dst| Inst::Select { dst, ty, cond: cross_fin, tval: real, fval: cross_lim_raw });
    g.f.blocks[cross.index()].term = Terminator::Jump(back);

    // ── `vhead` / `vstep` / `vdone`: wide `uf*vf` (`64B/iter` `ldp q`) inner SIMD loop (ZERO page checks inside!) ──
    let idx_v = g.phi(vhead, outer_check, idx_o);
    let ptrs_v: Vec<Val> = ptrs_o.iter().map(|&p0| g.phi(vhead, outer_check, p0)).collect();
    g.cur = vhead;
    let hits = g.hits_multi(s.stop, e, lanes, &used_groups, &ptrs_v);
    g.any(&hits, found, vstep);

    g.cur = vstep;
    let idx_v_next = g.int_imm(IntBinOp::Add, idx_v, lanes as u64);
    let mut ptrs_v_next = Vec::with_capacity(used_groups.len());
    for (&gi, &pv) in used_groups.iter().zip(&ptrs_v) {
        let imm = (p.groups[gi].step * lanes as i64) as u64;
        ptrs_v_next.push(g.push(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: pv, imm }));
    }
    g.f.blocks[vstep.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULt,
        lhs: idx_v_next,
        rhs: end_idx,
        then_bb: vhead,
        else_bb: vdone,
    };
    g.f.blocks[vhead.index()].phis[0].args.push((vstep, idx_v_next));
    for (k, &pn) in ptrs_v_next.iter().enumerate() {
        g.f.blocks[vhead.index()].phis[k + 1].args.push((vstep, pn));
    }

    let cost = g.cost(&[vhead, vstep]).weight;
    let limit_ratio = if bundle_id.is_some() { 0.85 } else { 0.75 };
    if force.is_none() && cost >= limit_ratio * p.scalar_cost as f64 * lanes as f64 {
        return Err("vectors are not faster");
    }

    g.cur = vdone;
    g.f.blocks[vdone.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx_v_next, rhs: n, then_bb: outer, else_bb: back };

    // ── `found`: locate exact first hitting lane in `vhead` ──
    g.cur = found;
    let is_raw_diff = ne_xor(&p.graph, s.stop, e).is_some()
        || g.bundle_eq_mask(s.stop).is_some_and(|(bid, _, neg)| neg && p.bundles[bid as usize].elem == e);
    let masks = if is_raw_diff { g.diffs_to_masks(&hits, e) } else { hits };
    let lane = g.first_lane(&masks, e, lanes);
    let hit = g.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: idx_v, rhs: lane });
    g.f.blocks[found.index()].term = Terminator::Jump(back);

    // ── Optional `vf` (`16B/iter`) SIMD tail tier for `vf <= safe < lanes` (handles `len = 16..63` + 64B tail!) ──
    let mut tail_done_hit: Option<(BlockId, Val, BlockId, Val, BlockId)> = None;
    if let Some((tcheck, thead, tstep, tdone, tfound)) = tail_blks {
        g.cur = tcheck;
        let tchunk = g.int_imm(IntBinOp::And, safe, !(vf as u64 - 1));
        let tend_idx =
            g.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: idx_o, rhs: tchunk });
        g.f.blocks[tcheck.index()].term = br_imm(ICmpOp::Eq, tchunk, 0, cross, thead);

        let idx_t = g.phi(thead, tcheck, idx_o);
        let ptrs_t: Vec<Val> = ptrs_o.iter().map(|&p0| g.phi(thead, tcheck, p0)).collect();
        g.cur = thead;
        let thits = g.hits_multi(s.stop, e, vf, &used_groups, &ptrs_t);
        g.any(&thits, tfound, tstep);

        g.cur = tstep;
        let idx_t_next = g.int_imm(IntBinOp::Add, idx_t, vf as u64);
        let mut ptrs_t_next = Vec::with_capacity(used_groups.len());
        for (&gi, &pt) in used_groups.iter().zip(&ptrs_t) {
            let imm = (p.groups[gi].step * vf as i64) as u64;
            ptrs_t_next.push(g.push(Ty::Ptr, |dst| Inst::IntBinImm {
                dst,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: pt,
                imm,
            }));
        }
        g.f.blocks[tstep.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: idx_t_next,
            rhs: tend_idx,
            then_bb: thead,
            else_bb: tdone,
        };
        g.f.blocks[thead.index()].phis[0].args.push((tstep, idx_t_next));
        for (k, &pn) in ptrs_t_next.iter().enumerate() {
            g.f.blocks[thead.index()].phis[k + 1].args.push((tstep, pn));
        }

        g.cur = tdone;
        g.f.blocks[tdone.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx_t_next, rhs: n, then_bb: outer, else_bb: back };

        g.cur = tfound;
        let tmasks = if is_raw_diff { g.diffs_to_masks(&thits, e) } else { thits };
        let tlane = g.first_lane(&tmasks, e, vf);
        let thit = g.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: idx_t, rhs: tlane });
        g.f.blocks[tfound.index()].term = Terminator::Jump(back);
        tail_done_hit = Some((tdone, idx_t_next, tfound, thit, thead));
    }

    // ── `back`: resume cloned scalar loop at `done` with `copied_lim` / `is_final` ──
    let done = g.phi(back, outer, idx_o);
    g.f.blocks[back.index()].phis[0].args.extend([(cross, idx_o), (vdone, idx_v_next), (found, hit)]);
    let is_final = g.phi(back, outer, one_i8);
    g.f.blocks[back.index()].phis[1].args.extend([(cross, cross_fin), (vdone, one_i8), (found, one_i8)]);
    let copied_lim = g.phi(back, outer, real);
    g.f.blocks[back.index()].phis[2].args.extend([(cross, cross_lim), (vdone, real), (found, real)]);
    let next_idx = g.phi(back, outer, idx_o);
    g.f.blocks[back.index()].phis[3].args.extend([(cross, cross_idx), (vdone, idx_v_next), (found, hit)]);
    // Wire `outer` back-edges (`vdone`, optional `tdone`, and `copied_left` when crossing a page boundary).
    g.f.blocks[outer.index()].phis[0].args.extend([(vdone, idx_v_next), (copied_left, next_idx)]);
    if let Some((tdone, idx_t_next, tfound, thit, _)) = tail_done_hit {
        g.f.blocks[back.index()].phis[0].args.extend([(tdone, idx_t_next), (tfound, thit)]);
        g.f.blocks[back.index()].phis[1].args.extend([(tdone, one_i8), (tfound, one_i8)]);
        g.f.blocks[back.index()].phis[2].args.extend([(tdone, real), (tfound, real)]);
        g.f.blocks[back.index()].phis[3].args.extend([(tdone, idx_t_next), (tfound, thit)]);
        g.f.blocks[outer.index()].phis[0].args.push((tdone, idx_t_next));
    }

    g.cur = back;
    let header_phis = g.f.blocks[p.header.index()].phis.clone();
    let rec = |v: Val| p.header_ivs.iter().find(|i| i.phi == v).map(|i| i.rec);
    let mut values: Vec<(Val, Val)> = Vec::new();
    for h in &header_phis {
        let rec = rec(h.dst).ok_or("a header phi that is no recurrence")?;
        let init = g.entry_value(h.dst);
        values.push((init, g.advance(init, &rec, done)));
    }
    let _ = parts;
    if g.bad {
        return Err("an operation the target does not have");
    }

    // ── From here on nothing can fail ──
    let f = g.f;
    let copy = clone_blocks(f, &p.blocks);
    let copied = copy.block(p.header);
    f.blocks[entry.index()].term = Terminator::BrIf { cond: go_vec, then_bb: first, else_bb: p.header };
    f.blocks[back.index()].term = Terminator::Jump(copied);

    let (test, l) = (&s.limit.count, &s.limit);
    let copy_test = copy.block(test.block);
    let copy_stay = copy.block(test.stay);
    let copy_lhs = copy.val(l.lhs);
    f.blocks[copy_test.index()].term =
        Terminator::BrICmp { ty, op: l.op, lhs: copy_lhs, rhs: copied_lim, then_bb: copy_stay, else_bb: copied_left };
    for a in f.blocks[test.exit.index()].phis.iter_mut().flat_map(|p| &mut p.args) {
        if a.0 == copy_test {
            a.0 = copied_left;
        }
    }
    f.blocks[copied_left.index()].term = Terminator::BrIf { cond: is_final, then_bb: test.exit, else_bb: outer };
    for (i, (init, resumed)) in values.into_iter().enumerate() {
        let h = &mut f.blocks[p.header.index()].phis[i];
        h.args.retain(|a| !outside.contains(&a.0));
        h.args.push((entry, init));
        f.blocks[copied.index()].phis[i].args.push((back, resumed));
    }
    let mut done_blocks = vec![p.header, copied, vhead, outer];
    if let Some((_, _, _, _, thead)) = tail_done_hit {
        done_blocks.push(thead);
    }
    for b in done_blocks {
        let phis = f.blocks[b.index()].phis.iter().map(|p| p.dst);
        f.vec_done.extend(phis);
    }
    enter(f, p, pre, &outside, entry);
    repair(f, &definitions(&[copy]));
    Ok(())
}

/// If `stop` is an integer inequality `a != b` (`Not(Cmp(Eq, a, b))`) at element type `e`, returns `(a, b)` so the
/// hot search loop can test `Xor(a, b)` (or `a` directly when `b == 0`) with `VecAnyTrue`, deferring the all-ones
/// mask conversion `Not(CmEq(diff, 0))` to the cold `found` block.
fn ne_xor(g: &Graph, stop: Id, e: VecElem) -> Option<(Id, Id)> {
    let Node::Not(c) = g.at(stop) else { return None };
    let Node::Cmp { op: Cmp::Eq, elem, a, b } = g.at(c) else { return None };
    (!elem.is_float() && elem == e).then_some((a, b))
}

/// Whether a node is work for the vector loop.
fn elem_or_mask(n: Node) -> bool {
    !matches!(n, Node::Splat { .. } | Node::Const { .. } | Node::True | Node::False | Node::Load { .. })
}

impl Gen<'_> {
    fn stop_vecs(&mut self, stop: Id, e: VecElem) -> Vec<Val> {
        if let Some((lhs, rhs)) = ne_xor(&self.p.graph, stop, e) {
            let is_zero = |id| matches!(self.p.graph.at(id), Node::Const { bits: 0, .. });
            return (0..self.parts(e))
                .map(|k| {
                    if is_zero(rhs) {
                        self.value(lhs, k)
                    } else if is_zero(lhs) {
                        self.value(rhs, k)
                    } else {
                        let a = self.value(lhs, k);
                        let b = self.value(rhs, k);
                        self.bin(e, VecBinOp::Xor, a, b)
                    }
                })
                .collect();
        }
        if let Some((bid, invs, true)) = self.bundle_eq_mask(stop)
            && self.p.bundles[bid as usize].elem == e
        {
            return (0..self.parts(e)).map(|k| self.emit_bundle_eq_diff(bid, invs, k)).collect();
        }
        (0..self.parts(e)).map(|k| self.mask(stop, e, k)).collect()
    }

    /// Converts raw non-zero difference vectors from [`ne_xor`] into all-ones/all-zeros masks for [`first_lane`].
    fn diffs_to_masks(&mut self, diffs: &[Val], e: VecElem) -> Vec<Val> {
        let z = self.konst(0, 0);
        diffs
            .iter()
            .map(|&d| {
                let eq = self.bin(e, VecBinOp::CmEq, d, z);
                self.un(e, VecUnOp::Not, eq)
            })
            .collect()
    }

    /// The lanes of a block at `ptr` that stop the search, as masks (or [`ne_xor`] diffs) for lanes of `e`.
    fn hits(&mut self, stop: Id, e: VecElem, lanes: u32, group: u32, ptr: Val) -> Vec<Val> {
        self.lanes = lanes;
        self.memo.clear();
        self.raw.clear();
        self.mixed.clear();
        self.st.ptrs = vec![Val::INVALID; self.p.groups.len()];
        self.st.ptrs[group as usize] = ptr;
        self.accesses();
        self.stop_vecs(stop, e)
    }

    /// The lanes of a multi-array chunk at `ptrs` that stop the search, as masks (or [`ne_xor`] diffs) for lanes of `e`.
    fn hits_multi(&mut self, stop: Id, e: VecElem, lanes: u32, groups: &[usize], ptrs: &[Val]) -> Vec<Val> {
        self.lanes = lanes;
        self.memo.clear();
        self.raw.clear();
        self.mixed.clear();
        self.st.ptrs = vec![Val::INVALID; self.p.groups.len()];
        for (&gi, &ptr) in groups.iter().zip(ptrs) {
            self.st.ptrs[gi] = ptr;
        }
        self.accesses();
        self.stop_vecs(stop, e)
    }

    /// Reduces `hits` to a single `I64` (`0` iff all lanes are zero, non-zero otherwise).
    fn any_val(&mut self, hits: &[Val]) -> Val {
        let mut all = hits.to_vec();
        while all.len() > 1 {
            all = all
                .chunks(2)
                .map(|c| if c.len() == 2 { self.bin(VecElem::I8, VecBinOp::Or, c[0], c[1]) } else { c[0] })
                .collect();
        }
        self.need(VecOp::AnyTrue, VecElem::I8);
        self.push(Ty::I64, |dst| Inst::VecAnyTrue { dst, vec: all[0] })
    }

    /// Goes to `yes` if any lane of `hits` is set, else to `no`.
    fn any(&mut self, hits: &[Val], yes: BlockId, no: BlockId) {
        let any = self.any_val(hits);
        self.f.blocks[self.cur.index()].term = br_imm(ICmpOp::Ne, any, 0, yes, no);
    }

    /// The number of the first lane that is set in `hits`, masks for lanes of `e`; one is.
    fn first_lane(&mut self, hits: &[Val], e: VecElem, lanes: u32) -> Val {
        self.lanes = lanes;
        // As narrow as it takes for all in one vector, but not narrower than bytes — and only narrow if the target
        // supports mask narrowing (`UnzipEven` or `Tbl`), otherwise keep `e` so baseline SSE2 `u16`/`u32`/`u64`
        // searches stay 100% legal without `self.bad`!
        let mut to = int_of((128 / lanes).clamp(8, e.bits()));
        if to != e && !supports(self.target, VecOp::Tbl, VecElem::I8) {
            let mut cur = to;
            while cur.bits() < e.bits() {
                if !supports(self.target, VecOp::Bin(VecBinOp::UnzipEven), cur) {
                    to = e;
                    break;
                }
                cur = cur.widen().expect("narrower");
            }
        }
        let per = to.lanes() as u64;
        self.need(VecOp::FirstTrue, to);
        let mut first: Option<Val> = None;
        for k in (0..self.parts(to)).rev() {
            let mask = self.resize_mask(e, to, k, &mut |_, k| hits[k as usize]);
            let here = self.push(Ty::I64, |dst| Inst::VecFirstTrue { dst, elem: to, mask });
            let lane = if k == 0 { here } else { self.int_imm(IntBinOp::Add, here, k as u64 * per) };
            first = Some(match first {
                None => lane,
                Some(after) => {
                    let none = self.push(Ty::I8, |dst| Inst::ICmpImm {
                        dst,
                        ty: Ty::I64,
                        op: ICmpOp::Eq,
                        lhs: here,
                        imm: per,
                    });
                    self.push(Ty::I64, |dst| Inst::Select { dst, ty: Ty::I64, cond: none, tval: after, fval: lane })
                }
            });
        }
        first.expect("at least one vector")
    }

    fn parts_of(&mut self, lanes: u32, e: VecElem) -> u32 {
        self.lanes = lanes;
        self.parts(e)
    }
}
