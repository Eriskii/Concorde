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

/// Iterations of the original loop before the vector loop starts.
const FIRST: u64 = 16;
/// The vector loop only starts if at least as many would be left.
const WORTH: u64 = 24;
/// Bytes read at once at most. Any page is larger.
const BLOCK: u32 = 128;

pub(super) fn generate(
    f: &mut SsaFn,
    p: &Plan,
    s: &Search,
    preds: &[Vec<BlockId>],
    target: OptTarget,
    force: Option<u32>,
) -> Result<(), &'static str> {
    let seen = p.needed();
    let load = &p.accesses[s.load];
    let size = load.elem.bits() / 8;
    let vf = 128 / narrowest(p, &seen);
    let (pre, outside) = preheader(f, p, preds)?;
    let ops = p.graph.nodes.iter().zip(&seen).filter(|n| *n.1 && elem_or_mask(*n.0)).count();
    let mut uf = force.unwrap_or(match ops {
        0..=4 => 4,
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
    let known = p.counts.iter().try_fold(u64::MAX, |m, c| Some(m.min(c.konst?)));
    if known.is_some_and(|n| n <= FIRST + WORTH) {
        return Err("too few iterations");
    }

    // ── The original loop, with its limit ──
    let entry = new_block(f);
    let mut g = Gen::new(f, p, target, vf, entry);
    let (n, _) = g.iterations();
    let ty = s.limit.ty;
    let real = g.lin(&s.limit.rhs, ty);
    let early = s.limit.after(FIRST).ok_or("a limit of too many terms")?;
    let early = g.lin(&early, ty);
    let more = g.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::UGt, lhs: n, imm: FIRST + WORTH });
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
    let at = load.start.add(&Lin::konst_of(64, FIRST * size as u64)).ok_or("an address of too many terms")?;
    let at = g.lin(&at, Ty::I64);
    let into = g.int_imm(IntBinOp::And, at, block - 1);
    let into = match size {
        1 => into,
        _ => g.int_imm(IntBinOp::LShr, into, size.trailing_zeros() as u64),
    };
    let ptr = g.int_imm(IntBinOp::And, at, !(block - 1));
    let ptr = g.int_imm(IntBinOp::Sub, ptr, load.off as u64);
    let ptr = g.push(Ty::Ptr, |dst| Inst::Bitcast { dst, dst_ty: Ty::Ptr, src: ptr });
    let from = g.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: FIRST });
    let index = g.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs: from, rhs: into });

    // ── The first block ──
    let e = p.graph.elem(s.stop).ok_or("a search that always ends")?.to_int();
    let parts = g.parts_of(lanes, e);
    let whole = new_block(g.f);
    g.cur = whole;
    let mut hits = g.hits(s.stop, e, lanes, load.group, ptr);
    let (found, on) = (new_block(g.f), new_block(g.f));
    let mut from_first = whole;
    // The original loop has found nothing in the last `FIRST` elements before; what lies before those is not its.
    if lanes as u64 > FIRST + 1 {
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
            // (Lane numbers are small, so a signed comparison does.)
            let next = g.lanes_const(e, |i| i + 1 + k as u64 * e.lanes() as u64);
            let ours = g.bin(e, VecBinOp::CmGtS, next, into);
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
    let lane = g.first_lane(&which, e, lanes);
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
        let init = g.entry_value(h.dst, &outside);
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

/// Whether a node is work for the vector loop.
fn elem_or_mask(n: Node) -> bool {
    !matches!(n, Node::Splat { .. } | Node::Const { .. } | Node::True | Node::False | Node::Load { .. })
}

impl Gen<'_> {
    /// The lanes of a block at `ptr` that stop the search, as masks for lanes of `e`.
    fn hits(&mut self, stop: Id, e: VecElem, lanes: u32, group: u32, ptr: Val) -> Vec<Val> {
        self.lanes = lanes;
        self.memo.clear();
        self.raw.clear();
        self.mixed.clear();
        self.st.ptrs = vec![Val::INVALID; self.p.groups.len()];
        self.st.ptrs[group as usize] = ptr;
        self.accesses();
        (0..self.parts(e)).map(|k| self.mask(stop, e, k)).collect()
    }

    /// Goes to `yes` if any lane of `hits` is set, else to `no`.
    fn any(&mut self, hits: &[Val], yes: BlockId, no: BlockId) {
        let mut all = hits.to_vec();
        while all.len() > 1 {
            all = all
                .chunks(2)
                .map(|c| if c.len() == 2 { self.bin(VecElem::I8, VecBinOp::Or, c[0], c[1]) } else { c[0] })
                .collect();
        }
        self.need(VecOp::AnyTrue, VecElem::I8);
        let any = self.push(Ty::I64, |dst| Inst::VecAnyTrue { dst, vec: all[0] });
        self.f.blocks[self.cur.index()].term = br_imm(ICmpOp::Ne, any, 0, yes, no);
    }

    /// The number of the first lane that is set in `hits`, masks for lanes of `e`; one is.
    fn first_lane(&mut self, hits: &[Val], e: VecElem, lanes: u32) -> Val {
        self.lanes = lanes;
        // As narrow as it takes for all in one vector, but not narrower than bytes.
        let to = int_of((128 / lanes).clamp(8, e.bits()));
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
