//! Conditional stores where the vectors reach over the end of a page.
//!
//! A vector is stored with old values in the lanes that the loop does not store. The memory is known to be writable only
//! where the loop does store, and protection goes by pages: old values may go to the page of a lane that is stored, but
//! not to the next one, which may be read-only.

use super::*;

/// The smallest pages of any target.
const PAGE: u64 = 4096;

impl Gen<'_> {
    /// At least one lane of `a` is stored in this round. Goes on if all of them are on one page. If not, goes through
    /// blocks that store them vector by vector, and lane by lane in one that itself is on two pages; then to `join`.
    pub(super) fn one_page_or(&mut self, a: &Access, masks: &[Val], vals: &[Val], join: BlockId) {
        let parts = masks.len() as u32;
        let bytes = parts as u64 * 16;
        let down = a.stride == Stride::Next(true);
        let low = self.offset(a, if down { parts - 1 } else { 0 });
        let ptr = self.st.ptrs[a.group as usize];
        let at = if low == 0 { ptr } else { self.int_imm(IntBinOp::Add, ptr, low as i64 as u64) };
        let (whole, cold) = (new_block(self.f), self.cold());
        self.on_one_page(at, bytes, whole, cold);

        // Masks, then values, as they lie in memory.
        self.cur = cold;
        let slot = self.f.new_slot(2 * bytes as u32, 16, u32::MAX);
        self.f.slots[slot.index()].escaped = true;
        let saved = self.push(Ty::Ptr, |dst| Inst::StackAddr { dst, slot, off: 0 });
        for (vecs, from) in [(masks, 0), (vals, bytes as i32)] {
            for (k, &v) in vecs.iter().enumerate() {
                let val = if down { self.un(a.elem, VecUnOp::Reverse, v) } else { v };
                let k = if down { parts as usize - 1 - k } else { k };
                self.out(Inst::VecStore { ptr: saved, off: from + 16 * k as i32, val });
            }
        }
        let zero = self.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: 0 });
        if parts == 1 {
            self.lane_by_lane(a.elem, saved, at, bytes, zero, join);
        } else {
            let (each, some, vector, lanes, next) = (self.cold(), self.cold(), self.cold(), self.cold(), self.cold());
            self.f.blocks[cold.index()].term = Terminator::Jump(each);
            self.cur = each;
            let o = self.phi(each, cold, zero);
            let here = self.sum(saved, o);
            let mask = self.push(Ty::V128, |dst| Inst::VecLoad { dst, ptr: here, off: 0 });
            let any = self.push(Ty::I64, |dst| Inst::VecAnyTrue { dst, vec: mask });
            self.f.blocks[each.index()].term = br_imm(ICmpOp::Ne, any, 0, some, next);

            self.cur = some;
            let to = self.sum(at, o);
            self.on_one_page(to, 16, vector, lanes);

            self.cur = vector;
            let new = self.push(Ty::V128, |dst| Inst::VecLoad { dst, ptr: here, off: bytes as i32 });
            let old = self.push(Ty::V128, |dst| Inst::VecLoad { dst, ptr: to, off: 0 });
            let val = self.bsl(mask, new, old);
            self.out(Inst::VecStore { ptr: to, off: 0, val });
            self.f.blocks[vector.index()].term = Terminator::Jump(next);

            self.cur = lanes;
            self.lane_by_lane(a.elem, saved, at, bytes, o, next);

            self.cur = next;
            let after = self.int_imm(IntBinOp::Add, o, 16);
            self.f.blocks[next.index()].term = br_imm(ICmpOp::Ne, after, bytes, each, join);
            self.f.blocks[each.index()].phis[0].args.push((next, after));
            self.f.vec_done.push(o);
        }
        self.cur = whole;
    }

    /// Stores the lanes of the vector at `from` that have a mask, and goes on to `then`.
    fn lane_by_lane(&mut self, e: VecElem, saved: Val, at: Val, bytes: u64, from: Val, then: BlockId) {
        let (ty, size) = (e.scalar_ty(), e.bits() as u64 / 8);
        let (lane, store, next) = (self.cold(), self.cold(), self.cold());
        let before = self.cur;
        self.f.blocks[before.index()].term = Terminator::Jump(lane);
        self.cur = lane;
        let o = self.phi(lane, before, from);
        let here = self.sum(saved, o);
        // All bits of a mask are the same.
        let mask = self.push(Ty::I8, |dst| Inst::Load { dst, ty: Ty::I8, ptr: here, off: 0 });
        let set = self.push(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I8, src: mask });
        self.f.blocks[lane.index()].term = br_imm(ICmpOp::Ne, set, 0, store, next);

        self.cur = store;
        let val = self.push(ty, |dst| Inst::Load { dst, ty, ptr: here, off: bytes as i32 });
        let to = self.sum(at, o);
        self.out(Inst::Store { ty, ptr: to, off: 0, val });
        self.f.blocks[store.index()].term = Terminator::Jump(next);

        self.cur = next;
        let after = self.int_imm(IntBinOp::Add, o, size);
        let in_vector = self.int_imm(IntBinOp::And, after, 15);
        self.f.blocks[next.index()].term = br_imm(ICmpOp::Ne, in_vector, 0, lane, then);
        self.f.blocks[lane.index()].phis[0].args.push((next, after));
        self.f.vec_done.push(o);
    }

    /// Goes to `yes` if the `bytes` bytes at `at` are on one page, else to `no`.
    fn on_one_page(&mut self, at: Val, bytes: u64, yes: BlockId, no: BlockId) {
        let within = self.int_imm(IntBinOp::And, at, PAGE - 1);
        self.f.blocks[self.cur.index()].term = br_imm(ICmpOp::ULe, within, PAGE - bytes, yes, no);
    }

    /// An address: plain arithmetic, see [`Inst::PtrIdx`].
    fn sum(&mut self, lhs: Val, rhs: Val) -> Val {
        self.push(Ty::Ptr, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs, rhs })
    }

    fn cold(&mut self) -> BlockId {
        let b = new_block(self.f);
        self.f.blocks[b.index()].is_cold = true;
        b
    }
}
