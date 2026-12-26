//! Arrays that hold one value everywhere. `[x; N]` arrives as a store of `x` and copies of what is there so far to the
//! place behind it, twice as much each time. Vectors of `x` are written instead: nothing has to be read back.

use super::segment::{Place, Values, View};
use crate::OptTarget;
use crate::ir::{BlockId, Inst, SsaFn, Ty, Val, VecElem};
use crate::scev::Defs;
use crate::vectorize::target::{VecOp, supports};

/// So many bytes are written like this at most. Copies behind them stay as they are.
const MAX: u32 = 256;

/// A store and copies of it, with no other access to memory between them.
struct Fill {
    block: BlockId,
    /// The instructions, in order. The first is the store.
    members: Vec<usize>,
    start: Place,
    ty: Ty,
    val: Val,
    /// The value's bits if it is a constant.
    bits: Option<u64>,
    /// Bytes filled.
    len: u32,
}

/// Returns how many arrays are filled with vectors now.
pub fn run(f: &mut SsaFn, target: OptTarget) -> usize {
    let has_fill_pair = |b: &crate::ir::Block| {
        if b.is_cold {
            return false;
        }
        let (mut has_store, mut has_copy) = (false, false);
        for i in &b.insts {
            match i {
                Inst::Store { .. } | Inst::SlotStore { .. } => has_store = true,
                Inst::MemCpy { .. } | Inst::SlotCopy { .. } => has_copy = true,
                _ => {}
            }
            if has_store && has_copy {
                return true;
            }
        }
        false
    };
    if !f.blocks.iter().any(has_fill_pair) {
        return 0;
    }
    let found = find(f, target);
    // From the back: what comes before keeps its place.
    found.iter().rev().for_each(|fill| write(f, fill, target));
    found.len()
}

fn find(f: &SsaFn, target: OptTarget) -> Vec<Fill> {
    let defs = Defs::new(f);
    let preds = if f.blocks.len() == 1 { vec![Vec::new()] } else { f.preds() };
    let w = View { f, defs: &defs, preds: &preds };
    let mut vals = Values::default();
    let mut found = Vec::new();
    for (b, block) in f.blocks.iter().enumerate().filter(|(_, b)| !b.is_cold) {
        let mut open: Option<Fill> = None;
        let mut close = |open: &mut Option<Fill>| found.extend(open.take().filter(|o| o.len >= 16));
        for (k, i) in block.insts.iter().enumerate() {
            let touched = vals.accesses(&w, i);
            match (touched.as_deref(), &mut open) {
                (Ok([]), _) => {}
                (Ok(&[(false, from, n), (true, to, _)]), Some(o))
                    if distance(&o.start, &from) == Some(0)
                        && distance(&o.start, &to) == Some(o.len as u64)
                        && n <= o.len
                        && n.is_multiple_of(o.ty.bytes())
                        && o.len + n <= MAX =>
                {
                    o.members.push(k);
                    o.len += n;
                }
                _ => {
                    close(&mut open);
                    let (Inst::Store { ty, val, .. } | Inst::SlotStore { ty, val, .. }) = *i else { continue };
                    let can = VecElem::of(ty).is_some_and(|e| supports(target, VecOp::Lane, e));
                    if let (true, Ok(&[(true, start, len)])) = (can, touched.as_deref()) {
                        let bits = match defs.inst(f, val) {
                            Some(&Inst::Const { val, .. }) => Some(val),
                            _ => None,
                        };
                        let block = BlockId(b as u32);
                        open = Some(Fill { block, members: vec![k], start, ty, val, bits, len });
                    }
                }
            }
        }
        close(&mut open);
    }
    found
}

/// How many bytes `b` is behind `a`.
fn distance(a: &Place, b: &Place) -> Option<u64> {
    (a.slot == b.slot).then(|| b.lin.sub(&a.lin)?.sconst()).flatten().map(|d| d as u64)
}

fn write(f: &mut SsaFn, fill: &Fill, target: OptTarget) {
    let elem = VecElem::of(fill.ty).expect("it has lanes");
    let mut new = Vec::new();
    let vec = f.new_val(Ty::V128);
    new.push(match fill.bits {
        Some(bits) if supports(target, VecOp::Const, elem) => {
            let size = elem.bits();
            let one = bits & (u64::MAX >> (64 - size));
            let all = (0..64 / size).fold(0, |all, k| all | one << (k * size));
            Inst::VecConst { dst: vec, lo: all, hi: all }
        }
        _ => Inst::VecSplat { dst: vec, elem, src: fill.val },
    });
    let insts = &f.blocks[fill.block.index()].insts;
    let (ptr, off) = match insts[fill.members[0]] {
        Inst::Store { ptr, off, .. } => (ptr, off),
        Inst::SlotStore { slot, off, .. } => {
            f.slots[slot.index()].escaped = true;
            let ptr = f.new_val(Ty::Ptr);
            new.push(Inst::StackAddr { dst: ptr, slot, off: 0 });
            (ptr, off as i32)
        }
        ref i => unreachable!("{i:?} is no plain store"),
    };
    // (The last vector may overlap the one before.)
    let ends = (16..fill.len).step_by(16).chain([fill.len]);
    new.extend(ends.map(|end| Inst::VecStore { ptr, off: off + end as i32 - 16, val: vec }));
    let insts = &mut f.blocks[fill.block.index()].insts;
    let last = *fill.members.last().expect("the store");
    insts.splice(last..=last, new);
    for &k in fill.members.iter().rev().skip(1) {
        insts.remove(k);
    }
}
