//! Room for the walks that call themselves for every block below another one in the dominator tree (`gvn`, `mem_opt`): a
//! function of 2,000 `if`s in a row is as deep as that, and the threads of the pool have 2 MiB.

/// Blocks up to which a thread of the pool has room: a level takes about 1.2 KiB there, and much more in a debug build.
const SHALLOW: usize = if cfg!(debug_assertions) { 32 } else { 512 };
/// The room for each block of a larger function (it only costs memory where it is used).
const PER_BLOCK: usize = if cfg!(debug_assertions) { 64 << 10 } else { 8 << 10 };

/// Runs `walk` over a function of `blocks` blocks, on a thread of its own if it has many.
pub fn walk<R: Send>(blocks: usize, walk: impl FnOnce() -> R + Send) -> R {
    if blocks <= SHALLOW {
        return walk();
    }
    std::thread::scope(|s| {
        let t = std::thread::Builder::new().name("concorde-deep".into()).stack_size((4 << 20) + blocks * PER_BLOCK);
        let t = t.spawn_scoped(s, walk).expect("a thread with a larger stack");
        t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
    })
}

#[cfg(test)]
mod tests {
    use crate::ir::*;

    /// `n` times `if x & i != 0 { *p = x } x += *p`, each `if` below the one before.
    fn branches(n: usize) -> SsaFn {
        let mut f = SsaFn::new(0, "branches".into());
        let (p, x) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, x)];
        let mut at = f.new_block();
        f.blocks[at.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        let mut last = x;
        for i in 0..n {
            let (then, next) = (f.new_block(), f.new_block());
            let (bit, load, sum) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            let imm = (1 + i % 1000) as _;
            f.blocks[at.index()].insts.push(Inst::IntBinImm { dst: bit, ty: Ty::I64, op: IntBinOp::And, lhs: last, imm });
            f.blocks[at.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: bit, imm: 0, then_bb: then, else_bb: next };
            f.blocks[then.index()].insts = vec![Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: last }];
            f.blocks[then.index()].term = Terminator::Jump(next);
            f.blocks[next.index()].insts = vec![
                Inst::Load { dst: load, ty: Ty::I64, ptr: p, off: 0 },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: last, rhs: load },
            ];
            (at, last) = (next, sum);
        }
        f.blocks[at.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, last)]);
        f
    }

    /// On a thread as those of the pool, and up to the most instructions the two passes take.
    #[test]
    fn many_branches_in_a_row_do_not_overflow_the_stack() {
        for n in [100, 2_000, 20_000] {
            let mut f = branches(n);
            let small = std::thread::Builder::new().stack_size(2 << 20);
            let done = small.spawn(move || {
                crate::gvn::run(&mut f, 2);
                crate::mem_opt::run(&mut f);
                f.verify().map(|()| f.blocks.len())
            });
            assert!(done.unwrap().join().unwrap().is_ok(), "{n}");
        }
    }
}
