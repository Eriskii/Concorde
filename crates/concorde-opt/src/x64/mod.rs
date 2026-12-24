//! Native `x86_64` System V AMD64 backend for `concorde-opt`.
//!
//! Pipeline (shared Stages 1–4 Fat-LTO SSA + Wave 65 `SsaFn` Superopt feed directly into Stage 5 `x64::compile_fn`):
//! 1. [`isel`]: pattern-matching instruction selector (`SsaFn` -> `X64Func`, SIB addressing, 3-op `lea`, `cmovcc`,
//!    `imul`/`idiv`, dense PIE jump tables, SSE2/SSE4.1 scalar FP & 128-bit `V128` SIMD, SysV AMD64 ABI).
//! 2. [`regalloc`]: 13/14-GPR + 15-XMM CFG-exact `crosses_call` + hole-aware linear-scan register allocator,
//!    2-address tying/coalescing, `ParCopy` cycle resolver, constant/`SlotAddr` rematerialization, 0-byte frameless leaves.
//! 3. [`peep`]: post-regalloc x86_64 peepholes (`xor eax, eax`, redundant `mov`, `test r, r; jz/jnz`,
//!    `sub r, 1; jne` macro-fusion, `[rsp]` store-to-load forwarding).
//! 4. [`emit`]: baseline x86_64 + SSE2/SSE4.1 machine-code byte encoder + byte-offset relocations + DWARF `.eh_frame`.

pub mod check;
pub mod emit;
mod ipra;
pub mod isel;
pub mod mir;
pub mod peep;
pub mod regalloc;
pub mod target;

use concorde_codegen::ir::{NativeCallSite, NativeFn, NativeReloc, NativeUnwind};

use crate::ir::SsaFn;
use crate::timing::scope;
use mir::{X64CompiledFn, X64Reloc};
pub use target::{X64Features, X64Target};

/// Compiles one optimized `SsaFn` to raw [`X64CompiledFn`] bytes (`None` -> seamless fallback to stencils).
pub fn compile_fn_raw(f: &SsaFn, t: &X64Target) -> Option<X64CompiledFn> {
    compile_raw_with(f, t, None)
}

fn compile_raw_with(f: &SsaFn, t: &X64Target, known: Option<&crate::ipra::Clobbers>) -> Option<X64CompiledFn> {
    let time = scope("x64.isel");
    let mut mf = isel::select_fn(f, t)?;
    drop(time);
    if let Some(known) = known {
        ipra::narrow_calls(&mut mf, f.func_id, known);
    }
    check::after("isel", &f.name, &mf, false);
    let time = scope("x64.regalloc");
    if !regalloc::allocate(&mut mf) {
        return None;
    }
    drop(time);
    check::after("regalloc", &f.name, &mf, true);
    let time = scope("x64.peep");
    peep::run(&mut mf);
    drop(time);
    check::after("peep", &f.name, &mf, true);
    let _time = scope("x64.emit");
    let compiled = emit::emit_fn(&mf)?;
    if let Some(known) = known {
        known.publish(f.func_id, ipra::overwritten(&mf, f.func_id, known));
    }
    Some(compiled)
}

/// Converts an [`X64CompiledFn`] into a linker-ready [`NativeFn`] (`bytes` + `X64*` relocs + DWARF unwind info).
pub fn into_native_fn(c: X64CompiledFn) -> NativeFn {
    let relocs = c
        .relocs
        .into_iter()
        .map(|r| match r {
            X64Reloc::Rel32Func { off, func, is_tail } => NativeReloc::X64Rel32Func { off, func, is_tail },
            X64Reloc::GotRel32Ext { off, import, is_tail } => NativeReloc::X64GotRel32Ext { off, import, is_tail },
            X64Reloc::Rel32Rodata { off, ro_off } => NativeReloc::X64Rel32Rodata { off, ro_off },
            X64Reloc::Rel32Data { off, data_off } => NativeReloc::X64Rel32Data { off, data_off },
            X64Reloc::Rel32JumpTable { off, jmptab } => NativeReloc::X64Rel32JumpTable { off, jmptab },
            X64Reloc::TlsLocalExec { off, tlv } => NativeReloc::X64TlsLocalExec { off, tlv },
            X64Reloc::TlsDescGot { off, tlv } => NativeReloc::X64TlsDescGot { off, tlv },
            X64Reloc::TlvDesc { off, tlv } => NativeReloc::X64TlvDesc { off, tlv },
        })
        .collect();
    let call_sites = c
        .call_sites
        .into_iter()
        .map(|cs| NativeCallSite { call_word: cs.call_end_m1, lpad_word: cs.lpad_off, is_catch: cs.is_catch })
        .collect();
    NativeFn {
        words: Vec::new(),
        bytes: c.bytes,
        relocs,
        unwind: NativeUnwind {
            frame_bytes: c.unwind.frame_bytes,
            saved_gpr_mask: c.unwind.saved_gpr_mask,
            saved_fpr_mask: 0,
            has_fp_lr: c.unwind.has_fp,
            frameless: c.unwind.frameless,
        },
        call_sites,
    }
}

/// Compiles one optimized `SsaFn` directly to a linker-ready x86_64 [`NativeFn`] (`None` -> stencil fallback).
pub fn compile_fn(f: &SsaFn, t: &X64Target) -> Option<NativeFn> {
    compile_fn_with(f, t, None)
}

/// [`compile_fn`], told what the calls in `f` overwrite.
pub(crate) fn compile_fn_with(
    f: &SsaFn,
    t: &X64Target,
    clobbers: Option<&crate::ipra::Clobbers>,
) -> Option<NativeFn> {
    compile_raw_with(f, t, clobbers).map(into_native_fn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AbiReg, ICmpOp, Inst, IntBinOp, IntUnOp, Phi, SsaFn, Terminator, Ty};

    fn optimize_o3(f: &mut SsaFn) {
        let cfg = crate::OptConfig::for_mode_target(3, crate::OptTarget::X86_64Linux);
        for _ in 0..2 {
            crate::sccp::run(f);
            crate::gvn::run(f, cfg.opt_mode);
            crate::mem_opt::run(f);
            crate::loop_opt::run(f, &cfg);
        }
        crate::sccp::run(f);
        crate::gvn::run(f, cfg.opt_mode);
        crate::layout::order_blocks(f);
    }

    fn build_clamp_select_loop() -> SsaFn {
        let mut f = SsaFn::new(0, "clamp_select_loop".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_load = f.new_block();
        let b_lo = f.new_block();
        let b_mid = f.new_block();
        let b_hi = f.new_block();
        let b_else = f.new_block();
        let b_cmerge = f.new_block();
        let b_neg = f.new_block();
        let b_abs_merge = f.new_block();
        let b_exit = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let v = f.new_val(Ty::I64);
        let c_lo = f.new_val(Ty::I64);
        let c_hi = f.new_val(Ty::I64);
        let c = f.new_val(Ty::I64);
        let neg_c = f.new_val(Ty::I64);
        let abs_v = f.new_val(Ty::I64);
        let sh = f.new_val(Ty::I64);
        let xr = f.new_val(Ty::I64);
        let acc_n = f.new_val(Ty::I64);
        let iv_n = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, z), (b_abs_merge, iv_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, z), (b_abs_merge, acc_n)] },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: len,
            then_bb: b_load,
            else_bb: b_exit,
        };
        f.blocks[b_load.index()].insts = vec![Inst::LoadIdx { dst: v, ty: Ty::I64, base: ptr, idx: iv, scale: 3 }];
        f.blocks[b_load.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SLt,
            lhs: v,
            imm: (-500i64) as u64,
            then_bb: b_lo,
            else_bb: b_mid,
        };
        f.blocks[b_lo.index()].insts = vec![Inst::Const { dst: c_lo, ty: Ty::I64, val: (-500i64) as u64 }];
        f.blocks[b_lo.index()].term = Terminator::Jump(b_cmerge);
        f.blocks[b_mid.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SGt,
            lhs: v,
            imm: 500,
            then_bb: b_hi,
            else_bb: b_else,
        };
        f.blocks[b_hi.index()].insts = vec![Inst::Const { dst: c_hi, ty: Ty::I64, val: 500 }];
        f.blocks[b_hi.index()].term = Terminator::Jump(b_cmerge);
        f.blocks[b_else.index()].term = Terminator::Jump(b_cmerge);
        f.blocks[b_cmerge.index()].phis = vec![Phi {
            dst: c,
            ty: Ty::I64,
            args: vec![(b_lo, c_lo), (b_hi, c_hi), (b_else, v)],
        }];
        f.blocks[b_cmerge.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SLt,
            lhs: c,
            imm: 0,
            then_bb: b_neg,
            else_bb: b_abs_merge,
        };
        f.blocks[b_neg.index()].insts = vec![Inst::IntUn { dst: neg_c, ty: Ty::I64, op: IntUnOp::Neg, src: c }];
        f.blocks[b_neg.index()].term = Terminator::Jump(b_abs_merge);
        f.blocks[b_abs_merge.index()].phis = vec![Phi {
            dst: abs_v,
            ty: Ty::I64,
            args: vec![(b_neg, neg_c), (b_cmerge, c)],
        }];
        f.blocks[b_abs_merge.index()].insts = vec![
            Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::AShr, lhs: c, imm: 3 },
            Inst::IntBin { dst: xr, ty: Ty::I64, op: IntBinOp::Xor, lhs: abs_v, rhs: sh },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: xr },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_abs_merge.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f
    }

    fn build_fxhash_mix() -> SsaFn {
        let mut f = SsaFn::new(1, "fxhash_mix".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        let n = f.new_val(Ty::I64);
        let seed = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let h = f.new_val(Ty::I64);
        let x = f.new_val(Ty::I64);
        let h_next = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, seed)];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: seed, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, c0), (b_body, iv_next)] },
            Phi { dst: h, ty: Ty::I64, args: vec![(b_pre, seed), (b_body, h_next)] },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: n,
            then_bb: b_body,
            else_bb: b_exit,
        };
        f.blocks[b_body.index()].insts = vec![
            Inst::IntBin { dst: x, ty: Ty::I64, op: IntBinOp::Xor, lhs: h, rhs: iv },
            Inst::IntBinImm { dst: h_next, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, imm: 0x517c_c1b7_2722_0a95 },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h)]);
        f
    }

    fn build_tco_collatz() -> SsaFn {
        let mut f = SsaFn::new(2, "tco_collatz_sum".into());
        let b0 = f.new_block();
        let b_done = f.new_block();
        let b_step = f.new_block();
        let n = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let bit = f.new_val(Ty::I64);
        let is_even = f.new_val(Ty::I8);
        let half = f.new_val(Ty::I64);
        let n3 = f.new_val(Ty::I64);
        let odd = f.new_val(Ty::I64);
        let chosen = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);
        let n_next = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, acc)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: acc, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: n,
            imm: 0,
            then_bb: b_done,
            else_bb: b_step,
        };
        f.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f.blocks[b_step.index()].insts = vec![
            Inst::IntBinImm { dst: bit, ty: Ty::I64, op: IntBinOp::And, lhs: n, imm: 1 },
            Inst::ICmpImm { dst: is_even, ty: Ty::I64, op: ICmpOp::Eq, lhs: bit, imm: 0 },
            Inst::IntBinImm { dst: half, ty: Ty::I64, op: IntBinOp::LShr, lhs: n, imm: 1 },
            Inst::IntBinImm { dst: n3, ty: Ty::I64, op: IntBinOp::Mul, lhs: n, imm: 3 },
            Inst::IntBinImm { dst: odd, ty: Ty::I64, op: IntBinOp::Add, lhs: n3, imm: 1 },
            Inst::Select { dst: chosen, ty: Ty::I64, cond: is_even, tval: half, fval: odd },
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: chosen },
            Inst::IntBinImm { dst: n_next, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 1 },
        ];
        f.blocks[b_step.index()].term = Terminator::TailCall {
            target: crate::ir::CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, n_next), (AbiReg::Gpr(1), Ty::I64, acc_next)],
        };
        f
    }

    #[test]
    fn wave74_x64_compute_bench_kernels_compact_frameless_and_sse41() {
        let mut f_clamp = build_clamp_select_loop();
        optimize_o3(&mut f_clamp);
        let mut mf_clamp = isel::select_fn(&f_clamp, &X64Target::MACOS).expect("isel clamp");
        assert!(regalloc::allocate(&mut mf_clamp));
        peep::run(&mut mf_clamp);
        let c_clamp = emit::emit_fn(&mf_clamp).expect("emit clamp");
        // `X64Target::MACOS` targets SSE4.1 (not SSE4.2), so `i64` vector `pcmpgtq` (`66 0F 38 37`) must NOT be emitted.
        let has_pcmpgtq = c_clamp.bytes.windows(4).any(|w| w == [0x66, 0x0F, 0x38, 0x37]);
        assert!(!has_pcmpgtq, "SSE4.1 target must not emit SSE4.2 pcmpgtq");
        let choices = |b: &crate::ir::Block| {
            let mut n = 0;
            b.for_each_succ(|_| n += 1);
            b.loop_depth > 0 && n > 1
        };
        let branches = f_clamp.blocks.iter().filter(|b| choices(b)).count();
        assert!(c_clamp.unwind.frameless && c_clamp.unwind.frame_bytes == 0, "clamp_select_loop must be 0B frameless");
        assert!(c_clamp.unwind.saved_gpr_mask.count_ones() <= 1, "clamp_select_loop needs few registers");
        assert!(branches <= 2, "clamp_select_loop must choose without branches, got {branches}");
        assert!(
            c_clamp.bytes.len() <= 620,
            "clamp_select_loop x86_64 code size regressed: {} B (expected <= 620 B)",
            c_clamp.bytes.len()
        );

        let mut f_fx = build_fxhash_mix();
        optimize_o3(&mut f_fx);
        let mut mf_fx = isel::select_fn(&f_fx, &X64Target::MACOS).expect("isel fxhash");
        assert!(regalloc::allocate(&mut mf_fx));
        peep::run(&mut mf_fx);
        let c_fx = emit::emit_fn(&mf_fx).expect("emit fxhash");
        let loop_movabs = mf_fx
            .blocks
            .iter()
            .filter(|b| b.loop_depth >= 1)
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, mir::X64Inst::MovImm { is64: true, val, .. } if *val > u32::MAX as u64))
            .count();
        assert!(c_fx.unwind.frameless && c_fx.unwind.frame_bytes == 0, "fxhash_mix must be 0B frameless");
        assert_eq!(loop_movabs, 0, "64-bit hash multiplier must be hoisted out of the hot loop");
        assert!(
            c_fx.bytes.len() <= 160,
            "fxhash_mix x86_64 code size regressed: {} B (expected <= 160 B)",
            c_fx.bytes.len()
        );

        let mut f_col = build_tco_collatz();
        optimize_o3(&mut f_col);
        let mut mf_col = isel::select_fn(&f_col, &X64Target::MACOS).expect("isel collatz");
        assert!(regalloc::allocate(&mut mf_col));
        peep::run(&mut mf_col);
        let c_col = emit::emit_fn(&mf_col).expect("emit collatz");
        assert!(c_col.unwind.frameless && c_col.unwind.frame_bytes == 0, "tco_collatz_sum must be 0B frameless");
        assert!(
            c_col.unwind.saved_gpr_mask.count_ones() <= 1,
            "tco_collatz_sum should save at most 1 callee-saved GPR, got {:#x}",
            c_col.unwind.saved_gpr_mask
        );
        assert!(
            c_col.bytes.len() <= 240,
            "tco_collatz_sum x86_64 code size regressed: {} B (expected <= 240 B)",
            c_col.bytes.len()
        );
    }

    #[test]
    fn wave75_x64_rotate_idiom_compound_lea_vec_zero_and_real_fxhash() {
        // 1. Rotate idiom `(x << 5) | (x >> 59)`, compound `3*x + 1` (`lea [x + x*2 + 1]`),
        //    `(a + b*4) + 16` (`lea [a + b*4 + 16]`), and `VecSplat(0)` (`pxor`).
        let mut f = SsaFn::new(10, "w75_idioms".into());
        let b0 = f.new_block();
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let shl = f.new_val(Ty::I64);
        let shr = f.new_val(Ty::I64);
        let rot = f.new_val(Ty::I64);
        let m3 = f.new_val(Ty::I64);
        let m3p1 = f.new_val(Ty::I64);
        let y4 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        let z0 = f.new_val(Ty::I64);
        let vz = f.new_val(Ty::V128);
        let red = f.new_val(Ty::I64);
        let out_v = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: shl, ty: Ty::I64, op: IntBinOp::Shl, lhs: x, imm: 5 },
            Inst::IntBinImm { dst: shr, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 59 },
            Inst::IntBin { dst: rot, ty: Ty::I64, op: IntBinOp::Or, lhs: shl, rhs: shr },
            Inst::IntBinImm { dst: m3, ty: Ty::I64, op: IntBinOp::Mul, lhs: rot, imm: 3 },
            Inst::IntBinImm { dst: m3p1, ty: Ty::I64, op: IntBinOp::Add, lhs: m3, imm: 1 },
            Inst::IntBinImm { dst: y4, ty: Ty::I64, op: IntBinOp::Shl, lhs: y, imm: 2 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: m3p1, rhs: y4 },
            Inst::IntBinImm { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, imm: 16 },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::VecSplat { dst: vz, elem: crate::ir::VecElem::I64, src: z0 },
            Inst::VecReduceAdd { dst: red, dst_ty: Ty::I64, elem: crate::ir::VecElem::I64, vec: vz },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Xor, lhs: s2, rhs: red },
            Inst::Copy { dst: out_v, ty: Ty::I64, src: res },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_v)]);
        let mut mf = isel::select_fn(&f, &X64Target::MACOS).expect("isel w75_idioms");
        assert!(regalloc::allocate(&mut mf));
        peep::run(&mut mf);
        let insts = &mf.blocks[0].insts;
        assert!(
            insts.iter().any(|i| matches!(i, mir::X64Inst::ShiftImm { op: mir::X64ShiftOp::Rol, amt: 5, .. })),
            "expected native `rol reg, 5`: {insts:?}"
        );
        assert!(
            insts.iter().any(|i| matches!(i, mir::X64Inst::Lea { mem: mir::X64Mem::Sib { scale: 2, disp: 1, .. }, .. })),
            "expected compound `lea [r + r*2 + 1]`: {insts:?}"
        );
        assert!(
            insts.iter().any(|i| matches!(i, mir::X64Inst::Lea { mem: mir::X64Mem::Sib { scale: 4, disp: 16, .. }, .. })),
            "expected compound `lea [a + b*4 + 16]`: {insts:?}"
        );
        assert!(
            insts.iter().any(|i| matches!(i, mir::X64Inst::VecConst { all_ones: false, .. })),
            "expected 0-cycle `pxor` VecConst for VecSplat(0): {insts:?}"
        );
        let c = emit::emit_fn(&mf).expect("emit w75_idioms");
        assert!(c.unwind.frameless && c.unwind.frame_bytes == 0);

        // 2. Full `compute_bench::fxhash_mix` with `rotate_left(5)`, `x / 13`, `x % 7`, `0x517cc1b727220a95`!
        let mut f_real = SsaFn::new(11, "real_fxhash_mix".into());
        let b_pre = f_real.new_block();
        let b_hdr = f_real.new_block();
        let b_body = f_real.new_block();
        let b_exit = f_real.new_block();
        let n = f_real.new_val(Ty::I64);
        let seed = f_real.new_val(Ty::I64);
        let c0 = f_real.new_val(Ty::I64);
        let iv = f_real.new_val(Ty::I64);
        let h = f_real.new_val(Ty::I64);
        let r_l = f_real.new_val(Ty::I64);
        let r_r = f_real.new_val(Ty::I64);
        let rot = f_real.new_val(Ty::I64);
        let d13 = f_real.new_val(Ty::I64);
        let m7 = f_real.new_val(Ty::I64);
        let mix = f_real.new_val(Ty::I64);
        let x1 = f_real.new_val(Ty::I64);
        let x2 = f_real.new_val(Ty::I64);
        let h_next = f_real.new_val(Ty::I64);
        let iv_next = f_real.new_val(Ty::I64);
        f_real.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, seed)];
        f_real.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: seed, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ];
        f_real.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f_real.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, c0), (b_body, iv_next)] },
            Phi { dst: h, ty: Ty::I64, args: vec![(b_pre, seed), (b_body, h_next)] },
        ];
        f_real.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: n,
            then_bb: b_body,
            else_bb: b_exit,
        };
        f_real.blocks[b_body.index()].insts = vec![
            Inst::IntBinImm { dst: r_l, ty: Ty::I64, op: IntBinOp::Shl, lhs: h, imm: 5 },
            Inst::IntBinImm { dst: r_r, ty: Ty::I64, op: IntBinOp::LShr, lhs: h, imm: 59 },
            Inst::IntBin { dst: rot, ty: Ty::I64, op: IntBinOp::Or, lhs: r_l, rhs: r_r },
            Inst::IntBinImm { dst: d13, ty: Ty::I64, op: IntBinOp::UDiv, lhs: iv, imm: 13 },
            Inst::IntBinImm { dst: m7, ty: Ty::I64, op: IntBinOp::URem, lhs: iv, imm: 7 },
            Inst::IntBin { dst: mix, ty: Ty::I64, op: IntBinOp::Add, lhs: d13, rhs: m7 },
            Inst::IntBin { dst: x1, ty: Ty::I64, op: IntBinOp::Xor, lhs: rot, rhs: mix },
            Inst::IntBin { dst: x2, ty: Ty::I64, op: IntBinOp::Xor, lhs: x1, rhs: iv },
            Inst::IntBinImm { dst: h_next, ty: Ty::I64, op: IntBinOp::Mul, lhs: x2, imm: 0x517c_c1b7_2722_0a95 },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f_real.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f_real.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h)]);

        optimize_o3(&mut f_real);
        let mut mf_real = isel::select_fn(&f_real, &X64Target::MACOS).expect("isel real_fxhash");
        assert!(regalloc::allocate(&mut mf_real));
        peep::run(&mut mf_real);
        let c_real = emit::emit_fn(&mf_real).expect("emit real_fxhash");
        let has_rot = mf_real.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(i, mir::X64Inst::ShiftImm { op: mir::X64ShiftOp::Rol | mir::X64ShiftOp::Ror, .. })
        });
        let loop_movabs = mf_real
            .blocks
            .iter()
            .filter(|b| b.loop_depth >= 1)
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, mir::X64Inst::MovImm { is64: true, val, .. } if *val > u32::MAX as u64))
            .count();
        assert!(has_rot, "real_fxhash_mix must emit native `rol`/`ror`");
        assert_eq!(loop_movabs, 0, "all 3 64-bit magic/hash constants must be hoisted out of the hot loop");
        assert!(c_real.unwind.frameless && c_real.unwind.frame_bytes == 0, "real_fxhash_mix must be 0B frameless");
    }
}
