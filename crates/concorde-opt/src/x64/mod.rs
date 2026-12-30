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
pub mod tpde_x64;

use concorde_codegen::ir::{NativeCallSite, NativeFn, NativeReloc, NativeUnwind};

use crate::ir::SsaFn;
use crate::timing::scope;
use mir::{X64CompiledFn, X64Reloc};
pub use target::{X64Features, X64Target};

/// Compiles one optimized `SsaFn` to raw [`X64CompiledFn`] bytes (`None` -> seamless fallback to stencils).
pub fn compile_fn_raw(f: &SsaFn, t: &X64Target) -> Option<X64CompiledFn> {
    compile_raw_with_context_pin(f, t, None, None)
}

/// [`compile_fn_raw`] with I-02 Interprocedural Context Register Pinning (`r15`/`r14`).
pub fn compile_fn_raw_with_context_pin(
    f: &SsaFn,
    t: &X64Target,
    ctx_pin: Option<&crate::prefetch::ContextPinPlan>,
) -> Option<X64CompiledFn> {
    compile_raw_with_context_pin(f, t, None, ctx_pin)
}

fn compile_raw_with_context_pin(
    f: &SsaFn,
    t: &X64Target,
    known: Option<&crate::ipra::Clobbers>,
    ctx_pin: Option<&crate::prefetch::ContextPinPlan>,
) -> Option<X64CompiledFn> {
    let pin_info = ctx_pin.map(|p| p.info_for(f.func_id)).unwrap_or_default();
    let time = scope("x64.isel");
    let mut mf = isel::select_fn_with_context_pin(f, t, ctx_pin)?;
    drop(time);
    if let Some(known) = known {
        ipra::narrow_calls(&mut mf, f.func_id, known);
    }
    check::after("isel", &f.name, &mf, false);
    let reserved_gpr = pin_info.total_reserved_gpr_mask_u16();
    let pinned_save_gpr = (pin_info.total_save_gpr_mask() & 0xFFFF) as u16;
    let time = scope("x64.regalloc");
    if !regalloc::allocate_with_reserved(&mut mf, reserved_gpr, pinned_save_gpr) {
        return None;
    }
    drop(time);
    check::after("regalloc", &f.name, &mf, true);
    let time = scope("x64.peep");
    peep::run(&mut mf);
    drop(time);
    check::after("peep", &f.name, &mf, true);
    let _time = scope("x64.emit");
    let compiled = emit::emit_fn_with_cold_split(&mf, !t.macos)?;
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
    compile_raw_with_context_pin(f, t, clobbers, None).map(into_native_fn)
}

/// [`compile_fn_with`] with I-02 Interprocedural Context Register Pinning (`r15`/`r14`).
pub(crate) fn compile_fn_with_context_pin(
    f: &SsaFn,
    t: &X64Target,
    clobbers: Option<&crate::ipra::Clobbers>,
    ctx_pin: Option<&crate::prefetch::ContextPinPlan>,
) -> Option<NativeFn> {
    compile_raw_with_context_pin(f, t, clobbers, ctx_pin).map(into_native_fn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AbiReg, BlockId, ICmpOp, Inst, IntBinOp, IntUnOp, Phi, SsaFn, Terminator, Ty, Val};

    fn new_vals<const N: usize>(f: &mut SsaFn, ty: Ty) -> [Val; N] {
        std::array::from_fn(|_| f.new_val(ty))
    }

    fn new_blocks<const N: usize>(f: &mut SsaFn) -> [BlockId; N] {
        std::array::from_fn(|_| f.new_block())
    }

    pub(super) fn run_rosetta_code_pub(tag: &str, names: &[&str], native_fns: Vec<Option<NativeFn>>) -> Option<i32> {
        run_rosetta_code(tag, names, native_fns)
    }

    fn run_rosetta_code(tag: &str, names: &[&str], native_fns: Vec<Option<NativeFn>>) -> Option<i32> {
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::x86::compile_macho_bytes;
        use concorde_gpu::MetalContext;
        use std::process::Command;

        if !Command::new("/usr/bin/arch").args(["-x86_64", "/usr/bin/true"]).status().is_ok_and(|s| s.success()) {
            return None;
        }
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: names.len(), blocks: 0 }).unwrap();
        m.n_funcs = names.len();
        m.entry_func = 0;
        m.names = names.iter().map(|s| (*s).into()).collect();
        m.native_fns = native_fns;
        let (bytes, _) = compile_macho_bytes(&m, tag, false, false, None).expect("Mach-O x86_64 emit");
        let exe = std::env::temp_dir().join(format!("concorde_{tag}_{}", std::process::id()));
        std::fs::write(&exe, &bytes).unwrap();
        let _ = Command::new("/bin/chmod").args(["+x", exe.to_str().unwrap()]).status();
        let out = Command::new("/usr/bin/arch").args(["-x86_64", exe.to_str().unwrap()]).output().unwrap();
        let _ = std::fs::remove_file(&exe);
        Some(out.status.code().unwrap_or(-1))
    }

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
        let [b_pre, b_hdr, b_load, b_lo, b_mid, b_hi, b_else, b_cmerge, b_neg, b_abs_merge] = new_blocks(&mut f);
        let b_exit = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let [len, z, iv, acc, v, c_lo, c_hi, c, neg_c, abs_v] = new_vals(&mut f, Ty::I64);
        let [sh, xr, acc_n, iv_n] = new_vals(&mut f, Ty::I64);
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
        let [b_pre, b_hdr, b_body, b_exit] = new_blocks(&mut f);
        let [n, seed, c0, iv, h, x, h_next, iv_next] = new_vals(&mut f, Ty::I64);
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
        let [b0, b_done, b_step] = new_blocks(&mut f);
        let [n, acc, bit] = new_vals(&mut f, Ty::I64);
        let is_even = f.new_val(Ty::I8);
        let [half, n3, odd, chosen, acc_next, n_next] = new_vals(&mut f, Ty::I64);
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
        let internal_choices = |b: &crate::ir::Block| {
            let mut in_loop = 0;
            b.for_each_succ(|s| {
                if f_clamp.blocks[s.index()].loop_depth >= b.loop_depth {
                    in_loop += 1;
                }
            });
            b.loop_depth > 0 && in_loop > 1
        };
        let branches = f_clamp.blocks.iter().filter(|b| internal_choices(b)).count();
        assert!(c_clamp.unwind.frameless && c_clamp.unwind.frame_bytes == 0, "clamp_select_loop must be 0B frameless");
        assert!(c_clamp.unwind.saved_gpr_mask.count_ones() <= 1, "clamp_select_loop needs few registers");
        assert_eq!(branches, 0, "clamp_select_loop must choose without internal loop branches, got {branches}");
        // Vectorized 2-lane `I64` SSE4.1 loop (with pure-SSE2 `pcmpgtq` emulation on SSE4.1 `MACOS`) + scalar tail.
        assert!(
            c_clamp.bytes.len() <= 800,
            "clamp_select_loop x86_64 code size regressed: {} B (expected <= 800 B)",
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
        // `tco_collatz_sum` is now auto-vectorized into a 4-accum SSE4.1 loop (staying frameless with <= 1 saved GPR).
        assert!(
            c_col.unwind.frameless,
            "tco_collatz_sum must stay frameless, got unwind={:?} bytes={}",
            c_col.unwind,
            c_col.bytes.len()
        );
        assert!(
            c_col.unwind.saved_gpr_mask.count_ones() <= 1,
            "tco_collatz_sum should save at most 1 callee-saved GPR, got {:#x}",
            c_col.unwind.saved_gpr_mask
        );
        assert!(
            c_col.bytes.len() <= 1024,
            "tco_collatz_sum x86_64 code size regressed: {} B (expected <= 1024 B)",
            c_col.bytes.len()
        );
    }

    #[test]
    fn wave75_x64_rotate_idiom_compound_lea_vec_zero_and_real_fxhash() {
        // 1. Rotate idiom `(x << 5) | (x >> 59)`, compound `3*x + 1` (`lea [x + x*2 + 1]`),
        //    `(a + b*4) + 16` (`lea [a + b*4 + 16]`), and `VecSplat(0)` (`pxor`).
        let mut f = SsaFn::new(10, "w75_idioms".into());
        let b0 = f.new_block();
        let [x, y, shl, shr, rot, m3, m3p1, y4, s1, s2] = new_vals(&mut f, Ty::I64);
        let [res, z0] = new_vals(&mut f, Ty::I64);
        let vz = f.new_val(Ty::V128);
        let [red, out_v] = new_vals(&mut f, Ty::I64);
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
        let [b_pre, b_hdr, b_body, b_exit] = new_blocks(&mut f_real);
        let [n, seed, c0, iv, h, r_l, r_r, rot, d13, m7] = new_vals(&mut f_real, Ty::I64);
        let [mix, x1, x2, h_next, iv_next] = new_vals(&mut f_real, Ty::I64);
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

    #[test]
    fn wave106_x64_mem_folding_branch_fusion_zext_and_select_fcmp() {
        use crate::ir::{FCmpOp, IntUnOp, VecElem, VecUnOp};

        // 1. Memory-operand `CmpMemImm`, `TestMemImm`, `StoreImm`, `(x<<1)+d -> lea [x+x*1+d]`,
        //    `Select(ICmp, 1, 0) -> SetCc`, and `Select(FCmp Lt)` -> swapped `UComi + CMov(A)`.
        let mut f = SsaFn::new(106, "w106_mem_fold".into());
        let [b0, b_hit, b_miss] = new_blocks(&mut f);
        let p = f.new_val(Ty::Ptr);
        let x = f.new_val(Ty::I64);
        let [fa, fb] = new_vals(&mut f, Ty::F64);
        let v_byte = f.new_val(Ty::I8);
        let [v_masked, v_zext, v_shl, v_lea, c42, c1, c0, v_cmp, v_sel_bool, v_fcmp] = new_vals(&mut f, Ty::I64);
        let [v_fsel, v_sum, v_mask_load, v_and_mask] = new_vals(&mut f, Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p),
            (AbiReg::Gpr(1), Ty::I64, x),
            (AbiReg::Fpr(0), Ty::F64, fa),
            (AbiReg::Fpr(1), Ty::F64, fb),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: fa, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            Inst::Param { dst: fb, ty: Ty::F64, reg: AbiReg::Fpr(1) },
            Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
            Inst::Store { ptr: p, off: 8, val: c42, ty: Ty::I64 },
            Inst::Load { dst: v_mask_load, ptr: p, off: 16, ty: Ty::I64 },
            Inst::IntBinImm { dst: v_and_mask, ty: Ty::I64, op: IntBinOp::And, lhs: v_mask_load, imm: 0x10 },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: v_and_mask, then_bb: b_hit, else_bb: b_miss };

        f.blocks[b_hit.index()].insts = vec![
            Inst::Load { dst: v_byte, ptr: p, off: 0, ty: Ty::I8 },
            // Redundant zero-extend + low-bit mask on already zero-extended I8 load:
            Inst::ZExt { dst: v_zext, src: v_byte, src_ty: Ty::I8, dst_ty: Ty::I64 },
            Inst::IntBinImm { dst: v_masked, ty: Ty::I64, op: IntBinOp::And, lhs: v_zext, imm: 0xFF },
            Inst::IntBinImm { dst: v_shl, ty: Ty::I64, op: IntBinOp::Shl, lhs: x, imm: 1 },
            Inst::IntBinImm { dst: v_lea, ty: Ty::I64, op: IntBinOp::Add, lhs: v_shl, imm: 7 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::ICmp { dst: v_cmp, ty: Ty::I64, op: ICmpOp::ULt, lhs: v_masked, rhs: v_lea },
            Inst::Select { dst: v_sel_bool, ty: Ty::I64, cond: v_cmp, tval: c1, fval: c0 },
            Inst::FCmp { dst: v_fcmp, ty: Ty::F64, op: FCmpOp::Lt, lhs: fa, rhs: fb },
            Inst::Select { dst: v_fsel, ty: Ty::I64, cond: v_fcmp, tval: v_lea, fval: v_masked },
            Inst::IntBin { dst: v_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: v_sel_bool, rhs: v_fsel },
        ];
        f.blocks[b_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_sum)]);
        f.blocks[b_miss.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x)]);

        let mut mf = isel::select_fn(&f, &X64Target::LINUX).expect("isel w106_mem_fold");
        assert!(regalloc::allocate(&mut mf));
        peep::run(&mut mf);
        assert_eq!(check::undefined_read(&mf), None);
        assert_eq!(check::lost_flags(&mf), None);

        let b0_insts = &mf.blocks[0].insts;
        assert!(
            b0_insts.iter().any(|i| matches!(i, mir::X64Inst::StoreImm { imm: 42, .. })),
            "expected folded `StoreImm` for constant store: {b0_insts:?}"
        );
        assert!(
            b0_insts.iter().any(|i| matches!(i, mir::X64Inst::TestMemImm { imm: 0x10, .. })),
            "expected folded `TestMemImm` for `(load & 0x10) != 0`: {b0_insts:?}"
        );
        let hit_insts: Vec<_> = mf.blocks.iter().flat_map(|b| &b.insts).collect();
        assert!(
            hit_insts.iter().any(|i| matches!(i, mir::X64Inst::Lea { mem: mir::X64Mem::Sib { scale: 1, disp: 7, .. }, .. })),
            "expected `(x << 1) + 7 -> lea [x + x*1 + 7]`: {hit_insts:?}"
        );
        assert!(
            hit_insts.iter().any(|i| matches!(i, mir::X64Inst::CMov { cc: mir::X64Cc::A, .. })),
            "expected NaN-exact `Select(FCmp Lt)` -> swapped `UComi + CMov(A)`: {hit_insts:?}"
        );
        assert!(
            !hit_insts.iter().any(|i| matches!(i, mir::X64Inst::AluImm { op: mir::X64AluOp::And, imm: 0xFF, .. })),
            "redundant `& 0xFF` after I8 load must be eliminated by `zext_bits`: {hit_insts:?}"
        );
        let c = emit::emit_fn(&mf).expect("emit w106_mem_fold");
        assert!(c.unwind.frameless && c.unwind.frame_bytes == 0);

        // 2. Feature-gated `Popcnt`, `Lzcnt`, `Tzcnt` + pure-SSE2 `VecAnyTrue`, `VecFirstTrue`, `ExtLoU/ExtHiS`.
        let mut fv = SsaFn::new(107, "w106_simd_and_bmi".into());
        let vb0 = fv.new_block();
        let a = fv.new_val(Ty::I64);
        let vp = fv.new_val(Ty::Ptr);
        let [pc, lz, rb, tz] = new_vals(&mut fv, Ty::I64);
        let [v1, v2, v3] = new_vals(&mut fv, Ty::V128);
        let [any_m, any_b, ft8, ft32, t1, t2, t3, t4, t5, t6] = new_vals(&mut fv, Ty::I64);
        fv.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::Ptr, vp)];
        fv.blocks[vb0.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: vp, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::IntUn { dst: pc, ty: Ty::I64, op: IntUnOp::Popcnt, src: a },
            Inst::IntUn { dst: lz, ty: Ty::I64, op: IntUnOp::Clz, src: a },
            Inst::IntUn { dst: rb, ty: Ty::I64, op: IntUnOp::Rbit, src: a },
            Inst::IntUn { dst: tz, ty: Ty::I64, op: IntUnOp::Clz, src: rb },
            Inst::VecLoad { dst: v1, ptr: vp, off: 0 },
            Inst::VecUn { dst: v2, elem: VecElem::I8, op: VecUnOp::ExtLoU, src: v1 },
            Inst::VecUn { dst: v3, elem: VecElem::I16, op: VecUnOp::ExtHiS, src: v2 },
            Inst::VecAnyTrue { dst: any_m, vec: v1 },
            Inst::VecAnyTrue { dst: any_b, vec: v3 },
            Inst::VecFirstTrue { dst: ft8, elem: VecElem::I8, mask: v1 },
            Inst::VecFirstTrue { dst: ft32, elem: VecElem::I32, mask: v3 },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: pc, rhs: lz },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: tz },
            Inst::IntBin { dst: t3, ty: Ty::I64, op: IntBinOp::Add, lhs: t2, rhs: any_m },
            Inst::IntBin { dst: t4, ty: Ty::I64, op: IntBinOp::Add, lhs: t3, rhs: any_b },
            Inst::IntBin { dst: t5, ty: Ty::I64, op: IntBinOp::Add, lhs: t4, rhs: ft8 },
            Inst::IntBin { dst: t6, ty: Ty::I64, op: IntBinOp::Add, lhs: t5, rhs: ft32 },
        ];
        fv.blocks[vb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, t6)]);

        let target_bmi = X64Target {
            features: X64Features::POPCNT.with(X64Features::LZCNT).with(X64Features::BMI1),
            ..X64Target::LINUX
        };
        let mut mfv = isel::select_fn(&fv, &target_bmi).expect("isel w106_simd_and_bmi");
        assert!(regalloc::allocate(&mut mfv));
        peep::run(&mut mfv);
        assert_eq!(check::undefined_read(&mfv), None);
        assert_eq!(check::lost_flags(&mfv), None);
        let cv = emit::emit_fn(&mfv).expect("emit w106_simd_and_bmi");
        // Verify hardware `popcnt` (`F3 [REX] 0F B8`), `lzcnt` (`F3 [REX] 0F BD`), `tzcnt` (`F3 [REX] 0F BC`)
        // AND SSE2 `pmovmskb` (`66 [REX] 0F D7`) + `punpcklbw` (`66 [REX] 0F 60`) + `punpckhwd` (`66 [REX] 0F 69`)!
        assert!(
            cv.bytes.windows(3).any(|w| w[0] == 0xF3 && (w[1] & 0xF0) == 0x40 && w[2] == 0x0F),
            "expected F3 REX 0F (popcnt/lzcnt/tzcnt): {:02X?}",
            cv.bytes
        );
        assert!(cv.bytes.windows(2).any(|w| w == [0x0F, 0xB8]), "expected hardware popcnt opcode 0F B8");
        assert!(cv.bytes.windows(2).any(|w| w == [0x0F, 0xBD]), "expected hardware lzcnt opcode 0F BD");
        assert!(cv.bytes.windows(2).any(|w| w == [0x0F, 0xBC]), "expected hardware tzcnt opcode 0F BC");
        assert!(cv.bytes.windows(2).any(|w| w == [0x0F, 0xD7]), "expected SSE2 pmovmskb");
        assert!(cv.bytes.windows(2).any(|w| w == [0x0F, 0x60]), "expected SSE2 punpcklbw (ExtLoU I8)");
        assert!(cv.bytes.windows(2).any(|w| w == [0x0F, 0x69]), "expected SSE2 punpckhwd (ExtHiS I16)");
    }

    #[test]
    fn wave106_x64_generalized_shrink_wrap_and_shared_hot_epilogue() {
        use mir::*;

        // 1. Generalized shrink-wrapping past a cold-only panic call (`shrink_wrap_lookup` shape) + bare `TailCall`!
        let mf_sw = X64Func { has_calls: true, has_fp: true, frameless: false, ..X64Func::test_new(109, vec![
                // BB0 (hot entry): bounds check; if in-bounds go to BB1, else cold panic BB2.
                X64Block {
                    insts: vec![
                        X64Inst::Cmp { is64: true, lhs: X64Reg::phys(RDI), rhs: X64Reg::phys(RSI) },
                        X64Inst::Jcc { cc: X64Cc::Ae, target: 2 },
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                // BB1 (hot fast path): computes result using only caller-saved regs and returns!
                X64Block::test_new(vec![
                        X64Inst::Lea {
                            dst: X64Reg::phys(RAX),
                            mem: X64Mem::Sib { base: X64Reg::phys(RDI), idx: X64Reg::phys(RSI), scale: 1, disp: 0 },
                        },
                        X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                    ]),
                // BB2 (cold panic path): calls external trap helper and traps!
                X64Block {
                    insts: vec![
                        X64Inst::Call {
                            target: X64CallTarget::Direct(99),
                            arg_gpr_mask: 0,
                            arg_xmm_mask: 0,
                            ret_gpr_mask: 0,
                            ret_xmm_mask: 0,
                            clobber_gpr: CALLER_SAVED_GPR_MASK,
                            clobber_xmm: 0xFFFF,
                            lpad: None,
                            lpad_catch: false,
                        },
                        X64Inst::Trap,
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: true,
                },
            ], X64Features::LINUX) };
        let sw_out = emit::emit_fn(&mf_sw).expect("emit shrink_wrap_lookup");
        // Entry BB0 must NOT start with `push rbp` (0x55)! It must start straight with `cmp rdi, rsi` (`48 39 F7`)!
        assert_eq!(
            &sw_out.bytes[0..3],
            &[0x48, 0x39, 0xF7],
            "shrink-wrapped hot path must skip `push rbp` and start with `cmp rdi, rsi`, got {:02X?}",
            &sw_out.bytes[..sw_out.bytes.len().min(16)]
        );
        // And `mf_epi` with a second framed Ret must share a single epilogue (`push rbp` + 4 callee-saved regs)!
        let mf_epi = X64Func {
            func_id: 110,
            blocks: vec![
                X64Block {
                    insts: vec![
                        X64Inst::CmpImm { is64: true, lhs: X64Reg::phys(RDI), imm: 0 },
                        X64Inst::Jcc { cc: X64Cc::E, target: 2 },
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                X64Block::test_new(vec![
                        X64Inst::Mov { dst: X64Reg::phys(RAX), src: X64Reg::phys(RBX), class: X64RegClass::Gpr },
                        X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                    ]),
                X64Block::test_new(vec![
                        X64Inst::Mov { dst: X64Reg::phys(RAX), src: X64Reg::phys(R12), class: X64RegClass::Gpr },
                        X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                    ]),
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: true,
            frame_bytes: 32,
            local_bytes: 32,
            saved_gpr_mask: (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3), // rbx, r12, r13, r14
            has_fp: true,
            frameless: false,
            pinned_entry_gpr_mask: 0,
            features: X64Features::LINUX,
        };
        let epi_out = emit::emit_fn(&mf_epi).expect("emit shared epilogue");
        // Only ONE `ret` (`0xC3`) byte should appear because BB2 jumps via 2-byte `jmp rel8` to BB1's epilogue!
        let ret_count = epi_out.bytes.iter().filter(|&&b| b == 0xC3).count();
        assert_eq!(ret_count, 1, "shared hot epilogue must emit 1 `ret` instead of duplicating pops: {:02X?}", epi_out.bytes);
    }

    #[test]
    fn wave106_x64_rmw_mem_alu_vec_tbl_stride_mul_and_macro_fusion() {
        use crate::ir::{VecBinOp, VecElem};

        // 1. Histogram-style `Load + AddImm(1) + Store -> AluToMemImm` + `Mul * 24 -> lea + shl` + SSSE3 `VecTbl` (`pshufb`)!
        let mut f = SsaFn::new(108, "w106_rmw_tbl".into());
        let b0 = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let [idx, stride] = new_vals(&mut f, Ty::I64);
        let elem_ptr = f.new_val(Ty::Ptr);
        let [old, inc] = new_vals(&mut f, Ty::I64);
        let [vt, vi] = new_vals(&mut f, Ty::V128);
        let c15 = f.new_val(Ty::I64);
        let [v15, vi_masked, v_lut_fast, v_lut_full] = new_vals(&mut f, Ty::V128);
        let r0 = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, idx)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            // 24-byte Vec/String stride (`idx * 24 -> lea [idx + idx*2]; shl 3`)!
            Inst::IntBinImm { dst: stride, ty: Ty::I64, op: IntBinOp::Mul, lhs: idx, imm: 24 },
            Inst::IntBin { dst: elem_ptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p, rhs: stride },
            // Memory RMW: `*(elem_ptr + 8) += 1` -> single `add qword ptr [elem_ptr + 8], 1`!
            Inst::Load { dst: old, ptr: elem_ptr, off: 8, ty: Ty::I64 },
            Inst::IntBinImm { dst: inc, ty: Ty::I64, op: IntBinOp::Add, lhs: old, imm: 1 },
            Inst::Store { ptr: elem_ptr, off: 8, val: inc, ty: Ty::I64 },
            // SSSE3 `VecTbl`: fast 1-insn `pshufb` (`idx & 0x0F`) + full 256-value exact `paddusb + pshufb`!
            Inst::VecLoad { dst: vt, ptr: p, off: 0 },
            Inst::VecLoad { dst: vi, ptr: p, off: 16 },
            Inst::Const { dst: c15, ty: Ty::I64, val: 0x0F },
            Inst::VecSplat { dst: v15, elem: VecElem::I8, src: c15 },
            Inst::VecBin { dst: vi_masked, elem: VecElem::I8, op: VecBinOp::And, lhs: vi, rhs: v15 },
            Inst::VecTbl { dst: v_lut_fast, table: vt, idx: vi_masked },
            Inst::VecTbl { dst: v_lut_full, table: v_lut_fast, idx: vi },
            Inst::VecStore { ptr: p, off: 32, val: v_lut_full },
            Inst::Const { dst: r0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);

        let mut mf = isel::select_fn(&f, &X64Target::MACOS).expect("isel w106_rmw_tbl");
        assert!(regalloc::allocate(&mut mf));
        peep::run(&mut mf);
        assert_eq!(check::undefined_read(&mf), None);
        assert_eq!(check::lost_flags(&mf), None);

        let insts = &mf.blocks[0].insts;
        assert!(
            insts.iter().any(|i| matches!(i, mir::X64Inst::AluToMemImm { op: mir::X64AluOp::Add, imm: 1, .. })),
            "expected folded `AluToMemImm(Add, 1)` for `load + add 1 + store`: {insts:?}"
        );
        assert!(
            !insts.iter().any(|i| matches!(i, mir::X64Inst::ImulImm { imm: 24, .. })),
            "expected `idx * 24` strength-reduced to `lea + shl` instead of `imul`: {insts:?}"
        );
        assert!(
            insts.iter().any(|i| matches!(i, mir::X64Inst::VecTbl { idx_lt16: true, .. })),
            "expected fast 1-insn `VecTbl(idx_lt16: true)` for `idx & 0x0F`: {insts:?}"
        );
        assert!(
            insts.iter().any(|i| matches!(i, mir::X64Inst::VecTbl { idx_lt16: false, .. })),
            "expected exact 256-value `VecTbl(idx_lt16: false)` for unbounded idx: {insts:?}"
        );
        let c = emit::emit_fn(&mf).expect("emit w106_rmw_tbl");
        assert!(c.bytes.windows(3).any(|w| w == [0x0F, 0x38, 0x00]), "expected SSSE3 pshufb encoding");
        assert!(c.bytes.windows(2).any(|w| w == [0x0F, 0xDC]), "expected SSE2 paddusb range clamp encoding");

        // 2. Baseline x86_64 `bt r64, imm8` (`(x & (1u64 << 40)) != 0`) + variable `bt r64, r64` (`((x >> k) & 1) != 0`)!
        let mut fb = SsaFn::new(109, "w106_bt".into());
        let bb0 = fb.new_block();
        let [bx, bk, b_hi_and, b_hi, b_shr, b_shr_and, b_var, b_sum] = new_vals(&mut fb, Ty::I64);
        fb.params = vec![(AbiReg::Gpr(0), Ty::I64, bx), (AbiReg::Gpr(1), Ty::I64, bk)];
        fb.blocks[bb0.index()].insts = vec![
            Inst::Param { dst: bx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: bk, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: b_hi_and, ty: Ty::I64, op: IntBinOp::And, lhs: bx, imm: 1u64 << 40 },
            Inst::ICmpImm { dst: b_hi, ty: Ty::I64, op: ICmpOp::Ne, lhs: b_hi_and, imm: 0 },
            Inst::IntBin { dst: b_shr, ty: Ty::I64, op: IntBinOp::LShr, lhs: bx, rhs: bk },
            Inst::IntBinImm { dst: b_shr_and, ty: Ty::I64, op: IntBinOp::And, lhs: b_shr, imm: 1 },
            Inst::ICmpImm { dst: b_var, ty: Ty::I64, op: ICmpOp::Ne, lhs: b_shr_and, imm: 0 },
            Inst::IntBin { dst: b_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: b_hi, rhs: b_var },
        ];
        fb.blocks[bb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, b_sum)]);
        let mut mfb = isel::select_fn(&fb, &X64Target::LINUX).expect("isel w106_bt");
        assert!(regalloc::allocate(&mut mfb));
        peep::run(&mut mfb);
        assert_eq!(check::undefined_read(&mfb), None);
        assert_eq!(check::lost_flags(&mfb), None);
        assert!(
            mfb.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::BtImm { is64: true, bit: 40, .. })),
            "expected 5-byte `bt r64, 40` instead of 10-byte `movabs`: {:?}",
            mfb.blocks[0].insts
        );
        assert!(
            mfb.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::Bt { is64: true, .. })),
            "expected 1-insn `bt r64, r64` for `(x >> k) & 1 != 0`: {:?}",
            mfb.blocks[0].insts
        );
        let cb = emit::emit_fn(&mfb).expect("emit w106_bt");
        assert!(cb.bytes.windows(2).any(|w| w == [0x0F, 0xBA]), "expected bt imm8 encoding 0F BA");
        assert!(cb.bytes.windows(2).any(|w| w == [0x0F, 0xA3]), "expected bt reg encoding 0F A3");

        // 3. Strictly `+bmi1`/`+bmi2`-gated `andn` (`!a & b`), `shrx`/`shlx` (0 RCX clobber!), & `rorx`:
        //    emitted ONLY on `BMI1|BMI2` targets and NEVER on default Linux or macOS/Rosetta 2!
        let mut fbmi = SsaFn::new(111, "w106_bmi12".into());
        let bbi = fbmi.new_block();
        let [ba, bb, bnot, bandn, bshr, bror] = new_vals(&mut fbmi, Ty::I64);
        fbmi.params = vec![(AbiReg::Gpr(0), Ty::I64, ba), (AbiReg::Gpr(1), Ty::I64, bb)];
        fbmi.blocks[bbi.index()].insts = vec![
            Inst::Param { dst: ba, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: bb, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntUn { dst: bnot, ty: Ty::I64, op: IntUnOp::Not, src: ba },
            Inst::IntBin { dst: bandn, ty: Ty::I64, op: IntBinOp::And, lhs: bnot, rhs: bb },
            Inst::IntBin { dst: bshr, ty: Ty::I64, op: IntBinOp::LShr, lhs: bandn, rhs: ba },
            Inst::IntBinImm { dst: bror, ty: Ty::I64, op: IntBinOp::Ror, lhs: bshr, imm: 13 },
        ];
        fbmi.blocks[bbi.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, bror)]);
        let t_v3 = X64Target { features: X64Features::BMI1.with(X64Features::BMI2), ..X64Target::LINUX };
        let mut mf_v3 = isel::select_fn(&fbmi, &t_v3).expect("isel bmi12");
        assert!(regalloc::allocate(&mut mf_v3));
        peep::run(&mut mf_v3);
        assert_eq!(check::undefined_read(&mf_v3), None);
        assert_eq!(check::lost_flags(&mf_v3), None);
        assert!(mf_v3.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::Andn { is64: true, .. })));
        assert!(mf_v3.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::BmiShift { is64: true, op: mir::X64ShiftOp::Shr, .. })));
        assert!(mf_v3.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::Rorx { is64: true, amt: 13, .. })));
        let c_v3 = emit::emit_fn(&mf_v3).expect("emit bmi12");
        assert!(c_v3.bytes.contains(&0xC4), "expected VEX3 0xC4 prefix for BMI1/BMI2");
        // Default macOS/Rosetta 2 target must emit ZERO VEX3 `0xC4` BMI1/BMI2 ops!
        let c_ros = compile_fn_raw(&fbmi, &X64Target::MACOS).expect("compile rosetta safe");
        assert!(!c_ros.bytes.contains(&0xC4), "Rosetta 2 / baseline target must NEVER emit VEX3 BMI1/BMI2!");
    }

    #[test]
    fn wave106_x64_live_rosetta_exec_new_encodings() {
        use std::process::Command;

        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::x86::compile_macho_bytes;
        use concorde_gpu::MetalContext;

        use crate::ir::{FCmpOp, VecElem, VecUnOp};

        let rosetta = Command::new("/usr/bin/arch").args(["-x86_64", "/usr/bin/true"]).status();
        if !rosetta.is_ok_and(|s| s.success()) {
            eprintln!("skipped: no Rosetta 2");
            return;
        }

        // Build an x86_64 main() exercising EVERY new Wave 106 encoding live on Rosetta 2 silicon:
        //   StoreImm, TestMemImm, AluToMemImm, AluToMem, Mul*24, (x<<1)+5,
        //   VecAnyTrue (non-mask bit-0!), VecFirstTrue (I8 hit + miss), ExtHiS (I8 -> I16 sign-extend),
        //   VecTbl (both idx < 16 AND idx >= 16 -> 0!), NaN-exact Select(FCmp Lt)!
        let mut f = SsaFn::new(0, "main".into());
        let slot0 = f.new_slot(64, 16, 0); // 64-byte aligned scratch buffer
        let [b0, b_ok, b_fail] = new_blocks(&mut f);

        let p = f.new_val(Ty::Ptr);
        let [c42, c16, flag_ld, flag_and, fail_ret] = new_vals(&mut f, Ty::I64);

        // b0: StoreImm([p]=42, [p+8]=0x10), TestMemImm([p+8] & 0x10) -> b_ok else b_fail
        f.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: p, slot: slot0, off: 0 },
            Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
            Inst::Const { dst: c16, ty: Ty::I64, val: 0x10 },
            Inst::Store { ptr: p, off: 0, val: c42, ty: Ty::I64 },
            Inst::Store { ptr: p, off: 8, val: c16, ty: Ty::I64 },
            Inst::Load { dst: flag_ld, ptr: p, off: 8, ty: Ty::I64 },
            Inst::IntBinImm { dst: flag_and, ty: Ty::I64, op: IntBinOp::And, lhs: flag_ld, imm: 0x10 },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: flag_and, then_bb: b_ok, else_bb: b_fail };

        // b_fail: return 99
        f.blocks[b_fail.index()].insts = vec![Inst::Const { dst: fail_ret, ty: Ty::I64, val: 99 }];
        f.blocks[b_fail.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, fail_ret)]);

        // b_ok:
        // 1. AluToMemImm: [p+0] += 7 -> 49
        let [v_old1, v_inc1] = new_vals(&mut f, Ty::I64);
        // 2. AluToMem: [p+0] += 3 -> 52
        let [c3, v_old2, v_inc2] = new_vals(&mut f, Ty::I64);
        let v_rmw = f.new_val(Ty::I64); // 52
        // 3. Mul*24: 3 * 24 = 72
        let v_m24 = f.new_val(Ty::I64); // 72
        // 4. VecAnyTrue(non-mask): vector with byte[0] = 0x01 (bit 7 = 0!) -> must return nonzero!
        let [c1, c0] = new_vals(&mut f, Ty::I64);
        let v_bit0 = f.new_val(Ty::V128);
        let v_any1 = f.new_val(Ty::I64);
        let v_any1_b = f.new_val(Ty::I64); // 1
        let v_zero = f.new_val(Ty::V128);
        let v_any0 = f.new_val(Ty::I64); // 0
        // 5. VecFirstTrue(I8): store [0, 0, 0xFF, 0, ...] at [p+16] -> lane 2; zero vec -> 16!
        let c_mask_lo = f.new_val(Ty::I64);
        let v_mask = f.new_val(Ty::V128);
        let v_ft_hit = f.new_val(Ty::I64); // 2
        let v_ft_miss = f.new_val(Ty::I64); // 16
        // 6. ExtHiS(I8): store byte[8] = 0xFE (-2) at [p+32], ExtHiS -> lane0 = 0xFFFE (-2 -> +2 = 0!)
        let c_hi_neg2 = f.new_val(Ty::I64);
        let [v_neg2, v_ext] = new_vals(&mut f, Ty::V128);
        let v_ext_l0 = f.new_val(Ty::I64); // 0xFFFE (zero-extended by pextrw)
        // 7. VecTbl(full 256-value OOB=0): table = [10, 20, 30, ...], idx = [2, 16, 200, 0, ...] -> [30, 0, 0, 10, ...]
        let [c_tbl_lo, c_idx_lo] = new_vals(&mut f, Ty::I64);
        let [v_tbl, v_idx, v_looked] = new_vals(&mut f, Ty::V128);
        let v_lk0 = f.new_val(Ty::I64); // 30
        let v_lk1 = f.new_val(Ty::I64); // 0 (OOB idx=16!)
        let v_lk2 = f.new_val(Ty::I64); // 0 (OOB idx=200!)
        // 8. NaN-exact Select(FCmp Lt): (1.0 < 2.0 ? 5 : 0) + (NaN < 2.0 ? 100 : 7) = 12
        let [f1, f2] = new_vals(&mut f, Ty::F64);
        let fnan_bits = f.new_val(Ty::I64);
        let fnan = f.new_val(Ty::F64);
        let [c5, c7, c100, fc1] = new_vals(&mut f, Ty::I64);
        let fs1 = f.new_val(Ty::I64); // 5
        let fc2 = f.new_val(Ty::I64);
        let fs2 = f.new_val(Ty::I64); // 7
        // 9. `bt r64, 40` + `bt r64, r64` (`(1<<40 | 1<<17)`: bit 40 = 1, bit 17 = 1, bit 18 = 0 -> +2!)
        let [c_bits, c17, c18, bt_a1] = new_vals(&mut f, Ty::I64);
        let bt_r1 = f.new_val(Ty::I64); // 1
        let [bt_sh1, bt_a2] = new_vals(&mut f, Ty::I64);
        let bt_r2 = f.new_val(Ty::I64); // 1
        let [bt_sh2, bt_a3] = new_vals(&mut f, Ty::I64);
        let bt_r3 = f.new_val(Ty::I64); // 0
        let [s12, s13, s14] = new_vals(&mut f, Ty::I64);
        // 10. Pure-SSE2 `CmGtS(I64)` + `CmGtU(I64)` (`[i64::MAX, -1]` vs `[i64::MIN, -2]`):
        //     signed: both true (`-1, -1`), unsigned: lane 0 false (`0`), lane 1 true (`-1`)!
        let [c_imax, c_neg1, c_imin, c_neg2] = new_vals(&mut f, Ty::I64);
        let [va64, vb64, v_gts, v_gtu] = new_vals(&mut f, Ty::V128);
        let [gts_0, gts_1, gtu_0, gtu_1] = new_vals(&mut f, Ty::I64);
        let gts_ok0 = f.new_val(Ty::I64); // 1
        let gts_ok1 = f.new_val(Ty::I64); // 1
        let gtu_ok0 = f.new_val(Ty::I64); // 1
        let gtu_ok1 = f.new_val(Ty::I64); // 1
        let [s15, s16, s17, s18] = new_vals(&mut f, Ty::I64);
        // 11. `Inst::VecConst(lo, hi)` + `VecTbl` (`idx=10 -> byte 10 = 11` from hi qword!) -> +11 (total = 203!)
        let v_c16 = f.new_val(Ty::V128);
        let c_i10 = f.new_val(Ty::I64);
        let [v_i10, v_c_res] = new_vals(&mut f, Ty::V128);
        let c_res0 = f.new_val(Ty::I64); // 11
        let s19 = f.new_val(Ty::I64);
        // 12. Native 128-bit `shld`/`shrd` (`(1u128 << 60) << 8 >> 64` -> `16`, then `>> 2` -> `4`, total = 207!)
        let [c128, sh128_l, sh128_r] = new_vals(&mut f, Ty::I128);
        let sh128_lo = f.new_val(Ty::I64); // 4
        let s20 = f.new_val(Ty::I64);

        // Combine checksum:
        //   v_rmw (52) + v_m24 (72) + v_any1_b (1) + v_any0 (0) + v_ft_hit (2) + v_ft_miss (16)
        //   + ((v_ext_l0 == 0xFFFE) ? 1 : 0) (1) + v_lk0 (30) + v_lk1 (0) + v_lk2 (0) + fs1 (5) + fs2 (7)
        //   = 52 + 72 + 1 + 0 + 2 + 16 + 1 + 30 + 0 + 0 + 5 + 7 = 186!
        let [v_ext_ok, s1, s2, s3, s4, s5, s6, s7, s8, s9] = new_vals(&mut f, Ty::I64);
        let [s10, s11] = new_vals(&mut f, Ty::I64);

        f.blocks[b_ok.index()].insts = vec![
            Inst::Load { dst: v_old1, ptr: p, off: 0, ty: Ty::I64 },
            Inst::IntBinImm { dst: v_inc1, ty: Ty::I64, op: IntBinOp::Add, lhs: v_old1, imm: 7 },
            Inst::Store { ptr: p, off: 0, val: v_inc1, ty: Ty::I64 },
            Inst::Const { dst: c3, ty: Ty::I64, val: 3 },
            Inst::Load { dst: v_old2, ptr: p, off: 0, ty: Ty::I64 },
            Inst::IntBin { dst: v_inc2, ty: Ty::I64, op: IntBinOp::Add, lhs: v_old2, rhs: c3 },
            Inst::Store { ptr: p, off: 0, val: v_inc2, ty: Ty::I64 },
            Inst::Load { dst: v_rmw, ptr: p, off: 0, ty: Ty::I64 },
            Inst::IntBinImm { dst: v_m24, ty: Ty::I64, op: IntBinOp::Mul, lhs: c3, imm: 24 },
            // VecAnyTrue non-mask (0x01 in every byte, bit 7 = 0!) + all-zero
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::VecSplat { dst: v_bit0, elem: VecElem::I8, src: c1 },
            Inst::VecAnyTrue { dst: v_any1, vec: v_bit0 },
            Inst::ICmpImm { dst: v_any1_b, ty: Ty::I64, op: ICmpOp::Ne, lhs: v_any1, imm: 0 },
            Inst::VecSplat { dst: v_zero, elem: VecElem::I64, src: c0 },
            Inst::VecAnyTrue { dst: v_any0, vec: v_zero },
            // VecFirstTrue I8 hit (lane 2) & miss (16)
            Inst::Const { dst: c_mask_lo, ty: Ty::I64, val: 0x00FF_0000 },
            Inst::Store { ptr: p, off: 16, val: c_mask_lo, ty: Ty::I64 },
            Inst::Store { ptr: p, off: 24, val: c0, ty: Ty::I64 },
            Inst::VecLoad { dst: v_mask, ptr: p, off: 16 },
            Inst::VecFirstTrue { dst: v_ft_hit, elem: VecElem::I8, mask: v_mask },
            Inst::VecFirstTrue { dst: v_ft_miss, elem: VecElem::I8, mask: v_zero },
            // ExtHiS I8 -> I16 (`0xFE` in byte[8] -> `0xFFFE` in i16 lane 0)
            Inst::Const { dst: c_hi_neg2, ty: Ty::I64, val: 0xFE },
            Inst::Store { ptr: p, off: 32, val: c0, ty: Ty::I64 },
            Inst::Store { ptr: p, off: 40, val: c_hi_neg2, ty: Ty::I64 },
            Inst::VecLoad { dst: v_neg2, ptr: p, off: 32 },
            Inst::VecUn { dst: v_ext, elem: VecElem::I8, op: VecUnOp::ExtHiS, src: v_neg2 },
            Inst::VecExtract { dst: v_ext_l0, dst_ty: Ty::I64, elem: VecElem::I16, vec: v_ext, lane: 0 },
            Inst::ICmpImm { dst: v_ext_ok, ty: Ty::I64, op: ICmpOp::Eq, lhs: v_ext_l0, imm: 0xFFFE },
            // VecTbl full 256-value OOB=0: table = [10, 20, 30, 0..], idx = [2, 16, 200, 0..]
            Inst::Const { dst: c_tbl_lo, ty: Ty::I64, val: 10 | (20 << 8) | (30 << 16) },
            Inst::Store { ptr: p, off: 16, val: c_tbl_lo, ty: Ty::I64 },
            Inst::Store { ptr: p, off: 24, val: c0, ty: Ty::I64 },
            Inst::VecLoad { dst: v_tbl, ptr: p, off: 16 },
            Inst::Const { dst: c_idx_lo, ty: Ty::I64, val: 2 | (16 << 8) | (200 << 16) },
            Inst::Store { ptr: p, off: 32, val: c_idx_lo, ty: Ty::I64 },
            Inst::Store { ptr: p, off: 40, val: c0, ty: Ty::I64 },
            Inst::VecLoad { dst: v_idx, ptr: p, off: 32 },
            Inst::VecTbl { dst: v_looked, table: v_tbl, idx: v_idx },
            Inst::VecExtract { dst: v_lk0, dst_ty: Ty::I64, elem: VecElem::I8, vec: v_looked, lane: 0 },
            Inst::VecExtract { dst: v_lk1, dst_ty: Ty::I64, elem: VecElem::I8, vec: v_looked, lane: 1 },
            Inst::VecExtract { dst: v_lk2, dst_ty: Ty::I64, elem: VecElem::I8, vec: v_looked, lane: 2 },
            // NaN-exact Select(FCmp Lt)
            Inst::Const { dst: f1, ty: Ty::F64, val: 1.0f64.to_bits() },
            Inst::Const { dst: f2, ty: Ty::F64, val: 2.0f64.to_bits() },
            Inst::Const { dst: fnan_bits, ty: Ty::I64, val: f64::NAN.to_bits() },
            Inst::Bitcast { dst: fnan, dst_ty: Ty::F64, src: fnan_bits },
            Inst::Const { dst: c5, ty: Ty::I64, val: 5 },
            Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
            Inst::Const { dst: c100, ty: Ty::I64, val: 100 },
            Inst::FCmp { dst: fc1, ty: Ty::F64, op: FCmpOp::Lt, lhs: f1, rhs: f2 },
            Inst::Select { dst: fs1, ty: Ty::I64, cond: fc1, tval: c5, fval: c0 },
            Inst::FCmp { dst: fc2, ty: Ty::F64, op: FCmpOp::Lt, lhs: fnan, rhs: f2 },
            Inst::Select { dst: fs2, ty: Ty::I64, cond: fc2, tval: c100, fval: c7 },
            // Sum all checks
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: v_rmw, rhs: v_m24 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: v_any1_b },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: v_any0 },
            Inst::IntBin { dst: s4, ty: Ty::I64, op: IntBinOp::Add, lhs: s3, rhs: v_ft_hit },
            Inst::IntBin { dst: s5, ty: Ty::I64, op: IntBinOp::Add, lhs: s4, rhs: v_ft_miss },
            Inst::IntBin { dst: s6, ty: Ty::I64, op: IntBinOp::Add, lhs: s5, rhs: v_ext_ok },
            Inst::IntBin { dst: s7, ty: Ty::I64, op: IntBinOp::Add, lhs: s6, rhs: v_lk0 },
            Inst::IntBin { dst: s8, ty: Ty::I64, op: IntBinOp::Add, lhs: s7, rhs: v_lk1 },
            Inst::IntBin { dst: s9, ty: Ty::I64, op: IntBinOp::Add, lhs: s8, rhs: v_lk2 },
            Inst::IntBin { dst: s10, ty: Ty::I64, op: IntBinOp::Add, lhs: s9, rhs: fs1 },
            Inst::IntBin { dst: s11, ty: Ty::I64, op: IntBinOp::Add, lhs: s10, rhs: fs2 },
            // bt imm8 (bit 40) + bt reg (bit 17 = 1, bit 18 = 0) -> +2 (total = 188!)
            Inst::Const { dst: c_bits, ty: Ty::I64, val: (1u64 << 40) | (1u64 << 17) },
            Inst::Const { dst: c17, ty: Ty::I64, val: 17 },
            Inst::Const { dst: c18, ty: Ty::I64, val: 18 },
            Inst::IntBinImm { dst: bt_a1, ty: Ty::I64, op: IntBinOp::And, lhs: c_bits, imm: 1u64 << 40 },
            Inst::ICmpImm { dst: bt_r1, ty: Ty::I64, op: ICmpOp::Ne, lhs: bt_a1, imm: 0 },
            Inst::IntBin { dst: bt_sh1, ty: Ty::I64, op: IntBinOp::LShr, lhs: c_bits, rhs: c17 },
            Inst::IntBinImm { dst: bt_a2, ty: Ty::I64, op: IntBinOp::And, lhs: bt_sh1, imm: 1 },
            Inst::ICmpImm { dst: bt_r2, ty: Ty::I64, op: ICmpOp::Ne, lhs: bt_a2, imm: 0 },
            Inst::IntBin { dst: bt_sh2, ty: Ty::I64, op: IntBinOp::LShr, lhs: c_bits, rhs: c18 },
            Inst::IntBinImm { dst: bt_a3, ty: Ty::I64, op: IntBinOp::And, lhs: bt_sh2, imm: 1 },
            Inst::ICmpImm { dst: bt_r3, ty: Ty::I64, op: ICmpOp::Ne, lhs: bt_a3, imm: 0 },
            Inst::IntBin { dst: s12, ty: Ty::I64, op: IntBinOp::Add, lhs: s11, rhs: bt_r1 },
            Inst::IntBin { dst: s13, ty: Ty::I64, op: IntBinOp::Add, lhs: s12, rhs: bt_r2 },
            Inst::IntBin { dst: s14, ty: Ty::I64, op: IntBinOp::Add, lhs: s13, rhs: bt_r3 },
            // Pure-SSE2 `CmGtS(I64)` & `CmGtU(I64)` (+4 -> total = 192!)
            Inst::Const { dst: c_imax, ty: Ty::I64, val: i64::MAX as u64 },
            Inst::Const { dst: c_neg1, ty: Ty::I64, val: u64::MAX },
            Inst::Const { dst: c_imin, ty: Ty::I64, val: i64::MIN as u64 },
            Inst::Const { dst: c_neg2, ty: Ty::I64, val: (-2i64) as u64 },
            Inst::Store { ptr: p, off: 16, val: c_imax, ty: Ty::I64 },
            Inst::Store { ptr: p, off: 24, val: c_neg1, ty: Ty::I64 },
            Inst::Store { ptr: p, off: 32, val: c_imin, ty: Ty::I64 },
            Inst::Store { ptr: p, off: 40, val: c_neg2, ty: Ty::I64 },
            Inst::VecLoad { dst: va64, ptr: p, off: 16 },
            Inst::VecLoad { dst: vb64, ptr: p, off: 32 },
            Inst::VecBin { dst: v_gts, elem: VecElem::I64, op: crate::ir::VecBinOp::CmGtS, lhs: va64, rhs: vb64 },
            Inst::VecBin { dst: v_gtu, elem: VecElem::I64, op: crate::ir::VecBinOp::CmGtU, lhs: va64, rhs: vb64 },
            Inst::VecExtract { dst: gts_0, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_gts, lane: 0 },
            Inst::VecExtract { dst: gts_1, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_gts, lane: 1 },
            Inst::VecExtract { dst: gtu_0, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_gtu, lane: 0 },
            Inst::VecExtract { dst: gtu_1, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_gtu, lane: 1 },
            Inst::ICmpImm { dst: gts_ok0, ty: Ty::I64, op: ICmpOp::Eq, lhs: gts_0, imm: u64::MAX },
            Inst::ICmpImm { dst: gts_ok1, ty: Ty::I64, op: ICmpOp::Eq, lhs: gts_1, imm: u64::MAX },
            Inst::ICmpImm { dst: gtu_ok0, ty: Ty::I64, op: ICmpOp::Eq, lhs: gtu_0, imm: 0 },
            Inst::ICmpImm { dst: gtu_ok1, ty: Ty::I64, op: ICmpOp::Eq, lhs: gtu_1, imm: u64::MAX },
            Inst::IntBin { dst: s15, ty: Ty::I64, op: IntBinOp::Add, lhs: s14, rhs: gts_ok0 },
            Inst::IntBin { dst: s16, ty: Ty::I64, op: IntBinOp::Add, lhs: s15, rhs: gts_ok1 },
            Inst::IntBin { dst: s17, ty: Ty::I64, op: IntBinOp::Add, lhs: s16, rhs: gtu_ok0 },
            Inst::IntBin { dst: s18, ty: Ty::I64, op: IntBinOp::Add, lhs: s17, rhs: gtu_ok1 },
            // `Inst::VecConst(lo, hi)` + `VecTbl`: byte[10] = 11 -> +11 (total = 203!)
            Inst::VecConst { dst: v_c16, lo: 0x0807_0605_0403_0201, hi: 0x100F_0E0D_0C0B_0A09 },
            Inst::Const { dst: c_i10, ty: Ty::I64, val: 10 },
            Inst::VecSplat { dst: v_i10, elem: VecElem::I8, src: c_i10 },
            Inst::VecTbl { dst: v_c_res, table: v_c16, idx: v_i10 },
            Inst::VecExtract { dst: c_res0, dst_ty: Ty::I64, elem: VecElem::I8, vec: v_c_res, lane: 0 },
            Inst::IntBin { dst: s19, ty: Ty::I64, op: IntBinOp::Add, lhs: s18, rhs: c_res0 },
            // 128-bit `shld` (`<< 8`) + `shrd` (`>> 66` -> `>> 62` then `>> 4`): `(1<<60) << 8 >> 66 = 4` -> total = 207!
            Inst::Const { dst: c128, ty: Ty::I128, val: 1u64 << 60 },
            Inst::IntBinImm { dst: sh128_l, ty: Ty::I128, op: IntBinOp::Shl, lhs: c128, imm: 8 },
            Inst::IntBinImm { dst: sh128_r, ty: Ty::I128, op: IntBinOp::LShr, lhs: sh128_l, imm: 66 },
            Inst::Trunc { dst: sh128_lo, dst_ty: Ty::I64, src_ty: Ty::I128, src: sh128_r },
            Inst::IntBin { dst: s20, ty: Ty::I64, op: IntBinOp::Add, lhs: s19, rhs: sh128_lo },
        ];
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s20)]);

        let native = compile_fn(&f, &X64Target::MACOS).expect("compile_fn live Rosetta test");
        assert!(
            native.bytes.windows(3).any(|w| w == [0x0F, 0x38, 0x17]),
            "SSE4.1 MACOS target must emit `ptest` (`0F 38 17`) for non-mask VecAnyTrue!"
        );
        assert!(
            native.bytes.windows(2).any(|w| w == [0x0F, 0xA4]),
            "128-bit Shl must emit native `shld` (`0F A4`)!"
        );
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 1, blocks: 0 }).unwrap();
        m.n_funcs = 1;
        m.entry_func = 0;
        m.names = vec!["_main".into()];
        m.native_fns = vec![Some(native)];

        let (bytes, _) = compile_macho_bytes(&m, "w106_x64_live", false, false, None).expect("Mach-O x86_64");
        let exe = std::env::temp_dir().join(format!("concorde_w106_x64_live_{}", std::process::id()));
        std::fs::write(&exe, &bytes).unwrap();
        let _ = Command::new("/bin/chmod").args(["+x", exe.to_str().unwrap()]).status();
        let out = Command::new("/usr/bin/arch").args(["-x86_64", exe.to_str().unwrap()]).output().unwrap();
        let _ = std::fs::remove_file(&exe);
        assert_eq!(
            out.status.code(),
            Some(207),
            "Rosetta 2 live execution failed: status={:?}, stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn wave107_x64_context_pinning_r15_prefetch_null_safe_bitops_cmovmem_and_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget};
        use crate::prefetch::{PinnedAbiReg, PrefetchAccess, PrefetchLocality, analyze_context_pinning_multi};

        // ---- 1. I-02 x86_64 Context Register Pinning (`r15`) + Cross-Slot `Gpr(2) -> Gpr(0) -> Gpr(1)` + Live Rosetta ----
        // fn leaf(x: u64, ctx: *const u64) -> u64 { *ctx + *(ctx+8) + x }  (fid=3, param1=ctx)
        let mut f_leaf = SsaFn::new(3, "w107_leaf".into());
        let lb0 = f_leaf.new_block();
        let lx = f_leaf.new_val(Ty::I64);
        let lctx = f_leaf.new_val(Ty::Ptr);
        let [lv0, lv1, ls1, ls2] = new_vals(&mut f_leaf, Ty::I64);
        f_leaf.params = vec![(AbiReg::Gpr(0), Ty::I64, lx), (AbiReg::Gpr(1), Ty::Ptr, lctx)];
        f_leaf.blocks[lb0.index()].insts = vec![
            Inst::Param { dst: lx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lctx, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: lv0, ty: Ty::I64, ptr: lctx, off: 0 },
            Inst::Load { dst: lv1, ty: Ty::I64, ptr: lctx, off: 8 },
            Inst::IntBin { dst: ls1, ty: Ty::I64, op: IntBinOp::Add, lhs: lv0, rhs: lv1 },
            Inst::IntBin { dst: ls2, ty: Ty::I64, op: IntBinOp::Add, lhs: ls1, rhs: lx },
        ];
        f_leaf.blocks[lb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ls2)]);

        // fn mid(ctx: *const u64, x: u64) -> u64 { leaf(x + 2, ctx) + 1 } (fid=2, param0=ctx -> cross-slot Call!)
        let mut f_mid = SsaFn::new(2, "w107_mid".into());
        let mb0 = f_mid.new_block();
        let mctx = f_mid.new_val(Ty::Ptr);
        let [mx, mx2, mr, mr1] = new_vals(&mut f_mid, Ty::I64);
        f_mid.params = vec![(AbiReg::Gpr(0), Ty::Ptr, mctx), (AbiReg::Gpr(1), Ty::I64, mx)];
        f_mid.blocks[mb0.index()].insts = vec![
            Inst::Param { dst: mctx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: mx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: mx2, ty: Ty::I64, op: IntBinOp::Add, lhs: mx, imm: 2 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, mx2), (AbiReg::Gpr(1), Ty::Ptr, mctx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, mr)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: mr1, ty: Ty::I64, op: IntBinOp::Add, lhs: mr, imm: 1 },
        ];
        f_mid.blocks[mb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, mr1)]);

        // fn visit(tag: u64, x: u64, ctx: *const u64) -> u64 { mid(ctx, x + tag) } (fid=1, param2=ctx -> Gpr(2)->Gpr(0)!)
        let mut f_visit = SsaFn::new(1, "w107_visit".into());
        let vb0 = f_visit.new_block();
        let [vtag, vx] = new_vals(&mut f_visit, Ty::I64);
        let vctx = f_visit.new_val(Ty::Ptr);
        let [vsum, vr] = new_vals(&mut f_visit, Ty::I64);
        f_visit.params = vec![
            (AbiReg::Gpr(0), Ty::I64, vtag),
            (AbiReg::Gpr(1), Ty::I64, vx),
            (AbiReg::Gpr(2), Ty::Ptr, vctx),
        ];
        f_visit.blocks[vb0.index()].insts = vec![
            Inst::Param { dst: vtag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: vx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: vctx, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::IntBin { dst: vsum, ty: Ty::I64, op: IntBinOp::Add, lhs: vx, rhs: vtag },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, vctx), (AbiReg::Gpr(1), Ty::I64, vsum)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, vr)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_visit.blocks[vb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, vr)]);

        // fn main() -> u64 { let ctx = [10, 20]; mid(&ctx, 7) + bitops_and_funnel(&ctx) } (fid=0, BoundaryRoot!)
        let mut f_main = SsaFn::new(0, "_main".into());
        let b0 = f_main.new_block();
        let sl = f_main.new_slot(32, 16, 0);
        let p = f_main.new_val(Ty::Ptr);
        let [c10, c20, c7, r_mid, c_pop64, pop64] = new_vals(&mut f_main, Ty::I64);
        let [c_pop32, pop32] = new_vals(&mut f_main, Ty::I32);
        let pop32_64 = f_main.new_val(Ty::I64);
        let [c_rb8, rb8] = new_vals(&mut f_main, Ty::I8);
        let rb8_64 = f_main.new_val(Ty::I64);
        let [c_ror8, ror8] = new_vals(&mut f_main, Ty::I8);
        let ror8_64 = f_main.new_val(Ty::I64);
        // 64-bit funnel shift: `(0x0000_0000_0000_00AB << 8) | (0xCD00_0000_0000_0000 >> 56) = 0xABCD`
        let [f_hi, f_lo, f_s1, f_s2, f_res, f_ok] = new_vals(&mut f_main, Ty::I64);
        // ImulMem: `(*p) * 3` where `*p = 10` -> `30` (folded `Load + Mul`!)
        let [ld_m, c3, mul_m] = new_vals(&mut f_main, Ty::I64);
        let [fp_a, fp_b, fp_4, fp_ld1, fp_sum, fp_ld2] = new_vals(&mut f_main, Ty::F64);
        let fp_eq = f_main.new_val(Ty::I8);
        let [fp_ok, s1, s2, s3, s4, s5, s6, s7, s8] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: p, slot: sl, off: 0 },
            Inst::Const { dst: c10, ty: Ty::I64, val: 10 },
            Inst::Const { dst: c20, ty: Ty::I64, val: 20 },
            Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
            Inst::Store { ptr: p, off: 0, val: c10, ty: Ty::I64 },
            Inst::Store { ptr: p, off: 8, val: c20, ty: Ty::I64 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, c7),
                    (AbiReg::Gpr(1), Ty::I64, c7),
                    (AbiReg::Gpr(2), Ty::Ptr, p),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_mid)],
                lpad: None,
                lpad_catch: false,
            })), // r_mid = 10 + 20 + (7 + 7 + 2) + 1 = 47
            // SWAR Popcnt64(0xF00F_0000_0000_0555) = 8 + 6 = 14
            Inst::Const { dst: c_pop64, ty: Ty::I64, val: 0xF00F_0000_0000_0555 },
            Inst::IntUn { dst: pop64, ty: Ty::I64, op: IntUnOp::Popcnt, src: c_pop64 },
            // SWAR Popcnt32(0xA5A5_000F) = 8 + 4 = 12
            Inst::Const { dst: c_pop32, ty: Ty::I32, val: 0xA5A5_000F },
            Inst::IntUn { dst: pop32, ty: Ty::I32, op: IntUnOp::Popcnt, src: c_pop32 },
            Inst::ZExt { dst: pop32_64, dst_ty: Ty::I64, src_ty: Ty::I32, src: pop32 },
            // Rbit(I8, 0xB1) = 0x8D (141 -> & 0x0F = 13)
            Inst::Const { dst: c_rb8, ty: Ty::I8, val: 0xB1 },
            Inst::IntUn { dst: rb8, ty: Ty::I8, op: IntUnOp::Rbit, src: c_rb8 },
            Inst::ZExt { dst: rb8_64, dst_ty: Ty::I64, src_ty: Ty::I8, src: rb8 },
            // Ror(I8, 0x18, 3) = 0x03
            Inst::Const { dst: c_ror8, ty: Ty::I8, val: 0x18 },
            Inst::IntBinImm { dst: ror8, ty: Ty::I8, op: IntBinOp::Ror, lhs: c_ror8, imm: 3 },
            Inst::ZExt { dst: ror8_64, dst_ty: Ty::I64, src_ty: Ty::I8, src: ror8 },
            // 64-bit funnel shift -> `shld` (`0xABCD`)
            Inst::Const { dst: f_hi, ty: Ty::I64, val: 0xAB },
            Inst::Const { dst: f_lo, ty: Ty::I64, val: 0xCD00_0000_0000_0000 },
            Inst::IntBinImm { dst: f_s1, ty: Ty::I64, op: IntBinOp::Shl, lhs: f_hi, imm: 8 },
            Inst::IntBinImm { dst: f_s2, ty: Ty::I64, op: IntBinOp::LShr, lhs: f_lo, imm: 56 },
            Inst::IntBin { dst: f_res, ty: Ty::I64, op: IntBinOp::Or, lhs: f_s1, rhs: f_s2 },
            Inst::ICmpImm { dst: f_ok, ty: Ty::I64, op: ICmpOp::Eq, lhs: f_res, imm: 0xABCD },
            // ImulMem: `(*p) * 3 = 30`
            Inst::Load { dst: ld_m, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Const { dst: c3, ty: Ty::I64, val: 3 },
            Inst::IntBin { dst: mul_m, ty: Ty::I64, op: IntBinOp::Mul, lhs: c3, rhs: ld_m },
            // FltBinMem (`addsd xmm, [mem]`) + UComiMem (`ucomisd xmm, [mem]`): `2.5 + 1.5 == 4.0` -> +1!
            Inst::Const { dst: fp_a, ty: Ty::F64, val: 2.5f64.to_bits() },
            Inst::Const { dst: fp_b, ty: Ty::F64, val: 1.5f64.to_bits() },
            Inst::Const { dst: fp_4, ty: Ty::F64, val: 4.0f64.to_bits() },
            Inst::Store { ptr: p, off: 16, val: fp_b, ty: Ty::F64 },
            Inst::Store { ptr: p, off: 24, val: fp_4, ty: Ty::F64 },
            Inst::Load { dst: fp_ld1, ty: Ty::F64, ptr: p, off: 16 },
            Inst::FltBin { dst: fp_sum, ty: Ty::F64, op: crate::ir::FltBinOp::FAdd, lhs: fp_a, rhs: fp_ld1 },
            Inst::Load { dst: fp_ld2, ty: Ty::F64, ptr: p, off: 24 },
            Inst::FCmp { dst: fp_eq, ty: Ty::F64, op: crate::ir::FCmpOp::Eq, lhs: fp_sum, rhs: fp_ld2 },
            Inst::ZExt { dst: fp_ok, dst_ty: Ty::I64, src_ty: Ty::I8, src: fp_eq },
            // Sum: 47 + 14 + 12 + (141 & 15 = 13) + 3 + 1 + 30 + 1 = 121!
            Inst::IntBinImm { dst: s1, ty: Ty::I64, op: IntBinOp::And, lhs: rb8_64, imm: 0x0F },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: r_mid, rhs: pop64 },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: pop32_64 },
            Inst::IntBin { dst: s4, ty: Ty::I64, op: IntBinOp::Add, lhs: s3, rhs: s1 },
            Inst::IntBin { dst: s5, ty: Ty::I64, op: IntBinOp::Add, lhs: s4, rhs: ror8_64 },
            Inst::IntBin { dst: s6, ty: Ty::I64, op: IntBinOp::Add, lhs: s5, rhs: f_ok },
            Inst::IntBin { dst: s7, ty: Ty::I64, op: IntBinOp::Add, lhs: s6, rhs: mul_m },
            Inst::IntBin { dst: s8, ty: Ty::I64, op: IntBinOp::Add, lhs: s7, rhs: fp_ok },
        ];
        f_main.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s8)]);

        let fns: Vec<Option<SsaFn>> =
            vec![Some(f_main.clone()), Some(f_visit.clone()), Some(f_mid.clone()), Some(f_leaf.clone())];
        let plan = analyze_context_pinning_multi(&fns, &[0], &[], &PinnedAbiReg::pair_x64());
        assert!(plan.pinned_callee_slot(1).is_some(), "visit (Gpr(2)) must be PinnedCallee on x86_64");
        assert!(plan.pinned_callee_slot(2).is_some(), "mid (Gpr(0)) must be PinnedCallee on x86_64");
        assert!(plan.pinned_callee_slot(3).is_some(), "leaf (Gpr(1)) must be PinnedCallee on x86_64");
        assert!(plan.boundary_setup_sites(0).is_some(), "main must be BoundaryRoot on x86_64");

        // Compile all 4 with I-02 Context Pinning on BOTH baseline Linux (0 bailout!) and macOS Rosetta!
        let c_main_lin = compile_fn_raw_with_context_pin(&f_main, &X64Target::LINUX, Some(&plan))
            .expect("baseline Linux x64 must compile Popcnt/Rbit8/Ror8/Funnel/ImulMem with 0 fallback");
        assert!(
            c_main_lin.bytes.windows(2).any(|w| w == [0x0F, 0xA4]),
            "64-bit funnel shift must emit `shld` (`0F A4`)!"
        );
        let c_main = compile_fn_raw_with_context_pin(&f_main, &X64Target::MACOS, Some(&plan)).expect("main x64");
        let c_visit = compile_fn_raw_with_context_pin(&f_visit, &X64Target::MACOS, Some(&plan)).expect("visit x64");
        let c_mid = compile_fn_raw_with_context_pin(&f_mid, &X64Target::MACOS, Some(&plan)).expect("mid x64");
        let c_leaf = compile_fn_raw_with_context_pin(&f_leaf, &X64Target::MACOS, Some(&plan)).expect("leaf x64");
        let r15_bit = mir::callee_saved_bit(mir::R15).unwrap();
        assert_ne!(c_main.unwind.saved_gpr_mask & (1 << r15_bit), 0, "BoundaryRoot must save r15!");
        assert_eq!(c_visit.unwind.saved_gpr_mask & (1 << r15_bit), 0, "PinnedCallee visit must NOT save r15!");
        assert_eq!(c_mid.unwind.saved_gpr_mask & (1 << r15_bit), 0, "PinnedCallee mid must NOT save r15!");
        assert_eq!(c_leaf.unwind.saved_gpr_mask & (1 << r15_bit), 0, "PinnedCallee leaf must NOT save r15!");
        assert!(c_leaf.unwind.frameless && c_leaf.unwind.frame_bytes == 0, "PinnedCallee leaf must stay 0B frameless");

        // ---- 2. Verify Half-Diamond If-Conversion, CMovMem, FltBinMem GPR-use liveness, and NULL-safe Prefetch ----
        let mut mf_hd = mir::X64Func { frame_bytes: 16, local_bytes: 8, ..mir::X64Func::test_new(200, vec![
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::R11), is64: false, val: 0x1ff0 },
                        mir::X64Inst::FltBinMem {
                            dst: mir::X64Reg::phys(0),
                            is64: false,
                            op: crate::ir::FltBinOp::FMul,
                            lhs: mir::X64Reg::phys(0),
                            mem: mir::X64Mem::Sib {
                                base: mir::X64Reg::phys(mir::R9),
                                idx: mir::X64Reg::phys(mir::R11),
                                scale: 1,
                                disp: 12,
                            },
                        },
                        mir::X64Inst::CmpImm { is64: true, lhs: mir::X64Reg::phys(mir::RDI), imm: 0 },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::G, target: 1 },
                        mir::X64Inst::Jmp(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::Mov {
                            dst: mir::X64Reg::phys(mir::RAX),
                            src: mir::X64Reg::phys(mir::RSI),
                            class: mir::X64RegClass::Gpr,
                        },
                        mir::X64Inst::Jmp(2),
                    ],
                    succs: vec![2],
                    loop_depth: 0,
                    is_cold: false,
                },
                mir::X64Block::test_new(vec![
                        mir::X64Inst::Prefetch {
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 64 },
                            access: PrefetchAccess::Read,
                            locality: PrefetchLocality::L1Keep,
                        },
                        mir::X64Inst::Prefetch {
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 0 },
                            access: PrefetchAccess::Write,
                            locality: PrefetchLocality::L1Keep,
                        },
                        mir::X64Inst::CMovMem {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: true,
                            cc: mir::X64Cc::E,
                            fval: mir::X64Reg::phys(mir::RAX),
                            mem: mir::X64Mem::Spill { off: 0 },
                        },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ]),
            ], X64Features::MACOS) };
        peep::run(&mut mf_hd);
        assert!(
            mf_hd.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::MovImm { dst, val: 0x1ff0, .. } if *dst == mir::X64Reg::phys(mir::R11))),
            "FltBinMem SIB index GPR R11 must stay live and NEVER be dead-def eliminated: {:?}",
            mf_hd.blocks[0].insts
        );
        assert!(
            mf_hd.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::CMov { .. })),
            "post-RA half-diamond must convert to branchless CMov: {:?}",
            mf_hd.blocks[0].insts
        );
        let c_hd = emit::emit_fn(&mf_hd).expect("emit half-diamond + prefetch + CMovMem");
        assert!(c_hd.bytes.windows(2).any(|w| w == [0x0F, 0x18]), "must emit prefetcht0 (`0F 18`)");
        assert!(c_hd.bytes.windows(2).any(|w| w == [0x0F, 0x0D]), "must emit prefetchw (`0F 0D`)");
        assert!(c_hd.bytes.windows(2).any(|w| w == [0x0F, 0x44]), "must emit CMovMem (`0F 44`)");

        // Build a tiny NULL-safe Prefetch + CMovMem Rosetta smoke function (returns 113 + 0 = 113, calls `mid` & `leaf`)!
        let mut mf_pf = mir::X64Func { frame_bytes: 24, local_bytes: 8, ..mir::X64Func::test_new(3, vec![mir::X64Block::test_new(vec![
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RDI), is64: true, val: 0 },
                    mir::X64Inst::Prefetch {
                        mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 64 },
                        access: PrefetchAccess::Read,
                        locality: PrefetchLocality::L1Keep,
                    },
                    mir::X64Inst::Prefetch {
                        mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 0 },
                        access: PrefetchAccess::Write,
                        locality: PrefetchLocality::L1Keep,
                    },
                    mir::X64Inst::StoreImm {
                        size: mir::X64MemSize::U64,
                        mem: mir::X64Mem::Spill { off: 0 },
                        imm: 42,
                    },
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 7 },
                    mir::X64Inst::Test {
                        is64: true,
                        lhs: mir::X64Reg::phys(mir::RDI),
                        rhs: mir::X64Reg::phys(mir::RDI),
                    },
                    mir::X64Inst::CMovMem {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        cc: mir::X64Cc::E,
                        fval: mir::X64Reg::phys(mir::RAX),
                        mem: mir::X64Mem::Spill { off: 0 },
                    },
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ])], X64Features::MACOS) };
        let c_pf = emit::emit_fn(&mf_pf).expect("emit NULL-safe prefetch + CMovMem");
        let _ = &mut mf_pf;

        // Live Rosetta 2 run 1: 4-function I-02 Context-Pinned `main -> visit -> mid -> leaf` + SWAR Popcnt/Rbit8/Ror8/Funnel/ImulMem!
        // Expected sum = 47 + 14 + 12 + 13 + 3 + 1 + 30 = 120!
        if let Some(code) = run_rosetta_code("w107_x64_ctx_pin", &["_main", "_w107_visit", "_w107_mid", "_w107_leaf"], vec![
            Some(into_native_fn(c_main)),
            Some(into_native_fn(c_visit)),
            Some(into_native_fn(c_mid)),
            Some(into_native_fn(c_leaf)),
        ]) {
            assert_eq!(code, 121, "Rosetta 2 I-02 ctx-pin + SWAR bitops + funnel + ImulMem + FltBinMem + UComiMem failed: {code}");
        }

        // Live Rosetta 2 run 2: NULL-pointer `prefetcht0` + `prefetchw` + `CMovMem` (`42`)!
        if let Some(code) = run_rosetta_code("w107_x64_pf", &["_main"], vec![Some(into_native_fn(c_pf))]) {
            assert_eq!(code, 42, "Rosetta 2 NULL-safe prefetcht0/prefetchw + CMovMem failed: {code}");
        }
    }

    #[test]
    fn wave108_x64_slp_ptest_carry_adc_sbb_vecbinmem_and_pinned_leabasedisp_live_rosetta() {
        use crate::ir::{AbiReg, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty, VecBinOp, VecElem};

        // ---- 1. 1-insn SSE4.1 `PTest` for `Or(VecExtract(I64, v, 0), VecExtract(I64, v, 1)) ==/!= 0` ----
        // fn slp_eq16(p: ptr, q: ptr) -> i64 {
        //   let x = vxor(vload(p), vload(q));
        //   let nz = or(extract_i64(x, 0), extract_i64(x, 1));
        //   if nz == 0 { 10 } else { 0 }
        // }
        let mut f_eq16 = SsaFn::new(1, "w108_slp_eq16".into());
        let [eb0, eb_eq, eb_ne] = new_blocks(&mut f_eq16);
        let [ep, eq] = new_vals(&mut f_eq16, Ty::Ptr);
        let [eva, evb, evx] = new_vals(&mut f_eq16, Ty::V128);
        let [elo, ehi, eor, ez] = new_vals(&mut f_eq16, Ty::I64);
        let ecmp = f_eq16.new_val(Ty::I8);
        let [er10, er0] = new_vals(&mut f_eq16, Ty::I64);
        f_eq16.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ep), (AbiReg::Gpr(1), Ty::Ptr, eq)];
        f_eq16.blocks[eb0.index()].insts = vec![
            Inst::Param { dst: ep, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: eq, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: eva, ty: Ty::V128, ptr: ep, off: 0 },
            Inst::Load { dst: evb, ty: Ty::V128, ptr: eq, off: 0 },
            Inst::VecBin { dst: evx, elem: VecElem::I64, op: VecBinOp::Xor, lhs: eva, rhs: evb },
            Inst::VecExtract { dst: elo, dst_ty: Ty::I64, elem: VecElem::I64, vec: evx, lane: 0 },
            Inst::VecExtract { dst: ehi, dst_ty: Ty::I64, elem: VecElem::I64, vec: evx, lane: 1 },
            Inst::IntBin { dst: eor, ty: Ty::I64, op: IntBinOp::Or, lhs: elo, rhs: ehi },
            Inst::Const { dst: ez, ty: Ty::I64, val: 0 },
            Inst::ICmp { dst: ecmp, ty: Ty::I64, op: ICmpOp::Eq, lhs: eor, rhs: ez },
        ];
        f_eq16.blocks[eb0.index()].term = Terminator::BrIf { cond: ecmp, then_bb: eb_eq, else_bb: eb_ne };
        f_eq16.blocks[eb_eq.index()].insts = vec![Inst::Const { dst: er10, ty: Ty::I64, val: 10 }];
        f_eq16.blocks[eb_eq.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, er10)]);
        f_eq16.blocks[eb_ne.index()].insts = vec![Inst::Const { dst: er0, ty: Ty::I64, val: 0 }];
        f_eq16.blocks[eb_ne.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, er0)]);

        let mut mf_eq16 = isel::select_fn(&f_eq16, &X64Target::MACOS).expect("isel slp_eq16 MACOS");
        assert!(
            mf_eq16.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, mir::X64Inst::PTest { .. })),
            "SSE4.1 must fold Or(VecExtract(I64,0), VecExtract(I64,1)) == 0 into 1-insn PTest: {:?}",
            mf_eq16.blocks[0].insts
        );
        assert!(
            !mf_eq16.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, mir::X64Inst::VecExtract { .. })),
            "PTest fold must eliminate both VecExtract(I64) crossings: {:?}",
            mf_eq16.blocks[0].insts
        );
        assert!(regalloc::allocate(&mut mf_eq16), "regalloc slp_eq16");
        peep::run(&mut mf_eq16);
        assert_eq!(check::lost_flags(&mf_eq16), None, "slp_eq16 lost_flags");
        assert_eq!(check::undefined_read(&mf_eq16), None, "slp_eq16 undefined_read");
        let c_eq16 = emit::emit_fn(&mf_eq16).expect("emit slp_eq16");
        assert!(
            c_eq16.bytes.windows(3).any(|w| w == [0x0F, 0x38, 0x17]),
            "must emit SSE4.1 ptest (`0F 38 17`)"
        );

        // Baseline (no SSE4.1) must fall back cleanly without PTest.
        let mf_eq16_base = isel::select_fn(&f_eq16, &X64Target::LINUX).expect("isel slp_eq16 LINUX");
        assert!(
            !mf_eq16_base.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, mir::X64Inst::PTest { .. })),
            "LINUX baseline without SSE4.1 must not emit PTest"
        );
        let _ = compile_fn(&f_eq16, &X64Target::LINUX).expect("compile slp_eq16 LINUX");

        // ---- 2. Carry-Chain Idioms (`adc d, 0`, `sbb d, 0`, `sbb d, d`, `bt + adc d, 0`) + `VecBinMem` ----
        let mut mf_carry_vec = mir::X64Func { frame_bytes: 24, local_bytes: 16, frameless: false, ..mir::X64Func::test_new(2, vec![mir::X64Block {
                insts: vec![
                    // Keep SIB index R11 live across VecBinMem (regression guard on x64_gpr_use_mask!).
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::R11), is64: true, val: 0 },
                    // Build v0 = [10i64, 20i64], store to 16B-aligned [rsp + 0].
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::R8), is64: true, val: 10 },
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::R9), is64: true, val: 20 },
                    mir::X64Inst::VecConst { dst: mir::X64Reg::phys(0), all_ones: false },
                    mir::X64Inst::VecInsert {
                        dst: mir::X64Reg::phys(0),
                        elem: VecElem::I64,
                        vec: mir::X64Reg::phys(0),
                        lane: 0,
                        val: mir::X64Reg::phys(mir::R8),
                    },
                    mir::X64Inst::VecInsert {
                        dst: mir::X64Reg::phys(0),
                        elem: VecElem::I64,
                        vec: mir::X64Reg::phys(0),
                        lane: 1,
                        val: mir::X64Reg::phys(mir::R9),
                    },
                    mir::X64Inst::Store {
                        src: mir::X64Reg::phys(0),
                        size: mir::X64MemSize::V128,
                        mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RSP), disp: 0 },
                    },
                    // Build xmm1 = [3i64, 4i64], then VecBinMem paddq xmm1, [rsp + r11*1 + 0] -> [13, 24] (sum = 37).
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::R8), is64: true, val: 3 },
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::R9), is64: true, val: 4 },
                    mir::X64Inst::VecConst { dst: mir::X64Reg::phys(1), all_ones: false },
                    mir::X64Inst::VecInsert {
                        dst: mir::X64Reg::phys(1),
                        elem: VecElem::I64,
                        vec: mir::X64Reg::phys(1),
                        lane: 0,
                        val: mir::X64Reg::phys(mir::R8),
                    },
                    mir::X64Inst::VecInsert {
                        dst: mir::X64Reg::phys(1),
                        elem: VecElem::I64,
                        vec: mir::X64Reg::phys(1),
                        lane: 1,
                        val: mir::X64Reg::phys(mir::R9),
                    },
                    mir::X64Inst::VecBinMem {
                        dst: mir::X64Reg::phys(1),
                        elem: VecElem::I64,
                        op: VecBinOp::Add,
                        lhs: mir::X64Reg::phys(1),
                        mem: mir::X64Mem::Sib {
                            base: mir::X64Reg::phys(mir::RSP),
                            idx: mir::X64Reg::phys(mir::R11),
                            scale: 1,
                            disp: 0,
                        },
                    },
                    mir::X64Inst::VecExtract {
                        dst: mir::X64Reg::phys(mir::RAX),
                        elem: VecElem::I64,
                        vec: mir::X64Reg::phys(1),
                        lane: 0,
                    },
                    mir::X64Inst::VecExtract {
                        dst: mir::X64Reg::phys(mir::RDX),
                        elem: VecElem::I64,
                        vec: mir::X64Reg::phys(1),
                        lane: 1,
                    },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: mir::X64Reg::phys(mir::RAX),
                        rhs: mir::X64Reg::phys(mir::RDX),
                    },
                    // RAX = 37. Now test carry-chain peepholes!
                    // (a) 5 <u 10 -> CF=1; SetCc(B) rcx; Add rax, rcx => adc rax, 0 -> RAX = 38.
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::R8), is64: true, val: 5 },
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::R9), is64: true, val: 10 },
                    mir::X64Inst::Cmp { is64: true, lhs: mir::X64Reg::phys(mir::R8), rhs: mir::X64Reg::phys(mir::R9) },
                    mir::X64Inst::SetCc { dst: mir::X64Reg::phys(mir::RCX), cc: mir::X64Cc::B },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: mir::X64Reg::phys(mir::RAX),
                        rhs: mir::X64Reg::phys(mir::RCX),
                    },
                    // (b) 10 <u 5 -> CF=0; SetCc(B) rcx; Add rax, rcx => adc rax, 0 -> RAX = 38.
                    mir::X64Inst::Cmp { is64: true, lhs: mir::X64Reg::phys(mir::R9), rhs: mir::X64Reg::phys(mir::R8) },
                    mir::X64Inst::SetCc { dst: mir::X64Reg::phys(mir::RCX), cc: mir::X64Cc::B },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: mir::X64Reg::phys(mir::RAX),
                        rhs: mir::X64Reg::phys(mir::RCX),
                    },
                    // (c) 5 <u 10 -> CF=1; SetCc(B) rcx; Sub rax, rcx => sbb rax, 0 -> RAX = 37.
                    mir::X64Inst::Cmp { is64: true, lhs: mir::X64Reg::phys(mir::R8), rhs: mir::X64Reg::phys(mir::R9) },
                    mir::X64Inst::SetCc { dst: mir::X64Reg::phys(mir::RCX), cc: mir::X64Cc::B },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Sub,
                        lhs: mir::X64Reg::phys(mir::RAX),
                        rhs: mir::X64Reg::phys(mir::RCX),
                    },
                    // (d) 5 <u 10 -> CF=1; SetCc(B) rdx; Neg rdx => sbb rdx, rdx (-1); Sub rax, rdx -> RAX = 38.
                    mir::X64Inst::Cmp { is64: true, lhs: mir::X64Reg::phys(mir::R8), rhs: mir::X64Reg::phys(mir::R9) },
                    mir::X64Inst::SetCc { dst: mir::X64Reg::phys(mir::RDX), cc: mir::X64Cc::B },
                    mir::X64Inst::Unary {
                        dst: mir::X64Reg::phys(mir::RDX),
                        is64: true,
                        op: mir::X64UnaryOp::Neg,
                        src: mir::X64Reg::phys(mir::RDX),
                    },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Sub,
                        lhs: mir::X64Reg::phys(mir::RAX),
                        rhs: mir::X64Reg::phys(mir::RDX),
                    },
                    // (e) BtImm bit 3 of 0b1000 (CF=1); SetCc(B) rcx; Add rax, rcx => adc rax, 0 -> RAX = 39!
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::R10), is64: true, val: 0b1000 },
                    mir::X64Inst::BtImm { is64: true, lhs: mir::X64Reg::phys(mir::R10), bit: 3 },
                    mir::X64Inst::SetCc { dst: mir::X64Reg::phys(mir::RCX), cc: mir::X64Cc::B },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: mir::X64Reg::phys(mir::RAX),
                        rhs: mir::X64Reg::phys(mir::RCX),
                    },
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }], X64Features::MACOS) };
        peep::run(&mut mf_carry_vec);
        assert_eq!(check::lost_flags(&mf_carry_vec), None, "carry+vecbinmem lost_flags");
        assert_eq!(check::undefined_read(&mf_carry_vec), None, "carry+vecbinmem undefined_read");
        let insts_cv = &mf_carry_vec.blocks[0].insts;
        assert!(
            insts_cv.iter().any(|i| matches!(i, mir::X64Inst::MovImm { dst, val: 0, .. } if *dst == mir::X64Reg::phys(mir::R11))),
            "VecBinMem SIB index R11 must stay live (never dead-def eliminated!): {:?}",
            insts_cv
        );
        assert!(
            insts_cv.iter().any(|i| matches!(i, mir::X64Inst::AdcSbbImm { is_sub: false, imm: 0, .. })),
            "SetCc(B) + Add must fold to AdcSbbImm(adc d, 0): {:?}",
            insts_cv
        );
        assert!(
            insts_cv.iter().any(|i| matches!(i, mir::X64Inst::AdcSbbImm { is_sub: true, imm: 0, .. })),
            "SetCc(B) + Sub must fold to AdcSbbImm(sbb d, 0): {:?}",
            insts_cv
        );
        assert!(
            insts_cv.iter().any(|i| matches!(i, mir::X64Inst::AdcSbb { is_sub: true, dst, lhs, rhs, .. } if dst == lhs && lhs == rhs)),
            "SetCc(B) + Neg must fold to AdcSbb(sbb d, d): {:?}",
            insts_cv
        );
        assert!(
            !insts_cv.iter().any(|i| matches!(i, mir::X64Inst::SetCc { .. })),
            "all 5 SetCc(B) instructions must be folded into adc/sbb: {:?}",
            insts_cv
        );
        let c_carry_vec = emit::emit_fn(&mf_carry_vec).expect("emit carry+vecbinmem");

        // ---- 3. `RematDef::LeaBaseDisp` on `I-02` `PinnedCallee` (`r15`) ----
        // Vreg `v0 = Lea(BaseDisp(r15, 8))` is live across a Call; subsequent `Load(BaseDisp(v0, 8))`
        // must rematerialize & fold directly to `Load(BaseDisp(r15, 16))` with 0 spills!
        let mut mf_remat = mir::X64Func { vreg_class: vec![mir::X64RegClass::Gpr, mir::X64RegClass::Gpr], vreg_hint: vec![u8::MAX, u8::MAX], has_calls: true, frameless: false, pinned_entry_gpr_mask: 1 << mir::R15, ..mir::X64Func::test_new(3, vec![mir::X64Block::test_new(vec![
                    mir::X64Inst::Lea {
                        dst: mir::X64Reg(0),
                        mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::R15), disp: 8 },
                    },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(2),
                        arg_gpr_mask: 0,
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << mir::RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::Load {
                        dst: mir::X64Reg(1),
                        size: mir::X64MemSize::U64,
                        mem: mir::X64Mem::BaseDisp { base: mir::X64Reg(0), disp: 8 },
                    },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: mir::X64Reg::phys(mir::RAX),
                        rhs: mir::X64Reg(1),
                    },
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ])], X64Features::MACOS) };
        assert!(
            regalloc::allocate_with_reserved(&mut mf_remat, 1 << mir::R15, 0),
            "regalloc pinned LeaBaseDisp"
        );
        peep::run(&mut mf_remat);
        assert_eq!(check::lost_flags(&mf_remat), None, "pinned LeaBaseDisp lost_flags");
        assert_eq!(check::undefined_read(&mf_remat), None, "pinned LeaBaseDisp undefined_read");
        assert!(
            mf_remat.blocks[0].insts.iter().any(|i| matches!(
                i,
                mir::X64Inst::Load { mem: mir::X64Mem::BaseDisp { base, disp: 16 }, .. }
                    | mir::X64Inst::AluMem { mem: mir::X64Mem::BaseDisp { base, disp: 16 }, .. }
                    if *base == mir::X64Reg::phys(mir::R15)
            )),
            "pinned r15 LeaBaseDisp(8) + Load(8) must fold to [r15 + 16] with 0 spills: {:?}",
            mf_remat.blocks[0].insts
        );
        assert_eq!(mf_remat.saved_gpr_mask, 0, "pinned r15 LeaBaseDisp remat must need 0 callee-saved GPRs!");
        let c_remat = emit::emit_fn(&mf_remat).expect("emit pinned LeaBaseDisp");

        // ---- 4. Live Rosetta 2 Driver (`_main` fid=0) ----
        // Allocates 32B stack buffer: [0..16] = {7, 200}, [16..32] = {7, 200}, then modifies [24..32] = 201.
        //   r1 = w108_slp_eq16(&buf[0], &buf[16]) -> 10 (equal!)
        //   buf[24] = 201;
        //   r2 = w108_slp_eq16(&buf[0], &buf[16]) -> 0 (unequal in hi lane!)
        //   r3 = w108_remat() with r15 = &buf[0]  -> w108_carry_vec() (39) + buf[16] (7) = 46!
        // Total = 10 + 0 + 46 = 56!
        let mut mf_main = mir::X64Func { has_calls: true, frame_bytes: 40, // 2 saved GPRs (16B) + 8B return addr -> +40B = 64B (16B aligned!)
            local_bytes: 32, saved_gpr_mask: (1 << mir::callee_saved_bit(mir::RBX).unwrap())
                | (1 << mir::callee_saved_bit(mir::R15).unwrap()), frameless: false, ..mir::X64Func::test_new(0, vec![mir::X64Block {
                insts: vec![
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U64, mem: mir::X64Mem::Spill { off: 0 }, imm: 7 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U64, mem: mir::X64Mem::Spill { off: 8 }, imm: 200 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U64, mem: mir::X64Mem::Spill { off: 16 }, imm: 7 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U64, mem: mir::X64Mem::Spill { off: 24 }, imm: 200 },
                    // r1 = w108_slp_eq16(rsp+0, rsp+16) -> 10
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RDI), mem: mir::X64Mem::Spill { off: 0 } },
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RSI), mem: mir::X64Mem::Spill { off: 16 } },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(1),
                        arg_gpr_mask: (1 << mir::RDI) | (1 << mir::RSI),
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << mir::RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::Mov { dst: mir::X64Reg::phys(mir::RBX), src: mir::X64Reg::phys(mir::RAX), class: mir::X64RegClass::Gpr },
                    // Mutate hi lane at [rsp+24] -> 201; r2 = w108_slp_eq16(rsp+0, rsp+16) -> 0
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U64, mem: mir::X64Mem::Spill { off: 24 }, imm: 201 },
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RDI), mem: mir::X64Mem::Spill { off: 0 } },
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RSI), mem: mir::X64Mem::Spill { off: 16 } },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(1),
                        arg_gpr_mask: (1 << mir::RDI) | (1 << mir::RSI),
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << mir::RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RBX),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: mir::X64Reg::phys(mir::RBX),
                        rhs: mir::X64Reg::phys(mir::RAX),
                    },
                    // r3 = w108_remat() with r15 = rsp+0 -> calls w108_carry_vec() (39) + [r15+16] (7) = 46!
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::R15), mem: mir::X64Mem::Spill { off: 0 } },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(3),
                        arg_gpr_mask: 0,
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << mir::RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: mir::X64Reg::phys(mir::RAX),
                        rhs: mir::X64Reg::phys(mir::RBX),
                    },
                    // Expected exit code: 10 + 0 + 46 = 56!
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }], X64Features::MACOS) };
        let c_main = emit::emit_fn(&mf_main).expect("emit w108 main");
        let _ = &mut mf_main;

        if let Some(code) = run_rosetta_code("w108_x64", &[
            "_main",
            "_w108_slp_eq16",
            "_w108_carry_vec",
            "_w108_remat",
        ], vec![
            Some(into_native_fn(c_main)),
            Some(into_native_fn(c_eq16)),
            Some(into_native_fn(c_carry_vec)),
            Some(into_native_fn(c_remat)),
        ]) {
            assert_eq!(code, 56, "Rosetta 2 Wave 108 (PTest + adc/sbb + VecBinMem + pinned LeaBaseDisp) failed: {code}");
        }
    }

    #[test]
    fn wave109_x64_flt_minmax_ucomimem_and_zero_bounds_check_switch_live_rosetta() {
        use crate::ir::{AbiReg, FCmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty};

        // ---- 1. IEEE-754 Exact `minsd` / `maxsd` (`FltMinMax` + `FltMinMaxMem`) ----
        // fn fmin_mem(a: f64, pb: *const f64) -> f64 { let b = *pb; if a < b { a } else { b } }
        let mut f_min = SsaFn::new(1, "w109_fmin_mem".into());
        let mb0 = f_min.new_block();
        let ma = f_min.new_val(Ty::F64);
        let mpb = f_min.new_val(Ty::Ptr);
        let mb = f_min.new_val(Ty::F64);
        let mcmp = f_min.new_val(Ty::I8);
        let mres = f_min.new_val(Ty::F64);
        f_min.params = vec![(AbiReg::Fpr(0), Ty::F64, ma), (AbiReg::Gpr(0), Ty::Ptr, mpb)];
        f_min.blocks[mb0.index()].insts = vec![
            Inst::Param { dst: ma, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            Inst::Param { dst: mpb, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: mb, ty: Ty::F64, ptr: mpb, off: 0 },
            Inst::FCmp { dst: mcmp, ty: Ty::F64, op: FCmpOp::Lt, lhs: ma, rhs: mb },
            Inst::Select { dst: mres, ty: Ty::F64, cond: mcmp, tval: ma, fval: mb },
        ];
        f_min.blocks[mb0.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F64, mres)]);

        let mut mf_min = isel::select_fn(&f_min, &X64Target::MACOS).expect("isel fmin_mem");
        assert!(
            mf_min.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::FltMinMaxMem { is64: true, is_max: false, .. })),
            "Select(FCmp(Lt, a, *pb), a, *pb) must fold to 1-insn FltMinMaxMem (`minsd xmm, [rdi]`): {:?}",
            mf_min.blocks[0].insts
        );
        assert!(
            !mf_min.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::MovGprXmm { .. } | mir::X64Inst::UComi { .. })),
            "FltMinMaxMem must eliminate all XMM<->GPR crossings and UComi: {:?}",
            mf_min.blocks[0].insts
        );
        assert!(regalloc::allocate(&mut mf_min), "regalloc fmin_mem");
        peep::run(&mut mf_min);
        assert_eq!(check::lost_flags(&mf_min), None);
        assert_eq!(check::undefined_read(&mf_min), None);
        let c_min = emit::emit_fn(&mf_min).expect("emit fmin_mem");
        assert!(c_min.bytes.windows(3).any(|w| w == [0xF2, 0x0F, 0x5D]), "must emit minsd (`F2 0F 5D`)");

        // fn fmax_swapped(a: f64, b: f64) -> f64 { if a < b { b } else { a } } -> `maxsd(b, a)`!
        let mut f_max = SsaFn::new(2, "w109_fmax_swapped".into());
        let xb0 = f_max.new_block();
        let [xa, xb] = new_vals(&mut f_max, Ty::F64);
        let xcmp = f_max.new_val(Ty::I8);
        let xres = f_max.new_val(Ty::F64);
        f_max.params = vec![(AbiReg::Fpr(0), Ty::F64, xa), (AbiReg::Fpr(1), Ty::F64, xb)];
        f_max.blocks[xb0.index()].insts = vec![
            Inst::Param { dst: xa, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            Inst::Param { dst: xb, ty: Ty::F64, reg: AbiReg::Fpr(1) },
            Inst::FCmp { dst: xcmp, ty: Ty::F64, op: FCmpOp::Lt, lhs: xa, rhs: xb },
            Inst::Select { dst: xres, ty: Ty::F64, cond: xcmp, tval: xb, fval: xa },
        ];
        f_max.blocks[xb0.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F64, xres)]);
        let mut mf_max = isel::select_fn(&f_max, &X64Target::MACOS).expect("isel fmax_swapped");
        assert!(
            mf_max.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::FltMinMax { is64: true, is_max: true, .. })),
            "Select(FCmp(Lt, a, b), b, a) must fold to 1-insn FltMinMax (`maxsd`): {:?}",
            mf_max.blocks[0].insts
        );
        assert!(regalloc::allocate(&mut mf_max), "regalloc fmax_swapped");
        peep::run(&mut mf_max);
        let c_max = emit::emit_fn(&mf_max).expect("emit fmax_swapped");
        let has_maxsd = c_max.bytes.windows(3).any(|w| w == [0xF2, 0x0F, 0x5F])
            || c_max.bytes.windows(4).any(|w| w[0] == 0xF2 && (w[1] & 0xF0) == 0x40 && w[2] == 0x0F && w[3] == 0x5F);
        assert!(has_maxsd, "must emit maxsd (`F2 [REX] 0F 5F`): {:02X?}", c_max.bytes);

        // ---- 2. `BrIf(FCmp)` `UComiMem` load folding ----
        let mut f_brf = SsaFn::new(3, "w109_br_fcmp_mem".into());
        let [fb0, fb_t, fb_e] = new_blocks(&mut f_brf);
        let fa = f_brf.new_val(Ty::F64);
        let fpb = f_brf.new_val(Ty::Ptr);
        let fb = f_brf.new_val(Ty::F64);
        let fcmp = f_brf.new_val(Ty::I8);
        let [fr1, fr0] = new_vals(&mut f_brf, Ty::I64);
        f_brf.params = vec![(AbiReg::Fpr(0), Ty::F64, fa), (AbiReg::Gpr(0), Ty::Ptr, fpb)];
        f_brf.blocks[fb0.index()].insts = vec![
            Inst::Param { dst: fa, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            Inst::Param { dst: fpb, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: fb, ty: Ty::F64, ptr: fpb, off: 0 },
            Inst::FCmp { dst: fcmp, ty: Ty::F64, op: FCmpOp::Gt, lhs: fa, rhs: fb },
        ];
        f_brf.blocks[fb0.index()].term = Terminator::BrIf { cond: fcmp, then_bb: fb_t, else_bb: fb_e };
        f_brf.blocks[fb_t.index()].insts = vec![Inst::Const { dst: fr1, ty: Ty::I64, val: 11 }];
        f_brf.blocks[fb_t.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, fr1)]);
        f_brf.blocks[fb_e.index()].insts = vec![Inst::Const { dst: fr0, ty: Ty::I64, val: 0 }];
        f_brf.blocks[fb_e.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, fr0)]);
        let mf_brf = isel::select_fn(&f_brf, &X64Target::MACOS).expect("isel br_fcmp_mem");
        assert!(
            mf_brf.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::UComiMem { is64: true, .. })),
            "BrIf(FCmp(Gt, a, *pb)) must fold Load into UComiMem: {:?}",
            mf_brf.blocks[0].insts
        );
        let c_brf = compile_fn(&f_brf, &X64Target::MACOS).expect("compile br_fcmp_mem");

        // ---- 3. Zero-Bounds-Check Exhaustive Jump Table (`tag & 7` across 8 cases `0..8`) ----
        let mut f_sw = SsaFn::new(4, "w109_zbc_switch".into());
        let [sb0, sb_def] = new_blocks(&mut f_sw);
        let [sx, stag, sdefv] = new_vals(&mut f_sw, Ty::I64);
        f_sw.params = vec![(AbiReg::Gpr(0), Ty::I64, sx)];
        f_sw.blocks[sb0.index()].insts = vec![
            Inst::Param { dst: sx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: stag, ty: Ty::I64, op: IntBinOp::And, lhs: sx, imm: 7 },
        ];
        let mut cases = Vec::new();
        for k in 0u64..8 {
            let b = f_sw.new_block();
            let v = f_sw.new_val(Ty::I64);
            f_sw.blocks[b.index()].insts = vec![Inst::Const { dst: v, ty: Ty::I64, val: 20 + k }];
            f_sw.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
            cases.push((k, b));
        }
        f_sw.blocks[sb_def.index()].insts = vec![Inst::Const { dst: sdefv, ty: Ty::I64, val: 99 }];
        f_sw.blocks[sb_def.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sdefv)]);
        f_sw.blocks[sb0.index()].term = Terminator::Switch { val: stag, ty: Ty::I64, default: sb_def, cases };

        let mf_sw = isel::select_fn(&f_sw, &X64Target::MACOS).expect("isel zbc_switch");
        assert!(
            mf_sw.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::JmpTable { targets, .. } if targets.len() == 8)),
            "8-case switch must emit JmpTable: {:?}",
            mf_sw.blocks[0].insts
        );
        assert!(
            !mf_sw.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::CmpImm { .. } | mir::X64Inst::Jcc { .. })),
            "exhaustive `tag & 7` switch must OMIT bounds check `cmp idx, 8; jae default`: {:?}",
            mf_sw.blocks[0].insts
        );
        let c_sw = compile_fn(&f_sw, &X64Target::MACOS).expect("compile zbc_switch");
        // Zero-push/zero-pop JmpTable: entry must NOT emit `push rax` (`0x50`) or `push rcx` (`0x51`)!
        assert!(
            !c_sw.bytes.iter().take(24).any(|&b| b == 0x50 || b == 0x51),
            "JmpTable with dead idx/caller-saved scratch must emit 0 push/pop: {:02X?}",
            &c_sw.bytes[..c_sw.bytes.len().min(32)]
        );

        // ---- 4. Live Rosetta 2 Execution: IEEE-754 minsd/maxsd (incl. NaN + -0.0/+0.0) + UComiMem + ZBC Switch ----
        // `_main` (fid=0):
        //   slot[0] = 3.0f64, slot[8] = 7.0f64, slot[16] = NaN, slot[24] = -0.0f64
        //   r1 = fmin_mem(7.0, &slot[0])     = 3.0   -> cvttsd2si = 3
        //   r2 = fmin_mem(NaN, &slot[0])     = 3.0   (NaN < 3.0 is false -> returns b=3.0!) -> +3 = 6
        //   r3 = fmax_swapped(3.0, 9.0)      = 9.0   -> +9 = 15
        //   r4 = fmax_swapped(NaN, 5.0)      = NaN   (NaN < 5.0 is false -> returns a=NaN; check NaN via ucomisd JP -> +4 = 19)
        //   r5 = br_fcmp_mem(7.0, &slot[0])  = 11    -> +11 = 30
        //   r6 = zbc_switch(101)             = 20 + (101 & 7) = 25 -> +25 = 55!
        //   r7 = fmin_mem(-0.0, &+0.0)       = +0.0  (sign bit == 0, since -0.0 < +0.0 is false -> returns src=+0.0!) -> +7 = 62!
        let mut mf_main = mir::X64Func { has_calls: true, frame_bytes: 32, // 1 saved GPR (8B) + 8B retaddr -> +32B = 48B (16B aligned!)
            local_bytes: 16, saved_gpr_mask: 1 << mir::callee_saved_bit(mir::RBX).unwrap(), frameless: false, ..mir::X64Func::test_new(0, vec![mir::X64Block {
                insts: vec![
                    // slot[0] = 3.0, slot[8] = +0.0
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 3.0f64.to_bits() },
                    mir::X64Inst::Store { src: mir::X64Reg::phys(mir::RAX), size: mir::X64MemSize::U64, mem: mir::X64Mem::Spill { off: 0 } },
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 0.0f64.to_bits() },
                    mir::X64Inst::Store { src: mir::X64Reg::phys(mir::RAX), size: mir::X64MemSize::U64, mem: mir::X64Mem::Spill { off: 8 } },
                    // r1 = fmin_mem(7.0, &slot[0]) -> 3.0
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 7.0f64.to_bits() },
                    mir::X64Inst::MovGprXmm { dst: mir::X64Reg::phys(0), src: mir::X64Reg::phys(mir::RAX), is64: true, to_xmm: true },
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RDI), mem: mir::X64Mem::Spill { off: 0 } },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(1),
                        arg_gpr_mask: 1 << mir::RDI,
                        arg_xmm_mask: 1 << 0,
                        ret_gpr_mask: 0,
                        ret_xmm_mask: 1 << 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::FltToInt { dst: mir::X64Reg::phys(mir::RBX), dst_64: true, src_64: true, signed: true, src: mir::X64Reg::phys(0) },
                    // r2 = fmin_mem(NaN, &slot[0]) -> 3.0
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: f64::NAN.to_bits() },
                    mir::X64Inst::MovGprXmm { dst: mir::X64Reg::phys(0), src: mir::X64Reg::phys(mir::RAX), is64: true, to_xmm: true },
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RDI), mem: mir::X64Mem::Spill { off: 0 } },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(1),
                        arg_gpr_mask: 1 << mir::RDI,
                        arg_xmm_mask: 1 << 0,
                        ret_gpr_mask: 0,
                        ret_xmm_mask: 1 << 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::FltToInt { dst: mir::X64Reg::phys(mir::RAX), dst_64: true, src_64: true, signed: true, src: mir::X64Reg::phys(0) },
                    mir::X64Inst::Alu { dst: mir::X64Reg::phys(mir::RBX), is64: true, op: mir::X64AluOp::Add, lhs: mir::X64Reg::phys(mir::RBX), rhs: mir::X64Reg::phys(mir::RAX) },
                    // r3 = fmax_swapped(3.0, 9.0) -> 9.0
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 3.0f64.to_bits() },
                    mir::X64Inst::MovGprXmm { dst: mir::X64Reg::phys(0), src: mir::X64Reg::phys(mir::RAX), is64: true, to_xmm: true },
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 9.0f64.to_bits() },
                    mir::X64Inst::MovGprXmm { dst: mir::X64Reg::phys(1), src: mir::X64Reg::phys(mir::RAX), is64: true, to_xmm: true },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(2),
                        arg_gpr_mask: 0,
                        arg_xmm_mask: (1 << 0) | (1 << 1),
                        ret_gpr_mask: 0,
                        ret_xmm_mask: 1 << 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::FltToInt { dst: mir::X64Reg::phys(mir::RAX), dst_64: true, src_64: true, signed: true, src: mir::X64Reg::phys(0) },
                    mir::X64Inst::Alu { dst: mir::X64Reg::phys(mir::RBX), is64: true, op: mir::X64AluOp::Add, lhs: mir::X64Reg::phys(mir::RBX), rhs: mir::X64Reg::phys(mir::RAX) },
                    // r4 = fmin_mem(-0.0, &+0.0) -> must return +0.0 (bits == 0, NOT -0.0!) -> add 7 iff bits == 0!
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: (-0.0f64).to_bits() },
                    mir::X64Inst::MovGprXmm { dst: mir::X64Reg::phys(0), src: mir::X64Reg::phys(mir::RAX), is64: true, to_xmm: true },
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RDI), mem: mir::X64Mem::Spill { off: 8 } },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(1),
                        arg_gpr_mask: 1 << mir::RDI,
                        arg_xmm_mask: 1 << 0,
                        ret_gpr_mask: 0,
                        ret_xmm_mask: 1 << 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::MovGprXmm { dst: mir::X64Reg::phys(mir::RAX), src: mir::X64Reg::phys(0), is64: true, to_xmm: false },
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RCX), is64: true, val: 0 },
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RDX), is64: true, val: 7 },
                    mir::X64Inst::Test { is64: true, lhs: mir::X64Reg::phys(mir::RAX), rhs: mir::X64Reg::phys(mir::RAX) },
                    mir::X64Inst::CMov { dst: mir::X64Reg::phys(mir::RCX), is64: true, cc: mir::X64Cc::E, fval: mir::X64Reg::phys(mir::RCX), tval: mir::X64Reg::phys(mir::RDX) },
                    mir::X64Inst::Alu { dst: mir::X64Reg::phys(mir::RBX), is64: true, op: mir::X64AluOp::Add, lhs: mir::X64Reg::phys(mir::RBX), rhs: mir::X64Reg::phys(mir::RCX) },
                    // r5 = br_fcmp_mem(7.0, &slot[0]) -> 11
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 7.0f64.to_bits() },
                    mir::X64Inst::MovGprXmm { dst: mir::X64Reg::phys(0), src: mir::X64Reg::phys(mir::RAX), is64: true, to_xmm: true },
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RDI), mem: mir::X64Mem::Spill { off: 0 } },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(3),
                        arg_gpr_mask: 1 << mir::RDI,
                        arg_xmm_mask: 1 << 0,
                        ret_gpr_mask: 1 << mir::RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::Alu { dst: mir::X64Reg::phys(mir::RBX), is64: true, op: mir::X64AluOp::Add, lhs: mir::X64Reg::phys(mir::RBX), rhs: mir::X64Reg::phys(mir::RAX) },
                    // r6 = zbc_switch(101) -> 20 + 5 = 25
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RDI), is64: true, val: 101 },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(4),
                        arg_gpr_mask: 1 << mir::RDI,
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << mir::RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::Alu { dst: mir::X64Reg::phys(mir::RAX), is64: true, op: mir::X64AluOp::Add, lhs: mir::X64Reg::phys(mir::RAX), rhs: mir::X64Reg::phys(mir::RBX) },
                    // Expected exit code: 3 + 3 + 9 + 7 + 11 + 25 = 58!
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }], X64Features::MACOS) };
        let c_main = emit::emit_fn(&mf_main).expect("emit w109 main");
        let _ = &mut mf_main;

        if let Some(code) = run_rosetta_code("w109_x64", &[
            "_main",
            "_w109_fmin_mem",
            "_w109_fmax_swapped",
            "_w109_br_fcmp_mem",
            "_w109_zbc_switch",
        ], vec![
            Some(into_native_fn(c_main)),
            Some(into_native_fn(c_min)),
            Some(into_native_fn(c_max)),
            Some(c_brf),
            Some(c_sw),
        ]) {
            assert_eq!(code, 58, "Rosetta 2 Wave 109 (FltMinMax/Mem + UComiMem + ZBC Switch) failed: {code}");
        }
    }

    #[test]
    fn wave110_x64_mulwide_i32_i16_xmm_copy_elim_movddup_ptest_and_flt_shrinkwrap_live_rosetta() {
        use crate::ir::{AbiReg, Inst, SsaFn, Terminator, Ty, VecBinOp, VecElem};

        // ---- 1. `MulWideLoU`/`MulWideHiU` (baseline SSE2) & `MulWideLoS`/`MulWideHiS` (SSE4.1) on I32 ----
        // fn mulwide_i32(pa: ptr, pb: ptr) -> i64:
        //   a = vload(pa) = [0x8000_0001u32, 3, -3i32 as u32, 5]
        //   b = vload(pb) = [2, 10, 7, -4i32 as u32]
        //   lo_u = MulWideLoU(I32, a, b) -> [0x1_0000_0002u64, 30u64]
        //   hi_s = MulWideHiS(I32, a, b) -> [-21i64, -20i64]
        //   return ((lo_u[0] >> 32) + lo_u[1] + (hi_s[0] + hi_s[1]) + 50)
        //        = 1 + 30 + (-41) + 50 = 40!
        let mut f_mw32 = SsaFn::new(1, "w110_mulwide_i32".into());
        let b0 = f_mw32.new_block();
        let [pa, pb] = new_vals(&mut f_mw32, Ty::Ptr);
        let [va, vb, v_lou, v_his] = new_vals(&mut f_mw32, Ty::V128);
        let [e0, e0s, e1, e2, e3, s1, s2, s3, s4] = new_vals(&mut f_mw32, Ty::I64);
        f_mw32.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb)];
        f_mw32.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: va, ty: Ty::V128, ptr: pa, off: 0 },
            Inst::Load { dst: vb, ty: Ty::V128, ptr: pb, off: 0 },
            Inst::VecBin { dst: v_lou, elem: VecElem::I32, op: VecBinOp::MulWideLoU, lhs: va, rhs: vb },
            Inst::VecBin { dst: v_his, elem: VecElem::I32, op: VecBinOp::MulWideHiS, lhs: va, rhs: vb },
            Inst::VecExtract { dst: e0, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_lou, lane: 0 },
            Inst::IntBinImm { dst: e0s, ty: Ty::I64, op: crate::ir::IntBinOp::LShr, lhs: e0, imm: 32 },
            Inst::VecExtract { dst: e1, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_lou, lane: 1 },
            Inst::VecExtract { dst: e2, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_his, lane: 0 },
            Inst::VecExtract { dst: e3, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_his, lane: 1 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: e0s, rhs: e1 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: s1, rhs: e2 },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: s2, rhs: e3 },
            Inst::IntBinImm { dst: s4, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: s3, imm: 50 },
        ];
        f_mw32.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s4)]);

        let mut mf_mw32 = isel::select_fn(&f_mw32, &X64Target::MACOS).expect("isel mulwide_i32");
        assert!(regalloc::allocate(&mut mf_mw32), "regalloc mulwide_i32");
        peep::run(&mut mf_mw32);
        assert_eq!(check::lost_flags(&mf_mw32), None);
        assert_eq!(check::undefined_read(&mf_mw32), None);
        // Untied MulWide must need ZERO `movaps` copies even with BOTH `va` and `vb` live across MulWideLoU -> MulWideHiS!
        assert!(
            !mf_mw32.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::Mov { class: mir::X64RegClass::Xmm, .. })),
            "untied MulWideLoU + MulWideHiS must emit ZERO XMM copies: {:?}",
            mf_mw32.blocks[0].insts
        );
        let c_mw32 = emit::emit_fn(&mf_mw32).expect("emit mulwide_i32");
        assert!(c_mw32.bytes.windows(2).any(|w| w == [0x0F, 0xF4]), "must emit pmuludq (`0F F4`)");
        assert!(c_mw32.bytes.windows(3).any(|w| w == [0x0F, 0x38, 0x28]), "must emit pmuldq (`0F 38 28`)");

        // Also verify baseline Linux SSE2 supports MulWideLoU + MulWideHiU cleanly!
        let mut f_mw_linux = SsaFn::new(2, "w110_mulwide_i32_u_linux".into());
        let lb0 = f_mw_linux.new_block();
        let [lpa, lpb] = new_vals(&mut f_mw_linux, Ty::Ptr);
        let [lva, lvb, lhi] = new_vals(&mut f_mw_linux, Ty::V128);
        let le0 = f_mw_linux.new_val(Ty::I64);
        f_mw_linux.params = vec![(AbiReg::Gpr(0), Ty::Ptr, lpa), (AbiReg::Gpr(1), Ty::Ptr, lpb)];
        f_mw_linux.blocks[lb0.index()].insts = vec![
            Inst::Param { dst: lpa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lpb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: lva, ty: Ty::V128, ptr: lpa, off: 0 },
            Inst::Load { dst: lvb, ty: Ty::V128, ptr: lpb, off: 0 },
            Inst::VecBin { dst: lhi, elem: VecElem::I32, op: VecBinOp::MulWideHiU, lhs: lva, rhs: lvb },
            Inst::VecExtract { dst: le0, dst_ty: Ty::I64, elem: VecElem::I64, vec: lhi, lane: 1 },
        ];
        f_mw_linux.blocks[lb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, le0)]);
        let _ = compile_fn(&f_mw_linux, &X64Target::LINUX).expect("MulWideHiU must compile on baseline Linux SSE2!");

        // ---- 2. `MulWideLoU` + `MulWideHiS` on I16 (baseline SSE2 `pmulhuw`/`pmulhw` + `pmullw` + `punpck`) ----
        // a16 = [50000u16, 10, 0, 0, -200i16 as u16, 30, 0, 0]
        // b16 = [2,        5,  0, 0, 10,             -4i16 as u16, 0, 0]
        // lo_u[0] = 100000u32, lo_u[1] = 50u32 -> (100000 / 10000) + 50 = 60 (actually do (lo_u[0] >> 16) + lo_u[1] = 1 + 50 = 51)
        // hi_s[0] = -2000i32, hi_s[1] = -120i32 -> ((hi_s[0] + hi_s[1]) >> 7) = (-2120 >> 7) = -17
        // sum = 51 + (-17) = 34!
        let mut f_mw16 = SsaFn::new(2, "w110_mulwide_i16".into());
        let h0 = f_mw16.new_block();
        let [hpa, hpb] = new_vals(&mut f_mw16, Ty::Ptr);
        let [hva, hvb, hlou, hhis] = new_vals(&mut f_mw16, Ty::V128);
        let [he0, he0s, he1, he2, he3, hs1, hs2, hs2s, hs3] = new_vals(&mut f_mw16, Ty::I32);
        let hret = f_mw16.new_val(Ty::I64);
        f_mw16.params = vec![(AbiReg::Gpr(0), Ty::Ptr, hpa), (AbiReg::Gpr(1), Ty::Ptr, hpb)];
        f_mw16.blocks[h0.index()].insts = vec![
            Inst::Param { dst: hpa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: hpb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: hva, ty: Ty::V128, ptr: hpa, off: 0 },
            Inst::Load { dst: hvb, ty: Ty::V128, ptr: hpb, off: 0 },
            Inst::VecBin { dst: hlou, elem: VecElem::I16, op: VecBinOp::MulWideLoU, lhs: hva, rhs: hvb },
            Inst::VecBin { dst: hhis, elem: VecElem::I16, op: VecBinOp::MulWideHiS, lhs: hva, rhs: hvb },
            Inst::VecExtract { dst: he0, dst_ty: Ty::I32, elem: VecElem::I32, vec: hlou, lane: 0 },
            Inst::IntBinImm { dst: he0s, ty: Ty::I32, op: crate::ir::IntBinOp::LShr, lhs: he0, imm: 16 },
            Inst::VecExtract { dst: he1, dst_ty: Ty::I32, elem: VecElem::I32, vec: hlou, lane: 1 },
            Inst::VecExtract { dst: he2, dst_ty: Ty::I32, elem: VecElem::I32, vec: hhis, lane: 0 },
            Inst::VecExtract { dst: he3, dst_ty: Ty::I32, elem: VecElem::I32, vec: hhis, lane: 1 },
            Inst::IntBin { dst: hs1, ty: Ty::I32, op: crate::ir::IntBinOp::Add, lhs: he0s, rhs: he1 },
            Inst::IntBin { dst: hs2, ty: Ty::I32, op: crate::ir::IntBinOp::Add, lhs: he2, rhs: he3 },
            Inst::IntBinImm { dst: hs2s, ty: Ty::I32, op: crate::ir::IntBinOp::AShr, lhs: hs2, imm: 7 },
            Inst::IntBin { dst: hs3, ty: Ty::I32, op: crate::ir::IntBinOp::Add, lhs: hs1, rhs: hs2s },
            Inst::ZExt { dst: hret, dst_ty: Ty::I64, src_ty: Ty::I32, src: hs3 },
        ];
        f_mw16.blocks[h0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hret)]);
        let c_mw16 = compile_fn(&f_mw16, &X64Target::LINUX).expect("compile mulwide_i16 on baseline SSE2");

        // ---- 3. XMM copy elim + untied XMM retargeting + dead-XMM Load->FltBinMem + SSE3 movddup + SSE4.1 VecAnyTrue + Float Shrink-Wrap ----
        let mut mf_xmm = mir::X64Func { saved_gpr_mask: 1 << mir::callee_saved_bit(mir::RBX).unwrap(), frameless: false, ..mir::X64Func::test_new(3, vec![
                mir::X64Block {
                    insts: vec![
                        // Fast guard using UComi + JmpFcc (float shrink-wrap!)
                        mir::X64Inst::VecConst { dst: mir::X64Reg::phys(2), all_ones: false },
                        mir::X64Inst::UComi { is64: true, lhs: mir::X64Reg::phys(0), rhs: mir::X64Reg::phys(2) },
                        mir::X64Inst::JmpFcc { op: crate::ir::FCmpOp::Eq, target: 2 },
                        // Untied Load(xmm3) + Mov(xmm1, xmm3) -> retargeted directly into xmm1!
                        mir::X64Inst::Load { dst: mir::X64Reg::phys(3), size: mir::X64MemSize::F64, mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 0 } },
                        mir::X64Inst::Mov { dst: mir::X64Reg::phys(1), src: mir::X64Reg::phys(3), class: mir::X64RegClass::Xmm },
                        // Dead-XMM Load(xmm4) + FltBin(xmm1, xmm1, xmm4) -> folded into FltBinMem!
                        mir::X64Inst::Load { dst: mir::X64Reg::phys(4), size: mir::X64MemSize::F64, mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 0 } },
                        mir::X64Inst::FltBin { dst: mir::X64Reg::phys(1), is64: true, op: crate::ir::FltBinOp::FAdd, lhs: mir::X64Reg::phys(1), rhs: mir::X64Reg::phys(4) },
                        // SSE3 movddup (`VecSplat(F64)`) + SSE4.1 `VecAnyTrue(is_mask: false)` -> `ptest + setne`!
                        mir::X64Inst::VecSplat { dst: mir::X64Reg::phys(5), elem: VecElem::F64, src: mir::X64Reg::phys(1) },
                        mir::X64Inst::VecAnyTrue { dst: mir::X64Reg::phys(mir::RAX), vec: mir::X64Reg::phys(5), is_mask: false },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ],
                    succs: vec![2],
                    loop_depth: 0,
                    is_cold: false,
                },
                mir::X64Block {
                    insts: vec![
                        // Framed cold path touching callee-saved RBX across a Call (forces genuine frame in b1!)
                        mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RBX), is64: true, val: 99 },
                        mir::X64Inst::Call {
                            target: mir::X64CallTarget::Direct(1),
                            arg_gpr_mask: 0,
                            arg_xmm_mask: 0,
                            ret_gpr_mask: 1 << mir::RAX,
                            ret_xmm_mask: 0,
                            clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                            clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                            lpad: None,
                            lpad_catch: false,
                        },
                        mir::X64Inst::Alu {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: true,
                            op: mir::X64AluOp::Add,
                            lhs: mir::X64Reg::phys(mir::RAX),
                            rhs: mir::X64Reg::phys(mir::RBX),
                        },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: true,
                },
                mir::X64Block {
                    insts: vec![mir::X64Inst::Jmp(1)],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: true,
                },
            ], X64Features::MACOS) };
        peep::run(&mut mf_xmm);
        assert_eq!(check::lost_flags(&mf_xmm), None);
        assert_eq!(check::undefined_read(&mf_xmm), None);
        assert!(
            !mf_xmm.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::Mov { class: mir::X64RegClass::Xmm, .. })),
            "XMM copy elim must eliminate Mov(Xmm) via untied Load retargeting: {:?}",
            mf_xmm.blocks[0].insts
        );
        assert!(
            mf_xmm.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::FltBinMem { is64: true, .. })),
            "XMM peep must fold dead-XMM Load(F64)+FltBin into FltBinMem: {:?}",
            mf_xmm.blocks[0].insts
        );
        let c_xmm = emit::emit_fn(&mf_xmm).expect("emit w110 xmm+shrinkwrap");
        assert!(c_xmm.bytes.windows(3).any(|w| w == [0xF2, 0x0F, 0x12]), "SSE3 must emit movddup (`F2 0F 12`)");
        assert!(c_xmm.bytes.windows(3).any(|w| w == [0x0F, 0x38, 0x17]), "SSE4.1 VecAnyTrue must emit ptest (`0F 38 17`)");
        assert_ne!(c_xmm.bytes[0], 0x53, "float fast-return must shrink-wrap `push rbx` (`0x53`) past entry!");

        // ---- 4. Live Rosetta 2 Execution (`_main` fid=0) ----
        // Expected exit code: w110_mulwide_i32 (40) + w110_mulwide_i16 (34) + w110_xmm (1) = 75!
        let mut mf_main = mir::X64Func { has_calls: true, frame_bytes: 80, // 1 saved GPR (8B) + 8B retaddr + 80B = 96B (16B aligned!)
            local_bytes: 72, saved_gpr_mask: 1 << mir::callee_saved_bit(mir::RBX).unwrap(), frameless: false, ..mir::X64Func::test_new(0, vec![mir::X64Block {
                insts: vec![
                    // [rsp+0..16]  = a32 = [0x8000_0001, 3, -3, 5]
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 0 }, imm: -2147483647 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 4 }, imm: 3 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 8 }, imm: -3 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 12 }, imm: 5 },
                    // [rsp+16..32] = b32 = [2, 10, 7, -4]
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 16 }, imm: 2 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 20 }, imm: 10 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 24 }, imm: 7 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 28 }, imm: -4 },
                    // r1 = w110_mulwide_i32(rsp+0, rsp+16) -> 40
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RDI), mem: mir::X64Mem::Spill { off: 0 } },
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RSI), mem: mir::X64Mem::Spill { off: 16 } },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(1),
                        arg_gpr_mask: (1 << mir::RDI) | (1 << mir::RSI),
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << mir::RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::Mov { dst: mir::X64Reg::phys(mir::RBX), src: mir::X64Reg::phys(mir::RAX), class: mir::X64RegClass::Gpr },
                    // [rsp+32..48] = a16 = [50000u16, 10, 0, 0, -200i16, 30, 0, 0]
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U16, mem: mir::X64Mem::Spill { off: 32 }, imm: 50000u16 as i16 as i32 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U16, mem: mir::X64Mem::Spill { off: 34 }, imm: 10 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 36 }, imm: 0 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U16, mem: mir::X64Mem::Spill { off: 40 }, imm: -200 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U16, mem: mir::X64Mem::Spill { off: 42 }, imm: 30 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 44 }, imm: 0 },
                    // [rsp+48..64] = b16 = [2, 5, 0, 0, 10, -4i16, 0, 0]
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U16, mem: mir::X64Mem::Spill { off: 48 }, imm: 2 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U16, mem: mir::X64Mem::Spill { off: 50 }, imm: 5 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 52 }, imm: 0 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U16, mem: mir::X64Mem::Spill { off: 56 }, imm: 10 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U16, mem: mir::X64Mem::Spill { off: 58 }, imm: -4 },
                    mir::X64Inst::StoreImm { size: mir::X64MemSize::U32, mem: mir::X64Mem::Spill { off: 60 }, imm: 0 },
                    // r2 = w110_mulwide_i16(rsp+32, rsp+48) -> 34
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RDI), mem: mir::X64Mem::Spill { off: 32 } },
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RSI), mem: mir::X64Mem::Spill { off: 48 } },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(2),
                        arg_gpr_mask: (1 << mir::RDI) | (1 << mir::RSI),
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << mir::RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::Alu { dst: mir::X64Reg::phys(mir::RBX), is64: true, op: mir::X64AluOp::Add, lhs: mir::X64Reg::phys(mir::RBX), rhs: mir::X64Reg::phys(mir::RAX) },
                    // r3 = w110_xmm(xmm0 = 1.0, rdi = &2.5f64) -> 1 (non-zero via movddup + ptest + setne, zero push rbx!)
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 2.5f64.to_bits() },
                    mir::X64Inst::Store { src: mir::X64Reg::phys(mir::RAX), size: mir::X64MemSize::U64, mem: mir::X64Mem::Spill { off: 64 } },
                    mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 1.0f64.to_bits() },
                    mir::X64Inst::MovGprXmm { dst: mir::X64Reg::phys(0), src: mir::X64Reg::phys(mir::RAX), is64: true, to_xmm: true },
                    mir::X64Inst::Lea { dst: mir::X64Reg::phys(mir::RDI), mem: mir::X64Mem::Spill { off: 64 } },
                    mir::X64Inst::Call {
                        target: mir::X64CallTarget::Direct(3),
                        arg_gpr_mask: 1 << mir::RDI,
                        arg_xmm_mask: 1 << 0,
                        ret_gpr_mask: 1 << mir::RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                        clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    mir::X64Inst::Alu { dst: mir::X64Reg::phys(mir::RAX), is64: true, op: mir::X64AluOp::Add, lhs: mir::X64Reg::phys(mir::RAX), rhs: mir::X64Reg::phys(mir::RBX) },
                    // Expected exit code: 40 + 34 + 1 = 75!
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }], X64Features::MACOS) };
        let c_main = emit::emit_fn(&mf_main).expect("emit w110 main");
        let _ = &mut mf_main;

        if let Some(code) = run_rosetta_code("w110_x64", &[
            "_main",
            "_w110_mulwide_i32",
            "_w110_mulwide_i16",
            "_w110_xmm",
        ], vec![
            Some(into_native_fn(c_main)),
            Some(into_native_fn(c_mw32)),
            Some(c_mw16),
            Some(into_native_fn(c_xmm)),
        ]) {
            assert_eq!(code, 75, "Rosetta 2 Wave 110 (MulWide I32/I16 + XMM copy elim + movddup + ptest + flt shrink-wrap) failed: {code}");
        }
    }

    #[test]
    fn wave112_x64_swisstable_zext_trunc_lea_critpath_and_3reg_r15_r14_r13_ctxpin_live_rosetta() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty};
        use crate::prefetch::{PinnedAbiReg, analyze_context_pinning_multi};
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::x86::compile_macho_bytes;
        use concorde_gpu::MetalContext;
        use std::process::Command;

        // ---- 1. `swisstable_probe` inner-loop patterns: `(h >> 57) as u8` (`is_known_zext(Trunc)`) -> ZERO `movzbl`
        //         + `step += 1; pos = (pos + step) & mask` -> `lea pos, [pos + step + 1]; add step, 1`! ----
        // fn probe_step(h: u64, c: u8, pos: u64, step: u64) -> u64 {
        //   let h2 = (h >> 57) as u8;
        //   let step1 = step + 1;
        //   let pos1 = pos + step1;
        //   if c == h2 { pos1 + step1 } else { 0 }
        // }
        let mut f_probe = SsaFn::new(10, "w112_probe_step".into());
        let pb0 = f_probe.new_block();
        let ph = f_probe.new_val(Ty::I64);
        let pcp = f_probe.new_val(Ty::Ptr);
        let [ppos, pstep] = new_vals(&mut f_probe, Ty::I64);
        let pc = f_probe.new_val(Ty::I8);
        let psh = f_probe.new_val(Ty::I64);
        let ph2 = f_probe.new_val(Ty::I8);
        let [pstep1, ppos1, psum, pz] = new_vals(&mut f_probe, Ty::I64);
        let pcmp = f_probe.new_val(Ty::I8);
        let pres = f_probe.new_val(Ty::I64);
        f_probe.params = vec![
            (AbiReg::Gpr(0), Ty::I64, ph),
            (AbiReg::Gpr(1), Ty::Ptr, pcp),
            (AbiReg::Gpr(2), Ty::I64, ppos),
            (AbiReg::Gpr(3), Ty::I64, pstep),
        ];
        f_probe.blocks[pb0.index()].insts = vec![
            Inst::Param { dst: ph, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pcp, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: ppos, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: pstep, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Prefetch { ptr: pcp, off: 64, write: false, locality: 1 },
            Inst::Prefetch { ptr: pcp, off: 0, write: true, locality: 1 },
            Inst::Load { dst: pc, ty: Ty::I8, ptr: pcp, off: 0 },
            Inst::IntBinImm { dst: psh, ty: Ty::I64, op: IntBinOp::LShr, lhs: ph, imm: 57 },
            Inst::Trunc { dst: ph2, dst_ty: Ty::I8, src_ty: Ty::I64, src: psh },
            Inst::IntBinImm { dst: pstep1, ty: Ty::I64, op: IntBinOp::Add, lhs: pstep, imm: 1 },
            Inst::IntBin { dst: ppos1, ty: Ty::I64, op: IntBinOp::Add, lhs: ppos, rhs: pstep1 },
            Inst::IntBin { dst: psum, ty: Ty::I64, op: IntBinOp::Add, lhs: ppos1, rhs: pstep1 },
            Inst::Const { dst: pz, ty: Ty::I64, val: 0 },
            Inst::ICmp { dst: pcmp, ty: Ty::I8, op: ICmpOp::Eq, lhs: pc, rhs: ph2 },
            Inst::Select { dst: pres, ty: Ty::I64, cond: pcmp, tval: psum, fval: pz },
        ];
        f_probe.blocks[pb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, pres)]);

        let mut mf_probe = isel::select_fn(&f_probe, &X64Target::MACOS).expect("isel w112_probe_step");
        assert!(
            !mf_probe.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::Extend { src_bits: 8, signed: false, .. })),
            "`(h >> 57) as u8` (`LShr + Trunc`) must need ZERO `movzbl`: {:?}",
            mf_probe.blocks[0].insts
        );
        assert!(regalloc::allocate(&mut mf_probe), "regalloc w112_probe_step");
        peep::run(&mut mf_probe);
        assert_eq!(check::lost_flags(&mf_probe), None);
        assert_eq!(check::undefined_read(&mf_probe), None);
        let c_probe = emit::emit_fn(&mf_probe).expect("emit w112_probe_step");
        assert!(
            c_probe.bytes.windows(2).any(|w| w == [0x0F, 0x18]),
            "Inst::Prefetch(write=false, L1Keep) must lower end-to-end to prefetcht0 (`0F 18`)"
        );
        assert!(
            c_probe.bytes.windows(2).any(|w| w == [0x0F, 0x0D]),
            "Inst::Prefetch(write=true) must lower end-to-end to prefetchw (`0F 0D`)"
        );

        // Verify critical-path `AddImm(r14, 1); Lea(r12, [r12 + r14])` -> `Lea(r12, [r12 + r14 + 1]); AddImm(r14, 1)`!
        let mut mf_cp = mir::X64Func::test_new(11, vec![mir::X64Block {
                insts: vec![
                    mir::X64Inst::AluImm { dst: mir::X64Reg::phys(mir::R14), is64: true, op: mir::X64AluOp::Add, lhs: mir::X64Reg::phys(mir::R14), imm: 1 },
                    mir::X64Inst::Lea {
                        dst: mir::X64Reg::phys(mir::R12),
                        mem: mir::X64Mem::Sib { base: mir::X64Reg::phys(mir::R12), idx: mir::X64Reg::phys(mir::R14), scale: 1, disp: 0 },
                    },
                    mir::X64Inst::Alu { dst: mir::X64Reg::phys(mir::RAX), is64: true, op: mir::X64AluOp::Add, lhs: mir::X64Reg::phys(mir::R12), rhs: mir::X64Reg::phys(mir::R14) },
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 1,
                is_cold: false,
            }], X64Features::MACOS);
        peep::run(&mut mf_cp);
        assert!(
            matches!(
                mf_cp.blocks[0].insts[0],
                mir::X64Inst::Lea { mem: mir::X64Mem::Sib { disp: 1, .. }, .. }
            ) && matches!(
                mf_cp.blocks[0].insts[1],
                mir::X64Inst::AluImm { op: mir::X64AluOp::Add, imm: 1, .. }
            ),
            "Pass 1.73 must break `add step, 1; lea pos, [pos+step]` -> `lea pos, [pos+step+1]; add step, 1`: {:?}",
            mf_cp.blocks[0].insts
        );

        // ---- 2. 3-Register Context Pinning (`r15`, `r14`, `r13`) via `PinnedAbiReg::triple_x64()` LIVE on Rosetta 2! ----
        // Build 3 disjoint 3-fn chains (c0: f1->f2->f3, c1: f4->f5->f6, c2: f7->f8->f9) all called from root f0!
        // Each chain pins its context pointer into a distinct register (`r15`, `r14`, `r13`), with ZERO `push` in leaves!
        let make_chain = |base_fid: u32, add_k: u64| -> (SsaFn, SsaFn, SsaFn) {
            // leaf(ctx) -> *ctx + add_k
            let mut fl = SsaFn::new(base_fid + 2, format!("w112_c{base_fid}_leaf"));
            let bl = fl.new_block();
            let lc = fl.new_val(Ty::Ptr);
            let [lv, lr] = new_vals(&mut fl, Ty::I64);
            fl.params = vec![(AbiReg::Gpr(0), Ty::Ptr, lc)];
            fl.blocks[bl.index()].insts = vec![
                Inst::Param { dst: lc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Load { dst: lv, ty: Ty::I64, ptr: lc, off: 0 },
                Inst::IntBinImm { dst: lr, ty: Ty::I64, op: IntBinOp::Add, lhs: lv, imm: add_k },
            ];
            fl.blocks[bl.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lr)]);

            // mid(ctx) -> leaf(ctx) + 1
            let mut fm = SsaFn::new(base_fid + 1, format!("w112_c{base_fid}_mid"));
            let bm = fm.new_block();
            let mc = fm.new_val(Ty::Ptr);
            let [mr, mr1] = new_vals(&mut fm, Ty::I64);
            fm.params = vec![(AbiReg::Gpr(0), Ty::Ptr, mc)];
            fm.blocks[bm.index()].insts = vec![
                Inst::Param { dst: mc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(base_fid + 2),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, mc)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, mr)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBinImm { dst: mr1, ty: Ty::I64, op: IntBinOp::Add, lhs: mr, imm: 1 },
            ];
            fm.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, mr1)]);

            // entry(ctx) -> mid(ctx) + leaf(ctx)
            let mut fe = SsaFn::new(base_fid, format!("w112_c{base_fid}_entry"));
            let be = fe.new_block();
            let ec = fe.new_val(Ty::Ptr);
            let [er1, er2, esum] = new_vals(&mut fe, Ty::I64);
            fe.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ec)];
            fe.blocks[be.index()].insts = vec![
                Inst::Param { dst: ec, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(base_fid + 1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, ec)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, er1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(base_fid + 2),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, ec)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, er2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: esum, ty: Ty::I64, op: IntBinOp::Add, lhs: er1, rhs: er2 },
            ];
            fe.blocks[be.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, esum)]);
            (fe, fm, fl)
        };
        let (f1, f2, f3) = make_chain(1, 1); // ctx0=3 -> leaf=4, mid=5, entry=9
        let (f4, f5, f6) = make_chain(4, 2); // ctx1=5 -> leaf=7, mid=8, entry=15
        let (f7, f8, f9) = make_chain(7, 3); // ctx2=6 -> leaf=9, mid=10, entry=19

        // main (fid=0): stores ctx0=3, ctx1=5, ctx2=6, byte=7, calls c0+c1+c2 + probe_step(7<<57, &7, 10, 4)!
        // probe_step = pos1(15) + step1(5) = 20.
        // Total = 9 + 15 + 19 + 20 = 63!
        let mut f_main = SsaFn::new(0, "main".into());
        let mb = f_main.new_block();
        let s0 = f_main.new_slot(32, 8, 0);
        let [p0, p1, p2, p3] = new_vals(&mut f_main, Ty::Ptr);
        let [c3, c5, c6] = new_vals(&mut f_main, Ty::I64);
        let c7b = f_main.new_val(Ty::I8);
        let [ch, c10, c4, r1, r2, r3, r4, t1, t2, t3] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[mb.index()].insts = vec![
            Inst::StackAddr { dst: p0, slot: s0, off: 0 },
            Inst::StackAddr { dst: p1, slot: s0, off: 8 },
            Inst::StackAddr { dst: p2, slot: s0, off: 16 },
            Inst::StackAddr { dst: p3, slot: s0, off: 24 },
            Inst::Const { dst: c3, ty: Ty::I64, val: 3 },
            Inst::Const { dst: c5, ty: Ty::I64, val: 5 },
            Inst::Const { dst: c6, ty: Ty::I64, val: 6 },
            Inst::Const { dst: c7b, ty: Ty::I8, val: 7 },
            Inst::Store { ty: Ty::I64, ptr: p0, off: 0, val: c3 },
            Inst::Store { ty: Ty::I64, ptr: p1, off: 0, val: c5 },
            Inst::Store { ty: Ty::I64, ptr: p2, off: 0, val: c6 },
            Inst::Store { ty: Ty::I8, ptr: p3, off: 0, val: c7b },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(7),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: ch, ty: Ty::I64, val: 7u64 << 57 },
            Inst::Const { dst: c10, ty: Ty::I64, val: 10 },
            Inst::Const { dst: c4, ty: Ty::I64, val: 4 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(10),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, ch),
                    (AbiReg::Gpr(1), Ty::Ptr, p3),
                    (AbiReg::Gpr(2), Ty::I64, c10),
                    (AbiReg::Gpr(3), Ty::I64, c4),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r4)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: r3 },
            Inst::IntBin { dst: t3, ty: Ty::I64, op: IntBinOp::Add, lhs: t2, rhs: r4 },
        ];
        f_main.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, t3)]);

        let fns: Vec<Option<SsaFn>> = vec![
            Some(f_main),
            Some(f1), Some(f2), Some(f3),
            Some(f4), Some(f5), Some(f6),
            Some(f7), Some(f8), Some(f9),
            Some(f_probe),
        ];
        let plan = analyze_context_pinning_multi(&fns, &[0], &[], &PinnedAbiReg::triple_x64());
        assert_eq!(plan.clusters.len(), 3, "triple_x64 must pin all 3 disjoint chains into r15, r14, r13: {:?}", plan.clusters);
        let regs: Vec<u8> = [3u32, 6, 9]
            .into_iter()
            .filter_map(|fid| plan.info_for(fid).pinned_param.map(|(r, _, _)| r))
            .collect();
        assert!(regs.contains(&mir::R15) && regs.contains(&mir::R14) && regs.contains(&mir::R13), "must use r15, r14, r13: {regs:?}");

        let compiled: Vec<_> = fns
            .iter()
            .map(|opt| {
                let f = opt.as_ref().unwrap();
                if f.func_id == 10 {
                    into_native_fn(c_probe.clone())
                } else {
                    into_native_fn(
                        compile_fn_raw_with_context_pin(f, &X64Target::MACOS, Some(&plan))
                            .unwrap_or_else(|| panic!("compile x64 fid {}", f.func_id)),
                    )
                }
            })
            .collect();
        // Verify all 3 pinned leaves are 0-saved-GPR frameless leaves!
        for leaf_fid in [3usize, 6, 9] {
            assert_eq!(compiled[leaf_fid].unwind.saved_gpr_mask, 0, "pinned leaf {leaf_fid} must save 0 GPRs!");
            assert!(compiled[leaf_fid].unwind.frameless, "pinned leaf {leaf_fid} must be frameless!");
        }

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 11, blocks: 0 }).unwrap();
        m.n_funcs = 11;
        m.entry_func = 0;
        m.names = vec![
            "_main".into(),
            "_c1_e".into(), "_c1_m".into(), "_c1_l".into(),
            "_c4_e".into(), "_c4_m".into(), "_c4_l".into(),
            "_c7_e".into(), "_c7_m".into(), "_c7_l".into(),
            "_probe".into(),
        ];
        m.native_fns = compiled.into_iter().map(Some).collect();
        let (bytes, _) = compile_macho_bytes(&m, "w112_x64", false, false, None).expect("Mach-O w112");
        let exe = std::env::temp_dir().join(format!("concorde_w112_x64_{}", std::process::id()));
        std::fs::write(&exe, &bytes).unwrap();
        let _ = Command::new("/bin/chmod").args(["+x", exe.to_str().unwrap()]).status();
        let out = Command::new("/usr/bin/arch").args(["-x86_64", exe.to_str().unwrap()]).output().unwrap();
        let _ = std::fs::remove_file(&exe);
        assert_eq!(
            out.status.code(),
            Some(63),
            "Rosetta 2 Wave 112 (swisstable Trunc zext + Lea critpath + 3-reg r15/r14/r13 ctxpin) failed: status={:?}, stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn wave113_lea_fold_post_ra_mov_coalesce_vec_bin_mem_select_ptest_and_tls_live_rosetta() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, GlobalKind, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty, VecBinOp, VecElem};

        // ---- 1. Post-RA 3-op `Lea` folding + mini-chain `Mov` coalescing + standalone `ImulImm(3|5|9) -> Lea` ----
        // `fn lea_coalesce(rdi=p: *const u64, rsi=a: u64, rdx=b: u64) -> u64`:
        //   t1 = a + 7;  rax = t1           (`add rsi, 7; mov rax, rsi` -> `lea rax, [rsi + 7]`)
        //   t2 = (*p & 0xFF)                (`mov r10, [rdi]; and r10, 0xFF; mov rcx, r10` -> `mov rcx, [rdi]; and rcx, 0xFF`)
        //   t3 = b * 5                      (`imul r8, rdx, 5` -> `lea r8, [rdx + rdx*4]`)
        //   return rax + rcx + r8
        // For *p = 0x105 (low byte 5), a = 3 (t1=10), b = 2 (t3=10) -> 10 + 5 + 10 = 25!
        let mut mf_lea = mir::X64Func::test_new(1, vec![mir::X64Block::test_new(vec![
                    mir::X64Inst::AluImm {
                        dst: mir::X64Reg::phys(mir::RSI),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: mir::X64Reg::phys(mir::RSI),
                        imm: 7,
                    },
                    mir::X64Inst::Mov {
                        dst: mir::X64Reg::phys(mir::RAX),
                        src: mir::X64Reg::phys(mir::RSI),
                        class: mir::X64RegClass::Gpr,
                    },
                    mir::X64Inst::Load {
                        dst: mir::X64Reg::phys(mir::R10),
                        size: mir::X64MemSize::U64,
                        mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 0 },
                    },
                    mir::X64Inst::AluImm {
                        dst: mir::X64Reg::phys(mir::R10),
                        is64: true,
                        op: mir::X64AluOp::And,
                        lhs: mir::X64Reg::phys(mir::R10),
                        imm: 0xFF,
                    },
                    mir::X64Inst::Mov {
                        dst: mir::X64Reg::phys(mir::RCX),
                        src: mir::X64Reg::phys(mir::R10),
                        class: mir::X64RegClass::Gpr,
                    },
                    mir::X64Inst::ImulImm {
                        dst: mir::X64Reg::phys(mir::R8),
                        is64: true,
                        src: mir::X64Reg::phys(mir::RDX),
                        imm: 5,
                    },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: mir::X64Reg::phys(mir::RAX),
                        rhs: mir::X64Reg::phys(mir::RCX),
                    },
                    mir::X64Inst::Alu {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: mir::X64Reg::phys(mir::RAX),
                        rhs: mir::X64Reg::phys(mir::R8),
                    },
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ])], X64Features::MACOS);
        peep::run(&mut mf_lea);
        let li = &mf_lea.blocks[0].insts;
        assert!(
            !li.iter().any(|i| matches!(i, mir::X64Inst::Mov { .. })),
            "post-RA Lea folding + mini-chain coalescing must eliminate ALL Movs: {li:?}"
        );
        assert!(
            !li.iter().any(|i| matches!(i, mir::X64Inst::ImulImm { .. })),
            "standalone ImulImm(5) must strength-reduce to 1-cycle Lea: {li:?}"
        );
        assert!(
            li.iter().filter(|i| matches!(i, mir::X64Inst::Lea { .. })).count() >= 2,
            "expected >= 2 Lea insns (AddImm+Mov and ImulImm(5)): {li:?}"
        );
        assert_eq!(check::undefined_read(&mf_lea), None, "mf_lea undefined_read");
        assert_eq!(check::lost_flags(&mf_lea), None, "mf_lea lost_flags");
        let c_lea = emit::emit_fn(&mf_lea).expect("emit mf_lea");

        // ---- 2. `IntBin(Mul, Const(9)) -> Lea`, 16B-aligned Slot `VecLoad -> VecBinMem`, & `Select(VecAnyTrue) -> PTest + CMov` ----
        // `fn simd_sel(x: i64) -> i64`:
        //   slot s (16B, align 16): store v1=[1i32, 5, 3, 2]; v2=[4i32, 2, 3, 7]
        //   vmin = pminsd(v2, [s]) = [1, 2, 3, 2] -> sum = 8 (uses SSE4.1 VecBinMem!)
        //   veq  = pcmpeqd(vmin, [s]) = [FF, 00, FF, FF] -> Select(VecAnyTrue(veq), 11, 0) = 11 (uses PTest + CMov!)
        //   mul9 = x * 9 (via IntBin(Mul, Const(9)) -> Lea!) = 18 for x=2
        //   return 8 + 11 + 18 = 37!
        let mut f_simd = SsaFn::new(2, "w113_simd_sel".into());
        let sb = f_simd.new_block();
        let s16 = f_simd.new_slot(16, 16, 0);
        let [sx, c9, smul] = new_vals(&mut f_simd, Ty::I64);
        let sp = f_simd.new_val(Ty::Ptr);
        let [sv1, sv2, sv1_ld, svmin] = new_vals(&mut f_simd, Ty::V128);
        let svsum = f_simd.new_val(Ty::I32);
        let svsum64 = f_simd.new_val(Ty::I64);
        let [sv1_ld2, sveq] = new_vals(&mut f_simd, Ty::V128);
        let sany = f_simd.new_val(Ty::I8);
        let [c11, c0, ssel, sa1, sa2] = new_vals(&mut f_simd, Ty::I64);
        f_simd.params = vec![(AbiReg::Gpr(0), Ty::I64, sx)];
        f_simd.blocks[sb.index()].insts = vec![
            Inst::Param { dst: sx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c9, ty: Ty::I64, val: 9 },
            Inst::IntBin { dst: smul, ty: Ty::I64, op: IntBinOp::Mul, lhs: sx, rhs: c9 },
            Inst::StackAddr { dst: sp, slot: s16, off: 0 },
            // v1 = [1, 5, 3, 2], v2 = [4, 2, 3, 7]
            Inst::VecConst { dst: sv1, lo: 1u64 | (5u64 << 32), hi: 3u64 | (2u64 << 32) },
            Inst::VecConst { dst: sv2, lo: 4u64 | (2u64 << 32), hi: 3u64 | (7u64 << 32) },
            Inst::VecStore { ptr: sp, off: 0, val: sv1 },
            Inst::VecLoad { dst: sv1_ld, ptr: sp, off: 0 },
            Inst::VecBin { dst: svmin, elem: VecElem::I32, op: VecBinOp::MinS, lhs: sv2, rhs: sv1_ld },
            Inst::VecReduceAdd { dst: svsum, dst_ty: Ty::I32, elem: VecElem::I32, vec: svmin },
            Inst::ZExt { dst: svsum64, dst_ty: Ty::I64, src_ty: Ty::I32, src: svsum },
            Inst::VecLoad { dst: sv1_ld2, ptr: sp, off: 0 },
            Inst::VecBin { dst: sveq, elem: VecElem::I32, op: VecBinOp::CmEq, lhs: svmin, rhs: sv1_ld2 },
            Inst::VecAnyTrue { dst: sany, vec: sveq },
            Inst::Const { dst: c11, ty: Ty::I64, val: 11 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Select { dst: ssel, ty: Ty::I64, cond: sany, tval: c11, fval: c0 },
            Inst::IntBin { dst: sa1, ty: Ty::I64, op: IntBinOp::Add, lhs: smul, rhs: svsum64 },
            Inst::IntBin { dst: sa2, ty: Ty::I64, op: IntBinOp::Add, lhs: sa1, rhs: ssel },
        ];
        f_simd.blocks[sb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sa2)]);

        let mut mf_simd = isel::select_fn(&f_simd, &X64Target::MACOS).expect("isel w113_simd_sel");
        assert!(
            mf_simd.blocks[0].insts.iter().filter(|i| matches!(i, mir::X64Inst::VecBinMem { .. })).count() >= 2,
            "16B-aligned StackSlot VecLoad must fold into VecBinMem (pminsd + pcmpeqd): {:?}",
            mf_simd.blocks[0].insts
        );
        assert!(
            mf_simd.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::PTest { .. })),
            "Select(VecAnyTrue) must fuse into PTest + CMov: {:?}",
            mf_simd.blocks[0].insts
        );
        assert!(
            !mf_simd.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::Imul { .. } | mir::X64Inst::ImulImm { .. })),
            "IntBin(Mul, Const(9)) must strength-reduce to Lea: {:?}",
            mf_simd.blocks[0].insts
        );
        assert!(regalloc::allocate(&mut mf_simd), "regalloc w113_simd_sel");
        peep::run(&mut mf_simd);
        assert_eq!(check::undefined_read(&mf_simd), None, "mf_simd undefined_read");
        assert_eq!(check::lost_flags(&mf_simd), None, "mf_simd lost_flags");
        let c_simd = emit::emit_fn(&mf_simd).expect("emit mf_simd");
        // Verify SSE4.1 `pminsd` (`66 0F 38 39`), `pcmpeqd` (`66 0F 76`), and `ptest` (`66 0F 38 17`) bytes emitted!
        assert!(c_simd.bytes.windows(3).any(|w| w == [0x0F, 0x38, 0x39]), "must emit pminsd mem");
        assert!(c_simd.bytes.windows(3).any(|w| w == [0x0F, 0x38, 0x17]), "must emit ptest");

        // ---- 3. Verify `GlobalKind::Tls` across Linux `%fs:` (with frameless shrink-wrap!), Linux `.so` TLSDESC, & macOS TLV ----
        // `fn tls_fast(flag: i64) -> i64 { let p = &TLS[4]; if flag == 0 { return *p; } else { return slow_call(p); } }`
        let mut f_tls = SsaFn::new(3, "w113_tls_fast".into());
        let [tb0, tb_fast, tb_slow] = new_blocks(&mut f_tls);
        let tflag = f_tls.new_val(Ty::I64);
        let tptr = f_tls.new_val(Ty::Ptr);
        let [tval, tslow] = new_vals(&mut f_tls, Ty::I64);
        f_tls.params = vec![(AbiReg::Gpr(0), Ty::I64, tflag)];
        f_tls.blocks[tb0.index()].insts = vec![
            Inst::Param { dst: tflag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::GlobalAddr { dst: tptr, kind: GlobalKind::Tls(4) },
        ];
        f_tls.blocks[tb0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: tflag,
            imm: 0,
            then_bb: tb_fast,
            else_bb: tb_slow,
        };
        f_tls.blocks[tb_fast.index()].insts = vec![Inst::Load { dst: tval, ty: Ty::I64, ptr: tptr, off: 0 }];
        f_tls.blocks[tb_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, tval)]);
        f_tls.blocks[tb_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(99),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, tptr)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, tslow)],
            lpad: None,
            lpad_catch: false,
        }))];
        f_tls.blocks[tb_slow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, tslow)]);

        // (3a) Linux x86_64 executable (`%fs:` Local-Exec): MUST shrink-wrap fast path (0 prologue before `%fs:` load!)!
        let mut mf_tls_lin = isel::select_fn(&f_tls, &X64Target::LINUX).expect("isel tls LINUX");
        assert!(regalloc::allocate(&mut mf_tls_lin), "regalloc tls LINUX");
        peep::run(&mut mf_tls_lin);
        assert_eq!(check::undefined_read(&mf_tls_lin), None, "tls LINUX undefined_read");
        assert_eq!(check::lost_flags(&mf_tls_lin), None, "tls LINUX lost_flags");
        let c_tls_lin = emit::emit_fn(&mf_tls_lin).expect("emit tls LINUX");
        assert!(
            c_tls_lin.relocs.iter().any(|r| matches!(r, mir::X64Reloc::TlsLocalExec { tlv: 4, .. })),
            "Linux exec TLS must emit X64Reloc::TlsLocalExec(4): {:?}",
            c_tls_lin.relocs
        );
        // Entry must NOT start with `push rbp` (`0x55`) because `TlsAddr` is shrink-wrapped prologue-free!
        assert_ne!(
            c_tls_lin.bytes.first().copied(),
            Some(0x55),
            "Linux x86_64 TLS fast path must shrink-wrap past entry prologue (bytes={:02x?})",
            &c_tls_lin.bytes[..c_tls_lin.bytes.len().min(16)]
        );
        // (3b) Linux x86_64 `.so` (`TlsDescGot`):
        let mut lin_lib = X64Target::LINUX;
        lin_lib.lib = true;
        let c_tls_so = compile_fn(&f_tls, &lin_lib).expect("compile tls LINUX .so");
        assert!(
            c_tls_so.relocs.iter().any(|r| matches!(r, concorde_codegen::ir::NativeReloc::X64TlsDescGot { tlv: 4, .. })),
            "Linux .so TLS must emit X64TlsDescGot(4)"
        );
        // (3c) macOS x86_64 (`TlvDesc` + caller-saved preservation of `tflag` in non-RAX/RDI GPR!):
        let c_tls_mac = compile_fn(&f_tls, &X64Target::MACOS).expect("compile tls MACOS");
        assert!(
            c_tls_mac.relocs.iter().any(|r| matches!(r, concorde_codegen::ir::NativeReloc::X64TlvDesc { tlv: 4, .. })),
            "macOS x86_64 TLS must emit X64TlvDesc(4)"
        );

        // ---- 4. LIVE Rosetta 2 execution: `main` calls `lea_coalesce(&0x105, 3, 2) + simd_sel(2) = 25 + 37 = 62`! ----
        let mut f_main = SsaFn::new(0, "main".into());
        let mb = f_main.new_block();
        let ms = f_main.new_slot(8, 8, 0);
        let mp = f_main.new_val(Ty::Ptr);
        let [mv, m3, m2, mr1, mr2, msum] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[mb.index()].insts = vec![
            Inst::StackAddr { dst: mp, slot: ms, off: 0 },
            Inst::Const { dst: mv, ty: Ty::I64, val: 0x105 },
            Inst::Store { ty: Ty::I64, ptr: mp, off: 0, val: mv },
            Inst::Const { dst: m3, ty: Ty::I64, val: 3 },
            Inst::Const { dst: m2, ty: Ty::I64, val: 2 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, mp), (AbiReg::Gpr(1), Ty::I64, m3), (AbiReg::Gpr(2), Ty::I64, m2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, mr1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, m2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, mr2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: msum, ty: Ty::I64, op: IntBinOp::Add, lhs: mr1, rhs: mr2 },
        ];
        f_main.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, msum)]);
        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile main w113");

        if let Some(code) = run_rosetta_code("w113_x64", &["_main", "_w113_lea_coalesce", "_w113_simd_sel"], vec![Some(c_main), Some(into_native_fn(c_lea)), Some(into_native_fn(c_simd))]) {
            assert_eq!(code, 62, "Rosetta 2 Wave 113 (3-op Lea + post-RA Mov coalescing + VecBinMem + Select(PTest) + TLS) failed: {code}");
        }
    }

    #[test]
    fn wave114_bt_test8_cmp_mem_shift_flags_and_16b_loop_align_live_rosetta() {

        use crate::ir::{AbiReg, CallInfo, CallTarget, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty};

        // ---- 1. Constant shift-bit `test r8, 0x80` + `bt r64, 40` + 32-bit `u64` mask `0x8000_0001` + sign-bit `LShr(63)`! ----
        // `fn w114_bits(x: u64) -> u64`:
        //   r = 0
        //   if ((x >> 7) & 1) != 0 { r += 1 }         // -> `test r8, 0x80` (`F6 /0 80` or `A8 80`)!
        //   if ((x >> 40) & 1) != 0 { r += 2 }        // -> `bt r64, 40` (`0F BA /4 28`)!
        //   if (x & 0x8000_0001) != 0 { r += 4 }      // -> `test r32, 0x80000001` (NO sign-ext to bits 32..63!)!
        //   if (x >> 63) != 0 { r += 8 }              // -> `test x, x; js` (ZERO `shr`!)!
        let mut f_bits = SsaFn::new(1, "w114_bits".into());
        let [b0, b1, b2, b3, b4] = new_blocks(&mut f_bits);
        let x = f_bits.new_val(Ty::I64);
        f_bits.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        let [c0, c1, c2, c4, c8] = new_vals(&mut f_bits, Ty::I64);
        // b0: ((x >> 7) & 1) != 0
        let [s7, m7, a1, r1] = new_vals(&mut f_bits, Ty::I64);
        f_bits.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::IntBinImm { dst: s7, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 7 },
            Inst::IntBinImm { dst: m7, ty: Ty::I64, op: IntBinOp::And, lhs: s7, imm: 1 },
            Inst::IntBin { dst: a1, ty: Ty::I64, op: IntBinOp::Add, lhs: c0, rhs: c1 },
        ];
        f_bits.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: m7,
            imm: 0,
            then_bb: b1,
            else_bb: b2,
        };
        f_bits.blocks[b1.index()].term = Terminator::Jump(b2);
        // b2: phi r1; ((x >> 40) & 1) != 0
        f_bits.blocks[b2.index()].phis = vec![crate::ir::Phi {
            dst: r1,
            ty: Ty::I64,
            args: vec![(b1, a1), (b0, c0)],
        }];
        let [s40, m40] = new_vals(&mut f_bits, Ty::I64);
        let cmp40 = f_bits.new_val(Ty::I8);
        let [a2, r2] = new_vals(&mut f_bits, Ty::I64);
        // Also test (x & 0x8000_0001) != 0 and (x >> 63) != 0 via Select/BrICmpImm:
        let m32 = f_bits.new_val(Ty::I64);
        let cmp32 = f_bits.new_val(Ty::I8);
        let [a4, r3, s63, a8, r4] = new_vals(&mut f_bits, Ty::I64);
        f_bits.blocks[b2.index()].insts = vec![
            Inst::Const { dst: c2, ty: Ty::I64, val: 2 },
            Inst::IntBinImm { dst: s40, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 40 },
            Inst::IntBinImm { dst: m40, ty: Ty::I64, op: IntBinOp::And, lhs: s40, imm: 1 },
            Inst::ICmpImm { dst: cmp40, ty: Ty::I64, op: ICmpOp::Ne, lhs: m40, imm: 0 },
            Inst::IntBin { dst: a2, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: c2 },
            Inst::Select { dst: r2, ty: Ty::I64, cond: cmp40, tval: a2, fval: r1 },
            Inst::Const { dst: c4, ty: Ty::I64, val: 4 },
            Inst::IntBinImm { dst: m32, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x8000_0001 },
            Inst::ICmpImm { dst: cmp32, ty: Ty::I64, op: ICmpOp::Ne, lhs: m32, imm: 0 },
            Inst::IntBin { dst: a4, ty: Ty::I64, op: IntBinOp::Add, lhs: r2, rhs: c4 },
            Inst::Select { dst: r3, ty: Ty::I64, cond: cmp32, tval: a4, fval: r2 },
            Inst::Const { dst: c8, ty: Ty::I64, val: 8 },
            Inst::IntBinImm { dst: s63, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 63 },
            Inst::IntBin { dst: a8, ty: Ty::I64, op: IntBinOp::Add, lhs: r3, rhs: c8 },
        ];
        f_bits.blocks[b2.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: s63,
            imm: 0,
            then_bb: b3,
            else_bb: b4,
        };
        f_bits.blocks[b3.index()].term = Terminator::Jump(b4);
        f_bits.blocks[b4.index()].phis = vec![crate::ir::Phi {
            dst: r4,
            ty: Ty::I64,
            args: vec![(b3, a8), (b2, r3)],
        }];
        f_bits.blocks[b4.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r4)]);

        let mut mf_bits = isel::select_fn(&f_bits, &X64Target::MACOS).expect("isel w114_bits");
        assert!(regalloc::allocate(&mut mf_bits), "regalloc w114_bits");
        peep::run(&mut mf_bits);
        assert_eq!(check::undefined_read(&mf_bits), None, "w114_bits undefined_read");
        assert_eq!(check::lost_flags(&mf_bits), None, "w114_bits lost_flags");
        let all_bits_insts: Vec<_> = mf_bits.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        assert!(
            all_bits_insts.iter().any(|i| matches!(i, mir::X64Inst::TestImm { is64: false, imm: 128, .. })),
            "((x >> 7) & 1) != 0 must fold to TestImm(128): {all_bits_insts:?}"
        );
        assert!(
            all_bits_insts.iter().any(|i| matches!(i, mir::X64Inst::BtImm { is64: true, bit: 40, .. })),
            "((x >> 40) & 1) != 0 must fold to BtImm(40): {all_bits_insts:?}"
        );
        assert!(
            all_bits_insts
                .iter()
                .any(|i| matches!(i, mir::X64Inst::TestImm { is64: false, imm, .. } if *imm == 0x8000_0001u32 as i32)),
            "(x & 0x8000_0001) != 0 must fold to 32-bit TestImm(0x80000001): {all_bits_insts:?}"
        );
        assert!(
            !all_bits_insts.iter().any(|i| matches!(i, mir::X64Inst::ShiftImm { .. })),
            "all 3 shift-bit tests (7, 40, 63) must emit ZERO ShiftImm: {all_bits_insts:?}"
        );
        let c_bits = emit::emit_fn(&mf_bits).expect("emit w114_bits");
        assert!(
            c_bits.bytes.windows(2).any(|w| w == [0xA8, 0x80])
                || c_bits.bytes.windows(3).any(|w| w[0] == 0xF6 && w[2] == 0x80),
            "TestImm(128) must encode compact `test r8, 0x80`: {:02x?}",
            c_bits.bytes
        );

        // ---- 2. `cmp byte ptr [mem], 0` via ZExt(Load(I8)) + SExt(Load(I8)) AND shift+cmp loop with 16B alignment! ----
        // `fn w114_mem_loop(ptr: *const u8, mask: u64) -> u64`:
        //   checks `ZExt(load u8 [ptr+0]) == 0` -> +16, `SExt(load i8 [ptr+1]) <s 0` -> +32,
        //   then counts non-zero right-shifts of `mask` in a hot loop (`shr mask, 1; lea acc, [acc+1]; jne loop`)!
        let mut f_mem = SsaFn::new(2, "w114_mem_loop".into());
        let [mb0, mb_t1, mb_m1, mb_t2, mb_loop, mb_done] = new_blocks(&mut f_mem);
        let p = f_mem.new_val(Ty::Ptr);
        let mask0 = f_mem.new_val(Ty::I64);
        f_mem.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, mask0)];
        let b0_v = f_mem.new_val(Ty::I8);
        let [b0_z, z0, z16] = new_vals(&mut f_mem, Ty::I64);
        f_mem.blocks[mb0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: mask0, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: z16, ty: Ty::I64, val: 16 },
            Inst::Load { dst: b0_v, ty: Ty::I8, ptr: p, off: 0 },
            Inst::ZExt { dst: b0_z, src_ty: Ty::I8, dst_ty: Ty::I64, src: b0_v },
        ];
        f_mem.blocks[mb0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: b0_z,
            imm: 0,
            then_bb: mb_t1,
            else_bb: mb_m1,
        };
        f_mem.blocks[mb_t1.index()].term = Terminator::Jump(mb_m1);
        let acc1 = f_mem.new_val(Ty::I64);
        f_mem.blocks[mb_m1.index()].phis = vec![crate::ir::Phi {
            dst: acc1,
            ty: Ty::I64,
            args: vec![(mb_t1, z16), (mb0, z0)],
        }];
        let b1_v = f_mem.new_val(Ty::I8);
        let [b1_s, acc1_32] = new_vals(&mut f_mem, Ty::I64);
        f_mem.blocks[mb_m1.index()].insts = vec![
            Inst::Load { dst: b1_v, ty: Ty::I8, ptr: p, off: 1 },
            Inst::SExt { dst: b1_s, src_ty: Ty::I8, dst_ty: Ty::I64, src: b1_v },
            Inst::IntBinImm { dst: acc1_32, ty: Ty::I64, op: IntBinOp::Add, lhs: acc1, imm: 32 },
        ];
        f_mem.blocks[mb_m1.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SLt,
            lhs: b1_s,
            imm: 0,
            then_bb: mb_t2,
            else_bb: mb_loop,
        };
        f_mem.blocks[mb_t2.index()].term = Terminator::Jump(mb_loop);
        // Deliberately leave `mb_loop` with `loop_depth == 0` in SsaFn so `regalloc::allocate` MUST compute & write back `loop_depth >= 1`!
        let [cur_m, next_m, cur_acc, next_acc] = new_vals(&mut f_mem, Ty::I64);
        f_mem.blocks[mb_loop.index()].phis = vec![
            crate::ir::Phi {
                dst: cur_m,
                ty: Ty::I64,
                args: vec![(mb_t2, mask0), (mb_m1, mask0), (mb_loop, next_m)],
            },
            crate::ir::Phi {
                dst: cur_acc,
                ty: Ty::I64,
                args: vec![(mb_t2, acc1_32), (mb_m1, acc1), (mb_loop, next_acc)],
            },
        ];
        f_mem.blocks[mb_loop.index()].insts = vec![
            Inst::IntBinImm { dst: next_m, ty: Ty::I64, op: IntBinOp::LShr, lhs: cur_m, imm: 1 },
            Inst::IntBinImm { dst: next_acc, ty: Ty::I64, op: IntBinOp::Add, lhs: cur_acc, imm: 1 },
        ];
        f_mem.blocks[mb_loop.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: next_m,
            imm: 0,
            then_bb: mb_loop,
            else_bb: mb_done,
        };
        f_mem.blocks[mb_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, next_acc)]);

        let mut mf_mem = isel::select_fn(&f_mem, &X64Target::MACOS).expect("isel w114_mem_loop");
        assert!(regalloc::allocate(&mut mf_mem), "regalloc w114_mem_loop");
        assert!(
            mf_mem.blocks.iter().any(|b| b.loop_depth >= 1),
            "regalloc must write back computed CFG loop_depth >= 1 for hot loop header"
        );
        peep::run(&mut mf_mem);
        assert_eq!(check::undefined_read(&mf_mem), None, "w114_mem_loop undefined_read");
        assert_eq!(check::lost_flags(&mf_mem), None, "w114_mem_loop lost_flags");
        let cmp_mem_u8_count = mf_mem
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i, mir::X64Inst::CmpMemImm { size: mir::X64MemSize::U8, imm: 0, .. }))
            .count();
        assert_eq!(
            cmp_mem_u8_count, 2,
            "both ZExt(Load(I8))==0 and SExt(Load(I8))<0 must fold into CmpMemImm(U8, 0): {:?}",
            mf_mem.blocks
        );
        // Loop block must fuse `shr r, 1; ...; test r, r; jne` -> ZERO `Test` in the loop body!
        let loop_blk = mf_mem.blocks.iter().find(|b| b.loop_depth >= 1).expect("loop block");
        assert!(
            !loop_blk.insts.iter().any(|i| matches!(i, mir::X64Inst::Test { .. } | mir::X64Inst::CmpImm { .. })),
            "shift+cmp flag fusion must eliminate redundant Test/CmpImm in hot loop: {:?}",
            loop_blk.insts
        );
        let c_mem = emit::emit_fn(&mf_mem).expect("emit w114_mem_loop");
        // Verify machine-byte level 16-byte loop-header alignment on the backward `jne rel8` (`75 <neg>`):
        let aligned_loop_backedge = c_mem.bytes.windows(2).enumerate().any(|(i, w)| {
            w[0] == 0x75 && (w[1] as i8) < 0 && (((i as isize) + 2 + (w[1] as i8 as isize)) & 15) == 0
        });
        assert!(
            aligned_loop_backedge,
            "hot loop backedge `jne rel8` must target a 16-byte aligned loop header: {:02x?}",
            c_mem.bytes
        );

        // ---- 3. Post-RA peephole check: dead-dst `AndImm(0x80) -> TestImm(0x80)` + `Load(U8) + Test -> CmpMemImm(U8, 0)` ----
        let mut mf_peep = mir::X64Func::test_new(3, vec![
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::Mov {
                            dst: mir::X64Reg::phys(mir::RAX),
                            src: mir::X64Reg::phys(mir::RDI),
                            class: mir::X64RegClass::Gpr,
                        },
                        mir::X64Inst::AluImm {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: true,
                            op: mir::X64AluOp::And,
                            lhs: mir::X64Reg::phys(mir::RAX),
                            imm: 0x80,
                        },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::Ne, target: 1 },
                        mir::X64Inst::Load {
                            dst: mir::X64Reg::phys(mir::RCX),
                            size: mir::X64MemSize::U8,
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RSI), disp: 0 },
                        },
                        mir::X64Inst::Test {
                            is64: false,
                            lhs: mir::X64Reg::phys(mir::RCX),
                            rhs: mir::X64Reg::phys(mir::RCX),
                        },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::E, target: 1 },
                        mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 0 },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                mir::X64Block::test_new(vec![
                        mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RAX), is64: true, val: 1 },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ]),
            ], X64Features::MACOS);
        peep::run(&mut mf_peep);
        assert_eq!(check::lost_flags(&mf_peep), None, "w114_peep lost_flags");
        assert!(
            mf_peep.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, mir::X64Inst::TestImm { is64: false, lhs, imm: 0x80 } if *lhs == mir::X64Reg::phys(mir::RDI))),
            "dead-dst Mov+AndImm(0x80) must fold into TestImm(rdi, 0x80): {:?}",
            mf_peep.blocks[0].insts
        );
        assert!(
            mf_peep.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, mir::X64Inst::CmpMemImm { size: mir::X64MemSize::U8, imm: 0, .. })),
            "Load(U8)+Test+Jcc(E) must fold into CmpMemImm(U8, 0): {:?}",
            mf_peep.blocks[0].insts
        );

        // ---- 4. LIVE Rosetta 2 execution: verify bit-exact results across all edge cases! ----
        // - `w114_bits(0x8000_0100_0000_0080)`: bit7=1 (+1), bit40=1 (+2), low32&0x80000001=0 (+0!), bit63=1 (+8) => 11
        // - `w114_bits(0x0000_0001_8000_0000)`: bit7=0, bit40=0, low32&0x80000001!=0 (+4), bit63=0 => 4
        // - `w114_bits(0x0000_0001_0000_0000)`: bit32 set, low32=0 -> MUST return 0 (proves NO sign-ext of 0x80000001!)
        // - `w114_mem_loop(&[0x00, 0xFF], 0x20)`: [0]==0 (+16), [1]==-1<0 (+32), 6 shifts (0x20->16->8->4->2->1->0) => 54
        // - `w114_mem_loop(&[0x01, 0x7F], 0x04)`: [0]!=0 (+0), [1]==127>=0 (+0), 3 shifts (4->2->1->0) => 3
        // Total exit code = 11 + 4 + 0 + 54 + 3 = 72!
        let mut f_main = SsaFn::new(0, "main".into());
        let eb = f_main.new_block();
        let s = f_main.new_slot(8, 8, 0);
        let sp = f_main.new_val(Ty::Ptr);
        let [k_a, k_b, k_c, ra, rb, rc] = new_vals(&mut f_main, Ty::I64);
        let [b_pair1, b_pair2] = new_vals(&mut f_main, Ty::I16);
        let [km1, km2, rm1, rm2] = new_vals(&mut f_main, Ty::I64);
        let sp2 = f_main.new_val(Ty::Ptr);
        let [t1, t2, t3, tot] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[eb.index()].insts = vec![
            Inst::Const { dst: k_a, ty: Ty::I64, val: 0x8000_0100_0000_0080 },
            Inst::Const { dst: k_b, ty: Ty::I64, val: 0x0000_0001_8000_0000 },
            Inst::Const { dst: k_c, ty: Ty::I64, val: 0x0000_0001_0000_0000 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, k_a)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, ra)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, k_b)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, rb)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, k_c)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, rc)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::StackAddr { dst: sp, slot: s, off: 0 },
            Inst::StackAddr { dst: sp2, slot: s, off: 2 },
            Inst::Const { dst: b_pair1, ty: Ty::I16, val: 0xFF00 }, // [0]=0x00, [1]=0xFF (-1)
            Inst::Const { dst: b_pair2, ty: Ty::I16, val: 0x7F01 }, // [2]=0x01, [3]=0x7F (127)
            Inst::Store { ty: Ty::I16, ptr: sp, off: 0, val: b_pair1 },
            Inst::Store { ty: Ty::I16, ptr: sp2, off: 0, val: b_pair2 },
            Inst::Const { dst: km1, ty: Ty::I64, val: 0x20 },
            Inst::Const { dst: km2, ty: Ty::I64, val: 0x04 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sp), (AbiReg::Gpr(1), Ty::I64, km1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, rm1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sp2), (AbiReg::Gpr(1), Ty::I64, km2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, rm2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: ra, rhs: rb },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: rc },
            Inst::IntBin { dst: t3, ty: Ty::I64, op: IntBinOp::Add, lhs: t2, rhs: rm1 },
            Inst::IntBin { dst: tot, ty: Ty::I64, op: IntBinOp::Add, lhs: t3, rhs: rm2 },
        ];
        f_main.blocks[eb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, tot)]);
        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile main w114");

        if let Some(code) = run_rosetta_code("w114_x64", &["_main", "_w114_bits", "_w114_mem_loop"], vec![Some(c_main), Some(into_native_fn(c_bits)), Some(into_native_fn(c_mem))]) {
            assert_eq!(code, 72, "Rosetta 2 Wave 114 (bt/test8 + cmp [mem],0 + shift+cmp + 16B loop align) failed: {code}");
        }
    }

    #[test]
    fn wave114_x64_i02_global_and_tls_slab_bank_pinning() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, GlobalKind, Inst, IntBinOp, SsaFn, Terminator, Ty};
        use crate::prefetch::{PinnedAbiReg, analyze_context_pinning_multi};

        // Call tree: `root(0)` -> `mid(1)` -> `leaf(2)`, where BOTH `mid` and `leaf` access `GlobalKind::Tls(0)`!
        // `I-02 Phase 6` pins `GlobalKind::Tls(0)` into `r15` (or `r14`/`r13`) ONCE at `root(0)` entry:
        // - `root(0)` (`BoundaryRoot`): emits 1× `_tlv_get_addr`/`TlsAddr` at entry + saves/restores pinned reg!
        // - `mid(1)` & `leaf(2)` (`PinnedCallee`): ZERO `_tlv_get_addr` calls, ZERO `TlsAddr`, ZERO prologue push of pinned reg!
        let make_tls_callee = |fid: u32, name: &str, call_next: Option<u32>| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b = f.new_block();
            let x = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
            let [t1, t2] = new_vals(&mut f, Ty::Ptr);
            let [v1, v2, s1, s2] = new_vals(&mut f, Ty::I64);
            let mut insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::GlobalAddr { dst: t1, kind: GlobalKind::Tls(0) },
                Inst::Load { dst: v1, ty: Ty::I64, ptr: t1, off: 0 },
                Inst::GlobalAddr { dst: t2, kind: GlobalKind::Tls(0) },
                Inst::Load { dst: v2, ty: Ty::I64, ptr: t2, off: 8 },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 },
                Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: x },
            ];
            let ret_v = if let Some(next_fid) = call_next {
                let [cr, tot] = new_vals(&mut f, Ty::I64);
                insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(next_fid),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, s2)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, cr)],
                    lpad: None,
                    lpad_catch: false,
                })));
                insts.push(Inst::IntBin { dst: tot, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: cr });
                tot
            } else {
                s2
            };
            f.blocks[b.index()].insts = insts;
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
            f
        };

        let mut f_root = SsaFn::new(0, "root".into());
        let rb = f_root.new_block();
        let rx = f_root.new_val(Ty::I64);
        f_root.params = vec![(AbiReg::Gpr(0), Ty::I64, rx)];
        let [r1, r2, rsum] = new_vals(&mut f_root, Ty::I64);
        f_root.blocks[rb.index()].insts = vec![
            Inst::Param { dst: rx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, rx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: rsum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
        ];
        f_root.blocks[rb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rsum)]);

        let f_mid = make_tls_callee(1, "mid", Some(2));
        let f_leaf = make_tls_callee(2, "leaf", None);
        let fns = vec![Some(f_root), Some(f_mid), Some(f_leaf)];
        let plan = analyze_context_pinning_multi(&fns, &[0], &[], &PinnedAbiReg::triple_x64());
        assert!(
            plan.info_for(0).global_pins.is_active(),
            "root(0) must be a GlobalBaseRole::BoundaryRoot for GlobalKind::Tls(0): {:?}",
            plan.global_bases
        );
        assert!(
            plan.info_for(1).pinned_reg_for_global(GlobalKind::Tls(0)).is_some()
                && plan.info_for(2).pinned_reg_for_global(GlobalKind::Tls(0)).is_some(),
            "mid(1) and leaf(2) must pin GlobalKind::Tls(0)"
        );

        for (label, target) in [("MACOS", X64Target::MACOS), ("LINUX", X64Target::LINUX)] {
            let c_root = compile_raw_with_context_pin(fns[0].as_ref().unwrap(), &target, None, Some(&plan))
                .expect("compile root");
            let c_mid = compile_raw_with_context_pin(fns[1].as_ref().unwrap(), &target, None, Some(&plan))
                .expect("compile mid");
            let c_leaf = compile_raw_with_context_pin(fns[2].as_ref().unwrap(), &target, None, Some(&plan))
                .expect("compile leaf");

            // `root` materializes TLS(0) ONCE at entry and saves the pinned callee-saved register!
            let root_tls_relocs = c_root
                .relocs
                .iter()
                .filter(|r| matches!(r, mir::X64Reloc::TlvDesc { tlv: 0, .. } | mir::X64Reloc::TlsLocalExec { tlv: 0, .. }))
                .count();
            assert_eq!(root_tls_relocs, 1, "{label}: root must materialize TLS(0) once: {:?}", c_root.relocs);
            assert_ne!(c_root.unwind.saved_gpr_mask, 0, "{label}: root must save pinned callee-saved GPR");

            // `mid` & `leaf` emit ZERO TLS relocs (`_tlv_get_addr` / `%fs:`) and `leaf` is 100% frameless!
            let mid_tls_relocs = c_mid
                .relocs
                .iter()
                .filter(|r| matches!(r, mir::X64Reloc::TlvDesc { .. } | mir::X64Reloc::TlsLocalExec { .. }))
                .count();
            let leaf_tls_relocs = c_leaf
                .relocs
                .iter()
                .filter(|r| matches!(r, mir::X64Reloc::TlvDesc { .. } | mir::X64Reloc::TlsLocalExec { .. }))
                .count();
            assert_eq!(mid_tls_relocs, 0, "{label}: pinned mid must have ZERO TLS relocs: {:?}", c_mid.relocs);
            assert_eq!(leaf_tls_relocs, 0, "{label}: pinned leaf must have ZERO TLS relocs: {:?}", c_leaf.relocs);
            assert_eq!(c_leaf.unwind.saved_gpr_mask, 0, "{label}: pinned leaf must have ZERO prologue pushes");
        }
    }

    #[test]
    fn wave115_i02_shrink_wrap_nested_backedge_2lea_fwd_coalesce_and_bswap_ror_movzx_live_rosetta() {

        use crate::ir::{AbiReg, CallInfo, CallTarget, ICmpOp, Inst, IntBinOp, IntUnOp, SsaFn, Terminator, Ty};
        use crate::prefetch::{PinnedAbiReg, analyze_context_pinning_multi};

        // ---- 1. `I-02` `PinnedCallee` (`r15`) Entry Shrink-Wrapping (`shrink_wrap_lookup` shape!) ----
        // `lookup(1) -> slow_miss(2) -> leaf(3)` forms a 3-fn `I-02` cluster pinning `cache_k` in `r15`!
        // Fast path of `lookup(1)` reads pinned `r15`, has ZERO callee-saved writes, and cold slow path has a `Call`:
        // MUST shrink-wrap (entry byte != `0x55`, zero `push rbp; mov rbp, rsp; ... pop rbp` on fast hit!)!
        let mut f_leaf = SsaFn::new(3, "w115_leaf".into());
        let lfb = f_leaf.new_block();
        let lfck = f_leaf.new_val(Ty::Ptr);
        let [lfk, lfk0, lfsh, lfbit, lfr] = new_vals(&mut f_leaf, Ty::I64);
        f_leaf.params = vec![(AbiReg::Gpr(0), Ty::Ptr, lfck), (AbiReg::Gpr(1), Ty::I64, lfk)];
        f_leaf.blocks[lfb.index()].insts = vec![
            Inst::Param { dst: lfck, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lfk, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: lfk0, ty: Ty::I64, ptr: lfck, off: 0 },
            Inst::IntBinImm { dst: lfsh, ty: Ty::I64, op: IntBinOp::LShr, lhs: lfk0, imm: 1 },
            Inst::IntBinImm { dst: lfbit, ty: Ty::I64, op: IntBinOp::And, lhs: lfsh, imm: 1 },
            Inst::IntBin { dst: lfr, ty: Ty::I64, op: IntBinOp::Add, lhs: lfk, rhs: lfbit },
        ];
        f_leaf.blocks[lfb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lfr)]);

        let mut f_slow = SsaFn::new(2, "w115_slow_miss".into());
        let sb = f_slow.new_block();
        let sck = f_slow.new_val(Ty::Ptr);
        let [sk, sk0, sr0, sleaf, sr] = new_vals(&mut f_slow, Ty::I64);
        f_slow.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sck), (AbiReg::Gpr(1), Ty::I64, sk)];
        f_slow.blocks[sb.index()].insts = vec![
            Inst::Param { dst: sck, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: sk, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: sk0, ty: Ty::I64, ptr: sck, off: 0 },
            Inst::IntBinImm { dst: sr0, ty: Ty::I64, op: IntBinOp::And, lhs: sk0, imm: 1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sck), (AbiReg::Gpr(1), Ty::I64, sk)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, sleaf)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: sr, ty: Ty::I64, op: IntBinOp::Add, lhs: sleaf, rhs: sr0 },
        ];
        f_slow.blocks[sb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sr)]);

        let mut f_lookup = SsaFn::new(1, "w115_lookup".into());
        let [lb0, lb_hit, lb_miss] = new_blocks(&mut f_lookup);
        f_lookup.blocks[lb_miss.index()].is_cold = true;
        let lck = f_lookup.new_val(Ty::Ptr);
        let lk = f_lookup.new_val(Ty::I64);
        let lcv = f_lookup.new_val(Ty::Ptr);
        let [loaded_k, loaded_v, slow_r, slow_r2] = new_vals(&mut f_lookup, Ty::I64);
        f_lookup.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, lck),
            (AbiReg::Gpr(1), Ty::I64, lk),
            (AbiReg::Gpr(2), Ty::Ptr, lcv),
        ];
        f_lookup.blocks[lb0.index()].insts = vec![
            Inst::Param { dst: lck, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lk, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: lcv, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Load { dst: loaded_k, ty: Ty::I64, ptr: lck, off: 0 },
        ];
        f_lookup.blocks[lb0.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: loaded_k,
            rhs: lk,
            then_bb: lb_hit,
            else_bb: lb_miss,
        };
        f_lookup.blocks[lb_hit.index()].insts = vec![Inst::Load { dst: loaded_v, ty: Ty::I64, ptr: lcv, off: 0 }];
        f_lookup.blocks[lb_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, loaded_v)]);
        f_lookup.blocks[lb_miss.index()].insts = vec![
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, lck), (AbiReg::Gpr(1), Ty::I64, lk)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, slow_r)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: slow_r2, ty: Ty::I64, op: IntBinOp::Add, lhs: slow_r, imm: 4 },
        ];
        f_lookup.blocks[lb_miss.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, slow_r2)]);

        // ---- 2. `peep::run` unit checks: nested-loop backedge inversion + 2-`Lea` collapse + fwd `Mov` coalesce + `bswap`/`rol`/`ror`/`movzx` elim ----
        let mut mf_p = mir::X64Func { saved_gpr_mask: 1 << 0, // RBX saved
            has_fp: false, ..mir::X64Func::test_new(3, vec![
                // bb0 (outer loop hdr, depth 1):
                mir::X64Block {
                    insts: vec![
                        // 2-Lea collapse: `lea rcx, [rbx + 17]; lea rax, [rax + rcx]` -> `lea rax, [rax + rbx + 17]`!
                        mir::X64Inst::Lea {
                            dst: mir::X64Reg::phys(mir::RCX),
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RBX), disp: 17 },
                        },
                        mir::X64Inst::Lea {
                            dst: mir::X64Reg::phys(mir::RAX),
                            mem: mir::X64Mem::Sib {
                                base: mir::X64Reg::phys(mir::RAX),
                                idx: mir::X64Reg::phys(mir::RCX),
                                scale: 1,
                                disp: 0,
                            },
                        },
                        // Define R8 in bb0 so it is live-in to bb1 (like `enum_dispatch_16` switch arms!),
                        // where bb1 runs forward `Mov(RCX, dead R8); Ror(RCX, 57); Lea(RAX, [RAX + RCX])`!
                        mir::X64Inst::Load {
                            dst: mir::X64Reg::phys(mir::R8),
                            size: mir::X64MemSize::U64,
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 8 },
                        },
                        // Double bswap cancel + adjacent ror/rol combine + 64-bit Or `zext_bits` movzx elim:
                        mir::X64Inst::Unary {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: true,
                            op: mir::X64UnaryOp::Bswap,
                            src: mir::X64Reg::phys(mir::RAX),
                        },
                        mir::X64Inst::Unary {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: true,
                            op: mir::X64UnaryOp::Bswap,
                            src: mir::X64Reg::phys(mir::RAX),
                        },
                        mir::X64Inst::ShiftImm {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: true,
                            op: mir::X64ShiftOp::Ror,
                            lhs: mir::X64Reg::phys(mir::RAX),
                            amt: 10,
                        },
                        mir::X64Inst::ShiftImm {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: true,
                            op: mir::X64ShiftOp::Rol,
                            lhs: mir::X64Reg::phys(mir::RAX),
                            amt: 10,
                        },
                        mir::X64Inst::Load {
                            dst: mir::X64Reg::phys(mir::RDX),
                            size: mir::X64MemSize::U8,
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 0 },
                        },
                        mir::X64Inst::Load {
                            dst: mir::X64Reg::phys(mir::RCX),
                            size: mir::X64MemSize::U8,
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 1 },
                        },
                        mir::X64Inst::Alu {
                            dst: mir::X64Reg::phys(mir::RDX),
                            is64: true,
                            op: mir::X64AluOp::Or,
                            lhs: mir::X64Reg::phys(mir::RDX),
                            rhs: mir::X64Reg::phys(mir::RCX),
                        },
                        mir::X64Inst::Extend {
                            dst: mir::X64Reg::phys(mir::RDX),
                            dst_64: true,
                            src_bits: 8,
                            signed: false,
                            src: mir::X64Reg::phys(mir::RDX),
                        },
                        mir::X64Inst::Alu {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: true,
                            op: mir::X64AluOp::Add,
                            lhs: mir::X64Reg::phys(mir::RAX),
                            rhs: mir::X64Reg::phys(mir::RDX),
                        },
                        mir::X64Inst::Jmp(1),
                    ],
                    succs: vec![1],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb1 (inner loop block, depth 2 -> fwd Mov+Ror+Lea on live-in dead R8, then exits to bb2 depth 0 OR back to outer bb0 depth 1!):
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::Mov {
                            dst: mir::X64Reg::phys(mir::RCX),
                            src: mir::X64Reg::phys(mir::R8),
                            class: mir::X64RegClass::Gpr,
                        },
                        mir::X64Inst::ShiftImm {
                            dst: mir::X64Reg::phys(mir::RCX),
                            is64: true,
                            op: mir::X64ShiftOp::Ror,
                            lhs: mir::X64Reg::phys(mir::RCX),
                            amt: 57,
                        },
                        mir::X64Inst::Lea {
                            dst: mir::X64Reg::phys(mir::RAX),
                            mem: mir::X64Mem::Sib {
                                base: mir::X64Reg::phys(mir::RAX),
                                idx: mir::X64Reg::phys(mir::RCX),
                                scale: 1,
                                disp: 0,
                            },
                        },
                        mir::X64Inst::AluImm {
                            dst: mir::X64Reg::phys(mir::RSI),
                            is64: true,
                            op: mir::X64AluOp::Sub,
                            lhs: mir::X64Reg::phys(mir::RSI),
                            imm: 1,
                        },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::E, target: 2 },
                        mir::X64Inst::Jmp(0),
                    ],
                    succs: vec![2, 0],
                    loop_depth: 2,
                    is_cold: false,
                },
                // bb2 (exit, depth 0):
                mir::X64Block::test_new(vec![mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 }]),
            ], X64Features::MACOS) };
        peep::run(&mut mf_p);
        assert_eq!(check::lost_flags(&mf_p), None, "w115 peep lost_flags");
        let b0 = &mf_p.blocks[0].insts;
        assert!(
            b0.iter().any(|i| matches!(
                i,
                mir::X64Inst::Lea {
                    dst,
                    mem: mir::X64Mem::Sib { base, idx, scale: 1, disp: 17 }
                } if *dst == mir::X64Reg::phys(mir::RAX)
                    && *base == mir::X64Reg::phys(mir::RAX)
                    && *idx == mir::X64Reg::phys(mir::RBX)
            )),
            "2-Lea collapse must produce `lea rax, [rax + rbx + 17]`: {b0:?}"
        );
        assert!(
            mf_p.blocks[1].insts.iter().any(|i| matches!(
                i,
                mir::X64Inst::ShiftImm { dst, is64: true, op: mir::X64ShiftOp::Ror, lhs, amt: 57 }
                    if *dst == mir::X64Reg::phys(mir::R8) && *lhs == mir::X64Reg::phys(mir::R8)
            )) && !mf_p.blocks[1].insts.iter().any(|i| matches!(i, mir::X64Inst::Mov { .. })),
            "forward Mov+Ror+Lea in bb1 must operate directly on dead R8 with ZERO Mov: {:?}",
            mf_p.blocks[1].insts
        );
        assert!(
            !b0.iter().any(|i| matches!(i, mir::X64Inst::Unary { op: mir::X64UnaryOp::Bswap, .. })),
            "double bswap must cancel completely: {b0:?}"
        );
        assert!(
            !b0.iter().any(|i| matches!(i, mir::X64Inst::ShiftImm { amt: 10, .. })),
            "opposite ror 10 + rol 10 must cancel completely: {b0:?}"
        );
        assert!(
            !b0.iter().any(|i| matches!(i, mir::X64Inst::Extend { .. })),
            "64-bit Or of two U8 loads must keep zext_bits<=8 and elide Extend(8, false): {b0:?}"
        );
        // Nested-loop backedge inversion: bb1 (depth 2) must invert `Jcc(E, 2); Jmp(0)` -> `Jcc(Ne, 0)` (fallthrough to 2)!
        assert!(
            matches!(mf_p.blocks[1].insts.last(), Some(mir::X64Inst::Jcc { cc: mir::X64Cc::Ne, target: 0 })),
            "nested-loop exit/backedge must invert to `jne outer_loop_hdr(0)` with fallthrough exit: {:?}",
            mf_p.blocks[1].insts
        );

        // ---- 3. LIVE Rosetta 2 execution: `main(0)` calls `lookup(1)` (pinned `r15` + shrink-wrapped!) twice (hit + miss) ----
        // Also tests `bswap(bswap(x))` + `rol(ror(x, 7), 7)` in SSA -> live Rosetta exit code = 42 + 16 = 58!
        let mut f_main = SsaFn::new(0, "main".into());
        let mb = f_main.new_block();
        let sk_slot = f_main.new_slot(8, 8, 0);
        let sv_slot = f_main.new_slot(8, 8, 8);
        let [pk, pv] = new_vals(&mut f_main, Ty::Ptr);
        let [k_hit, k_miss, v_hit, r_hit, r_miss, b1, b2, sum] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[mb.index()].insts = vec![
            Inst::StackAddr { dst: pk, slot: sk_slot, off: 0 },
            Inst::StackAddr { dst: pv, slot: sv_slot, off: 0 },
            Inst::Const { dst: k_hit, ty: Ty::I64, val: 99 },
            Inst::Const { dst: k_miss, ty: Ty::I64, val: 10 },
            Inst::Const { dst: v_hit, ty: Ty::I64, val: 42 },
            Inst::Store { ty: Ty::I64, ptr: pk, off: 0, val: k_hit },
            Inst::Store { ty: Ty::I64, ptr: pv, off: 0, val: v_hit },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pk),
                    (AbiReg::Gpr(1), Ty::I64, k_hit),
                    (AbiReg::Gpr(2), Ty::Ptr, pv),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_hit)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pk),
                    (AbiReg::Gpr(1), Ty::I64, k_miss),
                    (AbiReg::Gpr(2), Ty::Ptr, pv),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_miss)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntUn { dst: b1, ty: Ty::I64, op: IntUnOp::Bswap, src: r_hit },
            Inst::IntUn { dst: b2, ty: Ty::I64, op: IntUnOp::Bswap, src: b1 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: b2, rhs: r_miss },
        ];
        f_main.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        let fns = vec![Some(f_main), Some(f_lookup), Some(f_slow), Some(f_leaf)];
        let plan = analyze_context_pinning_multi(&fns, &[0], &[], &PinnedAbiReg::triple_x64());
        assert!(
            plan.info_for(1).pinned_param.is_some(),
            "lookup(1) must be I-02 PinnedCallee: {:?}",
            plan.clusters
        );
        let c_main = compile_raw_with_context_pin(fns[0].as_ref().unwrap(), &X64Target::MACOS, None, Some(&plan))
            .expect("compile main w115");
        let c_lookup = compile_raw_with_context_pin(fns[1].as_ref().unwrap(), &X64Target::MACOS, None, Some(&plan))
            .expect("compile lookup w115");
        let c_slow = compile_raw_with_context_pin(fns[2].as_ref().unwrap(), &X64Target::MACOS, None, Some(&plan))
            .expect("compile slow w115");
        let c_leaf = compile_raw_with_context_pin(fns[3].as_ref().unwrap(), &X64Target::MACOS, None, Some(&plan))
            .expect("compile leaf w115");
        // Verify `lookup(1)` (pinned `r15`!) actually SHRINK-WRAPPED (entry byte MUST NOT be `0x55` `push rbp`!)!
        assert_ne!(
            c_lookup.bytes.first().copied(),
            Some(0x55),
            "I-02 PinnedCallee lookup(1) MUST shrink-wrap past `push rbp` (`0x55`): {:02x?}",
            &c_lookup.bytes[..c_lookup.bytes.len().min(16)]
        );

        if let Some(code) = run_rosetta_code("w115_x64", &["_main", "_w115_lookup", "_w115_slow_miss", "_w115_leaf"], vec![
            Some(into_native_fn(c_main)),
            Some(into_native_fn(c_lookup)),
            Some(into_native_fn(c_slow)),
            Some(into_native_fn(c_leaf)),
        ]) {
            assert_eq!(code, 58, "Rosetta 2 Wave 115 (I-02 shrink-wrap + nested backedge + 2-Lea + fwd Mov coalesce + bswap/ror/movzx) failed: {code}");
        }
    }

    #[test]
    fn wave116_imul_mem_imm_select_adc_sbb_cmovmem_live_rosetta() {

        use crate::ir::{AbiReg, CallInfo, CallTarget, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty};

        // ---- 1. SSA function exercising ALL Wave 116 x86_64 instruction-selection folds ----
        // `w116_ops(p: *const i64, x: i64, a: u64, b: u64) -> i64`:
        //   r1 = (*p) * 37                           -> 1-insn `ImulMemImm(6B, imm8=37)`!
        //   r2 = (*(p+8)) * 100000                   -> 1-insn `ImulMemImm(69, imm32=100000)`!
        //   r3 = if a < b { x + 1 } else { x }       -> 1-insn `AdcSbbImm(is_sub: false, imm: 0)` (`adc r, 0`)!
        //   r4 = if a > b { x - 1 } else { x }       -> 1-insn `AdcSbbImm(is_sub: true, imm: 0)` (`sbb r, 0`)!
        //   r5 = if a < b { -1 } else { 0 }          -> 1-insn `AdcSbb(is_sub: true, d, d)` (`sbb d, d`)!
        //   r6 = if a == b { *(p+16) } else { x }    -> 1-insn `CMovMem(E, [p + 16])`!
        //   returns `(r1 + r2 + r3 + r4 + r5 + r6) & 0x7F`
        let mut f_ops = SsaFn::new(1, "w116_ops".into());
        let ob = f_ops.new_block();
        let p = f_ops.new_val(Ty::Ptr);
        let [x, a, b] = new_vals(&mut f_ops, Ty::I64);
        f_ops.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p),
            (AbiReg::Gpr(1), Ty::I64, x),
            (AbiReg::Gpr(2), Ty::I64, a),
            (AbiReg::Gpr(3), Ty::I64, b),
        ];
        let [ld0, r1, ld1, r2] = new_vals(&mut f_ops, Ty::I64);
        let c_lt = f_ops.new_val(Ty::I8);
        let [xp1, r3] = new_vals(&mut f_ops, Ty::I64);
        let c_gt = f_ops.new_val(Ty::I8);
        let [xm1, r4] = new_vals(&mut f_ops, Ty::I64);
        let c_lt2 = f_ops.new_val(Ty::I8);
        let [k_m1, k_0, r5] = new_vals(&mut f_ops, Ty::I64);
        let c_eq = f_ops.new_val(Ty::I8);
        let [ld2, r6, s1, s2, s3, s4, s5, out_v] = new_vals(&mut f_ops, Ty::I64);
        f_ops.blocks[ob.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Load { dst: ld0, ty: Ty::I64, ptr: p, off: 0 },
            Inst::IntBinImm { dst: r1, ty: Ty::I64, op: IntBinOp::Mul, lhs: ld0, imm: 37 },
            Inst::Load { dst: ld1, ty: Ty::I64, ptr: p, off: 8 },
            Inst::IntBinImm { dst: r2, ty: Ty::I64, op: IntBinOp::Mul, lhs: ld1, imm: 100000 },
            Inst::ICmp { dst: c_lt, ty: Ty::I64, op: ICmpOp::ULt, lhs: a, rhs: b },
            Inst::IntBinImm { dst: xp1, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 1 },
            Inst::Select { dst: r3, ty: Ty::I64, cond: c_lt, tval: xp1, fval: x },
            Inst::ICmp { dst: c_gt, ty: Ty::I64, op: ICmpOp::UGt, lhs: a, rhs: b },
            Inst::IntBinImm { dst: xm1, ty: Ty::I64, op: IntBinOp::Sub, lhs: x, imm: 1 },
            Inst::Select { dst: r4, ty: Ty::I64, cond: c_gt, tval: xm1, fval: x },
            Inst::ICmp { dst: c_lt2, ty: Ty::I64, op: ICmpOp::ULt, lhs: a, rhs: b },
            Inst::Const { dst: k_m1, ty: Ty::I64, val: u64::MAX },
            Inst::Const { dst: k_0, ty: Ty::I64, val: 0 },
            Inst::Select { dst: r5, ty: Ty::I64, cond: c_lt2, tval: k_m1, fval: k_0 },
            Inst::ICmp { dst: c_eq, ty: Ty::I64, op: ICmpOp::Eq, lhs: a, rhs: b },
            Inst::Load { dst: ld2, ty: Ty::I64, ptr: p, off: 16 },
            Inst::Select { dst: r6, ty: Ty::I64, cond: c_eq, tval: ld2, fval: x },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: r3 },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: r4 },
            Inst::IntBin { dst: s4, ty: Ty::I64, op: IntBinOp::Add, lhs: s3, rhs: r5 },
            Inst::IntBin { dst: s5, ty: Ty::I64, op: IntBinOp::Add, lhs: s4, rhs: r6 },
            Inst::IntBinImm { dst: out_v, ty: Ty::I64, op: IntBinOp::And, lhs: s5, imm: 0x3F },
        ];
        f_ops.blocks[ob.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_v)]);

        let mut mf_ops = isel::select_fn(&f_ops, &X64Target::MACOS).expect("isel w116_ops");
        assert!(regalloc::allocate(&mut mf_ops), "regalloc w116_ops");
        peep::run(&mut mf_ops);
        assert_eq!(check::undefined_read(&mf_ops), None, "w116_ops undefined_read");
        assert_eq!(check::lost_flags(&mf_ops), None, "w116_ops lost_flags");
        let ins = &mf_ops.blocks[0].insts;
        assert!(
            ins.iter().any(|i| matches!(i, mir::X64Inst::ImulMemImm { is64: true, imm: 37, .. }))
                && ins.iter().any(|i| matches!(i, mir::X64Inst::ImulMemImm { is64: true, imm: 100000, .. })),
            "both (*p)*37 and (*(p+8))*100000 must fold to ImulMemImm: {ins:?}"
        );
        assert!(
            !ins.iter().any(|i| matches!(i, mir::X64Inst::Load { .. })),
            "all 3 loads (*p, *(p+8), *(p+16)) must fold into ImulMemImm / CMovMem with ZERO Load: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, mir::X64Inst::AdcSbbImm { is64: true, is_sub: false, imm: 0, .. })),
            "Select(ULt, x+1, x) must fold to 1-insn `adc r, 0`: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, mir::X64Inst::AdcSbbImm { is64: true, is_sub: true, imm: 0, .. })),
            "Select(UGt, x-1, x) must fold to 1-insn `sbb r, 0`: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, mir::X64Inst::AdcSbb { is_sub: true, dst, lhs, rhs, .. } if dst == lhs && lhs == rhs)),
            "Select(ULt, -1, 0) must collapse to 1-insn `sbb d, d`: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, mir::X64Inst::CMovMem { cc: mir::X64Cc::E, .. })),
            "Select(Eq, *(p+16), x) must fold to 1-insn `cmove r, [p+16]`: {ins:?}"
        );
        let c_ops = emit::emit_fn(&mf_ops).expect("emit w116_ops");

        // ---- 2. Post-RA peephole check: `Lea + Load + ImulImm` -> single `ImulMemImm([base + idx*8 + disp], 37)` ----
        let mut mf_peep = mir::X64Func::test_new(2, vec![mir::X64Block::test_new(vec![
                    mir::X64Inst::Lea {
                        dst: mir::X64Reg::phys(mir::RCX),
                        mem: mir::X64Mem::Sib {
                            base: mir::X64Reg::phys(mir::RDI),
                            idx: mir::X64Reg::phys(mir::RSI),
                            scale: 8,
                            disp: 0,
                        },
                    },
                    mir::X64Inst::Load {
                        dst: mir::X64Reg::phys(mir::RDX),
                        size: mir::X64MemSize::U64,
                        mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RCX), disp: 16 },
                    },
                    mir::X64Inst::ImulImm {
                        dst: mir::X64Reg::phys(mir::RAX),
                        is64: true,
                        src: mir::X64Reg::phys(mir::RDX),
                        imm: 37,
                    },
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ])], X64Features::MACOS);
        peep::run(&mut mf_peep);
        assert!(
            mf_peep.blocks[0].insts.iter().any(|i| matches!(
                i,
                mir::X64Inst::ImulMemImm {
                    dst,
                    is64: true,
                    mem: mir::X64Mem::Sib { base, idx, scale: 8, disp: 16 },
                    imm: 37
                } if *dst == mir::X64Reg::phys(mir::RAX)
                    && *base == mir::X64Reg::phys(mir::RDI)
                    && *idx == mir::X64Reg::phys(mir::RSI)
            )) && mf_peep.blocks[0].insts.len() == 2,
            "Lea + Load + ImulImm must collapse into 1-insn ImulMemImm([rdi+rsi*8+16], 37): {:?}",
            mf_peep.blocks[0].insts
        );

        // ---- 3. LIVE Rosetta 2 execution across `a < b`, `a > b`, and `a == b`! ----
        // arr = [3, 2, 100]:
        //   r1 = 3 * 37 = 111
        //   r2 = 2 * 100000 = 200000
        //   Case 1 (x=10, a=5, b=9 -> a < b): r3=11, r4=10, r5=-1, r6=10 => sum = 200141, & 0x3F = 13
        //   Case 2 (x=10, a=9, b=5 -> a > b): r3=10, r4=9,  r5=0,  r6=10 => sum = 200140, & 0x3F = 12
        //   Case 3 (x=10, a=7, b=7 -> a == b): r3=10, r4=10, r5=0, r6=100 => sum = 200231, & 0x3F = 39
        //   Total exit code = 13 + 12 + 39 = 64!
        let mut f_main = SsaFn::new(0, "main".into());
        let mb = f_main.new_block();
        let arr_slot = f_main.new_slot(24, 8, 0);
        let pa = f_main.new_val(Ty::Ptr);
        let [k3, k2, k100, kx, k5, k9, k7, c1, c2, c3] = new_vals(&mut f_main, Ty::I64);
        let [t1, tot] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[mb.index()].insts = vec![
            Inst::StackAddr { dst: pa, slot: arr_slot, off: 0 },
            Inst::Const { dst: k3, ty: Ty::I64, val: 3 },
            Inst::Const { dst: k2, ty: Ty::I64, val: 2 },
            Inst::Const { dst: k100, ty: Ty::I64, val: 100 },
            Inst::Store { ty: Ty::I64, ptr: pa, off: 0, val: k3 },
            Inst::Store { ty: Ty::I64, ptr: pa, off: 8, val: k2 },
            Inst::Store { ty: Ty::I64, ptr: pa, off: 16, val: k100 },
            Inst::Const { dst: kx, ty: Ty::I64, val: 10 },
            Inst::Const { dst: k5, ty: Ty::I64, val: 5 },
            Inst::Const { dst: k9, ty: Ty::I64, val: 9 },
            Inst::Const { dst: k7, ty: Ty::I64, val: 7 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pa),
                    (AbiReg::Gpr(1), Ty::I64, kx),
                    (AbiReg::Gpr(2), Ty::I64, k5),
                    (AbiReg::Gpr(3), Ty::I64, k9),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, c1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pa),
                    (AbiReg::Gpr(1), Ty::I64, kx),
                    (AbiReg::Gpr(2), Ty::I64, k9),
                    (AbiReg::Gpr(3), Ty::I64, k5),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, c2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pa),
                    (AbiReg::Gpr(1), Ty::I64, kx),
                    (AbiReg::Gpr(2), Ty::I64, k7),
                    (AbiReg::Gpr(3), Ty::I64, k7),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, c3)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: c1, rhs: c2 },
            Inst::IntBin { dst: tot, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: c3 },
        ];
        f_main.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, tot)]);
        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile main w116");

        if let Some(code) = run_rosetta_code("w116_x64", &["_main", "_w116_ops"], vec![Some(c_main), Some(into_native_fn(c_ops))]) {
            assert_eq!(code, 64, "Rosetta 2 Wave 116 (ImulMemImm + Select->adc/sbb/sbb-d-d/CMovMem) failed: {code}");
        }
    }

    #[test]
    fn wave117_fuzz2966_last_cmp_vecbin_frameless_and_neg_index_loop_coalesce_live_rosetta() {

        use crate::ir::{AbiReg, CallInfo, CallTarget, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty};

        // ---- 1. Regression test for `#2966`: constant `Test + Jcc(not-taken)` followed by identical `Test + CMov(Ne)` ----
        // Previously, `peep` popped the first `Test` without clearing `last_cmp`, deleting the second `Test` and leaving
        // `CMov(Ne)` reading `Flags::Lost`!
        let mut mf_2966 = mir::X64Func::test_new(1, vec![
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RCX), is64: false, val: 1 },
                        mir::X64Inst::Test {
                            is64: false,
                            lhs: mir::X64Reg::phys(mir::RCX),
                            rhs: mir::X64Reg::phys(mir::RCX),
                        },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::E, target: 1 },
                        mir::X64Inst::Test {
                            is64: false,
                            lhs: mir::X64Reg::phys(mir::RCX),
                            rhs: mir::X64Reg::phys(mir::RCX),
                        },
                        mir::X64Inst::CMov {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: false,
                            cc: mir::X64Cc::Ne,
                            fval: mir::X64Reg::phys(mir::RAX),
                            tval: mir::X64Reg::phys(mir::RDI),
                        },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                mir::X64Block::test_new(vec![mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 }]),
            ], X64Features::MACOS);
        peep::run(&mut mf_2966);
        assert_eq!(check::lost_flags(&mf_2966), None, "#2966 regression: CMov(Ne) must keep its Test after popped const Jcc!");

        // ---- 2. Frameless `VecBin(CmLtS, I8)` when `dst == lhs == XMM0` (`xor_bytes` tail shape!) ----
        // Must borrow `SCRATCH_XMM` (`xmm15`) cleanly with ZERO emergency stack spill (`frame_bytes == 0`)!
        let mut mf_vb = mir::X64Func::test_new(2, Vec::new(), X64Features::MACOS);
        let va = mf_vb.new_vreg(mir::X64RegClass::Xmm);
        let vb = mf_vb.new_vreg(mir::X64RegClass::Xmm);
        mf_vb.blocks.push(mir::X64Block::test_new(vec![
                mir::X64Inst::Mov { dst: va, src: mir::X64Reg::phys(0), class: mir::X64RegClass::Xmm },
                mir::X64Inst::Mov { dst: vb, src: mir::X64Reg::phys(1), class: mir::X64RegClass::Xmm },
                mir::X64Inst::VecBin {
                    dst: mir::X64Reg::phys(0),
                    elem: crate::ir::VecElem::I8,
                    op: crate::ir::VecBinOp::CmLtS,
                    lhs: va,
                    rhs: vb,
                },
                mir::X64Inst::Ret { ret_gpr_mask: 0, ret_xmm_mask: 1 << 0 },
            ]));
        assert!(regalloc::allocate(&mut mf_vb), "regalloc mf_vb");
        peep::run(&mut mf_vb);
        assert_eq!(
            mf_vb.frame_bytes, 0,
            "VecBin(CmLtS, I8) with dst==lhs==XMM0 must use SCRATCH_XMM with ZERO stack frame: {:?}",
            mf_vb.blocks[0].insts
        );
        assert!(mf_vb.frameless, "mf_vb must stay 100% frameless");
        let _c_vb = emit::emit_fn(&mf_vb).expect("emit mf_vb (verifies scratch_use invariant!)");

        // ---- 3. Negative-Index Pointer-Bump Loop Coalescing (`scale=1` 2-ptr loop + `scale=4` u32 loop) + LIVE Rosetta 2! ----
        // `w117_xor_loop(dst: *mut u8, src: *const u8, n: u64) -> u64`:
        //   loop while rem != 0 (n is multiple of 16):
        //     *(u64*)dst ^= *(u64*)src; *(u64*)(dst+8) ^= *(u64*)(src+8);
        //     dst += 16; src += 16; rem -= 16;
        //   returns `*dst` (one byte past the loop, proving exact exit pointer `dst == dst0 + n`!)
        let mut f_loop = SsaFn::new(1, "w117_xor_loop".into());
        let [b_pre, b_hdr, b_exit] = new_blocks(&mut f_loop);
        let [p_dst, p_src] = new_vals(&mut f_loop, Ty::Ptr);
        let p_n = f_loop.new_val(Ty::I64);
        f_loop.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_dst),
            (AbiReg::Gpr(1), Ty::Ptr, p_src),
            (AbiReg::Gpr(2), Ty::I64, p_n),
        ];
        f_loop.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: p_dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_src, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ];
        f_loop.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);

        let [cur_d, cur_s] = new_vals(&mut f_loop, Ty::Ptr);
        let cur_r = f_loop.new_val(Ty::I64);
        let [next_d, next_s] = new_vals(&mut f_loop, Ty::Ptr);
        let [next_r, d0, s0, x0, d1, s1, x1] = new_vals(&mut f_loop, Ty::I64);
        f_loop.blocks[b_hdr.index()].phis = vec![
            crate::ir::Phi { dst: cur_d, ty: Ty::Ptr, args: vec![(b_pre, p_dst), (b_hdr, next_d)] },
            crate::ir::Phi { dst: cur_s, ty: Ty::Ptr, args: vec![(b_pre, p_src), (b_hdr, next_s)] },
            crate::ir::Phi { dst: cur_r, ty: Ty::I64, args: vec![(b_pre, p_n), (b_hdr, next_r)] },
        ];
        f_loop.blocks[b_hdr.index()].insts = vec![
            Inst::Load { dst: d0, ty: Ty::I64, ptr: cur_d, off: 0 },
            Inst::Load { dst: s0, ty: Ty::I64, ptr: cur_s, off: 0 },
            Inst::IntBin { dst: x0, ty: Ty::I64, op: IntBinOp::Xor, lhs: d0, rhs: s0 },
            Inst::Store { ty: Ty::I64, ptr: cur_d, off: 0, val: x0 },
            Inst::Load { dst: d1, ty: Ty::I64, ptr: cur_d, off: 8 },
            Inst::Load { dst: s1, ty: Ty::I64, ptr: cur_s, off: 8 },
            Inst::IntBin { dst: x1, ty: Ty::I64, op: IntBinOp::Xor, lhs: d1, rhs: s1 },
            Inst::Store { ty: Ty::I64, ptr: cur_d, off: 8, val: x1 },
            Inst::IntBinImm { dst: next_d, ty: Ty::Ptr, op: IntBinOp::Add, lhs: cur_d, imm: 16 },
            Inst::IntBinImm { dst: next_s, ty: Ty::Ptr, op: IntBinOp::Add, lhs: cur_s, imm: 16 },
            Inst::IntBinImm { dst: next_r, ty: Ty::I64, op: IntBinOp::Sub, lhs: cur_r, imm: 16 },
        ];
        f_loop.blocks[b_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: next_r,
            imm: 0,
            then_bb: b_hdr,
            else_bb: b_exit,
        };
        let tail_b = f_loop.new_val(Ty::I8);
        let tail_z = f_loop.new_val(Ty::I64);
        f_loop.blocks[b_exit.index()].insts = vec![
            Inst::Load { dst: tail_b, ty: Ty::I8, ptr: next_d, off: 0 },
            Inst::ZExt { dst: tail_z, src_ty: Ty::I8, dst_ty: Ty::I64, src: tail_b },
        ];
        f_loop.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, tail_z)]);

        let mut mf_loop = isel::select_fn(&f_loop, &X64Target::MACOS).expect("isel w117_xor_loop");
        assert!(regalloc::allocate(&mut mf_loop), "regalloc w117_xor_loop");
        peep::run(&mut mf_loop);
        assert_eq!(check::undefined_read(&mf_loop), None, "w117_xor_loop undefined_read");
        assert_eq!(check::lost_flags(&mf_loop), None, "w117_xor_loop lost_flags");
        let loop_blk = mf_loop.blocks.iter().find(|b| b.loop_depth >= 1).expect("loop block");
        assert!(
            !loop_blk.insts.iter().any(|i| matches!(i, mir::X64Inst::Lea { .. })),
            "negative-index coalescing must eliminate ALL pointer-bump `Lea`s from hot loop: {:?}",
            loop_blk.insts
        );
        assert!(
            loop_blk.insts.iter().any(|i| matches!(
                i,
                mir::X64Inst::AluImm { is64: true, op: mir::X64AluOp::Add, imm: 16, .. }
            )),
            "hot loop latch must flip `sub 16` -> `add 16`: {:?}",
            loop_blk.insts
        );
        let c_loop = emit::emit_fn(&mf_loop).expect("emit w117_xor_loop");

        // Live Rosetta 2: `dst = [0x11; 32]` + sentinel byte `dst[32] = 0x20`, `src = [0x03; 32]`:
        // After loop (`n = 32`), `dst[0..32]` are all `0x11 ^ 0x03 = 0x12`, AND returned exit sentinel `*dst == 0x20`!
        // `main` checks `dst[0] + dst[15] + dst[31] + ret_sentinel = 18 + 18 + 18 + 32 = 86`!
        let mut f_main = SsaFn::new(0, "main".into());
        let mb = f_main.new_block();
        let s_dst = f_main.new_slot(40, 8, 0);
        let s_src = f_main.new_slot(32, 8, 40);
        let [pd, ps] = new_vals(&mut f_main, Ty::Ptr);
        let [kd, ks] = new_vals(&mut f_main, Ty::I64);
        let ksent = f_main.new_val(Ty::I8);
        let [kn, rsent] = new_vals(&mut f_main, Ty::I64);
        let [b0, b15, b31] = new_vals(&mut f_main, Ty::I8);
        let [z0, z15, z31, a1, a2, tot] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[mb.index()].insts = vec![
            Inst::StackAddr { dst: pd, slot: s_dst, off: 0 },
            Inst::StackAddr { dst: ps, slot: s_src, off: 0 },
            Inst::Const { dst: kd, ty: Ty::I64, val: 0x1111_1111_1111_1111 },
            Inst::Const { dst: ks, ty: Ty::I64, val: 0x0303_0303_0303_0303 },
            Inst::Const { dst: ksent, ty: Ty::I8, val: 0x20 },
            Inst::Const { dst: kn, ty: Ty::I64, val: 32 },
            Inst::Store { ty: Ty::I64, ptr: pd, off: 0, val: kd },
            Inst::Store { ty: Ty::I64, ptr: pd, off: 8, val: kd },
            Inst::Store { ty: Ty::I64, ptr: pd, off: 16, val: kd },
            Inst::Store { ty: Ty::I64, ptr: pd, off: 24, val: kd },
            Inst::Store { ty: Ty::I8, ptr: pd, off: 32, val: ksent },
            Inst::Store { ty: Ty::I64, ptr: ps, off: 0, val: ks },
            Inst::Store { ty: Ty::I64, ptr: ps, off: 8, val: ks },
            Inst::Store { ty: Ty::I64, ptr: ps, off: 16, val: ks },
            Inst::Store { ty: Ty::I64, ptr: ps, off: 24, val: ks },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pd),
                    (AbiReg::Gpr(1), Ty::Ptr, ps),
                    (AbiReg::Gpr(2), Ty::I64, kn),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, rsent)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: b0, ty: Ty::I8, ptr: pd, off: 0 },
            Inst::Load { dst: b15, ty: Ty::I8, ptr: pd, off: 15 },
            Inst::Load { dst: b31, ty: Ty::I8, ptr: pd, off: 31 },
            Inst::ZExt { dst: z0, src_ty: Ty::I8, dst_ty: Ty::I64, src: b0 },
            Inst::ZExt { dst: z15, src_ty: Ty::I8, dst_ty: Ty::I64, src: b15 },
            Inst::ZExt { dst: z31, src_ty: Ty::I8, dst_ty: Ty::I64, src: b31 },
            Inst::IntBin { dst: a1, ty: Ty::I64, op: IntBinOp::Add, lhs: z0, rhs: z15 },
            Inst::IntBin { dst: a2, ty: Ty::I64, op: IntBinOp::Add, lhs: a1, rhs: z31 },
            Inst::IntBin { dst: tot, ty: Ty::I64, op: IntBinOp::Add, lhs: a2, rhs: rsent },
        ];
        f_main.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, tot)]);
        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile main w117");

        if let Some(code) = run_rosetta_code("w117_x64", &["_main", "_w117_xor_loop"], vec![Some(c_main), Some(into_native_fn(c_loop))]) {
            assert_eq!(code, 86, "Rosetta 2 Wave 117 (neg-index ptr-bump coalesce + exact exit sentinel) failed: {code}");
        }
    }

    #[test]
    fn wave118_non_adjacent_flag_test_elim_zero_reg_cmp_and_linux_tls_fs_direct_live_rosetta() {

        use crate::ir::{AbiReg, CallInfo, CallTarget, GlobalKind, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty};

        // ---- 1. Non-adjacent `sub`/`and` + intervening `mov`/`lea`/`load` + `test r, r; cmovne/jne` + `cmp r, zero_reg` ----
        let mut mf_flags = mir::X64Func::test_new(1, vec![
                mir::X64Block {
                    insts: vec![
                        // `and rdi, 7; mov rcx, [rsi]; lea r8, [rsi + 8]; test rdi, rdi; cmovne rax, rcx`
                        // -> `test rdi, rdi` MUST be deleted even across intervening `Load` + `Lea`!
                        mir::X64Inst::AluImm {
                            dst: mir::X64Reg::phys(mir::RDI),
                            is64: true,
                            op: mir::X64AluOp::And,
                            lhs: mir::X64Reg::phys(mir::RDI),
                            imm: 7,
                        },
                        mir::X64Inst::Load {
                            dst: mir::X64Reg::phys(mir::RCX),
                            size: mir::X64MemSize::U64,
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RSI), disp: 0 },
                        },
                        mir::X64Inst::Lea {
                            dst: mir::X64Reg::phys(mir::R8),
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RSI), disp: 8 },
                        },
                        mir::X64Inst::Test {
                            is64: true,
                            lhs: mir::X64Reg::phys(mir::RDI),
                            rhs: mir::X64Reg::phys(mir::RDI),
                        },
                        mir::X64Inst::CMov {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: true,
                            cc: mir::X64Cc::Ne,
                            fval: mir::X64Reg::phys(mir::R8),
                            tval: mir::X64Reg::phys(mir::RCX),
                        },
                        // `sub rdx, 1; mov r9, [rsi + 8]; cmp rdx, r10(==0); jne bb1` ->
                        // `cmp rdx, zero_reg` becomes `test rdx, rdx`, then DELETED across `Load`!
                        mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::R10), is64: true, val: 0 },
                        mir::X64Inst::AluImm {
                            dst: mir::X64Reg::phys(mir::RDX),
                            is64: true,
                            op: mir::X64AluOp::Sub,
                            lhs: mir::X64Reg::phys(mir::RDX),
                            imm: 1,
                        },
                        mir::X64Inst::Load {
                            dst: mir::X64Reg::phys(mir::R9),
                            size: mir::X64MemSize::U64,
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RSI), disp: 8 },
                        },
                        mir::X64Inst::Cmp {
                            is64: true,
                            lhs: mir::X64Reg::phys(mir::RDX),
                            rhs: mir::X64Reg::phys(mir::R10),
                        },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::Ne, target: 1 },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                mir::X64Block::test_new(vec![
                        mir::X64Inst::Alu {
                            dst: mir::X64Reg::phys(mir::RAX),
                            is64: true,
                            op: mir::X64AluOp::Add,
                            lhs: mir::X64Reg::phys(mir::RAX),
                            rhs: mir::X64Reg::phys(mir::R9),
                        },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ]),
            ], X64Features::MACOS);
        peep::run(&mut mf_flags);
        assert_eq!(check::lost_flags(&mf_flags), None, "wave118 non-adjacent flag elim lost_flags");
        assert!(
            !mf_flags.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, mir::X64Inst::Test { .. } | mir::X64Inst::Cmp { .. } | mir::X64Inst::CmpImm { .. })),
            "both non-adjacent Test and zero-reg Cmp must be eliminated: {:?}",
            mf_flags.blocks[0].insts
        );
        // Dead `MovImm(R10, 0)` must ALSO be eliminated once `Cmp(RDX, R10)` turned into `Test(RDX, RDX)`!
        assert!(
            !mf_flags.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::MovImm { .. })),
            "dead zero-reg MovImm must be eliminated after Cmp(r, zero_reg) -> Test: {:?}",
            mf_flags.blocks[0].insts
        );
        let c_flags = emit::emit_fn(&mf_flags).expect("emit mf_flags");

        // ---- 2. Linux x86_64 1-instruction frameless `%fs:[-tpoff]` direct TLS Load, Store, RMW & CmpMemImm! ----
        // `w118_tls_ops(v: u64) -> u64`:
        //   if *TLS(0) == 0 { *TLS(0) = v; } else { *TLS(1) += 1; }
        //   return *TLS(0) + *TLS(1);
        let mut f_tls = SsaFn::new(2, "w118_tls_ops".into());
        let [tb0, tb_zero, tb_inc, tb_done] = new_blocks(&mut f_tls);
        let tv = f_tls.new_val(Ty::I64);
        f_tls.params = vec![(AbiReg::Gpr(0), Ty::I64, tv)];
        let p0a = f_tls.new_val(Ty::Ptr);
        let v0a = f_tls.new_val(Ty::I64);
        f_tls.blocks[tb0.index()].insts = vec![
            Inst::Param { dst: tv, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::GlobalAddr { dst: p0a, kind: GlobalKind::Tls(0) },
            Inst::Load { dst: v0a, ty: Ty::I64, ptr: p0a, off: 0 },
        ];
        f_tls.blocks[tb0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: v0a,
            imm: 0,
            then_bb: tb_zero,
            else_bb: tb_inc,
        };
        let p0b = f_tls.new_val(Ty::Ptr);
        f_tls.blocks[tb_zero.index()].insts = vec![
            Inst::GlobalAddr { dst: p0b, kind: GlobalKind::Tls(0) },
            Inst::Store { ty: Ty::I64, ptr: p0b, off: 0, val: tv },
        ];
        f_tls.blocks[tb_zero.index()].term = Terminator::Jump(tb_done);

        let p1a = f_tls.new_val(Ty::Ptr);
        let [v1a, v1p] = new_vals(&mut f_tls, Ty::I64);
        f_tls.blocks[tb_inc.index()].insts = vec![
            Inst::GlobalAddr { dst: p1a, kind: GlobalKind::Tls(1) },
            Inst::Load { dst: v1a, ty: Ty::I64, ptr: p1a, off: 0 },
            Inst::IntBinImm { dst: v1p, ty: Ty::I64, op: IntBinOp::Add, lhs: v1a, imm: 1 },
            Inst::Store { ty: Ty::I64, ptr: p1a, off: 0, val: v1p },
        ];
        f_tls.blocks[tb_inc.index()].term = Terminator::Jump(tb_done);

        let [p0c, p1c] = new_vals(&mut f_tls, Ty::Ptr);
        let [r0, r1, rsum] = new_vals(&mut f_tls, Ty::I64);
        f_tls.blocks[tb_done.index()].insts = vec![
            Inst::GlobalAddr { dst: p0c, kind: GlobalKind::Tls(0) },
            Inst::Load { dst: r0, ty: Ty::I64, ptr: p0c, off: 0 },
            Inst::GlobalAddr { dst: p1c, kind: GlobalKind::Tls(1) },
            Inst::Load { dst: r1, ty: Ty::I64, ptr: p1c, off: 0 },
            Inst::IntBin { dst: rsum, ty: Ty::I64, op: IntBinOp::Add, lhs: r0, rhs: r1 },
        ];
        f_tls.blocks[tb_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rsum)]);

        let mut mf_lin = isel::select_fn(&f_tls, &X64Target::LINUX).expect("isel w118_tls linux");
        assert!(regalloc::allocate(&mut mf_lin), "regalloc w118_tls linux");
        peep::run(&mut mf_lin);
        assert_eq!(check::undefined_read(&mf_lin), None, "w118_tls undefined_read");
        assert_eq!(check::lost_flags(&mf_lin), None, "w118_tls lost_flags");
        assert!(mf_lin.frameless && mf_lin.frame_bytes == 0 && mf_lin.saved_gpr_mask == 0, "Linux direct %fs: TLS fn must be 100% frameless!");
        let all_lin: Vec<_> = mf_lin.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        assert!(
            !all_lin.iter().any(|i| matches!(i, mir::X64Inst::TlsAddr { .. })),
            "ALL off==0 Linux Local-Exec TLS ops must fold into direct %fs:[-tpoff] with ZERO TlsAddr: {all_lin:?}"
        );
        assert!(
            all_lin.iter().any(|i| matches!(i, mir::X64Inst::CmpMemImm { mem: mir::X64Mem::TlsLocalExec { tlv: 0 }, imm: 0, .. })),
            "if *TLS(0) == 0 must fold into 1-insn `cmp qword ptr %fs:[-tpoff], 0`: {all_lin:?}"
        );
        assert!(
            all_lin.iter().any(|i| matches!(i, mir::X64Inst::Store { mem: mir::X64Mem::TlsLocalExec { tlv: 0 }, .. })),
            "*TLS(0) = v must fold into 1-insn `mov %fs:[-tpoff], reg`: {all_lin:?}"
        );
        assert!(
            all_lin.iter().any(|i| matches!(i, mir::X64Inst::AluToMemImm { op: mir::X64AluOp::Add, mem: mir::X64Mem::TlsLocalExec { tlv: 1 }, imm: 1, .. })),
            "*TLS(1) += 1 must fold into 1-insn `add qword ptr %fs:[-tpoff], 1`: {all_lin:?}"
        );
        assert!(
            all_lin.iter().any(|i| matches!(i, mir::X64Inst::Load { mem: mir::X64Mem::TlsLocalExec { tlv: 0 }, .. })),
            "*TLS(0) load must fold into 1-insn `mov reg, %fs:[-tpoff]`: {all_lin:?}"
        );
        let c_lin = emit::emit_fn(&mf_lin).expect("emit w118_tls linux");
        // Every folded `%fs:[-tpoff]` instruction starts with `0x64` and emits an `X64Reloc::TlsLocalExec`!
        assert!(
            c_lin.relocs.iter().filter(|r| matches!(r, mir::X64Reloc::TlsLocalExec { .. })).count() >= 4,
            "Linux direct %fs: TLS must emit >=4 X64Reloc::TlsLocalExec relocs: {:?}",
            c_lin.relocs
        );
        // Verify macOS and Linux `.so` (`lib: true`) NEVER emit `TlsLocalExec`!
        let mf_mac = isel::select_fn(&f_tls, &X64Target::MACOS).expect("isel w118_tls macos");
        let mf_so = isel::select_fn(&f_tls, &X64Target { lib: true, ..X64Target::LINUX }).expect("isel w118_tls so");
        for (lbl, mf_other) in [("MACOS", mf_mac), ("LINUX_SO", mf_so)] {
            assert!(
                !mf_other.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| matches!(
                    i,
                    mir::X64Inst::Load { mem: mir::X64Mem::TlsLocalExec { .. }, .. }
                        | mir::X64Inst::Store { mem: mir::X64Mem::TlsLocalExec { .. }, .. }
                )),
                "{lbl} must NEVER emit Linux Local-Exec TlsLocalExec!"
            );
        }

        // ---- 3. LIVE Rosetta 2 execution of `c_flags` (non-adjacent flag elim + zero-reg cmp!) ----
        // `arr = [30, 12]`:
        //   Call 1 (`rdi = 3` [3&7!=0 -> cmovne picks arr[0]=30], `rdx = 2` [2-1=1!=0 -> +arr[1]=+12]) => 42
        //   Call 2 (`rdi = 8` [8&7==0 -> cmovne keeps &arr[1]], `rdx = 1` [1-1=0 -> no add]) -> wait: returns `&arr[1]`;
        //   instead check `Call 1 (rdi=3, rdx=1 -> 30) + Call 2 (rdi=5, rdx=2 -> 30+12=42) = 72`!
        let mut f_main = SsaFn::new(0, "main".into());
        let mb = f_main.new_block();
        let arr = f_main.new_slot(16, 8, 0);
        let pa = f_main.new_val(Ty::Ptr);
        let [k30, k12, k3, k5, k1, k2, r_a, r_b, tot] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[mb.index()].insts = vec![
            Inst::StackAddr { dst: pa, slot: arr, off: 0 },
            Inst::Const { dst: k30, ty: Ty::I64, val: 30 },
            Inst::Const { dst: k12, ty: Ty::I64, val: 12 },
            Inst::Store { ty: Ty::I64, ptr: pa, off: 0, val: k30 },
            Inst::Store { ty: Ty::I64, ptr: pa, off: 8, val: k12 },
            Inst::Const { dst: k3, ty: Ty::I64, val: 3 },
            Inst::Const { dst: k5, ty: Ty::I64, val: 5 },
            Inst::Const { dst: k1, ty: Ty::I64, val: 1 },
            Inst::Const { dst: k2, ty: Ty::I64, val: 2 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, k3),
                    (AbiReg::Gpr(1), Ty::Ptr, pa),
                    (AbiReg::Gpr(2), Ty::I64, k1),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, k5),
                    (AbiReg::Gpr(1), Ty::Ptr, pa),
                    (AbiReg::Gpr(2), Ty::I64, k2),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: tot, ty: Ty::I64, op: IntBinOp::Add, lhs: r_a, rhs: r_b },
        ];
        f_main.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, tot)]);
        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile main w118");

        if let Some(code) = run_rosetta_code("w118_x64", &["_main", "_w118_flags"], vec![Some(c_main), Some(into_native_fn(c_flags))]) {
            assert_eq!(code, 72, "Rosetta 2 Wave 118 (non-adjacent flag elim + zero-reg cmp) failed: {code}");
        }
    }

    #[test]
    fn wave120_swisstable_hit_backedge_cmpimm8_2lea_vecextract0_const_alu_and_short_br_live_rosetta() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, FltBinOp, Inst, IntBinOp, SsaFn, Terminator, Ty, VecElem};

        // 1. Verify `CmpImm8` narrowing (`cmp r8, 0xff` -> 2..4B instead of 7B `cmp r32, 0xff`),
        //    2-`Lea` collapse (`lea rcx, [rbx + 17]; lea rax, [rax + rcx]` -> `lea rax, [rax + rbx + 17]`),
        //    and inlined backedge trampoline hot-backedge inversion (`je exit; jmp hdr` -> `jne hdr; jmp exit`)!
        let mut mf_peep = mir::X64Func { saved_gpr_mask: 1 << mir::callee_saved_bit(mir::RBX).unwrap(), frameless: false, ..mir::X64Func::test_new(10, vec![
                // b0 (entry): setup trampoline b5 (`xor ebx, ebx; jmp b1`)
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::Test { is64: true, lhs: mir::X64Reg::phys(mir::RDI), rhs: mir::X64Reg::phys(mir::RDI) },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::E, target: 4 },
                        mir::X64Inst::Jmp(5),
                    ],
                    succs: vec![4, 5],
                    loop_depth: 0,
                    is_cold: false,
                },
                // b1 (outer header): load byte from [rsi], check == 0xff via CmpImm -> CmpImm8
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::Load {
                            dst: mir::X64Reg::phys(mir::R8),
                            size: mir::X64MemSize::U8,
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RSI), disp: 0 },
                        },
                        mir::X64Inst::CmpImm { is64: false, lhs: mir::X64Reg::phys(mir::R8), imm: 0xFF },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::E, target: 3 },
                        mir::X64Inst::Jmp(2),
                    ],
                    succs: vec![3, 2],
                    loop_depth: 1,
                    is_cold: false,
                },
                // b2 (miss fallthrough): 2-Lea collapse `lea rcx, [r8 + 17]; lea rbx, [rbx + rcx]`, decrement rdi, loop
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::Lea {
                            dst: mir::X64Reg::phys(mir::RCX),
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::R8), disp: 17 },
                        },
                        mir::X64Inst::Lea {
                            dst: mir::X64Reg::phys(mir::RBX),
                            mem: mir::X64Mem::Sib {
                                base: mir::X64Reg::phys(mir::RBX),
                                idx: mir::X64Reg::phys(mir::RCX),
                                scale: 1,
                                disp: 0,
                            },
                        },
                        mir::X64Inst::AluImm {
                            dst: mir::X64Reg::phys(mir::RDI),
                            is64: true,
                            op: mir::X64AluOp::Sub,
                            lhs: mir::X64Reg::phys(mir::RDI),
                            imm: 1,
                        },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::Ne, target: 1 },
                        mir::X64Inst::Jmp(4),
                    ],
                    succs: vec![1, 4],
                    loop_depth: 1,
                    is_cold: false,
                },
                // b3 (single-pred hit trampoline ending with `je exit; jmp b1`): inlined into b1 & inverted to `jne b1; jmp exit`!
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::AluImm {
                            dst: mir::X64Reg::phys(mir::RBX),
                            is64: true,
                            op: mir::X64AluOp::Add,
                            lhs: mir::X64Reg::phys(mir::RBX),
                            imm: 5,
                        },
                        mir::X64Inst::AluImm {
                            dst: mir::X64Reg::phys(mir::RDI),
                            is64: true,
                            op: mir::X64AluOp::Sub,
                            lhs: mir::X64Reg::phys(mir::RDI),
                            imm: 1,
                        },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::E, target: 4 },
                        mir::X64Inst::Jmp(1),
                    ],
                    succs: vec![4, 1],
                    loop_depth: 1,
                    is_cold: false,
                },
                // b4 (exit)
                mir::X64Block::test_new(vec![
                        mir::X64Inst::Mov { dst: mir::X64Reg::phys(mir::RAX), src: mir::X64Reg::phys(mir::RBX), class: mir::X64RegClass::Gpr },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ]),
                // b5 (single-pred setup trampoline for b0 -> b1): inlined into b0!
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::MovImm { dst: mir::X64Reg::phys(mir::RBX), is64: true, val: 0 },
                        mir::X64Inst::Jmp(1),
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
            ], X64Features::MACOS) };
        peep::run(&mut mf_peep);
        assert_eq!(check::lost_flags(&mf_peep), None);
        // `b1` must use `CmpImm8 { lhs: r8, imm: 0xFF }` AND inline `b3` with inverted `Jcc(Ne, 1); Jmp(4)`!
        assert!(
            mf_peep.blocks[1].insts.iter().any(|i| matches!(i, mir::X64Inst::CmpImm8 { imm: 0xFF, .. })),
            "zext8 CmpImm(0xFF) must narrow to compact CmpImm8: {:?}",
            mf_peep.blocks[1].insts
        );
        let b1_len = mf_peep.blocks[1].insts.len();
        assert!(
            b1_len >= 2
                && matches!(mf_peep.blocks[1].insts[b1_len - 2], mir::X64Inst::Jcc { cc: mir::X64Cc::Ne, target: 1 })
                && matches!(mf_peep.blocks[1].insts[b1_len - 1], mir::X64Inst::Jmp(4)),
            "inlined backedge trampoline must invert `je exit; jmp hdr` -> `jne hdr; jmp exit`: {:?}",
            mf_peep.blocks[1].insts
        );
        // `b0` must inline `b5` (`xor ebx, ebx`) and fall straight through into `b1` (0 trailing `Jmp`!)
        assert!(
            mf_peep.blocks[5].insts.is_empty()
                && !matches!(mf_peep.blocks[0].insts.last(), Some(mir::X64Inst::Jmp(_))),
            "single-pred setup trampoline b5 must inline into b0 for straight fallthrough into b1: {:?}",
            mf_peep.blocks[0].insts
        );
        // `b2` must collapse 2-Lea into a single `Lea { dst: rbx, mem: Sib { base: rbx, idx: r8, scale: 1, disp: 17 } }`!
        assert!(
            mf_peep.blocks[2].insts.iter().any(|i| matches!(
                i,
                mir::X64Inst::Lea {
                    dst,
                    mem: mir::X64Mem::Sib { scale: 1, disp: 17, .. }
                } if *dst == mir::X64Reg::phys(mir::RBX)
            )) && mf_peep.blocks[2].insts.iter().filter(|i| matches!(i, mir::X64Inst::Lea { .. })).count() == 1,
            "2-Lea with dead intermediate must collapse into single 3-op Lea: {:?}",
            mf_peep.blocks[2].insts
        );
        let c_peep = emit::emit_fn(&mf_peep).expect("emit w120 peep");

        // 2. Verify `isel` `IntBin(Xor/And/Or, Const)` -> `AluImm` + `VecExtract(F32, lane=0)` -> zero redundant `movaps`!
        let mut f_ops = SsaFn::new(1, "w120_ops".into());
        let ob = f_ops.new_block();
        let pv = f_ops.new_val(Ty::Ptr);
        let [x, c55, xored] = new_vals(&mut f_ops, Ty::I64);
        let v = f_ops.new_val(Ty::V128);
        let [l0, l1, fsum] = new_vals(&mut f_ops, Ty::F32);
        let [isum, res] = new_vals(&mut f_ops, Ty::I64);
        f_ops.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pv), (AbiReg::Gpr(1), Ty::I64, x)];
        f_ops.blocks[ob.index()].insts = vec![
            Inst::Param { dst: pv, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c55, ty: Ty::I64, val: 0x55 },
            Inst::IntBin { dst: xored, ty: Ty::I64, op: IntBinOp::Xor, lhs: x, rhs: c55 },
            Inst::VecLoad { dst: v, ptr: pv, off: 0 },
            Inst::VecExtract { dst: l0, elem: VecElem::F32, dst_ty: Ty::F32, vec: v, lane: 0 },
            Inst::VecExtract { dst: l1, elem: VecElem::F32, dst_ty: Ty::F32, vec: v, lane: 1 },
            Inst::FltBin { dst: fsum, ty: Ty::F32, op: FltBinOp::FAdd, lhs: l0, rhs: l1 },
            Inst::FltToInt { dst: isum, src_ty: Ty::F32, dst_ty: Ty::I64, signed: true, src: fsum },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: xored, rhs: isum },
        ];
        f_ops.blocks[ob.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        let mut mf_ops = isel::select_fn(&f_ops, &X64Target::MACOS).expect("isel w120_ops");
        assert!(regalloc::allocate(&mut mf_ops));
        peep::run(&mut mf_ops);
        assert!(
            mf_ops.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::AluImm { op: mir::X64AluOp::Xor, imm: 0x55, .. })),
            "IntBin(Xor, Const(0x55)) must fold straight into AluImm(Xor, 0x55): {:?}",
            mf_ops.blocks[0].insts
        );
        assert!(
            !mf_ops.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::VecExtract { elem: VecElem::F32, lane: 0, .. })),
            "VecExtract(F32, lane=0) must lower to coalescable Mov instead of VecExtract: {:?}",
            mf_ops.blocks[0].insts
        );
        let c_ops = emit::emit_fn(&mf_ops).expect("emit w120_ops");

        // 3. Execute BOTH live on Rosetta 2!
        //    - `w120_peep(2, &0xFFu8)` -> 2 iterations of hit (+5 each) = 10!
        //    - `w120_peep(2, &3u8)` -> 2 iterations of miss (+(3+17)=20 each) = 40!
        //    - `w120_ops(&[4.0f32, 6.0f32, 0.0, 0.0], 0x50)` -> (0x50 ^ 0x55 = 5) + (4 + 6 = 10) = 15!
        //    Total exit code: 10 + 40 + 15 = 65!
        let mut f_main = SsaFn::new(0, "main".into());
        let mb = f_main.new_block();
        let sb_hit = f_main.new_slot(8, 8, 0);
        let sb_miss = f_main.new_slot(8, 8, 8);
        let svec = f_main.new_slot(16, 16, 16);
        let [phit, pmiss, pvec] = new_vals(&mut f_main, Ty::Ptr);
        let [kff, k3] = new_vals(&mut f_main, Ty::I8);
        let [k2, k50] = new_vals(&mut f_main, Ty::I64);
        let [f4, f6] = new_vals(&mut f_main, Ty::F32);
        let [r1, r2, r3, t1, tot] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[mb.index()].insts = vec![
            Inst::StackAddr { dst: phit, slot: sb_hit, off: 0 },
            Inst::StackAddr { dst: pmiss, slot: sb_miss, off: 0 },
            Inst::StackAddr { dst: pvec, slot: svec, off: 0 },
            Inst::Const { dst: kff, ty: Ty::I8, val: 0xFF },
            Inst::Const { dst: k3, ty: Ty::I8, val: 3 },
            Inst::Store { ty: Ty::I8, ptr: phit, off: 0, val: kff },
            Inst::Store { ty: Ty::I8, ptr: pmiss, off: 0, val: k3 },
            Inst::Const { dst: f4, ty: Ty::F32, val: 4.0f32.to_bits() as u64 },
            Inst::Const { dst: f6, ty: Ty::F32, val: 6.0f32.to_bits() as u64 },
            Inst::Store { ty: Ty::F32, ptr: pvec, off: 0, val: f4 },
            Inst::Store { ty: Ty::F32, ptr: pvec, off: 4, val: f6 },
            Inst::Const { dst: k2, ty: Ty::I64, val: 2 },
            Inst::Const { dst: k50, ty: Ty::I64, val: 0x50 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, k2), (AbiReg::Gpr(1), Ty::Ptr, phit)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, k2), (AbiReg::Gpr(1), Ty::Ptr, pmiss)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pvec), (AbiReg::Gpr(1), Ty::I64, k50)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
            Inst::IntBin { dst: tot, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: r3 },
        ];
        f_main.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, tot)]);
        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile main w120");

        if let Some(code) = run_rosetta_code("w120_x64", &["_main", "_w120_peep", "_w120_ops"], vec![Some(c_main), Some(into_native_fn(c_peep)), Some(into_native_fn(c_ops))]) {
            assert_eq!(code, 65, "Rosetta 2 Wave 120 (CmpImm8 + hit backedge inversion + setup inline + 2-Lea + VecExtract0 + const Alu) failed: {code}");
        }
    }

    /// Wave 120 (`FTLC #7`): Native `x86-64-v3` (`X64Features::V3`) codegen:
    /// - BMI2 `mulx` (flagless unsigned 64×64->128 multiply, zero `RAX`/RFLAGS clobber)
    /// - BMI2 `bzhi` (`x & ((1 << (n & 63)) - 1)` in 1 VEX instruction, zero `RCX` clobber)
    /// - AVX 3-operand non-destructive VEX encoding (`vaddsd`, `vpaddd`, `vpblendvb`, `vpshufb`) with ZERO `movaps`
    /// - FMA3 `vfmadd231ss/sd/ps/pd` exact Intel SDM VEX encodings
    /// - Strictly gated OFF on Rosetta 2 `X64Target::MACOS` (0 `0xC4`/`0xC5` VEX prefixes!).
    #[test]
    fn wave120_v3_mulx_bzhi_avx3op_fma_exact_encodings() {
        use crate::ir::FltBinOp;
        let t_v3 = X64Target { features: X64Features::V3, ..X64Target::LINUX };

        // 1. BMI2 `mulx` (`MulHU`) + `bzhi` (`x & ((1 << (n & 63)) - 1)`) + AVX 3-op `vaddsd` (preserving both inputs).
        let mut f = SsaFn::new(0, "v3_kernel".into());
        let b0 = f.new_block();
        let [x, y, n] = new_vals(&mut f, Ty::I64);
        let [fa, fb] = new_vals(&mut f, Ty::F64);
        let [hi, c63, nm, c1, sh, msk, bz, sum] = new_vals(&mut f, Ty::I64);
        let [fs1, fs2] = new_vals(&mut f, Ty::F64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, x),
            (AbiReg::Gpr(1), Ty::I64, y),
            (AbiReg::Gpr(2), Ty::I64, n),
            (AbiReg::Fpr(0), Ty::F64, fa),
            (AbiReg::Fpr(1), Ty::F64, fb),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: fa, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            Inst::Param { dst: fb, ty: Ty::F64, reg: AbiReg::Fpr(1) },
            Inst::IntBin { dst: hi, ty: Ty::I64, op: IntBinOp::MulHU, lhs: x, rhs: y },
            Inst::Const { dst: c63, ty: Ty::I64, val: 63 },
            Inst::IntBin { dst: nm, ty: Ty::I64, op: IntBinOp::And, lhs: n, rhs: c63 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::IntBin { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: c1, rhs: nm },
            Inst::IntBin { dst: msk, ty: Ty::I64, op: IntBinOp::Sub, lhs: sh, rhs: c1 },
            Inst::IntBin { dst: bz, ty: Ty::I64, op: IntBinOp::And, lhs: hi, rhs: msk },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: bz, rhs: x },
            Inst::FltBin { dst: fs1, ty: Ty::F64, op: FltBinOp::FAdd, lhs: fa, rhs: fb },
            Inst::FltBin { dst: fs2, ty: Ty::F64, op: FltBinOp::FSub, lhs: fa, rhs: fb },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![
            (AbiReg::Gpr(0), Ty::I64, sum),
            (AbiReg::Fpr(0), Ty::F64, fs1),
            (AbiReg::Fpr(1), Ty::F64, fs2),
        ]);

        let mut mf_v3 = isel::select_fn(&f, &t_v3).expect("isel v3");
        assert!(regalloc::allocate(&mut mf_v3));
        peep::run(&mut mf_v3);
        assert!(check::undefined_read(&mf_v3).is_none());
        assert!(check::lost_flags(&mf_v3).is_none());
        assert!(
            mf_v3.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, mir::X64Inst::Mulx { .. })),
            "expected BMI2 Mulx under x86-64-v3"
        );
        assert!(
            mf_v3.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, mir::X64Inst::Bzhi { .. })),
            "expected BMI2 Bzhi under x86-64-v3"
        );
        let c_v3 = emit::emit_fn(&mf_v3).expect("emit v3");
        // Verify VEX `mulx` (`C4 .. F6`) and `bzhi` (`C4 .. F5`) and 2-byte VEX `vaddsd`/`vsubsd` (`C5 .. 58/5C`).
        assert!(c_v3.bytes.windows(4).any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 2 && w[3] == 0xF6), "missing mulx encoding");
        assert!(c_v3.bytes.windows(4).any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 2 && w[3] == 0xF5), "missing bzhi encoding");
        assert!(c_v3.bytes.windows(3).any(|w| w[0] == 0xC5 && (w[1] & 3) == 3 && w[2] == 0x58), "missing 3-op vaddsd");
        assert!(c_v3.bytes.windows(3).any(|w| w[0] == 0xC5 && (w[1] & 3) == 3 && w[2] == 0x5C), "missing 3-op vsubsd");
        // Verify ZERO VEX prefixes on Rosetta 2 MACOS baseline!
        let c_mac = compile_fn(&f, &X64Target::MACOS).expect("compile macos");
        assert!(
            !c_mac.bytes.iter().any(|&b| b == 0xC4 || b == 0xC5),
            "Rosetta 2 MACOS baseline must NEVER emit VEX bytes: {:02x?}",
            c_mac.bytes
        );

        // 2. Verify FMA3 `vfmadd231{ss,sd,ps,pd}` exact Intel SDM bytes (`C4 E2 {79|F9} {B9|B8} C2` for xmm0, xmm0, xmm2).
        let x0 = mir::X64Reg::phys(0);
        let x1 = mir::X64Reg::phys(1);
        let x2 = mir::X64Reg::phys(2);
        let mf_fma = mir::X64Func::test_new(0, vec![mir::X64Block::test_new(vec![
                    mir::X64Inst::Fma { dst: x0, is64: false, packed: false, acc: x0, a: x1, b: x2 }, // vfmadd231ss xmm0, xmm1, xmm2 -> C4 E2 71 B9 C2
                    mir::X64Inst::Fma { dst: x0, is64: true, packed: false, acc: x0, a: x1, b: x2 },  // vfmadd231sd xmm0, xmm1, xmm2 -> C4 E2 F1 B9 C2
                    mir::X64Inst::Fma { dst: x0, is64: false, packed: true, acc: x0, a: x1, b: x2 },  // vfmadd231ps xmm0, xmm1, xmm2 -> C4 E2 71 B8 C2
                    mir::X64Inst::Fma { dst: x0, is64: true, packed: true, acc: x0, a: x1, b: x2 },   // vfmadd231pd xmm0, xmm1, xmm2 -> C4 E2 F1 B8 C2
                    mir::X64Inst::Ret { ret_gpr_mask: 0, ret_xmm_mask: 1 },
                ])], X64Features::V3);
        let c_fma = emit::emit_fn(&mf_fma).expect("emit fma");
        assert_eq!(
            c_fma.bytes,
            vec![
                0xC4, 0xE2, 0x71, 0xB9, 0xC2, // vfmadd231ss xmm0, xmm1, xmm2
                0xC4, 0xE2, 0xF1, 0xB9, 0xC2, // vfmadd231sd xmm0, xmm1, xmm2
                0xC4, 0xE2, 0x71, 0xB8, 0xC2, // vfmadd231ps xmm0, xmm1, xmm2
                0xC4, 0xE2, 0xF1, 0xB8, 0xC2, // vfmadd231pd xmm0, xmm1, xmm2
                0xC3,                         // ret
            ]
        );
    }

    /// Wave 120 (`FTLC #5`): Closed-world 48B 6-GPR multi-word struct return (`AbiReg::Gpr(0..=5)` ->
    /// `RAX, RDX, RCX, RSI, RDI, R8`), verified end-to-end LIVE under Rosetta 2!
    #[test]
    fn wave120_multi_word_struct_ret_6_gprs_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget};

        // Callee (func 1): given `x` in `rdi`, returns 6 words `(x+1, x+2, x+3, x+4, x+5, x+6)` in `Gpr(0..=5)`.
        let mut f_cal = SsaFn::new(1, "_w120_ret6".into());
        let cb = f_cal.new_block();
        let x = f_cal.new_val(Ty::I64);
        f_cal.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        let mut insts = vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        let mut rets = Vec::new();
        for k in 0..6u8 {
            let [ck, wk] = new_vals(&mut f_cal, Ty::I64);
            insts.push(Inst::Const { dst: ck, ty: Ty::I64, val: (k as u64) + 1 });
            insts.push(Inst::IntBin { dst: wk, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: ck });
            rets.push((AbiReg::Gpr(k), Ty::I64, wk));
        }
        f_cal.blocks[cb.index()].insts = insts;
        f_cal.blocks[cb.index()].term = Terminator::Ret(rets);
        let c_cal = compile_fn(&f_cal, &X64Target::MACOS).expect("compile 6-word callee");

        // Caller (`_main`, func 0): calls `_w120_ret6(10)` -> `(11, 12, 13, 14, 15, 16)`,
        // returns `11*1 + 12*2 + 13*3 + 14*4 + 15*5 + 16*6 = 11 + 24 + 39 + 56 + 75 + 96 = 301` (`301 & 0xFF = 45`).
        let mut f_main = SsaFn::new(0, "_main".into());
        let mb = f_main.new_block();
        let arg10 = f_main.new_val(Ty::I64);
        let mut rvals = Vec::new();
        let mut call_rets = Vec::new();
        for k in 0..6u8 {
            let rv = f_main.new_val(Ty::I64);
            rvals.push(rv);
            call_rets.push((AbiReg::Gpr(k), Ty::I64, rv));
        }
        let mut minst = vec![
            Inst::Const { dst: arg10, ty: Ty::I64, val: 10 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, arg10)],
                rets: call_rets,
                lpad: None,
                lpad_catch: false,
            })),
        ];
        let mut acc = f_main.new_val(Ty::I64);
        minst.push(Inst::Const { dst: acc, ty: Ty::I64, val: 0 });
        for (k, &rv) in rvals.iter().enumerate() {
            let [coef, prod, nxt] = new_vals(&mut f_main, Ty::I64);
            minst.push(Inst::Const { dst: coef, ty: Ty::I64, val: (k as u64) + 1 });
            minst.push(Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: rv, rhs: coef });
            minst.push(Inst::IntBin { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: prod });
            acc = nxt;
        }
        f_main.blocks[mb.index()].insts = minst;
        f_main.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile 6-word caller");

        if let Some(code) = run_rosetta_code("w120_ret6", &["_main", "_w120_ret6"], vec![Some(c_main), Some(c_cal)]) {
            assert_eq!(code, 45, "Rosetta 2 6-GPR 48B struct return failed: {code:?}");
        }
    }

    /// Wave 120 fuzz-guard regressions (`#3162`):
    /// 1. `7-x64-O1`: `CmpImm8 + sbb r, r` must NEVER rewrite `sbb r, r` -> `sbb r, s` during copy-prop AND `check::lost_flags` accepts `CmpImm8 -> sbb r, r`.
    /// 2. `7-x64-O3`: Pass 2.6 loop-latch tail duplication duplicating `Jmp(tr)` must recompute `pred_cnt` before Pass 3.5/inlining so `tr` is NOT stolen while still jumped to by the duplicate!
    #[test]
    fn wave120_fuzz_regressions_sbb_copy_prop_and_tail_dup_pred_cnt() {
        let r = mir::X64Reg::phys;
        // 1. `CmpImm8 + sbb edx, edx` with `mov edx, ecx` preceding it.
        let mut mf1 = mir::X64Func::test_new(0, vec![mir::X64Block::test_new(vec![
                    mir::X64Inst::Extend { dst: r(mir::RCX), dst_64: false, src_bits: 8, signed: false, src: r(mir::RDI) },
                    mir::X64Inst::Extend { dst: r(mir::RDX), dst_64: false, src_bits: 8, signed: false, src: r(mir::RCX) },
                    mir::X64Inst::CmpImm { is64: false, lhs: r(mir::RDX), imm: 255 },
                    mir::X64Inst::SetCc { dst: r(mir::RDX), cc: mir::X64Cc::B },
                    mir::X64Inst::Unary { dst: r(mir::RDX), is64: false, op: mir::X64UnaryOp::Neg, src: r(mir::RDX) },
                    mir::X64Inst::Mov { dst: r(mir::RAX), src: r(mir::RDX), class: mir::X64RegClass::Gpr },
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ])], X64Features::MACOS);
        peep::run(&mut mf1);
        assert!(check::undefined_read(&mf1).is_none(), "mf1 undefined_read: {:?}", check::undefined_read(&mf1));
        assert!(check::lost_flags(&mf1).is_none(), "mf1 lost_flags: {:?}", check::lost_flags(&mf1));
        for inst in &mf1.blocks[0].insts {
            if let mir::X64Inst::AdcSbb { is_sub: true, lhs, rhs, .. } = *inst {
                assert_eq!(lhs, rhs, "sbb r, r zero-borrow idiom must never be rewritten to sbb r, s");
            }
        }

        // 2. Pass 2.6 duplicates loop latch `b2` (`CmpImm; Jcc(E, 0); Jmp(4)`) into `b1`, giving `b4` (`Mov; Jmp(3)`)
        //    TWO predecessors (`b1` and `b2`); `b4` must NOT be stolen & emptied while `b1` still jumps to `b4`!
        let mut mf2 = mir::X64Func::test_new(1, vec![
                // b0: loop header -> Jcc(E, 2); Jmp(1)
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::CmpImm { is64: true, lhs: r(mir::RDI), imm: 0 },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::E, target: 2 },
                        mir::X64Inst::Jmp(1),
                    ],
                    succs: vec![2, 1],
                    loop_depth: 1,
                    is_cold: false,
                },
                // b1: arm -> Jmp(2) (Pass 2.6 duplicates b2 into b1!)
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::AluImm { dst: r(mir::RSI), is64: true, op: mir::X64AluOp::Add, lhs: r(mir::RSI), imm: 1 },
                        mir::X64Inst::Jmp(2),
                    ],
                    succs: vec![2],
                    loop_depth: 1,
                    is_cold: false,
                },
                // b2: loop latch (`pred_cnt == 2`: b0 and b1!) -> Jcc(Ne, 0); Jmp(4)
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::AluImm { dst: r(mir::RDI), is64: true, op: mir::X64AluOp::Sub, lhs: r(mir::RDI), imm: 1 },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::Ne, target: 0 },
                        mir::X64Inst::Jmp(4),
                    ],
                    succs: vec![0, 4],
                    loop_depth: 1,
                    is_cold: false,
                },
                // b3: exit target (next_bb after b2!)
                mir::X64Block::test_new(vec![mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 }]),
                // b4: setup trampoline -> Mov(rax, rsi); Jmp(3)
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::Mov { dst: r(mir::RAX), src: r(mir::RSI), class: mir::X64RegClass::Gpr },
                        mir::X64Inst::Jmp(3),
                    ],
                    succs: vec![3],
                    loop_depth: 0,
                    is_cold: false,
                },
            ], X64Features::MACOS);
        peep::run(&mut mf2);
        assert!(check::undefined_read(&mf2).is_none(), "mf2 undefined_read: {:?}", check::undefined_read(&mf2));
        assert!(check::lost_flags(&mf2).is_none(), "mf2 lost_flags: {:?}", check::lost_flags(&mf2));
        assert!(emit::emit_fn(&mf2).is_some());
    }

    #[test]
    fn wave121_v3_bmi1_avx_avx2_broadcast_and_linux_cold_split_marker() {
        use crate::ir::{AbiReg, FltUnOp, Inst, IntBinOp, SsaFn, Terminator, Ty, VecElem};

        // 1. BMI1 `blsr` (`x & (x - 1)`), `blsi` (`x & (0 - x)`), `blsmsk` (`x ^ (x - 1)`) via full isel->regalloc->peep->emit!
        let build_bmi = |op: IntBinOp, rhs_is_neg: bool| -> SsaFn {
            let mut f = SsaFn::new(0, "bmi".into());
            let b0 = f.new_block();
            let [v0, v1, v2, v3] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, v0)];
            let mut insts = vec![Inst::Param { dst: v0, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
            if rhs_is_neg {
                insts.push(Inst::Const { dst: v1, ty: Ty::I64, val: 0 });
                insts.push(Inst::IntBin { dst: v2, ty: Ty::I64, op: IntBinOp::Sub, lhs: v1, rhs: v0 });
            } else {
                insts.push(Inst::Const { dst: v1, ty: Ty::I64, val: 1 });
                insts.push(Inst::IntBin { dst: v2, ty: Ty::I64, op: IntBinOp::Sub, lhs: v0, rhs: v1 });
            }
            insts.push(Inst::IntBin { dst: v3, ty: Ty::I64, op, lhs: v0, rhs: v2 });
            f.blocks[b0.index()].insts = insts;
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v3)]);
            f
        };

        let t_v3 = X64Target { features: X64Features::V3, ..X64Target::LINUX };
        let t_mac = X64Target::MACOS;
        let has_vex = |b: &[u8]| b.iter().any(|&x| x == 0xC4 || x == 0xC5);

        for (op, is_neg, modrm_ext, label) in [
            (IntBinOp::And, false, 1u8, "blsr"),
            (IntBinOp::Xor, false, 2u8, "blsmsk"),
            (IntBinOp::And, true, 3u8, "blsi"),
        ] {
            let ssa = build_bmi(op, is_neg);
            let c_v3 = compile_fn_raw(&ssa, &t_v3).expect(label);
            // Must emit `VEX.LZ.0F38.W1 F3 /ext` (`C4 E2 ... F3 (0xC0 | (ext<<3) | rm)`)!
            let found_f3 = c_v3
                .bytes
                .windows(5)
                .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 2 && w[3] == 0xF3 && ((w[4] >> 3) & 7) == modrm_ext);
            assert!(found_f3, "expected BMI1 {label} VEX.0F38 F3 /{modrm_ext}, got {:02X?}", c_v3.bytes);

            let c_mac = compile_fn_raw(&ssa, &t_mac).expect("macos baseline");
            assert!(!has_vex(&c_mac.bytes), "Rosetta 2 MACOS baseline must NEVER emit VEX for {label}: {:02X?}", c_mac.bytes);
        }

        // 2. AVX `vsqrtss`/`vsqrtsd` + AVX2 `vpbroadcastb/w/d/q`, `vbroadcastss`, `vmovddup`!
        let r = mir::X64Reg::phys;
        let mk_v3_fn = |features: X64Features| mir::X64Func {
            func_id: 2,
            blocks: vec![mir::X64Block::test_new(vec![
                    mir::X64Inst::FltUn { dst: r(2), is64: true, op: FltUnOp::FSqrt, src: r(0) },
                    mir::X64Inst::VecSplat { dst: r(3), elem: VecElem::I8, src: r(mir::RDI) },
                    mir::X64Inst::VecSplat { dst: r(4), elem: VecElem::I16, src: r(mir::RDI) },
                    mir::X64Inst::VecSplat { dst: r(5), elem: VecElem::I32, src: r(mir::RDI) },
                    mir::X64Inst::VecSplat { dst: r(6), elem: VecElem::I64, src: r(mir::RDI) },
                    mir::X64Inst::VecSplat { dst: r(7), elem: VecElem::F32, src: r(0) },
                    mir::X64Inst::VecSplat { dst: r(8), elem: VecElem::F64, src: r(0) },
                    mir::X64Inst::Ret { ret_gpr_mask: 0, ret_xmm_mask: 1 << 2 },
                ])],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![],
            slot_offs: vec![],
            frame_bytes: 0,
            local_bytes: 0,
            out_args: 0,
            saved_gpr_mask: 0,
            has_fp: false,
            uses_fp: false,
            has_calls: false,
            frameless: true,
            pinned_entry_gpr_mask: 0,
            features,
        };
        let b_v3 = emit::emit_fn(&mk_v3_fn(X64Features::V3)).expect("v3 emit").bytes;
        let b_mac = emit::emit_fn(&mk_v3_fn(X64Features::MACOS)).expect("mac emit").bytes;
        assert!(!has_vex(&b_mac), "MACOS baseline must emit 0 VEX bytes: {:02X?}", b_mac);
        // Check `vsqrtsd` (2-byte VEX C5 ... 51), `vpbroadcastb/w/d/q` (C4 0F38 78/79/58/59), `vbroadcastss` (C4 0F38 18), `vmovddup` (2-byte VEX C5 ... 12).
        for (mmmmm, opc, name) in [
            (1u8, 0x51u8, "vsqrtsd"),
            (2, 0x78, "vpbroadcastb"),
            (2, 0x79, "vpbroadcastw"),
            (2, 0x58, "vpbroadcastd"),
            (2, 0x59, "vpbroadcastq"),
            (2, 0x18, "vbroadcastss"),
            (1, 0x12, "vmovddup"),
        ] {
            let ok_c4 = b_v3.windows(4).any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == mmmmm && w[3] == opc);
            let ok_c5 = mmmmm == 1 && b_v3.windows(3).any(|w| w[0] == 0xC5 && w[2] == opc);
            assert!(ok_c4 || ok_c5, "missing {name} (VEX m={mmmmm} opc={opc:#04X}) in {:02X?}", b_v3);
        }

        // 3. Linux ELF64 basic-block cold-split marker (`emit_fn_with_cold_split(true)` vs `false`)!
        let mf_split = mir::X64Func::test_new(3, vec![
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::CmpImm { is64: true, lhs: r(mir::RDI), imm: 0 },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::E, target: 1 },
                        mir::X64Inst::Mov { dst: r(mir::RAX), src: r(mir::RDI), class: mir::X64RegClass::Gpr },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::MovImm { dst: r(mir::RAX), is64: true, val: 99 },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: true,
                },
            ], X64Features::LINUX);
        let no_split = emit::emit_fn_with_cold_split(&mf_split, false).expect("no split");
        assert!(
            !no_split.bytes.windows(8).any(|w| w == emit::X64_COLD_SPLIT_NOP),
            "macOS/no-split must emit 0 cold-split markers"
        );
        let with_split = emit::emit_fn_with_cold_split(&mf_split, true).expect("with split");
        let pos = with_split
            .bytes
            .windows(8)
            .position(|w| w == emit::X64_COLD_SPLIT_NOP)
            .expect("Linux cold-split must emit X64_COLD_SPLIT_NOP");
        assert_eq!(&with_split.bytes[pos + 8..pos + 12], &emit::X64_COLD_SPLIT_MAGIC2);
        let cold_start = u32::from_le_bytes(with_split.bytes[pos + 12..pos + 16].try_into().unwrap()) as usize;
        let n_cross = u32::from_le_bytes(with_split.bytes[pos + 16..pos + 20].try_into().unwrap()) as usize;
        assert_eq!(n_cross, 1, "expected exactly 1 hot->cold Jcc rel32 fixup");
        assert_eq!(cold_start, pos + 24);
        let disp_off = u32::from_le_bytes(with_split.bytes[pos + 20..pos + 24].try_into().unwrap()) as usize;
        assert!(disp_off + 4 <= pos, "cross-boundary disp_off must lie in hot prefix");
        let rel = i32::from_le_bytes(with_split.bytes[disp_off..disp_off + 4].try_into().unwrap()) as isize;
        assert_eq!(disp_off as isize + 4 + rel, cold_start as isize, "hot->cold Jcc must target exact cold_start");
    }

    /// Wave 127 P0 regression (`pulldown-cmark-0.13.6` `HtmlWriter::run`, `#3633`):
    /// Force extreme GPR pressure across an 8-arm `Switch` (`JmpTable`) so `idx` is spilled and reloaded into
    /// `SCRATCH_GPR` (`r11`) while ALL 14 allocatable GPRs (including `r10`, `r9`, `rax`, `rcx`, ...) hold live
    /// non-rematerializable values! Execute all 8 arms live on x86_64 Rosetta and verify EVERY live value survives!
    #[test]
    fn wave127_spilled_jmptable_preserves_all_live_gprs_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget};

        let build_switch_fn = || {
            let mut f = SsaFn::new(1, "w127_spilled_jt".into());
            let [b0, b_def] = new_blocks(&mut f);
            let arms: Vec<_> = (0..8).map(|_| f.new_block()).collect();

            let [p_idx, p_seed] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, p_idx), (AbiReg::Gpr(1), Ty::I64, p_seed)];

            // Spill-prone switch index derived early from `p_idx` + 16 independent live values derived from `p_seed`
            // so `free_temp_gpr == 0` AND every allocatable GPR is live across `JmpTable`!
            let sw_idx = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.push(Inst::Param { dst: p_idx, ty: Ty::I64, reg: AbiReg::Gpr(0) });
            f.blocks[b0.index()].insts.push(Inst::Param { dst: p_seed, ty: Ty::I64, reg: AbiReg::Gpr(1) });
            f.blocks[b0.index()].insts.push(Inst::IntBinImm {
                dst: sw_idx,
                ty: Ty::I64,
                op: IntBinOp::And,
                lhs: p_idx,
                imm: 7,
            });

            let mut live = Vec::with_capacity(16);
            let mut prev = p_seed;
            for k in 0..16u64 {
                let v = f.new_val(Ty::I64);
                f.blocks[b0.index()].insts.push(Inst::IntBinImm {
                    dst: v,
                    ty: Ty::I64,
                    op: IntBinOp::Mul,
                    lhs: prev,
                    imm: 3 + 2 * k,
                });
                let v2 = f.new_val(Ty::I64);
                f.blocks[b0.index()].insts.push(Inst::IntBinImm {
                    dst: v2,
                    ty: Ty::I64,
                    op: IntBinOp::Add,
                    lhs: v,
                    imm: 100 + 7 * k,
                });
                live.push(v2);
                prev = v2;
            }
            // Touch all 16 live values twice before the switch so they outrank `sw_idx` in regalloc spill weight!
            for i in 0..16 {
                let u = f.new_val(Ty::I64);
                f.blocks[b0.index()].insts.push(Inst::IntBinImm {
                    dst: u,
                    ty: Ty::I64,
                    op: IntBinOp::Xor,
                    lhs: live[i],
                    imm: (i as u64 + 1) * 13,
                });
                live[i] = u;
            }
            f.blocks[b0.index()].term = Terminator::Switch {
                ty: Ty::I64,
                val: sw_idx,
                cases: (0..8u64).map(|k| (k, arms[k as usize])).collect(),
                default: b_def,
            };

            let zero = f.new_val(Ty::I64);
            f.blocks[b_def.index()].insts.push(Inst::Const { dst: zero, ty: Ty::I64, val: 255 });
            f.blocks[b_def.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, zero)]);

            for (arm_i, &bb) in arms.iter().enumerate() {
                let mut acc = f.new_val(Ty::I64);
                f.blocks[bb.index()].insts.push(Inst::Const { dst: acc, ty: Ty::I64, val: (arm_i as u64) * 11 + 1 });
                for (k, &lv) in live.iter().enumerate() {
                    let next = f.new_val(Ty::I64);
                    f.blocks[bb.index()].insts.push(Inst::IntBin {
                        dst: next,
                        ty: Ty::I64,
                        op: if (k + arm_i) % 2 == 0 { IntBinOp::Add } else { IntBinOp::Xor },
                        lhs: acc,
                        rhs: lv,
                    });
                    acc = next;
                }
                f.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            }
            f
        };

        let f_sw = build_switch_fn();
        // Verify MIR invariants directly before and after peephole!
        let mut mf = isel::select_fn(&f_sw, &X64Target::MACOS).expect("isel w127_spilled_jt");
        assert!(regalloc::allocate(&mut mf), "regalloc w127_spilled_jt");
        assert_eq!(check::dead_after_terminator(&mf), None, "no dead post_restore after JmpTable");
        assert_eq!(check::undefined_read(&mf), None);
        assert_eq!(check::lost_flags(&mf), None);
        assert!(
            mf.blocks.iter().any(|b| matches!(
                b.insts.last(),
                Some(mir::X64Inst::JmpTable { idx, .. }) if *idx == mir::X64Reg::phys(mir::SCRATCH_GPR)
            )),
            "expected spilled JmpTable.idx reloaded into SCRATCH_GPR (r11): {:?}",
            mf.blocks[0].insts
        );
        peep::run(&mut mf);
        assert_eq!(check::dead_after_terminator(&mf), None);
        assert_eq!(check::undefined_read(&mf), None);
        let c_sw = into_native_fn(emit::emit_fn_with_cold_split(&mf, false).expect("emit w127_spilled_jt"));

        // Reference computation matching `build_switch_fn` bit-for-bit.
        let expected_arm = |idx: u64, seed: u64| -> u64 {
            let arm_i = (idx & 7) as usize;
            let mut live = [0u64; 16];
            let mut prev = seed;
            for k in 0..16u64 {
                let v = prev.wrapping_mul(3 + 2 * k).wrapping_add(100 + 7 * k);
                live[k as usize] = v ^ ((k + 1) * 13);
                prev = v;
            }
            let mut acc = (arm_i as u64) * 11 + 1;
            for (k, &lv) in live.iter().enumerate() {
                acc = if (k + arm_i) % 2 == 0 { acc.wrapping_add(lv) } else { acc ^ lv };
            }
            acc
        };


        // Build `_main` calling `_w127_spilled_jt(arm, 17 + arm)` for all 8 arms and checking exact equality!
        let mut f_main = SsaFn::new(0, "_main".into());
        let bm = f_main.new_block();
        let mut ok_acc = f_main.new_val(Ty::I64);
        f_main.blocks[bm.index()].insts.push(Inst::Const { dst: ok_acc, ty: Ty::I64, val: 0 });
        for arm in 0..8u64 {
            let [a0, a1, res, exp, diff, next] = new_vals(&mut f_main, Ty::I64);
            f_main.blocks[bm.index()].insts.push(Inst::Const { dst: a0, ty: Ty::I64, val: arm });
            f_main.blocks[bm.index()].insts.push(Inst::Const { dst: a1, ty: Ty::I64, val: 17 + arm });
            f_main.blocks[bm.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, a0), (AbiReg::Gpr(1), Ty::I64, a1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, res)],
                lpad: None,
                lpad_catch: false,
            })));
            f_main.blocks[bm.index()].insts.push(Inst::Const { dst: exp, ty: Ty::I64, val: expected_arm(arm, 17 + arm) });
            f_main.blocks[bm.index()].insts.push(Inst::IntBin {
                dst: diff,
                ty: Ty::I64,
                op: IntBinOp::Xor,
                lhs: res,
                rhs: exp,
            });
            f_main.blocks[bm.index()].insts.push(Inst::IntBin {
                dst: next,
                ty: Ty::I64,
                op: IntBinOp::Or,
                lhs: ok_acc,
                rhs: diff,
            });
            ok_acc = next;
        }
        // Return `42` iff `ok_acc == 0`, else `1`!
        let [cmp, c42, c1, ret] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[bm.index()].insts.push(Inst::ICmpImm {
            dst: cmp,
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: ok_acc,
            imm: 0,
        });
        f_main.blocks[bm.index()].insts.push(Inst::Const { dst: c42, ty: Ty::I64, val: 42 });
        f_main.blocks[bm.index()].insts.push(Inst::Const { dst: c1, ty: Ty::I64, val: 1 });
        f_main.blocks[bm.index()].insts.push(Inst::Select { dst: ret, ty: Ty::I64, cond: cmp, tval: c42, fval: c1 });
        f_main.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);

        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile main");
        if let Some(code) = run_rosetta_code("w127_spilled_jt", &["_main", "_w127_spilled_jt"], vec![Some(c_main), Some(c_sw)]) {
            assert_eq!(code, 42, "Rosetta 2 spilled JmpTable clobbered a live GPR: {code:?}");
        }
    }

    /// Wave 128 real-world x86_64 SIMD wins (from live Rosetta 2 disassembly of `hashbrown`, `memchr`, `blake3`, `glam`):
    /// 1. `Clz(Rbit(x))` -> hardware `Tzcnt` (eliminates 28-insn SWAR `BitRev` + `Clz`!)
    /// 2. 16-byte SWAR `simd_bitmask` (incl. `CmLtS(v, 0)` stripping) -> hardware SSE2 `pmovmskb` (`0F D7`)!
    /// 3. SWAR 32-bit `paddd` & `pslld`/`psrld` (`blake3::sse41::round`) -> native `VecBin(I32, Add)` & `VecUn(I32, Shl/UShr)`!
    /// 4. `glam` `(w0, w1) <-> V128` pack/unpack -> `movq + pinsrq 1` & `movq / pextrq 1` + `JmpFcc(Gt)` -> `jbe`!
    /// 5. Dead zero-`Imul` + zero-`Add` elimination (`hashbrown` `u128` widening mul)!
    #[test]
    fn wave128_x64_simd_tzcnt_pmovmskb_paddd_shift32_u64pack_and_jmpfcc_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget, FCmpOp, VecBinOp, VecElem, VecUnOp};

        // ---- 1. Build kernel `f_kern(a0, a1, ptr)` exercising ALL 4 isel patterns! ----
        let mut f = SsaFn::new(1, "_w128_kern".into());
        let [b0, b_ok, b_cold] = new_blocks(&mut f);
        let [p0, p1] = new_vals(&mut f, Ty::I64);
        let p_f = f.new_val(Ty::F32);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, p0), (AbiReg::Gpr(1), Ty::I64, p1), (AbiReg::Fpr(0), Ty::F32, p_f)];
        let mut insts = Vec::new();
        insts.push(Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        insts.push(Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) });
        insts.push(Inst::Param { dst: p_f, ty: Ty::F32, reg: AbiReg::Fpr(0) });

        // (a) `Clz(Rbit(p0))` (64-bit) + `Clz(Rbit(p0 as u16))` (16-bit) -> hardware `Tzcnt`!
        let [r64, tz64] = new_vals(&mut f, Ty::I64);
        insts.push(Inst::IntUn { dst: r64, ty: Ty::I64, op: IntUnOp::Rbit, src: p0 });
        insts.push(Inst::IntUn { dst: tz64, ty: Ty::I64, op: IntUnOp::Clz, src: r64 });

        let [t16, r16, tz16] = new_vals(&mut f, Ty::I16);
        let tz16_64 = f.new_val(Ty::I64);
        insts.push(Inst::Trunc { dst: t16, dst_ty: Ty::I16, src_ty: Ty::I64, src: p0 });
        insts.push(Inst::IntUn { dst: r16, ty: Ty::I16, op: IntUnOp::Rbit, src: t16 });
        insts.push(Inst::IntUn { dst: tz16, ty: Ty::I16, op: IntUnOp::Clz, src: r16 });
        insts.push(Inst::ZExt { dst: tz16_64, dst_ty: Ty::I64, src_ty: Ty::I16, src: tz16 });

        // (b) `glam` 4-lane F32 pack from `(p0, p1)` -> `movq + pinsrq 1`!
        let lo0_i = f.new_val(Ty::I32);
        let p0_hi = f.new_val(Ty::I64);
        let [hi0_i, lo1_i] = new_vals(&mut f, Ty::I32);
        let p1_hi = f.new_val(Ty::I64);
        let hi1_i = f.new_val(Ty::I32);
        let [f0, f1, f2, f3] = new_vals(&mut f, Ty::F32);
        let [vp0, vp1, vp2, v_packed] = new_vals(&mut f, Ty::V128);
        insts.push(Inst::Trunc { dst: lo0_i, dst_ty: Ty::I32, src_ty: Ty::I64, src: p0 });
        insts.push(Inst::IntBinImm { dst: p0_hi, ty: Ty::I64, op: IntBinOp::LShr, lhs: p0, imm: 32 });
        insts.push(Inst::Trunc { dst: hi0_i, dst_ty: Ty::I32, src_ty: Ty::I64, src: p0_hi });
        insts.push(Inst::Trunc { dst: lo1_i, dst_ty: Ty::I32, src_ty: Ty::I64, src: p1 });
        insts.push(Inst::IntBinImm { dst: p1_hi, ty: Ty::I64, op: IntBinOp::LShr, lhs: p1, imm: 32 });
        insts.push(Inst::Trunc { dst: hi1_i, dst_ty: Ty::I32, src_ty: Ty::I64, src: p1_hi });
        insts.push(Inst::Bitcast { dst: f0, dst_ty: Ty::F32, src: lo0_i });
        insts.push(Inst::Bitcast { dst: f1, dst_ty: Ty::F32, src: hi0_i });
        insts.push(Inst::Bitcast { dst: f2, dst_ty: Ty::F32, src: lo1_i });
        insts.push(Inst::Bitcast { dst: f3, dst_ty: Ty::F32, src: hi1_i });
        insts.push(Inst::VecSplat { dst: vp0, elem: VecElem::F32, src: f0 });
        insts.push(Inst::VecInsert { dst: vp1, elem: VecElem::F32, vec: vp0, lane: 1, val: f1 });
        insts.push(Inst::VecInsert { dst: vp2, elem: VecElem::F32, vec: vp1, lane: 2, val: f2 });
        insts.push(Inst::VecInsert { dst: v_packed, elem: VecElem::F32, vec: vp2, lane: 3, val: f3 });

        // (c) `blake3` SWAR 32-bit vector add (`v_packed +_u32 v_packed`) + SWAR `rotr32(..., 16)` -> `paddd` + `pslld`/`psrld`!
        let [c7f, c80] = new_vals(&mut f, Ty::I64);
        let [v7f, v80, a_lo, b_lo, sum_lo, xab, hi_c, v_add32] = new_vals(&mut f, Ty::V128);
        insts.push(Inst::Const { dst: c7f, ty: Ty::I64, val: 0x7FFF_FFFF_7FFF_FFFF });
        insts.push(Inst::Const { dst: c80, ty: Ty::I64, val: 0x8000_0000_8000_0000 });
        insts.push(Inst::VecSplat { dst: v7f, elem: VecElem::I64, src: c7f });
        insts.push(Inst::VecSplat { dst: v80, elem: VecElem::I64, src: c80 });
        insts.push(Inst::VecBin { dst: a_lo, elem: VecElem::I64, op: VecBinOp::And, lhs: v_packed, rhs: v7f });
        insts.push(Inst::VecBin { dst: b_lo, elem: VecElem::I64, op: VecBinOp::And, lhs: v_packed, rhs: v7f });
        insts.push(Inst::VecBin { dst: sum_lo, elem: VecElem::I64, op: VecBinOp::Add, lhs: a_lo, rhs: b_lo });
        insts.push(Inst::VecBin { dst: xab, elem: VecElem::I64, op: VecBinOp::Xor, lhs: v_packed, rhs: v_packed });
        insts.push(Inst::VecBin { dst: hi_c, elem: VecElem::I64, op: VecBinOp::And, lhs: xab, rhs: v80 });
        insts.push(Inst::VecBin { dst: v_add32, elem: VecElem::I64, op: VecBinOp::Xor, lhs: sum_lo, rhs: hi_c });

        let [c_hi16, c_lo16] = new_vals(&mut f, Ty::I64);
        let [v_hi16, v_lo16, shl16, shr16, m_shl16, m_shr16, v_rot16] = new_vals(&mut f, Ty::V128);
        insts.push(Inst::Const { dst: c_hi16, ty: Ty::I64, val: 0xFFFF_0000_FFFF_0000 });
        insts.push(Inst::Const { dst: c_lo16, ty: Ty::I64, val: 0x0000_FFFF_0000_FFFF });
        insts.push(Inst::VecSplat { dst: v_hi16, elem: VecElem::I64, src: c_hi16 });
        insts.push(Inst::VecSplat { dst: v_lo16, elem: VecElem::I64, src: c_lo16 });
        insts.push(Inst::VecUn { dst: shl16, elem: VecElem::I64, op: VecUnOp::ShlImm(16), src: v_add32 });
        insts.push(Inst::VecBin { dst: m_shl16, elem: VecElem::I64, op: VecBinOp::And, lhs: shl16, rhs: v_hi16 });
        insts.push(Inst::VecUn { dst: shr16, elem: VecElem::I64, op: VecUnOp::UShrImm(16), src: v_add32 });
        insts.push(Inst::VecBin { dst: m_shr16, elem: VecElem::I64, op: VecBinOp::And, lhs: shr16, rhs: v_lo16 });
        insts.push(Inst::VecBin { dst: v_rot16, elem: VecElem::I64, op: VecBinOp::Or, lhs: m_shl16, rhs: m_shr16 });

        // (d) 16-byte SWAR `simd_bitmask` on `CmLtS(v_rot16, 0)` -> 1-insn `pmovmskb`!
        let cz = f.new_val(Ty::I64);
        let [vz, vneg] = new_vals(&mut f, Ty::V128);
        let [ex0, ex1, c_hi80, c_mag, m0, p0m, b_lo, m1, p1m, b_hi] = new_vals(&mut f, Ty::I64);
        let [b_hi_sh, mm16] = new_vals(&mut f, Ty::I64);
        insts.push(Inst::Const { dst: cz, ty: Ty::I64, val: 0 });
        insts.push(Inst::VecSplat { dst: vz, elem: VecElem::I8, src: cz });
        insts.push(Inst::VecBin { dst: vneg, elem: VecElem::I8, op: VecBinOp::CmLtS, lhs: v_rot16, rhs: vz });
        insts.push(Inst::VecExtract { dst: ex0, dst_ty: Ty::I64, elem: VecElem::I64, vec: vneg, lane: 0 });
        insts.push(Inst::VecExtract { dst: ex1, dst_ty: Ty::I64, elem: VecElem::I64, vec: vneg, lane: 1 });
        insts.push(Inst::Const { dst: c_hi80, ty: Ty::I64, val: 0x8080_8080_8080_8080 });
        insts.push(Inst::Const { dst: c_mag, ty: Ty::I64, val: 0x0002_0408_1020_4081 });
        insts.push(Inst::IntBin { dst: m0, ty: Ty::I64, op: IntBinOp::And, lhs: ex0, rhs: c_hi80 });
        insts.push(Inst::IntBin { dst: p0m, ty: Ty::I64, op: IntBinOp::Mul, lhs: m0, rhs: c_mag });
        insts.push(Inst::IntBinImm { dst: b_lo, ty: Ty::I64, op: IntBinOp::LShr, lhs: p0m, imm: 56 });
        insts.push(Inst::IntBin { dst: m1, ty: Ty::I64, op: IntBinOp::And, lhs: ex1, rhs: c_hi80 });
        insts.push(Inst::IntBin { dst: p1m, ty: Ty::I64, op: IntBinOp::Mul, lhs: m1, rhs: c_mag });
        insts.push(Inst::IntBinImm { dst: b_hi, ty: Ty::I64, op: IntBinOp::LShr, lhs: p1m, imm: 56 });
        insts.push(Inst::IntBinImm { dst: b_hi_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: b_hi, imm: 8 });
        insts.push(Inst::IntBin { dst: mm16, ty: Ty::I64, op: IntBinOp::Or, lhs: b_lo, rhs: b_hi_sh });

        // (e) `glam` 2x32-bit F32 unpack from `v_rot16` lanes 2..3 -> 1-insn `VecExtract(I64, 1)`!
        let [uf2, uf3] = new_vals(&mut f, Ty::F32);
        let [ui2, ui3] = new_vals(&mut f, Ty::I32);
        let [uz2, uz3, uz3_sh, u_hi64] = new_vals(&mut f, Ty::I64);
        insts.push(Inst::VecExtract { dst: uf2, dst_ty: Ty::F32, elem: VecElem::F32, vec: v_rot16, lane: 2 });
        insts.push(Inst::VecExtract { dst: uf3, dst_ty: Ty::F32, elem: VecElem::F32, vec: v_rot16, lane: 3 });
        insts.push(Inst::Bitcast { dst: ui2, dst_ty: Ty::I32, src: uf2 });
        insts.push(Inst::Bitcast { dst: ui3, dst_ty: Ty::I32, src: uf3 });
        insts.push(Inst::ZExt { dst: uz2, dst_ty: Ty::I64, src_ty: Ty::I32, src: ui2 });
        insts.push(Inst::ZExt { dst: uz3, dst_ty: Ty::I64, src_ty: Ty::I32, src: ui3 });
        insts.push(Inst::IntBinImm { dst: uz3_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: uz3, imm: 32 });
        insts.push(Inst::IntBin { dst: u_hi64, ty: Ty::I64, op: IntBinOp::Or, lhs: uz2, rhs: uz3_sh });

        // (f) `JmpFcc(Gt)` with cold else -> inverted to single `jbe b_cold`!
        let f_zero = f.new_val(Ty::F32);
        let f_cmp = f.new_val(Ty::I8);
        insts.push(Inst::Const { dst: f_zero, ty: Ty::F32, val: 0 });
        insts.push(Inst::FCmp { dst: f_cmp, ty: Ty::F32, op: FCmpOp::Gt, lhs: p_f, rhs: f_zero });
        f.blocks[b0.index()].insts = insts;
        f.blocks[b0.index()].term = Terminator::BrIf { cond: f_cmp, then_bb: b_ok, else_bb: b_cold };

        // b_ok: combine `(tz64 + tz16_64*100 + mm16*10000) ^ u_hi64`
        let [c100, c10k, t_a, t_b, t_c, t_d, t_out] = new_vals(&mut f, Ty::I64);
        f.blocks[b_ok.index()].insts = vec![
            Inst::Const { dst: c100, ty: Ty::I64, val: 100 },
            Inst::Const { dst: c10k, ty: Ty::I64, val: 10000 },
            Inst::IntBin { dst: t_a, ty: Ty::I64, op: IntBinOp::Mul, lhs: tz16_64, rhs: c100 },
            Inst::IntBin { dst: t_b, ty: Ty::I64, op: IntBinOp::Add, lhs: tz64, rhs: t_a },
            Inst::IntBin { dst: t_c, ty: Ty::I64, op: IntBinOp::Mul, lhs: mm16, rhs: c10k },
            Inst::IntBin { dst: t_d, ty: Ty::I64, op: IntBinOp::Add, lhs: t_b, rhs: t_c },
            Inst::IntBin { dst: t_out, ty: Ty::I64, op: IntBinOp::Xor, lhs: t_d, rhs: u_hi64 },
        ];
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, t_out)]);

        // b_cold: >2 insns (so Pass 2.5 tiny-Ret tail-dup doesn't inline it) returning `777` for `p_f <= 0.0` or `NaN`!
        let [c700, c70, c7, s1, c777] = new_vals(&mut f, Ty::I64);
        f.blocks[b_cold.index()].is_cold = true;
        f.blocks[b_cold.index()].insts = vec![
            Inst::Const { dst: c700, ty: Ty::I64, val: 700 },
            Inst::Const { dst: c70, ty: Ty::I64, val: 70 },
            Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: c700, rhs: c70 },
            Inst::IntBin { dst: c777, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: c7 },
        ];
        f.blocks[b_cold.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c777)]);

        let mut mf = isel::select_fn(&f, &X64Target::MACOS).expect("isel w128_kern");
        assert!(regalloc::allocate(&mut mf), "regalloc w128_kern");
        peep::run(&mut mf);
        assert_eq!(check::undefined_read(&mf), None);
        assert_eq!(check::lost_flags(&mf), None);
        assert_eq!(check::dead_after_terminator(&mf), None);

        let all_insts: Vec<&mir::X64Inst> = mf.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        assert!(
            !all_insts.iter().any(|i| matches!(i, mir::X64Inst::Unary { op: mir::X64UnaryOp::BitRev, .. })),
            "Clz(Rbit) must fuse to Tzcnt with ZERO BitRev: {all_insts:?}"
        );
        assert!(
            all_insts.iter().any(|i| matches!(
                i,
                mir::X64Inst::Unary { op: mir::X64UnaryOp::Tzcnt | mir::X64UnaryOp::TzcntNz, .. }
            )),
            "expected hardware Tzcnt in {all_insts:?}"
        );
        assert!(
            all_insts.iter().any(|i| matches!(i, mir::X64Inst::VecAnyTrue { is_mask: true, .. })),
            "SWAR simd_bitmask must fold to hardware pmovmskb (VecAnyTrue is_mask=true): {all_insts:?}"
        );
        assert!(
            all_insts.iter().any(|i| matches!(i, mir::X64Inst::VecBin { elem: VecElem::I32, op: VecBinOp::Add, .. })),
            "SWAR 32-bit add must fold to paddd: {all_insts:?}"
        );
        assert!(
            !all_insts.iter().any(|i| matches!(i, mir::X64Inst::VecBin { elem: VecElem::I64, op: VecBinOp::Add, .. })),
            "SWAR 32-bit add must eliminate paddq: {all_insts:?}"
        );
        assert!(
            all_insts.iter().any(|i| matches!(i, mir::X64Inst::VecRot32Imm { ror_amt: 16, .. })),
            "SWAR 32-bit rotr16 must fold to 2-insn SSE2 VecRot32Imm(16) (pshuflw+pshufhw): {all_insts:?}"
        );
        assert!(
            all_insts.iter().any(|i| matches!(i, mir::X64Inst::VecExtract { elem: VecElem::I64, lane: 1, .. })),
            "glam F32 unpack must fold to VecExtract(I64, lane=1): {all_insts:?}"
        );
        assert!(
            all_insts.iter().any(|i| matches!(i, mir::X64Inst::VecInsert { elem: VecElem::I64, lane: 1, .. })),
            "glam F32 pack must fold to VecInsert(I64, lane=1): {all_insts:?}"
        );
        assert!(
            all_insts.iter().any(|i| matches!(i, mir::X64Inst::Jcc { cc: mir::X64Cc::Be, .. }))
                && !all_insts.iter().any(|i| matches!(i, mir::X64Inst::JmpFcc { .. })),
            "JmpFcc(Gt, next); Jmp(cold) must invert to single Jcc(Be, cold): {all_insts:?}"
        );

        // ---- 2. Verify peep::run dead zero-Imul + zero-Add elimination (`hashbrown` u128 widening mul)! ----
        let r = mir::X64Reg::phys;
        let mut mf_zmul = mir::X64Func::test_new(2, vec![mir::X64Block::test_new(vec![
                    mir::X64Inst::MovImm { dst: r(mir::RCX), is64: false, val: 0 },
                    mir::X64Inst::Imul { dst: r(mir::RSI), is64: true, lhs: r(mir::RSI), rhs: r(mir::RCX) },
                    mir::X64Inst::Alu {
                        dst: r(mir::RAX),
                        is64: true,
                        op: mir::X64AluOp::Add,
                        lhs: r(mir::RAX),
                        rhs: r(mir::RSI),
                    },
                    mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
                ])], X64Features::MACOS);
        peep::run(&mut mf_zmul);
        assert!(
            !mf_zmul.blocks[0].insts.iter().any(|i| matches!(i, mir::X64Inst::Imul { .. } | mir::X64Inst::Alu { .. })),
            "dead zero-Imul + zero-Add must vanish completely: {:?}",
            mf_zmul.blocks[0].insts
        );

        // ---- 3. Live Rosetta 2 execution check across edge cases (incl. 0, bit 31 overflow, NaN, -1.0, +1.0)! ----
        let ref_kern = |a0: u64, a1: u64, fval: f32| -> u64 {
            if !(fval > 0.0) {
                return 777;
            }
            let tz64 = a0.trailing_zeros() as u64;
            let tz16 = (a0 as u16).trailing_zeros() as u64;
            let l = [a0 as u32, (a0 >> 32) as u32, a1 as u32, (a1 >> 32) as u32];
            let mut bytes = [0u8; 16];
            let mut rot = [0u32; 4];
            for k in 0..4 {
                rot[k] = l[k].wrapping_add(l[k]).rotate_right(16);
                bytes[k * 4..k * 4 + 4].copy_from_slice(&rot[k].to_le_bytes());
            }
            let mut mm = 0u64;
            for (i, &b) in bytes.iter().enumerate() {
                if (b & 0x80) != 0 {
                    mm |= 1u64 << i;
                }
            }
            let u_hi64 = (rot[2] as u64) | ((rot[3] as u64) << 32);
            (tz64 + tz16 * 100 + mm * 10000) ^ u_hi64
        };

        let cases: &[(u64, u64, f32)] = &[
            (0, 0x8000_0001_FFFF_FFFF, 1.5),
            (0x8000_0000_0000_0000, 0x7FFF_FFFF_8000_0000, 0.25),
            (0x0000_0001_0000_0080, 0x1234_5678_9ABC_DEF0, 1.0),
            (0xDEAD_BEEF_CAFE_0000, 0x0102_0304_F5F6_F7F8, -0.5),
            (1, 2, f32::NAN),
        ];

        let mut f_main = SsaFn::new(0, "_main".into());
        let bm = f_main.new_block();
        let mut ok_acc = f_main.new_val(Ty::I64);
        f_main.blocks[bm.index()].insts.push(Inst::Const { dst: ok_acc, ty: Ty::I64, val: 0 });
        for &(a0, a1, fv) in cases {
            let [v0, v1] = new_vals(&mut f_main, Ty::I64);
            let vf = f_main.new_val(Ty::F32);
            let [res, exp, diff, nxt] = new_vals(&mut f_main, Ty::I64);
            f_main.blocks[bm.index()].insts.push(Inst::Const { dst: v0, ty: Ty::I64, val: a0 });
            f_main.blocks[bm.index()].insts.push(Inst::Const { dst: v1, ty: Ty::I64, val: a1 });
            f_main.blocks[bm.index()].insts.push(Inst::Const { dst: vf, ty: Ty::F32, val: fv.to_bits() as u64 });
            f_main.blocks[bm.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, v0), (AbiReg::Gpr(1), Ty::I64, v1), (AbiReg::Fpr(0), Ty::F32, vf)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, res)],
                lpad: None,
                lpad_catch: false,
            })));
            f_main.blocks[bm.index()].insts.push(Inst::Const { dst: exp, ty: Ty::I64, val: ref_kern(a0, a1, fv) });
            f_main.blocks[bm.index()].insts.push(Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Xor, lhs: res, rhs: exp });
            f_main.blocks[bm.index()].insts.push(Inst::IntBin { dst: nxt, ty: Ty::I64, op: IntBinOp::Or, lhs: ok_acc, rhs: diff });
            ok_acc = nxt;
        }
        let [cmp, c55, c1, ret] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[bm.index()].insts.push(Inst::ICmpImm { dst: cmp, ty: Ty::I64, op: ICmpOp::Eq, lhs: ok_acc, imm: 0 });
        f_main.blocks[bm.index()].insts.push(Inst::Const { dst: c55, ty: Ty::I64, val: 55 });
        f_main.blocks[bm.index()].insts.push(Inst::Const { dst: c1, ty: Ty::I64, val: 1 });
        f_main.blocks[bm.index()].insts.push(Inst::Select { dst: ret, ty: Ty::I64, cond: cmp, tval: c55, fval: c1 });
        f_main.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);

        let c_kern = into_native_fn(emit::emit_fn_with_cold_split(&mf, false).expect("emit w128_kern"));
        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile w128 main");
        if let Some(code) = run_rosetta_code("w128_simd", &["_main", "_w128_kern"], vec![Some(c_main), Some(c_kern)]) {
            assert_eq!(code, 55, "Rosetta 2 Wave 128 SIMD kernel mismatch: {code:?}");
        }
    }

    /// Wave 128 P0 `#3712` regression (`seed112` `-O2` & `seed116` `-O2/-O3/-O4`):
    /// `simd_dfa` / `vectorize::emit` emit `VecUn(VecElem::I8, UShrImm(4))` (and `ShlImm`/`SShrImm`), which
    /// previously returned `None` from `x64::emit::emit_vec_un` and silently fell back to the pre-inline stencil
    /// body AFTER `inline` + `IPSCCP` specialized callees. Verify pure baseline SSE2 `I8` shifts compile cleanly
    /// (`Some`) and execute bit-exact on Rosetta 2 across all boundary byte values and shift amounts `0, 1, 4, 7, 8`.
    #[test]
    fn wave128_x64_vec_i8_shifts_shl_ushr_sshr_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget, VecElem, VecUnOp};

        let input_bytes: [u8; 16] = [
            0x00, 0x01, 0x0F, 0x10, 0x40, 0x7E, 0x7F, 0x80,
            0x81, 0x93, 0xA5, 0xC0, 0xF0, 0xF5, 0xFE, 0xFF,
        ];
        let in_lo = u64::from_le_bytes(input_bytes[0..8].try_into().unwrap());
        let in_hi = u64::from_le_bytes(input_bytes[8..16].try_into().unwrap());

        let ops: &[VecUnOp] = &[
            VecUnOp::ShlImm(0),
            VecUnOp::ShlImm(1),
            VecUnOp::ShlImm(4),
            VecUnOp::ShlImm(7),
            VecUnOp::ShlImm(8),
            VecUnOp::UShrImm(0),
            VecUnOp::UShrImm(1),
            VecUnOp::UShrImm(4),
            VecUnOp::UShrImm(7),
            VecUnOp::UShrImm(8),
            VecUnOp::SShrImm(0),
            VecUnOp::SShrImm(1),
            VecUnOp::SShrImm(4),
            VecUnOp::SShrImm(7),
            VecUnOp::SShrImm(8),
        ];

        let mut f_kern = SsaFn::new(1, "_w128_i8_shifts".into());
        let b0 = f_kern.new_block();
        let [a0, a1] = new_vals(&mut f_kern, Ty::I64);
        f_kern.params = vec![(AbiReg::Gpr(0), Ty::I64, a0), (AbiReg::Gpr(1), Ty::I64, a1)];
        let [v_lo, v_in] = new_vals(&mut f_kern, Ty::V128);
        let mut acc = f_kern.new_val(Ty::I64);
        let mut insts = vec![
            Inst::Param { dst: a0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::VecSplat { dst: v_lo, elem: VecElem::I64, src: a0 },
            Inst::VecInsert { dst: v_in, elem: VecElem::I64, vec: v_lo, lane: 1, val: a1 },
            Inst::Const { dst: acc, ty: Ty::I64, val: 0 },
        ];
        let mut expected_acc = 0u64;
        for (idx, &op) in ops.iter().enumerate() {
            let shifted = f_kern.new_val(Ty::V128);
            let [lo, hi, k_lo, k_hi, mix1, mix2, mix3, nxt] = new_vals(&mut f_kern, Ty::I64);
            let m_lo = 0x9E37_79B9_7F4A_7C15u64.wrapping_add((idx as u64) * 2 + 1);
            let m_hi = 0xBF58_476D_1CE4_E5B9u64.wrapping_add((idx as u64) * 4 + 3);
            insts.push(Inst::VecUn { dst: shifted, elem: VecElem::I8, op, src: v_in });
            insts.push(Inst::VecExtract { dst: lo, dst_ty: Ty::I64, elem: VecElem::I64, vec: shifted, lane: 0 });
            insts.push(Inst::VecExtract { dst: hi, dst_ty: Ty::I64, elem: VecElem::I64, vec: shifted, lane: 1 });
            insts.push(Inst::Const { dst: k_lo, ty: Ty::I64, val: m_lo });
            insts.push(Inst::Const { dst: k_hi, ty: Ty::I64, val: m_hi });
            insts.push(Inst::IntBin { dst: mix1, ty: Ty::I64, op: IntBinOp::Mul, lhs: lo, rhs: k_lo });
            insts.push(Inst::IntBin { dst: mix2, ty: Ty::I64, op: IntBinOp::Mul, lhs: hi, rhs: k_hi });
            insts.push(Inst::IntBin { dst: mix3, ty: Ty::I64, op: IntBinOp::Xor, lhs: mix1, rhs: mix2 });
            insts.push(Inst::IntBin { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: mix3 });
            acc = nxt;

            let mut out_b = [0u8; 16];
            for (i, &b) in input_bytes.iter().enumerate() {
                out_b[i] = match op {
                    VecUnOp::ShlImm(k) => if k >= 8 { 0 } else { b << k },
                    VecUnOp::UShrImm(k) => if k >= 8 { 0 } else { b >> k },
                    VecUnOp::SShrImm(k) => ((b as i8) >> k.min(7)) as u8,
                    _ => unreachable!(),
                };
            }
            let e_lo = u64::from_le_bytes(out_b[0..8].try_into().unwrap());
            let e_hi = u64::from_le_bytes(out_b[8..16].try_into().unwrap());
            expected_acc = expected_acc.wrapping_add(e_lo.wrapping_mul(m_lo) ^ e_hi.wrapping_mul(m_hi));
        }
        f_kern.blocks[b0.index()].insts = insts;
        f_kern.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        // Must compile cleanly under BOTH baseline SSE2 (`LINUX`) AND SSE4.2 (`MACOS`) with ZERO bailouts!
        let _c_linux = compile_fn(&f_kern, &X64Target::LINUX).expect("VecUn(I8, shifts) must compile on baseline SSE2");
        let c_kern = compile_fn(&f_kern, &X64Target::MACOS).expect("VecUn(I8, shifts) must compile on MACOS");

        let mut f_main = SsaFn::new(0, "_main".into());
        let bm = f_main.new_block();
        let [v0, v1, res, exp, eq, c66, c1, ret] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[bm.index()].insts = vec![
            Inst::Const { dst: v0, ty: Ty::I64, val: in_lo },
            Inst::Const { dst: v1, ty: Ty::I64, val: in_hi },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, v0), (AbiReg::Gpr(1), Ty::I64, v1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, res)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: exp, ty: Ty::I64, val: expected_acc },
            Inst::ICmp { dst: eq, ty: Ty::I64, op: ICmpOp::Eq, lhs: res, rhs: exp },
            Inst::Const { dst: c66, ty: Ty::I64, val: 66 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: eq, tval: c66, fval: c1 },
        ];
        f_main.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);

        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile main");
        if let Some(code) = run_rosetta_code("w128_i8_shifts", &["_main", "_w128_i8_shifts"], vec![Some(c_main), Some(c_kern)]) {
            assert_eq!(code, 66, "Rosetta 2 VecUn(I8, Shl/UShr/SShr) mismatch: {code:?}");
        }
    }

    /// Wave 129 x86_64 SIMD structural wins (`blake3` + `memchr` + `bstr` + `base64-simd` `#3736`):
    /// 1. Cross-block `Copy`-wrapped SWAR `paddd` & `pslld`/`psrld` + `rotr16 -> VecRot32Imm16` (zero dead mask XMMs!).
    /// 2. `IntBinImm`-based 16-byte SWAR `simd_bitmask` (`memchr`/`bstr`) -> `pmovmskb` (`VecAnyTrue { is_mask: true }`).
    /// 3. Low-64-bit `VecSplat(I64, Load(I64))` -> direct `Load(F64, mem)` (`movsd`, zero `punpcklqdq`!).
    /// 4. `VecTbl(tbl, idx & 0x8F..8F)` strips `And` + `VecConst(<16 | >=128)` -> 1-insn `VecTbl { idx_lt16: true }` (`pshufb`)!
    #[test]
    fn wave129_x64_simd_rot16_copy_swar_movemask_lo64_load_and_vectbl_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget, VecBinOp, VecElem, VecUnOp};

        // Kernel: `fn(ptr: *const u64, needle: u64, tbl_lo: u64, tbl_hi: u64) -> u64`
        // Tests: lo64 Load->movsd + IntBinImm SWAR movemask + Copy-wrapped cross-block SWAR add32/shl7/rotr16 + VecTbl(0x8F strip & VecConst)!
        let mut f = SsaFn::new(1, "_w129_simd".into());
        let [b0, b1] = new_blocks(&mut f);
        let p_ptr = f.new_val(Ty::Ptr);
        let [p_ndl, p_tlo, p_thi] = new_vals(&mut f, Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_ptr),
            (AbiReg::Gpr(1), Ty::I64, p_ndl),
            (AbiReg::Gpr(2), Ty::I64, p_tlo),
            (AbiReg::Gpr(3), Ty::I64, p_thi),
        ];

        // bb0: define SWAR constants (must become 100% dead via cross-block fusion!) & jump to bb1
        let [c_m7f, c_m80, c_m7s, c_m16l, c_m16h, v_ndl] = new_vals(&mut f, Ty::V128);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_ndl, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_tlo, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: p_thi, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::VecConst { dst: c_m7f, lo: 0x7FFF_FFFF_7FFF_FFFF, hi: 0x7FFF_FFFF_7FFF_FFFF },
            Inst::VecConst { dst: c_m80, lo: 0x8000_0000_8000_0000, hi: 0x8000_0000_8000_0000 },
            Inst::VecConst { dst: c_m7s, lo: 0xFFFF_FF80_FFFF_FF80, hi: 0xFFFF_FF80_FFFF_FF80 },
            Inst::VecConst { dst: c_m16l, lo: 0x0000_FFFF_0000_FFFF, hi: 0x0000_FFFF_0000_FFFF },
            Inst::VecConst { dst: c_m16h, lo: 0xFFFF_0000_FFFF_0000, hi: 0xFFFF_0000_FFFF_0000 },
            Inst::VecSplat { dst: v_ndl, elem: VecElem::I64, src: p_ndl },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b1);

        // bb1:
        // (a) memchr-style lo64 load + pcmpeqb + IntBinImm SWAR movemask!
        let [ld0, ld1] = new_vals(&mut f, Ty::I64);
        let [sp0, sp1, eq0, eq1] = new_vals(&mut f, Ty::V128);
        let [ex0, ex1, msb0, mul0, sh0, msb1, mul1, sh1, sh1_8, mm16] = new_vals(&mut f, Ty::I64);
        // (b) blake3-style Copy-wrapped SWAR add32 + shl7 + rotr16!
        let [v_a, v_b, cp_m7f, cp_m80, a_lo, b_lo, sum_lo, x_ab, hi_ab, v_add32] = new_vals(&mut f, Ty::V128);
        let [cp_m16h, cp_m16l, s16l, s16lm, s16r, s16rm, v_rot16, cp_m7s, s7, v_shl7] = new_vals(&mut f, Ty::V128);
        // (c) base64-simd VecTbl: 0x8F mask strip + direct VecConst(<16 | >=128)!
        let [c_m8f, v_idx8f, v_tbl_lo, v_tbl, v_shuf1, c_idx_const, v_shuf2] = new_vals(&mut f, Ty::V128);
        let [r_lo, r_hi, r_s7, tmp1, tmp2, res] = new_vals(&mut f, Ty::I64);

        f.blocks[b1.index()].insts = vec![
            Inst::Load { dst: ld0, ty: Ty::I64, ptr: p_ptr, off: 0 },
            Inst::Load { dst: ld1, ty: Ty::I64, ptr: p_ptr, off: 8 },
            Inst::VecSplat { dst: sp0, elem: VecElem::I64, src: ld0 },
            Inst::VecSplat { dst: sp1, elem: VecElem::I64, src: ld1 },
            Inst::VecBin { dst: eq0, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: sp0, rhs: v_ndl },
            Inst::VecBin { dst: eq1, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: sp1, rhs: v_ndl },
            Inst::VecExtract { dst: ex0, dst_ty: Ty::I64, elem: VecElem::I64, vec: eq0, lane: 0 },
            Inst::VecExtract { dst: ex1, dst_ty: Ty::I64, elem: VecElem::I64, vec: eq1, lane: 0 },
            Inst::IntBinImm { dst: msb0, ty: Ty::I64, op: IntBinOp::And, lhs: ex0, imm: 0x8080_8080_8080_8080 },
            Inst::IntBinImm { dst: mul0, ty: Ty::I64, op: IntBinOp::Mul, lhs: msb0, imm: 0x0002_0408_1020_4081 },
            Inst::IntBinImm { dst: sh0, ty: Ty::I64, op: IntBinOp::LShr, lhs: mul0, imm: 56 },
            Inst::IntBinImm { dst: msb1, ty: Ty::I64, op: IntBinOp::And, lhs: ex1, imm: 0x8080_8080_8080_8080 },
            Inst::IntBinImm { dst: mul1, ty: Ty::I64, op: IntBinOp::Mul, lhs: msb1, imm: 0x0002_0408_1020_4081 },
            Inst::IntBinImm { dst: sh1, ty: Ty::I64, op: IntBinOp::LShr, lhs: mul1, imm: 56 },
            Inst::IntBinImm { dst: sh1_8, ty: Ty::I64, op: IntBinOp::Shl, lhs: sh1, imm: 8 },
            Inst::IntBin { dst: mm16, ty: Ty::I64, op: IntBinOp::Or, lhs: sh0, rhs: sh1_8 },
            // SWAR add32 + rotr16 + shl7 through Copy!
            Inst::VecLoad { dst: v_a, ptr: p_ptr, off: 0 },
            Inst::VecLoad { dst: v_b, ptr: p_ptr, off: 16 },
            Inst::Copy { dst: cp_m7f, ty: Ty::V128, src: c_m7f },
            Inst::Copy { dst: cp_m80, ty: Ty::V128, src: c_m80 },
            Inst::VecBin { dst: a_lo, elem: VecElem::I64, op: VecBinOp::And, lhs: v_a, rhs: cp_m7f },
            Inst::VecBin { dst: b_lo, elem: VecElem::I64, op: VecBinOp::And, lhs: v_b, rhs: cp_m7f },
            Inst::VecBin { dst: sum_lo, elem: VecElem::I64, op: VecBinOp::Add, lhs: a_lo, rhs: b_lo },
            Inst::VecBin { dst: x_ab, elem: VecElem::I64, op: VecBinOp::Xor, lhs: v_a, rhs: v_b },
            Inst::VecBin { dst: hi_ab, elem: VecElem::I64, op: VecBinOp::And, lhs: x_ab, rhs: cp_m80 },
            Inst::VecBin { dst: v_add32, elem: VecElem::I64, op: VecBinOp::Xor, lhs: sum_lo, rhs: hi_ab },
            Inst::Copy { dst: cp_m16h, ty: Ty::V128, src: c_m16h },
            Inst::Copy { dst: cp_m16l, ty: Ty::V128, src: c_m16l },
            Inst::VecUn { dst: s16l, elem: VecElem::I64, op: VecUnOp::ShlImm(16), src: v_add32 },
            Inst::VecBin { dst: s16lm, elem: VecElem::I64, op: VecBinOp::And, lhs: s16l, rhs: cp_m16h },
            Inst::VecUn { dst: s16r, elem: VecElem::I64, op: VecUnOp::UShrImm(16), src: v_add32 },
            Inst::VecBin { dst: s16rm, elem: VecElem::I64, op: VecBinOp::And, lhs: s16r, rhs: cp_m16l },
            Inst::VecBin { dst: v_rot16, elem: VecElem::I64, op: VecBinOp::Or, lhs: s16lm, rhs: s16rm },
            Inst::Copy { dst: cp_m7s, ty: Ty::V128, src: c_m7s },
            Inst::VecUn { dst: s7, elem: VecElem::I64, op: VecUnOp::ShlImm(7), src: v_rot16 },
            Inst::VecBin { dst: v_shl7, elem: VecElem::I64, op: VecBinOp::And, lhs: s7, rhs: cp_m7s },
            // VecTbl 0x8F strip + VecConst(<16 | >=128)
            Inst::VecConst { dst: c_m8f, lo: 0x8F8F_8F8F_8F8F_8F8F, hi: 0x8F8F_8F8F_8F8F_8F8F },
            Inst::VecBin { dst: v_idx8f, elem: VecElem::I8, op: VecBinOp::And, lhs: v_rot16, rhs: c_m8f },
            Inst::VecSplat { dst: v_tbl_lo, elem: VecElem::I64, src: p_tlo },
            Inst::VecInsert { dst: v_tbl, elem: VecElem::I64, vec: v_tbl_lo, lane: 1, val: p_thi },
            Inst::VecTbl { dst: v_shuf1, table: v_tbl, idx: v_idx8f },
            Inst::VecConst { dst: c_idx_const, lo: 0x800F_0E0D_0302_0100, hi: 0xFF00_0405_8106_0708 },
            Inst::VecTbl { dst: v_shuf2, table: v_shuf1, idx: c_idx_const },
            Inst::VecExtract { dst: r_lo, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_shuf2, lane: 0 },
            Inst::VecExtract { dst: r_hi, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_shuf2, lane: 1 },
            Inst::VecExtract { dst: r_s7, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_shl7, lane: 0 },
            Inst::IntBin { dst: tmp1, ty: Ty::I64, op: IntBinOp::Xor, lhs: r_lo, rhs: r_hi },
            Inst::IntBin { dst: tmp2, ty: Ty::I64, op: IntBinOp::Xor, lhs: tmp1, rhs: r_s7 },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: tmp2, rhs: mm16 },
        ];
        f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);

        let mut mf = isel::select_fn(&f, &X64Target::MACOS).expect("isel w129");
        regalloc::allocate(&mut mf);
        peep::run(&mut mf);
        let all: Vec<&mir::X64Inst> = mf.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        // Verify ALL 5 Wave 129 patterns fired!
        assert!(
            all.iter().any(|i| matches!(i, mir::X64Inst::VecAnyTrue { is_mask: true, .. }))
                && !all.iter().any(|i| matches!(i, mir::X64Inst::Imul { .. } | mir::X64Inst::ImulImm { .. })),
            "IntBinImm SWAR movemask must fold to pmovmskb with zero Imul: {all:?}"
        );
        assert!(
            all.iter().filter(|i| matches!(i, mir::X64Inst::Load { size: mir::X64MemSize::V128, .. })).count() >= 3
                && !all.iter().any(|i| matches!(i, mir::X64Inst::VecUnpackLo64 { .. })),
            "adjacent lo64 VecSplat(I64, Load(I64)) pair must widen to 16B Load(V128) with zero punpcklqdq: {all:?}"
        );
        assert!(
            all.iter().any(|i| matches!(i, mir::X64Inst::VecBin { elem: VecElem::I32, op: VecBinOp::Add, .. }))
                && all.iter().any(|i| matches!(i, mir::X64Inst::VecRot32Imm { ror_amt: 16, .. }))
                && all.iter().any(|i| matches!(i, mir::X64Inst::VecUn { elem: VecElem::I32, op: VecUnOp::ShlImm(7), .. }))
                && !all.iter().any(|i| matches!(i, mir::X64Inst::VecBin { elem: VecElem::I64, op: VecBinOp::Add, .. })),
            "Copy-wrapped SWAR add32/rotr16/shl7 must all fold cleanly: {all:?}"
        );
        assert!(
            all.iter().filter(|i| matches!(i, mir::X64Inst::VecTbl { idx_lt16: true, .. })).count() == 2
                && !all.iter().any(|i| matches!(i, mir::X64Inst::VecTbl { idx_lt16: false, .. })),
            "Both VecTbl(0x8F strip) and VecTbl(VecConst <16|>=128) must emit 1-insn idx_lt16=true pshufb: {all:?}"
        );
        assert!(
            !all.iter().any(|i| matches!(i, mir::X64Inst::MovImm { val: 0x7FFF_FFFF_7FFF_FFFF | 0x8F8F_8F8F_8F8F_8F8F, .. })),
            "Dead cross-block SWAR and 0x8F mask constants must be completely eliminated: {all:?}"
        );

        // Compute reference output and verify bit-exact on Rosetta 2!
        let buf: [u64; 4] = [0x4100_4142_4341_0041, 0x4141_FF00_0041_1234, 0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00];
        let ndl = 0x4141_4141_4141_4141u64;
        let tlo = 0x0706_0504_0302_0100u64 ^ 0xA0A0_A0A0_A0A0_A0A0;
        let thi = 0x0F0E_0D0C_0B0A_0908u64 ^ 0xB0B0_B0B0_B0B0_B0B0;
        let ref_out = {
            let mut b16 = [0u8; 16];
            b16[0..8].copy_from_slice(&buf[0].to_le_bytes());
            b16[8..16].copy_from_slice(&buf[1].to_le_bytes());
            let mut mm = 0u64;
            for (i, &b) in b16.iter().enumerate() {
                if b == 0x41 { mm |= 1u64 << i; }
            }
            let mut rot_b = [0u8; 16];
            let mut s7_lo = [0u8; 8];
            for k in 0..4 {
                let a = u32::from_le_bytes(b16[k*4..k*4+4].try_into().unwrap());
                let bb = if k < 2 { (buf[2] >> (k*32)) as u32 } else { (buf[3] >> ((k-2)*32)) as u32 };
                let r16 = a.wrapping_add(bb).rotate_right(16);
                rot_b[k*4..k*4+4].copy_from_slice(&r16.to_le_bytes());
                if k < 2 {
                    s7_lo[k*4..k*4+4].copy_from_slice(&(r16 << 7).to_le_bytes());
                }
            }
            let mut tbl = [0u8; 16];
            tbl[0..8].copy_from_slice(&tlo.to_le_bytes());
            tbl[8..16].copy_from_slice(&thi.to_le_bytes());
            let mut s1 = [0u8; 16];
            for i in 0..16 {
                let idx = rot_b[i] & 0x8F;
                s1[i] = if idx < 16 { tbl[idx as usize] } else { 0 };
            }
            let mut cidx = [0u8; 16];
            cidx[0..8].copy_from_slice(&0x800F_0E0D_0302_0100u64.to_le_bytes());
            cidx[8..16].copy_from_slice(&0xFF00_0405_8106_0708u64.to_le_bytes());
            let mut s2 = [0u8; 16];
            for i in 0..16 {
                s2[i] = if cidx[i] < 16 { s1[cidx[i] as usize] } else { 0 };
            }
            let r_lo = u64::from_le_bytes(s2[0..8].try_into().unwrap());
            let r_hi = u64::from_le_bytes(s2[8..16].try_into().unwrap());
            let r_s7 = u64::from_le_bytes(s7_lo);
            (r_lo ^ r_hi ^ r_s7).wrapping_add(mm)
        };

        let mut f_main = SsaFn::new(0, "_main".into());
        let bm = f_main.new_block();
        let slot = f_main.new_slot(32, 16, 0);
        let p_buf = f_main.new_val(Ty::Ptr);
        let mut minsts = vec![Inst::StackAddr { dst: p_buf, slot, off: 0 }];
        for (i, &w) in buf.iter().enumerate() {
            let cw = f_main.new_val(Ty::I64);
            minsts.push(Inst::Const { dst: cw, ty: Ty::I64, val: w });
            minsts.push(Inst::Store { ty: Ty::I64, ptr: p_buf, off: (i * 8) as i32, val: cw });
        }
        let [v_ndl_m, v_tlo_m, v_thi_m, v_res, v_exp, v_eq, c77, c1, v_ret] = new_vals(&mut f_main, Ty::I64);
        minsts.extend([
            Inst::Const { dst: v_ndl_m, ty: Ty::I64, val: ndl },
            Inst::Const { dst: v_tlo_m, ty: Ty::I64, val: tlo },
            Inst::Const { dst: v_thi_m, ty: Ty::I64, val: thi },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, p_buf),
                    (AbiReg::Gpr(1), Ty::I64, v_ndl_m),
                    (AbiReg::Gpr(2), Ty::I64, v_tlo_m),
                    (AbiReg::Gpr(3), Ty::I64, v_thi_m),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, v_res)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: v_exp, ty: Ty::I64, val: ref_out },
            Inst::ICmp { dst: v_eq, ty: Ty::I64, op: ICmpOp::Eq, lhs: v_res, rhs: v_exp },
            Inst::Const { dst: c77, ty: Ty::I64, val: 77 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: v_ret, ty: Ty::I64, cond: v_eq, tval: c77, fval: c1 },
        ]);
        f_main.blocks[bm.index()].insts = minsts;
        f_main.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_ret)]);

        let c_kern = into_native_fn(emit::emit_fn_with_cold_split(&mf, false).expect("emit w129"));
        let c_main = compile_fn(&f_main, &X64Target::MACOS).expect("compile main w129");
        if let Some(code) = run_rosetta_code("w129_simd", &["_main", "_w129_simd"], vec![Some(c_main), Some(c_kern)]) {
            assert_eq!(code, 77, "Rosetta 2 Wave 129 SIMD kernel mismatch: {code:?}");
        }
    }

    #[test]
    fn wave130_x64_base64_vecbin_vecrot32_and_memchr_pair16_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget, VecBinOp, VecElem, VecUnOp};

        // 1. Kernel A: exercises all 8 new SSE2/SSSE3 `VecBinOp`s (`SubSatU`, `AddSatU`, `SubSatS`, `AddSatS`,
        //    `AvgU`, `MulHiU`, `MaddUbs`, `MaddWd`) plus `VecRot32Imm(12, 8, 7)` (SWAR + native `I32`)!
        let mut fa = SsaFn::new(1, "_w130_vec".into());
        let ba = fa.new_block();
        let p_in = fa.new_val(Ty::Ptr);
        fa.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_in)];
        let [va, vb, r_subu8, r_addu8, r_subs8, r_adds8, r_avg8, r_mulhi16, r_maddubs, r_maddwd] =
            new_vals(&mut fa, Ty::V128);
        let [r_subu16, r_avg16, acc1, acc2, acc3, acc4, acc5, acc6, acc7, acc8] = new_vals(&mut fa, Ty::V128);
        let [shl20, shr12, rot12, shl24, shr8, rot8, shl25, shr7, rot7, m_hi25, m_lo7, s25m, s7m, fin_v] =
            new_vals(&mut fa, Ty::V128);
        let [lo_out, hi_out, xor_out] = new_vals(&mut fa, Ty::I64);
        fa.blocks[ba.index()].insts = vec![
            Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::VecLoad { dst: va, ptr: p_in, off: 0 },
            Inst::VecLoad { dst: vb, ptr: p_in, off: 16 },
            Inst::VecBin { dst: r_subu8, elem: VecElem::I8, op: VecBinOp::SubSatU, lhs: va, rhs: vb },
            Inst::VecBin { dst: r_addu8, elem: VecElem::I8, op: VecBinOp::AddSatU, lhs: va, rhs: vb },
            Inst::VecBin { dst: r_subs8, elem: VecElem::I8, op: VecBinOp::SubSatS, lhs: va, rhs: vb },
            Inst::VecBin { dst: r_adds8, elem: VecElem::I8, op: VecBinOp::AddSatS, lhs: va, rhs: vb },
            Inst::VecBin { dst: r_avg8, elem: VecElem::I8, op: VecBinOp::AvgU, lhs: va, rhs: vb },
            Inst::VecBin { dst: r_mulhi16, elem: VecElem::I16, op: VecBinOp::MulHiU, lhs: va, rhs: vb },
            Inst::VecBin { dst: r_maddubs, elem: VecElem::I8, op: VecBinOp::MaddUbs, lhs: va, rhs: vb },
            Inst::VecBin { dst: r_maddwd, elem: VecElem::I16, op: VecBinOp::MaddWd, lhs: va, rhs: vb },
            Inst::VecBin { dst: r_subu16, elem: VecElem::I16, op: VecBinOp::SubSatU, lhs: va, rhs: vb },
            Inst::VecBin { dst: r_avg16, elem: VecElem::I16, op: VecBinOp::AvgU, lhs: va, rhs: vb },
            Inst::VecBin { dst: acc1, elem: VecElem::I64, op: VecBinOp::Xor, lhs: r_subu8, rhs: r_addu8 },
            Inst::VecBin { dst: acc2, elem: VecElem::I64, op: VecBinOp::Xor, lhs: acc1, rhs: r_subs8 },
            Inst::VecBin { dst: acc3, elem: VecElem::I64, op: VecBinOp::Xor, lhs: acc2, rhs: r_adds8 },
            Inst::VecBin { dst: acc4, elem: VecElem::I64, op: VecBinOp::Xor, lhs: acc3, rhs: r_avg8 },
            Inst::VecBin { dst: acc5, elem: VecElem::I64, op: VecBinOp::Xor, lhs: acc4, rhs: r_mulhi16 },
            Inst::VecBin { dst: acc6, elem: VecElem::I64, op: VecBinOp::Xor, lhs: acc5, rhs: r_maddubs },
            Inst::VecBin { dst: acc7, elem: VecElem::I64, op: VecBinOp::Xor, lhs: acc6, rhs: r_maddwd },
            Inst::VecBin { dst: acc8, elem: VecElem::I64, op: VecBinOp::Xor, lhs: acc7, rhs: r_subu16 },
            // Native I32 `rotr12` and `rotr8` -> `VecRot32Imm(12)` & `VecRot32Imm(8)`!
            Inst::VecUn { dst: shl20, elem: VecElem::I32, op: VecUnOp::ShlImm(20), src: acc8 },
            Inst::VecUn { dst: shr12, elem: VecElem::I32, op: VecUnOp::UShrImm(12), src: acc8 },
            Inst::VecBin { dst: rot12, elem: VecElem::I32, op: VecBinOp::Or, lhs: shl20, rhs: shr12 },
            Inst::VecUn { dst: shl24, elem: VecElem::I32, op: VecUnOp::ShlImm(24), src: rot12 },
            Inst::VecUn { dst: shr8, elem: VecElem::I32, op: VecUnOp::UShrImm(8), src: rot12 },
            Inst::VecBin { dst: rot8, elem: VecElem::I32, op: VecBinOp::Or, lhs: shl24, rhs: shr8 },
            // SWAR I64 `rotr7` -> `VecRot32Imm(7)`!
            Inst::VecConst {
                dst: m_hi25,
                lo: 0xFE00_0000_FE00_0000,
                hi: 0xFE00_0000_FE00_0000,
            },
            Inst::VecConst {
                dst: m_lo7,
                lo: 0x01FF_FFFF_01FF_FFFF,
                hi: 0x01FF_FFFF_01FF_FFFF,
            },
            Inst::VecUn { dst: shl25, elem: VecElem::I64, op: VecUnOp::ShlImm(25), src: rot8 },
            Inst::VecBin { dst: s25m, elem: VecElem::I64, op: VecBinOp::And, lhs: shl25, rhs: m_hi25 },
            Inst::VecUn { dst: shr7, elem: VecElem::I64, op: VecUnOp::UShrImm(7), src: rot8 },
            Inst::VecBin { dst: s7m, elem: VecElem::I64, op: VecBinOp::And, lhs: shr7, rhs: m_lo7 },
            Inst::VecBin { dst: rot7, elem: VecElem::I64, op: VecBinOp::Or, lhs: s25m, rhs: s7m },
            Inst::VecBin { dst: fin_v, elem: VecElem::I64, op: VecBinOp::Xor, lhs: rot7, rhs: r_avg16 },
            Inst::VecExtract { dst: lo_out, dst_ty: Ty::I64, elem: VecElem::I64, vec: fin_v, lane: 0 },
            Inst::VecExtract { dst: hi_out, dst_ty: Ty::I64, elem: VecElem::I64, vec: fin_v, lane: 1 },
            Inst::IntBin { dst: xor_out, ty: Ty::I64, op: IntBinOp::Xor, lhs: lo_out, rhs: hi_out },
        ];
        fa.blocks[ba.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, xor_out)]);

        let mut mfa = isel::select_fn(&fa, &X64Target::MACOS).expect("isel w130a");
        regalloc::allocate(&mut mfa);
        peep::run(&mut mfa);
        let alla: Vec<&mir::X64Inst> = mfa.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        for want_k in [12u8, 8, 7] {
            assert!(
                alla.iter().any(|i| matches!(i, mir::X64Inst::VecRot32Imm { ror_amt, .. } if *ror_amt == want_k)),
                "expected VecRot32Imm(ror_amt={want_k}): {alla:?}"
            );
        }
        // Also verify AVX 3-op VEX encoding succeeds cleanly for all 8 ops + VecRot32Imm!
        let v3 = X64Target { features: X64Features::V3, ..X64Target::LINUX };
        let _avx_code = compile_fn(&fa, &v3).expect("compile w130a AVX");

        // 2. Kernel B: exact `memchr` 64-byte unrolled loop body (`4 × (Load(p,off), Load(p,off+8))` -> `CmEq` ->
        //    parallel `Or` tree -> `SWAR movemask`) verifying 16B `Load(V128)` + XMM `por` + `pmovmskb` with ZERO `punpcklqdq`!
        let mut fb = SsaFn::new(2, "_w130_memchr".into());
        let bb = fb.new_block();
        let p_ndl = fb.new_val(Ty::Ptr);
        let p_hay = fb.new_val(Ty::Ptr);
        fb.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_ndl), (AbiReg::Gpr(1), Ty::Ptr, p_hay)];
        let mut binsts = vec![
            Inst::Param { dst: p_ndl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_hay, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        ];
        let [n0, n1] = new_vals(&mut fb, Ty::I64);
        let [vn0, vn1, vzero] = new_vals(&mut fb, Ty::V128);
        binsts.extend([
            Inst::Load { dst: n0, ty: Ty::I64, ptr: p_ndl, off: 0 },
            Inst::Load { dst: n1, ty: Ty::I64, ptr: p_ndl, off: 8 },
            Inst::VecSplat { dst: vn0, elem: VecElem::I64, src: n0 },
            Inst::VecSplat { dst: vn1, elem: VecElem::I64, src: n1 },
            Inst::VecConst { dst: vzero, lo: 0, hi: 0 },
        ]);
        let mut ex_lo = [Val::INVALID; 4];
        let mut ex_hi = [Val::INVALID; 4];
        for k in 0..4 {
            let [l0, l1, e0, e1] = new_vals(&mut fb, Ty::I64);
            let [s0, s1, c0, c1] = new_vals(&mut fb, Ty::V128);
            binsts.extend([
                Inst::Load { dst: l0, ty: Ty::I64, ptr: p_hay, off: (k * 16) as i32 },
                Inst::Load { dst: l1, ty: Ty::I64, ptr: p_hay, off: (k * 16 + 8) as i32 },
                Inst::VecSplat { dst: s0, elem: VecElem::I64, src: l0 },
                Inst::VecBin { dst: c0, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: vn0, rhs: s0 },
                Inst::VecExtract { dst: e0, dst_ty: Ty::I64, elem: VecElem::I64, vec: c0, lane: 0 },
                Inst::VecSplat { dst: s1, elem: VecElem::I64, src: l1 },
                Inst::VecBin { dst: c1, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: vn1, rhs: s1 },
                Inst::VecExtract { dst: e1, dst_ty: Ty::I64, elem: VecElem::I64, vec: c1, lane: 0 },
            ]);
            ex_lo[k] = e0;
            ex_hi[k] = e1;
        }
        let [or01_l, or01_h, or23_l, or23_h, or_l, or_h] = new_vals(&mut fb, Ty::I64);
        let [sp_l, cm_l, sp_h, cm_h] = new_vals(&mut fb, Ty::V128);
        let [ml_x, mh_x, c_mul, a0, m0, s0, a1, m1, s1, s1_8, mask16] = new_vals(&mut fb, Ty::I64);
        binsts.extend([
            Inst::IntBin { dst: or01_l, ty: Ty::I64, op: IntBinOp::Or, lhs: ex_lo[0], rhs: ex_lo[1] },
            Inst::IntBin { dst: or01_h, ty: Ty::I64, op: IntBinOp::Or, lhs: ex_hi[0], rhs: ex_hi[1] },
            Inst::IntBin { dst: or23_l, ty: Ty::I64, op: IntBinOp::Or, lhs: ex_lo[2], rhs: ex_lo[3] },
            Inst::IntBin { dst: or23_h, ty: Ty::I64, op: IntBinOp::Or, lhs: ex_hi[2], rhs: ex_hi[3] },
            Inst::IntBin { dst: or_l, ty: Ty::I64, op: IntBinOp::Or, lhs: or01_l, rhs: or23_l },
            Inst::IntBin { dst: or_h, ty: Ty::I64, op: IntBinOp::Or, lhs: or01_h, rhs: or23_h },
            Inst::VecSplat { dst: sp_l, elem: VecElem::I64, src: or_l },
            Inst::VecBin { dst: cm_l, elem: VecElem::I8, op: VecBinOp::CmLtS, lhs: sp_l, rhs: vzero },
            Inst::VecExtract { dst: ml_x, dst_ty: Ty::I64, elem: VecElem::I64, vec: cm_l, lane: 0 },
            Inst::VecSplat { dst: sp_h, elem: VecElem::I64, src: or_h },
            Inst::VecBin { dst: cm_h, elem: VecElem::I8, op: VecBinOp::CmLtS, lhs: sp_h, rhs: vzero },
            Inst::VecExtract { dst: mh_x, dst_ty: Ty::I64, elem: VecElem::I64, vec: cm_h, lane: 0 },
            Inst::Const { dst: c_mul, ty: Ty::I64, val: 0x0002_0408_1020_4081 },
            Inst::IntBinImm { dst: a0, ty: Ty::I64, op: IntBinOp::And, lhs: ml_x, imm: 0x8080_8080_8080_8080 },
            Inst::IntBin { dst: m0, ty: Ty::I64, op: IntBinOp::Mul, lhs: a0, rhs: c_mul },
            Inst::IntBinImm { dst: s0, ty: Ty::I64, op: IntBinOp::LShr, lhs: m0, imm: 56 },
            Inst::IntBinImm { dst: a1, ty: Ty::I64, op: IntBinOp::And, lhs: mh_x, imm: 0x8080_8080_8080_8080 },
            Inst::IntBin { dst: m1, ty: Ty::I64, op: IntBinOp::Mul, lhs: a1, rhs: c_mul },
            Inst::IntBinImm { dst: s1, ty: Ty::I64, op: IntBinOp::LShr, lhs: m1, imm: 56 },
            Inst::IntBinImm { dst: s1_8, ty: Ty::I64, op: IntBinOp::Shl, lhs: s1, imm: 8 },
            Inst::IntBin { dst: mask16, ty: Ty::I64, op: IntBinOp::Or, lhs: s0, rhs: s1_8 },
        ]);
        fb.blocks[bb.index()].insts = binsts;
        fb.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, mask16)]);

        let mut mfb = isel::select_fn(&fb, &X64Target::MACOS).expect("isel w130b");
        regalloc::allocate(&mut mfb);
        peep::run(&mut mfb);
        let allb: Vec<&mir::X64Inst> = mfb.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        assert!(
            allb.iter().filter(|i| matches!(i, mir::X64Inst::Load { size: mir::X64MemSize::V128, .. })).count() == 5
                && allb.iter().any(|i| matches!(i, mir::X64Inst::VecAnyTrue { is_mask: true, .. }))
                && !allb
                    .iter()
                    .any(|i| matches!(i, mir::X64Inst::VecUnpackLo64 { .. } | mir::X64Inst::MovGprXmm { .. })),
            "memchr 64B loop must widen to 5×16B Load(V128) + XMM por + pmovmskb with 0 punpcklqdq/MovGprXmm: {allb:?}"
        );

        // Compute exact reference results for Kernel A + Kernel B and execute live on Rosetta 2!
        let in_a: [u8; 16] = [
            0x00, 0x7F, 0x80, 0xFF, 0x10, 0xF0, 0x42, 0xC3, 0x01, 0xFE, 0x55, 0xAA, 0x7E, 0x81, 0x33, 0xCC,
        ];
        let in_b: [u8; 16] = [
            0x01, 0x7F, 0x80, 0x05, 0x20, 0x10, 0x80, 0x7F, 0xFF, 0x02, 0x55, 0xAA, 0x81, 0x7E, 0xFF, 0x80,
        ];
        let ref_a = {
            let mut acc = [0u8; 16];
            for i in 0..16 {
                let (a, b) = (in_a[i], in_b[i]);
                acc[i] ^= a.saturating_sub(b);
                acc[i] ^= a.saturating_add(b);
                acc[i] ^= (a as i8).saturating_sub(b as i8) as u8;
                acc[i] ^= (a as i8).saturating_add(b as i8) as u8;
                acc[i] ^= (((a as u16) + (b as u16) + 1) >> 1) as u8;
            }
            for i in 0..8 {
                let aw = u16::from_le_bytes([in_a[2 * i], in_a[2 * i + 1]]);
                let bw = u16::from_le_bytes([in_b[2 * i], in_b[2 * i + 1]]);
                let mh = (((aw as u32) * (bw as u32)) >> 16) as u16;
                let su = aw.saturating_sub(bw);
                let mu = ((in_a[2 * i] as i32) * (in_b[2 * i] as i8 as i32)
                    + (in_a[2 * i + 1] as i32) * (in_b[2 * i + 1] as i8 as i32))
                    .clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16;
                let cur = u16::from_le_bytes([acc[2 * i], acc[2 * i + 1]]) ^ mh ^ su ^ mu;
                acc[2 * i..2 * i + 2].copy_from_slice(&cur.to_le_bytes());
            }
            for i in 0..4 {
                let a0 = i16::from_le_bytes([in_a[4 * i], in_a[4 * i + 1]]) as i32;
                let b0 = i16::from_le_bytes([in_b[4 * i], in_b[4 * i + 1]]) as i32;
                let a1 = i16::from_le_bytes([in_a[4 * i + 2], in_a[4 * i + 3]]) as i32;
                let b1 = i16::from_le_bytes([in_b[4 * i + 2], in_b[4 * i + 3]]) as i32;
                let mw = a0.wrapping_mul(b0).wrapping_add(a1.wrapping_mul(b1)) as u32;
                let cur = u32::from_le_bytes(acc[4 * i..4 * i + 4].try_into().unwrap()) ^ mw;
                let rot = cur.rotate_right(12).rotate_right(8).rotate_right(7);
                acc[4 * i..4 * i + 4].copy_from_slice(&rot.to_le_bytes());
            }
            for i in 0..8 {
                let aw = u16::from_le_bytes([in_a[2 * i], in_a[2 * i + 1]]);
                let bw = u16::from_le_bytes([in_b[2 * i], in_b[2 * i + 1]]);
                let avg16 = (((aw as u32) + (bw as u32) + 1) >> 1) as u16;
                let cur = u16::from_le_bytes([acc[2 * i], acc[2 * i + 1]]) ^ avg16;
                acc[2 * i..2 * i + 2].copy_from_slice(&cur.to_le_bytes());
            }
            u64::from_le_bytes(acc[0..8].try_into().unwrap()) ^ u64::from_le_bytes(acc[8..16].try_into().unwrap())
        };
        let mut hay = [0x20u8; 64];
        hay[2] = 0x5A;
        hay[16 + 9] = 0x5A;
        hay[32 + 15] = 0x5A;
        hay[48 + 0] = 0x5A;
        let ref_b: u64 = (1 << 0) | (1 << 2) | (1 << 9) | (1 << 15);

        let mut f_main = SsaFn::new(0, "_main".into());
        let bm = f_main.new_block();
        let s_ab = f_main.new_slot(32, 16, 0);
        let s_ndl = f_main.new_slot(16, 16, 0);
        let s_hay = f_main.new_slot(64, 16, 0);
        let [p_ab, p_nm, p_hm] = new_vals(&mut f_main, Ty::Ptr);
        let mut minsts = vec![
            Inst::StackAddr { dst: p_ab, slot: s_ab, off: 0 },
            Inst::StackAddr { dst: p_nm, slot: s_ndl, off: 0 },
            Inst::StackAddr { dst: p_hm, slot: s_hay, off: 0 },
        ];
        for (i, chunk) in in_a.chunks_exact(8).chain(in_b.chunks_exact(8)).enumerate() {
            let cw = f_main.new_val(Ty::I64);
            minsts.push(Inst::Const { dst: cw, ty: Ty::I64, val: u64::from_le_bytes(chunk.try_into().unwrap()) });
            minsts.push(Inst::Store { ty: Ty::I64, ptr: p_ab, off: (i * 8) as i32, val: cw });
        }
        let c_ndl = f_main.new_val(Ty::I64);
        minsts.push(Inst::Const { dst: c_ndl, ty: Ty::I64, val: 0x5A5A_5A5A_5A5A_5A5A });
        minsts.push(Inst::Store { ty: Ty::I64, ptr: p_nm, off: 0, val: c_ndl });
        minsts.push(Inst::Store { ty: Ty::I64, ptr: p_nm, off: 8, val: c_ndl });
        for (i, chunk) in hay.chunks_exact(8).enumerate() {
            let cw = f_main.new_val(Ty::I64);
            minsts.push(Inst::Const { dst: cw, ty: Ty::I64, val: u64::from_le_bytes(chunk.try_into().unwrap()) });
            minsts.push(Inst::Store { ty: Ty::I64, ptr: p_hm, off: (i * 8) as i32, val: cw });
        }
        let [ra, rb, sum, exp, eq, c88, c1, ret] = new_vals(&mut f_main, Ty::I64);
        minsts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_ab)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, ra)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_nm), (AbiReg::Gpr(1), Ty::Ptr, p_hm)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, rb)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Xor, lhs: ra, rhs: rb },
            Inst::Const { dst: exp, ty: Ty::I64, val: ref_a ^ ref_b },
            Inst::ICmp { dst: eq, ty: Ty::I64, op: ICmpOp::Eq, lhs: sum, rhs: exp },
            Inst::Const { dst: c88, ty: Ty::I64, val: 88 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: eq, tval: c88, fval: c1 },
        ]);
        f_main.blocks[bm.index()].insts = minsts;
        f_main.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);

        let ca = into_native_fn(emit::emit_fn_with_cold_split(&mfa, false).expect("emit w130a"));
        let cb = into_native_fn(emit::emit_fn_with_cold_split(&mfb, false).expect("emit w130b"));
        let cm = compile_fn(&f_main, &X64Target::MACOS).expect("compile main w130");
        if let Some(code) =
            run_rosetta_code("w130_simd", &["_main", "_w130_vec", "_w130_memchr"], vec![Some(cm), Some(ca), Some(cb)])
        {
            assert_eq!(code, 88, "Rosetta 2 Wave 130 SIMD kernel mismatch: {code:?}");
        }

        // 3. Regression test (`memchr::Two` / `core::str::pattern::simd_contains`): unpaired single-sided
        //    `lo64_vec_tree` on `src_hi` under SSE4.1 MUST NOT emit `VecInsert` reading the dead GPR `Or`!
        let mut fc = SsaFn::new(3, "_w130_unpaired_tree".into());
        let bc = fc.new_block();
        let [pa, pb, pc, pd] = new_vals(&mut fc, Ty::I64);
        fc.params = vec![
            (AbiReg::Gpr(0), Ty::I64, pa),
            (AbiReg::Gpr(1), Ty::I64, pb),
            (AbiReg::Gpr(2), Ty::I64, pc),
            (AbiReg::Gpr(3), Ty::I64, pd),
        ];
        let [sa, sb, sc, sd, ea, eb, ec, ed, vz, sp0, cm0, sp1, cm1] = new_vals(&mut fc, Ty::V128);
        let [xa, xb, xc, xd, or0, or1, y0, y1, km, a0, m0, s0, a1, m1, s1, s1_8, mm] = new_vals(&mut fc, Ty::I64);
        fc.blocks[bc.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pc, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: pd, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::VecConst { dst: vz, lo: 0, hi: 0 },
            Inst::VecSplat { dst: sa, elem: VecElem::I64, src: pa },
            Inst::VecSplat { dst: sb, elem: VecElem::I64, src: pb },
            Inst::VecSplat { dst: sc, elem: VecElem::I64, src: pc },
            Inst::VecSplat { dst: sd, elem: VecElem::I64, src: pd },
            Inst::VecBin { dst: ea, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: sa, rhs: sb },
            Inst::VecBin { dst: eb, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: sa, rhs: sc },
            Inst::VecBin { dst: ec, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: sb, rhs: sd },
            Inst::VecBin { dst: ed, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: sc, rhs: sd },
            Inst::VecExtract { dst: xa, dst_ty: Ty::I64, elem: VecElem::I64, vec: ea, lane: 0 },
            Inst::VecExtract { dst: xb, dst_ty: Ty::I64, elem: VecElem::I64, vec: eb, lane: 0 },
            Inst::VecExtract { dst: xc, dst_ty: Ty::I64, elem: VecElem::I64, vec: ec, lane: 0 },
            Inst::VecExtract { dst: xd, dst_ty: Ty::I64, elem: VecElem::I64, vec: ed, lane: 0 },
            Inst::IntBin { dst: or0, ty: Ty::I64, op: IntBinOp::Or, lhs: xa, rhs: xb },
            Inst::IntBin { dst: or1, ty: Ty::I64, op: IntBinOp::Or, lhs: xc, rhs: xd },
            Inst::VecSplat { dst: sp0, elem: VecElem::I64, src: or0 },
            Inst::VecBin { dst: cm0, elem: VecElem::I8, op: VecBinOp::CmLtS, lhs: sp0, rhs: vz },
            Inst::VecExtract { dst: y0, dst_ty: Ty::I64, elem: VecElem::I64, vec: cm0, lane: 0 },
            Inst::VecSplat { dst: sp1, elem: VecElem::I64, src: or1 },
            Inst::VecBin { dst: cm1, elem: VecElem::I8, op: VecBinOp::CmLtS, lhs: sp1, rhs: vz },
            Inst::VecExtract { dst: y1, dst_ty: Ty::I64, elem: VecElem::I64, vec: cm1, lane: 0 },
            Inst::Const { dst: km, ty: Ty::I64, val: 0x0002_0408_1020_4081 },
            Inst::IntBinImm { dst: a0, ty: Ty::I64, op: IntBinOp::And, lhs: y0, imm: 0x8080_8080_8080_8080 },
            Inst::IntBin { dst: m0, ty: Ty::I64, op: IntBinOp::Mul, lhs: a0, rhs: km },
            Inst::IntBinImm { dst: s0, ty: Ty::I64, op: IntBinOp::LShr, lhs: m0, imm: 56 },
            Inst::IntBinImm { dst: a1, ty: Ty::I64, op: IntBinOp::And, lhs: y1, imm: 0x8080_8080_8080_8080 },
            Inst::IntBin { dst: m1, ty: Ty::I64, op: IntBinOp::Mul, lhs: a1, rhs: km },
            Inst::IntBinImm { dst: s1, ty: Ty::I64, op: IntBinOp::LShr, lhs: m1, imm: 56 },
            Inst::IntBinImm { dst: s1_8, ty: Ty::I64, op: IntBinOp::Shl, lhs: s1, imm: 8 },
            Inst::IntBin { dst: mm, ty: Ty::I64, op: IntBinOp::Or, lhs: s0, rhs: s1_8 },
        ];
        fc.blocks[bc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, mm)]);
        let mut mfc = isel::select_fn(&fc, &X64Target::MACOS).expect("isel w130c");
        regalloc::allocate(&mut mfc);
        assert_eq!(check::undefined_read(&mfc), None, "unpaired lo64 tree must have zero undefined reads");
        peep::run(&mut mfc);
        assert_eq!(check::undefined_read(&mfc), None, "unpaired lo64 tree after peep must have zero undefined reads");
    }

    #[test]
    fn w131_hashbrown_multi_use_vecsplat_and_glam_loop_sinking_and_f32x4_load() {
        use crate::ir::{CallInfo, CallTarget, VecBinOp, VecElem};

        let t = X64Target::MACOS;

        // 1. P0 `#3820` `hashbrown` regression: cross-block multi-use `VecSplat(I64, LoadIdx)` used in
        //    both `CmEq` and `CmLtS` SWAR movemasks MUST NOT strip `VecSplat` -> `LoadIdx` and produce undef GPR!
        let mut fh = SsaFn::new(1, "_w131_hashbrown".into());
        let [hb0, hb1] = new_blocks(&mut fh);
        let [p_ctrl, p_idx, p_tag] = new_vals(&mut fh, Ty::I64);
        fh.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_ctrl),
            (AbiReg::Gpr(1), Ty::I64, p_idx),
            (AbiReg::Gpr(2), Ty::I64, p_tag),
        ];
        fh.val_ty[p_ctrl.index()] = Ty::Ptr;
        let [ld0, ld1, km, y0, y1, e0, e1, a0, m0, s0, a1, m1, s1, s1_8, mm0] = new_vals(&mut fh, Ty::I64);
        let [ae0, me0, se0, ae1, me1, se1, se1_8, mm1, out_v] = new_vals(&mut fh, Ty::I64);
        let [sp0, sp1, stag, vz, ce0, ce1, cl0, cl1] = new_vals(&mut fh, Ty::V128);
        fh.blocks[hb0.index()].insts = vec![
            Inst::Param { dst: p_ctrl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_tag, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::LoadIdx { dst: ld0, ty: Ty::I64, base: p_ctrl, idx: p_idx, scale: 0 },
            Inst::Load { dst: ld1, ty: Ty::I64, ptr: p_ctrl, off: 8 },
            Inst::VecSplat { dst: sp0, elem: VecElem::I64, src: ld0 },
            Inst::VecSplat { dst: sp1, elem: VecElem::I64, src: ld1 },
            Inst::VecSplat { dst: stag, elem: VecElem::I64, src: p_tag },
            Inst::VecBin { dst: ce0, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: sp0, rhs: stag },
            Inst::VecBin { dst: ce1, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: sp1, rhs: stag },
            Inst::VecExtract { dst: y0, dst_ty: Ty::I64, elem: VecElem::I64, vec: ce0, lane: 0 },
            Inst::VecExtract { dst: y1, dst_ty: Ty::I64, elem: VecElem::I64, vec: ce1, lane: 0 },
            Inst::Const { dst: km, ty: Ty::I64, val: 0x0002_0408_1020_4081 },
            Inst::IntBinImm { dst: a0, ty: Ty::I64, op: IntBinOp::And, lhs: y0, imm: 0x8080_8080_8080_8080 },
            Inst::IntBin { dst: m0, ty: Ty::I64, op: IntBinOp::Mul, lhs: a0, rhs: km },
            Inst::IntBinImm { dst: s0, ty: Ty::I64, op: IntBinOp::LShr, lhs: m0, imm: 56 },
            Inst::IntBinImm { dst: a1, ty: Ty::I64, op: IntBinOp::And, lhs: y1, imm: 0x8080_8080_8080_8080 },
            Inst::IntBin { dst: m1, ty: Ty::I64, op: IntBinOp::Mul, lhs: a1, rhs: km },
            Inst::IntBinImm { dst: s1, ty: Ty::I64, op: IntBinOp::LShr, lhs: m1, imm: 56 },
            Inst::IntBinImm { dst: s1_8, ty: Ty::I64, op: IntBinOp::Shl, lhs: s1, imm: 8 },
            Inst::IntBin { dst: mm0, ty: Ty::I64, op: IntBinOp::Or, lhs: s0, rhs: s1_8 },
        ];
        fh.blocks[hb0.index()].term = Terminator::Jump(hb1);
        fh.blocks[hb1.index()].insts = vec![
            Inst::VecConst { dst: vz, lo: 0, hi: 0 },
            Inst::VecBin { dst: cl0, elem: VecElem::I8, op: VecBinOp::CmLtS, lhs: sp0, rhs: vz },
            Inst::VecBin { dst: cl1, elem: VecElem::I8, op: VecBinOp::CmLtS, lhs: sp1, rhs: vz },
            Inst::VecExtract { dst: e0, dst_ty: Ty::I64, elem: VecElem::I64, vec: cl0, lane: 0 },
            Inst::VecExtract { dst: e1, dst_ty: Ty::I64, elem: VecElem::I64, vec: cl1, lane: 0 },
            Inst::IntBinImm { dst: ae0, ty: Ty::I64, op: IntBinOp::And, lhs: e0, imm: 0x8080_8080_8080_8080 },
            Inst::IntBin { dst: me0, ty: Ty::I64, op: IntBinOp::Mul, lhs: ae0, rhs: km },
            Inst::IntBinImm { dst: se0, ty: Ty::I64, op: IntBinOp::LShr, lhs: me0, imm: 56 },
            Inst::IntBinImm { dst: ae1, ty: Ty::I64, op: IntBinOp::And, lhs: e1, imm: 0x8080_8080_8080_8080 },
            Inst::IntBin { dst: me1, ty: Ty::I64, op: IntBinOp::Mul, lhs: ae1, rhs: km },
            Inst::IntBinImm { dst: se1, ty: Ty::I64, op: IntBinOp::LShr, lhs: me1, imm: 56 },
            Inst::IntBinImm { dst: se1_8, ty: Ty::I64, op: IntBinOp::Shl, lhs: se1, imm: 8 },
            Inst::IntBin { dst: mm1, ty: Ty::I64, op: IntBinOp::Or, lhs: se0, rhs: se1_8 },
            Inst::IntBin { dst: out_v, ty: Ty::I64, op: IntBinOp::Xor, lhs: mm0, rhs: mm1 },
        ];
        fh.blocks[hb1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_v)]);
        let mut mfh = isel::select_fn(&fh, &t).expect("isel hashbrown");
        assert!(regalloc::allocate(&mut mfh));
        assert_eq!(check::undefined_read(&mfh), None, "hashbrown multi-use VecSplat undef read after RA");
        peep::run(&mut mfh);
        assert_eq!(check::undefined_read(&mfh), None, "hashbrown multi-use VecSplat undef read after peep");

        // 2. `glam` regressions: (a) 4× contiguous `Load(F32)` -> `Load(V128)` pack +
        //    (b) loop-exit-only `VecExtract` + `Bitcast(I32)` sunk out of depth-1 loop into depth-0 exit!
        let mut fg = SsaFn::new(2, "_w131_glam".into());
        let [gb0, g_loop, g_exit, g_ret] = new_blocks(&mut fg);
        fg.blocks[g_loop.index()].loop_depth = 1;
        let ptr = fg.new_val(Ty::Ptr);
        let n = fg.new_val(Ty::I64);
        fg.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, n)];
        let [f0, f1, f2, f3] = new_vals(&mut fg, Ty::F32);
        let [v0, v1, v2, v3, v_zero, v_acc, v_next] = new_vals(&mut fg, Ty::V128);
        let [c0, i_phi, i_next] = new_vals(&mut fg, Ty::I64);
        let [ex0, ex1, ex2, ex3] = new_vals(&mut fg, Ty::F32);
        let [b0, b1, b2, b3, p0, p1, p2, p3, s01, s23, sum] = new_vals(&mut fg, Ty::I32);
        let sum64 = fg.new_val(Ty::I64);
        fg.blocks[gb0.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: f0, ty: Ty::F32, ptr, off: 0 },
            Inst::Load { dst: f1, ty: Ty::F32, ptr, off: 4 },
            Inst::Load { dst: f2, ty: Ty::F32, ptr, off: 8 },
            Inst::Load { dst: f3, ty: Ty::F32, ptr, off: 12 },
            Inst::VecSplat { dst: v0, elem: VecElem::F32, src: f0 },
            Inst::VecInsert { dst: v1, elem: VecElem::F32, vec: v0, lane: 1, val: f1 },
            Inst::VecInsert { dst: v2, elem: VecElem::F32, vec: v1, lane: 2, val: f2 },
            Inst::VecInsert { dst: v3, elem: VecElem::F32, vec: v2, lane: 3, val: f3 },
            Inst::VecConst { dst: v_zero, lo: 0, hi: 0 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ];
        fg.blocks[gb0.index()].term = Terminator::Jump(g_loop);

        fg.blocks[g_loop.index()].phis = vec![
            Phi { dst: i_phi, ty: Ty::I64, args: vec![(gb0, c0), (g_loop, i_next)] },
            Phi { dst: v_acc, ty: Ty::V128, args: vec![(gb0, v_zero), (g_loop, v_next)] },
        ];
        fg.blocks[g_loop.index()].insts = vec![
            Inst::VecBin { dst: v_next, elem: VecElem::F32, op: VecBinOp::FAdd, lhs: v_acc, rhs: v3 },
            Inst::VecExtract { dst: ex0, dst_ty: Ty::F32, elem: VecElem::F32, vec: v_next, lane: 0 },
            Inst::VecExtract { dst: ex1, dst_ty: Ty::F32, elem: VecElem::F32, vec: v_next, lane: 1 },
            Inst::VecExtract { dst: ex2, dst_ty: Ty::F32, elem: VecElem::F32, vec: v_next, lane: 2 },
            Inst::VecExtract { dst: ex3, dst_ty: Ty::F32, elem: VecElem::F32, vec: v_next, lane: 3 },
            Inst::Bitcast { dst: b0, dst_ty: Ty::I32, src: ex0 },
            Inst::Bitcast { dst: b1, dst_ty: Ty::I32, src: ex1 },
            Inst::Bitcast { dst: b2, dst_ty: Ty::I32, src: ex2 },
            Inst::Bitcast { dst: b3, dst_ty: Ty::I32, src: ex3 },
            Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
        ];
        fg.blocks[g_loop.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: i_next,
            rhs: n,
            then_bb: g_loop,
            else_bb: g_exit,
        };
        fg.blocks[g_exit.index()].term = Terminator::Jump(g_ret);
        fg.blocks[g_ret.index()].phis = vec![
            Phi { dst: p0, ty: Ty::I32, args: vec![(g_exit, b0)] },
            Phi { dst: p1, ty: Ty::I32, args: vec![(g_exit, b1)] },
            Phi { dst: p2, ty: Ty::I32, args: vec![(g_exit, b2)] },
            Phi { dst: p3, ty: Ty::I32, args: vec![(g_exit, b3)] },
        ];
        fg.blocks[g_ret.index()].insts = vec![
            Inst::IntBin { dst: s01, ty: Ty::I32, op: IntBinOp::Xor, lhs: p0, rhs: p1 },
            Inst::IntBin { dst: s23, ty: Ty::I32, op: IntBinOp::Xor, lhs: p2, rhs: p3 },
            Inst::IntBin { dst: sum, ty: Ty::I32, op: IntBinOp::Xor, lhs: s01, rhs: s23 },
            Inst::ZExt { dst: sum64, dst_ty: Ty::I64, src_ty: Ty::I32, src: sum },
        ];
        fg.blocks[g_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum64)]);

        let mut mfg = isel::select_fn(&fg, &t).expect("isel glam");
        let n_v128_loads = mfg.blocks[gb0.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, mir::X64Inst::Load { size: mir::X64MemSize::V128, .. }))
            .count();
        assert_eq!(n_v128_loads, 1, "4x contiguous Load(F32) pack must fold into 1 Load(V128)");
        assert!(regalloc::allocate(&mut mfg));
        let loop_extracts = mfg.blocks[g_loop.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, mir::X64Inst::VecExtract { .. } | mir::X64Inst::MovGprXmm { .. }))
            .count();
        assert_eq!(loop_extracts, 0, "loop-exit-only VecExtract/MovGprXmm must sink out of hot loop!");
        peep::run(&mut mfg);
        assert_eq!(check::undefined_read(&mfg), None);

        // Execute `_w131_glam` live on Rosetta 2: `[1.0, 2.0, 3.0, 4.0] * 4 = [4.0, 8.0, 12.0, 16.0]`.
        let want: u32 =
            4.0f32.to_bits() ^ 8.0f32.to_bits() ^ 12.0f32.to_bits() ^ 16.0f32.to_bits();
        let mut fm = SsaFn::new(0, "_main".into());
        let bm = fm.new_block();
        let sl = fm.new_slot(16, 16, 0);
        let sp = fm.new_val(Ty::Ptr);
        let [k0, k1, k2, k3] = new_vals(&mut fm, Ty::I32);
        let [cn, res, exp, ok, c66, c1, ret] = new_vals(&mut fm, Ty::I64);
        fm.blocks[bm.index()].insts = vec![
            Inst::StackAddr { dst: sp, slot: sl, off: 0 },
            Inst::Const { dst: k0, ty: Ty::I32, val: 1.0f32.to_bits() as u64 },
            Inst::Const { dst: k1, ty: Ty::I32, val: 2.0f32.to_bits() as u64 },
            Inst::Const { dst: k2, ty: Ty::I32, val: 3.0f32.to_bits() as u64 },
            Inst::Const { dst: k3, ty: Ty::I32, val: 4.0f32.to_bits() as u64 },
            Inst::Store { ty: Ty::I32, ptr: sp, off: 0, val: k0 },
            Inst::Store { ty: Ty::I32, ptr: sp, off: 4, val: k1 },
            Inst::Store { ty: Ty::I32, ptr: sp, off: 8, val: k2 },
            Inst::Store { ty: Ty::I32, ptr: sp, off: 12, val: k3 },
            Inst::Const { dst: cn, ty: Ty::I64, val: 4 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sp), (AbiReg::Gpr(1), Ty::I64, cn)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, res)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: exp, ty: Ty::I64, val: want as u64 },
            Inst::ICmp { dst: ok, ty: Ty::I64, op: ICmpOp::Eq, lhs: res, rhs: exp },
            Inst::Const { dst: c66, ty: Ty::I64, val: 66 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: ok, tval: c66, fval: c1 },
        ];
        fm.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        let nm = compile_fn(&fm, &t).expect("main");
        let nh = into_native_fn(emit::emit_fn_with_cold_split(&mfh, false).expect("emit h"));
        let ng = into_native_fn(emit::emit_fn_with_cold_split(&mfg, false).expect("emit g"));
        if let Some(code) = run_rosetta_code(
            "w131_glam",
            &["_main", "_w131_hashbrown", "_w131_glam"],
            vec![Some(nm), Some(nh), Some(ng)],
        ) {
            assert_eq!(code, 66, "Rosetta 2 Wave 131 glam test mismatch: {code}");
        }
    }

    #[test]
    fn w132_glam_bitcast_bypass_redundant_vecinsert_and_spill_cleanup() {
        use crate::ir::{CallInfo, CallTarget, VecElem};
        let t = X64Target::MACOS;

        // 1. `glam` `(a | (a << 32)) >> 32 -> Bitcast(F32)` + redundant `VecInsert` on splatted lanes
        //    must collapse to 1 `VecSplat` with 0 `VecInsert` and 0 `MovGprXmm`!
        let mut fg = SsaFn::new(1, "_w132_glam_splat".into());
        let b0 = fg.new_block();
        let [fa, fb] = new_vals(&mut fg, Ty::F32);
        fg.params = vec![(AbiReg::Fpr(0), Ty::F32, fa), (AbiReg::Fpr(1), Ty::F32, fb)];
        let [ba, bb, t_lo] = new_vals(&mut fg, Ty::I32);
        let [za, zb, sh1, pack1, sh2, pack2, shr2] = new_vals(&mut fg, Ty::I64);
        let [f_back, out_f] = new_vals(&mut fg, Ty::F32);
        let [v0, v1, v2, v3] = new_vals(&mut fg, Ty::V128);
        fg.blocks[b0.index()].insts = vec![
            Inst::Param { dst: fa, ty: Ty::F32, reg: AbiReg::Fpr(0) },
            Inst::Param { dst: fb, ty: Ty::F32, reg: AbiReg::Fpr(1) },
            Inst::Bitcast { dst: ba, dst_ty: Ty::I32, src: fa },
            Inst::Bitcast { dst: bb, dst_ty: Ty::I32, src: fb },
            Inst::ZExt { dst: za, dst_ty: Ty::I64, src_ty: Ty::I32, src: ba },
            Inst::ZExt { dst: zb, dst_ty: Ty::I64, src_ty: Ty::I32, src: bb },
            Inst::IntBinImm { dst: sh1, ty: Ty::I64, op: IntBinOp::Shl, lhs: zb, imm: 32 },
            Inst::IntBin { dst: pack1, ty: Ty::I64, op: IntBinOp::Or, lhs: za, rhs: sh1 },
            Inst::IntBinImm { dst: sh2, ty: Ty::I64, op: IntBinOp::Shl, lhs: pack1, imm: 32 },
            Inst::IntBin { dst: pack2, ty: Ty::I64, op: IntBinOp::Or, lhs: za, rhs: sh2 },
            Inst::IntBinImm { dst: shr2, ty: Ty::I64, op: IntBinOp::LShr, lhs: pack2, imm: 32 },
            Inst::Trunc { dst: t_lo, dst_ty: Ty::I32, src_ty: Ty::I64, src: shr2 },
            Inst::Bitcast { dst: f_back, dst_ty: Ty::F32, src: t_lo },
            Inst::VecSplat { dst: v0, elem: VecElem::F32, src: fa },
            Inst::VecInsert { dst: v1, elem: VecElem::F32, vec: v0, lane: 1, val: f_back },
            Inst::VecInsert { dst: v2, elem: VecElem::F32, vec: v1, lane: 2, val: fa },
            Inst::VecInsert { dst: v3, elem: VecElem::F32, vec: v2, lane: 3, val: f_back },
            Inst::VecExtract { dst: out_f, dst_ty: Ty::F32, elem: VecElem::F32, vec: v3, lane: 3 },
        ];
        fg.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F32, out_f)]);
        let mut mfg = isel::select_fn(&fg, &t).expect("isel w132 glam");
        let n_ins = mfg.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, mir::X64Inst::VecInsert { .. }))
            .count();
        let n_gx = mfg.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, mir::X64Inst::MovGprXmm { .. }))
            .count();
        assert_eq!(n_ins, 0, "redundant VecInsert on splatted F32 lanes must vanish");
        assert_eq!(n_gx, 0, "u64-packed Bitcast(F32) roundtrip must bypass GPR completely");
        assert!(regalloc::allocate(&mut mfg));
        peep::run(&mut mfg);
        assert_eq!(check::undefined_read(&mfg), None);

        // 2. Post-retarget dead emergency spill save/restore pair must be deleted by `peep::run`.
        let mut mfp = mir::X64Func::test_new(
            2,
            vec![mir::X64Block::test_new(vec![
                mir::X64Inst::Store {
                    src: mir::X64Reg::phys(mir::R10),
                    size: mir::X64MemSize::U64,
                    mem: mir::X64Mem::Spill { off: 0x40 },
                },
                mir::X64Inst::Alu {
                    dst: mir::X64Reg::phys(mir::RAX),
                    is64: true,
                    op: mir::X64AluOp::Add,
                    lhs: mir::X64Reg::phys(mir::RAX),
                    rhs: mir::X64Reg::phys(mir::RDI),
                },
                mir::X64Inst::Load {
                    dst: mir::X64Reg::phys(mir::R10),
                    size: mir::X64MemSize::U64,
                    mem: mir::X64Mem::Spill { off: 0x40 },
                },
                mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0 },
            ])],
            X64Features::MACOS,
        );
        mfp.frame_bytes = 0x50;
        mfp.local_bytes = 0x48;
        peep::run(&mut mfp);
        let spill_ops = mfp.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, mir::X64Inst::Load { .. } | mir::X64Inst::Store { .. }))
            .count();
        assert_eq!(spill_ops, 0, "dead emergency spill save/restore pair must be eliminated");

        // 3. Live Rosetta 2 check of `_w132_glam_splat(3.25, 9.5) == 3.25`.
        let mut fm = SsaFn::new(0, "_main".into());
        let bm = fm.new_block();
        let [ca, cb, got] = new_vals(&mut fm, Ty::F32);
        let [gb, exp] = new_vals(&mut fm, Ty::I32);
        let [ok, c55, c1, ret] = new_vals(&mut fm, Ty::I64);
        let ok8 = fm.new_val(Ty::I8);
        fm.blocks[bm.index()].insts = vec![
            Inst::Const { dst: ca, ty: Ty::F32, val: 3.25f32.to_bits() as u64 },
            Inst::Const { dst: cb, ty: Ty::F32, val: 9.5f32.to_bits() as u64 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Fpr(0), Ty::F32, ca), (AbiReg::Fpr(1), Ty::F32, cb)],
                rets: vec![(AbiReg::Fpr(0), Ty::F32, got)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Bitcast { dst: gb, dst_ty: Ty::I32, src: got },
            Inst::Const { dst: exp, ty: Ty::I32, val: 3.25f32.to_bits() as u64 },
            Inst::ICmp { dst: ok8, ty: Ty::I32, op: ICmpOp::Eq, lhs: gb, rhs: exp },
            Inst::ZExt { dst: ok, dst_ty: Ty::I64, src_ty: Ty::I8, src: ok8 },
            Inst::Const { dst: c55, ty: Ty::I64, val: 55 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: ok, tval: c55, fval: c1 },
        ];
        fm.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        let nm = compile_fn(&fm, &t).expect("main");
        let ng = into_native_fn(emit::emit_fn_with_cold_split(&mfg, false).expect("emit g"));
        if let Some(code) = run_rosetta_code("w132_glam", &["_main", "_w132_glam_splat"], vec![Some(nm), Some(ng)]) {
            assert_eq!(code, 55, "Rosetta 2 Wave 132 glam test mismatch: {code}");
        }
    }

    #[test]
    fn w132_vecinsert_lo64_mov_load_and_setcc_multi_cmov() {
        use crate::ir::VecElem;
        let t = X64Target::MACOS;
        // 1. `VecSplat(I64, lo) -> VecInsert(I64, lane=1, hi)` must emit `MovGprXmm` (0 `VecSplat` / `punpcklqdq`)!
        let mut f = SsaFn::new(1, "_w132_pack2x64".into());
        let b0 = f.new_block();
        let [lo, hi] = new_vals(&mut f, Ty::I64);
        let [sp, v] = new_vals(&mut f, Ty::V128);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: lo, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: hi, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::VecSplat { dst: sp, elem: VecElem::I64, src: lo },
            Inst::VecInsert { dst: v, elem: VecElem::I64, vec: sp, lane: 1, val: hi },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::V128, v)]);
        let mf = isel::select_fn(&f, &t).expect("select pack2x64");
        let n_splats = mf.blocks[0].insts.iter().filter(|i| matches!(i, mir::X64Inst::VecSplat { .. })).count();
        assert_eq!(n_splats, 0, "single-use VecSplat(I64) before VecInsert(lane=1) must skip punpcklqdq");

        // 2. `Mov(R11, RDI); Load(R11, [R11+0x18])` folds to `Load(R11, [RDI+0x18])`, AND
        //    `SetCc(RBX, A); FltBin; Test(RBX, RBX); 2x CMov(E)` fuses directly to `2x CMov(Be)`!
        let mut mfp = mir::X64Func::test_new(
            2,
            vec![mir::X64Block::test_new(vec![
                mir::X64Inst::Mov {
                    dst: mir::X64Reg::phys(mir::R11),
                    src: mir::X64Reg::phys(mir::RDI),
                    class: mir::X64RegClass::Gpr,
                },
                mir::X64Inst::Load {
                    dst: mir::X64Reg::phys(mir::R11),
                    size: mir::X64MemSize::U32,
                    mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::R11), disp: 0x18 },
                },
                mir::X64Inst::UComi { is64: false, lhs: mir::X64Reg::phys(0), rhs: mir::X64Reg::phys(1) },
                mir::X64Inst::SetCc { dst: mir::X64Reg::phys(mir::RBX), cc: mir::X64Cc::A },
                mir::X64Inst::FltBin {
                    dst: mir::X64Reg::phys(2),
                    is64: false,
                    op: crate::ir::FltBinOp::FMul,
                    lhs: mir::X64Reg::phys(2),
                    rhs: mir::X64Reg::phys(0),
                },
                mir::X64Inst::Test { is64: false, lhs: mir::X64Reg::phys(mir::RBX), rhs: mir::X64Reg::phys(mir::RBX) },
                mir::X64Inst::CMov {
                    dst: mir::X64Reg::phys(mir::RAX),
                    is64: false,
                    cc: mir::X64Cc::E,
                    fval: mir::X64Reg::phys(mir::RAX),
                    tval: mir::X64Reg::phys(mir::R11),
                },
                mir::X64Inst::CMov {
                    dst: mir::X64Reg::phys(mir::RDX),
                    is64: false,
                    cc: mir::X64Cc::E,
                    fval: mir::X64Reg::phys(mir::RDX),
                    tval: mir::X64Reg::phys(mir::R11),
                },
                mir::X64Inst::Ret { ret_gpr_mask: (1 << mir::RAX) | (1 << mir::RDX), ret_xmm_mask: 1 << 2 },
            ])],
            X64Features::MACOS,
        );
        peep::run(&mut mfp);
        let ins = &mfp.blocks[0].insts;
        assert!(ins.iter().any(|i| matches!(
            i,
            mir::X64Inst::Load { mem: mir::X64Mem::BaseDisp { base, disp: 0x18 }, .. }
                if *base == mir::X64Reg::phys(mir::RDI)
        )));
        assert!(!ins.iter().any(|i| matches!(i, mir::X64Inst::SetCc { .. } | mir::X64Inst::Test { .. })));
        let n_be = ins
            .iter()
            .filter(|i| matches!(i, mir::X64Inst::CMov { cc: mir::X64Cc::Be, .. }))
            .count();
        assert_eq!(n_be, 2, "SetCc(A) + FltBin + Test + 2x CMov(E) must fuse into 2x CMov(Be)");
    }

    #[test]
    fn w133_pshufb_rot8_24_bitcast_load_split_and_movd_cse_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget, VecElem};
        let t = X64Target::MACOS;

        // 1. `VecRot32Imm(8)` and `VecRot32Imm(24)` must emit SSSE3 `pshufb [rip+disp32]` (0 `SCRATCH_XMM`)
        //    and execute bit-exact under live Rosetta 2!
        let mut fr = SsaFn::new(1, "_w133_rot8_24".into());
        let b0 = fr.new_block();
        let [px, py] = new_vals(&mut fr, Ty::Ptr);
        let [vx, shl24, shr8, r8, shl8, shr24, r24, vsum] = new_vals(&mut fr, Ty::V128);
        fr.params = vec![(AbiReg::Gpr(0), Ty::Ptr, px), (AbiReg::Gpr(1), Ty::Ptr, py)];
        fr.blocks[b0.index()].insts = vec![
            Inst::Param { dst: px, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: py, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::VecLoad { dst: vx, ptr: px, off: 0 },
            Inst::VecUn { dst: shl24, elem: VecElem::I32, op: crate::ir::VecUnOp::ShlImm(24), src: vx },
            Inst::VecUn { dst: shr8, elem: VecElem::I32, op: crate::ir::VecUnOp::UShrImm(8), src: vx },
            Inst::VecBin { dst: r8, elem: VecElem::I32, op: crate::ir::VecBinOp::Or, lhs: shl24, rhs: shr8 },
            Inst::VecUn { dst: shl8, elem: VecElem::I32, op: crate::ir::VecUnOp::ShlImm(8), src: vx },
            Inst::VecUn { dst: shr24, elem: VecElem::I32, op: crate::ir::VecUnOp::UShrImm(24), src: vx },
            Inst::VecBin { dst: r24, elem: VecElem::I32, op: crate::ir::VecBinOp::Or, lhs: shl8, rhs: shr24 },
            Inst::VecBin { dst: vsum, elem: VecElem::I32, op: crate::ir::VecBinOp::Xor, lhs: r8, rhs: r24 },
            Inst::VecStore { ptr: py, off: 0, val: vsum },
        ];
        fr.blocks[b0.index()].term = Terminator::Ret(Vec::new());
        let mfr = isel::select_fn(&fr, &t).expect("select rot8_24");
        let n_pshufb = mfr.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, mir::X64Inst::VecRot32Imm { pshufb: true, .. }))
            .count();
        assert_eq!(n_pshufb, 2, "ror8 and ror24 must use SSSE3 pshufb VecRot32Imm");
        let nr = compile_fn(&fr, &t).expect("compile rot8_24");
        let t_avx = X64Target { features: X64Features::V3, ..t };
        let nr_avx = compile_fn(&fr, &t_avx).expect("compile rot8_24 avx");
        assert!(!nr_avx.bytes.is_empty());

        // 2. `Bitcast(F32, Trunc(Or(And(w64, 0xFFFF_FFFF_0000_0000), hi64)))` must bypass `And`+`Or`+`movabsq`
        //    straight to `hi64` via `low32_is_zero`, keeping 1 fast GPR `Load(U64)` and 0 `And`/`Or`!
        let mut fl = SsaFn::new(2, "_w133_f32_hi_bypass".into());
        let bl = fl.new_block();
        let p = fl.new_val(Ty::Ptr);
        let [w64, hi64, masked, packed] = new_vals(&mut fl, Ty::I64);
        let [lo32, hi32] = new_vals(&mut fl, Ty::I32);
        let [fa, fb, fsum] = new_vals(&mut fl, Ty::F32);
        fl.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
        fl.blocks[bl.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: w64, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Trunc { dst: lo32, dst_ty: Ty::I32, src_ty: Ty::I64, src: w64 },
            Inst::Bitcast { dst: fa, dst_ty: Ty::F32, src: lo32 },
            Inst::IntBinImm { dst: hi64, ty: Ty::I64, op: IntBinOp::LShr, lhs: w64, imm: 32 },
            Inst::IntBinImm {
                dst: masked,
                ty: Ty::I64,
                op: IntBinOp::And,
                lhs: w64,
                imm: 0xFFFF_FFFF_0000_0000,
            },
            Inst::IntBin { dst: packed, ty: Ty::I64, op: IntBinOp::Or, lhs: masked, rhs: hi64 },
            Inst::Trunc { dst: hi32, dst_ty: Ty::I32, src_ty: Ty::I64, src: packed },
            Inst::Bitcast { dst: fb, dst_ty: Ty::F32, src: hi32 },
            Inst::FltBin { dst: fsum, ty: Ty::F32, op: crate::ir::FltBinOp::FAdd, lhs: fa, rhs: fb },
        ];
        fl.blocks[bl.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F32, fsum)]);
        let mfl = isel::select_fn(&fl, &t).expect("select f32_hi_bypass");
        let n_and_or = mfl.blocks[0]
            .insts
            .iter()
            .filter(|i| {
                matches!(
                    i,
                    mir::X64Inst::Alu { op: mir::X64AluOp::And | mir::X64AluOp::Or, .. }
                        | mir::X64Inst::AluImm { op: mir::X64AluOp::And | mir::X64AluOp::Or, .. }
                )
            })
            .count();
        assert_eq!(n_and_or, 0, "low32_is_zero bypass must eliminate hi-mask And+Or+movabsq");

        // 3. `peep::run` fuses `SetCc + Test + CMov + Mov + CMov` AND deduplicates `MovGprXmm(to_xmm)` -> `Mov(Xmm)`.
        let mut mfp = mir::X64Func::test_new(
            3,
            vec![mir::X64Block::test_new(vec![
                mir::X64Inst::MovGprXmm {
                    dst: mir::X64Reg::phys(4),
                    src: mir::X64Reg::phys(mir::RDI),
                    is64: false,
                    to_xmm: true,
                },
                mir::X64Inst::MovGprXmm {
                    dst: mir::X64Reg::phys(5),
                    src: mir::X64Reg::phys(mir::RDI),
                    is64: false,
                    to_xmm: true,
                },
                mir::X64Inst::UComi { is64: false, lhs: mir::X64Reg::phys(4), rhs: mir::X64Reg::phys(5) },
                mir::X64Inst::SetCc { dst: mir::X64Reg::phys(mir::RBX), cc: mir::X64Cc::A },
                mir::X64Inst::Extend {
                    dst: mir::X64Reg::phys(mir::RBX),
                    src: mir::X64Reg::phys(mir::RBX),
                    dst_64: false,
                    src_bits: 8,
                    signed: false,
                },
                mir::X64Inst::Test { is64: false, lhs: mir::X64Reg::phys(mir::RBX), rhs: mir::X64Reg::phys(mir::RBX) },
                mir::X64Inst::CMov {
                    dst: mir::X64Reg::phys(mir::RAX),
                    is64: false,
                    cc: mir::X64Cc::E,
                    fval: mir::X64Reg::phys(mir::RAX),
                    tval: mir::X64Reg::phys(mir::RSI),
                },
                mir::X64Inst::Mov {
                    dst: mir::X64Reg::phys(mir::R10),
                    src: mir::X64Reg::phys(mir::RSI),
                    class: mir::X64RegClass::Gpr,
                },
                mir::X64Inst::CMov {
                    dst: mir::X64Reg::phys(mir::R10),
                    is64: false,
                    cc: mir::X64Cc::Ne,
                    fval: mir::X64Reg::phys(mir::R10),
                    tval: mir::X64Reg::phys(mir::RDX),
                },
                mir::X64Inst::Ret {
                    ret_gpr_mask: (1 << mir::RAX) | (1 << mir::R10),
                    ret_xmm_mask: (1 << 4) | (1 << 5),
                },
            ])],
            X64Features::MACOS,
        );
        peep::run(&mut mfp);
        let ins = &mfp.blocks[0].insts;
        let n_movd = ins.iter().filter(|i| matches!(i, mir::X64Inst::MovGprXmm { to_xmm: true, .. })).count();
        assert_eq!(n_movd, 1, "duplicate movd %edi -> %xmm5 must CSE to movaps");
        assert!(!ins.iter().any(|i| matches!(i, mir::X64Inst::SetCc { .. } | mir::X64Inst::Test { .. })));

        // 4. Live Rosetta 2 execution of `_w133_rot8_24`: `0x11223344.rotr(8) ^ 0x11223344.rotr(24)`.
        let mut fm = SsaFn::new(0, "_main".into());
        let bm = fm.new_block();
        let s_in = fm.new_slot(16, 16, 0);
        let s_out = fm.new_slot(16, 16, 16);
        let [pin, pout] = new_vals(&mut fm, Ty::Ptr);
        let [c0, c1, got0, exp0] = new_vals(&mut fm, Ty::I64);
        let [ok, c77, c1r, ret] = new_vals(&mut fm, Ty::I64);
        let ok8 = fm.new_val(Ty::I8);
        let w0: u32 = 0x1122_3344;
        let w1: u32 = 0xAABB_CCDD;
        let in0 = (w0 as u64) | ((w1 as u64) << 32);
        let e0 = (w0.rotate_right(8) ^ w0.rotate_right(24)) as u64
            | (((w1.rotate_right(8) ^ w1.rotate_right(24)) as u64) << 32);
        fm.blocks[bm.index()].insts = vec![
            Inst::StackAddr { dst: pin, slot: s_in, off: 0 },
            Inst::StackAddr { dst: pout, slot: s_out, off: 0 },
            Inst::Const { dst: c0, ty: Ty::I64, val: in0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: in0 },
            Inst::Store { ty: Ty::I64, ptr: pin, off: 0, val: c0 },
            Inst::Store { ty: Ty::I64, ptr: pin, off: 8, val: c1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pout)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: got0, ty: Ty::I64, ptr: pout, off: 0 },
            Inst::Const { dst: exp0, ty: Ty::I64, val: e0 },
            Inst::ICmp { dst: ok8, ty: Ty::I64, op: ICmpOp::Eq, lhs: got0, rhs: exp0 },
            Inst::ZExt { dst: ok, dst_ty: Ty::I64, src_ty: Ty::I8, src: ok8 },
            Inst::Const { dst: c77, ty: Ty::I64, val: 77 },
            Inst::Const { dst: c1r, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: ok, tval: c77, fval: c1r },
        ];
        fm.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        let nm = compile_fn(&fm, &t).expect("main");
        if let Some(code) = run_rosetta_code("w133_rot", &["_main", "_w133_rot8_24"], vec![Some(nm), Some(nr)]) {
            assert_eq!(code, 77, "Rosetta 2 SSSE3 pshufb ror8/ror24 mismatch: {code}");
        }
    }

    #[test]
    fn w134_ziplo_ziphi_setfcc_and_scratch_copy_prop_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget, FCmpOp, VecBinOp, VecElem};
        let t = X64Target::MACOS;

        // 1. `SetFcc(Gt/Ge) + Test + CMov` fusion + `SCRATCH_GPR` copy-prop (`mov r10, r11; load [r11+rdi]`).
        let mut mfp = mir::X64Func::test_new(
            1,
            vec![mir::X64Block::test_new(vec![
                mir::X64Inst::UComi { is64: false, lhs: mir::X64Reg::phys(0), rhs: mir::X64Reg::phys(1) },
                mir::X64Inst::SetFcc { dst: mir::X64Reg::phys(mir::RAX), op: FCmpOp::Gt },
                mir::X64Inst::Test { is64: false, lhs: mir::X64Reg::phys(mir::RAX), rhs: mir::X64Reg::phys(mir::RAX) },
                mir::X64Inst::CMov {
                    dst: mir::X64Reg::phys(mir::RDX),
                    is64: true,
                    cc: mir::X64Cc::Ne,
                    fval: mir::X64Reg::phys(mir::RDX),
                    tval: mir::X64Reg::phys(mir::RSI),
                },
                mir::X64Inst::Mov {
                    dst: mir::X64Reg::phys(mir::SCRATCH_GPR),
                    src: mir::X64Reg::phys(mir::R10),
                    class: mir::X64RegClass::Gpr,
                },
                mir::X64Inst::Load {
                    dst: mir::X64Reg::phys(mir::RAX),
                    size: mir::X64MemSize::U64,
                    mem: mir::X64Mem::Sib {
                        base: mir::X64Reg::phys(mir::SCRATCH_GPR),
                        idx: mir::X64Reg::phys(mir::RDI),
                        scale: 1,
                        disp: 0,
                    },
                },
                mir::X64Inst::Ret { ret_gpr_mask: (1 << mir::RAX) | (1 << mir::RDX), ret_xmm_mask: 0 },
            ])],
            X64Features::MACOS,
        );
        peep::run(&mut mfp);
        let ins = &mfp.blocks[0].insts;
        assert!(!ins.iter().any(|i| matches!(i, mir::X64Inst::SetFcc { .. } | mir::X64Inst::Test { .. })));
        assert!(ins.iter().any(|i| matches!(i, mir::X64Inst::CMov { cc: mir::X64Cc::A, .. })));
        assert!(ins.iter().any(|i| matches!(
            i,
            mir::X64Inst::Load { mem: mir::X64Mem::Sib { base, .. }, .. } if *base == mir::X64Reg::phys(mir::R10)
        )));

        // 2. `VecBinOp::ZipLo` / `ZipHi` across `I32`, `I64`, `I8`, `I16`, `F32`, `F64` (SSE2 & AVX) + live Rosetta 2!
        let mut fz = SsaFn::new(1, "_w134_zip".into());
        let b0 = fz.new_block();
        let [pa, pb, po] = new_vals(&mut fz, Ty::Ptr);
        let [va, vb, zl32, zh32, zl64, zh64, zf32, zmix] = new_vals(&mut fz, Ty::V128);
        fz.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pa),
            (AbiReg::Gpr(1), Ty::Ptr, pb),
            (AbiReg::Gpr(2), Ty::Ptr, po),
        ];
        fz.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: po, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::VecLoad { dst: va, ptr: pa, off: 0 },
            Inst::VecLoad { dst: vb, ptr: pb, off: 0 },
            Inst::VecBin { dst: zl32, elem: VecElem::I32, op: VecBinOp::ZipLo, lhs: va, rhs: vb },
            Inst::VecBin { dst: zh32, elem: VecElem::I32, op: VecBinOp::ZipHi, lhs: va, rhs: vb },
            Inst::VecBin { dst: zl64, elem: VecElem::I64, op: VecBinOp::ZipLo, lhs: zl32, rhs: zh32 },
            Inst::VecBin { dst: zh64, elem: VecElem::I64, op: VecBinOp::ZipHi, lhs: zl32, rhs: zh32 },
            Inst::VecBin { dst: zf32, elem: VecElem::F32, op: VecBinOp::ZipLo, lhs: zl64, rhs: zh64 },
            Inst::VecBin { dst: zmix, elem: VecElem::I8, op: VecBinOp::Xor, lhs: zl64, rhs: zf32 },
            Inst::VecStore { ptr: po, off: 0, val: zl32 },
            Inst::VecStore { ptr: po, off: 16, val: zh32 },
            Inst::VecStore { ptr: po, off: 32, val: zmix },
        ];
        fz.blocks[b0.index()].term = Terminator::Ret(Vec::new());
        let nz = compile_fn(&fz, &t).expect("compile zip sse2");
        let t_avx = X64Target { features: X64Features::V3, ..t };
        assert!(compile_fn(&fz, &t_avx).is_some(), "compile zip avx");

        let mut fm = SsaFn::new(0, "_main".into());
        let bm = fm.new_block();
        let sa = fm.new_slot(16, 16, 0);
        let sb = fm.new_slot(16, 16, 16);
        let so = fm.new_slot(48, 16, 32);
        let [pa2, pb2, po2] = new_vals(&mut fm, Ty::Ptr);
        let [a0, a1, b0v, b1v, g0, g1, g2, g3] = new_vals(&mut fm, Ty::I64);
        let [e0, e1, d0, d1, d2, d3, sum, ok, c88, c1, ret] = new_vals(&mut fm, Ty::I64);
        let ok8 = fm.new_val(Ty::I8);
        // a = [1, 2, 3, 4], b = [10, 20, 30, 40]
        // zl32 = [1, 10, 2, 20], zh32 = [3, 30, 4, 40]
        let aval0 = 1u64 | (2u64 << 32);
        let aval1 = 3u64 | (4u64 << 32);
        let bval0 = 10u64 | (20u64 << 32);
        let bval1 = 30u64 | (40u64 << 32);
        let exp_lo0 = 1u64 | (10u64 << 32);
        let exp_lo1 = 2u64 | (20u64 << 32);
        let exp_hi0 = 3u64 | (30u64 << 32);
        let exp_hi1 = 4u64 | (40u64 << 32);
        fm.blocks[bm.index()].insts = vec![
            Inst::StackAddr { dst: pa2, slot: sa, off: 0 },
            Inst::StackAddr { dst: pb2, slot: sb, off: 0 },
            Inst::StackAddr { dst: po2, slot: so, off: 0 },
            Inst::Const { dst: a0, ty: Ty::I64, val: aval0 },
            Inst::Const { dst: a1, ty: Ty::I64, val: aval1 },
            Inst::Const { dst: b0v, ty: Ty::I64, val: bval0 },
            Inst::Const { dst: b1v, ty: Ty::I64, val: bval1 },
            Inst::Store { ty: Ty::I64, ptr: pa2, off: 0, val: a0 },
            Inst::Store { ty: Ty::I64, ptr: pa2, off: 8, val: a1 },
            Inst::Store { ty: Ty::I64, ptr: pb2, off: 0, val: b0v },
            Inst::Store { ty: Ty::I64, ptr: pb2, off: 8, val: b1v },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pa2),
                    (AbiReg::Gpr(1), Ty::Ptr, pb2),
                    (AbiReg::Gpr(2), Ty::Ptr, po2),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: g0, ty: Ty::I64, ptr: po2, off: 0 },
            Inst::Load { dst: g1, ty: Ty::I64, ptr: po2, off: 8 },
            Inst::Load { dst: g2, ty: Ty::I64, ptr: po2, off: 16 },
            Inst::Load { dst: g3, ty: Ty::I64, ptr: po2, off: 24 },
            Inst::Const { dst: e0, ty: Ty::I64, val: exp_lo0 ^ exp_lo1 },
            Inst::Const { dst: e1, ty: Ty::I64, val: exp_hi0 ^ exp_hi1 },
            Inst::IntBin { dst: d0, ty: Ty::I64, op: IntBinOp::Xor, lhs: g0, rhs: g1 },
            Inst::IntBin { dst: d1, ty: Ty::I64, op: IntBinOp::Xor, lhs: d0, rhs: e0 },
            Inst::IntBin { dst: d2, ty: Ty::I64, op: IntBinOp::Xor, lhs: g2, rhs: g3 },
            Inst::IntBin { dst: d3, ty: Ty::I64, op: IntBinOp::Xor, lhs: d2, rhs: e1 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Or, lhs: d1, rhs: d3 },
            Inst::ICmpImm { dst: ok8, ty: Ty::I64, op: ICmpOp::Eq, lhs: sum, imm: 0 },
            Inst::ZExt { dst: ok, dst_ty: Ty::I64, src_ty: Ty::I8, src: ok8 },
            Inst::Const { dst: c88, ty: Ty::I64, val: 88 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: ok, tval: c88, fval: c1 },
        ];
        fm.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        let nm = compile_fn(&fm, &t).expect("main");
        if let Some(code) = run_rosetta_code("w134_zip", &["_main", "_w134_zip"], vec![Some(nm), Some(nz)]) {
            assert_eq!(code, 88, "Rosetta 2 SSE2 ZipLo/ZipHi mismatch: {code}");
        }
    }

    /// Wave 135 x86_64 structural wins (`glam` + `hashbrown` + `blake3`):
    /// 1. `TzcntNz` for `Ctz(Or(x, 1 << 16))` (1-insn `bsfl`, 0 `SCRATCH_GPR` clobber).
    /// 2. SSSE3 `VecSplat(I8)` (`movd + pxor xmm15 + pshufb`) on `MACOS` & baseline SSE2 on `LINUX`.
    /// 3. `VecExtract(F32, lane != 0)` splats via `pshufd $(lane*0x55)` so `VecSplat(F32, ext)` is a `Mov`.
    /// 4. Class-safe `inst_touches_gpr` lets `UComi + SetFcc(Gt) -> RAX` + `FltBin(XMM0)` + `Test(RAX) + CMov` fuse.
    #[test]
    fn wave135_x64_tzcnt_nz_ssse3_splat_f32_extract_and_xmm0_cmov_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget, FCmpOp, FltBinOp, VecBinOp, VecElem};

        let t = X64Target::MACOS;

        // 1. Class-safe `inst_touches_gpr`: `SetFcc(Gt) -> RAX` across `FltBin(FMul, XMM0, XMM1)` + `Test(RAX) + CMov`.
        let mut mfp = mir::X64Func::test_new(
            1,
            vec![mir::X64Block::test_new(vec![
                mir::X64Inst::UComi { is64: false, lhs: mir::X64Reg::phys(1), rhs: mir::X64Reg::phys(2) },
                mir::X64Inst::SetFcc { dst: mir::X64Reg::phys(mir::RAX), op: FCmpOp::Gt },
                mir::X64Inst::FltBin {
                    dst: mir::X64Reg::phys(0),
                    is64: false,
                    op: FltBinOp::FMul,
                    lhs: mir::X64Reg::phys(0),
                    rhs: mir::X64Reg::phys(1),
                },
                mir::X64Inst::Test { is64: false, lhs: mir::X64Reg::phys(mir::RAX), rhs: mir::X64Reg::phys(mir::RAX) },
                mir::X64Inst::CMov {
                    dst: mir::X64Reg::phys(mir::RDX),
                    is64: true,
                    cc: mir::X64Cc::Ne,
                    fval: mir::X64Reg::phys(mir::RDX),
                    tval: mir::X64Reg::phys(mir::RDI),
                },
                mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RDX, ret_xmm_mask: 1 },
            ])],
            X64Features::MACOS,
        );
        peep::run(&mut mfp);
        let ins = &mfp.blocks[0].insts;
        assert!(
            !ins.iter().any(|i| matches!(i, mir::X64Inst::SetFcc { .. } | mir::X64Inst::Test { .. })),
            "XMM0 FltBin must not block SetFcc(RAX)+Test(RAX)+CMov fusion: {ins:?}"
        );
        assert!(ins.iter().any(|i| matches!(i, mir::X64Inst::CMov { cc: mir::X64Cc::A, .. })));

        // 2. Kernel testing `TzcntNz`, SSSE3 `VecSplat(I8)`, and `VecExtract(F32, 2) -> VecSplat(F32)` reuse!
        let mut fk = SsaFn::new(1, "_w135_kern".into());
        let b0 = fk.new_block();
        let [p_in, p_b, p_m] = new_vals(&mut fk, Ty::I64);
        let m16 = fk.new_val(Ty::I32);
        let m16_z = fk.new_val(Ty::I32);
        let m16_or = fk.new_val(Ty::I32);
        let m16_rb = fk.new_val(Ty::I32);
        let ctz_r = fk.new_val(Ty::I32);
        let ctz_z = fk.new_val(Ty::I64);
        let b8 = fk.new_val(Ty::I8);
        let [v_splat, v_f, v_e2s, v_prod] = new_vals(&mut fk, Ty::V128);
        let f2 = fk.new_val(Ty::F32);
        let f_out = fk.new_val(Ty::F32);
        let f_bits = fk.new_val(Ty::I32);
        let [f_z, sb_lo, sum1, out] = new_vals(&mut fk, Ty::I64);
        fk.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_in),
            (AbiReg::Gpr(1), Ty::I64, p_b),
            (AbiReg::Gpr(2), Ty::I64, p_m),
        ];
        fk.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_m, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            // Tagged non-zero I16 Ctz (`Clz(Rbit(Or(x, 1<<16)))`) -> `TzcntNz`!
            Inst::Trunc { dst: m16, dst_ty: Ty::I32, src_ty: Ty::I64, src: p_m },
            Inst::IntBinImm { dst: m16_z, ty: Ty::I32, op: IntBinOp::And, lhs: m16, imm: 0xFFFF },
            Inst::IntBinImm { dst: m16_or, ty: Ty::I32, op: IntBinOp::Or, lhs: m16_z, imm: 0x1_0000 },
            Inst::IntUn { dst: m16_rb, ty: Ty::I32, op: IntUnOp::Rbit, src: m16_or },
            Inst::IntUn { dst: ctz_r, ty: Ty::I32, op: IntUnOp::Clz, src: m16_rb },
            Inst::ZExt { dst: ctz_z, dst_ty: Ty::I64, src_ty: Ty::I32, src: ctz_r },
            // SSSE3 `VecSplat(I8)`!
            Inst::Trunc { dst: b8, dst_ty: Ty::I8, src_ty: Ty::I64, src: p_b },
            Inst::VecSplat { dst: v_splat, elem: VecElem::I8, src: b8 },
            Inst::VecExtract { dst: sb_lo, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_splat, lane: 0 },
            // `VecExtract(F32, 2)` + `VecSplat(F32)` must reuse already-splatted lane 2 (0 extra `VecSplat`!).
            Inst::VecLoad { dst: v_f, ptr: p_in, off: 0 },
            Inst::VecExtract { dst: f2, dst_ty: Ty::F32, elem: VecElem::F32, vec: v_f, lane: 2 },
            Inst::VecSplat { dst: v_e2s, elem: VecElem::F32, src: f2 },
            Inst::VecBin { dst: v_prod, elem: VecElem::F32, op: VecBinOp::FMul, lhs: v_f, rhs: v_e2s },
            Inst::VecExtract { dst: f_out, dst_ty: Ty::F32, elem: VecElem::F32, vec: v_prod, lane: 3 },
            Inst::Bitcast { dst: f_bits, dst_ty: Ty::I32, src: f_out },
            Inst::ZExt { dst: f_z, dst_ty: Ty::I64, src_ty: Ty::I32, src: f_bits },
            Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Xor, lhs: sb_lo, rhs: f_z },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: sum1, rhs: ctz_z },
        ];
        fk.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        let mut mf = isel::select_fn(&fk, &t).expect("isel w135");
        regalloc::allocate(&mut mf);
        peep::run(&mut mf);
        let all: Vec<&mir::X64Inst> = mf.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        assert!(
            all.iter().any(|i| matches!(i, mir::X64Inst::Unary { op: mir::X64UnaryOp::TzcntNz, .. })),
            "Or(_, 1<<16) + Ctz must emit TzcntNz: {all:?}"
        );
        assert!(
            !all.iter().any(|i| matches!(i, mir::X64Inst::VecSplat { elem: VecElem::F32, .. })),
            "VecSplat(F32, VecExtract(F32, 2)) must reuse splatted pshufd without a second VecSplat: {all:?}"
        );
        let _nk_lin = compile_fn(&fk, &X64Target::LINUX).expect("compile w135 linux sse2");
        let nk = compile_fn(&fk, &t).expect("compile w135 macos ssse3");

        // Live Rosetta 2 verification: floats [1.0, 2.0, 3.0, 5.0] -> lane2*lane3 = 15.0f32 (0x4170_0000);
        // byte 0x5A splatted -> 0x5A5A_5A5A_5A5A_5A5A; mask 0 -> ctz(0x10000) = 16; mask 0x0080 -> ctz = 7.
        let mut fm = SsaFn::new(0, "_main".into());
        let bm = fm.new_block();
        let sf = fm.new_slot(16, 16, 0);
        let pf = fm.new_val(Ty::Ptr);
        let [fv0, fv1, c5a, cm0, cm80, r0, r1, e0, e1, d0, d1, dsum, ok, c77, c1, ret] = new_vals(&mut fm, Ty::I64);
        let ok8 = fm.new_val(Ty::I8);
        let exp0 = (0x5A5A_5A5A_5A5A_5A5Au64 ^ (15.0f32.to_bits() as u64)).wrapping_add(16);
        let exp1 = (0x5A5A_5A5A_5A5A_5A5Au64 ^ (15.0f32.to_bits() as u64)).wrapping_add(7);
        let fl0 = (1.0f32.to_bits() as u64) | ((2.0f32.to_bits() as u64) << 32);
        let fl1 = (3.0f32.to_bits() as u64) | ((5.0f32.to_bits() as u64) << 32);
        fm.blocks[bm.index()].insts = vec![
            Inst::StackAddr { dst: pf, slot: sf, off: 0 },
            Inst::Const { dst: fv0, ty: Ty::I64, val: fl0 },
            Inst::Const { dst: fv1, ty: Ty::I64, val: fl1 },
            Inst::Store { ty: Ty::I64, ptr: pf, off: 0, val: fv0 },
            Inst::Store { ty: Ty::I64, ptr: pf, off: 8, val: fv1 },
            Inst::Const { dst: c5a, ty: Ty::I64, val: 0x5A },
            Inst::Const { dst: cm0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: cm80, ty: Ty::I64, val: 0x80 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pf),
                    (AbiReg::Gpr(1), Ty::I64, c5a),
                    (AbiReg::Gpr(2), Ty::I64, cm0),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pf),
                    (AbiReg::Gpr(1), Ty::I64, c5a),
                    (AbiReg::Gpr(2), Ty::I64, cm80),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: e0, ty: Ty::I64, val: exp0 },
            Inst::Const { dst: e1, ty: Ty::I64, val: exp1 },
            Inst::IntBin { dst: d0, ty: Ty::I64, op: IntBinOp::Xor, lhs: r0, rhs: e0 },
            Inst::IntBin { dst: d1, ty: Ty::I64, op: IntBinOp::Xor, lhs: r1, rhs: e1 },
            Inst::IntBin { dst: dsum, ty: Ty::I64, op: IntBinOp::Or, lhs: d0, rhs: d1 },
            Inst::ICmpImm { dst: ok8, ty: Ty::I64, op: ICmpOp::Eq, lhs: dsum, imm: 0 },
            Inst::ZExt { dst: ok, dst_ty: Ty::I64, src_ty: Ty::I8, src: ok8 },
            Inst::Const { dst: c77, ty: Ty::I64, val: 77 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: ok, tval: c77, fval: c1 },
        ];
        fm.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        let nm = compile_fn(&fm, &t).expect("main");
        if let Some(code) = run_rosetta_code("w135_x64", &["_main", "_w135_kern"], vec![Some(nm), Some(nk)]) {
            assert_eq!(code, 77, "Rosetta 2 Wave 135 kernel mismatch: {code}");
        }
    }

    /// Wave 135 Part 2 regressions + live Rosetta 2 verification:
    /// 1. `compute_vec_lo64_only` monotone fixpoint across a 12-deep `VecBin` chain (upper 64 bits MUST stay intact!).
    /// 2. `VecSplat(I32, VecExtract(I32, v, 0..=3))` -> 1-insn `pshufd` (ZERO `pextrd`/`movd` crossings!).
    /// 3. `VecRot32Imm(16)` emits 1-insn SSSE3 `pshufb [rip+mask]` (`pshufb: true`).
    /// 4. `peep` forwards `Store(Spill, xmm15)` into `VecBinMem(Spill)` -> `VecBin` + deletes dead spill store,
    ///    and coalesces `Mov(r11, rbx); AluMem(r11, Add, r11, [rdi-8]); Mov(rbx, r11)` -> 1-insn `AluMem(rbx)`.
    #[test]
    fn wave135_x64_lo64_deep_chain_splat_extract_i32_pshufb16_and_spill_fwd_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget, VecBinOp, VecElem, VecUnOp};

        let t = X64Target::MACOS;

        // 1. Peephole unit check: `Store(Spill, xmm15)` -> `VecBinMem(Spill)` forwarding + dead spill-store deletion
        //    AND `Mov(r11, rbx); AluMem(r11, Add, r11, [rdi-8]); Mov(rbx, r11)` -> 1-insn `AluMem(rbx)`.
        let mut mfp = mir::X64Func::test_new(
            1,
            vec![mir::X64Block::test_new(vec![
                mir::X64Inst::VecBin {
                    dst: mir::X64Reg::phys(mir::SCRATCH_XMM),
                    elem: VecElem::I32,
                    op: VecBinOp::Add,
                    lhs: mir::X64Reg::phys(mir::SCRATCH_XMM),
                    rhs: mir::X64Reg::phys(0),
                },
                mir::X64Inst::Store {
                    src: mir::X64Reg::phys(mir::SCRATCH_XMM),
                    size: mir::X64MemSize::V128,
                    mem: mir::X64Mem::Spill { off: 16 },
                },
                mir::X64Inst::VecBinMem {
                    dst: mir::X64Reg::phys(1),
                    elem: VecElem::I32,
                    op: VecBinOp::Xor,
                    lhs: mir::X64Reg::phys(1),
                    mem: mir::X64Mem::Spill { off: 16 },
                },
                mir::X64Inst::Mov {
                    dst: mir::X64Reg::phys(mir::SCRATCH_GPR),
                    src: mir::X64Reg::phys(mir::RBX),
                    class: mir::X64RegClass::Gpr,
                },
                mir::X64Inst::AluMem {
                    dst: mir::X64Reg::phys(mir::SCRATCH_GPR),
                    is64: true,
                    op: mir::X64AluOp::Add,
                    lhs: mir::X64Reg::phys(mir::SCRATCH_GPR),
                    mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: -8 },
                },
                mir::X64Inst::Mov {
                    dst: mir::X64Reg::phys(mir::RBX),
                    src: mir::X64Reg::phys(mir::SCRATCH_GPR),
                    class: mir::X64RegClass::Gpr,
                },
                mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RBX, ret_xmm_mask: 1 << 1 },
            ])],
            X64Features::MACOS,
        );
        peep::run(&mut mfp);
        let ins = &mfp.blocks[0].insts;
        assert!(
            !ins.iter().any(|i| matches!(i, mir::X64Inst::VecBinMem { .. } | mir::X64Inst::Store { .. })),
            "spill_cache must forward Store(Spill, xmm15) into VecBinMem and delete dead spill store: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(
                i,
                mir::X64Inst::AluMem { dst, lhs, .. } if *dst == mir::X64Reg::phys(mir::RBX) && *lhs == *dst
            )) && !ins.iter().any(|i| matches!(i, mir::X64Inst::Mov { .. })),
            "SCRATCH_GPR mini-chain must collapse Mov(r11,rbx)+AluMem(r11)+Mov(rbx,r11) into AluMem(rbx): {ins:?}"
        );

        // 2. 12-deep `VecBin` chain from `VecSplat(I64)` (tests monotone `compute_vec_lo64_only` fixpoint!)
        //    + `VecSplat(I32, VecExtract(I32, v, 0..=3))` + `VecRot32Imm(16, pshufb: true)`.
        let mut fk = SsaFn::new(1, "_w135_deep".into());
        let b0 = fk.new_block();
        let [p_seed, p_in] = new_vals(&mut fk, Ty::I64);
        fk.params = vec![(AbiReg::Gpr(0), Ty::I64, p_seed), (AbiReg::Gpr(1), Ty::Ptr, p_in)];
        let v_seed = fk.new_val(Ty::V128);
        let v_step = fk.new_val(Ty::V128);
        let mut insts = vec![
            Inst::Param { dst: p_seed, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::VecSplat { dst: v_seed, elem: VecElem::I64, src: p_seed },
            Inst::VecLoad { dst: v_step, ptr: p_in, off: 0 },
        ];
        let mut cur = v_seed;
        for _ in 0..12 {
            let nxt = fk.new_val(Ty::V128);
            insts.push(Inst::VecBin { dst: nxt, elem: VecElem::I32, op: VecBinOp::Add, lhs: cur, rhs: v_step });
            cur = nxt;
        }
        // `VecSplat(I32, VecExtract(I32, cur, 1))` & `lane 3`, plus `rotr16`!
        let [e1, e3] = new_vals(&mut fk, Ty::I32);
        let [s1, s3, comb, shl16, shr16, rot16] = new_vals(&mut fk, Ty::V128);
        let hi64 = fk.new_val(Ty::I64);
        insts.extend([
            Inst::VecExtract { dst: e1, dst_ty: Ty::I32, elem: VecElem::I32, vec: cur, lane: 1 },
            Inst::VecExtract { dst: e3, dst_ty: Ty::I32, elem: VecElem::I32, vec: cur, lane: 3 },
            Inst::VecSplat { dst: s1, elem: VecElem::I32, src: e1 },
            Inst::VecSplat { dst: s3, elem: VecElem::I32, src: e3 },
            Inst::VecBin { dst: comb, elem: VecElem::I32, op: VecBinOp::Xor, lhs: s1, rhs: s3 },
            Inst::VecUn { dst: shl16, elem: VecElem::I32, op: VecUnOp::ShlImm(16), src: comb },
            Inst::VecUn { dst: shr16, elem: VecElem::I32, op: VecUnOp::UShrImm(16), src: comb },
            Inst::VecBin { dst: rot16, elem: VecElem::I32, op: VecBinOp::Or, lhs: shl16, rhs: shr16 },
            Inst::VecExtract { dst: hi64, dst_ty: Ty::I64, elem: VecElem::I64, vec: rot16, lane: 1 },
        ]);
        fk.blocks[b0.index()].insts = insts;
        fk.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hi64)]);

        let mut mf = isel::select_fn(&fk, &t).expect("isel w135_deep");
        regalloc::allocate(&mut mf);
        peep::run(&mut mf);
        let all: Vec<&mir::X64Inst> = mf.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        assert!(
            all.iter().any(|i| matches!(i, mir::X64Inst::VecRot32Imm { ror_amt: 16, pshufb: true, .. })),
            "SSSE3 VecRot32Imm(16) must use 1-insn pshufb: {all:?}"
        );
        assert!(
            !all.iter().any(|i| matches!(i, mir::X64Inst::VecExtract { elem: VecElem::I32, .. })),
            "VecSplat(I32, VecExtract(I32, ...)) must stay in XMM (0 pextrd): {all:?}"
        );
        let nk = compile_fn(&fk, &t).expect("compile w135_deep");

        // Reference math: seed = 0x0002_0001_0004_0003u64 -> lanes [0x0004_0003, 0x0002_0001, 0x0004_0003, 0x0002_0001]
        // step = [1, 2, 3, 4]; after 12 adds:
        // lane1 = 0x0002_0001 + 24 = 0x0002_0019, lane3 = 0x0002_0001 + 48 = 0x0002_0031.
        // xor = 0x0000_0028, rotr16 = 0x0028_0000 -> hi64 = 0x0028_0000_0028_0000!
        let seed_val = 0x0002_0001_0004_0003u64;
        let exp_lane = ((0x0002_0001u32 + 24) ^ (0x0002_0001u32 + 48)).rotate_right(16) as u64;
        let exp_hi64 = exp_lane | (exp_lane << 32);
        let mut fm = SsaFn::new(0, "_main".into());
        let bm = fm.new_block();
        let sv = fm.new_slot(16, 16, 0);
        let pv = fm.new_val(Ty::Ptr);
        let [st0, st1, cs, got, exp, diff, ok, c55, c1, ret] = new_vals(&mut fm, Ty::I64);
        let ok8 = fm.new_val(Ty::I8);
        fm.blocks[bm.index()].insts = vec![
            Inst::StackAddr { dst: pv, slot: sv, off: 0 },
            Inst::Const { dst: st0, ty: Ty::I64, val: 1u64 | (2u64 << 32) },
            Inst::Const { dst: st1, ty: Ty::I64, val: 3u64 | (4u64 << 32) },
            Inst::Store { ty: Ty::I64, ptr: pv, off: 0, val: st0 },
            Inst::Store { ty: Ty::I64, ptr: pv, off: 8, val: st1 },
            Inst::Const { dst: cs, ty: Ty::I64, val: seed_val },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, cs), (AbiReg::Gpr(1), Ty::Ptr, pv)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, got)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: exp, ty: Ty::I64, val: exp_hi64 },
            Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Xor, lhs: got, rhs: exp },
            Inst::ICmpImm { dst: ok8, ty: Ty::I64, op: ICmpOp::Eq, lhs: diff, imm: 0 },
            Inst::ZExt { dst: ok, dst_ty: Ty::I64, src_ty: Ty::I8, src: ok8 },
            Inst::Const { dst: c55, ty: Ty::I64, val: 55 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: ok, tval: c55, fval: c1 },
        ];
        fm.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        let nm = compile_fn(&fm, &t).expect("main");
        if let Some(code) = run_rosetta_code("w135_deep", &["_main", "_w135_deep"], vec![Some(nm), Some(nk)]) {
            assert_eq!(code, 55, "Rosetta 2 Wave 135 deep/pshufb16/splat-extract mismatch: {code}");
        }
    }

    /// Wave 136 Part 1 regressions + live Rosetta 2 verification:
    /// 1. 1-insn PC-relative `[rip + disp32]` `FltUn(FNeg)`, `VecUn(F32|F64, Abs|Neg)`, and `VecUn(I8, Shl|UShr|SShr)`
    ///    with `(false, false)` scratch use (0 `r11`/`xmm15` clobbers, RFLAGS-preserving `FNeg`).
    /// 2. `VecBin(And, VecUn(Not, a), b)` -> 1-insn SSE2 `VecAndNot` (`pandn`).
    /// 3. `VecReduceAdd(I8)` -> 6-insn baseline SSE2 `psadbw` wrapping byte reduction.
    #[test]
    fn wave136_x64_rip_const_vec_un_fneg_pandn_psadbw_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget, FltUnOp, VecBinOp, VecElem, VecUnOp};

        let t = X64Target::MACOS;

        // Verify precise `scratch_use()` invariants on `mir::X64Inst`.
        let r0 = mir::X64Reg::phys(0);
        let r1 = mir::X64Reg::phys(1);
        assert_eq!(
            mir::X64Inst::FltUn { dst: r0, is64: true, op: FltUnOp::FNeg, src: r1 }.scratch_use(),
            (false, false)
        );
        for (elem, op) in [
            (VecElem::I8, VecUnOp::ShlImm(3)),
            (VecElem::I8, VecUnOp::UShrImm(4)),
            (VecElem::I8, VecUnOp::SShrImm(2)),
            (VecElem::I32, VecUnOp::ShlImm(5)),
            (VecElem::F32, VecUnOp::Abs),
            (VecElem::F32, VecUnOp::Neg),
            (VecElem::F64, VecUnOp::Abs),
            (VecElem::F64, VecUnOp::Neg),
        ] {
            assert_eq!(
                mir::X64Inst::VecUn { dst: r0, elem, op, src: r0 }.scratch_use(),
                (false, false),
                "expected zero scratch clobber for ({elem:?}, {op:?})"
            );
        }
        assert_eq!(
            mir::X64Inst::VecReduceAdd { dst: r0, elem: VecElem::F32, vec: r1 }.scratch_use(),
            (false, true)
        );

        // Kernel `_w136_k1(ptr_a, ptr_b, f_in: f64) -> i64`:
        // - `va = load(ptr_a)`, `vb = load(ptr_b)`
        // - `andn = (!va) & vb` -> must select `VecAndNot` (`pandn`)!
        // - `shl = (andn << 2)_i8`, `ushr = (va >>u 3)_i8`, `sshr = (vb >>s 2)_i8`
        // - `mix = (shl ^ ushr) + sshr`; `red = VecReduceAdd(I8, mix)`
        // - `vf = Neg(Abs(va_f32))` -> lane0 bitcast + `FNeg(f_in)` bitcast folded into return hash!
        let mut fk = SsaFn::new(1, "_w136_k1".into());
        let b0 = fk.new_block();
        let [pa, pb] = new_vals(&mut fk, Ty::Ptr);
        let fin = fk.new_val(Ty::F64);
        fk.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb), (AbiReg::Fpr(0), Ty::F64, fin)];
        let [va, vb, nva, andn, shl, ushr, sshr, x1, mix, vabs, vneg] = new_vals(&mut fk, Ty::V128);
        let red = fk.new_val(Ty::I8);
        let [red64, f64b, vf_lo, f32_64, t1, res, out_res] = new_vals(&mut fk, Ty::I64);
        let fneg = fk.new_val(Ty::F64);
        let vf0 = fk.new_val(Ty::F32);
        let vf0_i = fk.new_val(Ty::I32);
        fk.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: fin, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            Inst::VecLoad { dst: va, ptr: pa, off: 0 },
            Inst::VecLoad { dst: vb, ptr: pb, off: 0 },
            Inst::VecUn { dst: nva, elem: VecElem::I8, op: VecUnOp::Not, src: va },
            Inst::VecBin { dst: andn, elem: VecElem::I8, op: VecBinOp::And, lhs: nva, rhs: vb },
            Inst::VecUn { dst: shl, elem: VecElem::I8, op: VecUnOp::ShlImm(2), src: andn },
            Inst::VecUn { dst: ushr, elem: VecElem::I8, op: VecUnOp::UShrImm(3), src: va },
            Inst::VecUn { dst: sshr, elem: VecElem::I8, op: VecUnOp::SShrImm(2), src: vb },
            Inst::VecBin { dst: x1, elem: VecElem::I8, op: VecBinOp::Xor, lhs: shl, rhs: ushr },
            Inst::VecBin { dst: mix, elem: VecElem::I8, op: VecBinOp::Add, lhs: x1, rhs: sshr },
            Inst::VecReduceAdd { dst: red, dst_ty: Ty::I8, elem: VecElem::I8, vec: mix },
            Inst::ZExt { dst: red64, dst_ty: Ty::I64, src_ty: Ty::I8, src: red },
            Inst::VecUn { dst: vabs, elem: VecElem::F32, op: VecUnOp::Abs, src: va },
            Inst::VecUn { dst: vneg, elem: VecElem::F32, op: VecUnOp::Neg, src: vabs },
            Inst::VecExtract { dst: vf0, dst_ty: Ty::F32, elem: VecElem::F32, vec: vneg, lane: 0 },
            Inst::Bitcast { dst: vf0_i, dst_ty: Ty::I32, src: vf0 },
            Inst::ZExt { dst: f32_64, dst_ty: Ty::I64, src_ty: Ty::I32, src: vf0_i },
            Inst::FltUn { dst: fneg, ty: Ty::F64, op: FltUnOp::FNeg, src: fin },
            Inst::Bitcast { dst: f64b, dst_ty: Ty::I64, src: fneg },
            Inst::VecExtract { dst: vf_lo, dst_ty: Ty::I64, elem: VecElem::I64, vec: vneg, lane: 1 },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Xor, lhs: red64, rhs: f32_64 },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Xor, lhs: t1, rhs: f64b },
            Inst::IntBin { dst: out_res, ty: Ty::I64, op: IntBinOp::Xor, lhs: res, rhs: vf_lo },
        ];
        fk.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_res)]);

        let mut mf = isel::select_fn(&fk, &t).expect("isel w136_k1");
        assert!(regalloc::allocate(&mut mf));
        peep::run(&mut mf);
        assert_eq!(check::undefined_read(&mf), None);
        assert_eq!(check::lost_flags(&mf), None);
        let all: Vec<&mir::X64Inst> = mf.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        assert!(
            all.iter().any(|i| matches!(i, mir::X64Inst::VecAndNot { .. })),
            "VecBin(And, VecUn(Not, a), b) must fold into 1-insn VecAndNot (pandn): {all:?}"
        );
        assert!(
            !all.iter().any(|i| matches!(i, mir::X64Inst::VecUn { op: VecUnOp::Not, .. })),
            "fused VecUn(Not) must not survive alongside VecAndNot: {all:?}"
        );
        let nk = compile_fn(&fk, &t).expect("compile w136_k1");

        // Reference computation on concrete 16-byte inputs (incl. negative bytes `0x80..0xFF`!).
        let a_bytes: [u8; 16] = [
            0x00, 0x00, 0xC0, 0xBF, // -1.5f32
            0x12, 0x85, 0xF1, 0x40,
            0xAA, 0x55, 0x80, 0x7F,
            0xFF, 0x01, 0x99, 0x3C,
        ];
        let b_bytes: [u8; 16] = [
            0x81, 0xF0, 0x33, 0x7E,
            0xC4, 0x22, 0x9B, 0x08,
            0xE7, 0x61, 0xA2, 0x4D,
            0x80, 0xFF, 0x11, 0xD5,
        ];
        let mut exp_red = 0u8;
        for i in 0..16 {
            let an = (!a_bytes[i]) & b_bytes[i];
            let sh = an << 2;
            let us = a_bytes[i] >> 3;
            let ss = ((b_bytes[i] as i8) >> 2) as u8;
            exp_red = exp_red.wrapping_add((sh ^ us).wrapping_add(ss));
        }
        let f0 = -f32::from_le_bytes(a_bytes[0..4].try_into().unwrap()).abs();
        let f2 = -f32::from_le_bytes(a_bytes[8..12].try_into().unwrap()).abs();
        let f3 = -f32::from_le_bytes(a_bytes[12..16].try_into().unwrap()).abs();
        let exp_vf_lo = (f2.to_bits() as u64) | ((f3.to_bits() as u64) << 32);
        let fin_val = 42.25f64;
        let exp_hash = (exp_red as u64) ^ (f0.to_bits() as u64) ^ (-fin_val).to_bits() ^ exp_vf_lo;

        let mut fm = SsaFn::new(0, "_main".into());
        let bm = fm.new_block();
        let sa = fm.new_slot(16, 16, 0);
        let sb = fm.new_slot(16, 16, 0);
        let [p_a, p_b] = new_vals(&mut fm, Ty::Ptr);
        let f_arg = fm.new_val(Ty::F64);
        let [a0, a1, b0v, b1v, got, exp, diff, ok, c66, c1, ret] = new_vals(&mut fm, Ty::I64);
        let ok8 = fm.new_val(Ty::I8);
        fm.blocks[bm.index()].insts = vec![
            Inst::StackAddr { dst: p_a, slot: sa, off: 0 },
            Inst::StackAddr { dst: p_b, slot: sb, off: 0 },
            Inst::Const { dst: a0, ty: Ty::I64, val: u64::from_le_bytes(a_bytes[0..8].try_into().unwrap()) },
            Inst::Const { dst: a1, ty: Ty::I64, val: u64::from_le_bytes(a_bytes[8..16].try_into().unwrap()) },
            Inst::Store { ty: Ty::I64, ptr: p_a, off: 0, val: a0 },
            Inst::Store { ty: Ty::I64, ptr: p_a, off: 8, val: a1 },
            Inst::Const { dst: b0v, ty: Ty::I64, val: u64::from_le_bytes(b_bytes[0..8].try_into().unwrap()) },
            Inst::Const { dst: b1v, ty: Ty::I64, val: u64::from_le_bytes(b_bytes[8..16].try_into().unwrap()) },
            Inst::Store { ty: Ty::I64, ptr: p_b, off: 0, val: b0v },
            Inst::Store { ty: Ty::I64, ptr: p_b, off: 8, val: b1v },
            Inst::Const { dst: f_arg, ty: Ty::F64, val: fin_val.to_bits() },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, p_a),
                    (AbiReg::Gpr(1), Ty::Ptr, p_b),
                    (AbiReg::Fpr(0), Ty::F64, f_arg),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, got)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: exp, ty: Ty::I64, val: exp_hash },
            Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Xor, lhs: got, rhs: exp },
            Inst::ICmpImm { dst: ok8, ty: Ty::I64, op: ICmpOp::Eq, lhs: diff, imm: 0 },
            Inst::ZExt { dst: ok, dst_ty: Ty::I64, src_ty: Ty::I8, src: ok8 },
            Inst::Const { dst: c66, ty: Ty::I64, val: 66 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: ok, tval: c66, fval: c1 },
        ];
        fm.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        let nm = compile_fn(&fm, &t).expect("main");
        if let Some(code) = run_rosetta_code("w136_k1", &["_main", "_w136_k1"], vec![Some(nm), Some(nk)]) {
            assert_eq!(code, 66, "Rosetta 2 Wave 136 rip-const/pandn/psadbw mismatch: {code}");
        }
    }

    /// Wave 136 Part 2 regressions + live Rosetta 2 verification:
    /// 1. `promote_hot_loop_xmm_spills` promotes call-spilled `V128` needle/mask spills inside a compact
    ///    call-free hot SIMD loop into dead caller-saved XMMs (`0` spill accesses in inner loop!).
    /// 2. `peep`: 2-address XMM mini-chain coalescing (`Mov+VecBinMem+Mov -> VecBinMem`), 4-inst lookback
    ///    interleaved `Load(V128, Spill)` -> `VecBinMem`, and 2-inst XMM+GPR `fuse_macro_op_jcc` (`PTest + Jcc`).
    /// 3. High-pressure 17-vector `blake3`-style `rot12`/`rot16`/`paddd`/`pxor` kernel exercising `VecRot32Imm`
    ///    `prepare_tied` + scratch-aware XMM spill weights, verified bit-exact live on Rosetta 2!
    #[test]
    fn wave136_x64_xmm_loop_spill_promo_peep_and_blake3_pressure_live_rosetta() {
        use crate::ir::{CallInfo, CallTarget, VecBinOp, VecElem, VecUnOp};

        // 1. Hot-loop `V128` XMM spill promotion across an outer call.
        let mut mf_promo = mir::X64Func::test_new(1, Vec::new(), X64Features::MACOS);
        mf_promo.has_calls = true;
        let ptr = mf_promo.new_vreg(mir::X64RegClass::Gpr);
        let cnt = mf_promo.new_vreg(mir::X64RegClass::Gpr);
        let needle = mf_promo.new_vreg(mir::X64RegClass::Xmm);
        let acc = mf_promo.new_vreg(mir::X64RegClass::Xmm);
        let chunk = mf_promo.new_vreg(mir::X64RegClass::Xmm);
        let xored = mf_promo.new_vreg(mir::X64RegClass::Xmm);
        let next_acc = mf_promo.new_vreg(mir::X64RegClass::Xmm);
        let next_ptr = mf_promo.new_vreg(mir::X64RegClass::Gpr);
        let next_cnt = mf_promo.new_vreg(mir::X64RegClass::Gpr);
        let b0 = mir::X64Block {
            insts: vec![
                mir::X64Inst::Mov { dst: ptr, src: mir::X64Reg::phys(mir::RDI), class: mir::X64RegClass::Gpr },
                mir::X64Inst::Mov { dst: cnt, src: mir::X64Reg::phys(mir::RSI), class: mir::X64RegClass::Gpr },
                mir::X64Inst::Mov { dst: needle, src: mir::X64Reg::phys(0), class: mir::X64RegClass::Xmm },
                mir::X64Inst::VecConst { dst: acc, all_ones: false },
                // Outer call forces `needle` and `acc` to spill under SysV AMD64!
                mir::X64Inst::Call {
                    target: mir::X64CallTarget::Direct(2),
                    arg_gpr_mask: 0,
                    arg_xmm_mask: 0,
                    ret_gpr_mask: 0,
                    ret_xmm_mask: 0,
                    clobber_gpr: mir::CALLER_SAVED_GPR_MASK,
                    clobber_xmm: mir::CALLER_SAVED_XMM_MASK,
                    lpad: None,
                    lpad_catch: false,
                },
                mir::X64Inst::Jmp(1),
            ],
            succs: vec![1],
            loop_depth: 0,
            is_cold: false,
        };
        let b1 = mir::X64Block {
            insts: vec![
                mir::X64Inst::Load {
                    dst: chunk,
                    size: mir::X64MemSize::V128,
                    mem: mir::X64Mem::BaseDisp { base: ptr, disp: 0 },
                },
                mir::X64Inst::VecBin { dst: xored, elem: VecElem::I8, op: VecBinOp::Xor, lhs: chunk, rhs: needle },
                mir::X64Inst::VecBin { dst: next_acc, elem: VecElem::I32, op: VecBinOp::Add, lhs: acc, rhs: xored },
                mir::X64Inst::Lea { dst: next_ptr, mem: mir::X64Mem::BaseDisp { base: ptr, disp: 16 } },
                mir::X64Inst::AluImm { dst: next_cnt, is64: true, op: mir::X64AluOp::Sub, lhs: cnt, imm: 1 },
                mir::X64Inst::ParCopy(vec![
                    mir::X64CopyMove { dst: ptr, src: next_ptr, class: mir::X64RegClass::Gpr },
                    mir::X64CopyMove { dst: cnt, src: next_cnt, class: mir::X64RegClass::Gpr },
                    mir::X64CopyMove { dst: acc, src: next_acc, class: mir::X64RegClass::Xmm },
                ]),
                mir::X64Inst::Test { is64: true, lhs: cnt, rhs: cnt },
                mir::X64Inst::Jcc { cc: mir::X64Cc::Ne, target: 1 },
                mir::X64Inst::Jmp(2),
            ],
            succs: vec![1, 2],
            loop_depth: 1,
            is_cold: false,
        };
        let b2 = mir::X64Block {
            insts: vec![
                // Use `needle` again after the loop so it stays live across the outer call and loop!
                mir::X64Inst::VecBin { dst: acc, elem: VecElem::I32, op: VecBinOp::Xor, lhs: acc, rhs: needle },
                mir::X64Inst::Mov { dst: mir::X64Reg::phys(0), src: acc, class: mir::X64RegClass::Xmm },
                mir::X64Inst::Ret { ret_gpr_mask: 0, ret_xmm_mask: 1 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        };
        mf_promo.blocks = vec![b0, b1, b2];
        assert!(regalloc::allocate(&mut mf_promo));
        peep::run(&mut mf_promo);
        assert_eq!(check::undefined_read(&mf_promo), None);
        assert_eq!(check::lost_flags(&mf_promo), None);
        let jcc_pos = mf_promo.blocks[1]
            .insts
            .iter()
            .position(|i| matches!(i, mir::X64Inst::Jcc { target: 1, .. }))
            .expect("loop backedge Jcc in b1");
        let loop_spills = mf_promo.blocks[1].insts[..=jcc_pos]
            .iter()
            .filter(|i| {
                matches!(
                    i,
                    mir::X64Inst::Load { mem: mir::X64Mem::Spill { .. }, .. }
                        | mir::X64Inst::Store { mem: mir::X64Mem::Spill { .. }, .. }
                        | mir::X64Inst::VecBinMem { mem: mir::X64Mem::Spill { .. }, .. }
                )
            })
            .count();
        assert_eq!(
            loop_spills, 0,
            "promote_hot_loop_xmm_spills must remove all V128 spill traffic inside b1 loop body: {:?}",
            mf_promo.blocks[1].insts
        );
        assert!(emit::emit_fn(&mf_promo).is_some());

        // 2. Peephole unit check: XMM mini-chain coalescing + 4-inst lookback `Load(V128) -> VecBinMem`
        //    + `PTest` macro-op hoist.
        let mut mfp = mir::X64Func::test_new(
            2,
            vec![
                mir::X64Block {
                    insts: vec![
                        mir::X64Inst::Load {
                            dst: mir::X64Reg::phys(4),
                            size: mir::X64MemSize::V128,
                            mem: mir::X64Mem::Spill { off: 0 },
                        },
                        mir::X64Inst::Load {
                            dst: mir::X64Reg::phys(5),
                            size: mir::X64MemSize::V128,
                            mem: mir::X64Mem::Spill { off: 16 },
                        },
                        mir::X64Inst::VecBin {
                            dst: mir::X64Reg::phys(0),
                            elem: VecElem::I32,
                            op: VecBinOp::Add,
                            lhs: mir::X64Reg::phys(0),
                            rhs: mir::X64Reg::phys(4),
                        },
                        mir::X64Inst::VecBin {
                            dst: mir::X64Reg::phys(1),
                            elem: VecElem::I32,
                            op: VecBinOp::Add,
                            lhs: mir::X64Reg::phys(1),
                            rhs: mir::X64Reg::phys(5),
                        },
                        mir::X64Inst::Mov {
                            dst: mir::X64Reg::phys(mir::SCRATCH_XMM),
                            src: mir::X64Reg::phys(2),
                            class: mir::X64RegClass::Xmm,
                        },
                        mir::X64Inst::VecBinMem {
                            dst: mir::X64Reg::phys(mir::SCRATCH_XMM),
                            elem: VecElem::I32,
                            op: VecBinOp::Xor,
                            lhs: mir::X64Reg::phys(mir::SCRATCH_XMM),
                            mem: mir::X64Mem::Spill { off: 32 },
                        },
                        mir::X64Inst::Mov {
                            dst: mir::X64Reg::phys(2),
                            src: mir::X64Reg::phys(mir::SCRATCH_XMM),
                            class: mir::X64RegClass::Xmm,
                        },
                        mir::X64Inst::PTest { vec: mir::X64Reg::phys(0) },
                        mir::X64Inst::Mov {
                            dst: mir::X64Reg::phys(3),
                            src: mir::X64Reg::phys(1),
                            class: mir::X64RegClass::Xmm,
                        },
                        mir::X64Inst::Lea {
                            dst: mir::X64Reg::phys(mir::RAX),
                            mem: mir::X64Mem::BaseDisp { base: mir::X64Reg::phys(mir::RDI), disp: 64 },
                        },
                        mir::X64Inst::Jcc { cc: mir::X64Cc::Ne, target: 1 },
                        mir::X64Inst::Ret { ret_gpr_mask: 1 << mir::RAX, ret_xmm_mask: 0x0F },
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                mir::X64Block::test_new(vec![mir::X64Inst::Ret {
                    ret_gpr_mask: 1 << mir::RAX,
                    ret_xmm_mask: 0x0F,
                }]),
            ],
            X64Features::MACOS,
        );
        mfp.frame_bytes = 64;
        mfp.frameless = true;
        peep::run(&mut mfp);
        let b0i = &mfp.blocks[0].insts;
        let n_vbm = b0i.iter().filter(|i| matches!(i, mir::X64Inst::VecBinMem { .. })).count();
        assert_eq!(n_vbm, 3, "interleaved Load(V128) + mini-chain must fold into 3 VecBinMems: {b0i:?}");
        assert!(
            b0i.iter().any(|i| matches!(
                i,
                mir::X64Inst::VecBinMem { dst, lhs, .. } if *dst == mir::X64Reg::phys(2) && *lhs == *dst
            )),
            "XMM mini-chain must coalesce directly onto xmm2: {b0i:?}"
        );
        let ptest_pos = b0i.iter().position(|i| matches!(i, mir::X64Inst::PTest { .. })).unwrap();
        let jcc_pos = b0i.iter().position(|i| matches!(i, mir::X64Inst::Jcc { .. })).unwrap();
        assert_eq!(ptest_pos + 1, jcc_pos, "fuse_macro_op_jcc must hoist Mov(Xmm)+Lea above PTest: {b0i:?}");

        // 3. Live Rosetta 2 17-vector high-pressure `blake3`-style `rot12`/`rot16`/`paddd`/`pxor` kernel!
        let t = X64Target::MACOS;
        let mut fb = SsaFn::new(1, "_w136_b3".into());
        let bb = fb.new_block();
        let p_in = fb.new_val(Ty::Ptr);
        fb.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_in)];
        let mut insts = vec![Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }];
        let mut v = Vec::with_capacity(17);
        for k in 0..17i32 {
            let vk = fb.new_val(Ty::V128);
            insts.push(Inst::VecLoad { dst: vk, ptr: p_in, off: k * 16 });
            v.push(vk);
        }
        // Two rounds updating all 16 state vecs + mixing message word `v[16]` with `rot16`, `rot12`, `rot8`, `rot7`!
        let emit_rot = |fb: &mut SsaFn, insts: &mut Vec<Inst>, src: Val, k: u8| -> Val {
            let [s_r, s_l, out] = new_vals(fb, Ty::V128);
            insts.push(Inst::VecUn { dst: s_r, elem: VecElem::I32, op: VecUnOp::UShrImm(k), src });
            insts.push(Inst::VecUn { dst: s_l, elem: VecElem::I32, op: VecUnOp::ShlImm(32 - k), src });
            insts.push(Inst::VecBin { dst: out, elem: VecElem::I32, op: VecBinOp::Or, lhs: s_r, rhs: s_l });
            out
        };
        for _ in 0..2 {
            for j in 0..4 {
                let a = fb.new_val(Ty::V128);
                insts.push(Inst::VecBin { dst: a, elem: VecElem::I32, op: VecBinOp::Add, lhs: v[j], rhs: v[16] });
                let a2 = fb.new_val(Ty::V128);
                insts.push(Inst::VecBin { dst: a2, elem: VecElem::I32, op: VecBinOp::Add, lhs: a, rhs: v[j + 4] });
                v[j] = a2;
                let x3 = fb.new_val(Ty::V128);
                insts.push(Inst::VecBin { dst: x3, elem: VecElem::I32, op: VecBinOp::Xor, lhs: v[j + 12], rhs: v[j] });
                v[j + 12] = emit_rot(&mut fb, &mut insts, x3, 16);
                let a8 = fb.new_val(Ty::V128);
                insts.push(Inst::VecBin {
                    dst: a8,
                    elem: VecElem::I32,
                    op: VecBinOp::Add,
                    lhs: v[j + 8],
                    rhs: v[j + 12],
                });
                v[j + 8] = a8;
                let x4 = fb.new_val(Ty::V128);
                insts.push(Inst::VecBin {
                    dst: x4,
                    elem: VecElem::I32,
                    op: VecBinOp::Xor,
                    lhs: v[j + 4],
                    rhs: v[j + 8],
                });
                v[j + 4] = emit_rot(&mut fb, &mut insts, x4, 12);
                let x3b = fb.new_val(Ty::V128);
                insts.push(Inst::VecBin { dst: x3b, elem: VecElem::I32, op: VecBinOp::Xor, lhs: v[j + 12], rhs: v[j] });
                v[j + 12] = emit_rot(&mut fb, &mut insts, x3b, 8);
                let x4b = fb.new_val(Ty::V128);
                insts.push(Inst::VecBin {
                    dst: x4b,
                    elem: VecElem::I32,
                    op: VecBinOp::Xor,
                    lhs: v[j + 4],
                    rhs: v[j + 8],
                });
                v[j + 4] = emit_rot(&mut fb, &mut insts, x4b, 7);
            }
        }
        let mut acc_v = v[0];
        for &vk in &v[1..16] {
            let nxt = fb.new_val(Ty::V128);
            insts.push(Inst::VecBin { dst: nxt, elem: VecElem::I32, op: VecBinOp::Xor, lhs: acc_v, rhs: vk });
            acc_v = nxt;
        }
        let [lo64, hi64, res] = new_vals(&mut fb, Ty::I64);
        insts.extend([
            Inst::VecExtract { dst: lo64, dst_ty: Ty::I64, elem: VecElem::I64, vec: acc_v, lane: 0 },
            Inst::VecExtract { dst: hi64, dst_ty: Ty::I64, elem: VecElem::I64, vec: acc_v, lane: 1 },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Xor, lhs: lo64, rhs: hi64 },
        ]);
        fb.blocks[bb.index()].insts = insts;
        fb.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        let nk = compile_fn(&fb, &t).expect("compile w136_b3");

        // Reference math for `_w136_b3`.
        let mut st = [[0u32; 4]; 17];
        for k in 0..17 {
            for lane in 0..4 {
                st[k][lane] = ((k as u32) * 0x0102_0305).wrapping_add((lane as u32) * 0x1111_1111 + 1);
            }
        }
        let init = st;
        for _ in 0..2 {
            for j in 0..4 {
                for l in 0..4 {
                    st[j][l] = st[j][l].wrapping_add(st[16][l]).wrapping_add(st[j + 4][l]);
                    st[j + 12][l] = (st[j + 12][l] ^ st[j][l]).rotate_right(16);
                    st[j + 8][l] = st[j + 8][l].wrapping_add(st[j + 12][l]);
                    st[j + 4][l] = (st[j + 4][l] ^ st[j + 8][l]).rotate_right(12);
                    st[j + 12][l] = (st[j + 12][l] ^ st[j][l]).rotate_right(8);
                    st[j + 4][l] = (st[j + 4][l] ^ st[j + 8][l]).rotate_right(7);
                }
            }
        }
        let mut acc_ref = [0u32; 4];
        for k in 0..16 {
            for l in 0..4 {
                acc_ref[l] ^= st[k][l];
            }
        }
        let exp_b3 = ((acc_ref[0] as u64) | ((acc_ref[1] as u64) << 32))
            ^ ((acc_ref[2] as u64) | ((acc_ref[3] as u64) << 32));

        let mut fm = SsaFn::new(0, "_main".into());
        let bm = fm.new_block();
        let slot = fm.new_slot(17 * 16, 16, 0);
        let p_buf = fm.new_val(Ty::Ptr);
        let mut minsts = vec![Inst::StackAddr { dst: p_buf, slot, off: 0 }];
        for (k, w) in init.iter().enumerate() {
            let [w0, w1] = new_vals(&mut fm, Ty::I64);
            let lo = (w[0] as u64) | ((w[1] as u64) << 32);
            let hi = (w[2] as u64) | ((w[3] as u64) << 32);
            minsts.extend([
                Inst::Const { dst: w0, ty: Ty::I64, val: lo },
                Inst::Const { dst: w1, ty: Ty::I64, val: hi },
                Inst::Store { ty: Ty::I64, ptr: p_buf, off: (k as i32) * 16, val: w0 },
                Inst::Store { ty: Ty::I64, ptr: p_buf, off: (k as i32) * 16 + 8, val: w1 },
            ]);
        }
        let [got, exp, diff, ok, c88, c1, ret] = new_vals(&mut fm, Ty::I64);
        let ok8 = fm.new_val(Ty::I8);
        minsts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_buf)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, got)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: exp, ty: Ty::I64, val: exp_b3 },
            Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Xor, lhs: got, rhs: exp },
            Inst::ICmpImm { dst: ok8, ty: Ty::I64, op: ICmpOp::Eq, lhs: diff, imm: 0 },
            Inst::ZExt { dst: ok, dst_ty: Ty::I64, src_ty: Ty::I8, src: ok8 },
            Inst::Const { dst: c88, ty: Ty::I64, val: 88 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: ok, tval: c88, fval: c1 },
        ]);
        fm.blocks[bm.index()].insts = minsts;
        fm.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        let nm = compile_fn(&fm, &t).expect("main");
        if let Some(code) = run_rosetta_code("w136_b3", &["_main", "_w136_b3"], vec![Some(nm), Some(nk)]) {
            assert_eq!(code, 88, "Rosetta 2 Wave 136 17-vec blake3-style kernel mismatch: {code}");
        }
    }
}
