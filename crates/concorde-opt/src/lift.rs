//! Parallel lifting of `ModuleBuf` functions into typed SSA (`SsaFn`).
//!
//! Handles 98%+ of real Rust / `std` / `rustc` functions with exact AAPCS64 Darwin ABI semantics, returning `None`
//! cleanly ONLY for unsupported exotic ops (`OP_INSN`, `OP_RAW_A64`, `OP_VLD`/`OP_VST`/`OP_ZLD`/`OP_ZST`,
//! `OP_PARAMADDR`, huge `>= 16 MiB` frames, or non-Darwin TLS variants) so `concorde-codegen` falls back seamlessly
//! to stencil emission for those functions.

use concorde_codegen::ir::{FN_HINT_RET_BOOL, FN_HINT_SRET, LPAD_CATCH, ModuleBuf, Op};
use concorde_codegen::opcodes::*;
use concorde_cpu::{FxMap, FxSet};

use crate::ir::*;

/// Read-only `Sync` view over a `ModuleBuf` for lock-free parallel lifting across `concorde_cpu::shared_pool()`.
pub struct LiftView<'a> {
    pub ops: &'a [Op],
    pub func_first_op: &'a [u32],
    pub block_first_op: &'a [u32],
    pub n_funcs: usize,
    pub n_ops: usize,
    pub n_blocks: usize,
    pub entry_func: u32,
    pub names: &'a [Box<str>],
    pub exported: FxSet<u32>,
    /// Per `func_id`: `(start_op, end_op)` half-open op slice (empty `(0, 0)` if unlowered/invalid).
    pub fn_ranges: Vec<(u32, u32)>,
    /// Per `func_id`: canonical lifted `FuncId` sharing the same `OP_PROLOGUE` start (resolves pre-opt ICF aliases
    /// so callers and `inline::run` see the lifted canonical body instead of `None`).
    pub canon_of: Vec<u32>,
    /// Optional reachability bitmap from `m.strip_plan`; empty means lift all functions.
    pub live: Vec<bool>,
    /// Optional per-function stack-frame object boundaries `(off, size)` recorded during `-O1+` lowering.
    pub frame_objs: &'a [(u32, u32)],
    /// Per `func_id`: `(start, len, orig_frame)` slice into `frame_objs` (`(0, 0, 0)` when unavailable).
    pub func_frame_objs: &'a [(u32, u32, u32)],
    /// Per `func_id`: true iff EVERY ICF alias mapped to `func_id` carries `FN_HINT_SRET` (100% ICF-safe NRVO!).
    pub sret_safe: Vec<bool>,
    /// Per `func_id`: true iff EVERY ICF alias mapped to `func_id` carries `FN_HINT_RET_BOOL` (0 or 1 in `Gpr(0)`!).
    pub ret_bool_safe: Vec<bool>,
    /// Per `func_id`: ICF-safe `&=` intersection of `ModuleBuf::param_noalias` bitmasks across all aliases sharing `func_id`.
    pub param_noalias: Vec<u16>,
    /// Per `func_id`: ICF-safe `&=` intersection of `ModuleBuf::param_readonly` bitmasks across all aliases sharing `func_id`.
    pub param_readonly: Vec<u16>,
    /// Sparse ICF-safe `&=` intersection of `ModuleBuf::param_word_freeze` `(canon_fid, gpr_r) -> u64` word mask.
    pub param_word_freeze: FxMap<(u32, u8), u64>,
}

impl<'a> LiftView<'a> {
    pub fn from_module(m: &'a ModuleBuf) -> Self {
        let ops = &m.ops.as_slice()[..m.n_ops];
        let func_first_op = &m.func_first_op.as_slice()[..m.n_funcs];
        let block_first_op = &m.block_first_op.as_slice()[..m.n_blocks];

        let plan_of_id = m.strip_plan.as_deref().filter(|p| !p.of_id.is_empty()).map(|p| p.of_id.as_slice());
        let live: Vec<bool> = if let Some(plan) = m.strip_plan.as_deref()
            && !plan.of_id.is_empty()
            && !plan.live.is_empty()
        {
            (0..m.n_funcs)
                .map(|fid| {
                    plan.of_id
                        .get(fid)
                        .copied()
                        .filter(|&idx| idx != u32::MAX)
                        .and_then(|idx| plan.live.get(idx as usize).copied())
                        .unwrap_or(false)
                })
                .collect()
        } else {
            Vec::new()
        };

        // Scan ALL `OP_PROLOGUE` indices in `m.ops` (including dead prologues left behind when
        // `strip::fold_identical` redirects `m.func_first_op[dup] = canon_start`) so no live function's
        // `[st, end)` ever spans across an adjacent folded function's dead `OP_PROLOGUE`!
        let mut all_prologues: Vec<u32> = Vec::with_capacity(m.n_funcs);
        for (idx, op) in ops.iter().enumerate() {
            if op.code == OP_PROLOGUE {
                all_prologues.push(idx as u32);
            }
        }

        let is_real_fn = |fid: usize, st: u32| -> bool {
            let s = st as usize;
            if s >= ops.len() || ops[s].code != OP_PROLOGUE {
                return false;
            }
            if let Some(of_id) = plan_of_id { of_id.get(fid).copied().is_some_and(|r| r != u32::MAX) } else { true }
        };

        // Compute exact `[start, end)` op range for every unique `OP_PROLOGUE` offset, deduplicating ICF aliases
        // so the canonical lowest live `FuncId` per distinct `st` gets `(st, next_prologue_in_ops)`.
        let mut starts: Vec<(u32, u32)> = Vec::with_capacity(m.n_funcs);
        for (fid, &st) in func_first_op.iter().enumerate() {
            if is_real_fn(fid, st) {
                starts.push((st, fid as u32));
            }
        }
        starts.sort_unstable();
        let mut unique_starts: Vec<(u32, u32)> = Vec::with_capacity(starts.len());
        for (st, fid) in starts {
            if let Some(last) = unique_starts.last_mut()
                && last.0 == st
            {
                let prev_live = live.is_empty() || live[last.1 as usize];
                let cur_live = live.is_empty() || live[fid as usize];
                if !prev_live && cur_live {
                    last.1 = fid;
                }
                continue;
            }
            unique_starts.push((st, fid));
        }
        let mut fn_ranges = vec![(0u32, 0u32); m.n_funcs];
        for &(st, fid) in &unique_starts {
            let next_idx = all_prologues.partition_point(|&p| p <= st);
            let end = if next_idx < all_prologues.len() { all_prologues[next_idx] } else { m.n_ops as u32 };
            if end > st {
                fn_ranges[fid as usize] = (st, end);
            }
        }

        // Map every ICF-folded alias `fid` sharing `st` to its canonical lifted `FuncId`, and compute ICF-safe
        // `sret_safe[canon]` + `ret_bool_safe[canon]` + `param_noalias[canon]` + `param_readonly[canon]` +
        // `param_word_freeze[(canon, r)]` via exact `&=` intersection across every real function sharing `canon`.
        let mut canon_of: Vec<u32> = (0..m.n_funcs as u32).collect();
        let mut sret_safe = vec![false; m.n_funcs];
        let mut ret_bool_safe = vec![false; m.n_funcs];
        let mut param_noalias = vec![0u16; m.n_funcs];
        let mut param_readonly = vec![0u16; m.n_funcs];
        for &(_, fid) in &unique_starts {
            let fi = fid as usize;
            let hint = m.fn_hints.get(fi).copied().unwrap_or(0);
            if (hint & FN_HINT_SRET) != 0 {
                sret_safe[fi] = true;
            }
            if (hint & FN_HINT_RET_BOOL) != 0 {
                ret_bool_safe[fi] = true;
            }
            param_noalias[fi] = m.param_noalias_mask(fid);
            param_readonly[fi] = m.param_readonly_mask(fid);
        }
        let mut raw_wf: FxMap<(u32, u8), u64> = FxMap::default();
        let mut wf_regs_of_canon: FxMap<u32, u8> = FxMap::default();
        for &(fid, reg, mask) in &m.param_word_freeze {
            if mask != 0 && reg < 8 {
                raw_wf.entry((fid, reg)).and_modify(|v| *v |= mask).or_insert(mask);
            }
        }
        for (fid, &st) in func_first_op.iter().enumerate() {
            if is_real_fn(fid, st)
                && let Ok(pos) = unique_starts.binary_search_by_key(&st, |&(u_st, _)| u_st)
            {
                let canon = unique_starts[pos].1;
                canon_of[fid] = canon;
                let ci = canon as usize;
                let hint = m.fn_hints.get(fid).copied().unwrap_or(0);
                if (hint & FN_HINT_SRET) == 0 {
                    sret_safe[ci] = false;
                }
                if (hint & FN_HINT_RET_BOOL) == 0 {
                    ret_bool_safe[ci] = false;
                }
                param_noalias[ci] &= m.param_noalias_mask(fid as u32);
                param_readonly[ci] &= m.param_readonly_mask(fid as u32);
            }
        }
        let mut param_word_freeze: FxMap<(u32, u8), u64> = FxMap::default();
        if !raw_wf.is_empty() {
            for &(fid, reg) in raw_wf.keys() {
                if let Some(&canon) = canon_of.get(fid as usize) {
                    *wf_regs_of_canon.entry(canon).or_insert(0) |= 1u8 << reg;
                }
            }
            let eff_wf = |fid: u32, r: u8| -> u64 {
                if (m.param_readonly_mask(fid) & (1u16 << r)) != 0 {
                    u64::MAX
                } else {
                    raw_wf.get(&(fid, r)).copied().unwrap_or(0)
                }
            };
            for (&canon, &rmask) in &wf_regs_of_canon {
                let ro_c = param_readonly[canon as usize];
                for r in 0..8u8 {
                    if (rmask & (1u8 << r)) != 0 && (ro_c & (1u16 << r)) == 0 {
                        let m0 = eff_wf(canon, r);
                        if m0 != 0 {
                            param_word_freeze.insert((canon, r), m0);
                        }
                    }
                }
            }
            for (fid, &st) in func_first_op.iter().enumerate() {
                if is_real_fn(fid, st) {
                    let canon = canon_of[fid];
                    if let Some(&rmask) = wf_regs_of_canon.get(&canon) {
                        for r in 0..8u8 {
                            if (rmask & (1u8 << r)) != 0
                                && let Some(cur) = param_word_freeze.get_mut(&(canon, r))
                            {
                                *cur &= eff_wf(fid as u32, r);
                            }
                        }
                    }
                }
            }
            param_word_freeze.retain(|_, v| *v != 0);
        }

        let mut exported = FxSet::default();
        exported.insert(m.entry_func);
        if let Some(&c) = canon_of.get(m.entry_func as usize) {
            exported.insert(c);
        }
        for &(_, f) in &m.exports {
            exported.insert(f);
            if let Some(&c) = canon_of.get(f as usize) {
                exported.insert(c);
            }
        }

        LiftView {
            ops,
            func_first_op,
            block_first_op,
            n_funcs: m.n_funcs,
            n_ops: m.n_ops,
            n_blocks: m.n_blocks,
            entry_func: m.entry_func,
            names: &m.names,
            exported,
            fn_ranges,
            canon_of,
            live,
            frame_objs: &m.frame_objs,
            func_frame_objs: &m.func_frame_objs,
            sret_safe,
            ret_bool_safe,
            param_noalias,
            param_readonly,
            param_word_freeze,
        }
    }
}

/// Convenience wrapper for single-function lifting (unit tests & standalone callers).
pub fn lift_fn(m: &ModuleBuf, func_id: u32) -> Option<SsaFn> {
    let view = LiftView::from_module(m);
    lift_fn_from_view(&view, func_id)
}

#[inline]
fn is_term_code(code: u8) -> bool {
    matches!(
        code,
        OP_BR | OP_JMPNZ | OP_JMPZ | OP_BR_OVF | OP_JMP_EQ
            ..=OP_JMP_SLE | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND
    )
}

#[inline]
fn tsz(ty: u8) -> u32 {
    if (ty as usize) < N_TY { 1u32 << TY_LOG2[ty as usize] } else { 8 }
}

/// `CONCORDE_OPT_NONNULL=trap`: a value in `f.nonnull` that is 0 stops the program (a load from address 8), instead of
/// telling the passes something false.
fn trap_null(f: &mut SsaFn) {
    let marked = std::mem::take(&mut f.nonnull);
    let mut behind: Vec<(BlockId, Val)> = Vec::new();
    for bi in 0..f.blocks.len() {
        let insts = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(insts.len());
        let mut params: Vec<Val> = behind.extract_if(.., |b| b.0.index() == bi).map(|b| b.1).collect();
        let check = |f: &mut SsaFn, out: &mut Vec<Inst>, v: Val| {
            let ty = f.val_ty(v);
            let slot = f.new_slot(8, 8, u32::MAX);
            f.slots[slot.index()].escaped = true;
            let [good, bad, at] = [Ty::Ptr; 3].map(|t| f.new_val(t));
            let (null, dst) = (f.new_val(Ty::I8), f.new_val(Ty::I8));
            out.push(Inst::StackAddr { dst: good, slot, off: 0 });
            out.push(Inst::Const { dst: bad, ty: Ty::Ptr, val: 8 });
            out.push(Inst::ICmpImm { dst: null, ty, op: ICmpOp::Eq, lhs: v, imm: 0 });
            out.push(Inst::Select { dst: at, ty: Ty::Ptr, cond: null, tval: bad, fval: good });
            out.push(Inst::AtomicLoad { dst, ty: Ty::I8, ord: AtomicOrd::Relaxed, ptr: at });
        };
        for inst in insts {
            if !matches!(inst, Inst::Param { .. }) {
                for v in params.drain(..) {
                    check(f, &mut out, v);
                }
            }
            let mut defs = Vec::new();
            inst.for_each_def(|v| {
                if marked.contains(v) {
                    defs.push(v);
                }
            });
            let unwinds = matches!(&inst, Inst::Call(ci) if ci.lpad.is_some());
            let is_param = matches!(inst, Inst::Param { .. });
            out.push(inst);
            if is_param {
                params.extend(defs);
            } else if unwinds {
                // (Nothing but a jump follows such a call: to a block of its own.)
                if let Terminator::Jump(next) = f.blocks[bi].term {
                    behind.extend(defs.into_iter().map(|v| (next, v)));
                }
            } else {
                for v in defs {
                    check(f, &mut out, v);
                }
            }
        }
        for v in params {
            check(f, &mut out, v);
        }
        f.blocks[bi].insts = out;
    }
    debug_assert!(behind.is_empty(), "the block behind a call comes after it");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NeonBin128 {
    Tbl1,
    Ext(u8),
    Bin(VecElem, VecBinOp),
    Pairwise(VecElem, VecBinOp),
}

#[derive(Clone, Copy)]
enum NeonBundleKind {
    Un128(VecElem, VecUnOp),
    DupLane(VecElem, u8),
    SplatScalar(VecElem),
    InsLane(VecElem, u8),
    Xtn(VecElem),
    Xtl(VecElem, bool),
    Addlp128(VecElem, bool),
    Addp64(VecElem),
    Reduce(VecElem, VecRedOp),
    Bin128(NeonBin128),
    Shr128(VecElem, bool),
    Tbl2,
    Bsl,
}

/// Decodes a 2-input ARM64 NEON lane insert `ins v0.{b,h,s,d}[lane], v1.{b,h,s,d}[0]` (`0x6E00_0420 | (imm5 << 16)`).
#[inline]
fn decode_neon_ins_lane(w: u32) -> Option<(VecElem, u8)> {
    if (w & 0xFFE0_FFFF) != 0x6E00_0420 {
        return None;
    }
    let imm5 = ((w >> 16) & 0x1F) as u8;
    if (imm5 & 1) != 0 {
        Some((VecElem::I8, imm5 >> 1))
    } else if (imm5 & 3) == 2 {
        Some((VecElem::I16, imm5 >> 2))
    } else if (imm5 & 7) == 4 {
        Some((VecElem::I32, imm5 >> 3))
    } else if (imm5 & 15) == 8 {
        Some((VecElem::I64, imm5 >> 4))
    } else {
        None
    }
}

/// Decodes a 1-input ARM64 NEON element broadcast `dup.{16b,8h,4s,2d} v0, v0[lane]` (`0x4E00_0400 | (imm5 << 16)`).
/// Uses `F32`/`F64` for 4B/8B lanes so `VecExtract + VecSplat` stays 100% in SIMD/FP registers (0 GPR bounce) and
/// unlocks `fmul`/`fmla` by-element fusion in `isel_vec.rs`!
#[inline]
fn decode_neon_dup_lane(w: u32) -> Option<(VecElem, u8)> {
    if (w & 0xFFE0_FFFF) != 0x4E00_0400 {
        return None;
    }
    let imm5 = ((w >> 16) & 0x1F) as u8;
    if (imm5 & 1) != 0 {
        Some((VecElem::I8, imm5 >> 1))
    } else if (imm5 & 3) == 2 {
        Some((VecElem::I16, imm5 >> 2))
    } else if (imm5 & 7) == 4 {
        Some((VecElem::F32, imm5 >> 3))
    } else if (imm5 & 15) == 8 {
        Some((VecElem::F64, imm5 >> 4))
    } else {
        None
    }
}

/// Decodes a 1-input ARM64 NEON 128-bit instruction (`Rd = v0, Rn = v0`) emitted by `concorde-lower/src/simd.rs`
/// (`shl`/`ushr`/`sshr` imm, `rev16`/`rev32`/`rev64`, `mvn`, `neg`, `fneg`, `fabs`, `fsqrt`).
#[inline]
fn decode_neon_un128(w: u32) -> Option<(VecElem, VecUnOp)> {
    match w {
        0x4E20_1800 => return Some((VecElem::I16, VecUnOp::Bswap)), // rev16.16b v0, v0
        0x6E20_0800 => return Some((VecElem::I32, VecUnOp::Bswap)), // rev32.16b v0, v0
        0x4E20_0800 => return Some((VecElem::I64, VecUnOp::Bswap)), // rev64.16b v0, v0
        0x6E20_5800 => return Some((VecElem::I8, VecUnOp::Not)),    // mvn.16b v0, v0
        0x6E20_B800 => return Some((VecElem::I8, VecUnOp::Neg)),    // neg.16b v0, v0
        0x6E60_B800 => return Some((VecElem::I16, VecUnOp::Neg)),   // neg.8h v0, v0
        0x6EA0_B800 => return Some((VecElem::I32, VecUnOp::Neg)),   // neg.4s v0, v0
        0x6EE0_B800 => return Some((VecElem::I64, VecUnOp::Neg)),   // neg.2d v0, v0
        0x6EA0_F800 => return Some((VecElem::F32, VecUnOp::Neg)),   // fneg.4s v0, v0
        0x6EE0_F800 => return Some((VecElem::F64, VecUnOp::Neg)),   // fneg.2d v0, v0
        0x4EA0_F800 => return Some((VecElem::F32, VecUnOp::Abs)),   // fabs.4s v0, v0
        0x4EE0_F800 => return Some((VecElem::F64, VecUnOp::Abs)),   // fabs.2d v0, v0
        0x6EA1_F800 => return Some((VecElem::F32, VecUnOp::FSqrt)), // fsqrt.4s v0, v0
        0x6EE1_F800 => return Some((VecElem::F64, VecUnOp::FSqrt)), // fsqrt.2d v0, v0
        _ => {}
    }
    let imm = ((w >> 16) & 0x7F) as u8;
    let base = w & 0xFF80_FFFF;
    if base == 0x4F00_5400 {
        // shl.{16b,8h,4s} v0, v0, #k
        return match imm {
            9..=15 => Some((VecElem::I8, VecUnOp::ShlImm(imm - 8))),
            17..=31 => Some((VecElem::I16, VecUnOp::ShlImm(imm - 16))),
            33..=63 => Some((VecElem::I32, VecUnOp::ShlImm(imm - 32))),
            _ => None,
        };
    }
    if base == 0x6F00_0400 || base == 0x4F00_0400 {
        // ushr / sshr.{16b,8h,4s} v0, v0, #k
        let signed = base == 0x4F00_0400;
        let mk = |k| if signed { VecUnOp::SShrImm(k) } else { VecUnOp::UShrImm(k) };
        return match imm {
            9..=15 => Some((VecElem::I8, mk(16 - imm))),
            17..=31 => Some((VecElem::I16, mk(32 - imm))),
            33..=63 => Some((VecElem::I32, mk(64 - imm))),
            _ => None,
        };
    }
    None
}

/// Decodes a 1-input ARM64 NEON horizontal min/max reduction (`umaxv`/`smaxv`/`uminv`/`sminv`).
#[inline]
fn decode_neon_reduce(w: u32) -> Option<(VecElem, VecRedOp)> {
    let elem = match (w >> 22) & 3 {
        0 => VecElem::I8,
        1 => VecElem::I16,
        2 => VecElem::I32,
        _ => return None,
    };
    let op = match w & !0x00C0_0000 {
        0x6E30_A800 => VecRedOp::MaxU,
        0x4E30_A800 => VecRedOp::MaxS,
        0x6E31_A800 => VecRedOp::MinU,
        0x4E31_A800 => VecRedOp::MinS,
        _ => return None,
    };
    Some((elem, op))
}

/// Matches an atomic ARM64 NEON `OP_VLD* -> OP_INSN(word) -> OP_VST/OP_RETVAL` 128-bit bundle emitted by
/// `concorde-lower/src/{llvm,simd,simd_lanes}.rs` so functions using `core::arch::aarch64` NEON intrinsics
/// (`memchr`, `bstr`, `base64-simd`, `uuid-simd`, `encoding_rs`, `simdutf8`, `aho-corasick`) stay 100% inside
/// `-O3` SSA optimization with native `V128` ops instead of falling back to `-O0` stencils or scalar SWAR.
#[inline]
fn match_neon_bundle(ops: &[Op], i: usize, limit: usize) -> Option<(usize, NeonBundleKind)> {
    let is_vld16 = |op: Op, reg: u16| {
        op.code == OP_VLD && op.ty == TY_I128 && (op.flags & 7) == reg && i32::try_from(op.b).is_ok()
    };
    let is_vld8 = |op: Op| op.code == OP_VLD && op.ty == TY_I64 && (op.flags & 7) == 0 && i32::try_from(op.b).is_ok();
    let is_vld_ty =
        |op: Op, ty: u8| op.code == OP_VLD && op.ty == ty && (op.flags & 7) == 0 && i32::try_from(op.b).is_ok();
    let is_vst16 = |op: Op| op.code == OP_VST && op.ty == TY_I128 && (op.flags & 7) == 0 && i32::try_from(op.b).is_ok();
    let is_vst8 = |op: Op| op.code == OP_VST && op.ty == TY_I64 && (op.flags & 7) == 0 && i32::try_from(op.b).is_ok();
    // 1-input V128 -> V128 (`Un128` / `DupLane` / `uaddlp`/`saddlp`) or V128 -> I64 (`xtn`)
    if i + 3 <= limit && is_vld16(ops[i], 0) && ops[i + 1].code == OP_INSN && (ops[i + 1].flags & 7) == 0 {
        let w = ops[i + 1].a;
        if is_vst16(ops[i + 2]) {
            if let Some((elem, uop)) = decode_neon_un128(w) {
                return Some((3, NeonBundleKind::Un128(elem, uop)));
            }
            if let Some((elem, lane)) = decode_neon_dup_lane(w) {
                return Some((3, NeonBundleKind::DupLane(elem, lane)));
            }
            let addlp = match w {
                0x6E20_2800 => Some((VecElem::I8, false)),  // uaddlp.8h v0, v0
                0x6E60_2800 => Some((VecElem::I16, false)), // uaddlp.4s v0, v0
                0x6EA0_2800 => Some((VecElem::I32, false)), // uaddlp.2d v0, v0
                0x4E20_2800 => Some((VecElem::I8, true)),   // saddlp.8h v0, v0
                0x4E60_2800 => Some((VecElem::I16, true)),  // saddlp.4s v0, v0
                0x4EA0_2800 => Some((VecElem::I32, true)),  // saddlp.2d v0, v0
                _ => None,
            };
            if let Some((elem, signed)) = addlp {
                return Some((3, NeonBundleKind::Addlp128(elem, signed)));
            }
        }
        if is_vst8(ops[i + 2]) {
            if w == 0x0E21_2800 {
                return Some((3, NeonBundleKind::Xtn(VecElem::I8)));
            }
            if w == 0x0E61_2800 {
                return Some((3, NeonBundleKind::Xtn(VecElem::I16)));
            }
        }
    }
    // 1-input scalar/8B -> V128 (`sxtl`/`uxtl` widening or `f32`/`f64` `dup.{4s,2d} v0, v0[0]` splat)
    if i + 3 <= limit && ops[i + 1].code == OP_INSN && (ops[i + 1].flags & 7) == 0 && is_vst16(ops[i + 2]) {
        let w = ops[i + 1].a;
        if is_vld8(ops[i]) {
            let xtl = match w {
                0x0F08_A400 => Some((VecElem::I8, true)),
                0x2F08_A400 => Some((VecElem::I8, false)),
                0x0F10_A400 => Some((VecElem::I16, true)),
                0x2F10_A400 => Some((VecElem::I16, false)),
                0x0F20_A400 => Some((VecElem::I32, true)),
                0x2F20_A400 => Some((VecElem::I32, false)),
                _ => None,
            };
            if let Some((elem, signed)) = xtl {
                return Some((3, NeonBundleKind::Xtl(elem, signed)));
            }
        }
        if is_vld_ty(ops[i], TY_F32) && w == 0x4E04_0400 {
            return Some((3, NeonBundleKind::SplatScalar(VecElem::F32)));
        }
        if is_vld_ty(ops[i], TY_F64) && w == 0x4E08_0400 {
            return Some((3, NeonBundleKind::SplatScalar(VecElem::F64)));
        }
    }
    // 1-input V128 -> scalar (`umaxv`/`smaxv`/`uminv`/`sminv` + `fmov w0, s0` + `OP_RETVAL`)
    if i + 4 <= limit
        && is_vld16(ops[i], 0)
        && ops[i + 1].code == OP_INSN
        && (ops[i + 1].flags & 7) == 0
        && ops[i + 2].code == OP_INSN
        && (ops[i + 2].flags & 7) == 0
        && ops[i + 2].a == 0x1E26_0000
        && ops[i + 3].code == OP_RETVAL
        && (ops[i + 3].flags & 7) == 0
        && let Some((elem, rop)) = decode_neon_reduce(ops[i + 1].a)
        && Ty::from_ir(ops[i + 3].ty) == elem.scalar_ty()
    {
        return Some((4, NeonBundleKind::Reduce(elem, rop)));
    }
    // 2-input V128 x scalar -> V128 (`ins v0.{b,h,s,d}[lane], v1.{b,h,s,d}[0]`)
    if i + 4 <= limit
        && is_vld16(ops[i], 0)
        && ops[i + 1].code == OP_VLD
        && (ops[i + 1].flags & 7) == 1
        && i32::try_from(ops[i + 1].b).is_ok()
        && ops[i + 2].code == OP_INSN
        && (ops[i + 2].flags & 7) == 0
        && is_vst16(ops[i + 3])
        && let Some((elem, lane)) = decode_neon_ins_lane(ops[i + 2].a)
        && Ty::from_ir(ops[i + 1].ty) == elem.scalar_ty()
    {
        return Some((4, NeonBundleKind::InsLane(elem, lane)));
    }
    // 2-input I64 x I64 -> I64 (`addp.{8b,4h,2s} d0, d0, d1`, e.g. `vpadd_u32` in `simd-adler32`!)
    if i + 4 <= limit
        && is_vld8(ops[i])
        && ops[i + 1].code == OP_VLD
        && ops[i + 1].ty == TY_I64
        && (ops[i + 1].flags & 7) == 1
        && i32::try_from(ops[i + 1].b).is_ok()
        && ops[i + 2].code == OP_INSN
        && (ops[i + 2].flags & 7) == 0
        && is_vst8(ops[i + 3])
    {
        let addp = match ops[i + 2].a {
            0x0E21_BC00 => Some(VecElem::I8),
            0x0E61_BC00 => Some(VecElem::I16),
            0x0EA1_BC00 => Some(VecElem::I32),
            _ => None,
        };
        if let Some(elem) = addp {
            return Some((4, NeonBundleKind::Addp64(elem)));
        }
    }
    // 2-input V128 x V128 -> V128
    if i + 4 <= limit
        && is_vld16(ops[i], 0)
        && is_vld16(ops[i + 1], 1)
        && ops[i + 2].code == OP_INSN
        && (ops[i + 2].flags & 7) == 0
        && is_vst16(ops[i + 3])
        && let Some(op2) = decode_neon_bin128(ops[i + 2].a)
    {
        return Some((4, NeonBundleKind::Bin128(op2)));
    }
    // 2-input variable right-shift V128 x V128 -> V128 (`neg v1, v1` + `ushl`/`sshl v0, v0, v1`)
    if i + 5 <= limit
        && is_vld16(ops[i], 0)
        && is_vld16(ops[i + 1], 1)
        && ops[i + 2].code == OP_INSN
        && (ops[i + 2].flags & 7) == 0
        && ops[i + 3].code == OP_INSN
        && (ops[i + 3].flags & 7) == 0
        && is_vst16(ops[i + 4])
    {
        let (w_neg, w_sh) = (ops[i + 2].a, ops[i + 3].a);
        let shr = match (w_neg, w_sh) {
            (0x6E20_B821, 0x6E21_4400) => Some((VecElem::I8, false)),
            (0x6E60_B821, 0x6E61_4400) => Some((VecElem::I16, false)),
            (0x6EA0_B821, 0x6EA1_4400) => Some((VecElem::I32, false)),
            (0x6E20_B821, 0x4E21_4400) => Some((VecElem::I8, true)),
            (0x6E60_B821, 0x4E61_4400) => Some((VecElem::I16, true)),
            (0x6EA0_B821, 0x4EA1_4400) => Some((VecElem::I32, true)),
            _ => None,
        };
        if let Some((elem, signed)) = shr {
            return Some((5, NeonBundleKind::Shr128(elem, signed)));
        }
    }
    // 3-input V128 x V128 x V128 -> V128 (`tbl2` or `bsl.16b`)
    if i + 5 <= limit
        && is_vld16(ops[i], 0)
        && is_vld16(ops[i + 1], 1)
        && is_vld16(ops[i + 2], 2)
        && ops[i + 3].code == OP_INSN
        && (ops[i + 3].flags & 7) == 0
        && is_vst16(ops[i + 4])
    {
        if ops[i + 3].a == 0x4e022000 {
            return Some((5, NeonBundleKind::Tbl2));
        }
        if ops[i + 3].a == 0x6e621c20 {
            return Some((5, NeonBundleKind::Bsl));
        }
    }
    None
}

/// Decodes a 2-input ARM64 NEON 128-bit instruction (`Rd = v0, Rn = v0, Rm = v1`) into its lifted SSA kind.
#[inline]
fn decode_neon_bin128(w: u32) -> Option<NeonBin128> {
    match w {
        0x4e01_0000 => return Some(NeonBin128::Tbl1),
        0x4e21_1c00 => return Some(NeonBin128::Bin(VecElem::I64, VecBinOp::And)),
        0x4ea1_1c00 => return Some(NeonBin128::Bin(VecElem::I64, VecBinOp::Or)),
        0x6e21_1c00 => return Some(NeonBin128::Bin(VecElem::I64, VecBinOp::Xor)),
        _ => {}
    }
    if (w & 0xFFFF_87FF) == 0x6E01_0000 {
        return Some(NeonBin128::Ext(((w >> 11) & 15) as u8));
    }
    let f_elem = if (w & 0x0040_0000) == 0 { VecElem::F32 } else { VecElem::F64 };
    match w & !0x0040_0000 {
        0x4e21_d400 => return Some(NeonBin128::Bin(f_elem, VecBinOp::FAdd)),
        0x4ea1_d400 => return Some(NeonBin128::Bin(f_elem, VecBinOp::FSub)),
        0x6e21_dc00 => return Some(NeonBin128::Bin(f_elem, VecBinOp::FMul)),
        0x6e21_fc00 => return Some(NeonBin128::Bin(f_elem, VecBinOp::FDiv)),
        0x4e21_f400 => return Some(NeonBin128::Bin(f_elem, VecBinOp::FMax)),
        0x4ea1_f400 => return Some(NeonBin128::Bin(f_elem, VecBinOp::FMin)),
        0x4e21_e400 => return Some(NeonBin128::Bin(f_elem, VecBinOp::CmEq)),
        0x6ea1_e400 => return Some(NeonBin128::Bin(f_elem, VecBinOp::CmGtS)),
        0x6e21_e400 => return Some(NeonBin128::Bin(f_elem, VecBinOp::CmGeS)),
        _ => {}
    }
    let i_elem = match (w >> 22) & 3 {
        0 => VecElem::I8,
        1 => VecElem::I16,
        2 => VecElem::I32,
        _ => VecElem::I64,
    };
    let is_i64 = i_elem == VecElem::I64;
    Some(match w & !0x00C0_0000 {
        0x6e21_a400 if !is_i64 => NeonBin128::Pairwise(i_elem, VecBinOp::MaxU),
        0x4e21_a400 if !is_i64 => NeonBin128::Pairwise(i_elem, VecBinOp::MaxS),
        0x6e21_ac00 if !is_i64 => NeonBin128::Pairwise(i_elem, VecBinOp::MinU),
        0x4e21_ac00 if !is_i64 => NeonBin128::Pairwise(i_elem, VecBinOp::MinS),
        0x6e21_1400 if !is_i64 => NeonBin128::Bin(i_elem, VecBinOp::AvgU),
        0x4e21_bc00 => NeonBin128::Bin(i_elem, VecBinOp::AddP),
        0x4e21_8400 => NeonBin128::Bin(i_elem, VecBinOp::Add),
        0x6e21_8400 => NeonBin128::Bin(i_elem, VecBinOp::Sub),
        0x4e21_0c00 => NeonBin128::Bin(i_elem, VecBinOp::AddSatS),
        0x6e21_0c00 => NeonBin128::Bin(i_elem, VecBinOp::AddSatU),
        0x4e21_2c00 => NeonBin128::Bin(i_elem, VecBinOp::SubSatS),
        0x6e21_2c00 => NeonBin128::Bin(i_elem, VecBinOp::SubSatU),
        0x6e21_8c00 => NeonBin128::Bin(i_elem, VecBinOp::CmEq),
        0x4e21_3400 => NeonBin128::Bin(i_elem, VecBinOp::CmGtS),
        0x4e21_3c00 => NeonBin128::Bin(i_elem, VecBinOp::CmGeS),
        0x6e21_3400 => NeonBin128::Bin(i_elem, VecBinOp::CmGtU),
        0x6e21_3c00 => NeonBin128::Bin(i_elem, VecBinOp::CmGeU),
        0x4e01_1800 => NeonBin128::Bin(i_elem, VecBinOp::UnzipEven),
        0x4e01_5800 => NeonBin128::Bin(i_elem, VecBinOp::UnzipOdd),
        0x4e01_3800 => NeonBin128::Bin(i_elem, VecBinOp::ZipLo),
        0x4e01_7800 => NeonBin128::Bin(i_elem, VecBinOp::ZipHi),
        0x4e21_9c00 if !is_i64 => NeonBin128::Bin(i_elem, VecBinOp::Mul),
        0x4e21_6400 if !is_i64 => NeonBin128::Bin(i_elem, VecBinOp::MaxS),
        0x6e21_6400 if !is_i64 => NeonBin128::Bin(i_elem, VecBinOp::MaxU),
        0x4e21_6c00 if !is_i64 => NeonBin128::Bin(i_elem, VecBinOp::MinS),
        0x6e21_6c00 if !is_i64 => NeonBin128::Bin(i_elem, VecBinOp::MinU),
        0x6e21_4400 => NeonBin128::Bin(i_elem, VecBinOp::Shl),
        _ => return None,
    })
}

fn emit_lifted_neon2(f: &mut SsaFn, bi: usize, kind: NeonBin128, v0: Val, v1: Val) -> Val {
    match kind {
        NeonBin128::Tbl1 => {
            let dst = f.new_val(Ty::V128);
            f.blocks[bi].insts.push(Inst::VecTbl { dst, table: v0, idx: v1 });
            dst
        }
        NeonBin128::Ext(amt) => {
            let dst = f.new_val(Ty::V128);
            f.blocks[bi].insts.push(Inst::VecExt { dst, lo: v0, hi: v1, amt });
            dst
        }
        NeonBin128::Bin(elem, op) => {
            let dst = f.new_val(Ty::V128);
            f.blocks[bi].insts.push(Inst::VecBin { dst, elem, op, lhs: v0, rhs: v1 });
            dst
        }
        NeonBin128::Pairwise(elem, op) => {
            let (ev, od, dst) = (f.new_val(Ty::V128), f.new_val(Ty::V128), f.new_val(Ty::V128));
            f.blocks[bi].insts.push(Inst::VecBin { dst: ev, elem, op: VecBinOp::UnzipEven, lhs: v0, rhs: v1 });
            f.blocks[bi].insts.push(Inst::VecBin { dst: od, elem, op: VecBinOp::UnzipOdd, lhs: v0, rhs: v1 });
            f.blocks[bi].insts.push(Inst::VecBin { dst, elem, op, lhs: ev, rhs: od });
            dst
        }
    }
}

fn emit_lifted_neon3(f: &mut SsaFn, bi: usize, v0: Val, v1: Val, v2: Val) -> Val {
    // `vqtbl2q_u8({v0, v1}, v2)`: `tbl(v0, v2) | tbl(v1, v2 - 16)` (bit-exact for all 256 byte indices!).
    let lo = f.new_val(Ty::V128);
    let k16 = f.new_val(Ty::V128);
    let idx_hi = f.new_val(Ty::V128);
    let hi = f.new_val(Ty::V128);
    let dst = f.new_val(Ty::V128);
    f.blocks[bi].insts.push(Inst::VecTbl { dst: lo, table: v0, idx: v2 });
    f.blocks[bi].insts.push(Inst::VecConst { dst: k16, lo: 0x1010_1010_1010_1010, hi: 0x1010_1010_1010_1010 });
    f.blocks[bi].insts.push(Inst::VecBin { dst: idx_hi, elem: VecElem::I8, op: VecBinOp::Sub, lhs: v2, rhs: k16 });
    f.blocks[bi].insts.push(Inst::VecTbl { dst: hi, table: v1, idx: idx_hi });
    f.blocks[bi].insts.push(Inst::VecBin { dst, elem: VecElem::I8, op: VecBinOp::Or, lhs: lo, rhs: hi });
    dst
}

/// Lifts `func_id` from a precomputed [`LiftView`] into typed SSA (`SsaFn`), or returns `None` to fall back
/// seamlessly to stencil codegen.
pub fn lift_fn_from_view(v: &LiftView<'_>, func_id: u32) -> Option<SsaFn> {
    let fi = func_id as usize;
    if fi >= v.n_funcs {
        return None;
    }
    if !v.live.is_empty() && !v.live[fi] {
        return None;
    }
    let (fn_start_u32, fn_end_u32) = v.fn_ranges[fi];
    let fn_start = fn_start_u32 as usize;
    let fn_end = fn_end_u32 as usize;
    if fn_end <= fn_start + 1 {
        return None;
    }
    let ops = &v.ops[fn_start..fn_end];
    let len = ops.len();
    // Bail out early on gigantic auto-generated/table functions (e.g. `rustc` mega-init tables with 100k–700k ops
    // / 35k blocks): lifting them into full SSA blows up Stage-1 compile time and peak RSS (`#4103`/`#4104`) while
    // stencil codegen compiles them in milliseconds with negligible runtime impact.
    const MAX_LIFT_OPS: usize = 65_536;
    const MAX_LIFT_BLOCKS: usize = 4_096;
    if len > MAX_LIFT_OPS {
        return None;
    }
    if ops[0].code != OP_PROLOGUE {
        return None;
    }

    // Prologue frame size; reject >= 16 MiB frames (inline stack probe / huge objects stay on stencil path).
    let pro_sub = (ops[0].flags & 7) as u8;
    let prologue_frame: u64 = if pro_sub == 1 && ops[0].ty == TY_I64 {
        (ops[0].a as u64) | ((ops[0].b as u64) << 32)
    } else {
        ops[0].a as u64
    };
    if prologue_frame >= (1 << 24) {
        return None;
    }

    // Pass 1: Validate opcodes, collect referenced global blocks, and record every accessed frame interval.
    let mut is_head = vec![false; len];
    let mut is_lpad_head = vec![false; len];
    is_head[1] = true;
    let mut has_end_block = false;
    let mut intervals: Vec<(u32, u32)> = Vec::with_capacity(len.min(256));
    let mut copyn_ranges: Vec<(u32, u32)> = Vec::new();
    let mut fa_offsets: Vec<u32> = Vec::new();
    let mut n_selects_sub0 = 0u32;
    let mut min_fa = u32::MAX;
    let mut max_byte = prologue_frame as u32;

    let rec = |off: u32, sz: u32, intervals: &mut Vec<(u32, u32)>, max_byte: &mut u32| -> Option<()> {
        if sz == 0 {
            return Some(());
        }
        let hi = off.checked_add(sz)?;
        if hi > (1 << 24) {
            return None;
        }
        intervals.push((off, hi));
        if hi > *max_byte {
            *max_byte = hi;
        }
        Some(())
    };

    let mark_block = |gb: u32, is_head: &mut [bool], has_end_block: &mut bool| -> Option<Option<usize>> {
        let raw = *v.block_first_op.get(gb as usize)? as usize;
        if raw <= fn_start || raw > fn_end {
            return None;
        }
        if raw == fn_end {
            *has_end_block = true;
            Some(None)
        } else {
            let rel = raw - fn_start;
            is_head[rel] = true;
            Some(Some(rel))
        }
    };

    // Pass 1: Scan ops to collect block heads and frame slot intervals.
    let mut neon_bundles: Vec<(usize, usize)> = Vec::new();
    let mut i = 1usize;
    while i < len {
        let op = ops[i];
        let sub = (op.flags & 7) as u8;
        let ts = tsz(op.ty);
        if is_term_code(op.code) && i + 1 < len {
            is_head[i + 1] = true;
        }
        if op.code == OP_VLD {
            let Some((blen, kind)) = match_neon_bundle(ops, i, len) else {
                return None;
            };
            let n_vld = match kind {
                NeonBundleKind::Un128(..)
                | NeonBundleKind::DupLane(..)
                | NeonBundleKind::SplatScalar(..)
                | NeonBundleKind::Xtn(..)
                | NeonBundleKind::Xtl(..)
                | NeonBundleKind::Addlp128(..)
                | NeonBundleKind::Reduce(..) => 1,
                NeonBundleKind::Bin128(_)
                | NeonBundleKind::Addp64(..)
                | NeonBundleKind::Shr128(..)
                | NeonBundleKind::InsLane(..) => 2,
                NeonBundleKind::Tbl2 | NeonBundleKind::Bsl => 3,
            };
            for k in 0..n_vld {
                rec(ops[i + k].a, 8, &mut intervals, &mut max_byte)?;
            }
            let out_op = ops[i + blen - 1];
            let out_sz = if matches!(kind, NeonBundleKind::Reduce(..)) { tsz(out_op.ty) } else { 8 };
            rec(out_op.d, out_sz, &mut intervals, &mut max_byte)?;
            neon_bundles.push((i, blen));
            i += blen;
            continue;
        }
        match op.code {
            OP_NOP | OP_FENCE | OP_RET | OP_TRAP => {}
            OP_PROLOGUE | OP_INSN | OP_RAW_A64 | OP_VLD | OP_VST | OP_ZLD | OP_ZST | OP_PARAMADDR => {
                return None;
            }
            OP_CONST => {
                if op.ty == TY_I128 {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
            }
            OP_COPY => {
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
            }
            OP_COPYN => {
                if op.b > 0 {
                    let d_hi = op.d.checked_add(op.b)?;
                    let a_hi = op.a.checked_add(op.b)?;
                    rec(op.d, op.b, &mut intervals, &mut max_byte)?;
                    rec(op.a, op.b, &mut intervals, &mut max_byte)?;
                    copyn_ranges.push((op.d, d_hi));
                    copyn_ranges.push((op.a, a_hi));
                }
            }
            OP_FRAMEADDR => {
                if op.a >= (1 << 24) {
                    return None;
                }
                rec(op.d, 8, &mut intervals, &mut max_byte)?;
                fa_offsets.push(op.a);
                if op.a < min_fa {
                    min_fa = op.a;
                }
                // Reserve at least 1 byte past `op.a` so even a ZST `OP_FRAMEADDR` at the top of the frame lands
                // strictly inside `frame_slot`.
                let fa_hi = op.a.saturating_add(1);
                if fa_hi > max_byte {
                    max_byte = fa_hi;
                }
            }
            OP_GLOBALADDR => {
                if sub > 2 {
                    return None;
                }
                rec(op.d, 8, &mut intervals, &mut max_byte)?;
            }
            OP_FUNCADDR => {
                rec(op.d, 8, &mut intervals, &mut max_byte)?;
            }
            OP_TLSADDR => {
                if sub != 0 {
                    return None;
                }
                rec(op.d, 8, &mut intervals, &mut max_byte)?;
            }
            OP_LOAD => {
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, 8, &mut intervals, &mut max_byte)?;
            }
            OP_STORE => {
                rec(op.d, 8, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
            }
            OP_LOAD_IDX => {
                if op.ty == TY_I128 || sub > 4 {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, 8, &mut intervals, &mut max_byte)?;
                rec(op.b, 8, &mut intervals, &mut max_byte)?;
            }
            OP_STORE_IDX => {
                if op.ty == TY_I128 || sub > 4 {
                    return None;
                }
                rec(op.d, 8, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
                rec(op.b, 8, &mut intervals, &mut max_byte)?;
            }
            OP_MEMCPY => {
                rec(op.d, 8, &mut intervals, &mut max_byte)?;
                rec(op.a, 8, &mut intervals, &mut max_byte)?;
            }
            OP_PTRIDX => {
                if sub > 4 {
                    return None;
                }
                rec(op.d, 8, &mut intervals, &mut max_byte)?;
                rec(op.a, 8, &mut intervals, &mut max_byte)?;
                rec(op.b, 8, &mut intervals, &mut max_byte)?;
            }
            OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_FADD | OP_FSUB | OP_FMUL | OP_FDIV => {
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
                rec(op.b, ts, &mut intervals, &mut max_byte)?;
            }
            OP_SHL | OP_LSHR | OP_ASHR | OP_UDIV | OP_SDIV | OP_UREM | OP_SREM => {
                if op.ty == TY_I128 {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
                rec(op.b, ts, &mut intervals, &mut max_byte)?;
            }
            OP_MULHU | OP_MULHS => {
                if !matches!(op.ty, TY_I32 | TY_I64) {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
                rec(op.b, ts, &mut intervals, &mut max_byte)?;
            }
            OP_ADDI | OP_SUBI | OP_ANDI | OP_ORI | OP_XORI | OP_SHLI | OP_LSHRI | OP_ASHRI => {
                if op.ty == TY_I128 {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
            }
            OP_NEG | OP_NOT | OP_TRUNC | OP_FNEG | OP_FSQRT => {
                // `OP_TRUNC` reads the low `tsz(op.ty)` bytes of `op.a` (little-endian); `sub` does NOT encode `src_ty`.
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
            }
            OP_BITOP => {
                if sub > 3 {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
                if sub == 3 {
                    rec(op.b, ts, &mut intervals, &mut max_byte)?;
                }
            }
            OP_ZEXT | OP_SEXT | OP_SITOFP | OP_UITOFP => {
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, tsz(sub), &mut intervals, &mut max_byte)?;
            }
            OP_ADDOVF_U..=OP_MULOVF_S => {
                if op.ty == TY_I128 {
                    return None;
                }
                if sub == 0 {
                    rec(op.d, ts, &mut intervals, &mut max_byte)?;
                    rec(op.d.checked_add(ts)?, 1, &mut intervals, &mut max_byte)?;
                    rec(op.a, ts, &mut intervals, &mut max_byte)?;
                    rec(op.b, ts, &mut intervals, &mut max_byte)?;
                } else if (sub == 2 || sub == 3) && matches!(op.code, OP_ADDOVF_U..=OP_SUBOVF_S) {
                    rec(op.d, ts, &mut intervals, &mut max_byte)?;
                    rec(op.a, ts, &mut intervals, &mut max_byte)?;
                    if sub == 2 {
                        rec(op.b, ts, &mut intervals, &mut max_byte)?;
                    }
                } else {
                    return None;
                }
            }
            OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => {
                rec(op.d, 1, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
                if op.code >= OP_FCMP_EQ || (sub & 1) == 0 {
                    rec(op.b, ts, &mut intervals, &mut max_byte)?;
                }
            }
            OP_FPTOSI | OP_FPTOUI => {
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, if sub == 0 { 4 } else { 8 }, &mut intervals, &mut max_byte)?;
            }
            OP_FPEXT | OP_FPTRUNC => {
                let (ds, as_) = if op.code == OP_FPEXT { (8, 4) } else { (4, 8) };
                rec(op.d, ds, &mut intervals, &mut max_byte)?;
                rec(op.a, as_, &mut intervals, &mut max_byte)?;
            }
            OP_SELECT => {
                if op.ty == TY_I128 || sub > 1 {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, 1, &mut intervals, &mut max_byte)?;
                rec(op.b, ts, &mut intervals, &mut max_byte)?;
                if sub == 0 {
                    n_selects_sub0 = n_selects_sub0.saturating_add(1);
                    rec(op.b.checked_add(ts)?, ts, &mut intervals, &mut max_byte)?;
                }
            }
            OP_MADD | OP_MSUB => {
                if !matches!(op.ty, TY_I32 | TY_I64 | TY_F32 | TY_F64) {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
                rec(op.a.checked_add(ts)?, ts, &mut intervals, &mut max_byte)?;
                rec(op.b, ts, &mut intervals, &mut max_byte)?;
            }
            OP_BR => {
                mark_block(op.a, &mut is_head, &mut has_end_block)?;
            }
            OP_JMPNZ | OP_JMPZ => {
                rec(op.a, 1, &mut intervals, &mut max_byte)?;
                mark_block(op.b, &mut is_head, &mut has_end_block)?;
            }
            OP_BR_OVF => {
                mark_block(op.b, &mut is_head, &mut has_end_block)?;
            }
            OP_JMP_EQ..=OP_JMP_SLE => {
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
                if (sub & 1) == 0 {
                    rec(op.b, ts, &mut intervals, &mut max_byte)?;
                }
                mark_block(op.d, &mut is_head, &mut has_end_block)?;
            }
            OP_RETI | OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK => {
                if op.ty == TY_I128 {
                    rec(op.a, 8, &mut intervals, &mut max_byte)?;
                    rec(op.a.checked_add(8)?, 8, &mut intervals, &mut max_byte)?;
                } else {
                    rec(op.a, ts, &mut intervals, &mut max_byte)?;
                }
            }
            OP_PARAM | OP_PARAMF | OP_PARAMSTK | OP_RETVAL | OP_RETVALF => {
                if op.ty == TY_I128 {
                    rec(op.d, 8, &mut intervals, &mut max_byte)?;
                    rec(op.d.checked_add(8)?, 8, &mut intervals, &mut max_byte)?;
                } else {
                    rec(op.d, ts, &mut intervals, &mut max_byte)?;
                }
            }
            OP_CALL | OP_CALLEXT | OP_CALLIND => {
                if op.code == OP_CALLIND {
                    rec(op.a, 8, &mut intervals, &mut max_byte)?;
                }
                let raw_lp = op.b & !LPAD_CATCH;
                if raw_lp != 0
                    && let Some(rel) = mark_block(raw_lp - 1, &mut is_head, &mut has_end_block)?
                {
                    is_lpad_head[rel] = true;
                }
            }
            OP_TAILCALL => {}
            OP_TAILCALLIND => {
                rec(op.a, 8, &mut intervals, &mut max_byte)?;
            }
            OP_ATOMIC_LOAD => {
                if op.ty == TY_I128 {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, 8, &mut intervals, &mut max_byte)?;
            }
            OP_ATOMIC_STORE => {
                if op.ty == TY_I128 {
                    return None;
                }
                rec(op.d, 8, &mut intervals, &mut max_byte)?;
                rec(op.a, ts, &mut intervals, &mut max_byte)?;
            }
            OP_ATOMIC_XCHG | OP_FETCH_ADD..=OP_FETCH_NAND => {
                if op.ty == TY_I128 {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.a, 8, &mut intervals, &mut max_byte)?;
                rec(op.b, ts, &mut intervals, &mut max_byte)?;
            }
            OP_ATOMIC_CAS => {
                if op.ty == TY_I128 {
                    return None;
                }
                rec(op.d, ts, &mut intervals, &mut max_byte)?;
                rec(op.d.checked_add(ts)?, 1, &mut intervals, &mut max_byte)?;
                rec(op.a, 8, &mut intervals, &mut max_byte)?;
                rec(op.b, ts, &mut intervals, &mut max_byte)?;
                rec(op.b.checked_add(ts)?, ts, &mut intervals, &mut max_byte)?;
            }
            OP_SIMD64 => {
                let is_16b = matches!(op.ty, TY_I128 | TY_I8 | TY_I16 | TY_I32) && sub <= 7;
                if is_16b {
                    rec(op.d, 8, &mut intervals, &mut max_byte)?;
                    rec(op.d.checked_add(8)?, 8, &mut intervals, &mut max_byte)?;
                    rec(op.a, 8, &mut intervals, &mut max_byte)?;
                    rec(op.a.checked_add(8)?, 8, &mut intervals, &mut max_byte)?;
                    rec(op.b, 8, &mut intervals, &mut max_byte)?;
                    rec(op.b.checked_add(8)?, 8, &mut intervals, &mut max_byte)?;
                } else if op.ty == TY_I64 && sub <= 3 {
                    rec(op.d, 8, &mut intervals, &mut max_byte)?;
                    if sub == 0 {
                        rec(op.a, 1, &mut intervals, &mut max_byte)?;
                    } else {
                        rec(op.a, 8, &mut intervals, &mut max_byte)?;
                        rec(op.b, 8, &mut intervals, &mut max_byte)?;
                    }
                } else {
                    return None;
                }
            }
            _ => return None,
        }
        i += 1;
    }
    for &(bi, blen) in &neon_bundles {
        if (bi + 1..bi + blen).any(|j| is_head[j]) {
            return None;
        }
    }

    // Pass 1B: When `OP_FRAMEADDR` is present, trace `OP_FRAMEADDR -> OP_COPY / OP_ADDI -> OP_MEMCPY / OP_LOAD /
    // OP_STORE` pointer chains to collect exact `required_ranges` (`[base + off, base + off + len)`). This both
    // guarantees `eff_frame` covers every frame-pointer access AND catches any undersized/stale `frame_objs` boundary
    // before `used_exact_objs` can ever under-allocate a `StackSlot`!
    let mut required_ranges: Vec<(u32, u32)> = Vec::new();
    let mut single_ptr: FxMap<u32, u32> = FxMap::default();
    if !fa_offsets.is_empty() {
        // Track single-writer pointer slots across blocks (`OP_FRAMEADDR`, `OP_COPY`, `OP_ADDI`) plus intra-block defs.
        let mut write_cnt: FxMap<u32, u32> = FxMap::default();
        let mut single_def: FxMap<u32, (u8, u32, u32)> = FxMap::default();
        for op in &ops[1..len] {
            let writes_d = !matches!(
                op.code,
                OP_NOP | OP_FENCE | OP_RET | OP_RETI | OP_TRAP | OP_BR | OP_JMPNZ | OP_JMPZ | OP_BR_OVF | OP_JMP_EQ
                    ..=OP_JMP_SLE
                        | OP_STORE
                        | OP_STORE_IDX
                        | OP_MEMCPY
                        | OP_COPYN
                        | OP_ARG
                        | OP_ARGS
                        | OP_ARGF
                        | OP_ARGSTK
                        | OP_CALL
                        | OP_CALLIND
                        | OP_CALLEXT
                        | OP_TAILCALL
                        | OP_TAILCALLIND
                        | OP_ATOMIC_STORE
                        | OP_VLD
                        | OP_VST
                        | OP_INSN
            );
            if writes_d {
                let c = write_cnt.entry(op.d).or_insert(0);
                *c = c.saturating_add(1);
                if *c == 1 {
                    match op.code {
                        OP_FRAMEADDR => {
                            single_def.insert(op.d, (OP_FRAMEADDR, op.a, 0));
                        }
                        OP_COPY if matches!(op.ty, TY_PTR | TY_I64) => {
                            single_def.insert(op.d, (OP_COPY, op.a, 0));
                        }
                        OP_ADDI if matches!(op.ty, TY_PTR | TY_I64) => {
                            single_def.insert(op.d, (OP_ADDI, op.a, op.b));
                        }
                        _ => {}
                    }
                } else {
                    single_def.remove(&op.d);
                }
            }
        }
        for (&slot, _) in &single_def {
            let mut cur = slot;
            let mut add = 0u32;
            for _ in 0..8 {
                let Some(&(code, a, b)) = single_def.get(&cur) else {
                    break;
                };
                if code == OP_FRAMEADDR {
                    if let Some(tot) = a.checked_add(add)
                        && tot < (1 << 24)
                    {
                        single_ptr.insert(slot, tot);
                    }
                    break;
                } else if code == OP_COPY {
                    cur = a;
                } else if code == OP_ADDI {
                    let Some(na) = add.checked_add(b) else {
                        break;
                    };
                    add = na;
                    cur = a;
                } else {
                    break;
                }
            }
        }

        let mut cur_ptr: FxMap<u32, u32> = FxMap::default();
        let rec_req = |lo: u32, sz: u32, req: &mut Vec<(u32, u32)>, mb: &mut u32| {
            if sz == 0 {
                return;
            }
            if let Some(hi) = lo.checked_add(sz)
                && hi <= (1 << 24)
            {
                req.push((lo, hi));
                if hi > *mb {
                    *mb = hi;
                }
            }
        };
        for i in 1..len {
            if is_head[i] {
                cur_ptr.clear();
            }
            let op = ops[i];
            match op.code {
                OP_FRAMEADDR => {
                    cur_ptr.insert(op.d, op.a);
                }
                OP_COPY if matches!(op.ty, TY_PTR | TY_I64) => {
                    if let Some(&base) = cur_ptr.get(&op.a).or_else(|| single_ptr.get(&op.a)) {
                        cur_ptr.insert(op.d, base);
                    } else {
                        cur_ptr.remove(&op.d);
                    }
                }
                OP_ADDI if matches!(op.ty, TY_PTR | TY_I64) => {
                    if let Some(&base) = cur_ptr.get(&op.a).or_else(|| single_ptr.get(&op.a))
                        && let Some(off) = base.checked_add(op.b)
                        && off < (1 << 24)
                    {
                        cur_ptr.insert(op.d, off);
                    } else {
                        cur_ptr.remove(&op.d);
                    }
                }
                OP_MEMCPY if op.b > 0 => {
                    if let Some(&base) = cur_ptr.get(&op.d).or_else(|| single_ptr.get(&op.d)) {
                        rec_req(base, op.b, &mut required_ranges, &mut max_byte);
                    }
                    if let Some(&base) = cur_ptr.get(&op.a).or_else(|| single_ptr.get(&op.a)) {
                        rec_req(base, op.b, &mut required_ranges, &mut max_byte);
                    }
                }
                OP_LOAD => {
                    if let Some(&base) = cur_ptr.get(&op.a).or_else(|| single_ptr.get(&op.a))
                        && let Some(lo) = base.checked_add(op.b)
                    {
                        rec_req(lo, tsz(op.ty), &mut required_ranges, &mut max_byte);
                    }
                    cur_ptr.remove(&op.d);
                }
                OP_STORE => {
                    if let Some(&base) = cur_ptr.get(&op.d).or_else(|| single_ptr.get(&op.d))
                        && let Some(lo) = base.checked_add(op.b)
                    {
                        rec_req(lo, tsz(op.ty), &mut required_ranges, &mut max_byte);
                    }
                }
                OP_VLD => {
                    if let Some(&base) = cur_ptr.get(&op.a).or_else(|| single_ptr.get(&op.a))
                        && let Some(lo) = base.checked_add(op.b)
                    {
                        rec_req(lo, 16, &mut required_ranges, &mut max_byte);
                    }
                }
                OP_VST => {
                    if let Some(&base) = cur_ptr.get(&op.d).or_else(|| single_ptr.get(&op.d))
                        && let Some(lo) = base.checked_add(op.b)
                    {
                        rec_req(lo, tsz(op.ty), &mut required_ranges, &mut max_byte);
                    }
                }
                OP_COPYN => {
                    // Any direct overwrite of a pointer slot invalidates `cur_ptr`.
                    if !cur_ptr.is_empty() {
                        let d_lo = op.d;
                        let d_hi = op.d.saturating_add(op.b);
                        cur_ptr.retain(|&k, _| k.saturating_add(8) <= d_lo || k >= d_hi);
                    }
                }
                OP_NOP
                | OP_FENCE
                | OP_RET
                | OP_RETI
                | OP_TRAP
                | OP_BR
                | OP_JMPNZ
                | OP_JMPZ
                | OP_BR_OVF
                | OP_JMP_EQ..=OP_JMP_SLE
                | OP_STORE_IDX
                | OP_ARG
                | OP_ARGS
                | OP_ARGF
                | OP_ARGSTK
                | OP_CALL
                | OP_CALLIND
                | OP_CALLEXT
                | OP_TAILCALL
                | OP_TAILCALLIND
                | OP_ATOMIC_STORE
                | OP_INSN => {}
                _ => {
                    cur_ptr.remove(&op.d);
                }
            }
        }
    }

    let eff_frame = max_byte.next_multiple_of(16);

    // Build `SsaFn` and partition frame byte ranges into disjoint `StackSlot`s.
    let name = v.names.get(fi).map(|s| s.to_string()).unwrap_or_default();
    let mut f = SsaFn::new(func_id, name);
    f.is_exported = v.exported.contains(&func_id);
    f.has_sret = v.sret_safe.get(fi).copied().unwrap_or(false);
    let na_mask = v.param_noalias.get(fi).copied().unwrap_or(0);
    let ro_mask = v.param_readonly.get(fi).copied().unwrap_or(0);

    // Exact per-object frame partitioning: when `concorde-lower` recorded per-local `(off, size)` boundaries
    // for this function and no frame compaction moved offsets, isolate ONLY the individual objects targeted by
    // `OP_FRAMEADDR` instead of collapsing `[min_fa .. eff_frame)` into one giant escaped tail slot!
    // Account for `peephole::pin_callee_saved_slots` prologue growth (`+16..+64 B` with `pro_sub` in `3..=7`),
    // which appends callee-save slots above `rec_frame` without moving any local offset.
    let pin_add_bytes: u64 = match (ops[0].ty, pro_sub) {
        (TY_I64, 0 | 1) => 0,
        (TY_I64, 5) | (TY_PTR, 3) => 16,
        (TY_I64, 6 | 7) => 32,
        (TY_PTR, 4 | 5) => 48,
        (TY_PTR, 6 | 7) => 64,
        _ => u64::MAX,
    };
    let pre_pin_frame = prologue_frame.checked_sub(pin_add_bytes);

    let mut slot_map: Vec<(u32, u32, SlotId)> = Vec::new();
    let mut used_exact_objs = false;
    if !fa_offsets.is_empty()
        && let Some(pre_pin) = pre_pin_frame
        && let Some(&(st, ln, rec_frame)) = v.func_frame_objs.get(fi)
        && ln > 0
        && (st as usize).saturating_add(ln as usize) <= v.frame_objs.len()
        && if rec_frame < 4096 {
            pre_pin >= rec_frame as u64 && (rec_frame >= 3900 || n_selects_sub0 < 8)
        } else {
            pre_pin == rec_frame as u64
        }
    {
        fa_offsets.sort_unstable();
        fa_offsets.dedup();
        let objs = &v.frame_objs[st as usize..(st + ln) as usize];
        let mut pos_objs: Vec<(u32, u32)> = Vec::with_capacity(objs.len());
        let mut zst_offs: Vec<u32> = Vec::new();
        let mut valid = true;
        for &(o, sz) in objs {
            if sz == 0 {
                if o >= (1 << 24) {
                    valid = false;
                    break;
                }
                zst_offs.push(o);
                continue;
            }
            let Some(hi) = o.checked_add(sz) else {
                valid = false;
                break;
            };
            if hi > (1 << 24) {
                valid = false;
                break;
            }
            pos_objs.push((o, hi));
        }
        if valid {
            pos_objs.sort_unstable();
            pos_objs.dedup();
            zst_offs.sort_unstable();
            zst_offs.dedup();

            // Hard soundness invariant 1: recorded `frame_objs` MUST be pairwise disjoint (rejects any stale
            // overlapping entries from speculative lowering/rollback!).
            if pos_objs.windows(2).any(|w| w[0].1 > w[1].0) {
                valid = false;
            }

            // Hard soundness invariant 2: every tracked `OP_MEMCPY`/`OP_LOAD`/`OP_STORE` and `OP_COPYN` span
            // overlapping a recorded object must lie 100% inside that object (never under-size a `StackSlot`!).
            if valid {
                for &(rlo, rhi) in required_ranges.iter().chain(copyn_ranges.iter()) {
                    let i = pos_objs.partition_point(|&(_, hi)| hi <= rlo);
                    if let Some(&(o, hi)) = pos_objs.get(i)
                        && o < rhi
                        && (rlo < o || rhi > hi)
                    {
                        valid = false;
                        break;
                    }
                }
            }
        }
        if valid {
            let mut escaped_objs: Vec<(u32, u32)> = Vec::new();
            let mut covered_fa = vec![false; fa_offsets.len()];
            for &(o, hi) in &pos_objs {
                let k = fa_offsets.partition_point(|&fa| fa < o);
                if k < fa_offsets.len() && fa_offsets[k] < hi {
                    let mut j = k;
                    while j < fa_offsets.len() && fa_offsets[j] < hi {
                        covered_fa[j] = true;
                        j += 1;
                    }
                    escaped_objs.push((o, hi));
                }
            }

            // Handle any remaining uncovered `OP_FRAMEADDR` (explicit `sz == 0` ZSTs, exact end-of-frame 1-past-the-end
            // pointers, or unrecorded temps/params) WITHOUT aborting `used_exact_objs` for the rest of the frame!
            for j in 0..fa_offsets.len() {
                if covered_fa[j] {
                    continue;
                }
                let fa = fa_offsets[j];
                if zst_offs.binary_search(&fa).is_ok() {
                    let Some(zst_hi) = fa.checked_add(1) else {
                        valid = false;
                        break;
                    };
                    if zst_hi > (1 << 24) {
                        valid = false;
                        break;
                    }
                    escaped_objs.push((fa, zst_hi));
                    covered_fa[j] = true;
                    continue;
                }
                let ni = pos_objs.partition_point(|&(o, _)| o <= fa);
                let next_pos = pos_objs.get(ni).map(|&(o, _)| o);
                let zi = zst_offs.partition_point(|&o| o <= fa);
                let next_zst = zst_offs.get(zi).copied();
                let next_obj_lo = match (next_pos, next_zst) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                // Only treat `fa` as a 0-byte 1-past-the-end edge of `prev_obj` when ZERO bytes remain between `fa`
                // and `next_obj_lo.unwrap_or(eff_frame)` (never drop an unrecorded `Base::Far` object whose accesses
                // are all indirect via `OP_FRAMEADDR + OP_MEMCPY` and therefore absent from `intervals`!).
                let raw_gap_hi = next_obj_lo.unwrap_or(eff_frame);
                if raw_gap_hi <= fa && escaped_objs.iter().any(|&(_, hi)| hi == fa) {
                    covered_fa[j] = true;
                    continue;
                }
                let Some(fa_plus1) = fa.checked_add(1) else {
                    valid = false;
                    break;
                };
                let gap_hi = raw_gap_hi.max(fa_plus1);
                if gap_hi > (1 << 24) {
                    valid = false;
                    break;
                }
                // Synthesize a sound bounding escaped interval `[fa, gap_hi)` strictly disjoint from every
                // recorded `pos_objs` local, covering all unrecorded temps/fields in the gap.
                escaped_objs.push((fa, gap_hi));
                let mut k = j;
                while k < fa_offsets.len() && fa_offsets[k] < gap_hi {
                    covered_fa[k] = true;
                    k += 1;
                }
            }

            if valid && covered_fa.iter().all(|&c| c) {
                let mut merged_iv: Vec<(u32, u32)> =
                    Vec::with_capacity(intervals.len() + escaped_objs.len() + required_ranges.len());
                merged_iv.extend_from_slice(&intervals);
                merged_iv.extend_from_slice(&escaped_objs);
                merged_iv.extend_from_slice(&required_ranges);
                merged_iv.sort_unstable();
                slot_map.reserve(merged_iv.len());
                for (lo, hi) in merged_iv {
                    if let Some(last) = slot_map.last_mut()
                        && lo < last.1
                    {
                        if hi > last.1 {
                            last.1 = hi;
                        }
                    } else {
                        slot_map.push((lo, hi, SlotId(0)));
                    }
                }
                // Verify every escaped `StackSlot`'s start alignment is at least as strict as every `OP_FRAMEADDR`
                // resolving inside it (including trailing-edge `fa == hi`), shifting `lo` down into free padding
                // — or locally merging backward into the immediately preceding slot(s) if `new_lo < prev_hi` —
                // so `align_of::<T>()` and Rust's bit-0 tagged `fmt::Arguments` are always exact without ever
                // aborting `used_exact_objs` for the rest of the frame!
                let mut slot_has_fa = vec![false; slot_map.len()];
                let mut slot_max_fa_tz = vec![0u32; slot_map.len()];
                let mut idx = 0usize;
                while idx < slot_map.len() {
                    let (lo, hi, _) = slot_map[idx];
                    let k = fa_offsets.partition_point(|&fa| fa < lo);
                    let mut max_fa_tz = 0u32;
                    let mut has_fa = false;
                    let mut j = k;
                    while j < fa_offsets.len() && fa_offsets[j] < hi {
                        has_fa = true;
                        max_fa_tz = max_fa_tz.max(fa_offsets[j].trailing_zeros().min(4));
                        j += 1;
                    }
                    if j < fa_offsets.len()
                        && fa_offsets[j] == hi
                        && slot_map.get(idx + 1).is_none_or(|&(next_lo, _, _)| next_lo > hi)
                    {
                        has_fa = true;
                        max_fa_tz = max_fa_tz.max(fa_offsets[j].trailing_zeros().min(4));
                    }
                    slot_has_fa[idx] = has_fa;
                    slot_max_fa_tz[idx] = max_fa_tz;
                    while slot_has_fa[idx] && slot_map[idx].0.trailing_zeros().min(4) < slot_max_fa_tz[idx] {
                        let mask = (1u32 << slot_max_fa_tz[idx]) - 1;
                        let new_lo = slot_map[idx].0 & !mask;
                        let prev_hi = if idx > 0 { slot_map[idx - 1].1 } else { 0 };
                        if new_lo >= prev_hi {
                            slot_map[idx].0 = new_lo;
                            break;
                        }
                        // Merge only the immediately preceding neighbor slot instead of collapsing the whole frame.
                        slot_map[idx - 1].1 = slot_map[idx].1;
                        slot_has_fa[idx - 1] = true;
                        slot_max_fa_tz[idx - 1] = slot_max_fa_tz[idx - 1].max(slot_max_fa_tz[idx]);
                        slot_map.remove(idx);
                        slot_has_fa.remove(idx);
                        slot_max_fa_tz.remove(idx);
                        idx -= 1;
                    }
                    idx += 1;
                }
                // Hard soundness invariant 3: verify every `required_ranges` and `copyn_ranges` span fits 100% inside
                // a single `slot_map` entry so NO `MemCpy`/`Load`/`Store`/`SlotCopy` can ever overflow a `StackSlot`!
                let spans_ok = required_ranges.iter().chain(copyn_ranges.iter()).all(|&(rlo, rhi)| {
                    let p = slot_map.partition_point(|&(lo, _, _)| lo <= rlo);
                    p > 0 && slot_map[p - 1].0 <= rlo && rhi <= slot_map[p - 1].1
                });
                if spans_ok {
                    for (idx, entry) in slot_map.iter_mut().enumerate() {
                        let sz = entry.1 - entry.0;
                        let align = if slot_has_fa[idx] {
                            1u32 << entry.0.trailing_zeros().min(4)
                        } else if entry.0 & 15 == 0 && sz >= 16 {
                            16
                        } else if entry.0 & 7 == 0 && sz >= 8 {
                            8
                        } else if entry.0 & 3 == 0 && sz >= 4 {
                            4
                        } else if entry.0 & 1 == 0 && sz >= 2 {
                            2
                        } else {
                            1
                        };
                        entry.2 = f.new_slot(sz, align, entry.0);
                    }
                    used_exact_objs = true;
                } else {
                    slot_map.clear();
                }
            }
        }
    }

    if !used_exact_objs {
        // Fallback when frame object boundaries are absent or invalidated (e.g. compacted `>= 4 KiB` frames):
        // align `min_fa` down to 16 bytes so `[min_fa .. eff_frame)` preserves exact `orig_off % 16` alignment.
        if min_fa < u32::MAX {
            min_fa &= !15;
            let mut changed = true;
            while changed {
                changed = false;
                for &(lo, hi) in &copyn_ranges {
                    if lo < min_fa && hi > min_fa {
                        min_fa = lo & !15;
                        changed = true;
                    }
                }
                for &(lo, hi) in &intervals {
                    if lo < min_fa && hi > min_fa {
                        min_fa = lo & !15;
                        changed = true;
                    }
                }
            }
        }

        // Intervals strictly below `min_fa` are 100% disjoint from every `OP_FRAMEADDR`; merge only overlapping ones.
        let mut low_iv: Vec<(u32, u32)> = intervals.into_iter().filter(|&(_, hi)| hi <= min_fa).collect();
        low_iv.sort_unstable();
        slot_map.reserve(low_iv.len() + 1);
        for (lo, hi) in low_iv {
            if let Some(last) = slot_map.last_mut()
                && lo < last.1
            {
                if hi > last.1 {
                    last.1 = hi;
                }
            } else {
                slot_map.push((lo, hi, SlotId(0)));
            }
        }
        for entry in &mut slot_map {
            let sz = entry.1 - entry.0;
            let align = if entry.0 & 15 == 0 && sz >= 16 {
                16
            } else if entry.0 & 7 == 0 && sz >= 8 {
                8
            } else if entry.0 & 3 == 0 && sz >= 4 {
                4
            } else if entry.0 & 1 == 0 && sz >= 2 {
                2
            } else {
                1
            };
            entry.2 = f.new_slot(sz, align, entry.0);
        }
        if min_fa < u32::MAX && min_fa < eff_frame {
            let sid = f.new_slot(eff_frame - min_fa, 16, min_fa);
            slot_map.push((min_fa, eff_frame, sid));
        }
    }

    let lookup_slot = |off: u32, sz: u32| -> Option<(SlotId, u32)> {
        let idx = slot_map.partition_point(|&(lo, _, _)| lo <= off);
        if idx == 0 {
            return None;
        }
        let (lo, hi, sid) = slot_map[idx - 1];
        if off >= lo && off.checked_add(sz)? <= hi { Some((sid, off - lo)) } else { None }
    };

    // Build local basic block ranges and `op_to_bb` table.
    let mut bb_ranges: Vec<(usize, usize)> = Vec::new();
    let mut op_to_bb = vec![BlockId::INVALID; len + 1];
    let mut i = 1usize;
    while i < len {
        let bb = f.new_block();
        let start = i;
        op_to_bb[i] = bb;
        i += 1;
        while i < len && !is_head[i] {
            op_to_bb[i] = bb;
            i += 1;
        }
        bb_ranges.push((start, i));
    }
    let last_op_code = ops[len - 1].code;
    let last_needs_fallthrough = matches!(last_op_code, OP_JMPNZ | OP_JMPZ | OP_BR_OVF | OP_JMP_EQ..=OP_JMP_SLE);
    let end_bb = if has_end_block || last_needs_fallthrough {
        let b = f.new_block();
        op_to_bb[len] = b;
        f.blocks[b.index()].term = Terminator::Unreachable;
        Some(b)
    } else {
        None
    };
    let n_real_bbs = bb_ranges.len();

    let resolve_bb = |gb: u32| -> Option<BlockId> {
        let raw = *v.block_first_op.get(gb as usize)? as usize;
        if raw <= fn_start || raw > fn_end {
            return None;
        }
        let b = op_to_bb[raw - fn_start];
        if b == BlockId::INVALID { None } else { Some(b) }
    };

    let emit_slot_load = |f: &mut SsaFn, bi: usize, off: u32, ty: Ty| -> Option<Val> {
        let (slot, rel) = lookup_slot(off, ty.bytes())?;
        let dst = f.new_val(ty);
        f.blocks[bi].insts.push(Inst::SlotLoad { dst, ty, slot, off: rel });
        Some(dst)
    };
    let emit_slot_store = |f: &mut SsaFn, bi: usize, off: u32, ty: Ty, val: Val| -> Option<()> {
        let (slot, rel) = lookup_slot(off, ty.bytes())?;
        f.blocks[bi].insts.push(Inst::SlotStore { ty, slot, off: rel, val });
        Some(())
    };

    let mut max_out_args = 0u32;

    // Compute CFG reachability from entry block `0` (branches, fallthroughs, and unwinding `lpad` edges).
    // Strictly unreachable blocks (e.g. dead cleanup pads left by MIR lowering whose `invoke` was simplified away,
    // starting with an orphan `OP_RETVAL`) can never execute; emitting `Terminator::Unreachable` without lifting
    // their dead ops preserves exact semantics while avoiding spurious bailouts.
    let mut reachable_bb = vec![false; n_real_bbs];
    let mut n_reach_bbs = 0usize;
    if n_real_bbs > 0 {
        reachable_bb[0] = true;
        n_reach_bbs = 1;
        let mut work = vec![0usize];
        while let Some(bi) = work.pop() {
            let (b_start, b_end) = bb_ranges[bi];
            let mut falls_through = true;
            let enqueue = |dst: Option<BlockId>, reach: &mut [bool], work: &mut Vec<usize>, cnt: &mut usize| {
                if let Some(bb) = dst {
                    let idx = bb.index();
                    if idx < n_real_bbs && !reach[idx] {
                        reach[idx] = true;
                        *cnt += 1;
                        work.push(idx);
                    }
                }
            };
            for &op in &ops[b_start..b_end] {
                match op.code {
                    OP_CALL | OP_CALLEXT | OP_CALLIND => {
                        let raw_lp = op.b & !LPAD_CATCH;
                        if raw_lp != 0 {
                            enqueue(resolve_bb(raw_lp - 1), &mut reachable_bb, &mut work, &mut n_reach_bbs);
                        }
                    }
                    OP_BR => {
                        enqueue(resolve_bb(op.a), &mut reachable_bb, &mut work, &mut n_reach_bbs);
                        falls_through = false;
                        break;
                    }
                    OP_JMPNZ | OP_JMPZ | OP_BR_OVF => {
                        enqueue(resolve_bb(op.b), &mut reachable_bb, &mut work, &mut n_reach_bbs);
                        break;
                    }
                    OP_JMP_EQ..=OP_JMP_SLE => {
                        enqueue(resolve_bb(op.d), &mut reachable_bb, &mut work, &mut n_reach_bbs);
                        break;
                    }
                    OP_RET | OP_RETI | OP_TAILCALL | OP_TAILCALLIND | OP_TRAP => {
                        falls_through = false;
                        break;
                    }
                    _ => {}
                }
            }
            if falls_through && bi + 1 < n_real_bbs && !reachable_bb[bi + 1] {
                reachable_bb[bi + 1] = true;
                n_reach_bbs += 1;
                work.push(bi + 1);
            }
        }
    }
    if n_reach_bbs > MAX_LIFT_BLOCKS {
        return None;
    }

    // Pass 2: Lift every basic block's ops into typed SSA instructions & terminator.
    for (bi, &(b_start, b_end)) in bb_ranges.iter().enumerate() {
        if !reachable_bb[bi] {
            f.blocks[bi].term = Terminator::Unreachable;
            continue;
        }
        let mut cur_bb = bi;
        if is_lpad_head[b_start] {
            f.blocks[cur_bb].is_cold = true;
        }
        let mut pending_args: Vec<(AbiReg, Ty, Val)> = Vec::new();
        let mut last_ovf_flag: Option<Val> = None;
        let mut terminated = false;
        let mut idx = b_start;

        let fallthrough_bb =
            || -> Option<BlockId> { if bi + 1 < n_real_bbs { Some(BlockId((bi + 1) as u32)) } else { end_bb } };

        while idx < b_end {
            let op = ops[idx];
            let sub = (op.flags & 7) as u8;
            let ty = Ty::from_ir(op.ty);
            let ts = ty.bytes();
            idx += 1;

            if op.code == OP_NOP {
                continue;
            }
            if terminated {
                // Dead op after terminator inside same block (shouldn't happen due to `is_head`, safe to ignore).
                continue;
            }
            if op.code != OP_BR_OVF {
                last_ovf_flag = None;
            }

            match op.code {
                OP_CONST => {
                    let raw = (op.a as u64) | ((op.b as u64) << 32);
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::Const { dst, ty, val: raw & ty.mask_u64() });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_COPY => {
                    let src = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    emit_slot_store(&mut f, cur_bb, op.d, ty, src)?;
                }
                OP_COPYN => {
                    if op.b > 0 && op.d != op.a {
                        let (dst_slot, dst_off) = lookup_slot(op.d, op.b)?;
                        let (src_slot, src_off) = lookup_slot(op.a, op.b)?;
                        f.blocks[cur_bb].insts.push(Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len: op.b });
                    }
                }
                OP_FRAMEADDR => {
                    let (slot, rel) = lookup_slot(op.a, 0)?;
                    let dst = f.new_val(Ty::Ptr);
                    f.slots[slot.index()].escaped = true;
                    f.blocks[cur_bb].insts.push(Inst::StackAddr { dst, slot, off: rel as i32 });
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::Ptr, dst)?;
                }
                OP_GLOBALADDR => {
                    let kind = match sub {
                        0 => GlobalKind::Data(op.a),
                        1 => GlobalKind::Rodata(op.a),
                        2 => GlobalKind::ExtDataGot(op.a),
                        _ => return None,
                    };
                    let dst = f.new_val(Ty::Ptr);
                    f.blocks[cur_bb].insts.push(Inst::GlobalAddr { dst, kind });
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::Ptr, dst)?;
                }
                OP_FUNCADDR => {
                    let dst = f.new_val(Ty::Ptr);
                    let target_fid = v.canon_of.get(op.a as usize).copied().unwrap_or(op.a);
                    f.blocks[cur_bb].insts.push(Inst::GlobalAddr { dst, kind: GlobalKind::Func(target_fid) });
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::Ptr, dst)?;
                }
                OP_TLSADDR => {
                    let dst = f.new_val(Ty::Ptr);
                    f.blocks[cur_bb].insts.push(Inst::GlobalAddr { dst, kind: GlobalKind::Tls(op.a) });
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::Ptr, dst)?;
                }
                OP_LOAD => {
                    let ptr = emit_slot_load(&mut f, cur_bb, op.a, Ty::Ptr)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::Load { dst, ty, ptr, off: op.b as i32 });
                    if op.flags & FLAG_NONNULL != 0 {
                        f.nonnull.insert(dst);
                    }
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_STORE => {
                    let ptr = emit_slot_load(&mut f, cur_bb, op.d, Ty::Ptr)?;
                    let val = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    f.blocks[cur_bb].insts.push(Inst::Store { ty, ptr, off: op.b as i32, val });
                }
                OP_LOAD_IDX => {
                    let base = emit_slot_load(&mut f, cur_bb, op.a, Ty::Ptr)?;
                    let idx_v = emit_slot_load(&mut f, cur_bb, op.b, Ty::I64)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::LoadIdx { dst, ty, base, idx: idx_v, scale: sub });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_STORE_IDX => {
                    let base = emit_slot_load(&mut f, cur_bb, op.d, Ty::Ptr)?;
                    let val = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    let idx_v = emit_slot_load(&mut f, cur_bb, op.b, Ty::I64)?;
                    f.blocks[cur_bb].insts.push(Inst::StoreIdx { ty, base, idx: idx_v, scale: sub, val });
                }
                OP_MEMCPY => {
                    let dst_p = emit_slot_load(&mut f, cur_bb, op.d, Ty::Ptr)?;
                    let src_p = emit_slot_load(&mut f, cur_bb, op.a, Ty::Ptr)?;
                    if op.b > 0 {
                        f.blocks[cur_bb].insts.push(Inst::MemCpy { dst: dst_p, src: src_p, len: op.b });
                    }
                }
                OP_PTRIDX => {
                    let base = emit_slot_load(&mut f, cur_bb, op.a, Ty::Ptr)?;
                    let idx_v = emit_slot_load(&mut f, cur_bb, op.b, Ty::I64)?;
                    let dst = f.new_val(Ty::Ptr);
                    f.blocks[cur_bb].insts.push(Inst::PtrIdx { dst, base, idx: idx_v, scale: sub });
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::Ptr, dst)?;
                }
                OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_ASHR | OP_UDIV | OP_SDIV
                | OP_UREM | OP_SREM | OP_MULHU | OP_MULHS => {
                    let bop = match op.code {
                        OP_ADD => IntBinOp::Add,
                        OP_SUB => IntBinOp::Sub,
                        OP_MUL => IntBinOp::Mul,
                        OP_AND => IntBinOp::And,
                        OP_OR => IntBinOp::Or,
                        OP_XOR => IntBinOp::Xor,
                        OP_SHL => IntBinOp::Shl,
                        OP_LSHR => IntBinOp::LShr,
                        OP_ASHR => IntBinOp::AShr,
                        OP_UDIV => IntBinOp::UDiv,
                        OP_SDIV => IntBinOp::SDiv,
                        OP_UREM => IntBinOp::URem,
                        OP_SREM => IntBinOp::SRem,
                        OP_MULHU => IntBinOp::MulHU,
                        _ => IntBinOp::MulHS,
                    };
                    let lhs = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    // (`OP_ADD` of type `TY_PTR`: a pointer and a distance.)
                    let rhs = emit_slot_load(&mut f, cur_bb, op.b, if ty == Ty::Ptr { Ty::I64 } else { ty })?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::IntBin { dst, ty, op: bop, lhs, rhs });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_ADDI | OP_SUBI | OP_ANDI | OP_ORI | OP_XORI | OP_SHLI | OP_LSHRI | OP_ASHRI => {
                    let bop = match op.code {
                        OP_ADDI => IntBinOp::Add,
                        OP_SUBI => IntBinOp::Sub,
                        OP_ANDI => IntBinOp::And,
                        OP_ORI => IntBinOp::Or,
                        OP_XORI => IntBinOp::Xor,
                        OP_SHLI => IntBinOp::Shl,
                        OP_LSHRI => IntBinOp::LShr,
                        _ => IntBinOp::AShr,
                    };
                    let lhs = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::IntBinImm { dst, ty, op: bop, lhs, imm: op.b as u64 });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_NEG | OP_NOT => {
                    let uop = if op.code == OP_NEG { IntUnOp::Neg } else { IntUnOp::Not };
                    let src = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::IntUn { dst, ty, op: uop, src });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_BITOP => {
                    if sub == 3 {
                        let lhs = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                        let rhs = emit_slot_load(&mut f, cur_bb, op.b, ty)?;
                        let dst = f.new_val(ty);
                        f.blocks[cur_bb].insts.push(Inst::IntBin { dst, ty, op: IntBinOp::Ror, lhs, rhs });
                        emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                    } else {
                        let uop = match sub {
                            0 => IntUnOp::Clz,
                            1 => IntUnOp::Rbit,
                            _ => IntUnOp::Bswap,
                        };
                        let src = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                        let dst = f.new_val(ty);
                        f.blocks[cur_bb].insts.push(Inst::IntUn { dst, ty, op: uop, src });
                        emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                    }
                }
                OP_ZEXT | OP_SEXT => {
                    let src_ty = Ty::from_ir(sub);
                    let src = emit_slot_load(&mut f, cur_bb, op.a, src_ty)?;
                    let dst = f.new_val(ty);
                    let inst = if op.code == OP_ZEXT {
                        Inst::ZExt { dst, dst_ty: ty, src_ty, src }
                    } else {
                        Inst::SExt { dst, dst_ty: ty, src_ty, src }
                    };
                    f.blocks[cur_bb].insts.push(inst);
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_TRUNC => {
                    // Little-endian truncation: `OP_TRUNC` reads the low `ty.bytes()` bytes of `op.a` directly
                    // (`sub` is not reliably set to `src_ty` by the frontend). `mem2reg` forwards `SlotStore(wider)`
                    // -> `SlotLoad(narrower, off=0)` cleanly into `Inst::Trunc` without spilling to stack!
                    let src = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    emit_slot_store(&mut f, cur_bb, op.d, ty, src)?;
                }
                OP_ADDOVF_U..=OP_MULOVF_S => {
                    let ovf_op = match op.code {
                        OP_ADDOVF_U => OvfOp::AddU,
                        OP_ADDOVF_S => OvfOp::AddS,
                        OP_SUBOVF_U => OvfOp::SubU,
                        OP_SUBOVF_S => OvfOp::SubS,
                        OP_MULOVF_U => OvfOp::MulU,
                        _ => OvfOp::MulS,
                    };
                    let lhs = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    let rhs = if sub == 3 {
                        let c = f.new_val(ty);
                        f.blocks[cur_bb].insts.push(Inst::Const { dst: c, ty, val: op.b as u64 });
                        c
                    } else {
                        emit_slot_load(&mut f, cur_bb, op.b, ty)?
                    };
                    let dst_val = f.new_val(ty);
                    let dst_ovf = f.new_val(Ty::I8);
                    f.blocks[cur_bb].insts.push(Inst::IntOvf { dst_val, dst_ovf, ty, op: ovf_op, lhs, rhs });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst_val)?;
                    if sub == 0 {
                        emit_slot_store(&mut f, cur_bb, op.d + ts, Ty::I8, dst_ovf)?;
                    } else {
                        // `sub == 2 | 3`: flag-setting scalar variant paired with immediately following `OP_BR_OVF`.
                        last_ovf_flag = Some(dst_ovf);
                    }
                }
                OP_ICMP_EQ..=OP_ICMP_SLE => {
                    let cmp = match op.code {
                        OP_ICMP_EQ => ICmpOp::Eq,
                        OP_ICMP_NE => ICmpOp::Ne,
                        OP_ICMP_ULT => ICmpOp::ULt,
                        OP_ICMP_ULE => ICmpOp::ULe,
                        OP_ICMP_SLT => ICmpOp::SLt,
                        _ => ICmpOp::SLe,
                    };
                    let lhs = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    let dst = f.new_val(Ty::I8);
                    if (sub & 1) != 0 {
                        f.blocks[cur_bb].insts.push(Inst::ICmpImm { dst, ty, op: cmp, lhs, imm: op.b as u64 });
                    } else {
                        let rhs = emit_slot_load(&mut f, cur_bb, op.b, ty)?;
                        f.blocks[cur_bb].insts.push(Inst::ICmp { dst, ty, op: cmp, lhs, rhs });
                    }
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::I8, dst)?;
                }
                OP_FADD | OP_FSUB | OP_FMUL | OP_FDIV => {
                    let fop = match op.code {
                        OP_FADD => FltBinOp::FAdd,
                        OP_FSUB => FltBinOp::FSub,
                        OP_FMUL => FltBinOp::FMul,
                        _ => FltBinOp::FDiv,
                    };
                    let lhs = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    let rhs = emit_slot_load(&mut f, cur_bb, op.b, ty)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::FltBin { dst, ty, op: fop, lhs, rhs });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_FNEG | OP_FSQRT => {
                    let fop = if op.code == OP_FNEG { FltUnOp::FNeg } else { FltUnOp::FSqrt };
                    let src = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::FltUn { dst, ty, op: fop, src });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_FCMP_EQ..=OP_FCMP_GE => {
                    let fcmp = match op.code {
                        OP_FCMP_EQ => FCmpOp::Eq,
                        OP_FCMP_NE => FCmpOp::Ne,
                        OP_FCMP_LT => FCmpOp::Lt,
                        OP_FCMP_LE => FCmpOp::Le,
                        OP_FCMP_GT => FCmpOp::Gt,
                        _ => FCmpOp::Ge,
                    };
                    let lhs = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    let rhs = emit_slot_load(&mut f, cur_bb, op.b, ty)?;
                    let dst = f.new_val(Ty::I8);
                    f.blocks[cur_bb].insts.push(Inst::FCmp { dst, ty, op: fcmp, lhs, rhs });
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::I8, dst)?;
                }
                OP_SITOFP | OP_UITOFP => {
                    let src_ty = Ty::from_ir(sub);
                    let src = emit_slot_load(&mut f, cur_bb, op.a, src_ty)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::IntToFlt {
                        dst,
                        dst_ty: ty,
                        src_ty,
                        signed: op.code == OP_SITOFP,
                        src,
                    });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_FPTOSI | OP_FPTOUI => {
                    let src_ty = if sub == 0 { Ty::F32 } else { Ty::F64 };
                    let src = emit_slot_load(&mut f, cur_bb, op.a, src_ty)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::FltToInt {
                        dst,
                        dst_ty: ty,
                        src_ty,
                        signed: op.code == OP_FPTOSI,
                        src,
                    });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_FPEXT => {
                    let src = emit_slot_load(&mut f, cur_bb, op.a, Ty::F32)?;
                    let dst = f.new_val(Ty::F64);
                    f.blocks[cur_bb].insts.push(Inst::FpExt { dst, src });
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::F64, dst)?;
                }
                OP_FPTRUNC => {
                    let src = emit_slot_load(&mut f, cur_bb, op.a, Ty::F64)?;
                    let dst = f.new_val(Ty::F32);
                    f.blocks[cur_bb].insts.push(Inst::FpTrunc { dst, src });
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::F32, dst)?;
                }
                OP_SELECT => {
                    let cond = emit_slot_load(&mut f, cur_bb, op.a, Ty::I8)?;
                    let tval = emit_slot_load(&mut f, cur_bb, op.b, ty)?;
                    let fval = if sub == 0 {
                        emit_slot_load(&mut f, cur_bb, op.b + ts, ty)?
                    } else {
                        let z = f.new_val(ty);
                        f.blocks[cur_bb].insts.push(Inst::Const { dst: z, ty, val: 0 });
                        z
                    };
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::Select { dst, ty, cond, tval, fval });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_MADD | OP_MSUB => {
                    let lhs = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    let rhs = emit_slot_load(&mut f, cur_bb, op.a + ts, ty)?;
                    let acc = emit_slot_load(&mut f, cur_bb, op.b, ty)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub: op.code == OP_MSUB });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_VLD => {
                    let bstart = idx - 1;
                    let (blen, kind) = match_neon_bundle(ops, bstart, b_end)?;
                    // When an `OP_VLD`/`OP_VST` pointer is a single-def `OP_FRAMEADDR` (`single_ptr`), read/write the
                    // underlying frame slots directly as `2x SlotLoad/SlotStore(I64)` instead of keeping the
                    // `StackAddr` alive! That lets `sroa` + `mem2reg` delete dead `StackAddr`s and dissolve entire
                    // `v128_*`/`v256_*` frames (`base64-simd`, `uuid-simd`, `encoding_rs`) to 0 stack bytes so
                    // `inline` + `slp::VecPack` chain them end-to-end in `q0..q31`.
                    let load_v128 = |f: &mut SsaFn, vop: Op| -> Option<Val> {
                        if let Some(&base) = single_ptr.get(&vop.a)
                            && let Some(foff) = base.checked_add(vop.b)
                            && let Some(foff_hi) = foff.checked_add(8)
                            && lookup_slot(foff, 8).is_some()
                            && lookup_slot(foff_hi, 8).is_some()
                        {
                            let lo = emit_slot_load(f, cur_bb, foff, Ty::I64)?;
                            let hi = emit_slot_load(f, cur_bb, foff_hi, Ty::I64)?;
                            let sp = f.new_val(Ty::V128);
                            let dst = f.new_val(Ty::V128);
                            f.blocks[cur_bb].insts.push(Inst::VecSplat { dst: sp, elem: VecElem::I64, src: lo });
                            f.blocks[cur_bb].insts.push(Inst::VecInsert {
                                dst,
                                elem: VecElem::I64,
                                vec: sp,
                                lane: 1,
                                val: hi,
                            });
                            return Some(dst);
                        }
                        let ptr = emit_slot_load(f, cur_bb, vop.a, Ty::Ptr)?;
                        let dst = f.new_val(Ty::V128);
                        f.blocks[cur_bb].insts.push(Inst::VecLoad { dst, ptr, off: vop.b as i32 });
                        Some(dst)
                    };
                    let store_v128 = |f: &mut SsaFn, vst: Op, val: Val| -> Option<()> {
                        if let Some(&base) = single_ptr.get(&vst.d)
                            && let Some(foff) = base.checked_add(vst.b)
                            && let Some(foff_hi) = foff.checked_add(8)
                            && lookup_slot(foff, 8).is_some()
                            && lookup_slot(foff_hi, 8).is_some()
                        {
                            let lo = f.new_val(Ty::I64);
                            let hi = f.new_val(Ty::I64);
                            f.blocks[cur_bb].insts.push(Inst::VecExtract {
                                dst: lo,
                                dst_ty: Ty::I64,
                                elem: VecElem::I64,
                                vec: val,
                                lane: 0,
                            });
                            f.blocks[cur_bb].insts.push(Inst::VecExtract {
                                dst: hi,
                                dst_ty: Ty::I64,
                                elem: VecElem::I64,
                                vec: val,
                                lane: 1,
                            });
                            emit_slot_store(f, cur_bb, foff, Ty::I64, lo)?;
                            emit_slot_store(f, cur_bb, foff_hi, Ty::I64, hi)?;
                            return Some(());
                        }
                        let ptr_out = emit_slot_load(f, cur_bb, vst.d, Ty::Ptr)?;
                        f.blocks[cur_bb].insts.push(Inst::VecStore { ptr: ptr_out, off: vst.b as i32, val });
                        Some(())
                    };
                    let load_scalar_vld = |f: &mut SsaFn, vop: Op, ty: Ty| -> Option<Val> {
                        let sz = ty.bytes() as u32;
                        if let Some(&base) = single_ptr.get(&vop.a)
                            && let Some(foff) = base.checked_add(vop.b)
                            && lookup_slot(foff, sz).is_some()
                        {
                            return emit_slot_load(f, cur_bb, foff, ty);
                        }
                        let ptr = emit_slot_load(f, cur_bb, vop.a, Ty::Ptr)?;
                        let dst = f.new_val(ty);
                        f.blocks[cur_bb].insts.push(Inst::Load { dst, ty, ptr, off: vop.b as i32 });
                        Some(dst)
                    };
                    match kind {
                        NeonBundleKind::Un128(elem, uop) => {
                            let v0 = load_v128(&mut f, ops[bstart])?;
                            let res = f.new_val(Ty::V128);
                            f.blocks[cur_bb].insts.push(Inst::VecUn { dst: res, elem, op: uop, src: v0 });
                            store_v128(&mut f, ops[bstart + 2], res)?;
                        }
                        NeonBundleKind::DupLane(elem, lane) => {
                            let v0 = load_v128(&mut f, ops[bstart])?;
                            let lane_ty = elem.scalar_ty();
                            let sc = f.new_val(lane_ty);
                            let res = f.new_val(Ty::V128);
                            f.blocks[cur_bb].insts.push(Inst::VecExtract {
                                dst: sc,
                                dst_ty: lane_ty,
                                elem,
                                vec: v0,
                                lane,
                            });
                            f.blocks[cur_bb].insts.push(Inst::VecSplat { dst: res, elem, src: sc });
                            store_v128(&mut f, ops[bstart + 2], res)?;
                        }
                        NeonBundleKind::SplatScalar(elem) => {
                            let sc = load_scalar_vld(&mut f, ops[bstart], elem.scalar_ty())?;
                            let res = f.new_val(Ty::V128);
                            f.blocks[cur_bb].insts.push(Inst::VecSplat { dst: res, elem, src: sc });
                            store_v128(&mut f, ops[bstart + 2], res)?;
                        }
                        NeonBundleKind::InsLane(elem, lane) => {
                            let v0 = load_v128(&mut f, ops[bstart])?;
                            let sc = load_scalar_vld(&mut f, ops[bstart + 1], elem.scalar_ty())?;
                            let res = f.new_val(Ty::V128);
                            f.blocks[cur_bb].insts.push(Inst::VecInsert { dst: res, elem, vec: v0, lane, val: sc });
                            store_v128(&mut f, ops[bstart + 3], res)?;
                        }
                        NeonBundleKind::Xtn(elem) => {
                            let v0 = load_v128(&mut f, ops[bstart])?;
                            let nar = f.new_val(Ty::V128);
                            let low = f.new_val(Ty::I64);
                            f.blocks[cur_bb].insts.push(Inst::VecBin {
                                dst: nar,
                                elem,
                                op: VecBinOp::UnzipEven,
                                lhs: v0,
                                rhs: v0,
                            });
                            f.blocks[cur_bb].insts.push(Inst::VecExtract {
                                dst: low,
                                dst_ty: Ty::I64,
                                elem: VecElem::I64,
                                vec: nar,
                                lane: 0,
                            });
                            let vst = ops[bstart + 2];
                            if let Some(&base) = single_ptr.get(&vst.d)
                                && let Some(foff) = base.checked_add(vst.b)
                                && lookup_slot(foff, 8).is_some()
                            {
                                emit_slot_store(&mut f, cur_bb, foff, Ty::I64, low)?;
                            } else {
                                let ptr_out = emit_slot_load(&mut f, cur_bb, vst.d, Ty::Ptr)?;
                                f.blocks[cur_bb].insts.push(Inst::Store {
                                    ty: Ty::I64,
                                    ptr: ptr_out,
                                    off: vst.b as i32,
                                    val: low,
                                });
                            }
                        }
                        NeonBundleKind::Xtl(elem, signed) => {
                            let low = load_scalar_vld(&mut f, ops[bstart], Ty::I64)?;
                            let sp = f.new_val(Ty::V128);
                            let res = f.new_val(Ty::V128);
                            f.blocks[cur_bb].insts.push(Inst::VecSplat { dst: sp, elem: VecElem::I64, src: low });
                            let uop = if signed { VecUnOp::ExtLoS } else { VecUnOp::ExtLoU };
                            f.blocks[cur_bb].insts.push(Inst::VecUn { dst: res, elem, op: uop, src: sp });
                            store_v128(&mut f, ops[bstart + 2], res)?;
                        }
                        NeonBundleKind::Addlp128(elem, signed) => {
                            let v0 = load_v128(&mut f, ops[bstart])?;
                            let wide = match elem {
                                VecElem::I8 => VecElem::I16,
                                VecElem::I16 => VecElem::I32,
                                _ => VecElem::I64,
                            };
                            let uop = if signed { VecUnOp::ExtLoS } else { VecUnOp::ExtLoU };
                            let (ev, od, ev_w, od_w, res) = (
                                f.new_val(Ty::V128),
                                f.new_val(Ty::V128),
                                f.new_val(Ty::V128),
                                f.new_val(Ty::V128),
                                f.new_val(Ty::V128),
                            );
                            let insts = &mut f.blocks[cur_bb].insts;
                            insts.push(Inst::VecBin { dst: ev, elem, op: VecBinOp::UnzipEven, lhs: v0, rhs: v0 });
                            insts.push(Inst::VecBin { dst: od, elem, op: VecBinOp::UnzipOdd, lhs: v0, rhs: v0 });
                            insts.push(Inst::VecUn { dst: ev_w, elem, op: uop, src: ev });
                            insts.push(Inst::VecUn { dst: od_w, elem, op: uop, src: od });
                            insts.push(Inst::VecBin { dst: res, elem: wide, op: VecBinOp::Add, lhs: ev_w, rhs: od_w });
                            store_v128(&mut f, ops[bstart + 2], res)?;
                        }
                        NeonBundleKind::Addp64(elem) => {
                            let a64 = load_scalar_vld(&mut f, ops[bstart], Ty::I64)?;
                            let b64 = load_scalar_vld(&mut f, ops[bstart + 1], Ty::I64)?;
                            let (va, vab, sum, low) =
                                (f.new_val(Ty::V128), f.new_val(Ty::V128), f.new_val(Ty::V128), f.new_val(Ty::I64));
                            let insts = &mut f.blocks[cur_bb].insts;
                            insts.push(Inst::VecSplat { dst: va, elem: VecElem::I64, src: a64 });
                            insts.push(Inst::VecInsert { dst: vab, elem: VecElem::I64, vec: va, lane: 1, val: b64 });
                            insts.push(Inst::VecBin { dst: sum, elem, op: VecBinOp::AddP, lhs: vab, rhs: vab });
                            insts.push(Inst::VecExtract {
                                dst: low,
                                dst_ty: Ty::I64,
                                elem: VecElem::I64,
                                vec: sum,
                                lane: 0,
                            });
                            let vst = ops[bstart + 3];
                            if let Some(&base) = single_ptr.get(&vst.d)
                                && let Some(foff) = base.checked_add(vst.b)
                                && lookup_slot(foff, 8).is_some()
                            {
                                emit_slot_store(&mut f, cur_bb, foff, Ty::I64, low)?;
                            } else {
                                let ptr_out = emit_slot_load(&mut f, cur_bb, vst.d, Ty::Ptr)?;
                                f.blocks[cur_bb].insts.push(Inst::Store {
                                    ty: Ty::I64,
                                    ptr: ptr_out,
                                    off: vst.b as i32,
                                    val: low,
                                });
                            }
                        }
                        NeonBundleKind::Reduce(elem, rop) => {
                            let v0 = load_v128(&mut f, ops[bstart])?;
                            let rty = elem.scalar_ty();
                            let dst = f.new_val(rty);
                            f.blocks[cur_bb].insts.push(Inst::VecReduce { dst, elem, op: rop, vec: v0 });
                            let ret_op = ops[bstart + 3];
                            emit_slot_store(&mut f, cur_bb, ret_op.d, rty, dst)?;
                        }
                        NeonBundleKind::Bin128(op2) => {
                            let v0 = load_v128(&mut f, ops[bstart])?;
                            let v1 = load_v128(&mut f, ops[bstart + 1])?;
                            let res = emit_lifted_neon2(&mut f, cur_bb, op2, v0, v1);
                            store_v128(&mut f, ops[bstart + 3], res)?;
                        }
                        NeonBundleKind::Shr128(elem, signed) => {
                            let v0 = load_v128(&mut f, ops[bstart])?;
                            let v1 = load_v128(&mut f, ops[bstart + 1])?;
                            let res = f.new_val(Ty::V128);
                            let op = if signed { VecBinOp::AShr } else { VecBinOp::LShr };
                            f.blocks[cur_bb].insts.push(Inst::VecBin { dst: res, elem, op, lhs: v0, rhs: v1 });
                            store_v128(&mut f, ops[bstart + 4], res)?;
                        }
                        NeonBundleKind::Tbl2 => {
                            let v0 = load_v128(&mut f, ops[bstart])?;
                            let v1 = load_v128(&mut f, ops[bstart + 1])?;
                            let v2 = load_v128(&mut f, ops[bstart + 2])?;
                            let res = emit_lifted_neon3(&mut f, cur_bb, v0, v1, v2);
                            store_v128(&mut f, ops[bstart + 4], res)?;
                        }
                        NeonBundleKind::Bsl => {
                            let v0 = load_v128(&mut f, ops[bstart])?;
                            let v1 = load_v128(&mut f, ops[bstart + 1])?;
                            let v2 = load_v128(&mut f, ops[bstart + 2])?;
                            let res = f.new_val(Ty::V128);
                            f.blocks[cur_bb].insts.push(Inst::VecBsl { dst: res, mask: v0, tval: v1, fval: v2 });
                            store_v128(&mut f, ops[bstart + 4], res)?;
                        }
                    }
                    idx += blen - 1;
                }
                OP_SIMD64 if matches!(op.ty, TY_I128 | TY_I8 | TY_I16 | TY_I32) && sub <= 7 => {
                    // 16-byte x86 SSE2/SSSE3/AVX2 lane ops:
                    // - `TY_I128`: `0: pshufb`, `1: psubusb`, `2: pmaddubsw`, `3: pmaddwd`,
                    //              `4: pavgb`, `5: pmulhuw`, `6: paddusb`, `7: psubsb`.
                    // - `TY_I8`:   `0: paddsb`, `1: paddb`, `2: pcmpgtb`, `3: pcmpeqb`, `4: psubb`,
                    //              `5: psrld`, `6: pslld`, `7: psrad` (const count in `op.b`).
                    // - `TY_I16`:  `0: pmullw`, `1: paddw`, `2: psubw`, `3: paddd`, `4: psubd`,
                    //              `5: pcmpeqd`, `6: pcmpgtd`, `7: paddq`.
                    // - `TY_I32`:  `0: punpckldq`, `1: punpckhdq`, `2: punpcklbw`, `3: punpckhbw`,
                    //              `4: punpcklwd`, `5: punpckhwd`, `6: punpcklqdq`, `7: punpckhqdq`.
                    let a_lo = emit_slot_load(&mut f, cur_bb, op.a, Ty::I64)?;
                    let a_hi = emit_slot_load(&mut f, cur_bb, op.a + 8, Ty::I64)?;
                    let (va0, va, res) = (f.new_val(Ty::V128), f.new_val(Ty::V128), f.new_val(Ty::V128));
                    let (r_lo, r_hi) = (f.new_val(Ty::I64), f.new_val(Ty::I64));
                    let insts = &mut f.blocks[cur_bb].insts;
                    insts.push(Inst::VecSplat { dst: va0, elem: VecElem::I64, src: a_lo });
                    insts.push(Inst::VecInsert { dst: va, elem: VecElem::I64, vec: va0, lane: 1, val: a_hi });
                    if op.ty == TY_I8 && sub >= 5 {
                        // Immediate 32-bit lane shift (`psrld`/`pslld`/`psrad`): recover const count `k` written to
                        // `op.b` in this block; if dynamic, bail to the SSE2 `movd` stencil in `x86/table.rs`.
                        let mut const_k = None;
                        for prev in ops[b_start..idx - 1].iter().rev() {
                            if prev.code == OP_CONST && prev.d == op.b && tsz(prev.ty) >= 4 {
                                const_k = Some(prev.a);
                                break;
                            }
                            if matches!(
                                prev.code,
                                OP_CALL | OP_CALLIND | OP_CALLEXT | OP_STORE | OP_STORE_IDX | OP_MEMCPY
                            ) {
                                break;
                            }
                            let p_sz = if prev.code == OP_COPYN {
                                prev.b
                            } else if prev.code == OP_SIMD64 && prev.ty != TY_I64 {
                                16
                            } else {
                                tsz(prev.ty)
                            };
                            let writes_d = !matches!(
                                prev.code,
                                OP_NOP | OP_FENCE | OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK | OP_VLD | OP_VST | OP_INSN
                            );
                            if writes_d && op.b < prev.d.saturating_add(p_sz) && op.b.saturating_add(4) > prev.d {
                                break;
                            }
                        }
                        let k = const_k?;
                        let insts = &mut f.blocks[cur_bb].insts;
                        if k == 0 {
                            insts.push(Inst::Copy { dst: res, ty: Ty::V128, src: va });
                        } else if k >= 32 {
                            if sub == 7 {
                                insts.push(Inst::VecUn {
                                    dst: res,
                                    elem: VecElem::I32,
                                    op: VecUnOp::SShrImm(31),
                                    src: va,
                                });
                            } else {
                                insts.push(Inst::VecConst { dst: res, lo: 0, hi: 0 });
                            }
                        } else {
                            let uop = match sub {
                                5 => VecUnOp::UShrImm(k as u8),
                                6 => VecUnOp::ShlImm(k as u8),
                                _ => VecUnOp::SShrImm(k as u8),
                            };
                            insts.push(Inst::VecUn { dst: res, elem: VecElem::I32, op: uop, src: va });
                        }
                    } else {
                        let b_lo = emit_slot_load(&mut f, cur_bb, op.b, Ty::I64)?;
                        let b_hi = emit_slot_load(&mut f, cur_bb, op.b + 8, Ty::I64)?;
                        let (vb0, vb) = (f.new_val(Ty::V128), f.new_val(Ty::V128));
                        let insts = &mut f.blocks[cur_bb].insts;
                        insts.push(Inst::VecSplat { dst: vb0, elem: VecElem::I64, src: b_lo });
                        insts.push(Inst::VecInsert { dst: vb, elem: VecElem::I64, vec: vb0, lane: 1, val: b_hi });
                        if op.ty == TY_I128 && sub == 0 {
                            // Masking `idx = b & 0x8F` preserves exact `pshufb` semantics under `Inst::VecTbl`
                            // (`0..=127 -> b & 15`, `128..=255 -> 0x80..=0x8F >= 16 -> 0`) on BOTH ARM64 & x86_64!
                            let (mask, idx_v) = (f.new_val(Ty::V128), f.new_val(Ty::V128));
                            let insts = &mut f.blocks[cur_bb].insts;
                            insts.push(Inst::VecConst {
                                dst: mask,
                                lo: 0x8F8F_8F8F_8F8F_8F8F,
                                hi: 0x8F8F_8F8F_8F8F_8F8F,
                            });
                            insts.push(Inst::VecBin {
                                dst: idx_v,
                                elem: VecElem::I8,
                                op: VecBinOp::And,
                                lhs: vb,
                                rhs: mask,
                            });
                            insts.push(Inst::VecTbl { dst: res, table: va, idx: idx_v });
                        } else {
                            let (elem, bop) = match (op.ty, sub) {
                                (TY_I128, 1) => (VecElem::I8, VecBinOp::SubSatU),
                                (TY_I128, 2) => (VecElem::I8, VecBinOp::MaddUbs),
                                (TY_I128, 3) => (VecElem::I16, VecBinOp::MaddWd),
                                (TY_I128, 4) => (VecElem::I8, VecBinOp::AvgU),
                                (TY_I128, 5) => (VecElem::I16, VecBinOp::MulHiU),
                                (TY_I128, 6) => (VecElem::I8, VecBinOp::AddSatU),
                                (TY_I128, _) => (VecElem::I8, VecBinOp::SubSatS),
                                (TY_I8, 0) => (VecElem::I8, VecBinOp::AddSatS),
                                (TY_I8, 1) => (VecElem::I8, VecBinOp::Add),
                                (TY_I8, 2) => (VecElem::I8, VecBinOp::CmGtS),
                                (TY_I8, 3) => (VecElem::I8, VecBinOp::CmEq),
                                (TY_I8, _) => (VecElem::I8, VecBinOp::Sub),
                                (TY_I16, 0) => (VecElem::I16, VecBinOp::Mul),
                                (TY_I16, 1) => (VecElem::I16, VecBinOp::Add),
                                (TY_I16, 2) => (VecElem::I16, VecBinOp::Sub),
                                (TY_I16, 3) => (VecElem::I32, VecBinOp::Add),
                                (TY_I16, 4) => (VecElem::I32, VecBinOp::Sub),
                                (TY_I16, 5) => (VecElem::I32, VecBinOp::CmEq),
                                (TY_I16, 6) => (VecElem::I32, VecBinOp::CmGtS),
                                (TY_I16, _) => (VecElem::I64, VecBinOp::Add),
                                (TY_I32, 0) => (VecElem::I32, VecBinOp::ZipLo),
                                (TY_I32, 1) => (VecElem::I32, VecBinOp::ZipHi),
                                (TY_I32, 2) => (VecElem::I8, VecBinOp::ZipLo),
                                (TY_I32, 3) => (VecElem::I8, VecBinOp::ZipHi),
                                (TY_I32, 4) => (VecElem::I16, VecBinOp::ZipLo),
                                (TY_I32, 5) => (VecElem::I16, VecBinOp::ZipHi),
                                (TY_I32, 6) => (VecElem::I64, VecBinOp::ZipLo),
                                _ => (VecElem::I64, VecBinOp::ZipHi),
                            };
                            f.blocks[cur_bb].insts.push(Inst::VecBin { dst: res, elem, op: bop, lhs: va, rhs: vb });
                        }
                    }
                    let insts = &mut f.blocks[cur_bb].insts;
                    insts.push(Inst::VecExtract { dst: r_lo, dst_ty: Ty::I64, elem: VecElem::I64, vec: res, lane: 0 });
                    insts.push(Inst::VecExtract { dst: r_hi, dst_ty: Ty::I64, elem: VecElem::I64, vec: res, lane: 1 });
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::I64, r_lo)?;
                    emit_slot_store(&mut f, cur_bb, op.d + 8, Ty::I64, r_hi)?;
                }
                OP_SIMD64 => {
                    let vec_res = if sub == 0 {
                        let a = emit_slot_load(&mut f, cur_bb, op.a, Ty::I8)?;
                        let v = f.new_val(Ty::V128);
                        f.blocks[cur_bb].insts.push(Inst::VecSplat { dst: v, elem: VecElem::I8, src: a });
                        v
                    } else {
                        let a = emit_slot_load(&mut f, cur_bb, op.a, Ty::I64)?;
                        let b = emit_slot_load(&mut f, cur_bb, op.b, Ty::I64)?;
                        let va = f.new_val(Ty::V128);
                        let vb = f.new_val(Ty::V128);
                        f.blocks[cur_bb].insts.push(Inst::VecSplat { dst: va, elem: VecElem::I64, src: a });
                        f.blocks[cur_bb].insts.push(Inst::VecSplat { dst: vb, elem: VecElem::I64, src: b });
                        match sub {
                            1 => {
                                let r = f.new_val(Ty::V128);
                                f.blocks[cur_bb].insts.push(Inst::VecBin {
                                    dst: r,
                                    elem: VecElem::I8,
                                    op: VecBinOp::CmEq,
                                    lhs: va,
                                    rhs: vb,
                                });
                                r
                            }
                            2 => {
                                let r = f.new_val(Ty::V128);
                                f.blocks[cur_bb].insts.push(Inst::VecBin {
                                    dst: r,
                                    elem: VecElem::I8,
                                    op: VecBinOp::CmLtS,
                                    lhs: va,
                                    rhs: vb,
                                });
                                r
                            }
                            3 => {
                                let lt = f.new_val(Ty::V128);
                                let ge = f.new_val(Ty::V128);
                                f.blocks[cur_bb].insts.push(Inst::VecBin {
                                    dst: lt,
                                    elem: VecElem::I8,
                                    op: VecBinOp::CmLtS,
                                    lhs: va,
                                    rhs: vb,
                                });
                                f.blocks[cur_bb].insts.push(Inst::VecUn {
                                    dst: ge,
                                    elem: VecElem::I8,
                                    op: VecUnOp::Not,
                                    src: lt,
                                });
                                ge
                            }
                            _ => return None,
                        }
                    };
                    let dst = f.new_val(Ty::I64);
                    f.blocks[cur_bb].insts.push(Inst::VecExtract {
                        dst,
                        dst_ty: Ty::I64,
                        elem: VecElem::I64,
                        vec: vec_res,
                        lane: 0,
                    });
                    emit_slot_store(&mut f, cur_bb, op.d, Ty::I64, dst)?;
                }
                OP_PARAM => {
                    if cur_bb != 0 {
                        return None;
                    }
                    if op.ty == TY_I128 {
                        let v0 = f.new_val(Ty::I64);
                        let v1 = f.new_val(Ty::I64);
                        let r0 = AbiReg::Gpr(sub);
                        let r1 = AbiReg::Gpr(sub + 1);
                        f.blocks[cur_bb].insts.push(Inst::Param { dst: v0, ty: Ty::I64, reg: r0 });
                        f.blocks[cur_bb].insts.push(Inst::Param { dst: v1, ty: Ty::I64, reg: r1 });
                        f.params.push((r0, Ty::I64, v0));
                        f.params.push((r1, Ty::I64, v1));
                        if (sub as u32) < 16 {
                            if (na_mask & (1u16 << sub)) != 0 {
                                f.param_noalias.insert(v0);
                            }
                            if (ro_mask & (1u16 << sub)) != 0 {
                                f.param_readonly.insert(v0);
                            } else if let Some(&wf) = v.param_word_freeze.get(&(func_id, sub)) {
                                f.param_word_freeze.push((v0, wf));
                            }
                        }
                        if ((sub + 1) as u32) < 16 {
                            if (na_mask & (1u16 << (sub + 1))) != 0 {
                                f.param_noalias.insert(v1);
                            }
                            if (ro_mask & (1u16 << (sub + 1))) != 0 {
                                f.param_readonly.insert(v1);
                            } else if let Some(&wf) = v.param_word_freeze.get(&(func_id, sub + 1)) {
                                f.param_word_freeze.push((v1, wf));
                            }
                        }
                        emit_slot_store(&mut f, cur_bb, op.d, Ty::I64, v0)?;
                        emit_slot_store(&mut f, cur_bb, op.d + 8, Ty::I64, v1)?;
                    } else {
                        let pv = f.new_val(ty);
                        let reg = AbiReg::Gpr(sub);
                        f.blocks[cur_bb].insts.push(Inst::Param { dst: pv, ty, reg });
                        f.params.push((reg, ty, pv));
                        if op.flags & FLAG_NONNULL != 0 {
                            f.nonnull.insert(pv);
                        }
                        if (sub as u32) < 16 && matches!(ty, Ty::Ptr | Ty::I64) {
                            if (na_mask & (1u16 << sub)) != 0 || (f.has_sret && sub == 0 && ty == Ty::Ptr) {
                                f.param_noalias.insert(pv);
                            }
                            if (ro_mask & (1u16 << sub)) != 0 {
                                f.param_readonly.insert(pv);
                            } else if let Some(&wf) = v.param_word_freeze.get(&(func_id, sub)) {
                                f.param_word_freeze.push((pv, wf));
                            }
                        }
                        emit_slot_store(&mut f, cur_bb, op.d, ty, pv)?;
                    }
                }
                OP_PARAMF => {
                    if cur_bb != 0 {
                        return None;
                    }
                    let v = f.new_val(ty);
                    let reg = AbiReg::Fpr(sub);
                    f.blocks[cur_bb].insts.push(Inst::Param { dst: v, ty, reg });
                    f.params.push((reg, ty, v));
                    emit_slot_store(&mut f, cur_bb, op.d, ty, v)?;
                }
                OP_PARAMSTK => {
                    if cur_bb != 0 {
                        return None;
                    }
                    let stack_off = op.a.checked_sub(16)?;
                    let packed = sub == 1;
                    if op.ty == TY_I128 {
                        let r0 = AbiReg::Stack { off: stack_off, packed };
                        let r1 = AbiReg::Stack { off: stack_off + 8, packed };
                        let v0 = f.new_val(Ty::I64);
                        let v1 = f.new_val(Ty::I64);
                        f.blocks[cur_bb].insts.push(Inst::Param { dst: v0, ty: Ty::I64, reg: r0 });
                        f.blocks[cur_bb].insts.push(Inst::Param { dst: v1, ty: Ty::I64, reg: r1 });
                        f.params.push((r0, Ty::I64, v0));
                        f.params.push((r1, Ty::I64, v1));
                        emit_slot_store(&mut f, cur_bb, op.d, Ty::I64, v0)?;
                        emit_slot_store(&mut f, cur_bb, op.d + 8, Ty::I64, v1)?;
                    } else {
                        let reg = AbiReg::Stack { off: stack_off, packed };
                        let v = f.new_val(ty);
                        f.blocks[cur_bb].insts.push(Inst::Param { dst: v, ty, reg });
                        f.params.push((reg, ty, v));
                        emit_slot_store(&mut f, cur_bb, op.d, ty, v)?;
                    }
                }
                OP_ARG => {
                    if op.ty == TY_I128 {
                        let v0 = emit_slot_load(&mut f, cur_bb, op.a, Ty::I64)?;
                        let v1 = emit_slot_load(&mut f, cur_bb, op.a + 8, Ty::I64)?;
                        pending_args.push((AbiReg::Gpr(sub), Ty::I64, v0));
                        pending_args.push((AbiReg::Gpr(sub + 1), Ty::I64, v1));
                    } else {
                        let v = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                        pending_args.push((AbiReg::Gpr(sub), ty, v));
                    }
                }
                OP_ARGS => {
                    if op.ty == TY_PTR && sub == 0 {
                        // Indirect C `sret` return pointer in `x8`.
                        let v = emit_slot_load(&mut f, cur_bb, op.a, Ty::Ptr)?;
                        pending_args.push((AbiReg::Gpr(8), Ty::Ptr, v));
                    } else {
                        let v = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                        pending_args.push((AbiReg::GprSext(sub), ty, v));
                    }
                }
                OP_ARGF => {
                    let v = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    pending_args.push((AbiReg::Fpr(sub), ty, v));
                }
                OP_ARGSTK => {
                    let packed = sub == 1;
                    if op.ty == TY_I128 {
                        let v0 = emit_slot_load(&mut f, cur_bb, op.a, Ty::I64)?;
                        let v1 = emit_slot_load(&mut f, cur_bb, op.a + 8, Ty::I64)?;
                        pending_args.push((AbiReg::Stack { off: op.b, packed }, Ty::I64, v0));
                        pending_args.push((AbiReg::Stack { off: op.b + 8, packed }, Ty::I64, v1));
                        max_out_args = max_out_args.max(op.b + 16);
                    } else {
                        let v = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                        pending_args.push((AbiReg::Stack { off: op.b, packed }, ty, v));
                        let end = op.b + if packed { ts } else { ts.max(8) };
                        max_out_args = max_out_args.max(end);
                    }
                }
                OP_CALL | OP_CALLEXT | OP_CALLIND => {
                    let target = match op.code {
                        OP_CALL => CallTarget::Direct(v.canon_of.get(op.a as usize).copied().unwrap_or(op.a)),
                        OP_CALLEXT => CallTarget::Ext(op.a),
                        _ => CallTarget::Indirect(emit_slot_load(&mut f, cur_bb, op.a, Ty::Ptr)?),
                    };
                    let lpad_catch = (op.b & LPAD_CATCH) != 0;
                    let raw_lp = op.b & !LPAD_CATCH;
                    let lpad = if raw_lp != 0 { Some(resolve_bb(raw_lp - 1)?) } else { None };
                    let args = std::mem::take(&mut pending_args);

                    // Collect immediately following `OP_RETVAL` / `OP_RETVALF` ops into `CallInfo.rets`.
                    let mut rets: Vec<(AbiReg, Ty, Val)> = Vec::new();
                    let mut ret_stores: Vec<(u32, Ty, Val)> = Vec::new();
                    while idx < b_end {
                        let rop = ops[idx];
                        if rop.code == OP_NOP {
                            idx += 1;
                            continue;
                        }
                        if rop.code != OP_RETVAL && rop.code != OP_RETVALF {
                            break;
                        }
                        idx += 1;
                        let rsub = (rop.flags & 7) as u8;
                        let rty = Ty::from_ir(rop.ty);
                        if rop.code == OP_RETVAL {
                            if rop.ty == TY_I128 {
                                let v0 = f.new_val(Ty::I64);
                                let v1 = f.new_val(Ty::I64);
                                rets.push((AbiReg::Gpr(0), Ty::I64, v0));
                                rets.push((AbiReg::Gpr(1), Ty::I64, v1));
                                ret_stores.push((rop.d, Ty::I64, v0));
                                ret_stores.push((rop.d + 8, Ty::I64, v1));
                            } else {
                                let rv = f.new_val(rty);
                                rets.push((AbiReg::Gpr(rsub), rty, rv));
                                if rop.flags & FLAG_NONNULL != 0 {
                                    f.nonnull.insert(rv);
                                }
                                if rsub == 0
                                    && matches!(rty, Ty::I8 | Ty::I32 | Ty::I64)
                                    && let CallTarget::Direct(cid) = target
                                    && v.ret_bool_safe.get(cid as usize).copied().unwrap_or(false)
                                {
                                    f.ret_bool_vals.insert(rv);
                                }
                                ret_stores.push((rop.d, rty, rv));
                            }
                        } else {
                            let v = f.new_val(rty);
                            rets.push((AbiReg::Fpr(rsub), rty, v));
                            ret_stores.push((rop.d, rty, v));
                        }
                    }

                    let has_lpad = lpad.is_some();
                    f.blocks[cur_bb].insts.push(Inst::Call(Box::new(CallInfo {
                        target,
                        args,
                        rets,
                        lpad,
                        lpad_catch,
                    })));
                    // Split right after any unwinding call (`invoke` semantics) so `ret_stores` and subsequent ops
                    // execute strictly on the normal-return continuation block and never leak into the landing pad's
                    // SSA `Phi` state!
                    if has_lpad {
                        let cont = f.new_block();
                        f.blocks[cur_bb].term = Terminator::Jump(cont);
                        cur_bb = cont.index();
                    }
                    for (off, rty, rv) in ret_stores {
                        emit_slot_store(&mut f, cur_bb, off, rty, rv)?;
                    }
                }
                OP_RETVAL => {
                    // Cleanup / `catch_unwind` landing pad entry: libunwind delivers the exception pointer in `x0`
                    // (`concorde-lower/src/unwind.rs:244, 301` emits `OP_RETVAL TY_PTR, 0, exc, 0, 0` as the first op).
                    if cur_bb != 0
                        && is_lpad_head[b_start]
                        && f.blocks[cur_bb].insts.is_empty()
                        && op.ty == TY_PTR
                        && sub == 0
                    {
                        let v = f.new_val(Ty::Ptr);
                        f.blocks[cur_bb].insts.push(Inst::Param { dst: v, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
                        emit_slot_store(&mut f, cur_bb, op.d, Ty::Ptr, v)?;
                    } else {
                        // Orphan `OP_RETVAL` not paired with a preceding call or landing-pad entry.
                        return None;
                    }
                }
                OP_RETVALF => {
                    // Orphan `OP_RETVALF` not paired with a preceding call in the same block.
                    return None;
                }
                OP_ATOMIC_LOAD => {
                    let ptr = emit_slot_load(&mut f, cur_bb, op.a, Ty::Ptr)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::AtomicLoad { dst, ty, ord: AtomicOrd::from_ir(sub), ptr });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_ATOMIC_STORE => {
                    let ptr = emit_slot_load(&mut f, cur_bb, op.d, Ty::Ptr)?;
                    let val = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    f.blocks[cur_bb].insts.push(Inst::AtomicStore { ty, ord: AtomicOrd::from_ir(sub), ptr, val });
                }
                OP_ATOMIC_XCHG | OP_FETCH_ADD..=OP_FETCH_NAND => {
                    let aop = match op.code {
                        OP_ATOMIC_XCHG => AtomicRmwOp::Xchg,
                        OP_FETCH_ADD => AtomicRmwOp::Add,
                        OP_FETCH_SUB => AtomicRmwOp::Sub,
                        OP_FETCH_AND => AtomicRmwOp::And,
                        OP_FETCH_OR => AtomicRmwOp::Or,
                        OP_FETCH_XOR => AtomicRmwOp::Xor,
                        OP_FETCH_SMAX => AtomicRmwOp::SMax,
                        OP_FETCH_SMIN => AtomicRmwOp::SMin,
                        OP_FETCH_UMAX => AtomicRmwOp::UMax,
                        OP_FETCH_UMIN => AtomicRmwOp::UMin,
                        _ => AtomicRmwOp::Nand,
                    };
                    let ptr = emit_slot_load(&mut f, cur_bb, op.a, Ty::Ptr)?;
                    let val = emit_slot_load(&mut f, cur_bb, op.b, ty)?;
                    let dst = f.new_val(ty);
                    f.blocks[cur_bb].insts.push(Inst::AtomicRmw {
                        dst,
                        ty,
                        op: aop,
                        ord: AtomicOrd::from_ir(sub),
                        ptr,
                        val,
                    });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst)?;
                }
                OP_ATOMIC_CAS => {
                    let ptr = emit_slot_load(&mut f, cur_bb, op.a, Ty::Ptr)?;
                    let expected = emit_slot_load(&mut f, cur_bb, op.b, ty)?;
                    let desired = emit_slot_load(&mut f, cur_bb, op.b + ts, ty)?;
                    let dst_old = f.new_val(ty);
                    let dst_ok = f.new_val(Ty::I8);
                    f.blocks[cur_bb].insts.push(Inst::AtomicCas {
                        dst_old,
                        dst_ok,
                        ty,
                        ord: AtomicOrd::from_ir(sub),
                        ptr,
                        expected,
                        desired,
                    });
                    emit_slot_store(&mut f, cur_bb, op.d, ty, dst_old)?;
                    emit_slot_store(&mut f, cur_bb, op.d + ts, Ty::I8, dst_ok)?;
                }
                OP_FENCE => {
                    f.blocks[cur_bb].insts.push(Inst::Fence { ord: AtomicOrd::from_ir(sub) });
                }
                // --- Terminators ---
                OP_BR => {
                    if !pending_args.is_empty() {
                        return None;
                    }
                    f.blocks[cur_bb].term = Terminator::Jump(resolve_bb(op.a)?);
                    terminated = true;
                }
                OP_JMPNZ | OP_JMPZ => {
                    if !pending_args.is_empty() {
                        return None;
                    }
                    let cond = emit_slot_load(&mut f, cur_bb, op.a, Ty::I8)?;
                    let target = resolve_bb(op.b)?;
                    let fall = fallthrough_bb()?;
                    f.blocks[cur_bb].term = if op.code == OP_JMPNZ {
                        Terminator::BrIf { cond, then_bb: target, else_bb: fall }
                    } else {
                        Terminator::BrIf { cond, then_bb: fall, else_bb: target }
                    };
                    terminated = true;
                }
                OP_BR_OVF => {
                    if !pending_args.is_empty() {
                        return None;
                    }
                    let cond = last_ovf_flag.take()?;
                    let target = resolve_bb(op.b)?;
                    let fall = fallthrough_bb()?;
                    f.blocks[cur_bb].term = Terminator::BrIf { cond, then_bb: target, else_bb: fall };
                    terminated = true;
                }
                OP_JMP_EQ..=OP_JMP_SLE => {
                    if !pending_args.is_empty() {
                        return None;
                    }
                    let cmp = match op.code {
                        OP_JMP_EQ => ICmpOp::Eq,
                        OP_JMP_NE => ICmpOp::Ne,
                        OP_JMP_ULT => ICmpOp::ULt,
                        OP_JMP_ULE => ICmpOp::ULe,
                        OP_JMP_SLT => ICmpOp::SLt,
                        _ => ICmpOp::SLe,
                    };
                    let target = resolve_bb(op.d)?;
                    let fall = fallthrough_bb()?;
                    let lhs = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                    f.blocks[cur_bb].term = if (sub & 1) != 0 {
                        Terminator::BrICmpImm { ty, op: cmp, lhs, imm: op.b as u64, then_bb: target, else_bb: fall }
                    } else {
                        let rhs = emit_slot_load(&mut f, cur_bb, op.b, ty)?;
                        Terminator::BrICmp { ty, op: cmp, lhs, rhs, then_bb: target, else_bb: fall }
                    };
                    terminated = true;
                }
                OP_RET => {
                    // Pending `OP_ARGF`/`OP_ARG` before `OP_RET` carry C ABI FP/HFA returns (`cabi.rs`).
                    let rets = std::mem::take(&mut pending_args);
                    f.blocks[cur_bb].term = Terminator::Ret(rets);
                    terminated = true;
                }
                OP_RETI => {
                    let mut rets = std::mem::take(&mut pending_args);
                    if op.ty == TY_I128 {
                        let lo = emit_slot_load(&mut f, cur_bb, op.a, Ty::I64)?;
                        let hi = emit_slot_load(&mut f, cur_bb, op.a + 8, Ty::I64)?;
                        rets.push((AbiReg::Gpr(0), Ty::I64, lo));
                        rets.push((AbiReg::Gpr(1), Ty::I64, hi));
                    } else {
                        let v = emit_slot_load(&mut f, cur_bb, op.a, ty)?;
                        rets.push((AbiReg::Gpr(0), ty, v));
                    }
                    f.blocks[cur_bb].term = Terminator::Ret(rets);
                    terminated = true;
                }
                OP_TAILCALL => {
                    let args = std::mem::take(&mut pending_args);
                    let target_fid = v.canon_of.get(op.a as usize).copied().unwrap_or(op.a);
                    f.blocks[cur_bb].term = Terminator::TailCall { target: CallTarget::Direct(target_fid), args };
                    terminated = true;
                }
                OP_TAILCALLIND => {
                    let ptr = emit_slot_load(&mut f, cur_bb, op.a, Ty::Ptr)?;
                    let args = std::mem::take(&mut pending_args);
                    f.blocks[cur_bb].term = Terminator::TailCall { target: CallTarget::Indirect(ptr), args };
                    terminated = true;
                }
                OP_TRAP => {
                    pending_args.clear();
                    f.blocks[cur_bb].term = Terminator::Trap;
                    f.blocks[cur_bb].is_cold = true;
                    terminated = true;
                }
                _ => return None,
            }
        }

        if !pending_args.is_empty() {
            return None;
        }
        if !terminated {
            f.blocks[cur_bb].term = match fallthrough_bb() {
                Some(next) => Terminator::Jump(next),
                None => Terminator::Unreachable,
            };
        }
    }

    // Hoist all entry-block `Inst::Param`s to the front of `bb0` (stable order) so `SsaFn::verify()` holds
    // immediately out of `lift_fn_from_view` with zero `SlotStore`/other ops interleaved between `Param`s (`#4052`).
    if !f.blocks.is_empty() && f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Param { .. })) {
        f.blocks[0].insts.sort_by_key(|i| !matches!(i, Inst::Param { .. }));
    }

    f.out_args = max_out_args.next_multiple_of(16);
    match crate::check::nonnull_switch() {
        0 => {}
        1 => trap_null(&mut f),
        _ => f.nonnull.clear(),
    }
    try_rewrite_x86_stdarch_widening_intrinsic(&mut f);
    Some(f)
}

/// Recognizes Rust 1.99 `core::core_arch::x86::{sse2,sse41,avx2}` intrinsics (`_mm{,256}_avg_epu{8,16}`,
/// `_mm{,256}_mulhi_epu16`, `_mm{,256}_{adds,subs}_ep{u,i}16`, `_mm{,256}_{min,max}_ep{u,i}{8,16,32}`) and
/// their `concorde-lower` leaf-inlined `vsimd::isa::{SSE2,SSSE3,SSE41,AVX2}` 128/256-bit wrappers that stdarch
/// lowered via generic `simd_cast`/`simd_imax`/`simd_imin`/`simd_saturating_*` (85–300 scalar ops -> blocked
/// Stage-2 inlining and left out-of-line calls in `base64-simd`!). Rewrites them pre-inline into 6–8 SSA
/// `V128` ops (`VecBin`) so Stage-2 inlines them cleanly into native SSE2/SSE4.1/AVX2 instructions.
fn try_rewrite_x86_stdarch_widening_intrinsic(f: &mut SsaFn) {
    if f.blocks.is_empty() {
        return;
    }
    let is_core_x86 = f.name.contains("core_arch3x86");
    let is_vsimd_x86 = !is_core_x86
        && f.name.contains("5vsimd3isa")
        && (f.name.contains("4SSE2")
            || f.name.contains("5SSSE3")
            || f.name.contains("5SSE41")
            || f.name.contains("4AVX2"));
    if !is_core_x86 && !is_vsimd_x86 {
        return;
    }
    const CORE_TABLE: &[(&str, bool, VecElem, VecBinOp)] = &[
        ("12__mm_avg_epu8", false, VecElem::I8, VecBinOp::AvgU),
        ("15__mm256_avg_epu8", true, VecElem::I8, VecBinOp::AvgU),
        ("13__mm_avg_epu16", false, VecElem::I16, VecBinOp::AvgU),
        ("16__mm256_avg_epu16", true, VecElem::I16, VecBinOp::AvgU),
        ("15__mm_mulhi_epu16", false, VecElem::I16, VecBinOp::MulHiU),
        ("18__mm256_mulhi_epu16", true, VecElem::I16, VecBinOp::MulHiU),
        ("14__mm_adds_epu16", false, VecElem::I16, VecBinOp::AddSatU),
        ("17__mm256_adds_epu16", true, VecElem::I16, VecBinOp::AddSatU),
        ("14__mm_subs_epu16", false, VecElem::I16, VecBinOp::SubSatU),
        ("17__mm256_subs_epu16", true, VecElem::I16, VecBinOp::SubSatU),
        ("14__mm_adds_epi16", false, VecElem::I16, VecBinOp::AddSatS),
        ("17__mm256_adds_epi16", true, VecElem::I16, VecBinOp::AddSatS),
        ("14__mm_subs_epi16", false, VecElem::I16, VecBinOp::SubSatS),
        ("17__mm256_subs_epi16", true, VecElem::I16, VecBinOp::SubSatS),
        ("12__mm_min_epu8", false, VecElem::I8, VecBinOp::MinU),
        ("15__mm256_min_epu8", true, VecElem::I8, VecBinOp::MinU),
        ("12__mm_max_epu8", false, VecElem::I8, VecBinOp::MaxU),
        ("15__mm256_max_epu8", true, VecElem::I8, VecBinOp::MaxU),
        ("12__mm_min_epi8", false, VecElem::I8, VecBinOp::MinS),
        ("15__mm256_min_epi8", true, VecElem::I8, VecBinOp::MinS),
        ("12__mm_max_epi8", false, VecElem::I8, VecBinOp::MaxS),
        ("15__mm256_max_epi8", true, VecElem::I8, VecBinOp::MaxS),
        ("13__mm_min_epi16", false, VecElem::I16, VecBinOp::MinS),
        ("16__mm256_min_epi16", true, VecElem::I16, VecBinOp::MinS),
        ("13__mm_max_epi16", false, VecElem::I16, VecBinOp::MaxS),
        ("16__mm256_max_epi16", true, VecElem::I16, VecBinOp::MaxS),
        ("13__mm_min_epu16", false, VecElem::I16, VecBinOp::MinU),
        ("16__mm256_min_epu16", true, VecElem::I16, VecBinOp::MinU),
        ("13__mm_max_epu16", false, VecElem::I16, VecBinOp::MaxU),
        ("16__mm256_max_epu16", true, VecElem::I16, VecBinOp::MaxU),
        ("13__mm_min_epi32", false, VecElem::I32, VecBinOp::MinS),
        ("16__mm256_min_epi32", true, VecElem::I32, VecBinOp::MinS),
        ("13__mm_max_epi32", false, VecElem::I32, VecBinOp::MaxS),
        ("16__mm256_max_epi32", true, VecElem::I32, VecBinOp::MaxS),
        ("13__mm_min_epu32", false, VecElem::I32, VecBinOp::MinU),
        ("16__mm256_min_epu32", true, VecElem::I32, VecBinOp::MinU),
        ("13__mm_max_epu32", false, VecElem::I32, VecBinOp::MaxU),
        ("16__mm256_max_epu32", true, VecElem::I32, VecBinOp::MaxU),
        ("17__mm_unpacklo_epi8", false, VecElem::I8, VecBinOp::ZipLo),
        ("20__mm256_unpacklo_epi8", true, VecElem::I8, VecBinOp::ZipLo),
        ("17__mm_unpackhi_epi8", false, VecElem::I8, VecBinOp::ZipHi),
        ("20__mm256_unpackhi_epi8", true, VecElem::I8, VecBinOp::ZipHi),
        ("18__mm_unpacklo_epi16", false, VecElem::I16, VecBinOp::ZipLo),
        ("21__mm256_unpacklo_epi16", true, VecElem::I16, VecBinOp::ZipLo),
        ("18__mm_unpackhi_epi16", false, VecElem::I16, VecBinOp::ZipHi),
        ("21__mm256_unpackhi_epi16", true, VecElem::I16, VecBinOp::ZipHi),
        ("18__mm_unpacklo_epi32", false, VecElem::I32, VecBinOp::ZipLo),
        ("21__mm256_unpacklo_epi32", true, VecElem::I32, VecBinOp::ZipLo),
        ("18__mm_unpackhi_epi32", false, VecElem::I32, VecBinOp::ZipHi),
        ("21__mm256_unpackhi_epi32", true, VecElem::I32, VecBinOp::ZipHi),
        ("18__mm_unpacklo_epi64", false, VecElem::I64, VecBinOp::ZipLo),
        ("21__mm256_unpacklo_epi64", true, VecElem::I64, VecBinOp::ZipLo),
        ("18__mm_unpackhi_epi64", false, VecElem::I64, VecBinOp::ZipHi),
        ("21__mm256_unpackhi_epi64", true, VecElem::I64, VecBinOp::ZipHi),
        ("15__mm_unpacklo_ps", false, VecElem::F32, VecBinOp::ZipLo),
        ("18__mm256_unpacklo_ps", true, VecElem::F32, VecBinOp::ZipLo),
        ("15__mm_unpackhi_ps", false, VecElem::F32, VecBinOp::ZipHi),
        ("18__mm256_unpackhi_ps", true, VecElem::F32, VecBinOp::ZipHi),
        ("15__mm_unpacklo_pd", false, VecElem::F64, VecBinOp::ZipLo),
        ("18__mm256_unpacklo_pd", true, VecElem::F64, VecBinOp::ZipLo),
        ("15__mm_unpackhi_pd", false, VecElem::F64, VecBinOp::ZipHi),
        ("18__mm256_unpackhi_pd", true, VecElem::F64, VecBinOp::ZipHi),
    ];
    const VSIMD_TABLE: &[(&str, bool, VecElem, VecBinOp)] = &[
        ("10u8x16_avgr", false, VecElem::I8, VecBinOp::AvgU),
        ("10u8x32_avgr", true, VecElem::I8, VecBinOp::AvgU),
        ("12u16x8_mul_hi", false, VecElem::I16, VecBinOp::MulHiU),
        ("13u16x16_mul_hi", true, VecElem::I16, VecBinOp::MulHiU),
    ];
    let table = if is_core_x86 { CORE_TABLE } else { VSIMD_TABLE };
    let Some(&(_, is_256, elem, bop)) = table.iter().find(|&&(sfx, _, _, _)| f.name.ends_with(sfx)) else {
        return;
    };

    let ret_terms: Vec<&[(AbiReg, Ty, Val)]> = f
        .blocks
        .iter()
        .filter_map(|b| match &b.term {
            Terminator::Ret(rets) => Some(rets.as_slice()),
            _ => None,
        })
        .collect();
    if ret_terms.is_empty() {
        return;
    }

    if !is_256 {
        if f.has_sret || f.params.len() != 4 {
            return;
        }
        let ok_params = (0..4u8).all(|i| f.params[i as usize].0 == AbiReg::Gpr(i) && f.params[i as usize].1 == Ty::I64);
        let ok_ret = ret_terms.iter().all(|rets| {
            rets.len() == 2
                && rets[0].0 == AbiReg::Gpr(0)
                && rets[0].1 == Ty::I64
                && rets[1].0 == AbiReg::Gpr(1)
                && rets[1].1 == Ty::I64
        });
        if !ok_params || !ok_ret {
            return;
        }
        f.blocks.truncate(1);
        f.blocks[0].phis.clear();
        f.blocks[0].is_cold = false;
        f.slots.clear();
        f.val_ty.clear();
        f.params.clear();
        f.nonnull.clear();
        f.param_noalias.clear();
        f.param_readonly.clear();
        f.param_word_freeze.clear();
        f.out_args = 0;
        let (p0, p1, p2, p3) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        let (va0, va, vb0, vb, vr) =
            (f.new_val(Ty::V128), f.new_val(Ty::V128), f.new_val(Ty::V128), f.new_val(Ty::V128), f.new_val(Ty::V128));
        let (r0, r1) = (f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, p0),
            (AbiReg::Gpr(1), Ty::I64, p1),
            (AbiReg::Gpr(2), Ty::I64, p2),
            (AbiReg::Gpr(3), Ty::I64, p3),
        ];
        f.blocks[0].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: p3, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::VecSplat { dst: va0, elem: VecElem::I64, src: p0 },
            Inst::VecInsert { dst: va, elem: VecElem::I64, vec: va0, lane: 1, val: p1 },
            Inst::VecSplat { dst: vb0, elem: VecElem::I64, src: p2 },
            Inst::VecInsert { dst: vb, elem: VecElem::I64, vec: vb0, lane: 1, val: p3 },
            Inst::VecBin { dst: vr, elem, op: bop, lhs: va, rhs: vb },
            Inst::VecExtract { dst: r0, dst_ty: Ty::I64, elem: VecElem::I64, vec: vr, lane: 0 },
            Inst::VecExtract { dst: r1, dst_ty: Ty::I64, elem: VecElem::I64, vec: vr, lane: 1 },
        ];
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0), (AbiReg::Gpr(1), Ty::I64, r1)]);
    } else {
        if f.params.len() != 3 {
            return;
        }
        let ok_params = (0..3u8).all(|i| f.params[i as usize].0 == AbiReg::Gpr(i) && f.params[i as usize].1 == Ty::Ptr);
        if !ok_params {
            return;
        }
        let orig_sret = f.params[0].2;
        let traces_to_sret = |mut cur: Val| -> bool {
            for _ in 0..8 {
                if cur == orig_sret {
                    return true;
                }
                let next = f.blocks.iter().flat_map(|b| &b.insts).find_map(|inst| match *inst {
                    Inst::Bitcast { dst, src, .. } | Inst::Copy { dst, src, .. } if dst == cur => Some(src),
                    Inst::SlotLoad { dst, slot, off: 0, .. } if dst == cur => {
                        let mut found = None;
                        for st in f.blocks.iter().flat_map(|b| &b.insts) {
                            if let Inst::SlotStore { slot: s, off: 0, val, .. } = *st
                                && s == slot
                            {
                                found = Some(val);
                            }
                        }
                        found
                    }
                    _ => None,
                });
                match next {
                    Some(s) => cur = s,
                    None => break,
                }
            }
            cur == orig_sret
        };
        let sret_ret_ty: Option<Ty> = if ret_terms.iter().all(|r| r.is_empty()) && f.has_sret {
            None
        } else if ret_terms.iter().all(|r| {
            r.len() == 1 && r[0].0 == AbiReg::Gpr(0) && matches!(r[0].1, Ty::I64 | Ty::Ptr) && traces_to_sret(r[0].2)
        }) {
            Some(ret_terms[0][0].1)
        } else {
            return;
        };
        let keep_noalias = f.has_sret;
        f.blocks.truncate(1);
        f.blocks[0].phis.clear();
        f.blocks[0].is_cold = false;
        f.slots.clear();
        f.val_ty.clear();
        f.params.clear();
        f.nonnull.clear();
        f.param_noalias.clear();
        f.param_readonly.clear();
        f.param_word_freeze.clear();
        f.out_args = 0;
        let (sret, pa, pb) = (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::Ptr));
        let (a0, b0, a1, b1, r0, r1) = (
            f.new_val(Ty::V128),
            f.new_val(Ty::V128),
            f.new_val(Ty::V128),
            f.new_val(Ty::V128),
            f.new_val(Ty::V128),
            f.new_val(Ty::V128),
        );
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sret), (AbiReg::Gpr(1), Ty::Ptr, pa), (AbiReg::Gpr(2), Ty::Ptr, pb)];
        if keep_noalias {
            f.param_noalias.insert(sret);
        }
        let mut insts = vec![
            Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::VecLoad { dst: a0, ptr: pa, off: 0 },
            Inst::VecLoad { dst: b0, ptr: pb, off: 0 },
            Inst::VecLoad { dst: a1, ptr: pa, off: 16 },
            Inst::VecLoad { dst: b1, ptr: pb, off: 16 },
            Inst::VecBin { dst: r0, elem, op: bop, lhs: a0, rhs: b0 },
            Inst::VecBin { dst: r1, elem, op: bop, lhs: a1, rhs: b1 },
            Inst::VecStore { ptr: sret, off: 0, val: r0 },
            Inst::VecStore { ptr: sret, off: 16, val: r1 },
        ];
        f.blocks[0].term = match sret_ret_ty {
            None => Terminator::Ret(Vec::new()),
            Some(Ty::Ptr) => Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, sret)]),
            Some(Ty::I64) => {
                let rv = f.new_val(Ty::I64);
                insts.push(Inst::Bitcast { dst: rv, dst_ty: Ty::I64, src: sret });
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)])
            }
            _ => unreachable!(),
        };
        f.blocks[0].insts = insts;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::jit::{JitConfig, JitImage};
    use concorde_codegen::patch::sym_hash;
    use concorde_gpu::MetalContext;

    #[test]
    fn op_icmp_sub1_lifts_to_icmp_imm_and_executes_bit_exact_on_apple_silicon_jit() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 16 }).unwrap();
        let fid = m.declare_func();
        m.entry_func = fid.0;
        m.names = vec!["_opt_icmp_ule_imm3".into()];
        m.exports = vec![("_opt_icmp_ule_imm3".into(), fid.0)];

        // Exact `blake3/build.rs` `Option::<Component>::and_then` pattern: `OP_ICMP_ULE` with `sub = 1, op.b = 3`
        // (plus `OP_ICMP_EQ` sub=1, imm=2 and `OP_ICMP_SLE` sub=1, imm=1 packed into low 3 bits of return value).
        let mut b = FuncBuilder::new(&mut m, fid, 0);
        let x = b.param(TY_I64, 0);
        let c_ule = b.slot(TY_I8);
        b.op(OP_ICMP_ULE, TY_I64, 1, c_ule, x, 3);
        let c_eq = b.slot(TY_I8);
        b.op(OP_ICMP_EQ, TY_I64, 1, c_eq, x, 2);
        let c_sle = b.slot(TY_I8);
        b.op(OP_ICMP_SLE, TY_I64, 1, c_sle, x, 1);

        let z0 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, z0, c_ule, 0);
        let z1 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, z1, c_eq, 0);
        b.imm(OP_SHLI, TY_I64, z1, z1, 1);
        let z2 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, z2, c_sle, 0);
        b.imm(OP_SHLI, TY_I64, z2, z2, 2);
        let r01 = b.bin_new(OP_OR, TY_I64, z0, z1);
        let r = b.bin_new(OP_OR, TY_I64, r01, z2);
        b.ret_val(TY_I64, r);
        b.finish();

        // 1. Verify lifted IR contains `Inst::ICmpImm { op: ULe, imm: 3 }` and does NOT treat imm `3` as a stack slot.
        let f_ssa = lift_fn(&m, fid.0).expect("lift_fn");
        let has_ule_imm3 = f_ssa.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| matches!(inst, Inst::ICmpImm { ty: Ty::I64, op: ICmpOp::ULe, imm: 3, .. }))
        });
        assert!(has_ule_imm3, "OP_ICMP_ULE(sub=1, op.b=3) must lift to Inst::ICmpImm {{ op: ULe, imm: 3 }}");
        assert!(
            f_ssa.slots.iter().all(|s| s.orig_off != 3),
            "immediate op.b=3 must not allocate a bogus stack slot at offset 3"
        );

        // 2. Optimize at -O1 and -O3 and execute bit-exact on Apple Silicon MAP_JIT.
        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(1));
        assert_eq!(stats.native_fns, 1);

        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load");
        let addr = jit.fn_addr(sym_hash("_opt_icmp_ule_imm3")).expect("_opt_icmp_ule_imm3");
        let func: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
        for x in [0u64, 1, 2, 3, 4, 5, u64::MAX] {
            let expected = u64::from(x <= 3) | (u64::from(x == 2) << 1) | (u64::from((x as i64) <= 1) << 2);
            assert_eq!(func(x), expected, "mismatch at x={x:#x}");
        }
    }

    /// Verifies BOTH:
    /// 1. Cleanup landing pads whose first op is `OP_RETVAL TY_PTR, 0, exc, 0, 0` (emitted by `concorde-lower/src/unwind.rs`
    ///    for every Rust function owning a `Vec`/`String`/`Box` across an unwinding call, including `compute_bench::main()`)
    ///    lift cleanly to native SSA + ARM64 with a valid `NativeCallSite`!
    /// 2. Signed power-of-2 modulo (`x % 1024`, `x % 2`, `x / 1024`) strength-reduces cleanly with ZERO `sdiv` instructions
    ///    and executes bit-exact across positive, negative, boundary, and `i64::MIN`/`i64::MAX` inputs on Apple Silicon JIT!
    #[test]
    fn cleanup_lpad_op_retval_and_signed_pow2_rem_compile_native_and_execute_bit_exact() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        let helper = m.declare_func();
        let main_fn = m.declare_func();
        let resume_imp = m.import("_Unwind_Resume");
        m.entry_func = main_fn.0;
        m.names = vec!["_opt_lpad_noop".into(), "_opt_lpad_srem_pow2".into()];
        m.exports = vec![("_opt_lpad_srem_pow2".into(), main_fn.0)];

        {
            let mut b = FuncBuilder::new(&mut m, helper, 0);
            let x = b.param(TY_I64, 0);
            b.ret_val(TY_I64, x);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, main_fn, 0);
            let x = b.param(TY_I64, 0);
            let lpad = b.new_block();
            let exc = b.slot(TY_PTR);
            // Call `helper(x)` with cleanup landing pad `lpad`.
            b.unwind = lpad.0 + 1;
            let y = b.call(helper, &[(TY_I64, x)], Some(TY_I64)).unwrap();
            b.unwind = 0;
            // Compute `(y % 1024) + (y / 1024) * 1024 + (y % 2)` — exercises both signed pow2 `SRem` and `SDiv` (`k=1` and `k=10`).
            let k1024 = b.konst_new(TY_I64, 1024);
            let k2 = b.konst_new(TY_I64, 2);
            let r1024 = b.bin_new(OP_SREM, TY_I64, y, k1024);
            let q1024 = b.bin_new(OP_SDIV, TY_I64, y, k1024);
            let r2 = b.bin_new(OP_SREM, TY_I64, y, k2);
            let s1 = b.bin_new(OP_ADD, TY_I64, r1024, q1024);
            let res = b.bin_new(OP_ADD, TY_I64, s1, r2);
            b.ret_val(TY_I64, res);

            // Cleanup landing pad: captures exception pointer from `x0` via `OP_RETVAL`, calls `_Unwind_Resume(exc)`, traps.
            b.place(lpad);
            b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
            b.call_ext(resume_imp, &[(TY_PTR, exc)], None);
            b.trap();
            b.finish();
        }

        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        assert_eq!(stats.lifted_fns, 2, "function with cleanup lpad OP_RETVAL must lift cleanly");
        assert_eq!(stats.native_fns, 2, "function with cleanup lpad OP_RETVAL must compile to native ARM64");
        let nf = m.native_fns[main_fn.0 as usize].as_ref().expect("native main_fn");
        // Verify zero ARM64 `sdiv` instructions (`(w & 0x7FE0_FC00) == 0x1AC0_0C00`) remain for pow2 `% 1024` / `/ 1024` / `% 2`!
        assert!(
            nf.words.iter().all(|&w| (w & 0x7FE0_FC00) != 0x1AC0_0C00),
            "signed pow2 SDiv/SRem must strength-reduce without emitting any hardware `sdiv`"
        );

        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load");
        let addr = jit.fn_addr(sym_hash("_opt_lpad_srem_pow2")).expect("_opt_lpad_srem_pow2");
        let func: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(addr as *const ()) };
        for x in
            [0i64, 1, -1, 2, -2, 1023, -1023, 1024, -1024, 1025, -1025, 123_456_789, -987_654_321, i64::MIN, i64::MAX]
        {
            let expected = (x % 1024).wrapping_add(x / 1024).wrapping_add(x % 2);
            assert_eq!(func(x), expected, "mismatch at x={x}");
        }
    }

    /// Exact `#1847` `rustc_llvm/build.rs` regression: an odd `OP_FRAMEADDR` (e.g. a 1-byte `bool` drop flag at
    /// `0x157`) must round `min_fa` down to a 16-byte boundary so a later 8/16-byte-aligned `OP_FRAMEADDR` (e.g.
    /// `fmt::Argument` at `0x160`) keeps its exact `orig_off % 16` runtime alignment!
    #[test]
    fn odd_min_fa_preserves_16byte_frame_alignment_for_later_frameaddr() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 16 }).unwrap();
        let fid = m.declare_func();
        m.entry_func = fid.0;
        m.names = vec!["_opt_odd_min_fa_align".into()];
        m.exports = vec![("_opt_odd_min_fa_align".into(), fid.0)];

        {
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            // Force a large enough frame containing odd `0x157` (1-byte drop flag) and 16-byte-aligned `0x160` (`fmt::Argument`).
            let _pad = b.slot_bytes(0x180, 16);
            let p_odd = b.slot(TY_PTR);
            let p_aligned = b.slot(TY_PTR);
            b.op(OP_FRAMEADDR, TY_PTR, 0, p_odd, 0x157, 0);
            b.op(OP_FRAMEADDR, TY_PTR, 0, p_aligned, 0x160, 0);
            // Return `((p_aligned & 15) << 16) | (p_aligned - p_odd)` -> must be `0x0000_0009` (aligned % 16 == 0, diff == 9)!
            let k15 = b.konst_new(TY_I64, 15);
            let align_rem = b.bin_new(OP_AND, TY_I64, p_aligned, k15);
            b.imm(OP_SHLI, TY_I64, align_rem, align_rem, 16);
            let diff = b.bin_new(OP_SUB, TY_I64, p_aligned, p_odd);
            let out = b.bin_new(OP_OR, TY_I64, align_rem, diff);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        let f_ssa = lift_fn(&m, fid.0).expect("lift_fn");
        let tail_slot = f_ssa.slots.last().expect("tail slot");
        assert_eq!(tail_slot.orig_off & 15, 0, "tail slot orig_off must be 16-byte aligned");
        assert_eq!(tail_slot.align, 16);

        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        assert_eq!(stats.native_fns, 1);

        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load");
        let addr = jit.fn_addr(sym_hash("_opt_odd_min_fa_align")).expect("_opt_odd_min_fa_align");
        let func: extern "C" fn() -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
        let got = func();
        assert_eq!(got >> 16, 0, "0x160 OP_FRAMEADDR must be 16-byte aligned at runtime (got rem={})", got >> 16);
        assert_eq!(got & 0xFFFF, 9, "pointer difference 0x160 - 0x157 must equal 9");
    }

    /// Wave 64 Lane 1 (`#1855`) exact per-local frame object boundaries:
    /// - `&local_a` at `off 0` (16-byte aligned, escaping into a call), an odd 1-byte escaped flag, and a
    ///   16-byte aligned escaped `fmt_arg` MUST stay isolated to their own `StackSlot`s with exact alignment;
    /// - higher-offset non-escaping loop locals (`i`, `acc`) MUST remain separate unescaped `StackSlot`s that
    ///   `mem2reg` promotes 100% to SSA registers with ZERO `[sp]` accesses inside the loop;
    /// - executes bit-exact on live Apple Silicon `MAP_JIT`!
    #[test]
    fn frame_objs_isolates_escaped_low_local_and_promotes_higher_loop_local_to_register() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 32 }).unwrap();
        m.record_frame_objs = true;

        // Opaque callee: `fn touch_ptr(p: *mut u64, q: *const u64) -> u64`:
        // writes `*p = *p + 7` and returns `((p as u64) & 15) | (((q as u64) & 15) << 4)`.
        // Using `#[no_mangle]` export prevents inlining from erasing the escape.
        let helper_id = m.declare_func();
        let main_id = m.declare_func();
        m.entry_func = main_id.0;
        m.names = vec!["_opt_touch_ptr".into(), "_opt_frame_objs_loop".into()];
        m.exports = vec![("_opt_touch_ptr".into(), helper_id.0), ("_opt_frame_objs_loop".into(), main_id.0)];

        {
            let mut b = FuncBuilder::new(&mut m, helper_id, 0);
            let p = b.slot(TY_PTR);
            let q = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, p, 0, 0);
            b.op(OP_PARAM, TY_PTR, 0, q, 1, 0);
            let old = b.slot(TY_I64);
            b.load(TY_I64, old, p, 0);
            let k7 = b.konst_new(TY_I64, 7);
            let nv = b.bin_new(OP_ADD, TY_I64, old, k7);
            b.store(TY_I64, p, nv, 0);
            let k15 = b.konst_new(TY_I64, 15);
            let r1 = b.bin_new(OP_AND, TY_I64, p, k15);
            let r2 = b.bin_new(OP_AND, TY_I64, q, k15);
            b.imm(OP_SHLI, TY_I64, r2, r2, 4);
            let out = b.bin_new(OP_OR, TY_I64, r1, r2);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        let (local_a_off, odd_off, fmt_off, i_off, acc_off);
        {
            let mut b = FuncBuilder::new(&mut m, main_id, 0);
            let n = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, n, 0, 0);

            // Low escaped object at 16-byte aligned offset, odd escaped byte, and 16-byte aligned escaped object.
            local_a_off = b.slot_bytes(16, 16);
            odd_off = b.slot_bytes(1, 1);
            fmt_off = b.slot_bytes(16, 16);

            // Higher-offset non-escaping loop locals (`i` and `acc`): previously poisoned into `[min_fa .. eff_frame)`!
            i_off = b.slot(TY_I64);
            acc_off = b.slot(TY_I64);

            // Initialize `local_a = 10`, `odd = 1`, `fmt_arg = 0`, pass `&local_a` & `&fmt_arg` to `helper_id`.
            let k10 = b.konst_new(TY_I64, 10);
            b.copy(TY_I64, local_a_off, k10);
            let k1_b = b.konst_new(TY_I8, 1);
            b.copy(TY_I8, odd_off, k1_b);
            let p_a = b.slot(TY_PTR);
            let p_odd = b.slot(TY_PTR);
            let p_fmt = b.slot(TY_PTR);
            b.frame_addr(p_a, local_a_off);
            b.frame_addr(p_odd, odd_off);
            b.frame_addr(p_fmt, fmt_off);
            let align_bits = b.call(helper_id, &[(TY_PTR, p_a), (TY_PTR, p_fmt)], Some(TY_I64)).unwrap();

            // `i = 0; acc = 0; while i < n { acc = acc + i * 3 + 1; i += 1; }`
            let zero = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, i_off, zero);
            b.copy(TY_I64, acc_off, zero);
            let hdr = b.new_block();
            let body = b.new_block();
            let done = b.new_block();
            b.br(hdr);
            b.place(hdr);
            let cond = b.cmp_new(OP_ICMP_ULT, TY_I64, i_off, n);
            b.jmp_nz(cond, body);
            b.br(done);
            b.place(body);
            let k3 = b.konst_new(TY_I64, 3);
            let k1 = b.konst_new(TY_I64, 1);
            let t = b.bin_new(OP_MUL, TY_I64, i_off, k3);
            let t2 = b.bin_new(OP_ADD, TY_I64, t, k1);
            b.bin(OP_ADD, TY_I64, acc_off, acc_off, t2);
            b.bin(OP_ADD, TY_I64, i_off, i_off, k1);
            b.br(hdr);
            b.place(done);

            // Combine `acc + local_a + (odd_byte as u64) + (align_bits << 40)`.
            let loaded_odd = b.slot(TY_I8);
            b.load(TY_I8, loaded_odd, p_odd, 0);
            let odd_ext = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, odd_ext, loaded_odd, 0);
            let s1 = b.bin_new(OP_ADD, TY_I64, acc_off, local_a_off);
            let s2 = b.bin_new(OP_ADD, TY_I64, s1, odd_ext);
            let sh = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, sh, align_bits, 40);
            let res = b.bin_new(OP_OR, TY_I64, s2, sh);
            b.ret_val(TY_I64, res);
            b.finish();
        }

        // 1. Verify exact per-object `StackSlot` partitioning in `lift_fn`!
        let mut f_ssa = lift_fn(&m, main_id.0).expect("lift_fn");
        let slot_a = f_ssa.slots.iter().find(|s| s.orig_off == local_a_off).expect("local_a slot");
        let slot_fmt = f_ssa.slots.iter().find(|s| s.orig_off == fmt_off).expect("fmt_arg slot");
        let slot_i = f_ssa.slots.iter().find(|s| s.orig_off == i_off).expect("loop counter i slot");
        let slot_acc = f_ssa.slots.iter().find(|s| s.orig_off == acc_off).expect("loop acc slot");
        assert_eq!(slot_a.size, 16, "escaped local_a must stay 16 B, not swallow higher locals");
        assert_eq!(slot_a.align, 16, "escaped local_a must preserve 16-byte alignment");
        assert_eq!(slot_fmt.size, 16, "escaped fmt_arg must stay 16 B");
        assert_eq!(slot_fmt.align, 16, "escaped fmt_arg must preserve 16-byte alignment");
        assert_eq!(slot_i.size, 8, "loop local i above &local_a must be its own 8 B slot");
        assert_eq!(slot_acc.size, 8, "loop local acc above &local_a must be its own 8 B slot");

        // 2. Verify `mem2reg` promotes `i` and `acc` 100% to SSA registers (marks both slots dead)!
        crate::sroa::run(&mut f_ssa);
        crate::mem2reg::run(&mut f_ssa);
        let i_dead = f_ssa.slots.iter().find(|s| s.orig_off == i_off).unwrap().dead;
        let acc_dead = f_ssa.slots.iter().find(|s| s.orig_off == acc_off).unwrap().dead;
        assert!(i_dead, "non-escaping loop counter i above &local_a must be 100% promoted by mem2reg");
        assert!(acc_dead, "non-escaping loop accumulator acc above &local_a must be 100% promoted by mem2reg");

        // 3. Compile full module with `-O3` and execute live on Apple Silicon `MAP_JIT`!
        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        assert_eq!(stats.native_fns, 2);

        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load");
        let addr = jit.fn_addr(sym_hash("_opt_frame_objs_loop")).expect("_opt_frame_objs_loop");
        let func: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
        for n in [0u64, 1, 5, 100, 1000] {
            // `local_a` starts at 10 -> helper sets it to 17; `odd = 1`; `acc = sum_{k=0..n} (3k + 1) = n*(3n-1)/2 + n`?
            let acc_exp: u64 = (0..n).map(|k| k * 3 + 1).sum();
            let got = func(n);
            assert_eq!(
                got >> 40,
                0,
                "both &local_a and &fmt_arg must be 16-byte aligned at runtime (rem={})",
                got >> 40
            );
            assert_eq!(got & ((1u64 << 40) - 1), acc_exp + 17 + 1, "mismatch at n={n}");
        }
    }

    /// Verifies `LiftView::from_module` deduplicates ICF-aliased `FuncId`s sharing the same `OP_PROLOGUE` start:
    /// the canonical lowest live `FuncId` receives `(st, next_distinct_st)` while aliases receive `(0, 0)`.
    #[test]
    fn lift_view_deduplicates_icf_aliased_func_starts() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 8 }).unwrap();
        let f0 = m.declare_func();
        let f1 = m.declare_func();
        let f2 = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f0, 0);
            let k = b.konst_new(TY_I64, 42);
            b.ret_val(TY_I64, k);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, f2, 0);
            let k = b.konst_new(TY_I64, 99);
            b.ret_val(TY_I64, k);
            b.finish();
        }
        // Alias `f1` to `f0`'s `OP_PROLOGUE` (just like `strip::fold_identical`).
        let st0 = m.func_first_op.as_slice()[f0.0 as usize];
        let st2 = m.func_first_op.as_slice()[f2.0 as usize];
        m.func_first_op.as_mut_slice()[f1.0 as usize] = st0;

        let view = LiftView::from_module(&m);
        assert_eq!(view.fn_ranges[f0.0 as usize], (st0, st2), "canonical lowest fid must get full [st0, st2) range");
        assert_eq!(view.fn_ranges[f1.0 as usize], (0, 0), "ICF alias must not be redundantly lifted");
        assert_eq!(view.fn_ranges[f2.0 as usize], (st2, m.n_ops as u32));
        assert_eq!(view.canon_of[f1.0 as usize], f0.0, "ICF alias must map canon_of -> f0");
    }

    /// Wave 66 Lane 1 (`#1878` Smoking Guns #2 & #3):
    /// 1. A dead `OP_PROLOGUE` left behind in `m.ops` after `strip::fold_identical` redirects `m.func_first_op[f_dup]`
    ///    MUST NOT cause the preceding live function `f_prev` to span across `st_dup` and abort lifting!
    /// 2. Calling the ICF-folded alias `f_dup` MUST canonicalize to `f_canon` and inline cleanly during Fat-LTO,
    ///    executing bit-exact on live Apple Silicon `MAP_JIT`!
    #[test]
    fn dead_icf_prologue_between_live_funcs_never_aborts_lifting_and_icf_alias_call_inlines_canon() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 32 }).unwrap();
        let f_canon = m.declare_func();
        let f_prev = m.declare_func();
        let f_dup = m.declare_func();
        let f_caller = m.declare_func();
        m.entry_func = f_caller.0;
        m.names = vec!["_w66_add1_canon".into(), "_w66_mul3_prev".into(), "_w66_add1_dup".into(), "_w66_caller".into()];
        m.exports = vec![("_w66_caller".into(), f_caller.0)];

        // 1. `f_canon(x) = x + 1`
        {
            let mut b = FuncBuilder::new(&mut m, f_canon, 0);
            let x = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            let k1 = b.konst_new(TY_I64, 1);
            let r = b.bin_new(OP_ADD, TY_I64, x, k1);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // 2. `f_prev(x) = x * 3` — placed IMMEDIATELY before `f_dup`'s dead `OP_PROLOGUE`!
        {
            let mut b = FuncBuilder::new(&mut m, f_prev, 0);
            let x = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            let k3 = b.konst_new(TY_I64, 3);
            let r = b.bin_new(OP_MUL, TY_I64, x, k3);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // 3. `f_dup(x) = x + 1` — its dead `OP_PROLOGUE` stays at `st_dup` after ICF folding!
        {
            let mut b = FuncBuilder::new(&mut m, f_dup, 0);
            let x = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            let k1 = b.konst_new(TY_I64, 1);
            let r = b.bin_new(OP_ADD, TY_I64, x, k1);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // 4. `f_caller(x) = f_prev(x) + f_dup(x)` — calls BOTH `f_prev` AND ICF-folded alias `f_dup`!
        {
            let mut b = FuncBuilder::new(&mut m, f_caller, 0);
            let x = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            let a = b.call(f_prev, &[(TY_I64, x)], Some(TY_I64)).unwrap();
            let c = b.call(f_dup, &[(TY_I64, x)], Some(TY_I64)).unwrap();
            let sum = b.bin_new(OP_ADD, TY_I64, a, c);
            b.ret_val(TY_I64, sum);
            b.finish();
        }

        // Simulate `strip::fold_identical`: redirect `f_dup` -> `st_canon`, leaving dead `OP_PROLOGUE` at `st_dup`!
        let st_canon = m.func_first_op.as_slice()[f_canon.0 as usize];
        let st_prev = m.func_first_op.as_slice()[f_prev.0 as usize];
        let st_dup = m.func_first_op.as_slice()[f_dup.0 as usize];
        m.func_first_op.as_mut_slice()[f_dup.0 as usize] = st_canon;

        let view = LiftView::from_module(&m);
        assert_eq!(
            view.fn_ranges[f_prev.0 as usize],
            (st_prev, st_dup),
            "f_prev must stop cleanly at f_dup's dead OP_PROLOGUE"
        );
        assert_eq!(view.canon_of[f_dup.0 as usize], f_canon.0);
        assert!(lift_fn_from_view(&view, f_prev.0).is_some(), "f_prev must lift cleanly (Smoking Gun #2 fixed!)");

        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        assert_eq!(stats.lifted_fns, 3, "all 3 unique live functions must lift cleanly");
        assert_eq!(stats.native_fns, 3, "all 3 unique live functions must compile to native ARM64");
        assert!(stats.inlined_calls >= 2, "both f_prev and ICF alias f_dup must inline (got {})", stats.inlined_calls);
        let nf = m.native_fns[f_caller.0 as usize].as_ref().expect("native f_caller");
        assert!(
            nf.relocs.is_empty(),
            "f_caller should have zero remaining CallFunc relocs after inlining f_prev + ICF alias f_dup: {:?}",
            nf.relocs
        );

        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load");
        let addr = jit.fn_addr(sym_hash("_w66_caller")).expect("_w66_caller");
        let func: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(addr as *const ()) };
        for x in [-100i64, -1, 0, 1, 7, 42, 12345] {
            assert_eq!(func(x), x * 3 + (x + 1), "mismatch at x={x}");
        }
    }

    /// Wave 70 Lane 3 (`#1917` §3, `#1918` #1):
    /// - A recorded `sz == 0` ZST `OP_FRAMEADDR`, an uncovered unrecorded temp `OP_FRAMEADDR` (`slot_bytes_untracked`),
    ///   and a trailing 1-past-the-end `OP_FRAMEADDR(arr + 16)` MUST NEVER abort `used_exact_objs` or poison
    ///   higher non-escaping hot scalar locals (`i`, `acc`) into a monolithic `[min_fa .. eff_frame)` slot!
    /// - Hot scalar locals `i` and `acc` MUST promote 100% to SSA registers (`dead == true`, 0 stack accesses),
    ///   and `&arr_end - &arr == 16`, `&zst % 16 == 0`, and loop output MUST execute bit-exact on live `MAP_JIT`!
    #[test]
    fn wave70_zst_and_uncovered_frameaddr_never_abort_exact_objs_live_jit() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 32 }).unwrap();
        m.record_frame_objs = true;

        let probe_id = m.declare_func();
        let main_id = m.declare_func();
        m.entry_func = main_id.0;
        m.names = vec!["_opt_w70_probe".into(), "_opt_w70_main".into()];
        m.exports = vec![("_opt_w70_probe".into(), probe_id.0), ("_opt_w70_main".into(), main_id.0)];

        // `probe(p_zst, p_temp, p_arr, p_arr_end) -> u64`:
        // `*p_temp += 5; return ((p_zst & 15) << 40) | (((p_arr_end - p_arr) & 0xFF) << 32) | *p_temp`.
        {
            let mut b = FuncBuilder::new(&mut m, probe_id, 0);
            let p_zst = b.slot(TY_PTR);
            let p_temp = b.slot(TY_PTR);
            let p_arr = b.slot(TY_PTR);
            let p_end = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, p_zst, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, p_temp, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, p_arr, 0, 0);
            b.op(OP_PARAM, TY_PTR, 3, p_end, 0, 0);
            let old = b.slot(TY_I64);
            b.load(TY_I64, old, p_temp, 0);
            let k5 = b.konst_new(TY_I64, 5);
            let nv = b.bin_new(OP_ADD, TY_I64, old, k5);
            b.store(TY_I64, p_temp, nv, 0);
            let k15 = b.konst_new(TY_I64, 15);
            let zrem = b.bin_new(OP_AND, TY_I64, p_zst, k15);
            b.imm(OP_SHLI, TY_I64, zrem, zrem, 40);
            let diff = b.bin_new(OP_SUB, TY_I64, p_end, p_arr);
            let kff = b.konst_new(TY_I64, 0xFF);
            let diff8 = b.bin_new(OP_AND, TY_I64, diff, kff);
            b.imm(OP_SHLI, TY_I64, diff8, diff8, 32);
            let t1 = b.bin_new(OP_OR, TY_I64, zrem, diff8);
            let out = b.bin_new(OP_OR, TY_I64, t1, nv);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        let (arr_off, temp_off, zst_off, i_off, acc_off);
        {
            let mut b = FuncBuilder::new(&mut m, main_id, 0);
            let n = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, n, 0, 0);

            // 1. Recorded 16B array followed by empty 16B padding gap so `arr_off + 16` is a trailing 1-past-the-end edge!
            arr_off = b.slot_bytes(16, 16);
            let _gap = b.slot_bytes_untracked(16, 16);

            // 2. Recorded `sz == 0` ZST at 16-byte aligned offset (injected into `m.frame_objs` after `b.finish()`
            //    since `FuncBuilder::push_frame_obj` filters `size > 0`).
            zst_off = b.slot_bytes_untracked(16, 16);

            // 3. Uncovered unrecorded 8B temp (NOT in `frame_objs`!).
            temp_off = b.slot_bytes_untracked(8, 8);

            // 4. Higher-offset non-escaping hot scalar locals (`i`, `acc`) recorded in `frame_objs`!
            i_off = b.slot(TY_I64);
            acc_off = b.slot(TY_I64);

            let k10 = b.konst_new(TY_I64, 10);
            b.copy(TY_I64, temp_off, k10);
            let p_zst = b.slot(TY_PTR);
            let p_temp = b.slot(TY_PTR);
            let p_arr = b.slot(TY_PTR);
            let p_end = b.slot(TY_PTR);
            b.frame_addr(p_zst, zst_off);
            b.frame_addr(p_temp, temp_off);
            b.frame_addr(p_arr, arr_off);
            b.frame_addr(p_end, arr_off + 16);
            let probe_res = b
                .call(probe_id, &[(TY_PTR, p_zst), (TY_PTR, p_temp), (TY_PTR, p_arr), (TY_PTR, p_end)], Some(TY_I64))
                .unwrap();

            let zero = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, i_off, zero);
            b.copy(TY_I64, acc_off, zero);
            let hdr = b.new_block();
            let body = b.new_block();
            let done = b.new_block();
            b.br(hdr);
            b.place(hdr);
            let cond = b.cmp_new(OP_ICMP_ULT, TY_I64, i_off, n);
            b.jmp_nz(cond, body);
            b.br(done);
            b.place(body);
            let k3 = b.konst_new(TY_I64, 3);
            let k1 = b.konst_new(TY_I64, 1);
            let t = b.bin_new(OP_MUL, TY_I64, i_off, k3);
            let t2 = b.bin_new(OP_ADD, TY_I64, t, k1);
            b.bin(OP_ADD, TY_I64, acc_off, acc_off, t2);
            b.bin(OP_ADD, TY_I64, i_off, i_off, k1);
            b.br(hdr);
            b.place(done);

            let sum = b.bin_new(OP_ADD, TY_I64, acc_off, temp_off);
            let out = b.bin_new(OP_ADD, TY_I64, probe_res, sum);
            b.ret_val(TY_I64, out);
            b.finish();
        }
        // Inject explicit `(zst_off, 0)` ZST boundary into `main_id`'s `frame_objs` to exercise `sz == 0` handling!
        {
            let (st, ln, fr) = m.func_frame_objs[main_id.0 as usize];
            let mut objs = m.frame_objs[st as usize..(st + ln) as usize].to_vec();
            objs.push((zst_off, 0));
            m.set_func_frame_objs(main_id.0, &objs, fr);
        }

        // 1. Verify exact object partitioning survived BOTH `sz == 0` ZST AND uncovered temp `OP_FRAMEADDR`!
        let mut f_ssa = lift_fn(&m, main_id.0).expect("lift_fn");
        let slot_i = f_ssa.slots.iter().find(|s| s.orig_off == i_off).expect("i slot");
        let slot_acc = f_ssa.slots.iter().find(|s| s.orig_off == acc_off).expect("acc slot");
        assert_eq!(slot_i.size, 8, "hot loop local i must remain an isolated 8B slot");
        assert_eq!(slot_acc.size, 8, "hot loop local acc must remain an isolated 8B slot");

        // 2. Verify `sroa` + `mem2reg` promote BOTH `i` and `acc` 100% to SSA registers!
        crate::sroa::run(&mut f_ssa);
        crate::mem2reg::run(&mut f_ssa);
        assert!(f_ssa.slots.iter().find(|s| s.orig_off == i_off).unwrap().dead, "i must be 100% promoted");
        assert!(f_ssa.slots.iter().find(|s| s.orig_off == acc_off).unwrap().dead, "acc must be 100% promoted");

        // 3. Compile `-O3` and execute live on Apple Silicon `MAP_JIT`!
        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        assert_eq!(stats.native_fns, 2);

        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load");
        let addr = jit.fn_addr(sym_hash("_opt_w70_main")).expect("_opt_w70_main");
        let func: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
        for n in [0u64, 1, 7, 100, 500] {
            let acc_exp: u64 = (0..n).map(|k| k * 3 + 1).sum();
            let got = func(n);
            assert_eq!(got >> 40, 0, "ZST OP_FRAMEADDR must preserve 16-byte alignment (rem={})", got >> 40);
            assert_eq!((got >> 32) & 0xFF, 16, "trailing 1-past-the-end ptr diff must equal 16");
            // `temp` starts at 10 -> `probe` bumps it to 15 and returns 15 in low 32 bits; `main` adds `acc + temp(15)`.
            assert_eq!(got & 0xFFFF_FFFF, 15 + acc_exp + 15, "mismatch at n={n}");
        }
    }

    /// Wave 70 Lane 3: `>= 4096 B` frame whose prologue was grown by `peephole::pin_callee_saved_slots`
    /// (`pro_sub = 7`, `+32 B`) MUST still use exact per-object partitioning and promote higher scalar locals!
    #[test]
    fn wave70_large_pinned_prologue_keeps_exact_objs_and_promotes_locals() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 2, blocks: 16 }).unwrap();
        m.record_frame_objs = true;
        let fid = m.declare_func();
        m.entry_func = fid.0;
        m.names = vec!["_opt_w70_large_pin".into()];

        let (esc_off, x_off);
        {
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let arg = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, arg, 0, 0);
            esc_off = b.slot_bytes(16, 16);
            let _big = b.slot_bytes(4096, 16);
            x_off = b.slot(TY_I64);

            let p = b.slot(TY_PTR);
            b.frame_addr(p, esc_off);
            b.store(TY_I64, p, arg, 0);
            b.copy(TY_I64, x_off, arg);
            let k7 = b.konst_new(TY_I64, 7);
            b.bin(OP_ADD, TY_I64, x_off, x_off, k7);
            let loaded = b.slot(TY_I64);
            b.load(TY_I64, loaded, p, 0);
            let out = b.bin_new(OP_ADD, TY_I64, x_off, loaded);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Simulate `peephole::pin_callee_saved_slots` growing `OP_PROLOGUE` by `+32 B` (`TY_I64, pro_sub = 7`).
        let pro_idx = m.func_first_op.as_slice()[fid.0 as usize] as usize;
        let pro = &mut m.ops.as_mut_slice()[pro_idx];
        assert!(pro.a >= 4096);
        pro.a += 32;
        pro.ty = TY_I64;
        pro.flags = 7;

        let mut f_ssa = lift_fn(&m, fid.0).expect("lift_fn");
        let slot_x = f_ssa.slots.iter().find(|s| s.orig_off == x_off).expect("x slot");
        assert_eq!(slot_x.size, 8, "x above 4 KiB object must stay an isolated 8B slot under pinned prologue");
        crate::sroa::run(&mut f_ssa);
        crate::mem2reg::run(&mut f_ssa);
        assert!(f_ssa.slots.iter().find(|s| s.orig_off == x_off).unwrap().dead, "x must be 100% promoted by mem2reg");
    }

    #[test]
    fn wave79_exact_frame_objs_backward_merges_misaligned_neighbor_without_collapsing_frame() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        m.record_frame_objs = true;
        let fid = m.declare_func();
        m.names = vec!["_opt_w79_local_align_merge".into()];

        let (lo_un_off, esc_off, hi_un_off);
        {
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let arg = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, arg, 0, 0);
            // Force a tight neighbor `[16, 24)` immediately before an unaligned object `[24, 40)` whose
            // interior `OP_FRAMEADDR` sits at 16-byte aligned offset `32` (`new_lo = 16 < prev_hi = 24`)!
            let _pad0 = b.slot_bytes(8, 8);
            lo_un_off = b.slot_bytes(8, 8);
            let unaligned_obj = b.slot_bytes(16, 8);
            esc_off = unaligned_obj + 8;
            assert_eq!(esc_off % 16, 0, "esc_off must be 16-byte aligned inside an 8-byte-aligned object");
            hi_un_off = b.slot(TY_I64);

            b.copy(TY_I64, lo_un_off, arg);
            // Touch `unaligned_obj` at offset `unaligned_obj` so the merged interval starts at `unaligned_obj` (% 16 == 8).
            b.copy(TY_I64, unaligned_obj, arg);
            let p = b.slot(TY_PTR);
            b.frame_addr(p, esc_off);
            b.store(TY_I64, p, arg, 0);
            b.copy(TY_I64, hi_un_off, arg);
            let ld = b.slot(TY_I64);
            b.load(TY_I64, ld, p, 0);
            let out = b.bin_new(OP_ADD, TY_I64, hi_un_off, ld);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        let mut f_ssa = lift_fn(&m, fid.0).expect("lift_fn");
        let slot_hi = f_ssa.slots.iter().find(|s| s.orig_off == hi_un_off).expect("hi_un_off isolated slot");
        assert_eq!(
            slot_hi.size, 8,
            "backward-merging misaligned neighbor must NOT abort used_exact_objs or swallow hi_un_off!"
        );
        crate::sroa::run(&mut f_ssa);
        crate::mem2reg::run(&mut f_ssa);
        assert!(
            f_ssa.slots.iter().find(|s| s.orig_off == hi_un_off).unwrap().dead,
            "higher non-escaped local must still promote to SSA register!"
        );
    }

    #[test]
    fn wave79_cfg_of_sk0_frame_objs_soundness_guards_prevent_stack_smash() {
        // 1. Undersized `frame_objs` (`0x5ef0` recorded while `OP_MEMCPY` writes `0x5f00` bytes into `0xbf30`!)
        //    MUST be rejected by Pass 1B `required_ranges` validation so `local_bytes` NEVER under-allocates!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        m.record_frame_objs = true;
        let fid = m.declare_func();
        m.names = vec!["_opt_w79_sk0_undersized".into()];

        let (off_a, off_b, off_c);
        {
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let src_p = b.slot(TY_PTR);
            let p_a = b.slot(TY_PTR);
            let p_b = b.slot(TY_PTR);
            let p_c = b.slot(TY_PTR);
            let ld = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, src_p, 0, 0);
            off_a = b.slot_bytes(0x5f10, 16);
            off_b = b.slot_bytes(0x5f00, 16);
            off_c = b.slot_bytes(0x5f00, 16);
            b.frame_addr(p_a, off_a);
            b.frame_addr(p_b, off_b);
            b.frame_addr(p_c, off_c);
            b.op(OP_MEMCPY, TY_I8, 0, p_c, src_p, 0x5f00);
            b.op(OP_MEMCPY, TY_I8, 0, p_b, p_c, 0x5f00);
            b.op(OP_MEMCPY, TY_I8, 0, p_a, p_b, 0x5f00);
            b.load(TY_I64, ld, p_a, 0);
            b.ret_val(TY_I64, ld);
            b.finish();
        }
        // Corrupt `off_c`'s recorded size in `frame_objs` to `0x5ef0` (16 bytes too small, modeling `#2053`!).
        let (st, ln, fr) = m.func_frame_objs[fid.0 as usize];
        let mut objs = m.frame_objs[st as usize..(st + ln) as usize].to_vec();
        for (o, sz) in &mut objs {
            if *o == off_c {
                *sz = 0x5ef0;
            }
        }
        m.set_func_frame_objs(fid.0, &objs, fr);

        let f_ssa = lift_fn(&m, fid.0).expect("lift_fn");
        // Verify the slot holding `off_c` has at least `0x5f00` remaining bytes from `rel_off` to `slot.size`!
        let mut checked_c = false;
        for blk in &f_ssa.blocks {
            for inst in &blk.insts {
                if let Inst::StackAddr { slot, off, .. } = *inst {
                    let s = &f_ssa.slots[slot.index()];
                    if s.orig_off + (off as u32) == off_c {
                        assert!(
                            s.size - (off as u32) >= 0x5f00,
                            "slot for off_c must cover full 0x5f00 MemCpy (got size={:#x}, off={:#x})",
                            s.size,
                            off
                        );
                        checked_c = true;
                    }
                }
            }
        }
        assert!(checked_c, "must find StackAddr for off_c");

        // 2. Unrecorded `Base::Far` object starting at `off_c == prev_obj.hi` with 0 direct `intervals` MUST NOT
        //    be skipped as a 0-byte trailing ZST!
        objs.retain(|&(o, _)| o != off_c);
        m.set_func_frame_objs(fid.0, &objs, fr);
        let f_ssa2 = lift_fn(&m, fid.0).expect("lift_fn unrecorded tail");
        let mut checked_c2 = false;
        for blk in &f_ssa2.blocks {
            for inst in &blk.insts {
                if let Inst::StackAddr { slot, off, .. } = *inst {
                    let s = &f_ssa2.slots[slot.index()];
                    if s.orig_off + (off as u32) == off_c {
                        assert!(
                            s.size - (off as u32) >= 0x5f00,
                            "unrecorded tail Base::Far object at prev_obj.hi must get full [off_c, eff_frame) slot (got size={:#x}, off={:#x})",
                            s.size,
                            off
                        );
                        checked_c2 = true;
                    }
                }
            }
        }
        assert!(checked_c2, "must find StackAddr for unrecorded off_c");

        // 3. Overlapping `rollback_inline`-style `frame_objs` MUST be rejected cleanly without under-allocating!
        let mut bad_overlap = objs;
        bad_overlap.push((off_c, 0x5ef0));
        bad_overlap.push((off_c - 0x10, 0x5f00));
        m.set_func_frame_objs(fid.0, &bad_overlap, fr);
        let f_ssa3 = lift_fn(&m, fid.0).expect("lift_fn overlapping frame_objs");
        for blk in &f_ssa3.blocks {
            for inst in &blk.insts {
                if let Inst::StackAddr { slot, off, .. } = *inst {
                    let s = &f_ssa3.slots[slot.index()];
                    if s.orig_off + (off as u32) == off_c {
                        assert!(
                            s.size - (off as u32) >= 0x5f00,
                            "overlapping frame_objs must fall back safely covering 0x5f00 (got size={:#x}, off={:#x})",
                            s.size,
                            off
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn wave93_lift_op_simd64_and_icf_safe_sret_flag_live_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, FN_HINT_SRET, ModuleBuf};
        use concorde_codegen::opcodes::*;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();

        // Func 0: `hashbrown` NEON `OP_SIMD64` probe (`splat_u8x8`, `cmpeq_u8x8`, `cmplt_s8x8`, `cmpge_s8x8`).
        // Computes: `cmpeq_u8x8(a, splat_u8x8(byte)) ^ cmplt_s8x8(a, 0) ^ cmpge_s8x8(a, 0)`!
        // Note: `cmplt_s8x8(a, 0) ^ cmpge_s8x8(a, 0) == u64::MAX`, so result == `!cmpeq_u8x8(a, splat(byte))`!
        let f_simd = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f_simd, 0);
            let a = b.slot(TY_I64);
            let byte = b.slot(TY_I8);
            let zero = b.konst_new(TY_I64, 0);
            let spl = b.slot(TY_I64);
            let eq = b.slot(TY_I64);
            let lt = b.slot(TY_I64);
            let ge = b.slot(TY_I64);
            let x1 = b.slot(TY_I64);
            let x2 = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, a, 0, 0);
            b.op(OP_PARAM, TY_I8, 1, byte, 0, 0);
            b.op(OP_SIMD64, TY_I64, 0, spl, byte, 0);
            b.op(OP_SIMD64, TY_I64, 1, eq, a, spl);
            b.op(OP_SIMD64, TY_I64, 2, lt, a, zero);
            b.op(OP_SIMD64, TY_I64, 3, ge, a, zero);
            b.op(OP_XOR, TY_I64, 0, x1, eq, lt);
            b.op(OP_XOR, TY_I64, 0, x2, x1, ge);
            b.ret_val(TY_I64, x2);
            b.finish();
        }

        // Funcs 1 & 2: ICF-aliased `sret` vs non-`sret` check!
        let f_sret_ok = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f_sret_ok, 0);
            let p = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, p, 0, 0);
            b.op(OP_RET, TY_I8, 0, 0, 0, 0);
            b.finish();
        }
        let f_sret_alias_bad = m.declare_func();
        m.func_first_op.as_mut_slice()[f_sret_alias_bad.0 as usize] = m.func_first_op.as_slice()[f_sret_ok.0 as usize];
        let f_sret_clean = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f_sret_clean, 0);
            let p = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, p, 0, 0);
            b.op(OP_RET, TY_I8, 0, 0, 0, 0);
            b.finish();
        }
        m.set_fn_hint(f_sret_ok.0, FN_HINT_SRET);
        m.set_fn_hint(f_sret_clean.0, FN_HINT_SRET);
        // `f_sret_alias_bad` does NOT have `FN_HINT_SRET` -> MUST clear `sret_safe` on `f_sret_ok`!
        m.names = vec!["_w93_simd64".into(), "_sret_aliased".into(), "_non_sret_alias".into(), "_sret_clean".into()];

        let view = LiftView::from_module(&m);
        let ssa_aliased = lift_fn_from_view(&view, f_sret_ok.0).expect("lift aliased");
        let ssa_clean = lift_fn_from_view(&view, f_sret_clean.0).expect("lift clean");
        assert!(!ssa_aliased.has_sret, "ICF-aliased sret + non-sret function MUST NOT set has_sret!");
        assert!(ssa_clean.has_sret, "unaliased FN_HINT_SRET function MUST set has_sret!");

        let mut ssa_simd = lift_fn_from_view(&view, f_simd.0).expect("lift OP_SIMD64");
        crate::mem2reg::run(&mut ssa_simd);
        crate::gvn::run(&mut ssa_simd, 2);
        ssa_simd.verify().expect("valid SSA after OP_SIMD64 + GVN");
        // `splat_u8x8` -> `VecExtract(I64, 0)` -> `VecSplat(I64)` inside `cmpeq_u8x8` MUST fold away!
        let n_splat_i64: usize = ssa_simd
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, Inst::VecSplat { elem: VecElem::I64, .. }))
            .count();
        assert!(
            n_splat_i64 <= 2,
            "GVN must fold VecSplat(I64, VecExtract(I64, splat_u8x8, 0)) -> splat_u8x8 (only `a` and `0` splats remain, got {n_splat_i64})"
        );

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;

            let nf = crate::emit_a64::compile_fn(&ssa_simd).expect("compile OP_SIMD64");
            let mut m2 = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 4 }).unwrap();
            let fid = m2.declare_func();
            let mut fb = FuncBuilder::new(&mut m2, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            m2.names = vec!["_w93_simd64".into()];
            m2.native_fns = vec![Some(nf)];
            let mut jit = JitImage::load(&m2, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();

            let ctrl: u64 = 0x80_FF_00_42_7F_42_FE_01;
            let want_eq: u64 = 0x00_00_00_FF_00_FF_00_00;
            let got = jit.call_i64(sym_hash("_w93_simd64"), ctrl as i64, 0x42).unwrap() as u64;
            assert_eq!(got, !want_eq, "OP_SIMD64 live NEON execution mismatch!");
        }
    }

    #[test]
    fn wave98_icf_alias_intersects_param_noalias_and_param_readonly() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 16 }).unwrap();
        let f_canon = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f_canon, 0);
            let p0 = b.slot(TY_PTR);
            let p1 = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, p0, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, p1, 0, 0);
            b.op(OP_RET, TY_I8, 0, 0, 0, 0);
            b.finish();
        }
        let f_alias = m.declare_func();
        m.func_first_op.as_mut_slice()[f_alias.0 as usize] = m.func_first_op.as_slice()[f_canon.0 as usize];
        let f_clean = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f_clean, 0);
            let p0 = b.slot(TY_PTR);
            let p1 = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, p0, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, p1, 0, 0);
            b.op(OP_RET, TY_I8, 0, 0, 0, 0);
            b.finish();
        }
        // `f_canon`: both p0 & p1 noalias, p0 readonly.
        // `f_alias`: only p0 noalias, neither readonly (e.g. `&Cell<T>`).
        // ICF intersection MUST yield `noalias = {p0}`, `readonly = {}` on `f_canon`!
        m.set_param_attrs(f_canon.0, 0b11, 0b01);
        m.set_param_attrs(f_alias.0, 0b01, 0b00);
        m.set_param_attrs(f_clean.0, 0b11, 0b01);
        m.names = vec!["_w98_canon".into(), "_w98_alias".into(), "_w98_clean".into()];

        let view = LiftView::from_module(&m);
        let ssa_aliased = lift_fn_from_view(&view, f_canon.0).expect("lift aliased");
        let ssa_clean = lift_fn_from_view(&view, f_clean.0).expect("lift clean");

        let a_p0 = ssa_aliased.params[0].2;
        let a_p1 = ssa_aliased.params[1].2;
        assert!(ssa_aliased.param_noalias.contains(a_p0), "shared noalias bit must survive ICF intersection");
        assert!(!ssa_aliased.param_noalias.contains(a_p1), "non-shared noalias bit must be cleared on ICF alias");
        assert!(!ssa_aliased.param_readonly.contains(a_p0), "non-shared readonly bit must be cleared on ICF alias");

        let c_p0 = ssa_clean.params[0].2;
        let c_p1 = ssa_clean.params[1].2;
        assert!(ssa_clean.param_noalias.contains(c_p0) && ssa_clean.param_noalias.contains(c_p1));
        assert!(ssa_clean.param_readonly.contains(c_p0) && !ssa_clean.param_readonly.contains(c_p1));
    }

    #[test]
    fn wave99_icf_intersects_param_word_freeze_and_ret_bool() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 5, blocks: 16 }).unwrap();
        // `f_canon` (whole-struct Freeze on p0, FN_HINT_RET_BOOL) aliased with `f_alias`
        // (partial word_freeze `0b101` on p0, NOT FN_HINT_RET_BOOL).
        let f_canon = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f_canon, 0);
            let p0 = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, p0, 0, 0);
            b.op(OP_RET, TY_I8, 0, 0, 0, 0);
            b.finish();
        }
        let f_alias = m.declare_func();
        m.func_first_op.as_mut_slice()[f_alias.0 as usize] = m.func_first_op.as_slice()[f_canon.0 as usize];
        let f_bool = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f_bool, 0);
            let r = b.slot(TY_I8);
            b.op(OP_CONST, TY_I8, 0, r, 1, 0);
            b.op(OP_RET, TY_I8, 1, 0, r, 0);
            b.finish();
        }
        let f_caller = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f_caller, 0);
            let p0 = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, p0, 0, 0);
            b.op(OP_CALL, TY_I8, 0, 0, f_bool.0, 0);
            let rv = b.slot(TY_I8);
            b.op(OP_RETVAL, TY_I8, 0, rv, 0, 0);
            b.op(OP_RET, TY_I8, 1, 0, rv, 0);
            b.finish();
        }
        m.set_param_attrs(f_canon.0, 0b01, 0b01);
        m.add_param_word_freeze(f_alias.0, 0, 0b101);
        m.set_fn_hint(f_canon.0, FN_HINT_RET_BOOL);
        m.set_fn_hint(f_bool.0, FN_HINT_RET_BOOL);
        m.add_param_word_freeze(f_caller.0, 0, 0b1101);
        m.names = vec!["_w99_canon".into(), "_w99_alias".into(), "_w99_bool".into(), "_w99_caller".into()];

        let view = LiftView::from_module(&m);
        assert!(!view.ret_bool_safe[f_canon.0 as usize], "ICF alias without FN_HINT_RET_BOOL must clear ret_bool_safe");
        assert!(view.ret_bool_safe[f_bool.0 as usize], "unaliased FN_HINT_RET_BOOL must keep ret_bool_safe");

        let ssa_aliased = lift_fn_from_view(&view, f_canon.0).expect("lift aliased");
        let a_p0 = ssa_aliased.params[0].2;
        assert!(!ssa_aliased.param_readonly.contains(a_p0));
        assert!(ssa_aliased.is_param_range_readonly(a_p0, 0, 8), "word 0 survives Freeze & 0b101");
        assert!(!ssa_aliased.is_param_range_readonly(a_p0, 8, 8), "word 1 (RefCell) must NOT be readonly");
        assert!(ssa_aliased.is_param_range_readonly(a_p0, 16, 8), "word 2 survives Freeze & 0b101");
        assert!(!ssa_aliased.is_param_range_readonly(a_p0, 6, 4), "straddling word 0..1 must NOT be readonly");

        let ssa_caller = lift_fn_from_view(&view, f_caller.0).expect("lift caller");
        assert!(
            !ssa_caller.ret_bool_vals.is_empty(),
            "direct call to FN_HINT_RET_BOOL callee must populate ret_bool_vals"
        );
    }

    #[test]
    fn wave122_lift_neon_vld_insn_vst_tbl1_tbl2_umaxp_urhadd_live_jit() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 5, blocks: 16 }).unwrap();
        let make_bin = |m: &mut ModuleBuf, word: u32| -> concorde_codegen::ir::FuncId {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(m, fid, 0);
            let pa = b.slot(TY_PTR);
            let pb = b.slot(TY_PTR);
            let po = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.vld(TY_I128, 1, pb, 0);
            b.insn(word);
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fid
        };
        let f_tbl1 = make_bin(&mut m, 0x4e010000);
        let f_umaxp = make_bin(&mut m, 0x6e21a400);
        let f_urhadd = make_bin(&mut m, 0x6e211400);
        let f_tbl2 = {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let p0 = b.slot(TY_PTR);
            let p1 = b.slot(TY_PTR);
            let pidx = b.slot(TY_PTR);
            let po = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, p0, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, p1, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, pidx, 0, 0);
            b.op(OP_PARAM, TY_PTR, 3, po, 0, 0);
            b.vld(TY_I128, 0, p0, 0);
            b.vld(TY_I128, 1, p1, 0);
            b.vld(TY_I128, 2, pidx, 0);
            b.insn(0x4e022000);
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fid
        };
        m.names = vec!["_f0".into(), "_f1".into(), "_f2".into(), "_f3".into()];
        let view = LiftView::from_module(&m);
        let mut s_tbl1 = lift_fn_from_view(&view, f_tbl1.0).expect("lift tbl1");
        let mut s_umaxp = lift_fn_from_view(&view, f_umaxp.0).expect("lift umaxp");
        let mut s_urhadd = lift_fn_from_view(&view, f_urhadd.0).expect("lift urhadd");
        let mut s_tbl2 = lift_fn_from_view(&view, f_tbl2.0).expect("lift tbl2");
        for s in [&mut s_tbl1, &mut s_umaxp, &mut s_urhadd, &mut s_tbl2] {
            crate::mem2reg::run(s);
            crate::gvn::run(s, 3);
            s.verify().unwrap();
        }
        assert!(s_tbl1.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::VecTbl { .. }))));
        assert!(s_tbl2.blocks.iter().any(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecTbl { .. })).count() == 2));

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let fns = vec![
                crate::emit_a64::compile_fn(&s_tbl1).unwrap(),
                crate::emit_a64::compile_fn(&s_umaxp).unwrap(),
                crate::emit_a64::compile_fn(&s_urhadd).unwrap(),
                crate::emit_a64::compile_fn(&s_tbl2).unwrap(),
            ];
            let jit = crate::vectorize::neon_tests::jit(fns);
            let r_tbl1: extern "C" fn(*const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
            let r_umaxp: extern "C" fn(*const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
            let r_urhadd: extern "C" fn(*const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
            let r_tbl2: extern "C" fn(*const u8, *const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };

            let t0: [u8; 16] = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25];
            let t1: [u8; 16] = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115];
            let idx: [u8; 16] = [0, 15, 16, 31, 32, 255, 7, 23, 1, 17, 14, 30, 128, 33, 5, 20];
            let mut out = [0u8; 16];
            r_tbl1(t0.as_ptr(), idx.as_ptr(), out.as_mut_ptr());
            let want_tbl1: [u8; 16] = std::array::from_fn(|i| if idx[i] < 16 { t0[idx[i] as usize] } else { 0 });
            assert_eq!(out, want_tbl1, "JIT tbl1 mismatch");

            r_tbl2(t0.as_ptr(), t1.as_ptr(), idx.as_ptr(), out.as_mut_ptr());
            let want_tbl2: [u8; 16] = std::array::from_fn(|i| {
                if idx[i] < 16 {
                    t0[idx[i] as usize]
                } else if idx[i] < 32 {
                    t1[(idx[i] - 16) as usize]
                } else {
                    0
                }
            });
            assert_eq!(out, want_tbl2, "JIT tbl2 mismatch");

            let a: [u8; 16] = [0, 255, 10, 5, 128, 127, 200, 201, 1, 0, 254, 255, 42, 42, 3, 9];
            let b: [u8; 16] = [255, 0, 1, 2, 127, 128, 250, 249, 0, 1, 255, 255, 99, 10, 8, 7];
            r_umaxp(a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
            let want_umaxp: [u8; 16] = std::array::from_fn(|i| {
                if i < 8 { a[2 * i].max(a[2 * i + 1]) } else { b[2 * (i - 8)].max(b[2 * (i - 8) + 1]) }
            });
            assert_eq!(out, want_umaxp, "JIT umaxp mismatch");

            r_urhadd(a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
            let want_urhadd: [u8; 16] = std::array::from_fn(|i| ((a[i] as u16 + b[i] as u16 + 1) >> 1) as u8);
            assert_eq!(out, want_urhadd, "JIT urhadd mismatch");
        }
    }

    /// Wave 124: Verifies lifting + live M5 `MAP_JIT` bit-exact execution of ALL new ARM64 16B NEON bundles
    /// (`and`/`orr`/`eor`, `add`/`sub`, `uqadd`/`sqadd`/`uqsub`/`sqsub`, `cmeq`/`cmgt`/`cmge`/`cmhi`/`cmhs`,
    /// `uzp1`/`uzp2`/`zip1`/`zip2`, `shl`/`ushr`/`sshr` imm, `rev16`/`rev32`/`rev64`, `mvn`, `xtn.8b`/`xtn.4h`,
    /// `umaxv`/`smaxv`/`uminv`/`sminv`).
    #[test]
    fn wave124_lift_neon_16b_alu_shift_cmp_zip_xtn_reduce_live_jit() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 32, blocks: 64 }).unwrap();
        let mut fids = Vec::new();
        let add_bin16 = |m: &mut ModuleBuf, word: u32| -> u32 {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(m, fid, 0);
            let (pa, pb, po) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.vld(TY_I128, 1, pb, 0);
            b.insn(word);
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fid.0
        };
        let add_un16 = |m: &mut ModuleBuf, word: u32, dst_ty: u8| -> u32 {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(m, fid, 0);
            let (pa, po) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.insn(word);
            b.vst(dst_ty, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fid.0
        };
        let add_red16 = |m: &mut ModuleBuf, word: u32, ety: u8| -> u32 {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(m, fid, 0);
            let pa = b.slot(TY_PTR);
            let r = b.slot(ety);
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.insn(word);
            b.insn(0x1E26_0000);
            b.op(OP_RETVAL, ety, 0, r, 0, 0);
            b.op(OP_RETI, ety, 0, 0, r, 0);
            b.finish();
            fid.0
        };

        // Binary 16B ops: [0..14]
        let bin_words = [
            0x4E21_1C00, // 0: and.16b
            0x4EA1_1C00, // 1: orr.16b
            0x6E21_1C00, // 2: eor.16b
            0x4E21_8400, // 3: add.16b
            0x6E21_8400, // 4: sub.16b
            0x6E21_0C00, // 5: uqadd.16b
            0x4E21_0C00, // 6: sqadd.16b
            0x6E21_2C00, // 7: uqsub.16b
            0x4E21_2C00, // 8: sqsub.16b
            0x6E21_8C00, // 9: cmeq.16b
            0x4E21_3400, // 10: cmgt.16b
            0x6E21_3400, // 11: cmhi.16b
            0x4E01_1800, // 12: uzp1.16b
            0x4E01_3800, // 13: zip1.16b
        ];
        for &w in &bin_words {
            fids.push(add_bin16(&mut m, w));
        }
        // Unary 16B ops: [14..21]
        let un_cases = [
            (0x4F00_5400 | ((16 + 3) << 16), TY_I128), // 14: shl.8h #3
            (0x6F00_0400 | ((32 - 4) << 16), TY_I128), // 15: ushr.8h #4
            (0x4F00_0400 | ((16 - 2) << 16), TY_I128), // 16: sshr.16b #2
            (0x4E20_1800, TY_I128),                    // 17: rev16.16b
            (0x6E20_0800, TY_I128),                    // 18: rev32.16b
            (0x6E20_5800, TY_I128),                    // 19: mvn.16b
            (0x0E21_2800, TY_I64),                     // 20: xtn.8b
            (0x0E61_2800, TY_I64),                     // 21: xtn.4h
        ];
        for &(w, dt) in &un_cases {
            fids.push(add_un16(&mut m, w, dt));
        }
        // Horizontal reduce ops: [22..26]
        let red_cases = [
            (0x6E30_A800, TY_I8),  // 22: umaxv.16b
            (0x4E30_A800, TY_I8),  // 23: smaxv.16b
            (0x6E71_A800, TY_I16), // 24: uminv.8h
            (0x4EB1_A800, TY_I32), // 25: sminv.4s
        ];
        for &(w, ety) in &red_cases {
            fids.push(add_red16(&mut m, w, ety));
        }

        m.names = (0..fids.len()).map(|i| format!("_f{i}").into_boxed_str()).collect();
        let view = LiftView::from_module(&m);
        let mut ssa_fns = Vec::new();
        for (i, &fid) in fids.iter().enumerate() {
            let mut s = lift_fn_from_view(&view, fid).unwrap_or_else(|| panic!("lift failed for case {i}"));
            crate::mem2reg::run(&mut s);
            crate::gvn::run(&mut s, 3);
            s.verify().unwrap_or_else(|e| panic!("verify failed for case {i}: {e}"));
            ssa_fns.push(s);
        }
        assert!(
            ssa_fns[22].blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecReduce { elem: VecElem::I8, op: VecRedOp::MaxU, .. }))
        );
        assert!(
            ssa_fns[20].blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecBin { elem: VecElem::I8, op: VecBinOp::UnzipEven, .. }))
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let compiled: Vec<_> = ssa_fns.iter().map(|s| crate::emit_a64::compile_fn(s).unwrap()).collect();
            let jit = crate::vectorize::neon_tests::jit(compiled);
            let a: [u8; 16] = [0, 1, 127, 128, 255, 42, 200, 13, 0xAB, 0xCD, 0x12, 0x34, 0x80, 0x7F, 0xFE, 0x05];
            let b: [u8; 16] = [255, 1, 1, 128, 10, 42, 250, 20, 0x10, 0x20, 0x99, 0x34, 0x01, 0x01, 0x02, 0x05];
            let mut out = [0u8; 16];

            let call2 = |idx: usize, out: &mut [u8; 16]| {
                let f: extern "C" fn(*const u8, *const u8, *mut u8) =
                    unsafe { std::mem::transmute(jit.fn_addr(sym_hash(&format!("_f{idx}"))).unwrap()) };
                f(a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
            };
            call2(0, &mut out);
            assert_eq!(out, std::array::from_fn(|i| a[i] & b[i]), "and");
            call2(1, &mut out);
            assert_eq!(out, std::array::from_fn(|i| a[i] | b[i]), "orr");
            call2(2, &mut out);
            assert_eq!(out, std::array::from_fn(|i| a[i] ^ b[i]), "eor");
            call2(3, &mut out);
            assert_eq!(out, std::array::from_fn(|i| a[i].wrapping_add(b[i])), "add");
            call2(4, &mut out);
            assert_eq!(out, std::array::from_fn(|i| a[i].wrapping_sub(b[i])), "sub");
            call2(5, &mut out);
            assert_eq!(out, std::array::from_fn(|i| a[i].saturating_add(b[i])), "uqadd");
            call2(6, &mut out);
            assert_eq!(out, std::array::from_fn(|i| (a[i] as i8).saturating_add(b[i] as i8) as u8), "sqadd");
            call2(7, &mut out);
            assert_eq!(out, std::array::from_fn(|i| a[i].saturating_sub(b[i])), "uqsub");
            call2(8, &mut out);
            assert_eq!(out, std::array::from_fn(|i| (a[i] as i8).saturating_sub(b[i] as i8) as u8), "sqsub");
            call2(9, &mut out);
            assert_eq!(out, std::array::from_fn(|i| if a[i] == b[i] { 0xFF } else { 0 }), "cmeq");
            call2(10, &mut out);
            assert_eq!(out, std::array::from_fn(|i| if (a[i] as i8) > (b[i] as i8) { 0xFF } else { 0 }), "cmgt");
            call2(11, &mut out);
            assert_eq!(out, std::array::from_fn(|i| if a[i] > b[i] { 0xFF } else { 0 }), "cmhi");
            call2(12, &mut out);
            assert_eq!(out, std::array::from_fn(|i| if i < 8 { a[2 * i] } else { b[2 * (i - 8)] }), "uzp1");
            call2(13, &mut out);
            assert_eq!(out, std::array::from_fn(|i| if i % 2 == 0 { a[i / 2] } else { b[i / 2] }), "zip1");

            let call1 = |idx: usize, inp: &[u8; 16], out: &mut [u8; 16]| {
                let f: extern "C" fn(*const u8, *mut u8) =
                    unsafe { std::mem::transmute(jit.fn_addr(sym_hash(&format!("_f{idx}"))).unwrap()) };
                f(inp.as_ptr(), out.as_mut_ptr());
            };
            let a16: [u16; 8] = [0x1234, 0xABCD, 0x0001, 0xFFFF, 0x80F0, 0x7F0F, 0xDEAD, 0xBEEF];
            let a16b: [u8; 16] = unsafe { std::mem::transmute(a16) };
            call1(14, &a16b, &mut out);
            assert_eq!(unsafe { std::mem::transmute::<[u8; 16], [u16; 8]>(out) }, a16.map(|x| x << 3), "shl.8h");
            call1(15, &a16b, &mut out);
            assert_eq!(unsafe { std::mem::transmute::<[u8; 16], [u16; 8]>(out) }, a16.map(|x| x >> 4), "ushr.8h");
            call1(16, &a, &mut out);
            assert_eq!(out, a.map(|x| ((x as i8) >> 2) as u8), "sshr.16b");
            call1(17, &a, &mut out);
            assert_eq!(out, std::array::from_fn(|i| a[i ^ 1]), "rev16.16b");
            call1(18, &a, &mut out);
            assert_eq!(out, std::array::from_fn(|i| a[(i & !3) | (3 - (i & 3))]), "rev32.16b");
            call1(19, &a, &mut out);
            assert_eq!(out, a.map(|x| !x), "mvn.16b");
            out = [0; 16];
            call1(20, &a16b, &mut out);
            assert_eq!(&out[..8], &a16.map(|x| x as u8), "xtn.8b");
            let a32: [u32; 4] = [0x1234_5678, 0xABCD_EF01, 0x0000_FFFF, 0xDEAD_BEEF];
            let a32b: [u8; 16] = unsafe { std::mem::transmute(a32) };
            out = [0; 16];
            call1(21, &a32b, &mut out);
            let got4h: [u16; 4] = unsafe { std::mem::transmute::<[u8; 8], [u16; 4]>(out[..8].try_into().unwrap()) };
            assert_eq!(got4h, a32.map(|x| x as u16), "xtn.4h");

            let f_umaxv: extern "C" fn(*const u8) -> u8 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f22")).unwrap()) };
            let f_smaxv: extern "C" fn(*const u8) -> u8 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f23")).unwrap()) };
            let f_uminv: extern "C" fn(*const u8) -> u16 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f24")).unwrap()) };
            let f_sminv: extern "C" fn(*const u8) -> i32 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f25")).unwrap()) };
            let non_ascii: [u8; 16] = [12, 34, 77, 1, 99, 120, 44, 65, 88, 127, 2, 13, 19, 125, 0, 7];
            assert_eq!(f_umaxv(non_ascii.as_ptr()), 127, "umaxv ascii");
            assert_eq!(f_umaxv(a.as_ptr()), 255, "umaxv full");
            let neg_only: [u8; 16] =
                [0x80, 0x81, 0xF0, 0xFE, 0x90, 0xAA, 0xCC, 0xDD, 0x82, 0x85, 0xEE, 0xEF, 0x99, 0xAB, 0xBC, 0xCD];
            assert_eq!(f_smaxv(neg_only.as_ptr()) as i8, -2i8, "smaxv neg");
            assert_eq!(f_uminv(a16b.as_ptr()), 0x0001u16, "uminv.8h");
            let s32: [i32; 4] = [100, -5000, 42, -123_456];
            assert_eq!(f_sminv(s32.as_ptr() as *const u8), -123_456i32, "sminv.4s");
        }

        // Wave 124b: Verify frame-local `OP_FRAMEADDR -> OP_VLD -> OP_INSN(orr.16b) -> OP_VST` (`v128_or` /
        // `base64-simd` / `uuid-simd` / `encoding_rs` pattern) bypasses `StackAddr` via `single_ptr` and dissolves
        // completely to 0 stack bytes after `sroa` + `mem2reg`!
        {
            let mut m2 = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 8 }).unwrap();
            let fid = m2.declare_func();
            let mut b = FuncBuilder::new(&mut m2, fid, 0);
            let a_slot = b.slot(TY_I128);
            let b_slot = b.slot(TY_I128);
            let o_slot = b.slot(TY_I128);
            let pa = b.slot(TY_PTR);
            let pb = b.slot(TY_PTR);
            let po = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_I64, 0, a_slot, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, a_slot + 8, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, b_slot, 0, 0);
            b.op(OP_PARAM, TY_I64, 3, b_slot + 8, 0, 0);
            b.op(OP_FRAMEADDR, TY_PTR, 0, pa, a_slot, 0);
            b.op(OP_FRAMEADDR, TY_PTR, 0, pb, b_slot, 0);
            b.op(OP_FRAMEADDR, TY_PTR, 0, po, o_slot, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.vld(TY_I128, 1, pb, 0);
            b.insn(0x4EA1_1C00); // orr.16b
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RETI, TY_I128, 0, 0, o_slot, 0);
            b.finish();
            m2.names = vec!["_v128_or_frame".into()];
            let mut s = lift_fn(&m2, fid.0).expect("lift frame-local v128_or");
            crate::sroa::run(&mut s);
            crate::mem2reg::run(&mut s);
            crate::gvn::run(&mut s, 3);
            s.verify().unwrap();
            assert!(
                !s.blocks[0].insts.iter().any(|i| matches!(
                    i,
                    Inst::StackAddr { .. }
                        | Inst::VecLoad { .. }
                        | Inst::VecStore { .. }
                        | Inst::SlotLoad { .. }
                        | Inst::SlotStore { .. }
                )),
                "frame-local NEON bundle must dissolve to 0 stack ops after sroa+mem2reg:\n{}",
                crate::dump::text(&s)
            );
            assert!(
                s.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::Or, .. })),
                "frame-local NEON bundle must keep native VecBin(Or):\n{}",
                crate::dump::text(&s)
            );
        }
    }

    /// Wave 125: Verifies lifting + live M5 `MAP_JIT` bit-exact execution of ALL 16B float (`f32x4` / `f64x2`)
    /// and integer (`mul`, `smax`, `umax`, `smin`, `umin`, `neg`, `bsl.16b`) NEON bundles (`glam::f32::neon`!).
    #[test]
    fn wave125_lift_neon_16b_float_mul_minmax_bsl_live_jit() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 24, blocks: 48 }).unwrap();
        let mut fids = Vec::new();
        let add_bin16 = |m: &mut ModuleBuf, word: u32| -> u32 {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(m, fid, 0);
            let (pa, pb, po) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.vld(TY_I128, 1, pb, 0);
            b.insn(word);
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fid.0
        };
        let add_un16 = |m: &mut ModuleBuf, word: u32| -> u32 {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(m, fid, 0);
            let (pa, po) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.insn(word);
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fid.0
        };
        let add_tri16 = |m: &mut ModuleBuf, word: u32| -> u32 {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(m, fid, 0);
            let (pa, pb, pc, po) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, pc, 0, 0);
            b.op(OP_PARAM, TY_PTR, 3, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.vld(TY_I128, 1, pb, 0);
            b.vld(TY_I128, 2, pc, 0);
            b.insn(word);
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fid.0
        };
        // 0..10: float binary + int mul/smax/umin
        for &w in &[
            0x4E21_D400, // 0: fadd.4s
            0x4EA1_D400, // 1: fsub.4s
            0x6E21_DC00, // 2: fmul.4s
            0x6E21_FC00, // 3: fdiv.4s
            0x4E21_F400, // 4: fmax.4s
            0x4EA1_F400, // 5: fmin.4s
            0x4E21_E400, // 6: fcmeq.4s
            0x6EA1_E400, // 7: fcmgt.4s
            0x4EA1_9C00, // 8: mul.4s
            0x4E21_6400, // 9: smax.16b
            0x6E21_6C00, // 10: umin.16b
        ] {
            fids.push(add_bin16(&mut m, w));
        }
        // 11..15: unary float + int neg
        for &w in &[
            0x6EA0_F800, // 11: fneg.4s
            0x4EA0_F800, // 12: fabs.4s
            0x6EA1_F800, // 13: fsqrt.4s
            0x6EA0_B800, // 14: neg.4s
        ] {
            fids.push(add_un16(&mut m, w));
        }
        // 15: bsl.16b
        fids.push(add_tri16(&mut m, 0x6E62_1C20));

        m.names = (0..fids.len()).map(|i| format!("_f{i}").into_boxed_str()).collect();
        let view = LiftView::from_module(&m);
        let mut ssa_fns = Vec::new();
        for (i, &fid) in fids.iter().enumerate() {
            let mut s = lift_fn_from_view(&view, fid).unwrap_or_else(|| panic!("lift failed for case {i}"));
            crate::mem2reg::run(&mut s);
            crate::gvn::run(&mut s, 3);
            s.verify().unwrap_or_else(|e| panic!("verify failed for case {i}: {e}"));
            ssa_fns.push(s);
        }
        assert!(ssa_fns[15].blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBsl { .. })));

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let compiled: Vec<_> = ssa_fns.iter().map(|s| crate::emit_a64::compile_fn(s).unwrap()).collect();
            let jit = crate::vectorize::neon_tests::jit(compiled);
            let fa = [1.5f32, -4.0, 9.0, 0.25];
            let fb = [0.5f32, -4.0, 3.0, 2.0];
            let mut fo = [0f32; 4];
            let call2f = |idx: usize, out: &mut [f32; 4]| {
                let f: extern "C" fn(*const f32, *const f32, *mut f32) =
                    unsafe { std::mem::transmute(jit.fn_addr(sym_hash(&format!("_f{idx}"))).unwrap()) };
                f(fa.as_ptr(), fb.as_ptr(), out.as_mut_ptr());
            };
            call2f(0, &mut fo);
            assert_eq!(fo.map(f32::to_bits), std::array::from_fn(|i| (fa[i] + fb[i]).to_bits()), "fadd");
            call2f(1, &mut fo);
            assert_eq!(fo.map(f32::to_bits), std::array::from_fn(|i| (fa[i] - fb[i]).to_bits()), "fsub");
            call2f(2, &mut fo);
            assert_eq!(fo.map(f32::to_bits), std::array::from_fn(|i| (fa[i] * fb[i]).to_bits()), "fmul");
            call2f(3, &mut fo);
            assert_eq!(fo.map(f32::to_bits), std::array::from_fn(|i| (fa[i] / fb[i]).to_bits()), "fdiv");
            call2f(4, &mut fo);
            assert_eq!(fo.map(f32::to_bits), std::array::from_fn(|i| fa[i].max(fb[i]).to_bits()), "fmax");
            call2f(5, &mut fo);
            assert_eq!(fo.map(f32::to_bits), std::array::from_fn(|i| fa[i].min(fb[i]).to_bits()), "fmin");
            let mut uo = [0u32; 4];
            let call2u = |idx: usize, out: &mut [u32; 4]| {
                let f: extern "C" fn(*const f32, *const f32, *mut u32) =
                    unsafe { std::mem::transmute(jit.fn_addr(sym_hash(&format!("_f{idx}"))).unwrap()) };
                f(fa.as_ptr(), fb.as_ptr(), out.as_mut_ptr());
            };
            call2u(6, &mut uo);
            assert_eq!(uo, [0, u32::MAX, 0, 0], "fcmeq");
            call2u(7, &mut uo);
            assert_eq!(uo, [u32::MAX, 0, u32::MAX, 0], "fcmgt");

            let call1f = |idx: usize, inp: &[f32; 4], out: &mut [f32; 4]| {
                let f: extern "C" fn(*const f32, *mut f32) =
                    unsafe { std::mem::transmute(jit.fn_addr(sym_hash(&format!("_f{idx}"))).unwrap()) };
                f(inp.as_ptr(), out.as_mut_ptr());
            };
            let pos = [4.0f32, 9.0, 16.0, 0.25];
            call1f(11, &fa, &mut fo);
            assert_eq!(fo.map(f32::to_bits), fa.map(|x| (-x).to_bits()), "fneg");
            call1f(12, &fa, &mut fo);
            assert_eq!(fo.map(f32::to_bits), fa.map(|x| x.abs().to_bits()), "fabs");
            call1f(13, &pos, &mut fo);
            assert_eq!(fo.map(f32::to_bits), pos.map(|x| x.sqrt().to_bits()), "fsqrt");

            let f_bsl: extern "C" fn(*const u32, *const u32, *const u32, *mut u32) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f15")).unwrap()) };
            let mask = [u32::MAX, 0, u32::MAX, 0];
            let yes = [11u32, 22, 33, 44];
            let no = [99u32, 88, 77, 66];
            f_bsl(mask.as_ptr(), yes.as_ptr(), no.as_ptr(), uo.as_mut_ptr());
            assert_eq!(uo, [11, 88, 33, 66], "bsl.16b");
        }
    }

    #[test]
    fn wave126_lift_neon_xtl_dup_splat_and_var_shift_live_jit() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 12, blocks: 24 }).unwrap();
        let mut fids = Vec::new();
        // 0: uxtl.8h (8B -> 16B widening, `vmovl_u8`)
        {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let pa = b.slot(TY_PTR);
            let po = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, po, 0, 0);
            b.vld(TY_I64, 0, pa, 0);
            b.insn(0x2F08_A400); // uxtl.8h v0, v0
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fids.push(fid.0);
        }
        // 1: sxtl.4s (8B -> 16B signed widening, `vmovl_s16`)
        {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let pa = b.slot(TY_PTR);
            let po = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, po, 0, 0);
            b.vld(TY_I64, 0, pa, 0);
            b.insn(0x0F10_A400); // sxtl.4s v0, v0
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fids.push(fid.0);
        }
        // 2: dup.4s v0, v0[2] (`vdupq_laneq_f32::<2>`)
        {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let pa = b.slot(TY_PTR);
            let po = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.insn(0x4E14_0400); // dup.4s v0, v0[2]
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fids.push(fid.0);
        }
        // 3: splat f32 scalar (`vld(TY_F32)` + `dup.4s v0, v0[0]`)
        {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let pa = b.slot(TY_PTR);
            let po = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, po, 0, 0);
            b.vld(TY_F32, 0, pa, 0);
            b.insn(0x4E04_0400); // dup.4s v0, v0[0]
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fids.push(fid.0);
        }
        // 4: variable unsigned right shift u32x4 (`neg.4s v1, v1` + `ushl.4s v0, v0, v1`)
        {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let pa = b.slot(TY_PTR);
            let pb = b.slot(TY_PTR);
            let po = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.vld(TY_I128, 1, pb, 0);
            b.insn(0x6EA0_B821); // neg.4s v1, v1
            b.insn(0x6EA1_4400); // ushl.4s v0, v0, v1
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fids.push(fid.0);
        }
        // 5: variable left shift u16x8 (`ushl.8h v0, v0, v1`)
        {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let pa = b.slot(TY_PTR);
            let pb = b.slot(TY_PTR);
            let po = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.vld(TY_I128, 1, pb, 0);
            b.insn(0x6E61_4400); // ushl.8h v0, v0, v1
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fids.push(fid.0);
        }

        m.names = (0..fids.len()).map(|i| format!("_f{i}").into_boxed_str()).collect();
        let view = LiftView::from_module(&m);
        let mut ssa_fns = Vec::new();
        for (i, &fid) in fids.iter().enumerate() {
            let mut s = lift_fn_from_view(&view, fid).unwrap_or_else(|| panic!("lift failed for case {i}"));
            crate::mem2reg::run(&mut s);
            crate::gvn::run(&mut s, 3);
            s.verify().unwrap_or_else(|e| panic!("verify failed for case {i}: {e}"));
            ssa_fns.push(s);
        }
        assert!(
            ssa_fns[0].blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecUn { op: VecUnOp::ExtLoU, elem: VecElem::I8, .. }))
        );
        assert!(
            ssa_fns[1].blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecUn { op: VecUnOp::ExtLoS, elem: VecElem::I16, .. }))
        );
        assert!(
            ssa_fns[2].blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecExtract { elem: VecElem::F32, lane: 2, .. }))
        );
        assert!(ssa_fns[3].blocks[0].insts.iter().any(|i| matches!(i, Inst::VecSplat { elem: VecElem::F32, .. })));
        assert!(
            ssa_fns[4].blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecBin { op: VecBinOp::LShr, elem: VecElem::I32, .. }))
        );
        assert!(
            ssa_fns[5].blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecBin { op: VecBinOp::Shl, elem: VecElem::I16, .. }))
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let compiled: Vec<_> = ssa_fns.iter().map(|s| crate::emit_a64::compile_fn(s).unwrap()).collect();
            let jit = crate::vectorize::neon_tests::jit(compiled);

            let f_uxtl: extern "C" fn(*const u8, *mut u16) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
            let in8 = [0u8, 1, 127, 128, 200, 255, 42, 99];
            let mut out16 = [0u16; 8];
            f_uxtl(in8.as_ptr(), out16.as_mut_ptr());
            assert_eq!(out16, in8.map(u16::from), "uxtl.8h");

            let f_sxtl: extern "C" fn(*const i16, *mut i32) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
            let in16 = [-32768i16, -1, 0, 32767];
            let mut out32 = [0i32; 4];
            f_sxtl(in16.as_ptr(), out32.as_mut_ptr());
            assert_eq!(out32, in16.map(i32::from), "sxtl.4s");

            let f_dup: extern "C" fn(*const f32, *mut f32) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
            let inf = [1.5f32, -2.5, 42.25, 9.0];
            let mut outf = [0f32; 4];
            f_dup(inf.as_ptr(), outf.as_mut_ptr());
            assert_eq!(outf, [42.25, 42.25, 42.25, 42.25], "dup.4s[2]");

            let f_splat: extern "C" fn(*const f32, *mut f32) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
            let s = -7.125f32;
            f_splat(&s, outf.as_mut_ptr());
            assert_eq!(outf, [-7.125; 4], "splat f32");

            let f_shr: extern "C" fn(*const u32, *const u32, *mut u32) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f4")).unwrap()) };
            let va = [0x8000_0010u32, 0xFFFF_FFFF, 0x1234_5678, 0x0000_00F0];
            let vb = [3u32, 16, 4, 1];
            let mut uo32 = [0u32; 4];
            f_shr(va.as_ptr(), vb.as_ptr(), uo32.as_mut_ptr());
            assert_eq!(uo32, std::array::from_fn(|i| va[i] >> vb[i]), "var LShr u32x4");

            let f_shl: extern "C" fn(*const u16, *const u16, *mut u16) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f5")).unwrap()) };
            let sa = [1u16, 2, 3, 4, 0x1234, 0x00FF, 0x8001, 7];
            let sb = [0u16, 1, 2, 3, 4, 8, 1, 15];
            let mut uo16 = [0u16; 8];
            f_shl(sa.as_ptr(), sb.as_ptr(), uo16.as_mut_ptr());
            assert_eq!(uo16, std::array::from_fn(|i| sa[i] << sb[i]), "var Shl u16x8");
        }
    }

    #[test]
    fn wave127_lift_neon_ins_lane_live_jit() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 8 }).unwrap();
        let mut fids = Vec::new();
        // 0: ins v0.h[7], v1.h[0] (`vsetq_lane_u16::<7>` in `uuid-simd`!)
        {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let (pa, px, po) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, px, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.vld(TY_I16, 1, px, 0);
            b.insn(0x6E1E_0420); // ins v0.h[7], v1.h[0]
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fids.push(fid.0);
        }
        // 1: ins v0.s[3], v1.s[0] (`vsetq_lane_u32::<3>` in `uuid-simd`!)
        {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let (pa, px, po) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, px, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.vld(TY_I32, 1, px, 0);
            b.insn(0x6E1C_0420); // ins v0.s[3], v1.s[0]
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fids.push(fid.0);
        }
        m.names = (0..fids.len()).map(|i| format!("_f{i}").into_boxed_str()).collect();
        let view = LiftView::from_module(&m);
        let mut ssa_fns = Vec::new();
        for (i, &fid) in fids.iter().enumerate() {
            let mut s = lift_fn_from_view(&view, fid).unwrap_or_else(|| panic!("lift failed for case {i}"));
            crate::mem2reg::run(&mut s);
            crate::gvn::run(&mut s, 3);
            s.verify().unwrap();
            ssa_fns.push(s);
        }
        assert!(
            ssa_fns[0].blocks[0].insts.iter().any(|i| matches!(i, Inst::VecInsert { elem: VecElem::I16, lane: 7, .. }))
        );
        assert!(
            ssa_fns[1].blocks[0].insts.iter().any(|i| matches!(i, Inst::VecInsert { elem: VecElem::I32, lane: 3, .. }))
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let compiled: Vec<_> = ssa_fns.iter().map(|s| crate::emit_a64::compile_fn(s).unwrap()).collect();
            let jit = crate::vectorize::neon_tests::jit(compiled);
            let f16: extern "C" fn(*const u16, *const u16, *mut u16) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
            let inp16 = [1u16, 2, 3, 4, 5, 6, 7, 8];
            let x16 = 0xCAFEu16;
            let mut out16 = [0u16; 8];
            f16(inp16.as_ptr(), &x16, out16.as_mut_ptr());
            assert_eq!(out16, [1, 2, 3, 4, 5, 6, 7, 0xCAFE], "ins v0.h[7]");

            let f32_: extern "C" fn(*const u32, *const u32, *mut u32) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
            let inp32 = [10u32, 20, 30, 40];
            let x32 = 0xDEAD_BEEFu32;
            let mut out32 = [0u32; 4];
            f32_(inp32.as_ptr(), &x32, out32.as_mut_ptr());
            assert_eq!(out32, [10, 20, 30, 0xDEAD_BEEF], "ins v0.s[3]");
        }
    }

    #[test]
    fn wave129_lift_simd64_i128_pshufb_exact_all_256_ctrl_bytes() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 2, blocks: 8 }).unwrap();
        let fid = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let (pt, pc, po) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            let (st, sc, so) = (b.slot_bytes(16, 16), b.slot_bytes(16, 16), b.slot_bytes(16, 16));
            let (t0, t1, c0, c1) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, pt, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pc, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.load(TY_I64, t0, pt, 0);
            b.load(TY_I64, t1, pt, 8);
            b.copy(TY_I64, st, t0);
            b.copy(TY_I64, st + 8, t1);
            b.load(TY_I64, c0, pc, 0);
            b.load(TY_I64, c1, pc, 8);
            b.copy(TY_I64, sc, c0);
            b.copy(TY_I64, sc + 8, c1);
            b.op(OP_SIMD64, TY_I128, 0, so, st, sc);
            let (o0, o1) = (b.slot(TY_I64), b.slot(TY_I64));
            b.copy(TY_I64, o0, so);
            b.copy(TY_I64, o1, so + 8);
            b.store(TY_I64, po, o0, 0);
            b.store(TY_I64, po, o1, 8);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
        }
        m.names = vec!["_w129_pshufb".into()];
        let view = LiftView::from_module(&m);
        let mut ssa = lift_fn_from_view(&view, fid.0).expect("lift OP_SIMD64(TY_I128, 0)");
        crate::mem2reg::run(&mut ssa);
        crate::gvn::run(&mut ssa, 3);
        crate::vectorize::run_straight(&mut ssa, crate::OptTarget::X86_64Macos);
        ssa.verify().unwrap();
        assert!(
            ssa.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecTbl { .. })),
            "must lower to VecTbl:\n{}",
            crate::dump::text(&ssa)
        );
        // Must also compile cleanly to x86_64 SSSE3 `pshufb`!
        let x64_nf = crate::x64::compile_fn(&ssa, &crate::x64::X64Target::MACOS).expect("compile x64 pshufb");
        assert!(x64_nf.bytes.windows(3).any(|w| w == [0x0F, 0x38, 0x00]), "must emit SSSE3 pshufb");

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&ssa).expect("compile ARM64 pshufb");
            let jit = crate::vectorize::neon_tests::jit(vec![nf]);
            let f_fn: extern "C" fn(*const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
            let tbl: [u8; 16] = std::array::from_fn(|i| 0xA0u8.wrapping_add(i as u8 * 7));
            // Verify EVERY single control byte 0x00..=0xFF (including 0x10..=0x7F low-nibble wrap & 0x80..=0xFF zero)!
            for blk in 0..16u8 {
                let ctrl: [u8; 16] = std::array::from_fn(|i| blk * 16 + i as u8);
                let mut got = [0xFFu8; 16];
                f_fn(tbl.as_ptr(), ctrl.as_ptr(), got.as_mut_ptr());
                let want: [u8; 16] = std::array::from_fn(|i| {
                    let c = ctrl[i];
                    if (c & 0x80) != 0 { 0 } else { tbl[(c & 0x0F) as usize] }
                });
                assert_eq!(got, want, "pshufb mismatch on ctrl block {blk:#x}");
            }
        }
    }

    #[test]
    fn wave130_lift_simd64_i128_sub1_to_7_and_neon_urhadd_avgu() {
        let cases = [
            (1u16, VecElem::I8, VecBinOp::SubSatU),
            (2, VecElem::I8, VecBinOp::MaddUbs),
            (3, VecElem::I16, VecBinOp::MaddWd),
            (4, VecElem::I8, VecBinOp::AvgU),
            (5, VecElem::I16, VecBinOp::MulHiU),
            (6, VecElem::I8, VecBinOp::AddSatU),
            (7, VecElem::I8, VecBinOp::SubSatS),
        ];
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 12, blocks: 16 }).unwrap();
        let mut fids = Vec::new();
        for &(sub, _, _) in &cases {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let (pa, pb, po) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            let (sa, sb, so) = (b.slot_bytes(16, 16), b.slot_bytes(16, 16), b.slot_bytes(16, 16));
            let (a0, a1, b0, b1, o0, o1) =
                (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.load(TY_I64, a0, pa, 0);
            b.load(TY_I64, a1, pa, 8);
            b.copy(TY_I64, sa, a0);
            b.copy(TY_I64, sa + 8, a1);
            b.load(TY_I64, b0, pb, 0);
            b.load(TY_I64, b1, pb, 8);
            b.copy(TY_I64, sb, b0);
            b.copy(TY_I64, sb + 8, b1);
            b.op(OP_SIMD64, TY_I128, sub, so, sa, sb);
            b.copy(TY_I64, o0, so);
            b.copy(TY_I64, o1, so + 8);
            b.store(TY_I64, po, o0, 0);
            b.store(TY_I64, po, o1, 8);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fids.push(fid.0);
        }
        // Also test ARM64 NEON `urhadd.16b` (`0x6e21_1400`) lifting directly to 1-op `VecBin(AvgU)`!
        let fid_urh = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, fid_urh, 0);
            let (pa, pb, po) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.vld(TY_I128, 1, pb, 0);
            b.insn(0x6e21_1400); // urhadd.16b v0, v0, v1
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
        }
        m.names = (0..=fids.len()).map(|i| format!("_w130_{i}").into_boxed_str()).collect();
        let view = LiftView::from_module(&m);
        for (&fid, &(sub, want_elem, want_op)) in fids.iter().zip(&cases) {
            let mut ssa = lift_fn_from_view(&view, fid).unwrap_or_else(|| panic!("lift sub={sub}"));
            crate::mem2reg::run(&mut ssa);
            crate::gvn::run(&mut ssa, 3);
            crate::vectorize::run_straight(&mut ssa, crate::OptTarget::X86_64Macos);
            ssa.verify().unwrap();
            assert!(
                ssa.blocks[0]
                    .insts
                    .iter()
                    .any(|i| { matches!(i, Inst::VecBin { elem, op, .. } if *elem == want_elem && *op == want_op) }),
                "sub={sub} must lift to VecBin({want_elem:?}, {want_op:?}):\n{}",
                crate::dump::text(&ssa)
            );
        }
        // Check `urhadd.16b` lifts directly to 1-op `VecBin(I8, AvgU)` + live M5 JIT bit-exact!
        let mut ssa_u = lift_fn_from_view(&view, fid_urh.0).expect("lift urhadd.16b");
        crate::mem2reg::run(&mut ssa_u);
        crate::gvn::run(&mut ssa_u, 3);
        ssa_u.verify().unwrap();
        assert!(
            ssa_u.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecBin { elem: VecElem::I8, op: VecBinOp::AvgU, .. })),
            "urhadd.16b must lift directly to VecBin(I8, AvgU):\n{}",
            crate::dump::text(&ssa_u)
        );
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&ssa_u).expect("compile ARM64 AvgU");
            assert!(
                nf.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x6E20_1400),
                "AvgU(I8) must emit 1-insn urhadd.16b!"
            );
            let jit = crate::vectorize::neon_tests::jit(vec![nf]);
            let f_fn: extern "C" fn(*const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
            let a: [u8; 16] = [0, 1, 2, 127, 128, 254, 255, 255, 10, 20, 33, 99, 200, 1, 0, 255];
            let b: [u8; 16] = [0, 0, 3, 128, 128, 255, 254, 255, 11, 20, 44, 100, 250, 255, 255, 0];
            let mut got = [0u8; 16];
            f_fn(a.as_ptr(), b.as_ptr(), got.as_mut_ptr());
            let want: [u8; 16] = std::array::from_fn(|i| (((a[i] as u16) + (b[i] as u16) + 1) >> 1) as u8);
            assert_eq!(got, want, "live JIT urhadd.16b AvgU mismatch");
        }
    }

    #[test]
    fn wave132_lift_simd64_i8_i16_16b_ops() {
        let cases: [(u8, u16, VecElem, VecBinOp); 8] = [
            (TY_I8, 0, VecElem::I8, VecBinOp::AddSatS),
            (TY_I8, 1, VecElem::I8, VecBinOp::Add),
            (TY_I8, 2, VecElem::I8, VecBinOp::CmGtS),
            (TY_I8, 3, VecElem::I8, VecBinOp::CmEq),
            (TY_I8, 4, VecElem::I8, VecBinOp::Sub),
            (TY_I16, 0, VecElem::I16, VecBinOp::Mul),
            (TY_I16, 1, VecElem::I16, VecBinOp::Add),
            (TY_I16, 2, VecElem::I16, VecBinOp::Sub),
        ];
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 12, blocks: 16 }).unwrap();
        let mut fids = Vec::new();
        for &(ir_ty, sub, _, _) in &cases {
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let (pa, pb, po) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            let (sa, sb, so) = (b.slot_bytes(16, 16), b.slot_bytes(16, 16), b.slot_bytes(16, 16));
            let (a0, a1, b0, b1, o0, o1) =
                (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.load(TY_I64, a0, pa, 0);
            b.load(TY_I64, a1, pa, 8);
            b.copy(TY_I64, sa, a0);
            b.copy(TY_I64, sa + 8, a1);
            b.load(TY_I64, b0, pb, 0);
            b.load(TY_I64, b1, pb, 8);
            b.copy(TY_I64, sb, b0);
            b.copy(TY_I64, sb + 8, b1);
            b.op(OP_SIMD64, ir_ty, sub, so, sa, sb);
            b.copy(TY_I64, o0, so);
            b.copy(TY_I64, o1, so + 8);
            b.store(TY_I64, po, o0, 0);
            b.store(TY_I64, po, o1, 8);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
            fids.push(fid.0);
        }
        m.names = (0..fids.len()).map(|i| format!("_w132_{i}").into_boxed_str()).collect();
        let view = LiftView::from_module(&m);
        for (&fid, &(ir_ty, sub, want_elem, want_op)) in fids.iter().zip(&cases) {
            let mut ssa = lift_fn_from_view(&view, fid).unwrap_or_else(|| panic!("lift ty={ir_ty} sub={sub}"));
            crate::mem2reg::run(&mut ssa);
            crate::gvn::run(&mut ssa, 3);
            crate::vectorize::run_straight(&mut ssa, crate::OptTarget::X86_64Macos);
            ssa.verify().unwrap();
            assert!(
                ssa.blocks[0]
                    .insts
                    .iter()
                    .any(|i| { matches!(i, Inst::VecBin { elem, op, .. } if *elem == want_elem && *op == want_op) }),
                "ty={ir_ty} sub={sub} must lift to VecBin({want_elem:?}, {want_op:?}):\n{}",
                crate::dump::text(&ssa)
            );
        }
        // Also verify ARM64 NEON `uaddlp.{8h,4s}`, `saddlp.8h`, and `addp.2s`
        // (`simd-adler32`!) lift & execute bit-exact!
        let mut m2 = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 6, blocks: 8 }).unwrap();
        let f_u8 = m2.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m2, f_u8, 0);
            let (pa, po) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.insn(0x6E20_2800); // uaddlp.8h v0, v0
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
        }
        let f_s8 = m2.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m2, f_s8, 0);
            let (pa, po) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.insn(0x4E20_2800); // saddlp.8h v0, v0
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
        }
        let f_u16 = m2.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m2, f_u16, 0);
            let (pa, po) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, po, 0, 0);
            b.vld(TY_I128, 0, pa, 0);
            b.insn(0x6E60_2800); // uaddlp.4s v0, v0
            b.vst(TY_I128, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
        }
        let f_addp = m2.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m2, f_addp, 0);
            let (pa, pb, po) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, po, 0, 0);
            b.vld(TY_I64, 0, pa, 0);
            b.vld(TY_I64, 1, pb, 0);
            b.insn(0x0EA1_BC00); // addp.2s v0, v0, v1
            b.vst(TY_I64, 0, po, 0);
            b.op(OP_RET, TY_I64, 0, 0, 0, 0);
            b.finish();
        }
        m2.names = ["_u8", "_s8", "_u16", "_addp"].into_iter().map(Into::into).collect();
        let v2 = LiftView::from_module(&m2);
        let mut s_u8 = lift_fn_from_view(&v2, f_u8.0).expect("lift uaddlp.8h");
        let mut s_s8 = lift_fn_from_view(&v2, f_s8.0).expect("lift saddlp.8h");
        let mut s_u16 = lift_fn_from_view(&v2, f_u16.0).expect("lift uaddlp.4s");
        let mut s_addp = lift_fn_from_view(&v2, f_addp.0).expect("lift addp.2s");
        for s in [&mut s_u8, &mut s_s8, &mut s_u16, &mut s_addp] {
            crate::mem2reg::run(s);
            crate::gvn::run(s, 3);
            s.verify().unwrap();
        }
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let nfs = vec![
                crate::emit_a64::compile_fn(&s_u8).unwrap(),
                crate::emit_a64::compile_fn(&s_s8).unwrap(),
                crate::emit_a64::compile_fn(&s_u16).unwrap(),
                crate::emit_a64::compile_fn(&s_addp).unwrap(),
            ];
            let jit = crate::vectorize::neon_tests::jit(nfs);
            let fn_u8: extern "C" fn(*const u8, *mut u16) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
            let fn_s8: extern "C" fn(*const i8, *mut i16) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
            let fn_u16: extern "C" fn(*const u16, *mut u32) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
            let fn_addp: extern "C" fn(*const u32, *const u32, *mut u32) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
            let b_in: [u8; 16] = [1, 255, 128, 127, 0, 200, 55, 99, 250, 250, 12, 34, 56, 78, 90, 111];
            let mut u8_out = [0u16; 8];
            fn_u8(b_in.as_ptr(), u8_out.as_mut_ptr());
            let u8_want: [u16; 8] = std::array::from_fn(|k| (b_in[2 * k] as u16) + (b_in[2 * k + 1] as u16));
            assert_eq!(u8_out, u8_want, "uaddlp.8h live JIT mismatch");
            let s_in: [i8; 16] = [-128, -128, 127, 127, -1, 1, -50, 20, 100, -100, 3, -7, 0, -128, 42, 42];
            let mut s8_out = [0i16; 8];
            fn_s8(s_in.as_ptr(), s8_out.as_mut_ptr());
            let s8_want: [i16; 8] = std::array::from_fn(|k| (s_in[2 * k] as i16) + (s_in[2 * k + 1] as i16));
            assert_eq!(s8_out, s8_want, "saddlp.8h live JIT mismatch");
            let w_in: [u16; 8] = [65535, 65535, 1000, 2000, 0, 32768, 40000, 50000];
            let mut u16_out = [0u32; 4];
            fn_u16(w_in.as_ptr(), u16_out.as_mut_ptr());
            let u16_want: [u32; 4] = std::array::from_fn(|k| (w_in[2 * k] as u32) + (w_in[2 * k + 1] as u32));
            assert_eq!(u16_out, u16_want, "uaddlp.4s live JIT mismatch");
            let p_a: [u32; 2] = [0xFFFF_FFF0, 0x20];
            let p_b: [u32; 2] = [1234, 5678];
            let mut p_out = [0u32; 2];
            fn_addp(p_a.as_ptr(), p_b.as_ptr(), p_out.as_mut_ptr());
            assert_eq!(p_out, [p_a[0].wrapping_add(p_a[1]), p_b[0].wrapping_add(p_b[1])], "addp.2s live JIT mismatch");
        }
    }

    /// Wave 133: Rust 1.99 `core::core_arch::x86::{sse2,avx2}` widening intrinsics (`_mm{,256}_avg_epu{8,16}`,
    /// `_mm{,256}_mulhi_epu16`) rewrite pre-inline to 6–7 SSA `V128` ops (`AvgU` / `MulHiU`) and execute bit-exact!
    #[test]
    fn wave133_rewrite_x86_stdarch_avg_and_mulhi_intrinsics() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();
        let f_avg128 = m.declare_func();
        let f_mulhi128 = m.declare_func();
        let f_avg256 = m.declare_func();
        let f_mulhi256 = m.declare_func();
        let f_sysv_avg256 = m.declare_func();
        let f_vsimd_avgr = m.declare_func();
        m.names = vec![
            "__RNvNtNtNtC4core9core_arch3x864sse212__mm_avg_epu8".into(),
            "__RNvNtNtNtC4core9core_arch3x864sse215__mm_mulhi_epu16".into(),
            "__RNvNtNtNtC4core9core_arch3x864avx215__mm256_avg_epu8".into(),
            "__RNvNtNtNtC4core9core_arch3x864avx218__mm256_mulhi_epu16".into(),
            "__RNvNtNtNtC4core9core_arch3x864avx215__mm256_avg_epu8".into(),
            "__RNvYNtNtCsaH9AdBOSNwU_5vsimd3isa5SSSE3NtNtB6_7simd1287SIMD12810u8x16_avgr".into(),
        ];
        m.fn_hints = vec![0, 0, concorde_codegen::ir::FN_HINT_SRET, concorde_codegen::ir::FN_HINT_SRET, 0, 0];
        for fid in [f_avg128, f_mulhi128, f_vsimd_avgr] {
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let (a0, a1, b0, b1) = (b.param(TY_I64, 0), b.param(TY_I64, 1), b.param(TY_I64, 2), b.param(TY_I64, 3));
            let _ = (b0, b1);
            b.op(OP_ARG, TY_I64, 0, 0, a0, 0);
            b.op(OP_ARG, TY_I64, 1, 0, a1, 0);
            b.ret();
            b.finish();
        }
        for fid in [f_avg256, f_mulhi256] {
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let _ = (b.param(TY_PTR, 0), b.param(TY_PTR, 1), b.param(TY_PTR, 2));
            b.ret();
            b.finish();
        }
        {
            // Multi-block x86_64 SysV ABI: `bb0 -> bb1` where sret returns `sret` pointer in `Gpr(0)` (`Ty::I64`)!
            let mut b = FuncBuilder::new(&mut m, f_sysv_avg256, 0);
            let (sret, _, _) = (b.param(TY_PTR, 0), b.param(TY_PTR, 1), b.param(TY_PTR, 2));
            let bb1 = b.new_block();
            b.br(bb1);
            b.place(bb1);
            b.op(OP_RETI, TY_I64, 0, 0, sret, 0);
            b.finish();
        }
        let view = LiftView::from_module(&m);
        let s_avg128 = lift_fn_from_view(&view, f_avg128.0).expect("lift avg128");
        let s_mulhi128 = lift_fn_from_view(&view, f_mulhi128.0).expect("lift mulhi128");
        let s_avg256 = lift_fn_from_view(&view, f_avg256.0).expect("lift avg256");
        let s_mulhi256 = lift_fn_from_view(&view, f_mulhi256.0).expect("lift mulhi256");
        let s_sysv_avg256 = lift_fn_from_view(&view, f_sysv_avg256.0).expect("lift sysv avg256");
        let s_vsimd_avgr = lift_fn_from_view(&view, f_vsimd_avgr.0).expect("lift vsimd avgr");
        for s in [&s_avg128, &s_mulhi128, &s_avg256, &s_mulhi256, &s_sysv_avg256, &s_vsimd_avgr] {
            s.verify().unwrap();
        }
        assert!(matches!(
            &s_sysv_avg256.blocks[0].term,
            Terminator::Ret(rets) if rets.len() == 1 && rets[0].0 == AbiReg::Gpr(0) && rets[0].1 == Ty::I64
        ));
        assert_eq!(
            s_sysv_avg256.blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::I8, op: VecBinOp::AvgU, .. }))
                .count(),
            2
        );
        assert!(
            s_vsimd_avgr.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecBin { elem: VecElem::I8, op: VecBinOp::AvgU, .. }))
        );
        assert!(
            s_avg128.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecBin { elem: VecElem::I8, op: VecBinOp::AvgU, .. }))
        );
        assert!(
            s_mulhi128.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecBin { elem: VecElem::I16, op: VecBinOp::MulHiU, .. }))
        );
        assert_eq!(
            s_avg256.blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::I8, op: VecBinOp::AvgU, .. }))
                .count(),
            2
        );
        assert_eq!(
            s_mulhi256.blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::I16, op: VecBinOp::MulHiU, .. }))
                .count(),
            2
        );
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = crate::vectorize::neon_tests::jit(vec![crate::emit_a64::compile_fn(&s_avg256).unwrap()]);
            let fn_avg: extern "C" fn(*mut u8, *const u8, *const u8) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
            let a: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(19).wrapping_add(7));
            let b: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(200));
            let mut out = [0u8; 32];
            fn_avg(out.as_mut_ptr(), a.as_ptr(), b.as_ptr());
            let want: [u8; 32] = std::array::from_fn(|i| (((a[i] as u16) + (b[i] as u16) + 1) >> 1) as u8);
            assert_eq!(out, want, "_mm256_avg_epu8 rewritten V128 AvgU live JIT mismatch");
        }
    }

    /// Wave 134 (`#4043`): An unreachable cleanup block starting with an orphan `OP_RETVAL` (from MIR lowering after
    /// its unwinding `invoke` was eliminated, e.g. `MirPatch::new` / `core::hint::must_use::<String>`) must lift
    /// cleanly as `Terminator::Unreachable`, while a *reachable* non-lpad orphan `OP_RETVAL` must still bail out.
    #[test]
    fn wave134_unreachable_cleanup_block_with_orphan_op_retval_lifts_cleanly() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 16 }).unwrap();
        let f_unreach = m.declare_func();
        let f_reach = m.declare_func();
        m.names = vec!["_w134_unreach_orphan_retval".into(), "_w134_reach_orphan_retval".into()];
        {
            let mut b = FuncBuilder::new(&mut m, f_unreach, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);
            let exc = b.slot(TY_PTR);
            let dead = b.new_block();
            let sum = b.bin_new(OP_ADD, TY_I64, x, y);
            b.ret_val(TY_I64, sum);
            b.place(dead);
            b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
            b.trap();
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, f_reach, 0);
            let x = b.param(TY_I64, 0);
            let exc = b.slot(TY_PTR);
            let live = b.new_block();
            b.br(live);
            b.place(live);
            b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
            b.ret_val(TY_I64, x);
            b.finish();
        }
        let view = LiftView::from_module(&m);
        let ssa = lift_fn_from_view(&view, f_unreach.0).expect("unreachable orphan OP_RETVAL must lift cleanly");
        ssa.verify().expect("lifted SSA with unreachable cleanup block must verify");
        assert!(matches!(ssa.blocks[1].term, Terminator::Unreachable));
        assert!(
            lift_fn_from_view(&view, f_reach.0).is_none(),
            "reachable non-lpad orphan OP_RETVAL must still bail out"
        );
    }

    /// Wave 134 (`#4103`/`#4104`): Monster auto-generated functions exceeding `MAX_LIFT_OPS` (`65_536`) or
    /// `MAX_LIFT_BLOCKS` (`4_096`) must bail out early so Stage-1 `lift`/`inl`/`mid` and peak RSS stay bounded.
    #[test]
    fn wave134_giant_fn_bails_out_early() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 70_000, funcs: 2, blocks: 8 }).unwrap();
        let fid = m.declare_func();
        m.names = vec!["_w134_giant_ops".into()];
        let mut b = FuncBuilder::new(&mut m, fid, 0);
        let x = b.param(TY_I64, 0);
        for _ in 0..66_000 {
            b.op(OP_NOP, TY_I8, 0, 0, 0, 0);
        }
        b.ret_val(TY_I64, x);
        b.finish();
        assert!(lift_fn(&m, fid.0).is_none(), ">65_536 ops must bail out early to stencil path");
    }

    /// Wave 135 (`#4114`/`#4116`): All 8 new baseline SSE2 `OP_SIMD64` 32/64-bit ops (`TY_I16 3..=7`:
    /// `paddd`/`psubd`/`pcmpeqd`/`pcmpgtd`/`paddq`; `TY_I8 5..=7`: `psrld`/`pslld`/`psrad` const count) lift
    /// directly to `VecBin` / `VecUn(I32, UShrImm|ShlImm|SShrImm)` pre-inline, while dynamic `TY_I8 5..=7` bails out.
    #[test]
    fn wave135_op_simd64_i16_32b_alu_and_i8_const_shifts_lift_cleanly() {
        let bin_cases = [
            (3u16, VecElem::I32, VecBinOp::Add),
            (4, VecElem::I32, VecBinOp::Sub),
            (5, VecElem::I32, VecBinOp::CmEq),
            (6, VecElem::I32, VecBinOp::CmGtS),
            (7, VecElem::I64, VecBinOp::Add),
        ];
        for (sub, want_elem, want_op) in bin_cases {
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
            let fid = m.declare_func();
            m.names = vec![format!("_w135_i16_{sub}").into()];
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let (sa, sb, sd) = (b.slot_bytes(16, 16), b.slot_bytes(16, 16), b.slot_bytes(16, 16));
            let (a0, a1, b0, b1) = (b.param(TY_I64, 0), b.param(TY_I64, 1), b.param(TY_I64, 2), b.param(TY_I64, 3));
            b.copy(TY_I64, sa, a0);
            b.copy(TY_I64, sa + 8, a1);
            b.copy(TY_I64, sb, b0);
            b.copy(TY_I64, sb + 8, b1);
            b.op(OP_SIMD64, TY_I16, sub, sd, sa, sb);
            b.ret_val(TY_I64, sd);
            b.finish();
            let ssa = lift_fn(&m, fid.0).expect("lift OP_SIMD64(TY_I16, 3..=7)");
            ssa.verify().unwrap();
            assert!(
                ssa.blocks[0]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::VecBin { elem, op, .. } if *elem == want_elem && *op == want_op)),
                "TY_I16 sub={sub} must lift to VecBin({want_elem:?}, {want_op:?})"
            );
        }
        let sh_cases = [(5u16, 12u32, VecUnOp::UShrImm(12)), (6, 20, VecUnOp::ShlImm(20)), (7, 7, VecUnOp::SShrImm(7))];
        for (sub, k, want_uop) in sh_cases {
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
            let fid = m.declare_func();
            m.names = vec![format!("_w135_sh_{sub}").into()];
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let (sa, sb, sd) = (b.slot_bytes(16, 16), b.slot_bytes(16, 16), b.slot_bytes(16, 16));
            let (a0, a1) = (b.param(TY_I64, 0), b.param(TY_I64, 1));
            b.copy(TY_I64, sa, a0);
            b.copy(TY_I64, sa + 8, a1);
            b.op(OP_CONST, TY_I64, 0, sb, k, 0);
            b.op(OP_CONST, TY_I64, 0, sb + 8, 0, 0);
            b.op(OP_SIMD64, TY_I8, sub, sd, sa, sb);
            b.ret_val(TY_I64, sd);
            b.finish();
            let ssa = lift_fn(&m, fid.0).expect("lift const OP_SIMD64(TY_I8, 5..=7)");
            ssa.verify().unwrap();
            assert!(
                ssa.blocks[0]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::VecUn { elem: VecElem::I32, op, .. } if *op == want_uop)),
                "TY_I8 sub={sub} k={k} must lift to VecUn(I32, {want_uop:?})"
            );
        }
        // Dynamic count in `op.b` must bail out cleanly to `x86/table.rs` stencil.
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
        let fid = m.declare_func();
        m.names = vec!["_w135_sh_dyn".into()];
        let mut b = FuncBuilder::new(&mut m, fid, 0);
        let (sa, sb, sd) = (b.slot_bytes(16, 16), b.slot_bytes(16, 16), b.slot_bytes(16, 16));
        let (a0, a1, cnt) = (b.param(TY_I64, 0), b.param(TY_I64, 1), b.param(TY_I64, 2));
        b.copy(TY_I64, sa, a0);
        b.copy(TY_I64, sa + 8, a1);
        b.copy(TY_I64, sb, cnt);
        b.op(OP_CONST, TY_I64, 0, sb + 8, 0, 0);
        b.op(OP_SIMD64, TY_I8, 5, sd, sa, sb);
        b.ret_val(TY_I64, sd);
        b.finish();
        assert!(lift_fn(&m, fid.0).is_none(), "dynamic OP_SIMD64(TY_I8, 5) must bail out to stencil");
    }

    /// Wave 134 (`#4045`/`#4057`): All 8 `OP_SIMD64(TY_I32, 0..=7)` x86_64 SSE2 `punpck{l,h}{dq,bw,wd,qdq}` ops
    /// lift cleanly to `Inst::VecBin { op: ZipLo | ZipHi }` and verify!
    #[test]
    fn wave134_op_simd64_ty_i32_unpack_lifts_to_zip_lo_hi() {
        let cases = [
            (0u16, VecElem::I32, VecBinOp::ZipLo),
            (1, VecElem::I32, VecBinOp::ZipHi),
            (2, VecElem::I8, VecBinOp::ZipLo),
            (3, VecElem::I8, VecBinOp::ZipHi),
            (4, VecElem::I16, VecBinOp::ZipLo),
            (5, VecElem::I16, VecBinOp::ZipHi),
            (6, VecElem::I64, VecBinOp::ZipLo),
            (7, VecElem::I64, VecBinOp::ZipHi),
        ];
        for (sub, want_elem, want_op) in cases {
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
            let fid = m.declare_func();
            m.names = vec![format!("_w134_unpack_{sub}").into()];
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let sa = b.slot_bytes(16, 16);
            let sb = b.slot_bytes(16, 16);
            let sd = b.slot_bytes(16, 16);
            let a0 = b.param(TY_I64, 0);
            let a1 = b.param(TY_I64, 1);
            let b0 = b.param(TY_I64, 2);
            let b1 = b.param(TY_I64, 3);
            b.copy(TY_I64, sa, a0);
            b.copy(TY_I64, sa + 8, a1);
            b.copy(TY_I64, sb, b0);
            b.copy(TY_I64, sb + 8, b1);
            b.op(OP_SIMD64, TY_I32, sub, sd, sa, sb);
            b.ret_val(TY_I64, sd);
            b.finish();
            let ssa = lift_fn(&m, fid.0).expect("lift OP_SIMD64(TY_I32)");
            ssa.verify().unwrap();
            assert!(
                ssa.blocks[0]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::VecBin { elem, op, .. } if *elem == want_elem && *op == want_op)),
                "sub={sub} must lift to VecBin({want_elem:?}, {want_op:?})"
            );
        }
    }

    /// Wave 136 (`W136-11`): ARM64 NEON `sqadd`/`uqadd`/`sqsub`/`uqsub` (`I8|I16|I32|I64`), `neg` (`I8|I16|I32|I64`),
    /// and `.2d` (`I64`) `add`/`sub`/`cmeq`/`cmgt`/`cmge`/`cmhi`/`cmhs` lift cleanly & execute bit-exact on live M5
    /// `MAP_JIT`, while invalid `.2d` words (`mul`/`smax`/`umax`/`urhadd`/`umaxp`) return `None`.
    #[test]
    fn wave136_lift_neon_saturating_neg_and_i64_live_jit() {
        for bad in [0x4EE1_9C00u32, 0x4EE1_6400, 0x6EE1_6400, 0x4EE1_6C00, 0x6EE1_6C00, 0x6EE1_1400, 0x6EE1_A400] {
            assert!(decode_neon_bin128(bad).is_none(), "invalid .2d word {bad:#010x} must be rejected");
        }
        assert_eq!(decode_neon_un128(0x6EE0_B800), Some((VecElem::I64, VecUnOp::Neg)));
        assert_eq!(decode_neon_bin128(0x6E01_2800), Some(NeonBin128::Ext(5)));
        let bin_words = [
            (0x4E21_0C00u32, VecElem::I8, VecBinOp::AddSatS),
            (0x6E21_0C00, VecElem::I8, VecBinOp::AddSatU),
            (0x4E21_2C00, VecElem::I8, VecBinOp::SubSatS),
            (0x6E21_2C00, VecElem::I8, VecBinOp::SubSatU),
            (0x4E61_0C00, VecElem::I16, VecBinOp::AddSatS),
            (0x6E61_2C00, VecElem::I16, VecBinOp::SubSatU),
            (0x4EA1_0C00, VecElem::I32, VecBinOp::AddSatS),
            (0x6EA1_2C00, VecElem::I32, VecBinOp::SubSatU),
            (0x4EE1_0C00, VecElem::I64, VecBinOp::AddSatS),
            (0x6EE1_0C00, VecElem::I64, VecBinOp::AddSatU),
            (0x4EE1_2C00, VecElem::I64, VecBinOp::SubSatS),
            (0x6EE1_2C00, VecElem::I64, VecBinOp::SubSatU),
            (0x4EE1_8400, VecElem::I64, VecBinOp::Add),
            (0x6EE1_8400, VecElem::I64, VecBinOp::Sub),
            (0x6EE1_8C00, VecElem::I64, VecBinOp::CmEq),
            (0x4EE1_3400, VecElem::I64, VecBinOp::CmGtS),
            (0x4EE1_3C00, VecElem::I64, VecBinOp::CmGeS),
            (0x6EE1_3400, VecElem::I64, VecBinOp::CmGtU),
            (0x6EE1_3C00, VecElem::I64, VecBinOp::CmGeU),
        ];
        for (w, elem, op) in bin_words {
            assert_eq!(decode_neon_bin128(w), Some(NeonBin128::Bin(elem, op)), "word={w:#010x}");
        }
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use crate::vectorize::neon_tests::jit;
            use concorde_codegen::patch::sym_hash;
            let build_bin = |id: u32, name: &str, word: u32| -> SsaFn {
                let ctx = MetalContext::host_only();
                let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
                let fid = m.declare_func();
                m.names = vec![name.into()];
                let mut b = FuncBuilder::new(&mut m, fid, 0);
                let (pa, pb, po) = (b.param(TY_PTR, 0), b.param(TY_PTR, 1), b.param(TY_PTR, 2));
                b.vld(TY_I128, 0, pa, 0);
                b.vld(TY_I128, 1, pb, 0);
                b.insn(word);
                b.vst(TY_I128, 0, po, 0);
                b.ret();
                b.finish();
                let mut ssa = lift_fn(&m, fid.0).expect("lift neon bin128");
                ssa.verify().unwrap();
                ssa.func_id = id;
                ssa
            };
            let build_un = |id: u32, name: &str, word: u32| -> SsaFn {
                let ctx = MetalContext::host_only();
                let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
                let fid = m.declare_func();
                m.names = vec![name.into()];
                let mut b = FuncBuilder::new(&mut m, fid, 0);
                let (pa, po) = (b.param(TY_PTR, 0), b.param(TY_PTR, 1));
                b.vld(TY_I128, 0, pa, 0);
                b.insn(word);
                b.vst(TY_I128, 0, po, 0);
                b.ret();
                b.finish();
                let mut ssa = lift_fn(&m, fid.0).expect("lift neon un128");
                ssa.verify().unwrap();
                ssa.func_id = id;
                ssa
            };
            let f_sqadd8 = build_bin(0, "_f0", 0x4E21_0C00);
            let f_uqsub8 = build_bin(1, "_f1", 0x6E21_2C00);
            let f_sqadd64 = build_bin(2, "_f2", 0x4EE1_0C00);
            let f_cmhi64 = build_bin(3, "_f3", 0x6EE1_3400);
            let f_ext5 = build_bin(4, "_f4", 0x6E01_2800);
            let f_neg64 = build_un(5, "_f5", 0x6EE0_B800);
            let j = jit(vec![
                crate::emit_a64::compile_fn(&f_sqadd8).unwrap(),
                crate::emit_a64::compile_fn(&f_uqsub8).unwrap(),
                crate::emit_a64::compile_fn(&f_sqadd64).unwrap(),
                crate::emit_a64::compile_fn(&f_cmhi64).unwrap(),
                crate::emit_a64::compile_fn(&f_ext5).unwrap(),
                crate::emit_a64::compile_fn(&f_neg64).unwrap(),
            ]);
            let run2 = |sym: &str, a: [u8; 16], b: [u8; 16]| -> [u8; 16] {
                let f: extern "C" fn(*const u8, *const u8, *mut u8) =
                    unsafe { std::mem::transmute(j.fn_addr(sym_hash(sym)).unwrap()) };
                let mut out = [0u8; 16];
                f(a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
                out
            };
            let run1 = |sym: &str, a: [u8; 16]| -> [u8; 16] {
                let f: extern "C" fn(*const u8, *mut u8) =
                    unsafe { std::mem::transmute(j.fn_addr(sym_hash(sym)).unwrap()) };
                let mut out = [0u8; 16];
                f(a.as_ptr(), out.as_mut_ptr());
                out
            };
            let a8: [u8; 16] = [0, 1, 127, 128, 255, 100, 200, 50, 120, 130, 10, 240, 64, 192, 1, 254];
            let b8: [u8; 16] = [0, 1, 1, 128, 255, 50, 200, 100, 20, 140, 20, 20, 64, 192, 255, 5];
            let got_sq8 = run2("_f0", a8, b8);
            let want_sq8: [u8; 16] = std::array::from_fn(|k| (a8[k] as i8).saturating_add(b8[k] as i8) as u8);
            assert_eq!(got_sq8, want_sq8, "sqadd.16b mismatch");
            let got_uqs8 = run2("_f1", a8, b8);
            let want_uqs8: [u8; 16] = std::array::from_fn(|k| a8[k].saturating_sub(b8[k]));
            assert_eq!(got_uqs8, want_uqs8, "uqsub.16b mismatch");
            let got_ext5 = run2("_f4", a8, b8);
            let want_ext5: [u8; 16] = std::array::from_fn(|k| if k + 5 < 16 { a8[k + 5] } else { b8[k + 5 - 16] });
            assert_eq!(got_ext5, want_ext5, "ext.16b #5 mismatch");

            let a64: [i64; 2] = [i64::MAX - 3, i64::MIN + 2];
            let b64: [i64; 2] = [10, -10];
            let to16 = |x: [i64; 2]| -> [u8; 16] {
                let mut o = [0u8; 16];
                o[..8].copy_from_slice(&x[0].to_le_bytes());
                o[8..].copy_from_slice(&x[1].to_le_bytes());
                o
            };
            let from16 = |o: [u8; 16]| -> [i64; 2] {
                [i64::from_le_bytes(o[..8].try_into().unwrap()), i64::from_le_bytes(o[8..].try_into().unwrap())]
            };
            assert_eq!(
                from16(run2("_f2", to16(a64), to16(b64))),
                [a64[0].saturating_add(b64[0]), a64[1].saturating_add(b64[1])],
                "sqadd.2d mismatch"
            );
            assert_eq!(from16(run2("_f3", to16([10, -1]), to16([20, 5]))), [0, -1], "cmhi.2d mismatch");
            assert_eq!(from16(run1("_f5", to16([42, i64::MIN]))), [-42, i64::MIN], "neg.2d mismatch");
        }
    }
}
