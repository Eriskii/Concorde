//! Closed-world whole-crate constant-argument function cloning & specialization (Waves 106–112).
//!
//! Scans direct `OP_CALL` / `OP_TAILCALL` sites across the closed-world `ModuleBuf` for same-block constant scalar
//! (`OP_CONST`, possibly via `OP_COPY`/`OP_ZEXT`), constant function-pointer (`OP_FUNCADDR`), and immutable global
//! address (`OP_GLOBALADDR` targeting `rodata` or `m.immut_data_items` static/vtable pointers) arguments passed via
//! `OP_ARG` to internal callees whose matching `OP_PARAM` feeds a control-flow branch/compare, indirect call,
//! vtable load -> indirect call, or memory load.
//!
//! For top-ranked profitable `(callee_fid, reg, ConstArg)` tuples (strictly capped; scaled up to `768` clones at
//! `-O3`/`-O4`, prioritized by `Func -> OP_CALLIND` / vtable devirtualization & loop-nested call sites):
//! - Clones `callee_fid` at the tail of `m.ops[m.n_ops..]` as a fresh `spec_fid` with remapped block IDs (including
//!   unwinding landing pads) and replaces `OP_PARAM(reg)` with `OP_CONST` / `OP_FUNCADDR` / `OP_GLOBALADDR`.
//! - Copies per-function metadata (`fn_hints`, `param_noalias`, `param_readonly`, `param_word_freeze`,
//!   `func_frame_objs`) onto `spec_fid`.
//! - Rewrites every matching caller's `OP_CALL` / `OP_TAILCALL` to `spec_fid` and forgets modified callers in
//!   `m.measured` so `strip::Funcs::reachable` discovers `spec_fid` and dead-strips the original `callee_fid` whenever
//!   all of its callers were specialized.

use concorde_codegen::ir::{LPAD_CATCH, ModuleBuf, Op, op_bound};
use concorde_codegen::opcodes::{
    FLAG_NONNULL, OP_ADD, OP_ADDI, OP_ADDOVF_U, OP_ARG, OP_ARGF, OP_ARGS, OP_ARGSTK, OP_ATOMIC_CAS, OP_ATOMIC_STORE,
    OP_ATOMIC_XCHG, OP_BR, OP_BR_OVF, OP_CALL, OP_CALLEXT, OP_CALLIND, OP_CONST, OP_COPY, OP_COPYN, OP_FCMP_EQ,
    OP_FCMP_GE, OP_FENCE, OP_FETCH_ADD, OP_FETCH_NAND, OP_FRAMEADDR, OP_FUNCADDR, OP_GLOBALADDR, OP_ICMP_EQ,
    OP_ICMP_SLE, OP_INSN, OP_JMP_EQ, OP_JMP_SLE, OP_JMPNZ, OP_JMPZ, OP_LOAD, OP_LOAD_IDX, OP_MEMCPY, OP_MULOVF_S,
    OP_NOP, OP_PARAM, OP_PROLOGUE, OP_PTRIDX, OP_RAW_A64, OP_RET, OP_RETI, OP_SELECT, OP_STORE, OP_STORE_IDX,
    OP_TAILCALL, OP_TAILCALLIND, OP_TRAP, OP_TRUNC, OP_VLD, OP_VST, OP_ZEXT, OP_ZLD, OP_ZST, TY_F32, TY_F64, TY_I8,
    TY_I16, TY_I32, TY_I64, TY_I128, TY_PTR,
};
use concorde_cpu::FxMap;

/// Maximum specialized clones emitted per crate at `-O1`/`-O2` (strict low-bloat cap).
const MAX_TOTAL_CLONES: usize = 256;
/// Maximum specialized clones emitted per crate at `-O3`/`-O4` (Wave 112 scaled budget).
const MAX_TOTAL_CLONES_O3: usize = 768;
/// Maximum specialized clones per individual callee function at `-O1`/`-O2`.
const MAX_CLONES_PER_CALLEE: usize = 2;
/// Maximum specialized clones per individual callee function at `-O3`/`-O4` (`6` for callback/vtable devirt).
const MAX_CLONES_PER_CALLEE_O3: usize = 4;
const MAX_DEVIRT_CLONES_PER_CALLEE_O3: usize = 6;
/// Minimum callee op count for scalar branch / rodata-load specialization (smaller callees are already inlined).
const MIN_SCALAR_CALLEE_OPS: usize = 24;
/// Minimum callee op count for function-pointer / vtable `OP_CALLIND` specialization.
const MIN_FUNC_CALLEE_OPS: usize = 16;
/// Maximum callee op count we will clone at `-O1`/`-O2` vs `-O3`/`-O4`.
const MAX_CALLEE_OPS: usize = 480;
const MAX_CALLEE_OPS_O3: usize = 640;
/// Maximum same-block backward ops scanned from `OP_ARG` to locate its `OP_CONST` / `OP_FUNCADDR` / `OP_GLOBALADDR`.
const MAX_BACK_SCAN: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ConstArg {
    /// Constant integer scalar masked to the caller `OP_ARG` width (`arg_ty in [I8, I16, I32, I64, PTR]`).
    Int(u64, u8),
    /// Constant function pointer (`OP_FUNCADDR` target `FuncId.0`).
    Func(u32),
    /// Constant immutable global address (`flags == 1` for `rodata`, or `flags == 0` proven in `m.immut_data_items`).
    Global { flags: u16, off: u32 },
}

/// Specialization key: either 1 constant parameter or 2 simultaneous constant parameters (`r0 < r1`, Wave 113)
/// materialized together in ONE single clone (e.g. `(rodata_ptr, const_len)`, `(vtable_ptr, bool_flag)`, `(size, align)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SpecKey {
    One(u8, ConstArg),
    Two(u8, ConstArg, u8, ConstArg),
}

impl SpecKey {
    #[inline]
    fn as_slice(self) -> ([(u8, ConstArg); 2], usize) {
        match self {
            SpecKey::One(r0, c0) => ([(r0, c0), (0, c0)], 1),
            SpecKey::Two(r0, c0, r1, c1) => ([(r0, c0), (r1, c1)], 2),
        }
    }

    #[inline]
    fn cmp_det(self, other: Self) -> std::cmp::Ordering {
        let cmp_carg = |a: ConstArg, b: ConstArg| {
            let rank = |c: ConstArg| match c {
                ConstArg::Func(_) => 0u8,
                ConstArg::Global { .. } => 1u8,
                ConstArg::Int(..) => 2u8,
            };
            rank(a).cmp(&rank(b)).then_with(|| match (a, b) {
                (ConstArg::Func(x), ConstArg::Func(y)) => x.cmp(&y),
                (ConstArg::Global { flags: fx, off: ox }, ConstArg::Global { flags: fy, off: oy }) => {
                    fx.cmp(&fy).then_with(|| ox.cmp(&oy))
                }
                (ConstArg::Int(x, tx), ConstArg::Int(y, ty)) => x.cmp(&y).then_with(|| tx.cmp(&ty)),
                _ => std::cmp::Ordering::Equal,
            })
        };
        match (self, other) {
            (SpecKey::Two(r0, c0, r1, c1), SpecKey::Two(s0, d0, s1, d1)) => r0
                .cmp(&s0)
                .then_with(|| r1.cmp(&s1))
                .then_with(|| cmp_carg(c0, d0))
                .then_with(|| cmp_carg(c1, d1)),
            (SpecKey::One(r0, c0), SpecKey::One(s0, d0)) => r0.cmp(&s0).then_with(|| cmp_carg(c0, d0)),
            (SpecKey::Two(..), SpecKey::One(..)) => std::cmp::Ordering::Less,
            (SpecKey::One(..), SpecKey::Two(..)) => std::cmp::Ordering::Greater,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ParamUse {
    slot: u32,
    ty: u8,
    feeds_branch_cmp: bool,
    feeds_callind: bool,
    feeds_load: bool,
    feeds_vtable_callind: bool,
}

#[derive(Clone, Debug)]
struct CalleeInfo {
    /// `Some(ParamUse)` when register `r in 0..8` has a single clean `OP_PARAM` (never `TY_I128`, never duplicated).
    params: [Option<ParamUse>; 8],
}

#[inline]
fn is_immut_data_off(immut: &[(u32, u32)], off: u32) -> bool {
    let idx = immut.partition_point(|&(o, _)| o <= off);
    if idx == 0 {
        return false;
    }
    let (o, len) = immut[idx - 1];
    off < o.saturating_add(len)
}

#[inline]
fn ty_bytes(ty: u8) -> u32 {
    match ty {
        TY_I8 => 1,
        TY_I16 => 2,
        TY_I32 | TY_F32 => 4,
        TY_I64 | TY_F64 | TY_PTR => 8,
        TY_I128 => 16,
        _ => 8,
    }
}

#[inline]
fn mask_for_ty(val: u64, ty: u8) -> u64 {
    match ty {
        TY_I8 => val & 0xff,
        TY_I16 => val & 0xffff,
        TY_I32 => val & 0xffff_ffff,
        _ => val,
    }
}

#[inline]
fn is_int_scalar_ty(ty: u8) -> bool {
    matches!(ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
}

#[inline]
fn is_ptr_or_i64(ty: u8) -> bool {
    matches!(ty, TY_PTR | TY_I64)
}

#[inline]
fn ranges_overlap(a0: u32, a_len: u32, b0: u32, b_len: u32) -> bool {
    a0 < b0.saturating_add(b_len) && b0 < a0.saturating_add(a_len)
}

/// If `op` directly writes to a stack frame slot range, returns `Some((off, len))`.
#[inline]
fn op_direct_write_range(op: &Op) -> Option<(u32, u32)> {
    match op.code {
        OP_NOP | OP_PROLOGUE | OP_STORE | OP_STORE_IDX | OP_MEMCPY | OP_BR | OP_JMPNZ | OP_JMPZ | OP_BR_OVF
        | OP_JMP_EQ..=OP_JMP_SLE | OP_RET | OP_RETI | OP_TRAP | OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK | OP_CALL
        | OP_CALLIND | OP_CALLEXT | OP_TAILCALL | OP_TAILCALLIND | OP_ATOMIC_STORE | OP_FENCE | OP_VLD | OP_VST
        | OP_ZLD | OP_ZST | OP_INSN | OP_RAW_A64 => None,
        OP_COPYN => Some((op.d, op.b)),
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => Some((op.d, 1)),
        OP_ADDOVF_U..=OP_MULOVF_S => {
            // Non-flag-setting overflow ops write `(result, bool)` pair starting at `op.d`.
            let sz = ty_bytes(op.ty);
            Some((op.d, sz.saturating_add(sz)))
        }
        _ => Some((op.d, ty_bytes(op.ty))),
    }
}

#[inline]
fn op_may_alias_mem(code: u8) -> bool {
    matches!(
        code,
        OP_STORE
            | OP_STORE_IDX
            | OP_MEMCPY
            | OP_CALL
            | OP_CALLIND
            | OP_CALLEXT
            | OP_ATOMIC_STORE
            | OP_ATOMIC_XCHG
            | OP_ATOMIC_CAS
            | OP_FETCH_ADD..=OP_FETCH_NAND
            | OP_VST
            | OP_ZST
            | OP_INSN
            | OP_RAW_A64
    )
}

/// Computes whether a caller function's frame objects can prove a slot is non-escaped (no `OP_FRAMEADDR` targets its
/// enclosing frame object). If `None`, conservatively assume any `op_may_alias_mem` could write the slot.
struct CallerEscapeInfo<'a> {
    objs: &'a [(u32, u32)],
    escaped: Vec<bool>,
    all_escaped: bool,
}

impl<'a> CallerEscapeInfo<'a> {
    fn analyze(
        ops: &[Op],
        func_frame_objs: &[(u32, u32, u32)],
        frame_objs: &'a [(u32, u32)],
        caller_fid: u32,
        f_lo: usize,
        f_hi: usize,
    ) -> Option<Self> {
        let &(start, len, orig_frame) = func_frame_objs.get(caller_fid as usize)?;
        if len == 0 || ops[f_lo].code != OP_PROLOGUE || ops[f_lo].flags != 0 || ops[f_lo].a != orig_frame {
            return None;
        }
        let s = start as usize;
        let e = s.checked_add(len as usize)?;
        let objs = frame_objs.get(s..e)?;
        let mut escaped = vec![false; objs.len()];
        let mut all_escaped = false;
        for op in &ops[f_lo + 1..f_hi] {
            if op.code == OP_FRAMEADDR {
                let off = op.a;
                // Find the frame object containing `off` (`frame_objs` are recorded in ascending order, or fall back to
                // linear scan if small / out-of-order due to `reserve_small`).
                let mut found = false;
                for (idx, &(o, sz)) in objs.iter().enumerate() {
                    if off >= o && off < o.saturating_add(sz) {
                        escaped[idx] = true;
                        found = true;
                    }
                }
                if !found {
                    all_escaped = true;
                    break;
                }
            }
        }
        Some(Self { objs, escaped, all_escaped })
    }

    /// Returns `true` only when `[slot .. slot + size)` lies completely inside a single non-escaped frame object.
    fn is_proven_unescaped(&self, slot: u32, size: u32) -> bool {
        if self.all_escaped {
            return false;
        }
        let end = slot.saturating_add(size);
        let mut inside_clean = false;
        for (idx, &(o, sz)) in self.objs.iter().enumerate() {
            let o_end = o.saturating_add(sz);
            if ranges_overlap(slot, size, o, sz) {
                if self.escaped[idx] {
                    return false;
                }
                if slot >= o && end <= o_end {
                    inside_clean = true;
                }
            }
        }
        inside_clean
    }
}

/// Compact 1-bit-per-op block-start lookup (`8×` smaller than `Vec<bool>`).
struct BlockStartBits(Vec<u64>);

impl BlockStartBits {
    fn from_module(m: &ModuleBuf, n_ops: usize, n_blocks: usize) -> Self {
        let mut bits = vec![0u64; n_ops.div_ceil(64)];
        let bfo = m.block_first_op.as_slice();
        for &op_idx in &bfo[..n_blocks] {
            let idx = op_idx as usize;
            if idx < n_ops {
                bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        Self(bits)
    }

    #[inline]
    fn get(&self, idx: usize) -> bool {
        (self.0[idx >> 6] >> (idx & 63)) & 1 != 0
    }
}

/// Traces `slot` (`arg_ty`) backward within the same basic block from `arg_idx` to see if it holds a compile-time
/// `OP_CONST`, `OP_FUNCADDR`, or immutable `OP_GLOBALADDR` (rodata or `m.immut_data_items`).
fn trace_const_arg(
    ops: &[Op],
    is_block_start: &BlockStartBits,
    f_lo: usize,
    arg_idx: usize,
    init_slot: u32,
    init_ty: u8,
    esc: Option<&CallerEscapeInfo<'_>>,
    immut_data: &[(u32, u32)],
) -> Option<ConstArg> {
    if !is_int_scalar_ty(init_ty) && init_ty != TY_PTR {
        return None;
    }
    let mut cur_slot = init_slot;
    let mut cur_ty = init_ty;
    let mut cur_sz = ty_bytes(cur_ty);
    let mut cur_unescaped = esc.is_some_and(|e| e.is_proven_unescaped(cur_slot, cur_sz));
    let mut hops = 0u8;

    let mut i = arg_idx;
    let mut steps = 0usize;
    while i > f_lo && steps < MAX_BACK_SCAN {
        if is_block_start.get(i) {
            return None;
        }
        i -= 1;
        steps += 1;
        let op = &ops[i];
        if op.code == OP_PROLOGUE {
            return None;
        }
        if let Some((w_off, w_len)) = op_direct_write_range(op)
            && ranges_overlap(w_off, w_len, cur_slot, cur_sz)
        {
            // Wave 115: Trace `W16` fat pointers (`&'static str`, `&'static [T]`, `&dyn Trait` vtable) copied into
            // call staging slots via `OP_COPYN(d, a, len)` when `[cur_slot..cur_slot+cur_sz)` lies inside `[d..d+len)`.
            if op.code == OP_COPYN
                && hops < 2
                && cur_slot >= op.d
                && cur_slot.saturating_add(cur_sz) <= op.d.saturating_add(op.b)
                && let Some(src_slot) = op.a.checked_add(cur_slot - op.d)
            {
                cur_slot = src_slot;
                cur_unescaped = esc.is_some_and(|e| e.is_proven_unescaped(cur_slot, cur_sz));
                hops += 1;
                continue;
            }
            // Exact match on slot start required; partial overlap aborts conservatively.
            if w_off != cur_slot {
                return None;
            }
            match op.code {
                OP_CONST if is_int_scalar_ty(op.ty) && is_int_scalar_ty(cur_ty) && ty_bytes(op.ty) >= cur_sz => {
                    let raw = (op.a as u64) | ((op.b as u64) << 32);
                    return Some(ConstArg::Int(mask_for_ty(raw, cur_ty), cur_ty));
                }
                OP_FUNCADDR if is_ptr_or_i64(cur_ty) => {
                    return Some(ConstArg::Func(op.a));
                }
                OP_GLOBALADDR
                    if is_ptr_or_i64(cur_ty)
                        && (op.flags == 1 || (op.flags == 0 && is_immut_data_off(immut_data, op.a))) =>
                {
                    return Some(ConstArg::Global { flags: op.flags, off: op.a });
                }
                OP_COPY if hops < 2 && (op.ty == cur_ty || (is_ptr_or_i64(op.ty) && is_ptr_or_i64(cur_ty))) => {
                    cur_slot = op.a;
                    cur_unescaped = esc.is_some_and(|e| e.is_proven_unescaped(cur_slot, cur_sz));
                    hops += 1;
                    continue;
                }
                OP_ZEXT if hops < 2 && is_int_scalar_ty(op.ty) && is_int_scalar_ty(cur_ty) && op.ty == cur_ty => {
                    // `OP_ZEXT` zero-extends from `src_ty = (op.flags & 7)` to `op.ty`.
                    let src_ty = (op.flags & 7) as u8;
                    if is_int_scalar_ty(src_ty) && ty_bytes(src_ty) < cur_sz {
                        cur_slot = op.a;
                        cur_ty = src_ty;
                        cur_sz = ty_bytes(src_ty);
                        cur_unescaped = esc.is_some_and(|e| e.is_proven_unescaped(cur_slot, cur_sz));
                        hops += 1;
                        continue;
                    }
                    return None;
                }
                _ => return None,
            }
        }
        if !cur_unescaped && op_may_alias_mem(op.code) {
            return None;
        }
    }
    None
}

/// Inspects a candidate callee `[f_lo..f_hi)` to find clean single-register `OP_PARAM`s that directly (or via a 1-hop
/// `COPY`/`ZEXT`/`TRUNC`/`ADDI`) feed a branch/compare, indirect call, vtable load -> indirect call, or memory load.
fn inspect_callee(ops: &[Op], f_lo: usize, f_hi: usize, max_callee_ops: usize) -> Option<CalleeInfo> {
    let len = f_hi.saturating_sub(f_lo);
    if len < MIN_FUNC_CALLEE_OPS || len > max_callee_ops || ops[f_lo].code != OP_PROLOGUE {
        return None;
    }

    let mut params: [Option<ParamUse>; 8] = [None; 8];
    let mut poisoned = [false; 8];

    for op in &ops[f_lo + 1..f_hi] {
        if op.code == OP_PARAM {
            let clean_flags = op.flags & !FLAG_NONNULL;
            let reg = (clean_flags & 7) as usize;
            if clean_flags > 7 {
                poisoned[reg] = true;
                continue;
            }
            if op.ty == TY_I128 {
                poisoned[reg] = true;
                if reg + 1 < 8 {
                    poisoned[reg + 1] = true;
                }
                continue;
            }
            if params[reg].is_some() {
                poisoned[reg] = true;
                continue;
            }
            if is_int_scalar_ty(op.ty) || op.ty == TY_PTR {
                params[reg] = Some(ParamUse {
                    slot: op.d,
                    ty: op.ty,
                    feeds_branch_cmp: false,
                    feeds_callind: false,
                    feeds_load: false,
                    feeds_vtable_callind: false,
                });
            } else {
                poisoned[reg] = true;
            }
        }
    }

    let mut any_param = false;
    for r in 0..8 {
        if poisoned[r] {
            params[r] = None;
        } else if params[r].is_some() {
            any_param = true;
        }
    }
    if !any_param {
        return None;
    }

    // Track 1-hop scalar/ptr aliases (`OP_COPY`/`OP_ZEXT`/`OP_TRUNC`/`OP_ADDI`) of parameter slots, plus
    // 1-hop pointer loads (`OP_LOAD(TY_PTR|TY_I64, d, param, off)`) that may carry a vtable function pointer into
    // `OP_CALLIND` / `OP_TAILCALLIND`.
    let mut aliases: [(u32, u8); 16] = [(u32::MAX, 0); 16];
    let mut n_aliases = 0usize;
    let mut vtable_loads: [(u32, u8); 16] = [(u32::MAX, 0); 16];
    let mut n_vtable_loads = 0usize;

    let find_param_reg = |slot: u32, params: &[Option<ParamUse>; 8], aliases: &[(u32, u8)], n_aliases: usize| -> Option<usize> {
        for (r, p) in params.iter().enumerate() {
            if let Some(pu) = p
                && pu.slot == slot
            {
                return Some(r);
            }
        }
        for &(al_slot, r) in &aliases[..n_aliases] {
            if al_slot == slot {
                return Some(r as usize);
            }
        }
        None
    };

    let find_vtable_reg = |slot: u32, vloads: &[(u32, u8)], n_vloads: usize| -> Option<usize> {
        for &(vl_slot, r) in &vloads[..n_vloads] {
            if vl_slot == slot {
                return Some(r as usize);
            }
        }
        None
    };

    for op in &ops[f_lo + 1..f_hi] {
        match op.code {
            OP_COPY | OP_ZEXT | OP_TRUNC => {
                if n_aliases < aliases.len()
                    && let Some(r) = find_param_reg(op.a, &params, &aliases, n_aliases)
                {
                    if find_param_reg(op.d, &params, &aliases, n_aliases).is_none() {
                        aliases[n_aliases] = (op.d, r as u8);
                        n_aliases += 1;
                    }
                } else if op.code == OP_COPY
                    && n_vtable_loads < vtable_loads.len()
                    && let Some(r) = find_vtable_reg(op.a, &vtable_loads, n_vtable_loads)
                    && find_vtable_reg(op.d, &vtable_loads, n_vtable_loads).is_none()
                {
                    vtable_loads[n_vtable_loads] = (op.d, r as u8);
                    n_vtable_loads += 1;
                }
            }
            OP_ADDI | OP_ADD | OP_PTRIDX if is_ptr_or_i64(op.ty) => {
                if n_aliases < aliases.len()
                    && let Some(r) = find_param_reg(op.a, &params, &aliases, n_aliases)
                    && find_param_reg(op.d, &params, &aliases, n_aliases).is_none()
                {
                    aliases[n_aliases] = (op.d, r as u8);
                    n_aliases += 1;
                }
            }
            OP_LOAD => {
                if let Some(r) = find_param_reg(op.a, &params, &aliases, n_aliases)
                    && let Some(pu) = &mut params[r]
                {
                    pu.feeds_load = true;
                    if is_ptr_or_i64(op.ty)
                        && n_vtable_loads < vtable_loads.len()
                        && find_vtable_reg(op.d, &vtable_loads, n_vtable_loads).is_none()
                    {
                        vtable_loads[n_vtable_loads] = (op.d, r as u8);
                        n_vtable_loads += 1;
                    }
                }
            }
            OP_LOAD_IDX | OP_MEMCPY => {
                if let Some(r) = find_param_reg(op.a, &params, &aliases, n_aliases)
                    && let Some(pu) = &mut params[r]
                {
                    pu.feeds_load = true;
                }
            }
            OP_JMPZ | OP_JMPNZ | OP_SELECT => {
                if let Some(r) = find_param_reg(op.a, &params, &aliases, n_aliases)
                    && let Some(pu) = &mut params[r]
                {
                    pu.feeds_branch_cmp = true;
                }
            }
            OP_JMP_EQ..=OP_JMP_SLE | OP_ICMP_EQ..=OP_ICMP_SLE => {
                if let Some(r) = find_param_reg(op.a, &params, &aliases, n_aliases)
                    && let Some(pu) = &mut params[r]
                {
                    pu.feeds_branch_cmp = true;
                }
                if let Some(r) = find_param_reg(op.b, &params, &aliases, n_aliases)
                    && let Some(pu) = &mut params[r]
                {
                    pu.feeds_branch_cmp = true;
                }
            }
            OP_CALLIND | OP_TAILCALLIND => {
                if let Some(r) = find_param_reg(op.a, &params, &aliases, n_aliases)
                    && let Some(pu) = &mut params[r]
                {
                    pu.feeds_callind = true;
                } else if let Some(r) = find_vtable_reg(op.a, &vtable_loads, n_vtable_loads)
                    && let Some(pu) = &mut params[r]
                {
                    pu.feeds_vtable_callind = true;
                }
            }
            _ => {}
        }
    }

    // Keep only params that feed a branch/compare, indirect call, vtable indirect call, or memory load.
    let mut useful = false;
    for p in &mut params {
        if let Some(pu) = *p {
            let ok_branch = pu.feeds_branch_cmp && is_int_scalar_ty(pu.ty) && len >= MIN_SCALAR_CALLEE_OPS;
            let ok_callind = (pu.feeds_callind || pu.feeds_vtable_callind) && is_ptr_or_i64(pu.ty);
            let ok_load = pu.feeds_load && is_ptr_or_i64(pu.ty) && len >= MIN_SCALAR_CALLEE_OPS;
            if ok_branch || ok_callind || ok_load {
                useful = true;
            } else {
                *p = None;
            }
        }
    }
    if !useful {
        return None;
    }

    Some(CalleeInfo { params })
}

#[inline]
fn remap_blk(blk: u32, map: &FxMap<u32, u32>) -> Option<u32> {
    map.get(&blk).copied()
}

/// Clones `callee_fid` at the tail of `m.ops[m.n_ops..]` as a fresh `spec_fid`, replacing 1 or 2 `OP_PARAM(reg)`s in
/// `spec_key` with their corresponding `OP_CONST` / `OP_FUNCADDR` / `OP_GLOBALADDR`. Returns `Some(spec_fid)` on success.
fn clone_specialized(
    m: &mut ModuleBuf,
    callee_fid: u32,
    f_lo: usize,
    f_hi: usize,
    spec_key: SpecKey,
    fn_blocks: &[u32],
    ops_cap: usize,
    funcs_cap: usize,
    blks_cap: usize,
) -> Option<u32> {
    let fn_len = f_hi - f_lo;
    if m.n_funcs >= funcs_cap
        || m.n_ops.checked_add(fn_len).is_none_or(|e| e > ops_cap)
        || m.n_blocks.checked_add(fn_blocks.len()).is_none_or(|e| e > blks_cap)
    {
        return None;
    }

    let (spec_arr, n_specs) = spec_key.as_slice();
    let specs = &spec_arr[..n_specs];
    let expected_mask = (1u8 << n_specs) - 1;

    // Pre-build the block remapping table and validate every block reference in `callee_fid` BEFORE mutating `m`.
    let base_new_blk = m.n_blocks as u32;
    let mut blk_map: FxMap<u32, u32> = FxMap::default();
    blk_map.reserve(fn_blocks.len());
    for (idx, &old_blk) in fn_blocks.iter().enumerate() {
        blk_map.insert(old_blk, base_new_blk + idx as u32);
    }

    let orig_ops = &m.ops.as_slice()[f_lo..f_hi];
    let mut matched_mask = 0u8;
    for op in orig_ops {
        match op.code {
            OP_BR => {
                remap_blk(op.a, &blk_map)?;
            }
            OP_JMPZ | OP_JMPNZ | OP_BR_OVF => {
                remap_blk(op.b, &blk_map)?;
            }
            OP_JMP_EQ..=OP_JMP_SLE => {
                remap_blk(op.d, &blk_map)?;
            }
            OP_CALL | OP_CALLIND | OP_CALLEXT => {
                let raw = op.b & !LPAD_CATCH;
                if raw != 0 {
                    remap_blk(raw - 1, &blk_map)?;
                }
            }
            OP_PARAM => {
                let p_reg = op.flags & !FLAG_NONNULL;
                if let Some((si, &(_, const_arg))) =
                    specs.iter().enumerate().find(|&(_, &(r, _))| p_reg == r as u16)
                {
                    match const_arg {
                        ConstArg::Int(_, arg_ty) => {
                            if !is_int_scalar_ty(op.ty) || ty_bytes(arg_ty) < ty_bytes(op.ty) {
                                return None;
                            }
                        }
                        ConstArg::Func(_) | ConstArg::Global { .. } => {
                            if !is_ptr_or_i64(op.ty) {
                                return None;
                            }
                        }
                    }
                    matched_mask |= 1u8 << si;
                }
            }
            _ => {}
        }
    }
    if matched_mask != expected_mask {
        return None;
    }

    // Emit the cloned function at `m.ops[new_f_lo .. new_f_lo + fn_len]`.
    let new_f_lo = m.n_ops;
    let spec_fid = m.n_funcs as u32;

    // Register remapped blocks first (preserving exact relative offsets inside the function).
    {
        let bfo = m.block_first_op.as_mut_slice();
        for (idx, &old_blk) in fn_blocks.iter().enumerate() {
            let old_op = bfo[old_blk as usize] as usize;
            debug_assert!(old_op > f_lo && old_op < f_hi);
            bfo[(base_new_blk as usize) + idx] = (new_f_lo + (old_op - f_lo)) as u32;
        }
    }
    m.n_blocks += fn_blocks.len();

    // Copy & patch ops.
    let mut added_bound = 0u64;
    {
        let ops = m.ops.as_mut_slice();
        for k in 0..fn_len {
            let mut op = ops[f_lo + k];
            match op.code {
                OP_BR => {
                    op.a = blk_map[&op.a];
                }
                OP_JMPZ | OP_JMPNZ | OP_BR_OVF => {
                    op.b = blk_map[&op.b];
                }
                OP_JMP_EQ..=OP_JMP_SLE => {
                    op.d = blk_map[&op.d];
                }
                OP_CALL | OP_CALLIND | OP_CALLEXT => {
                    let raw = op.b & !LPAD_CATCH;
                    if raw != 0 {
                        let catch_bit = op.b & LPAD_CATCH;
                        op.b = (blk_map[&(raw - 1)] + 1) | catch_bit;
                    }
                }
                OP_PARAM => {
                    let p_reg = op.flags & !FLAG_NONNULL;
                    if let Some(&(_, const_arg)) = specs.iter().find(|&&(r, _)| p_reg == r as u16) {
                        op = match const_arg {
                            ConstArg::Int(v, _) => {
                                let mv = mask_for_ty(v, op.ty);
                                Op {
                                    code: OP_CONST,
                                    ty: op.ty,
                                    flags: 0,
                                    d: op.d,
                                    a: mv as u32,
                                    b: (mv >> 32) as u32,
                                }
                            }
                            ConstArg::Func(target_fid) => Op {
                                code: OP_FUNCADDR,
                                ty: TY_PTR,
                                flags: 0,
                                d: op.d,
                                a: target_fid,
                                b: 0,
                            },
                            ConstArg::Global { flags, off } => Op {
                                code: OP_GLOBALADDR,
                                ty: TY_PTR,
                                flags,
                                d: op.d,
                                a: off,
                                b: 0,
                            },
                        };
                    }
                }
                _ => {}
            }
            added_bound += op_bound(&op) as u64;
            ops[new_f_lo + k] = op;
        }
    }
    m.n_ops = new_f_lo + fn_len;
    m.bound_words += added_bound;
    m.func_first_op.as_mut_slice()[spec_fid as usize] = new_f_lo as u32;
    m.n_funcs += 1;

    // Mirror per-function optimizer metadata onto `spec_fid`, clearing all specialized parameter regs.
    let mut cleared_regs_mask = 0u16;
    for &(r, _) in specs {
        cleared_regs_mask |= 1u16 << r;
    }
    let cf = callee_fid as usize;
    let sf = spec_fid as usize;
    if !m.fn_hints.is_empty() {
        if m.fn_hints.len() <= sf {
            m.fn_hints.resize(sf + 1, 0);
        }
        m.fn_hints[sf] = m.fn_hints.get(cf).copied().unwrap_or(0);
    }
    if !m.param_noalias.is_empty() {
        if m.param_noalias.len() <= sf {
            m.param_noalias.resize(sf + 1, 0);
        }
        let mask = m.param_noalias.get(cf).copied().unwrap_or(0);
        m.param_noalias[sf] = mask & !cleared_regs_mask;
    }
    if !m.param_readonly.is_empty() {
        if m.param_readonly.len() <= sf {
            m.param_readonly.resize(sf + 1, 0);
        }
        let mask = m.param_readonly.get(cf).copied().unwrap_or(0);
        m.param_readonly[sf] = mask & !cleared_regs_mask;
    }
    if !m.param_word_freeze.is_empty() {
        let p = m.param_word_freeze.partition_point(|&(f, _, _)| f < callee_fid);
        let mut extra = Vec::new();
        for &(f, r, wm) in &m.param_word_freeze[p..] {
            if f != callee_fid {
                break;
            }
            if (cleared_regs_mask & (1u16 << r)) == 0 {
                extra.push((spec_fid, r, wm));
            }
        }
        m.param_word_freeze.extend(extra);
    }
    if !m.func_frame_objs.is_empty() {
        if m.func_frame_objs.len() <= sf {
            m.func_frame_objs.resize(sf + 1, (0, 0, 0));
        }
        m.func_frame_objs[sf] = m.func_frame_objs.get(cf).copied().unwrap_or((0, 0, 0));
    }

    Some(spec_fid)
}

/// Whole-crate constant-argument function cloning & specialization pass.
///
/// When `aggressive` is `true` (`-O3`/`-O4`), raises the crate budget from `256 -> 768` clones (up to `4` per callee,
/// `6` for callback/vtable devirtualization, `<= 640` ops), prioritizing `Func -> OP_CALLIND` / vtable devirt and
/// loop-nested call sites.
///
/// Returns `(spec_fid, orig_fid)` pairs so symbol naming can give every kept specialized clone a clean
/// `{orig_name}$spec{spec_fid}` symbol.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn specialize_const_arg_calls(m: &mut ModuleBuf, aggressive: bool) -> Vec<(u32, u32)> {
    specialize_const_arg_calls_live(m, aggressive, None)
}

/// Reachability-gated constant-argument call specialization: when `live_fids` is provided, skips unreachable
/// functions (avoiding dead scans, dead clones, and dead-caller pollution of `total_direct_calls` / `addr_taken`).
pub(crate) fn specialize_const_arg_calls_live(
    m: &mut ModuleBuf,
    aggressive: bool,
    live_fids: Option<&[bool]>,
) -> Vec<(u32, u32)> {
    if std::env::var_os("CONCORDE_NO_CONST_SPEC").is_some() {
        return Vec::new();
    }
    let orig_n_ops = m.n_ops;
    let orig_n_funcs = m.n_funcs;
    let orig_n_blocks = m.n_blocks;
    if orig_n_ops == 0 || orig_n_funcs == 0 {
        return Vec::new();
    }

    let ops_cap = m.ops.as_slice().len();
    let funcs_cap = m.func_first_op.as_slice().len();
    let blks_cap = m.block_first_op.as_slice().len();
    if orig_n_funcs >= funcs_cap || orig_n_ops >= ops_cap {
        return Vec::new();
    }

    let max_total_clones = if aggressive { MAX_TOTAL_CLONES_O3 } else { MAX_TOTAL_CLONES };
    let max_callee_ops = if aggressive { MAX_CALLEE_OPS_O3 } else { MAX_CALLEE_OPS };

    // 1. Build sorted `(first_op, fid)` map of active (and reachable when `live_fids` is set) functions in
    //    `0..orig_n_funcs` so we know exact `[f_lo..f_hi)` ranges.
    let mut fn_spans: Vec<(usize, u32)> = Vec::with_capacity(
        live_fids.map_or(orig_n_funcs, |l| l.iter().take(orig_n_funcs).filter(|&&b| b).count()),
    );
    {
        let ffo = m.func_first_op.as_slice();
        let ops = m.ops.as_slice();
        let zero_ffo_count = ffo[..orig_n_funcs].iter().filter(|&&o| o == 0).count();
        for fid in 0..orig_n_funcs {
            if let Some(live) = live_fids
                && !live.get(fid).copied().unwrap_or(false)
            {
                continue;
            }
            let f_lo = ffo[fid] as usize;
            if (f_lo > 0 || zero_ffo_count == 1 || fid == 0)
                && f_lo < orig_n_ops
                && ops[f_lo].code == OP_PROLOGUE
            {
                fn_spans.push((f_lo, fid as u32));
            }
        }
    }
    if fn_spans.is_empty() {
        return Vec::new();
    }
    fn_spans.sort_unstable();
    // Deduplicate identical `first_op` if any (defensive).
    fn_spans.dedup_by_key(|x| x.0);

    let mut fn_bounds: Vec<(usize, usize)> = vec![(0, 0); orig_n_funcs];
    {
        let ops = m.ops.as_slice();
        let n_spans = fn_spans.len();
        if n_spans >= 256 && concorde_cpu::shared_pool().threads() > 1 {
            let mut span_hi = vec![0usize; n_spans];
            #[derive(Clone, Copy)]
            struct HiPtr(*mut usize);
            unsafe impl Send for HiPtr {}
            unsafe impl Sync for HiPtr {}
            impl HiPtr {
                #[inline]
                fn p(self) -> *mut usize {
                    self.0
                }
            }
            let hi_ptr = HiPtr(span_hi.as_mut_ptr());
            let spans_ref = &fn_spans;
            concorde_cpu::shared_pool().for_each_claimed(n_spans, 128, |idx| {
                let (f_lo, _) = spans_ref[idx];
                let next_start = spans_ref.get(idx + 1).map_or(orig_n_ops, |x| x.0);
                let mut f_hi = f_lo + 1;
                while f_hi < next_start && ops[f_hi].code != OP_PROLOGUE {
                    f_hi += 1;
                }
                // SAFETY: each `idx` in `0..n_spans` is claimed at most once.
                unsafe { *hi_ptr.p().add(idx) = f_hi };
            });
            for (&(f_lo, fid), &f_hi) in fn_spans.iter().zip(&span_hi) {
                fn_bounds[fid as usize] = (f_lo, f_hi);
            }
        } else {
            for idx in 0..n_spans {
                let (f_lo, fid) = fn_spans[idx];
                let next_start = fn_spans.get(idx + 1).map_or(orig_n_ops, |x| x.0);
                // Stop at the first `OP_PROLOGUE` after `f_lo` (handles unreachable/orphaned functions between live spans).
                let mut f_hi = f_lo + 1;
                while f_hi < next_start && ops[f_hi].code != OP_PROLOGUE {
                    f_hi += 1;
                }
                fn_bounds[fid as usize] = (f_lo, f_hi);
            }
        }
    }

    // 2. Build compact `BlockStartBits` over `0..orig_n_ops` (`8×` smaller than `Vec<bool>`).
    let is_block_start = BlockStartBits::from_module(m, orig_n_ops, orig_n_blocks);

    // 3. Single pass over active functions: count total direct calls per callee and collect constant-arg call sites.
    //    Key: `(callee_fid, reg, ConstArg)` -> `Vec<(call_op_idx, caller_fid, in_loop)>`.
    let personality_fid = m.personality.map(|(f, _)| f.0).unwrap_or(u32::MAX);
    let entry_fid = m.entry_func;
    let mut total_direct_calls: Vec<u32> = vec![0; orig_n_funcs];
    let mut addr_taken_callee: Vec<bool> = vec![false; orig_n_funcs];
    // Mark reloc-referenced functions as address-taken too (for all-callers-constant bonus).
    for r in &m.relocs {
        if let concorde_codegen::ir::RelocTarget::Func(f) = r.target
            && (f.0 as usize) < orig_n_funcs
        {
            addr_taken_callee[f.0 as usize] = true;
        }
    }
    for &(_, efid) in &m.exports {
        if (efid as usize) < orig_n_funcs {
            addr_taken_callee[efid as usize] = true;
        }
    }

    // Pre-cache callee inspections lazily per chunk and scan all live callers in parallel across `shared_pool()`,
    // merging chunks in exact ascending order for 100% deterministic site ordering.
    #[derive(Default)]
    struct ChunkOut {
        addr_taken: Vec<u32>,
        direct_calls: Vec<u32>,
        callee_cache: FxMap<u32, Option<CalleeInfo>>,
        sites: FxMap<(u32, SpecKey), Vec<(usize, u32, bool)>>,
    }

    let ops_ref = m.ops.as_slice();
    let bfo_ref = m.block_first_op.as_slice();
    let immut_data_ref = m.immut_data_items.as_slice();
    let func_frame_objs_ref = m.func_frame_objs.as_slice();
    let frame_objs_ref = m.frame_objs.as_slice();
    let fn_spans_ref = &fn_spans;
    let fn_bounds_ref = &fn_bounds;
    let is_block_start_ref = &is_block_start;

    let scan_chunk = |lo: usize, hi: usize| -> ChunkOut {
        let mut out = ChunkOut::default();
        let mut back_edges: Vec<(usize, usize)> = Vec::new();
        for &(_, caller_fid) in &fn_spans_ref[lo..hi] {
            let (f_lo, f_hi) = fn_bounds_ref[caller_fid as usize];
            if f_hi <= f_lo + 1 {
                continue;
            }
            let mut esc_computed = false;
            let mut esc_info: Option<CallerEscapeInfo<'_>> = None;

            back_edges.clear();
            for idx in (f_lo + 1)..f_hi {
                let op = ops_ref[idx];
                let tgt = match op.code {
                    OP_BR => op.a,
                    OP_JMPZ | OP_JMPNZ | OP_BR_OVF => op.b,
                    OP_JMP_EQ..=OP_JMP_SLE => op.d,
                    _ => continue,
                };
                if (tgt as usize) < orig_n_blocks {
                    let t_op = bfo_ref[tgt as usize] as usize;
                    if t_op > f_lo && t_op <= idx {
                        back_edges.push((t_op, idx));
                    }
                }
            }

            for i in (f_lo + 1)..f_hi {
                let op = ops_ref[i];
                if op.code == OP_FUNCADDR {
                    if (op.a as usize) < orig_n_funcs {
                        out.addr_taken.push(op.a);
                    }
                    continue;
                }
                if !matches!(op.code, OP_CALL | OP_TAILCALL) || op.flags != 0 {
                    continue;
                }
                let callee_fid = op.a;
                if (callee_fid as usize) >= orig_n_funcs
                    || callee_fid == entry_fid
                    || callee_fid == personality_fid
                {
                    continue;
                }
                out.direct_calls.push(callee_fid);
                if callee_fid == caller_fid {
                    continue;
                }
                let (c_lo, c_hi) = fn_bounds_ref[callee_fid as usize];
                let c_len = c_hi.saturating_sub(c_lo);
                if c_len < MIN_FUNC_CALLEE_OPS || c_len > max_callee_ops {
                    continue;
                }
                if i == f_lo + 1 || is_block_start_ref.get(i) {
                    continue;
                }

                let mut reg_arg: [Option<(usize, u32, u8)>; 8] = [None; 8];
                let mut reg_dup = 0u8;
                let mut j = i;
                while j > f_lo + 1 && !is_block_start_ref.get(j) {
                    let prev = ops_ref[j - 1];
                    match prev.code {
                        OP_ARG => {
                            let reg = (prev.flags & 7) as usize;
                            if prev.flags > 7 || prev.ty == TY_I128 {
                                reg_dup |= 1u8 << reg;
                                if prev.ty == TY_I128 && reg + 1 < 8 {
                                    reg_dup |= 1u8 << (reg + 1);
                                }
                            } else if reg_arg[reg].is_some() {
                                reg_dup |= 1u8 << reg;
                            } else {
                                reg_arg[reg] = Some((j - 1, prev.a, prev.ty));
                            }
                            j -= 1;
                        }
                        OP_ARGS => {
                            if prev.ty == TY_PTR && (prev.flags & 7) == 0 {
                                break;
                            }
                            reg_dup |= 1u8 << ((prev.flags & 7) as usize);
                            j -= 1;
                        }
                        OP_ARGF | OP_ARGSTK | OP_NOP => {
                            j -= 1;
                        }
                        _ => break,
                    }
                }
                if j == i {
                    continue;
                }

                let cinfo = out
                    .callee_cache
                    .entry(callee_fid)
                    .or_insert_with(|| inspect_callee(ops_ref, c_lo, c_hi, max_callee_ops));
                let Some(cinfo) = cinfo.as_ref() else {
                    continue;
                };
                let in_loop = back_edges.iter().any(|&(lo_b, hi_b)| i >= lo_b && i <= hi_b);

                let mut site_consts: [(u8, ConstArg, u8); 8] = [(0, ConstArg::Int(0, TY_I8), 0); 8];
                let mut n_sc = 0usize;

                for reg in 0..8usize {
                    if (reg_dup & (1u8 << reg)) != 0 {
                        continue;
                    }
                    let Some(pu) = cinfo.params[reg] else {
                        continue;
                    };
                    let Some((arg_idx, arg_slot, arg_ty)) = reg_arg[reg] else {
                        continue;
                    };
                    if !esc_computed {
                        esc_info = CallerEscapeInfo::analyze(
                            ops_ref,
                            func_frame_objs_ref,
                            frame_objs_ref,
                            caller_fid,
                            f_lo,
                            f_hi,
                        );
                        esc_computed = true;
                    }
                    let Some(carg) = trace_const_arg(
                        ops_ref,
                        is_block_start_ref,
                        f_lo,
                        arg_idx,
                        arg_slot,
                        arg_ty,
                        esc_info.as_ref(),
                        immut_data_ref,
                    ) else {
                        continue;
                    };
                    let (normalized, prio) = match carg {
                        ConstArg::Int(v, aty) => {
                            if !pu.feeds_branch_cmp
                                || !is_int_scalar_ty(pu.ty)
                                || ty_bytes(aty) < ty_bytes(pu.ty)
                                || c_len < MIN_SCALAR_CALLEE_OPS
                            {
                                continue;
                            }
                            (ConstArg::Int(mask_for_ty(v, pu.ty), pu.ty), 1u8)
                        }
                        ConstArg::Func(tfid) => {
                            if !pu.feeds_callind || !is_ptr_or_i64(pu.ty) {
                                continue;
                            }
                            (ConstArg::Func(tfid), 3u8)
                        }
                        ConstArg::Global { flags, off } => {
                            let ok_vtable = pu.feeds_vtable_callind && is_ptr_or_i64(pu.ty);
                            let ok_ro_load = (pu.feeds_load || pu.feeds_branch_cmp)
                                && is_ptr_or_i64(pu.ty)
                                && c_len >= MIN_SCALAR_CALLEE_OPS;
                            if !ok_vtable && !ok_ro_load {
                                continue;
                            }
                            (ConstArg::Global { flags, off }, if ok_vtable { 3u8 } else { 2u8 })
                        }
                    };
                    out.sites
                        .entry((callee_fid, SpecKey::One(reg as u8, normalized)))
                        .or_default()
                        .push((i, caller_fid, in_loop));
                    site_consts[n_sc] = (reg as u8, normalized, prio);
                    n_sc += 1;
                }

                if n_sc >= 2 {
                    let (mut a, mut b) = if n_sc == 2 {
                        (site_consts[0], site_consts[1])
                    } else {
                        let slice = &mut site_consts[..n_sc];
                        slice.sort_unstable_by(|x, y| y.2.cmp(&x.2).then_with(|| x.0.cmp(&y.0)));
                        (slice[0], slice[1])
                    };
                    if b.0 < a.0 {
                        std::mem::swap(&mut a, &mut b);
                    }
                    out.sites
                        .entry((callee_fid, SpecKey::Two(a.0, a.1, b.0, b.1)))
                        .or_default()
                        .push((i, caller_fid, in_loop));
                }
            }
        }
        out
    };

    let pool = concorde_cpu::shared_pool();
    let n_spans = fn_spans.len();
    let (callee_cache, sites) = if n_spans >= 256 && pool.threads() > 1 {
        let n_chunks = (pool.threads() * 4).min(n_spans.div_ceil(64)).max(2);
        let chunk_sz = n_spans.div_ceil(n_chunks);
        let slots: Vec<std::sync::Mutex<Option<ChunkOut>>> =
            (0..n_chunks).map(|_| std::sync::Mutex::new(None)).collect();
        pool.for_each_claimed(n_chunks, 1, |ci| {
            let lo = ci * chunk_sz;
            let hi = (lo + chunk_sz).min(n_spans);
            if lo < hi {
                let res = scan_chunk(lo, hi);
                *slots[ci].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            }
        });
        let mut callee_cache: FxMap<u32, Option<CalleeInfo>> = FxMap::default();
        let mut sites: FxMap<(u32, SpecKey), Vec<(usize, u32, bool)>> = FxMap::default();
        for slot in slots {
            let Some(ch) = slot.into_inner().unwrap_or_else(|e| e.into_inner()) else { continue };
            for f in ch.addr_taken {
                addr_taken_callee[f as usize] = true;
            }
            for f in ch.direct_calls {
                total_direct_calls[f as usize] = total_direct_calls[f as usize].saturating_add(1);
            }
            for (k, v) in ch.callee_cache {
                callee_cache.entry(k).or_insert(v);
            }
            for (k, mut v) in ch.sites {
                match sites.entry(k) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(v);
                    }
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        e.get_mut().append(&mut v);
                    }
                }
            }
        }
        (callee_cache, sites)
    } else {
        let ch = scan_chunk(0, n_spans);
        for f in ch.addr_taken {
            addr_taken_callee[f as usize] = true;
        }
        for f in ch.direct_calls {
            total_direct_calls[f as usize] = total_direct_calls[f as usize].saturating_add(1);
        }
        (ch.callee_cache, ch.sites)
    };

    if sites.is_empty() {
        return Vec::new();
    }

    // 4. Rank candidate specializations:
    //    - Tier 1 (`+2_000_000`): `Func -> OP_CALLIND` or `Global -> vtable OP_CALLIND` at `>= 1` site (unlocks
    //      direct devirtualization + inlining of callback/virtual method!)
    //    - Tier 2 (`+1_000_000`): Loop-nested call site (`loop_sites > 0`, eligible at `>= 1` site!)
    //    - Tier 3 (`+500_000`): All-callers-constant (`!addr_taken && site_count == total_direct_calls`, `>= 1` site ->
    //      original callee becomes dead and is stripped => negative/zero code size!)
    //    - Pair Synergy (`+250_000`): `SpecKey::Two` outranks either individual `SpecKey::One` on the same call sites
    //      so BOTH constant params land in ONE single clone!
    struct Candidate {
        callee_fid: u32,
        spec_key: SpecKey,
        is_devirt: bool,
        score: u64,
        call_sites: Vec<(usize, u32)>,
    }
    let mut cands: Vec<Candidate> = Vec::new();
    for ((callee_fid, spec_key), raw_sites) in sites {
        let n_sites = raw_sites.len() as u32;
        let loop_sites = raw_sites.iter().filter(|&&(_, _, in_loop)| in_loop).count() as u32;
        let all_callers = !addr_taken_callee[callee_fid as usize]
            && total_direct_calls[callee_fid as usize] > 0
            && n_sites == total_direct_calls[callee_fid as usize];
        let (spec_arr, n_specs) = spec_key.as_slice();
        let cinfo_ref = callee_cache.get(&callee_fid).and_then(|o| o.as_ref());
        let mut is_devirt = false;
        for &(reg, carg) in &spec_arr[..n_specs] {
            let feeds_vtable = cinfo_ref
                .and_then(|ci| ci.params[reg as usize])
                .is_some_and(|pu| pu.feeds_vtable_callind);
            if matches!(carg, ConstArg::Func(_)) || (matches!(carg, ConstArg::Global { .. }) && feeds_vtable) {
                is_devirt = true;
            }
        }
        if !is_devirt && !all_callers && loop_sites == 0 && n_sites < 2 {
            continue;
        }
        let (c_lo, c_hi) = fn_bounds[callee_fid as usize];
        let c_len = (c_hi - c_lo).max(1) as u64;
        let pair_bonus = if n_specs == 2 { 250_000u64 } else { 0 };
        let tier_bonus = (if is_devirt { 2_000_000u64 } else { 0 })
            + (if loop_sites > 0 { 1_000_000u64 } else { 0 })
            + (if all_callers { 500_000u64 } else { 0 })
            + pair_bonus;
        let score = tier_bonus
            + (loop_sites as u64) * 4096
            + (n_sites as u64) * 1024
            + (max_callee_ops as u64).saturating_sub(c_len);
        let call_sites = raw_sites.into_iter().map(|(ci, cf, _)| (ci, cf)).collect();
        cands.push(Candidate { callee_fid, spec_key, is_devirt, score, call_sites });
    }
    if cands.is_empty() {
        return Vec::new();
    }
    // Deterministic descending score sort with `(callee_fid, spec_key)` tie-breaker.
    cands.sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.callee_fid.cmp(&b.callee_fid))
            .then_with(|| a.spec_key.cmp_det(b.spec_key))
    });

    // 5. Build `blocks_by_callee` ONLY for selected candidate callees in a single scan of `block_first_op[0..orig_n_blocks]`.
    //    Track `planned_call_ops` so single-arg candidates shadowed by a winning `SpecKey::Two` pair never consume
    //    per-callee or crate clone budget!
    let mut selected_callees: FxMap<u32, Vec<u32>> = FxMap::default();
    let mut per_callee_planned: FxMap<u32, usize> = FxMap::default();
    let mut planned_call_ops: FxMap<usize, ()> = FxMap::default();
    let mut chosen_indices: Vec<usize> = Vec::new();
    for (idx, c) in cands.iter().enumerate() {
        if chosen_indices.len() >= max_total_clones {
            break;
        }
        if !c.call_sites.iter().any(|(ci, _)| !planned_call_ops.contains_key(ci)) {
            continue;
        }
        let per_cap = if aggressive {
            if c.is_devirt { MAX_DEVIRT_CLONES_PER_CALLEE_O3 } else { MAX_CLONES_PER_CALLEE_O3 }
        } else {
            MAX_CLONES_PER_CALLEE
        };
        let cnt = per_callee_planned.entry(c.callee_fid).or_insert(0);
        if *cnt >= per_cap {
            continue;
        }
        *cnt += 1;
        for &(ci, _) in &c.call_sites {
            planned_call_ops.insert(ci, ());
        }
        selected_callees.entry(c.callee_fid).or_default();
        chosen_indices.push(idx);
    }
    if chosen_indices.is_empty() {
        return Vec::new();
    }

    // Collect every block owned by any selected callee using binary search on `fn_spans`.
    {
        let bfo = m.block_first_op.as_slice();
        for blk in 0..orig_n_blocks {
            let b_op = bfo[blk] as usize;
            let p = fn_spans.partition_point(|&(lo, _)| lo < b_op);
            if p == 0 {
                continue;
            }
            let (f_lo, fid) = fn_spans[p - 1];
            if let Some(blks) = selected_callees.get_mut(&fid) {
                let (_, f_hi) = fn_bounds[fid as usize];
                if b_op > f_lo && b_op < f_hi {
                    blks.push(blk as u32);
                }
            }
        }
    }

    // 6. Emit clones and rewrite call sites.
    let mut spec_origins: Vec<(u32, u32)> = Vec::new();
    let mut rewritten_call_ops: FxMap<usize, ()> = FxMap::default();
    let mut dirty_callers: Vec<u32> = Vec::new();
    let mut n_func_clones = 0usize;
    let mut n_global_clones = 0usize;
    let mut n_scalar_clones = 0usize;
    let mut n_pair_clones = 0usize;
    let mut n_sites_rewritten = 0usize;

    for idx in chosen_indices {
        let c = &cands[idx];
        // Filter to call sites not already rewritten by a higher-priority specialization.
        let active_sites: Vec<(usize, u32)> = c
            .call_sites
            .iter()
            .copied()
            .filter(|(call_i, _)| !rewritten_call_ops.contains_key(call_i))
            .collect();
        if active_sites.is_empty() {
            continue;
        }
        let (c_lo, c_hi) = fn_bounds[c.callee_fid as usize];
        let fn_blks = &selected_callees[&c.callee_fid];
        let Some(spec_fid) = clone_specialized(
            m,
            c.callee_fid,
            c_lo,
            c_hi,
            c.spec_key,
            fn_blks,
            ops_cap,
            funcs_cap,
            blks_cap,
        ) else {
            continue;
        };

        spec_origins.push((spec_fid, c.callee_fid));
        match c.spec_key {
            SpecKey::Two(..) => n_pair_clones += 1,
            SpecKey::One(_, ConstArg::Func(_)) => n_func_clones += 1,
            SpecKey::One(_, ConstArg::Global { .. }) => n_global_clones += 1,
            SpecKey::One(_, ConstArg::Int(..)) => n_scalar_clones += 1,
        }

        let ops = m.ops.as_mut_slice();
        for (call_i, caller_fid) in active_sites {
            debug_assert!(matches!(ops[call_i].code, OP_CALL | OP_TAILCALL) && ops[call_i].a == c.callee_fid);
            ops[call_i].a = spec_fid;
            rewritten_call_ops.insert(call_i, ());
            dirty_callers.push(caller_fid);
            n_sites_rewritten += 1;
        }
    }

    // Forget every modified caller in `m.measured` so `strip::Funcs::reachable` re-scans its `OP_CALL` refs.
    if let Some(ms) = m.measured.as_mut() {
        dirty_callers.sort_unstable();
        dirty_callers.dedup();
        for caller_fid in dirty_callers {
            let (f_lo, _) = fn_bounds[caller_fid as usize];
            ms.forget(f_lo as u32);
        }
    }

    if std::env::var_os("CONCORDE_CONST_SPEC_STATS").is_some() {
        eprintln!(
            "concorde const_spec: aggressive={aggressive}, clones={} (pair={}, func={}, global={}, scalar={}), rewritten_sites={}",
            spec_origins.len(),
            n_pair_clones,
            n_func_clones,
            n_global_clones,
            n_scalar_clones,
            n_sites_rewritten,
        );
    }

    spec_origins
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::{OP_ADD, OP_ADDI, OP_SUB};
    use concorde_gpu::MetalContext;

    fn test_caps() -> Caps {
        Caps { ops: 8192, funcs: 256, blocks: 1024 }
    }

    /// Pads a function body with harmless arithmetic ops so it crosses `MIN_SCALAR_CALLEE_OPS`.
    fn pad_ops(b: &mut FuncBuilder<'_>, slot: u32, n: usize) {
        for _ in 0..n {
            b.imm(OP_ADDI, TY_I64, slot, slot, 0);
        }
    }

    #[test]
    fn const_spec_bool_flag_clones_and_executes_correctly() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // Callee `work(x: i64, flag: i8) -> i64`: if flag != 0 { x + 100 } else { x - 7 } (padded to >= 24 ops).
        let work = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, work, 0);
            let x = b.param(TY_I64, 0);
            let flag = b.param(TY_I8, 1);
            let b_true = b.new_block();
            let b_false = b.new_block();
            let res = b.slot(TY_I64);
            pad_ops(&mut b, x, 20);
            b.jmp_nz(flag, b_true);
            b.br(b_false);

            b.place(b_true);
            let k100 = b.konst_new(TY_I64, 100);
            b.bin(OP_ADD, TY_I64, res, x, k100);
            b.ret_val(TY_I64, res);

            b.place(b_false);
            let k7 = b.konst_new(TY_I64, 7);
            b.bin(OP_SUB, TY_I64, res, x, k7);
            b.ret_val(TY_I64, res);
            b.finish();
        }

        // Caller `entry(x: i64) -> i64`: calls `work(x, 1)` twice and `work(x, 0)` twice, returns sum.
        // Expected: 2*(x + 100) + 2*(x - 7) = 4*x + 186.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let c1 = b.konst_new(TY_I8, 1);
            let r1 = b.call(work, &[(TY_I64, x), (TY_I8, c1)], Some(TY_I64)).unwrap();
            let c1b = b.konst_new(TY_I8, 1);
            let r2 = b.call(work, &[(TY_I64, x), (TY_I8, c1b)], Some(TY_I64)).unwrap();
            let c0 = b.konst_new(TY_I8, 0);
            let r3 = b.call(work, &[(TY_I64, x), (TY_I8, c0)], Some(TY_I64)).unwrap();
            let c0b = b.konst_new(TY_I8, 0);
            let r4 = b.call(work, &[(TY_I64, x), (TY_I8, c0b)], Some(TY_I64)).unwrap();
            let s12 = b.bin_new(OP_ADD, TY_I64, r1, r2);
            let s34 = b.bin_new(OP_ADD, TY_I64, r3, r4);
            let tot = b.bin_new(OP_ADD, TY_I64, s12, s34);
            b.ret_val(TY_I64, tot);
            b.finish();
        }
        m.entry_func = entry.0;
        let orig_funcs = m.n_funcs;

        let origins = specialize_const_arg_calls(&mut m, false);
        assert_eq!(origins.len(), 2, "expected 2 specialized clones (flag=1 and flag=0), got {origins:?}");
        assert_eq!(m.n_funcs, orig_funcs + 2);
        assert!(origins.iter().all(|&(_, orig)| orig == work.0));

        // Verify every `OP_CALL` in `entry` now targets one of the specialized clones (NOT original `work`).
        let e_lo = m.func_first_op.as_slice()[entry.0 as usize] as usize;
        let mut spec_calls = 0usize;
        for op in &m.ops.as_slice()[e_lo + 1..] {
            if op.code == OP_PROLOGUE {
                break;
            }
            if op.code == OP_CALL {
                assert_ne!(op.a, work.0, "expected original call to be rewritten to specialized clone");
                spec_calls += 1;
            }
        }
        assert_eq!(spec_calls, 4);

        // Verify live ARM64 execution through reachability + O2 peephole + concorde-opt + JitImage.
        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            let sym = sym_hash("_entry");
            assert_eq!(jit.call_i64(sym, 10, 0).expect("jit call"), 4 * 10 + 186);
            assert_eq!(jit.call_i64(sym, -3, 0).expect("jit call"), 4 * (-3) + 186);
        }
    }

    #[test]
    fn const_spec_func_callback_devirtualizes_and_executes_correctly() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // Callback A: `a(x) = x + 11`
        let cb_a = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, cb_a, 0);
            let x = b.param(TY_I64, 0);
            let k = b.konst_new(TY_I64, 11);
            let r = b.bin_new(OP_ADD, TY_I64, x, k);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // Callback B: `b(x) = x + 37`
        let cb_b = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, cb_b, 0);
            let x = b.param(TY_I64, 0);
            let k = b.konst_new(TY_I64, 37);
            let r = b.bin_new(OP_ADD, TY_I64, x, k);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // Higher-order `apply(x: i64, f: fn(i64) -> i64) -> i64` (padded to >= 16 ops).
        let apply = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, apply, 0);
            let x = b.param(TY_I64, 0);
            let fp = b.param(TY_PTR, 1);
            pad_ops(&mut b, x, 14);
            let r = b.call_ind(fp, &[(TY_I64, x)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // Entry calls `apply(x, cb_a) + apply(x, cb_b)` -> `2*x + 48`.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let fa = b.slot(TY_PTR);
            b.func_addr(fa, cb_a);
            let r1 = b.call(apply, &[(TY_I64, x), (TY_PTR, fa)], Some(TY_I64)).unwrap();
            let fb = b.slot(TY_PTR);
            b.func_addr(fb, cb_b);
            let r2 = b.call(apply, &[(TY_I64, x), (TY_PTR, fb)], Some(TY_I64)).unwrap();
            let sum = b.bin_new(OP_ADD, TY_I64, r1, r2);
            b.ret_val(TY_I64, sum);
            b.finish();
        }
        m.entry_func = entry.0;

        let origins = specialize_const_arg_calls(&mut m, false);
        assert_eq!(origins.len(), 2, "expected 2 callback clones (cb_a and cb_b), got {origins:?}");
        // Verify each clone replaced `OP_PARAM(reg=1)` with `OP_FUNCADDR(cb_a)` / `OP_FUNCADDR(cb_b)`.
        let mut seen_targets = Vec::new();
        for &(spec_fid, orig_fid) in &origins {
            assert_eq!(orig_fid, apply.0);
            let s_lo = m.func_first_op.as_slice()[spec_fid as usize] as usize;
            let mut found_fa = None;
            for op in &m.ops.as_slice()[s_lo + 1..m.n_ops] {
                if op.code == OP_PROLOGUE {
                    break;
                }
                if op.code == OP_FUNCADDR {
                    found_fa = Some(op.a);
                }
            }
            seen_targets.push(found_fa.expect("expected OP_FUNCADDR in specialized clone"));
        }
        seen_targets.sort_unstable();
        assert_eq!(seen_targets, vec![cb_a.0, cb_b.0]);

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            let sym = sym_hash("_entry");
            assert_eq!(jit.call_i64(sym, 5, 0).expect("jit call"), 2 * 5 + 48);
            assert_eq!(jit.call_i64(sym, 100, 0).expect("jit call"), 2 * 100 + 48);
        }
    }

    #[test]
    fn const_spec_ignores_non_branching_param_and_aliased_slot() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();

        // Callee `plain_add(x: i64, k: i64) -> i64`: `k` never feeds a branch/compare or `OP_CALLIND`.
        let plain = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, plain, 0);
            let x = b.param(TY_I64, 0);
            let k = b.param(TY_I64, 1);
            pad_ops(&mut b, x, 24);
            let r = b.bin_new(OP_ADD, TY_I64, x, k);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // Callee `branch_on_flag` that DOES branch on `flag`, but caller takes `OP_FRAMEADDR` on `flag_slot` and
        // stores through a pointer before `OP_CALL`.
        let branchy = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, branchy, 0);
            let x = b.param(TY_I64, 0);
            let flag = b.param(TY_I8, 1);
            let bt = b.new_block();
            pad_ops(&mut b, x, 24);
            b.jmp_nz(flag, bt);
            b.ret_val(TY_I64, x);
            b.place(bt);
            let k1 = b.konst_new(TY_I64, 1);
            let r = b.bin_new(OP_ADD, TY_I64, x, k1);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let c5 = b.konst_new(TY_I64, 5);
            let r1 = b.call(plain, &[(TY_I64, x), (TY_I64, c5)], Some(TY_I64)).unwrap();

            // Escaped `flag_slot`: initialized to 0, then overwritten to 1 via `OP_STORE(OP_FRAMEADDR)`.
            let flag_slot = b.konst_new(TY_I8, 0);
            let ptr = b.slot(TY_PTR);
            b.frame_addr(ptr, flag_slot);
            let one = b.konst_new(TY_I8, 1);
            b.store(TY_I8, ptr, one, 0);
            let r2 = b.call(branchy, &[(TY_I64, r1), (TY_I8, flag_slot)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r2);
            b.finish();
        }
        m.entry_func = entry.0;

        let origins = specialize_const_arg_calls(&mut m, false);
        assert!(origins.is_empty(), "must NOT specialize non-branching param or aliased slot, got {origins:?}");
    }

    #[test]
    fn const_spec_remaps_landing_pad_preserving_catch_bit() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();

        let leaf = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, leaf, 0);
            let x = b.param(TY_I64, 0);
            b.ret_val(TY_I64, x);
            b.finish();
        }
        // Callee with a catching landing pad on an inner call and a branch on `flag`.
        let callee = m.declare_func();
        let orig_lpad_blk;
        {
            let mut b = FuncBuilder::new(&mut m, callee, 0);
            let x = b.param(TY_I64, 0);
            let flag = b.param(TY_I8, 1);
            let b_lpad = b.new_block();
            orig_lpad_blk = b_lpad.0;
            let b_done = b.new_block();
            pad_ops(&mut b, x, 20);
            b.jmp_nz(flag, b_done);
            b.unwind = (b_lpad.0 + 1) | LPAD_CATCH;
            let r = b.call(leaf, &[(TY_I64, x)], Some(TY_I64)).unwrap();
            b.unwind = 0;
            b.ret_val(TY_I64, r);

            b.place(b_lpad);
            b.trap();

            b.place(b_done);
            b.ret_val(TY_I64, x);
            b.finish();
        }
        // Sole caller passing constant `flag = 1`.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let c1 = b.konst_new(TY_I8, 1);
            let r = b.call(callee, &[(TY_I64, x), (TY_I8, c1)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        m.entry_func = entry.0;

        let origins = specialize_const_arg_calls(&mut m, false);
        assert_eq!(origins.len(), 1);
        let spec_fid = origins[0].0;
        let s_lo = m.func_first_op.as_slice()[spec_fid as usize] as usize;
        let mut found_lpad = None;
        for op in &m.ops.as_slice()[s_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            if op.code == OP_CALL && op.b != 0 {
                found_lpad = Some(op.b);
            }
        }
        let lpad = found_lpad.expect("expected remapped landing pad on inner OP_CALL");
        assert_ne!(lpad & LPAD_CATCH, 0, "LPAD_CATCH bit must be preserved");
        let new_blk = (lpad & !LPAD_CATCH) - 1;
        assert_ne!(new_blk, orig_lpad_blk, "landing pad block id must be remapped to fresh block");
        let new_blk_op = m.block_first_op.as_slice()[new_blk as usize] as usize;
        assert!(new_blk_op > s_lo && new_blk_op < m.n_ops, "remapped landing pad must point inside spec_fid");
    }

    #[test]
    fn const_spec_null_ptr_option_none_clones_and_executes_correctly() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // Callee `opt_ref(x: i64, opt_ptr: ptr) -> i64`: if opt_ptr == null { x + 55 } else { x - 9 }.
        let opt_ref = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, opt_ref, 0);
            let x = b.param(TY_I64, 0);
            let p = b.param(TY_PTR, 1);
            let b_null = b.new_block();
            let b_some = b.new_block();
            pad_ops(&mut b, x, 20);
            let zero = b.konst_new(TY_I64, 0);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, p, zero, b_null);
            b.br(b_some);

            b.place(b_null);
            let k55 = b.konst_new(TY_I64, 55);
            let r = b.bin_new(OP_ADD, TY_I64, x, k55);
            b.ret_val(TY_I64, r);

            b.place(b_some);
            let k9 = b.konst_new(TY_I64, 9);
            let r = b.bin_new(OP_SUB, TY_I64, x, k9);
            b.ret_val(TY_I64, r);
            b.finish();
        }

        // Caller `entry(x: i64) -> i64`: calls `opt_ref(x, null_ptr)` twice -> `2*(x + 55)`.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let np1 = b.konst_new(TY_PTR, 0);
            let r1 = b.call(opt_ref, &[(TY_I64, x), (TY_PTR, np1)], Some(TY_I64)).unwrap();
            let np2 = b.konst_new(TY_PTR, 0);
            let r2 = b.call(opt_ref, &[(TY_I64, x), (TY_PTR, np2)], Some(TY_I64)).unwrap();
            let sum = b.bin_new(OP_ADD, TY_I64, r1, r2);
            b.ret_val(TY_I64, sum);
            b.finish();
        }
        m.entry_func = entry.0;

        let origins = specialize_const_arg_calls(&mut m, false);
        assert_eq!(origins.len(), 1, "expected 1 clone for Option<&T>::None (null TY_PTR), got {origins:?}");
        assert_eq!(origins[0].1, opt_ref.0);

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            let sym = sym_hash("_entry");
            assert_eq!(jit.call_i64(sym, 7, 0).expect("jit call"), 2 * (7 + 55));
        }
    }

    #[test]
    fn wave112_const_spec_global_vtable_and_rodata_specializes_and_rejects_mutable_data() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // Method `mul3(x: i64) -> i64 { x * 3 }`.
        let mul3 = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, mul3, 0);
            let x = b.param(TY_I64, 0);
            let k3 = b.konst_new(TY_I64, 3);
            let r = b.bin_new(concorde_codegen::opcodes::OP_MUL, TY_I64, x, k3);
            b.ret_val(TY_I64, r);
            b.finish();
        }

        // Install an immutable vtable in `m.data` (recorded in `m.immut_data_items`) with `mul3` at +0,
        // a rodata constant `u64 = 100` in `m.rodata`, and a MUTABLE `u64 = 5` in `m.data` (NOT in `immut_data_items`).
        let vtable_off = m.add_data(&[0u8; 8], 8);
        m.add_reloc(vtable_off, concorde_codegen::ir::RelocTarget::Func(mul3), 0);
        m.immut_data_items.push((vtable_off, 8));

        let mut_off = m.add_data(&5i64.to_le_bytes(), 8);
        let ro_off = m.add_rodata(&100i64.to_le_bytes(), 8);

        // 1. Vtable-dispatch callee `call_vt(x: i64, vt: *const VTable) -> i64` (>= 16 ops):
        //    Loads fn ptr from `vt+0`, calls indirectly with `x`.
        let call_vt = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, call_vt, 0);
            let x = b.param(TY_I64, 0);
            let vt = b.param(TY_PTR, 1);
            pad_ops(&mut b, x, 14);
            let fptr = b.slot(TY_PTR);
            b.load(TY_PTR, fptr, vt, 0);
            let res = b.call_ind(fptr, &[(TY_I64, x)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, res);
            b.finish();
        }

        // 2. Rodata/static-load callee `add_static(x: i64, p: *const i64) -> i64` (>= 24 ops):
        let add_static = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, add_static, 0);
            let x = b.param(TY_I64, 0);
            let p = b.param(TY_PTR, 1);
            pad_ops(&mut b, x, 20);
            let v = b.slot(TY_I64);
            b.load(TY_I64, v, p, 0);
            let res = b.bin_new(OP_ADD, TY_I64, x, v);
            b.ret_val(TY_I64, res);
            b.finish();
        }

        // Entry calls:
        //  - `call_vt(x, &VTABLE)` (1 site, vtable devirt -> MUST specialize!)
        //  - `add_static(x, &RO_100)` twice (2 sites, rodata -> MUST specialize!)
        //  - `add_static(x, &MUT_5)` twice (mutable data NOT in `immut_data_items` -> MUST NOT specialize!)
        // Expected: `3*x + (x + 100) + (x + 100) + (x + 5) + (x + 5) = 7*x + 210`.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);

            let vt_p = b.slot(TY_PTR);
            b.global_addr(vt_p, false, vtable_off);
            let r_vt = b.call(call_vt, &[(TY_I64, x), (TY_PTR, vt_p)], Some(TY_I64)).unwrap();

            let ro_p1 = b.slot(TY_PTR);
            b.global_addr(ro_p1, true, ro_off);
            let r_ro1 = b.call(add_static, &[(TY_I64, x), (TY_PTR, ro_p1)], Some(TY_I64)).unwrap();

            let ro_p2 = b.slot(TY_PTR);
            b.global_addr(ro_p2, true, ro_off);
            let r_ro2 = b.call(add_static, &[(TY_I64, x), (TY_PTR, ro_p2)], Some(TY_I64)).unwrap();

            let mut_p1 = b.slot(TY_PTR);
            b.global_addr(mut_p1, false, mut_off);
            let r_mut1 = b.call(add_static, &[(TY_I64, x), (TY_PTR, mut_p1)], Some(TY_I64)).unwrap();

            let mut_p2 = b.slot(TY_PTR);
            b.global_addr(mut_p2, false, mut_off);
            let r_mut2 = b.call(add_static, &[(TY_I64, x), (TY_PTR, mut_p2)], Some(TY_I64)).unwrap();

            let s1 = b.bin_new(OP_ADD, TY_I64, r_vt, r_ro1);
            let s2 = b.bin_new(OP_ADD, TY_I64, s1, r_ro2);
            let s3 = b.bin_new(OP_ADD, TY_I64, s2, r_mut1);
            let tot = b.bin_new(OP_ADD, TY_I64, s3, r_mut2);
            b.ret_val(TY_I64, tot);
            b.finish();
        }
        m.entry_func = entry.0;

        let origins = specialize_const_arg_calls(&mut m, true);
        assert_eq!(origins.len(), 2, "expected exactly 2 clones (vtable + rodata; mutable data rejected), got {origins:?}");
        assert!(origins.iter().any(|&(_, orig)| orig == call_vt.0), "call_vt must specialize on immutable vtable");
        assert!(origins.iter().any(|&(_, orig)| orig == add_static.0), "add_static must specialize on rodata");

        // Verify the `call_vt` clone contains `OP_GLOBALADDR(flags=0, vtable_off)` and the `add_static` clone contains
        // `OP_GLOBALADDR(flags=1, ro_off)`.
        for &(spec, orig) in &origins {
            let slo = m.func_first_op.as_slice()[spec as usize] as usize;
            let mut found = false;
            for op in &m.ops.as_slice()[slo + 1..m.n_ops] {
                if op.code == OP_PROLOGUE {
                    break;
                }
                if op.code == OP_GLOBALADDR {
                    if orig == call_vt.0 && op.flags == 0 && op.a == vtable_off {
                        found = true;
                    }
                    if orig == add_static.0 && op.flags == 1 && op.a == ro_off {
                        found = true;
                    }
                }
            }
            assert!(found, "specialized clone {spec} of {orig} must embed OP_GLOBALADDR");
        }

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O3, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            assert_eq!(jit.call_i64(sym_hash("_entry"), 10, 0).expect("jit call"), 7 * 10 + 210);
        }
    }

    #[test]
    fn wave112_const_spec_o3_scales_per_callee_budget_and_prioritizes_loop_nested_sites() {
        let ctx = MetalContext::host_only();
        // Entry has 4 distinct constant modes calling `dispatch(x, mode)`:
        // - mode = 1, 2, 3 each called 2× outside any loop
        // - mode = 99 called ONLY ONCE, inside a loop (`for i in 0..n { acc = dispatch(acc, 99); }`)!
        // At `-O2` (`aggressive = false`, `MAX_CLONES_PER_CALLEE = 2`): mode=99 MUST beat cold modes (loop priority!)
        // and total clones == 2.
        // At `-O3` (`aggressive = true`, `MAX_CLONES_PER_CALLEE_O3 = 4`): ALL 4 modes are specialized!
        let build_module = || {
            let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
            m.record_frame_objs = true;
            let disp = m.declare_func();
            {
                let mut b = FuncBuilder::new(&mut m, disp, 0);
                let x = b.param(TY_I64, 0);
                let mode = b.param(TY_I64, 1);
                pad_ops(&mut b, x, 20);
                let k0 = b.konst_new(TY_I64, 0);
                let b_nz = b.new_block();
                b.jmp_cmp(concorde_codegen::opcodes::OP_JMP_NE, TY_I64, mode, k0, b_nz);
                b.ret_val(TY_I64, x);
                b.place(b_nz);
                let r = b.bin_new(OP_ADD, TY_I64, x, mode);
                b.ret_val(TY_I64, r);
                b.finish();
            }
            let entry = m.declare_func();
            {
                let mut b = FuncBuilder::new(&mut m, entry, 0);
                let n = b.param(TY_I64, 0);
                let acc = b.konst_new(TY_I64, 0);
                for mode_val in [1u64, 2, 3] {
                    for _ in 0..2 {
                        let km = b.konst_new(TY_I64, mode_val);
                        let r = b.call(disp, &[(TY_I64, acc), (TY_I64, km)], Some(TY_I64)).unwrap();
                        b.copy(TY_I64, acc, r);
                    }
                }
                // Loop: `i = 0; while i < n { acc = disp(acc, 99); i += 1; }`
                let i = b.konst_new(TY_I64, 0);
                let k1 = b.konst_new(TY_I64, 1);
                let b_hdr = b.new_block();
                let b_done = b.new_block();
                b.br(b_hdr);
                b.place(b_hdr);
                b.jmp_cmp(OP_JMP_SLE, TY_I64, n, i, b_done);
                let k99 = b.konst_new(TY_I64, 99);
                let r = b.call(disp, &[(TY_I64, acc), (TY_I64, k99)], Some(TY_I64)).unwrap();
                b.copy(TY_I64, acc, r);
                let i_next = b.bin_new(OP_ADD, TY_I64, i, k1);
                b.copy(TY_I64, i, i_next);
                b.br(b_hdr);
                b.place(b_done);
                b.ret_val(TY_I64, acc);
                b.finish();
            }
            m.entry_func = entry.0;
            (m, disp, entry)
        };

        // 1. Default (`-O2`): capped at 2 clones, and loop-nested `mode = 99` MUST be one of the 2 chosen!
        let (mut m_o2, disp_o2, _) = build_module();
        let origins_o2 = specialize_const_arg_calls(&mut m_o2, false);
        assert_eq!(origins_o2.len(), 2, "-O2 caps per-callee clones at 2");
        let mut saw_99 = false;
        for &(spec, orig) in &origins_o2 {
            assert_eq!(orig, disp_o2.0);
            let slo = m_o2.func_first_op.as_slice()[spec as usize] as usize;
            for op in &m_o2.ops.as_slice()[slo + 1..m_o2.n_ops] {
                if op.code == OP_PROLOGUE {
                    break;
                }
                if op.code == OP_CONST && op.a == 99 && op.b == 0 {
                    saw_99 = true;
                }
            }
        }
        assert!(saw_99, "loop-nested call site (mode=99) MUST outrank cold 2-site modes");

        // 2. Aggressive (`-O3`): per-callee budget scales to 4 -> all 4 modes specialized & execute live on ARM64 JIT!
        let (mut m_o3, _, entry_o3) = build_module();
        let origins_o3 = specialize_const_arg_calls(&mut m_o3, true);
        assert_eq!(origins_o3.len(), 4, "-O3 scales per-callee budget to 4 clones");

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m_o3.names = vec![Box::default(); m_o3.n_funcs];
            m_o3.names[entry_o3.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m_o3);
            crate::peephole::optimize_and_prune_reachable(
                &mut m_o3,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O3, false),
            );
            let mut jit = JitImage::load(&m_o3, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            // Cold sites add `2*(1+2+3) = 12`, loop adds `n * 99`.
            assert_eq!(jit.call_i64(sym_hash("_entry"), 3, 0).expect("jit call"), 12 + 3 * 99);
        }
    }

    #[test]
    fn wave113_const_spec_multi_arg_pair_specializes_both_params_in_one_clone() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // 1. Rodata byte slice `&[u8]` = b"ABCD" (`ro_off`, `len = 4`) + callee `sum_prefix(x, ptr, len)`:
        //    if len == 0 { x } else { x + *(ptr as *const u8) + len }
        let ro_off = m.add_rodata(b"ABCD", 4);
        let sum_prefix = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, sum_prefix, 0);
            let x = b.param(TY_I64, 0);
            let ptr = b.param(TY_PTR, 1);
            let len = b.param(TY_I64, 2);
            pad_ops(&mut b, x, 20);
            let b_nz = b.new_block();
            b.jmp_nz(len, b_nz);
            b.ret_val(TY_I64, x);
            b.place(b_nz);
            let b0 = b.slot(TY_I8);
            b.load(TY_I8, b0, ptr, 0);
            let b0_64 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, b0_64, b0, 0);
            let s1 = b.bin_new(OP_ADD, TY_I64, x, b0_64);
            let s2 = b.bin_new(OP_ADD, TY_I64, s1, len);
            b.ret_val(TY_I64, s2);
            b.finish();
        }

        // 2. Vtable + flag pair callee `vt_flag(x, vt, flag)`:
        //    if flag != 0 { (vt.method)(x) } else { x + 1 }
        let add10 = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, add10, 0);
            let x = b.param(TY_I64, 0);
            let k10 = b.konst_new(TY_I64, 10);
            let r = b.bin_new(OP_ADD, TY_I64, x, k10);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        let vt_off = m.add_data(&[0u8; 8], 8);
        m.add_reloc(vt_off, concorde_codegen::ir::RelocTarget::Func(add10), 0);
        m.immut_data_items.push((vt_off, 8));

        let vt_flag = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, vt_flag, 0);
            let x = b.param(TY_I64, 0);
            let vt = b.param(TY_PTR, 1);
            let flag = b.param(TY_I8, 2);
            pad_ops(&mut b, x, 20);
            let b_call = b.new_block();
            b.jmp_nz(flag, b_call);
            let k1 = b.konst_new(TY_I64, 1);
            let r_no = b.bin_new(OP_ADD, TY_I64, x, k1);
            b.ret_val(TY_I64, r_no);
            b.place(b_call);
            let fp = b.slot(TY_PTR);
            b.load(TY_PTR, fp, vt, 0);
            let r_yes = b.call_ind(fp, &[(TY_I64, x)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r_yes);
            b.finish();
        }

        // Entry calls `sum_prefix(x, &b"ABCD", 4)` AND `vt_flag(x, &VT, 1)`.
        // Expected: `(x + 65 + 4) + (x + 10) = 2*x + 79`.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let p_ro = b.slot(TY_PTR);
            b.global_addr(p_ro, true, ro_off);
            let k4 = b.konst_new(TY_I64, 4);
            let r1 = b.call(sum_prefix, &[(TY_I64, x), (TY_PTR, p_ro), (TY_I64, k4)], Some(TY_I64)).unwrap();

            let p_vt = b.slot(TY_PTR);
            b.global_addr(p_vt, false, vt_off);
            let k1 = b.konst_new(TY_I8, 1);
            let r2 = b.call(vt_flag, &[(TY_I64, x), (TY_PTR, p_vt), (TY_I8, k1)], Some(TY_I64)).unwrap();

            let tot = b.bin_new(OP_ADD, TY_I64, r1, r2);
            b.ret_val(TY_I64, tot);
            b.finish();
        }
        m.entry_func = entry.0;

        let origins = specialize_const_arg_calls(&mut m, true);
        assert_eq!(origins.len(), 2, "expected exactly 2 combined pair clones (1 per callee), got {origins:?}");

        // Verify BOTH clones eliminated BOTH reg 1 AND reg 2 `OP_PARAM`s (leaving ONLY reg 0 `OP_PARAM`)!
        for &(spec, _) in &origins {
            let slo = m.func_first_op.as_slice()[spec as usize] as usize;
            let mut param_regs = Vec::new();
            let mut saw_global = false;
            let mut saw_const = false;
            for op in &m.ops.as_slice()[slo + 1..m.n_ops] {
                if op.code == OP_PROLOGUE {
                    break;
                }
                if op.code == OP_PARAM {
                    param_regs.push(op.flags & 7);
                } else if op.code == OP_GLOBALADDR {
                    saw_global = true;
                } else if op.code == OP_CONST && (op.a == 4 || op.a == 1) {
                    saw_const = true;
                }
            }
            assert_eq!(param_regs, vec![0], "pair clone {spec} must materialize BOTH reg 1 and reg 2!");
            assert!(saw_global && saw_const, "pair clone {spec} must embed BOTH OP_GLOBALADDR and OP_CONST");
        }

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O3, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            assert_eq!(jit.call_i64(sym_hash("_entry"), 10, 0).expect("jit call"), 2 * 10 + 79);
        }
    }

    #[test]
    fn wave115_copyn_fat_str_slice_pair_and_select_specialization_live_jit() {
        use concorde_codegen::opcodes::OP_SELECT;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // Constant `&'static [u8]` rodata literal `"ABCD"` (65 + 66 + 67 + 68 = 266).
        let ro_off = m.add_rodata(b"ABCD", 1);

        // Callee 1: `hash_str(seed: i64, ptr: *const u8 [x1], len: i64 [x2]) -> i64`:
        // reads bytes from `(ptr, len)` (exact `W16` `&str` ABI!).
        let hash_str = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, hash_str, 0);
            let seed = b.param(TY_I64, 0);
            let ptr = b.param(TY_I64, 1);
            let len = b.param(TY_I64, 2);
            let acc = b.slot(TY_I64);
            let idx = b.slot(TY_I64);
            let k0 = b.konst_new(TY_I64, 0);
            let k1 = b.konst_new(TY_I64, 1);
            b.copy(TY_I64, acc, seed);
            b.copy(TY_I64, idx, k0);
            // Pad op count >= MIN_SCALAR_CALLEE_OPS (24) cleanly via a loop over `0..len`.
            let (l_hd, l_end) = (b.new_block(), b.new_block());
            b.br(l_hd);
            b.place(l_hd);
            b.jmp_cmp(OP_JMP_SLE, TY_I64, len, idx, l_end);
            let p_i = b.bin_new(OP_ADD, TY_I64, ptr, idx);
            let byte = b.slot(TY_I8);
            b.op(OP_LOAD, TY_I8, 0, byte, p_i, 0);
            let bw = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, bw, byte, 0);
            let acc1 = b.bin_new(OP_ADD, TY_I64, acc, bw);
            let acc2 = b.bin_new(OP_ADD, TY_I64, acc1, k0);
            let acc3 = b.bin_new(OP_ADD, TY_I64, acc2, k0);
            let acc4 = b.bin_new(OP_ADD, TY_I64, acc3, k0);
            let acc5 = b.bin_new(OP_ADD, TY_I64, acc4, k0);
            let acc6 = b.bin_new(OP_ADD, TY_I64, acc5, k0);
            let acc7 = b.bin_new(OP_ADD, TY_I64, acc6, k0);
            let acc8 = b.bin_new(OP_ADD, TY_I64, acc7, k0);
            b.copy(TY_I64, acc, acc8);
            let idx1 = b.bin_new(OP_ADD, TY_I64, idx, k1);
            b.copy(TY_I64, idx, idx1);
            b.br(l_hd);
            b.place(l_end);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Callee 2: branchless `OP_SELECT` controlled by `flag: i8 [x1]` (no branches, only `OP_SELECT`!).
        let pick_sel = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, pick_sel, 0);
            let x = b.param(TY_I64, 0);
            let flag = b.param(TY_I8, 1);
            let k1 = b.konst_new(TY_I64, 1);
            let k2 = b.konst_new(TY_I64, 2);
            let k3 = b.konst_new(TY_I64, 3);
            let t1 = b.bin_new(OP_ADD, TY_I64, x, k1);
            let t2 = b.bin_new(OP_ADD, TY_I64, t1, k2);
            let t3 = b.bin_new(OP_ADD, TY_I64, t2, k3);
            let t4 = b.bin_new(OP_ADD, TY_I64, t3, k1);
            let t5 = b.bin_new(OP_ADD, TY_I64, t4, k2);
            let t6 = b.bin_new(OP_ADD, TY_I64, t5, k3);
            let t7 = b.bin_new(OP_ADD, TY_I64, t6, k1);
            let t8 = b.bin_new(OP_ADD, TY_I64, t7, k2);
            let t9 = b.bin_new(OP_ADD, TY_I64, t8, k3);
            let t10 = b.bin_new(OP_ADD, TY_I64, t9, k1);
            let t11 = b.bin_new(OP_ADD, TY_I64, t10, k2);
            let t12 = b.bin_new(OP_ADD, TY_I64, t11, k3);
            let t13 = b.bin_new(OP_ADD, TY_I64, t12, k1);
            let t14 = b.bin_new(OP_ADD, TY_I64, t13, k2);
            let t15 = b.bin_new(OP_ADD, TY_I64, t14, k3);
            let t16 = b.bin_new(OP_ADD, TY_I64, t15, k1);
            let t17 = b.bin_new(OP_ADD, TY_I64, t16, k2);
            let t18 = b.bin_new(OP_ADD, TY_I64, t17, k3);
            let t19 = b.bin_new(OP_ADD, TY_I64, t18, k1);
            let t20 = b.bin_new(OP_ADD, TY_I64, t19, k2);
            let t21 = b.bin_new(OP_ADD, TY_I64, t20, k3);
            let res = b.slot(TY_I64);
            // `OP_SELECT(sub=1)`: `res = (flag != 0) ? t21 : 0` (21 adds = 7 * 6 = 42 -> x + 42)
            b.op(OP_SELECT, TY_I64, 1, res, flag, t21);
            b.ret_val(TY_I64, res);
            b.finish();
        }

        // Caller builds a 16-byte `&'static str` local `(ro_off, 4)`, copies it via `OP_COPYN(16)` into a staging
        // slot (exact lowering shape for `let s = "ABCD"; hash_str(x, s)`), and calls both callees!
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);

            let fat_local = b.slot_bytes(16, 8);
            b.global_addr(fat_local, true, ro_off);
            let k4 = b.konst_new(TY_I64, 4);
            b.copy(TY_I64, fat_local + 8, k4);

            let fat_stage = b.slot_bytes(16, 8);
            b.op(OP_COPYN, TY_I8, 0, fat_stage, fat_local, 16);

            let r1 = b
                .call(hash_str, &[(TY_I64, x), (TY_I64, fat_stage), (TY_I64, fat_stage + 8)], Some(TY_I64))
                .unwrap();

            let k1_i8 = b.konst_new(TY_I8, 1);
            let r2 = b.call(pick_sel, &[(TY_I64, x), (TY_I8, k1_i8)], Some(TY_I64)).unwrap();

            let tot = b.bin_new(OP_ADD, TY_I64, r1, r2);
            b.ret_val(TY_I64, tot);
            b.finish();
        }
        m.entry_func = entry.0;

        let origins = specialize_const_arg_calls(&mut m, true);
        assert_eq!(origins.len(), 2, "expected 2 specialized clones (fat-str pair + OP_SELECT), got {origins:?}");

        // Verify `hash_str` clone materialized BOTH reg 1 (`OP_GLOBALADDR`) and reg 2 (`OP_CONST 4`) through `OP_COPYN`!
        let &(str_spec, _) = origins.iter().find(|&&(_, o)| o == hash_str.0).expect("hash_str must specialize");
        let slo = m.func_first_op.as_slice()[str_spec as usize] as usize;
        let mut param_regs = Vec::new();
        for op in &m.ops.as_slice()[slo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            if op.code == OP_PARAM {
                param_regs.push(op.flags & 7);
            }
        }
        assert_eq!(param_regs, vec![0], "hash_str pair clone must materialize BOTH ptr (r1) and len (r2) through OP_COPYN!");

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O3, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            // r1 = x + (65+66+67+68) = x + 266; r2 = x + 7*(1+2+3) = x + 42 => 2*x + 308
            assert_eq!(jit.call_i64(sym_hash("_entry"), 10, 0).expect("jit call"), 328);
            assert_eq!(jit.call_i64(sym_hash("_entry"), 100, 0).expect("jit call"), 508);
        }
    }
}
