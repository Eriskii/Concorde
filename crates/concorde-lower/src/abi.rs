//! The internal calling convention (our own, `LOWER.md`): every value of at most 8 bytes travels as one 64-bit word
//! (raw bytes), at most 16 bytes as an `I128` (two registers), anything larger by pointer to a caller-made copy;
//! results larger than 16 bytes use a hidden first pointer argument (sret); zero-sized values are dropped.

use crate::ty::TL;
use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::builder_ext::{Place, arg_places};
use concorde_codegen::ir::{FuncId, Slot};
use concorde_codegen::opcodes::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Abi {
    Zst,
    W8,
    W16,
    Ind,
}

impl Abi {
    pub fn of(t: &TL) -> Abi {
        match t.size {
            0 => Abi::Zst,
            1..=8 => Abi::W8,
            9..=16 => Abi::W16,
            _ => Abi::Ind,
        }
    }
}

/// Internal-convention return-value ABI:
/// - Always `Zst` (`0B`), `W8` (`1..=8B` in `x0`/`rax`), `W16` (`9..=16B` in `x0:x1`/`rax:rdx`).
/// - When `fast_reg_ret` is enabled (`-O1+`, outside `ceval`), returns up to `64B` (`W24..=W64`, covering `Vec`,
///   `String`, `Result`, 48B Nushell `Value`, `Result<Value, ShellError>` / `Option<Value>`, and `rustc` `Result`s)
///   in `x0..=x7` on AArch64 (and up to `32B` `W24..=W32` on x86_64), eliminating hidden `sret` stack slots and copies
///   across closed-world internal calls.
/// - Anything larger (or `> 16B` when `!fast_reg_ret`) uses a hidden first `sret` pointer (`Ind`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RetAbi {
    Zst,
    W8,
    W16,
    W24,
    W32,
    W40,
    W48,
    W56,
    W64,
    Ind,
}

impl RetAbi {
    #[inline]
    pub fn of_arch(t: &TL, fast_reg_ret: bool, is_x86: bool) -> RetAbi {
        Self::of_size_arch(t.size, fast_reg_ret, is_x86)
    }

    #[cfg(test)]
    #[inline]
    pub fn of_size(size: u32, fast_reg_ret: bool) -> RetAbi {
        Self::of_size_arch(size, fast_reg_ret, false)
    }

    #[inline]
    pub fn of_size_arch(size: u32, fast_reg_ret: bool, is_x86: bool) -> RetAbi {
        match size {
            0 => RetAbi::Zst,
            1..=8 => RetAbi::W8,
            9..=16 => RetAbi::W16,
            17..=24 if fast_reg_ret => RetAbi::W24,
            25..=32 if fast_reg_ret => RetAbi::W32,
            33..=40 if fast_reg_ret && !is_x86 => RetAbi::W40,
            41..=48 if fast_reg_ret && !is_x86 => RetAbi::W48,
            49..=56 if fast_reg_ret && !is_x86 => RetAbi::W56,
            57..=64 if fast_reg_ret && !is_x86 => RetAbi::W64,
            _ => RetAbi::Ind,
        }
    }

    #[inline]
    pub fn is_multi_word(self) -> bool {
        matches!(self, RetAbi::W24 | RetAbi::W32 | RetAbi::W40 | RetAbi::W48 | RetAbi::W56 | RetAbi::W64)
    }

    #[inline]
    pub fn words(self) -> u32 {
        match self {
            RetAbi::Zst | RetAbi::Ind => 0,
            RetAbi::W8 => 1,
            RetAbi::W16 => 2,
            RetAbi::W24 => 3,
            RetAbi::W32 => 4,
            RetAbi::W40 => 5,
            RetAbi::W48 => 6,
            RetAbi::W56 => 7,
            RetAbi::W64 => 8,
        }
    }
}

/// Internal-convention parameter-passing class for one argument slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArgAbi {
    Zst,
    W8,
    W16,
    /// `17..=24B` passed directly in 3 consecutive GPRs (`x{k}..=x{k+2}`) when `k + 3 <= fast_cap`.
    W24,
    /// `25..=32B` passed directly in 4 consecutive GPRs (`x{k}..=x{k+3}`) when `k + 4 <= fast_cap`.
    W32,
    /// `33..=40B` passed directly in 5 consecutive GPRs (`x{k}..=x{k+4}`) when `k + 5 <= fast_cap`.
    W40,
    /// `41..=48B` passed directly in 6 consecutive GPRs (`x{k}..=x{k+5}`) when `k + 6 <= fast_cap` (e.g. 48B `Value`).
    W48,
    /// Passed by pointer (`TY_PTR`) to a caller-owned copy (`> 48B`, `> 16B` when `!fast_reg_arg`, or `17..=48B`
    /// that would overflow `fast_cap`).
    Ind,
}

/// Maximum GPR slots (`x0..=x5`) used by selective non-escaping `ArgAbi::{W24..W48}` so trailing parameters never
/// spill to stack and register pressure stays low.
pub const FAST_ARG_MAX_GPRS: u32 = 6;

impl ArgAbi {
    /// Classifies a parameter of byte size `size` given the next free GPR index `next_gpr` (`0..=8`) and whether
    /// `17..=48B` multi-word register arguments are enabled (`fast_reg_arg`: AArch64 `-O1+` outside `ceval`).
    /// Updates `next_gpr` identically on both caller and callee sides (matching `builder_ext::arg_places`!).
    #[inline]
    pub fn next_for_size(size: u32, fast_reg_arg: bool, is_x86: bool, next_gpr: &mut u32) -> ArgAbi {
        Self::next_for_size_capped(size, fast_reg_arg, is_x86, 8, next_gpr)
    }

    /// Like [`ArgAbi::next_for_size`], capping `ArgAbi::{W24..W48}` register allocation at `fast_max_gprs` (e.g.
    /// [`FAST_ARG_MAX_GPRS`] = `6` for selective non-escaping register args, `8` for global `CONCORDE_FAST_REG_ARG=1`).
    #[inline]
    pub fn next_for_size_capped(
        size: u32,
        fast_reg_arg: bool,
        is_x86: bool,
        fast_max_gprs: u32,
        next_gpr: &mut u32,
    ) -> ArgAbi {
        let max_gprs = if is_x86 { 6 } else { 8 };
        let fast_cap = fast_max_gprs.min(max_gprs);
        match size {
            0 => ArgAbi::Zst,
            1..=8 => {
                if *next_gpr < max_gprs {
                    *next_gpr += 1;
                }
                ArgAbi::W8
            }
            9..=16 => {
                if *next_gpr + 2 <= max_gprs {
                    *next_gpr += 2;
                } else if !is_x86 {
                    // Matches `builder_ext::arg_places`: an I128 that doesn't fit in `x7` closes `x7`.
                    *next_gpr = max_gprs;
                }
                ArgAbi::W16
            }
            17..=24 if fast_reg_arg && !is_x86 && *next_gpr + 3 <= fast_cap => {
                *next_gpr += 3;
                ArgAbi::W24
            }
            25..=32 if fast_reg_arg && !is_x86 && *next_gpr + 4 <= fast_cap => {
                *next_gpr += 4;
                ArgAbi::W32
            }
            33..=40 if fast_reg_arg && !is_x86 && *next_gpr + 5 <= fast_cap => {
                *next_gpr += 5;
                ArgAbi::W40
            }
            41..=48 if fast_reg_arg && !is_x86 && *next_gpr + 6 <= fast_cap => {
                *next_gpr += 6;
                ArgAbi::W48
            }
            _ => {
                if *next_gpr < max_gprs {
                    *next_gpr += 1;
                }
                ArgAbi::Ind
            }
        }
    }

    #[inline]
    pub fn reg_words(self) -> u32 {
        match self {
            ArgAbi::W24 => 3,
            ArgAbi::W32 => 4,
            ArgAbi::W40 => 5,
            ArgAbi::W48 => 6,
            _ => 0,
        }
    }

    /// Maps non-multi-word classes back to legacy [`Abi`] for `nonnull` / pointer-alias queries.
    #[inline]
    pub fn scalar_abi(self) -> Option<Abi> {
        match self {
            ArgAbi::W8 => Some(Abi::W8),
            ArgAbi::W16 => Some(Abi::W16),
            ArgAbi::Ind => Some(Abi::Ind),
            ArgAbi::Zst | ArgAbi::W24 | ArgAbi::W32 | ArgAbi::W40 | ArgAbi::W48 => None,
        }
    }
}

/// Incoming parameter IR descriptor for [`emit_params_planned`]: either a standard IR scalar/pair type (`TY_I64`,
/// `TY_PTR`, `TY_I128`) or a contiguous `3`-/`4`-word (`24B`/`32B`) register-passed aggregate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParamIr {
    Ty(u8),
    Words(u32),
}

/// Receives internal-convention parameters (including contiguous `24B`/`32B` `Words(3|4)` multi-register aggregates
/// allocated as a single `frame_objs` slot!) and returns `(slots, max_frame_end)`.
pub fn emit_params_planned(b: &mut FuncBuilder<'_>, is_x86: bool, params: &[ParamIr]) -> (Vec<Slot>, u32) {
    if is_x86 || !params.iter().any(|p| matches!(p, ParamIr::Words(_))) {
        let mut tys_arr = [0u8; 16];
        let mut tys_vec = Vec::new();
        let tys: &[u8] = if params.len() <= tys_arr.len() {
            for (i, p) in params.iter().enumerate() {
                tys_arr[i] = match *p {
                    ParamIr::Ty(t) => t,
                    ParamIr::Words(_) => unreachable!("Words only on AArch64"),
                };
            }
            &tys_arr[..params.len()]
        } else {
            tys_vec.reserve(params.len());
            for p in params {
                let ParamIr::Ty(t) = *p else { unreachable!("Words only on AArch64") };
                tys_vec.push(t);
            }
            &tys_vec
        };
        let slots = emit_params_for(b, is_x86, tys);
        let mut top = 0u32;
        for (&s, &ty) in slots.iter().zip(tys) {
            top = top.max(s.saturating_add(crate::place::tsize(ty)));
        }
        return (slots, top);
    }

    // AArch64 with at least one `Words(3|4)` register-passed aggregate: mirror `builder_ext::arg_places` exactly,
    // emitting all register `OP_PARAM`s before any `OP_PARAMSTK`s so incoming GPRs are captured before any scratch use.
    let mut places: Vec<Place> = Vec::with_capacity(params.len());
    let (mut k, mut off) = (0u32, 0u32);
    for &p in params {
        let w = match p {
            ParamIr::Ty(TY_I128) => 2,
            ParamIr::Ty(_) => 1,
            ParamIr::Words(w) => w,
        };
        if k + w <= 8 {
            places.push(Place::Reg(k as u8));
            k += w;
        } else {
            debug_assert!(!matches!(p, ParamIr::Words(_)), "ParamIr::Words must fit in x0..=x7");
            k = 8;
            places.push(Place::Stack(off));
            off += 8 * w;
        }
    }
    let mut slots: Vec<Slot> = Vec::with_capacity(params.len());
    let mut top = 0u32;
    for &p in params {
        let (s, sz) = match p {
            ParamIr::Ty(ty) => (b.slot(ty), crate::place::tsize(ty)),
            ParamIr::Words(w) => {
                let bytes = w * 8;
                (b.slot_bytes(bytes, 8), bytes)
            }
        };
        top = top.max(s.saturating_add(sz));
        slots.push(s);
    }
    for (i, (&p, &pl)) in params.iter().zip(&places).enumerate() {
        if let Place::Reg(r) = pl {
            match p {
                ParamIr::Ty(TY_I128) => {
                    b.op(OP_PARAM, TY_I64, r as u16, slots[i], 0, 0);
                    b.op(OP_PARAM, TY_I64, (r + 1) as u16, slots[i] + 8, 0, 0);
                }
                ParamIr::Ty(ty) => {
                    b.op(OP_PARAM, ty, r as u16, slots[i], 0, 0);
                }
                ParamIr::Words(w) => {
                    for j in 0..w {
                        b.op(OP_PARAM, TY_I64, (r as u32 + j) as u16, slots[i] + 8 * j, 0, 0);
                    }
                }
            }
        }
    }
    for (i, (&p, &pl)) in params.iter().zip(&places).enumerate() {
        if let Place::Stack(soff) = pl {
            match p {
                ParamIr::Ty(TY_I128) => {
                    b.op(OP_PARAMSTK, TY_I64, 0, slots[i], 16 + soff, 0);
                    b.op(OP_PARAMSTK, TY_I64, 0, slots[i] + 8, 24 + soff, 0);
                }
                ParamIr::Ty(ty) => {
                    b.op(OP_PARAMSTK, ty, 0, slots[i], 16 + soff, 0);
                }
                ParamIr::Words(_) => unreachable!("ParamIr::Words only travels in x0..=x7"),
            }
        }
    }
    (slots, top)
}

/// Internal argument placement parameterized by target architecture:
/// - AArch64 (`!is_x86`): 8 GPR arg regs (`x0..x7`), identical to `concorde_codegen::builder_ext::arg_places`.
/// - x86_64 (`is_x86`): 6 GPR arg regs (`0..=5`: `rdi, rsi, rdx, rcx, r8, r9`); a 16-byte `TY_I128` at `k == 5`
///   spills both words together to the stack without consuming `r9` (`k = 5`).
pub fn arg_places_for(is_x86: bool, tys: &[u8]) -> (Vec<Place>, u32) {
    if !is_x86 {
        return arg_places(tys);
    }
    let (mut k, mut off) = (0u32, 0u32);
    let mut v = Vec::with_capacity(tys.len());
    for &ty in tys {
        let w = if ty == TY_I128 { 2 } else { 1 };
        if k + w <= 6 {
            v.push(Place::Reg(k as u8));
            k += w;
        } else {
            if w == 1 {
                k = 6;
            }
            v.push(Place::Stack(off));
            off += 8 * w;
        }
    }
    (v, off)
}

/// Emits internal-convention argument moves (`OP_ARG` `0..=5` + `OP_ARGSTK`) on `x86_64`.
fn emit_args_x86(b: &mut FuncBuilder<'_>, args: &[(u8, Slot)], out_args: u32) {
    let tys: Vec<u8> = args.iter().map(|a| a.0).collect();
    let (places, stack) = arg_places_for(true, &tys);
    assert!(
        stack <= out_args,
        "call needs {stack} B of outgoing stack arguments, {out_args} reserved"
    );
    for (&(ty, s), pl) in args.iter().zip(places) {
        match pl {
            Place::Reg(k) => {
                if ty == TY_I128 {
                    b.op(OP_ARG, TY_I64, k as u16, 0, s, 0);
                    b.op(OP_ARG, TY_I64, (k + 1) as u16, 0, s + 8, 0);
                } else {
                    b.op(OP_ARG, ty, k as u16, 0, s, 0);
                }
            }
            Place::Stack(off) => {
                if ty == TY_I128 {
                    b.op(OP_ARGSTK, TY_I64, 0, 0, s, off);
                    b.op(OP_ARGSTK, TY_I64, 0, 0, s + 8, off + 8);
                } else {
                    b.op(OP_ARGSTK, ty, 0, 0, s, off);
                }
            }
        }
    }
}

fn result_slot_x86(b: &mut FuncBuilder<'_>, ret: Option<u8>) -> Option<Slot> {
    ret.map(|ty| {
        let d = b.slot(ty);
        if ty == TY_I128 {
            b.op(OP_RETVAL, TY_I64, 0, d, 0, 0);
            b.op(OP_RETVAL, TY_I64, 1, d + 8, 0, 0);
        } else {
            b.op(OP_RETVAL, ty, 0, d, 0, 0);
        }
        d
    })
}

/// Receives internal-convention parameters into new slots (`0..=7` on AArch64, `0..=5` on x86_64).
pub fn emit_params_for(b: &mut FuncBuilder<'_>, is_x86: bool, tys: &[u8]) -> Vec<Slot> {
    if !is_x86 {
        return b.params(tys);
    }
    let (places, _) = arg_places_for(true, tys);
    let slots: Vec<Slot> = tys.iter().map(|&t| b.slot(t)).collect();
    for (i, (&ty, pl)) in tys.iter().zip(&places).enumerate() {
        if let Place::Reg(k) = *pl {
            if ty == TY_I128 {
                b.op(OP_PARAM, TY_I64, k as u16, slots[i], 0, 0);
                b.op(OP_PARAM, TY_I64, (k + 1) as u16, slots[i] + 8, 0, 0);
            } else {
                b.op(OP_PARAM, ty, k as u16, slots[i], 0, 0);
            }
        }
    }
    for (i, (&ty, pl)) in tys.iter().zip(&places).enumerate() {
        if let Place::Stack(off) = *pl {
            if ty == TY_I128 {
                b.op(OP_PARAMSTK, TY_I64, 0, slots[i], 16 + off, 0);
                b.op(OP_PARAMSTK, TY_I64, 0, slots[i] + 8, 24 + off, 0);
            } else {
                b.op(OP_PARAMSTK, ty, 0, slots[i], 16 + off, 0);
            }
        }
    }
    slots
}

/// Emits a direct internal-convention call (`0..=7` regs on AArch64, `0..=5` regs on x86_64).
pub fn emit_call_for(b: &mut FuncBuilder<'_>, is_x86: bool, f: FuncId, args: &[(u8, Slot)], ret: Option<u8>) -> Option<Slot> {
    emit_call_for_limit(b, is_x86, crate::fx::out_args_for(is_x86), f, args, ret)
}

/// Like [`emit_call_for`], checking x86_64 outgoing stack arguments against `out_args` (dynamic retry limit).
pub fn emit_call_for_limit(
    b: &mut FuncBuilder<'_>,
    is_x86: bool,
    out_args: u32,
    f: FuncId,
    args: &[(u8, Slot)],
    ret: Option<u8>,
) -> Option<Slot> {
    if !is_x86 {
        return b.call(f, args, ret);
    }
    emit_args_x86(b, args, out_args);
    b.op(OP_CALL, TY_I64, 0, 0, f.0, b.unwind);
    result_slot_x86(b, ret)
}

/// Emits an indirect internal-convention call (`0..=7` regs on AArch64, `0..=5` regs on x86_64).
#[cfg(test)]
pub fn emit_call_ind_for(
    b: &mut FuncBuilder<'_>,
    is_x86: bool,
    ptr: Slot,
    args: &[(u8, Slot)],
    ret: Option<u8>,
) -> Option<Slot> {
    emit_call_ind_for_limit(b, is_x86, crate::fx::out_args_for(is_x86), ptr, args, ret)
}

/// Emits an indirect internal-convention call, checking x86_64 outgoing stack arguments against `out_args`.
pub fn emit_call_ind_for_limit(
    b: &mut FuncBuilder<'_>,
    is_x86: bool,
    out_args: u32,
    ptr: Slot,
    args: &[(u8, Slot)],
    ret: Option<u8>,
) -> Option<Slot> {
    if !is_x86 {
        return b.call_ind(ptr, args, ret);
    }
    emit_args_x86(b, args, out_args);
    b.op(OP_CALLIND, TY_I64, 0, 0, ptr, b.unwind);
    result_slot_x86(b, ret)
}

/// Emits a direct internal-convention tail call (all args in regs `0..=7` on AArch64, `0..=5` on x86_64).
pub fn emit_tail_call_for(b: &mut FuncBuilder<'_>, is_x86: bool, f: FuncId, args: &[(u8, Slot)]) {
    if !is_x86 {
        b.tail_call(f, args);
        return;
    }
    emit_args_x86(b, args, crate::fx::OUT_ARGS_X86);
    b.op(OP_TAILCALL, TY_I64, 0, 0, f.0, 0);
}

/// Emits an indirect internal-convention tail call.
pub fn emit_tail_call_ind_for(b: &mut FuncBuilder<'_>, is_x86: bool, ptr: Slot, args: &[(u8, Slot)]) {
    if !is_x86 {
        b.tail_call_ind(ptr, args);
        return;
    }
    emit_args_x86(b, args, crate::fx::OUT_ARGS_X86);
    b.op(OP_TAILCALLIND, TY_I64, 0, 0, ptr, 0);
}

/// Pure, zero-allocation escape & leaf analysis on `tb`: returns a `u16` bitmask of parameter indices `i < 16`
/// proven safe & profitable for selective `ArgAbi::{W24, W32}` register passing.
/// Requires a compact, true-leaf function (`body.len() <= 128`, ZERO calls/format-args in the body, non-async/gen)
/// whose parameter is either a flat `PAT_TUPLE` of simple `PAT_IDENT`s or a simple binding used strictly via
/// unadjusted field projections (`E_FIELD`/`E_TUPLE_FIELD`) or direct return — eliminating `#2429`'s non-leaf
/// `OP_COPYN`/`match`/cross-call prologue `stp` spills (`lower_qpath`, `fully_perform`, `lower_ty_alloc`, `InterpCx`,
/// `discr_range_of_repr`, `lex_token_trees`).
pub fn non_escaping_param_mask(tb: &concorde_check::typed::TypedBody) -> u16 {
    use concorde_check::ast::{NONE, k};
    use concorde_resolve::consts::res;

    let n_params = tb.params.len();
    let body = &tb.body;
    if n_params == 0 || n_params > 16 || body.is_empty() || body.len() > 128 {
        return 0;
    }
    let Some(root_block) = body.children(0).filter(|&c| body.kind[c as usize] == k::E_BLOCK).last() else {
        return 0;
    };
    if body.flags[root_block as usize] & (k::F_ASYNC | k::F_GEN) != 0 {
        return 0;
    }
    let Some(params_node) = body.first_of(0, k::PARAMS) else {
        return 0;
    };

    // Strict leaf gate: any call or format_args in the body risks spilling 3..4 parameter GPRs across calls or
    // taking `OP_FRAMEADDR` when forwarding sub-aggregates (`#2429`).
    let body_start = root_block as usize;
    let body_end = (body.end(root_block) as usize).min(body.len());
    for u in body_start..body_end {
        if matches!(body.kind[u], k::E_CALL | k::E_METHOD | k::E_FORMAT_ARGS) {
            return 0;
        }
    }

    let is_flat_ident_tuple = |pat: u32| -> bool {
        if body.kind[pat as usize] != k::PAT_TUPLE {
            return false;
        }
        let mut count = 0usize;
        for c in body.children(pat) {
            let ci = c as usize;
            let kd = body.kind[ci];
            if kd == k::ATTR {
                continue;
            }
            if kd != k::PAT_IDENT
                || (body.flags[ci] & (k::F_PAT_REF | k::F_HAS_SUB)) != 0
                || tb.bm.get(ci).copied().unwrap_or(0) != 0
                || tb.padj.contains_key(&c)
                || tb.pderef.contains_key(&c)
            {
                return false;
            }
            count += 1;
        }
        count >= 2 && count <= 4
    };

    let mut eligible: u16 = 0;
    let mut binding_node = [NONE; 16];
    let mut use_count = [0u16; 16];
    let mut param_count = 0usize;
    for c in body.children(params_node) {
        let ci = c as usize;
        let kd = body.kind[ci];
        if kd == k::ATTR {
            continue;
        }
        if param_count >= n_params {
            return 0;
        }
        let i = param_count;
        param_count += 1;
        if kd == k::SELF_PARAM {
            if (body.flags[ci] & (k::F_REF | k::F_SELF_PIN)) == 0 {
                binding_node[i] = c;
                eligible |= 1u16 << i;
            }
        } else if kd == k::PARAM {
            if (body.flags[ci] & k::F_VARIADIC) != 0 {
                return 0;
            }
            let Some(pat) = body.first_kid(c) else {
                continue;
            };
            let pi = pat as usize;
            match body.kind[pi] {
                k::PAT_IDENT => {
                    if (body.flags[pi] & (k::F_PAT_REF | k::F_HAS_SUB)) == 0
                        && tb.bm.get(pi).copied().unwrap_or(0) == 0
                        && body.alias.get(pi).copied().unwrap_or(NONE) == NONE
                    {
                        binding_node[i] = pat;
                        eligible |= 1u16 << i;
                    }
                }
                k::PAT_TUPLE if is_flat_ident_tuple(pat) => {
                    eligible |= 1u16 << i;
                    use_count[i] = 1;
                }
                _ => {}
            }
        }
    }
    if param_count != n_params || eligible == 0 {
        return 0;
    }

    // Disqualify any parameter captured by a closure or aliased by an or-pattern.
    for cl in &tb.closures {
        for cap in &cl.caps {
            for (i, &b) in binding_node.iter().enumerate().take(n_params) {
                if b != NONE && cap.var == b {
                    eligible &= !(1u16 << i);
                }
            }
        }
    }
    for &al in &body.alias {
        if al != NONE {
            for (i, &b) in binding_node.iter().enumerate().take(n_params) {
                if b == al {
                    eligible &= !(1u16 << i);
                }
            }
        }
    }
    if eligible == 0 {
        return 0;
    }

    let in_loop_or_closure = |mut u: u32| -> bool {
        for _ in 0..64 {
            let p = body.parent.get(u as usize).copied().unwrap_or(NONE);
            if p == NONE || (p as usize) >= body.len() {
                return false;
            }
            if matches!(body.kind[p as usize], k::E_LOOP | k::E_WHILE | k::E_FOR | k::E_CLOSURE) {
                return true;
            }
            if p == root_block {
                return false;
            }
            u = p;
        }
        true
    };

    let has_adj = |u: u32| -> bool {
        tb.adj.get(&u).is_some_and(|a| !a.is_empty()) || tb.coerce_to.contains_key(&u)
    };

    let root_tail = body.children(root_block).filter(|&c| body.kind[c as usize] != k::ATTR).last();

    for u in body_start..body_end {
        let kd = body.kind[u];
        if !matches!(kd, k::E_PATH | k::E_FIELD_INIT) {
            continue;
        }
        let r = body.res[u];
        if res::class(r) != res::LOCAL {
            continue;
        }
        let v = res::payload(r);
        let Some(i) = binding_node[..n_params].iter().position(|&b| b == v) else {
            continue;
        };
        if (eligible & (1u16 << i)) == 0 {
            continue;
        }
        use_count[i] = use_count[i].saturating_add(1);
        let u32_u = u as u32;
        if kd == k::E_FIELD_INIT || has_adj(u32_u) || in_loop_or_closure(u32_u) {
            eligible &= !(1u16 << i);
            continue;
        }

        // Walk up transparent parens and field projections (`v.a.b`).
        let mut top = u32_u;
        let mut saw_field = false;
        let mut bad = false;
        for _ in 0..16 {
            let p = body.parent.get(top as usize).copied().unwrap_or(NONE);
            if p == NONE || (p as usize) >= body.len() {
                break;
            }
            match body.kind[p as usize] {
                k::E_PAREN => {
                    if has_adj(p) {
                        bad = true;
                        break;
                    }
                    top = p;
                }
                k::E_FIELD | k::E_TUPLE_FIELD if body.first_kid(p) == Some(top) => {
                    saw_field = true;
                    if has_adj(p) {
                        bad = true;
                        break;
                    }
                    top = p;
                }
                _ => break,
            }
        }
        if bad {
            eligible &= !(1u16 << i);
            continue;
        }

        let parent = body.parent.get(top as usize).copied().unwrap_or(NONE);
        if parent == NONE || (parent as usize) >= body.len() {
            eligible &= !(1u16 << i);
            continue;
        }
        let pk = body.kind[parent as usize];
        let safe = if saw_field {
            match pk {
                k::E_REF | k::E_FORMAT_ARGS | k::E_MATCH | k::E_LET | k::STMT_LET => false,
                k::E_ASSIGN | k::E_ASSIGN_OP | k::E_INDEX | k::E_METHOD if body.first_kid(parent) == Some(top) => false,
                _ => true,
            }
        } else {
            match pk {
                k::E_RETURN if body.first_kid(parent) == Some(top) => true,
                k::E_BLOCK if parent == root_block && root_tail == Some(top) => true,
                _ => false,
            }
        };
        if !safe {
            eligible &= !(1u16 << i);
        }
    }

    // Drop simple-binding params with 0 uses (avoid loading 3..4 dead regs in caller).
    for (i, &cnt) in use_count.iter().enumerate().take(n_params) {
        if cnt == 0 {
            eligible &= !(1u16 << i);
        }
    }
    eligible
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x86_64_arg_places_caps_at_6_gprs_and_spills_i128_without_consuming_r9() {
        // 5 i64s occupy regs 0..=4 (`rdi..r8`); an i128 does not fit in (5,6) so it spills to stack[0..16]
        // without consuming reg 5 (`r9`), allowing a subsequent i64 to take reg 5!
        let tys = [TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I128, TY_I64, TY_I64];
        let (pl, stk) = arg_places_for(true, &tys);
        assert_eq!(
            pl,
            vec![
                Place::Reg(0),
                Place::Reg(1),
                Place::Reg(2),
                Place::Reg(3),
                Place::Reg(4),
                Place::Stack(0),
                Place::Reg(5),
                Place::Stack(16),
            ]
        );
        assert_eq!(stk, 24);
    }

    #[test]
    fn wave100_ret_abi_w24_w32_boundaries() {
        assert_eq!(RetAbi::of_size(0, false), RetAbi::Zst);
        assert_eq!(RetAbi::of_size(0, true), RetAbi::Zst);
        for sz in 1..=8 {
            assert_eq!(RetAbi::of_size(sz, false), RetAbi::W8);
            assert_eq!(RetAbi::of_size(sz, true), RetAbi::W8);
            assert_eq!(RetAbi::of_size(sz, true).words(), 1);
            assert!(!RetAbi::of_size(sz, true).is_multi_word());
        }
        for sz in 9..=16 {
            assert_eq!(RetAbi::of_size(sz, false), RetAbi::W16);
            assert_eq!(RetAbi::of_size(sz, true), RetAbi::W16);
            assert_eq!(RetAbi::of_size(sz, true).words(), 2);
            assert!(!RetAbi::of_size(sz, true).is_multi_word());
        }
        for sz in 17..=24 {
            assert_eq!(RetAbi::of_size(sz, false), RetAbi::Ind);
            assert_eq!(RetAbi::of_size(sz, true), RetAbi::W24);
            assert_eq!(RetAbi::of_size(sz, true).words(), 3);
            assert!(RetAbi::of_size(sz, true).is_multi_word());
            assert_eq!(RetAbi::of_size_arch(sz, true, true), RetAbi::W24);
        }
        for sz in 25..=32 {
            assert_eq!(RetAbi::of_size(sz, false), RetAbi::Ind);
            assert_eq!(RetAbi::of_size(sz, true), RetAbi::W32);
            assert_eq!(RetAbi::of_size(sz, true).words(), 4);
            assert!(RetAbi::of_size(sz, true).is_multi_word());
            assert_eq!(RetAbi::of_size_arch(sz, true, true), RetAbi::W32);
        }
        // Wave 120 (`FTLC #5`): AArch64 widens `RetAbi` to `W40` (`x0..=x4`) and `W48` (`x0..=x5`, 48B Nushell `Value`);
        // x86_64 stays capped at `W24`/`W32` (`33+ -> Ind`).
        for sz in 33..=40 {
            assert_eq!(RetAbi::of_size(sz, false), RetAbi::Ind);
            assert_eq!(RetAbi::of_size(sz, true), RetAbi::W40);
            assert_eq!(RetAbi::of_size(sz, true).words(), 5);
            assert!(RetAbi::of_size(sz, true).is_multi_word());
            assert_eq!(RetAbi::of_size_arch(sz, true, true), RetAbi::Ind);
        }
        for sz in 41..=48 {
            assert_eq!(RetAbi::of_size(sz, false), RetAbi::Ind);
            assert_eq!(RetAbi::of_size(sz, true), RetAbi::W48);
            assert_eq!(RetAbi::of_size(sz, true).words(), 6);
            assert!(RetAbi::of_size(sz, true).is_multi_word());
            assert_eq!(RetAbi::of_size_arch(sz, true, true), RetAbi::Ind);
        }
        for sz in 49..=56 {
            assert_eq!(RetAbi::of_size(sz, false), RetAbi::Ind);
            assert_eq!(RetAbi::of_size(sz, true), RetAbi::W56);
            assert_eq!(RetAbi::of_size(sz, true).words(), 7);
            assert!(RetAbi::of_size(sz, true).is_multi_word());
            assert_eq!(RetAbi::of_size_arch(sz, true, true), RetAbi::Ind);
        }
        for sz in 57..=64 {
            assert_eq!(RetAbi::of_size(sz, false), RetAbi::Ind);
            assert_eq!(RetAbi::of_size(sz, true), RetAbi::W64);
            assert_eq!(RetAbi::of_size(sz, true).words(), 8);
            assert!(RetAbi::of_size(sz, true).is_multi_word());
            assert_eq!(RetAbi::of_size_arch(sz, true, true), RetAbi::Ind);
        }
        for sz in [65, 72, 80, 128, 1024] {
            assert_eq!(RetAbi::of_size(sz, false), RetAbi::Ind);
            assert_eq!(RetAbi::of_size(sz, true), RetAbi::Ind);
            assert_eq!(RetAbi::of_size(sz, true).words(), 0);
            assert!(!RetAbi::of_size(sz, true).is_multi_word());
        }
    }

    #[test]
    fn wave120_arg_abi_w40_w48_selective_and_packing() {
        // 1. 48B Nushell `Value` as param 0 fits in `x0..=x5` under `FAST_ARG_MAX_GPRS == 6`.
        let mut g = 0u32;
        assert_eq!(ArgAbi::next_for_size_capped(48, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W48);
        assert_eq!(g, 6);
        assert_eq!(ArgAbi::W48.reg_words(), 6);
        // Trailing scalar still gets `x6` (zero stack spill!).
        assert_eq!(ArgAbi::next_for_size_capped(8, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W8);
        assert_eq!(g, 7);

        // 2. `(8B, 40B)` -> `W8(x0) + W40(x1..=x5)` exact fit (`g == 6`), while `(8B, 48B)` degrades to `Ind(x1)` (1+6=7 > 6).
        let mut g = 0u32;
        assert_eq!(ArgAbi::next_for_size_capped(8, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W8);
        assert_eq!(ArgAbi::next_for_size_capped(40, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W40);
        assert_eq!(g, 6);
        assert_eq!(ArgAbi::W40.reg_words(), 5);

        let mut g = 0u32;
        assert_eq!(ArgAbi::next_for_size_capped(8, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W8);
        assert_eq!(ArgAbi::next_for_size_capped(48, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::Ind);
        assert_eq!(g, 2);

        // 3. Disabled on x86_64 and when `fast_reg_arg == false`.
        for &(fast, is_x86) in &[(false, false), (true, true), (false, true)] {
            for sz in [33, 40, 41, 48] {
                let mut g = 0u32;
                assert_eq!(ArgAbi::next_for_size(sz, fast, is_x86, &mut g), ArgAbi::Ind);
                assert_eq!(g, 1);
            }
        }

        // 4. `emit_params_planned` allocates ONE contiguous 48B `frame_objs` slot for `Words(6)` in `x0..=x5`.
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_gpu::MetalContext;
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
        let f = m.declare_func();
        let mut fb = FuncBuilder::new(&mut m, f, 0);
        fb.enable_frame_objs();
        let pirs = [ParamIr::Words(6), ParamIr::Ty(TY_I64)];
        let (slots, top) = emit_params_planned(&mut fb, false, &pirs);
        assert_eq!(slots.len(), 2);
        assert!(top >= slots[1] + 8);
        let objs = fb.recorded_frame_objs().to_vec();
        fb.ret();
        fb.finish();
        assert!(objs.contains(&(slots[0], 48)), "W48 param 0 must be one contiguous 48B frame_obj: {objs:?}");
        let reg_params: Vec<(u16, u32)> = m.ops.as_slice()[..m.n_ops]
            .iter()
            .filter(|o| o.code == OP_PARAM)
            .map(|o| (o.flags & 7, o.d))
            .collect();
        assert_eq!(
            reg_params,
            vec![
                (0, slots[0]),
                (1, slots[0] + 8),
                (2, slots[0] + 16),
                (3, slots[0] + 24),
                (4, slots[0] + 32),
                (5, slots[0] + 40),
                (6, slots[1]),
            ]
        );
    }

    #[test]
    fn wave101_arg_abi_w24_w32_packing_overflow_and_x86_guard() {
        // 1. Exact fit: W24 (x0..x2) + W32 (x3..x6) + W8 (x7) -> all 8 GPRs filled, zero stack args.
        let mut g = 0u32;
        assert_eq!(ArgAbi::next_for_size(20, true, false, &mut g), ArgAbi::W24);
        assert_eq!(g, 3);
        assert_eq!(ArgAbi::next_for_size(28, true, false, &mut g), ArgAbi::W32);
        assert_eq!(g, 7);
        assert_eq!(ArgAbi::next_for_size(8, true, false, &mut g), ArgAbi::W8);
        assert_eq!(g, 8);

        // 2. Overflow degradation: W24 (x0..x2) + W24 (x3..x5) + W24 (-> Ind in x6!) + W8 (x7!) + W24 (-> Ind on stack).
        let mut g = 0u32;
        assert_eq!(ArgAbi::next_for_size(24, true, false, &mut g), ArgAbi::W24);
        assert_eq!(ArgAbi::next_for_size(17, true, false, &mut g), ArgAbi::W24);
        assert_eq!(g, 6);
        assert_eq!(ArgAbi::next_for_size(24, true, false, &mut g), ArgAbi::Ind);
        assert_eq!(g, 7);
        assert_eq!(ArgAbi::next_for_size(4, true, false, &mut g), ArgAbi::W8);
        assert_eq!(g, 8);
        assert_eq!(ArgAbi::next_for_size(24, true, false, &mut g), ArgAbi::Ind);
        assert_eq!(g, 8);

        // 3. Hidden sret (`g = 1`) + W32 (`x1..x4`) + W24 (`x5..x7`) + Zst (no GPR consumed).
        let mut g = 1u32;
        assert_eq!(ArgAbi::next_for_size(0, true, false, &mut g), ArgAbi::Zst);
        assert_eq!(g, 1);
        assert_eq!(ArgAbi::next_for_size(32, true, false, &mut g), ArgAbi::W32);
        assert_eq!(g, 5);
        assert_eq!(ArgAbi::next_for_size(24, true, false, &mut g), ArgAbi::W24);
        assert_eq!(g, 8);

        // 4. I128 at x7 closes x7 (`arg_places` parity) -> subsequent W24 degrades to Ind on stack.
        let mut g = 7u32;
        assert_eq!(ArgAbi::next_for_size(16, true, false, &mut g), ArgAbi::W16);
        assert_eq!(g, 8);
        assert_eq!(ArgAbi::next_for_size(24, true, false, &mut g), ArgAbi::Ind);

        // 5. Disabled on `-O0`/`ceval` (`fast_reg_arg = false`) AND on x86_64 (`is_x86 = true`).
        for &(fast, is_x86) in &[(false, false), (true, true), (false, true)] {
            for sz in [17, 20, 24, 25, 28, 32] {
                let mut g = 0u32;
                assert_eq!(ArgAbi::next_for_size(sz, fast, is_x86, &mut g), ArgAbi::Ind);
                assert_eq!(g, 1);
            }
        }

        // 6. `emit_params_planned` allocates ONE contiguous 24B/32B `frame_objs` slot per `Words(3|4)` param
        //    and emits `OP_PARAM` in exact `x0..=x7` registers + `OP_PARAMSTK` for stack spillover.
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_gpu::MetalContext;
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
        let f = m.declare_func();
        let mut fb = FuncBuilder::new(&mut m, f, 0);
        fb.enable_frame_objs();
        let pirs = [ParamIr::Words(3), ParamIr::Words(3), ParamIr::Ty(TY_PTR), ParamIr::Ty(TY_I64), ParamIr::Ty(TY_PTR)];
        let (slots, top) = emit_params_planned(&mut fb, false, &pirs);
        assert_eq!(slots.len(), 5);
        assert!(top >= slots[4] + 8);
        let objs = fb.recorded_frame_objs().to_vec();
        fb.ret();
        fb.finish();
        assert!(objs.contains(&(slots[0], 24)), "W24 param 0 must be one contiguous 24B frame_obj: {objs:?}");
        assert!(objs.contains(&(slots[1], 24)), "W24 param 1 must be one contiguous 24B frame_obj: {objs:?}");
        let ops = &m.ops.as_slice()[..m.n_ops];
        // Params 0 (`x0..x2`), 1 (`x3..x5`), 2 (`x6`), 3 (`x7`) via OP_PARAM; param 4 via OP_PARAMSTK at [x29+16].
        let reg_params: Vec<(u16, u32)> = ops
            .iter()
            .filter(|o| o.code == OP_PARAM)
            .map(|o| (o.flags & 7, o.d))
            .collect();
        assert_eq!(
            reg_params,
            vec![
                (0, slots[0]),
                (1, slots[0] + 8),
                (2, slots[0] + 16),
                (3, slots[1]),
                (4, slots[1] + 8),
                (5, slots[1] + 16),
                (6, slots[2]),
                (7, slots[3]),
            ]
        );
        let stk_params: Vec<(u32, u32)> = ops
            .iter()
            .filter(|o| o.code == OP_PARAMSTK)
            .map(|o| (o.d, o.a))
            .collect();
        assert_eq!(stk_params, vec![(slots[4], 16)]);
    }

    #[test]
    fn wave103_selective_arg_abi_cap_6_gprs() {
        // With `FAST_ARG_MAX_GPRS == 6`:
        // - (8B, 24B) -> W8(x0) + W24(x1..x3) -> g=4.
        let mut g = 0;
        assert_eq!(ArgAbi::next_for_size_capped(8, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W8);
        assert_eq!(ArgAbi::next_for_size_capped(24, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W24);
        assert_eq!(g, 4);
        // Next 24B would need 4+3=7 > 6 -> falls back to Ind(x4), leaving x5..x7 free!
        assert_eq!(ArgAbi::next_for_size_capped(24, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::Ind);
        assert_eq!(g, 5);

        // (24B, 24B) -> W24(x0..x2) + W24(x3..x5) -> g=6 exact fit.
        let mut g = 0;
        assert_eq!(ArgAbi::next_for_size_capped(24, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W24);
        assert_eq!(ArgAbi::next_for_size_capped(24, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W24);
        assert_eq!(g, 6);

        // (8B, 32B) -> W8(x0) + W32(x1..x4) -> g=5; (24B, 32B) -> W24(x0..x2) + Ind(x3) because 3+4=7 > 6.
        let mut g = 0;
        assert_eq!(ArgAbi::next_for_size_capped(8, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W8);
        assert_eq!(ArgAbi::next_for_size_capped(32, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W32);
        assert_eq!(g, 5);
        let mut g = 0;
        assert_eq!(ArgAbi::next_for_size_capped(24, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::W24);
        assert_eq!(ArgAbi::next_for_size_capped(32, true, false, FAST_ARG_MAX_GPRS, &mut g), ArgAbi::Ind);
        assert_eq!(g, 4);
    }

    #[test]
    fn wave103_non_escaping_param_mask_accepts_field_destruct_ret_and_rejects_ref_call_loop_sink() {
        use concorde_check::ast::{Body, NONE, k};
        use concorde_check::typed::TypedBody;
        use concorde_resolve::consts::res;

        // Helper to build a well-formed pre-order `Body` tree with exact `size`s.
        fn finish_sizes(b: &mut Body) {
            let n = b.len();
            for i in 0..n {
                b.size[i] = 1;
            }
            for i in (1..n).rev() {
                let p = b.parent[i] as usize;
                if p < n {
                    b.size[p] += b.size[i];
                }
            }
        }

        // Case 1: Pure leaf body (ZERO calls) with 4 params:
        // p0: flat 2-ident tuple `(a, b)` -> ELIGIBLE (bit 0)
        // p1: simple `x`, read via `x.0` -> ELIGIBLE (bit 1)
        // p2: simple `y`, borrowed via `&y` (`E_REF`) -> REJECTED
        // p3: simple `z`, unused -> REJECTED
        let mut b = Body::default();
        let root = b.push(k::FN, 0, 0, NONE, [0, 0]);
        let params = b.push(k::PARAMS, 0, 0, root, [0, 0]);
        let p0 = b.push(k::PARAM, 0, 0, params, [0, 0]);
        let p0_tup = b.push(k::PAT_TUPLE, 0, 0, p0, [0, 0]);
        let _p0_a = b.push(k::PAT_IDENT, 0, 0, p0_tup, [0, 0]);
        let _p0_b = b.push(k::PAT_IDENT, 0, 0, p0_tup, [0, 0]);
        let p1 = b.push(k::PARAM, 0, 0, params, [0, 0]);
        let p1_id = b.push(k::PAT_IDENT, 0, 0, p1, [0, 0]);
        let p2 = b.push(k::PARAM, 0, 0, params, [0, 0]);
        let p2_id = b.push(k::PAT_IDENT, 0, 0, p2, [0, 0]);
        let p3 = b.push(k::PARAM, 0, 0, params, [0, 0]);
        let _p3_id = b.push(k::PAT_IDENT, 0, 0, p3, [0, 0]);

        let blk = b.push(k::E_BLOCK, 0, 0, root, [0, 0]);
        let fld1 = b.push(k::E_TUPLE_FIELD, 0, 0, blk, [0, 0]);
        let u1 = b.push(k::E_PATH, 0, 0, fld1, [0, 0]);
        b.res[u1 as usize] = res::make(res::LOCAL, p1_id);
        let r2 = b.push(k::E_REF, 0, 0, blk, [0, 0]);
        let u2 = b.push(k::E_PATH, 0, 0, r2, [0, 0]);
        b.res[u2 as usize] = res::make(res::LOCAL, p2_id);
        finish_sizes(&mut b);

        let tb = TypedBody { body: b, params: vec![1, 2, 3, 4], ..TypedBody::default() };
        assert_eq!(non_escaping_param_mask(&tb), 0b0011, "leaf p0 (flat tuple) & p1 (field read) qualify");

        // Case 2: Non-leaf body containing ANY `E_CALL` returns 0 (eliminates `#2429` cross-call/sub-agg prologue spills).
        let mut b_call = tb.body.clone();
        let call = b_call.push(k::E_CALL, 0, 0, blk, [0, 0]);
        let _callee = b_call.push(k::E_PATH, 0, 0, call, [0, 0]);
        finish_sizes(&mut b_call);
        let tb_call = TypedBody { body: b_call, params: vec![1, 2, 3, 4], ..TypedBody::default() };
        assert_eq!(non_escaping_param_mask(&tb_call), 0, "non-leaf fn with any call must return 0");

        // Case 3: `async` fn block must return 0 even for destructured params.
        let mut tb_async = tb.clone();
        tb_async.body.flags[blk as usize] |= k::F_ASYNC;
        assert_eq!(non_escaping_param_mask(&tb_async), 0);

        // Case 4: direct tail return of param `p0` qualifies, unused `p1` does NOT.
        let mut b2 = Body::default();
        let r = b2.push(k::FN, 0, 0, NONE, [0, 0]);
        let ps = b2.push(k::PARAMS, 0, 0, r, [0, 0]);
        let q0 = b2.push(k::PARAM, 0, 0, ps, [0, 0]);
        let q0_id = b2.push(k::PAT_IDENT, 0, 0, q0, [0, 0]);
        let q1 = b2.push(k::PARAM, 0, 0, ps, [0, 0]);
        let _q1_id = b2.push(k::PAT_IDENT, 0, 0, q1, [0, 0]);
        let bk = b2.push(k::E_BLOCK, 0, 0, r, [0, 0]);
        let tail = b2.push(k::E_PATH, 0, 0, bk, [0, 0]);
        b2.res[tail as usize] = res::make(res::LOCAL, q0_id);
        finish_sizes(&mut b2);
        let tb2 = TypedBody { body: b2, params: vec![1, 2], ..TypedBody::default() };
        assert_eq!(non_escaping_param_mask(&tb2), 0b01, "direct tail-return p0 qualifies, unused p1 rejected");
    }
}
