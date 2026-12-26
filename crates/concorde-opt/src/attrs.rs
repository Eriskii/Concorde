//! Whole-program interprocedural function attribute analysis (`NO_UNWIND`, `READ_ONLY`, `NO_MEM`, `PURE`)
//! via bottom-up iterative Tarjan SCC fixed-point, plus `NO_UNWIND` landing-pad pruning (`prune_nounwind_lpads`).
//!
//! Runs in `O(V + E)` (~15 ms on 300k functions) with zero recursion (stack-safe on arbitrary call graphs).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::ir::{AbiReg, BlockId, CallTarget, GlobalKind, ICmpOp, Inst, IntBinOp, SlotId, SsaFn, Terminator, Ty, Val};
use concorde_codegen::ir::ModuleBuf;
use concorde_cpu::{FxMap, shared_pool};

struct DisjointMut<T>(*mut T);
// SAFETY: Callers index strictly disjoint elements via `for_each_claimed`.
unsafe impl<T: Send> Sync for DisjointMut<T> {}

impl<T> DisjointMut<T> {
    #[inline]
    fn new(slice: &mut [T]) -> Self {
        DisjointMut(slice.as_mut_ptr())
    }
    #[inline]
    unsafe fn get_mut(&self, i: usize) -> &mut T {
        unsafe { &mut *self.0.add(i) }
    }
}

/// Proven interprocedural sret-field copy summary: on EVERY normal `Ret` / `TailCall` path,
/// entry `Ty::I64` parameter `AbiReg::Gpr(arg_gpr)` is unconditionally stored at `[Gpr(sret_gpr) + off]`
/// and never overwritten before returning (e.g. `alloc::vec::from_elem(elem, n)` -> `vec.len == n`!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SretCopy {
    pub sret_gpr: u8,
    pub arg_gpr: u8,
    pub off: u16,
}

impl SretCopy {
    pub const NONE: Self = Self { sret_gpr: u8::MAX, arg_gpr: u8::MAX, off: 0 };

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.sret_gpr != u8::MAX
    }
}

impl Default for SretCopy {
    #[inline]
    fn default() -> Self {
        Self::NONE
    }
}

/// Operation kind for an interprocedural sret/self-field summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SretOp {
    /// `[Gpr(sret_gpr) + off] = Gpr(arg_gpr)` on every normal return (`alloc::vec::from_elem`).
    SetParam,
    /// `[Gpr(sret_gpr) + off] += Gpr(arg_gpr)` on every normal return (`Vec::extend_with`).
    AddParam,
}

/// Interprocedural summary bitflags + no-capture, arg-readonly & sret-copy summaries for a single function in `ModuleBuf`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FnAttrs {
    pub bits: u8,
    /// Low 2 bits: `0 = none`, `1 = SetParam`, `2 = AddParam`. Bit 7 (`0x80`): `sret_zero_words` base is `Gpr(8)` (else `Gpr(0)`).
    pub sret_op: u8,
    /// Bit `k` (`0..8`) is set iff `[Gpr(sret_copy.sret_gpr) + 8*k]` receives `sret_op` with `Gpr(sret_copy.arg_gpr)`.
    pub sret_param_words: u8,
    /// Bit `k` (`0..8`) is set iff `[Gpr(zero_gpr) + 8*k]` is unconditionally set to `0` on every normal return.
    pub sret_zero_words: u8,
    /// Packed direct write-extent bounds for uncaptured `Gpr(0)` (low 4 bits) and `Gpr(8)` (high 4 bits):
    /// `0` = unbounded/unknown; `k` in `1..=8` = callee ONLY writes within `[0 .. (k - 1) * 8)` relative to
    /// that `no_capture` pointer arg (ignoring writes to unrelated heap/stack/global memory, which cannot alias
    /// an uncaptured caller stack range!).
    pub arg_write_bounds: u8,
    /// Packed direct write-extent bounds for uncaptured `Gpr(1)` (low 4 bits) and `Gpr(2)` (high 4 bits).
    pub arg_write_bounds_12: u8,
    /// Packed direct read+write access-extent bounds for `no_capture` `Gpr(0)` (low 4 bits) and `Gpr(8)` (high 4 bits):
    /// `0` = unbounded/unknown; `k` in `1..=8` = callee ONLY reads or writes within `[0 .. (k - 1) * 8)` relative to
    /// that `no_capture` pointer arg.
    pub arg_access_bounds: u8,
    /// Packed direct read+write access-extent bounds for `no_capture` `Gpr(1)` (low 4 bits) and `Gpr(2)` (high 4 bits)
    /// (unlocks exact-interval SROA & `mem_opt` on `&self, &key` and `sret` methods!).
    pub arg_access_bounds_12: u8,
    /// Bit `r` (`0..=8`) is set iff entry `AbiReg::Gpr(r)` is NEVER captured into memory,
    /// returned, or passed to a call argument not proven `no_capture`.
    pub no_capture: u16,
    /// Bit `r` (`0..=8`) is set iff entry `AbiReg::Gpr(r)` is `no_capture` AND is NEVER written
    /// through (directly or via any callee), so passing an uncaptured stack slot in `Gpr(r)` cannot
    /// mutate that slot even when the callee writes to other arguments or global memory!
    pub arg_readonly: u16,
    /// Optional proven `[Gpr(sret_gpr) + off] == Gpr(arg_gpr)` (or `+=`) write guaranteed on every normal return.
    pub sret_copy: SretCopy,
}

impl FnAttrs {
    /// Function never unwinds (no unwinding calls, no reachable `Trap`/`Unreachable`, no `_Unwind_Resume`).
    pub const NO_UNWIND: u8 = 1 << 0;
    /// Function never writes caller-visible memory (local stack-slot writes are allowed).
    pub const READ_ONLY: u8 = 1 << 1;
    /// Function neither reads nor writes caller-visible memory (only local stack slots and immutable rodata).
    pub const NO_MEM: u8 = 1 << 2;
    /// Pure deterministic function (`NO_UNWIND | NO_MEM`, no non-constant traps/div-by-zero; safe for GVN CSE).
    pub const PURE: u8 = 1 << 3;
    /// On every normal return path, callee ONLY writes caller-visible memory through its `no_capture` `Gpr(0)` and/or
    /// `Gpr(8)` pointer arguments (plus its own local stack and freshly allocated heap memory — NEVER globals, other
    /// arguments, or pointers loaded from memory!). Safe for disjoint-base Load CSE / LICM at non-unwinding call sites!
    pub const WRITES_G0_G8_ONLY: u8 = 1 << 4;
    /// Wave 116: On every normal return path, `Gpr(0)` returns a brand-new freshly allocated heap pointer (or null)
    /// that does NOT escape inside the callee and NEVER aliases any pre-existing caller pointer, parameter, global,
    /// stack slot, or other allocation (strictly excludes `realloc` and integer/ZST-align fallbacks!).
    pub const RET_FRESH: u8 = 1 << 5;
    /// Wave 124 (`#3036` §1): On every reachable normal return path, `Gpr(0)` (`Ptr` or `I64`) is guaranteed non-zero
    /// (proven via `f.nonnull`, `StackAddr`/`GlobalAddr`, non-zero `Const`/`Or`, dominating deref, dominating
    /// `p != 0` OOM guard like `Box::new`/`Arc::new`/`TypedArena::alloc`, or SCC-proven `RET_NONNULL` callee!).
    pub const RET_NONNULL: u8 = 1 << 6;
    /// Wave 127 (`#3145`): On every normal return path, `Gpr(0)` returns a brand-new freshly allocated zero-initialized
    /// heap pointer (`calloc`/`__rdl_alloc_zeroed`/`__rust_alloc_zeroed` or wrapper) with zero writes before return!
    pub const RET_ZEROED: u8 = 1 << 7;

    pub const ALL: u8 = Self::NO_UNWIND | Self::READ_ONLY | Self::NO_MEM | Self::PURE;
    /// Mask covering entry ABI pointer registers `Gpr(0..=8)` (including ARM64 `x8` sret!).
    pub const ALL_NC_MASK: u16 = (1u16 << 9) - 1;

    pub const SRET_NONE: u8 = 0;
    pub const SRET_SET_PARAM: u8 = 1;
    pub const SRET_ADD_PARAM: u8 = 2;
    pub const SRET_OP_MASK: u8 = 0x03;
    pub const SRET_ZERO_G8: u8 = 0x80;

    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        Self {
            bits,
            sret_op: 0,
            sret_param_words: 0,
            sret_zero_words: 0,
            arg_write_bounds: 0,
            arg_write_bounds_12: 0,
            arg_access_bounds: 0,
            arg_access_bounds_12: 0,
            no_capture: 0,
            arg_readonly: 0,
            sret_copy: SretCopy::NONE,
        }
    }

    #[inline]
    pub const fn is_nounwind(self) -> bool {
        (self.bits & Self::NO_UNWIND) != 0
    }

    #[inline]
    pub const fn is_readonly(self) -> bool {
        (self.bits & Self::READ_ONLY) != 0
    }

    #[inline]
    pub const fn is_nomem(self) -> bool {
        (self.bits & Self::NO_MEM) != 0
    }

    #[inline]
    pub const fn is_pure(self) -> bool {
        (self.bits & Self::PURE) != 0
    }

    #[inline]
    pub const fn writes_g0_g8_only(self) -> bool {
        (self.bits & Self::WRITES_G0_G8_ONLY) != 0
    }

    #[inline]
    pub const fn returns_fresh_alloc(self) -> bool {
        (self.bits & Self::RET_FRESH) != 0
    }

    #[inline]
    pub const fn returns_nonnull(self) -> bool {
        (self.bits & Self::RET_NONNULL) != 0
    }

    #[inline]
    pub const fn returns_zeroed_alloc(self) -> bool {
        (self.bits & Self::RET_ZEROED) != 0
    }

    #[inline]
    pub const fn arg_no_capture(self, gpr: u8) -> bool {
        gpr <= 8 && (self.no_capture & (1u16 << gpr)) != 0
    }

    #[inline]
    pub const fn arg_readonly(self, gpr: u8) -> bool {
        gpr <= 8 && (self.arg_readonly & (1u16 << gpr)) != 0
    }

    #[inline]
    pub const fn sret_copy(self) -> Option<SretCopy> {
        if (self.sret_op & Self::SRET_OP_MASK) == Self::SRET_SET_PARAM && self.sret_copy.is_valid() {
            Some(self.sret_copy)
        } else {
            None
        }
    }

    /// Returns `(SretOp, SretCopy, word_mask)` when every normal return sets (`SetParam`) or increments (`AddParam`)
    /// `[Gpr(sret_gpr) + off]` (and every 8-byte word bit set in `word_mask`) by `Gpr(arg_gpr)`.
    #[inline]
    pub const fn sret_param_effect(self) -> Option<(SretOp, SretCopy, u8)> {
        if !self.sret_copy.is_valid() {
            return None;
        }
        match self.sret_op & Self::SRET_OP_MASK {
            Self::SRET_SET_PARAM => Some((SretOp::SetParam, self.sret_copy, self.sret_param_words)),
            Self::SRET_ADD_PARAM => Some((SretOp::AddParam, self.sret_copy, self.sret_param_words)),
            _ => None,
        }
    }

    /// Returns `(sret_gpr, word_mask)` when every normal return unconditionally zeroes `[Gpr(sret_gpr) + 8*k]`
    /// for each set bit `k` in `word_mask` (e.g. `Vec::with_capacity_in` / `Vec::new` setting `vec.len = 0`).
    #[inline]
    pub const fn sret_zero_effect(self) -> Option<(u8, u8)> {
        if self.sret_zero_words != 0 {
            let gpr = if (self.sret_op & Self::SRET_ZERO_G8) != 0 { 8 } else { 0 };
            Some((gpr, self.sret_zero_words))
        } else {
            None
        }
    }

    /// If `self` is `no_capture` on `Gpr(gpr)` and every direct write through `Gpr(gpr)`-derived pointers stays
    /// within `[0 .. max_bytes)` (`0..=56`, e.g. `24` for `Vec::from_elem` / `Vec::push` / `Vec::extend_with` and
    /// `0` for `drop_in_place`), returns `Some(max_bytes)`. Sound for uncaptured caller stack subranges because no
    /// pointer to an uncaptured subrange exists in memory!
    #[inline]
    pub const fn arg_write_max_bytes(self, gpr: u8) -> Option<u32> {
        if self.is_readonly() || self.is_nomem() || self.arg_readonly(gpr) {
            return Some(0);
        }
        let code = match gpr {
            0 if self.arg_no_capture(0) => self.arg_write_bounds & 0x0F,
            1 if self.arg_no_capture(1) => self.arg_write_bounds_12 & 0x0F,
            2 if self.arg_no_capture(2) => (self.arg_write_bounds_12 >> 4) & 0x0F,
            8 if self.arg_no_capture(8) => (self.arg_write_bounds >> 4) & 0x0F,
            _ => 0,
        };
        if code >= 1 && code <= 8 { Some(((code - 1) as u32) * 8) } else { None }
    }

    /// If `self` is `no_capture` on `Gpr(gpr)` and every direct read or write through `Gpr(gpr)`-derived pointers
    /// stays within `[0 .. max_bytes)` (`0..=56`), returns `Some(max_bytes)`.
    #[inline]
    pub const fn arg_access_max_bytes(self, gpr: u8) -> Option<u32> {
        if self.is_nomem() {
            return Some(0);
        }
        let code = match gpr {
            0 if self.arg_no_capture(0) => self.arg_access_bounds & 0x0F,
            1 if self.arg_no_capture(1) => self.arg_access_bounds_12 & 0x0F,
            2 if self.arg_no_capture(2) => (self.arg_access_bounds_12 >> 4) & 0x0F,
            8 if self.arg_no_capture(8) => (self.arg_access_bounds >> 4) & 0x0F,
            _ => 0,
        };
        if code >= 1 && code <= 8 { Some(((code - 1) as u32) * 8) } else { None }
    }
}

#[inline]
fn encode_write_bound(direct_words: u8) -> u8 {
    if (direct_words & 0x80) != 0 {
        return 0;
    }
    if direct_words == 0 {
        return 1;
    }
    // Bit `k` (`0..=6`) covers `[8k .. 8k+8)` -> max end is `(top_bit + 1) * 8` -> code `(top_bit + 2)` in `2..=8`.
    let top_bit = 7 - direct_words.leading_zeros() as u8;
    top_bit + 2
}

/// Conservative attribute classification for known C libc / system imports (`_`-prefix tolerant).
#[inline]
pub(crate) fn classify_ext_import(sym: &str) -> FnAttrs {
    let base = sym.trim_start_matches('_');
    match base {
        // Read-only, never-unwinding C memory/string inspection routines (never capture pointer args!).
        "memcmp" | "bcmp" | "strlen" | "strnlen" | "memchr" | "memrchr" | "strchr" | "strcmp" | "strncmp" => FnAttrs {
            bits: FnAttrs::NO_UNWIND | FnAttrs::READ_ONLY,
            no_capture: FnAttrs::ALL_NC_MASK,
            arg_readonly: FnAttrs::ALL_NC_MASK,
            ..FnAttrs::default()
        },
        // Non-capturing never-unwinding C routines whose `Gpr(1)` (`src`/`buf`) is strictly read-only.
        "memcpy" | "memmove" | "write" => FnAttrs {
            bits: FnAttrs::NO_UNWIND,
            no_capture: FnAttrs::ALL_NC_MASK,
            arg_readonly: 1u16 << 1,
            ..FnAttrs::default()
        },
        // Non-capturing never-unwinding C memory / allocator / deallocator / lock routines.
        "memset"
        | "bzero"
        | "free"
        | "malloc"
        | "calloc"
        | "aligned_alloc"
        | "malloc_size"
        | "rdl_alloc"
        | "rdl_alloc_zeroed"
        | "rdl_dealloc"
        | "rust_alloc"
        | "rust_alloc_zeroed"
        | "rust_dealloc"
        | "concorde_slab_alloc"
        | "concorde_slab_alloc_zeroed"
        | "concorde_slab_dealloc"
        | "pthread_mutex_lock"
        | "pthread_mutex_unlock"
        | "os_unfair_lock_lock"
        | "os_unfair_lock_unlock"
        | "read"
        | "stat"
        | "fstat"
        | "lstat"
        | "clock_gettime" => FnAttrs {
            bits: FnAttrs::NO_UNWIND,
            no_capture: FnAttrs::ALL_NC_MASK,
            arg_readonly: 0,
            ..FnAttrs::default()
        },
        // Pure 128-bit compiler-rt integer multiply (never touches memory, never traps, never unwinds).
        "multi3" => FnAttrs {
            bits: FnAttrs::ALL,
            no_capture: FnAttrs::ALL_NC_MASK,
            arg_readonly: FnAttrs::ALL_NC_MASK,
            ..FnAttrs::default()
        },
        // Memory-free 128-bit compiler-rt integer div/rem (may trap on div-by-zero, so not speculative `PURE`).
        "udivti3" | "divti3" | "umodti3" | "modti3" => FnAttrs {
            bits: FnAttrs::NO_UNWIND | FnAttrs::READ_ONLY | FnAttrs::NO_MEM,
            no_capture: FnAttrs::ALL_NC_MASK,
            arg_readonly: FnAttrs::ALL_NC_MASK,
            ..FnAttrs::default()
        },
        // Known never-unwinding C libc / Darwin runtime routines (may return/capture pointer args, e.g. `realloc`).
        "realloc"
        | "posix_memalign"
        | "abort"
        | "exit"
        | "close"
        | "open"
        | "mmap"
        | "munmap"
        | "mprotect"
        | "madvise"
        | "sysctl"
        | "sysctlbyname"
        | "mach_absolute_time"
        | "getpid"
        | "pthread_self"
        | "pthread_is_threaded_np"
        | "pthread_key_create"
        | "pthread_key_delete"
        | "pthread_getspecific"
        | "pthread_setspecific"
        | "rdl_realloc"
        | "rust_realloc" => FnAttrs::from_bits(FnAttrs::NO_UNWIND),
        // Unknown / unwinding imports (`_Unwind_Resume`, `__rust_start_panic`, arbitrary FFI): fully conservative!
        _ => FnAttrs::default(),
    }
}

const VAL_RODATA: u8 = 1 << 0;
const VAL_NONZERO: u8 = 1 << 1;
const VAL_STACK: u8 = 1 << 2;
const VAL_PTR_FLAGS: u8 = VAL_RODATA | VAL_STACK;

fn scan_fn_local(fid: usize, f: &SsaFn, fns: &[Option<SsaFn>], ext_attrs: &[u8], out_edges: &mut Vec<u32>) -> (u8, bool) {
    let n = fns.len();
    out_edges.clear();
    let mut bits = FnAttrs::ALL;
    let mut has_direct_lpad = false;
    let single = [BlockId::ENTRY];
    let rpo_vec;
    let rpo: &[BlockId] = if f.blocks.len() == 1 {
        &single
    } else {
        rpo_vec = f.rpo();
        &rpo_vec
    };

    // Quick 1-pass tracking of immutable rodata pointers, frame-local stack pointers, and non-zero constants.
    let mut val_flags = vec![0u8; f.val_ty.len()];

    for &bb in rpo {
        let blk = &f.blocks[bb.index()];
        for inst in &blk.insts {
            match *inst {
                Inst::Const { dst, ty, val } => {
                    if (val & ty.mask_u64()) != 0 {
                        val_flags[dst.index()] |= VAL_NONZERO;
                    }
                }
                Inst::StackAddr { dst, .. } => {
                    val_flags[dst.index()] |= VAL_STACK;
                }
                Inst::Copy { dst, src, .. } => {
                    val_flags[dst.index()] = val_flags[src.index()];
                }
                Inst::Bitcast { dst, src, .. } => {
                    val_flags[dst.index()] = val_flags[src.index()] & VAL_PTR_FLAGS;
                }
                Inst::Select { dst, tval, fval, .. } => {
                    val_flags[dst.index()] = val_flags[tval.index()] & val_flags[fval.index()] & VAL_PTR_FLAGS;
                }
                Inst::GlobalAddr { dst, kind } => match kind {
                    GlobalKind::Rodata(_) => {
                        val_flags[dst.index()] |= VAL_RODATA;
                    }
                    GlobalKind::Tls(_) => {
                        // Darwin TLV lookup reads thread-local state (never writes caller memory or unwinds).
                        bits &= !(FnAttrs::NO_MEM | FnAttrs::PURE);
                    }
                    _ => {}
                },
                Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, lhs, .. } => {
                    val_flags[dst.index()] |= val_flags[lhs.index()] & VAL_PTR_FLAGS;
                }
                Inst::PtrIdx { dst, base, .. } => {
                    val_flags[dst.index()] |= val_flags[base.index()] & VAL_PTR_FLAGS;
                }
                Inst::IntBin { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, rhs, .. } => {
                    // Division by runtime divisor may trap (disqualifies speculative `PURE`).
                    if (val_flags[rhs.index()] & VAL_NONZERO) == 0 {
                        bits &= !FnAttrs::PURE;
                    }
                }
                Inst::IntBinImm { ty, op, imm, .. } if op.may_trap_by(ty, imm) => bits &= !FnAttrs::PURE,
                // Frame-local stack slot ops NEVER touch caller-visible memory!
                Inst::SlotLoad { .. } | Inst::SlotStore { .. } | Inst::SlotCopy { .. } => {}
                // Caller-visible memory reads (immutable rodata and frame-local stack reads preserve `NO_MEM | PURE`!).
                Inst::Load { ptr, .. } | Inst::VecLoad { ptr, .. } => {
                    if (val_flags[ptr.index()] & VAL_PTR_FLAGS) == 0 {
                        bits &= !(FnAttrs::NO_MEM | FnAttrs::PURE);
                    }
                }
                Inst::LoadIdx { base, .. } => {
                    if (val_flags[base.index()] & VAL_PTR_FLAGS) == 0 {
                        bits &= !(FnAttrs::NO_MEM | FnAttrs::PURE);
                    }
                }
                Inst::AtomicLoad { .. } => {
                    // `core::hint::black_box` & `ptr::read_volatile` lower to `AtomicLoad` (and `Acquire`/`SeqCst`
                    // loads synchronize with cross-thread writes) — MUST clear `READ_ONLY` as well as `NO_MEM | PURE`
                    // so LICM/GVN/SCCP never hoist work across `black_box` or treat volatile reads as side-effect-free!
                    bits &= !(FnAttrs::READ_ONLY | FnAttrs::NO_MEM | FnAttrs::PURE);
                }
                // Caller-visible memory writes (frame-local stack writes preserve `READ_ONLY | NO_MEM | PURE`!).
                Inst::Store { ptr, .. } | Inst::VecStore { ptr, .. } => {
                    if (val_flags[ptr.index()] & VAL_STACK) == 0 {
                        bits &= !(FnAttrs::READ_ONLY | FnAttrs::NO_MEM | FnAttrs::PURE);
                    }
                }
                Inst::StoreIdx { base, .. } => {
                    if (val_flags[base.index()] & VAL_STACK) == 0 {
                        bits &= !(FnAttrs::READ_ONLY | FnAttrs::NO_MEM | FnAttrs::PURE);
                    }
                }
                Inst::MemCpy { dst, src, .. } => {
                    if (val_flags[dst.index()] & VAL_STACK) == 0 {
                        bits &= !(FnAttrs::READ_ONLY | FnAttrs::NO_MEM | FnAttrs::PURE);
                    } else if (val_flags[src.index()] & VAL_PTR_FLAGS) == 0 {
                        bits &= !(FnAttrs::NO_MEM | FnAttrs::PURE);
                    }
                }
                Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => {
                    bits &= !(FnAttrs::READ_ONLY | FnAttrs::NO_MEM | FnAttrs::PURE);
                }
                Inst::Call(ref ci) => match ci.target {
                    CallTarget::Direct(callee) => {
                        if ci.lpad.is_some() {
                            has_direct_lpad = true;
                        }
                        let c = callee as usize;
                        if c < n && fns[c].is_some() {
                            if c != fid {
                                out_edges.push(callee);
                            }
                        } else {
                            bits = 0;
                        }
                    }
                    CallTarget::Ext(imp) => {
                        let ea = ext_attrs.get(imp as usize).copied().unwrap_or(0);
                        if ci.lpad.is_some() && (ea & FnAttrs::NO_UNWIND) != 0 {
                            has_direct_lpad = true;
                        }
                        bits &= ea;
                    }
                    CallTarget::Indirect(_) => {
                        bits = 0;
                    }
                },
                _ => {}
            }
        }

        match &blk.term {
            Terminator::Trap | Terminator::Unreachable => {
                // Wave 127 (`FTLC #6` / `#3138`): `Trap` (`brk`/`ud2`) and `Unreachable` NEVER unwind —
                // preserve `FnAttrs::NO_UNWIND` while clearing `FnAttrs::PURE` so traps are never speculatively hoisted!
                bits &= !FnAttrs::PURE;
            }
            Terminator::TailCall { target, .. } => match *target {
                CallTarget::Direct(callee) => {
                    let c = callee as usize;
                    if c < n && fns[c].is_some() {
                        if c != fid {
                            out_edges.push(callee);
                        }
                    } else {
                        bits = 0;
                    }
                }
                CallTarget::Ext(imp) => {
                    let ea = ext_attrs.get(imp as usize).copied().unwrap_or(0);
                    bits &= ea;
                }
                CallTarget::Indirect(_) => {
                    bits = 0;
                }
            },
            _ => {}
        }
    }

    if (bits & (FnAttrs::NO_UNWIND | FnAttrs::NO_MEM)) != (FnAttrs::NO_UNWIND | FnAttrs::NO_MEM) {
        bits &= !FnAttrs::PURE;
    }
    if out_edges.len() > 1 {
        out_edges.sort_unstable();
        out_edges.dedup();
    }
    (bits, has_direct_lpad)
}

/// Flat CSR storage for Tarjan SCCs in bottom-up reverse topological order (2 allocations total instead of `O(V)`!).
#[derive(Default)]
struct SccList {
    nodes: Vec<u32>,
    starts: Vec<u32>,
}

impl SccList {
    #[inline]
    fn iter(&self) -> impl Iterator<Item = &[u32]> {
        self.starts.windows(2).map(|w| &self.nodes[w[0] as usize..w[1] as usize])
    }
}

fn solve_tarjan_sccs(
    n: usize,
    local_bits: &[u8],
    fn_edges: &[Vec<u32>],
    need_sccs: bool,
) -> (Vec<FnAttrs>, SccList) {
    // Iterative Tarjan SCC in exact bottom-up reverse topological order (callees finalized BEFORE callers!).
    let mut index = vec![u32::MAX; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<u32> = Vec::with_capacity(256);
    let mut call_stack: Vec<(u32, usize)> = Vec::with_capacity(256);
    let mut scc_members: Vec<u32> = Vec::with_capacity(32);
    let mut scc_id = vec![u32::MAX; n];
    let mut final_bits = vec![0u8; n];
    let mut sccs = if need_sccs {
        let mut starts = Vec::with_capacity(n + 1);
        starts.push(0);
        SccList { nodes: Vec::with_capacity(n), starts }
    } else {
        SccList::default()
    };
    let mut next_index = 0u32;
    let mut next_scc = 0u32;

    for root in 0..n {
        if index[root] != u32::MAX {
            continue;
        }
        index[root] = next_index;
        lowlink[root] = next_index;
        next_index += 1;
        tarjan_stack.push(root as u32);
        on_stack[root] = true;
        call_stack.push((root as u32, 0));

        while let Some(&mut (u, ref mut ei)) = call_stack.last_mut() {
            let ui = u as usize;
            let u_edges = &fn_edges[ui];
            if *ei < u_edges.len() {
                let v = u_edges[*ei] as usize;
                *ei += 1;
                if index[v] == u32::MAX {
                    index[v] = next_index;
                    lowlink[v] = next_index;
                    next_index += 1;
                    tarjan_stack.push(v as u32);
                    on_stack[v] = true;
                    call_stack.push((v as u32, 0));
                } else if on_stack[v] {
                    lowlink[ui] = lowlink[ui].min(index[v]);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent as usize] = lowlink[parent as usize].min(lowlink[ui]);
                }
                if lowlink[ui] == index[ui] {
                    let cur_scc = next_scc;
                    next_scc += 1;
                    scc_members.clear();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w as usize] = false;
                        scc_id[w as usize] = cur_scc;
                        scc_members.push(w);
                        if w == u {
                            break;
                        }
                    }
                    // Greatest fixed point across all members of this SCC + all already-finalized external callees!
                    let mut bits = FnAttrs::ALL;
                    for &member in &scc_members {
                        let mi = member as usize;
                        bits &= local_bits[mi];
                        if bits == 0 {
                            break;
                        }
                        for &callee in &fn_edges[mi] {
                            let ci = callee as usize;
                            if scc_id[ci] != cur_scc {
                                bits &= final_bits[ci];
                                if bits == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    if (bits & (FnAttrs::NO_UNWIND | FnAttrs::NO_MEM)) != (FnAttrs::NO_UNWIND | FnAttrs::NO_MEM) {
                        bits &= !FnAttrs::PURE;
                    }
                    if (bits & FnAttrs::NO_MEM) != 0 {
                        bits |= FnAttrs::READ_ONLY;
                    }
                    for &member in &scc_members {
                        final_bits[member as usize] = bits;
                    }
                    if need_sccs {
                        sccs.nodes.extend_from_slice(&scc_members);
                        sccs.starts.push(sccs.nodes.len() as u32);
                    }
                }
            }
        }
    }

    (final_bits.into_iter().map(FnAttrs::from_bits).collect(), sccs)
}

/// External calls that free or mutate pre-existing heap memory (`free`/`dealloc`/`realloc`).
/// They never alias uncaptured caller stack slots (so `g0_words` / `sret_copy` stay valid),
/// but any function that transitively calls them MUST NOT receive `FnAttrs::WRITES_G0_G8_ONLY`
/// (which promises zero clobbering/freeing of pre-existing heap objects!).
#[inline]
fn ext_may_mut_heap(sym: &str) -> bool {
    let base = sym.trim_start_matches('_');
    matches!(
        base,
        "free"
            | "rust_dealloc"
            | "rdl_dealloc"
            | "concorde_slab_dealloc"
            | "realloc"
            | "rust_realloc"
            | "rdl_realloc"
    )
}

/// Classifies external import for `g0_write_words`:
/// `(returns_fresh_alloc, safe_when_g0_not_passed, is_mem_write_to_g0_dst, is_posix_memalign)`.
#[inline]
fn classify_ext_g0(sym: &str) -> (bool, bool, bool, bool) {
    let base = sym.trim_start_matches('_');
    match base {
        "malloc"
        | "calloc"
        | "realloc"
        | "aligned_alloc"
        | "rust_alloc"
        | "rust_alloc_zeroed"
        | "rust_realloc"
        | "rdl_alloc"
        | "rdl_alloc_zeroed"
        | "rdl_realloc"
        | "concorde_slab_alloc"
        | "concorde_slab_alloc_zeroed" => (true, true, false, false),
        "posix_memalign" => (false, true, false, true),
        "free"
        | "rust_dealloc"
        | "rdl_dealloc"
        | "concorde_slab_dealloc"
        | "abort"
        | "exit"
        | "memcmp"
        | "bcmp"
        | "strlen"
        | "strnlen"
        | "memchr"
        | "memrchr"
        | "strchr"
        | "strcmp"
        | "strncmp"
        | "multi3"
        | "udivti3"
        | "divti3"
        | "umodti3"
        | "modti3" => (false, true, false, false),
        "memcpy" | "memmove" | "memset" | "bzero" => (false, false, true, false),
        _ => (false, false, false, false),
    }
}

#[inline]
fn mark_word_range(start: i32, len: u32) -> u8 {
    if len == 0 {
        return 0;
    }
    if start < 0 {
        return 0xFF;
    }
    let lo = (start as u32) / 8;
    let hi = (start as u32).saturating_add(len.saturating_sub(1)) / 8;
    let mut m = 0u8;
    let mut w = lo;
    while w <= hi {
        if w >= 7 {
            m |= 1u8 << 7;
            break;
        }
        m |= 1u8 << w;
        w += 1;
    }
    m
}

#[inline]
fn shift_word_mask(mask: u8, shift: u8) -> u8 {
    if mask == 0 {
        return 0;
    }
    if mask == 0xFF || shift >= 7 {
        return if mask == 0xFF { 0xFF } else { 1u8 << 7 };
    }
    let shifted = (mask as u16) << shift;
    let lo = (shifted & 0x7F) as u8;
    let hi = if (shifted & !0x7F) != 0 { 1u8 << 7 } else { 0 };
    lo | hi
}

/// Computes blocks that can reach at least one normal `Ret` or `TailCall` terminator (excludes cold panic/unwind blocks).
fn blocks_reaching_normal_exit(f: &SsaFn, rpo: &[BlockId]) -> Vec<bool> {
    let nb = f.blocks.len();
    if nb == 1 {
        return vec![matches!(f.blocks[0].term, Terminator::Ret(_) | Terminator::TailCall { .. })];
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut reach = vec![false; nb];
    let mut stack = Vec::new();
    for &bb in rpo {
        let bi = bb.index();
        f.blocks[bi].for_each_succ(|s| {
            let si = s.index();
            if si < nb {
                preds[si].push(bi);
            }
        });
        if matches!(f.blocks[bi].term, Terminator::Ret(_) | Terminator::TailCall { .. }) {
            reach[bi] = true;
            stack.push(bi);
        }
    }
    while let Some(bi) = stack.pop() {
        for &p in &preds[bi] {
            if !reach[p] {
                reach[p] = true;
                stack.push(p);
            }
        }
    }
    reach
}

/// Tracked pointer parameter registers for exact direct write & read+write byte-extent bounds (`0..=56B`):
/// `idx 0 => Gpr(0)`, `idx 1 => Gpr(1)`, `idx 2 => Gpr(2)`, `idx 3 => Gpr(8)` (ARM64 sret).
const TRACKED_GPRS: [u8; 4] = [0, 1, 2, 8];

#[inline]
const fn tracked_gpr_idx(r: u8) -> Option<usize> {
    match r {
        0 => Some(0),
        1 => Some(1),
        2 => Some(2),
        8 => Some(3),
        _ => None,
    }
}

/// Local scan result for `no_capture`, `arg_readonly`, strict `g0_words`, and direct `Gpr(0/1/2/8)` write & access bounds.
struct LocalAliasScan {
    nc: u16,
    ro: u16,
    g0_strict: u8,
    direct: [u8; 4],
    access: [u8; 4],
    ret_fresh: bool,
    ret_fresh_noalias: bool,
    may_mut_heap: bool,
    sret_cand: bool,
}

const G0_V0_SAFE: u8 = 8;
const G0_V0_UNSAFE: u8 = 9;

/// Scans a single function for local non-capturing & read-only `Gpr(0..=8)` pointer params, strict `Gpr(0)`
/// written-word mask, direct `Gpr(0/1/2/8)` write & read+write extent masks, fresh-alloc return candidacy,
/// call-argument deps, and `sret` candidacy.
#[allow(clippy::too_many_arguments)]
fn scan_no_capture_local(
    f: &SsaFn,
    fns: &[Option<SsaFn>],
    ext_nc: &[u16],
    ext_ro: &[u16],
    ext_nomem: &[bool],
    ext_g0: &[(bool, bool, bool, bool)],
    ext_mut_heap: &[bool],
    deps: &mut Vec<(u16, u32, u8)>,
    g0_deps: &mut Vec<(u32, u8, u16)>,
    g0_fresh_deps: &mut Vec<u32>,
    ret_fresh_deps: &mut Vec<u32>,
    dir_deps: &mut [Vec<(u32, u8, u8)>; 4],
) -> LocalAliasScan {
    deps.clear();
    g0_deps.clear();
    g0_fresh_deps.clear();
    ret_fresh_deps.clear();
    for dd in dir_deps.iter_mut() {
        dd.clear();
    }
    let n = fns.len();
    let nv = f.val_ty.len();
    if f.blocks.is_empty() || nv == 0 {
        return LocalAliasScan {
            nc: 0,
            ro: 0,
            g0_strict: 0xFF,
            direct: [0xFF; 4],
            access: [0xFF; 4],
            ret_fresh: false,
            ret_fresh_noalias: false,
            may_mut_heap: true,
            sret_cand: false,
        };
    }

    let mut derived = vec![0u16; nv];
    let mut slot_derived = vec![0u16; f.slots.len()];
    let mut g_off: Vec<[Option<i32>; 4]> = vec![[None; 4]; nv];
    let mut safe_target = vec![false; nv];
    let mut is_nonptr_param = vec![false; nv];
    let mut has_sret_ptr = false;
    let mut any_entry_gpr = false;
    for inst in &f.blocks[0].insts {
        if let Inst::Param { dst, ty, reg: AbiReg::Gpr(r) } = *inst
            && r <= 8
        {
            derived[dst.index()] = 1u16 << r;
            any_entry_gpr = true;
            if let Some(k) = tracked_gpr_idx(r) {
                g_off[dst.index()][k] = Some(0);
            }
            if r == 8 {
                safe_target[dst.index()] = true;
            }
            if matches!(r, 0 | 8) && matches!(ty, Ty::Ptr | Ty::I64) {
                has_sret_ptr = true;
            }
            if ty != Ty::Ptr {
                is_nonptr_param[dst.index()] = true;
            }
        }
    }
    if !any_entry_gpr {
        return LocalAliasScan {
            nc: FnAttrs::ALL_NC_MASK,
            ro: FnAttrs::ALL_NC_MASK,
            g0_strict: 0xFF,
            direct: [0; 4],
            access: [0; 4],
            ret_fresh: false,
            ret_fresh_noalias: false,
            may_mut_heap: true,
            sret_cand: false,
        };
    }

    let rpo = f.rpo();
    let reach_exit = blocks_reaching_normal_exit(f, &rpo);
    // Defense-in-depth: treat any slot whose `escaped` flag is set OR whose address is taken via
    // `StackAddr` anywhere in `rpo` as escaped so a stale `escaped = false` flag can never mislead
    // `no_capture`, `slot_derived`, `slot_g_off`, or `ret_fresh_noalias`.
    let mut slot_esc: Vec<bool> = f.slots.iter().map(|s| s.escaped).collect();
    for &bb in &rpo {
        for inst in &f.blocks[bb.index()].insts {
            if let Inst::StackAddr { slot, .. } = *inst {
                slot_esc[slot.index()] = true;
            }
        }
    }
    // Propagate derived param masks through pointer-preserving SSA ops, Phis, and UNESCAPED local slots
    // (e.g. `SetLenOnDrop { len: &mut self.len }` inside `Vec::extend_with`!) to true fixed point;
    // if a pathological huge CFG does not converge within `max_iters`, conservatively bail with `no_capture = 0`!
    let max_iters = rpo.len().min(64) + 4;
    let mut converged = false;
    for _ in 0..max_iters {
        let mut ch = false;
        for &bb in &rpo {
            let blk = &f.blocks[bb.index()];
            for phi in &blk.phis {
                let mut m = derived[phi.dst.index()];
                for &(_, v) in &phi.args {
                    m |= derived[v.index()];
                }
                if m != derived[phi.dst.index()] {
                    derived[phi.dst.index()] = m;
                    ch = true;
                }
            }
            for inst in &blk.insts {
                match *inst {
                    Inst::SlotStore { slot, val, .. } if !slot_esc[slot.index()] => {
                        let cur = slot_derived[slot.index()];
                        let nxt = cur | derived[val.index()];
                        if nxt != cur {
                            slot_derived[slot.index()] = nxt;
                            ch = true;
                        }
                        continue;
                    }
                    Inst::SlotCopy { dst_slot, src_slot, .. } if !slot_esc[dst_slot.index()] => {
                        let cur = slot_derived[dst_slot.index()];
                        let nxt = cur | slot_derived[src_slot.index()];
                        if nxt != cur {
                            slot_derived[dst_slot.index()] = nxt;
                            ch = true;
                        }
                        continue;
                    }
                    Inst::SlotLoad { dst, slot, .. } if !slot_esc[slot.index()] => {
                        let cur = derived[dst.index()];
                        let nxt = cur | slot_derived[slot.index()];
                        if nxt != cur {
                            derived[dst.index()] = nxt;
                            ch = true;
                        }
                        continue;
                    }
                    _ => {}
                }
                let (dst, add) = match *inst {
                    Inst::Copy { dst, src, .. }
                    | Inst::Bitcast { dst, src, .. }
                    | Inst::PtrIdx { dst, base: src, .. }
                    | Inst::Trunc { dst, src, .. }
                    | Inst::ZExt { dst, src, .. }
                    | Inst::SExt { dst, src, .. }
                    | Inst::IntUn { dst, src, .. }
                    | Inst::IntBinImm {
                        dst,
                        op:
                            IntBinOp::Add
                            | IntBinOp::Sub
                            | IntBinOp::And
                            | IntBinOp::Or
                            | IntBinOp::Xor
                            | IntBinOp::LShr
                            | IntBinOp::Shl,
                        lhs: src,
                        ..
                    } => (dst, derived[src.index()]),
                    Inst::Select { dst, tval, fval, .. }
                    | Inst::IntBin {
                        dst,
                        op: IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor,
                        lhs: tval,
                        rhs: fval,
                        ..
                    } => (dst, derived[tval.index()] | derived[fval.index()]),
                    _ => continue,
                };
                let cur = derived[dst.index()];
                let nxt = cur | add;
                if nxt != cur {
                    derived[dst.index()] = nxt;
                    ch = true;
                }
            }
        }
        if !ch {
            converged = true;
            break;
        }
    }
    if !converged {
        return LocalAliasScan {
            nc: 0,
            ro: 0,
            g0_strict: 0xFF,
            direct: [0xFF; 4],
            access: [0xFF; 4],
            ret_fresh: false,
            ret_fresh_noalias: false,
            may_mut_heap: true,
            sret_cand: false,
        };
    }

    // Detect `posix_memalign(&mut local_out_ptr, align, size)` local output slots so `System::alloc_impl` &
    // `std::sys::alloc::unix::realloc` prove `ret_fresh` (fresh allocation return) without poisoning `g0_words`!
    let mut saw_alloc_ext = false;
    let mut saw_posix_memalign = false;
    for &bb in &rpo {
        for inst in &f.blocks[bb.index()].insts {
            if let Inst::Call(ref ci) = *inst
                && let CallTarget::Ext(imp) = ci.target
                && let Some(&(fresh, _, _, is_pm)) = ext_g0.get(imp as usize)
            {
                if fresh {
                    saw_alloc_ext = true;
                }
                if is_pm {
                    saw_alloc_ext = true;
                    saw_posix_memalign = true;
                }
            }
        }
    }
    let mut posix_fresh_slot: Vec<bool> = Vec::new();
    let mut posix_fresh_off: Vec<i32> = Vec::new();
    if saw_posix_memalign && !f.slots.is_empty() {
        let mut is_const_zero = vec![false; nv];
        let mut sa_origin: Vec<Option<(SlotId, i32)>> = vec![None; nv];
        for &bb in &rpo {
            for inst in &f.blocks[bb.index()].insts {
                match *inst {
                    Inst::Const { dst, val: 0, .. } => is_const_zero[dst.index()] = true,
                    Inst::StackAddr { dst, slot, off } => sa_origin[dst.index()] = Some((slot, off)),
                    Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } => {
                        is_const_zero[dst.index()] = is_const_zero[src.index()];
                        sa_origin[dst.index()] = sa_origin[src.index()];
                    }
                    _ => {}
                }
            }
        }
        posix_fresh_slot = vec![false; f.slots.len()];
        posix_fresh_off = vec![-1; f.slots.len()];
        let mut slot_poisoned = vec![false; f.slots.len()];
        for &bb in &rpo {
            for inst in &f.blocks[bb.index()].insts {
                match *inst {
                    Inst::Call(ref ci) => {
                        let is_pm = matches!(
                            ci.target,
                            CallTarget::Ext(imp) if ext_g0.get(imp as usize).is_some_and(|t| t.3)
                        );
                        for &(reg, _, v) in &ci.args {
                            if let Some((s, off)) = sa_origin[v.index()] {
                                if is_pm && reg == AbiReg::Gpr(0) && off >= 0 {
                                    let si = s.index();
                                    if posix_fresh_off[si] == -1 || posix_fresh_off[si] == off {
                                        posix_fresh_slot[si] = true;
                                        posix_fresh_off[si] = off;
                                    } else {
                                        slot_poisoned[si] = true;
                                    }
                                } else {
                                    slot_poisoned[s.index()] = true;
                                }
                            }
                        }
                    }
                    Inst::SlotStore { slot, off, val, .. } => {
                        let si = slot.index();
                        if !is_const_zero[val.index()] && (posix_fresh_off[si] == -1 || off as i32 == posix_fresh_off[si]) {
                            slot_poisoned[si] = true;
                        }
                    }
                    Inst::Store { ptr, .. }
                    | Inst::VecStore { ptr, .. }
                    | Inst::AtomicStore { ptr, .. }
                    | Inst::AtomicRmw { ptr, .. }
                    | Inst::AtomicCas { ptr, .. } => {
                        if let Some((s, _)) = sa_origin[ptr.index()] {
                            slot_poisoned[s.index()] = true;
                        }
                    }
                    Inst::SlotCopy { dst_slot, .. } => {
                        slot_poisoned[dst_slot.index()] = true;
                    }
                    Inst::MemCpy { dst, .. } => {
                        if let Some((s, _)) = sa_origin[dst.index()] {
                            slot_poisoned[s.index()] = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        for si in 0..f.slots.len() {
            if slot_poisoned[si] {
                posix_fresh_slot[si] = false;
            }
        }
    }

    // Single RPO pass for exact `g0_off`, `g8_off`, `safe_target` (local stack slot / `Gpr(8)` / fresh alloc ptr),
    // and `val_fresh` (`FRESH_LOCAL` / `FRESH_INT_PARAM` / `Direct(cid)`), including uniform unescaped single-offset
    // slots (e.g. `SetLenOnDrop { len: &mut self.len }`).
    const FRESH_NONE: u32 = u32::MAX;
    const FRESH_LOCAL: u32 = u32::MAX - 1;
    const FRESH_INT_PARAM: u32 = u32::MAX - 2;
    let mut val_fresh: Vec<u32> = vec![FRESH_NONE; nv];
    let mut is_const_zero: Vec<bool> = vec![false; nv];
    if saw_alloc_ext {
        for (vi, &np) in is_nonptr_param.iter().enumerate() {
            if np {
                val_fresh[vi] = FRESH_INT_PARAM;
            }
        }
    }
    let mut slot_g_off: Vec<[Option<Option<i32>>; 4]> = vec![[None; 4]; f.slots.len()]; // None=unwritten, Some(Some(o))=uniform, Some(None)=conflict
    // With a second store of such a pointer, or a copy, the offset is open from the start: around a loop it reaches
    // loads that this pass sees before it.
    let mut slot_stores = vec![[0u32; 4]; f.slots.len()];
    for inst in rpo.iter().flat_map(|b| &f.blocks[b.index()].insts) {
        if let Inst::SlotCopy { dst_slot, .. } = *inst {
            slot_g_off[dst_slot.index()] = [Some(None); 4];
        } else if let Inst::SlotStore { slot, val, .. } = *inst {
            let si = slot.index();
            let dv = derived[val.index()];
            for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                if (dv & (1u16 << r)) != 0 {
                    slot_stores[si][k] += 1;
                    if slot_stores[si][k] > 1 {
                        slot_g_off[si][k] = Some(None);
                    }
                }
            }
        }
    }
    for &bb in &rpo {
        let blk = &f.blocks[bb.index()];
        for phi in &blk.phis {
            let mut same: [Option<i32>; 4] = [None; 4];
            let mut ok = [!phi.args.is_empty(); 4];
            let mut all_safe = !phi.args.is_empty();
            let mut merged_fresh = FRESH_LOCAL;
            let mut any_arg = false;
            for &(_, v) in &phi.args {
                if v == phi.dst {
                    continue;
                }
                any_arg = true;
                for k in 0..4 {
                    if ok[k] {
                        match (same[k], g_off[v.index()][k]) {
                            (None, Some(o)) => same[k] = Some(o),
                            (Some(a), Some(b)) if a == b => {}
                            _ => ok[k] = false,
                        }
                    }
                }
                if !safe_target[v.index()] {
                    all_safe = false;
                }
                let vf = val_fresh[v.index()];
                if merged_fresh != FRESH_NONE {
                    if vf == FRESH_NONE {
                        merged_fresh = FRESH_NONE;
                    } else if vf == FRESH_LOCAL {
                        // Neutral element.
                    } else if merged_fresh == FRESH_LOCAL {
                        merged_fresh = vf;
                    } else if merged_fresh != vf {
                        merged_fresh = FRESH_NONE;
                    }
                }
            }
            for k in 0..4 {
                if ok[k] {
                    g_off[phi.dst.index()][k] = same[k];
                }
            }
            if all_safe {
                safe_target[phi.dst.index()] = true;
            }
            if any_arg && merged_fresh != FRESH_NONE {
                val_fresh[phi.dst.index()] = merged_fresh;
            }
        }
        for inst in &blk.insts {
            match *inst {
                Inst::Const { dst, val: 0, .. } => {
                    val_fresh[dst.index()] = FRESH_LOCAL;
                    is_const_zero[dst.index()] = true;
                }
                Inst::StackAddr { dst, .. } => safe_target[dst.index()] = true,
                Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } => {
                    g_off[dst.index()] = g_off[src.index()];
                    safe_target[dst.index()] = safe_target[src.index()];
                    val_fresh[dst.index()] = val_fresh[src.index()];
                    is_const_zero[dst.index()] = is_const_zero[src.index()];
                }
                Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                    for k in 0..4 {
                        if let Some(o) = g_off[lhs.index()][k] {
                            g_off[dst.index()][k] = o.checked_add(imm as i32);
                        }
                    }
                    if safe_target[lhs.index()] {
                        safe_target[dst.index()] = true;
                    }
                    if val_fresh[lhs.index()] != FRESH_NONE && val_fresh[lhs.index()] != FRESH_INT_PARAM {
                        val_fresh[dst.index()] = val_fresh[lhs.index()];
                    }
                }
                Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm, .. } => {
                    for k in 0..4 {
                        if let Some(o) = g_off[lhs.index()][k] {
                            g_off[dst.index()][k] = o.checked_sub(imm as i32);
                        }
                    }
                    if safe_target[lhs.index()] {
                        safe_target[dst.index()] = true;
                    }
                    if val_fresh[lhs.index()] != FRESH_NONE && val_fresh[lhs.index()] != FRESH_INT_PARAM {
                        val_fresh[dst.index()] = val_fresh[lhs.index()];
                    }
                }
                Inst::SlotStore { slot, val, .. } if !slot_esc[slot.index()] => {
                    let si = slot.index();
                    let dv = derived[val.index()];
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        if (dv & (1u16 << r)) != 0 {
                            slot_g_off[si][k] = match (slot_g_off[si][k], g_off[val.index()][k]) {
                                (None, Some(o)) => Some(Some(o)),
                                (Some(Some(a)), Some(b)) if a == b => Some(Some(a)),
                                _ => Some(None),
                            };
                        }
                    }
                }
                Inst::SlotCopy { dst_slot, .. } if !slot_esc[dst_slot.index()] => {
                    slot_g_off[dst_slot.index()] = [Some(None); 4];
                }
                Inst::SlotLoad { dst, slot, off, .. } => {
                    let si = slot.index();
                    if !slot_esc[si] {
                        for k in 0..4 {
                            if let Some(Some(o)) = slot_g_off[si][k] {
                                g_off[dst.index()][k] = Some(o);
                            }
                        }
                    }
                    if !posix_fresh_slot.is_empty() && posix_fresh_slot[si] && off as i32 == posix_fresh_off[si] {
                        safe_target[dst.index()] = true;
                        val_fresh[dst.index()] = FRESH_LOCAL;
                    }
                }
                Inst::PtrIdx { dst, base, .. }
                | Inst::IntBin { dst, op: IntBinOp::Add | IntBinOp::Sub, lhs: base, .. } => {
                    if safe_target[base.index()] {
                        safe_target[dst.index()] = true;
                    }
                    if val_fresh[base.index()] != FRESH_NONE && val_fresh[base.index()] != FRESH_INT_PARAM {
                        val_fresh[dst.index()] = val_fresh[base.index()];
                    }
                }
                Inst::Call(ref ci) => match ci.target {
                    CallTarget::Ext(imp) if ext_g0.get(imp as usize).is_some_and(|t| t.0) => {
                        for &(reg, _, r) in &ci.rets {
                            safe_target[r.index()] = true;
                            if reg == AbiReg::Gpr(0) {
                                val_fresh[r.index()] = FRESH_LOCAL;
                            }
                        }
                    }
                    CallTarget::Direct(callee) if (callee as usize) < n && fns[callee as usize].is_some() => {
                        let non_g0_all_nonptr = !ci.args.iter().any(|&(reg, ty, v)| {
                            reg != AbiReg::Gpr(0) && (ty == Ty::Ptr || (derived[v.index()] & 1) != 0)
                        });
                        if non_g0_all_nonptr {
                            for &(reg, _, r) in &ci.rets {
                                if reg == AbiReg::Gpr(0) {
                                    val_fresh[r.index()] = callee;
                                }
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }

    let mut local_nc = FnAttrs::ALL_NC_MASK;
    let mut local_ro = FnAttrs::ALL_NC_MASK;
    let mut local_g0_words = 0u8;
    let mut local_mut_heap = false;
    let mut local_dir = [0u8; 4];
    let mut local_acc = [0u8; 4];
    let mut any_ret = false;
    let mut local_ret_fresh = true;
    let mut local_ret_fresh_noalias = true;
    let is_fresh_non_zero = |v: Val| -> bool {
        let vf = val_fresh[v.index()];
        vf != FRESH_NONE && vf != FRESH_INT_PARAM && !is_const_zero[v.index()]
    };
    let mut slot_has_fresh = vec![false; f.slots.len()];
    if !f.slots.is_empty() && (0..nv).any(|vi| is_fresh_non_zero(Val(vi as u32))) {
        let mut sf_converged = false;
        for _ in 0..max_iters {
            let mut ch = false;
            for &bb in &rpo {
                for inst in &f.blocks[bb.index()].insts {
                    match *inst {
                        Inst::SlotStore { slot, val, .. } if !slot_esc[slot.index()] && is_fresh_non_zero(val) => {
                            if !slot_has_fresh[slot.index()] {
                                slot_has_fresh[slot.index()] = true;
                                ch = true;
                            }
                        }
                        Inst::SlotCopy { dst_slot, src_slot, .. }
                            if !slot_esc[dst_slot.index()] && slot_has_fresh[src_slot.index()] =>
                        {
                            if !slot_has_fresh[dst_slot.index()] {
                                slot_has_fresh[dst_slot.index()] = true;
                                ch = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !ch {
                sf_converged = true;
                break;
            }
        }
        if !sf_converged {
            local_ret_fresh_noalias = false;
        }
    }
    for &bb in &rpo {
        let bi = bb.index();
        let blk = &f.blocks[bi];
        let live_exit = reach_exit[bi];
        for inst in &blk.insts {
            if local_ret_fresh_noalias {
                match *inst {
                    Inst::Store { val, .. }
                    | Inst::StoreIdx { val, .. }
                    | Inst::AtomicStore { val, .. }
                    | Inst::AtomicRmw { val, .. }
                    | Inst::AtomicCas { desired: val, .. }
                    | Inst::VecStore { val, .. }
                    | Inst::MemCpy { src: val, .. } => {
                        if is_fresh_non_zero(val) {
                            local_ret_fresh_noalias = false;
                        }
                    }
                    Inst::SlotStore { slot, val, .. } if slot_esc[slot.index()] => {
                        if is_fresh_non_zero(val) {
                            local_ret_fresh_noalias = false;
                        }
                    }
                    Inst::SlotCopy { dst_slot, src_slot, .. } if slot_esc[dst_slot.index()] => {
                        if slot_has_fresh[src_slot.index()] {
                            local_ret_fresh_noalias = false;
                        }
                    }
                    Inst::SlotLoad { slot, .. } if !slot_esc[slot.index()] && slot_has_fresh[slot.index()] => {
                        local_ret_fresh_noalias = false;
                    }
                    Inst::Call(ref ci) => {
                        let is_mem_write_dst_ext = matches!(
                            ci.target,
                            CallTarget::Ext(imp) if ext_g0.get(imp as usize).is_some_and(|t| t.2)
                        );
                        for &(reg, _, v) in &ci.args {
                            if is_fresh_non_zero(v) && !(is_mem_write_dst_ext && reg == AbiReg::Gpr(0)) {
                                local_ret_fresh_noalias = false;
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }
            match *inst {
                Inst::Const { .. }
                | Inst::Const128 { .. }
                | Inst::Param { .. }
                | Inst::StackAddr { .. }
                | Inst::GlobalAddr { .. }
                | Inst::ParamAddr { .. }
                | Inst::SlotLoad { .. }
                | Inst::Fence { .. }
                | Inst::Prefetch { .. }
                | Inst::Copy { .. }
                | Inst::Bitcast { .. }
                | Inst::Trunc { .. }
                | Inst::ZExt { .. }
                | Inst::SExt { .. }
                | Inst::IntUn { .. }
                | Inst::ICmp { .. }
                | Inst::ICmpImm { .. }
                | Inst::Select { .. }
                | Inst::IntBin {
                    op: IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor,
                    ..
                }
                | Inst::IntBinImm {
                    op:
                        IntBinOp::Add
                        | IntBinOp::Sub
                        | IntBinOp::And
                        | IntBinOp::Or
                        | IntBinOp::Xor
                        | IntBinOp::LShr
                        | IntBinOp::Shl,
                    ..
                } => {}
                Inst::Load { ty, ptr, off, .. } => {
                    let mp = derived[ptr.index()];
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        if (mp & (1u16 << r)) != 0 && local_acc[k] != 0xFF {
                            if let Some(bo) = g_off[ptr.index()][k].and_then(|b| b.checked_add(off)) {
                                local_acc[k] |= mark_word_range(bo, ty.bytes());
                            } else {
                                local_acc[k] = 0xFF;
                            }
                        }
                    }
                }
                Inst::VecLoad { ptr, off, .. } => {
                    let mp = derived[ptr.index()];
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        if (mp & (1u16 << r)) != 0 && local_acc[k] != 0xFF {
                            if let Some(bo) = g_off[ptr.index()][k].and_then(|b| b.checked_add(off)) {
                                local_acc[k] |= mark_word_range(bo, 16);
                            } else {
                                local_acc[k] = 0xFF;
                            }
                        }
                    }
                }
                Inst::AtomicLoad { ptr, .. } => {
                    let mp = derived[ptr.index()];
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        if (mp & (1u16 << r)) != 0 {
                            local_acc[k] = 0xFF;
                        }
                    }
                    if live_exit {
                        local_g0_words = 0xFF;
                    }
                }
                Inst::MemCpy { dst, src, len } => {
                    let md = derived[dst.index()];
                    let ms = derived[src.index()];
                    local_ro &= !md;
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        let bit = 1u16 << r;
                        if (md & bit) != 0 && local_dir[k] != 0xFF {
                            if let Some(bo) = g_off[dst.index()][k] {
                                local_dir[k] |= mark_word_range(bo, len);
                            } else {
                                local_dir[k] = 0xFF;
                            }
                        }
                        if (ms & bit) != 0 && local_acc[k] != 0xFF {
                            if let Some(bo) = g_off[src.index()][k] {
                                local_acc[k] |= mark_word_range(bo, len);
                            } else {
                                local_acc[k] = 0xFF;
                            }
                        }
                    }
                    if live_exit && local_g0_words != 0xFF {
                        if (md & 1) != 0 {
                            if let Some(bo) = g_off[dst.index()][0] {
                                local_g0_words |= mark_word_range(bo, len);
                            } else {
                                local_g0_words = 0xFF;
                            }
                        } else if !safe_target[dst.index()] {
                            let vf = val_fresh[dst.index()];
                            if vf < n as u32 {
                                g0_fresh_deps.push(vf);
                            } else {
                                local_g0_words = 0xFF;
                            }
                        }
                    }
                }
                Inst::PtrIdx { idx, .. } => {
                    local_nc &= !derived[idx.index()];
                }
                Inst::LoadIdx { base, idx, .. } => {
                    let mb = derived[base.index()];
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        if (mb & (1u16 << r)) != 0 {
                            local_acc[k] = 0xFF;
                        }
                    }
                    local_nc &= !derived[idx.index()];
                }
                Inst::SlotStore { slot, val, .. } => {
                    if slot_esc[slot.index()] {
                        local_nc &= !derived[val.index()];
                    }
                }
                Inst::SlotCopy { dst_slot, src_slot, .. } => {
                    if slot_esc[dst_slot.index()] {
                        local_nc &= !slot_derived[src_slot.index()];
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    let mp = derived[ptr.index()];
                    local_ro &= !mp;
                    local_nc &= !derived[val.index()];
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        if (mp & (1u16 << r)) != 0 && local_dir[k] != 0xFF {
                            if let Some(bo) = g_off[ptr.index()][k].and_then(|b| b.checked_add(off)) {
                                local_dir[k] |= mark_word_range(bo, ty.bytes());
                            } else {
                                local_dir[k] = 0xFF;
                            }
                        }
                    }
                    if live_exit && local_g0_words != 0xFF {
                        if (mp & 1) != 0 {
                            if let Some(bo) = g_off[ptr.index()][0].and_then(|b| b.checked_add(off)) {
                                local_g0_words |= mark_word_range(bo, ty.bytes());
                            } else {
                                local_g0_words = 0xFF;
                            }
                        } else if !safe_target[ptr.index()] {
                            let vf = val_fresh[ptr.index()];
                            if vf < n as u32 {
                                g0_fresh_deps.push(vf);
                            } else {
                                local_g0_words = 0xFF;
                            }
                        }
                    }
                }
                Inst::VecStore { ptr, off, val } => {
                    let mp = derived[ptr.index()];
                    local_ro &= !mp;
                    local_nc &= !derived[val.index()];
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        if (mp & (1u16 << r)) != 0 && local_dir[k] != 0xFF {
                            if let Some(bo) = g_off[ptr.index()][k].and_then(|b| b.checked_add(off)) {
                                local_dir[k] |= mark_word_range(bo, 16);
                            } else {
                                local_dir[k] = 0xFF;
                            }
                        }
                    }
                    if live_exit && local_g0_words != 0xFF {
                        if (mp & 1) != 0 {
                            if let Some(bo) = g_off[ptr.index()][0].and_then(|b| b.checked_add(off)) {
                                local_g0_words |= mark_word_range(bo, 16);
                            } else {
                                local_g0_words = 0xFF;
                            }
                        } else if !safe_target[ptr.index()] {
                            let vf = val_fresh[ptr.index()];
                            if vf < n as u32 {
                                g0_fresh_deps.push(vf);
                            } else {
                                local_g0_words = 0xFF;
                            }
                        }
                    }
                }
                Inst::AtomicStore { ptr, val, .. } | Inst::AtomicRmw { ptr, val, .. } => {
                    let mp = derived[ptr.index()];
                    local_ro &= !mp;
                    local_nc &= !derived[val.index()];
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        if (mp & (1u16 << r)) != 0 {
                            local_dir[k] = 0xFF;
                        }
                    }
                    if live_exit && !safe_target[ptr.index()] {
                        local_g0_words = 0xFF;
                    }
                }
                Inst::StoreIdx { base, idx, val, .. } => {
                    let mb = derived[base.index()];
                    local_ro &= !mb;
                    local_nc &= !(derived[idx.index()] | derived[val.index()]);
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        if (mb & (1u16 << r)) != 0 {
                            local_dir[k] = 0xFF;
                        }
                    }
                    if live_exit && !safe_target[base.index()] {
                        local_g0_words = 0xFF;
                    }
                }
                Inst::AtomicCas { ptr, expected, desired, .. } => {
                    let mp = derived[ptr.index()];
                    local_ro &= !mp;
                    local_nc &= !(derived[expected.index()] | derived[desired.index()]);
                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                        if (mp & (1u16 << r)) != 0 {
                            local_dir[k] = 0xFF;
                        }
                    }
                    if live_exit && !safe_target[ptr.index()] {
                        local_g0_words = 0xFF;
                    }
                }
                Inst::Call(ref ci) => match ci.target {
                    CallTarget::Direct(callee) if (callee as usize) < n && fns[callee as usize].is_some() => {
                        let mut v0_kind = G0_V0_SAFE;
                        let mut g0_ro_mask = 0u16;
                        let mut g0_ok = true;
                        for &(reg, ty, v) in &ci.args {
                            let m = derived[v.index()];
                            if m != 0 {
                                if let AbiReg::Gpr(cr) = reg
                                    && cr <= 8
                                {
                                    deps.push((m, callee, cr));
                                } else {
                                    local_nc &= !m;
                                }
                            }
                            for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                                if (m & (1u16 << r)) != 0 && (local_dir[k] != 0xFF || local_acc[k] != 0xFF) {
                                    if let AbiReg::Gpr(cr) = reg
                                        && cr <= 8
                                    {
                                        let sh = if tracked_gpr_idx(cr).is_some()
                                            && let Some(bo) = g_off[v.index()][k]
                                            && bo >= 0
                                            && (bo % 8) == 0
                                            && bo <= 56
                                        {
                                            (bo / 8) as u8
                                        } else {
                                            u8::MAX
                                        };
                                        dir_deps[k].push((callee, cr, sh));
                                    } else {
                                        local_dir[k] = 0xFF;
                                        local_acc[k] = 0xFF;
                                    }
                                }
                            }
                            if live_exit && local_g0_words != 0xFF && g0_ok {
                                if reg == AbiReg::Gpr(0) {
                                    if (m & 1) != 0 {
                                        if let Some(bo) = g_off[v.index()][0]
                                            && bo >= 0
                                            && (bo % 8) == 0
                                            && bo <= 56
                                        {
                                            v0_kind = (bo / 8) as u8;
                                        } else {
                                            v0_kind = G0_V0_UNSAFE;
                                        }
                                    } else if matches!(ty, Ty::Ptr | Ty::I64) && !safe_target[v.index()] {
                                        v0_kind = G0_V0_UNSAFE;
                                    }
                                } else if reg == AbiReg::Gpr(8)
                                    && matches!(ty, Ty::Ptr | Ty::I64)
                                    && !safe_target[v.index()]
                                {
                                    // Callee treats `Gpr(8)` as `safe_target`, so passing an untracked pointer in `Gpr(8)`
                                    // could allow callee to write caller memory while reporting `g0_words == 0`!
                                    g0_ok = false;
                                } else if (m & 1) != 0 {
                                    if let AbiReg::Gpr(cr) = reg
                                        && cr <= 8
                                    {
                                        g0_ro_mask |= 1u16 << cr;
                                    } else {
                                        g0_ok = false;
                                    }
                                }
                            }
                        }
                        if live_exit && local_g0_words != 0xFF {
                            if !g0_ok {
                                local_g0_words = 0xFF;
                            } else {
                                g0_deps.push((callee, v0_kind, g0_ro_mask));
                            }
                        }
                    }
                    CallTarget::Ext(imp) => {
                        let enc = ext_nc.get(imp as usize).copied().unwrap_or(0);
                        let ero = ext_ro.get(imp as usize).copied().unwrap_or(0);
                        let enm = ext_nomem.get(imp as usize).copied().unwrap_or(false);
                        let (_, safe_no_g0, is_mem_write_dst, is_pm) =
                            ext_g0.get(imp as usize).copied().unwrap_or((false, false, false, false));
                        let mut any_g0 = false;
                        let mut dst_safe = false;
                        let mut dst_fresh_callee: Option<u32> = None;
                        for &(reg, _, v) in &ci.args {
                            let m = derived[v.index()];
                            if (m & 1) != 0 {
                                any_g0 = true;
                            }
                            if reg == AbiReg::Gpr(0) && (m & 1) == 0 {
                                if safe_target[v.index()] {
                                    dst_safe = true;
                                } else if val_fresh[v.index()] < n as u32 {
                                    dst_fresh_callee = Some(val_fresh[v.index()]);
                                }
                            }
                            if m != 0 {
                                let ok_nc = matches!(reg, AbiReg::Gpr(cr) if cr <= 8 && (enc & (1u16 << cr)) != 0);
                                if !ok_nc {
                                    local_nc &= !m;
                                }
                                let ok_ro = matches!(reg, AbiReg::Gpr(cr) if cr <= 8 && (ero & (1u16 << cr)) != 0);
                                if !ok_ro {
                                    local_ro &= !m;
                                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                                        if (m & (1u16 << r)) != 0 {
                                            local_dir[k] = 0xFF;
                                        }
                                    }
                                }
                                if !enm {
                                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                                        if (m & (1u16 << r)) != 0 {
                                            local_acc[k] = 0xFF;
                                        }
                                    }
                                }
                            }
                        }
                        if live_exit && ext_mut_heap.get(imp as usize).copied().unwrap_or(false) {
                            local_mut_heap = true;
                        }
                        if live_exit && local_g0_words != 0xFF {
                            if !any_g0 && safe_no_g0 && (!is_pm || dst_safe) {
                                // Safe allocator / deallocator / pure read-only ext call (and `posix_memalign` into local stack).
                            } else if !any_g0 && is_mem_write_dst && dst_safe {
                                // `_memcpy`/`_memset` into proven local stack or fresh alloc.
                            } else if !any_g0 && is_mem_write_dst && let Some(fc) = dst_fresh_callee {
                                g0_fresh_deps.push(fc);
                            } else {
                                local_g0_words = 0xFF;
                            }
                        }
                    }
                    CallTarget::Direct(_) | CallTarget::Indirect(_) => {
                        if let CallTarget::Indirect(fp) = ci.target {
                            local_nc &= !derived[fp.index()];
                        }
                        for &(_, _, v) in &ci.args {
                            let m = derived[v.index()];
                            local_nc &= !m;
                            for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                                if (m & (1u16 << r)) != 0 {
                                    local_dir[k] = 0xFF;
                                    local_acc[k] = 0xFF;
                                }
                            }
                        }
                        if live_exit {
                            local_g0_words = 0xFF;
                        }
                    }
                },
                _ => {
                    inst.for_each_use(|v| {
                        local_nc &= !derived[v.index()];
                    });
                }
            }
        }
        match &blk.term {
            Terminator::Ret(rets) => {
                any_ret = true;
                for &(_, _, v) in rets {
                    local_nc &= !derived[v.index()];
                }
                if local_ret_fresh {
                    if let Some(&(_, rty, rv)) = rets.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(0)) {
                        let vf = val_fresh[rv.index()];
                        if vf == FRESH_LOCAL || vf == FRESH_INT_PARAM {
                            // Fresh alloc / Const(0) / ZST align param in an allocator fn.
                            if vf == FRESH_INT_PARAM || !matches!(rty, Ty::Ptr | Ty::I64) {
                                local_ret_fresh_noalias = false;
                            }
                        } else if vf < n as u32 {
                            ret_fresh_deps.push(vf);
                            if !matches!(rty, Ty::Ptr | Ty::I64) {
                                local_ret_fresh_noalias = false;
                            }
                        } else {
                            local_ret_fresh = false;
                            local_ret_fresh_noalias = false;
                        }
                    } else {
                        local_ret_fresh = false;
                        local_ret_fresh_noalias = false;
                    }
                } else {
                    local_ret_fresh_noalias = false;
                }
            }
            Terminator::TailCall { target, args } => {
                local_ret_fresh = false;
                local_ret_fresh_noalias = false;
                match *target {
                    CallTarget::Direct(callee) if (callee as usize) < n && fns[callee as usize].is_some() => {
                        let mut v0_kind = G0_V0_SAFE;
                        let mut g0_ro_mask = 0u16;
                        let mut g0_ok = true;
                        for &(reg, ty, v) in args {
                            let m = derived[v.index()];
                            if m != 0 {
                                if let AbiReg::Gpr(cr) = reg
                                    && cr <= 8
                                {
                                    deps.push((m, callee, cr));
                                } else {
                                    local_nc &= !m;
                                }
                            }
                            for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                                if (m & (1u16 << r)) != 0 && (local_dir[k] != 0xFF || local_acc[k] != 0xFF) {
                                    if let AbiReg::Gpr(cr) = reg
                                        && cr <= 8
                                    {
                                        let sh = if tracked_gpr_idx(cr).is_some()
                                            && let Some(bo) = g_off[v.index()][k]
                                            && bo >= 0
                                            && (bo % 8) == 0
                                            && bo <= 56
                                        {
                                            (bo / 8) as u8
                                        } else {
                                            u8::MAX
                                        };
                                        dir_deps[k].push((callee, cr, sh));
                                    } else {
                                        local_dir[k] = 0xFF;
                                        local_acc[k] = 0xFF;
                                    }
                                }
                            }
                            if live_exit && local_g0_words != 0xFF && g0_ok {
                                if reg == AbiReg::Gpr(0) {
                                    if (m & 1) != 0 {
                                        if let Some(bo) = g_off[v.index()][0]
                                            && bo >= 0
                                            && (bo % 8) == 0
                                            && bo <= 56
                                        {
                                            v0_kind = (bo / 8) as u8;
                                        } else {
                                            v0_kind = G0_V0_UNSAFE;
                                        }
                                    } else if matches!(ty, Ty::Ptr | Ty::I64) && !safe_target[v.index()] {
                                        v0_kind = G0_V0_UNSAFE;
                                    }
                                } else if reg == AbiReg::Gpr(8)
                                    && matches!(ty, Ty::Ptr | Ty::I64)
                                    && !safe_target[v.index()]
                                {
                                    // Callee treats `Gpr(8)` as `safe_target`, so passing an untracked pointer in `Gpr(8)`
                                    // could allow callee to write caller memory while reporting `g0_words == 0`!
                                    g0_ok = false;
                                } else if (m & 1) != 0 {
                                    if let AbiReg::Gpr(cr) = reg
                                        && cr <= 8
                                    {
                                        g0_ro_mask |= 1u16 << cr;
                                    } else {
                                        g0_ok = false;
                                    }
                                }
                            }
                        }
                        if live_exit && local_g0_words != 0xFF {
                            if !g0_ok {
                                local_g0_words = 0xFF;
                            } else {
                                g0_deps.push((callee, v0_kind, g0_ro_mask));
                            }
                        }
                    }
                    CallTarget::Ext(imp) => {
                        let enc = ext_nc.get(imp as usize).copied().unwrap_or(0);
                        let ero = ext_ro.get(imp as usize).copied().unwrap_or(0);
                        let enm = ext_nomem.get(imp as usize).copied().unwrap_or(false);
                        for &(reg, _, v) in args {
                            let m = derived[v.index()];
                            if m != 0 {
                                let ok_nc = matches!(reg, AbiReg::Gpr(cr) if cr <= 8 && (enc & (1u16 << cr)) != 0);
                                if !ok_nc {
                                    local_nc &= !m;
                                }
                                let ok_ro = matches!(reg, AbiReg::Gpr(cr) if cr <= 8 && (ero & (1u16 << cr)) != 0);
                                if !ok_ro {
                                    local_ro &= !m;
                                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                                        if (m & (1u16 << r)) != 0 {
                                            local_dir[k] = 0xFF;
                                        }
                                    }
                                }
                                if !enm {
                                    for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                                        if (m & (1u16 << r)) != 0 {
                                            local_acc[k] = 0xFF;
                                        }
                                    }
                                }
                            }
                        }
                        if live_exit {
                            if ext_mut_heap.get(imp as usize).copied().unwrap_or(false) {
                                local_mut_heap = true;
                            }
                            local_g0_words = 0xFF;
                        }
                    }
                    CallTarget::Direct(_) | CallTarget::Indirect(_) => {
                        if let CallTarget::Indirect(fp) = *target {
                            local_nc &= !derived[fp.index()];
                        }
                        for &(_, _, v) in args {
                            let m = derived[v.index()];
                            local_nc &= !m;
                            for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                                if (m & (1u16 << r)) != 0 {
                                    local_dir[k] = 0xFF;
                                    local_acc[k] = 0xFF;
                                }
                            }
                        }
                        if live_exit {
                            local_g0_words = 0xFF;
                        }
                    }
                }
            }
            Terminator::Switch { val, .. } => {
                local_nc &= !derived[val.index()];
            }
            Terminator::Jump(_)
            | Terminator::BrIf { .. }
            | Terminator::BrICmp { .. }
            | Terminator::BrICmpImm { .. }
            | Terminator::Trap
            | Terminator::Unreachable => {}
        }
    }

    let mut access = [0u8; 4];
    for k in 0..4 {
        access[k] = local_acc[k] | local_dir[k];
    }
    LocalAliasScan {
        nc: local_nc,
        ro: local_ro & local_nc,
        g0_strict: local_g0_words,
        direct: local_dir,
        access,
        ret_fresh: any_ret && local_ret_fresh && (saw_alloc_ext || !ret_fresh_deps.is_empty()),
        ret_fresh_noalias: any_ret
            && local_ret_fresh_noalias
            && !local_mut_heap
            && (saw_alloc_ext || !ret_fresh_deps.is_empty()),
        may_mut_heap: local_mut_heap,
        sret_cand: has_sret_ptr && f.blocks.len() <= 256,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LinVal {
    Unknown,
    Const(i64),
    /// `Gpr(ag) + delta`
    Param(u8, i64),
    /// `entry_[Gpr(sg) + off] + delta`
    InitField(u8, u16, i64),
    /// `entry_[Gpr(sg) + off] + Gpr(ag) + delta`
    InitPlusParam(u8, u16, u8, i64),
    /// `entry_[Gpr(sg) + off] + saturating_sub(Gpr(ag), 1)`
    InitPlusParamSatSub1(u8, u16, u8),
    /// `saturating_sub(Gpr(ag), 1)`
    ParamSatSub1(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParamCond {
    EqZero,
    NeZero,
    LeOne,
    GeTwo,
}

impl LinVal {
    #[inline]
    fn add_const(self, d: i64) -> Self {
        match self {
            Self::Const(c) => c.checked_add(d).map_or(Self::Unknown, Self::Const),
            Self::Param(ag, c) => c.checked_add(d).map_or(Self::Unknown, |nc| Self::Param(ag, nc)),
            Self::InitField(sg, off, c) => c.checked_add(d).map_or(Self::Unknown, |nc| Self::InitField(sg, off, nc)),
            Self::InitPlusParam(sg, off, ag, c) => {
                c.checked_add(d).map_or(Self::Unknown, |nc| Self::InitPlusParam(sg, off, ag, nc))
            }
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn add(a: Self, b: Self) -> Self {
        match (a, b) {
            (Self::Const(c), x) | (x, Self::Const(c)) => x.add_const(c),
            (Self::InitField(sg, off, c1), Self::Param(ag, c2))
            | (Self::Param(ag, c2), Self::InitField(sg, off, c1)) => {
                c1.checked_add(c2).map_or(Self::Unknown, |nc| Self::InitPlusParam(sg, off, ag, nc))
            }
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn sub(a: Self, b: Self) -> Self {
        match b {
            Self::Const(c) => c.checked_neg().map_or(Self::Unknown, |nc| a.add_const(nc)),
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn refine(self, cond: Option<(u8, ParamCond)>) -> Self {
        let Some((ag, pc)) = cond else {
            return self;
        };
        match (self, pc) {
            (Self::InitPlusParamSatSub1(sg, off, a), ParamCond::EqZero) if a == ag => {
                Self::InitPlusParam(sg, off, ag, 0)
            }
            (Self::ParamSatSub1(a), ParamCond::EqZero) if a == ag => Self::Param(ag, 0),
            (Self::InitPlusParamSatSub1(sg, off, a), ParamCond::NeZero | ParamCond::GeTwo) if a == ag => {
                Self::InitPlusParam(sg, off, ag, -1)
            }
            (Self::ParamSatSub1(a), ParamCond::NeZero | ParamCond::GeTwo) if a == ag => Self::Param(ag, -1),
            (Self::InitField(sg, off, 0), ParamCond::LeOne) => Self::InitPlusParamSatSub1(sg, off, ag),
            (Self::Const(0), ParamCond::LeOne) => Self::ParamSatSub1(ag),
            _ => self,
        }
    }

    fn unify(a: Self, ca: Option<(u8, ParamCond)>, b: Self, cb: Option<(u8, ParamCond)>) -> Self {
        let ra = a.refine(ca);
        let rb = b.refine(cb);
        if ra == rb {
            return ra;
        }
        match (ra, rb) {
            (Self::InitPlusParam(sg, off, ag, -1), Self::InitPlusParamSatSub1(sg2, off2, ag2))
            | (Self::InitPlusParamSatSub1(sg2, off2, ag2), Self::InitPlusParam(sg, off, ag, -1))
                if sg == sg2 && off == off2 && ag == ag2 =>
            {
                return Self::InitPlusParamSatSub1(sg, off, ag);
            }
            (Self::Param(ag, -1), Self::ParamSatSub1(ag2)) | (Self::ParamSatSub1(ag2), Self::Param(ag, -1))
                if ag == ag2 =>
            {
                return Self::ParamSatSub1(ag);
            }
            _ => {}
        }
        if let Some((ag, ParamCond::EqZero)) = cb {
            match (ra, rb) {
                (Self::Param(ag2, d), Self::Const(d2)) if ag == ag2 && d == d2 => return Self::Param(ag, d),
                (Self::InitPlusParam(sg, off, ag2, d), Self::InitField(sg2, off2, d2))
                    if sg == sg2 && off == off2 && ag == ag2 && d == d2 =>
                {
                    return Self::InitPlusParam(sg, off, ag, d);
                }
                _ => {}
            }
        }
        if let Some((ag, ParamCond::EqZero)) = ca {
            match (rb, ra) {
                (Self::Param(ag2, d), Self::Const(d2)) if ag == ag2 && d == d2 => return Self::Param(ag, d),
                (Self::InitPlusParam(sg, off, ag2, d), Self::InitField(sg2, off2, d2))
                    if sg == sg2 && off == off2 && ag == ag2 && d == d2 =>
                {
                    return Self::InitPlusParam(sg, off, ag, d);
                }
                _ => {}
            }
        }
        if let Some((ag, ParamCond::LeOne)) = ca {
            match (ra, rb) {
                (Self::InitField(sg, off, 0), Self::InitPlusParam(sg2, off2, ag2, -1))
                    if sg == sg2 && off == off2 && ag == ag2 =>
                {
                    return Self::InitPlusParamSatSub1(sg, off, ag);
                }
                (Self::Const(0), Self::Param(ag2, -1)) if ag == ag2 => return Self::ParamSatSub1(ag),
                _ => {}
            }
        }
        if let Some((ag, ParamCond::LeOne)) = cb {
            match (rb, ra) {
                (Self::InitField(sg, off, 0), Self::InitPlusParam(sg2, off2, ag2, -1))
                    if sg == sg2 && off == off2 && ag == ag2 =>
                {
                    return Self::InitPlusParamSatSub1(sg, off, ag);
                }
                (Self::Const(0), Self::Param(ag2, -1)) if ag == ag2 => return Self::ParamSatSub1(ag),
                _ => {}
            }
        }
        Self::Unknown
    }
}

#[derive(Clone, Copy)]
enum CmpDef {
    Imm(ICmpOp, Val, u64),
    Reg(ICmpOp, Val, Val),
}

#[derive(Clone, Copy)]
struct StepRec {
    hdr_bi: usize,
    pre_bi: usize,
    latch_bi: usize,
    phi_dst: Val,
    init_val: Val,
    next_val: Val,
    delta: i8,
}

#[derive(Clone, Default)]
struct EdgeInfo {
    param_cond: Option<(u8, ParamCond)>,
    refined: Vec<(Val, LinVal)>,
}

/// Proves interprocedural normal-return sret/self field writes:
/// - `SetParam` (`[Gpr(sg) + off] = Gpr(ag)`, e.g. `alloc::vec::from_elem`),
/// - `AddParam` (`[Gpr(sg) + off] += Gpr(ag)`, e.g. `Vec::extend_with`),
/// - `SetZero` (`[Gpr(sg) + off] = 0`, e.g. `Vec::with_capacity_in` / `Vec::new`).
fn analyze_sret_copy(f: &SsaFn, attrs: &[FnAttrs], g0_words: &[u8]) -> (u8, u8, u8, SretCopy) {
    let nb = f.blocks.len();
    let nv = f.val_ty.len();
    if nb == 0 || nv == 0 || nb > 256 {
        return (0, 0, 0, SretCopy::NONE);
    }

    let rpo = f.rpo();
    let reach_exit = blocks_reaching_normal_exit(f, &rpo);
    if !reach_exit[0] {
        return (0, 0, 0, SretCopy::NONE);
    }

    let mut rpo_pos = vec![usize::MAX; nb];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut is_lpad = vec![false; nb];
    for (idx, &bb) in rpo.iter().enumerate() {
        let bi = bb.index();
        rpo_pos[bi] = idx;
        for inst in &f.blocks[bi].insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
                && lp.index() < nb
            {
                is_lpad[lp.index()] = true;
            }
        }
        f.blocks[bi].for_each_succ(|s| {
            let si = s.index();
            if si < nb && !preds[si].contains(&bi) {
                preds[si].push(bi);
            }
        });
    }

    let mut ptr_param: Vec<(u8, i32)> = vec![(u8::MAX, 0); nv];
    let mut slot_base: Vec<Option<(SlotId, i32)>> = vec![None; nv];
    let mut val_lin: Vec<LinVal> = vec![LinVal::Unknown; nv];
    let mut val_cmp: Vec<Option<CmpDef>> = vec![None; nv];
    let mut const_i64: Vec<Option<i64>> = vec![None; nv];
    let mut add_sub_def: Vec<Option<(Val, i8)>> = vec![None; nv];

    for inst in &f.blocks[0].insts {
        if let Inst::Param { dst, ty, reg: AbiReg::Gpr(r) } = *inst {
            if matches!(r, 0 | 8) && matches!(ty, Ty::Ptr | Ty::I64) {
                ptr_param[dst.index()] = (r, 0);
            }
            if r <= 7 && ty == Ty::I64 {
                val_lin[dst.index()] = LinVal::Param(r, 0);
            }
        }
    }

    // Pre-scan constants and `+1`/`-1` defs so we can identify lockstep `+1`/`-1` loop recurrences cleanly.
    for &bb in &rpo {
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::Const { dst, ty: Ty::I64, val } => {
                    const_i64[dst.index()] = Some(val as i64);
                }
                Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs, imm: 1 } => {
                    add_sub_def[dst.index()] = Some((lhs, 1));
                }
                Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs, imm: 1 } => {
                    add_sub_def[dst.index()] = Some((lhs, -1));
                }
                Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs, rhs } => {
                    if const_i64[rhs.index()] == Some(1) {
                        add_sub_def[dst.index()] = Some((lhs, 1));
                    } else if const_i64[lhs.index()] == Some(1) {
                        add_sub_def[dst.index()] = Some((rhs, 1));
                    }
                }
                Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs, rhs } => {
                    if const_i64[rhs.index()] == Some(1) {
                        add_sub_def[dst.index()] = Some((lhs, -1));
                    }
                }
                Inst::Copy { dst, src, .. } => {
                    if let Some(d) = add_sub_def[src.index()] {
                        add_sub_def[dst.index()] = Some(d);
                    }
                }
                _ => {}
            }
        }
    }

    // Collect 2-input `+1` / `-1` loop Phis (e.g. `for _ in 1..n` iv + `SetLenOnDrop` local_len).
    let mut step_recs: Vec<StepRec> = Vec::new();
    for &bb in &rpo {
        let bi = bb.index();
        if !reach_exit[bi] {
            continue;
        }
        for phi in &f.blocks[bi].phis {
            if phi.ty != Ty::I64 || phi.args.len() != 2 {
                continue;
            }
            let (p0, v0) = (phi.args[0].0.index(), phi.args[0].1);
            let (p1, v1) = (phi.args[1].0.index(), phi.args[1].1);
            let (pre_bi, init_val, latch_bi, next_val) = if rpo_pos[p0] < rpo_pos[bi] && rpo_pos[p1] >= rpo_pos[bi] {
                (p0, v0, p1, v1)
            } else if rpo_pos[p1] < rpo_pos[bi] && rpo_pos[p0] >= rpo_pos[bi] {
                (p1, v1, p0, v0)
            } else {
                continue;
            };
            if let Some((base, delta)) = add_sub_def[next_val.index()]
                && base == phi.dst
            {
                step_recs.push(StepRec {
                    hdr_bi: bi,
                    pre_bi,
                    latch_bi,
                    phi_dst: phi.dst,
                    init_val,
                    next_val,
                    delta,
                });
            }
        }
    }

    let mut visited = vec![false; nb];
    let mut out_sret: Vec<Vec<(u8, u16, LinVal)>> = vec![Vec::new(); nb];
    let mut out_slot: Vec<Vec<(SlotId, u16, LinVal)>> = vec![Vec::new(); nb];
    let mut out_clob: Vec<[u8; 9]> = vec![[0u8; 9]; nb];
    let mut out_pcond: Vec<Option<(u8, ParamCond)>> = vec![None; nb];
    let mut out_ovr: Vec<Vec<(Val, LinVal)>> = vec![Vec::new(); nb];
    let mut edge_info: FxMap<(usize, usize), EdgeInfo> = FxMap::default();
    let mut exit_facts: Option<Vec<(u8, u16, LinVal)>> = None;

    let merge_sret = |acc: &mut Vec<(u8, u16, LinVal)>,
                      ca: Option<(u8, ParamCond)>,
                      other: &[(u8, u16, LinVal)],
                      cb: Option<(u8, ParamCond)>| {
        let mut merged = Vec::new();
        for &(sg, off, lv_a) in acc.iter() {
            if let Some(&(_, _, lv_b)) = other.iter().find(|&&(osg, ooff, _)| osg == sg && ooff == off) {
                let u = LinVal::unify(lv_a, ca, lv_b, cb);
                if u != LinVal::Unknown {
                    merged.push((sg, off, u));
                }
            }
        }
        *acc = merged;
    };

    for &bb in &rpo {
        let bi = bb.index();
        if !reach_exit[bi] {
            continue;
        }
        let mut cur_sret: Vec<(u8, u16, LinVal)> = Vec::new();
        let mut cur_slot: Vec<(SlotId, u16, LinVal)> = Vec::new();
        let mut cur_clob = [0u8; 9];
        let mut cur_pcond: Option<(u8, ParamCond)> = None;
        let mut cur_ovr: Vec<(Val, LinVal)> = Vec::new();

        if bi != 0 {
            let live_preds: Vec<usize> = preds[bi].iter().copied().filter(|&p| reach_exit[p]).collect();
            let all_visited = !is_lpad[bi] && !live_preds.is_empty() && live_preds.iter().all(|&p| visited[p]);
            if all_visited {
                let p0 = live_preds[0];
                let e0 = edge_info.get(&(p0, bi));
                let c0 = e0.and_then(|e| e.param_cond).or(out_pcond[p0]);
                cur_sret = out_sret[p0]
                    .iter()
                    .map(|&(sg, o, lv)| (sg, o, lv.refine(c0)))
                    .collect();
                cur_slot = out_slot[p0]
                    .iter()
                    .map(|&(s, o, lv)| (s, o, lv.refine(c0)))
                    .collect();
                cur_clob = out_clob[p0];
                cur_pcond = c0;
                if live_preds.len() == 1 {
                    cur_ovr = out_ovr[p0].clone();
                    if let Some(e) = e0 {
                        for &(v, lv) in &e.refined {
                            if let Some(slot) = cur_ovr.iter_mut().find(|(ev, _)| *ev == v) {
                                slot.1 = lv;
                            } else if cur_ovr.len() < 8 {
                                cur_ovr.push((v, lv));
                            }
                        }
                    }
                } else {
                    for &p in &live_preds[1..] {
                        let ep = edge_info.get(&(p, bi));
                        let cp = ep.and_then(|e| e.param_cond).or(out_pcond[p]);
                        merge_sret(&mut cur_sret, cur_pcond, &out_sret[p], cp);
                        let mut next_slot = Vec::new();
                        for &(s, o, lv_a) in &cur_slot {
                            if let Some(&(_, _, lv_b)) =
                                out_slot[p].iter().find(|&&(os, oo, _)| os == s && oo == o)
                            {
                                let u = LinVal::unify(lv_a, cur_pcond, lv_b, cp);
                                if u != LinVal::Unknown {
                                    next_slot.push((s, o, u));
                                }
                            }
                        }
                        cur_slot = next_slot;
                        for r in 0..9 {
                            cur_clob[r] |= out_clob[p][r];
                        }
                        if cur_pcond != cp {
                            cur_pcond = None;
                        }
                    }
                }
            } else {
                // Loop header (has unvisited backedge): conservatively mark sret/self clobbered for loads inside loop.
                cur_clob = [0xFF; 9];
            }
        }

        let blk = &f.blocks[bi];
        for phi in &blk.phis {
            // Propagate uniform `ptr_param` / `slot_base`.
            let mut same_ptr: Option<(u8, i32)> = None;
            let mut ptr_ok = !phi.args.is_empty();
            let mut same_slot: Option<(SlotId, i32)> = None;
            let mut slot_ok = !phi.args.is_empty();
            let mut merged_lin: Option<(LinVal, Option<(u8, ParamCond)>)> = None;
            let mut lin_ok = phi.ty == Ty::I64 && !phi.args.is_empty();
            for &(pb, av) in &phi.args {
                let pi = pb.index();
                if !reach_exit[pi] || av == phi.dst {
                    continue;
                }
                if ptr_ok {
                    let pp = ptr_param[av.index()];
                    if pp.0 == u8::MAX {
                        ptr_ok = false;
                    } else {
                        match same_ptr {
                            None => same_ptr = Some(pp),
                            Some(cur) if cur == pp => {}
                            _ => ptr_ok = false,
                        }
                    }
                }
                if slot_ok {
                    match (same_slot, slot_base[av.index()]) {
                        (None, Some(sb)) => same_slot = Some(sb),
                        (Some(cur), Some(sb)) if cur == sb => {}
                        _ => slot_ok = false,
                    }
                }
                if lin_ok {
                    if !visited[pi] {
                        lin_ok = false;
                    } else {
                        let ep = edge_info.get(&(pi, bi));
                        let cp = ep.and_then(|e| e.param_cond).or(out_pcond[pi]);
                        let av_lv = ep
                            .and_then(|e| e.refined.iter().find(|&&(v, _)| v == av).map(|&(_, lv)| lv))
                            .or_else(|| out_ovr[pi].iter().find(|&&(v, _)| v == av).map(|&(_, lv)| lv))
                            .unwrap_or(val_lin[av.index()]);
                        if av_lv == LinVal::Unknown {
                            lin_ok = false;
                        } else {
                            match merged_lin {
                                None => merged_lin = Some((av_lv.refine(cp), cp)),
                                Some((cur_lv, cur_c)) => {
                                    let u = LinVal::unify(cur_lv, cur_c, av_lv, cp);
                                    if u == LinVal::Unknown {
                                        lin_ok = false;
                                    } else {
                                        let next_c = if cur_c == cp { cur_c } else { None };
                                        merged_lin = Some((u, next_c));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if ptr_ok
                && let Some(pp) = same_ptr
            {
                ptr_param[phi.dst.index()] = pp;
            }
            if slot_ok
                && let Some(sb) = same_slot
            {
                slot_base[phi.dst.index()] = Some(sb);
            }
            if lin_ok
                && let Some((lv, _)) = merged_lin
            {
                val_lin[phi.dst.index()] = lv;
            }
        }

        let lookup_lin = |v: Val, val_lin: &[LinVal], ovr: &[(Val, LinVal)], pcond: Option<(u8, ParamCond)>| -> LinVal {
            let base = ovr.iter().find(|&&(ev, _)| ev == v).map_or(val_lin[v.index()], |&(_, lv)| lv);
            base.refine(pcond)
        };

        for inst in &blk.insts {
            match *inst {
                Inst::Const { dst, ty: Ty::I64, val } => {
                    val_lin[dst.index()] = LinVal::Const(val as i64);
                }
                Inst::Copy { dst, src, .. } => {
                    ptr_param[dst.index()] = ptr_param[src.index()];
                    slot_base[dst.index()] = slot_base[src.index()];
                    val_lin[dst.index()] = lookup_lin(src, &val_lin, &cur_ovr, cur_pcond);
                    val_cmp[dst.index()] = val_cmp[src.index()];
                }
                Inst::Bitcast { dst, src, .. } => {
                    ptr_param[dst.index()] = ptr_param[src.index()];
                    slot_base[dst.index()] = slot_base[src.index()];
                }
                Inst::StackAddr { dst, slot, off } => {
                    slot_base[dst.index()] = Some((slot, off));
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs, imm } => {
                    let (pg, po) = ptr_param[lhs.index()];
                    if pg != u8::MAX
                        && let Some(no) = po.checked_add(imm as i32)
                    {
                        ptr_param[dst.index()] = (pg, no);
                    }
                    if let Some((s, so)) = slot_base[lhs.index()]
                        && let Some(no) = so.checked_add(imm as i32)
                    {
                        slot_base[dst.index()] = Some((s, no));
                    }
                    if ty == Ty::I64 {
                        val_lin[dst.index()] = lookup_lin(lhs, &val_lin, &cur_ovr, cur_pcond).add_const(imm as i64);
                    }
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::Sub, lhs, imm } => {
                    let (pg, po) = ptr_param[lhs.index()];
                    if pg != u8::MAX
                        && let Some(no) = po.checked_sub(imm as i32)
                    {
                        ptr_param[dst.index()] = (pg, no);
                    }
                    if let Some((s, so)) = slot_base[lhs.index()]
                        && let Some(no) = so.checked_sub(imm as i32)
                    {
                        slot_base[dst.index()] = Some((s, no));
                    }
                    if ty == Ty::I64
                        && let Some(neg) = (imm as i64).checked_neg()
                    {
                        val_lin[dst.index()] = lookup_lin(lhs, &val_lin, &cur_ovr, cur_pcond).add_const(neg);
                    }
                }
                Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs, rhs } => {
                    let la = lookup_lin(lhs, &val_lin, &cur_ovr, cur_pcond);
                    let lb = lookup_lin(rhs, &val_lin, &cur_ovr, cur_pcond);
                    val_lin[dst.index()] = LinVal::add(la, lb);
                }
                Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs, rhs } => {
                    let la = lookup_lin(lhs, &val_lin, &cur_ovr, cur_pcond);
                    let lb = lookup_lin(rhs, &val_lin, &cur_ovr, cur_pcond);
                    val_lin[dst.index()] = LinVal::sub(la, lb);
                }
                Inst::ICmpImm { dst, ty: Ty::I64, op, lhs, imm } => {
                    val_cmp[dst.index()] = Some(CmpDef::Imm(op, lhs, imm));
                }
                Inst::ICmp { dst, ty: Ty::I64, op, lhs, rhs } => {
                    val_cmp[dst.index()] = Some(CmpDef::Reg(op, lhs, rhs));
                }
                Inst::SlotLoad { dst, ty: Ty::I64, slot, off } => {
                    if let Some(&(_, _, lv)) =
                        cur_slot.iter().find(|&&(cs, co, _)| cs == slot && (co as u32) == off)
                    {
                        val_lin[dst.index()] = lv;
                    }
                }
                Inst::Load { dst, ty: Ty::I64, ptr, off } => {
                    if let Some((s, bo)) = slot_base[ptr.index()]
                        && let Some(tot) = bo.checked_add(off)
                        && (0..=64).contains(&tot)
                    {
                        if let Some(&(_, _, lv)) =
                            cur_slot.iter().find(|&&(cs, co, _)| cs == s && co == tot as u16)
                        {
                            val_lin[dst.index()] = lv;
                        }
                    } else if ptr_param[ptr.index()].0 != u8::MAX {
                        let (sg, bo) = ptr_param[ptr.index()];
                        if let Some(tot) = bo.checked_add(off)
                            && (0..=64).contains(&tot)
                        {
                            if let Some(&(_, _, lv)) =
                                cur_sret.iter().find(|&&(csg, co, _)| csg == sg && co == tot as u16)
                            {
                                val_lin[dst.index()] = lv;
                            } else if (tot % 8) == 0 {
                                let w = ((tot as u32) / 8).min(7);
                                if (cur_clob[sg as usize] & (1u8 << w)) == 0 {
                                    val_lin[dst.index()] = LinVal::InitField(sg, tot as u16, 0);
                                }
                            }
                        }
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    if let Some((s, base_o)) = slot_base[ptr.index()] {
                        let tot = base_o.saturating_add(off);
                        let sz = ty.bytes() as i32;
                        cur_slot.retain(|&(cs, co, _)| {
                            cs != s || (co as i32) + 8 <= tot || tot + sz <= (co as i32)
                        });
                        if ty == Ty::I64 && (0..=64).contains(&tot) {
                            let lv = lookup_lin(val, &val_lin, &cur_ovr, cur_pcond);
                            if lv != LinVal::Unknown && cur_slot.len() < 12 {
                                cur_slot.push((s, tot as u16, lv));
                            }
                        }
                    } else if ptr_param[ptr.index()].0 != u8::MAX {
                        let (sg, base_o) = ptr_param[ptr.index()];
                        let tot = base_o.saturating_add(off);
                        let sz = ty.bytes() as i32;
                        cur_clob[sg as usize] |= mark_word_range(tot, ty.bytes());
                        cur_sret.retain(|&(csg, co, _)| {
                            csg != sg || (co as i32) + 8 <= tot || tot + sz <= (co as i32)
                        });
                        if ty == Ty::I64 && (0..=64).contains(&tot) {
                            let lv = lookup_lin(val, &val_lin, &cur_ovr, cur_pcond);
                            if lv != LinVal::Unknown && cur_sret.len() < 12 {
                                cur_sret.push((sg, tot as u16, lv));
                            }
                        }
                    } else {
                        cur_sret.clear();
                        cur_slot.retain(|&(cs, _, _)| !f.slots[cs.index()].escaped);
                        cur_clob = [0xFF; 9];
                    }
                }
                Inst::SlotStore { slot, off, ty, val } => {
                    let sz = ty.bytes();
                    cur_slot.retain(|&(cs, co, _)| cs != slot || (co as u32) + 8 <= off || off + sz <= (co as u32));
                    if ty == Ty::I64 && off <= 64 {
                        let lv = lookup_lin(val, &val_lin, &cur_ovr, cur_pcond);
                        if lv != LinVal::Unknown && cur_slot.len() < 12 {
                            cur_slot.push((slot, off as u16, lv));
                        }
                    }
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    let mut copied = Vec::new();
                    for &(cs, co, lv) in &cur_slot {
                        if cs == src_slot && (co as u32) >= src_off && (co as u32) + 8 <= src_off + len {
                            let new_o = dst_off + ((co as u32) - src_off);
                            if new_o <= 64 {
                                copied.push((dst_slot, new_o as u16, lv));
                            }
                        }
                    }
                    cur_slot.retain(|&(cs, co, _)| {
                        cs != dst_slot || (co as u32) + 8 <= dst_off || dst_off + len <= (co as u32)
                    });
                    for item in copied {
                        if cur_slot.len() < 12 {
                            cur_slot.push(item);
                        }
                    }
                }
                Inst::MemCpy { dst, src, len } => {
                    if ptr_param[dst.index()].0 != u8::MAX {
                        let (sg, doff) = ptr_param[dst.index()];
                        cur_clob[sg as usize] |= mark_word_range(doff, len);
                        if doff >= 0 {
                            let d0 = doff as u32;
                            cur_sret.retain(|&(csg, co, _)| {
                                csg != sg || (co as u32) + 8 <= d0 || (co as u32) >= d0.saturating_add(len)
                            });
                            if let Some((ss, so)) = slot_base[src.index()]
                                && so >= 0
                            {
                                let so_u = so as u32;
                                for &(cs, co, lv) in &cur_slot {
                                    if cs == ss && (co as u32) >= so_u && (co as u32) + 8 <= so_u + len {
                                        let rel = d0 + ((co as u32) - so_u);
                                        if rel <= 64 && cur_sret.len() < 12 {
                                            cur_sret.push((sg, rel as u16, lv));
                                        }
                                    }
                                }
                            }
                        } else {
                            cur_sret.retain(|&(csg, _, _)| csg != sg);
                        }
                    } else if let Some((ds, doff)) = slot_base[dst.index()]
                        && doff >= 0
                    {
                        let do_u = doff as u32;
                        cur_slot.retain(|&(cs, co, _)| {
                            cs != ds || (co as u32) + 8 <= do_u || do_u + len <= (co as u32)
                        });
                    } else {
                        cur_sret.clear();
                        cur_slot.retain(|&(cs, _, _)| !f.slots[cs.index()].escaped);
                        cur_clob = [0xFF; 9];
                    }
                }
                Inst::StoreIdx { .. }
                | Inst::VecStore { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. } => {
                    cur_sret.clear();
                    cur_slot.retain(|&(cs, _, _)| !f.slots[cs.index()].escaped);
                    cur_clob = [0xFF; 9];
                }
                Inst::Call(ref ci) => {
                    let ro = matches!(ci.target, CallTarget::Direct(cid)
                        if attrs.get(cid as usize).is_some_and(|a| a.is_readonly() || a.is_nomem()));
                    if !ro {
                        let mut new_sret: Vec<(u8, u16, LinVal)> = Vec::new();
                        let mut new_slot: Vec<(SlotId, u16, LinVal)> = Vec::new();
                        let mut ca_opt = None;
                        if let CallTarget::Direct(cid) = ci.target
                            && let Some(&ca) = attrs.get(cid as usize)
                        {
                            ca_opt = Some((cid as usize, ca));
                            // 1. Collect `sret_zero_effect` (`Vec::with_capacity_in` / `Vec::new` setting `len = 0`).
                            if let Some((zg, zmask)) = ca.sret_zero_effect()
                                && let Some(&(_, _, sv)) = ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(zg))
                            {
                                let (pg, po) = ptr_param[sv.index()];
                                if pg != u8::MAX && po >= 0 {
                                    for w in 0..8u16 {
                                        if (zmask & (1u8 << w)) != 0 {
                                            let off = (po as u32) + (w as u32) * 8;
                                            if off <= 64 {
                                                new_sret.push((pg, off as u16, LinVal::Const(0)));
                                            }
                                        }
                                    }
                                } else if let Some((ds, doff)) = slot_base[sv.index()]
                                    && doff >= 0
                                {
                                    for w in 0..8u16 {
                                        if (zmask & (1u8 << w)) != 0 {
                                            let off = (doff as u32) + (w as u32) * 8;
                                            if off <= 64 {
                                                new_slot.push((ds, off as u16, LinVal::Const(0)));
                                            }
                                        }
                                    }
                                }
                            }
                            // 2. Collect `sret_param_effect` (`SetParam` or `AddParam`, across all offsets in `wmask`!).
                            if let Some((op, sc, wmask)) = ca.sret_param_effect()
                                && let Some(&(_, _, sv)) =
                                    ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(sc.sret_gpr))
                                && let Some(&(_, _, av)) =
                                    ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(sc.arg_gpr))
                            {
                                let av_lv = lookup_lin(av, &val_lin, &cur_ovr, cur_pcond);
                                if av_lv != LinVal::Unknown {
                                    let mut offs = Vec::new();
                                    if wmask != 0 {
                                        for w in 0..8u16 {
                                            if (wmask & (1u8 << w)) != 0 {
                                                offs.push(w * 8);
                                            }
                                        }
                                    }
                                    if !offs.contains(&sc.off) {
                                        offs.push(sc.off);
                                    }
                                    let (pg, po) = ptr_param[sv.index()];
                                    if pg != u8::MAX && po >= 0 {
                                        for &ro_off in &offs {
                                            let tot = (po as u32) + (ro_off as u32);
                                            if tot <= 64 {
                                                let tot_u = tot as u16;
                                                let res_lv = match op {
                                                    SretOp::SetParam => av_lv,
                                                    SretOp::AddParam => {
                                                        let prev = cur_sret
                                                            .iter()
                                                            .find(|&&(csg, co, _)| csg == pg && co == tot_u)
                                                            .map(|&(_, _, lv)| lv)
                                                            .unwrap_or_else(|| {
                                                                if (tot_u % 8) == 0
                                                                    && (cur_clob[pg as usize]
                                                                        & (1u8 << ((tot_u / 8).min(7))))
                                                                        == 0
                                                                {
                                                                    LinVal::InitField(pg, tot_u, 0)
                                                                } else {
                                                                    LinVal::Unknown
                                                                }
                                                            });
                                                        LinVal::add(prev, av_lv)
                                                    }
                                                };
                                                if res_lv != LinVal::Unknown {
                                                    new_sret.retain(|&(csg, co, _)| csg != pg || co != tot_u);
                                                    new_sret.push((pg, tot_u, res_lv));
                                                }
                                            }
                                        }
                                    } else if let Some((ds, doff)) = slot_base[sv.index()]
                                        && doff >= 0
                                    {
                                        for &ro_off in &offs {
                                            let tot = (doff as u32) + (ro_off as u32);
                                            if tot <= 64 {
                                                let tot_u = tot as u16;
                                                let res_lv = match op {
                                                    SretOp::SetParam => av_lv,
                                                    SretOp::AddParam => {
                                                        let prev = cur_slot
                                                            .iter()
                                                            .find(|&&(cs, co, _)| cs == ds && co == tot_u)
                                                            .map_or(LinVal::Unknown, |&(_, _, lv)| lv);
                                                        LinVal::add(prev, av_lv)
                                                    }
                                                };
                                                if res_lv != LinVal::Unknown {
                                                    new_slot.retain(|&(cs, co, _)| cs != ds || co != tot_u);
                                                    new_slot.push((ds, tot_u, res_lv));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // 3. Apply precise `g0_words` clobber mask ONLY when `sg` (`0 | 8`) is explicitly passed as
                        //    `Gpr(0)` to a `no_capture(0)` callee with `g0_words != 0xFF` and NO other mutable pointer arg
                        //    (e.g. `Vec::extend_with` calling `RawVecInner::reserve(self, len, add)`); otherwise clobber!
                        for sg in [0u8, 8u8] {
                            let mut kept = false;
                            if let Some((cid_u, ca)) = ca_opt
                                && ca.arg_no_capture(0)
                                && g0_words.get(cid_u).copied().unwrap_or(0xFF) != 0xFF
                            {
                                let cw = g0_words[cid_u];
                                let mut sg_g0_off: Option<i32> = None;
                                let mut ok = true;
                                for &(reg, ty, v) in &ci.args {
                                    let (pg, po) = ptr_param[v.index()];
                                    if pg == sg {
                                        if reg == AbiReg::Gpr(0)
                                            && sg_g0_off.is_none()
                                            && po >= 0
                                            && (po % 8) == 0
                                            && po <= 56
                                        {
                                            sg_g0_off = Some(po);
                                        } else if matches!(reg, AbiReg::Gpr(cr) if ca.arg_readonly(cr)) {
                                            // Read-only arg: does not write `sg`.
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    } else if ty == Ty::Ptr
                                        && !matches!(reg, AbiReg::Gpr(cr) if ca.arg_readonly(cr))
                                        && slot_base[v.index()].is_none()
                                    {
                                        // Unknown mutable pointer arg could alias `sg`.
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok
                                    && let Some(po) = sg_g0_off
                                {
                                    let clob_m = shift_word_mask(cw, (po / 8) as u8);
                                    cur_clob[sg as usize] |= clob_m;
                                    cur_sret.retain(|&(csg, co, _)| {
                                        csg != sg || (clob_m & mark_word_range(co as i32, 8)) == 0
                                    });
                                    kept = true;
                                }
                            }
                            if !kept {
                                cur_clob[sg as usize] = 0xFF;
                                cur_sret.retain(|&(csg, _, _)| csg != sg);
                            }
                        }
                        for (sg, off, lv) in new_sret {
                            cur_clob[sg as usize] |= mark_word_range(off as i32, 8);
                            cur_sret.retain(|&(csg, co, _)| csg != sg || co != off);
                            if cur_sret.len() < 12 {
                                cur_sret.push((sg, off, lv));
                            }
                        }
                        // Clear ALL escaped local slots on any mutating call (they may have been captured earlier),
                        // plus any slot passed directly as a non-readonly argument!
                        cur_slot.retain(|&(cs, _, _)| !f.slots[cs.index()].escaped);
                        for &(reg, _, v) in &ci.args {
                            if let Some((s, _)) = slot_base[v.index()] {
                                let ro_arg = ca_opt.is_some_and(|(_, ca)| {
                                    matches!(reg, AbiReg::Gpr(cr) if ca.arg_readonly(cr))
                                });
                                if !ro_arg {
                                    cur_slot.retain(|&(cs, _, _)| cs != s);
                                }
                            }
                        }
                        for (s, off, lv) in new_slot {
                            cur_slot.retain(|&(cs, co, _)| cs != s || co != off);
                            if cur_slot.len() < 12 {
                                cur_slot.push((s, off, lv));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        visited[bi] = true;
        out_sret[bi] = cur_sret.clone();
        out_slot[bi] = cur_slot;
        out_clob[bi] = cur_clob;
        out_pcond[bi] = cur_pcond;
        out_ovr[bi] = cur_ovr.clone();

        // Extract edge conditions (`n == 0`, `n != 0`, `n <= 1`, lockstep loop exits) from terminator.
        let term_cmp = match blk.term {
            Terminator::BrICmpImm { ty: Ty::I64, op, lhs, imm, then_bb, else_bb } => {
                Some((CmpDef::Imm(op, lhs, imm), then_bb.index(), else_bb.index()))
            }
            Terminator::BrICmp { ty: Ty::I64, op, lhs, rhs, then_bb, else_bb } => {
                Some((CmpDef::Reg(op, lhs, rhs), then_bb.index(), else_bb.index()))
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                val_cmp[cond.index()].map(|cd| (cd, then_bb.index(), else_bb.index()))
            }
            _ => None,
        };
        if let Some((cd, t_bi, e_bi)) = term_cmp {
            let mut set_pcond = |succ: usize, pc: (u8, ParamCond)| {
                edge_info.entry((bi, succ)).or_default().param_cond = Some(pc);
            };
            let mut norm_imm: Option<(ICmpOp, Val, u64)> = None;
            let mut reg_cmp: Option<(ICmpOp, Val, Val)> = None;
            match cd {
                CmpDef::Imm(op, lhs, imm) => norm_imm = Some((op, lhs, imm)),
                CmpDef::Reg(op, lhs, rhs) => {
                    reg_cmp = Some((op, lhs, rhs));
                    if let Some(c) = const_i64[rhs.index()]
                        && c >= 0
                    {
                        norm_imm = Some((op, lhs, c as u64));
                    } else if let Some(c) = const_i64[lhs.index()]
                        && c >= 0
                    {
                        norm_imm = Some((op.swap(), rhs, c as u64));
                    }
                }
            }
            if let Some((op, lhs, imm)) = norm_imm {
                let lhs_lin = lookup_lin(lhs, &val_lin, &cur_ovr, cur_pcond);
                if let LinVal::Param(ag, 0) = lhs_lin {
                    match (op, imm) {
                        (ICmpOp::Eq, 0) | (ICmpOp::ULe, 0) | (ICmpOp::ULt, 1) => {
                            set_pcond(t_bi, (ag, ParamCond::EqZero));
                            set_pcond(e_bi, (ag, ParamCond::NeZero));
                        }
                        (ICmpOp::Ne, 0) | (ICmpOp::UGt, 0) | (ICmpOp::UGe, 1) => {
                            set_pcond(t_bi, (ag, ParamCond::NeZero));
                            set_pcond(e_bi, (ag, ParamCond::EqZero));
                        }
                        (ICmpOp::ULe, 1) | (ICmpOp::ULt, 2) => {
                            set_pcond(t_bi, (ag, ParamCond::LeOne));
                            set_pcond(e_bi, (ag, ParamCond::GeTwo));
                        }
                        (ICmpOp::UGt, 1) | (ICmpOp::UGe, 2) => {
                            set_pcond(t_bi, (ag, ParamCond::GeTwo));
                            set_pcond(e_bi, (ag, ParamCond::LeOne));
                        }
                        _ => {}
                    }
                }
                // Countdown recurrence exit: `rem == 0` where `rem = Phi(Param(ag, 0), rem - 1)`.
                if imm == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
                    let zero_bi = if op == ICmpOp::Eq { t_bi } else { e_bi };
                    for iv_rec in &step_recs {
                        if iv_rec.delta != -1 {
                            continue;
                        }
                        let is_hdr = bi == iv_rec.hdr_bi && lhs == iv_rec.phi_dst;
                        let is_latch = bi == iv_rec.latch_bi && lhs == iv_rec.next_val;
                        if !is_hdr && !is_latch {
                            continue;
                        }
                        if let LinVal::Param(ag, 0) = val_lin[iv_rec.init_val.index()] {
                            for acc in &step_recs {
                                if acc.hdr_bi == iv_rec.hdr_bi
                                    && acc.pre_bi == iv_rec.pre_bi
                                    && acc.latch_bi == iv_rec.latch_bi
                                    && acc.delta == 1
                                {
                                    let target_v = if is_latch { acc.next_val } else { acc.phi_dst };
                                    let refined = LinVal::add(val_lin[acc.init_val.index()], LinVal::Param(ag, 0));
                                    if refined != LinVal::Unknown {
                                        edge_info.entry((bi, zero_bi)).or_default().refined.push((target_v, refined));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Lockstep `+1` loop exit: `iv >=u n` or `iv == n` (covers both `for _ in 1..n` and `for _ in 0..n`!).
            if let Some((op, lhs, rhs)) = reg_cmp {
                let lhs_n = match lookup_lin(lhs, &val_lin, &cur_ovr, cur_pcond) {
                    LinVal::Param(ag, 0) => Some(ag),
                    _ => None,
                };
                let rhs_n = match lookup_lin(rhs, &val_lin, &cur_ovr, cur_pcond) {
                    LinVal::Param(ag, 0) => Some(ag),
                    _ => None,
                };
                let exit_check = if let Some(ag) = rhs_n {
                    match op {
                        ICmpOp::ULt => Some((lhs, ag, e_bi, false)),
                        ICmpOp::UGe => Some((lhs, ag, t_bi, false)),
                        ICmpOp::Ne => Some((lhs, ag, e_bi, true)),
                        ICmpOp::Eq => Some((lhs, ag, t_bi, true)),
                        _ => None,
                    }
                } else if let Some(ag) = lhs_n {
                    match op {
                        ICmpOp::UGt => Some((rhs, ag, e_bi, false)),
                        ICmpOp::ULe => Some((rhs, ag, t_bi, false)),
                        ICmpOp::Ne => Some((rhs, ag, e_bi, true)),
                        ICmpOp::Eq => Some((rhs, ag, t_bi, true)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((iv_v, ag, exit_bi, is_eq)) = exit_check {
                    for iv_rec in &step_recs {
                        if iv_rec.delta != 1 {
                            continue;
                        }
                        let is_hdr = bi == iv_rec.hdr_bi && iv_v == iv_rec.phi_dst;
                        let is_latch = bi == iv_rec.latch_bi && iv_v == iv_rec.next_val;
                        if !is_hdr && !is_latch {
                            continue;
                        }
                        let c0 = match val_lin[iv_rec.init_val.index()] {
                            LinVal::Const(c @ (0 | 1)) => c,
                            _ => continue,
                        };
                        // Soundness guard:
                        // - Header-tested `c0 == 1` requires unsigned order (`ULt`/`UGe`/`UGt`/`ULe`) or `n >= 1`.
                        // - Latch-tested `iv_next >=u n` guarantees `iv_next == n` ONLY when `is_eq` OR
                        //   `n >= 2` (for `c0 == 1`) / `n >= 1` (for `c0 == 0`).
                        if is_hdr && c0 == 1 && is_eq
                            && !matches!(cur_pcond, Some((a, ParamCond::NeZero | ParamCond::GeTwo)) if a == ag)
                        {
                            continue;
                        }
                        if is_latch && !is_eq {
                            let guarded = match c0 {
                                0 => matches!(cur_pcond, Some((a, ParamCond::NeZero | ParamCond::GeTwo)) if a == ag),
                                1 => matches!(cur_pcond, Some((a, ParamCond::GeTwo)) if a == ag),
                                _ => false,
                            };
                            if !guarded {
                                continue;
                            }
                        }
                        for acc in &step_recs {
                            if acc.hdr_bi == iv_rec.hdr_bi
                                && acc.pre_bi == iv_rec.pre_bi
                                && acc.latch_bi == iv_rec.latch_bi
                                && acc.delta == 1
                                && acc.phi_dst != iv_rec.phi_dst
                            {
                                let target_v = if is_latch { acc.next_val } else { acc.phi_dst };
                                let init_lv = val_lin[acc.init_val.index()];
                                let refined = match (c0, is_latch, init_lv) {
                                    (0, _, LinVal::InitField(sg, off, 0)) => LinVal::InitPlusParam(sg, off, ag, 0),
                                    (0, _, LinVal::Const(0)) => LinVal::Param(ag, 0),
                                    (1, true, LinVal::InitField(sg, off, 0)) => LinVal::InitPlusParam(sg, off, ag, -1),
                                    (1, true, LinVal::Const(0)) => LinVal::Param(ag, -1),
                                    (1, false, LinVal::InitField(sg, off, 0)) => {
                                        LinVal::InitPlusParamSatSub1(sg, off, ag)
                                    }
                                    (1, false, LinVal::Const(0)) => LinVal::ParamSatSub1(ag),
                                    _ => LinVal::Unknown,
                                };
                                if refined != LinVal::Unknown {
                                    edge_info.entry((bi, exit_bi)).or_default().refined.push((target_v, refined));
                                }
                            }
                        }
                    }
                }
            }
        }

        match &blk.term {
            Terminator::Ret(_) => match &mut exit_facts {
                None => exit_facts = Some(cur_sret),
                Some(ef) => merge_sret(ef, None, &cur_sret, cur_pcond),
            },
            Terminator::TailCall { target, args } => {
                let mut tc_facts = Vec::new();
                if let CallTarget::Direct(cid) = *target
                    && let Some(&ca) = attrs.get(cid as usize)
                {
                    if let Some((zg, zmask)) = ca.sret_zero_effect()
                        && let Some(&(_, _, sv)) = args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(zg))
                    {
                        let (pg, po) = ptr_param[sv.index()];
                        if pg != u8::MAX && po >= 0 {
                            for w in 0..8u16 {
                                if (zmask & (1u8 << w)) != 0 {
                                    let tot = (po as u32) + (w as u32) * 8;
                                    if tot <= 64 {
                                        tc_facts.push((pg, tot as u16, LinVal::Const(0)));
                                    }
                                }
                            }
                        }
                    }
                    if let Some((op, sc, wmask)) = ca.sret_param_effect()
                        && let Some(&(_, _, sv)) = args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(sc.sret_gpr))
                        && let Some(&(_, _, av)) = args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(sc.arg_gpr))
                    {
                        let (pg, po) = ptr_param[sv.index()];
                        let av_lv = lookup_lin(av, &val_lin, &cur_ovr, cur_pcond);
                        if pg != u8::MAX && po >= 0 && av_lv != LinVal::Unknown {
                            let mut offs = Vec::new();
                            if wmask != 0 {
                                for w in 0..8u16 {
                                    if (wmask & (1u8 << w)) != 0 {
                                        offs.push(w * 8);
                                    }
                                }
                            }
                            if !offs.contains(&sc.off) {
                                offs.push(sc.off);
                            }
                            for &ro_off in &offs {
                                let tot = (po as u32) + (ro_off as u32);
                                if tot <= 64 {
                                    let tot_u = tot as u16;
                                    let res_lv = match op {
                                        SretOp::SetParam => av_lv,
                                        SretOp::AddParam => {
                                            let prev = cur_sret
                                                .iter()
                                                .find(|&&(csg, co, _)| csg == pg && co == tot_u)
                                                .map(|&(_, _, lv)| lv)
                                                .unwrap_or_else(|| {
                                                    if (tot_u % 8) == 0
                                                        && (cur_clob[pg as usize] & (1u8 << ((tot_u / 8).min(7)))) == 0
                                                    {
                                                        LinVal::InitField(pg, tot_u, 0)
                                                    } else {
                                                        LinVal::Unknown
                                                    }
                                                });
                                            LinVal::add(prev, av_lv)
                                        }
                                    };
                                    if res_lv != LinVal::Unknown {
                                        tc_facts.retain(|&(csg, co, _)| csg != pg || co != tot_u);
                                        tc_facts.push((pg, tot_u, res_lv));
                                    }
                                }
                            }
                        }
                    }
                }
                match &mut exit_facts {
                    None => exit_facts = Some(tc_facts),
                    Some(ef) => merge_sret(ef, None, &tc_facts, cur_pcond),
                }
            }
            _ => {}
        }
    }

    let Some(ef) = exit_facts else {
        return (0, 0, 0, SretCopy::NONE);
    };

    // Pack all proven `SetZero` 8-byte words into `zero_words` (preferring `Gpr(8)` if any, else `Gpr(0)`).
    let mut z0 = 0u8;
    let mut z8 = 0u8;
    for &(sg, off, lv) in &ef {
        if lv == LinVal::Const(0) && (off % 8) == 0 && off < 64 {
            let bit = 1u8 << (off / 8);
            if sg == 8 {
                z8 |= bit;
            } else if sg == 0 {
                z0 |= bit;
            }
        }
    }
    let (zero_flag, zero_words) = if z8 != 0 {
        (FnAttrs::SRET_ZERO_G8, z8)
    } else {
        (0, z0)
    };

    // Prefer `SetParam` over `AddParam`; collect ALL 8-byte word offsets matching the chosen `(sg, ag)` so
    // `Vec::from_elem` records BOTH `cap == n` (off 0) AND `len == n` (off 16) simultaneously!
    let mut best_set: Option<(u8, u8, u16, u8)> = None;
    for &(sg, off, lv) in &ef {
        if let LinVal::Param(ag, 0) = lv {
            match &mut best_set {
                None => {
                    let wm = if (off % 8) == 0 && off < 64 { 1u8 << (off / 8) } else { 0 };
                    best_set = Some((sg, ag, off, wm));
                }
                Some((bsg, bag, boff, bwm)) if *bsg == sg && *bag == ag => {
                    if (off % 8) == 0 && off < 64 {
                        *bwm |= 1u8 << (off / 8);
                    }
                    // Prefer `off == 16` (`Vec.len`) as the primary `SretCopy.off` when multiple fields equal `n`.
                    if off == 16 {
                        *boff = 16;
                    }
                }
                _ => {}
            }
        }
    }
    if let Some((sret_gpr, arg_gpr, off, wm)) = best_set {
        return (FnAttrs::SRET_SET_PARAM | zero_flag, wm, zero_words, SretCopy { sret_gpr, arg_gpr, off });
    }

    let mut best_add: Option<(u8, u8, u16, u8)> = None;
    for &(sg, off, lv) in &ef {
        if let LinVal::InitPlusParam(sg2, off2, ag, 0) = lv
            && sg2 == sg
            && off2 == off
        {
            match &mut best_add {
                None => {
                    let wm = if (off % 8) == 0 && off < 64 { 1u8 << (off / 8) } else { 0 };
                    best_add = Some((sg, ag, off, wm));
                }
                Some((bsg, bag, boff, bwm)) if *bsg == sg && *bag == ag => {
                    if (off % 8) == 0 && off < 64 {
                        *bwm |= 1u8 << (off / 8);
                    }
                    if off == 16 {
                        *boff = 16;
                    }
                }
                _ => {}
            }
        }
    }
    if let Some((sret_gpr, arg_gpr, off, wm)) = best_add {
        return (FnAttrs::SRET_ADD_PARAM | zero_flag, wm, zero_words, SretCopy { sret_gpr, arg_gpr, off });
    }

    (zero_flag, 0, zero_words, SretCopy::NONE)
}

fn populate_no_capture_and_sret(fns: &[Option<SsaFn>], m: &ModuleBuf, sccs: &SccList, attrs: &mut [FnAttrs]) {
    let n = fns.len();
    if n == 0 {
        return;
    }
    let ext_classified: Vec<FnAttrs> = m.imports.iter().map(|s| classify_ext_import(s)).collect();
    let ext_nc: Vec<u16> = ext_classified.iter().map(|a| a.no_capture).collect();
    let ext_ro: Vec<u16> = ext_classified.iter().map(|a| a.arg_readonly).collect();
    let ext_nomem: Vec<bool> = ext_classified.iter().map(|a| a.is_nomem()).collect();
    let ext_g0: Vec<(bool, bool, bool, bool)> = m.imports.iter().map(|s| classify_ext_g0(s)).collect();
    let ext_mut_heap: Vec<bool> = m.imports.iter().map(|s| ext_may_mut_heap(s)).collect();
    let mut local_nc = vec![0u16; n];
    let mut local_ro = vec![0u16; n];
    let mut local_g0 = vec![0xFFu8; n];
    let mut local_dir = vec![[0xFFu8; 4]; n];
    let mut local_acc = vec![[0xFFu8; 4]; n];
    let mut local_ret_fresh = vec![false; n];
    let mut local_ret_fresh_na = vec![false; n];
    let mut local_mut_heap = vec![false; n];
    let mut nc_deps: Vec<Vec<(u16, u32, u8)>> = vec![Vec::new(); n];
    let mut g0_deps: Vec<Vec<(u32, u8, u16)>> = vec![Vec::new(); n];
    let mut g0_fresh_deps: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut ret_fresh_deps: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut dir_deps: Vec<[Vec<(u32, u8, u8)>; 4]> = (0..n).map(|_| std::array::from_fn(|_| Vec::new())).collect();
    let mut sret_cand = vec![false; n];

    if n < 64 {
        for (fid, opt_f) in fns.iter().enumerate() {
            if let Some(f) = opt_f.as_ref() {
                let sc = scan_no_capture_local(
                    f,
                    fns,
                    &ext_nc,
                    &ext_ro,
                    &ext_nomem,
                    &ext_g0,
                    &ext_mut_heap,
                    &mut nc_deps[fid],
                    &mut g0_deps[fid],
                    &mut g0_fresh_deps[fid],
                    &mut ret_fresh_deps[fid],
                    &mut dir_deps[fid],
                );
                local_nc[fid] = sc.nc;
                local_ro[fid] = sc.ro;
                local_g0[fid] = sc.g0_strict;
                local_dir[fid] = sc.direct;
                local_acc[fid] = sc.access;
                local_ret_fresh[fid] = sc.ret_fresh;
                local_ret_fresh_na[fid] = sc.ret_fresh_noalias;
                local_mut_heap[fid] = sc.may_mut_heap;
                sret_cand[fid] = sc.sret_cand;
            }
        }
    } else {
        let nc_raw = DisjointMut::new(&mut local_nc);
        let ro_raw = DisjointMut::new(&mut local_ro);
        let g0_raw = DisjointMut::new(&mut local_g0);
        let dir_raw = DisjointMut::new(&mut local_dir);
        let acc_raw = DisjointMut::new(&mut local_acc);
        let rf_raw = DisjointMut::new(&mut local_ret_fresh);
        let rf_na_raw = DisjointMut::new(&mut local_ret_fresh_na);
        let mh_raw = DisjointMut::new(&mut local_mut_heap);
        let deps_raw = DisjointMut::new(&mut nc_deps);
        let g0_deps_raw = DisjointMut::new(&mut g0_deps);
        let g0f_deps_raw = DisjointMut::new(&mut g0_fresh_deps);
        let rf_deps_raw = DisjointMut::new(&mut ret_fresh_deps);
        let dir_deps_raw = DisjointMut::new(&mut dir_deps);
        let cand_raw = DisjointMut::new(&mut sret_cand);
        let ext_nc_ref: &[u16] = &ext_nc;
        let ext_ro_ref: &[u16] = &ext_ro;
        let ext_nomem_ref: &[bool] = &ext_nomem;
        let ext_g0_ref: &[(bool, bool, bool, bool)] = &ext_g0;
        let ext_mh_ref: &[bool] = &ext_mut_heap;
        shared_pool().for_each_claimed(n, 64, |fid| {
            if let Some(f) = fns[fid].as_ref() {
                let mut deps = Vec::new();
                let mut gdeps = Vec::new();
                let mut gfdeps = Vec::new();
                let mut rfdeps = Vec::new();
                let mut ddeps: [Vec<(u32, u8, u8)>; 4] = std::array::from_fn(|_| Vec::new());
                let sc = scan_no_capture_local(
                    f,
                    fns,
                    ext_nc_ref,
                    ext_ro_ref,
                    ext_nomem_ref,
                    ext_g0_ref,
                    ext_mh_ref,
                    &mut deps,
                    &mut gdeps,
                    &mut gfdeps,
                    &mut rfdeps,
                    &mut ddeps,
                );
                // SAFETY: disjoint `fid` per worker.
                unsafe {
                    *nc_raw.get_mut(fid) = sc.nc;
                    *ro_raw.get_mut(fid) = sc.ro;
                    *g0_raw.get_mut(fid) = sc.g0_strict;
                    *dir_raw.get_mut(fid) = sc.direct;
                    *acc_raw.get_mut(fid) = sc.access;
                    *rf_raw.get_mut(fid) = sc.ret_fresh;
                    *rf_na_raw.get_mut(fid) = sc.ret_fresh_noalias;
                    *mh_raw.get_mut(fid) = sc.may_mut_heap;
                    *deps_raw.get_mut(fid) = deps;
                    *g0_deps_raw.get_mut(fid) = gdeps;
                    *g0f_deps_raw.get_mut(fid) = gfdeps;
                    *rf_deps_raw.get_mut(fid) = rfdeps;
                    *dir_deps_raw.get_mut(fid) = ddeps;
                    *cand_raw.get_mut(fid) = sc.sret_cand;
                }
            }
        });
    }

    let mut g0_words = vec![0xFFu8; n];
    let mut g_direct = vec![[0xFFu8; 4]; n];
    let mut g_access = vec![[0xFFu8; 4]; n];
    let mut ret_fresh = vec![false; n];
    let mut ret_fresh_na = vec![false; n];
    let mut may_mut_heap = vec![false; n];

    // Solve `no_capture`, `arg_readonly`, `ret_fresh`, `may_mut_heap`, `g0_words`, `g_direct` (`Gpr(0/1/2/8)`),
    // `g_access` (`Gpr(0/1/2/8)`) & `sret_copy` in exact bottom-up Tarjan SCC order!
    // Seed per-function `param_ro_mask` from Rust freeze `&T` (`SsaFn::param_readonly`): any `no_capture`
    // parameter proven `param_readonly` is guaranteed read-only even across opaque/indirect callees.
    let param_ro: Vec<u16> = fns
        .iter()
        .map(|opt_f| {
            let Some(f) = opt_f.as_ref() else { return 0 };
            if f.param_readonly.is_empty() {
                return 0;
            }
            let mut m = 0u16;
            for &(reg, _, v) in &f.params {
                if let AbiReg::Gpr(r) = reg
                    && r <= 8
                    && f.param_readonly.contains(v)
                {
                    m |= 1u16 << r;
                }
            }
            m
        })
        .collect();
    for scc in sccs.iter() {
        for &u in scc {
            let ui = u as usize;
            attrs[ui].no_capture = local_nc[ui];
            attrs[ui].arg_readonly = if attrs[ui].is_readonly() || attrs[ui].is_nomem() {
                local_nc[ui]
            } else {
                (local_ro[ui] | param_ro[ui]) & local_nc[ui]
            };
            ret_fresh[ui] = local_ret_fresh[ui];
            ret_fresh_na[ui] = local_ret_fresh_na[ui];
            if attrs[ui].is_readonly() || attrs[ui].is_nomem() {
                g0_words[ui] = 0;
                g_direct[ui] = [0; 4];
                may_mut_heap[ui] = false;
            } else {
                g0_words[ui] = local_g0[ui];
                g_direct[ui] = local_dir[ui];
                may_mut_heap[ui] = local_mut_heap[ui];
            }
            if attrs[ui].is_nomem() {
                g_access[ui] = [0; 4];
            } else {
                g_access[ui] = local_acc[ui];
            }
        }
        let max_iters = if scc.len() == 1 { 2 } else { 8 };
        let mut converged = false;
        for _ in 0..max_iters {
            let mut changed = false;
            for &u in scc {
                let ui = u as usize;
                let mut cur_nc = attrs[ui].no_capture;
                let mut cur_ro = attrs[ui].arg_readonly;
                let mut cur_rf = ret_fresh[ui];
                let mut cur_rf_na = ret_fresh_na[ui];
                let mut cur_mh = may_mut_heap[ui];
                let mut cur_g0 = g0_words[ui];
                let mut cur_d = g_direct[ui];
                let mut cur_a = g_access[ui];
                for &(pmask, callee, cr) in &nc_deps[ui] {
                    let ca = attrs[callee as usize];
                    if (ca.no_capture & (1u16 << cr)) == 0 {
                        cur_nc &= !pmask;
                    }
                    if (ca.arg_readonly & (1u16 << cr)) == 0 {
                        cur_ro &= !pmask;
                    }
                }
                cur_ro = (cur_ro | param_ro[ui]) & cur_nc;
                if cur_rf {
                    for &fc in &ret_fresh_deps[ui] {
                        if !ret_fresh[fc as usize] {
                            cur_rf = false;
                            break;
                        }
                    }
                }
                if cur_rf_na {
                    if cur_mh {
                        cur_rf_na = false;
                    } else {
                        for &fc in &ret_fresh_deps[ui] {
                            if !ret_fresh_na[fc as usize] || may_mut_heap[fc as usize] {
                                cur_rf_na = false;
                                break;
                            }
                        }
                    }
                }
                if (cur_nc & 1) == 0 {
                    cur_g0 = 0xFF;
                } else {
                    if cur_g0 != 0xFF {
                        for &fc in &g0_fresh_deps[ui] {
                            if !ret_fresh[fc as usize] {
                                cur_g0 = 0xFF;
                                break;
                            }
                        }
                    }
                    if cur_g0 != 0xFF {
                        for &(callee, v0_kind, g0_ro_mask) in &g0_deps[ui] {
                            let ca = attrs[callee as usize];
                            if ca.is_readonly() || ca.is_nomem() {
                                continue;
                            }
                            if may_mut_heap[callee as usize] {
                                cur_mh = true;
                            }
                            let cw = g0_words[callee as usize];
                            if cw == 0xFF || (g0_ro_mask & !ca.arg_readonly) != 0 {
                                cur_g0 = 0xFF;
                                break;
                            }
                            if cw == 0 {
                                continue;
                            }
                            if v0_kind == G0_V0_SAFE {
                                // Callee only writes its own `Gpr(0)` which is a local stack / fresh target in `u`.
                                continue;
                            } else if v0_kind < 8 {
                                if ca.arg_readonly(0) {
                                    continue;
                                } else if ca.arg_no_capture(0) {
                                    cur_g0 |= shift_word_mask(cw, v0_kind);
                                } else {
                                    cur_g0 = 0xFF;
                                    break;
                                }
                            } else {
                                cur_g0 = 0xFF;
                                break;
                            }
                        }
                    }
                }
                for (k, &r) in TRACKED_GPRS.iter().enumerate() {
                    if (cur_nc & (1u16 << r)) == 0 {
                        cur_d[k] = 0xFF;
                        cur_a[k] = 0xFF;
                    } else {
                        if cur_d[k] != 0xFF {
                            for &(callee, cr, shift) in &dir_deps[ui][k] {
                                let ca = attrs[callee as usize];
                                if ca.is_readonly() || ca.is_nomem() || ca.arg_readonly(cr) {
                                    continue;
                                }
                                let Some(ck) = tracked_gpr_idx(cr) else {
                                    cur_d[k] = 0xFF;
                                    break;
                                };
                                if shift == u8::MAX || !ca.arg_no_capture(cr) {
                                    cur_d[k] = 0xFF;
                                    break;
                                }
                                let cw = g_direct[callee as usize][ck];
                                cur_d[k] |= shift_word_mask(cw, shift);
                            }
                        }
                        if cur_a[k] != 0xFF {
                            for &(callee, cr, shift) in &dir_deps[ui][k] {
                                let ca = attrs[callee as usize];
                                if ca.is_nomem() {
                                    continue;
                                }
                                let Some(ck) = tracked_gpr_idx(cr) else {
                                    cur_a[k] = 0xFF;
                                    break;
                                };
                                if shift == u8::MAX || !ca.arg_no_capture(cr) {
                                    cur_a[k] = 0xFF;
                                    break;
                                }
                                let cw = g_access[callee as usize][ck];
                                cur_a[k] |= shift_word_mask(cw, shift);
                            }
                        }
                        cur_a[k] |= cur_d[k];
                    }
                }
                if cur_nc != attrs[ui].no_capture
                    || cur_ro != attrs[ui].arg_readonly
                    || cur_rf != ret_fresh[ui]
                    || cur_rf_na != ret_fresh_na[ui]
                    || cur_mh != may_mut_heap[ui]
                    || cur_g0 != g0_words[ui]
                    || cur_d != g_direct[ui]
                    || cur_a != g_access[ui]
                {
                    attrs[ui].no_capture = cur_nc;
                    attrs[ui].arg_readonly = cur_ro;
                    ret_fresh[ui] = cur_rf;
                    ret_fresh_na[ui] = cur_rf_na;
                    may_mut_heap[ui] = cur_mh;
                    g0_words[ui] = cur_g0;
                    g_direct[ui] = cur_d;
                    g_access[ui] = cur_a;
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            for &u in scc {
                let ui = u as usize;
                attrs[ui].no_capture = 0;
                attrs[ui].arg_readonly = 0;
                ret_fresh[ui] = false;
                ret_fresh_na[ui] = false;
                may_mut_heap[ui] = true;
                g0_words[ui] = 0xFF;
                g_direct[ui] = [0xFF; 4];
                g_access[ui] = [0xFF; 4];
            }
        }
        for &u in scc {
            let ui = u as usize;
            let b0 = if attrs[ui].arg_no_capture(0) { encode_write_bound(g_direct[ui][0]) } else { 0 };
            let b1 = if attrs[ui].arg_no_capture(1) { encode_write_bound(g_direct[ui][1]) } else { 0 };
            let b2 = if attrs[ui].arg_no_capture(2) { encode_write_bound(g_direct[ui][2]) } else { 0 };
            let b8 = if attrs[ui].arg_no_capture(8) { encode_write_bound(g_direct[ui][3]) } else { 0 };
            attrs[ui].arg_write_bounds = (b0 & 0x0F) | ((b8 & 0x0F) << 4);
            attrs[ui].arg_write_bounds_12 = (b1 & 0x0F) | ((b2 & 0x0F) << 4);
            let a0 = if attrs[ui].arg_no_capture(0) { encode_write_bound(g_access[ui][0]) } else { 0 };
            let a1 = if attrs[ui].arg_no_capture(1) { encode_write_bound(g_access[ui][1]) } else { 0 };
            let a2 = if attrs[ui].arg_no_capture(2) { encode_write_bound(g_access[ui][2]) } else { 0 };
            let a8 = if attrs[ui].arg_no_capture(8) { encode_write_bound(g_access[ui][3]) } else { 0 };
            attrs[ui].arg_access_bounds = (a0 & 0x0F) | ((a8 & 0x0F) << 4);
            attrs[ui].arg_access_bounds_12 = (a1 & 0x0F) | ((a2 & 0x0F) << 4);
            if g0_words[ui] != 0xFF
                && !may_mut_heap[ui]
                && !attrs[ui].is_readonly()
                && !attrs[ui].is_nomem()
                && attrs[ui].arg_no_capture(0)
                && attrs[ui].arg_no_capture(8)
            {
                attrs[ui].bits |= FnAttrs::WRITES_G0_G8_ONLY;
            }
            if ret_fresh_na[ui] && !may_mut_heap[ui] {
                attrs[ui].bits |= FnAttrs::RET_FRESH;
                if let Some(f) = fns[ui].as_ref()
                    && is_pure_zeroed_alloc_wrapper(f, m, attrs)
                {
                    attrs[ui].bits |= FnAttrs::RET_ZEROED;
                }
            }
            if sret_cand[ui]
                && !attrs[ui].is_readonly()
                && !attrs[ui].is_nomem()
                && (g_direct[ui][0] != 0 || g_direct[ui][3] != 0)
                && let Some(f) = fns[ui].as_ref()
            {
                let (op, pw, zw, sc) = analyze_sret_copy(f, attrs, &g0_words);
                attrs[ui].sret_op = op;
                attrs[ui].sret_param_words = pw;
                attrs[ui].sret_zero_words = zw;
                attrs[ui].sret_copy = sc;
            }
        }
        infer_ret_nonnull_scc(fns, scc, attrs);
    }
}

/// Wave 124 (`#3036` §1): Optimistic Tarjan-SCC fixed-point inference of [`FnAttrs::RET_NONNULL`].
/// Proves that EVERY reachable normal `Ret` (and `TailCall`) of `u` returns a strictly non-zero `Gpr(0)`
/// Wave 127 (`#3145`): Returns `true` iff a `RET_FRESH` function `f` returns ONLY freshly zero-initialized
/// heap pointers (`calloc`/`rust_alloc_zeroed`/`rdl_alloc_zeroed`/`concorde_slab_alloc_zeroed` or a
/// `RET_ZEROED` direct callee, or `Const(0)` on OOM) and never writes to any derived pointer before returning!
fn is_pure_zeroed_alloc_wrapper(f: &SsaFn, m: &ModuleBuf, attrs: &[FnAttrs]) -> bool {
    if f.blocks.is_empty() || f.blocks.len() > 32 {
        return false;
    }
    let nv = f.val_ty.len();
    let mut is_zeroed = vec![false; nv];
    let mut is_zero_const = vec![false; nv];
    let mut any_zeroed_call = false;
    let rpo = f.rpo();
    for &bb in &rpo {
        let b = &f.blocks[bb.index()];
        for phi in &b.phis {
            if !phi.args.is_empty()
                && phi.args.iter().all(|&(_, v)| v.is_valid() && (is_zeroed[v.index()] || is_zero_const[v.index()]))
                && phi.args.iter().any(|&(_, v)| v.is_valid() && is_zeroed[v.index()])
            {
                is_zeroed[phi.dst.index()] = true;
            }
        }
        for inst in &b.insts {
            match *inst {
                Inst::Const { dst, ty, val: 0 } if matches!(ty, Ty::Ptr | Ty::I64) => {
                    is_zero_const[dst.index()] = true;
                }
                Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } if src.is_valid() => {
                    is_zeroed[dst.index()] = is_zeroed[src.index()];
                    is_zero_const[dst.index()] = is_zero_const[src.index()];
                }
                Inst::Select { dst, tval, fval, .. }
                    if tval.is_valid()
                        && fval.is_valid()
                        && (is_zeroed[tval.index()] || is_zero_const[tval.index()])
                        && (is_zeroed[fval.index()] || is_zero_const[fval.index()])
                        && (is_zeroed[tval.index()] || is_zeroed[fval.index()]) =>
                {
                    is_zeroed[dst.index()] = true;
                }
                Inst::Call(ref ci) => {
                    let is_z_callee = match ci.target {
                        CallTarget::Ext(imp) => m.imports.get(imp as usize).is_some_and(|s| {
                            matches!(
                                s.trim_start_matches('_'),
                                "calloc" | "rust_alloc_zeroed" | "rdl_alloc_zeroed" | "concorde_slab_alloc_zeroed"
                            )
                        }),
                        CallTarget::Direct(cid) => {
                            cid != f.func_id && attrs.get(cid as usize).is_some_and(|a| a.returns_zeroed_alloc())
                        }
                        CallTarget::Indirect(_) => false,
                    };
                    if ci.args.iter().any(|&(_, _, v)| v.is_valid() && is_zeroed[v.index()]) {
                        return false;
                    }
                    if is_z_callee {
                        for &(reg, rty, rv) in &ci.rets {
                            if reg == AbiReg::Gpr(0) && matches!(rty, Ty::Ptr | Ty::I64) {
                                is_zeroed[rv.index()] = true;
                                any_zeroed_call = true;
                            }
                        }
                    }
                }
                Inst::Store { .. }
                | Inst::StoreIdx { .. }
                | Inst::VecStore { .. }
                | Inst::MemCpy { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. } => {
                    return false;
                }
                _ => {}
            }
        }
        match &b.term {
            Terminator::Ret(rets) => {
                let g0 = rets.iter().find_map(|&(r, _, v)| (r == AbiReg::Gpr(0)).then_some(v));
                let Some(rv) = g0 else { return false };
                if !rv.is_valid() || !(is_zeroed[rv.index()] || is_zero_const[rv.index()]) {
                    return false;
                }
            }
            Terminator::TailCall { target, .. } => {
                let ok = match *target {
                    CallTarget::Ext(imp) => m.imports.get(imp as usize).is_some_and(|s| {
                        matches!(
                            s.trim_start_matches('_'),
                            "calloc" | "rust_alloc_zeroed" | "rdl_alloc_zeroed" | "concorde_slab_alloc_zeroed"
                        )
                    }),
                    CallTarget::Direct(cid) => {
                        cid != f.func_id && attrs.get(cid as usize).is_some_and(|a| a.returns_zeroed_alloc())
                    }
                    CallTarget::Indirect(_) => false,
                };
                if !ok {
                    return false;
                }
                any_zeroed_call = true;
            }
            _ => {}
        }
    }
    any_zeroed_call
}

/// (`Ty::Ptr | Ty::I64`), leveraging `f.nonnull`, `StackAddr`/`GlobalAddr`, non-zero `Const`/`Or`, dominating
/// `off == 0` dereferences, dominating `p != 0` / `!(p == 0)` OOM guards (`Box::new`, `Arc::new`, `RawVec`),
/// and already-proven `RET_NONNULL` direct callees!
fn infer_ret_nonnull_scc(fns: &[Option<SsaFn>], scc: &[u32], attrs: &mut [FnAttrs]) {
    let n = fns.len();
    let mut cand: Vec<bool> = Vec::with_capacity(scc.len());
    let mut any_cand = false;
    for &u in scc {
        let ok = fns.get(u as usize).and_then(|o| o.as_ref()).is_some_and(|f| {
            !f.blocks.is_empty()
                && f.blocks.len() <= 256
                && f.inst_count() <= 4096
                && f.blocks.iter().any(|b| {
                    matches!(&b.term, Terminator::Ret(vals) if vals.iter().any(|&(r, t, _)| r == AbiReg::Gpr(0) && matches!(t, Ty::Ptr | Ty::I64)))
                        || matches!(b.term, Terminator::TailCall { target: CallTarget::Direct(_), .. })
                })
        });
        cand.push(ok);
        any_cand |= ok;
    }
    if !any_cand {
        return;
    }

    let check_fn = |f: &SsaFn, cur_scc: &[bool]| -> bool {
        let nb = f.blocks.len();
        let nv = f.val_ty.len();
        let (dom, preds) = crate::ir::DomTree::compute_with_preds(f);
        let mut is_lpad = vec![false; nb];
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst
                    && let Some(lp) = ci.lpad
                    && lp.index() < nb
                {
                    is_lpad[lp.index()] = true;
                }
            }
        }
        let callee_ret_nonnull = |cid: u32| -> bool {
            let ci = cid as usize;
            if ci >= n {
                return false;
            }
            if attrs[ci].returns_nonnull() {
                return true;
            }
            if let Some(pos) = scc.iter().position(|&x| x == cid) {
                return cur_scc[pos];
            }
            false
        };

        // Pass 1: Global SSA non-null values + root copy/bitcast map + ICmpImm(Eq/Ne, x, 0) defs.
        let mut g_nz = vec![false; nv];
        let mut is_obj_addr = vec![false; nv];
        let mut root: Vec<Val> = (0..nv as u32).map(Val).collect();
        let mut cmp0_def: Vec<Option<(ICmpOp, Val)>> = vec![None; nv];
        for v in f.nonnull.iter() {
            if v.index() < nv {
                g_nz[v.index()] = true;
            }
        }
        for &b in &dom.rpo {
            let bi = b.index();
            for phi in &f.blocks[bi].phis {
                if matches!(phi.ty, Ty::Ptr | Ty::I64)
                    && !phi.args.is_empty()
                    && phi.args.iter().all(|&(pr, v)| {
                        !dom.is_reachable(pr) || v == phi.dst || (v.is_valid() && g_nz[v.index()])
                    })
                {
                    g_nz[phi.dst.index()] = true;
                }
            }
            for inst in &f.blocks[bi].insts {
                match *inst {
                    Inst::Const { dst, ty, val } if matches!(ty, Ty::Ptr | Ty::I64) && val != 0 => {
                        g_nz[dst.index()] = true;
                    }
                    Inst::StackAddr { dst, .. } => {
                        g_nz[dst.index()] = true;
                        is_obj_addr[dst.index()] = true;
                    }
                    Inst::GlobalAddr { dst, kind }
                        if matches!(
                            kind,
                            crate::ir::GlobalKind::Data(_)
                                | crate::ir::GlobalKind::Rodata(_)
                                | crate::ir::GlobalKind::Func(_)
                                | crate::ir::GlobalKind::Tls(_)
                        ) =>
                    {
                        g_nz[dst.index()] = true;
                        is_obj_addr[dst.index()] = true;
                    }
                    Inst::Copy { dst, ty, src } if matches!(ty, Ty::Ptr | Ty::I64) && src.is_valid() => {
                        root[dst.index()] = root[src.index()];
                        g_nz[dst.index()] |= g_nz[src.index()];
                        is_obj_addr[dst.index()] |= is_obj_addr[src.index()];
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && src.is_valid()
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                    {
                        root[dst.index()] = root[src.index()];
                        g_nz[dst.index()] |= g_nz[src.index()];
                        is_obj_addr[dst.index()] |= is_obj_addr[src.index()];
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::Or, imm, .. }
                        if matches!(ty, Ty::Ptr | Ty::I64) && imm != 0 =>
                    {
                        g_nz[dst.index()] = true;
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs, imm }
                        if matches!(ty, Ty::Ptr | Ty::I64)
                            && lhs.is_valid()
                            && is_obj_addr[lhs.index()]
                            && imm < 4096 =>
                    {
                        g_nz[dst.index()] = true;
                        is_obj_addr[dst.index()] = true;
                    }
                    Inst::Select { dst, ty, tval, fval, .. }
                        if matches!(ty, Ty::Ptr | Ty::I64)
                            && tval.is_valid()
                            && fval.is_valid()
                            && g_nz[tval.index()]
                            && g_nz[fval.index()] =>
                    {
                        g_nz[dst.index()] = true;
                    }
                    Inst::ICmpImm { dst, ty, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, imm: 0 }
                        if matches!(ty, Ty::Ptr | Ty::I64) && lhs.is_valid() =>
                    {
                        cmp0_def[dst.index()] = Some((op, lhs));
                    }
                    Inst::Call(ref ci) => {
                        if let CallTarget::Direct(cid) = ci.target
                            && callee_ret_nonnull(cid)
                        {
                            for &(reg, rty, rv) in &ci.rets {
                                if reg == AbiReg::Gpr(0) && matches!(rty, Ty::Ptr | Ty::I64) {
                                    g_nz[rv.index()] = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Pass 2: Dominator-tree DFS checking EVERY reachable `Ret` & `TailCall` with scoped edge/deref facts.
        let mut scoped_nz = g_nz;
        let mut undo: Vec<u32> = Vec::new();
        let mut saw_ret = false;
        let mut all_ok = true;
        enum Step {
            Enter(Option<BlockId>, BlockId),
            Leave(usize),
        }
        let mut work = Vec::with_capacity(nb * 2);
        work.push(Step::Enter(None, BlockId::ENTRY));

        let mark_nz = |v: Val, scoped_nz: &mut [bool], undo: &mut Vec<u32>, root: &[Val]| {
            if !v.is_valid() {
                return;
            }
            for x in [v, root[v.index()]] {
                if x.is_valid() && !scoped_nz[x.index()] {
                    scoped_nz[x.index()] = true;
                    undo.push(x.0);
                }
            }
        };

        while let Some(step) = work.pop() {
            match step {
                Step::Leave(mark) => {
                    while undo.len() > mark {
                        scoped_nz[undo.pop().unwrap() as usize] = false;
                    }
                }
                Step::Enter(parent_opt, blk) => {
                    let mark = undo.len();
                    work.push(Step::Leave(mark));
                    let bi = blk.index();
                    if let Some(parent) = parent_opt
                        && !is_lpad[bi]
                        && preds[bi].len() == 1
                        && preds[bi][0] == parent
                    {
                        match f.blocks[parent.index()].term {
                            Terminator::BrICmpImm { ty, op, lhs, imm: 0, then_bb, else_bb }
                                if matches!(ty, Ty::Ptr | Ty::I64) && then_bb != else_bb =>
                            {
                                let eff = if blk == then_bb {
                                    Some(op)
                                } else if blk == else_bb {
                                    Some(op.invert())
                                } else {
                                    None
                                };
                                if matches!(eff, Some(ICmpOp::Ne | ICmpOp::UGt)) {
                                    mark_nz(lhs, &mut scoped_nz, &mut undo, &root);
                                }
                            }
                            Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                                if let Some((op, lhs)) = cmp0_def.get(cond.index()).copied().flatten() {
                                    let eff = if blk == then_bb {
                                        Some(op)
                                    } else if blk == else_bb {
                                        Some(op.invert())
                                    } else {
                                        None
                                    };
                                    if eff == Some(ICmpOp::Ne) {
                                        mark_nz(lhs, &mut scoped_nz, &mut undo, &root);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    // Propagate intra-block non-null from `Copy`/`Bitcast`/`Select` and direct `off == 0` derefs.
                    for inst in &f.blocks[bi].insts {
                        match *inst {
                            Inst::Copy { dst, ty, src }
                                if matches!(ty, Ty::Ptr | Ty::I64)
                                    && src.is_valid()
                                    && (scoped_nz[src.index()] || scoped_nz[root[src.index()].index()]) =>
                            {
                                mark_nz(dst, &mut scoped_nz, &mut undo, &root);
                            }
                            Inst::Bitcast { dst, dst_ty, src }
                                if matches!(dst_ty, Ty::Ptr | Ty::I64)
                                    && src.is_valid()
                                    && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64)
                                    && (scoped_nz[src.index()] || scoped_nz[root[src.index()].index()]) =>
                            {
                                mark_nz(dst, &mut scoped_nz, &mut undo, &root);
                            }
                            Inst::Select { dst, ty, tval, fval, .. }
                                if matches!(ty, Ty::Ptr | Ty::I64)
                                    && tval.is_valid()
                                    && fval.is_valid()
                                    && (scoped_nz[tval.index()] || scoped_nz[root[tval.index()].index()])
                                    && (scoped_nz[fval.index()] || scoped_nz[root[fval.index()].index()]) =>
                            {
                                mark_nz(dst, &mut scoped_nz, &mut undo, &root);
                            }
                            Inst::Load { ptr, off: 0, .. }
                            | Inst::Store { ptr, off: 0, .. }
                            | Inst::VecLoad { ptr, off: 0, .. }
                            | Inst::VecStore { ptr, off: 0, .. }
                            | Inst::AtomicLoad { ptr, .. }
                            | Inst::AtomicStore { ptr, .. }
                            | Inst::AtomicRmw { ptr, .. }
                            | Inst::AtomicCas { ptr, .. } => {
                                mark_nz(ptr, &mut scoped_nz, &mut undo, &root);
                            }
                            _ => {}
                        }
                    }

                    match &f.blocks[bi].term {
                        Terminator::Ret(vals) => {
                            let g0 = vals
                                .iter()
                                .find(|&&(r, t, _)| r == AbiReg::Gpr(0) && matches!(t, Ty::Ptr | Ty::I64));
                            let Some(&(_, _, rv)) = g0 else {
                                all_ok = false;
                                break;
                            };
                            saw_ret = true;
                            if !rv.is_valid() || (!scoped_nz[rv.index()] && !scoped_nz[root[rv.index()].index()]) {
                                all_ok = false;
                                break;
                            }
                        }
                        Terminator::TailCall { target, .. } => {
                            saw_ret = true;
                            if !matches!(*target, CallTarget::Direct(cid) if callee_ret_nonnull(cid)) {
                                all_ok = false;
                                break;
                            }
                        }
                        _ => {}
                    }

                    for &ch in dom.children[bi].iter().rev() {
                        work.push(Step::Enter(Some(blk), ch));
                    }
                }
            }
        }
        all_ok && saw_ret
    };

    let mut converged = false;
    for _ in 0..8 {
        let mut changed = false;
        for (idx, &u) in scc.iter().enumerate() {
            if !cand[idx] {
                continue;
            }
            let Some(f) = fns[u as usize].as_ref() else {
                cand[idx] = false;
                changed = true;
                continue;
            };
            if !check_fn(f, &cand) {
                cand[idx] = false;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if converged {
        for (idx, &u) in scc.iter().enumerate() {
            if cand[idx] {
                attrs[u as usize].bits |= FnAttrs::RET_NONNULL;
            }
        }
    }
}

/// Whole-program bottom-up Tarjan-SCC fixed-point attribute inference across all functions in `fns`.
pub fn analyze(fns: &[Option<SsaFn>], m: &ModuleBuf) -> Vec<FnAttrs> {
    let n = fns.len();
    if n == 0 {
        return Vec::new();
    }

    let ext_attrs: Vec<u8> = m.imports.iter().map(|s| classify_ext_import(s).bits).collect();
    let mut local_bits = vec![0u8; n];
    let mut fn_edges: Vec<Vec<u32>> = vec![Vec::new(); n];

    if n < 64 {
        for (fid, opt_f) in fns.iter().enumerate() {
            if let Some(f) = opt_f.as_ref() {
                local_bits[fid] = scan_fn_local(fid, f, fns, &ext_attrs, &mut fn_edges[fid]).0;
            }
        }
    } else {
        let bits_raw = DisjointMut::new(&mut local_bits);
        let edges_raw = DisjointMut::new(&mut fn_edges);
        let ext_ref: &[u8] = &ext_attrs;
        shared_pool().for_each_claimed(n, 64, |fid| {
            if let Some(f) = fns[fid].as_ref() {
                let mut edges = Vec::new();
                let (b, _) = scan_fn_local(fid, f, fns, ext_ref, &mut edges);
                // SAFETY: disjoint `fid` per worker.
                unsafe {
                    *bits_raw.get_mut(fid) = b;
                    *edges_raw.get_mut(fid) = edges;
                }
            }
        });
    }

    let (mut attrs, sccs) = solve_tarjan_sccs(n, &local_bits, &fn_edges, true);
    populate_no_capture_and_sret(fns, m, &sccs, &mut attrs);
    attrs
}

/// Strips `lpad: Some(lp) -> None` on every direct call to a `NO_UNWIND` callee inside a single function `f`,
/// removing stale incoming predecessor entries from landing-pad `Phi` nodes and running `sccp::simplify_cfg` to
/// delete newly-unreachable cleanup pads. Returns the number of call landing pads pruned.
pub fn prune_nounwind_lpads_fn(f: &mut SsaFn, attrs: &[FnAttrs]) -> usize {
    prune_nounwind_lpads_fn_with_ext(f, attrs, None)
}

fn prune_nounwind_lpads_fn_with_ext(f: &mut SsaFn, attrs: &[FnAttrs], ext_attrs: Option<&[u8]>) -> usize {
    crate::check::pass(f, "attrs.prune_lpads", |f| prune_nounwind_lpads_fn_pass(f, attrs, ext_attrs))
}

fn prune_nounwind_lpads_fn_pass(f: &mut SsaFn, attrs: &[FnAttrs], ext_attrs: Option<&[u8]>) -> usize {
    let mut pruned = 0usize;
    let mut touched_lpads: Vec<(BlockId, BlockId)> = Vec::new();

    for (bi, blk) in f.blocks.iter_mut().enumerate() {
        for inst in &mut blk.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                let callee_nounwind = match ci.target {
                    CallTarget::Direct(callee) => attrs.get(callee as usize).is_some_and(|a| a.is_nounwind()),
                    CallTarget::Ext(imp) => {
                        ext_attrs.and_then(|ea| ea.get(imp as usize)).is_some_and(|&b| (b & FnAttrs::NO_UNWIND) != 0)
                    }
                    CallTarget::Indirect(_) => false,
                };
                if callee_nounwind {
                    ci.lpad = None;
                    ci.lpad_catch = false;
                    touched_lpads.push((BlockId(bi as u32), lp));
                    pruned += 1;
                }
            }
        }
    }

    if pruned == 0 {
        return 0;
    }

    // Remove stale `(pred_bb, _)` args from `lp.phis` whenever `pred_bb` no longer has ANY CFG edge to `lp`.
    touched_lpads.sort_unstable();
    touched_lpads.dedup();
    for (pred_bb, lp) in touched_lpads {
        let mut still_edge = false;
        f.blocks[pred_bb.index()].for_each_succ(|s| {
            if s == lp {
                still_edge = true;
            }
        });
        if !still_edge {
            for phi in &mut f.blocks[lp.index()].phis {
                phi.args.retain(|&(p, _)| p != pred_bb);
            }
        }
    }

    crate::sccp::simplify_cfg(f);
    pruned
}

/// Strips `lpad: Some(lp) -> None` on every direct call to a `NO_UNWIND` callee across all functions in `fns`,
/// deleting dead cleanup landing pads via `sccp::simplify_cfg`. Returns total landing pads pruned.
pub fn prune_nounwind_lpads(fns: &mut [Option<SsaFn>], attrs: &[FnAttrs]) -> usize {
    let n = fns.len();
    if n < 64 {
        let mut total = 0usize;
        for opt_f in fns.iter_mut() {
            if let Some(f) = opt_f.as_mut() {
                total += prune_nounwind_lpads_fn(f, attrs);
            }
        }
        return total;
    }
    let total = AtomicUsize::new(0);
    let fns_raw = DisjointMut::new(fns);
    shared_pool().for_each_claimed(n, 64, |fid| {
        // SAFETY: disjoint `fid` per worker.
        if let Some(f) = unsafe { fns_raw.get_mut(fid) }.as_mut() {
            let p = prune_nounwind_lpads_fn(f, attrs);
            if p > 0 {
                total.fetch_add(p, Ordering::Relaxed);
            }
        }
    });
    total.load(Ordering::Relaxed)
}

/// Cascades `analyze` + `prune_nounwind_lpads` (up to 4 rounds, stopping immediately once 0 lpads are pruned) so
/// newly-`NO_UNWIND` callers collapse multi-level dead cleanup landing-pad chains up the call graph!
/// Incrementally re-scans ONLY functions whose landing pads were actually pruned in the prior round.
pub(crate) fn analyze_and_prune_tracking(fns: &mut [Option<SsaFn>], m: &ModuleBuf) -> (Vec<FnAttrs>, usize, Vec<bool>) {
    analyze_and_prune_tracking_opts(fns, m, true)
}

pub(crate) fn analyze_and_prune_tracking_opts(
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    compute_alias_summaries: bool,
) -> (Vec<FnAttrs>, usize, Vec<bool>) {
    let n = fns.len();
    if n == 0 {
        return (Vec::new(), 0, Vec::new());
    }
    let ext_attrs: Vec<u8> = m.imports.iter().map(|s| classify_ext_import(s).bits).collect();
    let mut local_bits = vec![0u8; n];
    let mut has_lpad = vec![false; n];
    let mut fn_edges: Vec<Vec<u32>> = vec![Vec::new(); n];
    if n < 64 {
        for (fid, opt_f) in fns.iter().enumerate() {
            if let Some(f) = opt_f.as_ref() {
                let (b, lp) = scan_fn_local(fid, f, fns, &ext_attrs, &mut fn_edges[fid]);
                local_bits[fid] = b;
                has_lpad[fid] = lp;
            }
        }
    } else {
        let bits_raw = DisjointMut::new(&mut local_bits);
        let lpad_raw = DisjointMut::new(&mut has_lpad);
        let edges_raw = DisjointMut::new(&mut fn_edges);
        let fns_ref: &[Option<SsaFn>] = fns;
        let ext_ref: &[u8] = &ext_attrs;
        shared_pool().for_each_claimed(n, 64, |fid| {
            if let Some(f) = fns_ref[fid].as_ref() {
                let mut edges = Vec::new();
                let (b, lp) = scan_fn_local(fid, f, fns_ref, ext_ref, &mut edges);
                // SAFETY: disjoint `fid` per worker.
                unsafe {
                    *bits_raw.get_mut(fid) = b;
                    *lpad_raw.get_mut(fid) = lp;
                    *edges_raw.get_mut(fid) = edges;
                }
            }
        });
    }

    let (mut attrs, mut sccs) = solve_tarjan_sccs(n, &local_bits, &fn_edges, compute_alias_summaries);
    let mut total_pruned = 0usize;
    let mut ever_pruned = vec![false; n];
    let mut lpad_fids: Vec<usize> =
        has_lpad.iter().enumerate().filter_map(|(fid, &lp)| lp.then_some(fid)).collect();
    if !lpad_fids.is_empty() {
        let round_pruned: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
        let mut changed_fids: Vec<usize> = Vec::new();

        for _ in 0..4 {
            if lpad_fids.is_empty() {
                break;
            }
            let round_cnt = AtomicUsize::new(0);
            if lpad_fids.len() < 64 {
                for &fid in &lpad_fids {
                    if let Some(f) = fns[fid].as_mut() {
                        let p = prune_nounwind_lpads_fn_with_ext(f, &attrs, Some(&ext_attrs));
                        if p > 0 {
                            round_cnt.fetch_add(p, Ordering::Relaxed);
                            round_pruned[fid].store(true, Ordering::Relaxed);
                        }
                    }
                }
            } else {
                let fns_raw = DisjointMut::new(fns);
                let attrs_ref: &[FnAttrs] = &attrs;
                let ext_ref: &[u8] = &ext_attrs;
                let rp_ref: &[AtomicBool] = &round_pruned;
                let lf_ref: &[usize] = &lpad_fids;
                shared_pool().for_each_claimed(lf_ref.len(), 32, |idx| {
                    let fid = lf_ref[idx];
                    // SAFETY: `lpad_fids` contains strictly distinct `fid`s.
                    if let Some(f) = unsafe { fns_raw.get_mut(fid) }.as_mut() {
                        let p = prune_nounwind_lpads_fn_with_ext(f, attrs_ref, Some(ext_ref));
                        if p > 0 {
                            round_cnt.fetch_add(p, Ordering::Relaxed);
                            rp_ref[fid].store(true, Ordering::Relaxed);
                        }
                    }
                });
            }
            let p = round_cnt.load(Ordering::Relaxed);
            if p == 0 {
                break;
            }
            total_pruned += p;
            changed_fids.clear();
            for &fid in &lpad_fids {
                if round_pruned[fid].swap(false, Ordering::Relaxed) {
                    ever_pruned[fid] = true;
                    changed_fids.push(fid);
                }
            }
            if changed_fids.len() < 32 {
                for &fid in &changed_fids {
                    if let Some(f) = fns[fid].as_ref() {
                        let (b, lp) = scan_fn_local(fid, f, fns, &ext_attrs, &mut fn_edges[fid]);
                        local_bits[fid] = b;
                        has_lpad[fid] = lp;
                    }
                }
            } else {
                let bits_raw = DisjointMut::new(&mut local_bits);
                let lpad_raw = DisjointMut::new(&mut has_lpad);
                let edges_raw = DisjointMut::new(&mut fn_edges);
                let fns_ref: &[Option<SsaFn>] = fns;
                let ext_ref: &[u8] = &ext_attrs;
                let cf_ref: &[usize] = &changed_fids;
                shared_pool().for_each_claimed(cf_ref.len(), 16, |idx| {
                    let fid = cf_ref[idx];
                    if let Some(f) = fns_ref[fid].as_ref() {
                        let mut edges = Vec::new();
                        let (b, lp) = scan_fn_local(fid, f, fns_ref, ext_ref, &mut edges);
                        // SAFETY: `changed_fids` contains strictly distinct `fid`s.
                        unsafe {
                            *bits_raw.get_mut(fid) = b;
                            *lpad_raw.get_mut(fid) = lp;
                            *edges_raw.get_mut(fid) = edges;
                        }
                    }
                });
            }
            lpad_fids.retain(|&fid| has_lpad[fid]);
            let (next_attrs, next_sccs) =
                solve_tarjan_sccs(n, &local_bits, &fn_edges, compute_alias_summaries);
            attrs = next_attrs;
            sccs = next_sccs;
        }
    }

    if compute_alias_summaries {
        populate_no_capture_and_sret(fns, m, &sccs, &mut attrs);
    }
    (attrs, total_pruned, ever_pruned)
}

/// Cascades `analyze` + `prune_nounwind_lpads` (up to 4 rounds, stopping immediately once 0 lpads are pruned) so
/// newly-`NO_UNWIND` callers collapse multi-level dead cleanup landing-pad chains up the call graph!
/// Returns `(final_attrs, total_lpads_pruned)`.
pub fn analyze_and_prune(fns: &mut [Option<SsaFn>], m: &ModuleBuf) -> (Vec<FnAttrs>, usize) {
    let (attrs, pruned, _) = analyze_and_prune_tracking(fns, m);
    (attrs, pruned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AbiReg, CallInfo, Phi, Ty};
    use concorde_codegen::ir::Caps;
    use concorde_gpu::MetalContext;

    #[test]
    fn attrs_scc_fixed_point_classifies_pure_readonly_writing_and_unwinding_and_prunes_lpads() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 6, blocks: 16 }).unwrap();
        let imp_unwind = m.import("_Unwind_Resume").0;
        let imp_memcmp = m.import("_memcmp").0;
        let imp_memcpy = m.import("_memcpy").0;

        // f0 & f1: mutually recursive pure leaf functions (no mem, no traps, no unwinds) -> ALL bits!
        let mut f0 = SsaFn::new(0, "rec_a".into());
        let b0 = f0.new_block();
        let x0 = f0.new_val(Ty::I64);
        let r0 = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::I64, x0)];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);

        let mut f1 = SsaFn::new(1, "rec_b".into());
        let b1 = f1.new_block();
        let x1 = f1.new_val(Ty::I64);
        let y1 = f1.new_val(Ty::I64);
        let r1 = f1.new_val(Ty::I64);
        let s_local = f1.new_slot(8, 8, 0);
        f1.params = vec![(AbiReg::Gpr(0), Ty::I64, x1)];
        f1.blocks[b1.index()].insts = vec![
            Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            // Local stack slot ops must NOT disqualify `NO_MEM | PURE`!
            Inst::SlotStore { ty: Ty::I64, slot: s_local, off: 0, val: x1 },
            Inst::SlotLoad { dst: y1, ty: Ty::I64, slot: s_local, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, y1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f1.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);

        // f2: calls `_memcmp` -> `NO_UNWIND | READ_ONLY` (NOT `NO_MEM`, NOT `PURE`).
        let mut f2 = SsaFn::new(2, "reader".into());
        let b2 = f2.new_block();
        let p2 = f2.new_val(Ty::Ptr);
        let c2 = f2.new_val(Ty::I64);
        let r2 = f2.new_val(Ty::I32);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p2)];
        f2.blocks[b2.index()].insts = vec![
            Inst::Param { dst: p2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c2, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_memcmp),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, p2),
                    (AbiReg::Gpr(1), Ty::Ptr, p2),
                    (AbiReg::Gpr(2), Ty::I64, c2),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I32, r2)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f2.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, r2)]);

        // f3: calls `_memcpy` -> `NO_UNWIND` only (writes memory).
        let mut f3 = SsaFn::new(3, "writer".into());
        let b3 = f3.new_block();
        let p3 = f3.new_val(Ty::Ptr);
        let c3 = f3.new_val(Ty::I64);
        f3.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p3)];
        f3.blocks[b3.index()].insts = vec![
            Inst::Param { dst: p3, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c3, ty: Ty::I64, val: 16 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_memcpy),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, p3),
                    (AbiReg::Gpr(1), Ty::Ptr, p3),
                    (AbiReg::Gpr(2), Ty::I64, c3),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f3.blocks[b3.index()].term = Terminator::Ret(vec![]);

        // f4: calls f0 with a dead cleanup landing pad (which calls `_Unwind_Resume`)!
        // Initially `f4` appears to unwind because its reachable lpad calls `_Unwind_Resume`,
        // then `prune_nounwind_lpads` strips the lpad from `Call(f0)`, deleting the lpad block!
        let mut f4 = SsaFn::new(4, "caller_with_dead_lpad".into());
        let b4_entry = f4.new_block();
        let b4_lpad = f4.new_block();
        let x4 = f4.new_val(Ty::I64);
        let r4 = f4.new_val(Ty::I64);
        let lp_phi = f4.new_val(Ty::I64);
        f4.params = vec![(AbiReg::Gpr(0), Ty::I64, x4)];
        f4.blocks[b4_entry.index()].insts = vec![
            Inst::Param { dst: x4, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x4)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r4)],
                lpad: Some(b4_lpad),
                lpad_catch: false,
            })),
        ];
        f4.blocks[b4_entry.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r4)]);
        f4.blocks[b4_lpad.index()].phis = vec![Phi { dst: lp_phi, ty: Ty::I64, args: vec![(b4_entry, x4)] }];
        f4.blocks[b4_lpad.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(imp_unwind),
            args: vec![(AbiReg::Gpr(0), Ty::I64, lp_phi)],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f4.blocks[b4_lpad.index()].term = Terminator::Trap;

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4)];
        let attrs = analyze(&fns, &m);

        assert!(attrs[0].is_nounwind() && attrs[0].is_readonly() && attrs[0].is_nomem() && attrs[0].is_pure());
        assert!(attrs[1].is_nounwind() && attrs[1].is_readonly() && attrs[1].is_nomem() && attrs[1].is_pure());
        assert!(attrs[2].is_nounwind() && attrs[2].is_readonly() && !attrs[2].is_nomem() && !attrs[2].is_pure());
        assert!(attrs[3].is_nounwind() && !attrs[3].is_readonly() && !attrs[3].is_nomem() && !attrs[3].is_pure());
        assert!(!attrs[4].is_nounwind(), "f4 initially has reachable _Unwind_Resume lpad");

        // Prune dead NO_UNWIND landing pad on f4!
        let pruned = prune_nounwind_lpads(&mut fns, &attrs);
        assert_eq!(pruned, 1, "expected 1 dead NO_UNWIND lpad pruned");
        let f4_after = fns[4].as_ref().unwrap();
        assert!(f4_after.verify().is_ok());
        assert_eq!(f4_after.blocks.len(), 1, "dead cleanup lpad block must be deleted by simplify_cfg");

        // Re-running `analyze` after lpad pruning now certifies `f4` itself as `NO_UNWIND | NO_MEM | PURE`!
        let attrs2 = analyze(&fns, &m);
        assert!(
            attrs2[4].is_nounwind() && attrs2[4].is_nomem() && attrs2[4].is_pure(),
            "f4 must become NO_UNWIND | PURE after dead lpad removal, got {:?}",
            attrs2[4]
        );
    }

    #[test]
    fn wave81_no_capture_sret_copy_from_elem_eliminates_loop_bounds_checks_and_hoists_ptr() {
        use crate::ir::ICmpOp;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 4, blocks: 16 }).unwrap();
        let imp_malloc = m.import("_malloc").0;
        let imp_free = m.import("_free").0;

        // f0: `spec_from_elem(x8 = sret, x0 = init, x1 = n)` -> allocates ptr, writes `[x8+0]=ptr, [x8+16]=n`!
        let mut f0 = SsaFn::new(0, "spec_from_elem".into());
        let b0 = f0.new_block();
        let sret0 = f0.new_val(Ty::Ptr);
        let init0 = f0.new_val(Ty::I64);
        let n0 = f0.new_val(Ty::I64);
        let p0 = f0.new_val(Ty::Ptr);
        f0.params = vec![
            (AbiReg::Gpr(8), Ty::Ptr, sret0),
            (AbiReg::Gpr(0), Ty::I64, init0),
            (AbiReg::Gpr(1), Ty::I64, n0),
        ];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: sret0, ty: Ty::Ptr, reg: AbiReg::Gpr(8) },
            Inst::Param { dst: init0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n0, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n0)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p0)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::Ptr, ptr: sret0, off: 0, val: p0 },
            Inst::Store { ty: Ty::I64, ptr: sret0, off: 16, val: n0 },
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);

        // f1: `from_elem` wrapper tail-calling `spec_from_elem` (proves interprocedural propagation!).
        let mut f1 = SsaFn::new(1, "from_elem".into());
        let b1 = f1.new_block();
        let sret1 = f1.new_val(Ty::Ptr);
        let init1 = f1.new_val(Ty::I64);
        let n1 = f1.new_val(Ty::I64);
        f1.params = vec![
            (AbiReg::Gpr(8), Ty::Ptr, sret1),
            (AbiReg::Gpr(0), Ty::I64, init1),
            (AbiReg::Gpr(1), Ty::I64, n1),
        ];
        f1.blocks[b1.index()].insts = vec![
            Inst::Param { dst: sret1, ty: Ty::Ptr, reg: AbiReg::Gpr(8) },
            Inst::Param { dst: init1, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        f1.blocks[b1.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(0),
            args: vec![
                (AbiReg::Gpr(8), Ty::Ptr, sret1),
                (AbiReg::Gpr(0), Ty::I64, init1),
                (AbiReg::Gpr(1), Ty::I64, n1),
            ],
        };

        // f2: `drop_vec(x0 = &mut Vec)` -> loads ptr and calls `_free(ptr)` (proves `no_capture` on Gpr(0)!).
        let mut f2 = SsaFn::new(2, "drop_vec".into());
        let b2 = f2.new_block();
        let vp2 = f2.new_val(Ty::Ptr);
        let hp2 = f2.new_val(Ty::Ptr);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, vp2)];
        f2.blocks[b2.index()].insts = vec![
            Inst::Param { dst: vp2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: hp2, ty: Ty::Ptr, ptr: vp2, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, hp2)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f2.blocks[b2.index()].term = Terminator::Ret(vec![]);

        // f3: caller creating `v = from_elem(0, n)`, looping `for bi in 0..n { if bi >= v.len { trap }; v.ptr[bi] = bi }`,
        // then `drop_vec(&mut v)` at exit!
        let mut f3 = SsaFn::new(3, "mem2reg_like".into());
        let s_vec = f3.new_slot(24, 8, 0);
        f3.slots[s_vec.index()].escaped = true;
        let b_ent = f3.new_block();
        let b_hdr = f3.new_block();
        let b_body = f3.new_block();
        let b_ok = f3.new_block();
        let b_oob = f3.new_block();
        let b_exit = f3.new_block();

        let n = f3.new_val(Ty::I64);
        let c0 = f3.new_val(Ty::I64);
        let v_addr = f3.new_val(Ty::Ptr);
        let bi_phi = f3.new_val(Ty::I64);
        let v_len = f3.new_val(Ty::I64);
        let v_ptr = f3.new_val(Ty::Ptr);
        let bi_next = f3.new_val(Ty::I64);

        f3.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
        f3.blocks[b_ent.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::StackAddr { dst: v_addr, slot: s_vec, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(8), Ty::Ptr, v_addr),
                    (AbiReg::Gpr(0), Ty::I64, c0),
                    (AbiReg::Gpr(1), Ty::I64, n),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f3.blocks[b_ent.index()].term = Terminator::Jump(b_hdr);

        f3.blocks[b_hdr.index()].phis = vec![Phi { dst: bi_phi, ty: Ty::I64, args: vec![(b_ent, c0), (b_ok, bi_next)] }];
        f3.blocks[b_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: bi_phi, rhs: n, then_bb: b_body, else_bb: b_exit };

        f3.blocks[b_body.index()].insts = vec![
            Inst::SlotLoad { dst: v_len, ty: Ty::I64, slot: s_vec, off: 16 },
            Inst::SlotLoad { dst: v_ptr, ty: Ty::Ptr, slot: s_vec, off: 0 },
        ];
        f3.blocks[b_body.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: bi_phi, rhs: v_len, then_bb: b_ok, else_bb: b_oob };

        f3.blocks[b_ok.index()].insts = vec![
            Inst::StoreIdx { ty: Ty::I64, base: v_ptr, idx: bi_phi, scale: 3, val: bi_phi },
            Inst::IntBinImm { dst: bi_next, ty: Ty::I64, op: IntBinOp::Add, lhs: bi_phi, imm: 1 },
        ];
        f3.blocks[b_ok.index()].term = Terminator::Jump(b_hdr);

        f3.blocks[b_oob.index()].term = Terminator::Trap;

        f3.blocks[b_exit.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, v_addr)],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f3.blocks[b_exit.index()].term = Terminator::Ret(vec![]);

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let attrs = analyze(&fns, &m);
        assert!(attrs[0].arg_no_capture(8), "spec_from_elem must prove sret x8 no_capture");
        assert_eq!(attrs[0].sret_copy(), Some(SretCopy { sret_gpr: 8, arg_gpr: 1, off: 16 }));
        assert!(attrs[1].arg_no_capture(8), "from_elem wrapper must propagate x8 no_capture");
        assert_eq!(attrs[1].sret_copy(), Some(SretCopy { sret_gpr: 8, arg_gpr: 1, off: 16 }));
        assert!(attrs[2].arg_no_capture(0), "drop_vec must prove &mut Vec x0 no_capture");

        let caller = fns[3].as_mut().unwrap();
        assert!(crate::mem_opt::run_with_attrs(caller, Some(&attrs)));
        let cfg = crate::OptConfig::for_mode(3);
        crate::loop_opt::run_with_attrs(caller, &cfg, Some(&attrs));
        crate::gvn::run_with_attrs(caller, 3, Some(&attrs));
        caller.verify().expect("valid SSA");
        assert!(
            !caller.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "sret_copy `v.len == n` + uncaptured LICM must eliminate the loop panic_bounds_check Trap: {:?}",
            caller.blocks
        );
    }

    #[test]
    fn wave82_set_len_on_drop_no_capture_and_once_written_slot_header_forward() {
        use crate::ir::ICmpOp;

        // Reproduces `mem2reg::run`'s `vec![u32::MAX; nb]` pattern:
        // `f0` (`from_elem_setlen`) stores `&mut sret->len` into an unescaped `SetLenOnDrop` local slot
        // and sets `sret->len` from a runtime value (so `sret_copy == NONE`), yet MUST still prove
        // `arg_no_capture(0)`. Then `f1` calls `f0(&mut v, ...)` ONCE outside a loop/diamond, loads `v.len`,
        // branches, does a heap `StoreIdx` + unrelated external call, and loads `v.len` again — the second
        // load MUST forward to the first via `slot_once_written` and collapse the duplicate bounds check!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 4, blocks: 16 }).unwrap();
        let imp_alloc = m.import("_alloc_buf").0;
        let imp_side = m.import("_side_effect").0;

        // f0(sret: x0, elem: x1, n: x2): SetLenOnDrop local slot + heap alloc store into sret.
        let mut f0 = SsaFn::new(0, "from_elem_setlen".into());
        let s_guard = f0.new_slot(16, 8, 0); // unescaped `SetLenOnDrop { len: &mut v.len, local_len: 0 }`
        let b0 = f0.new_block();
        let p_sret = f0.new_val(Ty::Ptr);
        let p_elem = f0.new_val(Ty::I64);
        let p_n = f0.new_val(Ty::I64);
        let buf = f0.new_val(Ty::Ptr);
        let len_ptr = f0.new_val(Ty::Ptr);
        let len_ptr_reloaded = f0.new_val(Ty::Ptr);
        let len_computed = f0.new_val(Ty::I64);
        f0.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_sret),
            (AbiReg::Gpr(1), Ty::I64, p_elem),
            (AbiReg::Gpr(2), Ty::I64, p_n),
        ];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_elem, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_alloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p_n)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, buf)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::Ptr, ptr: p_sret, off: 0, val: buf },
            Inst::IntBinImm { dst: len_ptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_sret, imm: 16 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s_guard, off: 0, val: len_ptr },
            Inst::IntBin { dst: len_computed, ty: Ty::I64, op: IntBinOp::Xor, lhs: p_n, rhs: p_elem },
            Inst::SlotLoad { dst: len_ptr_reloaded, ty: Ty::Ptr, slot: s_guard, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: len_ptr_reloaded, off: 0, val: len_computed },
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);

        // f1(elem: x0, n: x1, idx: x2, cond: x3) -> i64:
        // Calls f0(&mut v, elem, n) once, checks `idx < v.len`, branches on `cond` (one side stores to heap
        // + calls `_side_effect`), merges, checks `idx < v.len` AGAIN (must be eliminated!) and returns `v.ptr`.
        let mut f1 = SsaFn::new(1, "once_written_vec_caller".into());
        let s_vec = f1.new_slot(24, 8, 0);
        f1.slots[s_vec.index()].escaped = true;
        let b_ent = f1.new_block();
        let b_chk1_ok = f1.new_block();
        let b_trap1 = f1.new_block();
        let b_side = f1.new_block();
        let b_merge = f1.new_block();
        let b_chk2_ok = f1.new_block();
        let b_trap2 = f1.new_block();

        let elem = f1.new_val(Ty::I64);
        let n = f1.new_val(Ty::I64);
        let idx = f1.new_val(Ty::I64);
        let cond = f1.new_val(Ty::I8);
        let v_addr = f1.new_val(Ty::Ptr);
        let len1 = f1.new_val(Ty::I64);
        let ptr1 = f1.new_val(Ty::Ptr);
        let len2 = f1.new_val(Ty::I64);
        let ptr2 = f1.new_val(Ty::Ptr);
        let elem_out = f1.new_val(Ty::I64);

        f1.params = vec![
            (AbiReg::Gpr(0), Ty::I64, elem),
            (AbiReg::Gpr(1), Ty::I64, n),
            (AbiReg::Gpr(2), Ty::I64, idx),
            (AbiReg::Gpr(3), Ty::I8, cond),
        ];
        f1.blocks[b_ent.index()].insts = vec![
            Inst::Param { dst: elem, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(3) },
            Inst::StackAddr { dst: v_addr, slot: s_vec, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, v_addr),
                    (AbiReg::Gpr(1), Ty::I64, elem),
                    (AbiReg::Gpr(2), Ty::I64, n),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: len1, ty: Ty::I64, slot: s_vec, off: 16 },
            Inst::SlotLoad { dst: ptr1, ty: Ty::Ptr, slot: s_vec, off: 0 },
        ];
        f1.blocks[b_ent.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx, rhs: len1, then_bb: b_chk1_ok, else_bb: b_trap1 };
        f1.blocks[b_trap1.index()].term = Terminator::Trap;

        f1.blocks[b_chk1_ok.index()].term =
            Terminator::BrIf { cond, then_bb: b_side, else_bb: b_merge };
        f1.blocks[b_side.index()].insts = vec![
            Inst::StoreIdx { ty: Ty::I64, base: ptr1, idx, scale: 3, val: elem },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_side),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f1.blocks[b_side.index()].term = Terminator::Jump(b_merge);

        f1.blocks[b_merge.index()].insts = vec![
            Inst::SlotLoad { dst: len2, ty: Ty::I64, slot: s_vec, off: 16 },
            Inst::SlotLoad { dst: ptr2, ty: Ty::Ptr, slot: s_vec, off: 0 },
        ];
        f1.blocks[b_merge.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx, rhs: len2, then_bb: b_chk2_ok, else_bb: b_trap2 };
        f1.blocks[b_trap2.index()].term = Terminator::Trap;

        f1.blocks[b_chk2_ok.index()].insts = vec![
            Inst::LoadIdx { dst: elem_out, ty: Ty::I64, base: ptr2, idx, scale: 3 },
        ];
        f1.blocks[b_chk2_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, elem_out)]);

        let mut fns = vec![Some(f0), Some(f1)];
        let attrs = analyze(&fns, &m);
        assert!(
            attrs[0].arg_no_capture(0),
            "SetLenOnDrop unescaped local-slot pointer store MUST NOT poison arg_no_capture(0)!"
        );
        assert_eq!(attrs[0].sret_copy(), None, "sanity: computed len has no sret_copy");

        let caller = fns[1].as_mut().unwrap();
        assert!(crate::mem_opt::run_with_attrs(caller, Some(&attrs)));
        crate::gvn::run_with_attrs(caller, 3, Some(&attrs));
        caller.verify().expect("valid SSA");
        let trap_count = caller.blocks.iter().filter(|b| matches!(b.term, Terminator::Trap)).count();
        assert_eq!(
            trap_count, 1,
            "once-written Vec slot header (len2/ptr2) MUST forward across merge + heap store + unrelated call and collapse 2nd Trap: {:?}",
            caller.blocks
        );
    }

    #[test]
    fn wave83_arg_readonly_preserves_uncaptured_slot_across_mutating_call_in_mem_opt_and_licm() {
        // Helper `f0(src: &VecHdr, dst: &mut u64)`: reads `[src + 16]` and writes `*dst = len`.
        // It is NOT whole-function `READ_ONLY`, yet `Gpr(0)` is `arg_readonly(0) == true` while `Gpr(1)` is `false`!
        let ctx = MetalContext::host_only();
        let m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 4, blocks: 16 }).unwrap();
        let mut f0 = SsaFn::new(0, "_copy_len_to_out".into());
        let hb0 = f0.new_block();
        let h_src = f0.new_val(Ty::Ptr);
        let h_dst = f0.new_val(Ty::Ptr);
        let h_len = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::Ptr, h_src), (AbiReg::Gpr(1), Ty::Ptr, h_dst)];
        f0.blocks[hb0.index()].insts = vec![
            Inst::Param { dst: h_src, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: h_dst, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: h_len, ty: Ty::I64, ptr: h_src, off: 16 },
            Inst::Store { ty: Ty::I64, ptr: h_dst, off: 0, val: h_len },
        ];
        f0.blocks[hb0.index()].term = Terminator::Ret(vec![]);

        // Caller `f1(n)`: initializes uncaptured `src_slot` (`off=16 <- n`) and `dst_slot`, then loops calling
        // `f0(&src_slot, &mut dst_slot)` and loading `src_slot[16]` + `dst_slot[0]` every iteration.
        let mut f1 = SsaFn::new(1, "_caller_loop_arg_ro".into());
        let b0 = f1.new_block();
        let bhdr = f1.new_block();
        let bbody = f1.new_block();
        let bexit = f1.new_block();
        let n = f1.new_val(Ty::I64);
        let c0 = f1.new_val(Ty::I64);
        let iv = f1.new_val(Ty::I64);
        let acc = f1.new_val(Ty::I64);
        let s_src = f1.new_slot(24, 8, 0);
        let s_dst = f1.new_slot(8, 8, 24);
        f1.slots[s_src.index()].escaped = true;
        f1.slots[s_dst.index()].escaped = true;
        let p_src = f1.new_val(Ty::Ptr);
        let p_dst = f1.new_val(Ty::Ptr);
        let ld_src = f1.new_val(Ty::I64);
        let ld_dst = f1.new_val(Ty::I64);
        let sum1 = f1.new_val(Ty::I64);
        let sum2 = f1.new_val(Ty::I64);
        let next_iv = f1.new_val(Ty::I64);
        f1.params.push((AbiReg::Gpr(0), Ty::I64, n));
        f1.blocks[b0.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_src, off: 16, val: n },
            Inst::SlotStore { ty: Ty::I64, slot: s_dst, off: 0, val: c0 },
            Inst::StackAddr { dst: p_src, slot: s_src, off: 0 },
            Inst::StackAddr { dst: p_dst, slot: s_dst, off: 0 },
        ];
        f1.blocks[b0.index()].term = Terminator::Jump(bhdr);
        f1.blocks[bhdr.index()].phis = vec![
            crate::ir::Phi { dst: iv, ty: Ty::I64, args: vec![(b0, c0), (bbody, next_iv)] },
            crate::ir::Phi { dst: acc, ty: Ty::I64, args: vec![(b0, c0), (bbody, sum2)] },
        ];
        f1.blocks[bhdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: crate::ir::ICmpOp::ULt, lhs: iv, rhs: n, then_bb: bbody, else_bb: bexit };
        f1.blocks[bbody.index()].insts = vec![
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_src), (AbiReg::Gpr(1), Ty::Ptr, p_dst)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: ld_src, ty: Ty::I64, slot: s_src, off: 16 },
            Inst::SlotLoad { dst: ld_dst, ty: Ty::I64, slot: s_dst, off: 0 },
            Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: ld_src },
            Inst::IntBin { dst: sum2, ty: Ty::I64, op: IntBinOp::Add, lhs: sum1, rhs: ld_dst },
            Inst::IntBinImm { dst: next_iv, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f1.blocks[bbody.index()].term = Terminator::Jump(bhdr);
        f1.blocks[bexit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let fns = vec![Some(f0), Some(f1.clone())];
        let attrs = analyze(&fns, &m);
        assert!(!attrs[0].is_readonly(), "f0 writes through Gpr(1)");
        assert!(attrs[0].arg_no_capture(0) && attrs[0].arg_readonly(0), "Gpr(0) must be arg_readonly");
        assert!(attrs[0].arg_no_capture(1) && !attrs[0].arg_readonly(1), "Gpr(1) is written and must NOT be arg_readonly");

        // 1. LICM must hoist `SlotLoad(s_src, 16)` out of `bbody`, while keeping `SlotLoad(s_dst, 0)` inside `bbody`!
        let mut f_licm = f1.clone();
        let cfg = crate::OptConfig::for_mode(2);
        let _ = crate::loop_opt::run_with_attrs(&mut f_licm, &cfg, Some(&attrs));
        f_licm.verify().expect("valid SSA after LICM");
        assert!(
            !f_licm.blocks[bbody.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::SlotLoad { slot, .. } if slot == s_src)),
            "arg_readonly(0) must allow LICM to hoist SlotLoad(s_src) out of loop: {:?}",
            f_licm.blocks[bbody.index()].insts
        );
        assert!(
            f_licm.blocks[bbody.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::SlotLoad { slot, .. } if slot == s_dst)),
            "mutated s_dst must NOT be hoisted out of loop!"
        );

        // 2. `mem_opt` must forward `SlotLoad(s_src, 16)` -> `n` across `f0(&s_src, &mut s_dst)`, while keeping `SlotLoad(s_dst, 0)`!
        let mut f_mem = f1;
        assert!(crate::mem_opt::run_with_attrs(&mut f_mem, Some(&attrs)));
        f_mem.verify().expect("valid SSA after mem_opt");
        assert!(
            !f_mem.blocks[bbody.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::SlotLoad { slot, .. } if slot == s_src)),
            "arg_readonly(0) must allow mem_opt to forward SlotLoad(s_src, 16) -> n: {:?}",
            f_mem.blocks[bbody.index()].insts
        );
        assert!(
            f_mem.blocks[bbody.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::SlotLoad { slot, .. } if slot == s_dst)),
            "mutated s_dst SlotLoad must remain live!"
        );
    }

    #[test]
    fn wave84_vec_from_elem_with_capacity_and_extend_with_eliminates_parallel_bounds_checks() {
        // Reproduces Rust 1.99's exact `vec![init; ns]` call graph (`mem2reg::run` 78 bounds checks):
        // - f0: `RawVecInner::reserve(&mut self, cap, add)` calls ext `_realloc`, writes `[self+0..16]`, preserves `[self+16]`!
        // - f1: `Vec::with_capacity_in(sret=Gpr(8), n=Gpr(1))` writes `cap=n` at `[sret+0]` AND `len=0` at `[sret+16]`!
        // - f2: `Vec::extend_with(&mut self=Gpr(0), n=Gpr(1))` calls `f0(self)`, loads `old_len=[self+16]`,
        //       runs `for _ in 1..n` lockstep loop + `if n > 0 { local_len += 1 }`, writes `Store(self, 16, local_len)`!
        // - f3: `alloc::vec::from_elem(sret=Gpr(8), n=Gpr(1))` calls `f1(v, n)` + `f2(v, n)` + `MemCpy(sret, v, 24)`!
        // - f4: caller allocates TWO parallel Vecs via `f3` AND one via direct `f1`+`f2`, then indexes all 3 in `0..ns`
        //       -> ALL 3 `Trap` bounds checks vanish!
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 8, blocks: 32 }).unwrap();
        m.imports.push("_realloc".into()); // Ext(0)

        // f0: RawVecInner::reserve(&mut self=Gpr(0), add=Gpr(1))
        let mut f0 = SsaFn::new(0, "_rawvec_reserve".into());
        let r0 = f0.new_block();
        let r_self = f0.new_val(Ty::Ptr);
        let r_add = f0.new_val(Ty::I64);
        let r_old_ptr = f0.new_val(Ty::Ptr);
        let r_new_ptr = f0.new_val(Ty::Ptr);
        f0.params = vec![(AbiReg::Gpr(0), Ty::Ptr, r_self), (AbiReg::Gpr(1), Ty::I64, r_add)];
        f0.blocks[r0.index()].insts = vec![
            Inst::Param { dst: r_self, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: r_add, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: r_old_ptr, ty: Ty::Ptr, ptr: r_self, off: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, r_old_ptr), (AbiReg::Gpr(1), Ty::I64, r_add)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, r_new_ptr)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: r_self, off: 0, val: r_add },
            Inst::Store { ty: Ty::Ptr, ptr: r_self, off: 8, val: r_new_ptr },
        ];
        f0.blocks[r0.index()].term = Terminator::Ret(vec![]);

        // f1: Vec::with_capacity_in(sret=Gpr(8), n=Gpr(1))
        let mut f1 = SsaFn::new(1, "_vec_with_capacity".into());
        let w0 = f1.new_block();
        let w_sret = f1.new_val(Ty::Ptr);
        let w_n = f1.new_val(Ty::I64);
        let w_z = f1.new_val(Ty::I64);
        let w_ptr = f1.new_val(Ty::Ptr);
        f1.params = vec![(AbiReg::Gpr(8), Ty::Ptr, w_sret), (AbiReg::Gpr(1), Ty::I64, w_n)];
        f1.blocks[w0.index()].insts = vec![
            Inst::Param { dst: w_sret, ty: Ty::Ptr, reg: AbiReg::Gpr(8) },
            Inst::Param { dst: w_n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: w_z, ty: Ty::I64, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, w_z), (AbiReg::Gpr(1), Ty::I64, w_n)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, w_ptr)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: w_sret, off: 0, val: w_n },
            Inst::Store { ty: Ty::Ptr, ptr: w_sret, off: 8, val: w_ptr },
            Inst::Store { ty: Ty::I64, ptr: w_sret, off: 16, val: w_z },
        ];
        f1.blocks[w0.index()].term = Terminator::Ret(vec![]);

        // f2: Vec::extend_with(&mut self=Gpr(0), n=Gpr(1), elem=Gpr(2))
        let mut f2 = SsaFn::new(2, "_vec_extend_with".into());
        let e0 = f2.new_block();
        let e_hdr = f2.new_block();
        let e_body = f2.new_block();
        let e_after = f2.new_block();
        let e_last = f2.new_block();
        let e_done = f2.new_block();
        let e_self = f2.new_val(Ty::Ptr);
        let e_n = f2.new_val(Ty::I64);
        let e_elem = f2.new_val(Ty::I64);
        let e_c1 = f2.new_val(Ty::I64);
        let e_old_len = f2.new_val(Ty::I64);
        let e_buf = f2.new_val(Ty::Ptr);
        let e_iv = f2.new_val(Ty::I64);
        let e_llen = f2.new_val(Ty::I64);
        let e_iv_n = f2.new_val(Ty::I64);
        let e_llen_n = f2.new_val(Ty::I64);
        let e_llen_last = f2.new_val(Ty::I64);
        let e_final_len = f2.new_val(Ty::I64);
        f2.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, e_self),
            (AbiReg::Gpr(1), Ty::I64, e_n),
            (AbiReg::Gpr(2), Ty::I64, e_elem),
        ];
        f2.blocks[e0.index()].insts = vec![
            Inst::Param { dst: e_self, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: e_n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: e_elem, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, e_self), (AbiReg::Gpr(1), Ty::I64, e_n)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: e_old_len, ty: Ty::I64, ptr: e_self, off: 16 },
            Inst::Load { dst: e_buf, ty: Ty::Ptr, ptr: e_self, off: 8 },
            Inst::Const { dst: e_c1, ty: Ty::I64, val: 1 },
        ];
        f2.blocks[e0.index()].term = Terminator::Jump(e_hdr);
        f2.blocks[e_hdr.index()].phis = vec![
            crate::ir::Phi { dst: e_iv, ty: Ty::I64, args: vec![(e0, e_c1), (e_body, e_iv_n)] },
            crate::ir::Phi { dst: e_llen, ty: Ty::I64, args: vec![(e0, e_old_len), (e_body, e_llen_n)] },
        ];
        f2.blocks[e_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: e_iv, rhs: e_n, then_bb: e_body, else_bb: e_after };
        f2.blocks[e_body.index()].insts = vec![
            Inst::StoreIdx { ty: Ty::I64, base: e_buf, idx: e_llen, scale: 3, val: e_elem },
            Inst::IntBinImm { dst: e_iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: e_iv, imm: 1 },
            Inst::IntBinImm { dst: e_llen_n, ty: Ty::I64, op: IntBinOp::Add, lhs: e_llen, imm: 1 },
        ];
        f2.blocks[e_body.index()].term = Terminator::Jump(e_hdr);
        f2.blocks[e_after.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: e_n,
            imm: 0,
            then_bb: e_last,
            else_bb: e_done,
        };
        f2.blocks[e_last.index()].insts = vec![
            Inst::StoreIdx { ty: Ty::I64, base: e_buf, idx: e_llen, scale: 3, val: e_elem },
            Inst::IntBinImm { dst: e_llen_last, ty: Ty::I64, op: IntBinOp::Add, lhs: e_llen, imm: 1 },
        ];
        f2.blocks[e_last.index()].term = Terminator::Jump(e_done);
        f2.blocks[e_done.index()].phis = vec![crate::ir::Phi {
            dst: e_final_len,
            ty: Ty::I64,
            args: vec![(e_last, e_llen_last), (e_after, e_llen)],
        }];
        f2.blocks[e_done.index()].insts = vec![Inst::Store { ty: Ty::I64, ptr: e_self, off: 16, val: e_final_len }];
        f2.blocks[e_done.index()].term = Terminator::Ret(vec![]);

        // f3: alloc::vec::from_elem(sret=Gpr(8), n=Gpr(1), elem=Gpr(2))
        let mut f3 = SsaFn::new(3, "_vec_from_elem".into());
        let fe0 = f3.new_block();
        let fe_sret = f3.new_val(Ty::Ptr);
        let fe_n = f3.new_val(Ty::I64);
        let fe_elem = f3.new_val(Ty::I64);
        let fe_slot = f3.new_slot(24, 8, 0);
        f3.slots[fe_slot.index()].escaped = true;
        let fe_p = f3.new_val(Ty::Ptr);
        f3.params = vec![
            (AbiReg::Gpr(8), Ty::Ptr, fe_sret),
            (AbiReg::Gpr(1), Ty::I64, fe_n),
            (AbiReg::Gpr(2), Ty::I64, fe_elem),
        ];
        f3.blocks[fe0.index()].insts = vec![
            Inst::Param { dst: fe_sret, ty: Ty::Ptr, reg: AbiReg::Gpr(8) },
            Inst::Param { dst: fe_n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: fe_elem, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::StackAddr { dst: fe_p, slot: fe_slot, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(8), Ty::Ptr, fe_p), (AbiReg::Gpr(1), Ty::I64, fe_n)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, fe_p),
                    (AbiReg::Gpr(1), Ty::I64, fe_n),
                    (AbiReg::Gpr(2), Ty::I64, fe_elem),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::MemCpy { dst: fe_sret, src: fe_p, len: 24 },
        ];
        f3.blocks[fe0.index()].term = Terminator::Ret(vec![]);

        // f4: caller creating v1, v2 via `from_elem` and v3 via `with_capacity_in` + `extend_with`, indexing all 3 in `0..ns`!
        let mut f4 = SsaFn::new(4, "_mem2reg_parallel_vecs".into());
        let c0_b = f4.new_block();
        let c_hdr = f4.new_block();
        let c_b1 = f4.new_block();
        let c_b2 = f4.new_block();
        let c_b3 = f4.new_block();
        let c_trap = f4.new_block();
        let c_exit = f4.new_block();
        let ns = f4.new_val(Ty::I64);
        let elem = f4.new_val(Ty::I64);
        let cz = f4.new_val(Ty::I64);
        let sv1 = f4.new_slot(24, 8, 0);
        let sv2 = f4.new_slot(24, 8, 24);
        let sv3 = f4.new_slot(24, 8, 48);
        f4.slots[sv1.index()].escaped = true;
        f4.slots[sv2.index()].escaped = true;
        f4.slots[sv3.index()].escaped = true;
        let pv1 = f4.new_val(Ty::Ptr);
        let pv2 = f4.new_val(Ty::Ptr);
        let pv3 = f4.new_val(Ty::Ptr);
        let iv = f4.new_val(Ty::I64);
        let acc = f4.new_val(Ty::I64);
        let l1 = f4.new_val(Ty::I64);
        let l2 = f4.new_val(Ty::I64);
        let l3 = f4.new_val(Ty::I64);
        let next_iv = f4.new_val(Ty::I64);
        let next_acc = f4.new_val(Ty::I64);
        f4.params = vec![(AbiReg::Gpr(0), Ty::I64, ns), (AbiReg::Gpr(1), Ty::I64, elem)];
        f4.blocks[c0_b.index()].insts = vec![
            Inst::Param { dst: ns, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: elem, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: cz, ty: Ty::I64, val: 0 },
            Inst::StackAddr { dst: pv1, slot: sv1, off: 0 },
            Inst::StackAddr { dst: pv2, slot: sv2, off: 0 },
            Inst::StackAddr { dst: pv3, slot: sv3, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![
                    (AbiReg::Gpr(8), Ty::Ptr, pv1),
                    (AbiReg::Gpr(1), Ty::I64, ns),
                    (AbiReg::Gpr(2), Ty::I64, elem),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![
                    (AbiReg::Gpr(8), Ty::Ptr, pv2),
                    (AbiReg::Gpr(1), Ty::I64, ns),
                    (AbiReg::Gpr(2), Ty::I64, elem),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(8), Ty::Ptr, pv3), (AbiReg::Gpr(1), Ty::I64, ns)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pv3),
                    (AbiReg::Gpr(1), Ty::I64, ns),
                    (AbiReg::Gpr(2), Ty::I64, elem),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f4.blocks[c0_b.index()].term = Terminator::Jump(c_hdr);
        f4.blocks[c_hdr.index()].phis = vec![
            crate::ir::Phi { dst: iv, ty: Ty::I64, args: vec![(c0_b, cz), (c_b3, next_iv)] },
            crate::ir::Phi { dst: acc, ty: Ty::I64, args: vec![(c0_b, cz), (c_b3, next_acc)] },
        ];
        f4.blocks[c_hdr.index()].insts = vec![Inst::SlotLoad { dst: l1, ty: Ty::I64, slot: sv1, off: 16 }];
        f4.blocks[c_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: ns, then_bb: c_b1, else_bb: c_exit };
        f4.blocks[c_b1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: l1, then_bb: c_b2, else_bb: c_trap };
        f4.blocks[c_b2.index()].insts = vec![Inst::SlotLoad { dst: l2, ty: Ty::I64, slot: sv2, off: 16 }];
        f4.blocks[c_b2.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: l2, then_bb: c_b3, else_bb: c_trap };
        f4.blocks[c_b3.index()].insts = vec![
            Inst::SlotLoad { dst: l3, ty: Ty::I64, slot: sv3, off: 16 },
            Inst::IntBin { dst: next_acc, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: l3 },
            Inst::IntBinImm { dst: next_iv, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f4.blocks[c_b3.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: l3, then_bb: c_hdr, else_bb: c_trap };
        f4.blocks[c_trap.index()].term = Terminator::Trap;
        f4.blocks[c_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4.clone())];
        let attrs = analyze(&fns, &m);
        assert_eq!(attrs[1].sret_zero_effect(), Some((8, 1u8 << 2)), "with_capacity_in must prove [sret+16] == 0");
        assert_eq!(
            attrs[2].sret_param_effect(),
            Some((SretOp::AddParam, SretCopy { sret_gpr: 0, arg_gpr: 1, off: 16 }, 1u8 << 2)),
            "extend_with must prove [self+16] += n across RawVec::reserve + 1..n loop + if n > 0!"
        );
        assert_eq!(
            attrs[3].sret_copy(),
            Some(SretCopy { sret_gpr: 8, arg_gpr: 1, off: 16 }),
            "from_elem must compose with_capacity_in (0) + extend_with (+n) -> [sret+16] == n!"
        );

        let mut opt_f4 = f4;
        assert!(crate::mem_opt::run_with_attrs(&mut opt_f4, Some(&attrs)));
        assert!(crate::gvn::run_with_attrs(&mut opt_f4, 3, Some(&attrs)));
        opt_f4.verify().expect("valid SSA");
        assert!(
            !opt_f4.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "ALL 3 parallel vec![init; ns] bounds checks (both from_elem and inlined with_capacity+extend_with) must vanish: {:?}",
            opt_f4.blocks
        );
    }

    #[test]
    fn wave84_sret_soundness_clobbers_on_untracked_alias_call_and_catching_lpad() {
        // Regression for `#2122`:
        // 1. A function `f1(self, other)` that writes `[self+0] = 0` and then calls a `g0_words`-tracked mutator `f0`
        //    on `other` (which may alias `self` or derive from `self` untracked!) MUST clobber `cur_sret` and NOT
        //    falsely claim `sret_zero_effect`!
        // 2. A function `f2(sret, n)` whose `Call` sets `[sret+0] = n` on normal return MUST NOT inherit that post-call
        //    fact into a catching `lpad` that also returns normally!
        let ctx = concorde_gpu::MetalContext::host_only();
        let m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 4, blocks: 16 }).unwrap();

        // f0(p: Ptr): writes [p+0] = 42 (`g0_words = 0b01`, `no_capture(0) = true`)
        let mut f0 = SsaFn::new(0, "_mut_word0".into());
        let b0 = f0.new_block();
        let p0 = f0.new_val(Ty::Ptr);
        let c42 = f0.new_val(Ty::I64);
        f0.params.push((AbiReg::Gpr(0), Ty::Ptr, p0));
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
            Inst::Store { ty: Ty::I64, ptr: p0, off: 0, val: c42 },
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);

        // f1(self: Ptr, other: Ptr): stores 0 at [self+0], then calls f0(other) — `other` may alias `self`!
        let mut f1 = SsaFn::new(1, "_alias_clobber".into());
        let a0 = f1.new_block();
        let s1 = f1.new_val(Ty::Ptr);
        let o1 = f1.new_val(Ty::Ptr);
        let z1 = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::Ptr, s1), (AbiReg::Gpr(1), Ty::Ptr, o1)];
        f1.blocks[a0.index()].insts = vec![
            Inst::Param { dst: s1, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: o1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z1, ty: Ty::I64, val: 0 },
            Inst::Store { ty: Ty::I64, ptr: s1, off: 0, val: z1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, o1)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f1.blocks[a0.index()].term = Terminator::Ret(vec![]);

        // f2(sret: Ptr, n: I64): stores n at [sret+0] via Call(f3) with catching lpad that returns without storing n!
        let mut f3 = SsaFn::new(2, "_set_sret".into());
        let d0 = f3.new_block();
        let d_s = f3.new_val(Ty::Ptr);
        let d_n = f3.new_val(Ty::I64);
        f3.params = vec![(AbiReg::Gpr(8), Ty::Ptr, d_s), (AbiReg::Gpr(1), Ty::I64, d_n)];
        f3.blocks[d0.index()].insts = vec![
            Inst::Param { dst: d_s, ty: Ty::Ptr, reg: AbiReg::Gpr(8) },
            Inst::Param { dst: d_n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Store { ty: Ty::I64, ptr: d_s, off: 0, val: d_n },
        ];
        f3.blocks[d0.index()].term = Terminator::Ret(vec![]);

        let mut f2 = SsaFn::new(3, "_catching_lpad_caller".into());
        let c0 = f2.new_block();
        let c_lp = f2.new_block();
        let c_s = f2.new_val(Ty::Ptr);
        let c_n = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(8), Ty::Ptr, c_s), (AbiReg::Gpr(1), Ty::I64, c_n)];
        f2.blocks[c0.index()].insts = vec![
            Inst::Param { dst: c_s, ty: Ty::Ptr, reg: AbiReg::Gpr(8) },
            Inst::Param { dst: c_n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(8), Ty::Ptr, c_s), (AbiReg::Gpr(1), Ty::I64, c_n)],
                rets: vec![],
                lpad: Some(c_lp),
                lpad_catch: true,
            })),
        ];
        f2.blocks[c0.index()].term = Terminator::Ret(vec![]);
        f2.blocks[c_lp.index()].term = Terminator::Ret(vec![]);

        let fns = vec![Some(f0), Some(f1), Some(f3), Some(f2)];
        let attrs = analyze(&fns, &m);
        assert_eq!(
            attrs[1].sret_zero_effect(),
            None,
            "calling mutator f0(other) MUST clobber [self+0] = 0!"
        );
        assert_eq!(
            attrs[3].sret_copy(),
            None,
            "catching lpad returning without storing n MUST NOT inherit post-call sret_copy!"
        );
    }

    #[test]
    fn wave85_shared_frame_slot_subrange_sret_bce_and_licm_mem2reg_pattern() {
        // Reproduces `#2126` §2 (`mem2reg::run` exact IR pattern):
        // All locals live at disjoint offsets of ONE giant shared `lift.rs` `frame_slot` `s0`:
        // - `v1` at `s0+0x50..0x68` (`from_elem(Gpr(0)=s0+0x50, Gpr(1)=elem, Gpr(2)=ns)`)
        // - `v2` at `s0+0x68..0x80` (`from_elem(Gpr(0)=s0+0x68, Gpr(1)=elem, Gpr(2)=ns)`)
        // - `v_push` at `s0+0x80..0x98` (mutated INSIDE loop by `vec_push(Gpr(0)=s0+0x80, iv)`)
        // - `n_saved` at `s0+0x98..0xa0` (scalar stored once in `B0`)
        // - `esc_obj` at `s0+0xc0..0xd0` (CAPTURED by external call `Ext(1)`, so `slot_min_cap[s0] == 0xc0`!)
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 8, blocks: 32 }).unwrap();
        m.imports.push("_realloc".into()); // Ext(0): allocator
        m.imports.push("_unknown_esc".into()); // Ext(1): captures arg!
        m.imports.push("_free".into()); // Ext(2): dealloc

        // f0: `from_elem(sret=Gpr(0), elem=Gpr(1), n=Gpr(2))` -> writes `[0..24)` + heap `StoreIdx`!
        let mut f0 = SsaFn::new(0, "_from_elem_g0".into());
        let a0 = f0.new_block();
        let a_sret = f0.new_val(Ty::Ptr);
        let a_elem = f0.new_val(Ty::I64);
        let a_n = f0.new_val(Ty::I64);
        let a_z = f0.new_val(Ty::I64);
        let a_buf = f0.new_val(Ty::Ptr);
        f0.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, a_sret),
            (AbiReg::Gpr(1), Ty::I64, a_elem),
            (AbiReg::Gpr(2), Ty::I64, a_n),
        ];
        f0.blocks[a0.index()].insts = vec![
            Inst::Param { dst: a_sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a_elem, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: a_n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: a_z, ty: Ty::I64, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, a_z), (AbiReg::Gpr(1), Ty::I64, a_n)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, a_buf)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::StoreIdx { ty: Ty::I64, base: a_buf, idx: a_z, scale: 3, val: a_elem },
            Inst::Store { ty: Ty::I64, ptr: a_sret, off: 0, val: a_n },
            Inst::Store { ty: Ty::Ptr, ptr: a_sret, off: 8, val: a_buf },
            Inst::Store { ty: Ty::I64, ptr: a_sret, off: 16, val: a_n },
        ];
        f0.blocks[a0.index()].term = Terminator::Ret(vec![]);

        // f1: `vec_push(&mut self=Gpr(0), val=Gpr(1))` -> writes heap `StoreIdx` + `[self+16]` (`max_bytes == 24`)!
        let mut f1 = SsaFn::new(1, "_vec_push_g0".into());
        let p0 = f1.new_block();
        let p_self = f1.new_val(Ty::Ptr);
        let p_val = f1.new_val(Ty::I64);
        let p_buf = f1.new_val(Ty::Ptr);
        let p_len = f1.new_val(Ty::I64);
        let p_nlen = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_self), (AbiReg::Gpr(1), Ty::I64, p_val)];
        f1.blocks[p0.index()].insts = vec![
            Inst::Param { dst: p_self, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_val, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: p_buf, ty: Ty::Ptr, ptr: p_self, off: 8 },
            Inst::Load { dst: p_len, ty: Ty::I64, ptr: p_self, off: 16 },
            Inst::StoreIdx { ty: Ty::I64, base: p_buf, idx: p_len, scale: 3, val: p_val },
            Inst::IntBinImm { dst: p_nlen, ty: Ty::I64, op: IntBinOp::Add, lhs: p_len, imm: 1 },
            Inst::Store { ty: Ty::I64, ptr: p_self, off: 16, val: p_nlen },
        ];
        f1.blocks[p0.index()].term = Terminator::Ret(vec![]);

        // f2: `drop_vec(&mut self=Gpr(0))` -> calls `_free(self.ptr)`, writes 0 bytes to `self` (`max_bytes == 0`)!
        let mut f2 = SsaFn::new(2, "_drop_vec_g0".into());
        let d0 = f2.new_block();
        let d_self = f2.new_val(Ty::Ptr);
        let d_buf = f2.new_val(Ty::Ptr);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, d_self)];
        f2.blocks[d0.index()].insts = vec![
            Inst::Param { dst: d_self, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: d_buf, ty: Ty::Ptr, ptr: d_self, off: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, d_buf)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f2.blocks[d0.index()].term = Terminator::Ret(vec![]);

        // f3: caller with ONE shared `frame_slot` `s0` holding `v1`, `v2`, `v_push`, `n_saved`, and `esc_obj`!
        let mut f3 = SsaFn::new(3, "_mem2reg_shared_frame".into());
        let c0 = f3.new_block();
        let c_hdr = f3.new_block();
        let c_b1 = f3.new_block();
        let c_b2 = f3.new_block();
        let c_trap = f3.new_block();
        let c_exit = f3.new_block();
        let ns = f3.new_val(Ty::I64);
        let elem = f3.new_val(Ty::I64);
        let cz = f3.new_val(Ty::I64);
        let s0 = f3.new_slot(256, 8, 0);
        f3.slots[s0.index()].escaped = true;
        let pv1 = f3.new_val(Ty::Ptr);
        let pv2 = f3.new_val(Ty::Ptr);
        let pvp = f3.new_val(Ty::Ptr);
        let pesc = f3.new_val(Ty::Ptr);
        let iv = f3.new_val(Ty::I64);
        let acc = f3.new_val(Ty::I64);
        let l1 = f3.new_val(Ty::I64);
        let l2 = f3.new_val(Ty::I64);
        let ptr1 = f3.new_val(Ty::Ptr);
        let ptrp = f3.new_val(Ty::Ptr);
        let lenp = f3.new_val(Ty::I64);
        let n_rel = f3.new_val(Ty::I64);
        let e1 = f3.new_val(Ty::I64);
        let sum1 = f3.new_val(Ty::I64);
        let sum2 = f3.new_val(Ty::I64);
        let sum3 = f3.new_val(Ty::I64);
        let next_iv = f3.new_val(Ty::I64);
        f3.params = vec![(AbiReg::Gpr(0), Ty::I64, ns), (AbiReg::Gpr(1), Ty::I64, elem)];
        f3.blocks[c0.index()].insts = vec![
            Inst::Param { dst: ns, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: elem, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: cz, ty: Ty::I64, val: 0 },
            Inst::StackAddr { dst: pv1, slot: s0, off: 0x50 },
            Inst::StackAddr { dst: pv2, slot: s0, off: 0x68 },
            Inst::StackAddr { dst: pvp, slot: s0, off: 0x80 },
            Inst::StackAddr { dst: pesc, slot: s0, off: 0xc0 },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0x98, val: ns },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pv1),
                    (AbiReg::Gpr(1), Ty::I64, elem),
                    (AbiReg::Gpr(2), Ty::I64, ns),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pv2),
                    (AbiReg::Gpr(1), Ty::I64, elem),
                    (AbiReg::Gpr(2), Ty::I64, ns),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, pvp),
                    (AbiReg::Gpr(1), Ty::I64, elem),
                    (AbiReg::Gpr(2), Ty::I64, ns),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            // Capturing call at offset `0xc0` -> `slot_min_cap[s0] == 0xc0` (whole-slot `uncaptured` is FALSE!)
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pesc)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f3.blocks[c0.index()].term = Terminator::Jump(c_hdr);
        f3.blocks[c_hdr.index()].phis = vec![
            crate::ir::Phi { dst: iv, ty: Ty::I64, args: vec![(c0, cz), (c_b2, next_iv)] },
            crate::ir::Phi { dst: acc, ty: Ty::I64, args: vec![(c0, cz), (c_b2, sum3)] },
        ];
        f3.blocks[c_hdr.index()].insts = vec![Inst::SlotLoad { dst: n_rel, ty: Ty::I64, slot: s0, off: 0x98 }];
        f3.blocks[c_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n_rel, then_bb: c_b1, else_bb: c_exit };
        f3.blocks[c_b1.index()].insts = vec![Inst::SlotLoad { dst: l1, ty: Ty::I64, slot: s0, off: 0x60 }];
        f3.blocks[c_b1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: l1, then_bb: c_b2, else_bb: c_trap };
        f3.blocks[c_b2.index()].insts = vec![
            Inst::SlotLoad { dst: l2, ty: Ty::I64, slot: s0, off: 0x78 },
            Inst::SlotLoad { dst: ptr1, ty: Ty::Ptr, slot: s0, off: 0x58 },
            Inst::LoadIdx { dst: e1, ty: Ty::I64, base: ptr1, idx: iv, scale: 3 },
            // Mutate `v_push` at `0x80..0x98` inside the loop!
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pvp), (AbiReg::Gpr(1), Ty::I64, iv)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: ptrp, ty: Ty::Ptr, slot: s0, off: 0x88 },
            Inst::SlotLoad { dst: lenp, ty: Ty::I64, slot: s0, off: 0x90 },
            Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: e1 },
            Inst::IntBin { dst: sum2, ty: Ty::I64, op: IntBinOp::Add, lhs: sum1, rhs: lenp },
            Inst::IntBin { dst: sum3, ty: Ty::I64, op: IntBinOp::Add, lhs: sum2, rhs: ptrp },
            Inst::IntBinImm { dst: next_iv, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f3.blocks[c_b2.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: l2, then_bb: c_hdr, else_bb: c_trap };
        f3.blocks[c_trap.index()].term = Terminator::Trap;
        f3.blocks[c_exit.index()].insts = vec![
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pv1)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pv2)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pvp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f3.blocks[c_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3.clone())];
        let attrs = analyze(&fns, &m);
        assert_eq!(attrs[0].arg_write_max_bytes(0), Some(24), "from_elem must prove 24B direct write bound");
        assert_eq!(attrs[0].sret_copy(), Some(SretCopy { sret_gpr: 0, arg_gpr: 2, off: 16 }));
        assert_eq!(attrs[1].arg_write_max_bytes(0), Some(24), "vec_push must prove 24B direct write bound");
        assert_eq!(attrs[2].arg_write_max_bytes(0), Some(0), "drop_vec must prove 0B direct write bound");

        // 1. `mem_opt` + `gvn`: forward `v1.len`, `v2.len`, `n_saved` across `vec_push` & capturing `Ext(1)` at `0xc0`
        //    -> BOTH `Trap` bounds checks vanish, while mutated `v_push.len` (`0x90`) remains live!
        let mut opt_f = f3;
        assert!(crate::mem_opt::run_with_attrs(&mut opt_f, Some(&attrs)));
        assert!(crate::gvn::run_with_attrs(&mut opt_f, 3, Some(&attrs)));
        let cfg = crate::OptConfig::for_mode(3);
        let _ = crate::loop_opt::run_with_attrs(&mut opt_f, &cfg, Some(&attrs));
        opt_f.verify().expect("valid SSA");
        assert!(
            !opt_f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "shared frame_slot per-subrange sret+BCE must eliminate ALL parallel Vec Trap checks: {:?}",
            opt_f.blocks
        );
        // `n_saved` (`0x98`) must forward to `ns` (0 reloads) AND `v1.ptr` (`0x58`) must be hoisted out of the loop!
        assert!(
            !opt_f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(*i, Inst::SlotLoad { off: 0x98, .. }))),
            "n_saved (0x98) must forward directly to ns with 0 reloads: {:?}",
            opt_f.blocks
        );
        assert!(
            opt_f
                .blocks
                .iter()
                .all(|b| b.loop_depth == 0 || !b.insts.iter().any(|i| matches!(*i, Inst::SlotLoad { off: 0x58, .. }))),
            "v1.ptr (0x58) must be LICM-hoisted out of the loop across sibling vec_push: {:?}",
            opt_f.blocks
        );
        // Mutated `v_push.len` (`0x90`) MUST remain live (not falsely forwarded)!
        assert!(
            opt_f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(*i, Inst::SlotLoad { off: 0x90, .. }))),
            "mutated v_push.len (0x90) MUST NOT be falsely forwarded: {:?}",
            opt_f.blocks
        );

        // Soundness check: `p_mid = StackAddr(s0, 0x40) + 40` passed to capturing `Ext(1)` MUST clamp
        // `slot_min_cap[s0]` to `0x40` (origin of `arr`), NOT `0x68`, so `arr[0]` at `0x40` is NOT uncaptured!
        let mut f_arr = SsaFn::new(0, "arr_mid_cap".into());
        let b0 = f_arr.new_block();
        let sa = f_arr.new_slot(128, 8, 0);
        f_arr.slots[sa.index()].escaped = true;
        let p_base = f_arr.new_val(Ty::Ptr);
        let p_mid = f_arr.new_val(Ty::Ptr);
        let c1 = f_arr.new_val(Ty::I64);
        let ld0 = f_arr.new_val(Ty::I64);
        f_arr.blocks[b0.index()].insts = vec![
            Inst::Const { dst: c1, ty: Ty::I64, val: 7 },
            Inst::SlotStore { ty: Ty::I64, slot: sa, off: 0x40, val: c1 },
            Inst::StackAddr { dst: p_base, slot: sa, off: 0x40 },
            Inst::IntBinImm { dst: p_mid, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_base, imm: 40 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_mid)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: ld0, ty: Ty::I64, slot: sa, off: 0x40 },
        ];
        f_arr.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ld0)]);
        let ptrs_arr = crate::mem_opt::PtrTable::build(&f_arr);
        let min_cap = crate::mem_opt::compute_slot_min_cap_off(&f_arr, &ptrs_arr, Some(&attrs));
        assert_eq!(min_cap[sa.index()], 0x40, "StackAddr(0x40)+40 capture must clamp min_cap to 0x40, not 0x68");
        assert!(!crate::mem_opt::run_with_attrs(&mut f_arr, Some(&attrs)));
        assert!(
            f_arr.blocks[0].insts.iter().any(|i| matches!(*i, Inst::SlotLoad { off: 0x40, .. })),
            "arr[0] at 0x40 MUST NOT forward across Ext(1)(&arr[5])!"
        );
    }

    #[test]
    fn wave86_rawvec_finish_grow_sret_chain_and_ro_closure_mem2reg_bce() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 16, blocks: 32 }).unwrap();
        m.imports.push("_posix_memalign".to_string()); // Ext(0)
        m.imports.push("_malloc".to_string()); // Ext(1)
        m.imports.push("_memcpy".to_string()); // Ext(2)
        m.imports.push("_free".to_string()); // Ext(3)

        // fn 0: `System::alloc_impl(&System [Gpr0], align: I64 [Gpr1], size: I64 [Gpr2]) -> Ptr`
        //   - size == 0 -> returns `align` (ZST dangling align ptr); else `posix_memalign(&mut local, align, size)`!
        let mut f_alloc = SsaFn::new(0, "alloc_impl".into());
        let a0 = f_alloc.new_block();
        let a_pm = f_alloc.new_block();
        let a_zst = f_alloc.new_block();
        let a_slot = f_alloc.new_slot(8, 8, 0);
        f_alloc.slots[a_slot.index()].escaped = true;
        let a_sys = f_alloc.new_val(Ty::Ptr);
        let a_align = f_alloc.new_val(Ty::I64);
        let a_size = f_alloc.new_val(Ty::I64);
        let a_zero = f_alloc.new_val(Ty::I64);
        let a_pout = f_alloc.new_val(Ty::Ptr);
        let a_rc = f_alloc.new_val(Ty::I32);
        let a_ld = f_alloc.new_val(Ty::Ptr);
        let a_zptr = f_alloc.new_val(Ty::Ptr);
        f_alloc.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, a_sys),
            (AbiReg::Gpr(1), Ty::I64, a_align),
            (AbiReg::Gpr(2), Ty::I64, a_size),
        ];
        f_alloc.blocks[a0.index()].insts = vec![
            Inst::Param { dst: a_sys, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a_align, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: a_size, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: a_zero, ty: Ty::I64, val: 0 },
        ];
        f_alloc.blocks[a0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: a_size,
            imm: 0,
            then_bb: a_zst,
            else_bb: a_pm,
        };
        f_alloc.blocks[a_zst.index()].insts =
            vec![Inst::Bitcast { dst: a_zptr, dst_ty: Ty::Ptr, src: a_align }];
        f_alloc.blocks[a_zst.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, a_zptr)]);
        f_alloc.blocks[a_pm.index()].insts = vec![
            Inst::SlotStore { ty: Ty::I64, slot: a_slot, off: 0, val: a_zero },
            Inst::StackAddr { dst: a_pout, slot: a_slot, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, a_pout),
                    (AbiReg::Gpr(1), Ty::I64, a_align),
                    (AbiReg::Gpr(2), Ty::I64, a_size),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I32, a_rc)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: a_ld, ty: Ty::Ptr, slot: a_slot, off: 0 },
        ];
        f_alloc.blocks[a_pm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, a_ld)]);

        // fn 1: `System::grow_impl(&System [Gpr0], old_ptr: Ptr [Gpr1], old_sz: I64 [Gpr2], new_align: I64 [Gpr3], new_sz: I64 [Gpr4]) -> Ptr`
        //   Calls `alloc_impl`, `_memcpy(new_ptr, old_ptr, old_sz)`, `_free(old_ptr)`.
        let mut f_grow_impl = SsaFn::new(1, "grow_impl".into());
        let g0 = f_grow_impl.new_block();
        let g_sys = f_grow_impl.new_val(Ty::Ptr);
        let g_oldp = f_grow_impl.new_val(Ty::Ptr);
        let g_oldsz = f_grow_impl.new_val(Ty::I64);
        let g_nal = f_grow_impl.new_val(Ty::I64);
        let g_nsz = f_grow_impl.new_val(Ty::I64);
        let g_newp = f_grow_impl.new_val(Ty::Ptr);
        f_grow_impl.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, g_sys),
            (AbiReg::Gpr(1), Ty::Ptr, g_oldp),
            (AbiReg::Gpr(2), Ty::I64, g_oldsz),
            (AbiReg::Gpr(3), Ty::I64, g_nal),
            (AbiReg::Gpr(4), Ty::I64, g_nsz),
        ];
        f_grow_impl.blocks[g0.index()].insts = vec![
            Inst::Param { dst: g_sys, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: g_oldp, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: g_oldsz, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: g_nal, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: g_nsz, ty: Ty::I64, reg: AbiReg::Gpr(4) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, g_sys),
                    (AbiReg::Gpr(1), Ty::I64, g_nal),
                    (AbiReg::Gpr(2), Ty::I64, g_nsz),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, g_newp)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(2),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, g_newp),
                    (AbiReg::Gpr(1), Ty::Ptr, g_oldp),
                    (AbiReg::Gpr(2), Ty::I64, g_oldsz),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, g_oldp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_grow_impl.blocks[g0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, g_newp)]);

        // fn 2: `RawVecInner::finish_grow(sret [Gpr0], &RawVecInner [Gpr1], new_cap [Gpr2])`
        //   Reads `old_cap`/`old_ptr` from `Gpr1`, calls `grow_impl(Gpr1 + 16, old_ptr, old_cap, 8, new_cap)`, stores `(0, new_ptr, new_cap)` to `sret`.
        let mut f_fin = SsaFn::new(2, "finish_grow".into());
        let fn0 = f_fin.new_block();
        let fn_sret = f_fin.new_val(Ty::Ptr);
        let fn_self = f_fin.new_val(Ty::Ptr);
        let fn_ncap = f_fin.new_val(Ty::I64);
        let fn_ocap = f_fin.new_val(Ty::I64);
        let fn_optr = f_fin.new_val(Ty::Ptr);
        let fn_sysp = f_fin.new_val(Ty::Ptr);
        let fn_c8 = f_fin.new_val(Ty::I64);
        let fn_cz = f_fin.new_val(Ty::I64);
        let fn_np = f_fin.new_val(Ty::Ptr);
        f_fin.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, fn_sret),
            (AbiReg::Gpr(1), Ty::Ptr, fn_self),
            (AbiReg::Gpr(2), Ty::I64, fn_ncap),
        ];
        f_fin.blocks[fn0.index()].insts = vec![
            Inst::Param { dst: fn_sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: fn_self, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: fn_ncap, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: fn_c8, ty: Ty::I64, val: 8 },
            Inst::Const { dst: fn_cz, ty: Ty::I64, val: 0 },
            Inst::Load { dst: fn_ocap, ty: Ty::I64, ptr: fn_self, off: 0 },
            Inst::Load { dst: fn_optr, ty: Ty::Ptr, ptr: fn_self, off: 8 },
            Inst::IntBinImm { dst: fn_sysp, ty: Ty::Ptr, op: IntBinOp::Add, lhs: fn_self, imm: 16 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, fn_sysp),
                    (AbiReg::Gpr(1), Ty::Ptr, fn_optr),
                    (AbiReg::Gpr(2), Ty::I64, fn_ocap),
                    (AbiReg::Gpr(3), Ty::I64, fn_c8),
                    (AbiReg::Gpr(4), Ty::I64, fn_ncap),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, fn_np)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: fn_sret, off: 0, val: fn_cz },
            Inst::Store { ty: Ty::Ptr, ptr: fn_sret, off: 8, val: fn_np },
            Inst::Store { ty: Ty::I64, ptr: fn_sret, off: 16, val: fn_ncap },
        ];
        f_fin.blocks[fn0.index()].term = Terminator::Ret(vec![]);

        // fn 3: `RawVecInner::grow_amortized(&mut self [Gpr0], new_cap [Gpr1])`
        //   Passes `self` in `Gpr(1)` to `finish_grow(local_sret, self, new_cap)`, stores ONLY `[self+0], [self+8]` (`g0_words == 0x03`, NOT word 2 `len`!).
        let mut f_ga = SsaFn::new(3, "grow_amortized".into());
        let ga0 = f_ga.new_block();
        let ga_res = f_ga.new_slot(24, 8, 0);
        f_ga.slots[ga_res.index()].escaped = true;
        let ga_self = f_ga.new_val(Ty::Ptr);
        let ga_ncap = f_ga.new_val(Ty::I64);
        let ga_pres = f_ga.new_val(Ty::Ptr);
        let ga_np = f_ga.new_val(Ty::Ptr);
        f_ga.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ga_self), (AbiReg::Gpr(1), Ty::I64, ga_ncap)];
        f_ga.blocks[ga0.index()].insts = vec![
            Inst::Param { dst: ga_self, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: ga_ncap, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: ga_pres, slot: ga_res, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, ga_pres),
                    (AbiReg::Gpr(1), Ty::Ptr, ga_self),
                    (AbiReg::Gpr(2), Ty::I64, ga_ncap),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: ga_np, ty: Ty::Ptr, slot: ga_res, off: 8 },
            Inst::Store { ty: Ty::I64, ptr: ga_self, off: 0, val: ga_ncap },
            Inst::Store { ty: Ty::Ptr, ptr: ga_self, off: 8, val: ga_np },
        ];
        f_ga.blocks[ga0.index()].term = Terminator::Ret(vec![]);

        // fn 4: `Vec::extend_with(&mut self [Gpr0], n [Gpr1])` — branches to slow path `grow_amortized(self, n)` if `cap < n`, then reloads `self.len` and adds `n`!
        let mut f_ext = SsaFn::new(4, "extend_with".into());
        let e0 = f_ext.new_block();
        let e_slow = f_ext.new_block();
        let e_join = f_ext.new_block();
        let e_self = f_ext.new_val(Ty::Ptr);
        let e_n = f_ext.new_val(Ty::I64);
        let e_cap = f_ext.new_val(Ty::I64);
        let e_l0 = f_ext.new_val(Ty::I64);
        let e_l1 = f_ext.new_val(Ty::I64);
        f_ext.params = vec![(AbiReg::Gpr(0), Ty::Ptr, e_self), (AbiReg::Gpr(1), Ty::I64, e_n)];
        f_ext.blocks[e0.index()].insts = vec![
            Inst::Param { dst: e_self, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: e_n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: e_cap, ty: Ty::I64, ptr: e_self, off: 0 },
        ];
        f_ext.blocks[e0.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: e_cap,
            rhs: e_n,
            then_bb: e_slow,
            else_bb: e_join,
        };
        f_ext.blocks[e_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(3),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, e_self), (AbiReg::Gpr(1), Ty::I64, e_n)],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f_ext.blocks[e_slow.index()].term = Terminator::Jump(e_join);
        f_ext.blocks[e_join.index()].insts = vec![
            Inst::Load { dst: e_l0, ty: Ty::I64, ptr: e_self, off: 16 },
            Inst::IntBin { dst: e_l1, ty: Ty::I64, op: IntBinOp::Add, lhs: e_l0, rhs: e_n },
            Inst::Store { ty: Ty::I64, ptr: e_self, off: 16, val: e_l1 },
        ];
        f_ext.blocks[e_join.index()].term = Terminator::Ret(vec![]);

        // fn 5: `alloc::vec::from_elem(sret [Gpr0], elem [Gpr1], n [Gpr2])` using local `Vec` + `extend_with`!
        let mut f_fe = SsaFn::new(5, "from_elem".into());
        let fe0 = f_fe.new_block();
        let fe_loc = f_fe.new_slot(24, 8, 0);
        f_fe.slots[fe_loc.index()].escaped = true;
        let fe_sret = f_fe.new_val(Ty::Ptr);
        let fe_elem = f_fe.new_val(Ty::I64);
        let fe_n = f_fe.new_val(Ty::I64);
        let fe_cz = f_fe.new_val(Ty::I64);
        let fe_ploc = f_fe.new_val(Ty::Ptr);
        let fe_c = f_fe.new_val(Ty::I64);
        let fe_p = f_fe.new_val(Ty::Ptr);
        let fe_l = f_fe.new_val(Ty::I64);
        f_fe.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, fe_sret),
            (AbiReg::Gpr(1), Ty::I64, fe_elem),
            (AbiReg::Gpr(2), Ty::I64, fe_n),
        ];
        f_fe.blocks[fe0.index()].insts = vec![
            Inst::Param { dst: fe_sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: fe_elem, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: fe_n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: fe_cz, ty: Ty::I64, val: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: fe_loc, off: 0, val: fe_cz },
            Inst::SlotStore { ty: Ty::I64, slot: fe_loc, off: 8, val: fe_cz },
            Inst::SlotStore { ty: Ty::I64, slot: fe_loc, off: 16, val: fe_cz },
            Inst::StackAddr { dst: fe_ploc, slot: fe_loc, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, fe_ploc), (AbiReg::Gpr(1), Ty::I64, fe_n)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: fe_c, ty: Ty::I64, slot: fe_loc, off: 0 },
            Inst::SlotLoad { dst: fe_p, ty: Ty::Ptr, slot: fe_loc, off: 8 },
            Inst::SlotLoad { dst: fe_l, ty: Ty::I64, slot: fe_loc, off: 16 },
            Inst::Store { ty: Ty::I64, ptr: fe_sret, off: 0, val: fe_c },
            Inst::Store { ty: Ty::Ptr, ptr: fe_sret, off: 8, val: fe_p },
            Inst::Store { ty: Ty::I64, ptr: fe_sret, off: 16, val: fe_l },
        ];
        f_fe.blocks[fe0.index()].term = Terminator::Ret(vec![]);

        // fn 6: `Option::or_else(tag: I8 [Gpr0], closure_ptr: Ptr [Gpr1]) -> I8` — `READ_ONLY`, returns `Ty::I8`!
        let mut f_or = SsaFn::new(6, "option_or_else".into());
        let o0 = f_or.new_block();
        let o_tag = f_or.new_val(Ty::I8);
        let o_cl = f_or.new_val(Ty::Ptr);
        let o_psi = f_or.new_val(Ty::Ptr);
        let o_si = f_or.new_val(Ty::I64);
        let o_res = f_or.new_val(Ty::I8);
        f_or.params = vec![(AbiReg::Gpr(0), Ty::I8, o_tag), (AbiReg::Gpr(1), Ty::Ptr, o_cl)];
        f_or.blocks[o0.index()].insts = vec![
            Inst::Param { dst: o_tag, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: o_cl, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: o_psi, ty: Ty::Ptr, ptr: o_cl, off: 8 },
            Inst::Load { dst: o_si, ty: Ty::I64, ptr: o_psi, off: 0 },
            Inst::Trunc { dst: o_res, dst_ty: Ty::I8, src_ty: Ty::I64, src: o_si },
        ];
        f_or.blocks[o0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, o_res)]);

        // fn 7: `ro_ret_ptr(closure_ptr: Ptr [Gpr0]) -> Ptr` — `READ_ONLY` BUT returns `Ty::Ptr` (MUST capture!).
        let mut f_retp = SsaFn::new(7, "ro_ret_ptr".into());
        let rp0 = f_retp.new_block();
        let rp_cl = f_retp.new_val(Ty::Ptr);
        let rp_p = f_retp.new_val(Ty::Ptr);
        f_retp.params = vec![(AbiReg::Gpr(0), Ty::Ptr, rp_cl)];
        f_retp.blocks[rp0.index()].insts = vec![
            Inst::Param { dst: rp_cl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: rp_p, ty: Ty::Ptr, ptr: rp_cl, off: 0 },
        ];
        f_retp.blocks[rp0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, rp_p)]);

        // fn 8: `mem2reg::run`-style caller: `si` at `s0+0x10`, `v1` at `s0+0x60`, `v2` at `s0+0x78`,
        //       closure at `s0+0x128..0x138` copied to `s0+0x140..0x150` passed to `Option::or_else`!
        let mut f_m2r = SsaFn::new(8, "mem2reg_closure_caller".into());
        let c0 = f_m2r.new_block();
        let c_hdr = f_m2r.new_block();
        let c_b1 = f_m2r.new_block();
        let c_b2 = f_m2r.new_block();
        let c_trap = f_m2r.new_block();
        let c_exit = f_m2r.new_block();
        let s0 = f_m2r.new_slot(0x180, 8, 0);
        f_m2r.slots[s0.index()].escaped = true;
        let ns = f_m2r.new_val(Ty::I64);
        let cz = f_m2r.new_val(Ty::I64);
        let pv1 = f_m2r.new_val(Ty::Ptr);
        let pv2 = f_m2r.new_val(Ty::Ptr);
        let psi = f_m2r.new_val(Ty::Ptr);
        let pcl = f_m2r.new_val(Ty::Ptr);
        let iv = f_m2r.new_val(Ty::I64);
        let acc = f_m2r.new_val(Ty::I64);
        let l1 = f_m2r.new_val(Ty::I64);
        let l2 = f_m2r.new_val(Ty::I64);
        let cp0 = f_m2r.new_val(Ty::Ptr);
        let cp1 = f_m2r.new_val(Ty::Ptr);
        let tag0 = f_m2r.new_val(Ty::I8);
        let or_out = f_m2r.new_val(Ty::I8);
        let si_rel = f_m2r.new_val(Ty::I64);
        let or_z = f_m2r.new_val(Ty::I64);
        let next_acc = f_m2r.new_val(Ty::I64);
        let next_iv = f_m2r.new_val(Ty::I64);
        f_m2r.params = vec![(AbiReg::Gpr(0), Ty::I64, ns)];
        f_m2r.blocks[c0.index()].insts = vec![
            Inst::Param { dst: ns, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: cz, ty: Ty::I64, val: 0 },
            Inst::Const { dst: tag0, ty: Ty::I8, val: 0xff },
            Inst::StackAddr { dst: psi, slot: s0, off: 0x10 },
            Inst::StackAddr { dst: pv1, slot: s0, off: 0x60 },
            Inst::StackAddr { dst: pv2, slot: s0, off: 0x78 },
            Inst::StackAddr { dst: pcl, slot: s0, off: 0x140 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(5),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pv1), (AbiReg::Gpr(1), Ty::I64, cz), (AbiReg::Gpr(2), Ty::I64, ns)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(5),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pv2), (AbiReg::Gpr(1), Ty::I64, cz), (AbiReg::Gpr(2), Ty::I64, ns)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_m2r.blocks[c0.index()].term = Terminator::Jump(c_hdr);
        f_m2r.blocks[c_hdr.index()].phis = vec![
            crate::ir::Phi { dst: iv, ty: Ty::I64, args: vec![(c0, cz), (c_b2, next_iv)] },
            crate::ir::Phi { dst: acc, ty: Ty::I64, args: vec![(c0, cz), (c_b2, next_acc)] },
        ];
        f_m2r.blocks[c_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: ns, then_bb: c_b1, else_bb: c_exit };
        f_m2r.blocks[c_b1.index()].insts = vec![
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0x10, val: iv },
            Inst::SlotLoad { dst: l1, ty: Ty::I64, slot: s0, off: 0x70 },
        ];
        f_m2r.blocks[c_b1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: l1, then_bb: c_b2, else_bb: c_trap };
        f_m2r.blocks[c_b2.index()].insts = vec![
            // Build & copy closure `{ &v1, &si }` at `0x128..0x138 -> 0x140..0x150` and call `Option::or_else`!
            Inst::SlotStore { ty: Ty::Ptr, slot: s0, off: 0x128, val: pv1 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s0, off: 0x130, val: psi },
            Inst::SlotLoad { dst: cp0, ty: Ty::Ptr, slot: s0, off: 0x128 },
            Inst::SlotLoad { dst: cp1, ty: Ty::Ptr, slot: s0, off: 0x130 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s0, off: 0x140, val: cp0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s0, off: 0x148, val: cp1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(6),
                args: vec![(AbiReg::Gpr(0), Ty::I8, tag0), (AbiReg::Gpr(1), Ty::Ptr, pcl)],
                rets: vec![(AbiReg::Gpr(0), Ty::I8, or_out)],
                lpad: None,
                lpad_catch: false,
            })),
            // Reload `si` (`0x10`) and `v2.len` (`0x88`) after `Option::or_else`!
            Inst::SlotLoad { dst: si_rel, ty: Ty::I64, slot: s0, off: 0x10 },
            Inst::SlotLoad { dst: l2, ty: Ty::I64, slot: s0, off: 0x88 },
            Inst::ZExt { dst: or_z, src_ty: Ty::I8, dst_ty: Ty::I64, src: or_out },
            Inst::IntBin { dst: next_acc, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: or_z },
            Inst::IntBinImm { dst: next_iv, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f_m2r.blocks[c_b2.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: si_rel, rhs: l2, then_bb: c_hdr, else_bb: c_trap };
        f_m2r.blocks[c_trap.index()].term = Terminator::Trap;
        f_m2r.blocks[c_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let fns = vec![
            Some(f_alloc),
            Some(f_grow_impl),
            Some(f_fin),
            Some(f_ga),
            Some(f_ext),
            Some(f_fe),
            Some(f_or),
            Some(f_retp),
            Some(f_m2r.clone()),
        ];
        let attrs = analyze(&fns, &m);
        assert!(attrs[2].arg_readonly(1), "finish_grow must prove arg_readonly(1)");
        assert_eq!(
            attrs[4].sret_param_effect(),
            Some((SretOp::AddParam, SretCopy { sret_gpr: 0, arg_gpr: 1, off: 16 }, 1u8 << 2)),
            "extend_with must prove AddParam across grow_amortized -> finish_grow -> grow_impl -> alloc_impl!"
        );
        assert_eq!(
            attrs[5].sret_copy(),
            Some(SretCopy { sret_gpr: 0, arg_gpr: 2, off: 16 }),
            "from_elem must prove sret_copy len == n through extend_with!"
        );
        assert_eq!(attrs[5].arg_access_max_bytes(0), Some(24), "from_elem must prove 24B access bound");
        assert!(attrs[6].is_readonly(), "Option::or_else must be READ_ONLY");

        let ptrs_m2r = crate::mem_opt::PtrTable::build(&f_m2r);
        let min_cap = crate::mem_opt::compute_slot_min_cap_off(&f_m2r, &ptrs_m2r, Some(&attrs));
        assert_eq!(
            min_cap[s0.index()],
            u32::MAX,
            "READ_ONLY non-ptr-returning Option::or_else closure must NOT clamp slot_min_cap[s0] to 0x10!"
        );

        let mut opt_f = f_m2r;
        assert!(crate::mem_opt::run_with_attrs(&mut opt_f, Some(&attrs)));
        assert!(crate::gvn::run_with_attrs(&mut opt_f, 3, Some(&attrs)));
        let cfg = crate::OptConfig::for_mode(3);
        let _ = crate::loop_opt::run_with_attrs(&mut opt_f, &cfg, Some(&attrs));
        opt_f.verify().expect("valid SSA");
        assert!(
            !opt_f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "ALL bounds checks on v1[si] & v2[si] across Option::or_else must vanish: {:?}",
            opt_f.blocks
        );

        // Negative soundness test: `READ_ONLY` callee returning `Ty::Ptr` (`fn 7`) MUST clamp `slot_min_cap` to `0x10`!
        let mut f_bad = SsaFn::new(0, "ro_ret_ptr_capture".into());
        let b0 = f_bad.new_block();
        let sb = f_bad.new_slot(0x80, 8, 0);
        f_bad.slots[sb.index()].escaped = true;
        let b_psi = f_bad.new_val(Ty::Ptr);
        let b_pcl = f_bad.new_val(Ty::Ptr);
        let b_ret = f_bad.new_val(Ty::Ptr);
        f_bad.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: b_psi, slot: sb, off: 0x10 },
            Inst::StackAddr { dst: b_pcl, slot: sb, off: 0x40 },
            Inst::SlotStore { ty: Ty::Ptr, slot: sb, off: 0x40, val: b_psi },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(7),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, b_pcl)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, b_ret)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_bad.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, b_ret)]);
        let ptrs_bad = crate::mem_opt::PtrTable::build(&f_bad);
        let bad_cap = crate::mem_opt::compute_slot_min_cap_off(&f_bad, &ptrs_bad, Some(&attrs));
        assert_eq!(bad_cap[sb.index()], 0x10, "READ_ONLY callee returning Ty::Ptr MUST clamp slot_min_cap to 0x10!");

        // Regression (`#2143` `prepare_over_slices_par` pattern):
        // (a) 3-hop `SlotCopy` chain (`0x100 -> 0x120 -> 0x140 -> 0x160`) of `Bitcast(I64, StackAddr(s, 0x40))`
        //     passed to non-readonly `Ext(3)` MUST disqualify & clamp `min_cap` to `0x40`;
        // (b) That lowered `min_cap = 0x40` MUST cascade to disqualify sibling candidate stored at `0x80`
        //     (`>= 0x40`) pointing to `0x10` (even though its direct reader is `READ_ONLY` `Option::or_else`!),
        //     clamping `min_cap` all the way down to `0x10`!
        let mut f_par = SsaFn::new(0, "prepare_over_slices_par_reg".into());
        let p0 = f_par.new_block();
        let sp = f_par.new_slot(0x200, 8, 0);
        f_par.slots[sp.index()].escaped = true;
        let p_low = f_par.new_val(Ty::Ptr);
        let p_part = f_par.new_val(Ty::Ptr);
        let p_part_i64 = f_par.new_val(Ty::I64);
        let p_cl_ro = f_par.new_val(Ty::Ptr);
        let p_cl_mut = f_par.new_val(Ty::Ptr);
        let p_tag = f_par.new_val(Ty::I8);
        let p_ro_out = f_par.new_val(Ty::I8);
        f_par.blocks[p0.index()].insts = vec![
            Inst::Const { dst: p_tag, ty: Ty::I8, val: 0xff },
            Inst::StackAddr { dst: p_low, slot: sp, off: 0x10 },
            Inst::StackAddr { dst: p_part, slot: sp, off: 0x40 },
            Inst::Bitcast { dst: p_part_i64, dst_ty: Ty::I64, src: p_part },
            // Sibling RO closure stored at `0x80` (`>= 0x40`), pointing to `0x10`!
            Inst::SlotStore { ty: Ty::Ptr, slot: sp, off: 0x80, val: p_low },
            Inst::StackAddr { dst: p_cl_ro, slot: sp, off: 0x80 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(6),
                args: vec![(AbiReg::Gpr(0), Ty::I8, p_tag), (AbiReg::Gpr(1), Ty::Ptr, p_cl_ro)],
                rets: vec![(AbiReg::Gpr(0), Ty::I8, p_ro_out)],
                lpad: None,
                lpad_catch: false,
            })),
            // 3-hop `SlotCopy` chain carrying `p_part_i64` (`0x40`) to mutating `Ext(3)`!
            Inst::SlotStore { ty: Ty::I64, slot: sp, off: 0x100, val: p_part_i64 },
            Inst::SlotCopy { dst_slot: sp, dst_off: 0x120, src_slot: sp, src_off: 0x100, len: 16 },
            Inst::SlotCopy { dst_slot: sp, dst_off: 0x140, src_slot: sp, src_off: 0x120, len: 16 },
            Inst::SlotCopy { dst_slot: sp, dst_off: 0x160, src_slot: sp, src_off: 0x140, len: 16 },
            Inst::StackAddr { dst: p_cl_mut, slot: sp, off: 0x160 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_cl_mut)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_par.blocks[p0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, p_ro_out)]);
        let ptrs_par = crate::mem_opt::PtrTable::build(&f_par);
        let par_cap = crate::mem_opt::compute_slot_min_cap_off(&f_par, &ptrs_par, Some(&attrs));
        assert_eq!(
            par_cap[sp.index()],
            0x10,
            "3-hop SlotCopy escape (0x40) MUST cascade through sibling closure at 0x80 to clamp min_cap to 0x10!"
        );

        // Regression (`#2145` DSE vs READ_ONLY closure indirect read):
        // `s_val` is initialized by `SlotStore(s_val, 0, 42)` and its address is stored into a SEPARATE closure
        // slot `s_cl` passed to `READ_ONLY` `Option::or_else`. `dead_store_elim` MUST NOT delete `SlotStore(s_val)`!
        let mut f_dse = SsaFn::new(0, "ro_closure_dse_preserve".into());
        let d0 = f_dse.new_block();
        let d1 = f_dse.new_block();
        let s_val = f_dse.new_slot(8, 8, 0);
        let s_cl = f_dse.new_slot(16, 8, 8);
        f_dse.slots[s_val.index()].escaped = true;
        f_dse.slots[s_cl.index()].escaped = true;
        let d_c42 = f_dse.new_val(Ty::I64);
        let d_tag = f_dse.new_val(Ty::I8);
        let d_pval = f_dse.new_val(Ty::Ptr);
        let d_pcl = f_dse.new_val(Ty::Ptr);
        let d_out = f_dse.new_val(Ty::I8);
        f_dse.blocks[d0.index()].insts = vec![
            Inst::Const { dst: d_c42, ty: Ty::I64, val: 42 },
            Inst::Const { dst: d_tag, ty: Ty::I8, val: 0xff },
            Inst::SlotStore { ty: Ty::I64, slot: s_val, off: 0, val: d_c42 },
            Inst::StackAddr { dst: d_pval, slot: s_val, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s_cl, off: 8, val: d_pval },
            Inst::StackAddr { dst: d_pcl, slot: s_cl, off: 0 },
        ];
        f_dse.blocks[d0.index()].term = Terminator::Jump(d1);
        f_dse.blocks[d1.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(6),
            args: vec![(AbiReg::Gpr(0), Ty::I8, d_tag), (AbiReg::Gpr(1), Ty::Ptr, d_pcl)],
            rets: vec![(AbiReg::Gpr(0), Ty::I8, d_out)],
            lpad: None,
            lpad_catch: false,
        }))];
        f_dse.blocks[d1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, d_out)]);
        let ptrs_dse = crate::mem_opt::PtrTable::build(&f_dse);
        let strict_uncap = crate::mem_opt::compute_uncaptured_slots(&f_dse, &ptrs_dse, Some(&attrs));
        assert!(
            !strict_uncap[s_val.index()],
            "strict compute_uncaptured_slots for DSE MUST treat closure-stored s_val as captured!"
        );
        let _ = crate::mem_opt::run_with_attrs(&mut f_dse, Some(&attrs));
        assert!(
            f_dse.blocks[d0.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::SlotStore { slot, off: 0, .. } if slot == s_val)),
            "DSE MUST NOT delete live SlotStore(s_val, 0, 42) read indirectly through READ_ONLY closure s_cl: {:?}",
            f_dse.blocks
        );
    }

    #[test]
    fn wave89_attrs_infers_writes_g0_g8_only_and_rejects_non_g0_writes() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 4, blocks: 16 }).unwrap();
        // f0(g0): writes ONLY [g0+0] = 0, [g0+8] = 0 -> WRITES_G0_G8_ONLY == true
        let mut f0 = SsaFn::new(0, "vec_init".into());
        let b0 = f0.new_block();
        let g0 = f0.new_val(Ty::Ptr);
        let z0 = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::Ptr, g0)];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: g0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Store { ty: Ty::I64, ptr: g0, off: 0, val: z0 },
            Inst::Store { ty: Ty::I64, ptr: g0, off: 8, val: z0 },
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);

        // f1(g0, g1): writes [g1+0] = 1 -> WRITES_G0_G8_ONLY == false
        let mut f1 = SsaFn::new(1, "writes_g1".into());
        let b1 = f1.new_block();
        let p0 = f1.new_val(Ty::Ptr);
        let p1 = f1.new_val(Ty::Ptr);
        let c1 = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p0), (AbiReg::Gpr(1), Ty::Ptr, p1)];
        f1.blocks[b1.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Store { ty: Ty::I64, ptr: p1, off: 0, val: c1 },
        ];
        f1.blocks[b1.index()].term = Terminator::Ret(vec![]);

        // f2(g0): loads buf = [g0+0], writes [buf+0] = 1 (like Vec::push) -> WRITES_G0_G8_ONLY == false
        let mut f2 = SsaFn::new(2, "writes_loaded_buf".into());
        let b2 = f2.new_block();
        let q0 = f2.new_val(Ty::Ptr);
        let buf = f2.new_val(Ty::Ptr);
        let c2 = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, q0)];
        f2.blocks[b2.index()].insts = vec![
            Inst::Param { dst: q0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c2, ty: Ty::I64, val: 1 },
            Inst::Load { dst: buf, ty: Ty::Ptr, ptr: q0, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: buf, off: 0, val: c2 },
        ];
        f2.blocks[b2.index()].term = Terminator::Ret(vec![]);

        // f3(g0): read-only -> is_readonly() == true, writes_g0_g8_only() == false
        let mut f3 = SsaFn::new(3, "readonly_fn".into());
        let b3 = f3.new_block();
        let r0 = f3.new_val(Ty::Ptr);
        let v3 = f3.new_val(Ty::I64);
        f3.params = vec![(AbiReg::Gpr(0), Ty::Ptr, r0)];
        f3.blocks[b3.index()].insts = vec![
            Inst::Param { dst: r0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: v3, ty: Ty::I64, ptr: r0, off: 0 },
        ];
        f3.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v3)]);

        let attrs = analyze(&[Some(f0), Some(f1), Some(f2), Some(f3)], &m);
        assert!(attrs[0].writes_g0_g8_only(), "vec_init must infer WRITES_G0_G8_ONLY");
        assert_eq!(attrs[0].arg_write_max_bytes(0), Some(16));
        assert!(!attrs[1].writes_g0_g8_only(), "writes_g1 must NOT infer WRITES_G0_G8_ONLY");
        assert!(!attrs[2].writes_g0_g8_only(), "writes_loaded_buf (Vec::push) must NOT infer WRITES_G0_G8_ONLY");
        assert!(attrs[3].is_readonly() && !attrs[3].writes_g0_g8_only());
    }

    #[test]
    fn wave97_c1_free_dealloc_realloc_wrappers_never_infer_writes_g0_g8_only() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 4, blocks: 16 }).unwrap();
        m.imports = vec!["_free".into(), "_realloc".into()];

        // f0 (`Box::drop`): loads heap ptr `p = *g0` and calls `_free(p)`.
        let mut f0 = SsaFn::new(0, "box_drop".into());
        let b0 = f0.new_block();
        let g0 = f0.new_val(Ty::Ptr);
        let hp = f0.new_val(Ty::Ptr);
        f0.params = vec![(AbiReg::Gpr(0), Ty::Ptr, g0)];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: g0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: hp, ty: Ty::Ptr, ptr: g0, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, hp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);

        // f1 (transitive wrapper calling `Box::drop(g0)`).
        let mut f1 = SsaFn::new(1, "drop_wrapper".into());
        let b1 = f1.new_block();
        let w0 = f1.new_val(Ty::Ptr);
        f1.params = vec![(AbiReg::Gpr(0), Ty::Ptr, w0)];
        f1.blocks[b1.index()].insts = vec![
            Inst::Param { dst: w0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, w0)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f1.blocks[b1.index()].term = Terminator::Ret(vec![]);

        // f2 (`realloc` wrapper): loads `p = *g0`, calls `_realloc(p, 128)`, stores new ptr to `*g0`.
        let mut f2 = SsaFn::new(2, "realloc_wrapper".into());
        let b2 = f2.new_block();
        let r0 = f2.new_val(Ty::Ptr);
        let oldp = f2.new_val(Ty::Ptr);
        let sz = f2.new_val(Ty::I64);
        let newp = f2.new_val(Ty::Ptr);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, r0)];
        f2.blocks[b2.index()].insts = vec![
            Inst::Param { dst: r0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: oldp, ty: Ty::Ptr, ptr: r0, off: 0 },
            Inst::Const { dst: sz, ty: Ty::I64, val: 128 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, oldp), (AbiReg::Gpr(1), Ty::I64, sz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, newp)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::Ptr, ptr: r0, off: 0, val: newp },
        ];
        f2.blocks[b2.index()].term = Terminator::Ret(vec![]);

        let attrs = analyze(&[Some(f0), Some(f1), Some(f2)], &m);
        assert!(!attrs[0].writes_g0_g8_only(), "Box::drop calling _free MUST NOT infer WRITES_G0_G8_ONLY!");
        assert_eq!(attrs[0].arg_write_max_bytes(0), Some(0), "Box::drop still writes 0 direct bytes of g0 slot");
        assert!(!attrs[1].writes_g0_g8_only(), "transitive wrapper of Box::drop MUST NOT infer WRITES_G0_G8_ONLY!");
        assert_eq!(attrs[1].arg_write_max_bytes(0), Some(0));
        assert!(!attrs[2].writes_g0_g8_only(), "realloc wrapper MUST NOT infer WRITES_G0_G8_ONLY!");
    }

    #[test]
    fn wave107_multi_param_gpr1_gpr2_access_and_write_bounds() {
        // Models `&self` (`Gpr(1)`) + `&key` (`Gpr(2)`) + `sret` (`Gpr(0)`) method:
        // - `f0(sret: Gpr(0), self: Gpr(1), key: Gpr(2))`: reads `[self + 0..16)`, reads `[key + 0..8)`,
        //   writes `[sret + 0..8)`, writes `[self + 8..16)`.
        // - `f1(a: Gpr(1), b: Gpr(2))` forwards `b` into `f0`'s `Gpr(1)` at `+8` (testing cross-register propagation!).
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 2, blocks: 4 }).unwrap();
        m.n_funcs = 2;

        let mut f0 = SsaFn::new(0, "sret_method".into());
        let b0 = f0.new_block();
        let p0 = f0.new_val(Ty::Ptr);
        let p1 = f0.new_val(Ty::Ptr);
        let p2 = f0.new_val(Ty::Ptr);
        let v1 = f0.new_val(Ty::I64);
        let v2 = f0.new_val(Ty::I64);
        let sum = f0.new_val(Ty::I64);
        f0.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p0),
            (AbiReg::Gpr(1), Ty::Ptr, p1),
            (AbiReg::Gpr(2), Ty::Ptr, p2),
        ];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p2, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Load { dst: v1, ty: Ty::I64, ptr: p1, off: 0 },
            Inst::Load { dst: v2, ty: Ty::I64, ptr: p2, off: 0 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 },
            Inst::Store { ty: Ty::I64, ptr: p0, off: 0, val: sum },
            Inst::Store { ty: Ty::I64, ptr: p1, off: 8, val: sum },
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);

        let mut f1 = SsaFn::new(1, "forwarder".into());
        let b1 = f1.new_block();
        let s_loc = f1.new_slot(8, 8, 0);
        let q1 = f1.new_val(Ty::Ptr);
        let q2 = f1.new_val(Ty::Ptr);
        let loc_p = f1.new_val(Ty::Ptr);
        let q2_off = f1.new_val(Ty::Ptr);
        f1.params = vec![(AbiReg::Gpr(1), Ty::Ptr, q1), (AbiReg::Gpr(2), Ty::Ptr, q2)];
        f1.blocks[b1.index()].insts = vec![
            Inst::Param { dst: q1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: q2, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::StackAddr { dst: loc_p, slot: s_loc, off: 0 },
            Inst::IntBinImm { dst: q2_off, ty: Ty::Ptr, op: IntBinOp::Add, lhs: q2, imm: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, loc_p),
                    (AbiReg::Gpr(1), Ty::Ptr, q2_off),
                    (AbiReg::Gpr(2), Ty::Ptr, q1),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f1.blocks[b1.index()].term = Terminator::Ret(vec![]);

        let attrs = analyze(&[Some(f0), Some(f1)], &m);
        assert_eq!(attrs[0].arg_write_max_bytes(0), Some(8));
        assert_eq!(attrs[0].arg_write_max_bytes(1), Some(16));
        assert_eq!(attrs[0].arg_write_max_bytes(2), Some(0));
        assert_eq!(attrs[0].arg_access_max_bytes(0), Some(8));
        assert_eq!(attrs[0].arg_access_max_bytes(1), Some(16));
        assert_eq!(attrs[0].arg_access_max_bytes(2), Some(8));
        // Transitive cross-register propagation in `f1`:
        // - `q1` (`Gpr(1)`) passed to `f0`'s `Gpr(2)` -> 0B write, 8B access!
        // - `q2 + 8` (`Gpr(2)`) passed to `f0`'s `Gpr(1)` -> 8 + 16 = 24B write & 24B access!
        assert_eq!(attrs[1].arg_write_max_bytes(1), Some(0));
        assert_eq!(attrs[1].arg_access_max_bytes(1), Some(8));
        assert_eq!(attrs[1].arg_write_max_bytes(2), Some(24));
        assert_eq!(attrs[1].arg_access_max_bytes(2), Some(24));
    }

    /// Wave 124 (`#3036` §1): SCC fixed-point `FnAttrs::RET_NONNULL` inference & end-to-end `gvn`/`sccp`
    /// null-check elimination (`Box::new`-style OOM guard + deref + wrapper + negative nullable guard)!
    #[test]
    fn wave124_ret_nonnull_scc_inference_and_sccp_gvn_null_check_elimination() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 5, blocks: 8 }).unwrap();
        m.n_funcs = 5;
        m.imports = vec!["_malloc".into()];

        // f0: `box_alloc(sz)` — calls `_malloc`, checks `p == 0 -> Trap`, returns `p` -> MUST infer `RET_NONNULL`!
        let mut f0 = SsaFn::new(0, "box_alloc".into());
        {
            let b0 = f0.new_block();
            let b_oom = f0.new_block();
            let b_ok = f0.new_block();
            let sz = f0.new_val(Ty::I64);
            let p = f0.new_val(Ty::Ptr);
            f0.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
            f0.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f0.blocks[b0.index()].term =
                Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: p, imm: 0, then_bb: b_oom, else_bb: b_ok };
            f0.blocks[b_oom.index()].term = Terminator::Trap;
            f0.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
        }

        // f1: `deref_and_return(p)` — derefs `*p` (`Load(p, 0)`) then returns `p` -> MUST infer `RET_NONNULL`!
        let mut f1 = SsaFn::new(1, "deref_and_return".into());
        {
            let b0 = f1.new_block();
            let p = f1.new_val(Ty::Ptr);
            let v = f1.new_val(Ty::I64);
            f1.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
            f1.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Load { dst: v, ty: Ty::I64, ptr: p, off: 0 },
            ];
            f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
        }

        // f2: `nullable_alloc(sz)` — returns raw `_malloc(sz)` WITHOUT null check -> MUST NOT infer `RET_NONNULL`!
        let mut f2 = SsaFn::new(2, "nullable_alloc".into());
        {
            let b0 = f2.new_block();
            let sz = f2.new_val(Ty::I64);
            let p = f2.new_val(Ty::Ptr);
            f2.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
            f2.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f2.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
        }

        // f3: `wrapper(sz)` — calls `box_alloc(sz)` -> transitive SCC `RET_NONNULL`!
        let mut f3 = SsaFn::new(3, "wrapper".into());
        {
            let b0 = f3.new_block();
            let sz = f3.new_val(Ty::I64);
            let p = f3.new_val(Ty::Ptr);
            f3.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
            f3.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f3.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
        }

        // f4: caller calls `wrapper(sz)` and redundantly checks `if p == 0 { Trap } else { return *p }`
        let mut f4 = SsaFn::new(4, "caller".into());
        {
            let b0 = f4.new_block();
            let b_null = f4.new_block();
            let b_ok = f4.new_block();
            let sz = f4.new_val(Ty::I64);
            let p = f4.new_val(Ty::Ptr);
            let v = f4.new_val(Ty::I64);
            f4.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
            f4.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f4.blocks[b0.index()].term =
                Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: p, imm: 0, then_bb: b_null, else_bb: b_ok };
            f4.blocks[b_null.index()].term = Terminator::Trap;
            f4.blocks[b_ok.index()].insts = vec![Inst::Load { dst: v, ty: Ty::I64, ptr: p, off: 0 }];
            f4.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
        }

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4)];
        let (attrs, _, _) = analyze_and_prune_tracking_opts(&mut fns, &m, true);
        assert!(attrs[0].returns_nonnull(), "OOM-guarded box_alloc must infer RET_NONNULL");
        assert!(attrs[1].returns_nonnull(), "deref_and_return must infer RET_NONNULL");
        assert!(!attrs[2].returns_nonnull(), "raw nullable_alloc must NOT infer RET_NONNULL");
        assert!(attrs[3].returns_nonnull(), "wrapper calling RET_NONNULL callee must infer RET_NONNULL");

        let caller = fns[4].as_mut().unwrap();
        crate::gvn::run_with_attrs(caller, 2, Some(&attrs));
        crate::sccp::run(caller);
        caller.verify().unwrap();
        assert!(
            !caller.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "RET_NONNULL call return must eliminate redundant null-check Trap:\n{}",
            crate::dump::text(caller)
        );
    }

    /// Wave 127 (`FTLC #6` / `#3138`):
    /// 1. `Terminator::Trap` / `Terminator::Unreachable` preserve `FnAttrs::NO_UNWIND` (while clearing `PURE`),
    ///    unlocking cascading `NO_UNWIND` across callers!
    /// 2. `prune_nounwind_lpads_fn_with_ext` strips dead `lpad: Some(lp)` on `NO_UNWIND` `CallTarget::Ext`
    ///    (`_free`, `_malloc`, `___rdl_dealloc`, `_memcpy`, etc.) and removes dead cleanup pads!
    #[test]
    fn wave127_nounwind_trap_and_ext_call_lpad_pruning() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 2, blocks: 8 }).unwrap();
        m.n_funcs = 2;
        let imp_free = m.import("_free").0;
        let imp_rdl = m.import("___rdl_dealloc").0;
        let imp_resume = m.import("_Unwind_Resume").0;

        // f0: checks `x == 0 -> Trap`, else returns `x` -> MUST infer `NO_UNWIND` (and `!PURE`)!
        let mut f0 = SsaFn::new(0, "_w127_trapping_leaf".into());
        {
            let b0 = f0.new_block();
            let b_trap = f0.new_block();
            let b_ok = f0.new_block();
            let x = f0.new_val(Ty::I64);
            f0.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f0.blocks[b0.index()].insts = vec![Inst::Param { dst: x, reg: AbiReg::Gpr(0), ty: Ty::I64 }];
            f0.blocks[b0.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 0, then_bb: b_trap, else_bb: b_ok };
            f0.blocks[b_trap.index()].term = Terminator::Trap;
            f0.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x)]);
        }

        // f1: calls f0 (with lpad), `_free` (with lpad), and `___rdl_dealloc` (with lpad) -> ALL 3 dead lpads MUST vanish!
        let mut f1 = SsaFn::new(1, "_w127_caller_with_ext_lpads".into());
        {
            let b0 = f1.new_block();
            let b1 = f1.new_block();
            let b2 = f1.new_block();
            let b3 = f1.new_block();
            let b_lp = f1.new_block();
            let p = f1.new_val(Ty::Ptr);
            let x = f1.new_val(Ty::I64);
            let y = f1.new_val(Ty::I64);
            let c8 = f1.new_val(Ty::I64);
            f1.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            f1.params.push((AbiReg::Gpr(1), Ty::I64, x));
            f1.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
                Inst::Param { dst: x, reg: AbiReg::Gpr(1), ty: Ty::I64 },
                Inst::Const { dst: c8, ty: Ty::I64, val: 8 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, y)],
                    lpad: Some(b_lp),
                    lpad_catch: false,
                })),
            ];
            f1.blocks[b0.index()].term = Terminator::Jump(b1);
            f1.blocks[b1.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: vec![],
                lpad: Some(b_lp),
                lpad_catch: false,
            }))];
            f1.blocks[b1.index()].term = Terminator::Jump(b2);
            f1.blocks[b2.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_rdl),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, c8), (AbiReg::Gpr(2), Ty::I64, c8)],
                rets: vec![],
                lpad: Some(b_lp),
                lpad_catch: false,
            }))];
            f1.blocks[b2.index()].term = Terminator::Jump(b3);
            f1.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, y)]);
            f1.blocks[b_lp.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_resume),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            }))];
            f1.blocks[b_lp.index()].term = Terminator::Trap;
        }

        let mut fns = vec![Some(f0), Some(f1)];
        let (attrs, pruned, _) = analyze_and_prune_tracking_opts(&mut fns, &m, false);
        assert!(attrs[0].is_nounwind(), "trapping leaf must infer NO_UNWIND");
        assert!(!attrs[0].is_pure(), "trapping leaf must NOT infer PURE");
        assert_eq!(pruned, 3, "all 3 dead lpads (Direct f0 + Ext _free + Ext ___rdl_dealloc) must be pruned");
        assert!(attrs[1].is_nounwind(), "f1 must cascade to NO_UNWIND once all 3 dead lpads vanish");
        let f1_opt = fns[1].as_ref().unwrap();
        f1_opt.verify().unwrap();
        assert_eq!(f1_opt.blocks.len(), 1, "f1 must collapse to 1 clean block with 0 lpads");
    }

    /// Wave 123 P0 (`fluent-uri-0.4.1` `uri_to_iri`, `#3461`):
    /// Storing an entry param pointer (`Gpr(2)`) into an UNESCAPED slot (`s_tmp`), then `SlotCopy`ing
    /// `s_tmp -> s_esc` (escaped, whose `StackAddr` is passed to a callee like `FlattenCompat::next`)
    /// MUST clear `no_capture` / `arg_readonly` / `arg_access_max_bytes` on `Gpr(2)` (both 1-hop and
    /// 2-hop `s_tmp -> s_mid -> s_esc`, and even if `s_esc.escaped` was stale `false` with `StackAddr`),
    /// so caller DSE (`mem_opt::run_with_attrs`) NEVER deletes the caller's initializing `SlotStore`!
    /// Also verifies `RET_FRESH` (`local_ret_fresh_noalias`) is cleared when a fresh `_malloc` pointer
    /// escapes via `SlotStore(!escaped) -> SlotCopy(escaped) -> StackAddr -> Call`.
    #[test]
    fn wave123_slotcopy_into_escaped_slot_captures_param_and_fresh_alloc() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 5, blocks: 8 }).unwrap();
        m.n_funcs = 5;
        let imp_iter_next = m.import("_fluent_iter_next").0;
        let imp_malloc = m.import("_malloc").0;

        // f0 (1-hop `SlotStore(s_tmp, v2) -> SlotCopy(s_esc, s_tmp) -> call ext(&s_esc)` — exact `remove_dot_segments$spec6717` shape!):
        let mut f0 = SsaFn::new(0, "_w123_slotcopy_1hop".into());
        {
            let b0 = f0.new_block();
            let s_tmp = f0.new_slot(16, 8, 0);
            let s_esc = f0.new_slot(16, 8, 16);
            f0.slots[s_esc.index()].escaped = true;
            let v0 = f0.new_val(Ty::Ptr);
            let v2 = f0.new_val(Ty::I64);
            let v_sa = f0.new_val(Ty::Ptr);
            let v_out = f0.new_val(Ty::I64);
            f0.params = vec![(AbiReg::Gpr(0), Ty::Ptr, v0), (AbiReg::Gpr(2), Ty::I64, v2)];
            f0.blocks[b0.index()].insts = vec![
                Inst::Param { dst: v0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: v2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::SlotStore { ty: Ty::I64, slot: s_tmp, off: 0, val: v2 },
                Inst::SlotCopy { dst_slot: s_esc, dst_off: 0, src_slot: s_tmp, src_off: 0, len: 16 },
                Inst::StackAddr { dst: v_sa, slot: s_esc, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_iter_next),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, v_sa)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, v_out)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_out)]);
        }

        // f1 (2-hop `s_tmp -> s_mid -> s_esc` with stale `s_esc.escaped == false` but live `StackAddr(s_esc)`!):
        let mut f1 = SsaFn::new(1, "_w123_slotcopy_2hop_stale_esc".into());
        {
            let b0 = f1.new_block();
            let s_tmp = f1.new_slot(16, 8, 0);
            let s_mid = f1.new_slot(16, 8, 16);
            let s_esc = f1.new_slot(16, 8, 32);
            // Deliberately leave `s_esc.escaped = false` to test `StackAddr`-backed `slot_esc` defense-in-depth!
            let v2 = f1.new_val(Ty::Ptr);
            let v_sa = f1.new_val(Ty::Ptr);
            let v_out = f1.new_val(Ty::I64);
            f1.params = vec![(AbiReg::Gpr(2), Ty::Ptr, v2)];
            f1.blocks[b0.index()].insts = vec![
                Inst::Param { dst: v2, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
                Inst::SlotStore { ty: Ty::Ptr, slot: s_tmp, off: 0, val: v2 },
                Inst::SlotCopy { dst_slot: s_mid, dst_off: 0, src_slot: s_tmp, src_off: 0, len: 16 },
                Inst::SlotCopy { dst_slot: s_esc, dst_off: 0, src_slot: s_mid, src_off: 0, len: 16 },
                Inst::StackAddr { dst: v_sa, slot: s_esc, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_iter_next),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, v_sa)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, v_out)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_out)]);
        }

        // f2 (caller like `fluent_uri::normalize::normalize`: initializes `s_slice = [buf_ptr, buf_len]`
        // and passes `&s_slice` in `Gpr(2)` to `f0` — `mem_opt` DSE MUST NOT delete `SlotStore(s_slice)`!):
        let mut f2 = SsaFn::new(2, "_w123_normalize_caller".into());
        {
            let b0 = f2.new_block();
            let s_slice = f2.new_slot(16, 8, 0);
            f2.slots[s_slice.index()].escaped = true;
            let p_buf = f2.new_val(Ty::Ptr);
            let c_ptr = f2.new_val(Ty::I64);
            let c_len = f2.new_val(Ty::I64);
            let p_slice = f2.new_val(Ty::Ptr);
            let p_slice_i64 = f2.new_val(Ty::I64);
            let ret = f2.new_val(Ty::I64);
            f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_buf), (AbiReg::Gpr(1), Ty::I64, c_ptr)];
            f2.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_buf, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: c_ptr, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c_len, ty: Ty::I64, val: 16 },
                Inst::SlotStore { ty: Ty::I64, slot: s_slice, off: 0, val: c_ptr },
                Inst::SlotStore { ty: Ty::I64, slot: s_slice, off: 8, val: c_len },
                Inst::StackAddr { dst: p_slice, slot: s_slice, off: 0 },
                Inst::Bitcast { dst: p_slice_i64, dst_ty: Ty::I64, src: p_slice },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_buf), (AbiReg::Gpr(2), Ty::I64, p_slice_i64)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, ret)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f2.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        }

        // f3 (`local_ret_fresh_noalias` escape via `SlotStore(!escaped) -> SlotCopy(escaped) -> Call`):
        // Returns fresh `_malloc` ptr, but leaks a copy of it into an escaped slot passed to an ext call!
        let mut f3 = SsaFn::new(3, "_w123_fresh_escapes_via_slotcopy".into());
        {
            let b0 = f3.new_block();
            let s_tmp = f3.new_slot(8, 8, 0);
            let s_esc = f3.new_slot(8, 8, 8);
            f3.slots[s_esc.index()].escaped = true;
            let sz = f3.new_val(Ty::I64);
            let ptr = f3.new_val(Ty::Ptr);
            let sa = f3.new_val(Ty::Ptr);
            let ignored = f3.new_val(Ty::I64);
            f3.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
            f3.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_malloc),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::SlotStore { ty: Ty::Ptr, slot: s_tmp, off: 0, val: ptr },
                Inst::SlotCopy { dst_slot: s_esc, dst_off: 0, src_slot: s_tmp, src_off: 0, len: 8 },
                Inst::StackAddr { dst: sa, slot: s_esc, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_iter_next),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, sa)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, ignored)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f3.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)]);
        }

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), None];
        let (attrs, _, _) = analyze_and_prune_tracking_opts(&mut fns, &m, true);

        assert!(attrs[0].arg_no_capture(0), "untouched Gpr(0) proves full alias analysis ran");
        assert!(!attrs[0].arg_no_capture(2), "1-hop SlotCopy into escaped slot MUST clear no_capture on Gpr(2)");
        assert!(!attrs[0].arg_readonly(2), "1-hop SlotCopy into escaped slot MUST clear arg_readonly on Gpr(2)");
        assert_eq!(
            attrs[0].arg_access_max_bytes(2),
            None,
            "1-hop SlotCopy into escaped slot MUST leave arg_access_max_bytes(2) unbounded (None), not Some(0)!"
        );

        assert!(
            !attrs[1].arg_no_capture(2),
            "2-hop SlotCopy into StackAddr-escaped slot MUST clear no_capture on Gpr(2)"
        );
        assert_eq!(attrs[1].arg_access_max_bytes(2), None);

        assert!(
            !attrs[3].returns_fresh_alloc(),
            "fresh _malloc ptr copied via SlotStore->SlotCopy(escaped)->Call MUST NOT infer RET_FRESH!"
        );

        let caller = fns[2].as_mut().unwrap();
        let _ = crate::mem_opt::run_with_attrs(caller, Some(&attrs));
        caller.verify().unwrap();
        let kept_0 = caller.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotStore { off: 0, .. }));
        let kept_8 = caller.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotStore { off: 8, .. }));
        assert!(
            kept_0 && kept_8,
            "DSE MUST preserve caller's &[&buf] SlotStores (off 0 & 8) before calling f0:\n{}",
            crate::dump::text(caller)
        );
    }

    /// Wave 124:
    /// 1. `classify_ext_import` classifies `concorde_slab_{alloc,alloc_zeroed,dealloc}` + `rdl_dealloc` + `memrchr`
    ///    with `NO_UNWIND` + `no_capture`, pruning dead lpads on slab-allocated callsites!
    /// 2. Pure bitwise/shift/cast ops (`TaggedPtr` `(p & !7)` untagging, `(p & 7) == 0` alignment checks) preserve
    ///    `no_capture` + `arg_readonly` when the derived pointer is only inspected/read, while keeping `arg_access_max_bytes`
    ///    unbounded (`None`) and soundly clearing `no_capture` if the derived pointer is returned or stored!
    #[test]
    fn wave124_slab_ext_nounwind_and_tagged_ptr_bitwise_nocapture() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 4, blocks: 8 }).unwrap();
        m.n_funcs = 4;
        let imp_slab_alloc = m.import("_concorde_slab_alloc").0;
        let imp_slab_dealloc = m.import("_concorde_slab_dealloc").0;
        let imp_resume = m.import("_Unwind_Resume").0;

        // f0: calls `_concorde_slab_alloc` & `_concorde_slab_dealloc` with dead lpads -> BOTH lpads pruned, NO_UNWIND!
        let mut f0 = SsaFn::new(0, "_w124_slab_lpad_prune".into());
        {
            let b0 = f0.new_block();
            let b1 = f0.new_block();
            let b2 = f0.new_block();
            let b_lp = f0.new_block();
            let p = f0.new_val(Ty::Ptr);
            let sz = f0.new_val(Ty::I64);
            let al = f0.new_val(Ty::I64);
            let q = f0.new_val(Ty::Ptr);
            f0.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, sz)];
            f0.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: al, ty: Ty::I64, val: 8 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_slab_alloc),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, sz), (AbiReg::Gpr(1), Ty::I64, al)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, q)],
                    lpad: Some(b_lp),
                    lpad_catch: false,
                })),
            ];
            f0.blocks[b0.index()].term = Terminator::Jump(b1);
            f0.blocks[b1.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_slab_dealloc),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, sz), (AbiReg::Gpr(2), Ty::I64, al)],
                rets: vec![],
                lpad: Some(b_lp),
                lpad_catch: false,
            }))];
            f0.blocks[b1.index()].term = Terminator::Jump(b2);
            f0.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, q)]);
            f0.blocks[b_lp.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_resume),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            }))];
            f0.blocks[b_lp.index()].term = Terminator::Trap;
        }

        // f1 (`TaggedPtr` read-only untag `(p & !7)` -> `Load`): preserves `no_capture(0)` + `arg_readonly(0)`,
        // keeps `arg_access_max_bytes(0) == None`!
        let mut f1 = SsaFn::new(1, "_w124_tagged_ptr_read".into());
        {
            let b0 = f1.new_block();
            let p = f1.new_val(Ty::I64);
            let untagged = f1.new_val(Ty::I64);
            let uptr = f1.new_val(Ty::Ptr);
            let loaded = f1.new_val(Ty::I64);
            f1.params = vec![(AbiReg::Gpr(0), Ty::I64, p)];
            f1.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: untagged, ty: Ty::I64, op: IntBinOp::And, lhs: p, imm: !7u64 },
                Inst::Bitcast { dst: uptr, dst_ty: Ty::Ptr, src: untagged },
                Inst::Load { dst: loaded, ty: Ty::I64, ptr: uptr, off: 0 },
            ];
            f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, loaded)]);
        }

        // f2 (negative guard: returns `(p & !7)` -> MUST clear `no_capture(0)`!):
        let mut f2 = SsaFn::new(2, "_w124_tagged_ptr_return_escapes".into());
        {
            let b0 = f2.new_block();
            let p = f2.new_val(Ty::I64);
            let untagged = f2.new_val(Ty::I64);
            f2.params = vec![(AbiReg::Gpr(0), Ty::I64, p)];
            f2.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: untagged, ty: Ty::I64, op: IntBinOp::And, lhs: p, imm: !7u64 },
            ];
            f2.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, untagged)]);
        }

        // f3 (negative guard: stores `(p | 1)` into `[out]` -> MUST clear `no_capture(0)`!):
        let mut f3 = SsaFn::new(3, "_w124_tagged_ptr_store_escapes".into());
        {
            let b0 = f3.new_block();
            let p = f3.new_val(Ty::I64);
            let out = f3.new_val(Ty::Ptr);
            let tagged = f3.new_val(Ty::I64);
            f3.params = vec![(AbiReg::Gpr(0), Ty::I64, p), (AbiReg::Gpr(1), Ty::Ptr, out)];
            f3.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: out, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: tagged, ty: Ty::I64, op: IntBinOp::Or, lhs: p, imm: 1 },
                Inst::Store { ty: Ty::I64, ptr: out, off: 0, val: tagged },
            ];
            f3.blocks[b0.index()].term = Terminator::Ret(vec![]);
        }

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let (attrs, pruned, _) = analyze_and_prune_tracking_opts(&mut fns, &m, true);

        assert_eq!(pruned, 2, "both _concorde_slab_alloc and _concorde_slab_dealloc dead lpads must prune");
        assert!(attrs[0].is_nounwind(), "slab alloc+dealloc wrapper must infer NO_UNWIND");
        // Once the dead `_Unwind_Resume(p)` lpad is pruned, re-running alias analysis proves `no_capture(0)`!
        let (attrs_post, _, _) = analyze_and_prune_tracking_opts(&mut fns, &m, true);
        assert!(attrs_post[0].arg_no_capture(0), "_concorde_slab_dealloc must preserve arg_no_capture(0)");

        assert!(attrs[1].arg_no_capture(0), "TaggedPtr read-only untag (p & !7) -> Load must preserve no_capture(0)");
        assert!(attrs[1].arg_readonly(0), "TaggedPtr read-only untag (p & !7) -> Load must preserve arg_readonly(0)");
        assert_eq!(
            attrs[1].arg_access_max_bytes(0),
            None,
            "untagged Load(p & !7) has unknown offset and must leave arg_access_max_bytes(0) unbounded"
        );

        assert!(!attrs[2].arg_no_capture(0), "returning (p & !7) MUST clear no_capture(0)");
        assert!(!attrs[3].arg_no_capture(0), "storing (p | 1) to memory MUST clear no_capture(0)");
    }

    /// Wave 125:
    /// 1. `PtrIdx(GlobalAddr(Rodata), idx) -> Load` and local `StackAddr -> PtrIdx -> Store/Load` + `MemCpy`
    ///    from rodata into local stack preserve `NO_UNWIND | READ_ONLY | NO_MEM | PURE`.
    /// 2. `___multi3` preserves `PURE | NO_MEM`, while `___udivti3` preserves `NO_UNWIND | READ_ONLY | NO_MEM`
    ///    (without `PURE` due to potential div-by-zero trap).
    /// 3. `VecStore(Gpr(0), 0, VecConst)` preserves `WRITES_G0_G8_ONLY` and `arg_write_max_bytes(0) == Some(16)`,
    ///    while `VecStore(Gpr(1), 0, VecConst)` clears `WRITES_G0_G8_ONLY`.
    #[test]
    fn wave125_rodata_stack_ptridx_pure_i128_rt_and_vecstore_g0_only() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 6, blocks: 8 }).unwrap();
        m.n_funcs = 6;
        let imp_multi3 = m.import("___multi3").0;
        let imp_udivti3 = m.import("___udivti3").0;

        // f0: `PtrIdx(Rodata, idx) -> Load` + `StackAddr -> PtrIdx -> Store/Load` + `MemCpy(stack, rodata, 16)` -> PURE!
        let mut f0 = SsaFn::new(0, "rodata_stack_lut".into());
        {
            let b0 = f0.new_block();
            let s = f0.new_slot(32, 8, 0);
            let idx = f0.new_val(Ty::I64);
            let ro = f0.new_val(Ty::Ptr);
            let ro_p = f0.new_val(Ty::Ptr);
            let lv = f0.new_val(Ty::I64);
            let sp = f0.new_val(Ty::Ptr);
            let sp_i = f0.new_val(Ty::Ptr);
            let rv = f0.new_val(Ty::I64);
            f0.params = vec![(AbiReg::Gpr(0), Ty::I64, idx)];
            f0.blocks[b0.index()].insts = vec![
                Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::GlobalAddr { dst: ro, kind: GlobalKind::Rodata(0) },
                Inst::PtrIdx { dst: ro_p, base: ro, idx, scale: 3 },
                Inst::Load { dst: lv, ty: Ty::I64, ptr: ro_p, off: 0 },
                Inst::StackAddr { dst: sp, slot: s, off: 0 },
                Inst::MemCpy { dst: sp, src: ro, len: 16 },
                Inst::PtrIdx { dst: sp_i, base: sp, idx, scale: 3 },
                Inst::Store { ty: Ty::I64, ptr: sp_i, off: 0, val: lv },
                Inst::Load { dst: rv, ty: Ty::I64, ptr: sp_i, off: 0 },
            ];
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
        }

        // f1: calls `___multi3` -> PURE | NO_MEM!
        let mut f1 = SsaFn::new(1, "mul_i128".into());
        {
            let b0 = f1.new_block();
            let a = f1.new_val(Ty::I64);
            let r = f1.new_val(Ty::I64);
            f1.params = vec![(AbiReg::Gpr(0), Ty::I64, a)];
            f1.blocks[b0.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_multi3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, a)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        // f2: calls `___udivti3` -> NO_UNWIND | READ_ONLY | NO_MEM, NOT PURE!
        let mut f2 = SsaFn::new(2, "div_i128".into());
        {
            let b0 = f2.new_block();
            let a = f2.new_val(Ty::I64);
            let r = f2.new_val(Ty::I64);
            f2.params = vec![(AbiReg::Gpr(0), Ty::I64, a)];
            f2.blocks[b0.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_udivti3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, a)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f2.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        // f3: `VecStore(Gpr(0), 0, VecConst(0, 0))` -> WRITES_G0_G8_ONLY & arg_write_max_bytes(0) == Some(16)!
        let mut f3 = SsaFn::new(3, "zero_self_16b".into());
        {
            let b0 = f3.new_block();
            let p = f3.new_val(Ty::Ptr);
            let z = f3.new_val(Ty::V128);
            f3.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
            f3.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::VecConst { dst: z, lo: 0, hi: 0 },
                Inst::VecStore { ptr: p, off: 0, val: z },
            ];
            f3.blocks[b0.index()].term = Terminator::Ret(vec![]);
        }

        // f4: `VecStore(Gpr(1), 0, VecConst(0, 0))` -> must NOT infer WRITES_G0_G8_ONLY!
        let mut f4 = SsaFn::new(4, "zero_arg1_16b".into());
        {
            let b0 = f4.new_block();
            let p0 = f4.new_val(Ty::Ptr);
            let p1 = f4.new_val(Ty::Ptr);
            let z = f4.new_val(Ty::V128);
            f4.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p0), (AbiReg::Gpr(1), Ty::Ptr, p1)];
            f4.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::VecConst { dst: z, lo: 0, hi: 0 },
                Inst::VecStore { ptr: p1, off: 0, val: z },
            ];
            f4.blocks[b0.index()].term = Terminator::Ret(vec![]);
        }

        // f5: `core::hint::black_box` shape (`AtomicLoad` from local stack + `Store` to local stack) ->
        // MUST NEVER infer `READ_ONLY`, `NO_MEM`, `PURE`, or `WRITES_G0_G8_ONLY` (prevents LICM/DCE from
        // hoisting or deleting work across `black_box` or `ptr::read_volatile`!).
        let mut f5 = SsaFn::new(5, "black_box_barrier".into());
        {
            let b0 = f5.new_block();
            let s_src = f5.new_slot(16, 8, 0);
            let s_dst = f5.new_slot(16, 8, 16);
            let x = f5.new_val(Ty::I64);
            let p_src = f5.new_val(Ty::Ptr);
            let p_dst = f5.new_val(Ty::Ptr);
            let v = f5.new_val(Ty::I64);
            f5.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
            f5.blocks[b0.index()].insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::SlotStore { ty: Ty::I64, slot: s_src, off: 0, val: x },
                Inst::StackAddr { dst: p_src, slot: s_src, off: 0 },
                Inst::StackAddr { dst: p_dst, slot: s_dst, off: 0 },
                Inst::AtomicLoad { dst: v, ty: Ty::I64, ptr: p_src, ord: crate::ir::AtomicOrd::Relaxed },
                Inst::Store { ty: Ty::I64, ptr: p_dst, off: 0, val: v },
            ];
            f5.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
        }

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5)];
        let (attrs, _, _) = analyze_and_prune_tracking_opts(&mut fns, &m, true);

        assert!(attrs[0].is_pure() && attrs[0].is_nomem() && attrs[0].is_readonly(), "rodata PtrIdx + local stack ops must infer PURE");
        assert!(attrs[1].is_pure() && attrs[1].is_nomem(), "___multi3 wrapper must infer PURE | NO_MEM");
        assert!(attrs[2].is_nounwind() && attrs[2].is_readonly() && attrs[2].is_nomem(), "___udivti3 wrapper must infer NO_UNWIND | READ_ONLY | NO_MEM");
        assert!(!attrs[2].is_pure(), "___udivti3 may trap on div-by-zero and must NOT infer PURE");
        assert!(attrs[3].writes_g0_g8_only(), "VecStore(Gpr(0), 0, z) must infer WRITES_G0_G8_ONLY");
        assert_eq!(attrs[3].arg_write_max_bytes(0), Some(16), "VecStore(Gpr(0), 0, z) writes exactly 16 bytes");
        assert!(!attrs[4].writes_g0_g8_only(), "VecStore(Gpr(1), 0, z) must NOT infer WRITES_G0_G8_ONLY");
        assert!(attrs[5].is_nounwind(), "black_box AtomicLoad barrier still does not unwind");
        assert!(!attrs[5].is_readonly(), "black_box AtomicLoad barrier MUST NOT infer READ_ONLY");
        assert!(!attrs[5].is_nomem() && !attrs[5].is_pure(), "black_box AtomicLoad barrier MUST NOT infer NO_MEM/PURE");
        assert!(!attrs[5].writes_g0_g8_only(), "black_box AtomicLoad barrier MUST NOT infer WRITES_G0_G8_ONLY");
    }
}
