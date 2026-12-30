//! Native ARM64 SSA + Whole-Program Fat-LTO Optimizing Backend for Concorde (`-O1`/`-O2`/`-O3`/`-O4`/`-Os`/`-Oz`).
//!
//! Pipeline (`optimize_module`):
//! 1. **Lift (`lift.rs`)**: parallel `ModuleBuf` functions -> typed SSA (`SsaFn`), returning `None` cleanly for
//!    exotic ops (`OP_INSN`, `OP_RAW_A64`, huge frames, etc.) which fall back seamlessly to stencil emission.
//! 2. **SROA + Mem2Reg (`sroa.rs`, `mem2reg.rs`)**: splits non-escaping stack objects into scalar fields and promotes
//!    them to pruned SSA `Phi` form.
//! 3. **Pre-Inline Mid-End (`sccp.rs`, `gvn.rs`, `mem_opt.rs`)**: simplifies callees so inline cost estimates see
//!    post-SROA/SCCP/GVN sizes.
//! 4. **Whole-Program Fat-LTO Inlining (`inline.rs`)**: cross-crate bottom-up SCC inlining across ALL crates in one
//!    closed call graph (`rustc_*` + `std` + deps + user).
//! 5. **Post-Inline Mid-End & Loop Opt (`sroa`, `mem2reg`, `sccp`, `gvn`, `mem_opt`, `loop_opt`)**: LICM, tail-recursion
//!    elimination, bounds-check elimination, loop unrolling, and 128-bit ARM64 NEON auto-vectorization.
//! 6. **BOLT-Style Hot/Cold Layout (`layout.rs`)**: intra-function cold-block sinking + whole-program `m.func_order`.
//! 7. **Native ARM64 Backend (`isel.rs`, `regalloc.rs`, `peep_a64.rs`, `emit_a64.rs`)**: pattern-matching ARM64 isel,
//!    26-GPR + 32-FPR linear-scan register allocator with coalescing & frameless leaves, post-RA peephole, and native
//!    machine-code emission into `m.native_fns`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use concorde_codegen::ir::{ModuleBuf, NativeFn};
use concorde_cpu::shared_pool;

struct DisjointMut<T>(*mut T);
// SAFETY: Callers index strictly disjoint indices (`for_each_claimed` hands each `fid` to at most one thread).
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

pub mod alloc_opt;
pub mod attrs;
pub mod classes;
pub mod clone;
pub mod cond;
mod deep;
pub mod dump;
#[cfg(test)]
mod interp;
#[cfg(test)]
mod testgen;
pub mod loops;
pub mod lsr;
pub mod ranges;
pub mod rotate;
pub mod scev;
pub mod check;
pub mod data_transmute;
pub mod emit_a64;
pub mod emit_sme;
#[cfg(test)]
mod exec;
pub mod gpu_batch;
pub mod gvn;
pub mod pgo_profile;
pub mod trace_alloc;
pub mod idiom;
pub mod inline;
pub mod ipra;
pub mod ir;
pub mod isel;
pub mod isel_vec;
pub mod layout;
pub mod lift;
pub mod loop_opt;
pub mod mem2reg;
pub mod mem_opt;
#[cfg(test)]
mod nonnull_tests;
pub mod partial_eval;
pub mod peep_a64;
pub mod prefetch;
pub mod regalloc;
pub mod runcheck;
pub mod sccp;
pub mod sched_a64;
pub mod sink;
pub mod sroa;
pub mod split;
pub mod states;
pub mod sums;
pub mod timing;
pub mod ub;
mod verify;
pub mod unroll;
pub mod vectorize;
pub mod x64;

pub use ir::{Block, BlockId, DomTree, Inst, Phi, SlotId, SsaFn, StackSlot, Terminator, Ty, Val};

/// Native codegen target selected for Stage 5 of [`optimize_module`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptTarget {
    /// Apple Silicon macOS (`aarch64-apple-darwin`, Mach-O, 16 KiB stack probe, Darwin TLV).
    #[default]
    Arm64Macos,
    /// Generic ARM64 Linux (`aarch64-unknown-linux-{gnu,musl}` / bare-metal ELF, 4 KiB stack probe, `tpidr_el0` TLS).
    Arm64Linux,
    /// x86_64 Linux (`x86_64-unknown-linux-{gnu,musl}`, SysV AMD64 ELF, SSE2, Variant-II `fs:` TLS).
    X86_64Linux,
    /// `x86_64-apple-darwin` (SysV AMD64, Mach-O, SSE4.1, Darwin TLV).
    X86_64Macos,
}

impl OptTarget {
    #[inline]
    pub fn is_x86_64(self) -> bool {
        matches!(self, OptTarget::X86_64Linux | OptTarget::X86_64Macos)
    }
}

/// Optimization pipeline configuration derived from CLI `-O` mode.
#[derive(Clone, Copy, Debug)]
pub struct OptConfig {
    /// Optimization mode: `0 = O0`, `1 = O1`, `2 = O2`, `3 = O3`, `4 = O4/Omax`, `5 = Os`, `6 = Oz`.
    pub opt_mode: u8,
    /// Native backend target (all targets share Stages 1–4 Fat-LTO SSA + Wave 65 Stage 3.5 `SsaFn` superopt).
    pub target: OptTarget,
    /// Enable 128-bit SIMD vectorization, and from `-O3` on loop unrolling.
    pub vectorize: bool,
    /// Enable whole-program Fat-LTO cross-crate SSA inlining.
    pub fat_lto_inline: bool,
    /// Enable BOLT-style hot/cold `__TEXT.__text` / `.text` function ordering (`ModuleBuf::func_order`).
    pub hot_cold_layout: bool,
    /// Print per-stage timing and optimization statistics to stderr (`CONCORDE_OPT_STATS=1`).
    pub stats: bool,
    /// CPU features x86_64 code may use (the baseline of `target` unless the driver says more).
    pub x64_features: x64::X64Features,
    /// The code goes into an ELF library (`.so`, `.a`): thread-locals through descriptors, since where they are is
    /// known only when the library is loaded or linked.
    pub elf_lib: bool,
}

impl OptConfig {
    pub fn for_mode(opt_mode: u8) -> Self {
        Self::for_mode_target(opt_mode, OptTarget::Arm64Macos)
    }

    pub fn for_mode_target(opt_mode: u8, target: OptTarget) -> Self {
        let stats = std::env::var_os("CONCORDE_OPT_STATS").is_some();
        OptConfig {
            opt_mode,
            target,
            vectorize: matches!(opt_mode, 2 | 3 | 4),
            fat_lto_inline: opt_mode >= 1,
            hot_cold_layout: opt_mode >= 1,
            stats,
            x64_features: x64::X64Target::baseline(target).map(|t| t.features).unwrap_or_default(),
            elf_lib: false,
        }
    }
}

/// Summary statistics returned by [`optimize_module`].
#[derive(Clone, Debug, Default)]
pub struct OptStats {
    pub total_fns: usize,
    pub lifted_fns: usize,
    pub native_fns: usize,
    pub fallback_fns: usize,
    pub inlined_calls: usize,
    pub sroa_slots: usize,
    pub promoted_slots: usize,
    pub vectorized_loops: usize,
    pub bce_removed: usize,
    pub tce_applied: usize,
    pub lift_ms: f64,
    pub mid_opt_ms: f64,
    pub inline_ms: f64,
    pub backend_ms: f64,
}

/// Runs the full native ARM64 SSA + Fat-LTO optimizing pipeline on `m`, populating `m.native_fns` (and optionally
/// `m.func_order`). Returns immediately with zero overhead when `cfg.opt_mode == 0` or `CONCORDE_NO_SSA_OPT` is set.
pub fn optimize_module(m: &mut ModuleBuf, cfg: OptConfig) -> OptStats {
    optimize_module_with_hook(m, cfg, |_, _| {})
}

/// Zero-overhead optional bisect toggles read once per `optimize_module_with_hook`:
/// - `CONCORDE_OPT_SKIP`: comma-separated pass names (`mem2reg`, `sroa`, `sccp`, `rodata`, `gvn`, `mem_opt`,
///   `attrs`, `loop_opt`, `layout`, `peep`, `sched`).
/// - `CONCORDE_OPT_FID_RANGE`: `lo..hi` (or `lo..`, `..hi`, or single `fid`) restricting Stage 5 native codegen
///   to functions in that half-open range (all other `fid`s fall back cleanly to `-O0` stencils).
#[derive(Clone, Copy, Debug, Default)]
struct OptBisect {
    skip_mem2reg: bool,
    skip_sroa: bool,
    skip_sccp: bool,
    skip_rodata: bool,
    skip_gvn: bool,
    skip_mem_opt: bool,
    skip_attrs: bool,
    skip_loop_opt: bool,
    skip_layout: bool,
    skip_peep: bool,
    skip_sched: bool,
    fid_range: Option<(usize, usize)>,
}

impl OptBisect {
    fn from_env() -> Self {
        let mut b = Self::default();
        if let Ok(raw) = std::env::var("CONCORDE_OPT_SKIP") {
            for tok in raw.split(',').map(str::trim) {
                match tok {
                    "mem2reg" => b.skip_mem2reg = true,
                    "sroa" => b.skip_sroa = true,
                    "sccp" => b.skip_sccp = true,
                    "rodata" => b.skip_rodata = true,
                    "gvn" => b.skip_gvn = true,
                    "mem_opt" => b.skip_mem_opt = true,
                    "attrs" => b.skip_attrs = true,
                    "loop_opt" => b.skip_loop_opt = true,
                    "layout" => b.skip_layout = true,
                    "peep" => b.skip_peep = true,
                    "sched" => b.skip_sched = true,
                    _ => {}
                }
            }
        }
        if let Ok(raw) = std::env::var("CONCORDE_OPT_FID_RANGE") {
            let s = raw.trim();
            if let Some((lo_s, hi_s)) = s.split_once("..") {
                let lo = if lo_s.trim().is_empty() { 0 } else { lo_s.trim().parse::<usize>().unwrap_or(0) };
                let hi = if hi_s.trim().is_empty() {
                    usize::MAX
                } else {
                    hi_s.trim().parse::<usize>().unwrap_or(usize::MAX)
                };
                b.fid_range = Some((lo, hi));
            } else if let Ok(fid) = s.parse::<usize>() {
                b.fid_range = Some((fid, fid.saturating_add(1)));
            }
        }
        b
    }

    #[inline]
    fn allow_native_fid(self, fid: usize) -> bool {
        match self.fid_range {
            Some((lo, hi)) => fid >= lo && fid < hi,
            None => true,
        }
    }
}

/// Wave 127 (`FTLC #1` / `#3145`): Compact 32-bit structural feature bitmask for an [`SsaFn`].
///
/// Computed in a single zero-allocation `O(N)` scan (`FnFeatures::scan(f)`), allowing middle-end,
/// allocator, prefetch, partial-eval, SLP, and superopt passes to skip non-applicable functions in
/// 1 bitwise AND instead of repeated per-pass block/instruction rescans!
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FnFeatures(pub u32);

impl FnFeatures {
    pub const MULTI_BLOCK: u32 = 1 << 0;
    pub const HAS_CYCLE: u32 = 1 << 1;
    pub const HAS_PHI: u32 = 1 << 2;
    pub const HAS_CALL: u32 = 1 << 3;
    pub const HAS_IND_CALL: u32 = 1 << 4;
    pub const HAS_LPAD: u32 = 1 << 5;
    pub const HAS_TRAP_OR_UNREACH: u32 = 1 << 6;
    pub const HAS_LOAD: u32 = 1 << 7;
    pub const HAS_I8_LOAD: u32 = 1 << 8;
    pub const HAS_STORE: u32 = 1 << 9;
    pub const HAS_COPY_OR_MEMCPY: u32 = 1 << 10;
    pub const HAS_VEC: u32 = 1 << 11;
    pub const HAS_ATOMIC: u32 = 1 << 12;
    pub const HAS_FLOAT: u32 = 1 << 13;
    pub const HAS_SWITCH: u32 = 1 << 14;
    pub const HAS_ICMP_OR_OVF: u32 = 1 << 15;
    pub const HAS_SELECT: u32 = 1 << 16;
    pub const HAS_DIV_REM: u32 = 1 << 17;
    pub const HAS_SLOTS: u32 = 1 << 18;
    pub const HAS_STACK_ADDR: u32 = 1 << 19;
    pub const HAS_GLOBAL_DATA: u32 = 1 << 20;
    pub const HAS_GLOBAL_RODATA: u32 = 1 << 21;
    pub const HAS_GLOBAL_OTHER: u32 = 1 << 22;
    pub const HAS_BITWISE: u32 = 1 << 23;
    pub const HAS_COLD_BLOCKS: u32 = 1 << 24;

    pub const HAS_MEM_OP: u32 =
        Self::HAS_LOAD | Self::HAS_STORE | Self::HAS_COPY_OR_MEMCPY | Self::HAS_VEC | Self::HAS_ATOMIC;
    pub const HAS_GLOBAL: u32 = Self::HAS_GLOBAL_DATA | Self::HAS_GLOBAL_RODATA | Self::HAS_GLOBAL_OTHER;

    #[inline]
    pub const fn has(self, mask: u32) -> bool {
        (self.0 & mask) != 0
    }

    #[inline]
    pub const fn contains(self, mask: u32) -> bool {
        (self.0 & mask) == mask
    }

    /// Computes all structural feature bits of `f` in one zero-allocation `O(N)` pass.
    pub fn scan(f: &SsaFn) -> Self {
        let nb = f.blocks.len();
        if nb == 0 {
            return Self(0);
        }
        let mut bits = 0u32;
        if nb > 1 {
            bits |= Self::MULTI_BLOCK;
        }
        if f.slots.iter().any(|s| !s.dead) {
            bits |= Self::HAS_SLOTS;
        }
        for (bi, b) in f.blocks.iter().enumerate() {
            if b.is_cold {
                bits |= Self::HAS_COLD_BLOCKS;
            }
            if !b.phis.is_empty() {
                bits |= Self::HAS_PHI;
            }
            let mut cyc = false;
            b.for_each_succ(|s| {
                let si = s.index();
                if si < nb && si <= bi {
                    cyc = true;
                }
            });
            if cyc {
                bits |= Self::HAS_CYCLE;
            }
            for inst in &b.insts {
                match *inst {
                    Inst::Call(ref ci) => {
                        bits |= Self::HAS_CALL;
                        if matches!(ci.target, ir::CallTarget::Indirect(_)) {
                            bits |= Self::HAS_IND_CALL;
                        }
                        if ci.lpad.is_some() {
                            bits |= Self::HAS_LPAD;
                        }
                    }
                    Inst::Load { ty, .. } | Inst::SlotLoad { ty, .. } | Inst::LoadIdx { ty, .. } => {
                        bits |= Self::HAS_LOAD;
                        if ty == ir::Ty::I8 {
                            bits |= Self::HAS_I8_LOAD;
                        } else if matches!(ty, ir::Ty::F32 | ir::Ty::F64) {
                            bits |= Self::HAS_FLOAT;
                        }
                    }
                    Inst::Store { ty, .. } | Inst::SlotStore { ty, .. } | Inst::StoreIdx { ty, .. } => {
                        bits |= Self::HAS_STORE;
                        if matches!(ty, ir::Ty::F32 | ir::Ty::F64) {
                            bits |= Self::HAS_FLOAT;
                        }
                    }
                    Inst::SlotCopy { .. } | Inst::MemCpy { .. } => {
                        bits |= Self::HAS_COPY_OR_MEMCPY;
                    }
                    Inst::VecLoad { .. } => {
                        bits |= Self::HAS_VEC | Self::HAS_LOAD;
                    }
                    Inst::VecStore { .. } => {
                        bits |= Self::HAS_VEC | Self::HAS_STORE;
                    }
                    Inst::VecSplat { .. }
                    | Inst::VecConst { .. }
                    | Inst::VecBin { .. }
                    | Inst::VecUn { .. }
                    | Inst::VecBsl { .. }
                    | Inst::VecExtract { .. }
                    | Inst::VecInsert { .. }
                    | Inst::VecLow { .. }
                    | Inst::VecReduceAdd { .. }
                    | Inst::VecReduce { .. }
                    | Inst::VecAnyTrue { .. }
                    | Inst::VecFirstTrue { .. }
                    | Inst::VecExt { .. }
                    | Inst::VecTbl { .. } => {
                        bits |= Self::HAS_VEC;
                    }
                    Inst::AtomicLoad { .. }
                    | Inst::AtomicStore { .. }
                    | Inst::AtomicRmw { .. }
                    | Inst::AtomicCas { .. }
                    | Inst::Fence { .. } => {
                        bits |= Self::HAS_ATOMIC;
                    }
                    Inst::FltBin { .. }
                    | Inst::FltUn { .. }
                    | Inst::FCmp { .. }
                    | Inst::IntToFlt { .. }
                    | Inst::FltToInt { .. }
                    | Inst::FpExt { .. }
                    | Inst::FpTrunc { .. } => {
                        bits |= Self::HAS_FLOAT;
                    }
                    Inst::MAdd { ty, .. } => {
                        if matches!(ty, ir::Ty::F32 | ir::Ty::F64) {
                            bits |= Self::HAS_FLOAT;
                        }
                    }
                    Inst::ICmp { .. } | Inst::ICmpImm { .. } | Inst::IntOvf { .. } => {
                        bits |= Self::HAS_ICMP_OR_OVF;
                    }
                    Inst::Select { ty, .. } => {
                        bits |= Self::HAS_SELECT;
                        if matches!(ty, ir::Ty::F32 | ir::Ty::F64) {
                            bits |= Self::HAS_FLOAT;
                        }
                    }
                    Inst::IntBin { op, .. } | Inst::IntBinImm { op, .. } => match op {
                        ir::IntBinOp::UDiv | ir::IntBinOp::SDiv | ir::IntBinOp::URem | ir::IntBinOp::SRem => {
                            bits |= Self::HAS_DIV_REM;
                        }
                        ir::IntBinOp::And
                        | ir::IntBinOp::Or
                        | ir::IntBinOp::Xor
                        | ir::IntBinOp::Shl
                        | ir::IntBinOp::LShr
                        | ir::IntBinOp::AShr => {
                            bits |= Self::HAS_BITWISE;
                        }
                        _ => {}
                    },
                    Inst::IntUn { .. } | Inst::ZExt { .. } | Inst::SExt { .. } | Inst::Trunc { .. } => {
                        bits |= Self::HAS_BITWISE;
                    }
                    Inst::StackAddr { .. } => {
                        bits |= Self::HAS_STACK_ADDR;
                    }
                    Inst::GlobalAddr { kind, .. } => match kind {
                        ir::GlobalKind::Data(_) => bits |= Self::HAS_GLOBAL_DATA,
                        ir::GlobalKind::Rodata(_) => bits |= Self::HAS_GLOBAL_RODATA,
                        _ => bits |= Self::HAS_GLOBAL_OTHER,
                    },
                    _ => {}
                }
            }
            match b.term {
                ir::Terminator::Switch { .. } => bits |= Self::HAS_SWITCH | Self::HAS_ICMP_OR_OVF,
                ir::Terminator::Trap | ir::Terminator::Unreachable => bits |= Self::HAS_TRAP_OR_UNREACH,
                ir::Terminator::BrICmp { .. } | ir::Terminator::BrICmpImm { .. } => bits |= Self::HAS_ICMP_OR_OVF,
                ir::Terminator::TailCall { target, .. } => {
                    bits |= Self::HAS_CALL;
                    if matches!(target, ir::CallTarget::Indirect(_)) {
                        bits |= Self::HAS_IND_CALL;
                    }
                }
                _ => {}
            }
        }
        Self(bits)
    }
}

/// Wave 126: 0-allocation `O(B)` necessary condition for CFG cycles.
///
/// Theorem: A directed graph on vertices `{0..N-1}` contains a cycle ONLY IF at least one edge `u -> v`
/// satisfies `v <= u` (otherwise `0..N-1` is a strict topological ordering and the graph is a DAG).
/// Skips `DomTree`/`preds`/`rpo`/`find_loops` on ~75–80% of all `rustc` functions with 0 false negatives!
#[inline]
pub(crate) fn has_possible_cycle(f: &SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb == 0 {
        return false;
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut cyc = false;
        b.for_each_succ(|s| {
            let si = s.index();
            if si < nb && si <= bi {
                cyc = true;
            }
        });
        if cyc {
            return true;
        }
    }
    false
}

/// Runs the full native ARM64 SSA + Fat-LTO optimizing pipeline on `m`, invoking `post_mid_hook(&mut fns, &cfg)`
/// right after Stage 3 mid-end SSA optimization and BEFORE Stage 4 layout / Stage 5 native ARM64 codegen.
/// Used by Wave 65 `-O4` / `--superopt` to run the SOTA superoptimizer directly over native `SsaFn`s with zero
/// overhead on `-O1..-O3/-Os/-Oz` and zero circular crate dependency.
pub fn optimize_module_with_hook<F>(m: &mut ModuleBuf, cfg: OptConfig, mut post_mid_hook: F) -> OptStats
where
    F: FnMut(&mut [Option<SsaFn>], &OptConfig),
{
    if cfg.opt_mode == 0 || m.n_funcs == 0 || std::env::var_os("CONCORDE_NO_SSA_OPT").is_some() {
        return OptStats::default();
    }

    // Wave 132 (`P2-1`): Install function-name table for call-stack-driven AutoFDO (0 ns no-op unless PGO is active).
    let _pgo_names = pgo_profile::ActiveFnNamesGuard::install(&m.names);

    // Wave 133/134 (`P1-3`): Non-blocking (<0.01ms) Metal shader prewarm overlapping Stage 1 lift & Stage 2 inline,
    // gated by `m.n_funcs >= MIN_PREWARM_FUNCS` (`#4044`) so small crates pay 0 ms GPU/XPC overhead!
    if cfg.opt_mode >= 2 {
        gpu_batch::prewarm_async_for_module(m.n_funcs);
    }

    let bisect = OptBisect::from_env();
    let pool = shared_pool();
    let n_funcs = m.n_funcs;
    let mut stats = OptStats { total_fns: n_funcs, ..OptStats::default() };

    // Stage 1: Parallel lift + initial SROA/Mem2Reg/pre-inline cleanup.
    let t_lift = Instant::now();
    let lift_view = lift::LiftView::from_module(m);
    check::begin(m, &lift_view);
    let vtable_fns = if bisect.skip_rodata { Default::default() } else { sccp::build_vtable_fn_map(m) };
    let vt_opt = (!vtable_fns.is_empty()).then_some(&vtable_fns);
    let rodata_opt = (!bisect.skip_rodata && !m.rodata.is_empty()).then_some(m.rodata.as_slice());
    let mem_ids = mem_opt::MemImportIds::from_module(m);
    let mut fns: Vec<Option<SsaFn>> = vec![None; n_funcs];
    // Wave 118 (`#2735` §2): Longest-Processing-Time-First (LPT) scheduling across Stages 1, 1.6, 2, 3, & 5
    // starts the largest `rustc` functions first with zero `ModuleBuf` `fid` remapping!
    let lpt_order: Vec<usize> = {
        let mut order: Vec<usize> = (0..n_funcs).collect();
        if n_funcs >= 32 {
            let ranges = &lift_view.fn_ranges;
            order.sort_unstable_by(|&a, &b| {
                let la = ranges.get(a).map_or(0u32, |&(s, e)| e.saturating_sub(s));
                let lb = ranges.get(b).map_or(0u32, |&(s, e)| e.saturating_sub(s));
                lb.cmp(&la)
            });
        }
        order
    };
    let lpt_ref: &[usize] = &lpt_order;
    let lifted_cnt = AtomicUsize::new(0);
    let sroa_cnt = AtomicUsize::new(0);
    let prom_cnt = AtomicUsize::new(0);
    let fns_raw = DisjointMut::new(&mut fns);
    pool.for_each_claimed(n_funcs, 8, |idx| {
        let fid = lpt_ref[idx];
        let t = timing::scope("lift");
        let lifted = lift::lift_fn_from_view(&lift_view, fid as u32);
        drop(t);
        if let Some(mut f) = lifted {
            let _t = timing::function("1: clean up", &f);
            lifted_cnt.fetch_add(1, Ordering::Relaxed);
            check::made(&f, "lift");
            // `mem2reg` first promotes pointer temp slots so `sroa` sees direct `StackAddr -> Load/Store` SSA chains;
            // up to 2 `(sroa -> mem2reg)` rounds peel nested Rust borrows (`Iter<'_, T>`, `Wrapper(&mut T)`).
            if !bisect.skip_mem2reg {
                prom_cnt.fetch_add(mem2reg::run(&mut f), Ordering::Relaxed);
            }
            if cfg.opt_mode >= 1 && !bisect.skip_mem_opt {
                mem_opt::lower_mem_intrinsics(&mut f, mem_ids, cfg.opt_mode);
            }
            if !bisect.skip_sroa {
                let sroa_rounds = if cfg.opt_mode == 1 { 1 } else { 2 };
                for _ in 0..sroa_rounds {
                    let s = sroa::run(&mut f);
                    if s == 0 {
                        break;
                    }
                    sroa_cnt.fetch_add(s, Ordering::Relaxed);
                    if bisect.skip_mem2reg {
                        break;
                    }
                    let p = mem2reg::run(&mut f);
                    prom_cnt.fetch_add(p, Ordering::Relaxed);
                    if p == 0 {
                        break;
                    }
                }
            }
            if !bisect.skip_sccp {
                sccp::run_with_module_data(&mut f, vt_opt, rodata_opt);
            }
            if !bisect.skip_gvn {
                gvn::run(&mut f, cfg.opt_mode);
            }
            // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread.
            unsafe {
                *fns_raw.get_mut(fid) = Some(f);
            }
        }
    });
    stats.lifted_fns = lifted_cnt.load(Ordering::Relaxed);
    dump::all(&fns, "lift");
    stats.lift_ms = t_lift.elapsed().as_secs_f64() * 1000.0;
    timing::phase("1 lift, clean up", t_lift);
    timing::census("lifted", &fns);
    let t_attrs = Instant::now();
    // Reuse `LiftView`'s precomputed `fn_ranges` and ICF-safe `ret_bool_safe` across Stage 1.6..Stage 5
    // while immediately releasing the immutable borrow on `m`!
    let fn_ranges = lift_view.fn_ranges;
    let fn_ranges_ref: &[(u32, u32)] = &fn_ranges;
    let ret_bool_safe = lift_view.ret_bool_safe;
    let any_ret_bool = ret_bool_safe.iter().any(|&b| b);
    let ret_bool_ref: &[bool] = &ret_bool_safe;

    // Stage 1.5: Whole-program interprocedural `FnAttrs` (`NO_UNWIND`/`READ_ONLY`/`NO_MEM`/`PURE`) +
    // dead landing-pad pruning BEFORE inlining (skip alias summaries until right before Stage 3!).
    let (mut fn_attrs, pruned_s15) = if bisect.skip_attrs {
        (vec![attrs::FnAttrs::default(); n_funcs], vec![false; n_funcs])
    } else {
        let (a, _, p) = attrs::analyze_and_prune_tracking_opts(&mut fns, m, false);
        (a, p)
    };

    // Wave 118 (`#2795` §3) + Wave 125 (`#3076`): Mark the 4 leaf `__rdl_*` shims `FN_HINT_INLINE_NEVER` BEFORE
    // Stage 2 inlining whenever `I-07` slab is active (default-ON at `-O3`+, opt-in at `-O2` via `CONCORDE_SLAB_ALLOC=1`,
    // opt-out via `CONCORDE_SLAB_ALLOC=0|off|false` or `CONCORDE_NO_SLAB_ALLOC=1`) so `inline.rs` never inlines
    // `__rdl_alloc -> _malloc` while `Global::alloc_impl` & `RawTableInner::new_uninitialized` still inline freely.
    if cfg.opt_mode >= 2 {
        alloc_opt::mark_slab_rdl_noinline(&fns, m, cfg.opt_mode, cfg.elf_lib);
    }

    let rodata_opt = (!bisect.skip_rodata && !m.rodata.is_empty()).then_some(m.rodata.as_slice());

    // Stage 1.6: Whole-program sound read-only `m.data` constant folding BEFORE inlining (`-O2`+ only; skipped at
    // `-O1` for fast dev-opt builds!). Folds immutable `const LAYOUT: Layout`, tables, and statics in `m.data`.
    let ro_data_init = (cfg.opt_mode >= 2 && !bisect.skip_rodata && !bisect.skip_sccp).then(|| {
        sccp::ReadOnlyData::analyze_with_ranges(m, &fns, (!bisect.skip_attrs).then_some(fn_attrs.as_slice()), fn_ranges_ref)
    });
    if let Some(ref ro_data) = ro_data_init
        && !ro_data.is_empty()
    {
        let fn_attrs_opt = (!bisect.skip_attrs).then_some(fn_attrs.as_slice());
        let ro_ref = Some(ro_data);
        let fns_raw = DisjointMut::new(&mut fns);
        pool.for_each_claimed(n_funcs, 16, |idx| {
            let fid = lpt_ref[idx];
            // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread.
            let slot = unsafe { fns_raw.get_mut(fid) };
            let Some(f) = slot.as_mut() else { return };
            let has_data = f.blocks.iter().any(|b| {
                b.insts.iter().any(|i| matches!(i, Inst::GlobalAddr { kind: ir::GlobalKind::Data(_), .. }))
            });
            let _t = timing::function("1.6: constant data", f);
            if has_data && sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_ref) && !bisect.skip_gvn {
                gvn::run_with_attrs(f, 1, fn_attrs_opt);
            }
        });
    }

    // Stage 2: Cold detection + Whole-Program Fat-LTO / Bottom-Up CGSCC Cross-Crate Inlining.
    // At `-O3`/`-O4`, Round 1 runs true bottom-up CGSCC (`inline -> mem2reg -> sroa -> sccp -> gvn(1) -> resummarize`
    // at every SCC level so collapsed atomics, `Sharded`, `RawTable`, `Option::decode`, `DroplessArena`, `leb128`
    // cascade cleanly!), followed by root-simplification + Round 2 to inline newly devirtualized `eq` closures!
    timing::phase("1.5 attributes, data", t_attrs);
    let t_inl = Instant::now();
    inline::mark_cold_fns(&mut fns, m);
    let mut ran_mid_round = false;
    let mut inlined_r1_vec: Vec<bool> = Vec::new();
    let mut inlined_r2: Vec<bool> = Vec::new();
    let mut pruned_post: Vec<bool> = Vec::new();
    if cfg.fat_lto_inline {
        let ro_mid_opt = ro_data_init.as_ref().filter(|d| !d.is_empty());
        let cgscc_r1 = inline::CgsccCtx {
            vt_opt,
            rodata_opt,
            ro_data_opt: ro_mid_opt,
            fn_attrs_opt: (!bisect.skip_attrs).then_some(fn_attrs.as_slice()),
            mem_ids,
            opt_mode: cfg.opt_mode,
            full_cgscc: matches!(cfg.opt_mode, 3 | 4),
            skip_mem2reg: bisect.skip_mem2reg,
            skip_sroa: bisect.skip_sroa,
            skip_sccp: bisect.skip_sccp,
            skip_gvn: bisect.skip_gvn,
            skip_mem_opt: bisect.skip_mem_opt,
        };
        let (inl1, inlined_r1, cgscc_simp) =
            inline::run_with_cgscc(&mut fns, m, &cfg, Some(fn_ranges_ref), Some(&cgscc_r1));
        stats.inlined_calls = inl1;
        timing::phase("2 inline, round 1", t_inl);
        timing::census("inlined once", &fns);
        let t_mid = Instant::now();
        if inl1 > 0 && matches!(cfg.opt_mode, 3 | 4) {
            ran_mid_round = true;
            // Simplify top-level roots (`inlined_r1 && !cgscc_simp`) and `pruned_s15` functions (skipping functions
            // ALREADY simplified by bottom-up CGSCC during Round 1!) so Round 2 devirtualizes & inlines callbacks!
            let fn_attrs_opt = (!bisect.skip_attrs).then_some(fn_attrs.as_slice());
            let inlined_r1_ref: &[bool] = &inlined_r1;
            let cgscc_simp_ref: &[bool] = &cgscc_simp;
            let pruned_s15_ref: &[bool] = &pruned_s15;
            let fns_raw = DisjointMut::new(&mut fns);
            pool.for_each_claimed(n_funcs, 8, |idx| {
                let fid = lpt_ref[idx];
                // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread.
                let slot = unsafe { fns_raw.get_mut(fid) };
                let Some(f) = slot.as_mut() else { return };
                let touched = ((inlined_r1_ref[fid] && !cgscc_simp_ref[fid]) || pruned_s15_ref[fid])
                    && !f.is_cold
                    && !inline::is_cold_diag_caller_name(&f.name);
                let mut mid_ch = false;
                let _t = timing::function("2: clean up", f);
                if touched {
                    let has_live_slots = f.slots.iter().any(|s| !s.dead);
                    let mut p_tot = if bisect.skip_mem2reg || !has_live_slots { 0 } else { mem2reg::run(f) };
                    if !bisect.skip_mem_opt {
                        mid_ch |= mem_opt::lower_mem_intrinsics(f, mem_ids, cfg.opt_mode);
                    }
                    let mut s_tot = 0usize;
                    if !bisect.skip_sroa && has_live_slots {
                        for _ in 0..2 {
                            let s = sroa::run_with_attrs(f, fn_attrs_opt);
                            if s == 0 {
                                break;
                            }
                            s_tot += s;
                            if bisect.skip_mem2reg {
                                break;
                            }
                            let p = mem2reg::run(f);
                            p_tot += p;
                            if p == 0 {
                                break;
                            }
                        }
                    }
                    if s_tot > 0 {
                        sroa_cnt.fetch_add(s_tot, Ordering::Relaxed);
                    }
                    if p_tot > 0 {
                        prom_cnt.fetch_add(p_tot, Ordering::Relaxed);
                    }
                    if !bisect.skip_sccp {
                        mid_ch |= sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_mid_opt);
                    }
                    let has_ind_call = f.blocks.iter().any(|b| {
                        b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if matches!(ci.target, ir::CallTarget::Indirect(_))))
                    });
                    if has_ind_call && !bisect.skip_mem_opt && mem_opt::run_with_attrs_and_ro(f, fn_attrs_opt, ro_mid_opt) {
                        mid_ch = true;
                        if !bisect.skip_sccp {
                            sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_mid_opt);
                        }
                    }
                    if !bisect.skip_gvn && (has_ind_call || f.inst_count() <= 384) {
                        if f.blocks.len() >= 12 {
                            mid_ch |= gvn::fold_switch_chains(f);
                        }
                        mid_ch |= gvn::run_with_attrs(f, 1, fn_attrs_opt);
                        if mid_ch && !bisect.skip_sccp {
                            sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_mid_opt);
                        }
                    }
                } else if inlined_r1_ref[fid]
                    && !f.is_cold
                    && !inline::is_cold_diag_caller_name(&f.name)
                    && !bisect.skip_mem_opt
                    && f.blocks.iter().any(|b| {
                        b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if matches!(ci.target, ir::CallTarget::Indirect(_))))
                    })
                    && mem_opt::run_with_attrs_and_ro(f, fn_attrs_opt, ro_mid_opt)
                    && !bisect.skip_sccp
                {
                    sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_mid_opt);
                }
            });
            // Wave 106 (`#2453` §2): Whole-program IPSCCP between Round 1 and Round 2 — propagates constant
            // args, GlobalAddr fn-ptrs/vtables, nonnull, and bool01 across the closed call graph BEFORE Round 2!
            let ipsccp_mid = if !bisect.skip_sccp {
                sccp::run_ipsccp(
                    &mut fns,
                    m,
                    Some(fn_ranges_ref),
                    vt_opt,
                    rodata_opt,
                    ro_mid_opt,
                    if alloc_opt::is_speed_o3_mode(cfg.opt_mode) { 3 } else { 2 },
                )
            } else {
                0
            };
            // Re-analyze `FnAttrs` & prune newly-`NO_UNWIND` cleanup landing pads BEFORE Round-2 inlining so
            // callers (`intern_predicate`/`intern_ty`/`mk_args`/`mk_type_list`) shed dead lpads and inline cleanly!
            timing::phase("2 clean up", t_mid);
            let t_r2 = Instant::now();
            if !bisect.skip_attrs {
                let (mid_attrs, _, _) = attrs::analyze_and_prune_tracking_opts(&mut fns, m, false);
                fn_attrs = mid_attrs;
            }
            let cgscc_r2 = inline::CgsccCtx {
                vt_opt,
                rodata_opt,
                ro_data_opt: ro_mid_opt,
                fn_attrs_opt: (!bisect.skip_attrs).then_some(fn_attrs.as_slice()),
                mem_ids,
                opt_mode: cfg.opt_mode,
                full_cgscc: false,
                skip_mem2reg: bisect.skip_mem2reg,
                skip_sroa: bisect.skip_sroa,
                skip_sccp: bisect.skip_sccp,
                skip_gvn: bisect.skip_gvn,
                skip_mem_opt: bisect.skip_mem_opt,
            };
            let (inl2, mut mod2) =
                inline::run_round2_with_cgscc(&mut fns, m, &cfg, Some(fn_ranges_ref), Some(&cgscc_r2));
            stats.inlined_calls += inl2;
            timing::phase("2 inline, round 2", t_r2);

            // Wave 106 (`#2453` §2): Round-3 iterative CGSCC cleanup + surgical hot-loop inline at `-O3`/`-O4`!
            // Cleans up ONLY Round-2-modified functions (`sroa -> mem2reg -> mem_opt -> sccp -> gvn(1)`), runs
            // a second `ipsccp` sweep, then runs Round 3 to inline any newly devirtualized or shrunk hot callees!
            if (inl2 > 0 || ipsccp_mid > 0) && matches!(cfg.opt_mode, 3 | 4) {
                let t_r3 = Instant::now();
                if inl2 > 0 {
                    let fn_attrs_opt = (!bisect.skip_attrs).then_some(fn_attrs.as_slice());
                    let mod2_ref: &[bool] = &mod2;
                    let fns_raw = DisjointMut::new(&mut fns);
                    pool.for_each_claimed(n_funcs, 8, |idx| {
                        let fid = lpt_ref[idx];
                        if !mod2_ref[fid] {
                            return;
                        }
                        // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread.
                        let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
                        if f.is_cold || inline::is_cold_diag_caller_name(&f.name) {
                            return;
                        }
                        let has_live_slots = f.slots.iter().any(|s| !s.dead);
                        if !bisect.skip_mem2reg && has_live_slots {
                            mem2reg::run(f);
                        }
                        if !bisect.skip_mem_opt {
                            mem_opt::lower_mem_intrinsics(f, mem_ids, cfg.opt_mode);
                        }
                        if !bisect.skip_sroa && has_live_slots {
                            for _ in 0..2 {
                                if sroa::run_with_attrs(f, fn_attrs_opt) == 0 {
                                    break;
                                }
                                if bisect.skip_mem2reg || mem2reg::run(f) == 0 {
                                    break;
                                }
                            }
                        }
                        if !bisect.skip_sccp {
                            sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_mid_opt);
                        }
                        if !bisect.skip_mem_opt {
                            mem_opt::run_with_attrs_and_ro(f, fn_attrs_opt, ro_mid_opt);
                        }
                        if !bisect.skip_gvn && f.inst_count() <= 1600 {
                            if gvn::run_with_attrs(f, 1, fn_attrs_opt) && !bisect.skip_sccp {
                                sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_mid_opt);
                            }
                        }
                    });
                }
                if !bisect.skip_sccp {
                    sccp::run_ipsccp(&mut fns, m, Some(fn_ranges_ref), vt_opt, rodata_opt, ro_mid_opt, 2);
                }
                if !bisect.skip_attrs {
                    let (r3_attrs, _, _) = attrs::analyze_and_prune_tracking_opts(&mut fns, m, false);
                    fn_attrs = r3_attrs;
                }
                let cgscc_r3 = inline::CgsccCtx {
                    vt_opt,
                    rodata_opt,
                    ro_data_opt: ro_mid_opt,
                    fn_attrs_opt: (!bisect.skip_attrs).then_some(fn_attrs.as_slice()),
                    mem_ids,
                    opt_mode: cfg.opt_mode,
                    full_cgscc: false,
                    skip_mem2reg: bisect.skip_mem2reg,
                    skip_sroa: bisect.skip_sroa,
                    skip_sccp: bisect.skip_sccp,
                    skip_gvn: bisect.skip_gvn,
                    skip_mem_opt: bisect.skip_mem_opt,
                };
                let (inl3, mod3) =
                    inline::run_round2_with_cgscc(&mut fns, m, &cfg, Some(fn_ranges_ref), Some(&cgscc_r3));
                stats.inlined_calls += inl3;
                for (m2, m3) in mod2.iter_mut().zip(mod3.iter()) {
                    *m2 |= *m3;
                }
                timing::phase("2 inline, round 3", t_r3);
            }
            inlined_r1_vec = inlined_r1;
            inlined_r2 = mod2;
        } else if cfg.opt_mode == 2 && !bisect.skip_sccp {
            sccp::run_ipsccp(&mut fns, m, Some(fn_ranges_ref), vt_opt, rodata_opt, ro_mid_opt, 2);
        }
    }
    stats.inline_ms = t_inl.elapsed().as_secs_f64() * 1000.0;
    dump::all(&fns, "inline");

    timing::census("inlined", &fns);
    let t_attrs = Instant::now();
    // Finalize full `FnAttrs` (including interprocedural `no_capture` + `sret_copy` at `-O2`+) & prune dead lpads!
    if !bisect.skip_attrs {
        let (post_attrs, _, p_post) = attrs::analyze_and_prune_tracking_opts(&mut fns, m, cfg.opt_mode >= 2);
        fn_attrs = post_attrs;
        pruned_post = p_post;
    }

    // Stage 3: Post-inline parallel mid-end + loop optimizations + intra-function block layout.
    timing::phase("2.5 attributes", t_attrs);
    let t_mid = Instant::now();
    let vec_cnt = AtomicUsize::new(0);
    let bce_cnt = AtomicUsize::new(0);
    let tce_cnt = AtomicUsize::new(0);
    // Wave 118 (`#2733` §3): Detach `ro_data_init` (O(1), zero-rescan) and run `I-07`/`I-09c` setup
    // (`alloc_opt::run_pre_rodata`) STRICTLY POST-INLINING so `CONCORDE_SLAB_ALLOC=1` never blocks Stage 2
    // inlining (recovers all `11,732` inlines on `rustc`!), while keeping newly appended mutable slab/MT bytes
    // strictly outside `ro_data_post`'s immutable `ro_items`!
    let ro_parts = ro_data_init.map(sccp::ReadOnlyData::into_parts);
    let pre_alloc = if cfg.opt_mode >= 2 {
        alloc_opt::run_pre_rodata(&mut fns, m, cfg.opt_mode, cfg.target, cfg.elf_lib)
    } else {
        alloc_opt::PreAllocCtx::default()
    };
    let rodata_opt = (!bisect.skip_rodata && !m.rodata.is_empty()).then_some(m.rodata.as_slice());
    let ro_data_post = ro_parts.map(|p| p.bind(m.data.as_slice()));
    let ro_post_opt = ro_data_post.as_ref().filter(|d| !d.is_empty());
    let fn_attrs_opt = (!bisect.skip_attrs).then_some(fn_attrs.as_slice());
    // Stage 2.74 (`I-12b`): 32B/iter (`2× V128`) `VecTbl` SIMD DFA Byte-Scan Loop Rewriter!
    // Runs BEFORE Stage 2.75 `partial_eval` (which collapses multi-range byte-class cascades into 128-bit
    // shift masks) so `rustc_lexer` / JSON / ident / comment byte-scan loops get rewritten straight into
    // 32B/iter NEON `tbl` / SSSE3 `pshufb` FIRST, while `partial_eval` still optimizes the `<= 15B` scalar tail!
    if !bisect.skip_loop_opt && cfg.opt_mode >= 2 && cfg.vectorize {
        let supports_vectbl = cfg.target != OptTarget::X86_64Linux;
        if supports_vectbl {
            let fns_dfa_raw = DisjointMut::new(&mut fns);
            pool.for_each_claimed(n_funcs, 8, |idx| {
                let fid = lpt_ref[idx];
                // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread.
                let slot = unsafe { fns_dfa_raw.get_mut(fid) };
                let Some(f) = slot.as_mut() else { return };
                if f.is_cold || f.blocks.len() < 3 {
                    return;
                }
                let feat = FnFeatures::scan(f);
                if !feat.contains(FnFeatures::HAS_CYCLE | FnFeatures::HAS_I8_LOAD) {
                    return;
                }
                let dfa = check::pass(f, "simd_dfa.pre", |f| {
                    prefetch::rewrite_byte_scan_loops_to_simd_dfa_for_target(f, true)
                });
                if dfa.loops_rewritten > 0 {
                    vec_cnt.fetch_add(dfa.loops_rewritten, Ordering::Relaxed);
                    mark_simd_dfa_tails_vec_done(f);
                }
            });
        }
    }
    // Stage 2.745 (`P2-2 I-04b`): Provenance-checked closed-world AoS->SoA / Hot-Cold Splitting
    // (default-ON at `-O3`+, `CONCORDE_NO_DATA_TRANSMUTE=1` escape hatch; atomic rollback on verify failure).
    if cfg.opt_mode >= 3 {
        let _dt_stats = data_transmute::run_module(&mut fns, m, cfg.opt_mode, fn_attrs_opt);
    }
    // Stage 2.75 (`I-17` + `I-07`/`I-08`/`I-09`): Futamura Partial Evaluation + Compiler-Allocator Co-Design
    // (heap-to-stack promotion, dynamic SBO fast-path, & thread-escape atomic elision BEFORE Stage 3 SROA/Mem2Reg!).
    let (_pe_stats, pe_pending_ro) = if cfg.opt_mode >= 2 {
        partial_eval::run_pre_stage3_for_target(&mut fns, fn_attrs_opt, rodata_opt, ro_post_opt, alloc_opt::is_speed_o3_mode(cfg.opt_mode), cfg.target)
    } else {
        (Default::default(), Vec::new())
    };
    let alloc_st = if cfg.opt_mode >= 2 {
        alloc_opt::run_pre_stage3(&mut fns, m, fn_attrs_opt, cfg.opt_mode, cfg.elf_lib, pre_alloc)
    } else {
        Default::default()
    };
    let slab_pin_meta = alloc_st.slab_pin_meta;
    let inlined_r1_ref: &[bool] = &inlined_r1_vec;
    let pruned_s15_ref: &[bool] = &pruned_s15;
    let inlined_r2_ref: &[bool] = &inlined_r2;
    let pruned_post_ref: &[bool] = &pruned_post;
    let cold_fns: Vec<bool> = (0..n_funcs)
        .map(|i| {
            fns[i].as_ref().is_some_and(|f| f.is_cold)
                || (m.fn_hints.get(i).copied().unwrap_or(0) & concorde_codegen::ir::FN_HINT_COLD) != 0
                || m.names.get(i).is_some_and(|s| inline::is_cold_symbol_name(s))
        })
        .collect();
    let cold_fns_ref: &[bool] = &cold_fns;
    let imports_ref: &[String] = &m.imports;
    // Wave 133 (`P1-3` True CPU+GPU Concurrent Overlap): Pack & commit small acyclic functions asynchronously
    // to Metal GPU BEFORE Stage 3 CPU begins, so the GPU executes `sccp + instcombine + dce` concurrently with
    // the 16 P-cores optimizing big/cyclic functions (`CONCORDE_NO_GPU_BATCH=1` / `CONCORDE_UNITS=no-gpu` opt-out).
    let gpu_in_flight = if cfg.opt_mode >= 2 && !bisect.skip_sccp && !bisect.skip_gvn {
        gpu_batch::begin_small_fns_gpu(&fns)
    } else {
        None
    };
    // Wave 125 (`#3076`): `I-10` ROB-aware automatic prefetching is ON BY DEFAULT at `-O3`+ (opt-out via
    // `CONCORDE_PREFETCH=0|off|false|no` or `CONCORDE_NO_PREFETCH=1`; opt-in at `-O2` via `CONCORDE_PREFETCH=1`).
    let run_prefetch = alloc_opt::prefetch_enabled_for_opt_mode(cfg.opt_mode);
    let opt_one_stage3 = |fid: usize, f: &mut SsaFn, gpu_fast: bool| {
        let _t = timing::function("3: middle", f);
        let stamp_ret_bools = |f: &mut SsaFn| {
            if !any_ret_bool && fn_attrs_opt.is_none() {
                return;
            }
            for b in &f.blocks {
                for inst in &b.insts {
                    if let Inst::Call(ci) = inst
                        && let ir::CallTarget::Direct(cid) = ci.target
                    {
                        if any_ret_bool && ret_bool_ref.get(cid as usize).copied().unwrap_or(false) {
                            for &(reg, rty, rv) in &ci.rets {
                                if reg == ir::AbiReg::Gpr(0) && matches!(rty, ir::Ty::I8 | ir::Ty::I32 | ir::Ty::I64) {
                                    f.ret_bool_vals.insert(rv);
                                }
                            }
                        }
                        if fn_attrs_opt
                            .and_then(|a| a.get(cid as usize))
                            .is_some_and(|ca| ca.returns_nonnull())
                        {
                            for &(reg, rty, rv) in &ci.rets {
                                if reg == ir::AbiReg::Gpr(0) && matches!(rty, ir::Ty::Ptr | ir::Ty::I64) {
                                    f.nonnull.insert(rv);
                                }
                            }
                        }
                    }
                }
            }
        };
        stamp_ret_bools(f);
        // Post-inline `mem2reg -> lower_mem_intrinsics -> (sroa(with copy-elision) -> mem2reg)x2` eliminates
        // `Arena::alloc` 56B/64B stack bounces AND unlocks cross-crate struct/slice/Option/Iter scalarization!
        // Only treat mid-round work as already done when `fid` actually ran mid-round (`touched_mid`) AND was not
        // modified by Round-2 inlining or post-inline lpad pruning (and still re-run `sroa` if live slots remain so
        // post-Round-2 `FnAttrs` unlock copy-elision just like `-O2`!).
        let has_live_slots = f.slots.iter().any(|s| !s.dead);
        let touched_mid = ran_mid_round
            && !f.is_cold
            && !inline::is_cold_diag_caller_name(&f.name)
            && (inlined_r1_ref.get(fid).copied().unwrap_or(false)
                || pruned_s15_ref.get(fid).copied().unwrap_or(false));
        let modified_after_mid = !touched_mid
            || inlined_r2_ref.get(fid).copied().unwrap_or(true)
            || pruned_post_ref.get(fid).copied().unwrap_or(false);
        let needs_post_sroa = modified_after_mid || has_live_slots;
        let mut s_tot = 0usize;
        let mut p_tot = 0usize;
        let mut cfg_cache: Option<(ir::DomTree, Vec<Vec<ir::BlockId>>)> = None;
        if needs_post_sroa {
            if !bisect.skip_mem2reg && has_live_slots {
                p_tot = mem2reg::run(f);
            }
            if cfg.opt_mode >= 1 && !bisect.skip_mem_opt && modified_after_mid {
                mem_opt::lower_mem_intrinsics(f, mem_ids, cfg.opt_mode);
            }
            if !bisect.skip_sroa && has_live_slots {
                for _ in 0..2 {
                    let s = sroa::run_with_attrs_cached(f, fn_attrs_opt, &mut cfg_cache);
                    if s == 0 {
                        break;
                    }
                    s_tot += s;
                    if bisect.skip_mem2reg {
                        break;
                    }
                    let p = mem2reg::run(f);
                    p_tot += p;
                    if p == 0 {
                        break;
                    }
                    cfg_cache = None;
                }
            }
            if s_tot > 0 {
                sroa_cnt.fetch_add(s_tot, Ordering::Relaxed);
            }
            if p_tot > 0 {
                prom_cnt.fetch_add(p_tot, Ordering::Relaxed);
            }
        }
        let rounds = if gpu_fast {
            1
        } else if alloc_opt::is_speed_o3_mode(cfg.opt_mode) && !f.is_cold {
            3
        } else if cfg.opt_mode >= 2 && !f.is_cold {
            2
        } else {
            1
        };
        let mut need_final_cleanup = false;
        let mut did_loop_opt_change = false;
        let mut feat = FnFeatures::scan(f);
        for r in 0..rounds {
            if r > 0 {
                feat = FnFeatures::scan(f);
            }
            let mut ch = false;
            let skip_redundant_r0 = r == 0 && !modified_after_mid && s_tot == 0 && p_tot == 0;
            let ub_ch = cfg.opt_mode >= 2
                && feat.has(FnFeatures::HAS_TRAP_OR_UNREACH | FnFeatures::HAS_MEM_OP)
                && check::pass(f, "ub", |f| ub::run(f, false));
            if ub_ch {
                cfg_cache = None;
            }
            ch |= ub_ch;
            if !skip_redundant_r0 || ub_ch {
                if !bisect.skip_sccp && sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_post_opt) {
                    ch = true;
                    cfg_cache = None;
                }
                if !bisect.skip_mem_opt && feat.has(FnFeatures::HAS_CALL) {
                    ch |= mem_opt::lower_mem_intrinsics(f, mem_ids, cfg.opt_mode);
                }
            }
            if !bisect.skip_gvn {
                ch |= gvn::run_with_attrs_cached(f, cfg.opt_mode, fn_attrs_opt, &mut cfg_cache);
            }
            if ch {
                feat = FnFeatures::scan(f);
            }
            let mem_ch = if !bisect.skip_mem_opt && cfg.opt_mode >= 2 && feat.has(FnFeatures::HAS_MEM_OP) {
                mem_opt::run_with_attrs_and_ro_cached(f, fn_attrs_opt, ro_post_opt, &mut cfg_cache)
            } else {
                false
            };
            // When `mem_opt` forwards `sret_copy`/`field_once_written`/`RLE` loads in `r == 0`, fold & CSE them via
            // `sccp + gvn` BEFORE `loop_opt` runs `ranges -> vectorize -> unroll -> loop_rotation` so `ranges` and
            // `vectorize` see 100% clean SSA bounds before loop shapes are rotated or unrolled!
            let mut post_mem_ch = false;
            let mut ran_post_mem_gvn = false;
            if r == 0 && mem_ch && cfg.opt_mode >= 2 {
                if !bisect.skip_sccp && sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_post_opt) {
                    post_mem_ch = true;
                    cfg_cache = None;
                }
                if !bisect.skip_gvn {
                    post_mem_ch |= gvn::run_with_attrs_cached(f, cfg.opt_mode, fn_attrs_opt, &mut cfg_cache);
                    ran_post_mem_gvn = true;
                }
            }
            if mem_ch || post_mem_ch {
                feat = FnFeatures::scan(f);
            }
            let mut dirty_after_gvn = mem_ch && !ran_post_mem_gvn;
            // Fields beside arrays that are indexed, as values: the counter of `for x in [a, b, c]`.
            // Tables that are copied to the stack to be read there: the constant itself.
            if cfg.opt_mode >= 2
                && !bisect.skip_mem2reg
                && !bisect.skip_gvn
                && !bisect.skip_sccp
                && feat.has(FnFeatures::HAS_SLOTS)
            {
                let clean = |g: &mut SsaFn| {
                    mem2reg::run(g);
                    sccp::run_with_all_data(g, vt_opt, rodata_opt, ro_post_opt);
                    gvn::run_with_attrs(g, cfg.opt_mode, fn_attrs_opt);
                };
                let constant = |kind, off: i64, len| match kind {
                    ir::GlobalKind::Rodata(o) => {
                        off >= 0 && rodata_opt.is_some_and(|r| o as i64 + off + len <= r.len() as i64)
                    }
                    ir::GlobalKind::Data(o) => ro_post_opt.is_some_and(|d| d.never_written(o, off, len)),
                    _ => false,
                };
                if check::pass(f, "split", |f| split::run(f, constant, clean)) {
                    post_mem_ch = true;
                    dirty_after_gvn = true;
                    cfg_cache = None;
                    if !bisect.skip_sroa && sroa::run_with_attrs(f, fn_attrs_opt) > 0 {
                        mem2reg::run(f);
                        gvn::run_with_attrs_cached(f, cfg.opt_mode, fn_attrs_opt, &mut cfg_cache);
                        dirty_after_gvn = false;
                    }
                    feat = FnFeatures::scan(f);
                }
            }
            // `ranges` (in `gvn`) has used what unreachable arms say about their conditions.
            if cfg.opt_mode >= 2
                && feat.contains(FnFeatures::MULTI_BLOCK | FnFeatures::HAS_TRAP_OR_UNREACH)
                && check::pass(f, "ub.arms", |f| ub::run(f, true))
            {
                post_mem_ch |= sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_post_opt);
                dirty_after_gvn = true;
                cfg_cache = None;
                feat = FnFeatures::scan(f);
            }
            // Wave 123 (`#3011` §1): I-12b 32B/iter (`2× V128`) `VecTbl` SIMD DFA byte-scan loop rewriter!
            // Runs right before `loop_opt` (after `gvn`/`ranges`/`ub` clean up bounds checks, before `rotate`
            // turns top-tested byte-scan loops into bottom-tested form; strictly idempotent).
            if !bisect.skip_loop_opt
                && cfg.opt_mode >= 2
                && cfg.vectorize
                && !f.is_cold
                && f.blocks.len() >= 3
                && feat.contains(FnFeatures::HAS_CYCLE | FnFeatures::HAS_I8_LOAD)
            {
                let supports_vectbl = cfg.target != OptTarget::X86_64Linux;
                let dfa = check::pass(f, "simd_dfa", |f| {
                    prefetch::rewrite_byte_scan_loops_to_simd_dfa_with_features(f, feat, supports_vectbl)
                });
                if dfa.loops_rewritten > 0 {
                    vec_cnt.fetch_add(dfa.loops_rewritten, Ordering::Relaxed);
                    mark_simd_dfa_tails_vec_done(f);
                    post_mem_ch = true;
                    dirty_after_gvn = true;
                    did_loop_opt_change = true;
                    cfg_cache = None;
                    feat = FnFeatures::scan(f);
                }
            }
            dump::stage(f, "before loop_opt");
            let mut ls_changed = false;
            if !bisect.skip_loop_opt && cfg.opt_mode >= 2 && feat.has(FnFeatures::HAS_CYCLE | FnFeatures::HAS_CALL) {
                let ls = loop_opt::run_with_attrs_and_ro(f, &cfg, fn_attrs_opt, ro_post_opt);
                ls_changed = ls.changed;
                if ls_changed {
                    cfg_cache = None;
                }
                did_loop_opt_change |= ls_changed;
                vec_cnt.fetch_add(ls.vectorized_loops, Ordering::Relaxed);
                bce_cnt.fetch_add(ls.bce_removed, Ordering::Relaxed);
                tce_cnt.fetch_add(ls.tce_applied, Ordering::Relaxed);
                dump::stage(f, "after loop_opt");
                // An array on the stack that a loop went through may be read and written at known places now.
                if ls.unrolled > 0 && !bisect.skip_sroa && !bisect.skip_mem2reg && f.slots.iter().any(|s| !s.dead) {
                    if !bisect.skip_gvn {
                        gvn::run_with_attrs_cached(f, cfg.opt_mode, fn_attrs_opt, &mut cfg_cache);
                    }
                    if sroa::run_with_attrs(f, fn_attrs_opt) > 0 {
                        // `sroa` calls `mem_opt::elide_copies -> sink_hot_copy_to_cold_branch` (may add blocks).
                        cfg_cache = None;
                        mem2reg::run(f);
                        if !bisect.skip_sccp && sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_post_opt) {
                            cfg_cache = None;
                        }
                    }
                }
            }
            let post_gvn_ch = mem_ch || post_mem_ch || ls_changed;
            ch |= post_gvn_ch;
            need_final_cleanup = dirty_after_gvn || ls_changed;
            if !ch || (!ls_changed && !post_mem_ch) || (!post_gvn_ch && f.blocks.len() == 1) {
                break;
            }
        }
        if !bisect.skip_loop_opt && has_possible_cycle(f) && loop_opt::finish(f, &cfg) {
            need_final_cleanup = true;
            did_loop_opt_change = true;
            cfg_cache = None;
        }
        if cfg.opt_mode >= 2 && need_final_cleanup {
            if !bisect.skip_sccp && sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_post_opt) {
                cfg_cache = None;
            }
            if did_loop_opt_change {
                stamp_ret_bools(f);
            }
            if !bisect.skip_gvn && gvn::run_with_attrs_cached(f, cfg.opt_mode, fn_attrs_opt, &mut cfg_cache) {
                if !bisect.skip_sccp && sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_post_opt) {
                    gvn::fold_const_terminators(f);
                    gvn::dce(f);
                }
            }
        }
        let post_feat = FnFeatures::scan(f);
        if cfg.vectorize
            && cfg.opt_mode >= 2
            && !f.is_cold
            && post_feat.has(FnFeatures::HAS_LOAD | FnFeatures::HAS_STORE | FnFeatures::HAS_VEC | FnFeatures::HAS_FLOAT)
            && vectorize::run_straight_with_features(f, cfg.target, post_feat) > 0
            && !bisect.skip_loop_opt
            && post_feat.has(FnFeatures::HAS_CYCLE)
        {
            // Wave 118 (`#2755` §2): Hoist SLP-generated loop-invariant `VecSplat`/`VecConst`/`VecInsert`
            // (e.g. `dup.16b v17, w22` in `hashbrown` SwissTable probe loops!) straight into the preheader!
            loop_opt::licm_only(f, fn_attrs_opt, ro_post_opt);
        }
        // `I-10` Automatic Software-Pipelined & Group Prefetching (default-ON at `-O3`+, opt-in at `-O2` via `CONCORDE_PREFETCH=1`).
        if run_prefetch
            && !f.is_cold
            && post_feat.has(FnFeatures::HAS_CYCLE)
            && post_feat.has(FnFeatures::HAS_LOAD | FnFeatures::HAS_STORE | FnFeatures::HAS_VEC)
        {
            let pf_target = match cfg.target {
                OptTarget::Arm64Macos => prefetch::PrefetchTarget::Arm64Apple,
                OptTarget::Arm64Linux => prefetch::PrefetchTarget::Arm64Generic,
                OptTarget::X86_64Linux | OptTarget::X86_64Macos => prefetch::PrefetchTarget::X86_64,
            };
            let pf_cfg = prefetch::PrefetchConfig::for_target(pf_target);
            prefetch::emit_ssa_prefetches_for_fn_with_features(f, post_feat, &pf_cfg, fn_attrs_opt, |ptr, off, acc, loc| {
                Some(ir::Inst::Prefetch {
                    ptr,
                    off,
                    write: matches!(acc, prefetch::PrefetchAccess::Write),
                    locality: loc.as_u8(),
                })
            });
        }
        // Last of all: nothing below reads what a comparison is about.
        if cfg.opt_mode >= 2
            && !f.is_cold
            && post_feat.has(FnFeatures::MULTI_BLOCK)
            && post_feat.has(FnFeatures::HAS_SWITCH | FnFeatures::HAS_ICMP_OR_OVF | FnFeatures::HAS_SELECT)
            && classes::finish(f)
            && !bisect.skip_gvn
        {
            if gvn::fold_const_terminators(f) {
                gvn::dce(f);
            }
        }
        if did_loop_opt_change {
            stamp_ret_bools(f);
        }
        if !bisect.skip_layout {
            layout::order_blocks_with_cold(f, cold_fns_ref, imports_ref);
        }
    };
    // Pass 3a: 16 P-cores optimize all big/cyclic functions concurrently while Metal GPU runs small acyclic fns!
    {
        let fns_raw = DisjointMut::new(&mut fns);
        let gpu_claimed_ref: &[bool] = gpu_in_flight.as_ref().map_or(&[], |b| b.gpu_claimed());
        pool.for_each_claimed(n_funcs, 4, |idx| {
            let fid = lpt_ref[idx];
            if gpu_claimed_ref.get(fid).copied().unwrap_or(false) {
                return;
            }
            // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread and disjoint from GPU-claimed fids.
            let slot = unsafe { fns_raw.get_mut(fid) };
            let Some(f) = slot.as_mut() else { return };
            opt_one_stage3(fid, f, false);
        });
    }
    // Pass 3b: Await Metal GPU completion, release GPU lock, parallel-unpack, and run lightweight cleanup on GPU fns.
    if let Some(in_flight) = gpu_in_flight {
        let claimed_fids: Vec<usize> = in_flight
            .gpu_claimed()
            .iter()
            .enumerate()
            .filter_map(|(fid, &c)| c.then_some(fid))
            .collect();
        let gpu_pipe = gpu_batch::finish_small_fns_gpu(in_flight, &mut fns);
        if !claimed_fids.is_empty() {
            let fns_raw = DisjointMut::new(&mut fns);
            let claimed_ref: &[usize] = &claimed_fids;
            let pure_ref: &[bool] = &gpu_pipe.pure_complete;
            pool.for_each_claimed(claimed_ref.len(), 8, |ci| {
                let fid = claimed_ref[ci];
                // SAFETY: `claimed_ref` holds strictly distinct `fid`s.
                let slot = unsafe { fns_raw.get_mut(fid) };
                let Some(f) = slot.as_mut() else { return };
                opt_one_stage3(fid, f, pure_ref.get(fid).copied().unwrap_or(false));
            });
        }
    }
    drop(ro_data_post);
    if !pe_pending_ro.is_empty() {
        partial_eval::commit_rodata_luts(&mut fns, m, pe_pending_ro);
    }
    stats.sroa_slots = sroa_cnt.load(Ordering::Relaxed);
    stats.promoted_slots = prom_cnt.load(Ordering::Relaxed);
    stats.vectorized_loops = vec_cnt.load(Ordering::Relaxed);
    stats.bce_removed = bce_cnt.load(Ordering::Relaxed);
    stats.tce_applied = tce_cnt.load(Ordering::Relaxed);
    stats.mid_opt_ms = t_mid.elapsed().as_secs_f64() * 1000.0;
    timing::phase("3 middle", t_mid);
    timing::census("optimized", &fns);

    dump::all(&fns, "final");
    // Stage 3.5: Optional post-mid-end hook (Wave 65 SOTA superoptimizer directly on native `SsaFn`s).
    post_mid_hook(&mut fns, &cfg);
    check::finish(&fns);

    // Stage 4: BOLT-style hot/cold `__TEXT.__text` function layout order (+ `FN_HINT_PGO_HOT` ribbon marks).
    if cfg.hot_cold_layout && !bisect.skip_layout {
        layout::apply_func_order_with_ranges(&fns, m, Some(fn_ranges_ref));
    }

    // Stage 5: Parallel native backend (ARM64 Mach-O/ELF or x86_64 SysV AMD64 ELF).
    let t_back = Instant::now();
    let time_back = timing::on();
    let mut native: Vec<Option<NativeFn>> = vec![None; n_funcs];
    let native_cnt = AtomicUsize::new(0);
    let target = cfg.target;
    let run_peep = !bisect.skip_peep;
    let run_sched = !bisect.skip_sched && cfg.opt_mode >= 2;
    // Compute `canon` ONCE for Trace Allocation, IPRA, and `I-02` Context Pinning (zero duplicate 236k-fn scan!).
    let t_canon = time_back.then(Instant::now);
    let canon_opt = (cfg.opt_mode >= 2).then(|| inline::compute_canon_of(m, &fns));
    let canon_ms = t_canon.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    // Wave 132 (`P2-3`): Default-ON `-O3` ARM64 Interprocedural Trace Allocation (caller-matched arg alignment +
    // depth-disjoint caller-saved banks; `CONCORDE_NO_TRACE_ALLOC=1` opt-out; 0 overhead on non-cluster/cold fns).
    let t_ta = time_back.then(Instant::now);
    let mut trace_undo = canon_opt
        .as_deref()
        .map(|canon| {
            trace_alloc::run_trace_allocation_module_tracked(
                pool,
                &mut fns,
                m,
                fn_ranges_ref,
                canon,
                fn_attrs_opt,
                cfg.opt_mode,
                target,
                |fid| bisect.allow_native_fid(fid),
            )
            .1
        })
        .unwrap_or_default();
    let ta_ms = t_ta.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    // `I-02` Interprocedural Triple-Register Context Register Pinning (ARM64 `x28`/`x27`/`x26` + x86_64 `r15`/`r14`/`r13`):
    // Wave 118 (`#2766`): ON BY DEFAULT at `-O3`+ (`~32 ms` on 236k fns via `analyze_context_pinning_multi_with_pool`,
    // `-4.03M` insns!), opt-out via `CONCORDE_CONTEXT_PIN=0`, opt-in at `-O2` via `CONCORDE_CONTEXT_PIN=1`!
    let t_ctx = time_back.then(Instant::now);
    let enable_ctx_pin = match std::env::var("CONCORDE_CONTEXT_PIN").ok().as_deref() {
        Some(s)
            if s.eq_ignore_ascii_case("0")
                || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off")
                || s.eq_ignore_ascii_case("no") =>
        {
            false
        }
        Some(_) => cfg.opt_mode >= 2,
        None => alloc_opt::is_speed_o3_mode(cfg.opt_mode),
    };
    let mut ctx_pin_state = canon_opt.as_deref().filter(|_| enable_ctx_pin).map(|canon| {
        use concorde_codegen::ir::RelocTarget;
        use concorde_codegen::opcodes::{OP_CALL, OP_FUNCADDR, OP_TAILCALL};
        let mut exports: Vec<u32> = Vec::with_capacity(m.exports.len() + 2);
        exports.push(m.entry_func);
        for &(_, fid) in &m.exports {
            exports.push(fid);
        }
        if let Some((pfid, _)) = m.personality {
            exports.push(pfid.0);
        }
        let mut addr_taken: Vec<u32> = Vec::new();
        for rel in m.relocs.iter().chain(m.tdata_relocs.iter()) {
            if let RelocTarget::Func(fid) = rel.target {
                addr_taken.push(fid.0);
            }
        }
        let ops = m.ops.as_slice();
        const CHUNK: usize = 512;
        let n_chunks = n_funcs.div_ceil(CHUNK);
        let chunk_res: Vec<std::sync::Mutex<Vec<u32>>> =
            (0..n_chunks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let fns_ref: &[Option<SsaFn>] = &fns;
        pool.for_each_claimed(n_chunks, 2, |ci| {
            let start = ci * CHUNK;
            let end = (start + CHUNK).min(n_funcs);
            let mut local_at: Vec<u32> = Vec::new();
            for fid in start..end {
                if !bisect.allow_native_fid(fid) {
                    local_at.push(fid as u32);
                    local_at.push(canon[fid]);
                }
                if canon[fid] as usize != fid {
                    local_at.push(fid as u32);
                    local_at.push(canon[fid]);
                }
                if fns_ref[fid].is_none()
                    && let Some(&(st, en)) = fn_ranges_ref.get(fid)
                    && en > st
                {
                    for op in &ops[st as usize..en as usize] {
                        if matches!(op.code, OP_CALL | OP_TAILCALL | OP_FUNCADDR) && (op.a as usize) < n_funcs {
                            local_at.push(op.a);
                            local_at.push(canon[op.a as usize]);
                        }
                    }
                }
            }
            if !local_at.is_empty() {
                *chunk_res[ci].lock().unwrap_or_else(|e| e.into_inner()) = local_at;
            }
        });
        for mtx in chunk_res {
            addr_taken.extend(mtx.into_inner().unwrap_or_else(|e| e.into_inner()));
        }
        let pin_regs = match target {
            OptTarget::Arm64Macos | OptTarget::Arm64Linux => prefetch::PinnedAbiReg::triple_arm64(),
            OptTarget::X86_64Linux | OptTarget::X86_64Macos => prefetch::PinnedAbiReg::triple_x64(),
        };
        let p = prefetch::analyze_context_pinning_with_slab(
            Some(pool),
            &fns,
            &exports,
            &addr_taken,
            &pin_regs,
            slab_pin_meta,
        );
        p.print_stats_if_env();
        (p, canon.to_vec())
    });
    let ctx_ms = t_ctx.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    // Small callees first, so that a caller's register allocation knows what their code overwrites (ARM64 + x86-64 IPRA).
    let t_ipra = time_back.then(Instant::now);
    let ipra = canon_opt.as_ref().map(|canon| {
        let order = ipra::Order::of_program(pool, &fns, canon);
        let clobbers = ipra::Clobbers::new(&order, canon.clone());
        (order, clobbers)
    });
    let ipra_ms = t_ipra.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    let clobbers = ipra.as_ref().map(|(_, c)| c);
    let compile_one = |f: &SsaFn, pin_opt: Option<&prefetch::ContextPinPlan>| -> Option<NativeFn> {
        let _t = timing::function("5: back end", f);
        match target {
            OptTarget::Arm64Macos => {
                if let Some(pin) = pin_opt {
                    emit_a64::compile_fn_for_target_with_context_pin(
                        f,
                        emit_a64::A64Target::Macos,
                        run_peep,
                        run_sched,
                        clobbers,
                        Some(pin),
                    )
                } else {
                    emit_a64::compile_fn_for_target_with_opts(f, emit_a64::A64Target::Macos, run_peep, run_sched, clobbers)
                }
            }
            OptTarget::Arm64Linux => {
                let t = if cfg.elf_lib { emit_a64::A64Target::LinuxLib } else { emit_a64::A64Target::Linux };
                if let Some(pin) = pin_opt {
                    emit_a64::compile_fn_for_target_with_context_pin(f, t, run_peep, run_sched, clobbers, Some(pin))
                } else {
                    emit_a64::compile_fn_for_target_with_opts(f, t, run_peep, run_sched, clobbers)
                }
            }
            OptTarget::X86_64Linux | OptTarget::X86_64Macos => {
                let macos = target == OptTarget::X86_64Macos;
                let t = x64::X64Target { macos, lib: cfg.elf_lib && !macos, features: cfg.x64_features };
                if let Some(pin) = pin_opt {
                    x64::compile_fn_with_context_pin(f, &t, clobbers, Some(pin))
                } else {
                    x64::compile_fn_with(f, &t, clobbers)
                }
            }
        }
    };
    // Wave 132/136 (`P1-3` Phase 3 / `W136-04`): Batched Apple Silicon Metal GPU ARM64 codegen for
    // `1..=32`-block leaf & tail-call functions (exact caller-saved clobber mask, or `RegSet::ALL`
    // when `has_tail_call` is true; `CONCORDE_NO_GPU_CODEGEN=1` opt-out).
    let t_gpucg = time_back.then(Instant::now);
    let mut gpu_cg_done = vec![false; n_funcs];
    let mut gpu_cg_count = 0usize;
    if matches!(target, OptTarget::Arm64Macos | OptTarget::Arm64Linux) {
        let is_macos = target == OptTarget::Arm64Macos;
        let gpu_cg = gpu_batch::codegen_small_leaf_fns_pipeline_for_target(&fns, is_macos, |fid| {
            bisect.allow_native_fid(fid)
                && ctx_pin_state.as_ref().is_none_or(|(p, ..)| !ctx_pin_has_any_role(p, fid))
        });
        gpu_cg_count = gpu_cg.compiled.len();
        for (fid, nf, clobber_gpr, has_tail_call) in gpu_cg.compiled {
            if fid < n_funcs {
                native[fid] = Some(nf);
                gpu_cg_done[fid] = true;
                native_cnt.fetch_add(1, Ordering::Relaxed);
                if let Some(c) = clobbers {
                    let set = if has_tail_call {
                        ipra::RegSet::ALL
                    } else {
                        ipra::RegSet { gpr: clobber_gpr, fpr: 0 }
                    };
                    c.publish(fid as u32, set);
                }
            }
        }
    }
    let gpucg_ms = t_gpucg.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    let gpu_cg_done_ref: &[bool] = &gpu_cg_done;
    // Wave 127 (`FTLC #3`) + Wave 133 (`#3957`): Per-function `SsaFn` stream-release at ALL opt levels (`-O1`..`-O3`)!
    // Retains ONLY functions that may need Stage-5 repair (`trace_undo.needs_retained`, `ctx_pin_has_any_role`,
    // IPRA clear-callee waiters of retained fns, and rare fallback fns restored when `compile_one` returns `None`).
    // Immediately drops the other ~80%+ of `SsaFn`s right after emission (`-1.2+ GiB` peak RSS on `rustc-main` `-O3`!).
    let t_compile = time_back.then(Instant::now);
    let can_stream_release = std::env::var_os("CONCORDE_OPT_RUN").is_none();
    let has_repair_passes = ctx_pin_state.is_some() || trace_undo.is_active();
    let retain_ssa: Vec<AtomicBool> = if can_stream_release && has_repair_passes {
        let ctx_pin_ref = ctx_pin_state.as_ref().map(|(p, ..)| p);
        (0..n_funcs)
            .map(|fid| {
                let need = trace_undo.needs_retained(fid)
                    || ctx_pin_ref.is_some_and(|p| ctx_pin_has_any_role(p, fid));
                AtomicBool::new(need)
            })
            .collect()
    } else {
        Vec::new()
    };
    let released_cnt = AtomicUsize::new(0);
    {
        let fns_raw = DisjointMut::new(&mut fns);
        let nat_raw = DisjointMut::new(&mut native);
        let ctx_pin_ref = ctx_pin_state.as_ref().map(|(p, ..)| p);
        let canon_slice = canon_opt.as_deref().unwrap_or(&[]);
        let retain_ref: &[AtomicBool] = &retain_ssa;
        let compile = |fid: usize| {
            if gpu_cg_done_ref[fid] {
                if can_stream_release && (retain_ref.is_empty() || !retain_ref[fid].load(Ordering::Acquire)) {
                    // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread.
                    if unsafe { fns_raw.get_mut(fid) }.take().is_some() {
                        released_cnt.fetch_add(1, Ordering::Relaxed);
                    }
                }
                return;
            }
            if !bisect.allow_native_fid(fid) {
                return;
            }
            // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread.
            let slot = unsafe { fns_raw.get_mut(fid) };
            let retain = if !can_stream_release {
                true
            } else if retain_ref.is_empty() {
                false
            } else if retain_ref[fid].load(Ordering::Acquire) {
                true
            } else if let (Some(c), Some(f)) = (clobbers, slot.as_ref())
                && fn_waits_on_retained_ipra(f, fid as u32, canon_slice, c, retain_ref)
            {
                retain_ref[fid].store(true, Ordering::Release);
                true
            } else {
                false
            };
            let res = if !retain {
                let Some(f) = slot.take() else { return };
                let out = compile_one(&f, ctx_pin_ref);
                if out.is_none() {
                    *slot = Some(f);
                    if !retain_ref.is_empty() {
                        retain_ref[fid].store(true, Ordering::Release);
                    }
                } else {
                    released_cnt.fetch_add(1, Ordering::Relaxed);
                }
                out
            } else {
                let Some(f) = slot.as_ref() else { return };
                compile_one(f, ctx_pin_ref)
            };
            if let Some(nf) = res {
                native_cnt.fetch_add(1, Ordering::Relaxed);
                // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread.
                unsafe {
                    *nat_raw.get_mut(fid) = Some(nf);
                }
            }
        };
        match &ipra {
            Some((order, _)) => order.run(pool, |fid| compile(fid as usize)),
            None => pool.for_each_claimed(n_funcs, 4, |idx| compile(lpt_ref[idx])),
        }
    }
    let compile_ms = t_compile.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    // Wave 122 (`#2980`) + Wave 132 (`#3952`) + Wave 133 (`#3957`): Joint `(Trace-Alloc × Context-Pin)` fixed-point!
    // ABI soundness fixed-point! Any lifted function that fell back to pre-opt `-O0` stencils (`native[fid].is_none()`)
    // executes standard-ABI calls (`x0..x7`), so we revert any trace-allocated callees reachable from fallback stencils
    // AND repair `I-02` roles in parallel until BOTH reach a strict fixed point with zero ABI mismatches.
    let t_repair = time_back.then(Instant::now);
    let mut trace_rev_callers: Option<Vec<Vec<usize>>> = None;
    let mut repair_recompiled = 0usize;
    loop {
        let mut any_repaired = false;
        if trace_undo.is_active() {
            let dirty = trace_undo.revert_for_stencil_fallbacks(&mut fns, m, &fn_ranges, &native);
            if !dirty.is_empty() {
                any_repaired = true;
                let mut recompile_list = dirty;
                if let Some((ref mut plan, ref canon)) = ctx_pin_state {
                    let mut poisoned: Vec<usize> = Vec::with_capacity(recompile_list.len() * 2);
                    for &fid in &recompile_list {
                        poisoned.push(fid);
                        if let Some(&cf) = canon.get(fid) {
                            poisoned.push(cf as usize);
                        }
                    }
                    recompile_list.extend(demote_ctx_pin_clusters(plan, &poisoned));
                }
                recompile_list.sort_unstable();
                recompile_list.dedup();
                let pin_ref = ctx_pin_state.as_ref().map(|(p, ..)| p);
                let canon_slice = canon_opt.as_deref().unwrap_or(&[]);
                repair_recompiled += recompile_dirty_with_ipra(
                    pool,
                    &fns,
                    &mut native,
                    &native_cnt,
                    canon_slice,
                    clobbers,
                    &mut trace_rev_callers,
                    recompile_list,
                    &|fid, f| {
                        if !bisect.allow_native_fid(fid) {
                            return None;
                        }
                        compile_one(f, pin_ref)
                    },
                );
            }
        }
        if let Some((ref mut plan, ref canon)) = ctx_pin_state {
            let before_native = native_cnt.load(Ordering::Relaxed);
            repair_recompiled += repair_ctx_pin_for_stencil_fallbacks(
                pool,
                m,
                &fn_ranges,
                &mut fns,
                &mut native,
                &native_cnt,
                plan,
                canon,
                clobbers,
                &|fid, f, pin| {
                    if !bisect.allow_native_fid(fid) {
                        return None;
                    }
                    compile_one(f, Some(pin))
                },
            );
            if native_cnt.load(Ordering::Relaxed) != before_native {
                any_repaired = true;
            }
        }
        if !any_repaired {
            break;
        }
    }
    let repair_ms = t_repair.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    if time_back {
        eprintln!(
            "[opt-time-back] canon={:.1}ms trace_alloc={:.1}ms ctx_pin={:.1}ms ipra={:.1}ms \
             gpu_cg={:.1}ms({}) compile={:.1}ms repair={:.1}ms({}) released={}/{}",
            canon_ms,
            ta_ms,
            ctx_ms,
            ipra_ms,
            gpucg_ms,
            gpu_cg_count,
            compile_ms,
            repair_ms,
            repair_recompiled,
            released_cnt.load(Ordering::Relaxed),
            stats.lifted_fns,
        );
    }
    stats.native_fns = native_cnt.load(Ordering::Relaxed);
    stats.fallback_fns = n_funcs.saturating_sub(stats.native_fns);
    stats.backend_ms = t_back.elapsed().as_secs_f64() * 1000.0;
    timing::phase("5 back end", t_back);
    timing::report();
    let arm = match target {
        OptTarget::Arm64Macos => Some(emit_a64::A64Target::Macos),
        OptTarget::Arm64Linux if cfg.elf_lib => Some(emit_a64::A64Target::LinuxLib),
        OptTarget::Arm64Linux => Some(emit_a64::A64Target::Linux),
        OptTarget::X86_64Linux | OptTarget::X86_64Macos => None,
    };
    if let Some(arm) = arm {
        check::machine_code(m, &fns, &native, &check::Backend {
            stages: &emit_a64::STAGES,
            up_to: &|f, n| emit_a64::compile_stages(f, arm, n),
            of: &|a, b| clobbers.map_or_else(runcheck::Kept::default, |c| emit_a64::ipra_kept(c.of_call(a, b))),
            own: &|f| clobbers.map_or_else(runcheck::Kept::default, |c| emit_a64::ipra_kept(c.of_own(f))),
        });
    }

    // Release 100k+ `SsaFn` heap graphs in parallel across `shared_pool()` instead of serially on the main thread!
    if n_funcs >= 256 {
        let fns_drop = DisjointMut::new(&mut fns);
        pool.for_each_claimed(n_funcs, 256, |fid| {
            // SAFETY: disjoint `fid` per worker.
            unsafe {
                *fns_drop.get_mut(fid) = None;
            }
        });
    }

    if m.has_nonnull {
        // These functions go to the stencils as they came, which know nothing of the marks.
        for (_, &(lo, hi)) in native.iter().zip(&fn_ranges).filter(|(f, _)| f.is_none()) {
            m.clear_nonnull(lo as usize..hi as usize);
        }
    }
    if stats.native_fns > 0 {
        m.native_fns = native;
        // Clear any pre-opt `strip_plan` (whose `native_live` was computed when `m.native_fns` was empty) so
        // `concorde-codegen` recomputes `Funcs::reachable(m)` including all `NativeFn` relocations!
        m.strip_plan = None;
    } else if !m.func_order.is_empty() {
        m.strip_plan = None;
    }

    if cfg.stats {
        eprintln!(
            "[concorde-opt] O{} total={} lifted={} native={} fallback={} inlined={} sroa={} prom={} vec={} bce={} tce={} | lift={:.1}ms inl={:.1}ms mid={:.1}ms back={:.1}ms",
            cfg.opt_mode,
            stats.total_fns,
            stats.lifted_fns,
            stats.native_fns,
            stats.fallback_fns,
            stats.inlined_calls,
            stats.sroa_slots,
            stats.promoted_slots,
            stats.vectorized_loops,
            stats.bce_removed,
            stats.tce_applied,
            stats.lift_ms,
            stats.inline_ms,
            stats.mid_opt_ms,
            stats.backend_ms,
        );
    }

    stats
}

/// Marks scalar tail loop header Phis (immediately following a `VecFirstTrue` SIMD DFA join block) as already
/// vectorized (`f.vec_done`) so `vectorize::run` keeps the `<= 15B` scalar tail tiny instead of emitting a
/// redundant second vector loop behind the 32B/iter `VecTbl` fast path!
fn mark_simd_dfa_tails_vec_done(f: &mut SsaFn) {
    let nb = f.blocks.len();
    let mut has_vft = vec![false; nb];
    for (bi, b) in f.blocks.iter().enumerate() {
        has_vft[bi] = b.insts.iter().any(|i| matches!(i, ir::Inst::VecFirstTrue { .. }));
    }
    let mut is_dfa_join = vec![false; nb];
    for (bi, b) in f.blocks.iter().enumerate() {
        if has_vft[bi]
            && let ir::Terminator::Jump(tgt) = b.term
            && tgt.index() < nb
        {
            is_dfa_join[tgt.index()] = true;
        }
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        if is_dfa_join[bi]
            && let ir::Terminator::Jump(hdr) = b.term
            && hdr.index() < nb
        {
            for phi in &f.blocks[hdr.index()].phis {
                if !f.vec_done.contains(&phi.dst) {
                    f.vec_done.push(phi.dst);
                }
            }
        }
    }
}

/// Checks whether `fid` has ANY non-`Unpinned` role in either `plan.roles` or `plan.global_bases.roles`.
#[inline]
fn ctx_pin_has_any_role(plan: &prefetch::ContextPinPlan, fid: usize) -> bool {
    !matches!(plan.roles.get(fid), None | Some(prefetch::FnContextRole::Unpinned))
        || !matches!(plan.global_bases.roles.get(fid), None | Some(prefetch::GlobalBaseRole::Unpinned))
}

/// Checks whether `fid` is a `PinnedCallee` in either `plan.roles` or `plan.global_bases.roles`.
#[inline]
fn ctx_pin_is_pinned_callee(plan: &prefetch::ContextPinPlan, fid: usize) -> bool {
    matches!(plan.roles.get(fid), Some(prefetch::FnContextRole::PinnedCallee { .. }))
        || matches!(plan.global_bases.roles.get(fid), Some(prefetch::GlobalBaseRole::PinnedCallee { .. }))
}

/// Surgically demotes ONLY the `ContextPinPlan` / `GlobalBasePinPlan` clusters poisoned by `poisoned_fids`
/// (leaving all unrelated clusters 100% intact in O(n_funcs) with zero re-analysis and full compatibility
/// with per-function `stream_release`!). Returns sorted deduplicated dirty function IDs to recompile.
fn demote_ctx_pin_clusters(plan: &mut prefetch::ContextPinPlan, poisoned_fids: &[usize]) -> Vec<usize> {
    use concorde_cpu::FxSet;
    use prefetch::{FnContextRole, GlobalBaseRole};

    let mut bad_ctx: FxSet<u32> = FxSet::default();
    let mut bad_gb: FxSet<u32> = FxSet::default();
    let mut demoted_callees: FxSet<u32> = FxSet::default();
    let mut demoted_gb: FxSet<u32> = FxSet::default();
    let mut dirty: Vec<usize> = Vec::new();

    for &fid in poisoned_fids {
        match plan.roles.get(fid) {
            Some(FnContextRole::PinnedCallee { cluster_id, .. }) => {
                bad_ctx.insert(*cluster_id);
                demoted_callees.insert(fid as u32);
            }
            Some(FnContextRole::BoundaryRoot { setup_sites }) => {
                for s in setup_sites {
                    bad_ctx.insert(s.cluster_id);
                    if let Some(FnContextRole::PinnedCallee { cluster_id, .. }) = plan.roles.get(s.callee as usize) {
                        bad_ctx.insert(*cluster_id);
                    }
                }
            }
            _ => {}
        }
        match plan.global_bases.roles.get(fid) {
            Some(GlobalBaseRole::PinnedCallee { cluster_id, .. }) => {
                bad_gb.insert(*cluster_id);
                demoted_gb.insert(fid as u32);
            }
            Some(GlobalBaseRole::BoundaryRoot { setup_sites }) => {
                for s in setup_sites {
                    bad_gb.insert(s.cluster_id);
                    if let Some(GlobalBaseRole::PinnedCallee { cluster_id, .. }) =
                        plan.global_bases.roles.get(s.callee as usize)
                    {
                        bad_gb.insert(*cluster_id);
                    }
                }
            }
            _ => {}
        }
    }

    // Demote ALL `PinnedCallee`s in poisoned clusters BEFORE clearing `poisoned_fids` so every demoted
    // callee (including ones directly named in `poisoned_fids`) is recorded in `demoted_callees`/`demoted_gb`!
    if !bad_ctx.is_empty() {
        for (fid, role) in plan.roles.iter_mut().enumerate() {
            if let FnContextRole::PinnedCallee { cluster_id, .. } = *role
                && bad_ctx.contains(&cluster_id)
            {
                *role = FnContextRole::Unpinned;
                demoted_callees.insert(fid as u32);
                dirty.push(fid);
            }
        }
    }
    if !bad_gb.is_empty() {
        for (fid, role) in plan.global_bases.roles.iter_mut().enumerate() {
            if let GlobalBaseRole::PinnedCallee { cluster_id, .. } = *role
                && bad_gb.contains(&cluster_id)
            {
                *role = GlobalBaseRole::Unpinned;
                demoted_gb.insert(fid as u32);
                dirty.push(fid);
            }
        }
    }

    // Clear any remaining non-`Unpinned` role (e.g. `BoundaryRoot`) on `poisoned_fids` themselves.
    for &fid in poisoned_fids {
        if let Some(r) = plan.roles.get_mut(fid)
            && !matches!(*r, FnContextRole::Unpinned)
        {
            *r = FnContextRole::Unpinned;
            dirty.push(fid);
        }
        if let Some(r) = plan.global_bases.roles.get_mut(fid)
            && !matches!(*r, GlobalBaseRole::Unpinned)
        {
            *r = GlobalBaseRole::Unpinned;
            dirty.push(fid);
        }
    }

    // Prune EVERY `BoundaryRoot` setup site targeting a demoted cluster OR demoted callee!
    if !bad_ctx.is_empty() || !demoted_callees.is_empty() {
        for (fid, role) in plan.roles.iter_mut().enumerate() {
            if let FnContextRole::BoundaryRoot { setup_sites } = role {
                let before = setup_sites.len();
                setup_sites.retain(|s| !bad_ctx.contains(&s.cluster_id) && !demoted_callees.contains(&s.callee));
                if setup_sites.len() != before {
                    if setup_sites.is_empty() {
                        *role = FnContextRole::Unpinned;
                    }
                    dirty.push(fid);
                }
            }
        }
    }
    if !bad_gb.is_empty() || !demoted_gb.is_empty() {
        for (fid, role) in plan.global_bases.roles.iter_mut().enumerate() {
            if let GlobalBaseRole::BoundaryRoot { setup_sites } = role {
                let before = setup_sites.len();
                setup_sites.retain(|s| !bad_gb.contains(&s.cluster_id) && !demoted_gb.contains(&s.callee));
                if setup_sites.len() != before {
                    if setup_sites.is_empty() {
                        *role = GlobalBaseRole::Unpinned;
                    }
                    dirty.push(fid);
                }
            }
        }
    }

    dirty.sort_unstable();
    dirty.dedup();
    dirty
}

/// Returns `true` iff `f` makes any direct `Call`/`TailCall` to a callee whose `SsaFn` is retained for
/// late Stage-5 repair AND whose IPRA clobber mask `caller` may observe (`of_call != ALL`).
fn fn_waits_on_retained_ipra(
    f: &SsaFn,
    caller: u32,
    canon: &[u32],
    clobbers: &ipra::Clobbers,
    retain: &[AtomicBool],
) -> bool {
    let check_callee = |callee: u32| -> bool {
        let cc = canon.get(callee as usize).copied().unwrap_or(callee) as usize;
        cc < retain.len()
            && retain[cc].load(Ordering::Acquire)
            && clobbers.of_call(caller, callee) != ipra::RegSet::ALL
    };
    for b in &f.blocks {
        for inst in &b.insts {
            if let ir::Inst::Call(ci) = inst
                && let ir::CallTarget::Direct(callee) = ci.target
                && check_callee(callee)
            {
                return true;
            }
        }
        if let ir::Terminator::TailCall { target: ir::CallTarget::Direct(callee), .. } = b.term
            && check_callee(callee)
        {
            return true;
        }
    }
    false
}

/// Recompiles `initial_dirty` native functions in parallel after a late Stage-5 ABI repair (`TraceAllocUndo`
/// or `repair_ctx_pin_for_stencil_fallbacks`), updating `native`, `native_cnt`, and propagating IPRA
/// clobber-mask growth to affected callers. Returns total functions recompiled across all waves.
#[allow(clippy::too_many_arguments)]
fn recompile_dirty_with_ipra(
    pool: &concorde_cpu::Pool,
    fns: &[Option<SsaFn>],
    native: &mut [Option<NativeFn>],
    native_cnt: &AtomicUsize,
    canon: &[u32],
    clobbers: Option<&ipra::Clobbers>,
    rev_callers: &mut Option<Vec<Vec<usize>>>,
    initial_dirty: Vec<usize>,
    compile_one: &(dyn Fn(usize, &SsaFn) -> Option<NativeFn> + Sync),
) -> usize {
    let n_funcs = fns.len();
    let mut wave = initial_dirty;
    wave.sort_unstable();
    wave.dedup();
    let mut total_recompiled = 0usize;
    while !wave.is_empty() {
        let mut grew: Vec<usize> = Vec::new();
        if wave.len() >= 8 {
            let nat_raw = DisjointMut::new(native);
            let grew_mtx = std::sync::Mutex::new(Vec::<usize>::new());
            let recompiled_cnt = AtomicUsize::new(0);
            let wave_ref: &[usize] = &wave;
            pool.for_each_claimed(wave_ref.len(), 2, |wi| {
                let fid = wave_ref[wi];
                if fid >= n_funcs {
                    return;
                }
                // SAFETY: `wave_ref` is strictly deduplicated so each `fid` is owned by at most one thread.
                let nat_slot = unsafe { nat_raw.get_mut(fid) };
                if nat_slot.is_none() {
                    return;
                }
                let Some(ref f) = fns[fid] else { return };
                recompiled_cnt.fetch_add(1, Ordering::Relaxed);
                let old_clob = clobbers.map(|c| c.of_own(fid as u32));
                if let Some(nf) = compile_one(fid, f) {
                    *nat_slot = Some(nf);
                } else {
                    *nat_slot = None;
                    native_cnt.fetch_sub(1, Ordering::Relaxed);
                    if let Some(c) = clobbers {
                        c.publish(fid as u32, ipra::RegSet::ALL);
                    }
                }
                if let (Some(c), Some(old_c)) = (clobbers, old_clob) {
                    let new_c = c.of_own(fid as u32);
                    if (new_c.gpr & !old_c.gpr) != 0 || (new_c.fpr & !old_c.fpr) != 0 {
                        grew_mtx.lock().unwrap_or_else(|e| e.into_inner()).push(fid);
                    }
                }
            });
            total_recompiled += recompiled_cnt.load(Ordering::Relaxed);
            grew = grew_mtx.into_inner().unwrap_or_else(|e| e.into_inner());
        } else {
            for &fid in &wave {
                if fid >= n_funcs || native[fid].is_none() {
                    continue;
                }
                let Some(ref f) = fns[fid] else { continue };
                total_recompiled += 1;
                let old_clob = clobbers.map(|c| c.of_own(fid as u32));
                if let Some(nf) = compile_one(fid, f) {
                    native[fid] = Some(nf);
                } else {
                    native[fid] = None;
                    native_cnt.fetch_sub(1, Ordering::Relaxed);
                    if let Some(c) = clobbers {
                        c.publish(fid as u32, ipra::RegSet::ALL);
                    }
                }
                if let (Some(c), Some(old_c)) = (clobbers, old_clob) {
                    let new_c = c.of_own(fid as u32);
                    if (new_c.gpr & !old_c.gpr) != 0 || (new_c.fpr & !old_c.fpr) != 0 {
                        grew.push(fid);
                    }
                }
            }
        }
        if grew.is_empty() {
            break;
        }
        let Some(c) = clobbers else { break };
        let callers_map = rev_callers.get_or_insert_with(|| {
            let mut rev = vec![Vec::new(); n_funcs];
            for caller in 0..n_funcs {
                let Some(ref f) = fns[caller] else { continue };
                for b in &f.blocks {
                    for inst in &b.insts {
                        if let ir::Inst::Call(ci) = inst
                            && let ir::CallTarget::Direct(callee) = ci.target
                            && (callee as usize) < n_funcs
                        {
                            let cc = canon.get(callee as usize).copied().unwrap_or(callee) as usize;
                            if cc < n_funcs {
                                rev[cc].push(caller);
                            }
                        }
                    }
                    if let ir::Terminator::TailCall { target: ir::CallTarget::Direct(callee), .. } = b.term
                        && (callee as usize) < n_funcs
                    {
                        let cc = canon.get(callee as usize).copied().unwrap_or(callee) as usize;
                        if cc < n_funcs {
                            rev[cc].push(caller);
                        }
                    }
                }
            }
            for v in &mut rev {
                v.sort_unstable();
                v.dedup();
            }
            rev
        });
        let mut next_wave: Vec<usize> = Vec::new();
        for &callee in &grew {
            for &caller in &callers_map[callee] {
                if native[caller].is_some()
                    && fns[caller].is_some()
                    && c.of_call(caller as u32, callee as u32) != ipra::RegSet::ALL
                {
                    next_wave.push(caller);
                }
            }
        }
        next_wave.sort_unstable();
        next_wave.dedup();
        wave = next_wave;
    }
    total_recompiled
}

/// Wave 122 (`#2980`) + Wave 133 (`#3957`): Surgical O(N) parallel `I-02 × Stencil-Fallback` soundness fixed-point!
///
/// Any function whose SSA lifted (`fns[fid].is_some()`) but whose native backend returned `None` falls back to
/// standard-ABI stencils (`x0..x7` / `rdi..r9`). We collect every fallback `fid`, `canon[fid]`, and all stencil-op
/// + SSA direct call/funcaddr targets, surgically demote ONLY the affected cluster(s) via `demote_ctx_pin_clusters`
/// (leaving all unrelated clusters intact and 100% compatible with `-O3` per-fn `stream_release`!), and recompile
/// only the mutated native functions in parallel via `recompile_dirty_with_ipra`.
#[allow(clippy::too_many_arguments)]
fn repair_ctx_pin_for_stencil_fallbacks(
    pool: &concorde_cpu::Pool,
    m: &ModuleBuf,
    fn_ranges: &[(u32, u32)],
    fns: &mut [Option<SsaFn>],
    native: &mut [Option<NativeFn>],
    native_cnt: &AtomicUsize,
    plan: &mut prefetch::ContextPinPlan,
    canon: &[u32],
    clobbers: Option<&ipra::Clobbers>,
    compile_one: &(dyn Fn(usize, &SsaFn, &prefetch::ContextPinPlan) -> Option<NativeFn> + Sync),
) -> usize {
    use concorde_codegen::opcodes::{OP_CALL, OP_FUNCADDR, OP_TAILCALL};

    let n_funcs = fns.len();
    let ops = m.ops.as_slice();
    let mut rev_callers: Option<Vec<Vec<usize>>> = None;
    let mut total_recompiled = 0usize;

    loop {
        let mut poisoned: Vec<usize> = Vec::new();
        let push_fid = |poisoned: &mut Vec<usize>, raw: usize| {
            if raw < n_funcs {
                poisoned.push(raw);
                if let Some(&ct) = canon.get(raw)
                    && (ct as usize) < n_funcs
                {
                    poisoned.push(ct as usize);
                }
            }
        };
        for fid in 0..n_funcs {
            let Some(ref f) = fns[fid] else { continue };
            if native[fid].is_some() {
                continue;
            }
            if ctx_pin_has_any_role(plan, fid) {
                push_fid(&mut poisoned, fid);
            }
            if let Some(&(st, en)) = fn_ranges.get(fid)
                && en > st
            {
                for op in &ops[st as usize..en as usize] {
                    if matches!(op.code, OP_CALL | OP_TAILCALL | OP_FUNCADDR) && (op.a as usize) < n_funcs {
                        let t = op.a as usize;
                        let ct = canon.get(t).copied().unwrap_or(op.a) as usize;
                        if ctx_pin_is_pinned_callee(plan, t) || ctx_pin_is_pinned_callee(plan, ct) {
                            push_fid(&mut poisoned, t);
                        }
                    }
                }
            }
            for b in &f.blocks {
                for inst in &b.insts {
                    match *inst {
                        ir::Inst::Call(ref ci) => {
                            if let ir::CallTarget::Direct(t) = ci.target
                                && (t as usize) < n_funcs
                            {
                                let ti = t as usize;
                                let ct = canon.get(ti).copied().unwrap_or(t) as usize;
                                if ctx_pin_is_pinned_callee(plan, ti) || ctx_pin_is_pinned_callee(plan, ct) {
                                    push_fid(&mut poisoned, ti);
                                }
                            }
                        }
                        ir::Inst::GlobalAddr { kind: ir::GlobalKind::Func(t), .. } if (t as usize) < n_funcs => {
                            let ti = t as usize;
                            let ct = canon.get(ti).copied().unwrap_or(t) as usize;
                            if ctx_pin_is_pinned_callee(plan, ti) || ctx_pin_is_pinned_callee(plan, ct) {
                                push_fid(&mut poisoned, ti);
                            }
                        }
                        _ => {}
                    }
                }
                if let ir::Terminator::TailCall { target: ir::CallTarget::Direct(t), .. } = b.term
                    && (t as usize) < n_funcs
                {
                    let ti = t as usize;
                    let ct = canon.get(ti).copied().unwrap_or(t) as usize;
                    if ctx_pin_is_pinned_callee(plan, ti) || ctx_pin_is_pinned_callee(plan, ct) {
                        push_fid(&mut poisoned, ti);
                    }
                }
            }
        }
        if poisoned.is_empty() {
            break;
        }
        poisoned.sort_unstable();
        poisoned.dedup();
        let dirty = demote_ctx_pin_clusters(plan, &poisoned);
        if dirty.is_empty() {
            break;
        }
        let plan_ref: &prefetch::ContextPinPlan = plan;
        total_recompiled += recompile_dirty_with_ipra(
            pool,
            fns,
            native,
            native_cnt,
            canon,
            clobbers,
            &mut rev_callers,
            dirty,
            &|fid, f| compile_one(fid, f, plan_ref),
        );
    }

    // Hard post-condition invariants:
    //   1. NO stencil-fallback function may retain ANY non-`Unpinned` `I-02` role.
    //   2. EVERY surviving `BoundaryRoot` setup site MUST target an active `PinnedCallee` with matching
    //      `(cluster_id, reg, param_gpr/global)` — catching any stale setup-site / ABI split immediately!
    for fid in 0..n_funcs {
        if native[fid].is_none() {
            assert!(
                !ctx_pin_has_any_role(plan, fid),
                "I-02 soundness bug: stencil-fallback fid={fid} still has non-Unpinned role (role={:?}, global={:?})",
                plan.roles.get(fid),
                plan.global_bases.roles.get(fid),
            );
        }
        if let Some(prefetch::FnContextRole::BoundaryRoot { setup_sites }) = plan.roles.get(fid) {
            assert!(!setup_sites.is_empty(), "I-02 soundness bug: empty BoundaryRoot on fid={fid}");
            for s in setup_sites {
                assert!(
                    matches!(
                        plan.roles.get(s.callee as usize),
                        Some(prefetch::FnContextRole::PinnedCallee {
                            cluster_id,
                            reg,
                            param_gpr,
                            ..
                        }) if *cluster_id == s.cluster_id && *reg == s.reg && *param_gpr == s.callee_param_gpr
                    ),
                    "I-02 soundness bug: BoundaryRoot fid={fid} has stale setup site {s:?} for callee role {:?}",
                    plan.roles.get(s.callee as usize),
                );
            }
        }
        if let Some(prefetch::GlobalBaseRole::BoundaryRoot { setup_sites }) = plan.global_bases.roles.get(fid) {
            assert!(!setup_sites.is_empty(), "I-02 soundness bug: empty GlobalBase BoundaryRoot on fid={fid}");
            for s in setup_sites {
                assert!(
                    matches!(
                        plan.global_bases.roles.get(s.callee as usize),
                        Some(prefetch::GlobalBaseRole::PinnedCallee {
                            cluster_id,
                            reg,
                            global,
                            ..
                        }) if *cluster_id == s.cluster_id && *reg == s.reg && *global == s.global
                    ),
                    "I-02 soundness bug: GlobalBase BoundaryRoot fid={fid} has stale site {s:?} for callee role {:?}",
                    plan.global_bases.roles.get(s.callee as usize),
                );
            }
        }
    }
    total_recompiled
}

#[cfg(test)]
mod tests {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, LPAD_CATCH, ModuleBuf};
    use concorde_codegen::opcodes::*;
    use concorde_gpu::MetalContext;

    use crate::ir::*;
    use crate::{lift, mem2reg, sroa};

    fn lift_sroa_mem2reg(m: &ModuleBuf, fid: u32) -> SsaFn {
        let mut f = lift::lift_fn(m, fid).expect("expected function to lift");
        f.verify().expect("lifted SSA invalid");
        mem2reg::run(&mut f);
        f.verify().expect("post-mem2reg#1 SSA invalid");
        if sroa::run(&mut f) > 0 {
            f.verify().expect("post-sroa SSA invalid");
            mem2reg::run(&mut f);
            f.verify().expect("post-mem2reg#2 SSA invalid");
        }
        f
    }

    #[test]
    fn lift_and_mem2reg_loop_promotes_all_slots_to_phis() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        let fid = m.declare_func();
        let mut b = FuncBuilder::new(&mut m, fid, 0);
        let n = b.param(TY_I64, 0);
        let sum = b.konst_new(TY_I64, 0);
        let i = b.konst_new(TY_I64, 0);
        let hdr = b.new_block();
        let body = b.new_block();
        let exit = b.new_block();
        b.br(hdr);
        b.place(hdr);
        b.jmp_cmp(OP_JMP_ULT, TY_I64, i, n, body);
        b.br(exit);
        b.place(body);
        b.bin(OP_ADD, TY_I64, sum, sum, i);
        b.imm(OP_ADDI, TY_I64, i, i, 1);
        b.br(hdr);
        b.place(exit);
        b.ret_val(TY_I64, sum);
        b.finish();

        let f = lift_sroa_mem2reg(&m, fid.0);
        assert!(f.slots.iter().all(|s| s.dead), "all scalar slots should be promoted");
        let total_phis: usize = f.blocks.iter().map(|bb| bb.phis.len()).sum();
        assert_eq!(total_phis, 2, "loop header should have exact 2 phis (sum, i)");
        assert!(
            f.blocks.iter().all(|bb| !bb.insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. }))),
            "no stack slot loads/stores should remain"
        );
    }

    #[test]
    fn sroa_eliminates_non_escaping_frameaddr_and_option_copyn() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        let fid = m.declare_func();
        let mut b = FuncBuilder::new(&mut m, fid, 0);
        let x = b.param(TY_I64, 0);
        let s1 = b.slot_bytes(16, 8);
        let s2 = b.slot_bytes(16, 8);
        let p1 = b.slot(TY_PTR);
        let p2 = b.slot(TY_PTR);
        let tag = b.konst_new(TY_I8, 1);
        b.frame_addr(p1, s1);
        b.store(TY_I8, p1, tag, 0);
        b.store(TY_I64, p1, x, 8);
        // Copy 16-byte Option<u64> aggregate `s1 -> s2`.
        b.op(OP_COPYN, TY_I8, 0, s2, s1, 16);
        b.frame_addr(p2, s2);
        let p2_payload = b.slot(TY_PTR);
        b.imm(OP_ADDI, TY_I64, p2_payload, p2, 8);
        let out = b.slot(TY_I64);
        b.load(TY_I64, out, p2_payload, 0);
        b.ret_val(TY_I64, out);
        b.finish();

        let f = lift_sroa_mem2reg(&m, fid.0);
        assert!(f.slots.iter().all(|s| s.dead), "all non-escaping aggregate slots should be promoted");
        for bb in &f.blocks {
            for inst in &bb.insts {
                assert!(
                    !matches!(inst, Inst::StackAddr { .. } | Inst::SlotCopy { .. } | Inst::SlotLoad { .. } | Inst::SlotStore { .. }),
                    "unexpected remaining stack op: {inst:?}"
                );
            }
        }
    }

    #[test]
    fn sroa_preserves_escaping_struct_while_promoting_earlier_scalars() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        let callee = m.declare_func();
        let caller = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, callee, 0);
            let p = b.param(TY_PTR, 0);
            let v = b.slot(TY_I64);
            b.load(TY_I64, v, p, 8);
            b.ret_val(TY_I64, v);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, caller, 0);
            let a = b.param(TY_I64, 0);
            let local_scalar = b.bin_new(OP_ADD, TY_I64, a, a);
            let pair = b.slot_bytes(16, 8);
            b.konst(TY_I64, pair, 10);
            b.copy(TY_I64, pair + 8, local_scalar);
            let ptr = b.slot(TY_PTR);
            b.frame_addr(ptr, pair);
            let r = b.call(callee, &[(TY_PTR, ptr)], Some(TY_I64)).unwrap();
            let sum = b.bin_new(OP_ADD, TY_I64, r, local_scalar);
            b.ret_val(TY_I64, sum);
            b.finish();
        }

        let f = lift_sroa_mem2reg(&m, caller.0);
        assert!(f.slots.iter().any(|s| s.escaped && !s.dead), "escaping pair slot must stay live & escaped");
        assert!(f.slots.iter().any(|s| s.dead), "earlier scalar slots below min_esc_off must be promoted");
    }

    #[test]
    fn lift_splits_unwinding_call_so_post_call_store_never_leaks_into_lpad_phi() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        let callee = m.declare_func();
        let caller = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, callee, 0);
            let z = b.konst_new(TY_I64, 99);
            b.ret_val(TY_I64, z);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, caller, 0);
            let x = b.konst_new(TY_I64, 1);
            let lpad = b.new_block();
            b.unwind = (lpad.0 + 1) | LPAD_CATCH;
            let rv = b.call(callee, &[], Some(TY_I64)).unwrap();
            b.unwind = 0;
            // Overwrite `x` only on normal return!
            b.copy(TY_I64, x, rv);
            b.ret_val(TY_I64, x);
            b.place(lpad);
            b.ret_val(TY_I64, x);
            b.finish();
        }

        let f = lift_sroa_mem2reg(&m, caller.0);
        // Find the landing pad block and verify its return value is NOT the call's return value `rv`.
        let mut call_ret = Val::INVALID;
        let mut lpad_bb = BlockId::INVALID;
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Inst::Call(ci) = inst
                    && let Some(lp) = ci.lpad
                {
                    lpad_bb = lp;
                    call_ret = ci.rets[0].2;
                }
            }
        }
        assert_ne!(lpad_bb, BlockId::INVALID);
        assert!(call_ret.is_valid());
        match &f.blocks[lpad_bb.index()].term {
            Terminator::Ret(vals) => {
                assert_eq!(vals.len(), 1);
                assert_ne!(vals[0].2, call_ret, "lpad must observe pre-call value (1), never post-call retval");
            }
            other => panic!("expected Ret in lpad, got {other:?}"),
        }
    }

    #[test]
    fn lift_handles_fused_ovf_br_bitop_select_madd_and_rejects_insn() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        let good = m.declare_func();
        let bad = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, good, 0);
            let a = b.param(TY_I64, 0);
            let sum = b.slot(TY_I64);
            let trap_bb = b.new_block();
            // Peephole-fused `ADDOVF_U(sub=3, imm=1)` + `OP_BR_OVF`.
            b.op(OP_ADDOVF_U, TY_I64, 3, sum, a, 1);
            b.op(OP_BR_OVF, TY_I8, 0, 0, 0, trap_bb.0);
            let clz = b.slot(TY_I64);
            b.op(OP_BITOP, TY_I64, 0, clz, sum, 0);
            b.ret_val(TY_I64, clz);
            b.place(trap_bb);
            b.trap();
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, bad, 0);
            b.insn(0xD503_201F); // nop
            b.ret();
            b.finish();
        }

        let f = lift_sroa_mem2reg(&m, good.0);
        assert!(f.blocks.iter().any(|bb| bb.insts.iter().any(|i| matches!(i, Inst::IntOvf { .. }))));
        assert!(f.blocks.iter().any(|bb| bb.insts.iter().any(|i| matches!(i, Inst::IntUn { op: IntUnOp::Clz, .. }))));
        assert!(lift::lift_fn(&m, bad.0).is_none(), "OP_INSN must fall back cleanly to None");
    }

    #[test]
    fn lift_sroa_mem2reg_verifies_entire_opcheck_suite() {
        let ctx = MetalContext::host_only();
        let (m, _names) = concorde_codegen::opcheck::build(&ctx).expect("opcheck build");
        let view = lift::LiftView::from_module(&m);
        let mut lifted = 0usize;
        for fid in 0..m.n_funcs as u32 {
            if let Some(mut f) = lift::lift_fn_from_view(&view, fid) {
                f.verify().unwrap_or_else(|e| panic!("fn {fid} lift verify failed: {e}"));
                mem2reg::run(&mut f);
                f.verify().unwrap_or_else(|e| panic!("fn {fid} mem2reg#1 verify failed: {e}"));
                if sroa::run(&mut f) > 0 {
                    f.verify().unwrap_or_else(|e| panic!("fn {fid} sroa verify failed: {e}"));
                    mem2reg::run(&mut f);
                    f.verify().unwrap_or_else(|e| panic!("fn {fid} mem2reg#2 verify failed: {e}"));
                }
                lifted += 1;
            }
        }
        // All non-vec functions in `opcheck` must lift cleanly (12+ functions covering int/float/conv/mem/atomic/call).
        assert!(lifted >= 10, "expected >= 10 opcheck functions to lift, got {lifted}");
    }

    #[test]
    fn optimize_module_full_pipeline_executes_bit_exact_on_apple_silicon_jit() {
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 32 }).unwrap();
        let helper = m.declare_func();
        let main_fn = m.declare_func();
        m.entry_func = main_fn.0;
        m.names = vec!["_opt_e2e_helper".into(), "_opt_e2e_main".into()];
        m.exports = vec![("_opt_e2e_main".into(), main_fn.0)];

        // Helper: `fn helper(x: u64) -> u64 { x * 3 + 7 }` (should be Fat-LTO inlined into `main_fn`!).
        {
            let mut b = FuncBuilder::new(&mut m, helper, 0);
            let x = b.param(TY_I64, 0);
            let three = b.konst_new(TY_I64, 3);
            let mul = b.bin_new(OP_MUL, TY_I64, x, three);
            let out = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, out, mul, 7);
            b.ret_val(TY_I64, out);
            b.finish();
        }
        // Main: `fn main(n: u64) -> u64 { let mut acc = 0; for i in 0..n { acc += helper(i); } acc }`
        {
            let mut b = FuncBuilder::new(&mut m, main_fn, 0);
            let n = b.param(TY_I64, 0);
            let acc = b.konst_new(TY_I64, 0);
            let i = b.konst_new(TY_I64, 0);
            let hdr = b.new_block();
            let body = b.new_block();
            let exit = b.new_block();
            b.br(hdr);
            b.place(hdr);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, i, n, body);
            b.br(exit);
            b.place(body);
            let h = b.call(helper, &[(TY_I64, i)], Some(TY_I64)).unwrap();
            b.bin(OP_ADD, TY_I64, acc, acc, h);
            b.imm(OP_ADDI, TY_I64, i, i, 1);
            b.br(hdr);
            b.place(exit);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        assert_eq!(stats.lifted_fns, 2);
        assert_eq!(stats.native_fns, 2);
        assert_eq!(stats.fallback_fns, 0);
        assert!(stats.inlined_calls >= 1, "expected Fat-LTO inlining of helper into main loop");
        assert!(m.has_native_fns());

        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load");
        let addr = jit.fn_addr(sym_hash("_opt_e2e_main")).expect("_opt_e2e_main symbol");
        let func: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
        for n in [0u64, 1, 5, 100, 10_000] {
            let expected: u64 = (0..n).map(|i| i * 3 + 7).sum();
            assert_eq!(func(n), expected, "mismatch at n={n}");
        }
    }

    #[test]
    fn op_trunc_preserves_full_dest_width_and_mem2reg_eliminates_spill_and_clears_strip_plan() {
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        let fid = m.declare_func();
        m.entry_func = fid.0;
        m.names = vec!["_opt_trunc_u16_u32".into()];
        m.exports = vec![("_opt_trunc_u16_u32".into(), fid.0)];

        // Simulate `to_bitmask() -> u16` (`OP_TRUNC TY_I16, flags = 0`) + `clz -> u32` (`OP_TRUNC TY_I32, flags = 0`):
        // returns `(x as u16) as u64 + ((x.leading_zeros() as u32) as u64 << 16)`.
        let mut b = FuncBuilder::new(&mut m, fid, 0);
        let x = b.param(TY_I64, 0);
        let t16 = b.slot(TY_I16);
        b.op(OP_TRUNC, TY_I16, 0, t16, x, 0);
        let z16 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I16 as u16, z16, t16, 0);
        let clz64 = b.slot(TY_I64);
        b.op(OP_BITOP, TY_I64, 0, clz64, x, 0);
        let clz32 = b.slot(TY_I32);
        b.op(OP_TRUNC, TY_I32, 0, clz32, clz64, 0);
        let z32 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I32 as u16, z32, clz32, 0);
        b.imm(OP_SHLI, TY_I64, z32, z32, 16);
        let res = b.bin_new(OP_ADD, TY_I64, z16, z32);
        b.ret_val(TY_I64, res);
        b.finish();

        // Pre-populate stale `strip_plan` (as `concorde-lower` does before `optimize_module`) to verify Bug #1 fix.
        m.strip_plan = Some(Box::new(concorde_codegen::strip::Funcs::reachable(&m)));

        // Verify `lift + mem2reg` promotes ALL slots (0 stack spills on `clz64 -> OP_TRUNC TY_I32`!).
        let f_ssa = lift_sroa_mem2reg(&m, fid.0);
        assert!(f_ssa.slots.iter().all(|s| s.dead), "OP_TRUNC narrow-load slot must promote to Inst::Trunc with 0 spills");

        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        assert_eq!(stats.native_fns, 1);
        assert!(m.strip_plan.is_none(), "optimize_module must clear stale strip_plan after populating native_fns");

        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load");
        let addr = jit.fn_addr(sym_hash("_opt_trunc_u16_u32")).expect("_opt_trunc_u16_u32");
        let func: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
        for x in [0u64, 0x00FF, 0x0100, 0xABCD, 0x1234_5678_9ABC_DEF0, u64::MAX] {
            let expected = (x as u16 as u64) + ((x.leading_zeros() as u64) << 16);
            assert_eq!(func(x), expected, "OP_TRUNC mismatch for x={x:#x}");
        }
    }

    #[test]
    fn wave64_two_round_inline_folds_option_tag_and_executes_bit_exact() {
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;

        // `main(x)` -> calls `unwrap_plus(1, x)` (tag=1 means `Some`, tag=0 traps via cold panic!)
        //   -> `unwrap_plus(tag, val)` checks `tag == 0` -> cold `panic_unwrap_failed` else calls `add_seven(val)`.
        // At `-O3`, cold-block discounting + 2-round inline+SROA+SCCP folds `tag == 1` away completely so
        // `main(x)` compiles to a tiny 0-byte frameless leaf `add x0, x0, #7; ret`!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        let f_main = m.declare_func();
        let f_unwrap = m.declare_func();
        let f_add = m.declare_func();
        let f_panic = m.declare_func();
        m.entry_func = f_main.0;
        m.names = vec![
            "_w64_main".into(),
            "_w64_unwrap_plus".into(),
            "_w64_add_seven".into(),
            "_ZN4core9panicking13unwrap_failedE".into(),
        ];
        m.exports = vec![("_w64_main".into(), f_main.0)];

        {
            let mut b = FuncBuilder::new(&mut m, f_panic, 0);
            b.op(OP_TRAP, TY_I8, 0, 0, 0, 0);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, f_add, 0);
            let v = b.param(TY_I64, 0);
            let out = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, out, v, 7);
            b.ret_val(TY_I64, out);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, f_unwrap, 0);
            let tag = b.param(TY_I64, 0);
            let val = b.param(TY_I64, 1);
            let b_ok = b.new_block();
            let b_bad = b.new_block();
            let zero = b.konst_new(TY_I64, 0);
            let is_none = b.bin_new(OP_ICMP_EQ, TY_I64, tag, zero);
            b.jmp_nz(is_none, b_bad);
            b.br(b_ok);
            b.place(b_bad);
            b.call(f_panic, &[], None);
            b.op(OP_TRAP, TY_I8, 0, 0, 0, 0);
            b.place(b_ok);
            let r = b.call(f_add, &[(TY_I64, val)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, f_main, 0);
            let x = b.param(TY_I64, 0);
            let one = b.konst_new(TY_I64, 1);
            let r = b.call(f_unwrap, &[(TY_I64, one), (TY_I64, x)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }

        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        assert!(stats.inlined_calls >= 2, "expected >=2 inlined calls, got {}", stats.inlined_calls);
        let nf = m.native_fns[f_main.0 as usize].as_ref().expect("main must be native");
        assert!(nf.unwind.frameless, "folded Option unwrap must compile to a frameless leaf");
        assert!(nf.words.len() <= 4, "folded Option unwrap must collapse to <= 4 insns, got {}", nf.words.len());

        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load");
        let addr = jit.fn_addr(sym_hash("_w64_main")).expect("_w64_main");
        let func: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
        for x in [0u64, 1, 35, 1000, u64::MAX - 7] {
            assert_eq!(func(x), x.wrapping_add(7));
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn wave69_devirtualizes_direct_funcaddr_and_vtable_fnmut_in_probe_loop_with_zero_blr() {
        use concorde_codegen::ir::RelocTarget;
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;

        // Models BOTH indirect callback shapes seen in `rustc`'s `#1 intern_predicate` / `#2 intern_ty`:
        // 1. Direct `FuncAddr(eq_fn)` passed into a probe loop helper (`probe_fnptr`) -> Round-1 inlines helper,
        //    mid-round SCCP devirtualizes `CallIndirect(FuncAddr(eq_fn)) -> Call(Direct(eq_fn))`, Round-2 inlines
        //    `eq_fn` directly into the loop (**0 `blr`, 0 `bl`**)!
        // 2. `&mut dyn FnMut` vtable fat pointer (`GlobalAddr(Data(vtable_off))`, method at `slot 3 = +24`) passed
        //    into `probe_vtable` -> Round-1 inlines helper, mid-round SCCP resolves `Load(DataAddr + 24)` via
        //    `m.vtable_method_relocs` -> `Call(Direct(vtable_eq_fn))`, Round-2 inlines `vtable_eq_fn` (**0 `blr`, 0 `bl`**)!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 6, blocks: 32 }).unwrap();
        let f_main_fnptr = m.declare_func();
        let f_main_vtable = m.declare_func();
        let f_probe_fnptr = m.declare_func();
        let f_probe_vtable = m.declare_func();
        let f_eq = m.declare_func();
        m.entry_func = f_main_fnptr.0;
        m.names = vec![
            "_w69_devirt_fnptr".into(),
            "_w69_devirt_vtable".into(),
            "_w69_probe_fnptr".into(),
            "_w69_probe_vtable".into(),
            "_w69_eq_closure".into(),
        ];
        m.exports = vec![
            ("_w69_devirt_fnptr".into(), f_main_fnptr.0),
            ("_w69_devirt_vtable".into(), f_main_vtable.0),
        ];

        // Construct an exact Rust vtable in `m.data` (32B: slot0=drop(0), slot1=size(8), slot2=align(8), slot3=f_eq).
        let mut vt_bytes = [0u8; 32];
        vt_bytes[8..16].copy_from_slice(&8u64.to_le_bytes());
        vt_bytes[16..24].copy_from_slice(&8u64.to_le_bytes());
        let vtable_off = m.add_data(&vt_bytes, 8);
        m.add_reloc(vtable_off + 24, RelocTarget::Func(f_eq), 0);
        m.vtable_method_relocs.push((vtable_off + 24, 1));

        // `f_eq(target: u64, idx: u64) -> u64`: returns 1 iff `(idx ^ 0x5A) == target` else 0.
        {
            let mut b = FuncBuilder::new(&mut m, f_eq, 0);
            let tgt = b.param(TY_I64, 0);
            let idx = b.param(TY_I64, 1);
            let k = b.konst_new(TY_I64, 0x5A);
            let x = b.bin_new(OP_XOR, TY_I64, idx, k);
            let eq = b.cmp_new(OP_ICMP_EQ, TY_I64, x, tgt);
            let res = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, res, eq, 0);
            b.ret_val(TY_I64, res);
            b.finish();
        }
        // `f_probe_fnptr(n: u64, tgt: u64, eq_fp: ptr) -> u64`: loops `i = 0..n`, returns first `i` where `eq_fp(tgt, i) != 0` else `u64::MAX`.
        {
            let mut b = FuncBuilder::new(&mut m, f_probe_fnptr, 0);
            let n = b.param(TY_I64, 0);
            let tgt = b.param(TY_I64, 1);
            let fp = b.param(TY_PTR, 2);
            let i = b.konst_new(TY_I64, 0);
            let hdr = b.new_block();
            let body = b.new_block();
            let hit = b.new_block();
            let miss = b.new_block();
            b.br(hdr);
            b.place(hdr);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, i, n, body);
            b.br(miss);
            b.place(body);
            let ok = b.call_ind(fp, &[(TY_I64, tgt), (TY_I64, i)], Some(TY_I64)).unwrap();
            let z = b.konst_new(TY_I64, 0);
            b.jmp_cmp(OP_JMP_NE, TY_I64, ok, z, hit);
            b.imm(OP_ADDI, TY_I64, i, i, 1);
            b.br(hdr);
            b.place(hit);
            b.ret_val(TY_I64, i);
            b.place(miss);
            let nf = b.konst_new(TY_I64, u64::MAX);
            b.ret_val(TY_I64, nf);
            b.finish();
        }
        // `f_probe_vtable(n: u64, tgt: u64, vtable: ptr) -> u64`: loads `fp = *(vtable + 24)` inside loop and calls it!
        {
            let mut b = FuncBuilder::new(&mut m, f_probe_vtable, 0);
            let n = b.param(TY_I64, 0);
            let tgt = b.param(TY_I64, 1);
            let vt = b.param(TY_PTR, 2);
            let i = b.konst_new(TY_I64, 0);
            let hdr = b.new_block();
            let body = b.new_block();
            let hit = b.new_block();
            let miss = b.new_block();
            b.br(hdr);
            b.place(hdr);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, i, n, body);
            b.br(miss);
            b.place(body);
            let fp = b.slot(TY_PTR);
            b.load(TY_PTR, fp, vt, 24);
            let ok = b.call_ind(fp, &[(TY_I64, tgt), (TY_I64, i)], Some(TY_I64)).unwrap();
            let z = b.konst_new(TY_I64, 0);
            b.jmp_cmp(OP_JMP_NE, TY_I64, ok, z, hit);
            b.imm(OP_ADDI, TY_I64, i, i, 1);
            b.br(hdr);
            b.place(hit);
            b.ret_val(TY_I64, i);
            b.place(miss);
            let nf = b.konst_new(TY_I64, u64::MAX);
            b.ret_val(TY_I64, nf);
            b.finish();
        }
        // `f_main_fnptr(n, tgt)` passes `FuncAddr(f_eq)` into `f_probe_fnptr`.
        {
            let mut b = FuncBuilder::new(&mut m, f_main_fnptr, 0);
            let n = b.param(TY_I64, 0);
            let tgt = b.param(TY_I64, 1);
            let fp = b.slot(TY_PTR);
            b.func_addr(fp, f_eq);
            let r = b.call(f_probe_fnptr, &[(TY_I64, n), (TY_I64, tgt), (TY_PTR, fp)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // `f_main_vtable(n, tgt)` passes `GlobalAddr(Data(vtable_off))` into `f_probe_vtable`.
        {
            let mut b = FuncBuilder::new(&mut m, f_main_vtable, 0);
            let n = b.param(TY_I64, 0);
            let tgt = b.param(TY_I64, 1);
            let vt = b.slot(TY_PTR);
            b.global_addr(vt, false, vtable_off);
            let r = b.call(f_probe_vtable, &[(TY_I64, n), (TY_I64, tgt), (TY_PTR, vt)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }

        let _stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        for &(name, fid) in &[("_w69_devirt_fnptr", f_main_fnptr), ("_w69_devirt_vtable", f_main_vtable)] {
            let nf = m.native_fns[fid.0 as usize].as_ref().expect("must compile native");
            // `blr xN` encoding: `(w & 0xFFFF_FC1F) == 0xD63F_0000`; `bl` encoding: `(w & 0xFC00_0000) == 0x9400_0000`.
            assert!(
                !nf.words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xD63F_0000),
                "{name} MUST have 0 `blr` indirect calls after devirtualization! words={:08x?}",
                nf.words
            );
            assert!(
                !nf.words.iter().any(|&w| (w & 0xFC00_0000) == 0x9400_0000),
                "{name} MUST inline the devirtualized `eq` closure directly into the probe loop (0 `bl`)! words={:08x?}",
                nf.words
            );
            assert!(nf.unwind.frameless, "{name} should become a frameless leaf loop!");
        }

        let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
        for sym in ["_w69_devirt_fnptr", "_w69_devirt_vtable"] {
            let addr = jit.fn_addr(sym_hash(sym)).expect(sym);
            let func: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
            assert_eq!(func(256, 0x5A ^ 42), 42, "{sym} hit at 42");
            assert_eq!(func(256, 0x5A ^ 0), 0, "{sym} hit at 0");
            assert_eq!(func(256, 0x5A ^ 255), 255, "{sym} hit at 255");
            assert_eq!(func(100, 0x5A ^ 200), u64::MAX, "{sym} miss");
        }
    }

    #[test]
    fn wave86_o3_eliminates_loop_bounds_check_with_parity_to_o2() {
        let ctx = MetalContext::host_only();
        let build_mod = || {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 4, blocks: 32 }).unwrap();
            let f_sum = m.declare_func();
            m.add_export("_w86_sum_bce", f_sum);
            let mut b = FuncBuilder::new(&mut m, f_sum, 0);
            let ptr = b.param(TY_PTR, 0);
            let len = b.param(TY_I64, 1);
            let acc = b.konst_new(TY_I64, 0);
            let i = b.konst_new(TY_I64, 0);
            let hdr = b.new_block();
            let body = b.new_block();
            let trap = b.new_block();
            let inb = b.new_block();
            let exit = b.new_block();
            b.br(hdr);
            b.place(hdr);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, i, len, body);
            b.br(exit);
            b.place(body);
            // Redundant slice bounds check `if i < len { inb } else { trap }` inside loop body!
            b.jmp_cmp(OP_JMP_ULT, TY_I64, i, len, inb);
            b.br(trap);
            b.place(inb);
            let off = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, off, i, 3);
            let elem_ptr = b.bin_new(OP_ADD, TY_PTR, ptr, off);
            let val = b.slot(TY_I64);
            b.load(TY_I64, val, elem_ptr, 0);
            b.bin(OP_ADD, TY_I64, acc, acc, val);
            b.imm(OP_ADDI, TY_I64, i, i, 1);
            b.br(hdr);
            b.place(trap);
            b.trap();
            b.place(exit);
            b.ret_val(TY_I64, acc);
            b.finish();
            (m, f_sum)
        };
        for mode in [2u8, 3u8] {
            let (mut m, f_sum) = build_mod();
            let _stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(mode));
            let nf = m.native_fns[f_sum.0 as usize].as_ref().expect("must compile native");
            // `brk #imm` encoding: `(w & 0xFFE0_001F) == 0xD420_0000`.
            assert!(
                !nf.words.iter().any(|&w| (w & 0xFFE0_001F) == 0xD420_0000),
                "-O{mode} must eliminate redundant loop bounds-check trap (0 `brk` insns)! words={:08x?}",
                nf.words
            );
        }
    }

    /// Wave 122 (`#2980`): `I-02 × Stencil-Fallback` ABI soundness regression test!
    /// Simulates BOTH real `rustc-main` crashes on a 4-function context-pinned call tree (`main -> a -> b -> c`):
    /// - Case 1 (Crash #1): `b` (`PinnedCallee`) falls back to stencil while `a` is native.
    /// - Case 2 (Crash #2): `main` (`BoundaryRoot`) falls back to stencil while `a`/`b`/`c` are native.
    /// Verifies `repair_ctx_pin_for_stencil_fallbacks` demotes affected roles, recompiles affected callers/callees,
    /// satisfies `native[fid].is_none() => Unpinned`, AND executes the MIXED native+stencil image bit-exact on `MAP_JIT`!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave122_ctx_pin_stencil_fallback_repair_both_callee_and_root_live_jit() {
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;
        use std::sync::atomic::AtomicUsize;

        let ctx = MetalContext::host_only();
        // Helper builds a 4-function module (`f0=main`, `f1=a`, `f2=b`, `f3=c`) where `ctx_ptr` flows through
        // `Gpr(0)` across 3 internal hops (each reading a distinct offset from `ctx_ptr` so `I-02` pins `f1,f2,f3`!).
        let build_tree = || {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 32 }).unwrap();
            let f0 = m.declare_func();
            let f1 = m.declare_func();
            let f2 = m.declare_func();
            let f3 = m.declare_func();
            m.entry_func = f0.0;
            m.names = vec![
                "_w122_ctx_tree".into(),
                "_w122_f1".into(),
                "_w122_f2".into(),
                "_w122_f3".into(),
            ];
            m.add_export("_w122_ctx_tree", f0);

            // f3(ctx: *const u64, x: u64) -> *ctx.add(2) + x
            {
                let mut b = FuncBuilder::new(&mut m, f3, 0);
                let p = b.param(TY_PTR, 0);
                let x = b.param(TY_I64, 1);
                let v = b.slot(TY_I64);
                b.load(TY_I64, v, p, 16);
                let s = b.bin_new(OP_ADD, TY_I64, v, x);
                b.ret_val(TY_I64, s);
                b.finish();
            }
            // f2(ctx: *const u64, x: u64) -> *ctx.add(1) + f3(ctx, x) + f3(ctx, x+1)
            {
                let mut b = FuncBuilder::new(&mut m, f2, 0);
                let p = b.param(TY_PTR, 0);
                let x = b.param(TY_I64, 1);
                let v = b.slot(TY_I64);
                b.load(TY_I64, v, p, 8);
                let r1 = b.call(f3, &[(TY_PTR, p), (TY_I64, x)], Some(TY_I64)).unwrap();
                let x1 = b.slot(TY_I64);
                b.imm(OP_ADDI, TY_I64, x1, x, 1);
                let r2 = b.call(f3, &[(TY_PTR, p), (TY_I64, x1)], Some(TY_I64)).unwrap();
                let s1 = b.bin_new(OP_ADD, TY_I64, v, r1);
                let s2 = b.bin_new(OP_ADD, TY_I64, s1, r2);
                b.ret_val(TY_I64, s2);
                b.finish();
            }
            // f1(ctx: *const u64, x: u64) -> *ctx.add(0) + f2(ctx, x) + f2(ctx, x+2)
            {
                let mut b = FuncBuilder::new(&mut m, f1, 0);
                let p = b.param(TY_PTR, 0);
                let x = b.param(TY_I64, 1);
                let v = b.slot(TY_I64);
                b.load(TY_I64, v, p, 0);
                let r1 = b.call(f2, &[(TY_PTR, p), (TY_I64, x)], Some(TY_I64)).unwrap();
                let x2 = b.slot(TY_I64);
                b.imm(OP_ADDI, TY_I64, x2, x, 2);
                let r2 = b.call(f2, &[(TY_PTR, p), (TY_I64, x2)], Some(TY_I64)).unwrap();
                let s1 = b.bin_new(OP_ADD, TY_I64, v, r1);
                let s2 = b.bin_new(OP_ADD, TY_I64, s1, r2);
                b.ret_val(TY_I64, s2);
                b.finish();
            }
            // f0(ctx: *const u64, x: u64) -> f1(ctx, x) + f1(ctx, x+3)
            {
                let mut b = FuncBuilder::new(&mut m, f0, 0);
                let p = b.param(TY_PTR, 0);
                let x = b.param(TY_I64, 1);
                let r1 = b.call(f1, &[(TY_PTR, p), (TY_I64, x)], Some(TY_I64)).unwrap();
                let x3 = b.slot(TY_I64);
                b.imm(OP_ADDI, TY_I64, x3, x, 3);
                let r2 = b.call(f1, &[(TY_PTR, p), (TY_I64, x3)], Some(TY_I64)).unwrap();
                let s = b.bin_new(OP_ADD, TY_I64, r1, r2);
                b.ret_val(TY_I64, s);
                b.finish();
            }
            m
        };

        let expected = |data: &[u64; 3], x: u64| -> u64 {
            let f3 = |x: u64| data[2].wrapping_add(x);
            let f2 = |x: u64| data[1].wrapping_add(f3(x)).wrapping_add(f3(x + 1));
            let f1 = |x: u64| data[0].wrapping_add(f2(x)).wrapping_add(f2(x + 2));
            f1(x).wrapping_add(f1(x + 3))
        };

        let pool = concorde_cpu::Pool::new(1);
        let pin_regs = crate::prefetch::PinnedAbiReg::triple_arm64();
        let data = [100u64, 200u64, 300u64];

        // Test ALL three failure positions:
        //   - `fallback_fid = 1` (`PinnedCallee` directly called by `BoundaryRoot` `f0` — catches stale setup_site!),
        //   - `fallback_fid = 2` (interior `PinnedCallee`),
        //   - `fallback_fid = 0` (`BoundaryRoot` itself)!
        for fallback_fid in [1usize, 2usize, 0usize] {
            let mut m = build_tree();
            let n_funcs = m.n_funcs as usize;
            let fn_ranges = lift::LiftView::from_module(&m).fn_ranges;
            let mut fns: Vec<Option<SsaFn>> = (0..n_funcs as u32)
                .map(|fid| {
                    let mut f = lift::lift_fn(&m, fid).expect("lift");
                    mem2reg::run(&mut f);
                    Some(f)
                })
                .collect();
            let exports = vec![0u32];
            let addr_taken: Vec<u32> = Vec::new();
            let canon: Vec<u32> = (0..n_funcs as u32).collect();
            let mut plan = crate::prefetch::analyze_context_pinning_with_slab(
                Some(&pool),
                &fns,
                &exports,
                &addr_taken,
                &pin_regs,
                None,
            );
            assert!(
                crate::ctx_pin_has_any_role(&plan, fallback_fid),
                "precondition: fid={fallback_fid} must initially have a pinned role (plan={:?})",
                plan.roles
            );

            // Initial compile pass: simulate backend stencil fallback ONLY on `fallback_fid`!
            let mut native: Vec<Option<concorde_codegen::ir::NativeFn>> = vec![None; n_funcs];
            let native_cnt = AtomicUsize::new(0);
            for fid in 0..n_funcs {
                if fid == fallback_fid {
                    continue;
                }
                let nf = crate::emit_a64::compile_fn_for_target_with_context_pin(
                    fns[fid].as_ref().unwrap(),
                    crate::emit_a64::A64Target::Macos,
                    true,
                    true,
                    None,
                    Some(&plan),
                )
                .expect("native compile");
                native[fid] = Some(nf);
                native_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }

            crate::repair_ctx_pin_for_stencil_fallbacks(
                &pool,
                &m,
                &fn_ranges,
                &mut fns,
                &mut native,
                &native_cnt,
                &mut plan,
                &canon,
                None,
                &|fid, f, p| {
                    if fid == fallback_fid {
                        return None;
                    }
                    crate::emit_a64::compile_fn_for_target_with_context_pin(
                        f,
                        crate::emit_a64::A64Target::Macos,
                        true,
                        true,
                        None,
                        Some(p),
                    )
                },
            );

            assert!(native[fallback_fid].is_none(), "fallback_fid={fallback_fid} must stay stencil-compiled");
            assert!(
                !crate::ctx_pin_has_any_role(&plan, fallback_fid),
                "repaired plan must leave fallback_fid={fallback_fid} strictly Unpinned!"
            );

            m.native_fns = native;
            let jit = JitImage::load(&m, JitConfig::default()).expect("mixed native+stencil JIT load");
            let addr = jit.fn_addr(sym_hash("_w122_ctx_tree")).expect("_w122_ctx_tree");
            let func: extern "C" fn(*const u64, u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
            for x in [0u64, 7, 42, 1000] {
                assert_eq!(
                    func(data.as_ptr(), x),
                    expected(&data, x),
                    "mixed native+stencil execution mismatch for fallback_fid={fallback_fid}, x={x}"
                );
            }
        }
    }

    /// Wave 123 (`#3011` §1): End-to-end `optimize_module` live wiring of `I-12b` 32B/iter (`2× V128`) `VecTbl`
    /// SIMD DFA byte-scan loop rewriter on a 2-pointer Rust `slice::Iter<u8>` identifier scanner (`a..=z | A..=Z | 0..=9 | _`),
    /// verifying NEON `tbl` emission AND bit-exact live Apple Silicon `MAP_JIT` execution across lengths `0..=100`!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave123_optimize_module_simd_dfa_byte_scan_32b_vectbl_live_jit() {
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 32 }).unwrap();
        let f_scan = m.declare_func();
        m.entry_func = f_scan.0;
        m.names = vec!["_w123_eat_ident".into()];
        m.add_export("_w123_eat_ident", f_scan);

        // 2-pointer Rust `slice::Iter<u8>` ident scanner: `while cur < end { let b = *cur; if is_ident(b) { cur += 1 } else { break } } return cur - ptr;`
        {
            let mut b = FuncBuilder::new(&mut m, f_scan, 0);
            let ptr = b.param(TY_PTR, 0);
            let len = b.param(TY_I64, 1);
            let end = b.bin_new(OP_ADD, TY_PTR, ptr, len);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr);

            let hdr = b.new_block();
            let body = b.new_block();
            let chk_upper = b.new_block();
            let chk_digit = b.new_block();
            let chk_under = b.new_block();
            let step = b.new_block();
            let exit = b.new_block();

            b.br(hdr);
            b.place(hdr);
            b.jmp_cmp(OP_JMP_ULT, TY_PTR, cur, end, body);
            b.br(exit);

            b.place(body);
            let ch = b.slot(TY_I8);
            b.load(TY_I8, ch, cur, 0);
            let d_lo = b.slot(TY_I8);
            b.imm(OP_SUBI, TY_I8, d_lo, ch, b'a' as u32);
            let k25 = b.konst_new(TY_I8, 25);
            b.jmp_cmp(OP_JMP_ULE, TY_I8, d_lo, k25, step);
            b.br(chk_upper);

            b.place(chk_upper);
            let d_hi = b.slot(TY_I8);
            b.imm(OP_SUBI, TY_I8, d_hi, ch, b'A' as u32);
            b.jmp_cmp(OP_JMP_ULE, TY_I8, d_hi, k25, step);
            b.br(chk_digit);

            b.place(chk_digit);
            let d_dig = b.slot(TY_I8);
            b.imm(OP_SUBI, TY_I8, d_dig, ch, b'0' as u32);
            let k9 = b.konst_new(TY_I8, 9);
            b.jmp_cmp(OP_JMP_ULE, TY_I8, d_dig, k9, step);
            b.br(chk_under);

            b.place(chk_under);
            let k_us = b.konst_new(TY_I8, b'_' as u64);
            b.jmp_cmp(OP_JMP_EQ, TY_I8, ch, k_us, step);
            b.br(exit);

            b.place(step);
            b.imm(OP_ADDI, TY_PTR, cur, cur, 1);
            b.br(hdr);

            b.place(exit);
            let diff = b.bin_new(OP_SUB, TY_I64, cur, ptr);
            b.ret_val(TY_I64, diff);
            b.finish();
        }

        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        assert!(
            stats.vectorized_loops >= 1,
            "Wave 123 I-12b SIMD DFA must rewrite 2-pointer ident scanner (stats={stats:?})"
        );
        let nf = m.native_fns[f_scan.0 as usize].as_ref().expect("native compile _w123_eat_ident");
        // ARM64 `tbl.16b vd, {vn.16b}, vm.16b` encoding: `0x4E00_0000` (mask `0xFFE0_FC00`).
        let tbl_cnt = nf.words.iter().filter(|&&w| (w & 0xFFE0_FC00) == 0x4E00_0000).count();
        assert!(
            tbl_cnt >= 2,
            "32B/iter SIMD DFA must emit NEON `tbl` instructions (got {tbl_cnt}); words={:08x?}",
            nf.words
        );

        let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
        let addr = jit.fn_addr(sym_hash("_w123_eat_ident")).expect("_w123_eat_ident");
        let f_jit: extern "C" fn(*const u8, usize) -> usize = unsafe { std::mem::transmute(addr as *const ()) };

        for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64, 99, 100] {
            let buf = vec![b'a'; len];
            assert_eq!(f_jit(buf.as_ptr(), len), len, "all-ident len={len}");
            for brk in [0usize, 1, 15, 16, 17, 31, 32, 33, len.saturating_sub(1)] {
                if brk < len {
                    let mut b2 = vec![b'Z'; len];
                    b2[brk] = b' ';
                    assert_eq!(f_jit(b2.as_ptr(), len), brk, "break at {brk} in len={len}");
                }
            }
        }
    }

    /// Wave 125 (`#3076`): Verify BOTH `CONCORDE_SLAB_ALLOC` (`I-07` MT-TLS `mimalloc` slab) and
    /// `CONCORDE_PREFETCH` (`I-10` ROB-aware prefetch) are **DEFAULT-ON at `-O3`+**, cleanly opt-out via
    /// `=0|off|false|no` or `CONCORDE_NO_*=1`, and stay opt-in at `-O2` (and always OFF at `-O0`/`-O1`).
    #[test]
    fn wave125_slab_alloc_and_prefetch_default_on_at_o3_with_opt_outs_and_o2_opt_in() {
        use crate::alloc_opt::{env_default_on_at_o3, prefetch_enabled_for_opt_mode, slab_alloc_enabled_for_opt_mode};

        // 1. Default (no env vars): OFF at -O0/-O1/-O2, ON at -O3/-O4!
        assert!(!env_default_on_at_o3(0, None, None));
        assert!(!env_default_on_at_o3(1, None, None));
        assert!(!env_default_on_at_o3(2, None, None));
        assert!(env_default_on_at_o3(3, None, None));
        assert!(env_default_on_at_o3(4, None, None));

        // 2. Explicit opt-in (`=1`/`true`/`on`): works at -O2 and -O3+, still OFF at -O0/-O1.
        for on in ["1", "true", "on", "yes"] {
            assert!(!env_default_on_at_o3(0, Some(on), None));
            assert!(!env_default_on_at_o3(1, Some(on), None));
            assert!(env_default_on_at_o3(2, Some(on), None), "opt-in {on} at -O2");
            assert!(env_default_on_at_o3(3, Some(on), None), "opt-in {on} at -O3");
        }

        // 3. Explicit opt-out (`=0|off|false|no`, case-insensitive): OFF even at -O3/-O4!
        for off in ["0", "off", "OFF", "false", "FALSE", "no", "NO"] {
            assert!(!env_default_on_at_o3(2, Some(off), None), "opt-out {off} at -O2");
            assert!(!env_default_on_at_o3(3, Some(off), None), "opt-out {off} at -O3");
            assert!(!env_default_on_at_o3(4, Some(off), None), "opt-out {off} at -O4");
        }

        // 4. `CONCORDE_NO_*` kill-switch overrides BOTH default-ON and explicit `=1` (unless falsy `=0`).
        for kill in ["1", "true", ""] {
            assert!(!env_default_on_at_o3(3, None, Some(kill)));
            assert!(!env_default_on_at_o3(3, Some("1"), Some(kill)));
            assert!(!env_default_on_at_o3(2, Some("1"), Some(kill)));
        }
        assert!(env_default_on_at_o3(3, None, Some("0")));
        assert!(env_default_on_at_o3(3, None, Some("false")));

        // 5. Live process-default check (when test runner has none of those env vars set).
        if std::env::var_os("CONCORDE_SLAB_ALLOC").is_none()
            && std::env::var_os("CONCORDE_NO_SLAB_ALLOC").is_none()
            && std::env::var_os("CONCORDE_NO_ALLOC_OPT").is_none()
        {
            assert!(!slab_alloc_enabled_for_opt_mode(0));
            assert!(!slab_alloc_enabled_for_opt_mode(1));
            assert!(!slab_alloc_enabled_for_opt_mode(2));
            assert!(slab_alloc_enabled_for_opt_mode(3));
            assert!(slab_alloc_enabled_for_opt_mode(4));
            assert!(!slab_alloc_enabled_for_opt_mode(5));
            assert!(!slab_alloc_enabled_for_opt_mode(6));
        }
        if std::env::var_os("CONCORDE_PREFETCH").is_none() && std::env::var_os("CONCORDE_NO_PREFETCH").is_none() {
            assert!(!prefetch_enabled_for_opt_mode(0));
            assert!(!prefetch_enabled_for_opt_mode(1));
            assert!(!prefetch_enabled_for_opt_mode(2));
            assert!(prefetch_enabled_for_opt_mode(3));
            assert!(prefetch_enabled_for_opt_mode(4));
            assert!(!prefetch_enabled_for_opt_mode(5));
            assert!(!prefetch_enabled_for_opt_mode(6));
        }
    }

    /// Wave 127 (`FTLC #1` / `#3145`): Verify `FnFeatures::scan` structural bitflags AND FTLC-style
    /// `verify_feature_gates` soundness (gating `ub`, `mem_opt`, `split`, `simd_dfa`, `loop_opt`, `classes`
    /// produces 100% identical IR fingerprints vs running ungated!).
    #[test]
    fn wave127_verify_feature_gates_and_streaming_ssa_release() {
        use crate::ir::{AbiReg, GlobalKind, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty};
        use crate::FnFeatures;

        // 1. Minimal 1-block arithmetic leaf -> ZERO cycle/mem/call/slot/switch/trap/float/vec bits!
        let mut f_leaf = SsaFn::new(0, "_w127_leaf".into());
        {
            let b0 = f_leaf.new_block();
            let a = f_leaf.new_val(Ty::I64);
            let b = f_leaf.new_val(Ty::I64);
            let c = f_leaf.new_val(Ty::I64);
            f_leaf.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)];
            f_leaf.blocks[b0.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBin { dst: c, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: b },
            ];
            f_leaf.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c)]);
        }
        let fl = FnFeatures::scan(&f_leaf);
        assert_eq!(fl.0, 0, "pure 1-block add leaf must have 0 optional feature bits: {fl:?}");

        // Verify ungated passes AND `*_with_features` hooks are 100% no-ops when `FnFeatures` gates them out!
        let cfg3 = crate::OptConfig::for_mode(3);
        let before_dump = crate::dump::text(&f_leaf);
        assert!(!crate::ub::run(&mut f_leaf, false));
        assert!(!crate::ub::run(&mut f_leaf, true));
        assert!(!crate::mem_opt::run(&mut f_leaf));
        assert!(!crate::loop_opt::run(&mut f_leaf, &cfg3).changed);
        assert!(!crate::loop_opt::finish(&mut f_leaf, &cfg3));
        assert!(!crate::classes::finish(&mut f_leaf));
        assert_eq!(crate::vectorize::run_with_features(&mut f_leaf, &cfg3, fl), 0);
        assert_eq!(crate::vectorize::run_straight_with_features(&mut f_leaf, cfg3.target, fl), 0);
        assert_eq!(crate::unroll::full_with_features(&mut f_leaf, 3, fl), 0);
        let mut done_empty = Vec::new();
        assert_eq!(crate::unroll::partial_with_features(&mut f_leaf, 3, &mut done_empty, fl), 0);
        assert_eq!(
            crate::prefetch::rewrite_byte_scan_loops_to_simd_dfa_with_features(&mut f_leaf, fl, true).loops_rewritten,
            0
        );
        let pf_cfg = crate::prefetch::PrefetchConfig::for_target(crate::prefetch::PrefetchTarget::Arm64Apple);
        let pf_st = crate::prefetch::emit_ssa_prefetches_for_fn_with_features(&mut f_leaf, fl, &pf_cfg, None, |_, _, _, _| None);
        assert_eq!(pf_st.tier1.loops_scanned + pf_st.group.prefetches_emitted, 0);
        assert_eq!(crate::dump::text(&f_leaf), before_dump, "gated passes must be 100% no-op on leaf");

        // 2. Rich function with loop, i8 load, global rodata, slot, trap, bitwise, and div/rem -> all bits exact!
        let mut f_rich = SsaFn::new(1, "_w127_rich".into());
        {
            let b0 = f_rich.new_block();
            let b1 = f_rich.new_block();
            let b2 = f_rich.new_block();
            let _s = f_rich.new_slot(16, 8, 0);
            let p = f_rich.new_val(Ty::Ptr);
            let g = f_rich.new_val(Ty::Ptr);
            let ch = f_rich.new_val(Ty::I8);
            let x = f_rich.new_val(Ty::I64);
            let r = f_rich.new_val(Ty::I64);
            f_rich.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, x)];
            f_rich.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::GlobalAddr { dst: g, kind: GlobalKind::Rodata(0) },
                Inst::IntBinImm { dst: r, ty: Ty::I64, op: IntBinOp::URem, lhs: x, imm: 5 },
            ];
            f_rich.blocks[b0.index()].term = Terminator::Jump(b1);
            f_rich.blocks[b1.index()].insts = vec![Inst::Load { dst: ch, ty: Ty::I8, ptr: p, off: 0 }];
            f_rich.blocks[b1.index()].term = Terminator::BrICmpImm {
                ty: Ty::I8,
                op: ICmpOp::Eq,
                lhs: ch,
                imm: 0,
                then_bb: b2,
                else_bb: b1,
            };
            f_rich.blocks[b2.index()].term = Terminator::Trap;
        }
        let fr = FnFeatures::scan(&f_rich);
        assert!(fr.contains(
            FnFeatures::MULTI_BLOCK
                | FnFeatures::HAS_CYCLE
                | FnFeatures::HAS_SLOTS
                | FnFeatures::HAS_LOAD
                | FnFeatures::HAS_I8_LOAD
                | FnFeatures::HAS_GLOBAL_RODATA
                | FnFeatures::HAS_DIV_REM
                | FnFeatures::HAS_ICMP_OR_OVF
                | FnFeatures::HAS_TRAP_OR_UNREACH
        ));
        assert!(!fr.has(FnFeatures::HAS_CALL | FnFeatures::HAS_FLOAT | FnFeatures::HAS_ATOMIC | FnFeatures::HAS_VEC));

        // 3. Streaming Stage-5 `SsaFn` release at `-O2` (`ctx_pin_state == None`) compiles cleanly!
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(
            &ctx,
            concorde_codegen::ir::Caps { ops: 64, funcs: 1, blocks: 8 },
        )
        .unwrap();
        let fid = m.declare_func();
        m.names = vec!["_w127_stream_add".into()];
        {
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let a = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);
            let s = b.bin_new(OP_ADD, TY_I64, a, y);
            b.ret_val(TY_I64, s);
            b.finish();
        }
        let st = crate::optimize_module(&mut m, crate::OptConfig::for_mode(2));
        assert_eq!(st.native_fns, 1, "streaming Stage-5 release at -O2 must produce native fn");
    }
}
