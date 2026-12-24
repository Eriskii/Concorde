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

use std::sync::atomic::{AtomicUsize, Ordering};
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
pub mod emit_a64;
#[cfg(test)]
mod exec;
pub mod gvn;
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
pub mod peep_a64;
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
    let lifted_cnt = AtomicUsize::new(0);
    let sroa_cnt = AtomicUsize::new(0);
    let prom_cnt = AtomicUsize::new(0);
    let fns_raw = DisjointMut::new(&mut fns);
    pool.for_each_claimed(n_funcs, 8, |fid| {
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
    // Reuse `LiftView`'s precomputed `fn_ranges` across `ReadOnlyData`, `inline`, and `layout` (saving 5-6 full
    // scans of `m.ops`), while immediately releasing the immutable borrow on `m`!
    let fn_ranges = lift_view.fn_ranges;
    let fn_ranges_ref: &[(u32, u32)] = &fn_ranges;

    // Stage 1.5: Whole-program interprocedural `FnAttrs` (`NO_UNWIND`/`READ_ONLY`/`NO_MEM`/`PURE`) +
    // dead landing-pad pruning BEFORE inlining (skip alias summaries until right before Stage 3!).
    let (mut fn_attrs, pruned_s15) = if bisect.skip_attrs {
        (vec![attrs::FnAttrs::default(); n_funcs], vec![false; n_funcs])
    } else {
        let (a, _, p) = attrs::analyze_and_prune_tracking_opts(&mut fns, m, false);
        (a, p)
    };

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
        pool.for_each_claimed(n_funcs, 16, |fid| {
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
            pool.for_each_claimed(n_funcs, 8, |fid| {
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
                    if !bisect.skip_gvn && (has_ind_call || f.inst_count() <= 384) {
                        if f.blocks.len() >= 12 {
                            mid_ch |= gvn::fold_switch_chains(f);
                        }
                        mid_ch |= gvn::run_with_attrs(f, 1, fn_attrs_opt);
                        if mid_ch && !bisect.skip_sccp {
                            sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_mid_opt);
                        }
                    }
                }
            });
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
            let (inl2, mod2) = inline::run_round2_with_cgscc(&mut fns, m, &cfg, Some(fn_ranges_ref), Some(&cgscc_r2));
            stats.inlined_calls += inl2;
            timing::phase("2 inline, round 2", t_r2);
            inlined_r1_vec = inlined_r1;
            inlined_r2 = mod2;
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
    // Reuse `ro_data_init` directly (inlining copies existing bodies and never introduces new writes to `m.data`!),
    // eliminating a redundant serial whole-module `ReadOnlyData::analyze_with_ranges` scan on 100k+ functions!
    let ro_data_post = ro_data_init;
    let ro_post_opt = ro_data_post.as_ref().filter(|d| !d.is_empty());
    let fn_attrs_opt = (!bisect.skip_attrs).then_some(fn_attrs.as_slice());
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
    let fns_raw = DisjointMut::new(&mut fns);
    pool.for_each_claimed(n_funcs, 4, |fid| {
        // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread.
        let slot = unsafe { fns_raw.get_mut(fid) };
        let Some(f) = slot.as_mut() else { return };
        let _t = timing::function("3: middle", f);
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
        if needs_post_sroa {
            if !bisect.skip_mem2reg && has_live_slots {
                p_tot = mem2reg::run(f);
            }
            if cfg.opt_mode >= 1 && !bisect.skip_mem_opt && modified_after_mid {
                mem_opt::lower_mem_intrinsics(f, mem_ids, cfg.opt_mode);
            }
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
        }
        let rounds = if cfg.opt_mode >= 3 && !f.is_cold { 2 } else { 1 };
        let mut need_final_cleanup = false;
        for r in 0..rounds {
            let mut ch = false;
            let skip_redundant_r0 = r == 0 && !modified_after_mid && s_tot == 0 && p_tot == 0;
            let ub_ch = cfg.opt_mode >= 2 && check::pass(f, "ub", |f| ub::run(f, false));
            ch |= ub_ch;
            if !skip_redundant_r0 || ub_ch {
                if !bisect.skip_sccp {
                    ch |= sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_post_opt);
                }
                if !bisect.skip_mem_opt {
                    ch |= mem_opt::lower_mem_intrinsics(f, mem_ids, cfg.opt_mode);
                }
            }
            if !bisect.skip_gvn {
                ch |= gvn::run_with_attrs(f, cfg.opt_mode, fn_attrs_opt);
            }
            let mem_ch = if !bisect.skip_mem_opt && cfg.opt_mode >= 2 {
                mem_opt::run_with_attrs(f, fn_attrs_opt)
            } else {
                false
            };
            // When `mem_opt` forwards `sret_copy`/`field_once_written`/`RLE` loads in `r == 0`, fold & CSE them via
            // `sccp + gvn` BEFORE `loop_opt` runs `ranges -> vectorize -> unroll -> loop_rotation` so `ranges` and
            // `vectorize` see 100% clean SSA bounds before loop shapes are rotated or unrolled!
            let mut post_mem_ch = false;
            if r == 0 && mem_ch && cfg.opt_mode >= 2 {
                if !bisect.skip_sccp {
                    post_mem_ch |= sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_post_opt);
                }
                if !bisect.skip_gvn {
                    post_mem_ch |= gvn::run_with_attrs(f, cfg.opt_mode, fn_attrs_opt);
                }
            }
            // Fields beside arrays that are indexed, as values: the counter of `for x in [a, b, c]`.
            // Tables that are copied to the stack to be read there: the constant itself.
            if cfg.opt_mode >= 2 && !bisect.skip_mem2reg && !bisect.skip_gvn && !bisect.skip_sccp {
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
                    if !bisect.skip_sroa && sroa::run_with_attrs(f, fn_attrs_opt) > 0 {
                        mem2reg::run(f);
                        gvn::run_with_attrs(f, cfg.opt_mode, fn_attrs_opt);
                    }
                }
            }
            // `ranges` (in `gvn`) has used what unreachable arms say about their conditions.
            if cfg.opt_mode >= 2 && check::pass(f, "ub.arms", |f| ub::run(f, true)) {
                post_mem_ch |= sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_post_opt);
            }
            dump::stage(f, "before loop_opt");
            let mut ls_changed = false;
            if !bisect.skip_loop_opt && cfg.opt_mode >= 2 {
                let ls = loop_opt::run_with_attrs(f, &cfg, fn_attrs_opt);
                ls_changed = ls.changed;
                vec_cnt.fetch_add(ls.vectorized_loops, Ordering::Relaxed);
                bce_cnt.fetch_add(ls.bce_removed, Ordering::Relaxed);
                tce_cnt.fetch_add(ls.tce_applied, Ordering::Relaxed);
                dump::stage(f, "after loop_opt");
                // An array on the stack that a loop went through may be read and written at known places now.
                if ls.unrolled > 0 && !bisect.skip_sroa && !bisect.skip_mem2reg && f.slots.iter().any(|s| !s.dead) {
                    if !bisect.skip_gvn {
                        gvn::run_with_attrs(f, cfg.opt_mode, fn_attrs_opt);
                    }
                    if sroa::run_with_attrs(f, fn_attrs_opt) > 0 {
                        mem2reg::run(f);
                    }
                }
            }
            let post_gvn_ch = mem_ch || post_mem_ch || ls_changed;
            ch |= post_gvn_ch;
            need_final_cleanup = ls_changed || (r > 0 && mem_ch);
            if !ch || (!ls_changed && !post_mem_ch) || (!post_gvn_ch && f.blocks.len() == 1) {
                break;
            }
        }
        if !bisect.skip_loop_opt {
            need_final_cleanup |= loop_opt::finish(f, &cfg);
        }
        if cfg.opt_mode >= 2 && need_final_cleanup {
            if !bisect.skip_sccp {
                sccp::run_with_all_data(f, vt_opt, rodata_opt, ro_post_opt);
            }
            if !bisect.skip_gvn {
                gvn::run_with_attrs(f, cfg.opt_mode, fn_attrs_opt);
            }
        }
        if cfg.vectorize && cfg.opt_mode >= 2 && !f.is_cold {
            vectorize::run_straight(f, cfg.target);
        }
        // Last of all: nothing below reads what a comparison is about.
        if cfg.opt_mode >= 2 && !f.is_cold {
            classes::finish(f);
        }
        if !bisect.skip_layout {
            layout::order_blocks_with_cold(f, cold_fns_ref, imports_ref);
        }
    });
    drop(ro_data_post);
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

    // Stage 4: BOLT-style hot/cold `__TEXT.__text` function layout order.
    if cfg.hot_cold_layout && !bisect.skip_layout {
        m.func_order = layout::compute_func_order_with_ranges(&fns, m, Some(fn_ranges_ref));
    }

    // Stage 5: Parallel native backend (ARM64 Mach-O/ELF or x86_64 SysV AMD64 ELF).
    let t_back = Instant::now();
    let mut native: Vec<Option<NativeFn>> = vec![None; n_funcs];
    let native_cnt = AtomicUsize::new(0);
    let fns_ref: &[Option<SsaFn>] = &fns;
    let nat_raw = DisjointMut::new(&mut native);
    let target = cfg.target;
    let run_peep = !bisect.skip_peep;
    let run_sched = !bisect.skip_sched && cfg.opt_mode >= 2;
    // Small callees first, so that a caller's register allocation knows what their code overwrites.
    // Only x86-64 consumes `Clobbers` today; skip the call-graph order and wavefront barriers on ARM64.
    let ipra = (cfg.opt_mode >= 2 && target.is_x86_64()).then(|| {
        let canon = inline::compute_canon_of(m, fns_ref);
        let order = ipra::Order::of_program(pool, fns_ref, &canon);
        let clobbers = ipra::Clobbers::new(&order, canon);
        (order, clobbers)
    });
    let clobbers = ipra.as_ref().map(|(_, c)| c);
    let compile = |fid: usize| {
        if !bisect.allow_native_fid(fid) {
            return;
        }
        let Some(f) = fns_ref[fid].as_ref() else { return };
        let _t = timing::function("5: back end", f);
        let compiled = match target {
            OptTarget::Arm64Macos => {
                emit_a64::compile_fn_for_target_with_opts(f, emit_a64::A64Target::Macos, run_peep, run_sched, clobbers)
            }
            OptTarget::Arm64Linux => {
                let t = if cfg.elf_lib { emit_a64::A64Target::LinuxLib } else { emit_a64::A64Target::Linux };
                emit_a64::compile_fn_for_target_with_opts(f, t, run_peep, run_sched, clobbers)
            }
            OptTarget::X86_64Linux | OptTarget::X86_64Macos => {
                let macos = target == OptTarget::X86_64Macos;
                let t = x64::X64Target { macos, lib: cfg.elf_lib && !macos, features: cfg.x64_features };
                x64::compile_fn_with(f, &t, clobbers)
            }
        };
        if let Some(nf) = compiled {
            native_cnt.fetch_add(1, Ordering::Relaxed);
            // SAFETY: each `fid` in `0..n_funcs` is claimed by at most one thread.
            unsafe {
                *nat_raw.get_mut(fid) = Some(nf);
            }
        }
    };
    match &ipra {
        Some((order, _)) => order.run(pool, |fid| compile(fid as usize)),
        None => pool.for_each_claimed(n_funcs, 4, compile),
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
            of: &|_, _| runcheck::Kept::default(),
            own: &|_| runcheck::Kept::default(),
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
}
