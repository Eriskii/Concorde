//! Parallel optimizing mid-end (`crates/concorde-lower/src/opt/`) active ONLY for `-O1`/`-O2`/`-O3`/`-Os`/`-Oz`/`-O4+`.
//!
//! **ZERO overhead on `opt_mode::DEFAULT` (`-O0`) and `opt_mode::FAST` (`--fast`)**: `OptCfg::NONE.any() == false`
//! short-circuits before any CFG or analysis work runs.
//!
//! Passes:
//! - [`sroa`]: `OP_COPYN(0|1|2|4|8|16)` scalarization, non-escaping `OP_FRAMEADDR` (+ `OP_ADDI`/`OP_COPY`)
//!   promotion into direct scalar `OP_COPY`, small `OP_MEMCPY` scalarization, and post-opt copy-prop + DCE cleanup.
//! - [`cfg`]: CFG builder, RPO, Cooper-Harvey-Kennedy immediate dominators (`idom`), constant-branch folding,
//!   jump threading, unreachable-block elimination, single-pred block merging, and Tail-Call Optimization (`OP_TAILCALL`).
//! - [`gvn`]: Dominator-tree scoped GVN/CSE, full constant folding, algebraic identities, power-of-2 strength reduction,
//!   `OP_MADD`/`OP_MSUB` fusion, Granlund-Montgomery exact magic-number constant division & modulo (`OP_MULHU`/`OP_MULHS`),
//!   and branchless diamond if-conversion (`OP_SELECT`).
//! - [`loop_opt`]: Natural loop detection, `10^depth` loop-depth weighting for `peephole::regalloc` (`x19..x26`),
//!   LICM (hoist loop-invariant pure ops/loads into preheader), simple bounds-check elimination (BCE) for `0..len` loops,
//!   and 2×/4× inner-loop unrolling (`-O3`/`-O4+`).
//! - [`size`]: `-Os`/`-Oz` cold `OP_TRAP` block tail-merging and canonical IR normalization for maximum `fold_identical` ICF.

use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;

use crate::worklist::opt_mode;

pub mod cfg;
pub mod gvn;
pub mod loop_opt;
pub mod size;
pub mod sroa;

const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };

/// Per-tier mid-end optimization pipeline configuration derived from `opt_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptCfg {
    pub enable_sroa: bool,
    pub enable_cfg: bool,
    pub enable_tco: bool,
    pub enable_gvn: bool,
    pub enable_magic_div: bool,
    pub enable_select: bool,
    pub enable_licm: bool,
    pub enable_loop_weight: bool,
    pub enable_bce: bool,
    pub unroll_factor: u8,
    pub enable_size_opt: bool,
    /// Per-function op-count budget for CFG/GVN/loop passes so gigantic cold parser/table functions never cause
    /// compile-time blowup while 99%+ of hot functions (`FxHasher`, `IndexVec`, `ThinVec`, `Iter`, loops) get full opt.
    pub max_ops: u32,
    /// Per-function basic-block budget for CFG/dominator/loop passes.
    pub max_bbs: u32,
}

impl OptCfg {
    /// Disabled mid-end (`DEFAULT -O0` and `FAST --fast`): 0.000 ms overhead.
    pub const NONE: Self = Self {
        enable_sroa: false,
        enable_cfg: false,
        enable_tco: false,
        enable_gvn: false,
        enable_magic_div: false,
        enable_select: false,
        enable_licm: false,
        enable_loop_weight: false,
        enable_bce: false,
        unroll_factor: 1,
        enable_size_opt: false,
        max_ops: 0,
        max_bbs: 0,
    };

    #[inline]
    pub const fn any(self) -> bool {
        self.enable_sroa
            || self.enable_cfg
            || self.enable_tco
            || self.enable_gvn
            || self.enable_magic_div
            || self.enable_select
            || self.enable_licm
            || self.enable_loop_weight
            || self.enable_bce
            || self.unroll_factor > 1
            || self.enable_size_opt
    }

    /// Maps `(opt_mode, is_pm_host)` to its mid-end pass configuration.
    pub const fn from_mode(mode: u8, is_pm_host: bool) -> Self {
        if is_pm_host {
            return Self::NONE;
        }
        match mode {
            opt_mode::FAST | opt_mode::DEFAULT => Self::NONE,
            opt_mode::O1 => Self {
                enable_sroa: true,
                enable_cfg: true,
                enable_tco: false,
                enable_gvn: true,
                enable_magic_div: false,
                enable_select: false,
                enable_licm: false,
                enable_loop_weight: true,
                enable_bce: false,
                unroll_factor: 1,
                enable_size_opt: false,
                max_ops: 2048,
                max_bbs: 256,
            },
            opt_mode::O2 => Self {
                enable_sroa: true,
                enable_cfg: true,
                enable_tco: true,
                enable_gvn: true,
                enable_magic_div: true,
                enable_select: true,
                enable_licm: true,
                enable_loop_weight: true,
                enable_bce: true,
                unroll_factor: 1,
                enable_size_opt: false,
                max_ops: 6144,
                max_bbs: 512,
            },
            opt_mode::OS => Self {
                enable_sroa: true,
                enable_cfg: true,
                enable_tco: true,
                enable_gvn: true,
                enable_magic_div: false,
                enable_select: true,
                enable_licm: false,
                enable_loop_weight: true,
                enable_bce: false,
                unroll_factor: 1,
                enable_size_opt: true,
                max_ops: 4096,
                max_bbs: 512,
            },
            opt_mode::OZ => Self {
                enable_sroa: true,
                enable_cfg: true,
                enable_tco: true,
                enable_gvn: true,
                enable_magic_div: false,
                enable_select: false,
                enable_licm: false,
                enable_loop_weight: false,
                enable_bce: false,
                unroll_factor: 1,
                enable_size_opt: true,
                max_ops: 4096,
                max_bbs: 512,
            },
            // `O3` and post-release `INTENSE_MIN..=250` (`-O4` / `-Omax`): keep `unroll_factor = 1` in the pre-lift
            // IR pass so canonical `step=1` IV headers stay intact for `concorde-opt`'s SSA BCE -> NEON vectorize ->
            // unroll pipeline.
            _ => Self {
                enable_sroa: true,
                enable_cfg: true,
                enable_tco: true,
                enable_gvn: true,
                enable_magic_div: true,
                enable_select: true,
                enable_licm: true,
                enable_loop_weight: true,
                enable_bce: true,
                unroll_factor: 1,
                enable_size_opt: false,
                max_ops: 8192,
                max_bbs: 640,
            },
        }
    }
}

thread_local! {
    static COMPACT_REMAP: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Compacts `OP_NOP`s in `ops[..len]` in place and remaps `fn_block_ops` relative to `fn_start`.
fn compact_nops(ops: &mut [Op], len: usize, fn_block_ops: &mut [u32], fn_start: usize) -> usize {
    if len <= 2 || !ops[1..len].iter().any(|o| o.code == OP_NOP) {
        return len;
    }
    COMPACT_REMAP.with(|cell| {
        let mut remap = cell.borrow_mut();
        remap.clear();
        remap.resize(len + 1, 0);
        let mut w = 0usize;
        for r in 0..len {
            remap[r] = w as u32;
            if ops[r].code != OP_NOP {
                if w != r {
                    ops[w] = ops[r];
                }
                w += 1;
            }
        }
        remap[len] = w as u32;
        for b in fn_block_ops.iter_mut() {
            let raw = *b as usize;
            if raw >= fn_start && raw <= fn_start + len {
                *b = (fn_start + remap[raw - fn_start] as usize) as u32;
            }
        }
        if w < len {
            ops[w..len].fill(NOP);
        }
        w
    })
}

/// Runs the configured mid-end optimization pipeline in-place on `fops[..len]` (preserving `new_len <= fops.len()`).
///
/// Returns `(new_len, loop_depths)` where `loop_depths` is non-empty when `cfg.enable_loop_weight` is set and
/// contains per-op loop nesting depth (`0..=4`) for `peephole::regalloc::pin_callee_saved_slots`.
#[cfg(test)]
pub fn optimize_fn_ir(
    fops: &mut [Op],
    fn_blocks: &[u32],
    fn_block_ops: &mut [u32],
    fn_start: usize,
    opt_cfg: OptCfg,
) -> (usize, Vec<u8>) {
    optimize_fn_ir_with_far(fops, fn_blocks, fn_block_ops, fn_start, opt_cfg, u32::MAX)
}

/// Runs the mid-end optimization pipeline with an explicit `Base::Far` ceiling (`scalar_lim = far_base` when
/// `COMPACT_FAR_BIT` is active, else `u32::MAX`) so SROA never crosses into `Base::Far`.
pub fn optimize_fn_ir_with_far(
    fops: &mut [Op],
    fn_blocks: &[u32],
    fn_block_ops: &mut [u32],
    fn_start: usize,
    opt_cfg: OptCfg,
    scalar_lim: u32,
) -> (usize, Vec<u8>) {
    let cap = fops.len();
    if !opt_cfg.any() || cap <= 2 {
        return (cap, Vec::new());
    }
    let mut len = cap;

    // 0. SROA front-end (strictly O(n) linear: runs FIRST, even on large functions, scalarizing `OP_COPYN` and
    //    promoting non-escaping `OP_FRAMEADDR` chains before CFG/GVN/LICM/TCO/regalloc!).
    if opt_cfg.enable_sroa {
        let (sroa_len, _) = sroa::run_sroa(fops, len, fn_block_ops, fn_start, scalar_lim);
        len = sroa_len;
    }

    // Budget guard: skip heavy CFG/dominator/GVN/loop passes on oversized cold functions (e.g. gigantic generated
    // match/parser tables in 700k-LOC `rustc`), running only strictly O(n) linear passes so compile time stays flat.
    let over_budget = (opt_cfg.max_ops > 0 && len > opt_cfg.max_ops as usize)
        || (opt_cfg.max_bbs > 0 && fn_blocks.len() > opt_cfg.max_bbs as usize);
    if over_budget {
        if opt_cfg.enable_tco && cfg::tail_call_opt(&mut fops[..len], fn_block_ops, fn_start) {
            len = compact_nops(fops, len, fn_block_ops, fn_start);
        }
        if opt_cfg.enable_size_opt && size::canonicalize_for_icf(&mut fops[..len]) {
            len = compact_nops(fops, len, fn_block_ops, fn_start);
        }
        return (len, Vec::new());
    }

    // 1. Initial CFG simplification (const-branch fold, jump threading, unreachable DCE, fallthrough merge).
    if opt_cfg.enable_cfg && cfg::simplify_cfg(&mut fops[..len], fn_blocks, fn_block_ops, fn_start) {
        len = compact_nops(fops, len, fn_block_ops, fn_start);
    }

    // Cached CFG + natural loops reused across passes that don't mutate `fops`/`fn_block_ops` (cuts 3–4× redundant
    // `Cfg::build` + `find_loops` calls per function across large crates).
    let mut cached_cfg: Option<cfg::Cfg> = None;
    let mut cached_loops: Option<Vec<loop_opt::NaturalLoop>> = None;
    let ensure_cfg = |cached: &mut Option<cfg::Cfg>,
                      fops: &[Op],
                      fn_blocks: &[u32],
                      fn_block_ops: &[u32],
                      fn_start: usize,
                      max_bbs: u32|
     -> bool {
        if cached.is_none() {
            if let Some(c) = cfg::Cfg::build(fops, fn_blocks, fn_block_ops, fn_start)
                && (max_bbs == 0 || c.blocks.len() <= max_bbs as usize)
            {
                *cached = Some(c);
            }
        }
        cached.is_some()
    };

    let mut mid_changed = false;

    // 2. Dominator-tree GVN / CSE + full constant folding + algebraic identities + `OP_MADD`/`OP_MSUB`.
    if opt_cfg.enable_gvn
        && ensure_cfg(&mut cached_cfg, &fops[..len], fn_blocks, fn_block_ops, fn_start, opt_cfg.max_bbs)
        && gvn::run_gvn(&mut fops[..len], cached_cfg.as_ref().unwrap())
    {
        len = compact_nops(fops, len, fn_block_ops, fn_start);
        if opt_cfg.enable_cfg && cfg::simplify_cfg(&mut fops[..len], fn_blocks, fn_block_ops, fn_start) {
            len = compact_nops(fops, len, fn_block_ops, fn_start);
        }
        cached_cfg = None;
        cached_loops = None;
        mid_changed = true;
    }

    // 3. Branchless diamond if-conversion (`OP_SELECT`). A diamond requires >= 4 blocks.
    if opt_cfg.enable_select
        && ensure_cfg(&mut cached_cfg, &fops[..len], fn_blocks, fn_block_ops, fn_start, opt_cfg.max_bbs)
        && cached_cfg.as_ref().unwrap().blocks.len() >= 4
        && gvn::if_convert_diamonds(&mut fops[..len], cached_cfg.as_ref().unwrap(), fn_blocks, fn_block_ops, fn_start)
    {
        len = compact_nops(fops, len, fn_block_ops, fn_start);
        if opt_cfg.enable_cfg && cfg::simplify_cfg(&mut fops[..len], fn_blocks, fn_block_ops, fn_start) {
            len = compact_nops(fops, len, fn_block_ops, fn_start);
        }
        cached_cfg = None;
        cached_loops = None;
        mid_changed = true;
    }

    // 4. Loop optimizations: LICM, BCE, and 2×/4× inner-loop unrolling (when fitting inside `cap`).
    if opt_cfg.enable_licm || opt_cfg.enable_bce || opt_cfg.unroll_factor > 1 {
        if ensure_cfg(&mut cached_cfg, &fops[..len], fn_blocks, fn_block_ops, fn_start, opt_cfg.max_bbs)
            && cached_cfg.as_ref().unwrap().blocks.len() >= 2
        {
            if cached_loops.is_none() {
                cached_loops = Some(loop_opt::find_loops(cached_cfg.as_ref().unwrap()));
            }
            if !cached_loops.as_ref().unwrap().is_empty() {
                if opt_cfg.enable_licm
                    && let Some((new_ops, new_bops)) = loop_opt::licm_hoist(
                        &fops[..len],
                        fn_block_ops,
                        fn_start,
                        cached_cfg.as_ref().unwrap(),
                        cached_loops.as_ref().unwrap(),
                    )
                    && new_ops.len() <= cap
                {
                    len = new_ops.len();
                    fops[..len].copy_from_slice(&new_ops);
                    if len < cap {
                        fops[len..cap].fill(NOP);
                    }
                    fn_block_ops.copy_from_slice(&new_bops);
                    cached_cfg = None;
                    cached_loops = None;
                    mid_changed = true;
                }
                if opt_cfg.enable_bce
                    && ensure_cfg(&mut cached_cfg, &fops[..len], fn_blocks, fn_block_ops, fn_start, opt_cfg.max_bbs)
                {
                    if cached_loops.is_none() {
                        cached_loops = Some(loop_opt::find_loops(cached_cfg.as_ref().unwrap()));
                    }
                    if loop_opt::bce_pass(
                        &mut fops[..len],
                        cached_cfg.as_ref().unwrap(),
                        cached_loops.as_ref().unwrap(),
                        fn_blocks,
                        fn_block_ops,
                        fn_start,
                    ) {
                        len = compact_nops(fops, len, fn_block_ops, fn_start);
                        if opt_cfg.enable_cfg
                            && cfg::simplify_cfg(&mut fops[..len], fn_blocks, fn_block_ops, fn_start)
                        {
                            len = compact_nops(fops, len, fn_block_ops, fn_start);
                        }
                        cached_cfg = None;
                        cached_loops = None;
                        mid_changed = true;
                    }
                }
                if opt_cfg.unroll_factor > 1
                    && ensure_cfg(&mut cached_cfg, &fops[..len], fn_blocks, fn_block_ops, fn_start, opt_cfg.max_bbs)
                {
                    if cached_loops.is_none() {
                        cached_loops = Some(loop_opt::find_loops(cached_cfg.as_ref().unwrap()));
                    }
                    if let Some((new_ops, new_bops)) = loop_opt::unroll_inner_loops(
                        &fops[..len],
                        fn_blocks,
                        fn_block_ops,
                        fn_start,
                        cached_cfg.as_ref().unwrap(),
                        cached_loops.as_ref().unwrap(),
                        opt_cfg.unroll_factor,
                    ) && new_ops.len() <= cap
                    {
                        len = new_ops.len();
                        fops[..len].copy_from_slice(&new_ops);
                        if len < cap {
                            fops[len..cap].fill(NOP);
                        }
                        fn_block_ops.copy_from_slice(&new_bops);
                        cached_cfg = None;
                        cached_loops = None;
                        mid_changed = true;
                    }
                }
            }
        }
    }

    // 5. Granlund-Montgomery magic-number constant division & modulo (when fitting inside `cap`).
    if opt_cfg.enable_magic_div
        && let Some((new_ops, new_bops)) = gvn::magic_div_rewrite(&fops[..len], fn_block_ops, fn_start)
        && new_ops.len() <= cap
    {
        len = new_ops.len();
        fops[..len].copy_from_slice(&new_ops);
        if len < cap {
            fops[len..cap].fill(NOP);
        }
        fn_block_ops.copy_from_slice(&new_bops);
        cached_cfg = None;
        cached_loops = None;
        mid_changed = true;
    }

    // 5.5. Post-GVN/LICM/Unroll copy-prop + pure-scalar DCE cleanup (only needed when steps 2..5 changed ops,
    //      since `run_sroa` already ran `copy_prop_and_dce` before step 1).
    if mid_changed
        && opt_cfg.enable_sroa
        && opt_cfg.enable_gvn
        && sroa::copy_prop_and_dce(&mut fops[..len], fn_block_ops, fn_start)
    {
        len = compact_nops(fops, len, fn_block_ops, fn_start);
        cached_cfg = None;
        cached_loops = None;
    }

    // 6. Tail-Call Optimization (`OP_CALL + OP_RET/OP_RETVAL+OP_RETI -> OP_TAILCALL`).
    if opt_cfg.enable_tco && cfg::tail_call_opt(&mut fops[..len], fn_block_ops, fn_start) {
        len = compact_nops(fops, len, fn_block_ops, fn_start);
        cached_cfg = None;
        cached_loops = None;
    }

    // 7. Size-opt passes (`-Os` / `-Oz`): cold `OP_TRAP` tail-merging + canonical ICF normalization.
    if opt_cfg.enable_size_opt {
        if ensure_cfg(&mut cached_cfg, &fops[..len], fn_blocks, fn_block_ops, fn_start, opt_cfg.max_bbs)
            && size::merge_trap_blocks(&mut fops[..len], cached_cfg.as_ref().unwrap(), fn_blocks, fn_block_ops, fn_start)
        {
            len = compact_nops(fops, len, fn_block_ops, fn_start);
            cached_cfg = None;
            cached_loops = None;
        }
        if size::canonicalize_for_icf(&mut fops[..len]) {
            len = compact_nops(fops, len, fn_block_ops, fn_start);
            cached_cfg = None;
            cached_loops = None;
        }
    }

    // 8. Compute final per-op loop nesting depths (`10^depth` weighting for `peephole::regalloc`).
    let loop_depths = if opt_cfg.enable_loop_weight
        && ensure_cfg(&mut cached_cfg, &fops[..len], fn_blocks, fn_block_ops, fn_start, opt_cfg.max_bbs)
    {
        let c = cached_cfg.as_ref().unwrap();
        let loops = cached_loops.get_or_insert_with(|| loop_opt::find_loops(c));
        if loops.is_empty() {
            Vec::new()
        } else {
            loop_opt::compute_op_loop_depths(c, loops, len)
        }
    } else {
        Vec::new()
    };

    (len, loop_depths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peephole::Scratch;

    #[test]
    fn opt_cfg_zero_overhead_on_default_and_fast_and_distinct_tiers() {
        assert!(!OptCfg::from_mode(opt_mode::DEFAULT, false).any());
        assert!(!OptCfg::from_mode(opt_mode::FAST, false).any());
        assert!(!OptCfg::from_mode(opt_mode::O2, true).any());

        let o1 = OptCfg::from_mode(opt_mode::O1, false);
        let o2 = OptCfg::from_mode(opt_mode::O2, false);
        let o3 = OptCfg::from_mode(opt_mode::O3, false);
        let os = OptCfg::from_mode(opt_mode::OS, false);
        let oz = OptCfg::from_mode(opt_mode::OZ, false);
        let o4 = OptCfg::from_mode(opt_mode::INTENSE_MIN, false);

        assert!(o1.enable_cfg && o1.enable_gvn && !o1.enable_licm && !o1.enable_magic_div);
        assert!(o2.enable_tco && o2.enable_licm && o2.enable_magic_div && o2.enable_select && o2.enable_bce && o2.unroll_factor == 1);
        assert_eq!(o3.unroll_factor, 1);
        assert_eq!(o4, o3);
        assert!(os.enable_size_opt && os.enable_select && !os.enable_magic_div && os.unroll_factor == 1);
        assert!(oz.enable_size_opt && !oz.enable_select && !oz.enable_loop_weight);
    }

    #[test]
    fn cfg_dominators_jump_threading_unreachable_dce_and_tco() {
        // Entry (BB0) -> const-true jmp -> BB1 (trampoline OP_BR -> BB3); BB2 unreachable trap; BB3 calls f(7) + ret.
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 64, b: 0 },
            Op { code: OP_CONST, ty: TY_I8, flags: 0, d: 16, a: 1, b: 0 }, // 1: BB0
            Op { code: OP_JMPNZ, ty: TY_I8, flags: 0, d: 0, a: 16, b: 0 }, // 2 -> bid 0 (BB1)
            Op { code: OP_TRAP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },   // 3: BB2 (unreachable after fold!)
            Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: 1, b: 0 },     // 4: BB1 (bid 0) -> bid 1 (BB3)
            Op { code: OP_CALL, ty: TY_I8, flags: 0, d: 0, a: 7, b: 0 },   // 5: BB3 (bid 1)
            Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },    // 6
        ];
        let fn_blocks = [0u32, 1];
        let mut fn_bops = [4u32, 5];

        let c = cfg::Cfg::build(&ops, &fn_blocks, &fn_bops, 0).unwrap();
        assert!(c.dominates(0, 0));
        assert!(c.dominates(0, 1));
        assert!(c.dominates(0, 2));
        assert!(c.dominates(0, 3));

        let (new_len, _) = optimize_fn_ir(&mut ops, &fn_blocks, &mut fn_bops, 0, OptCfg::from_mode(opt_mode::O2, false));
        let active = &ops[..new_len];
        assert!(!active.iter().any(|o| o.code == OP_TRAP), "unreachable trap block must be eliminated");
        assert!(
            active.iter().any(|o| o.code == OP_TAILCALL && o.a == 7),
            "OP_CALL + OP_RET must become OP_TAILCALL: {active:?}"
        );
        assert!(!active.iter().any(|o| o.code == OP_CALL || o.code == OP_RET));
    }

    #[test]
    fn tco_refuses_functions_with_frameaddr() {
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 64, b: 0 },
            Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 16, a: 32, b: 0 },
            Op { code: OP_ARG, ty: TY_PTR, flags: 0, d: 0, a: 16, b: 0 },
            Op { code: OP_CALL, ty: TY_I8, flags: 0, d: 0, a: 9, b: 0 },
            Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
        ];
        assert!(!cfg::tail_call_opt(&mut ops, &[], 0));
        assert!(ops.iter().any(|o| o.code == OP_CALL));
    }

    #[test]
    fn gvn_cross_bb_cse_const_fold_identities_and_madd() {
        // BB0: a=param0(16), b=param1(24) [adjacent!], c1=a+b(32), z=a^a(40), prod=a*b(48), acc=prod+c1(56) -> jump BB1
        // BB1: c2=b+a(64) [redundant commutative CSE of c1!], ret c2
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 128, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 32, a: 16, b: 24 },
            Op { code: OP_XOR, ty: TY_I64, flags: 0, d: 40, a: 16, b: 16 }, // -> CONST 0
            Op { code: OP_MUL, ty: TY_I64, flags: 0, d: 48, a: 16, b: 24 }, // fused with next ADD -> OP_MADD!
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 56, a: 32, b: 48 },
            Op { code: OP_JMPNZ, ty: TY_I8, flags: 0, d: 0, a: 40, b: 0 },
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 64, a: 24, b: 16 }, // bid 0: commutative CSE -> COPY 32!
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 64, b: 0 },
        ];
        let fn_blocks = [0u32];
        let fn_bops = [8u32];
        let c = cfg::Cfg::build(&ops, &fn_blocks, &fn_bops, 0).unwrap();
        assert!(gvn::run_gvn(&mut ops, &c));
        assert_eq!(ops[4].code, OP_CONST, "a ^ a must fold to CONST 0");
        assert_eq!(ops[4].a, 0);
        assert_eq!(ops[6].code, OP_MADD, "adjacent a*b + c1 must fuse into OP_MADD");
        assert_eq!(ops[6].a, 16);
        assert_eq!(ops[6].b, 32);
        assert_eq!(ops[8], Op { code: OP_COPY, ty: TY_I64, flags: 0, d: 64, a: 32, b: 0 });
    }

    #[test]
    fn granlund_montgomery_magic_div_is_bit_exact_on_all_edge_divisors() {
        let u32_divs = [3u32, 5, 6, 7, 9, 10, 11, 12, 13, 17, 100, 1000, 65535, 1_000_000_007, 0x5555_5555, 0x8000_0001, u32::MAX];
        for &d in &u32_divs {
            let mg = gvn::magic_u32(d);
            let samples = [0u32, 1, 2, d - 1, d, d.saturating_add(1), d.saturating_mul(2) - 1, d.saturating_mul(2), 0x7FFF_FFFF, 0x8000_0000, u32::MAX - 1, u32::MAX];
            for x in samples {
                assert_eq!(gvn::eval_magic_u32(x, mg), x / d, "u32 mismatch for {x} / {d} ({mg:?})");
            }
        }
        let u64_divs = [3u64, 5, 6, 7, 9, 10, 11, 12, 100, 1000, 1_000_000_007, 0x5555_5555_5555_5555, 0x8000_0000_0000_0001, u64::MAX];
        for &d in &u64_divs {
            let mg = gvn::magic_u64(d);
            let samples = [0u64, 1, 2, d - 1, d, d.saturating_add(1), 0x7FFF_FFFF_FFFF_FFFF, 0x8000_0000_0000_0000, u64::MAX - 1, u64::MAX];
            for x in samples {
                assert_eq!(gvn::eval_magic_u64(x, mg), x / d, "u64 mismatch for {x} / {d} ({mg:?})");
            }
        }
        let i32_divs = [3i32, 5, 6, 7, 9, 10, 11, 12, 100, 1000, 1_000_000_007, i32::MAX];
        for &d in &i32_divs {
            let mg = gvn::magic_i32(d);
            let samples = [i32::MIN, i32::MIN + 1, -d - 1, -d, -d + 1, -1, 0, 1, d - 1, d, d.saturating_add(1), i32::MAX - 1, i32::MAX];
            for x in samples {
                assert_eq!(gvn::eval_magic_i32(x, mg), x / d, "i32 mismatch for {x} / {d} ({mg:?})");
            }
        }
        let i64_divs = [3i64, 5, 6, 7, 9, 10, 11, 12, 100, 1000, 1_000_000_007, i64::MAX];
        for &d in &i64_divs {
            let mg = gvn::magic_i64(d);
            let samples = [i64::MIN, i64::MIN + 1, -d - 1, -d, -d + 1, -1, 0, 1, d - 1, d, d.saturating_add(1), i64::MAX - 1, i64::MAX];
            for x in samples {
                assert_eq!(gvn::eval_magic_i64(x, mg), x / d, "i64 mismatch for {x} / {d} ({mg:?})");
            }
        }
        // Verify IR rewrite emits OP_MULHU for `x / 10`.
        let ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 24, a: 10, b: 0 },
            Op { code: OP_UDIV, ty: TY_I64, flags: 0, d: 32, a: 16, b: 24 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
        ];
        let (rewritten, _) = gvn::magic_div_rewrite(&ops, &[], 0).expect("must rewrite / 10");
        assert!(rewritten.iter().any(|o| o.code == OP_MULHU));
        assert!(!rewritten.iter().any(|o| o.code == OP_UDIV));
    }

    #[test]
    fn if_convert_diamond_emits_branchless_op_select() {
        // if cond(16) != 0 { dst(32) = x(24) } else { dst(32) = 0 }; ret dst
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_I8, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_JMPZ, ty: TY_I8, flags: 0, d: 0, a: 16, b: 0 }, // -> bid 0 (false)
            Op { code: OP_COPY, ty: TY_I64, flags: 0, d: 32, a: 24, b: 0 },
            Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: 1, b: 0 },    // -> bid 1 (merge)
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 32, a: 0, b: 0 }, // bid 0
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },  // bid 1
        ];
        let fn_blocks = [0u32, 1];
        let mut fn_bops = [6u32, 7];
        let (new_len, _) = optimize_fn_ir(&mut ops, &fn_blocks, &mut fn_bops, 0, OptCfg::from_mode(opt_mode::O2, false));
        let active = &ops[..new_len];
        assert!(
            active.iter().any(|o| o.code == OP_SELECT && (o.flags & 7) == 1 && o.d == 32 && o.a == 16 && o.b == 24),
            "diamond must if-convert to OP_SELECT sub=1: {active:?}"
        );
        assert!(!active.iter().any(|o| o.code == OP_JMPZ));
    }

    #[test]
    fn licm_hoists_loop_invariant_const_and_loop_depth_weights_regalloc() {
        // Preheader (BB0): i(16)=0, acc(24)=0, n(32)=param0
        // Header (BB1, bid 0): inv(40)=CONST 42 [HOIST!], acc=acc+inv, i=i+1, if i < n goto BB1
        // Exit (BB2): ret acc
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 128, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 32, a: 0, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 24, a: 0, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 40, a: 42, b: 0 }, // 4: BB1 (bid 0)
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 24, a: 24, b: 40 },
            Op { code: OP_ADDI, ty: TY_I64, flags: 0, d: 16, a: 16, b: 1 },
            Op { code: OP_JMP_ULT, ty: TY_I64, flags: 0, d: 0, a: 16, b: 32 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 24, b: 0 },
        ];
        let fn_blocks = [0u32];
        let mut fn_bops = [4u32];
        let c = cfg::Cfg::build(&ops, &fn_blocks, &fn_bops, 0).unwrap();
        let loops = loop_opt::find_loops(&c);
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].header, 1);
        assert_eq!(loops[0].preheader, Some(0));

        let (hoisted_ops, new_bops) = loop_opt::licm_hoist(&ops, &fn_bops, 0, &c, &loops).expect("LICM must hoist CONST 42");
        assert!(new_bops[0] > 4, "loop header must shift after hoisted op: {new_bops:?}");
        assert_eq!(hoisted_ops[4], Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 40, a: 42, b: 0 });

        let (new_len, depths) = optimize_fn_ir(&mut ops, &fn_blocks, &mut fn_bops, 0, OptCfg::from_mode(opt_mode::O2, false));
        assert!(depths.iter().any(|&d| d == 1), "loop ops must have depth 1: {depths:?}");

        // Verify `peephole::regalloc` accepts `depths` cleanly without panic.
        let mut sc = Scratch::default();
        let _ = crate::peephole::optimize_ops_with_depth(&mut sc, &mut ops[..new_len], &mut fn_bops, 0, true, true, false, None, Some(&depths));
    }

    #[test]
    fn bce_eliminates_redundant_inner_bounds_check_and_unroll_4x_works() {
        // BCE test: header tests `i < len -> body(bid 0)`; body re-tests `len <= i -> trap(bid 1)`!
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 24, a: 0, b: 0 }, // len
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 }, // i = 0
            Op { code: OP_JMP_ULT, ty: TY_I64, flags: 0, d: 0, a: 16, b: 24 }, // 3: hdr (bid 2) -> body (bid 0)
            Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },        // 4: exit
            Op { code: OP_JMP_ULE, ty: TY_I64, flags: 0, d: 1, a: 24, b: 16 }, // 5: body (bid 0), redundant `len <= i`!
            Op { code: OP_ADDI, ty: TY_I64, flags: 0, d: 16, a: 16, b: 1 },    // 6
            Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: 2, b: 0 },         // 7 -> hdr (bid 2)
            Op { code: OP_TRAP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },       // 8: trap (bid 1)
        ];
        let fn_blocks = [0u32, 1, 2];
        let mut fn_bops = [5u32, 8, 3];
        let (new_len, _) = optimize_fn_ir(&mut ops, &fn_blocks, &mut fn_bops, 0, OptCfg::from_mode(opt_mode::O2, false));
        assert!(!ops[..new_len].iter().any(|o| o.code == OP_TRAP), "BCE + unreachable DCE must eliminate redundant bounds trap");

        // 4x unroll test: `for i in 0..8 { acc += i }`
        let uops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 64, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 24, a: 0, b: 0 },
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 24, a: 24, b: 16 },     // 3: loop (bid 0)
            Op { code: OP_ADDI, ty: TY_I64, flags: 0, d: 16, a: 16, b: 1 },     // 4
            Op { code: OP_JMP_ULT, ty: TY_I64, flags: 1, d: 0, a: 16, b: 8 },   // 5: i < 8
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 24, b: 0 },      // 6
        ];
        let ublocks = [0u32];
        let ubops = [3u32];
        let uc = cfg::Cfg::build(&uops, &ublocks, &ubops, 0).unwrap();
        let ulo = loop_opt::find_loops(&uc);
        let (unrolled, _) = loop_opt::unroll_inner_loops(&uops, &ublocks, &ubops, 0, &uc, &ulo, 4).expect("must unroll 4x");
        assert_eq!(unrolled.iter().filter(|o| o.code == OP_ADD).count(), 4);
    }

    #[test]
    fn size_opt_merges_duplicate_trap_blocks_and_canonicalizes_commutative_ops() {
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 32, a: 24, b: 16 }, // a > b -> swapped to 16, 24!
            Op { code: OP_JMP_EQ, ty: TY_I64, flags: 1, d: 0, a: 32, b: 0 }, // -> trap0
            Op { code: OP_JMP_EQ, ty: TY_I64, flags: 1, d: 1, a: 32, b: 1 }, // -> trap1 (merged into trap0!)
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
            Op { code: OP_TRAP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },     // 7: bid 0
            Op { code: OP_TRAP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },     // 8: bid 1
        ];
        let fn_blocks = [0u32, 1];
        let mut fn_bops = [7u32, 8];
        let (new_len, _) = optimize_fn_ir(&mut ops, &fn_blocks, &mut fn_bops, 0, OptCfg::from_mode(opt_mode::OZ, false));
        let active = &ops[..new_len];
        assert_eq!(active.iter().filter(|o| o.code == OP_TRAP).count(), 1, "duplicate trap blocks must merge into 1");
        let add = active.iter().find(|o| o.code == OP_ADD).unwrap();
        assert_eq!((add.a, add.b), (16, 24), "commutative operands must canonicalize to a <= b");
    }

    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn opt_mid_end_passes_execute_bit_exact_natively_via_arm64_jit() {
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;
        use concorde_codegen::strip::Funcs;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 16, blocks: 32 }).unwrap();

        // Helper: append a raw function slice + relative block offsets into `m`.
        let push_fn = |m: &mut ModuleBuf, ops_in: &[Op], rel_blocks: &[usize]| -> (u32, Vec<u32>) {
            let fid = m.declare_func().0;
            let start = m.n_ops as u32;
            m.func_first_op.as_mut_slice()[fid as usize] = start;
            let mut bids = Vec::with_capacity(rel_blocks.len());
            for &rb in rel_blocks {
                let b = m.new_block();
                m.block_first_op.as_mut_slice()[b.0 as usize] = start + rb as u32;
                bids.push(b.0);
            }
            for &op in ops_in {
                m.push(op);
            }
            (fid, bids)
        };

        // 0. `_helper(x) = x + 100` (callee for TCO)
        let (f_helper, _) = push_fn(&mut m, &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 32, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_ADDI, ty: TY_I64, flags: 0, d: 16, a: 16, b: 100 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 16, b: 0 },
        ], &[]);

        // 1. `_tco(x) = _helper(x)` -> OP_TAILCALL
        let (f_tco, _) = push_fn(&mut m, &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_ARG, ty: TY_I64, flags: 0, d: 0, a: 16, b: 0 },
            Op { code: OP_CALL, ty: TY_I8, flags: 0, d: 0, a: f_helper, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 0, d: 24, a: 0, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 24, b: 0 },
        ], &[]);

        // 2. `_udiv10(x) = x / 10` (with 2 redundant ops so magic-div fits in-place)
        let (f_udiv10, _) = push_fn(&mut m, &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 24, a: 10, b: 0 },
            Op { code: OP_XOR, ty: TY_I64, flags: 0, d: 40, a: 16, b: 16 },
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 16, a: 16, b: 40 },
            Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
            Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
            Op { code: OP_UDIV, ty: TY_I64, flags: 0, d: 32, a: 16, b: 24 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
        ], &[]);

        // 3. `_sdiv7(x) = (x as i64) / 7` (Granlund-Montgomery OP_MULHS)
        let (f_sdiv7, _) = push_fn(&mut m, &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 24, a: 7, b: 0 },
            Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
            Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
            Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
            Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
            Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
            Op { code: OP_SDIV, ty: TY_I64, flags: 0, d: 32, a: 16, b: 24 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
        ], &[]);

        // 4. `_sel(cond, x) = if cond != 0 { x } else { 0 }` -> OP_SELECT sub=1
        let b_sel_false = m.new_block();
        let b_sel_merge = m.new_block();
        let f_sel = m.declare_func().0;
        let sel_start = m.n_ops as u32;
        m.func_first_op.as_mut_slice()[f_sel as usize] = sel_start;
        m.block_first_op.as_mut_slice()[b_sel_false.0 as usize] = sel_start + 6;
        m.block_first_op.as_mut_slice()[b_sel_merge.0 as usize] = sel_start + 7;
        for op in [
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_I8, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_JMPZ, ty: TY_I8, flags: 0, d: 0, a: 16, b: b_sel_false.0 },
            Op { code: OP_COPY, ty: TY_I64, flags: 0, d: 32, a: 24, b: 0 },
            Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: b_sel_merge.0, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 32, a: 0, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
        ] {
            m.push(op);
        }

        // 5. `_madd(a, b) = a * b + (a + b)` -> OP_MADD
        let (f_madd, _) = push_fn(&mut m, &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 32, a: 16, b: 24 },
            Op { code: OP_MUL, ty: TY_I64, flags: 0, d: 40, a: 16, b: 24 },
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 48, a: 32, b: 40 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 48, b: 0 },
        ], &[]);

        // 6. `_main`: references all test functions so dead-strip keeps them.
        let (f_main, _) = push_fn(&mut m, &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 64, b: 0 },
            Op { code: OP_FUNCADDR, ty: TY_PTR, flags: 0, d: 16, a: f_tco, b: 0 },
            Op { code: OP_FUNCADDR, ty: TY_PTR, flags: 0, d: 16, a: f_udiv10, b: 0 },
            Op { code: OP_FUNCADDR, ty: TY_PTR, flags: 0, d: 16, a: f_sdiv7, b: 0 },
            Op { code: OP_FUNCADDR, ty: TY_PTR, flags: 0, d: 16, a: f_sel, b: 0 },
            Op { code: OP_FUNCADDR, ty: TY_PTR, flags: 0, d: 16, a: f_madd, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 24, a: 0, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 24, b: 0 },
        ], &[]);
        m.entry_func = f_main;
        m.names = vec![
            "_helper".into(),
            "_tco".into(),
            "_udiv10".into(),
            "_sdiv7".into(),
            "_sel".into(),
            "_madd".into(),
            "_main".into(),
        ];

        // Run Wave 57 mid-end + peephole at `-O2`!
        let mut plan = Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            true,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        // Verify our mid-end actually emitted the new Wave 57 opcodes!
        let all_ops = &m.ops.as_slice()[..m.n_ops];
        assert!(all_ops.iter().any(|o| o.code == OP_TAILCALL), "TCO must emit OP_TAILCALL");
        assert!(all_ops.iter().any(|o| o.code == OP_MULHU), "magic udiv must emit OP_MULHU");
        assert!(all_ops.iter().any(|o| o.code == OP_MULHS), "magic sdiv must emit OP_MULHS");
        assert!(all_ops.iter().any(|o| o.code == OP_SELECT), "diamond if-convert must emit OP_SELECT");
        assert!(all_ops.iter().any(|o| o.code == OP_MADD), "mul+add must emit OP_MADD");

        // Load & execute natively on Apple Silicon via `JitImage` (0 disk writes)!
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
        assert_eq!(jit.call_i64(sym_hash("_tco"), 23, 0).unwrap(), 123);
        for &x in &[0u64, 9, 10, 99, 100, 1_234_567_890, u64::MAX] {
            assert_eq!(jit.call_i64(sym_hash("_udiv10"), x as i64, 0).unwrap() as u64, x / 10, "native udiv10({x})");
        }
        for &x in &[i64::MIN, -70, -7, -6, -1, 0, 1, 6, 7, 70, i64::MAX] {
            assert_eq!(jit.call_i64(sym_hash("_sdiv7"), x, 0).unwrap(), x / 7, "native sdiv7({x})");
        }
        assert_eq!(jit.call_i64(sym_hash("_sel"), 0, 999).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_sel"), 1, 999).unwrap(), 999);
        assert_eq!(jit.call_i64(sym_hash("_madd"), 6, 7).unwrap(), 6 * 7 + (6 + 7));
    }

    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn niche_byte_255_and_254_variant_decode_executes_exact_after_peephole_on_arm64_jit() {
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;
        use concorde_codegen::strip::Funcs;
        use concorde_gpu::MetalContext;

        // Mirrors exact `adt.rs::variant_index` + `pat.rs::test_variant` IR for `Cow<Value>` (`niche_start = 255`)
        // and `Result<SchemaNode, ValidationError>` (`niche_start = 254`):
        //   raw = LOAD TY_I8 [ptr + 0]
        //   ns  = CONST TY_I8 255 (or 254)
        //   c   = ICMP_NE TY_I8 raw, ns
        //   idx = ZEXT TY_I64 (from TY_I8) c
        //   z   = CONST TY_I64 0
        //   JMP_NE TY_I64 idx, z, owned_blk
        //   ret 0 (niche variant)
        // owned_blk:
        //   ret 1 (untagged variant)
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 8 }).unwrap();
        let f_cow = m.declare_func().0;
        let b_owned = m.new_block();
        m.func_first_op.as_mut_slice()[f_cow as usize] = 0;
        m.block_first_op.as_mut_slice()[b_owned.0 as usize] = 10;
        for op in [
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_LOAD, ty: TY_I8, flags: 0, d: 24, a: 16, b: 0 },
            Op { code: OP_CONST, ty: TY_I8, flags: 0, d: 25, a: 255, b: 0 },
            Op { code: OP_ICMP_NE, ty: TY_I8, flags: 0, d: 26, a: 24, b: 25 },
            Op { code: OP_ZEXT, ty: TY_I64, flags: TY_I8 as u16, d: 32, a: 26, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 40, a: 0, b: 0 },
            Op { code: OP_JMP_NE, ty: TY_I64, flags: 0, d: b_owned.0, a: 32, b: 40 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 48, a: 0, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 48, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 48, a: 1, b: 0 }, // 10: b_owned
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 48, b: 0 },
        ] {
            m.push(op);
        }
        m.entry_func = f_cow;
        m.names = vec!["_cow_tag".into()];

        let mut plan = Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(&mut m, &mut plan, true, true, false, false, OptCfg::NONE);
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();

        for byte in [0u8, 1, 2, 3, 4, 5, 6, 127, 128, 254, 255] {
            let buf = [byte; 32];
            let got = jit.call_i64(sym_hash("_cow_tag"), buf.as_ptr() as i64, 0).unwrap();
            let expect = i64::from(byte != 255);
            assert_eq!(got, expect, "Cow niche tag decode mismatch for byte={byte}");
        }
    }

    #[test]
    fn bitop_const_fold_and_live_arm64_jit_and_interp_exact() {
        use crate::interp::{Interp, Outcome, State};
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_gpu::MetalContext;

        // 1. GVN constant-folding of `OP_BITOP` (`clz`, `rbit`, `rev`, `ror`) + `ror(x, 0) -> copy`.
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 96, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 16, a: 0xDEAD_BEEF, b: 0x0123_4567 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 24, a: 13, b: 0 },
            Op { code: OP_BITOP, ty: TY_I64, flags: 0, d: 32, a: 16, b: 0 }, // clz
            Op { code: OP_BITOP, ty: TY_I64, flags: 1, d: 40, a: 16, b: 0 }, // rbit
            Op { code: OP_BITOP, ty: TY_I64, flags: 2, d: 48, a: 16, b: 0 }, // rev
            Op { code: OP_BITOP, ty: TY_I64, flags: 3, d: 56, a: 16, b: 24 }, // ror(x, 13)
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 64, a: 32, b: 40 },
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 72, a: 48, b: 56 },
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 80, a: 64, b: 72 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 80, b: 0 },
        ];
        let mut bops = Vec::new();
        let (nlen, _) = optimize_fn_ir(&mut ops, &[], &mut bops, 0, OptCfg::from_mode(opt_mode::O2, false));
        let val = 0x0123_4567_DEAD_BEEFu64;
        let expect = (val.leading_zeros() as u64)
            .wrapping_add(val.reverse_bits())
            .wrapping_add(val.swap_bytes())
            .wrapping_add(val.rotate_right(13));
        // Final folded `OP_CONST` into slot 80 before `OP_RETI`.
        assert!(
            ops[..nlen].iter().any(|o| o.code == OP_CONST && o.d == 80
                && (o.a as u64 | ((o.b as u64) << 32)) == expect),
            "expected GVN to fold OP_BITOP chain to {expect:#x}, got {:?}",
            &ops[..nlen]
        );

        // 2. Build module with `clz64`, `cttz64` (`rbit`+`clz`), `rbit64`, `rev64`, `rev16`, `ror64`, `rol64` (`neg`+`ror`)
        //    and verify BOTH `interp::Interp` (const-eval) AND native Apple Silicon `JitImage`!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 16, blocks: 16 }).unwrap();
        let mut add_fn = |name: &str, body: &[Op]| -> u32 {
            let f = m.declare_func().0;
            m.func_first_op.as_mut_slice()[f as usize] = m.n_ops as u32;
            for &op in body {
                m.push(op);
            }
            m.names.push(name.into());
            f
        };
        let f_clz64 = add_fn("_bit_clz64", &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 48, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_BITOP, ty: TY_I64, flags: 0, d: 24, a: 16, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 24, b: 0 },
        ]);
        let f_cttz64 = add_fn("_bit_cttz64", &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 48, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_BITOP, ty: TY_I64, flags: 1, d: 24, a: 16, b: 0 },
            Op { code: OP_BITOP, ty: TY_I64, flags: 0, d: 32, a: 24, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
        ]);
        let f_rbit64 = add_fn("_bit_rbit64", &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 48, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_BITOP, ty: TY_I64, flags: 1, d: 24, a: 16, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 24, b: 0 },
        ]);
        let f_rev64 = add_fn("_bit_rev64", &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 48, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_BITOP, ty: TY_I64, flags: 2, d: 24, a: 16, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 24, b: 0 },
        ]);
        let f_rev16 = add_fn("_bit_rev16", &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 48, b: 0 },
            Op { code: OP_PARAM, ty: TY_I16, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_BITOP, ty: TY_I16, flags: 2, d: 18, a: 16, b: 0 },
            Op { code: OP_ZEXT, ty: TY_I64, flags: TY_I16 as u16, d: 24, a: 18, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 24, b: 0 },
        ]);
        let f_ror64 = add_fn("_bit_ror64", &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 48, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_BITOP, ty: TY_I64, flags: 3, d: 32, a: 16, b: 24 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
        ]);
        let f_rol64 = add_fn("_bit_rol64", &[
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 64, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_NEG, ty: TY_I64, flags: 0, d: 32, a: 24, b: 0 },
            Op { code: OP_BITOP, ty: TY_I64, flags: 3, d: 40, a: 16, b: 32 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 40, b: 0 },
        ]);
        m.entry_func = f_clz64;

        let vals: &[u64] = &[0, 1, 0x80, 0xFF, 0x1234, 0x8000_0000, 0x0123_4567_89AB_CDEF, u64::MAX];
        let shifts: &[u64] = &[0, 1, 5, 31, 32, 63, 64, 65];

        // Const-eval interpreter check BEFORE peephole (matching real ceval timing).
        let run_interp = |f: u32, a0: u64, a1: u64| -> u64 {
            let mut st = State::new(f, &[a0, a1]);
            let ready = |_: u32| true;
            let mut it = Interp::new(&m, &mut st, &ready);
            match it.run().unwrap() {
                Outcome::Done(r, _) => r,
                Outcome::Need(id) => panic!("unexpected Need({id})"),
            }
        };
        for &x in vals {
            assert_eq!(run_interp(f_clz64, x, 0), x.leading_zeros() as u64);
            assert_eq!(run_interp(f_cttz64, x, 0), x.trailing_zeros() as u64);
            assert_eq!(run_interp(f_rbit64, x, 0), x.reverse_bits());
            assert_eq!(run_interp(f_rev64, x, 0), x.swap_bytes());
            assert_eq!(run_interp(f_rev16, x & 0xFFFF, 0), (x as u16).swap_bytes() as u64);
            for &s in shifts {
                assert_eq!(run_interp(f_ror64, x, s), x.rotate_right(s as u32));
                assert_eq!(run_interp(f_rol64, x, s), x.rotate_left(s as u32));
            }
        }

        // Native Apple Silicon ARM64 `JitImage` execution AFTER `-O2` mid-end + peephole!
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            use concorde_codegen::strip::Funcs;

            let mut plan = Funcs::all(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                true,
                true,
                false,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            for &x in vals {
                assert_eq!(jit.call_i64(sym_hash("_bit_clz64"), x as i64, 0).unwrap() as u64, x.leading_zeros() as u64);
                assert_eq!(jit.call_i64(sym_hash("_bit_cttz64"), x as i64, 0).unwrap() as u64, x.trailing_zeros() as u64);
                assert_eq!(jit.call_i64(sym_hash("_bit_rbit64"), x as i64, 0).unwrap() as u64, x.reverse_bits());
                assert_eq!(jit.call_i64(sym_hash("_bit_rev64"), x as i64, 0).unwrap() as u64, x.swap_bytes());
                assert_eq!(
                    jit.call_i64(sym_hash("_bit_rev16"), (x & 0xFFFF) as i64, 0).unwrap() as u64,
                    (x as u16).swap_bytes() as u64
                );
                for &s in shifts {
                    assert_eq!(
                        jit.call_i64(sym_hash("_bit_ror64"), x as i64, s as i64).unwrap() as u64,
                        x.rotate_right(s as u32)
                    );
                    assert_eq!(
                        jit.call_i64(sym_hash("_bit_rol64"), x as i64, s as i64).unwrap() as u64,
                        x.rotate_left(s as u32)
                    );
                }
            }
        }
    }

    #[test]
    fn opt_budgets_skip_oversized_cold_fn_and_fxhash_loop_all_tiers_exact() {
        // 1. Oversized cold function (`> max_ops`) skips heavy CFG/GVN cleanly without blowup.
        let o2 = OptCfg::from_mode(opt_mode::O2, false);
        assert!(o2.max_ops > 0 && o2.max_bbs > 0);
        let big_n = o2.max_ops as usize + 64;
        let mut big_ops = Vec::with_capacity(big_n);
        big_ops.push(Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 48, b: 0 });
        for _ in 1..big_n - 1 {
            big_ops.push(Op { code: OP_ADDI, ty: TY_I64, flags: 0, d: 16, a: 16, b: 1 });
        }
        big_ops.push(Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 16, b: 0 });
        let mut big_bops = Vec::new();
        let (new_len, depths) = optimize_fn_ir(&mut big_ops, &[], &mut big_bops, 0, o2);
        assert_eq!(new_len, big_n);
        assert!(depths.is_empty());

        // 2. FxHash-style rotate-xor-mul loop across ALL 6 opt tiers (`DEFAULT`, `O1`, `O2`, `O3`, `OS`, `OZ`)
        //    on live Apple Silicon ARM64 `JitImage`:
        //      fn fx_bench(seed: u64, n: u64) -> u64 {
        //          let mut h = seed;
        //          let mut i = 0;
        //          while i < n {
        //              h = (h.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
        //              i += 1;
        //          }
        //          h
        //      }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            use concorde_codegen::strip::Funcs;
            use concorde_gpu::MetalContext;

            let expected = |seed: u64, n: u64| -> u64 {
                let mut h = seed;
                for i in 0..n {
                    h = (h.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
                }
                h
            };

            let modes = [
                opt_mode::DEFAULT,
                opt_mode::O1,
                opt_mode::O2,
                opt_mode::O3,
                opt_mode::OS,
                opt_mode::OZ,
            ];
            let k: u64 = 0x517c_c1b7_2722_0a95;
            for &mode in &modes {
                let ctx = MetalContext::host_only();
                let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 8 }).unwrap();
                let f = m.declare_func().0;
                let b_head = m.new_block();
                let b_exit = m.new_block();
                m.func_first_op.as_mut_slice()[f as usize] = 0;
                // 0..4: preheader (prologue, params h=16, n=24, i=32 := 0)
                m.push(Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 96, b: 0 });
                m.push(Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 }); // h
                m.push(Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 }); // n
                m.push(Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 32, a: 0, b: 0 }); // i = 0
                // 4: b_head (`n <= i` => exit, i.e. `while i < n`)
                m.block_first_op.as_mut_slice()[b_head.0 as usize] = m.n_ops as u32;
                m.push(Op { code: OP_JMP_ULE, ty: TY_I64, flags: 0, d: b_exit.0, a: 24, b: 32 });
                // Loop-invariant constants inside header (tests LICM hoisting on -O2/-O3!).
                m.push(Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 40, a: 5, b: 0 });
                m.push(Op { code: OP_NEG, ty: TY_I64, flags: 0, d: 48, a: 40, b: 0 }); // -5 -> ror 59
                m.push(Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 56, a: k as u32, b: (k >> 32) as u32 });
                m.push(Op { code: OP_BITOP, ty: TY_I64, flags: 3, d: 64, a: 16, b: 48 }); // rol(h, 5)
                m.push(Op { code: OP_XOR, ty: TY_I64, flags: 0, d: 72, a: 64, b: 32 }); // ^ i
                m.push(Op { code: OP_MUL, ty: TY_I64, flags: 0, d: 16, a: 72, b: 56 }); // * K
                m.push(Op { code: OP_ADDI, ty: TY_I64, flags: 0, d: 32, a: 32, b: 1 }); // i += 1
                m.push(Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: b_head.0, b: 0 });
                // b_exit
                m.block_first_op.as_mut_slice()[b_exit.0 as usize] = m.n_ops as u32;
                m.push(Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 16, b: 0 });

                m.entry_func = f;
                m.names = vec!["_fx_bench".into()];

                let mut plan = Funcs::all(&m);
                let pol = crate::worklist::OptPolicy::for_mode(mode, false);
                crate::peephole::optimize_and_prune_reachable(
                    &mut m,
                    &mut plan,
                    pol.peephole,
                    pol.peephole_unlimited,
                    false,
                    false,
                    pol.mid_opt,
                );
                let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
                for &(seed, n) in &[(0u64, 0u64), (1, 1), (42, 17), (0xCAFE_BABE, 256)] {
                    let got = jit.call_i64(sym_hash("_fx_bench"), seed as i64, n as i64).unwrap() as u64;
                    assert_eq!(got, expected(seed, n), "FxHash mismatch at mode={mode}, seed={seed}, n={n}");
                }
            }
        }
    }

    #[test]
    fn opt_soundness_guards_for_far_frames_hi_retval_and_ieee_fp() {
        // 1. `OP_RETVAL sub=1` (x1 high word of pair return) MUST NOT be turned into `OP_TAILCALL` (which returns x0).
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 48, b: 0 },
            Op { code: OP_CALL, ty: TY_I64, flags: 0, d: 0, a: 9, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 1, d: 16, a: 0, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 16, b: 0 },
        ];
        assert!(!cfg::tail_call_opt(&mut ops, &[], 0));
        assert_eq!(ops[1].code, OP_CALL);

        // 2. `COMPACT_FAR_BIT` functions MUST NOT have frame grown by `magic_div_rewrite` or `tail_call_opt`.
        let mut far_ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: crate::peephole::COMPACT_FAR_BIT | 64, a: 128, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 24, a: 10, b: 0 },
            Op { code: OP_UDIV, ty: TY_I64, flags: 0, d: 32, a: 16, b: 24 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
        ];
        assert!(gvn::magic_div_rewrite(&far_ops, &[], 0).is_none());
        assert!(!cfg::tail_call_opt(&mut far_ops, &[], 0));

        // 3. `OP_FMUL + OP_FADD` MUST NOT fuse into `OP_MADD` (preserves exact IEEE-754 double rounding).
        let mut fp_ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 64, b: 0 },
            Op { code: OP_PARAMF, ty: TY_F64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAMF, ty: TY_F64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PARAMF, ty: TY_F64, flags: 2, d: 32, a: 0, b: 0 },
            Op { code: OP_FMUL, ty: TY_F64, flags: 0, d: 40, a: 16, b: 24 },
            Op { code: OP_FADD, ty: TY_F64, flags: 0, d: 48, a: 32, b: 40 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 48, b: 0 },
        ];
        let c = cfg::Cfg::build(&fp_ops, &[], &[], 0).unwrap();
        let _ = gvn::run_gvn(&mut fp_ops, &c);
        assert!(!fp_ops.iter().any(|o| matches!(o.code, OP_MADD | OP_MSUB)));
    }

    #[test]
    fn sroa_scalarizes_copyn_promotes_frameaddr_chains_and_preserves_escaping_addrs() {
        // 1. `query_get_at`-style chain: `OP_FRAMEADDR -> OP_ADDI -> OP_COPY -> OP_LOAD` + `OP_STORE` +
        //    `OP_COPYN(len = 4, 8, 16)` + `OP_MEMCPY(len = 8)` -> collapses to zero `OP_FRAMEADDR`/`OP_COPYN`/`OP_LOAD`!
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 256, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },   // x0
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },   // x1
            // 16-byte struct copy `[16..32) -> [32..48)` via `OP_COPYN(16)`!
            Op { code: OP_COPYN, ty: TY_I8, flags: 0, d: 32, a: 16, b: 16 },
            // Take `&struct` at 32 -> `&struct.hi` at 40 via `OP_ADDI(+8)` -> `OP_COPY` -> `OP_LOAD`!
            Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 128, a: 32, b: 0 },
            Op { code: OP_ADDI, ty: TY_PTR, flags: 0, d: 136, a: 128, b: 8 },
            Op { code: OP_COPY, ty: TY_PTR, flags: 0, d: 144, a: 136, b: 0 },
            Op { code: OP_LOAD, ty: TY_I64, flags: 0, d: 152, a: 144, b: 0 },
            // Store `x0 + hi` via `OP_FRAMEADDR(160)` -> `OP_STORE` -> `OP_COPYN(8)` -> `OP_RETI`.
            Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 168, a: 16, b: 152 },
            Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 232, a: 160, b: 0 },
            Op { code: OP_STORE, ty: TY_I64, flags: 0, d: 232, a: 168, b: 0 },
            Op { code: OP_COPYN, ty: TY_I8, flags: 0, d: 240, a: 160, b: 8 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 240, b: 0 },
        ];
        let mut bops = Vec::new();
        let (nlen, _) = optimize_fn_ir(&mut ops, &[], &mut bops, 0, OptCfg::from_mode(opt_mode::O2, false));
        let active = &ops[..nlen];
        assert!(!active.iter().any(|o| o.code == OP_FRAMEADDR), "non-escaping OP_FRAMEADDR must vanish: {active:?}");
        assert!(!active.iter().any(|o| o.code == OP_COPYN), "small OP_COPYN(8/16) must scalarize: {active:?}");
        assert!(!active.iter().any(|o| matches!(o.code, OP_LOAD | OP_STORE)), "indirect load/store must promote: {active:?}");

        // 2. Escaping `OP_FRAMEADDR` (passed via `OP_ARG` to `OP_CALL`) MUST NOT be deleted!
        let mut esc_ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 96, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 16, a: 7, b: 0 },
            Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 24, a: 16, b: 0 },
            Op { code: OP_ARG, ty: TY_PTR, flags: 0, d: 0, a: 24, b: 0 },
            Op { code: OP_CALL, ty: TY_I8, flags: 0, d: 0, a: 1, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 16, b: 0 },
        ];
        let (elen, _) = optimize_fn_ir(&mut esc_ops, &[], &mut bops, 0, OptCfg::from_mode(opt_mode::O2, false));
        assert!(esc_ops[..elen].iter().any(|o| o.code == OP_FRAMEADDR && o.a == 16), "escaping OP_FRAMEADDR must remain");

        // 3. Live Apple Silicon ARM64 `JitImage` execution of SROA + GVN + Peephole at `-O2`!
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            use concorde_codegen::strip::Funcs;
            use concorde_gpu::MetalContext;

            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 8 }).unwrap();
            let f = m.declare_func().0;
            m.func_first_op.as_mut_slice()[f as usize] = 0;
            for op in [
                Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 2, a: 256, b: 0 },
                Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
                Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
                Op { code: OP_COPYN, ty: TY_I8, flags: 0, d: 32, a: 16, b: 16 },
                Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 128, a: 32, b: 0 },
                Op { code: OP_ADDI, ty: TY_PTR, flags: 0, d: 136, a: 128, b: 8 },
                Op { code: OP_COPY, ty: TY_PTR, flags: 0, d: 144, a: 136, b: 0 },
                Op { code: OP_LOAD, ty: TY_I64, flags: 0, d: 152, a: 144, b: 0 },
                Op { code: OP_ADD, ty: TY_I64, flags: 0, d: 168, a: 16, b: 152 },
                Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 232, a: 160, b: 0 },
                Op { code: OP_STORE, ty: TY_I64, flags: 0, d: 232, a: 168, b: 0 },
                Op { code: OP_COPYN, ty: TY_I8, flags: 0, d: 240, a: 160, b: 8 },
                Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 240, b: 0 },
            ] {
                m.push(op);
            }
            m.entry_func = f;
            m.names = vec!["_sroa_pair".into()];
            let mut plan = Funcs::all(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                true,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            // After SROA + copy-prop + Pass G, `_sroa_pair` should promote all the way to a FRAMELESS 0-byte leaf!
            assert_eq!(m.ops.as_slice()[0].a, 0, "SROA + Pass G must promote `_sroa_pair` to frameless leaf!");
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            for &(a, b) in &[(0i64, 0i64), (10, 32), (-100, 250), (0x1234_5678, 0x00FF_00FF)] {
                assert_eq!(jit.call_i64(sym_hash("_sroa_pair"), a, b).unwrap(), a.wrapping_add(b));
            }
        }
    }

    #[test]
    fn slot_info_poisons_head_on_interior_overlap_and_sroa_preserves_escaping_struct_fields() {
        // Regression 1 (`ExpnId` `{ krate: u32, local_id: u32 }`): 8-byte write to slot 16 followed by 4-byte read at
        // interior offset 20 MUST poison BOTH slot 16 and slot 20 so `copy_prop_and_dce` NEVER deletes the 8-byte write!
        let mut overlap_ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 2, a: 96, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 8, a: 0, b: 0 },
            Op { code: OP_COPYN, ty: TY_I8, flags: 0, d: 16, a: 8, b: 8 }, // scalarizes to OP_COPY(TY_I64, 16, 8)
            Op { code: OP_COPY, ty: TY_I32, flags: 0, d: 32, a: 20, b: 0 }, // interior 4-byte read of [20..24)!
            Op { code: OP_RETI, ty: TY_I32, flags: 0, d: 0, a: 32, b: 0 },
        ];
        let mut bops = Vec::new();
        let (nlen, _) = optimize_fn_ir(&mut overlap_ops, &[], &mut bops, 0, OptCfg::from_mode(opt_mode::O1, false));
        let si = gvn::SlotInfo::analyze(&overlap_ops[..nlen]);
        assert_eq!((si.clean(16), si.clean(20)), (0, 0), "both head 16 and interior 20 must be poisoned");
        assert!(
            overlap_ops[..nlen].iter().any(|o| o.code == OP_COPY && o.ty == TY_I64 && o.d == 16 && o.a == 8),
            "8-byte write to overlapping slot 16 must NOT be DCE'd: {:?}",
            &overlap_ops[..nlen]
        );

        // Regression 2 (`blake3 build.rs` / `rustc_lint` > 32 B struct): escaping `OP_FRAMEADDR(0x40)` with derived
        // `OP_ADDI(+32)` + `OP_STORE` initializing field at `0x60` BEFORE `OP_ARG(p0); OP_CALL` MUST NOT be promoted
        // or DCE'd!
        let mut big_ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 2, a: 256, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 24, a: 64, b: 0 }, // &big_struct (escapes!)
            Op { code: OP_ADDI, ty: TY_PTR, flags: 0, d: 32, a: 24, b: 32 },     // &big_struct.field_at_32 = 96
            Op { code: OP_STORE, ty: TY_I64, flags: 0, d: 32, a: 16, b: 0 },     // big_struct.field_at_32 = param0
            Op { code: OP_ARG, ty: TY_PTR, flags: 0, d: 0, a: 24, b: 0 },        // pass &big_struct to callee
            Op { code: OP_CALL, ty: TY_I8, flags: 0, d: 0, a: 1, b: 0 },
            Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
        ];
        let (blen, _) = optimize_fn_ir(&mut big_ops, &[], &mut bops, 0, OptCfg::from_mode(opt_mode::O2, false));
        let active = &big_ops[..blen];
        assert!(active.iter().any(|o| o.code == OP_FRAMEADDR && o.a == 64), "escaping OP_FRAMEADDR must remain: {active:?}");
        assert!(active.iter().any(|o| o.code == OP_STORE && o.a == 16), "field store into escaping >32B struct must remain: {active:?}");
    }

    #[test]
    fn wave100_w24_w32_multi_reg_return_tco_and_live_arm64_jit() {
        // 1. `tail_call_opt` forwards W24 (3 words) & W32 (4 words) register returns into `OP_TAILCALL`.
        let mut w32_tco = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 2, a: 96, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_ARG, ty: TY_I64, flags: 0, d: 0, a: 16, b: 0 },
            Op { code: OP_CALL, ty: TY_I64, flags: 0, d: 0, a: 7, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 0, d: 32, a: 0, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 1, d: 40, a: 0, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 2, d: 48, a: 0, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 3, d: 56, a: 0, b: 0 },
            Op { code: OP_ARG, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
            Op { code: OP_ARG, ty: TY_I64, flags: 1, d: 0, a: 40, b: 0 },
            Op { code: OP_ARG, ty: TY_I64, flags: 2, d: 0, a: 48, b: 0 },
            Op { code: OP_ARG, ty: TY_I64, flags: 3, d: 0, a: 56, b: 0 },
            Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
        ];
        assert!(cfg::tail_call_opt(&mut w32_tco, &[], 0), "4-word x0..=x3 forward must become OP_TAILCALL");
        assert!(w32_tco.iter().any(|o| o.code == OP_TAILCALL && o.a == 7));
        assert!(!w32_tco.iter().any(|o| matches!(o.code, OP_CALL | OP_RETVAL | OP_RET)));

        // 2. Negative guard: swapped return words (x2 <- s3, x3 <- s2) MUST NOT become `OP_TAILCALL`!
        let mut swapped = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 2, a: 96, b: 0 },
            Op { code: OP_CALL, ty: TY_I64, flags: 0, d: 0, a: 7, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 0, d: 32, a: 0, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 1, d: 40, a: 0, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 2, d: 48, a: 0, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 3, d: 56, a: 0, b: 0 },
            Op { code: OP_ARG, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
            Op { code: OP_ARG, ty: TY_I64, flags: 1, d: 0, a: 40, b: 0 },
            Op { code: OP_ARG, ty: TY_I64, flags: 2, d: 0, a: 56, b: 0 },
            Op { code: OP_ARG, ty: TY_I64, flags: 3, d: 0, a: 48, b: 0 },
            Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
        ];
        assert!(!cfg::tail_call_opt(&mut swapped, &[], 0), "swapped x2/x3 return words must NOT become OP_TAILCALL");

        // 3. Live ARM64 JIT test: direct call, indirect `OP_CALLIND`, and tail-called `W32` (`x0..=x3`) 4-word returns.
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();
            let f_make = m.declare_func();
            let f_fwd = m.declare_func();
            let f_entry = m.declare_func();
            m.names = vec!["_w32_make".into(), "_w32_fwd".into(), "_w32_entry".into()];
            m.exports = vec![("_w32_entry".into(), f_entry.0)];

            // `_w32_make(a, b)` -> returns 4 words `[a+1, b+2, a^b, a*3 + b]` in `x0..=x3`.
            {
                let mut fb = FuncBuilder::new(&mut m, f_make, 0);
                let ps = fb.params(&[TY_I64, TY_I64]);
                let w0 = fb.slot(TY_I64);
                let w1 = fb.slot(TY_I64);
                let w2 = fb.slot(TY_I64);
                let w3 = fb.slot(TY_I64);
                let t3 = fb.slot(TY_I64);
                let k3 = fb.konst_new(TY_I64, 3);
                fb.imm(OP_ADDI, TY_I64, w0, ps[0], 1);
                fb.imm(OP_ADDI, TY_I64, w1, ps[1], 2);
                fb.bin(OP_XOR, TY_I64, w2, ps[0], ps[1]);
                fb.bin(OP_MUL, TY_I64, t3, ps[0], k3);
                fb.bin(OP_ADD, TY_I64, w3, t3, ps[1]);
                for (k, &w) in [w0, w1, w2, w3].iter().enumerate() {
                    fb.op(OP_ARG, TY_I64, k as u16, 0, w, 0);
                }
                fb.ret();
                fb.finish();
            }
            // `_w32_fwd(a, b)` -> calls `_w32_make(a, b)` and forwards `x0..=x3` (becomes `OP_TAILCALL`!).
            {
                let mut fb = FuncBuilder::new(&mut m, f_fwd, 0);
                let ps = fb.params(&[TY_I64, TY_I64]);
                fb.op(OP_ARG, TY_I64, 0, 0, ps[0], 0);
                fb.op(OP_ARG, TY_I64, 1, 0, ps[1], 0);
                fb.op(OP_CALL, TY_I64, 0, 0, f_make.0, 0);
                let dst = fb.slot_bytes(32, 8);
                for k in 0..4u32 {
                    fb.op(OP_RETVAL, TY_I64, k as u16, dst + 8 * k, 0, 0);
                }
                for k in 0..4u32 {
                    fb.op(OP_ARG, TY_I64, k as u16, 0, dst + 8 * k, 0);
                }
                fb.ret();
                fb.finish();
            }
            // `_w32_entry(a, b)` -> invokes `_w32_fwd` both directly AND indirectly (`OP_CALLIND`) and folds all 8 words.
            {
                let mut fb = FuncBuilder::new(&mut m, f_entry, 0);
                let ps = fb.params(&[TY_I64, TY_I64]);
                let d1 = fb.slot_bytes(32, 8);
                fb.op(OP_ARG, TY_I64, 0, 0, ps[0], 0);
                fb.op(OP_ARG, TY_I64, 1, 0, ps[1], 0);
                fb.op(OP_CALL, TY_I64, 0, 0, f_fwd.0, 0);
                for k in 0..4u32 {
                    fb.op(OP_RETVAL, TY_I64, k as u16, d1 + 8 * k, 0, 0);
                }
                let fp = fb.slot(TY_PTR);
                fb.op(OP_FUNCADDR, TY_PTR, 0, fp, f_make.0, 0);
                let d2 = fb.slot_bytes(32, 8);
                fb.op(OP_ARG, TY_I64, 0, 0, ps[1], 0);
                fb.op(OP_ARG, TY_I64, 1, 0, ps[0], 0);
                fb.op(OP_CALLIND, TY_I64, 0, 0, fp, 0);
                for k in 0..4u32 {
                    fb.op(OP_RETVAL, TY_I64, k as u16, d2 + 8 * k, 0, 0);
                }
                // Checksum: `(w0 + w1*5 + w2*7 + w3*11) + (v0 + v1*13 + v2*17 + v3*19)`.
                let weights = [1u64, 5, 7, 11, 1, 13, 17, 19];
                let slots = [d1, d1 + 8, d1 + 16, d1 + 24, d2, d2 + 8, d2 + 16, d2 + 24];
                let mut acc = fb.konst_new(TY_I64, 0);
                for (&s, &wt) in slots.iter().zip(&weights) {
                    let kw = fb.konst_new(TY_I64, wt);
                    let prod = fb.bin_new(OP_MUL, TY_I64, s, kw);
                    acc = fb.bin_new(OP_ADD, TY_I64, acc, prod);
                }
                fb.ret_val(TY_I64, acc);
                fb.finish();
            }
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
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            for &(a, b) in &[(0i64, 0i64), (7, 19), (-12345, 98765), (0x1122_3344, 0x5566_7788)] {
                let mk = |x: i64, y: i64| [x.wrapping_add(1), y.wrapping_add(2), x ^ y, x.wrapping_mul(3).wrapping_add(y)];
                let w = mk(a, b);
                let v = mk(b, a);
                let want = w[0]
                    .wrapping_add(w[1].wrapping_mul(5))
                    .wrapping_add(w[2].wrapping_mul(7))
                    .wrapping_add(w[3].wrapping_mul(11))
                    .wrapping_add(v[0])
                    .wrapping_add(v[1].wrapping_mul(13))
                    .wrapping_add(v[2].wrapping_mul(17))
                    .wrapping_add(v[3].wrapping_mul(19));
                assert_eq!(jit.call_i64(sym_hash("_w32_entry"), a, b).unwrap(), want);
            }
        }
    }

    #[test]
    fn wave101_arg_abi_w24_w32_direct_indirect_overflow_and_frameaddr_live_jit() {
        #[cfg(target_arch = "aarch64")]
        {
            use crate::abi::{ParamIr, emit_call_for, emit_call_ind_for, emit_params_planned};
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 8, blocks: 16 }).unwrap();
            let f_packed = m.declare_func();
            let f_overflow = m.declare_func();
            let f_entry = m.declare_func();
            m.names = vec!["_arg_packed".into(), "_arg_overflow".into(), "_arg_entry".into()];
            m.exports = vec![("_arg_entry".into(), f_entry.0)];

            // 1. `_arg_packed(a: W24 [x0..x2], b: W32 [x3..x6], c: W8 [x7]) -> i64`
            //    Reads `a` directly from `Base::Fr`, takes `&b` via `OP_FRAMEADDR` (testing contiguous 32B frame_obj!),
            //    and computes `a0 + a1*3 + a2*5 + b0*7 + b1*11 + b2*13 + b3*17 + c*19`.
            {
                let mut fb = FuncBuilder::new(&mut m, f_packed, 0);
                fb.enable_frame_objs();
                let (ps, _) = emit_params_planned(&mut fb, false, &[ParamIr::Words(3), ParamIr::Words(4), ParamIr::Ty(TY_I64)]);
                let bp = fb.slot(TY_PTR);
                fb.frame_addr(bp, ps[1]);
                let b0 = fb.slot(TY_I64);
                let b1 = fb.slot(TY_I64);
                let b2 = fb.slot(TY_I64);
                let b3 = fb.slot(TY_I64);
                fb.load(TY_I64, b0, bp, 0);
                fb.load(TY_I64, b1, bp, 8);
                fb.load(TY_I64, b2, bp, 16);
                fb.load(TY_I64, b3, bp, 24);
                let slots = [ps[0], ps[0] + 8, ps[0] + 16, b0, b1, b2, b3, ps[2]];
                let weights = [1u64, 3, 5, 7, 11, 13, 17, 19];
                let mut acc = fb.konst_new(TY_I64, 0);
                for (&s, &w) in slots.iter().zip(&weights) {
                    let kw = fb.konst_new(TY_I64, w);
                    let p = fb.bin_new(OP_MUL, TY_I64, s, kw);
                    acc = fb.bin_new(OP_ADD, TY_I64, acc, p);
                }
                fb.ret_val(TY_I64, acc);
                fb.finish();
            }

            // 2. `_arg_overflow(a: W24 [x0..x2], b: W24 [x3..x5], c_ptr: Ind [x6], d: W8 [x7], e_ptr: Ind [stk+0]) -> i64`
            //    Computes `(a0+a1+a2) + 2*(b0+b1+b2) + 3*(c0+c1+c2) + 5*d + 7*(e0+e1+e2)`.
            {
                let mut fb = FuncBuilder::new(&mut m, f_overflow, 0);
                fb.enable_frame_objs();
                let (ps, _) = emit_params_planned(
                    &mut fb,
                    false,
                    &[ParamIr::Words(3), ParamIr::Words(3), ParamIr::Ty(TY_PTR), ParamIr::Ty(TY_I64), ParamIr::Ty(TY_PTR)],
                );
                let sum3_fr = |fb: &mut FuncBuilder<'_>, base: u32| {
                    let t = fb.bin_new(OP_ADD, TY_I64, base, base + 8);
                    fb.bin_new(OP_ADD, TY_I64, t, base + 16)
                };
                let sum3_ptr = |fb: &mut FuncBuilder<'_>, ptr: u32| {
                    let w0 = fb.slot(TY_I64);
                    let w1 = fb.slot(TY_I64);
                    let w2 = fb.slot(TY_I64);
                    fb.load(TY_I64, w0, ptr, 0);
                    fb.load(TY_I64, w1, ptr, 8);
                    fb.load(TY_I64, w2, ptr, 16);
                    let t = fb.bin_new(OP_ADD, TY_I64, w0, w1);
                    fb.bin_new(OP_ADD, TY_I64, t, w2)
                };
                let sa = sum3_fr(&mut fb, ps[0]);
                let sb = sum3_fr(&mut fb, ps[1]);
                let sc = sum3_ptr(&mut fb, ps[2]);
                let se = sum3_ptr(&mut fb, ps[4]);
                let mut acc = sa;
                for (s, w) in [(sb, 2u64), (sc, 3), (ps[3], 5), (se, 7)] {
                    let kw = fb.konst_new(TY_I64, w);
                    let p = fb.bin_new(OP_MUL, TY_I64, s, kw);
                    acc = fb.bin_new(OP_ADD, TY_I64, acc, p);
                }
                fb.ret_val(TY_I64, acc);
                fb.finish();
            }

            // 3. `_arg_entry(x, y)`: invokes `_arg_packed` directly + via `OP_CALLIND`, plus `_arg_overflow` directly.
            {
                let mut fb = FuncBuilder::new(&mut m, f_entry, 16);
                let ps = fb.params(&[TY_I64, TY_I64]);
                let mk_words = |fb: &mut FuncBuilder<'_>, offs: &[u32]| -> Vec<u32> {
                    offs.iter()
                        .map(|&k| {
                            let s = fb.slot(TY_I64);
                            let base = if k & 1 == 0 { ps[0] } else { ps[1] };
                            fb.imm(OP_ADDI, TY_I64, s, base, k);
                            s
                        })
                        .collect()
                };
                let a = mk_words(&mut fb, &[1, 2, 3]);
                let b = mk_words(&mut fb, &[4, 5, 6, 7]);
                let c = fb.slot(TY_I64);
                fb.bin(OP_XOR, TY_I64, c, ps[0], ps[1]);
                let args1 = [
                    (TY_I64, a[0]), (TY_I64, a[1]), (TY_I64, a[2]),
                    (TY_I64, b[0]), (TY_I64, b[1]), (TY_I64, b[2]), (TY_I64, b[3]),
                    (TY_I64, c),
                ];
                let r1 = emit_call_for(&mut fb, false, f_packed, &args1, Some(TY_I64)).unwrap();

                let fp = fb.slot(TY_PTR);
                fb.op(OP_FUNCADDR, TY_PTR, 0, fp, f_packed.0, 0);
                let args2 = [
                    (TY_I64, a[2]), (TY_I64, a[1]), (TY_I64, a[0]),
                    (TY_I64, b[3]), (TY_I64, b[2]), (TY_I64, b[1]), (TY_I64, b[0]),
                    (TY_I64, c),
                ];
                let r2 = emit_call_ind_for(&mut fb, false, fp, &args2, Some(TY_I64)).unwrap();

                // Overflow call: c_obj and e_obj passed by pointer (`x6` and `stack+0`).
                let c_obj = fb.slot_bytes(24, 8);
                let e_obj = fb.slot_bytes(24, 8);
                for (i, &w) in a.iter().enumerate() {
                    fb.copy(TY_I64, c_obj + 8 * i as u32, w);
                }
                for (i, &w) in b[..3].iter().enumerate() {
                    fb.copy(TY_I64, e_obj + 8 * i as u32, w);
                }
                let cp = fb.slot(TY_PTR);
                let ep = fb.slot(TY_PTR);
                fb.frame_addr(cp, c_obj);
                fb.frame_addr(ep, e_obj);
                let args3 = [
                    (TY_I64, a[0]), (TY_I64, a[1]), (TY_I64, a[2]),
                    (TY_I64, b[0]), (TY_I64, b[1]), (TY_I64, b[2]),
                    (TY_PTR, cp),
                    (TY_I64, c),
                    (TY_PTR, ep),
                ];
                let r3 = emit_call_for(&mut fb, false, f_overflow, &args3, Some(TY_I64)).unwrap();

                let t12 = fb.bin_new(OP_ADD, TY_I64, r1, r2);
                let tot = fb.bin_new(OP_ADD, TY_I64, t12, r3);
                fb.ret_val(TY_I64, tot);
                fb.finish();
            }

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
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            for &(x, y) in &[(0i64, 0i64), (10, 20), (-77, 1234), (0x1234_5678, 0x0F0F_0F0F)] {
                let a = [y.wrapping_add(1), x.wrapping_add(2), y.wrapping_add(3)];
                let b = [x.wrapping_add(4), y.wrapping_add(5), x.wrapping_add(6), y.wrapping_add(7)];
                let c = x ^ y;
                let packed = |aa: [i64; 3], bb: [i64; 4], cc: i64| {
                    aa[0]
                        .wrapping_add(aa[1].wrapping_mul(3))
                        .wrapping_add(aa[2].wrapping_mul(5))
                        .wrapping_add(bb[0].wrapping_mul(7))
                        .wrapping_add(bb[1].wrapping_mul(11))
                        .wrapping_add(bb[2].wrapping_mul(13))
                        .wrapping_add(bb[3].wrapping_mul(17))
                        .wrapping_add(cc.wrapping_mul(19))
                };
                let w1 = packed(a, b, c);
                let w2 = packed([a[2], a[1], a[0]], [b[3], b[2], b[1], b[0]], c);
                let sa = a[0].wrapping_add(a[1]).wrapping_add(a[2]);
                let sb = b[0].wrapping_add(b[1]).wrapping_add(b[2]);
                let w3 = sa
                    .wrapping_add(sb.wrapping_mul(2))
                    .wrapping_add(sa.wrapping_mul(3))
                    .wrapping_add(c.wrapping_mul(5))
                    .wrapping_add(sb.wrapping_mul(7));
                assert_eq!(jit.call_i64(sym_hash("_arg_entry"), x, y).unwrap(), w1.wrapping_add(w2).wrapping_add(w3));
            }
        }
    }

    #[test]
    fn wave120_fold_const_branches_and_magic_div_respect_indirect_store() {
        // 1. `lower.cfg::fold_const_branches`: earlier BB takes `OP_FRAMEADDR` of slot `64`; current BB writes
        //    `OP_CONST 64 = 0`, mutates `*ptr = param` via `OP_STORE`, then branches `OP_JMPZ 64 -> blk0`.
        //    `OP_STORE` MUST clear tracked `consts` so `OP_JMPZ` is NOT falsely folded into unconditional `OP_BR`!
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 128, b: 0 },
            Op { code: OP_PARAM, ty: TY_I8, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 24, a: 64, b: 0 },
            Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: 1, b: 0 },
            // BB1 (op 4): `OP_CONST 64 = 0; OP_STORE [24] = 16; OP_JMPZ 64 -> blk2`
            Op { code: OP_CONST, ty: TY_I8, flags: 0, d: 64, a: 0, b: 0 },
            Op { code: OP_STORE, ty: TY_I8, flags: 0, d: 24, a: 16, b: 0 },
            Op { code: OP_JMPZ, ty: TY_I8, flags: 0, d: 0, a: 64, b: 2 },
            Op { code: OP_RETI, ty: TY_I8, flags: 0, d: 0, a: 64, b: 0 },
            // BB2 (op 8)
            Op { code: OP_RETI, ty: TY_I8, flags: 0, d: 0, a: 16, b: 0 },
        ];
        let mut bops = vec![1u32, 4, 8];
        let blocks = [0u32, 1, 2];
        let _ = cfg::simplify_cfg(&mut ops, &blocks, &mut bops, 0);
        assert!(
            ops.iter().any(|o| o.code == OP_JMPZ && o.a == 64),
            "OP_STORE through prior-BB OP_FRAMEADDR pointer must invalidate consts and keep OP_JMPZ: {ops:?}"
        );

        // 2. `gvn::magic_div_rewrite`: `OP_CONST 64 = 3; OP_STORE [24] = param; OP_UDIV 72 = param / 64`
        //    MUST NOT rewrite `OP_UDIV` using stale constant divisor `3`!
        let div_ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 128, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 24, a: 64, b: 0 },
            Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: 1, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 64, a: 3, b: 0 },
            Op { code: OP_STORE, ty: TY_I64, flags: 0, d: 24, a: 16, b: 0 },
            Op { code: OP_UDIV, ty: TY_I64, flags: 0, d: 72, a: 16, b: 64 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 72, b: 0 },
        ];
        let div_bops = [1u32, 4];
        assert!(
            gvn::magic_div_rewrite(&div_ops, &div_bops, 0).is_none(),
            "OP_STORE must invalidate consts in magic_div_rewrite so OP_UDIV is not mis-folded"
        );
    }
}
