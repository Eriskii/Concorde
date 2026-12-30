//! P2-3: True Interprocedural Trace Allocation across hot internal `nounwind` call-graph clusters.
//!
//! Standard AAPCS64 forces every function to pass arguments in `x0..x7` and return in `x0`, causing
//! constant register shuffling (`mov x0, x2`) and forcing callers to spill live caller-saved values
//! or save/restore callee-saved registers (`stp x19, x20, [sp, #-...]`) across hot internal calls.
//!
//! This pass performs whole-module closed-world call-graph analysis to:
//! 1. Identify hot internal, non-exported, non-address-taken, `nounwind`, non-recursive call-graph
//!    clusters (using Tarjan SCC detection to quarantine direct/mutual recursion and strict checks
//!    to preserve unwind landing-pad and external ABI boundaries).
//! 2. Assign custom internal call-edge `AbiReg`s (`x0..=x14`, `v0..=v7`) combining:
//!    - **Caller-matched pass-through alignment** (eliminating argument shuffling `mov`s when a
//!      caller forwards its own parameter into a different callee slot), and
//!    - **Depth-partitioned disjoint register banks** across cluster call depths, so bottom-up IPRA
//!      (`crate::ipra::Clobbers`) proves callees never clobber their callers' live registers —
//!      eliminating caller-save spills and callee-saved prologue/epilogue saves!
//! 3. Rewrite internal `f.params`, `Inst::Param`, `Terminator::Ret`, `Inst::Call`, and
//!    `Terminator::TailCall` sites in-place and exhaustively verify ABI consistency across the
//!    entire module.

use concorde_codegen::ir::{ModuleBuf, NativeFn, Op, RelocTarget};
use concorde_codegen::opcodes::{OP_CALL, OP_FUNCADDR, OP_PROLOGUE, OP_TAILCALL};
use concorde_cpu::{FxMap, FxSet, Pool};

use crate::alloc_opt::env_default_on_at_o3;
use crate::attrs::FnAttrs;
use crate::ir::{
    AbiReg, AtomicRmwOp, BlockId, CallTarget, GlobalKind, Inst, IntBinOp, IntUnOp, SsaFn,
    Terminator, Ty, Val, VecBinOp, VecElem,
};
use crate::pgo_profile::{ProfileData, active_profile};
use crate::OptTarget;

/// Maximum GPR register index usable for custom internal trace ABIs (`x0..=x8`).
///
/// Matches `verify.rs:272` (`AbiReg::Gpr(r) => r <= 8`), `isel.rs`, and `regalloc.rs`
/// (`CALLER_GPRS`), giving 9 caller-saved GPRs partitioned cleanly across call-graph depths!
pub const MAX_TRACE_GPR: u8 = 8;

/// Maximum sign-extended GPR register index (`verify.rs:273`: `AbiReg::GprSext(r) => r <= 7`).
pub const MAX_TRACE_GPR_SEXT: u8 = 7;

/// Maximum FPR register index usable for custom internal trace ABIs (`v0..=v7`).
///
/// Matches `verify.rs:274` and `isel.rs` (`arg_fpr_mask: u8`, `ret_fpr_mask: u8` cover bits `0..=7`).
pub const MAX_TRACE_FPR: u8 = 7;

/// Returns `true` iff `P2-3` interprocedural trace allocation is enabled for `(opt_mode, target)`.
///
/// - **Default-ON at `-O3`+ on ARM64** (`Arm64Macos` / `Arm64Linux`).
/// - **Opt-out** via `CONCORDE_NO_TRACE_ALLOC=1` or `CONCORDE_TRACE_ALLOC=0|false|off|no`.
/// - **Opt-in at `-O2`** via `CONCORDE_TRACE_ALLOC=1`.
/// - **Always OFF** at `-O0`/`-O1`/`-Os`/`-Oz` and on x86_64 (SysV AMD64 maps only 6 GPR arg regs).
pub fn trace_alloc_enabled_for_opt_mode(opt_mode: u8, target: OptTarget) -> bool {
    if !matches!(target, OptTarget::Arm64Macos | OptTarget::Arm64Linux) {
        return false;
    }
    let val = std::env::var("CONCORDE_TRACE_ALLOC").ok();
    let disable = std::env::var("CONCORDE_NO_TRACE_ALLOC").ok();
    env_default_on_at_o3(opt_mode, val.as_deref(), disable.as_deref())
}

/// Tuning knobs for `P2-3` interprocedural trace allocation.
#[derive(Clone, Copy, Debug)]
pub struct TraceAllocConfig {
    /// Maximum internal customized members per call-graph cluster.
    pub max_cluster_size: usize,
    /// Maximum acyclic call depth from a cluster entry root.
    pub max_cluster_depth: usize,
    /// Minimum internal call edges required to form a cluster.
    pub min_cluster_edges: usize,
    /// Allow custom `AbiReg::Fpr(0..=7)` reassignment on internal edges.
    pub allow_fpr_custom_abi: bool,
    /// Align callee parameter registers to the caller's live parameter register when forwarded.
    pub prefer_caller_passthrough: bool,
    /// Partition caller-saved GPR banks (`x0..=x14`) by call depth to eliminate caller-save spills.
    pub enable_depth_bank_partition: bool,
}

impl Default for TraceAllocConfig {
    fn default() -> Self {
        Self {
            max_cluster_size: 32,
            max_cluster_depth: 6,
            min_cluster_edges: 1,
            allow_fpr_custom_abi: true,
            prefer_caller_passthrough: true,
            enable_depth_bank_partition: true,
        }
    }
}

/// Reason why a function was quarantined at a standard AAPCS64 ABI boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceBoundaryExclusion {
    MissingBody,
    Exported,
    AddressTaken,
    MayUnwindOrLandingPad,
    RecursiveScc,
    HasSretOrStackArgs,
    MultiRegI128Abi,
    InconsistentReturnShape,
    NoInternalCallers,
    CallerArityOrTypeMismatch,
    TailCallAbiMismatch,
    ColdFunction,
    NotNativeIselSafe,
}

/// Custom internal calling convention assigned to one non-exported `nounwind` cluster member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomFnAbi {
    pub fid: u32,
    pub depth: u32,
    /// Custom `AbiReg` for each parameter in `f.params` (1-to-1 order).
    pub param_regs: Vec<AbiReg>,
    /// Custom `AbiReg` for each return value in `Terminator::Ret` (1-to-1 order).
    pub ret_regs: Vec<AbiReg>,
    /// Preferred caller-saved GPR bank bitmask (`x0..=x14`) reserved for this depth level.
    pub bank_gpr_mask: u32,
    /// Preferred caller-saved FPR bank bitmask (`v0..=v7`) reserved for this depth level.
    pub bank_fpr_mask: u8,
}

/// Selected hot internal `nounwind` call-graph cluster anchored at standard-ABI entry roots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceCluster {
    pub cluster_id: u32,
    /// Standard-ABI callers (exported, external, or recursive) that enter this cluster.
    pub root_fids: Vec<u32>,
    /// Acyclic internal `nounwind` functions receiving custom call-edge ABIs.
    pub members: Vec<u32>,
    /// PGO-weighted (or loop-depth-weighted) hotness score of internal edges.
    pub hot_score: u64,
    /// Maximum internal call depth within `members`.
    pub max_depth: u32,
}

/// Complete whole-module interprocedural trace allocation plan.
#[derive(Clone, Debug, Default)]
pub struct TraceAllocPlan {
    pub clusters: Vec<TraceCluster>,
    pub custom_abis: FxMap<u32, CustomFnAbi>,
    pub excluded: FxMap<u32, TraceBoundaryExclusion>,
    /// Exact set of callers that invoke at least one customized callee (enables O(cluster) rewriting
    /// with ZERO overhead on non-cluster functions!).
    pub affected_callers: Vec<u32>,
    pub estimated_arg_moves_saved: usize,
    pub depth_partitioned_edges: usize,
    pub pgo_hot_funcs_customized: usize,
}

/// Metrics returned by [`apply_trace_allocation`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TraceAllocStats {
    pub clusters_selected: usize,
    pub funcs_customized: usize,
    pub calls_rewritten: usize,
    pub tail_calls_rewritten: usize,
    pub arg_moves_eliminated_est: usize,
    pub depth_disjoint_callees: usize,
    pub pgo_hot_funcs_customized: usize,
}

/// Soundness failure detected by [`verify_trace_allocation_plan`] or [`verify_trace_rewritten_module`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TraceVerifyError {
    ExportedFnCustomized(u32),
    AddressTakenFnCustomized(u32),
    RegisterOutOfRange { fid: u32, reg: AbiReg },
    DuplicateParamRegister { fid: u32, reg: AbiReg },
    DuplicateRetRegister { fid: u32, reg: AbiReg },
    ParamArityMismatch { fid: u32, expected: usize, actual: usize },
    RetArityMismatch { fid: u32, expected: usize, actual: usize },
    CallSiteArgMismatch { caller: u32, callee: u32, bb: BlockId, inst: usize },
    CallSiteRetMismatch { caller: u32, callee: u32, bb: BlockId, inst: usize },
    TailCallMismatch { caller: u32, callee: u32, bb: BlockId },
    UnwindEdgeCustomized { caller: u32, callee: u32, bb: BlockId, inst: usize },
    SsaVerifyFailed { fid: u32, msg: String },
}

#[derive(Clone, Copy, Debug)]
struct CallEdgeInfo {
    caller: u32,
    callee: u32,
    is_tail: bool,
    weight: u64,
}

struct ModuleCallGraph {
    outgoing: Vec<Vec<CallEdgeInfo>>,
    incoming: Vec<Vec<CallEdgeInfo>>,
    has_incoming_lpad: Vec<bool>,
    has_any_tail_call: Vec<bool>,
    /// True iff `fid` is IPRA-clear on all returning paths (exact mirror of `ipra::Order`):
    /// no direct or transitive returning `Ext`/`Indirect`/`Tls`/recursive/unlifted calls.
    is_ipra_clear: Vec<bool>,
    in_recursive_scc: Vec<bool>,
    ssa_addr_taken: Vec<bool>,
    ret_shapes: Vec<Option<Vec<(AbiReg, Ty)>>>,
    has_inconsistent_ret: Vec<bool>,
    /// Precomputed PGO hotness (`(is_hot_func, heat_score)`) per `fid` (zero repeated hashing).
    pgo_hot: Vec<bool>,
    pgo_heat: Vec<u64>,
}

fn resolve_canon(canon: &[u32], raw: u32) -> Option<u32> {
    canon.get(raw as usize).copied()
}

/// Computes blocks from which `f` can still return (`Ret` or `TailCall`), mirroring `ipra::can_return`.
/// Cold panic / bounds-check blocks ending in `Trap`/`Unreachable` return `false`.
fn compute_can_return(f: &SsaFn) -> Vec<bool> {
    let n = f.blocks.len();
    let mut yes: Vec<bool> = f
        .blocks
        .iter()
        .map(|b| matches!(b.term, Terminator::Ret(_) | Terminator::TailCall { .. }))
        .collect();
    if yes.iter().all(|&y| y) {
        return yes;
    }
    let preds = f.preds();
    let mut todo: Vec<usize> = (0..n).filter(|&b| yes[b]).collect();
    while let Some(b) = todo.pop() {
        for &p in &preds[b] {
            let pi = p.index();
            if pi < n && !std::mem::replace(&mut yes[pi], true) {
                todo.push(pi);
            }
        }
    }
    yes
}

#[allow(clippy::too_many_arguments)]
fn edge_weight(
    caller_name: &str,
    callee_name: &str,
    caller_is_cold: bool,
    caller_pgo: (bool, u64),
    callee_pgo: (bool, u64),
    loop_depth: u16,
    profile: Option<&ProfileData>,
) -> u64 {
    let loop_w = 10u64.pow(loop_depth.min(4) as u32);
    if let Some(p) = profile
        && !p.is_empty()
    {
        let pgo_cnt = p.call_edge_count(caller_name, callee_name);
        if pgo_cnt > 0 {
            return 1_000_000u64
                .saturating_add(pgo_cnt.saturating_mul(10_000))
                .saturating_add(loop_w);
        }
        let (c_hot, c_heat) = caller_pgo;
        let (t_hot, t_heat) = callee_pgo;
        if c_hot || t_hot {
            let heat = c_heat.max(t_heat).max(1);
            return 100_000u64.saturating_add(heat.saturating_mul(1_000)).saturating_add(loop_w);
        }
        if c_heat > 0 || t_heat > 0 {
            let heat = c_heat.max(t_heat);
            return 10_000u64.saturating_add(heat.saturating_mul(50)).saturating_add(loop_w);
        }
    }
    if caller_is_cold { 1 } else { loop_w }
}

fn extract_uniform_ret_shape(f: &SsaFn) -> Result<Vec<(AbiReg, Ty)>, ()> {
    let mut shape: Option<Vec<(AbiReg, Ty)>> = None;
    for b in &f.blocks {
        if let Terminator::Ret(vals) = &b.term {
            let cur: Vec<(AbiReg, Ty)> = vals.iter().map(|&(r, t, _)| (r, t)).collect();
            if let Some(prev) = &shape {
                if prev != &cur {
                    return Err(());
                }
            } else {
                shape = Some(cur);
            }
        }
    }
    Ok(shape.unwrap_or_default())
}

fn compute_recursive_sccs(n: usize, outgoing: &[Vec<CallEdgeInfo>]) -> Vec<bool> {
    struct Tarjan<'a> {
        out: &'a [Vec<CallEdgeInfo>],
        index: u32,
        indices: Vec<u32>,
        lowlink: Vec<u32>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        recursive: Vec<bool>,
    }

    impl<'a> Tarjan<'a> {
        fn strongconnect(&mut self, v: usize) {
            self.indices[v] = self.index;
            self.lowlink[v] = self.index;
            self.index += 1;
            self.stack.push(v);
            self.on_stack[v] = true;

            for edge in &self.out[v] {
                let w = edge.callee as usize;
                if w >= self.indices.len() {
                    continue;
                }
                if w == v {
                    self.recursive[v] = true;
                }
                if self.indices[w] == u32::MAX {
                    self.strongconnect(w);
                    self.lowlink[v] = self.lowlink[v].min(self.lowlink[w]);
                } else if self.on_stack[w] {
                    self.lowlink[v] = self.lowlink[v].min(self.indices[w]);
                }
            }

            if self.lowlink[v] == self.indices[v] {
                let mut scc = Vec::new();
                while let Some(w) = self.stack.pop() {
                    self.on_stack[w] = false;
                    scc.push(w);
                    if w == v {
                        break;
                    }
                }
                if scc.len() > 1 {
                    for w in scc {
                        self.recursive[w] = true;
                    }
                }
            }
        }
    }

    let mut t = Tarjan {
        out: outgoing,
        index: 0,
        indices: vec![u32::MAX; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::with_capacity(n),
        recursive: vec![false; n],
    };
    for v in 0..n {
        if t.indices[v] == u32::MAX {
            t.strongconnect(v);
        }
    }
    t.recursive
}

fn build_call_graph(
    fns: &[Option<SsaFn>],
    canon: &[u32],
    profile: Option<&ProfileData>,
    pool: Option<&Pool>,
) -> ModuleCallGraph {
    #[derive(Default)]
    struct FnScanRow {
        outgoing: Vec<CallEdgeInfo>,
        returning_callees: Vec<u32>,
        addr_refs: Vec<u32>,
        has_outgoing_lpad: bool,
        has_any_tail_call: bool,
        has_returning_unknown: bool,
        ret_shape: Option<Vec<(AbiReg, Ty)>>,
        has_inconsistent_ret: bool,
    }

    let n = fns.len();
    let active_prof = profile.filter(|p| !p.is_empty());
    let mut pgo_hot = vec![false; n];
    let mut pgo_heat = vec![0u64; n];
    if let Some(p) = active_prof {
        if let Some(pl) = pool
            && n >= 128
        {
            let hot_raw = crate::DisjointMut::new(&mut pgo_hot);
            let heat_raw = crate::DisjointMut::new(&mut pgo_heat);
            pl.for_each_claimed(n, 64, |fid| {
                if let Some(f) = fns[fid].as_ref() {
                    let is_h = p.is_hot_func(&f.name);
                    let score = p.heat_score(&f.name);
                    // SAFETY: each `fid` in `0..n` is claimed by at most one worker thread.
                    unsafe {
                        *hot_raw.get_mut(fid) = is_h;
                        *heat_raw.get_mut(fid) = score;
                    }
                }
            });
        } else {
            for (fid, opt_f) in fns.iter().enumerate() {
                if let Some(f) = opt_f.as_ref() {
                    pgo_hot[fid] = p.is_hot_func(&f.name);
                    pgo_heat[fid] = p.heat_score(&f.name);
                }
            }
        }
    }
    let pgo_hot_ref: &[bool] = &pgo_hot;
    let pgo_heat_ref: &[u64] = &pgo_heat;

    let scan_one = |fid: usize| -> FnScanRow {
        let mut row = FnScanRow::default();
        let Some(f) = fns[fid].as_ref() else { return row };
        match extract_uniform_ret_shape(f) {
            Ok(shape) => row.ret_shape = Some(shape),
            Err(()) => row.has_inconsistent_ret = true,
        }
        let can_ret = compute_can_return(f);
        let caller_pgo = (pgo_hot_ref[fid], pgo_heat_ref[fid]);
        for (bi, b) in f.blocks.iter().enumerate() {
            let returns = can_ret.get(bi).copied().unwrap_or(false);
            for inst in &b.insts {
                match inst {
                    Inst::GlobalAddr { kind: GlobalKind::Func(raw), .. } => {
                        row.addr_refs.push(*raw);
                        if let Some(c) = resolve_canon(canon, *raw) {
                            row.addr_refs.push(c);
                        }
                    }
                    Inst::GlobalAddr { kind: GlobalKind::Tls(_), .. } => {
                        row.has_returning_unknown |= returns;
                    }
                    Inst::Call(ci) => {
                        if let Some(lp) = ci.lpad {
                            row.has_outgoing_lpad = true;
                            if returns && can_ret.get(lp.index()).copied().unwrap_or(true) {
                                row.has_returning_unknown = true;
                            }
                        }
                        match ci.target {
                            CallTarget::Direct(raw) => {
                                if let Some(callee) = resolve_canon(canon, raw)
                                    && (callee as usize) < n
                                {
                                    let callee_name = fns[callee as usize]
                                        .as_ref()
                                        .map_or("", |cf| cf.name.as_str());
                                    let callee_pgo =
                                        (pgo_hot_ref[callee as usize], pgo_heat_ref[callee as usize]);
                                    let w = edge_weight(
                                        &f.name,
                                        callee_name,
                                        f.is_cold,
                                        caller_pgo,
                                        callee_pgo,
                                        b.loop_depth,
                                        active_prof,
                                    );
                                    row.outgoing.push(CallEdgeInfo {
                                        caller: fid as u32,
                                        callee,
                                        is_tail: false,
                                        weight: w,
                                    });
                                    if returns {
                                        row.returning_callees.push(callee);
                                    }
                                } else {
                                    row.has_returning_unknown |= returns;
                                }
                            }
                            CallTarget::Ext(_) | CallTarget::Indirect(_) => {
                                row.has_returning_unknown |= returns;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Terminator::TailCall { target, .. } = &b.term {
                row.has_any_tail_call = true;
                match *target {
                    CallTarget::Direct(raw) => {
                        if let Some(callee) = resolve_canon(canon, raw)
                            && (callee as usize) < n
                        {
                            let callee_name =
                                fns[callee as usize].as_ref().map_or("", |cf| cf.name.as_str());
                            let callee_pgo =
                                (pgo_hot_ref[callee as usize], pgo_heat_ref[callee as usize]);
                            let w = edge_weight(
                                &f.name,
                                callee_name,
                                f.is_cold,
                                caller_pgo,
                                callee_pgo,
                                b.loop_depth,
                                active_prof,
                            );
                            row.outgoing.push(CallEdgeInfo {
                                caller: fid as u32,
                                callee,
                                is_tail: true,
                                weight: w,
                            });
                            if returns {
                                row.returning_callees.push(callee);
                            }
                        } else {
                            row.has_returning_unknown |= returns;
                        }
                    }
                    CallTarget::Ext(_) | CallTarget::Indirect(_) => {
                        row.has_returning_unknown |= returns;
                    }
                }
            }
        }
        row.returning_callees.sort_unstable();
        row.returning_callees.dedup();
        row
    };

    let mut rows: Vec<FnScanRow> = (0..n).map(|_| FnScanRow::default()).collect();
    if let Some(p) = pool
        && n >= 128
    {
        let rows_raw = crate::DisjointMut::new(&mut rows);
        p.for_each_claimed(n, 32, |fid| {
            let r = scan_one(fid);
            // SAFETY: each `fid` in `0..n` is claimed by at most one worker thread.
            unsafe { *rows_raw.get_mut(fid) = r };
        });
    } else {
        for (fid, slot) in rows.iter_mut().enumerate() {
            *slot = scan_one(fid);
        }
    }

    let mut outgoing = vec![Vec::new(); n];
    let mut incoming = vec![Vec::new(); n];
    let mut returning_callers: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut has_incoming_lpad = vec![false; n];
    let mut has_any_tail_call = vec![false; n];
    let mut has_returning_unknown = vec![false; n];
    let mut ssa_addr_taken = vec![false; n];
    let mut ret_shapes = vec![None; n];
    let mut has_inconsistent_ret = vec![false; n];

    for (fid, row) in rows.into_iter().enumerate() {
        has_any_tail_call[fid] = row.has_any_tail_call;
        has_returning_unknown[fid] = row.has_returning_unknown;
        ret_shapes[fid] = row.ret_shape;
        has_inconsistent_ret[fid] = row.has_inconsistent_ret;
        for r in row.addr_refs {
            if (r as usize) < n {
                ssa_addr_taken[r as usize] = true;
            }
        }
        for edge in &row.outgoing {
            incoming[edge.callee as usize].push(*edge);
        }
        for callee in row.returning_callees {
            returning_callers[callee as usize].push(fid as u32);
        }
        if row.has_outgoing_lpad
            && let Some(f) = fns[fid].as_ref()
        {
            for b in &f.blocks {
                for inst in &b.insts {
                    if let Inst::Call(ci) = inst
                        && ci.lpad.is_some()
                        && let CallTarget::Direct(raw) = ci.target
                        && let Some(callee) = resolve_canon(canon, raw)
                        && (callee as usize) < n
                    {
                        has_incoming_lpad[callee as usize] = true;
                    }
                }
            }
        }
        outgoing[fid] = row.outgoing;
    }

    let in_recursive_scc = compute_recursive_sccs(n, &outgoing);
    // Exact O(V + E) bottom-up IPRA clarity mirror of `ipra::Order`: a function is IPRA-clear
    // iff it has a lifted body, is non-recursive, has no returning unknown/Ext/Indirect/TLS call,
    // and transitively calls only IPRA-clear functions on returning paths!
    let mut is_ipra_clear = vec![false; n];
    let mut opaque_wl: Vec<usize> = Vec::new();
    for fid in 0..n {
        if fns[fid].is_some() && !has_returning_unknown[fid] && !in_recursive_scc[fid] {
            is_ipra_clear[fid] = true;
        } else {
            opaque_wl.push(fid);
        }
    }
    while let Some(bad) = opaque_wl.pop() {
        for &caller in &returning_callers[bad] {
            let ci = caller as usize;
            if is_ipra_clear[ci] {
                is_ipra_clear[ci] = false;
                opaque_wl.push(ci);
            }
        }
    }

    ModuleCallGraph {
        outgoing,
        incoming,
        has_incoming_lpad,
        has_any_tail_call,
        is_ipra_clear,
        in_recursive_scc,
        ssa_addr_taken,
        ret_shapes,
        has_inconsistent_ret,
        pgo_hot,
        pgo_heat,
    }
}

/// Returns `true` iff any caller invokes `fid` with an unwind landing pad (`ci.lpad.is_some()`).
///
/// Functions with ONLY internal outgoing cleanup `lpad`s (e.g. local `Vec`/`String`/`Box` drops)
/// are 100% sound to customize: entry `param_regs` are bound in `bb0` before any call, normal
/// `Terminator::Ret` uses `ret_regs` (never reached on unwind), and any catching `lpad` with
/// `can_ret[lp]` already forces `is_ipra_clear = false` -> standard `ret_regs` + no disjoint bank!
fn has_lpad_boundary(fid: usize, cg: &ModuleCallGraph) -> bool {
    cg.has_incoming_lpad[fid]
}

fn supports_trace_abi_types(
    f: &SsaFn,
    ret_shape: &[(AbiReg, Ty)],
    allow_fpr: bool,
) -> Result<(), TraceBoundaryExclusion> {
    // Wave 136: Unlock internal `has_sret` functions (`Result`/`Option`/`Vec`/struct returns)
    // whenever `params[0]` is the standard hidden `(Gpr(0), Ptr)` sret buffer (pinned to `Gpr(0)`
    // during register assignment so `I-02` `ctx_pin` and `sret` invariants stay 100% intact!).
    if f.has_sret && !matches!(f.params.first(), Some(&(AbiReg::Gpr(0), Ty::Ptr, _))) {
        return Err(TraceBoundaryExclusion::HasSretOrStackArgs);
    }
    let mut gpr_p = 0usize;
    let mut fpr_p = 0usize;
    for &(reg, ty, _) in &f.params {
        if matches!(ty, Ty::I128 | Ty::V128) {
            return Err(TraceBoundaryExclusion::MultiRegI128Abi);
        }
        match reg {
            AbiReg::Stack { .. } => return Err(TraceBoundaryExclusion::HasSretOrStackArgs),
            AbiReg::Gpr(_) | AbiReg::GprSext(_) => gpr_p += 1,
            AbiReg::Fpr(_) => {
                if !allow_fpr {
                    return Err(TraceBoundaryExclusion::HasSretOrStackArgs);
                }
                fpr_p += 1;
            }
        }
    }
    if gpr_p > 8 || fpr_p > 8 {
        return Err(TraceBoundaryExclusion::HasSretOrStackArgs);
    }
    let mut gpr_r = 0usize;
    let mut fpr_r = 0usize;
    for &(reg, ty) in ret_shape {
        if matches!(ty, Ty::I128 | Ty::V128) {
            return Err(TraceBoundaryExclusion::MultiRegI128Abi);
        }
        match reg {
            AbiReg::Stack { .. } => return Err(TraceBoundaryExclusion::HasSretOrStackArgs),
            AbiReg::Gpr(_) | AbiReg::GprSext(_) => gpr_r += 1,
            AbiReg::Fpr(_) => {
                if !allow_fpr {
                    return Err(TraceBoundaryExclusion::HasSretOrStackArgs);
                }
                fpr_r += 1;
            }
        }
    }
    if gpr_r > 4 || fpr_r > 4 {
        return Err(TraceBoundaryExclusion::HasSretOrStackArgs);
    }
    Ok(())
}

/// Returns `true` if `f` contains any construct that can cause ARM64 `isel.rs`, `isel_vec.rs`,
/// `regalloc.rs`, or `emit_a64.rs` to return `None` and fall back to `-O0` standard-ABI stencils.
///
/// Crucial for `#3951` soundness: if ANY lifted function `F` inlined a callee `G` in Stage 2 (so
/// `F`'s SSA no longer references `G`) and then falls back to `-O0` stencils in Stage 5,
/// `concorde-codegen` resurrects `F`'s dormant pre-opt `m.ops`, which still calls `G` using
/// standard AAPCS64 (`x0..x7`). Quarantining `m.ops` targets of every function where this returns
/// `true` prevents any native-vs-stencil ABI mismatch across resurrected pre-opt calls.
pub fn may_arm64_backend_bailout(f: &SsaFn) -> bool {
    if f.blocks.is_empty() {
        return true;
    }
    let total_slot_bytes: u64 = f.slots.iter().filter(|s| !s.dead).map(|s| s.size as u64).sum();
    if total_slot_bytes > (15 << 20) {
        return true;
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        for inst in &b.insts {
            match *inst {
                Inst::Param { reg, .. } if bi != 0 && !matches!(reg, AbiReg::Gpr(_)) => {
                    return true;
                }
                Inst::Const { ty: Ty::V128, .. } => return true,
                Inst::Const128 { dst, .. } if f.val_ty(dst) != Ty::I128 => return true,
                Inst::IntBin { ty, op, .. } => {
                    let bad_narrow_bitop =
                        matches!(op, IntBinOp::Ror | IntBinOp::MulHU | IntBinOp::MulHS)
                            && !matches!(ty, Ty::I32 | Ty::I64);
                    let bad_i128 = ty == Ty::I128
                        && !matches!(
                            op,
                            IntBinOp::Add
                                | IntBinOp::Sub
                                | IntBinOp::Mul
                                | IntBinOp::And
                                | IntBinOp::Or
                                | IntBinOp::Xor
                        );
                    if bad_narrow_bitop || bad_i128 {
                        return true;
                    }
                }
                Inst::IntBinImm { ty, op, .. } => {
                    let bad_narrow_bitop =
                        matches!(op, IntBinOp::Ror | IntBinOp::MulHU | IntBinOp::MulHS)
                            && !matches!(ty, Ty::I32 | Ty::I64);
                    // `isel.rs::select_i128_bin_imm` natively supports `Shl`/`LShr` on `I128`.
                    let bad_i128 = ty == Ty::I128 && !matches!(op, IntBinOp::Shl | IntBinOp::LShr);
                    if bad_narrow_bitop || bad_i128 {
                        return true;
                    }
                }
                Inst::IntUn { ty, op, .. } => {
                    if (ty == Ty::I128 && !matches!(op, IntUnOp::Neg | IntUnOp::Not))
                        || (matches!(op, IntUnOp::Clz | IntUnOp::Rbit)
                            && !matches!(ty, Ty::I32 | Ty::I64))
                    {
                        return true;
                    }
                }
                Inst::MAdd { ty, .. } if !(ty.is_float() || ty.is_scalar_gpr()) => {
                    return true;
                }
                Inst::ICmpImm { ty: Ty::I128, .. }
                | Inst::Select { ty: Ty::V128, .. }
                | Inst::IntToFlt { src_ty: Ty::I128, .. }
                | Inst::FltToInt { dst_ty: Ty::I128, .. } => return true,
                Inst::Bitcast { dst_ty, src, .. }
                    if matches!(dst_ty, Ty::I128 | Ty::V128)
                        || matches!(f.val_ty(src), Ty::I128 | Ty::V128) =>
                {
                    return true;
                }
                Inst::IntOvf { ty, .. } if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) => {
                    return true;
                }
                Inst::PtrIdx { scale, .. } | Inst::LoadIdx { scale, .. } if scale > 4 => {
                    return true;
                }
                Inst::Call(ref ci) => {
                    if ci.rets.iter().any(|&(r, _, _)| matches!(r, AbiReg::Stack { .. })) {
                        return true;
                    }
                }
                Inst::AtomicLoad { ty, .. }
                | Inst::AtomicStore { ty, .. }
                | Inst::AtomicCas { ty, .. } => {
                    if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr) {
                        return true;
                    }
                }
                Inst::AtomicRmw { ty, op, .. } => {
                    if op == AtomicRmwOp::Nand
                        || !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr)
                    {
                        return true;
                    }
                }
                Inst::VecBin { elem, op, .. } => {
                    if matches!(op, VecBinOp::MaddUbs | VecBinOp::MaddWd | VecBinOp::MulHiU)
                        || (op == VecBinOp::AvgU && (elem == VecElem::I64 || elem.is_float()))
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        match &b.term {
            Terminator::Ret(vals) => {
                if vals.iter().any(|&(r, _, _)| matches!(r, AbiReg::Stack { .. })) {
                    return true;
                }
            }
            Terminator::TailCall { args, .. } => {
                if args.iter().any(|&(r, _, _)| matches!(r, AbiReg::Stack { .. })) {
                    return true;
                }
            }
            Terminator::BrICmp { ty: Ty::I128, .. }
            | Terminator::BrICmpImm { ty: Ty::I128, .. }
            | Terminator::Switch { ty: Ty::I128, .. } => return true,
            _ => {}
        }
    }
    false
}

/// Conservative static guarantee that a callee `f` will compile natively via ARM64
/// `isel`/`regalloc`/`emit_a64` without falling back to `-O0` standard-ABI stencils (backed by
/// post-Stage-5 [`TraceAllocUndo`] fixed-point rollback for any rare late backend bailout).
///
/// Natively-supported internal `I128`/`V128` ops (already verified by `may_arm64_backend_bailout`)
/// are allowed in the body as long as `supports_trace_abi_types` rejects `I128`/`V128` on the
/// custom ABI boundary itself.
pub fn is_trace_native_safe(f: &SsaFn) -> bool {
    if f.blocks.is_empty() || f.blocks.len() > 1024 || f.val_ty.len() > 16384 || f.out_args > 1024 {
        return false;
    }
    if !f.blocks.iter().any(|b| matches!(b.term, Terminator::Ret(_))) {
        return false;
    }
    let total_slot_bytes: u64 = f.slots.iter().filter(|s| !s.dead).map(|s| s.size as u64).sum();
    if total_slot_bytes > 131072 {
        return false;
    }
    if may_arm64_backend_bailout(f) {
        return false;
    }
    for &(_, ty, _) in &f.params {
        if matches!(ty, Ty::I128 | Ty::V128) {
            return false;
        }
    }
    for b in &f.blocks {
        let last_ii = b.insts.len().saturating_sub(1);
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Inst::Call(ref ci) = *inst
                && ci.lpad.is_some()
                && ii != last_ii
            {
                return false;
            }
        }
    }
    true
}

/// Static native-safety gate for a **caller** invoking a customized callee (wider caps + allows
/// natively-supported `V128`/`I128` inside `hashbrown` SIMD / `rustc_middle` `u128` callers while
/// strictly enforcing `!may_arm64_backend_bailout` and no pre-existing mid-block `lpad`).
fn is_trace_caller_native_safe(f: &SsaFn) -> bool {
    if f.blocks.is_empty() || f.blocks.len() > 4096 || f.val_ty.len() > 65536 || f.out_args > 1024 {
        return false;
    }
    let total_slot_bytes: u64 = f.slots.iter().filter(|s| !s.dead).map(|s| s.size as u64).sum();
    if total_slot_bytes > 524_288 {
        return false;
    }
    if may_arm64_backend_bailout(f) {
        return false;
    }
    for b in &f.blocks {
        let last_ii = b.insts.len().saturating_sub(1);
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Inst::Call(ref ci) = *inst
                && ci.lpad.is_some()
                && ii != last_ii
            {
                return false;
            }
        }
    }
    true
}

fn verify_all_callers_match_signature(
    callee_fid: u32,
    callee_fn: &SsaFn,
    callee_ret_shape: &[(AbiReg, Ty)],
    fns: &[Option<SsaFn>],
    canon: &[u32],
    cg: &ModuleCallGraph,
) -> bool {
    for edge in &cg.incoming[callee_fid as usize] {
        let Some(caller) = fns[edge.caller as usize].as_ref() else {
            return false;
        };
        if !is_trace_caller_native_safe(caller) {
            return false;
        }
        for b in &caller.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Direct(raw) = ci.target
                    && resolve_canon(canon, raw) == Some(callee_fid)
                {
                    if ci.args.len() != callee_fn.params.len()
                        || ci.rets.len() != callee_ret_shape.len()
                    {
                        return false;
                    }
                    for (a, p) in ci.args.iter().zip(&callee_fn.params) {
                        if a.1 != p.1 || a.0 != p.0 {
                            return false;
                        }
                    }
                    for (r, cr) in ci.rets.iter().zip(callee_ret_shape) {
                        if r.1 != cr.1 || r.0 != cr.0 {
                            return false;
                        }
                    }
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(raw), args } = &b.term
                && resolve_canon(canon, *raw) == Some(callee_fid)
            {
                if args.len() != callee_fn.params.len() {
                    return false;
                }
                for (a, p) in args.iter().zip(&callee_fn.params) {
                    if a.1 != p.1 || a.0 != p.0 {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Depth-partitioned caller-saved GPR banks inside `x0..=x8` (9 verifier-safe caller-saved GPRs,
/// zero callee-save prologue/epilogue cost!).
///
/// - Depth 0 (external/root): typically holds inputs in `x0..=x3`.
/// - Depth 1 (direct internal callees): prefers `x4..=x8` (disjoint from `x0..=x3`!).
/// - Depth 2 (grandchildren): prefers `x7, x8, x6, x5, x4` (disjoint from depth 1's `x4..=x5`!).
/// - Depth 3+: cycles cleanly across upper banks before falling back to `x0..=x3`.
fn depth_preferred_gprs(depth: u32) -> &'static [u8] {
    match depth {
        1 => &[4, 5, 6, 7, 8, 3, 2, 1, 0],
        2 => &[7, 8, 6, 5, 4, 3, 2, 1, 0],
        _ => &[6, 7, 8, 4, 5, 3, 2, 1, 0],
    }
}

fn depth_bank_mask(depth: u32) -> u32 {
    match depth {
        1 => (1 << 4) | (1 << 5) | (1 << 6),
        2 => (1 << 7) | (1 << 8),
        _ => (1 << 6) | (1 << 7) | (1 << 8),
    }
}

fn depth_preferred_fprs(depth: u32) -> &'static [u8] {
    match depth {
        1 => &[4, 5, 6, 7, 3, 2, 1, 0],
        2 => &[6, 7, 2, 3, 4, 5, 1, 0],
        _ => &[2, 3, 6, 7, 4, 5, 1, 0],
    }
}

/// Interprocedural caller-affinity summary for one internal callee `callee_fid`:
/// - `param_votes[pi][r]` / `fpr_param_votes[pi][r]`: total PGO/loop-weighted votes for receiving
///   param `pi` in `Gpr(r)` / `Fpr(r)`.
/// - `ret_votes[ri][r]` / `fpr_ret_votes[ri][r]`: total PGO/loop-weighted votes for returning slot
///   `ri` in `Gpr(r)` / `Fpr(r)` when callers directly return or forward the callee's return value.
/// - `live_conflict_weight[r]` / `fpr_live_conflict_weight[r]`: total PGO/loop-weighted cost of
///   clobbering `Gpr(r)` / `Fpr(r)` across call sites where callers keep either a caller parameter
///   OR a prior sibling call's return value LIVE past the call!
struct CallerAffinity {
    param_votes: Vec<[u64; 9]>,
    ret_votes: Vec<[u64; 9]>,
    live_conflict_weight: [u64; 9],
    fpr_param_votes: Vec<[u64; 8]>,
    fpr_ret_votes: Vec<[u64; 8]>,
    fpr_live_conflict_weight: [u64; 8],
}

/// Computes exact intra-caller live-across-call parameter & sibling-call return GPR/FPR masks,
/// accumulated PGO-weighted pass-through votes, and caller return-forwarding votes for `callee_fid`.
fn analyze_caller_register_affinity(
    callee_fid: u32,
    callee_param_count: usize,
    callee_ret_count: usize,
    fns: &[Option<SsaFn>],
    canon: &[u32],
    cg: &ModuleCallGraph,
    planned: &FxMap<u32, CustomFnAbi>,
) -> CallerAffinity {
    let mut param_votes = vec![[0u64; 9]; callee_param_count];
    let mut ret_votes = vec![[0u64; 9]; callee_ret_count];
    let mut live_conflict_weight = [0u64; 9];
    let mut fpr_param_votes = vec![[0u64; 8]; callee_param_count];
    let mut fpr_ret_votes = vec![[0u64; 8]; callee_ret_count];
    let mut fpr_live_conflict_weight = [0u64; 8];

    // Deduplicate incoming callers while preserving the strongest edge weight per caller so a
    // caller with K sites targeting `callee_fid` is scanned once (never K^2).
    let mut caller_weights: FxMap<u32, u64> = FxMap::default();
    for edge in &cg.incoming[callee_fid as usize] {
        let entry = caller_weights.entry(edge.caller).or_insert(0);
        if edge.weight > *entry {
            *entry = edge.weight;
        }
    }
    let mut callers: Vec<(u32, u64)> = caller_weights.into_iter().collect();
    callers.sort_unstable_by_key(|&(c, _)| c);

    for (caller_fid, weight) in callers {
        let Some(caller) = fns[caller_fid as usize].as_ref() else { continue };
        let nb = caller.blocks.len();

        // Map caller's parameter `Val`s -> effective entry physical GPR/FPR (honoring any custom
        // ABI already assigned to `caller` in topological depth order).
        let mut val_to_gpr: FxMap<Val, u8> = FxMap::default();
        let mut val_to_fpr: FxMap<Val, u8> = FxMap::default();
        for (pi, &(orig_reg, _, pv)) in caller.params.iter().enumerate() {
            let eff_reg = planned
                .get(&caller_fid)
                .and_then(|ca| ca.param_regs.get(pi).copied())
                .unwrap_or(orig_reg);
            match eff_reg {
                AbiReg::Gpr(r) | AbiReg::GprSext(r) if r <= MAX_TRACE_GPR => {
                    val_to_gpr.insert(pv, r);
                }
                AbiReg::Fpr(r) if r <= MAX_TRACE_FPR => {
                    val_to_fpr.insert(pv, r);
                }
                _ => {}
            }
        }
        // Track up to 32 prior sibling call return `Val`s `(is_fpr, reg, def_bi, def_ii)` so
        // multi-call sequences (`let r1 = f1(a); let r2 = f2(b); r1 + r2`) partition into disjoint
        // return banks instead of clobbering `r1` and forcing callee-saved spills!
        let mut prior_defs: Vec<(bool, u8, usize, usize)> = Vec::new();
        let mut val_to_prior: FxMap<Val, u32> = FxMap::default();
        for (bi, b) in caller.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                match inst {
                    Inst::Copy { dst, src, .. } => {
                        if let Some(&r) = val_to_gpr.get(src) {
                            val_to_gpr.insert(*dst, r);
                        }
                        if let Some(&r) = val_to_fpr.get(src) {
                            val_to_fpr.insert(*dst, r);
                        }
                        if let Some(&idx) = val_to_prior.get(src) {
                            val_to_prior.insert(*dst, idx);
                        }
                    }
                    Inst::Call(ci)
                        if prior_defs.len() < 32
                            && !matches!(
                                ci.target,
                                CallTarget::Direct(raw)
                                    if resolve_canon(canon, raw) == Some(callee_fid)
                            ) =>
                    {
                        let prior_custom = match ci.target {
                            CallTarget::Direct(raw) => {
                                resolve_canon(canon, raw).and_then(|cf| planned.get(&cf))
                            }
                            _ => None,
                        };
                        for (ri, &(orig_reg, _, rval)) in ci.rets.iter().enumerate() {
                            if prior_defs.len() >= 32 {
                                break;
                            }
                            let eff_reg = prior_custom
                                .and_then(|ca| ca.ret_regs.get(ri).copied())
                                .unwrap_or(orig_reg);
                            let entry = match eff_reg {
                                AbiReg::Gpr(r) | AbiReg::GprSext(r) if r <= MAX_TRACE_GPR => {
                                    Some((false, r))
                                }
                                AbiReg::Fpr(r) if r <= MAX_TRACE_FPR => Some((true, r)),
                                _ => None,
                            };
                            if let Some((is_fpr, r)) = entry {
                                let idx = prior_defs.len() as u32;
                                prior_defs.push((is_fpr, r, bi, ii));
                                val_to_prior.insert(rval, idx);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Precompute per-block `(gpr_mask, fpr_mask, prior_mask)` use masks and outgoing Phi edge
        // uses for exact live-across-call liveness at every call site in O(1) bitmask ops.
        let mut blk_uses = vec![(0u16, 0u8, 0u32); nb];
        let mut phi_out_uses = vec![(0u16, 0u8, 0u32); nb];
        let mut any_uses = false;
        let has_tracked = !val_to_gpr.is_empty() || !val_to_fpr.is_empty() || !val_to_prior.is_empty();
        if has_tracked {
            for (bi, b) in caller.blocks.iter().enumerate() {
                let (mut gm, mut fm, mut pm) = (0u16, 0u8, 0u32);
                let mut mark_use = |v: Val| {
                    if let Some(&r) = val_to_gpr.get(&v) {
                        gm |= 1u16 << r;
                    }
                    if let Some(&r) = val_to_fpr.get(&v) {
                        fm |= 1u8 << r;
                    }
                    if let Some(&idx) = val_to_prior.get(&v) {
                        pm |= 1u32 << idx;
                    }
                };
                for inst in &b.insts {
                    inst.for_each_use(&mut mark_use);
                }
                b.term.for_each_use(&mut mark_use);
                blk_uses[bi] = (gm, fm, pm);
                if (gm | u16::from(fm)) != 0 || pm != 0 {
                    any_uses = true;
                }
                for phi in &b.phis {
                    for &(pred_bb, v) in &phi.args {
                        let pi = pred_bb.index();
                        if pi < nb {
                            if let Some(&r) = val_to_gpr.get(&v) {
                                phi_out_uses[pi].0 |= 1u16 << r;
                                any_uses = true;
                            }
                            if let Some(&r) = val_to_fpr.get(&v) {
                                phi_out_uses[pi].1 |= 1u8 << r;
                                any_uses = true;
                            }
                            if let Some(&idx) = val_to_prior.get(&v) {
                                phi_out_uses[pi].2 |= 1u32 << idx;
                                any_uses = true;
                            }
                        }
                    }
                }
            }
        }
        let mut succ_reach_cache: Vec<Option<(u16, u8, u32)>> = vec![None; nb];
        let mut ret_val_to_slot: FxMap<Val, usize> = FxMap::default();

        for (bi, b) in caller.blocks.iter().enumerate() {
            // Track the most recent prior call's return GPR/FPRs within block `b` (cleared on any
            // subsequent call so clobbered return regs never generate false pass-through votes).
            let mut fresh_call_gpr: FxMap<Val, u8> = FxMap::default();
            let mut fresh_call_fpr: FxMap<Val, u8> = FxMap::default();
            for (ii, inst) in b.insts.iter().enumerate() {
                if let Inst::Copy { dst, src, .. } = *inst {
                    if let Some(&r) = fresh_call_gpr.get(&src) {
                        fresh_call_gpr.insert(dst, r);
                    }
                    if let Some(&r) = fresh_call_fpr.get(&src) {
                        fresh_call_fpr.insert(dst, r);
                    }
                    continue;
                }
                let Inst::Call(ci) = inst else { continue };
                let is_target = matches!(
                    ci.target,
                    CallTarget::Direct(raw) if resolve_canon(canon, raw) == Some(callee_fid)
                );
                if is_target {
                    for (ai, &(arg_reg, _, aval)) in ci.args.iter().enumerate() {
                        if ai >= callee_param_count {
                            continue;
                        }
                        match arg_reg {
                            AbiReg::Gpr(_) | AbiReg::GprSext(_) => {
                                if let Some(&src_r) =
                                    val_to_gpr.get(&aval).or_else(|| fresh_call_gpr.get(&aval))
                                {
                                    param_votes[ai][src_r as usize] =
                                        param_votes[ai][src_r as usize].saturating_add(weight);
                                }
                            }
                            AbiReg::Fpr(_) => {
                                if let Some(&src_r) =
                                    val_to_fpr.get(&aval).or_else(|| fresh_call_fpr.get(&aval))
                                {
                                    fpr_param_votes[ai][src_r as usize] =
                                        fpr_param_votes[ai][src_r as usize].saturating_add(weight);
                                }
                            }
                            AbiReg::Stack { .. } => {}
                        }
                    }
                    for (ri, &(_, _, rval)) in ci.rets.iter().enumerate() {
                        if ri < callee_ret_count {
                            ret_val_to_slot.insert(rval, ri);
                        }
                    }

                    // Exact live-across-call caller param + sibling-call return mask at `(bi, ii)`.
                    if any_uses {
                        let (mut live_g, mut live_f, mut live_p) = phi_out_uses[bi];
                        let mut add_use = |v: Val| {
                            if let Some(&r) = val_to_gpr.get(&v) {
                                live_g |= 1u16 << r;
                            }
                            if let Some(&r) = val_to_fpr.get(&v) {
                                live_f |= 1u8 << r;
                            }
                            if let Some(&idx) = val_to_prior.get(&v) {
                                live_p |= 1u32 << idx;
                            }
                        };
                        for later in &b.insts[ii + 1..] {
                            later.for_each_use(&mut add_use);
                        }
                        b.term.for_each_use(&mut add_use);
                        let (sg, sf, sp) = if let Some(cached) = succ_reach_cache[bi] {
                            cached
                        } else if nb <= 256 {
                            let mut visited = vec![false; nb];
                            let mut stack = Vec::new();
                            let (mut gm, mut fm, mut pm) = (0u16, 0u8, 0u32);
                            b.for_each_succ(|s| {
                                let si = s.index();
                                if si < nb && !visited[si] {
                                    visited[si] = true;
                                    stack.push(si);
                                }
                            });
                            while let Some(u) = stack.pop() {
                                gm |= blk_uses[u].0 | phi_out_uses[u].0;
                                fm |= blk_uses[u].1 | phi_out_uses[u].1;
                                pm |= blk_uses[u].2 | phi_out_uses[u].2;
                                caller.blocks[u].for_each_succ(|s| {
                                    let si = s.index();
                                    if si < nb && !visited[si] {
                                        visited[si] = true;
                                        stack.push(si);
                                    }
                                });
                            }
                            succ_reach_cache[bi] = Some((gm, fm, pm));
                            (gm, fm, pm)
                        } else {
                            let (mut gm, mut fm, mut pm) = (0u16, 0u8, 0u32);
                            for (oj, &(ug, uf, up)) in blk_uses.iter().enumerate() {
                                if oj != bi {
                                    gm |= ug | phi_out_uses[oj].0;
                                    fm |= uf | phi_out_uses[oj].1;
                                    pm |= up | phi_out_uses[oj].2;
                                }
                            }
                            succ_reach_cache[bi] = Some((gm, fm, pm));
                            (gm, fm, pm)
                        };
                        live_g |= sg;
                        live_f |= sf;
                        live_p |= sp;
                        // Fold live prior-call sibling returns defined strictly before `(bi, ii)`
                        // (same block `def_ii < ii`, or dominating entry block `def_bi == 0`).
                        let mut rem_p = live_p;
                        while rem_p != 0 {
                            let idx = rem_p.trailing_zeros() as usize;
                            rem_p &= rem_p - 1;
                            let (is_fpr, r, def_bi, def_ii) = prior_defs[idx];
                            if (def_bi == bi && def_ii < ii) || (def_bi == 0 && bi != 0) {
                                if is_fpr {
                                    live_f |= 1u8 << r;
                                } else {
                                    live_g |= 1u16 << r;
                                }
                            }
                        }
                        for (r, slot) in live_conflict_weight.iter_mut().enumerate() {
                            if (live_g & (1u16 << r)) != 0 {
                                *slot = slot.saturating_add(weight);
                            }
                        }
                        for (r, slot) in fpr_live_conflict_weight.iter_mut().enumerate() {
                            if (live_f & (1u8 << r)) != 0 {
                                *slot = slot.saturating_add(weight);
                            }
                        }
                    }
                    fresh_call_gpr.clear();
                    fresh_call_fpr.clear();
                } else {
                    fresh_call_gpr.clear();
                    fresh_call_fpr.clear();
                    let prior_custom = match ci.target {
                        CallTarget::Direct(raw) => {
                            resolve_canon(canon, raw).and_then(|cf| planned.get(&cf))
                        }
                        _ => None,
                    };
                    for (ri, &(orig_reg, _, rval)) in ci.rets.iter().enumerate() {
                        let eff_reg = prior_custom
                            .and_then(|ca| ca.ret_regs.get(ri).copied())
                            .unwrap_or(orig_reg);
                        match eff_reg {
                            AbiReg::Gpr(r) | AbiReg::GprSext(r) if r <= MAX_TRACE_GPR => {
                                fresh_call_gpr.insert(rval, r);
                            }
                            AbiReg::Fpr(r) if r <= MAX_TRACE_FPR => {
                                fresh_call_fpr.insert(rval, r);
                            }
                            _ => {}
                        }
                    }
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(raw), args } = &b.term
                && resolve_canon(canon, *raw) == Some(callee_fid)
            {
                // Tail call: zero caller params live across the call, only record arg votes!
                for (ai, &(arg_reg, _, aval)) in args.iter().enumerate() {
                    if ai >= callee_param_count {
                        continue;
                    }
                    match arg_reg {
                        AbiReg::Gpr(_) | AbiReg::GprSext(_) => {
                            if let Some(&src_r) =
                                val_to_gpr.get(&aval).or_else(|| fresh_call_gpr.get(&aval))
                            {
                                param_votes[ai][src_r as usize] =
                                    param_votes[ai][src_r as usize].saturating_add(weight);
                            }
                        }
                        AbiReg::Fpr(_) => {
                            if let Some(&src_r) =
                                val_to_fpr.get(&aval).or_else(|| fresh_call_fpr.get(&aval))
                            {
                                fpr_param_votes[ai][src_r as usize] =
                                    fpr_param_votes[ai][src_r as usize].saturating_add(weight);
                            }
                        }
                        AbiReg::Stack { .. } => {}
                    }
                }
            }
        }

        // Propagate callee return `Val`s through `Copy` to detect direct caller return/call
        // forwarding (avoids redundant `mov x0, x4` / `fmov d0, d4` and preserves `bl leaf; ret`!).
        if !ret_val_to_slot.is_empty() && nb <= 256 {
            for b in &caller.blocks {
                for inst in &b.insts {
                    if let Inst::Copy { dst, src, .. } = *inst
                        && let Some(&ri) = ret_val_to_slot.get(&src)
                    {
                        ret_val_to_slot.insert(dst, ri);
                    }
                }
            }
            for b in &caller.blocks {
                for inst in &b.insts {
                    if let Inst::Call(ci) = inst
                        && !matches!(
                            ci.target,
                            CallTarget::Direct(raw) if resolve_canon(canon, raw) == Some(callee_fid)
                        )
                    {
                        for &(reg, _, aval) in &ci.args {
                            if let Some(&ri) = ret_val_to_slot.get(&aval) {
                                match reg {
                                    AbiReg::Gpr(r) | AbiReg::GprSext(r) if r <= MAX_TRACE_GPR => {
                                        ret_votes[ri][r as usize] =
                                            ret_votes[ri][r as usize].saturating_add(weight);
                                    }
                                    AbiReg::Fpr(r) if r <= MAX_TRACE_FPR => {
                                        fpr_ret_votes[ri][r as usize] =
                                            fpr_ret_votes[ri][r as usize].saturating_add(weight);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                match &b.term {
                    Terminator::Ret(vals) => {
                        for (k, &(orig_reg, _, rv)) in vals.iter().enumerate() {
                            if let Some(&ri) = ret_val_to_slot.get(&rv) {
                                let eff_reg = planned
                                    .get(&caller_fid)
                                    .and_then(|ca| ca.ret_regs.get(k).copied())
                                    .unwrap_or(orig_reg);
                                match eff_reg {
                                    AbiReg::Gpr(r) | AbiReg::GprSext(r) if r <= MAX_TRACE_GPR => {
                                        ret_votes[ri][r as usize] =
                                            ret_votes[ri][r as usize].saturating_add(weight);
                                    }
                                    AbiReg::Fpr(r) if r <= MAX_TRACE_FPR => {
                                        fpr_ret_votes[ri][r as usize] =
                                            fpr_ret_votes[ri][r as usize].saturating_add(weight);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    Terminator::TailCall { args, .. } => {
                        for &(reg, _, aval) in args {
                            if let Some(&ri) = ret_val_to_slot.get(&aval) {
                                match reg {
                                    AbiReg::Gpr(r) | AbiReg::GprSext(r) if r <= MAX_TRACE_GPR => {
                                        ret_votes[ri][r as usize] =
                                            ret_votes[ri][r as usize].saturating_add(weight);
                                    }
                                    AbiReg::Fpr(r) if r <= MAX_TRACE_FPR => {
                                        fpr_ret_votes[ri][r as usize] =
                                            fpr_ret_votes[ri][r as usize].saturating_add(weight);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    CallerAffinity {
        param_votes,
        ret_votes,
        live_conflict_weight,
        fpr_param_votes,
        fpr_ret_votes,
        fpr_live_conflict_weight,
    }
}

/// Downstream standard-ABI forwarding and self-return affinity for a candidate callee.
struct DownstreamAffinity {
    param_fwd: Vec<Option<u8>>,
    param_votes: Vec<[u64; 9]>,
    fpr_param_fwd: Vec<Option<u8>>,
    fpr_param_votes: Vec<[u64; 8]>,
    ret_pin: Vec<bool>,
    ret_from_param: Vec<Option<usize>>,
}

/// Computes downstream standard-ABI forwarding affinity and direct param-to-return passthroughs
/// for `callee` (`f`) on returning paths only (cold `!can_return` blocks never hijack hot-path
/// register affinity!):
/// - `param_votes[pi][r]` / `fpr_param_votes[pi][r]`: loop-weighted outgoing standard-ABI
///   forwarding cost for `param[pi]` into `Gpr(r)` / `Fpr(r)` (so multi-site or in-loop
///   downstream forwarding outweighs 1 caller move!).
/// - `param_fwd[pi]` / `fpr_param_fwd[pi]`: peak-voted outgoing standard-ABI GPR / FPR.
/// - `ret_pin[ri]`: `true` if return slot `ri` directly returns a non-cluster call's result.
/// - `ret_from_param[ri]`: `Some(pi)` if EVERY returning `Terminator::Ret` returns `param[pi]`
///   at slot `ri` (eliminating `mov x1, x2` in passthroughs like `raw_vec::layout_array`!).
fn analyze_downstream_abi_affinity(
    f: &SsaFn,
    ret_count: usize,
    canon: &[u32],
    eligible: &[bool],
    callee_incoming_weight: u64,
) -> DownstreamAffinity {
    let mut param_votes: Vec<[u64; 9]> = vec![[0u64; 9]; f.params.len()];
    let mut fpr_param_votes: Vec<[u64; 8]> = vec![[0u64; 8]; f.params.len()];
    let mut ret_pin: Vec<bool> = vec![false; ret_count];
    let mut ret_from_param: Vec<Option<usize>> = vec![None; ret_count];
    let mut ret_from_param_seen: Vec<bool> = vec![false; ret_count];
    let mut val_to_param: FxMap<Val, usize> = FxMap::default();
    for (pi, &(_, _, pv)) in f.params.iter().enumerate() {
        val_to_param.insert(pv, pi);
    }
    let can_ret = compute_can_return(f);
    let mut ext_ret_vals: FxMap<Val, AbiReg> = FxMap::default();
    let is_std_target = |target: &CallTarget| -> bool {
        match *target {
            CallTarget::Ext(_) | CallTarget::Indirect(_) => true,
            CallTarget::Direct(raw) => resolve_canon(canon, raw)
                .is_none_or(|c| !eligible.get(c as usize).copied().unwrap_or(false)),
        }
    };
    let base_w = callee_incoming_weight.max(1);
    for (bi, b) in f.blocks.iter().enumerate() {
        if !can_ret.get(bi).copied().unwrap_or(false) {
            continue;
        }
        let site_w = base_w.saturating_mul(10u64.saturating_pow(u32::from(b.loop_depth.min(3))));
        for inst in &b.insts {
            match inst {
                Inst::Copy { dst, src, .. } => {
                    if let Some(&pi) = val_to_param.get(src) {
                        val_to_param.insert(*dst, pi);
                    }
                    if let Some(&r) = ext_ret_vals.get(src) {
                        ext_ret_vals.insert(*dst, r);
                    }
                }
                Inst::Call(ci) if is_std_target(&ci.target) => {
                    for &(reg, _, aval) in &ci.args {
                        if let Some(&pi) = val_to_param.get(&aval) {
                            match reg {
                                AbiReg::Gpr(r) | AbiReg::GprSext(r) if r <= MAX_TRACE_GPR => {
                                    param_votes[pi][r as usize] =
                                        param_votes[pi][r as usize].saturating_add(site_w);
                                }
                                AbiReg::Fpr(r) if r <= MAX_TRACE_FPR => {
                                    fpr_param_votes[pi][r as usize] =
                                        fpr_param_votes[pi][r as usize].saturating_add(site_w);
                                }
                                _ => {}
                            }
                        }
                    }
                    for &(reg, _, rval) in &ci.rets {
                        ext_ret_vals.insert(rval, reg);
                    }
                }
                _ => {}
            }
        }
        match &b.term {
            Terminator::TailCall { target, args } if is_std_target(target) => {
                for &(reg, _, aval) in args {
                    if let Some(&pi) = val_to_param.get(&aval) {
                        match reg {
                            AbiReg::Gpr(r) | AbiReg::GprSext(r) if r <= MAX_TRACE_GPR => {
                                param_votes[pi][r as usize] =
                                    param_votes[pi][r as usize].saturating_add(site_w);
                            }
                            AbiReg::Fpr(r) if r <= MAX_TRACE_FPR => {
                                fpr_param_votes[pi][r as usize] =
                                    fpr_param_votes[pi][r as usize].saturating_add(site_w);
                            }
                            _ => {}
                        }
                    }
                }
            }
            Terminator::Ret(vals) => {
                for (ri, &(orig_reg, _, rv)) in vals.iter().enumerate() {
                    if ri < ret_count {
                        if ext_ret_vals.get(&rv) == Some(&orig_reg) {
                            ret_pin[ri] = true;
                        }
                        let p_src = val_to_param.get(&rv).copied();
                        if !ret_from_param_seen[ri] {
                            ret_from_param[ri] = p_src;
                            ret_from_param_seen[ri] = true;
                        } else if ret_from_param[ri] != p_src {
                            ret_from_param[ri] = None;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let param_fwd = param_votes
        .iter()
        .map(|votes| {
            (0..=MAX_TRACE_GPR)
                .filter(|&r| votes[r as usize] > 0)
                .max_by_key(|&r| (votes[r as usize], std::cmp::Reverse(r)))
        })
        .collect();
    let fpr_param_fwd = fpr_param_votes
        .iter()
        .map(|votes| {
            (0..=MAX_TRACE_FPR)
                .filter(|&r| votes[r as usize] > 0)
                .max_by_key(|&r| (votes[r as usize], std::cmp::Reverse(r)))
        })
        .collect();
    DownstreamAffinity {
        param_fwd,
        param_votes,
        fpr_param_fwd,
        fpr_param_votes,
        ret_pin,
        ret_from_param,
    }
}

/// Computes a complete **P2-3 Interprocedural Trace Allocation** plan across `fns`.
///
/// Guarantees:
/// - Exported, address-taken, recursive (SCC), `sret`/stack-arg, and unwind/landing-pad functions
///   strictly retain standard AAPCS64 ABI.
/// - Internal `nounwind` acyclic clusters receive caller-matched parameter registers and
///   depth-disjoint caller-saved register banks (`x0..=x14`, `v0..=v7`).
pub fn plan_trace_allocation(
    fns: &[Option<SsaFn>],
    canon: &[u32],
    exports: &[u32],
    addr_taken: &[u32],
    fn_attrs: Option<&[FnAttrs]>,
    profile: Option<&ProfileData>,
    cfg: &TraceAllocConfig,
) -> TraceAllocPlan {
    plan_trace_allocation_with_pool(None, fns, canon, exports, addr_taken, fn_attrs, profile, cfg)
}

/// Parallel whole-module planner for [`plan_trace_allocation`].
#[allow(clippy::too_many_arguments)]
pub fn plan_trace_allocation_with_pool(
    pool: Option<&Pool>,
    fns: &[Option<SsaFn>],
    canon: &[u32],
    exports: &[u32],
    addr_taken: &[u32],
    fn_attrs: Option<&[FnAttrs]>,
    profile: Option<&ProfileData>,
    cfg: &TraceAllocConfig,
) -> TraceAllocPlan {
    let mut plan = TraceAllocPlan::default();
    let n = fns.len();
    if n == 0 {
        return plan;
    }

    let cg = build_call_graph(fns, canon, profile, pool);
    let mut export_set: FxSet<u32> = exports.iter().copied().collect();
    for (fid, opt_f) in fns.iter().enumerate() {
        if opt_f.as_ref().is_some_and(|f| f.is_exported) {
            export_set.insert(fid as u32);
        }
    }
    let mut addr_taken_set: FxSet<u32> = addr_taken.iter().copied().collect();
    for (fid, &taken) in cg.ssa_addr_taken.iter().enumerate() {
        if taken {
            addr_taken_set.insert(fid as u32);
        }
    }
    let _ = fn_attrs;
    let mut eligible = vec![false; n];

    // 1. Classify every function for internal custom-ABI eligibility.
    for fid in 0..n {
        let fid_u32 = fid as u32;
        let Some(f) = fns[fid].as_ref() else {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::MissingBody);
            continue;
        };
        if f.is_cold {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::ColdFunction);
            continue;
        }
        if export_set.contains(&fid_u32) {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::Exported);
            continue;
        }
        if addr_taken_set.contains(&fid_u32) {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::AddressTaken);
            continue;
        }
        if cg.in_recursive_scc[fid] {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::RecursiveScc);
            continue;
        }
        if has_lpad_boundary(fid, &cg) {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::MayUnwindOrLandingPad);
            continue;
        }
        if cg.has_inconsistent_ret[fid] {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::InconsistentReturnShape);
            continue;
        }
        let ret_shape = cg.ret_shapes[fid].as_deref().unwrap_or(&[]);
        if let Err(reason) = supports_trace_abi_types(f, ret_shape, cfg.allow_fpr_custom_abi) {
            plan.excluded.insert(fid_u32, reason);
            continue;
        }
        if cg.incoming[fid].is_empty() {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::NoInternalCallers);
            continue;
        }
        if !is_trace_native_safe(f) {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::NotNativeIselSafe);
            continue;
        }
        if !verify_all_callers_match_signature(fid_u32, f, ret_shape, fns, canon, &cg) {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::CallerArityOrTypeMismatch);
            continue;
        }
        eligible[fid] = true;
    }

    // 2. Compute acyclic call depths for all eligible internal functions (`depth >= 1`).
    //    Non-eligible callers (roots) sit at `depth = 0`.
    let mut depth = vec![0u32; n];
    for _ in 0..n.min(cfg.max_cluster_depth + 4) {
        let mut changed = false;
        for fid in 0..n {
            if !eligible[fid] {
                continue;
            }
            let mut max_caller_d = 0u32;
            for edge in &cg.incoming[fid] {
                let cd = if eligible[edge.caller as usize] { depth[edge.caller as usize] } else { 0 };
                max_caller_d = max_caller_d.max(cd);
            }
            let next_d = (max_caller_d + 1).min(cfg.max_cluster_depth as u32);
            if next_d != depth[fid] {
                depth[fid] = next_d;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 3. Group eligible functions into hot connected call-graph clusters anchored by entry roots,
    //    expanding along the heaviest PGO/loop-weighted edges first!
    let mut visited = vec![false; n];
    let mut next_cluster_id = 0u32;
    let mut candidate_nodes: Vec<usize> = (0..n).filter(|&i| eligible[i]).collect();
    candidate_nodes.sort_by(|&a, &b| {
        let wa: u64 = cg.incoming[a]
            .iter()
            .map(|e| e.weight)
            .fold(0u64, u64::saturating_add)
            .saturating_add(cg.pgo_heat[a].saturating_mul(1_000));
        let wb: u64 = cg.incoming[b]
            .iter()
            .map(|e| e.weight)
            .fold(0u64, u64::saturating_add)
            .saturating_add(cg.pgo_heat[b].saturating_mul(1_000));
        wb.cmp(&wa).then(a.cmp(&b))
    });

    for start in candidate_nodes {
        if visited[start] {
            continue;
        }
        let start_w = cg.incoming[start]
            .iter()
            .map(|e| e.weight)
            .fold(0u64, u64::saturating_add);
        let mut queue: Vec<(u64, usize)> = vec![(start_w, start)];
        visited[start] = true;
        let mut members: Vec<u32> = Vec::new();
        let mut roots: FxSet<u32> = FxSet::default();
        let mut hot_score = 0u64;
        let mut edge_count = 0usize;

        while !queue.is_empty() && members.len() < cfg.max_cluster_size {
            // Best-first selection on the tiny frontier (`<= max_cluster_size`): heaviest PGO chain wins!
            let best_idx = queue
                .iter()
                .enumerate()
                .max_by_key(|&(_, &(w, u))| (w, std::cmp::Reverse(u)))
                .map_or(0, |(i, _)| i);
            let (_, u) = queue.swap_remove(best_idx);
            members.push(u as u32);
            for e in &cg.incoming[u] {
                edge_count += 1;
                hot_score = hot_score.saturating_add(e.weight);
                let c = e.caller as usize;
                if eligible[c] {
                    if !visited[c] && members.len() + queue.len() < cfg.max_cluster_size {
                        visited[c] = true;
                        queue.push((e.weight, c));
                    }
                } else {
                    roots.insert(e.caller);
                }
            }
            for e in &cg.outgoing[u] {
                let c = e.callee as usize;
                if eligible[c] && !visited[c] && members.len() + queue.len() < cfg.max_cluster_size
                {
                    visited[c] = true;
                    queue.push((e.weight, c));
                }
            }
        }

        if members.is_empty() || edge_count < cfg.min_cluster_edges {
            continue;
        }
        // Topological order by ascending depth, then descending incoming PGO/loop weight so
        // callers are finalized before callees AND the hottest sibling claims the primary bank
        // first while later siblings automatically partition around its live return registers!
        members.sort_by_key(|&fid| {
            let in_w = cg.incoming[fid as usize]
                .iter()
                .map(|e| e.weight)
                .fold(0u64, u64::saturating_add);
            (depth[fid as usize], std::cmp::Reverse(in_w), fid)
        });
        let mut root_fids: Vec<u32> = roots.into_iter().collect();
        root_fids.sort_unstable();
        let max_depth = members.iter().map(|&fid| depth[fid as usize]).max().unwrap_or(1);

        // 4. Assign custom call-edge ABIs to every cluster member in topological depth order.
        for &fid in &members {
            let f = fns[fid as usize].as_ref().unwrap();
            let d = depth[fid as usize];
            let ret_shape = cg.ret_shapes[fid as usize].as_deref().unwrap_or(&[]);

            let aff = analyze_caller_register_affinity(
                fid,
                f.params.len(),
                ret_shape.len(),
                fns,
                canon,
                &cg,
                &plan.custom_abis,
            );
            let callee_in_w = cg.incoming[fid as usize]
                .iter()
                .map(|e| e.weight)
                .fold(0u64, u64::saturating_add)
                .max(1);
            let mut downstream = analyze_downstream_abi_affinity(
                f,
                ret_shape.len(),
                canon,
                &eligible,
                callee_in_w,
            );
            // Exact IPRA-aligned bank gating: only true transitively IPRA-clear callees (including
            // panic-guarded leaves whose only `Ext` call sits in a `!can_return` cold trap block!)
            // benefit from depth-disjoint `x4..x8` banks; IPRA-opaque callees keep standard regs
            // except for zero-move caller pass-through args!
            let use_disjoint_bank =
                cfg.enable_depth_bank_partition && cg.is_ipra_clear[fid as usize];

            // Strict tail-call return constraint: if `fid` executes ANY `TailCall` (including
            // `CallTarget::Ext` like `_calloc` or `CallTarget::Indirect`!) OR has any incoming
            // `TailCall`, pin `ret_regs` to its original standard AAPCS64 return registers!
            let pin_standard_rets = cg.has_any_tail_call[fid as usize]
                || cg.incoming[fid as usize].iter().any(|e| e.is_tail)
                || !use_disjoint_bank;
            if pin_standard_rets {
                for (ri, &(orig_reg, _)) in ret_shape.iter().enumerate() {
                    if let Some(pi) = downstream.ret_from_param.get(ri).copied().flatten() {
                        match orig_reg {
                            AbiReg::Gpr(r) | AbiReg::GprSext(r) if r <= MAX_TRACE_GPR => {
                                downstream.param_votes[pi][r as usize] = downstream.param_votes[pi]
                                    [r as usize]
                                    .saturating_add(callee_in_w);
                                if downstream.param_fwd[pi].is_none() {
                                    downstream.param_fwd[pi] = Some(r);
                                }
                            }
                            AbiReg::Fpr(r) if r <= MAX_TRACE_FPR => {
                                downstream.fpr_param_votes[pi][r as usize] = downstream
                                    .fpr_param_votes[pi][r as usize]
                                    .saturating_add(callee_in_w);
                                if downstream.fpr_param_fwd[pi].is_none() {
                                    downstream.fpr_param_fwd[pi] = Some(r);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }

            let pref_gprs = if use_disjoint_bank {
                depth_preferred_gprs(d)
            } else {
                &[0, 1, 2, 3, 4, 5, 6, 7, 8]
            };
            let pref_fprs = if use_disjoint_bank {
                depth_preferred_fprs(d)
            } else {
                &[0, 1, 2, 3, 4, 5, 6, 7]
            };

            let mut used_param_gpr = 0u32;
            let mut used_param_fpr = 0u8;
            let mut param_regs = vec![AbiReg::Gpr(0); f.params.len()];
            let mut assigned = vec![false; f.params.len()];

            // Pin hidden `sret` buffer pointer (`params[0] == Gpr(0)`) so `I-02` `ctx_pin` and
            // sret return-slot invariants stay 100% intact while `params[1..]` get full custom ABI!
            if f.has_sret && !f.params.is_empty() {
                param_regs[0] = AbiReg::Gpr(0);
                used_param_gpr |= 1u32;
                assigned[0] = true;
            }

            // First pass: claim highest-voted caller-matched pass-through GPRs & FPRs (zero arg
            // shuffling!), unless multi-site or in-loop downstream forwarding outweighs it!
            if cfg.prefer_caller_passthrough {
                let mut porder: Vec<(u64, usize)> = (0..f.params.len())
                    .filter(|&pi| !assigned[pi])
                    .map(|pi| {
                        let peak = match f.params[pi].0 {
                            AbiReg::Fpr(_) => {
                                aff.fpr_param_votes[pi].iter().copied().max().unwrap_or(0)
                            }
                            _ => aff.param_votes[pi].iter().copied().max().unwrap_or(0),
                        };
                        (peak, pi)
                    })
                    .collect();
                porder.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                for (peak_w, pi) in porder {
                    if peak_w == 0 {
                        continue;
                    }
                    let (orig_reg, _, _) = f.params[pi];
                    match orig_reg {
                        AbiReg::Gpr(orig_r) | AbiReg::GprSext(orig_r) => {
                            let max_r = if matches!(orig_reg, AbiReg::GprSext(_)) {
                                MAX_TRACE_GPR_SEXT
                            } else {
                                MAX_TRACE_GPR
                            };
                            if let Some((src_r, src_w)) = (0..=max_r)
                                .filter(|&r| {
                                    aff.param_votes[pi][r as usize] > 0
                                        && (used_param_gpr & (1u32 << r)) == 0
                                })
                                .map(|r| (r, aff.param_votes[pi][r as usize]))
                                .max_by(|&(ra, wa), &(rb, wb)| {
                                    wa.cmp(&wb)
                                        .then_with(|| {
                                            aff.live_conflict_weight[rb as usize]
                                                .cmp(&aff.live_conflict_weight[ra as usize])
                                        })
                                        .then_with(|| rb.cmp(&ra))
                                })
                            {
                                let down_best = (0..=max_r)
                                    .filter(|&r| {
                                        downstream.param_votes[pi][r as usize] > 0
                                            && (used_param_gpr & (1u32 << r)) == 0
                                    })
                                    .map(|r| (r, downstream.param_votes[pi][r as usize]))
                                    .max_by_key(|&(r, w)| (w, std::cmp::Reverse(r)));
                                if let Some((down_r, down_w)) = down_best
                                    && down_r != src_r
                                    && down_w > src_w
                                {
                                    continue;
                                }
                                param_regs[pi] = match orig_reg {
                                    AbiReg::GprSext(_) => AbiReg::GprSext(src_r),
                                    _ => AbiReg::Gpr(src_r),
                                };
                                used_param_gpr |= 1u32 << src_r;
                                assigned[pi] = true;
                                if src_r != orig_r {
                                    plan.estimated_arg_moves_saved += 1;
                                }
                            }
                        }
                        AbiReg::Fpr(orig_f) => {
                            if let Some((src_f, src_w)) = (0..=MAX_TRACE_FPR)
                                .filter(|&r| {
                                    aff.fpr_param_votes[pi][r as usize] > 0
                                        && (used_param_fpr & (1u8 << r)) == 0
                                })
                                .map(|r| (r, aff.fpr_param_votes[pi][r as usize]))
                                .max_by(|&(ra, wa), &(rb, wb)| {
                                    wa.cmp(&wb)
                                        .then_with(|| {
                                            aff.fpr_live_conflict_weight[rb as usize]
                                                .cmp(&aff.fpr_live_conflict_weight[ra as usize])
                                        })
                                        .then_with(|| rb.cmp(&ra))
                                })
                            {
                                let down_best = (0..=MAX_TRACE_FPR)
                                    .filter(|&r| {
                                        downstream.fpr_param_votes[pi][r as usize] > 0
                                            && (used_param_fpr & (1u8 << r)) == 0
                                    })
                                    .map(|r| (r, downstream.fpr_param_votes[pi][r as usize]))
                                    .max_by_key(|&(r, w)| (w, std::cmp::Reverse(r)));
                                if let Some((down_f, down_w)) = down_best
                                    && down_f != src_f
                                    && down_w > src_w
                                {
                                    continue;
                                }
                                param_regs[pi] = AbiReg::Fpr(src_f);
                                used_param_fpr |= 1u8 << src_f;
                                assigned[pi] = true;
                                if src_f != orig_f {
                                    plan.estimated_arg_moves_saved += 1;
                                }
                            }
                        }
                        AbiReg::Stack { .. } => {}
                    }
                }
            }

            // Pass 1.5: honor downstream standard-ABI forwarding (e.g. `self` forwarded in `x0` /
            // `d0` to an external/outline call) so we never introduce extra moves inside `callee`!
            for (pi, &(orig_reg, _, _)) in f.params.iter().enumerate() {
                if assigned[pi] {
                    continue;
                }
                match orig_reg {
                    AbiReg::Gpr(_) | AbiReg::GprSext(_) => {
                        let max_r = if matches!(orig_reg, AbiReg::GprSext(_)) {
                            MAX_TRACE_GPR_SEXT
                        } else {
                            MAX_TRACE_GPR
                        };
                        if let Some(dst_r) = downstream.param_fwd[pi]
                            && dst_r <= max_r
                            && (used_param_gpr & (1u32 << dst_r)) == 0
                        {
                            param_regs[pi] = match orig_reg {
                                AbiReg::GprSext(_) => AbiReg::GprSext(dst_r),
                                _ => AbiReg::Gpr(dst_r),
                            };
                            used_param_gpr |= 1u32 << dst_r;
                            assigned[pi] = true;
                        }
                    }
                    AbiReg::Fpr(_) => {
                        if let Some(dst_f) = downstream.fpr_param_fwd[pi]
                            && dst_f <= MAX_TRACE_FPR
                            && (used_param_fpr & (1u8 << dst_f)) == 0
                        {
                            param_regs[pi] = AbiReg::Fpr(dst_f);
                            used_param_fpr |= 1u8 << dst_f;
                            assigned[pi] = true;
                        }
                    }
                    AbiReg::Stack { .. } => {}
                }
            }

            // Second pass: assign remaining non-passthrough params to depth-disjoint bank regs
            // minimizing PGO-weighted live conflict so IPRA keeps hot caller & sibling values
            // live without spills! Preserve `Gpr(0..=5)` `Ty::Ptr` slots (`I-02` context pinning).
            for (pi, &(orig_reg, pty, _)) in f.params.iter().enumerate() {
                if assigned[pi] {
                    continue;
                }
                match orig_reg {
                    AbiReg::Gpr(orig_r) | AbiReg::GprSext(orig_r) => {
                        let max_r = if matches!(orig_reg, AbiReg::GprSext(_)) {
                            MAX_TRACE_GPR_SEXT
                        } else {
                            MAX_TRACE_GPR
                        };
                        if !use_disjoint_bank
                            && orig_r <= max_r
                            && (used_param_gpr & (1u32 << orig_r)) == 0
                        {
                            param_regs[pi] = orig_reg;
                            used_param_gpr |= 1u32 << orig_r;
                            continue;
                        }
                        if matches!(orig_reg, AbiReg::Gpr(_))
                            && pty == Ty::Ptr
                            && orig_r <= 5
                            && (used_param_gpr & (1u32 << orig_r)) == 0
                            && (pi == 0 && orig_r == 0
                                || aff.live_conflict_weight[orig_r as usize] == 0)
                        {
                            param_regs[pi] = orig_reg;
                            used_param_gpr |= 1u32 << orig_r;
                            continue;
                        }
                        let pick = pref_gprs
                            .iter()
                            .enumerate()
                            .filter(|&(_, &r)| r <= max_r && (used_param_gpr & (1u32 << r)) == 0)
                            .min_by_key(|&(rank, &r)| (aff.live_conflict_weight[r as usize], rank))
                            .map_or(0, |(_, &r)| r);
                        param_regs[pi] = match orig_reg {
                            AbiReg::GprSext(_) => AbiReg::GprSext(pick),
                            _ => AbiReg::Gpr(pick),
                        };
                        used_param_gpr |= 1u32 << pick;
                        if aff.live_conflict_weight[pick as usize] == 0 {
                            plan.depth_partitioned_edges += 1;
                        }
                    }
                    AbiReg::Fpr(orig_f) => {
                        let pick = if !use_disjoint_bank
                            && orig_f <= MAX_TRACE_FPR
                            && (used_param_fpr & (1u8 << orig_f)) == 0
                        {
                            orig_f
                        } else {
                            pref_fprs
                                .iter()
                                .enumerate()
                                .filter(|&(_, &r)| (used_param_fpr & (1u8 << r)) == 0)
                                .min_by_key(|&(rank, &r)| {
                                    (aff.fpr_live_conflict_weight[r as usize], rank)
                                })
                                .map_or(0, |(_, &r)| r)
                        };
                        param_regs[pi] = AbiReg::Fpr(pick);
                        used_param_fpr |= 1u8 << pick;
                        if aff.fpr_live_conflict_weight[pick as usize] == 0 {
                            plan.depth_partitioned_edges += 1;
                        }
                    }
                    AbiReg::Stack { .. } => param_regs[pi] = orig_reg,
                }
            }

            // Assign custom return registers (GPR + FPR):
            // 1. Honor downstream return pins (`bl ext; ret -> b ext`).
            // 2. If callers directly return/forward the return value in `r` AND `r` has ZERO
            //    live-across-call conflict, return directly in `r`.
            // 3. If every `Ret` passes `param[pi]` straight through (`ret_from_param[ri]`), return
            //    in `param_regs[pi]` (eliminating internal `mov`/`fmov`!).
            // 4. Otherwise choose the depth-disjoint bank reg minimizing live conflict weight.
            let mut ret_regs = Vec::with_capacity(ret_shape.len());
            if pin_standard_rets {
                for &(orig_reg, _) in ret_shape {
                    ret_regs.push(orig_reg);
                }
            } else {
                let mut used_ret_gpr = 0u32;
                let mut used_ret_fpr = 0u8;
                for (ri, &(orig_reg, _)) in ret_shape.iter().enumerate() {
                    if downstream.ret_pin.get(ri).copied().unwrap_or(false) {
                        match orig_reg {
                            AbiReg::Gpr(g) | AbiReg::GprSext(g) if g <= MAX_TRACE_GPR => {
                                used_ret_gpr |= 1u32 << g;
                            }
                            AbiReg::Fpr(fp) if fp <= MAX_TRACE_FPR => {
                                used_ret_fpr |= 1u8 << fp;
                            }
                            _ => {}
                        }
                    }
                }
                for (ri, &(orig_reg, _)) in ret_shape.iter().enumerate() {
                    if downstream.ret_pin.get(ri).copied().unwrap_or(false) {
                        ret_regs.push(orig_reg);
                        continue;
                    }
                    match orig_reg {
                        AbiReg::Gpr(_) | AbiReg::GprSext(_) => {
                            let max_r = if matches!(orig_reg, AbiReg::GprSext(_)) {
                                MAX_TRACE_GPR_SEXT
                            } else {
                                MAX_TRACE_GPR
                            };
                            let fwd_pick = (0..=max_r)
                                .filter(|&r| {
                                    aff.ret_votes[ri][r as usize] > 0
                                        && aff.live_conflict_weight[r as usize] == 0
                                        && (used_ret_gpr & (1u32 << r)) == 0
                                })
                                .max_by_key(|&r| (aff.ret_votes[ri][r as usize], std::cmp::Reverse(r)));
                            let self_ret_pick = downstream
                                .ret_from_param
                                .get(ri)
                                .copied()
                                .flatten()
                                .and_then(|pi| match param_regs.get(pi).copied() {
                                    Some(AbiReg::Gpr(pr) | AbiReg::GprSext(pr))
                                        if pr <= max_r
                                            && aff.live_conflict_weight[pr as usize] == 0
                                            && (used_ret_gpr & (1u32 << pr)) == 0 =>
                                    {
                                        Some(pr)
                                    }
                                    _ => None,
                                });
                            let pick = fwd_pick.or(self_ret_pick).unwrap_or_else(|| {
                                pref_gprs
                                    .iter()
                                    .enumerate()
                                    .filter(|&(_, &r)| {
                                        r <= max_r && (used_ret_gpr & (1u32 << r)) == 0
                                    })
                                    .min_by_key(|&(rank, &r)| {
                                        (aff.live_conflict_weight[r as usize], rank)
                                    })
                                    .map_or(0, |(_, &r)| r)
                            });
                            ret_regs.push(match orig_reg {
                                AbiReg::GprSext(_) => AbiReg::GprSext(pick),
                                _ => AbiReg::Gpr(pick),
                            });
                            used_ret_gpr |= 1u32 << pick;
                        }
                        AbiReg::Fpr(_) => {
                            let fwd_pick = (0..=MAX_TRACE_FPR)
                                .filter(|&r| {
                                    aff.fpr_ret_votes[ri][r as usize] > 0
                                        && aff.fpr_live_conflict_weight[r as usize] == 0
                                        && (used_ret_fpr & (1u8 << r)) == 0
                                })
                                .max_by_key(|&r| {
                                    (aff.fpr_ret_votes[ri][r as usize], std::cmp::Reverse(r))
                                });
                            let self_ret_pick = downstream
                                .ret_from_param
                                .get(ri)
                                .copied()
                                .flatten()
                                .and_then(|pi| match param_regs.get(pi).copied() {
                                    Some(AbiReg::Fpr(pf))
                                        if pf <= MAX_TRACE_FPR
                                            && aff.fpr_live_conflict_weight[pf as usize] == 0
                                            && (used_ret_fpr & (1u8 << pf)) == 0 =>
                                    {
                                        Some(pf)
                                    }
                                    _ => None,
                                });
                            let pick = fwd_pick.or(self_ret_pick).unwrap_or_else(|| {
                                pref_fprs
                                    .iter()
                                    .enumerate()
                                    .filter(|&(_, &r)| (used_ret_fpr & (1u8 << r)) == 0)
                                    .min_by_key(|&(rank, &r)| {
                                        (aff.fpr_live_conflict_weight[r as usize], rank)
                                    })
                                    .map_or(0, |(_, &r)| r)
                            });
                            ret_regs.push(AbiReg::Fpr(pick));
                            used_ret_fpr |= 1u8 << pick;
                        }
                        AbiReg::Stack { .. } => ret_regs.push(orig_reg),
                    }
                }
            }

            let changed_param =
                f.params.iter().zip(&param_regs).any(|(&(orig_r, _, _), &new_r)| orig_r != new_r);
            let changed_ret =
                ret_shape.iter().zip(&ret_regs).any(|(&(orig_r, _), &new_r)| orig_r != new_r);
            if changed_param || changed_ret {
                if cg.pgo_hot[fid as usize]
                    || cg.incoming[fid as usize].iter().any(|e| e.weight >= 100_000)
                {
                    plan.pgo_hot_funcs_customized += 1;
                }
                plan.custom_abis.insert(
                    fid,
                    CustomFnAbi {
                        fid,
                        depth: d,
                        param_regs,
                        ret_regs,
                        bank_gpr_mask: depth_bank_mask(d),
                        bank_fpr_mask: if d == 1 { 0xF0 } else { 0xCF },
                    },
                );
            }
        }

        let mut active_members: Vec<u32> =
            members.into_iter().filter(|m| plan.custom_abis.contains_key(m)).collect();
        if !active_members.is_empty() {
            active_members.sort_by_key(|&fid| (depth[fid as usize], fid));
            plan.clusters.push(TraceCluster {
                cluster_id: next_cluster_id,
                root_fids,
                members: active_members,
                hot_score,
                max_depth,
            });
            next_cluster_id += 1;
        }
    }

    let mut caller_set: FxSet<u32> = FxSet::default();
    for &callee in plan.custom_abis.keys() {
        for edge in &cg.incoming[callee as usize] {
            caller_set.insert(edge.caller);
        }
    }
    let mut affected: Vec<u32> = caller_set.into_iter().collect();
    affected.sort_unstable();
    plan.affected_callers = affected;

    plan
}

/// Exhaustively verifies a [`TraceAllocPlan`] BEFORE mutating any [`SsaFn`].
pub fn verify_trace_allocation_plan(
    fns: &[Option<SsaFn>],
    canon: &[u32],
    exports: &[u32],
    addr_taken: &[u32],
    plan: &TraceAllocPlan,
) -> Result<(), TraceVerifyError> {
    let export_set: FxSet<u32> = exports.iter().copied().collect();
    let addr_set: FxSet<u32> = addr_taken.iter().copied().collect();

    for (&fid, cabi) in &plan.custom_abis {
        if export_set.contains(&fid)
            || fns.get(fid as usize).and_then(|o| o.as_ref()).is_some_and(|f| f.is_exported)
        {
            return Err(TraceVerifyError::ExportedFnCustomized(fid));
        }
        if addr_set.contains(&fid) {
            return Err(TraceVerifyError::AddressTakenFnCustomized(fid));
        }
        let Some(f) = fns.get(fid as usize).and_then(|o| o.as_ref()) else {
            return Err(TraceVerifyError::ParamArityMismatch {
                fid,
                expected: cabi.param_regs.len(),
                actual: 0,
            });
        };
        if cabi.param_regs.len() != f.params.len() {
            return Err(TraceVerifyError::ParamArityMismatch {
                fid,
                expected: f.params.len(),
                actual: cabi.param_regs.len(),
            });
        }
        let mut seen_p_gpr = 0u32;
        let mut seen_p_fpr = 0u8;
        for &r in &cabi.param_regs {
            match r {
                AbiReg::Gpr(g) | AbiReg::GprSext(g) => {
                    if g > MAX_TRACE_GPR {
                        return Err(TraceVerifyError::RegisterOutOfRange { fid, reg: r });
                    }
                    if (seen_p_gpr & (1u32 << g)) != 0 {
                        return Err(TraceVerifyError::DuplicateParamRegister { fid, reg: r });
                    }
                    seen_p_gpr |= 1u32 << g;
                }
                AbiReg::Fpr(fp) => {
                    if fp > MAX_TRACE_FPR {
                        return Err(TraceVerifyError::RegisterOutOfRange { fid, reg: r });
                    }
                    if (seen_p_fpr & (1u8 << fp)) != 0 {
                        return Err(TraceVerifyError::DuplicateParamRegister { fid, reg: r });
                    }
                    seen_p_fpr |= 1u8 << fp;
                }
                AbiReg::Stack { .. } => {
                    return Err(TraceVerifyError::RegisterOutOfRange { fid, reg: r });
                }
            }
        }
        let mut seen_r_gpr = 0u32;
        let mut seen_r_fpr = 0u8;
        for &r in &cabi.ret_regs {
            match r {
                AbiReg::Gpr(g) | AbiReg::GprSext(g) => {
                    if g > MAX_TRACE_GPR {
                        return Err(TraceVerifyError::RegisterOutOfRange { fid, reg: r });
                    }
                    if (seen_r_gpr & (1u32 << g)) != 0 {
                        return Err(TraceVerifyError::DuplicateRetRegister { fid, reg: r });
                    }
                    seen_r_gpr |= 1u32 << g;
                }
                AbiReg::Fpr(fp) => {
                    if fp > MAX_TRACE_FPR {
                        return Err(TraceVerifyError::RegisterOutOfRange { fid, reg: r });
                    }
                    if (seen_r_fpr & (1u8 << fp)) != 0 {
                        return Err(TraceVerifyError::DuplicateRetRegister { fid, reg: r });
                    }
                    seen_r_fpr |= 1u8 << fp;
                }
                AbiReg::Stack { .. } => {
                    return Err(TraceVerifyError::RegisterOutOfRange { fid, reg: r });
                }
            }
        }
    }

    // Verify no call site targeting a customized callee carries an unwind landing pad.
    // Check only `plan.affected_callers` (~2k fns vs 216k) when populated; fall back to full scan
    // for synthetic plans built without `affected_callers`.
    let check_caller = |caller_id: usize| -> Result<(), TraceVerifyError> {
        let Some(f) = fns.get(caller_id).and_then(|o| o.as_ref()) else {
            return Ok(());
        };
        for (bi, b) in f.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Direct(raw) = ci.target
                    && let Some(callee) = resolve_canon(canon, raw)
                    && plan.custom_abis.contains_key(&callee)
                    && ci.lpad.is_some()
                {
                    return Err(TraceVerifyError::UnwindEdgeCustomized {
                        caller: caller_id as u32,
                        callee,
                        bb: BlockId(bi as u32),
                        inst: ii,
                    });
                }
            }
        }
        Ok(())
    };
    if !plan.affected_callers.is_empty() {
        for &caller_id in &plan.affected_callers {
            check_caller(caller_id as usize)?;
        }
    } else {
        for caller_id in 0..fns.len() {
            check_caller(caller_id)?;
        }
    }

    Ok(())
}

/// Applies a verified [`TraceAllocPlan`] across all functions in `fns`, rewriting internal callee
/// `params`/`Param`/`Ret` AND every matching `Call`/`TailCall` edge across the module.
pub fn apply_trace_allocation(
    fns: &mut [Option<SsaFn>],
    canon: &[u32],
    plan: &TraceAllocPlan,
) -> TraceAllocStats {
    let mut stats = TraceAllocStats {
        clusters_selected: plan.clusters.len(),
        funcs_customized: plan.custom_abis.len(),
        arg_moves_eliminated_est: plan.estimated_arg_moves_saved,
        pgo_hot_funcs_customized: plan.pgo_hot_funcs_customized,
        ..TraceAllocStats::default()
    };
    if plan.custom_abis.is_empty() {
        return stats;
    }

    // 1. Rewrite callee entry `params`, entry-block `Inst::Param`, and `Terminator::Ret`.
    for (&fid, cabi) in &plan.custom_abis {
        let Some(f) = fns.get_mut(fid as usize).and_then(|o| o.as_mut()) else { continue };
        let mut param_val_to_reg: FxMap<Val, AbiReg> = FxMap::default();
        for (pi, p) in f.params.iter_mut().enumerate() {
            let new_r = cabi.param_regs[pi];
            p.0 = new_r;
            param_val_to_reg.insert(p.2, new_r);
        }
        if let Some(entry) = f.blocks.get_mut(BlockId::ENTRY.index()) {
            for inst in &mut entry.insts {
                if let Inst::Param { dst, reg, .. } = inst
                    && let Some(&new_r) = param_val_to_reg.get(dst)
                {
                    *reg = new_r;
                }
            }
        }
        for b in &mut f.blocks {
            if let Terminator::Ret(vals) = &mut b.term {
                for (ri, r) in vals.iter_mut().enumerate() {
                    if let Some(&new_r) = cabi.ret_regs.get(ri) {
                        r.0 = new_r;
                    }
                }
            }
        }
        let uses_upper_bank = cabi.param_regs.iter().chain(&cabi.ret_regs).any(|r| {
            matches!(*r, AbiReg::Gpr(g) | AbiReg::GprSext(g) if g >= 4)
        });
        if uses_upper_bank {
            stats.depth_disjoint_callees += 1;
        }
    }

    // 2. Rewrite ONLY callers known to invoke a customized callee (O(cluster), zero scan overhead
    //    on non-cluster functions in 236k-fn modules!).
    let rewrite_caller = |f: &mut SsaFn, stats: &mut TraceAllocStats| {
        for b in &mut f.blocks {
            for inst in &mut b.insts {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Direct(raw) = ci.target
                    && let Some(callee) = resolve_canon(canon, raw)
                    && let Some(cabi) = plan.custom_abis.get(&callee)
                {
                    for (ai, a) in ci.args.iter_mut().enumerate() {
                        a.0 = cabi.param_regs[ai];
                    }
                    for (ri, r) in ci.rets.iter_mut().enumerate() {
                        r.0 = cabi.ret_regs[ri];
                    }
                    stats.calls_rewritten += 1;
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(raw), args } = &mut b.term
                && let Some(callee) = resolve_canon(canon, *raw)
                && let Some(cabi) = plan.custom_abis.get(&callee)
            {
                for (ai, a) in args.iter_mut().enumerate() {
                    a.0 = cabi.param_regs[ai];
                }
                stats.tail_calls_rewritten += 1;
            }
        }
    };
    if !plan.affected_callers.is_empty() {
        for &caller_fid in &plan.affected_callers {
            if let Some(f) = fns.get_mut(caller_fid as usize).and_then(|o| o.as_mut()) {
                rewrite_caller(f, &mut stats);
            }
        }
    } else {
        for opt_f in fns.iter_mut() {
            if let Some(f) = opt_f.as_mut() {
                rewrite_caller(f, &mut stats);
            }
        }
    }

    stats
}

/// Compact rollback journal returned by [`run_trace_allocation_module_tracked`] so Stage 5 can
/// enforce a 100% sound `trace_alloc × Stencil-Fallback` fixed point (matching `I-02` `ctx_pin`!).
///
/// If ANY lifted function `F` fails native ARM64 `compile_one` (`fns[F].is_some() &&
/// native[F].is_none()`), `concorde-codegen` resurrects `F`'s dormant pre-opt `m.ops`. Calling
/// [`TraceAllocUndo::revert_for_stencil_fallbacks`] reverts every customized callee `G` referenced
/// by `F` (in either `m.ops` or SSA) — plus all callers of `G` — back to standard AAPCS64 and
/// returns the exact set of dirty function IDs to recompile.
#[derive(Clone, Debug, Default)]
pub struct TraceAllocUndo {
    /// Original pre-rewrite `(param_regs, ret_regs)` for each still-customized callee `fid`.
    orig_abis: FxMap<u32, (Vec<AbiReg>, Vec<AbiReg>)>,
    /// Sorted deduplicated caller `fid`s for each still-customized callee `fid`.
    callee_callers: FxMap<u32, Vec<u32>>,
    /// Exact set of functions (customized callees + their rewritten callers) whose `SsaFn` must
    /// remain retained through Stage 5 in case `revert_for_stencil_fallbacks` needs to revert them.
    retained: FxSet<u32>,
    /// Canonical ICF map captured at Stage-5 `trace_alloc` time.
    canon: Vec<u32>,
}

impl TraceAllocUndo {
    /// Returns `true` iff at least one function currently holds a customized `trace_alloc` ABI.
    #[inline]
    pub fn is_active(&self) -> bool {
        !self.orig_abis.is_empty()
    }

    /// Returns `true` iff `fid` is a customized callee or a rewritten caller of one, so Stage 5
    /// `stream_release` should retain `fns[fid]` until post-Stage-5 fallback repair completes.
    /// All other `~99.3%` of functions can be freed immediately after native emission!
    #[inline]
    pub fn needs_retained(&self, fid: usize) -> bool {
        u32::try_from(fid).is_ok_and(|id| self.retained.contains(&id))
    }

    /// Reverts any customized callee that either fell back to `-O0` stencils itself OR is called
    /// (in dormant pre-opt `m.ops` OR in SSA `fns[fid]`) by ANY stencil-fallback function
    /// (`fns[fid].is_some() && native[fid].is_none()`).
    ///
    /// Returns the sorted deduplicated list of mutated function IDs (reverted callees + their
    /// native callers) whose machine code must be recompiled. Returns empty when no conflict exists.
    pub fn revert_for_stencil_fallbacks(
        &mut self,
        fns: &mut [Option<SsaFn>],
        m: &ModuleBuf,
        fn_ranges: &[(u32, u32)],
        native: &[Option<NativeFn>],
    ) -> Vec<usize> {
        if self.orig_abis.is_empty() {
            return Vec::new();
        }
        let canon = self.canon.as_slice();
        let n_funcs = fns.len();
        let ops = m.ops.as_slice();
        let ops_len = m.n_ops.min(ops.len());
        let ffo = m.func_first_op.as_slice();
        let mut poisoned: FxSet<u32> = FxSet::default();
        for fid in 0..n_funcs {
            let Some(f) = fns[fid].as_ref() else { continue };
            if native.get(fid).is_some_and(Option::is_some) {
                continue;
            }
            poisoned.insert(fid as u32);
            if let Some(c) = resolve_canon(canon, fid as u32) {
                poisoned.insert(c);
            }
            collect_stencil_call_targets(ops, ops_len, ffo, fn_ranges, canon, fid, n_funcs, |t| {
                poisoned.insert(t);
            });
            for b in &f.blocks {
                for inst in &b.insts {
                    match *inst {
                        Inst::Call(ref ci) => {
                            if let CallTarget::Direct(raw) = ci.target
                                && (raw as usize) < n_funcs
                            {
                                poisoned.insert(raw);
                                if let Some(c) = resolve_canon(canon, raw) {
                                    poisoned.insert(c);
                                }
                            }
                        }
                        Inst::GlobalAddr { kind: GlobalKind::Func(raw), .. }
                            if (raw as usize) < n_funcs =>
                        {
                            poisoned.insert(raw);
                            if let Some(c) = resolve_canon(canon, raw) {
                                poisoned.insert(c);
                            }
                        }
                        _ => {}
                    }
                }
                if let Terminator::TailCall { target: CallTarget::Direct(raw), .. } = b.term
                    && (raw as usize) < n_funcs
                {
                    poisoned.insert(raw);
                    if let Some(c) = resolve_canon(canon, raw) {
                        poisoned.insert(c);
                    }
                }
            }
        }

        let mut to_revert: Vec<u32> =
            self.orig_abis.keys().copied().filter(|fid| poisoned.contains(fid)).collect();
        if to_revert.is_empty() {
            return Vec::new();
        }
        to_revert.sort_unstable();

        let mut dirty: Vec<usize> = Vec::new();
        let mut reverted_map: FxMap<u32, (Vec<AbiReg>, Vec<AbiReg>)> = FxMap::default();
        let mut caller_set: FxSet<u32> = FxSet::default();
        for &callee in &to_revert {
            let Some((orig_params, orig_rets)) = self.orig_abis.remove(&callee) else { continue };
            if let Some(f) = fns.get_mut(callee as usize).and_then(|o| o.as_mut()) {
                let mut param_val_to_reg: FxMap<Val, AbiReg> = FxMap::default();
                for (pi, p) in f.params.iter_mut().enumerate() {
                    if let Some(&old_r) = orig_params.get(pi) {
                        p.0 = old_r;
                        param_val_to_reg.insert(p.2, old_r);
                    }
                }
                if let Some(entry) = f.blocks.get_mut(BlockId::ENTRY.index()) {
                    for inst in &mut entry.insts {
                        if let Inst::Param { dst, reg, .. } = inst
                            && let Some(&old_r) = param_val_to_reg.get(dst)
                        {
                            *reg = old_r;
                        }
                    }
                }
                for b in &mut f.blocks {
                    if let Terminator::Ret(vals) = &mut b.term {
                        for (ri, r) in vals.iter_mut().enumerate() {
                            if let Some(&old_r) = orig_rets.get(ri) {
                                r.0 = old_r;
                            }
                        }
                    }
                }
                dirty.push(callee as usize);
            }
            if let Some(callers) = self.callee_callers.remove(&callee) {
                for c in callers {
                    caller_set.insert(c);
                }
            }
            reverted_map.insert(callee, (orig_params, orig_rets));
        }

        for &caller_fid in &caller_set {
            let Some(f) = fns.get_mut(caller_fid as usize).and_then(|o| o.as_mut()) else {
                continue;
            };
            let mut touched = false;
            for b in &mut f.blocks {
                for inst in &mut b.insts {
                    if let Inst::Call(ci) = inst
                        && let CallTarget::Direct(raw) = ci.target
                        && let Some(callee) = resolve_canon(canon, raw)
                        && let Some((orig_params, orig_rets)) = reverted_map.get(&callee)
                    {
                        for (ai, a) in ci.args.iter_mut().enumerate() {
                            if let Some(&old_r) = orig_params.get(ai) {
                                a.0 = old_r;
                            }
                        }
                        for (ri, r) in ci.rets.iter_mut().enumerate() {
                            if let Some(&old_r) = orig_rets.get(ri) {
                                r.0 = old_r;
                            }
                        }
                        touched = true;
                    }
                }
                if let Terminator::TailCall { target: CallTarget::Direct(raw), args } = &mut b.term
                    && let Some(callee) = resolve_canon(canon, *raw)
                    && let Some((orig_params, _)) = reverted_map.get(&callee)
                {
                    for (ai, a) in args.iter_mut().enumerate() {
                        if let Some(&old_r) = orig_params.get(ai) {
                            a.0 = old_r;
                        }
                    }
                    touched = true;
                }
            }
            if touched {
                dirty.push(caller_fid as usize);
            }
        }

        dirty.sort_unstable();
        dirty.dedup();
        if std::env::var_os("CONCORDE_TRACE_ALLOC_STATS").is_some() {
            eprintln!(
                "[trace-alloc-repair] reverted_callees={} dirty_fns={}",
                to_revert.len(),
                dirty.len(),
            );
        }
        dirty
    }
}

/// Scans `fid`'s pre-opt stencil op range in `ops` (falling back through `canon[fid]` and
/// `ffo[fid]` if `fn_ranges[fid]` is empty) and invokes `visit` on every direct call, tail-call,
/// or function-address target (and its canonical representative).
#[allow(clippy::too_many_arguments)]
fn collect_stencil_call_targets(
    ops: &[Op],
    ops_len: usize,
    ffo: &[u32],
    fn_ranges: &[(u32, u32)],
    canon: &[u32],
    fid: usize,
    n_funcs: usize,
    mut visit: impl FnMut(u32),
) {
    let range = if let Some(&(st, en)) = fn_ranges.get(fid)
        && en > st
        && (en as usize) <= ops_len
    {
        Some((st as usize, en as usize))
    } else if let Some(&c) = canon.get(fid)
        && c as usize != fid
        && let Some(&(st, en)) = fn_ranges.get(c as usize)
        && en > st
        && (en as usize) <= ops_len
    {
        Some((st as usize, en as usize))
    } else if let Some(&st_u32) = ffo.get(fid) {
        let st = st_u32 as usize;
        if st < ops_len && ops[st].code == OP_PROLOGUE {
            let mut en = st + 1;
            while en < ops_len && ops[en].code != OP_PROLOGUE {
                en += 1;
            }
            (en > st).then_some((st, en))
        } else {
            None
        }
    } else {
        None
    };

    if let Some((st, en)) = range {
        for op in &ops[st..en] {
            if matches!(op.code, OP_CALL | OP_TAILCALL | OP_FUNCADDR) && (op.a as usize) < n_funcs {
                visit(op.a);
                if let Some(c) = resolve_canon(canon, op.a) {
                    visit(c);
                }
            }
        }
    }
}

/// Whole-module production driver for **P2-3 Interprocedural Trace Allocation**, ready for direct
/// Stage-5 integration in `concorde-opt/src/lib.rs` right before `ctx_pin_state` and `ipra`.
///
/// - Default-ON at `-O3`+ on ARM64 (opt-out via `CONCORDE_NO_TRACE_ALLOC=1`, opt-in at `-O2` via
///   `CONCORDE_TRACE_ALLOC=1`, automatically skipped on x86_64 and `-O0`/`-O1`/`-Os`/`-Oz`).
/// - Quarantines exports, entry/personality, `.data`/`.rodata`/`.tdata` function relocs, SSA
///   `GlobalKind::Func` address-taken functions, ICF aliases (`canon[fid] != fid`), unlifted `-O0`
///   callers/callees, disallowed bisect FIDs, recursive SCCs, and unwind/landing-pad boundaries.
/// - Zero rewrite overhead on non-cluster functions; optional `CONCORDE_TRACE_ALLOC_STATS=1` log.
#[allow(clippy::too_many_arguments)]
pub fn run_trace_allocation_module(
    pool: &Pool,
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    fn_ranges: &[(u32, u32)],
    canon: &[u32],
    fn_attrs: Option<&[FnAttrs]>,
    opt_mode: u8,
    target: OptTarget,
    allow_fid: impl Fn(usize) -> bool + Sync,
) -> TraceAllocStats {
    run_trace_allocation_module_tracked(
        pool, fns, m, fn_ranges, canon, fn_attrs, opt_mode, target, allow_fid,
    )
    .0
}

/// Tracked variant of [`run_trace_allocation_module`] that also returns a [`TraceAllocUndo`]
/// journal for post-Stage-5 exact stencil-fallback rollback (`#3951`).
#[allow(clippy::too_many_arguments)]
pub fn run_trace_allocation_module_tracked(
    pool: &Pool,
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    fn_ranges: &[(u32, u32)],
    canon: &[u32],
    fn_attrs: Option<&[FnAttrs]>,
    opt_mode: u8,
    target: OptTarget,
    allow_fid: impl Fn(usize) -> bool + Sync,
) -> (TraceAllocStats, TraceAllocUndo) {
    if !trace_alloc_enabled_for_opt_mode(opt_mode, target) || fns.len() < 2 {
        return (TraceAllocStats::default(), TraceAllocUndo::default());
    }

    let n_funcs = fns.len();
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
            if let Some(c) = resolve_canon(canon, fid.0) {
                addr_taken.push(c);
            }
        }
    }
    let ops = m.ops.as_slice();
    let ops_len = m.n_ops.min(ops.len());
    let ffo = m.func_first_op.as_slice();
    let bailout_quarantined = std::sync::atomic::AtomicUsize::new(0);
    let scan_chunk = |lo: usize, hi: usize, local: &mut Vec<u32>| -> usize {
        let mut bq = 0usize;
        for fid in lo..hi {
            let disallowed = !allow_fid(fid);
            let backend_bailout = fns[fid].as_ref().is_some_and(may_arm64_backend_bailout);
            if disallowed || backend_bailout {
                local.push(fid as u32);
                if let Some(c) = resolve_canon(canon, fid as u32) {
                    local.push(c);
                }
            }
            if let Some(&c) = canon.get(fid)
                && c as usize != fid
            {
                local.push(fid as u32);
                local.push(c);
            }
            if fns[fid].is_none() || disallowed || backend_bailout {
                if backend_bailout {
                    bq += 1;
                }
                collect_stencil_call_targets(ops, ops_len, ffo, fn_ranges, canon, fid, n_funcs, |t| {
                    local.push(t);
                });
            }
        }
        bq
    };
    if n_funcs >= 256 {
        const CHUNK: usize = 512;
        let n_chunks = n_funcs.div_ceil(CHUNK);
        let merged = std::sync::Mutex::new(Vec::<u32>::new());
        pool.for_each_claimed(n_chunks, 1, |ci| {
            let lo = ci * CHUNK;
            let hi = (lo + CHUNK).min(n_funcs);
            let mut local = Vec::new();
            let bq = scan_chunk(lo, hi, &mut local);
            if bq > 0 {
                bailout_quarantined.fetch_add(bq, std::sync::atomic::Ordering::Relaxed);
            }
            if !local.is_empty() {
                merged.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&local);
            }
        });
        addr_taken.extend_from_slice(&merged.into_inner().unwrap_or_else(|e| e.into_inner()));
    } else {
        let bq = scan_chunk(0, n_funcs, &mut addr_taken);
        bailout_quarantined.store(bq, std::sync::atomic::Ordering::Relaxed);
    }
    let bailout_quarantined = bailout_quarantined.load(std::sync::atomic::Ordering::Relaxed);

    let prof_arc = active_profile();
    let cfg = TraceAllocConfig::default();
    let plan = plan_trace_allocation_with_pool(
        Some(pool),
        fns,
        canon,
        &exports,
        &addr_taken,
        fn_attrs,
        prof_arc.as_deref(),
        &cfg,
    );
    if plan.custom_abis.is_empty() {
        return (TraceAllocStats::default(), TraceAllocUndo::default());
    }
    if verify_trace_allocation_plan(fns, canon, &exports, &addr_taken, &plan).is_err() {
        return (TraceAllocStats::default(), TraceAllocUndo::default());
    }

    // Snapshot original ABIs and caller lists BEFORE mutating `fns` for O(fallbacks) rollback.
    let mut undo = TraceAllocUndo { canon: canon.to_vec(), ..TraceAllocUndo::default() };
    for &fid in plan.custom_abis.keys() {
        if let Some(f) = fns.get(fid as usize).and_then(|o| o.as_ref()) {
            let orig_params: Vec<AbiReg> = f.params.iter().map(|p| p.0).collect();
            let orig_rets: Vec<AbiReg> = extract_uniform_ret_shape(f)
                .map(|v| v.into_iter().map(|(r, _)| r).collect())
                .unwrap_or_default();
            undo.orig_abis.insert(fid, (orig_params, orig_rets));
        }
    }
    for &caller_fid in &plan.affected_callers {
        let Some(f) = fns.get(caller_fid as usize).and_then(|o| o.as_ref()) else { continue };
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Direct(raw) = ci.target
                    && let Some(callee) = resolve_canon(canon, raw)
                    && plan.custom_abis.contains_key(&callee)
                {
                    undo.callee_callers.entry(callee).or_default().push(caller_fid);
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(raw), .. } = b.term
                && let Some(callee) = resolve_canon(canon, raw)
                && plan.custom_abis.contains_key(&callee)
            {
                undo.callee_callers.entry(callee).or_default().push(caller_fid);
            }
        }
    }
    for (&callee, callers) in &mut undo.callee_callers {
        callers.sort_unstable();
        callers.dedup();
        undo.retained.insert(callee);
        for &c in callers.iter() {
            undo.retained.insert(c);
        }
    }
    for &callee in undo.orig_abis.keys() {
        undo.retained.insert(callee);
    }

    let stats = apply_trace_allocation(fns, canon, &plan);
    if std::env::var_os("CONCORDE_OPT_VERIFY").is_some() {
        verify_trace_rewritten_module(fns, canon, &exports, &addr_taken, &plan)
            .expect("P2-3 trace_alloc post-rewrite verification failed");
    }
    if std::env::var_os("CONCORDE_TRACE_ALLOC_STATS").is_some() {
        let mut ex_lpad = 0usize;
        let mut ex_rec = 0usize;
        let mut ex_sret = 0usize;
        let mut ex_caller = 0usize;
        let mut ex_native = 0usize;
        let mut ex_addr = 0usize;
        for &r in plan.excluded.values() {
            match r {
                TraceBoundaryExclusion::MayUnwindOrLandingPad => ex_lpad += 1,
                TraceBoundaryExclusion::RecursiveScc => ex_rec += 1,
                TraceBoundaryExclusion::HasSretOrStackArgs => ex_sret += 1,
                TraceBoundaryExclusion::CallerArityOrTypeMismatch => ex_caller += 1,
                TraceBoundaryExclusion::NotNativeIselSafe => ex_native += 1,
                TraceBoundaryExclusion::AddressTaken => ex_addr += 1,
                _ => {}
            }
        }
        eprintln!(
            concat!(
                "[trace-alloc] clusters={} funcs={} pgo_hot={} calls={} tail={} ",
                "moves_saved={} disjoint={} bail_q={} ",
                "excl(lpad={} rec={} sret={} caller={} native={} addr={})"
            ),
            stats.clusters_selected,
            stats.funcs_customized,
            stats.pgo_hot_funcs_customized,
            stats.calls_rewritten,
            stats.tail_calls_rewritten,
            stats.arg_moves_eliminated_est,
            stats.depth_disjoint_callees,
            bailout_quarantined,
            ex_lpad,
            ex_rec,
            ex_sret,
            ex_caller,
            ex_native,
            ex_addr,
        );
    }
    (stats, undo)
}

/// Post-rewrite whole-module soundness verifier confirming 100% SSA validity and exact caller-callee
/// `AbiReg` agreement on every direct call & tail-call edge.
pub fn verify_trace_rewritten_module(
    fns: &[Option<SsaFn>],
    canon: &[u32],
    exports: &[u32],
    addr_taken: &[u32],
    plan: &TraceAllocPlan,
) -> Result<(), TraceVerifyError> {
    verify_trace_allocation_plan(fns, canon, exports, addr_taken, plan)?;

    let affected_set: FxSet<u32> = plan.affected_callers.iter().copied().collect();
    for (fid, opt_f) in fns.iter().enumerate() {
        let Some(f) = opt_f.as_ref() else { continue };
        let fid_u32 = fid as u32;
        if (plan.custom_abis.contains_key(&fid_u32) || affected_set.contains(&fid_u32))
            && let Err(msg) = f.verify()
        {
            return Err(TraceVerifyError::SsaVerifyFailed { fid: fid_u32, msg });
        }
        for (bi, b) in f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
            for (ii, inst) in b.insts.iter().enumerate() {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Direct(raw) = ci.target
                    && let Some(callee_id) = resolve_canon(canon, raw)
                    && plan.custom_abis.contains_key(&callee_id)
                    && let Some(callee_fn) = fns.get(callee_id as usize).and_then(|o| o.as_ref())
                {
                    if ci.args.len() != callee_fn.params.len() {
                        return Err(TraceVerifyError::CallSiteArgMismatch {
                            caller: fid as u32,
                            callee: callee_id,
                            bb,
                            inst: ii,
                        });
                    }
                    for (a, p) in ci.args.iter().zip(&callee_fn.params) {
                        if a.0 != p.0 || a.1 != p.1 {
                            return Err(TraceVerifyError::CallSiteArgMismatch {
                                caller: fid as u32,
                                callee: callee_id,
                                bb,
                                inst: ii,
                            });
                        }
                    }
                    if let Ok(ret_shape) = extract_uniform_ret_shape(callee_fn) {
                        if ci.rets.len() != ret_shape.len() {
                            return Err(TraceVerifyError::CallSiteRetMismatch {
                                caller: fid as u32,
                                callee: callee_id,
                                bb,
                                inst: ii,
                            });
                        }
                        for (r, cr) in ci.rets.iter().zip(&ret_shape) {
                            if r.0 != cr.0 || r.1 != cr.1 {
                                return Err(TraceVerifyError::CallSiteRetMismatch {
                                    caller: fid as u32,
                                    callee: callee_id,
                                    bb,
                                    inst: ii,
                                });
                            }
                        }
                    }
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(raw), args } = &b.term
                && let Some(callee_id) = resolve_canon(canon, *raw)
                && plan.custom_abis.contains_key(&callee_id)
                && let Some(callee_fn) = fns.get(callee_id as usize).and_then(|o| o.as_ref())
            {
                if args.len() != callee_fn.params.len()
                    || args.iter().zip(&callee_fn.params).any(|(a, p)| a.0 != p.0 || a.1 != p.1)
                {
                    return Err(TraceVerifyError::TailCallMismatch {
                        caller: fid as u32,
                        callee: callee_id,
                        bb,
                    });
                }
            }
        }
    }
    Ok(())
}

// =================================================================================================
// Comprehensive Unit + Live Apple Silicon M5 `MAP_JIT` Multi-Function Cluster Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit_a64;
    use crate::ipra::{Calls, Clobbers, Order};
    use crate::ir::{CallInfo, ICmpOp, IntBinOp, Phi};
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, ModuleBuf, NativeFn};
    use concorde_codegen::jit::{JitConfig, JitImage};
    use concorde_codegen::opcodes::{OP_RET, TY_I8};
    use concorde_cpu::Pool;
    use std::sync::Mutex;

    fn sym_hash(name: &str) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for b in name.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Compiles an entire multi-function module bottom-up with real IPRA clobber propagation
    /// (`crate::ipra::Order` + `Clobbers`) and maps it executable via Apple Silicon `MAP_JIT`.
    fn compile_and_jit_with_ipra(fns: &[Option<SsaFn>], canon: &[u32]) -> (Vec<NativeFn>, JitImage) {
        let n = fns.len();
        let calls: Vec<Calls> = fns
            .iter()
            .map(|o| o.as_ref().map_or_else(Calls::default, |f| Calls::of(f, canon)))
            .collect();
        let order = Order::new(&calls);
        let clobbers = Clobbers::new(&order, canon.to_vec());
        let natives: Mutex<Vec<Option<NativeFn>>> = Mutex::new(vec![None; n]);

        let pool = Pool::new(1);
        order.run(&pool, |fid_u32| {
            let fid = fid_u32 as usize;
            let f = fns[fid].as_ref().expect("fn body");
            let nf = emit_a64::compile_fn_for_target_with_context_pin(
                f,
                emit_a64::A64Target::Macos,
                true,
                true,
                Some(&clobbers),
                None,
            )
            .expect("compile_fn");
            natives.lock().unwrap()[fid] = Some(nf);
        });

        let compiled: Vec<NativeFn> =
            natives.into_inner().unwrap().into_iter().map(Option::unwrap).collect();
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m =
            ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 16, blocks: 32 }).expect("ModuleBuf");
        let mut names = Vec::with_capacity(n);
        let mut native_fns = Vec::with_capacity(n);
        for (fid, opt_f) in fns.iter().enumerate() {
            let f = opt_f.as_ref().unwrap();
            let decl = m.declare_func();
            assert_eq!(decl.0 as usize, fid);
            let mut fb = FuncBuilder::new(&mut m, decl, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            names.push(f.name.clone().into_boxed_str());
            native_fns.push(Some(compiled[fid].clone()));
        }
        m.names = names;
        m.native_fns = native_fns;
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
            .expect("JitImage::load");
        (compiled, jit)
    }

    /// Builds a realistic 3-level hot internal `nounwind` cluster (`root -> mid -> leaf`):
    /// - `root(a: x0, b: x1, c: x2, d: x3)` (exported) computes `sum = a + b`, calls `mid(d, c, sum)`
    ///   while keeping `a, b, c, d` ALL live across the call, then returns `r + a*3 + b*5 + c*7 + d*11`!
    /// - `mid(p0: x0, p1: x1, p2: x2)` calls `leaf(p1, p0)` while keeping `p2` live across the call,
    ///   then returns `leaf_res + p2*13 + p0`!
    /// - `leaf(x: x0, y: x1)` returns `(x ^ y) + (x << 2) + y`!
    fn build_three_level_cluster() -> Vec<Option<SsaFn>> {
        // fid 0: `root` (exported)
        let mut f_root = SsaFn::new(0, "_trace_root".into());
        f_root.is_exported = true;
        let b0 = f_root.new_block();
        let a = f_root.new_val(Ty::I64);
        let b = f_root.new_val(Ty::I64);
        let c = f_root.new_val(Ty::I64);
        let d = f_root.new_val(Ty::I64);
        f_root.params.extend([
            (AbiReg::Gpr(0), Ty::I64, a),
            (AbiReg::Gpr(1), Ty::I64, b),
            (AbiReg::Gpr(2), Ty::I64, c),
            (AbiReg::Gpr(3), Ty::I64, d),
        ]);
        let sum_ab = f_root.new_val(Ty::I64);
        let mid_ret = f_root.new_val(Ty::I64);
        let a3 = f_root.new_val(Ty::I64);
        let b5 = f_root.new_val(Ty::I64);
        let c7 = f_root.new_val(Ty::I64);
        let d11 = f_root.new_val(Ty::I64);
        let t1 = f_root.new_val(Ty::I64);
        let t2 = f_root.new_val(Ty::I64);
        let t3 = f_root.new_val(Ty::I64);
        let out = f_root.new_val(Ty::I64);
        f_root.blocks[b0.index()].insts.extend([
            Inst::Param { dst: a, reg: AbiReg::Gpr(0), ty: Ty::I64 },
            Inst::Param { dst: b, reg: AbiReg::Gpr(1), ty: Ty::I64 },
            Inst::Param { dst: c, reg: AbiReg::Gpr(2), ty: Ty::I64 },
            Inst::Param { dst: d, reg: AbiReg::Gpr(3), ty: Ty::I64 },
            Inst::IntBin { dst: sum_ab, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: b },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, d),
                    (AbiReg::Gpr(1), Ty::I64, c),
                    (AbiReg::Gpr(2), Ty::I64, sum_ab),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, mid_ret)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: a3, ty: Ty::I64, op: IntBinOp::Mul, lhs: a, imm: 3 },
            Inst::IntBinImm { dst: b5, ty: Ty::I64, op: IntBinOp::Mul, lhs: b, imm: 5 },
            Inst::IntBinImm { dst: c7, ty: Ty::I64, op: IntBinOp::Mul, lhs: c, imm: 7 },
            Inst::IntBinImm { dst: d11, ty: Ty::I64, op: IntBinOp::Mul, lhs: d, imm: 11 },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: mid_ret, rhs: a3 },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: b5 },
            Inst::IntBin { dst: t3, ty: Ty::I64, op: IntBinOp::Add, lhs: t2, rhs: c7 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: t3, rhs: d11 },
        ]);
        f_root.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        // fid 1: `mid(p0, p1, p2)`
        let mut f_mid = SsaFn::new(1, "_trace_mid".into());
        let mb0 = f_mid.new_block();
        let p0 = f_mid.new_val(Ty::I64);
        let p1 = f_mid.new_val(Ty::I64);
        let p2 = f_mid.new_val(Ty::I64);
        f_mid.params.extend([
            (AbiReg::Gpr(0), Ty::I64, p0),
            (AbiReg::Gpr(1), Ty::I64, p1),
            (AbiReg::Gpr(2), Ty::I64, p2),
        ]);
        let leaf_ret = f_mid.new_val(Ty::I64);
        let p2_13 = f_mid.new_val(Ty::I64);
        let m1 = f_mid.new_val(Ty::I64);
        let mout = f_mid.new_val(Ty::I64);
        f_mid.blocks[mb0.index()].insts.extend([
            Inst::Param { dst: p0, reg: AbiReg::Gpr(0), ty: Ty::I64 },
            Inst::Param { dst: p1, reg: AbiReg::Gpr(1), ty: Ty::I64 },
            Inst::Param { dst: p2, reg: AbiReg::Gpr(2), ty: Ty::I64 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p1), (AbiReg::Gpr(1), Ty::I64, p0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, leaf_ret)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: p2_13, ty: Ty::I64, op: IntBinOp::Mul, lhs: p2, imm: 13 },
            Inst::IntBin { dst: m1, ty: Ty::I64, op: IntBinOp::Add, lhs: leaf_ret, rhs: p2_13 },
            Inst::IntBin { dst: mout, ty: Ty::I64, op: IntBinOp::Add, lhs: m1, rhs: p0 },
        ]);
        f_mid.blocks[mb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, mout)]);

        // fid 2: `leaf(x, y)`
        let mut f_leaf = SsaFn::new(2, "_trace_leaf".into());
        let lb0 = f_leaf.new_block();
        let x = f_leaf.new_val(Ty::I64);
        let y = f_leaf.new_val(Ty::I64);
        f_leaf.params.extend([(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)]);
        let x_xor_y = f_leaf.new_val(Ty::I64);
        let x_shl2 = f_leaf.new_val(Ty::I64);
        let l1 = f_leaf.new_val(Ty::I64);
        let lout = f_leaf.new_val(Ty::I64);
        f_leaf.blocks[lb0.index()].insts.extend([
            Inst::Param { dst: x, reg: AbiReg::Gpr(0), ty: Ty::I64 },
            Inst::Param { dst: y, reg: AbiReg::Gpr(1), ty: Ty::I64 },
            Inst::IntBin { dst: x_xor_y, ty: Ty::I64, op: IntBinOp::Xor, lhs: x, rhs: y },
            Inst::IntBinImm { dst: x_shl2, ty: Ty::I64, op: IntBinOp::Shl, lhs: x, imm: 2 },
            Inst::IntBin { dst: l1, ty: Ty::I64, op: IntBinOp::Add, lhs: x_xor_y, rhs: x_shl2 },
            Inst::IntBin { dst: lout, ty: Ty::I64, op: IntBinOp::Add, lhs: l1, rhs: y },
        ]);
        f_leaf.blocks[lb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lout)]);

        vec![Some(f_root), Some(f_mid), Some(f_leaf)]
    }

    #[test]
    fn wave131_trace_alloc_three_level_cluster_live_m5_jit() {
        let canon = [0u32, 1, 2];
        let exports = [0u32];
        let addr_taken: [u32; 0] = [];

        // Baseline: standard AAPCS64 with IPRA.
        let base_fns = build_three_level_cluster();
        let (base_natives, base_jit) = compile_and_jit_with_ipra(&base_fns, &canon);

        // Trace-allocated: custom caller-matched + depth-partitioned internal ABIs + IPRA!
        let mut opt_fns = build_three_level_cluster();
        let plan = plan_trace_allocation(
            &opt_fns,
            &canon,
            &exports,
            &addr_taken,
            None,
            None,
            &TraceAllocConfig::default(),
        );
        assert_eq!(plan.clusters.len(), 1);
        assert_eq!(plan.clusters[0].root_fids, vec![0]);
        assert_eq!(plan.clusters[0].members, vec![1, 2]);
        assert_eq!(plan.clusters[0].max_depth, 2);
        assert!(!plan.custom_abis.contains_key(&0), "exported root MUST keep standard AAPCS64");
        assert!(plan.custom_abis.contains_key(&1), "internal mid must get custom ABI");
        assert!(plan.custom_abis.contains_key(&2), "internal leaf must get custom ABI");

        // Verify caller-matched passthrough eliminated arg shuffles:
        // `root(a=x0, b=x1, c=x2, d=x3)` calls `mid(d, c, sum)` -> `mid` params 0,1 MUST match `x3, x2`!
        let mid_abi = &plan.custom_abis[&1];
        assert_eq!(mid_abi.param_regs[0], AbiReg::Gpr(3), "mid arg0 must match caller's x3 (d)!");
        assert_eq!(mid_abi.param_regs[1], AbiReg::Gpr(2), "mid arg1 must match caller's x2 (c)!");
        assert!(
            matches!(mid_abi.param_regs[2], AbiReg::Gpr(r) if r >= 4),
            "mid arg2 (computed sum) must land in depth-disjoint upper bank, got {:?}",
            mid_abi.param_regs[2]
        );
        assert!(
            matches!(mid_abi.ret_regs[0], AbiReg::Gpr(r) if r >= 4),
            "mid return must land in depth-disjoint upper bank so root's x0..x3 stay untouched!"
        );

        // `mid(p0=x3, p1=x2, p2=x9)` calls `leaf(p1, p0)` -> `leaf` params MUST match `x2, x3` (0 moves)!
        let leaf_abi = &plan.custom_abis[&2];
        assert_eq!(leaf_abi.param_regs[0], AbiReg::Gpr(2), "leaf arg0 must match mid's x2!");
        assert_eq!(leaf_abi.param_regs[1], AbiReg::Gpr(3), "leaf arg1 must match mid's x3!");
        assert!(plan.estimated_arg_moves_saved >= 3);

        verify_trace_allocation_plan(&opt_fns, &canon, &exports, &addr_taken, &plan)
            .expect("pre-rewrite plan verify");
        let st = apply_trace_allocation(&mut opt_fns, &canon, &plan);
        assert_eq!(st.funcs_customized, 2);
        assert_eq!(st.calls_rewritten, 2);
        assert_eq!(st.depth_disjoint_callees, 2);
        verify_trace_rewritten_module(&opt_fns, &canon, &exports, &addr_taken, &plan)
            .expect("post-rewrite module verify");

        let (opt_natives, opt_jit) = compile_and_jit_with_ipra(&opt_fns, &canon);

        // Verify real ARM64 codegen win: trace-allocated cluster uses strictly fewer total machine
        // words and/or smaller stack frame across `root + mid + leaf`!
        let base_words: usize = base_natives.iter().map(|nf| nf.words.len()).sum();
        let opt_words: usize = opt_natives.iter().map(|nf| nf.words.len()).sum();
        let base_frame: u32 = base_natives.iter().map(|nf| nf.unwind.frame_bytes).sum();
        let opt_frame: u32 = opt_natives.iter().map(|nf| nf.unwind.frame_bytes).sum();
        assert!(
            opt_words <= base_words && opt_frame <= base_frame,
            "trace_alloc must not regress words ({opt_words} vs {base_words}) or frame ({opt_frame} vs {base_frame})"
        );
        assert!(
            opt_words < base_words || opt_frame < base_frame,
            "expected ARM64 insn/frame win: words {base_words}->{opt_words}, frame {base_frame}->{opt_frame}"
        );

        // Execute BOTH clusters LIVE on Apple Silicon M5 via `MAP_JIT`!
        let base_run: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe {
            std::mem::transmute(base_jit.fn_addr(sym_hash("_trace_root")).unwrap() as usize)
        };
        let opt_run: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe {
            std::mem::transmute(opt_jit.fn_addr(sym_hash("_trace_root")).unwrap() as usize)
        };
        let reference = |a: u64, b: u64, c: u64, d: u64| -> u64 {
            let leaf = (c ^ d).wrapping_add(c << 2).wrapping_add(d);
            let sum = a.wrapping_add(b);
            let mid = leaf.wrapping_add(sum.wrapping_mul(13)).wrapping_add(d);
            mid.wrapping_add(a.wrapping_mul(3))
                .wrapping_add(b.wrapping_mul(5))
                .wrapping_add(c.wrapping_mul(7))
                .wrapping_add(d.wrapping_mul(11))
        };

        for k in 0..20u64 {
            let (a, b, c, d) = (k + 1, k * 7 + 3, k * 13 + 5, k * 29 + 11);
            let exp = reference(a, b, c, d);
            assert_eq!(base_run(a, b, c, d), exp, "baseline mismatch at k={k}");
            assert_eq!(opt_run(a, b, c, d), exp, "trace_alloc live M5 JIT mismatch at k={k}");
        }
    }

    /// Verifies Tarjan SCC recursion boundary soundness (both direct self-recursion AND mutual
    /// recursion are strictly quarantined from depth-clobbering custom ABIs while non-recursive
    /// internal callees called FROM recursive functions ARE safely trace-allocated), live on M5 JIT!
    #[test]
    fn wave131_trace_alloc_recursion_scc_boundary_live_m5_jit() {
        // fid 0: exported `entry(n)` -> calls `rec_a(n)`
        // fid 1: `rec_a(n)` -> if n == 0 { 1 } else { helper(n, rec_b(n - 1)) }
        // fid 2: `rec_b(n)` -> if n == 0 { 2 } else { helper(n, rec_a(n - 1)) }
        // fid 3: internal non-recursive `helper(x, y)` -> `(x + y) ^ 0x55`
        let mut f0 = SsaFn::new(0, "_scc_entry".into());
        f0.is_exported = true;
        {
            let b0 = f0.new_block();
            let n = f0.new_val(Ty::I64);
            let r = f0.new_val(Ty::I64);
            f0.params.push((AbiReg::Gpr(0), Ty::I64, n));
            f0.blocks[b0.index()].insts.extend([
                Inst::Param { dst: n, reg: AbiReg::Gpr(0), ty: Ty::I64 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, n)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        let mk_rec = |fid: u32, name: &str, peer: u32, base_val: u64| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let b_base = f.new_block();
            let b_step = f.new_block();
            let b_ret = f.new_block();
            let n = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, n));
            f.blocks[b0.index()]
                .insts
                .push(Inst::Param { dst: n, reg: AbiReg::Gpr(0), ty: Ty::I64 });
            f.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: n,
                imm: 0,
                then_bb: b_base,
                else_bb: b_step,
            };
            let bv = f.new_val(Ty::I64);
            f.blocks[b_base.index()].insts.push(Inst::Const { dst: bv, ty: Ty::I64, val: base_val });
            f.blocks[b_base.index()].term = Terminator::Jump(b_ret);

            let n1 = f.new_val(Ty::I64);
            let sub_r = f.new_val(Ty::I64);
            let h_r = f.new_val(Ty::I64);
            f.blocks[b_step.index()].insts.extend([
                Inst::IntBinImm { dst: n1, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 1 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(peer),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, n1)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, sub_r)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, sub_r)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, h_r)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f.blocks[b_step.index()].term = Terminator::Jump(b_ret);

            let out = f.new_val(Ty::I64);
            f.blocks[b_ret.index()].phis.push(Phi {
                dst: out,
                ty: Ty::I64,
                args: vec![(b_base, bv), (b_step, h_r)],
            });
            f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
            f
        };

        let f1 = mk_rec(1, "_scc_rec_a", 2, 1);
        let f2 = mk_rec(2, "_scc_rec_b", 1, 2);

        let mut f3 = SsaFn::new(3, "_scc_helper".into());
        {
            let b0 = f3.new_block();
            let x = f3.new_val(Ty::I64);
            let y = f3.new_val(Ty::I64);
            let s = f3.new_val(Ty::I64);
            let out = f3.new_val(Ty::I64);
            f3.params.extend([(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)]);
            f3.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, reg: AbiReg::Gpr(0), ty: Ty::I64 },
                Inst::Param { dst: y, reg: AbiReg::Gpr(1), ty: Ty::I64 },
                Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: y },
                Inst::IntBinImm { dst: out, ty: Ty::I64, op: IntBinOp::Xor, lhs: s, imm: 0x55 },
            ]);
            f3.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let canon = [0u32, 1, 2, 3];
        let exports = [0u32];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        assert_eq!(plan.excluded.get(&1), Some(&TraceBoundaryExclusion::RecursiveScc));
        assert_eq!(plan.excluded.get(&2), Some(&TraceBoundaryExclusion::RecursiveScc));
        assert!(!plan.custom_abis.contains_key(&1));
        assert!(!plan.custom_abis.contains_key(&2));
        assert!(plan.custom_abis.contains_key(&3), "non-recursive helper called from SCC is safe!");

        let st = apply_trace_allocation(&mut fns, &canon, &plan);
        assert_eq!(st.funcs_customized, 1);
        assert_eq!(st.calls_rewritten, 2);
        verify_trace_rewritten_module(&fns, &canon, &exports, &[], &plan).expect("verify SCC module");

        let (_natives, jit) = compile_and_jit_with_ipra(&fns, &canon);
        let run: extern "C" fn(u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_scc_entry")).unwrap() as usize)
        };
        fn ref_a(n: u64) -> u64 {
            if n == 0 { 1 } else { n.wrapping_add(ref_b(n - 1)) ^ 0x55 }
        }
        fn ref_b(n: u64) -> u64 {
            if n == 0 { 2 } else { n.wrapping_add(ref_a(n - 1)) ^ 0x55 }
        }
        for n in 0..=12u64 {
            assert_eq!(run(n), ref_a(n), "mutual recursion + trace helper mismatch at n={n}");
        }
    }

    /// Verifies unwind landing-pad quarantine, address-taken quarantine, and PGO profile hotness
    /// scoring integration with `concorde_opt::pgo_profile::ProfileData`.
    #[test]
    fn wave131_trace_alloc_unwind_addr_taken_and_pgo_scoring() {
        let mk_leaf = |fid: u32, name: &str| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, reg: AbiReg::Gpr(0), ty: Ty::I64 },
                Inst::IntBinImm { dst: y, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 1 },
            ]);
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, y)]);
            f
        };

        // fid 0: exported caller invoking:
        //  - fid 1 (`_unwind_callee`) with `lpad: Some(b_lp)` -> MUST be quarantined!
        //  - fid 2 (`_addr_taken_callee`) marked in `addr_taken` -> MUST be quarantined!
        //  - fid 3 (`_hot_internal`) -> MUST be customized with high PGO score!
        let mut f0 = SsaFn::new(0, "_boundary_root".into());
        f0.is_exported = true;
        let b0 = f0.new_block();
        let b_cont = f0.new_block();
        let b_lp = f0.new_block();
        let x = f0.new_val(Ty::I64);
        let r1 = f0.new_val(Ty::I64);
        let r2 = f0.new_val(Ty::I64);
        let r3 = f0.new_val(Ty::I64);
        let out = f0.new_val(Ty::I64);
        let exc = f0.new_val(Ty::Ptr);
        f0.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: x, reg: AbiReg::Gpr(0), ty: Ty::I64 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: Some(b_lp),
                lpad_catch: false,
            })),
        ]);
        f0.blocks[b0.index()].term = Terminator::Jump(b_cont);
        f0.blocks[b_cont.index()].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: r3, rhs: x },
        ]);
        f0.blocks[b_cont.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        f0.blocks[b_lp.index()]
            .insts
            .push(Inst::Param { dst: exc, reg: AbiReg::Gpr(0), ty: Ty::Ptr });
        f0.blocks[b_lp.index()].term = Terminator::Trap;

        let mut fns = vec![
            Some(f0),
            Some(mk_leaf(1, "_unwind_callee")),
            Some(mk_leaf(2, "_addr_taken_callee")),
            Some(mk_leaf(3, "_hot_internal")),
        ];
        let canon = [0u32, 1, 2, 3];
        let exports = [0u32];
        let addr_taken = [2u32];

        let mut prof = ProfileData::new();
        prof.record_call_edge("_boundary_root", "_hot_internal", 5000, false);
        prof.finalize();

        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &addr_taken,
            None,
            Some(&prof),
            &TraceAllocConfig::default(),
        );
        assert_eq!(plan.excluded.get(&0), Some(&TraceBoundaryExclusion::Exported));
        assert_eq!(plan.excluded.get(&1), Some(&TraceBoundaryExclusion::MayUnwindOrLandingPad));
        assert_eq!(plan.excluded.get(&2), Some(&TraceBoundaryExclusion::AddressTaken));
        assert!(plan.custom_abis.contains_key(&3));
        assert_eq!(plan.clusters.len(), 1);
        assert!(plan.clusters[0].hot_score >= 5000 * 16, "PGO edge count must drive cluster hotness!");

        let st = apply_trace_allocation(&mut fns, &canon, &plan);
        assert_eq!(st.funcs_customized, 1);
        assert_eq!(st.calls_rewritten, 1);
        verify_trace_rewritten_module(&fns, &canon, &exports, &addr_taken, &plan)
            .expect("verify unwind + addr_taken quarantined module");
    }

    /// Wave 132 adversarial test mirroring `/tmp/concorde2_adversarial/05_p2_3_trace_alloc_clusters.rs`:
    /// - Diamond `root_a -> mid_b, mid_c -> leaf_d` with mixed `(u64, f64)` multi-reg returns,
    /// - `hybrid_fn` whose address is taken via `GlobalKind::Func` AND called directly,
    /// - `cluster_unwind_wrapper` calling `leaf_d` + unwinding `may_throw` (`lpad: Some(...)`),
    /// run end-to-end through `run_trace_allocation_module` + real IPRA + live Apple M5 `MAP_JIT`!
    #[test]
    fn wave132_trace_alloc_adversarial_diamond_mixed_gpr_fpr_live_m5_jit() {
        use crate::ir::FltBinOp;

        // fid 0: exported `root_a(a: u64, b: u64, f: f64, out_f: *mut f64) -> u64`
        // Calls `mid_b(b, a, f) -> (u64, f64)` + `hybrid_fn(a, b)` + `GlobalKind::Func(3)`,
        // keeping `a, b, f, out_f` live across every call!
        let mut f_root = SsaFn::new(0, "_adv_root_a".into());
        f_root.is_exported = true;
        {
            let b0 = f_root.new_block();
            let a = f_root.new_val(Ty::I64);
            let b = f_root.new_val(Ty::I64);
            let fv = f_root.new_val(Ty::F64);
            let out_fp = f_root.new_val(Ty::Ptr);
            f_root.params.extend([
                (AbiReg::Gpr(0), Ty::I64, a),
                (AbiReg::Gpr(1), Ty::I64, b),
                (AbiReg::Fpr(0), Ty::F64, fv),
                (AbiReg::Gpr(2), Ty::Ptr, out_fp),
            ]);
            let mr = f_root.new_val(Ty::I64);
            let mf = f_root.new_val(Ty::F64);
            let h_ptr = f_root.new_val(Ty::Ptr);
            let hr_dir = f_root.new_val(Ty::I64);
            let hr_ind = f_root.new_val(Ty::I64);
            let s1 = f_root.new_val(Ty::I64);
            let s2 = f_root.new_val(Ty::I64);
            let s3 = f_root.new_val(Ty::I64);
            let sout = f_root.new_val(Ty::I64);
            let fout = f_root.new_val(Ty::F64);
            f_root.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, reg: AbiReg::Gpr(0), ty: Ty::I64 },
                Inst::Param { dst: b, reg: AbiReg::Gpr(1), ty: Ty::I64 },
                Inst::Param { dst: fv, reg: AbiReg::Fpr(0), ty: Ty::F64 },
                Inst::Param { dst: out_fp, reg: AbiReg::Gpr(2), ty: Ty::Ptr },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::I64, b),
                        (AbiReg::Gpr(1), Ty::I64, a),
                        (AbiReg::Fpr(0), Ty::F64, fv),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, mr), (AbiReg::Fpr(0), Ty::F64, mf)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, hr_dir)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::GlobalAddr { dst: h_ptr, kind: GlobalKind::Func(3) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Indirect(h_ptr),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, hr_ind)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: mr, rhs: hr_dir },
                Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: hr_ind },
                Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: a },
                Inst::IntBin { dst: sout, ty: Ty::I64, op: IntBinOp::Add, lhs: s3, rhs: b },
                Inst::FltBin { dst: fout, ty: Ty::F64, op: FltBinOp::FAdd, lhs: mf, rhs: fv },
                Inst::Store { ty: Ty::F64, ptr: out_fp, off: 0, val: fout },
            ]);
            f_root.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sout)]);
        }

        // fid 1: internal `mid_b(p0, p1, pf) -> (u64, f64)` calling `leaf_d` twice!
        let mut f_mid = SsaFn::new(1, "_adv_mid_b".into());
        {
            let b0 = f_mid.new_block();
            let p0 = f_mid.new_val(Ty::I64);
            let p1 = f_mid.new_val(Ty::I64);
            let pf = f_mid.new_val(Ty::F64);
            f_mid.params.extend([
                (AbiReg::Gpr(0), Ty::I64, p0),
                (AbiReg::Gpr(1), Ty::I64, p1),
                (AbiReg::Fpr(0), Ty::F64, pf),
            ]);
            let x1 = f_mid.new_val(Ty::I64);
            let f1 = f_mid.new_val(Ty::F64);
            let x2 = f_mid.new_val(Ty::I64);
            let f2 = f_mid.new_val(Ty::F64);
            let s1 = f_mid.new_val(Ty::I64);
            let sout = f_mid.new_val(Ty::I64);
            let fout = f_mid.new_val(Ty::F64);
            f_mid.blocks[b0.index()].insts.extend([
                Inst::Param { dst: p0, reg: AbiReg::Gpr(0), ty: Ty::I64 },
                Inst::Param { dst: p1, reg: AbiReg::Gpr(1), ty: Ty::I64 },
                Inst::Param { dst: pf, reg: AbiReg::Fpr(0), ty: Ty::F64 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::I64, p1),
                        (AbiReg::Gpr(1), Ty::I64, p0),
                        (AbiReg::Fpr(0), Ty::F64, pf),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, x1), (AbiReg::Fpr(0), Ty::F64, f1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::I64, x1),
                        (AbiReg::Gpr(1), Ty::I64, p1),
                        (AbiReg::Fpr(0), Ty::F64, f1),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, x2), (AbiReg::Fpr(0), Ty::F64, f2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: x1, rhs: x2 },
                Inst::IntBin { dst: sout, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: p0 },
                Inst::FltBin { dst: fout, ty: Ty::F64, op: FltBinOp::FAdd, lhs: f1, rhs: f2 },
            ]);
            f_mid.blocks[b0.index()].term = Terminator::Ret(vec![
                (AbiReg::Gpr(0), Ty::I64, sout),
                (AbiReg::Fpr(0), Ty::F64, fout),
            ]);
        }

        // fid 2: internal `leaf_d(x, y, df) -> (u64, f64)`
        let mut f_leaf = SsaFn::new(2, "_adv_leaf_d".into());
        {
            let b0 = f_leaf.new_block();
            let x = f_leaf.new_val(Ty::I64);
            let y = f_leaf.new_val(Ty::I64);
            let df = f_leaf.new_val(Ty::F64);
            let x31 = f_leaf.new_val(Ty::I64);
            let out = f_leaf.new_val(Ty::I64);
            let half = f_leaf.new_val(Ty::F64);
            let fout = f_leaf.new_val(Ty::F64);
            f_leaf.params.extend([
                (AbiReg::Gpr(0), Ty::I64, x),
                (AbiReg::Gpr(1), Ty::I64, y),
                (AbiReg::Fpr(0), Ty::F64, df),
            ]);
            f_leaf.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, reg: AbiReg::Gpr(0), ty: Ty::I64 },
                Inst::Param { dst: y, reg: AbiReg::Gpr(1), ty: Ty::I64 },
                Inst::Param { dst: df, reg: AbiReg::Fpr(0), ty: Ty::F64 },
                Inst::IntBinImm { dst: x31, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, imm: 31 },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: x31, rhs: y },
                Inst::Const { dst: half, ty: Ty::F64, val: 0.5f64.to_bits() },
                Inst::FltBin { dst: fout, ty: Ty::F64, op: FltBinOp::FAdd, lhs: df, rhs: half },
            ]);
            f_leaf.blocks[b0.index()].term = Terminator::Ret(vec![
                (AbiReg::Gpr(0), Ty::I64, out),
                (AbiReg::Fpr(0), Ty::F64, fout),
            ]);
        }

        // fid 3: `hybrid_fn(a, b) -> u64` (called BOTH directly AND via `GlobalKind::Func(3)`!)
        let mut f_hyb = SsaFn::new(3, "_adv_hybrid_fn".into());
        {
            let b0 = f_hyb.new_block();
            let a = f_hyb.new_val(Ty::I64);
            let b = f_hyb.new_val(Ty::I64);
            let a7 = f_hyb.new_val(Ty::I64);
            let out = f_hyb.new_val(Ty::I64);
            f_hyb.params.extend([(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)]);
            f_hyb.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, reg: AbiReg::Gpr(0), ty: Ty::I64 },
                Inst::Param { dst: b, reg: AbiReg::Gpr(1), ty: Ty::I64 },
                Inst::IntBinImm { dst: a7, ty: Ty::I64, op: IntBinOp::Mul, lhs: a, imm: 7 },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: a7, rhs: b },
            ]);
            f_hyb.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        let mut fns = vec![Some(f_root), Some(f_mid), Some(f_leaf), Some(f_hyb)];
        let canon = [0u32, 1, 2, 3];
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m =
            ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 8, blocks: 16 }).expect("ModuleBuf");
        m.entry_func = 0;
        let pool = Pool::new(1);

        let st = run_trace_allocation_module(
            &pool,
            &mut fns,
            &m,
            &[],
            &canon,
            None,
            3,
            OptTarget::Arm64Macos,
            |_| true,
        );
        // `mid_b` (1) and `leaf_d` (2) customized; `hybrid_fn` (3) MUST stay standard AAPCS64
        // because `GlobalKind::Func(3)` was taken inside `root_a`!
        assert_eq!(st.funcs_customized, 2, "mid_b + leaf_d customized, hybrid_fn quarantined");
        assert_eq!(
            fns[3].as_ref().unwrap().params[0].0,
            AbiReg::Gpr(0),
            "address-taken hybrid_fn MUST keep standard Gpr(0)!"
        );
        assert_eq!(
            fns[3].as_ref().unwrap().params[1].0,
            AbiReg::Gpr(1),
            "address-taken hybrid_fn MUST keep standard Gpr(1)!"
        );

        // Compile & execute LIVE on Apple Silicon M5 via `MAP_JIT`!
        let (_natives, jit) = compile_and_jit_with_ipra(&fns, &canon);
        let run: extern "C" fn(u64, u64, f64, *mut f64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_adv_root_a")).unwrap() as usize)
        };
        let ref_leaf = |x: u64, y: u64, df: f64| -> (u64, f64) { (x.wrapping_mul(31).wrapping_add(y), df + 0.5) };
        let ref_all = |a: u64, b: u64, fv: f64| -> (u64, f64) {
            let (x1, f1) = ref_leaf(a, b, fv);
            let (x2, f2) = ref_leaf(x1, a, f1);
            let mr = x1.wrapping_add(x2).wrapping_add(b);
            let mf = f1 + f2;
            let hyb = a.wrapping_mul(7).wrapping_add(b);
            (mr.wrapping_add(hyb).wrapping_add(hyb).wrapping_add(a).wrapping_add(b), mf + fv)
        };
        for k in 0..16u64 {
            let (a, b, fv) = (k + 2, k * 5 + 1, (k as f64) * 1.25 + 0.25);
            let mut got_f = 0.0f64;
            let got_u = run(a, b, fv, &mut got_f);
            let (exp_u, exp_f) = ref_all(a, b, fv);
            assert_eq!(got_u, exp_u, "diamond u64 mismatch at k={k}");
            assert_eq!(got_f.to_bits(), exp_f.to_bits(), "diamond f64 mismatch at k={k}");
        }
    }

    /// Verifies target/opt-mode gating (ARM64 `-O3`+ default-ON, x86_64 always OFF), ICF alias
    /// quarantine (`canon[a] != a`), and `RelocTarget::Func` quarantine in `run_trace_allocation_module`.
    #[test]
    fn wave132_trace_alloc_env_gates_and_icf_unlifted_quarantine() {
        assert!(!trace_alloc_enabled_for_opt_mode(3, OptTarget::X86_64Linux));
        assert!(!trace_alloc_enabled_for_opt_mode(3, OptTarget::X86_64Macos));
        if std::env::var_os("CONCORDE_TRACE_ALLOC").is_none()
            && std::env::var_os("CONCORDE_NO_TRACE_ALLOC").is_none()
        {
            assert!(!trace_alloc_enabled_for_opt_mode(0, OptTarget::Arm64Macos));
            assert!(!trace_alloc_enabled_for_opt_mode(2, OptTarget::Arm64Macos));
            assert!(trace_alloc_enabled_for_opt_mode(3, OptTarget::Arm64Macos));
            assert!(trace_alloc_enabled_for_opt_mode(4, OptTarget::Arm64Linux));
            assert!(!trace_alloc_enabled_for_opt_mode(5, OptTarget::Arm64Macos));
        }

        // ICF alias `canon[2] = 1` MUST quarantine BOTH fid 1 and fid 2!
        let mut fns = build_three_level_cluster();
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m =
            ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 8, blocks: 16 }).expect("ModuleBuf");
        m.entry_func = 0;
        let pool = Pool::new(1);
        let st_icf = run_trace_allocation_module(
            &pool,
            &mut fns,
            &m,
            &[],
            &[0, 1, 1], // fid 2 aliased to fid 1 -> both quarantined!
            None,
            3,
            OptTarget::Arm64Macos,
            |_| true,
        );
        assert_eq!(st_icf.funcs_customized, 0, "ICF-aliased functions must be quarantined");

        // `RelocTarget::Func(2)` in `m.relocs` MUST quarantine fid 2 while still customizing fid 1!
        let mut fns2 = build_three_level_cluster();
        for _ in 0..3 {
            let _ = m.declare_func();
        }
        let data_off = m.add_data(&[0u8; 8], 8);
        m.add_reloc(data_off, RelocTarget::Func(concorde_codegen::ir::FuncId(2)), 0);
        let st_rel = run_trace_allocation_module(
            &pool,
            &mut fns2,
            &m,
            &[],
            &[0, 1, 2],
            None,
            3,
            OptTarget::Arm64Macos,
            |_| true,
        );
        assert_eq!(st_rel.funcs_customized, 1, "fid 2 quarantined via RelocTarget::Func, fid 1 ok");
        assert_eq!(fns2[2].as_ref().unwrap().params[0].0, AbiReg::Gpr(0));
    }

    /// Wave 132 P0 regression (`#3924` `miniz_oxide`/`png` OOM): an internal `nounwind` callee
    /// (like `___rdl_alloc_zeroed`) with BOTH a fast-path `Ret` AND a slow-path
    /// `Terminator::TailCall(CallTarget::Ext(_calloc))` MUST pin `ret_regs` to standard `Gpr(0)`
    /// (never `Gpr(7)`!), verified LIVE on Apple Silicon M5 `MAP_JIT` allocating a real 64 KiB buffer!
    #[test]
    fn wave132_trace_alloc_ext_tailcall_pins_standard_ret_live_m5_jit() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m =
            ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 8, blocks: 16 }).expect("ModuleBuf");
        let imp_calloc = m.import("_calloc").0;
        let imp_free = m.import("_free").0;
        m.entry_func = 0;

        // fid 0: exported `entry(align: x0, size: x1) -> u64`
        // Calls `alloc_zero_like(size, align)` (swapped args -> triggers custom param ABI!)
        // and verifies the returned pointer is non-null & zeroed, then frees it!
        let mut f0 = SsaFn::new(0, "_ext_tc_entry".into());
        f0.is_exported = true;
        {
            let b0 = f0.new_block();
            let b_ok = f0.new_block();
            let b_oom = f0.new_block();
            let align = f0.new_val(Ty::I64);
            let size = f0.new_val(Ty::I64);
            let ptr = f0.new_val(Ty::Ptr);
            f0.params.extend([
                (AbiReg::Gpr(0), Ty::I64, align),
                (AbiReg::Gpr(1), Ty::I64, size),
            ]);
            f0.blocks[b0.index()].insts.extend([
                Inst::Param { dst: align, reg: AbiReg::Gpr(0), ty: Ty::I64 },
                Inst::Param { dst: size, reg: AbiReg::Gpr(1), ty: Ty::I64 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::I64, size),
                        (AbiReg::Gpr(1), Ty::I64, align),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f0.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::Ptr,
                op: ICmpOp::Eq,
                lhs: ptr,
                imm: 0,
                then_bb: b_oom,
                else_bb: b_ok,
            };
            let first_q = f0.new_val(Ty::I64);
            let out_ok = f0.new_val(Ty::I64);
            f0.blocks[b_ok.index()].insts.extend([
                Inst::Load { dst: first_q, ty: Ty::I64, ptr, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_free),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBinImm { dst: out_ok, ty: Ty::I64, op: IntBinOp::Add, lhs: first_q, imm: 42 },
            ]);
            f0.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_ok)]);
            let z0 = f0.new_val(Ty::I64);
            f0.blocks[b_oom.index()].insts.push(Inst::Const { dst: z0, ty: Ty::I64, val: 0 });
            f0.blocks[b_oom.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z0)]);
        }

        // fid 1: internal `alloc_zero_like(size: x0, align: x1) -> ptr`
        // Fast path (`size == 0`) returns null via `Ret`; slow path (`size > 0`) executes
        // `Terminator::TailCall(CallTarget::Ext(_calloc), [1, size])` — exact `___rdl_alloc_zeroed` shape!
        let mut f1 = SsaFn::new(1, "_ext_tc_alloc_zero".into());
        {
            let b0 = f1.new_block();
            let b_fast = f1.new_block();
            let b_slow = f1.new_block();
            let size = f1.new_val(Ty::I64);
            let align = f1.new_val(Ty::I64);
            f1.params.extend([
                (AbiReg::Gpr(0), Ty::I64, size),
                (AbiReg::Gpr(1), Ty::I64, align),
            ]);
            f1.blocks[b0.index()].insts.extend([
                Inst::Param { dst: size, reg: AbiReg::Gpr(0), ty: Ty::I64 },
                Inst::Param { dst: align, reg: AbiReg::Gpr(1), ty: Ty::I64 },
            ]);
            f1.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: size,
                imm: 0,
                then_bb: b_fast,
                else_bb: b_slow,
            };
            let null_p = f1.new_val(Ty::Ptr);
            f1.blocks[b_fast.index()].insts.push(Inst::Const { dst: null_p, ty: Ty::Ptr, val: 0 });
            f1.blocks[b_fast.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, null_p)]);

            let one = f1.new_val(Ty::I64);
            f1.blocks[b_slow.index()].insts.push(Inst::Const { dst: one, ty: Ty::I64, val: 1 });
            f1.blocks[b_slow.index()].term = Terminator::TailCall {
                target: CallTarget::Ext(imp_calloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, one), (AbiReg::Gpr(1), Ty::I64, size)],
            };
        }

        let mut fns = vec![Some(f0), Some(f1)];
        let canon = [0u32, 1];
        let nu = FnAttrs { bits: FnAttrs::NO_UNWIND, ..FnAttrs::default() };
        let attrs = [nu, nu];
        let pool = Pool::new(1);
        let st = run_trace_allocation_module(
            &pool,
            &mut fns,
            &m,
            &[],
            &canon,
            Some(&attrs),
            3,
            OptTarget::Arm64Macos,
            |_| true,
        );
        // Params may still be swapped to match caller (`x1, x0`), but `ret_regs` MUST stay `Gpr(0)`!
        assert_eq!(st.funcs_customized, 1, "caller-matched swapped params still customize safely");
        if let Terminator::Ret(vals) = &fns[1].as_ref().unwrap().blocks[1].term {
            assert_eq!(
                vals[0].0,
                AbiReg::Gpr(0),
                "callee with TailCall(Ext(_calloc)) MUST keep standard Gpr(0) return!"
            );
        } else {
            panic!("expected Ret in fast block");
        }

        // Compile & execute LIVE on Apple Silicon M5 via `MAP_JIT` with a real 64 KiB `_calloc`!
        let mut m_jit =
            ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 8, blocks: 16 }).expect("ModuleBuf");
        let _ = m_jit.import("_calloc");
        let _ = m_jit.import("_free");
        let calls: Vec<Calls> =
            fns.iter().map(|o| Calls::of(o.as_ref().unwrap(), &canon)).collect();
        let order = Order::new(&calls);
        let clobbers = Clobbers::new(&order, canon.to_vec());
        let mut names = Vec::new();
        let mut native_fns = Vec::new();
        for (fid, opt_f) in fns.iter().enumerate() {
            let f = opt_f.as_ref().unwrap();
            let decl = m_jit.declare_func();
            assert_eq!(decl.0 as usize, fid);
            let mut fb = FuncBuilder::new(&mut m_jit, decl, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            let nf = emit_a64::compile_fn_for_target_with_context_pin(
                f,
                emit_a64::A64Target::Macos,
                true,
                true,
                Some(&clobbers),
                None,
            )
            .expect("compile_fn");
            names.push(f.name.clone().into_boxed_str());
            native_fns.push(Some(nf));
        }
        m_jit.names = names;
        m_jit.native_fns = native_fns;
        let jit = JitImage::load(&m_jit, JitConfig { dead_strip: false, ..JitConfig::default() })
            .expect("JitImage::load");
        let run: extern "C" fn(u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_ext_tc_entry")).unwrap() as usize)
        };
        assert_eq!(run(8, 65536), 42, "64 KiB TailCall(Ext(_calloc)) must return valid ptr in x0!");
        assert_eq!(run(8, 0), 0, "size=0 fast path returns null");
    }

    /// Wave 132 Stage-A hotfix regression (`#3933` §1): `verify_trace_rewritten_module` MUST only
    /// run `f.verify()` on functions modified by `trace_alloc` (`custom_abis` / `affected_callers`),
    /// never panicking on untouched functions that carry a pre-existing mid-block `lpad: Some(...)`.
    #[test]
    fn wave132_verify_skips_untouched_midblock_lpad_fn() {
        let mut fns = build_three_level_cluster();
        // Add an untouched fid 3 with a pre-existing mid-block `lpad: Some(...)` call.
        let mut f_untouched = SsaFn::new(3, "_untouched_midblock_lpad".into());
        f_untouched.is_exported = true;
        let b0 = f_untouched.new_block();
        let b_lp = f_untouched.new_block();
        let x = f_untouched.new_val(Ty::I64);
        let r = f_untouched.new_val(Ty::I64);
        let z = f_untouched.new_val(Ty::I64);
        let exc = f_untouched.new_val(Ty::Ptr);
        f_untouched.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f_untouched.blocks[b0.index()].insts.extend([
            Inst::Param { dst: x, reg: AbiReg::Gpr(0), ty: Ty::I64 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                lpad: Some(b_lp),
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: z, ty: Ty::I64, op: IntBinOp::Add, lhs: r, imm: 1 },
        ]);
        f_untouched.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
        f_untouched.blocks[b_lp.index()]
            .insts
            .push(Inst::Param { dst: exc, reg: AbiReg::Gpr(0), ty: Ty::Ptr });
        f_untouched.blocks[b_lp.index()].term = Terminator::Trap;
        assert!(f_untouched.verify().is_err(), "pre-condition: untouched fn fails strict verify");
        fns.push(Some(f_untouched));

        let canon = [0u32, 1, 2, 3];
        let exports = [0u32, 3];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        assert_eq!(plan.custom_abis.len(), 2);
        let st = apply_trace_allocation(&mut fns, &canon, &plan);
        assert_eq!(st.funcs_customized, 2);
        verify_trace_rewritten_module(&fns, &canon, &exports, &[], &plan)
            .expect("verify_trace_rewritten_module must skip untouched fid 3!");
    }

    /// Wave 132 Stage-B2 P0 regression (`#3951`): if a lifted function `F` inlined callee `G` in
    /// Stage 2 (so `F`'s SSA no longer references `G`), yet `F` can fall back to `-O0` stencils in
    /// Stage 5 (e.g., `Switch(I128)` / `AtomicRmwOp::Nand`), `concorde-codegen` resurrects `F`'s
    /// dormant pre-opt `m.ops` which still calls `G` with standard AAPCS64 (`x0`).
    /// `run_trace_allocation_module` MUST scan `F`'s pre-opt `m.ops` and quarantine `G`!
    #[test]
    fn wave132_dormant_preopt_call_in_bailout_fn_quarantines_callee() {
        use concorde_codegen::opcodes::{OP_CALL, OP_RET, TY_I8};

        let mut fns = build_three_level_cluster();
        // Fid 3: lifted function that inlined fid 2 (`_ta_leaf`) during Stage 2, so its SSA has
        // NO Call to fid 2 — only an ARM64 backend bailout (`Switch { ty: Ty::I128 }`)!
        let mut f_bail = SsaFn::new(3, "_ta_inlined_then_bailout".into());
        f_bail.is_exported = true;
        let b0 = f_bail.new_block();
        let b_ret = f_bail.new_block();
        let x = f_bail.new_val(Ty::I128);
        let z = f_bail.new_val(Ty::I64);
        f_bail.params.push((AbiReg::Gpr(0), Ty::I128, x));
        f_bail.blocks[b0.index()]
            .insts
            .push(Inst::Param { dst: x, ty: Ty::I128, reg: AbiReg::Gpr(0) });
        f_bail.blocks[b0.index()].term =
            Terminator::Switch { val: x, ty: Ty::I128, default: b_ret, cases: vec![(1, b_ret)] };
        f_bail.blocks[b_ret.index()].insts.push(Inst::Const { dst: z, ty: Ty::I64, val: 0 });
        f_bail.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
        assert!(may_arm64_backend_bailout(&f_bail));
        fns.push(Some(f_bail));

        // Build matching `ModuleBuf` whose dormant pre-opt `m.ops` for fid 3 calls fid 2 (`_ta_leaf`).
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m =
            ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 8, blocks: 16 }).expect("ModuleBuf");
        m.entry_func = 0;
        m.exports = vec![("_ta_root".into(), 0), ("_ta_inlined_then_bailout".into(), 3)];
        let fids: Vec<_> = (0..4).map(|_| m.declare_func()).collect();
        let mut fn_ranges = vec![(0u32, 0u32); 4];
        for (i, &fid) in fids.iter().enumerate() {
            let st = m.n_ops as u32;
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            if i == 3 {
                fb.op(OP_CALL, TY_I8, 0, 0, 2, 0);
            }
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            fn_ranges[i] = (st, m.n_ops as u32);
        }
        let canon = [0u32, 1, 2, 3];
        let pool = Pool::new(1);
        let st = run_trace_allocation_module(
            &pool,
            &mut fns,
            &m,
            &fn_ranges,
            &canon,
            None,
            3,
            OptTarget::Arm64Macos,
            |_| true,
        );
        // Fid 1 (`_ta_mid`) is still customized, while fid 2 (`_ta_leaf`) MUST stay standard AAPCS64!
        assert_eq!(st.funcs_customized, 1, "only fid 1 may be customized; fid 2 must be quarantined");
        let leaf = fns[2].as_ref().unwrap();
        assert_eq!(
            leaf.params.iter().map(|p| p.0).collect::<Vec<_>>(),
            vec![AbiReg::Gpr(0), AbiReg::Gpr(1)],
            "quarantined fid 2 must retain standard x0/x1 ABI for resurrected stencil calls"
        );
    }

    /// Wave 132 Stage-B2 P0 Layer-2 regression (`#3951`): even when a lifted function `fid 3`
    /// appears statically safe (passes `may_arm64_backend_bailout == false`) and inlined `fid 2` in
    /// Stage 2 (no SSA call to `fid 2`), if `fid 3` later fails Stage-5 `compile_one` (`native[3]
    /// == None`) and resurrects its dormant pre-opt `m.ops` `OP_CALL(2)`,
    /// `TraceAllocUndo::revert_for_stencil_fallbacks` MUST cleanly revert `fid 2` AND all native
    /// callers of `fid 2` (`fid 1`) back to standard AAPCS64 while preserving unrelated customized
    /// callees (`fid 1`)!
    #[test]
    fn wave132_revert_for_stencil_fallbacks_restores_standard_abi() {
        use concorde_codegen::opcodes::{OP_CALL, OP_RET, TY_I8};

        let mut fns = build_three_level_cluster();
        // Fid 3: statically safe lifted function (no I128/V128/Nand), NO SSA call to fid 2!
        let mut f_late_fail = SsaFn::new(3, "_ta_late_emit_fail".into());
        f_late_fail.is_exported = true;
        let b0 = f_late_fail.new_block();
        let x = f_late_fail.new_val(Ty::I64);
        f_late_fail.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f_late_fail.blocks[b0.index()]
            .insts
            .push(Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f_late_fail.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x)]);
        assert!(!may_arm64_backend_bailout(&f_late_fail));
        fns.push(Some(f_late_fail));

        // Pre-opt `m.ops` of fid 3 still calls fid 2 (`_ta_leaf`) using standard AAPCS64!
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m =
            ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 8, blocks: 16 }).expect("ModuleBuf");
        m.entry_func = 0;
        m.exports = vec![("_ta_root".into(), 0), ("_ta_late_emit_fail".into(), 3)];
        let fids: Vec<_> = (0..4).map(|_| m.declare_func()).collect();
        let mut fn_ranges = vec![(0u32, 0u32); 4];
        for (i, &fid) in fids.iter().enumerate() {
            let st = m.n_ops as u32;
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            if i == 3 {
                fb.op(OP_CALL, TY_I8, 0, 0, 2, 0);
            }
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            fn_ranges[i] = (st, m.n_ops as u32);
        }
        let canon = [0u32, 1, 2, 3];
        let pool = Pool::new(1);
        let (st, mut undo) = run_trace_allocation_module_tracked(
            &pool,
            &mut fns,
            &m,
            &fn_ranges,
            &canon,
            None,
            3,
            OptTarget::Arm64Macos,
            |_| true,
        );
        assert_eq!(st.funcs_customized, 2, "both fid 1 and fid 2 customized before Stage-5");
        assert!(undo.is_active());
        assert!(undo.needs_retained(0), "caller fid 0 of customized fid 1 must be retained");
        assert!(undo.needs_retained(1), "customized callee/caller fid 1 must be retained");
        assert!(undo.needs_retained(2), "customized callee fid 2 must be retained");
        assert!(!undo.needs_retained(3), "untouched fid 3 does not need retention by trace_alloc");
        assert_ne!(
            fns[2].as_ref().unwrap().params.iter().map(|p| p.0).collect::<Vec<_>>(),
            vec![AbiReg::Gpr(0), AbiReg::Gpr(1)],
            "pre-condition: fid 2 received custom ABI before late fallback"
        );

        // Simulate Stage 5: fids 0, 1, 2 compiled natively (`Some`), while fid 3 fell back (`None`)!
        let dummy_nf = NativeFn {
            words: vec![0xD65F_03C0],
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: Default::default(),
            call_sites: Vec::new(),
        };
        let native = vec![Some(dummy_nf.clone()), Some(dummy_nf.clone()), Some(dummy_nf), None];
        let dirty = undo.revert_for_stencil_fallbacks(&mut fns, &m, &fn_ranges, &native);
        assert_eq!(dirty, vec![1, 2], "must dirty reverted callee fid 2 and its caller fid 1");

        // Fid 2 MUST now be back on standard AAPCS64 (`Gpr(0), Gpr(1)` -> `Gpr(0)`) AND SSA-valid!
        let f2 = fns[2].as_ref().unwrap();
        f2.verify().expect("reverted fid 2 SSA valid");
        assert_eq!(
            f2.params.iter().map(|p| p.0).collect::<Vec<_>>(),
            vec![AbiReg::Gpr(0), AbiReg::Gpr(1)]
        );
        assert_eq!(
            extract_uniform_ret_shape(f2).unwrap().iter().map(|&(r, _)| r).collect::<Vec<_>>(),
            vec![AbiReg::Gpr(0)]
        );

        // Caller fid 1's `Call(Direct(2))` MUST ALSO be reverted to standard `Gpr(0), Gpr(1)` -> `Gpr(0)`!
        let f1 = fns[1].as_ref().unwrap();
        f1.verify().expect("reverted caller fid 1 SSA valid");
        let call2 = f1
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find_map(|i| match i {
                Inst::Call(ci) if ci.target == CallTarget::Direct(2) => Some(ci),
                _ => None,
            })
            .expect("fid 1 calls fid 2");
        assert_eq!(
            call2.args.iter().map(|a| a.0).collect::<Vec<_>>(),
            vec![AbiReg::Gpr(0), AbiReg::Gpr(1)]
        );
        assert_eq!(call2.rets.iter().map(|r| r.0).collect::<Vec<_>>(), vec![AbiReg::Gpr(0)]);

        // Second call is an idempotent no-op (fixed point reached!).
        assert!(undo.revert_for_stencil_fallbacks(&mut fns, &m, &fn_ranges, &native).is_empty());
    }

    /// Wave 133 `P2-3` upgrade: `Inst::IntBinImm { ty: Ty::I128, op: Shl | LShr }` is natively
    /// supported by `isel.rs::select_i128_bin_imm` and MUST NOT trigger `may_arm64_backend_bailout`,
    /// whereas unsupported `Inst::IntBin { ty: Ty::I128, op: UDiv }` MUST trigger it.
    #[test]
    fn wave133_i128_imm_shift_not_false_bailout() {
        let mut f_ok = SsaFn::new(0, "_i128_shl_imm".into());
        let b0 = f_ok.new_block();
        let x = f_ok.new_val(Ty::I128);
        let y = f_ok.new_val(Ty::I128);
        let z = f_ok.new_val(Ty::I128);
        f_ok.params.push((AbiReg::Gpr(0), Ty::I128, x));
        f_ok.blocks[b0.index()].insts.extend([
            Inst::Param { dst: x, ty: Ty::I128, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: y, ty: Ty::I128, op: IntBinOp::Shl, lhs: x, imm: 5 },
            Inst::IntBinImm { dst: z, ty: Ty::I128, op: IntBinOp::LShr, lhs: y, imm: 3 },
        ]);
        f_ok.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I128, z)]);
        assert!(!may_arm64_backend_bailout(&f_ok));

        let mut f_bad = SsaFn::new(1, "_i128_udiv".into());
        let bb = f_bad.new_block();
        let a = f_bad.new_val(Ty::I128);
        let b = f_bad.new_val(Ty::I128);
        let q = f_bad.new_val(Ty::I128);
        f_bad.params.extend([(AbiReg::Gpr(0), Ty::I128, a), (AbiReg::Gpr(2), Ty::I128, b)]);
        f_bad.blocks[bb.index()].insts.extend([
            Inst::Param { dst: a, ty: Ty::I128, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::I128, reg: AbiReg::Gpr(2) },
            Inst::IntBin { dst: q, ty: Ty::I128, op: IntBinOp::UDiv, lhs: a, rhs: b },
        ]);
        f_bad.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I128, q)]);
        assert!(may_arm64_backend_bailout(&f_bad));
    }

    /// Wave 133 `P2-3` upgrade: downstream standard-ABI forwarding & return-passthrough affinity
    /// keeps non-cluster-forwarding args & call-passthrough returns on standard `Gpr(0)` (avoiding
    /// wasted `mov x0, x4` / `mov x4, x0` and preserving tail calls!), while a pure leaf sibling
    /// still gets full depth-disjoint `x4..x8` banks.
    #[test]
    fn wave133_downstream_forwarding_and_ipra_leaf_disjoint() {
        // fid 0 (exported root): calls fid 1 (forwards arg to non-eligible fid 3) & fid 2 (leaf)
        // fid 3 (exported standard-ABI target): non-eligible!
        let mut f0 = SsaFn::new(0, "_w133_root".into());
        f0.is_exported = true;
        {
            let b0 = f0.new_block();
            let a = f0.new_val(Ty::I64);
            let b = f0.new_val(Ty::I64);
            let r1 = f0.new_val(Ty::I64);
            let r2 = f0.new_val(Ty::I64);
            let sum = f0.new_val(Ty::I64);
            f0.params.extend([(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)]);
            f0.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, a)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
            ]);
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        }

        // fid 1: internal wrapper forwarding its param `x` directly to exported fid 3 and returning
        // fid 3's result directly (`bl fid3; ret`).
        let mut f1 = SsaFn::new(1, "_w133_fwd_wrapper".into());
        {
            let b0 = f1.new_block();
            let x = f1.new_val(Ty::I64);
            let r = f1.new_val(Ty::I64);
            f1.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f1.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        // fid 2: pure internal leaf `|y| y + 9` — MUST get depth-disjoint return reg (`>= x4`)!
        let mut f2 = SsaFn::new(2, "_w133_pure_leaf".into());
        {
            let b0 = f2.new_block();
            let y = f2.new_val(Ty::I64);
            let res = f2.new_val(Ty::I64);
            f2.params.push((AbiReg::Gpr(0), Ty::I64, y));
            f2.blocks[b0.index()].insts.extend([
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: y, imm: 9 },
            ]);
            f2.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        }

        // fid 3: exported standard-ABI callee.
        let mut f3 = SsaFn::new(3, "_w133_exported_sink".into());
        f3.is_exported = true;
        {
            let b0 = f3.new_block();
            let x = f3.new_val(Ty::I64);
            let res = f3.new_val(Ty::I64);
            f3.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f3.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 1 },
            ]);
            f3.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        }

        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let canon = [0u32, 1, 2, 3];
        let exports = [0u32, 3];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        // fid 1 forwards param 0 -> fid 3 (Gpr(0)) AND returns fid 3's Gpr(0) directly -> MUST keep
        // standard Gpr(0) -> Gpr(0) (not customized, zero redundant `mov x0, x4` / `mov x4, x0`!).
        assert!(
            !plan.custom_abis.contains_key(&1),
            "downstream-forwarding wrapper fid 1 must stay Gpr(0)->Gpr(0): {:?}",
            plan.custom_abis.get(&1)
        );
        // fid 2 (pure leaf) takes caller's `b` (passthrough `Gpr(1)`) and returns in disjoint `>= 4`!
        let cabi2 = plan.custom_abis.get(&2).expect("pure leaf fid 2 must be customized");
        assert_eq!(cabi2.param_regs, vec![AbiReg::Gpr(1)], "fid 2 matches caller's b in x1");
        assert!(
            matches!(cabi2.ret_regs.as_slice(), [AbiReg::Gpr(r)] if *r >= 4),
            "pure leaf fid 2 must return in depth-disjoint bank >= x4, got {:?}",
            cabi2.ret_regs
        );
    }

    /// Wave 133 `P2-3` live Apple Silicon M5 `MAP_JIT` test: verifies that a caller with `> 256`
    /// blocks (previously excluded!) calling a pure leaf helper receives full depth-disjoint
    /// `x4..x8` custom ABI + real ARM64 IPRA and executes bit-exact on M5 silicon!
    #[test]
    fn wave133_widened_caller_caps_and_ipra_leaf_disjoint_live_m5_jit() {
        let mut f_root = SsaFn::new(0, "_w133_big_caller".into());
        f_root.is_exported = true;
        {
            // Build a 270-block chain (> old 256-block cap, <= new 1024-block cap).
            let mut bbs = Vec::with_capacity(270);
            for _ in 0..270 {
                bbs.push(f_root.new_block());
            }
            let a = f_root.new_val(Ty::I64);
            let b = f_root.new_val(Ty::I64);
            let r = f_root.new_val(Ty::I64);
            let out = f_root.new_val(Ty::I64);
            f_root.params.extend([(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)]);
            f_root.blocks[bbs[0].index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ]);
            for bi in 0..269 {
                f_root.blocks[bbs[bi].index()].term = Terminator::Jump(bbs[bi + 1]);
            }
            f_root.blocks[bbs[269].index()].insts.extend([
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: r },
            ]);
            f_root.blocks[bbs[269].index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        let mut f_leaf = SsaFn::new(1, "_w133_leaf_mul".into());
        {
            let b0 = f_leaf.new_block();
            let y = f_leaf.new_val(Ty::I64);
            let prod = f_leaf.new_val(Ty::I64);
            f_leaf.params.push((AbiReg::Gpr(0), Ty::I64, y));
            f_leaf.blocks[b0.index()].insts.extend([
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: y, imm: 13 },
            ]);
            f_leaf.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, prod)]);
        }

        let mut fns = vec![Some(f_root), Some(f_leaf)];
        let canon = [0u32, 1];
        let exports = [0u32];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        let cabi = plan
            .custom_abis
            .get(&1)
            .expect("270-block caller must allow leaf fid 1 to receive custom trace ABI");
        assert_eq!(cabi.param_regs, vec![AbiReg::Gpr(1)], "matches caller b in x1");
        assert!(matches!(cabi.ret_regs.as_slice(), [AbiReg::Gpr(r)] if *r >= 4));
        let st = apply_trace_allocation(&mut fns, &canon, &plan);
        assert_eq!(st.funcs_customized, 1);
        verify_trace_rewritten_module(&fns, &canon, &exports, &[], &plan).expect("SSA valid");

        let (_natives, jit) = compile_and_jit_with_ipra(&fns, &canon);
        let run: extern "C" fn(u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w133_big_caller")).unwrap() as usize)
        };
        assert_eq!(run(100, 7), 100 + 7 * 13);
        assert_eq!(run(42, 19), 42 + 19 * 13);
    }

    /// Wave 134 (`P2-3 x P2-1`): PGO-hot caller with a modest sample count (even with a shifted
    /// Cargo crate disambiguator hash!) MUST strictly beat an unprofiled depth-2 loop caller in
    /// pass-through register affinity & cluster scoring, AND multi-caller votes accumulate!
    #[test]
    fn wave134_pgo_hot_caller_beats_cold_loop_and_stripped_disambiguator() {
        // fid 0: PGO-hot caller with Cargo v0 disambiguator `CsABCDEF12_`, forwarding `x3` -> fid 2.
        let mut f_hot = SsaFn::new(0, "_RNvCsABCDEF12_4demo10hot_caller".into());
        f_hot.is_exported = true;
        {
            let b0 = f_hot.new_block();
            let a = f_hot.new_val(Ty::I64);
            let b = f_hot.new_val(Ty::I64);
            let c = f_hot.new_val(Ty::I64);
            let d = f_hot.new_val(Ty::I64);
            let r = f_hot.new_val(Ty::I64);
            let out = f_hot.new_val(Ty::I64);
            f_hot.params.extend([
                (AbiReg::Gpr(0), Ty::I64, a),
                (AbiReg::Gpr(1), Ty::I64, b),
                (AbiReg::Gpr(2), Ty::I64, c),
                (AbiReg::Gpr(3), Ty::I64, d),
            ]);
            f_hot.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: c, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: d, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, d)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: r },
            ]);
            f_hot.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        // fid 1: unprofiled cold caller in a depth-2 loop forwarding `x1` -> fid 2.
        // Previously `10^2 = 100` beat `5 * 16 = 80`; Wave 134 PGO hierarchy MUST let fid 0 win!
        let mut f_cold_loop = SsaFn::new(1, "_RNvCsABCDEF12_4demo14cold_loop_call".into());
        f_cold_loop.is_exported = true;
        {
            let b0 = f_cold_loop.new_block();
            f_cold_loop.blocks[b0.index()].loop_depth = 2;
            let a = f_cold_loop.new_val(Ty::I64);
            let b = f_cold_loop.new_val(Ty::I64);
            let r = f_cold_loop.new_val(Ty::I64);
            f_cold_loop
                .params
                .extend([(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)]);
            f_cold_loop.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f_cold_loop.blocks[b0.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        // fid 2: internal leaf callee with shifted disambiguator in profile.
        let mut f_leaf = SsaFn::new(2, "_RNvCsABCDEF12_4demo9hot_leaf0".into());
        {
            let b0 = f_leaf.new_block();
            let x = f_leaf.new_val(Ty::I64);
            let y = f_leaf.new_val(Ty::I64);
            f_leaf.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f_leaf.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: y, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 7 },
            ]);
            f_leaf.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, y)]);
        }

        // Profile recorded with a DIFFERENT Cargo disambiguator `Cs99999999_` and only 5 samples!
        let mut prof = ProfileData::new();
        prof.record_sample("_RNvCs99999999_4demo10hot_caller", 5);
        prof.record_sample("_RNvCs99999999_4demo9hot_leaf0", 5);
        prof.record_call_edge(
            "_RNvCs99999999_4demo10hot_caller",
            "_RNvCs99999999_4demo9hot_leaf0",
            5,
            false,
        );
        prof.finalize();

        let fns = vec![Some(f_hot), Some(f_cold_loop), Some(f_leaf)];
        let canon = [0u32, 1, 2];
        let exports = [0u32, 1];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            None,
            Some(&prof),
            &TraceAllocConfig::default(),
        );
        let cabi = plan.custom_abis.get(&2).expect("hot leaf fid 2 must be customized");
        assert_eq!(
            cabi.param_regs,
            vec![AbiReg::Gpr(3)],
            "PGO-hot caller's x3 (count=5, stripped disambiguator) must beat cold depth-2 loop x1!"
        );
        assert!(
            matches!(cabi.ret_regs.as_slice(), [AbiReg::Gpr(r)] if *r >= 4),
            "hot caller keeps x0 live across call -> return must stay disjoint >= x4, got {:?}",
            cabi.ret_regs
        );
        assert_eq!(plan.pgo_hot_funcs_customized, 1);
    }

    /// Wave 134: exact intra-caller live-across-call liveness + caller return-forwarding affinity,
    /// verified LIVE on Apple Silicon M5 `MAP_JIT` with real IPRA:
    /// - `leaf_fwd(b)` whose caller does NOT keep `x0` live and returns `leaf_fwd(b)` directly
    ///   matches `b` in `x1` AND keeps `ret = Gpr(0)` (zero `mov x0, x4` before `ret`!).
    /// - `leaf_keep(b)` whose caller keeps `a` (`x0`) live across the call returns in disjoint `>= x4`.
    #[test]
    fn wave134_exact_live_across_call_and_return_forwarding_live_m5_jit() {
        // fid 0: `caller_fwd(a: x0, b: x1) -> x0` computes `leaf_fwd(b)` and returns it directly!
        // `a` (`x0`) is DEAD across the call -> `live_conflict_weight[0] == 0`!
        let mut f0 = SsaFn::new(0, "_w134_caller_fwd".into());
        f0.is_exported = true;
        {
            let b0 = f0.new_block();
            let a = f0.new_val(Ty::I64);
            let b = f0.new_val(Ty::I64);
            let r = f0.new_val(Ty::I64);
            f0.params.extend([(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)]);
            f0.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        // fid 1: `caller_keep(a: x0, b: x1) -> x0` keeps `a` LIVE across `leaf_keep(b)`!
        let mut f1 = SsaFn::new(1, "_w134_caller_keep".into());
        f1.is_exported = true;
        {
            let b0 = f1.new_block();
            let a = f1.new_val(Ty::I64);
            let b = f1.new_val(Ty::I64);
            let r = f1.new_val(Ty::I64);
            let out = f1.new_val(Ty::I64);
            f1.params.extend([(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)]);
            f1.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: r },
            ]);
            f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        let mk_leaf = |fid: u32, name: &str, k: u64| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let x = f.new_val(Ty::I64);
            let res = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: k },
            ]);
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
            f
        };

        let mut fns = vec![
            Some(f0),
            Some(f1),
            Some(mk_leaf(2, "_w134_leaf_fwd", 11)),
            Some(mk_leaf(3, "_w134_leaf_keep", 19)),
        ];
        let canon = [0u32, 1, 2, 3];
        let exports = [0u32, 1];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        let c_fwd = plan.custom_abis.get(&2).expect("leaf_fwd customized on param x1");
        assert_eq!(c_fwd.param_regs, vec![AbiReg::Gpr(1)]);
        assert_eq!(
            c_fwd.ret_regs,
            vec![AbiReg::Gpr(0)],
            "dead x0 + direct caller return forwarding must keep ret in x0 (zero mov x0, x4!)"
        );
        let c_keep = plan.custom_abis.get(&3).expect("leaf_keep customized");
        assert_eq!(c_keep.param_regs, vec![AbiReg::Gpr(1)]);
        assert!(
            matches!(c_keep.ret_regs.as_slice(), [AbiReg::Gpr(r)] if *r >= 4),
            "live x0 across call must push leaf_keep ret into disjoint >= x4, got {:?}",
            c_keep.ret_regs
        );

        apply_trace_allocation(&mut fns, &canon, &plan);
        verify_trace_rewritten_module(&fns, &canon, &exports, &[], &plan).expect("SSA valid");
        let (_natives, jit) = compile_and_jit_with_ipra(&fns, &canon);
        let run_fwd: extern "C" fn(u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w134_caller_fwd")).unwrap() as usize)
        };
        let run_keep: extern "C" fn(u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w134_caller_keep")).unwrap() as usize)
        };
        assert_eq!(run_fwd(999, 31), 42);
        assert_eq!(run_keep(100, 5), 124);
    }

    /// Wave 134: IPRA-aligned `can_return` unlocks panic-guarded Rust leaves (`!NO_UNWIND` with
    /// cold `!can_return` `Ext` panic call -> `Trap` and zero `lpad`), while transitive IPRA-opaque
    /// wrappers (calling a returning `Ext` helper) stay on standard return registers (no churn!).
    #[test]
    fn wave134_panic_guarded_leaf_unlocked_and_transitive_opaque_pinned_live_m5_jit() {
        // fid 0 (exported root): calls fid 1 (panic-guarded leaf) AND fid 2 (transitive opaque).
        let mut f0 = SsaFn::new(0, "_w134_ipra_root".into());
        f0.is_exported = true;
        {
            let b0 = f0.new_block();
            let a = f0.new_val(Ty::I64);
            let b = f0.new_val(Ty::I64);
            let r1 = f0.new_val(Ty::I64);
            let r2 = f0.new_val(Ty::I64);
            let s1 = f0.new_val(Ty::I64);
            let out = f0.new_val(Ty::I64);
            f0.params.extend([(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)]);
            f0.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: a },
            ]);
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        // fid 1: panic-guarded leaf (`if y == 9999 { Ext(0)(y); Trap } else { y * 3 }`).
        // Has `!NO_UNWIND` in `fn_attrs` AND an `Ext(0)` call in its cold `!can_return` block!
        let mut f1 = SsaFn::new(1, "_w134_panic_leaf".into());
        {
            let b0 = f1.new_block();
            let b_panic = f1.new_block();
            let b_ok = f1.new_block();
            let y = f1.new_val(Ty::I64);
            let res = f1.new_val(Ty::I64);
            f1.params.push((AbiReg::Gpr(0), Ty::I64, y));
            f1.blocks[b0.index()]
                .insts
                .push(Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(0) });
            f1.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: y,
                imm: 9999,
                then_bb: b_panic,
                else_bb: b_ok,
            };
            f1.blocks[b_panic.index()].is_cold = true;
            f1.blocks[b_panic.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, y)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })));
            f1.blocks[b_panic.index()].term = Terminator::Trap;
            f1.blocks[b_ok.index()]
                .insts
                .push(Inst::IntBinImm { dst: res, ty: Ty::I64, op: IntBinOp::Mul, lhs: y, imm: 3 });
            f1.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        }

        // fid 2: transitive IPRA-opaque wrapper calling fid 3 (which makes a returning `Ext(0)`).
        let mut f2 = SsaFn::new(2, "_w134_mid_opaque".into());
        {
            let b0 = f2.new_block();
            let y = f2.new_val(Ty::I64);
            let r = f2.new_val(Ty::I64);
            let out = f2.new_val(Ty::I64);
            f2.params.push((AbiReg::Gpr(0), Ty::I64, y));
            f2.blocks[b0.index()].insts.extend([
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, y)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBinImm { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: r, imm: 1 },
            ]);
            f2.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        // fid 3: exported helper that makes a returning `Ext(0)` call (IPRA-opaque!).
        let mut f3 = SsaFn::new(3, "_w134_ext_opaque".into());
        f3.is_exported = true;
        {
            let b0 = f3.new_block();
            let y = f3.new_val(Ty::I64);
            let r = f3.new_val(Ty::I64);
            f3.params.push((AbiReg::Gpr(0), Ty::I64, y));
            f3.blocks[b0.index()].insts.extend([
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, y)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f3.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let canon = [0u32, 1, 2, 3];
        let exports = [0u32, 3];
        // Explicitly mark fid 1 as `!NO_UNWIND` (default `bits: 0`)!
        let attrs = [FnAttrs::default(); 4];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            Some(&attrs),
            None,
            &TraceAllocConfig::default(),
        );
        // fid 1 MUST be unlocked AND get depth-disjoint return reg (`>= x4`) despite cold Ext panic!
        let c1 = plan.custom_abis.get(&1).expect("panic-guarded zero-lpad leaf must be unlocked");
        assert_eq!(c1.param_regs, vec![AbiReg::Gpr(1)], "matches caller b in x1 (ignoring cold panic)");
        assert!(
            matches!(c1.ret_regs.as_slice(), [AbiReg::Gpr(r)] if *r >= 4),
            "panic-guarded leaf is IPRA-clear -> disjoint ret >= x4, got {:?}",
            c1.ret_regs
        );
        // fid 2 is transitively IPRA-opaque -> MUST keep standard return `Gpr(0)` (no churn!).
        if let Some(c2) = plan.custom_abis.get(&2) {
            assert_eq!(
                c2.ret_regs,
                vec![AbiReg::Gpr(0)],
                "transitive IPRA-opaque wrapper must pin standard ret Gpr(0)"
            );
        }

        // Execute fid 0 -> fid 1 LIVE on M5 (with fid 3 replaced by pure body for standalone JIT).
        let f3_mut = fns[3].as_mut().unwrap();
        f3_mut.blocks[0].insts.truncate(1);
        let y3 = f3_mut.params[0].2;
        let r3 = f3_mut.new_val(Ty::I64);
        f3_mut.blocks[0].insts.push(Inst::IntBinImm {
            dst: r3,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: y3,
            imm: 5,
        });
        f3_mut.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r3)]);
        // Replace cold Ext(0) call in fid 1 with Trap-only check after verifying plan above, or JIT
        // with dummy import? `compile_and_jit_with_ipra` doesn't add imports, so use `Trap` in JIT.
        fns[1].as_mut().unwrap().blocks[1].insts.clear();
        apply_trace_allocation(&mut fns, &canon, &plan);
        verify_trace_rewritten_module(&fns, &canon, &exports, &[], &plan).expect("SSA valid");
        let (_natives, jit) = compile_and_jit_with_ipra(&fns, &canon);
        let run: extern "C" fn(u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w134_ipra_root")).unwrap() as usize)
        };
        assert_eq!(run(10, 7), 10 + 7 * 3 + (7 + 5 + 1));
    }

    /// Wave 134: `is_trace_caller_native_safe` unlocks NEON `V128` callers (like `hashbrown` SIMD
    /// table probes!) to invoke customized scalar leaf helpers with full ARM64 IPRA, verified LIVE
    /// on Apple Silicon M5 `MAP_JIT`!
    #[test]
    fn wave134_simd_v128_caller_unlocks_scalar_leaf_live_m5_jit() {
        let mut f_simd = SsaFn::new(0, "_w134_simd_caller".into());
        f_simd.is_exported = true;
        {
            let b0 = f_simd.new_block();
            let a = f_simd.new_val(Ty::I64);
            let b = f_simd.new_val(Ty::I64);
            let v1 = f_simd.new_val(Ty::V128);
            let v2 = f_simd.new_val(Ty::V128);
            let vsum = f_simd.new_val(Ty::V128);
            let lane0 = f_simd.new_val(Ty::I64);
            let leaf_r = f_simd.new_val(Ty::I64);
            let t1 = f_simd.new_val(Ty::I64);
            let out = f_simd.new_val(Ty::I64);
            f_simd.params.extend([(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)]);
            f_simd.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::VecSplat { dst: v1, elem: VecElem::I64, src: a },
                Inst::VecConst { dst: v2, lo: 3, hi: 0 },
                Inst::VecBin { dst: vsum, elem: VecElem::I64, op: VecBinOp::Add, lhs: v1, rhs: v2 },
                Inst::VecExtract {
                    dst: lane0,
                    dst_ty: Ty::I64,
                    elem: VecElem::I64,
                    vec: vsum,
                    lane: 0,
                },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, leaf_r)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: lane0, rhs: leaf_r },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: a },
            ]);
            f_simd.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        let mut f_leaf = SsaFn::new(1, "_w134_scalar_leaf".into());
        {
            let b0 = f_leaf.new_block();
            let y = f_leaf.new_val(Ty::I64);
            let res = f_leaf.new_val(Ty::I64);
            f_leaf.params.push((AbiReg::Gpr(0), Ty::I64, y));
            f_leaf.blocks[b0.index()].insts.extend([
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: res, ty: Ty::I64, op: IntBinOp::Mul, lhs: y, imm: 5 },
            ]);
            f_leaf.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        }

        let mut fns = vec![Some(f_simd), Some(f_leaf)];
        let canon = [0u32, 1];
        let exports = [0u32];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        let cabi = plan
            .custom_abis
            .get(&1)
            .expect("NEON V128 caller must unlock scalar leaf fid 1 for custom trace ABI");
        assert_eq!(cabi.param_regs, vec![AbiReg::Gpr(1)]);
        assert!(matches!(cabi.ret_regs.as_slice(), [AbiReg::Gpr(r)] if *r >= 4));
        apply_trace_allocation(&mut fns, &canon, &plan);
        verify_trace_rewritten_module(&fns, &canon, &exports, &[], &plan).expect("SSA valid");

        let (_natives, jit) = compile_and_jit_with_ipra(&fns, &canon);
        let run: extern "C" fn(u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w134_simd_caller")).unwrap() as usize)
        };
        assert_eq!(run(10, 4), (10 + 3) + (4 * 5) + 10);
        assert_eq!(run(100, 9), (100 + 3) + (9 * 5) + 100);
    }

    /// Wave 135: verifies BOTH:
    /// 1. Self-return passthrough (`ret_from_param`): `f_layout(elem, align, len) -> (size, align)`
    ///    receives `align` in caller's `x2` AND returns `ret[1]` in `x2` (zero internal `mov`!).
    /// 2. Downstream standard-ABI fanout: multi-site outgoing standard-ABI calls forwarding `p0`
    ///    into `x0` outweigh a single caller passthrough from `x2`!
    #[test]
    fn wave135_self_return_passthrough_and_downstream_fanout_live_m5_jit() {
        let mut f_root = SsaFn::new(0, "_w135_layout_root".into());
        f_root.is_exported = true;
        {
            let b0 = f_root.new_block();
            let a = f_root.new_val(Ty::I64);
            let b = f_root.new_val(Ty::I64);
            let align = f_root.new_val(Ty::I64);
            let sz = f_root.new_val(Ty::I64);
            let al_out = f_root.new_val(Ty::I64);
            let sum = f_root.new_val(Ty::I64);
            f_root.params.extend([
                (AbiReg::Gpr(0), Ty::I64, a),
                (AbiReg::Gpr(1), Ty::I64, b),
                (AbiReg::Gpr(2), Ty::I64, align),
            ]);
            f_root.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: align, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::I64, a),
                        (AbiReg::Gpr(1), Ty::I64, align),
                        (AbiReg::Gpr(2), Ty::I64, b),
                    ],
                    rets: vec![
                        (AbiReg::Gpr(0), Ty::I64, sz),
                        (AbiReg::Gpr(1), Ty::I64, al_out),
                    ],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: sz, rhs: al_out },
            ]);
            f_root.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        }

        // fid 1: `layout_array(elem, align, len) -> (elem * len, align)` — `ret[1]` == `param[1]`.
        let mut f_layout = SsaFn::new(1, "_w135_layout_array".into());
        {
            let b0 = f_layout.new_block();
            let elem = f_layout.new_val(Ty::I64);
            let align = f_layout.new_val(Ty::I64);
            let len = f_layout.new_val(Ty::I64);
            let prod = f_layout.new_val(Ty::I64);
            f_layout.params.extend([
                (AbiReg::Gpr(0), Ty::I64, elem),
                (AbiReg::Gpr(1), Ty::I64, align),
                (AbiReg::Gpr(2), Ty::I64, len),
            ]);
            f_layout.blocks[b0.index()].insts.extend([
                Inst::Param { dst: elem, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: align, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: elem, rhs: len },
            ]);
            f_layout.blocks[b0.index()].term = Terminator::Ret(vec![
                (AbiReg::Gpr(0), Ty::I64, prod),
                (AbiReg::Gpr(1), Ty::I64, align),
            ]);
        }

        // fid 2: exported caller passing `x2` into `fid 3` (`_w135_fanout`).
        let mut f_fan_root = SsaFn::new(2, "_w135_fan_root".into());
        f_fan_root.is_exported = true;
        {
            let b0 = f_fan_root.new_block();
            let x0 = f_fan_root.new_val(Ty::I64);
            let x1 = f_fan_root.new_val(Ty::I64);
            let x2 = f_fan_root.new_val(Ty::I64);
            let res = f_fan_root.new_val(Ty::I64);
            f_fan_root.params.extend([
                (AbiReg::Gpr(0), Ty::I64, x0),
                (AbiReg::Gpr(1), Ty::I64, x1),
                (AbiReg::Gpr(2), Ty::I64, x2),
            ]);
            f_fan_root.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: x2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, x2)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, res)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f_fan_root.blocks[b0.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        }

        // fid 3: forwards `p0` into `x0` at TWO outgoing standard-ABI calls (`Ext(0)`), plus a
        // dummy `p1` unused -> downstream 2× cost in `x0` must beat 1× caller passthrough in `x2`!
        let mut f_fanout = SsaFn::new(3, "_w135_fanout".into());
        {
            let b0 = f_fanout.new_block();
            let p0 = f_fanout.new_val(Ty::I64);
            let r1 = f_fanout.new_val(Ty::I64);
            let r2 = f_fanout.new_val(Ty::I64);
            let sum = f_fanout.new_val(Ty::I64);
            f_fanout.params.push((AbiReg::Gpr(0), Ty::I64, p0));
            f_fanout.blocks[b0.index()].insts.extend([
                Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, p0)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, p0)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
            ]);
            f_fanout.blocks[b0.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        }

        let fns_all = vec![Some(f_root), Some(f_layout), Some(f_fan_root), Some(f_fanout)];
        let canon = [0u32, 1, 2, 3];
        let exports = [0u32, 2];
        let plan = plan_trace_allocation(
            &fns_all,
            &canon,
            &exports,
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        let c1 = plan.custom_abis.get(&1).expect("f_layout must be customized");
        assert_eq!(c1.param_regs[1], AbiReg::Gpr(2), "align must arrive directly in x2");
        assert_eq!(
            c1.ret_regs[1],
            AbiReg::Gpr(2),
            "ret_from_param must return align directly in x2 (zero internal mov!)"
        );
        assert!(
            !plan.custom_abis.contains_key(&3),
            "2x downstream Ext(x0) fanout must beat 1x caller passthrough from x2"
        );

        // Live Apple M5 MAP_JIT execution on the layout cluster (fids 0 & 1).
        let mut fns_jit = vec![fns_all[0].clone(), fns_all[1].clone()];
        let plan_jit = plan_trace_allocation(
            &fns_jit,
            &[0, 1],
            &[0],
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        apply_trace_allocation(&mut fns_jit, &[0, 1], &plan_jit);
        verify_trace_rewritten_module(&fns_jit, &[0, 1], &[0], &[], &plan_jit).expect("SSA valid");
        let (_natives, jit) = compile_and_jit_with_ipra(&fns_jit, &[0, 1]);
        let run: extern "C" fn(u64, u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w135_layout_root")).unwrap() as usize)
        };
        assert_eq!(run(8, 12, 16), 8 * 12 + 16);
        assert_eq!(run(24, 5, 64), 24 * 5 + 64);
    }

    /// Wave 135: verifies BOTH:
    /// 1. Unlocking internal outgoing `lpad` while keeping incoming `lpad` strictly quarantined.
    /// 2. Chained call return tracking (`g(f(x))`): `consumer` adopts `producer`'s custom return
    ///    GPR directly as its parameter GPR (zero `mov` between calls), live on M5 `MAP_JIT`!
    #[test]
    fn wave135_outgoing_lpad_unlocked_and_chained_call_ret_live_m5_jit() {
        // fid 0: exported root calling `f_mid` (no lpad!) -> `f_consumer` (chained!).
        let mut f_root = SsaFn::new(0, "_w135_chain_root".into());
        f_root.is_exported = true;
        {
            let b0 = f_root.new_block();
            let a = f_root.new_val(Ty::I64);
            let b = f_root.new_val(Ty::I64);
            let mid_r = f_root.new_val(Ty::I64);
            let cons_r = f_root.new_val(Ty::I64);
            let out = f_root.new_val(Ty::I64);
            f_root.params.extend([(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)]);
            f_root.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, mid_r)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, mid_r)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, cons_r)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: cons_r },
            ]);
            f_root.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        // fid 1 (`f_mid`): has an internal outgoing `lpad` calling fid 2 (`f_may_unwind`), NO
        // incoming `lpad` -> MUST be unlocked while fid 2 MUST stay quarantined!
        let mut f_mid = SsaFn::new(1, "_w135_mid_with_out_lpad".into());
        {
            let b0 = f_mid.new_block();
            let b_cont = f_mid.new_block();
            let b_lp = f_mid.new_block();
            let y = f_mid.new_val(Ty::I64);
            let h_r = f_mid.new_val(Ty::I64);
            let res = f_mid.new_val(Ty::I64);
            let exc = f_mid.new_val(Ty::Ptr);
            f_mid.params.push((AbiReg::Gpr(0), Ty::I64, y));
            f_mid.blocks[b0.index()].insts.extend([
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, y)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, h_r)],
                    lpad: Some(b_lp),
                    lpad_catch: false,
                })),
            ]);
            f_mid.blocks[b0.index()].term = Terminator::Jump(b_cont);
            f_mid.blocks[b_cont.index()].insts.push(Inst::IntBinImm {
                dst: res,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: h_r,
                imm: 3,
            });
            f_mid.blocks[b_cont.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
            f_mid.blocks[b_lp.index()]
                .insts
                .push(Inst::Param { dst: exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
            f_mid.blocks[b_lp.index()].term = Terminator::Trap;
        }

        // fid 2 (`f_may_unwind`): called with `lpad: Some(b_lp)` -> MUST stay quarantined!
        let mut f_unwind = SsaFn::new(2, "_w135_incoming_lpad_callee".into());
        {
            let b0 = f_unwind.new_block();
            let v = f_unwind.new_val(Ty::I64);
            let r = f_unwind.new_val(Ty::I64);
            f_unwind.params.push((AbiReg::Gpr(0), Ty::I64, v));
            f_unwind.blocks[b0.index()].insts.extend([
                Inst::Param { dst: v, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: r, ty: Ty::I64, op: IntBinOp::Mul, lhs: v, imm: 2 },
            ]);
            f_unwind.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        // fid 3 (`f_consumer`): immediately consumes `mid_r` from `f_mid`'s custom return reg!
        let mut f_consumer = SsaFn::new(3, "_w135_chained_consumer".into());
        {
            let b0 = f_consumer.new_block();
            let v = f_consumer.new_val(Ty::I64);
            let r = f_consumer.new_val(Ty::I64);
            f_consumer.params.push((AbiReg::Gpr(0), Ty::I64, v));
            f_consumer.blocks[b0.index()].insts.extend([
                Inst::Param { dst: v, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: r, ty: Ty::I64, op: IntBinOp::Add, lhs: v, imm: 10 },
            ]);
            f_consumer.blocks[b0.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        let mut fns = vec![Some(f_root), Some(f_mid), Some(f_unwind), Some(f_consumer)];
        let canon = [0u32, 1, 2, 3];
        let exports = [0u32];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        assert_eq!(
            plan.excluded.get(&2),
            Some(&TraceBoundaryExclusion::MayUnwindOrLandingPad),
            "incoming lpad callee fid 2 MUST stay quarantined!"
        );
        let c1 = plan
            .custom_abis
            .get(&1)
            .expect("outgoing-only lpad callee fid 1 MUST be unlocked!");
        assert_eq!(c1.param_regs, vec![AbiReg::Gpr(1)]);
        let c3 = plan.custom_abis.get(&3).expect("chained consumer fid 3 must be customized");
        assert_eq!(
            c3.param_regs[0], c1.ret_regs[0],
            "chained consumer must adopt producer's exact custom return GPR (zero mov!)"
        );

        apply_trace_allocation(&mut fns, &canon, &plan);
        verify_trace_rewritten_module(&fns, &canon, &exports, &[], &plan).expect("SSA valid");
        let (_natives, jit) = compile_and_jit_with_ipra(&fns, &canon);
        let run: extern "C" fn(u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w135_chain_root")).unwrap() as usize)
        };
        assert_eq!(run(100, 7), 100 + ((7 * 2) + 3 + 10));
        assert_eq!(run(5, 20), 5 + ((20 * 2) + 3 + 10));
    }

    /// Wave 136: verifies internal `has_sret` helpers (`Result`/`Option`/struct returns) are
    /// unlocked with `params[0]` strictly pinned to `AbiReg::Gpr(0)` while `params[1..]` receive
    /// full caller-matched pass-through custom ABIs, verified LIVE on Apple M5 `MAP_JIT`!
    #[test]
    fn wave136_sret_internal_helper_unlocked_and_pinned_gpr0_live_m5_jit() {
        use crate::ir::{SlotId, StackSlot};
        // fid 0 (`_w136_sret_root(a: x0, b: x1, c: x2) -> u64`): allocates 24B stack slot, calls
        // sret helper `fid 1(&mut out, c, a, b)` (swapped args!), reads back `out[0]+out[1]+out[2]`.
        let mut f_root = SsaFn::new(0, "_w136_sret_root".into());
        f_root.is_exported = true;
        {
            let b0 = f_root.new_block();
            let slot = SlotId(f_root.slots.len() as u32);
            f_root.slots.push(StackSlot {
                size: 24,
                align: 8,
                orig_off: u32::MAX,
                escaped: true,
                dead: false,
            });
            let a = f_root.new_val(Ty::I64);
            let b = f_root.new_val(Ty::I64);
            let c = f_root.new_val(Ty::I64);
            let sret_p = f_root.new_val(Ty::Ptr);
            let v0 = f_root.new_val(Ty::I64);
            let v1 = f_root.new_val(Ty::I64);
            let v2 = f_root.new_val(Ty::I64);
            let t0 = f_root.new_val(Ty::I64);
            let sum = f_root.new_val(Ty::I64);
            f_root.params.extend([
                (AbiReg::Gpr(0), Ty::I64, a),
                (AbiReg::Gpr(1), Ty::I64, b),
                (AbiReg::Gpr(2), Ty::I64, c),
            ]);
            f_root.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: c, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::StackAddr { dst: sret_p, slot, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::Ptr, sret_p),
                        (AbiReg::Gpr(1), Ty::I64, c),
                        (AbiReg::Gpr(2), Ty::I64, a),
                        (AbiReg::Gpr(3), Ty::I64, b),
                    ],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Load { dst: v0, ty: Ty::I64, ptr: sret_p, off: 0 },
                Inst::Load { dst: v1, ty: Ty::I64, ptr: sret_p, off: 8 },
                Inst::Load { dst: v2, ty: Ty::I64, ptr: sret_p, off: 16 },
                Inst::IntBin { dst: t0, ty: Ty::I64, op: IntBinOp::Add, lhs: v0, rhs: v1 },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: t0, rhs: v2 },
            ]);
            f_root.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        }

        // fid 1 (`_w136_sret_fill`): `has_sret = true`, writes `(p1 * 3, p2 + 5, p3 * 7)` into `*sret`.
        let mut f_sret = SsaFn::new(1, "_w136_sret_fill".into());
        f_sret.has_sret = true;
        {
            let b0 = f_sret.new_block();
            let sp = f_sret.new_val(Ty::Ptr);
            let p1 = f_sret.new_val(Ty::I64);
            let p2 = f_sret.new_val(Ty::I64);
            let p3 = f_sret.new_val(Ty::I64);
            let w0 = f_sret.new_val(Ty::I64);
            let w1 = f_sret.new_val(Ty::I64);
            let w2 = f_sret.new_val(Ty::I64);
            f_sret.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, sp),
                (AbiReg::Gpr(1), Ty::I64, p1),
                (AbiReg::Gpr(2), Ty::I64, p2),
                (AbiReg::Gpr(3), Ty::I64, p3),
            ]);
            f_sret.blocks[b0.index()].insts.extend([
                Inst::Param { dst: sp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: p2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: p3, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::IntBinImm { dst: w0, ty: Ty::I64, op: IntBinOp::Mul, lhs: p1, imm: 3 },
                Inst::IntBinImm { dst: w1, ty: Ty::I64, op: IntBinOp::Add, lhs: p2, imm: 5 },
                Inst::IntBinImm { dst: w2, ty: Ty::I64, op: IntBinOp::Mul, lhs: p3, imm: 7 },
                Inst::Store { ty: Ty::I64, ptr: sp, off: 0, val: w0 },
                Inst::Store { ty: Ty::I64, ptr: sp, off: 8, val: w1 },
                Inst::Store { ty: Ty::I64, ptr: sp, off: 16, val: w2 },
            ]);
            f_sret.blocks[b0.index()].term = Terminator::Ret(Vec::new());
        }

        let mut fns = vec![Some(f_root), Some(f_sret)];
        let canon = [0u32, 1];
        let exports = [0u32];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        let cabi = plan
            .custom_abis
            .get(&1)
            .expect("internal has_sret helper must be unlocked by Wave 136!");
        assert_eq!(cabi.param_regs[0], AbiReg::Gpr(0), "sret ptr must stay pinned in Gpr(0)!");
        assert_eq!(cabi.param_regs[1], AbiReg::Gpr(2), "p1 (`c`) must arrive directly in x2!");
        assert_eq!(cabi.param_regs[3], AbiReg::Gpr(1), "p3 (`b`) must arrive directly in x1!");
        assert!(cabi.ret_regs.is_empty());

        apply_trace_allocation(&mut fns, &canon, &plan);
        verify_trace_rewritten_module(&fns, &canon, &exports, &[], &plan).expect("SSA valid");
        let (_natives, jit) = compile_and_jit_with_ipra(&fns, &canon);
        let run: extern "C" fn(u64, u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w136_sret_root")).unwrap() as usize)
        };
        assert_eq!(run(10, 4, 7), (7 * 3) + (10 + 5) + (4 * 7));
        assert_eq!(run(100, 9, 2), (2 * 3) + (100 + 5) + (9 * 7));
    }

    /// Wave 136: verifies multi-call sibling live-range partitioning for BOTH GPR (`x4` vs `x5`)
    /// and FPR (`v4` vs `v5`) plus zero-`fmov` caller FPR pass-through, live on Apple M5 `MAP_JIT`!
    #[test]
    fn wave136_multicall_sibling_disjoint_gpr_and_fpr_live_m5_jit() {
        use crate::ir::FltBinOp;
        // fid 0: exported root `(a: x0, b: x1, fx: v0, fy: v1) -> (u64, f64)` calling:
        //  - `r1 = f1(a)` (live across `f2`!)
        //  - `r2 = f2(b)` -> MUST NOT clobber `r1`'s return GPR!
        //  - `fr1 = g1(fy)` (zero-`fmov` pass-through in `v1`, live across `g2`!)
        //  - `fr2 = g2(fx)` -> MUST NOT clobber `fr1`'s return FPR!
        let mut f_root = SsaFn::new(0, "_w136_sibling_root".into());
        f_root.is_exported = true;
        {
            let b0 = f_root.new_block();
            let a = f_root.new_val(Ty::I64);
            let b = f_root.new_val(Ty::I64);
            let fx = f_root.new_val(Ty::F64);
            let fy = f_root.new_val(Ty::F64);
            let r1 = f_root.new_val(Ty::I64);
            let r2 = f_root.new_val(Ty::I64);
            let gsum = f_root.new_val(Ty::I64);
            let fr1 = f_root.new_val(Ty::F64);
            let fr2 = f_root.new_val(Ty::F64);
            let fsum = f_root.new_val(Ty::F64);
            let fbits = f_root.new_val(Ty::I64);
            let out = f_root.new_val(Ty::I64);
            f_root.params.extend([
                (AbiReg::Gpr(0), Ty::I64, a),
                (AbiReg::Gpr(1), Ty::I64, b),
                (AbiReg::Fpr(0), Ty::F64, fx),
                (AbiReg::Fpr(1), Ty::F64, fy),
            ]);
            f_root.blocks[b0.index()].insts.extend([
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: fx, ty: Ty::F64, reg: AbiReg::Fpr(0) },
                Inst::Param { dst: fy, ty: Ty::F64, reg: AbiReg::Fpr(1) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, a)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Fpr(0), Ty::F64, fy)],
                    rets: vec![(AbiReg::Fpr(0), Ty::F64, fr1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(4),
                    args: vec![(AbiReg::Fpr(0), Ty::F64, fx)],
                    rets: vec![(AbiReg::Fpr(0), Ty::F64, fr2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: gsum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
                Inst::FltBin { dst: fsum, ty: Ty::F64, op: FltBinOp::FAdd, lhs: fr1, rhs: fr2 },
                Inst::FltToInt { dst: fbits, src_ty: Ty::F64, dst_ty: Ty::I64, signed: true, src: fsum },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: gsum, rhs: fbits },
            ]);
            f_root.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        let mk_gpr_leaf = |fid: u32, name: &str, k: u64| {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: y, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, imm: k },
            ]);
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, y)]);
            f
        };
        let mk_fpr_leaf = |fid: u32, name: &str, scale: f64| {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let x = f.new_val(Ty::F64);
            let c = f.new_val(Ty::F64);
            let y = f.new_val(Ty::F64);
            f.params.push((AbiReg::Fpr(0), Ty::F64, x));
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::F64, reg: AbiReg::Fpr(0) },
                Inst::Const { dst: c, ty: Ty::F64, val: scale.to_bits() },
                Inst::FltBin { dst: y, ty: Ty::F64, op: FltBinOp::FMul, lhs: x, rhs: c },
            ]);
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F64, y)]);
            f
        };

        let mut fns = vec![
            Some(f_root),
            Some(mk_gpr_leaf(1, "_w136_sib_g1", 3)),
            Some(mk_gpr_leaf(2, "_w136_sib_g2", 5)),
            Some(mk_fpr_leaf(3, "_w136_sib_f1", 2.0)),
            Some(mk_fpr_leaf(4, "_w136_sib_f2", 4.0)),
        ];
        let canon = [0u32, 1, 2, 3, 4];
        let exports = [0u32];
        let plan = plan_trace_allocation(
            &fns,
            &canon,
            &exports,
            &[],
            None,
            None,
            &TraceAllocConfig::default(),
        );
        let c1 = plan.custom_abis.get(&1).expect("fid 1 customized");
        let c2 = plan.custom_abis.get(&2).expect("fid 2 customized");
        let c3 = plan.custom_abis.get(&3).expect("fid 3 customized");
        let c4 = plan.custom_abis.get(&4).expect("fid 4 customized");
        assert_ne!(
            c1.ret_regs[0], c2.ret_regs[0],
            "sibling GPR callees MUST return in disjoint registers (no caller spill of r1!)"
        );
        assert_eq!(
            c3.param_regs[0],
            AbiReg::Fpr(1),
            "FPR caller pass-through must deliver fy directly in v1 (zero fmov!)"
        );
        assert_ne!(
            c3.ret_regs[0], c4.ret_regs[0],
            "sibling FPR callees MUST return in disjoint registers (no caller spill of fr1!)"
        );

        apply_trace_allocation(&mut fns, &canon, &plan);
        verify_trace_rewritten_module(&fns, &canon, &exports, &[], &plan).expect("SSA valid");
        let (_natives, jit) = compile_and_jit_with_ipra(&fns, &canon);
        let run: extern "C" fn(u64, u64, f64, f64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w136_sibling_root")).unwrap() as usize)
        };
        assert_eq!(run(10, 7, 3.0, 5.0), (10 * 3 + 7 * 5) + (5.0 * 2.0 + 3.0 * 4.0) as u64);
        assert_eq!(run(4, 9, 10.0, 6.0), (4 * 3 + 9 * 5) + (6.0 * 2.0 + 10.0 * 4.0) as u64);
    }
}
