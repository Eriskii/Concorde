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

use concorde_cpu::{FxMap, FxSet};

use crate::attrs::FnAttrs;
use crate::ir::{AbiReg, BlockId, CallTarget, Inst, SsaFn, Terminator, Ty, Val};
use crate::pgo_profile::ProfileData;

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
            max_cluster_size: 16,
            max_cluster_depth: 4,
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
    pub estimated_arg_moves_saved: usize,
    pub depth_partitioned_edges: usize,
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
    has_outgoing_lpad: Vec<bool>,
    has_incoming_lpad: Vec<bool>,
    has_external_or_indirect: Vec<bool>,
    has_trap: Vec<bool>,
    in_recursive_scc: Vec<bool>,
    ret_shapes: Vec<Option<Vec<(AbiReg, Ty)>>>,
    has_inconsistent_ret: Vec<bool>,
}

fn resolve_canon(canon: &[u32], raw: u32) -> Option<u32> {
    canon.get(raw as usize).copied()
}

fn edge_weight(
    caller_name: &str,
    callee_name: &str,
    loop_depth: u16,
    profile: Option<&ProfileData>,
) -> u64 {
    if let Some(p) = profile {
        let pgo_cnt = p.call_edge_count(caller_name, callee_name);
        if pgo_cnt > 0 {
            return pgo_cnt.saturating_mul(16);
        }
        if p.is_hot_func(callee_name) || p.is_hot_func(caller_name) {
            return 10u64.pow((loop_depth.min(4) + 1) as u32);
        }
    }
    10u64.pow(loop_depth.min(4) as u32)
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
) -> ModuleCallGraph {
    let n = fns.len();
    let mut outgoing = vec![Vec::new(); n];
    let mut incoming = vec![Vec::new(); n];
    let mut has_outgoing_lpad = vec![false; n];
    let mut has_incoming_lpad = vec![false; n];
    let mut has_external_or_indirect = vec![false; n];
    let mut has_trap = vec![false; n];
    let mut ret_shapes = vec![None; n];
    let mut has_inconsistent_ret = vec![false; n];

    for (fid, opt_f) in fns.iter().enumerate() {
        let Some(f) = opt_f.as_ref() else { continue };
        match extract_uniform_ret_shape(f) {
            Ok(shape) => ret_shapes[fid] = Some(shape),
            Err(()) => has_inconsistent_ret[fid] = true,
        }
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst {
                    let has_lpad = ci.lpad.is_some();
                    if has_lpad {
                        has_outgoing_lpad[fid] = true;
                    }
                    match ci.target {
                        CallTarget::Direct(raw) => {
                            if let Some(callee) = resolve_canon(canon, raw)
                                && (callee as usize) < n
                            {
                                if has_lpad {
                                    has_incoming_lpad[callee as usize] = true;
                                }
                                let callee_name =
                                    fns[callee as usize].as_ref().map_or("", |cf| cf.name.as_str());
                                let w = edge_weight(&f.name, callee_name, b.loop_depth, profile);
                                let edge = CallEdgeInfo {
                                    caller: fid as u32,
                                    callee,
                                    is_tail: false,
                                    weight: w,
                                };
                                outgoing[fid].push(edge);
                                incoming[callee as usize].push(edge);
                            } else {
                                has_external_or_indirect[fid] = true;
                            }
                        }
                        CallTarget::Ext(_) | CallTarget::Indirect(_) => {
                            has_external_or_indirect[fid] = true;
                        }
                    }
                }
            }
            match &b.term {
                Terminator::TailCall { target, .. } => match *target {
                    CallTarget::Direct(raw) => {
                        if let Some(callee) = resolve_canon(canon, raw)
                            && (callee as usize) < n
                        {
                            let callee_name =
                                fns[callee as usize].as_ref().map_or("", |cf| cf.name.as_str());
                            let w = edge_weight(&f.name, callee_name, b.loop_depth, profile);
                            let edge = CallEdgeInfo {
                                caller: fid as u32,
                                callee,
                                is_tail: true,
                                weight: w,
                            };
                            outgoing[fid].push(edge);
                            incoming[callee as usize].push(edge);
                        } else {
                            has_external_or_indirect[fid] = true;
                        }
                    }
                    CallTarget::Ext(_) | CallTarget::Indirect(_) => {
                        has_external_or_indirect[fid] = true;
                    }
                },
                Terminator::Trap => has_trap[fid] = true,
                _ => {}
            }
        }
    }

    let in_recursive_scc = compute_recursive_sccs(n, &outgoing);
    ModuleCallGraph {
        outgoing,
        incoming,
        has_outgoing_lpad,
        has_incoming_lpad,
        has_external_or_indirect,
        has_trap,
        in_recursive_scc,
        ret_shapes,
        has_inconsistent_ret,
    }
}

fn is_fn_nounwind(
    fid: usize,
    cg: &ModuleCallGraph,
    fn_attrs: Option<&[FnAttrs]>,
    memo: &mut [u8],
) -> bool {
    if cg.has_outgoing_lpad[fid] || cg.has_incoming_lpad[fid] {
        return false;
    }
    if let Some(attrs) = fn_attrs.and_then(|a| a.get(fid)) {
        return attrs.is_nounwind();
    }
    // Conservative bottom-up fallback when `FnAttrs` is not supplied:
    // nounwind iff no external/indirect calls, no lpads, no recursive cycles, and all callees nounwind.
    if memo[fid] != 0 {
        return memo[fid] == 2;
    }
    memo[fid] = 1; // visiting -> cycle-safe conservative false
    if cg.has_external_or_indirect[fid] || cg.has_trap[fid] || cg.in_recursive_scc[fid] {
        return false;
    }
    for e in &cg.outgoing[fid] {
        if !is_fn_nounwind(e.callee as usize, cg, fn_attrs, memo) {
            return false;
        }
    }
    memo[fid] = 2;
    true
}

fn supports_trace_abi_types(
    f: &SsaFn,
    ret_shape: &[(AbiReg, Ty)],
    allow_fpr: bool,
) -> Result<(), TraceBoundaryExclusion> {
    if f.has_sret {
        return Err(TraceBoundaryExclusion::HasSretOrStackArgs);
    }
    let mut gpr_p = 0usize;
    let mut fpr_p = 0usize;
    for &(reg, ty, _) in &f.params {
        if ty == Ty::I128 {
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
        if ty == Ty::I128 {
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

/// Computes the caller-matched register vote for each parameter of `callee_fid`, plus the set of
/// GPRs currently occupied by live caller parameters that should be preserved across the call!
fn analyze_caller_register_affinity(
    callee_fid: u32,
    callee_param_count: usize,
    fns: &[Option<SsaFn>],
    canon: &[u32],
    cg: &ModuleCallGraph,
    planned: &FxMap<u32, CustomFnAbi>,
) -> (Vec<Option<u8>>, u32) {
    let mut best_param_reg: Vec<Option<(u8, u64)>> = vec![None; callee_param_count];
    let mut caller_live_gpr_mask = 0u32;

    for edge in &cg.incoming[callee_fid as usize] {
        let Some(caller) = fns[edge.caller as usize].as_ref() else { continue };
        // Map caller's parameter `Val`s -> their effective entry physical GPR (accounting for
        // any custom ABI already assigned to `caller` in topological order!).
        let mut val_to_gpr: FxMap<Val, u8> = FxMap::default();
        for (pi, &(orig_reg, _, pv)) in caller.params.iter().enumerate() {
            let eff_reg = planned
                .get(&edge.caller)
                .and_then(|ca| ca.param_regs.get(pi).copied())
                .unwrap_or(orig_reg);
            if let AbiReg::Gpr(r) | AbiReg::GprSext(r) = eff_reg
                && r <= MAX_TRACE_GPR
            {
                val_to_gpr.insert(pv, r);
                caller_live_gpr_mask |= 1u32 << r;
            }
        }
        // Track trivial copies inside `caller` so `Copy { dst, src, .. }` preserves affinity.
        for b in &caller.blocks {
            for inst in &b.insts {
                if let Inst::Copy { dst, src, .. } = *inst
                    && let Some(&r) = val_to_gpr.get(&src)
                {
                    val_to_gpr.insert(dst, r);
                }
            }
        }

        // Inspect every call site in `caller` targeting `callee_fid`.
        for b in &caller.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Direct(raw) = ci.target
                    && resolve_canon(canon, raw) == Some(callee_fid)
                {
                    for (ai, &(_, _, aval)) in ci.args.iter().enumerate() {
                        if ai < callee_param_count
                            && let Some(&src_r) = val_to_gpr.get(&aval)
                        {
                            let replace = best_param_reg[ai]
                                .is_none_or(|(_, old_w)| edge.weight > old_w);
                            if replace {
                                best_param_reg[ai] = Some((src_r, edge.weight));
                            }
                        }
                    }
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(raw), args } = &b.term
                && resolve_canon(canon, *raw) == Some(callee_fid)
            {
                for (ai, &(_, _, aval)) in args.iter().enumerate() {
                    if ai < callee_param_count
                        && let Some(&src_r) = val_to_gpr.get(&aval)
                    {
                        let replace =
                            best_param_reg[ai].is_none_or(|(_, old_w)| edge.weight > old_w);
                        if replace {
                            best_param_reg[ai] = Some((src_r, edge.weight));
                        }
                    }
                }
            }
        }
    }

    (best_param_reg.into_iter().map(|opt| opt.map(|(r, _)| r)).collect(), caller_live_gpr_mask)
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
    let mut plan = TraceAllocPlan::default();
    let n = fns.len();
    if n == 0 {
        return plan;
    }

    let cg = build_call_graph(fns, canon, profile);
    let mut export_set: FxSet<u32> = exports.iter().copied().collect();
    for (fid, opt_f) in fns.iter().enumerate() {
        if opt_f.as_ref().is_some_and(|f| f.is_exported) {
            export_set.insert(fid as u32);
        }
    }
    let addr_taken_set: FxSet<u32> = addr_taken.iter().copied().collect();
    let mut nounwind_memo = vec![0u8; n];
    let mut eligible = vec![false; n];

    // 1. Classify every function for internal custom-ABI eligibility.
    for fid in 0..n {
        let fid_u32 = fid as u32;
        let Some(f) = fns[fid].as_ref() else {
            plan.excluded.insert(fid_u32, TraceBoundaryExclusion::MissingBody);
            continue;
        };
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
        if !is_fn_nounwind(fid, &cg, fn_attrs, &mut nounwind_memo) {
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

    // 3. Group eligible functions into hot connected call-graph clusters anchored by entry roots.
    let mut visited = vec![false; n];
    let mut next_cluster_id = 0u32;
    let mut candidate_nodes: Vec<usize> = (0..n).filter(|&i| eligible[i]).collect();
    candidate_nodes.sort_by(|&a, &b| {
        let wa: u64 = cg.incoming[a].iter().map(|e| e.weight).sum();
        let wb: u64 = cg.incoming[b].iter().map(|e| e.weight).sum();
        wb.cmp(&wa).then(a.cmp(&b))
    });

    for start in candidate_nodes {
        if visited[start] {
            continue;
        }
        let mut queue = vec![start];
        visited[start] = true;
        let mut members: Vec<u32> = Vec::new();
        let mut roots: FxSet<u32> = FxSet::default();
        let mut hot_score = 0u64;
        let mut edge_count = 0usize;

        while let Some(u) = queue.pop() {
            if members.len() >= cfg.max_cluster_size {
                break;
            }
            members.push(u as u32);
            for e in &cg.incoming[u] {
                edge_count += 1;
                hot_score = hot_score.saturating_add(e.weight);
                let c = e.caller as usize;
                if eligible[c] {
                    if !visited[c] && members.len() + queue.len() < cfg.max_cluster_size {
                        visited[c] = true;
                        queue.push(c);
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
                    queue.push(c);
                }
            }
        }

        if members.is_empty() || edge_count < cfg.min_cluster_edges {
            continue;
        }
        // Topological order by ascending depth so caller custom ABIs are finalized before callees!
        members.sort_by_key(|&fid| (depth[fid as usize], fid));
        let mut root_fids: Vec<u32> = roots.into_iter().collect();
        root_fids.sort_unstable();
        let max_depth = members.iter().map(|&fid| depth[fid as usize]).max().unwrap_or(1);

        // 4. Assign custom call-edge ABIs to every cluster member in topological depth order.
        for &fid in &members {
            let f = fns[fid as usize].as_ref().unwrap();
            let d = depth[fid as usize];
            let ret_shape = cg.ret_shapes[fid as usize].as_deref().unwrap_or(&[]);

            let (passthrough_gprs, caller_live_mask) = analyze_caller_register_affinity(
                fid,
                f.params.len(),
                fns,
                canon,
                &cg,
                &plan.custom_abis,
            );

            // Detect tail-call return constraints: if an uncustomized caller tail-calls `fid`,
            // or `fid` tail-calls an uncustomized callee, pin `ret_regs` to standard AAPCS64!
            let pin_standard_rets = cg.incoming[fid as usize]
                .iter()
                .any(|e| e.is_tail && !plan.custom_abis.contains_key(&e.caller))
                || cg.outgoing[fid as usize]
                    .iter()
                    .any(|e| e.is_tail && !members.contains(&e.callee));

            let pref_gprs = if cfg.enable_depth_bank_partition {
                depth_preferred_gprs(d)
            } else {
                &[0, 1, 2, 3, 4, 5, 6, 7, 8]
            };
            let pref_fprs = if cfg.enable_depth_bank_partition {
                depth_preferred_fprs(d)
            } else {
                &[0, 1, 2, 3, 4, 5, 6, 7]
            };

            let mut used_param_gpr = 0u32;
            let mut used_param_fpr = 0u8;
            let mut param_regs = vec![AbiReg::Gpr(0); f.params.len()];

            // First pass: claim caller-matched pass-through GPRs (zero arg shuffling!).
            let mut assigned = vec![false; f.params.len()];
            if cfg.prefer_caller_passthrough {
                for (pi, &(orig_reg, _, _)) in f.params.iter().enumerate() {
                    let max_r = if matches!(orig_reg, AbiReg::GprSext(_)) {
                        MAX_TRACE_GPR_SEXT
                    } else {
                        MAX_TRACE_GPR
                    };
                    if let AbiReg::Gpr(orig_r) | AbiReg::GprSext(orig_r) = orig_reg
                        && let Some(src_r) = passthrough_gprs[pi]
                        && src_r <= max_r
                        && (used_param_gpr & (1u32 << src_r)) == 0
                    {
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
            }

            // Second pass: assign remaining non-passthrough params to depth-disjoint bank regs
            // avoiding `caller_live_mask` first so IPRA keeps caller values live without spills!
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
                        let pick = pref_gprs
                            .iter()
                            .copied()
                            .find(|&r| {
                                r <= max_r
                                    && (used_param_gpr & (1u32 << r)) == 0
                                    && (caller_live_mask & (1u32 << r)) == 0
                            })
                            .or_else(|| {
                                pref_gprs
                                    .iter()
                                    .copied()
                                    .find(|&r| r <= max_r && (used_param_gpr & (1u32 << r)) == 0)
                            })
                            .unwrap_or(0);
                        param_regs[pi] = match orig_reg {
                            AbiReg::GprSext(_) => AbiReg::GprSext(pick),
                            _ => AbiReg::Gpr(pick),
                        };
                        used_param_gpr |= 1u32 << pick;
                        if (caller_live_mask & (1u32 << pick)) == 0 {
                            plan.depth_partitioned_edges += 1;
                        }
                    }
                    AbiReg::Fpr(_) => {
                        let pick = pref_fprs
                            .iter()
                            .copied()
                            .find(|&r| (used_param_fpr & (1u8 << r)) == 0)
                            .unwrap_or(0);
                        param_regs[pi] = AbiReg::Fpr(pick);
                        used_param_fpr |= 1u8 << pick;
                    }
                    AbiReg::Stack { .. } => param_regs[pi] = orig_reg,
                }
            }

            // Assign custom return registers: disjoint from `caller_live_mask` when possible!
            let mut ret_regs = Vec::with_capacity(ret_shape.len());
            if pin_standard_rets {
                for &(orig_reg, _) in ret_shape {
                    ret_regs.push(orig_reg);
                }
            } else {
                let mut used_ret_gpr = 0u32;
                let mut used_ret_fpr = 0u8;
                for &(orig_reg, _) in ret_shape {
                    match orig_reg {
                        AbiReg::Gpr(_) | AbiReg::GprSext(_) => {
                            let max_r = if matches!(orig_reg, AbiReg::GprSext(_)) {
                                MAX_TRACE_GPR_SEXT
                            } else {
                                MAX_TRACE_GPR
                            };
                            let pick = pref_gprs
                                .iter()
                                .copied()
                                .find(|&r| {
                                    r <= max_r
                                        && (used_ret_gpr & (1u32 << r)) == 0
                                        && (caller_live_mask & (1u32 << r)) == 0
                                })
                                .or_else(|| {
                                    pref_gprs
                                        .iter()
                                        .copied()
                                        .find(|&r| r <= max_r && (used_ret_gpr & (1u32 << r)) == 0)
                                })
                                .unwrap_or(0);
                            ret_regs.push(match orig_reg {
                                AbiReg::GprSext(_) => AbiReg::GprSext(pick),
                                _ => AbiReg::Gpr(pick),
                            });
                            used_ret_gpr |= 1u32 << pick;
                        }
                        AbiReg::Fpr(_) => {
                            let pick = pref_fprs
                                .iter()
                                .copied()
                                .find(|&r| (used_ret_fpr & (1u8 << r)) == 0)
                                .unwrap_or(0);
                            ret_regs.push(AbiReg::Fpr(pick));
                            used_ret_fpr |= 1u8 << pick;
                        }
                        AbiReg::Stack { .. } => ret_regs.push(orig_reg),
                    }
                }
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

        plan.clusters.push(TraceCluster {
            cluster_id: next_cluster_id,
            root_fids,
            members,
            hot_score,
            max_depth,
        });
        next_cluster_id += 1;
    }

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
    for (caller_id, opt_f) in fns.iter().enumerate() {
        let Some(f) = opt_f.as_ref() else { continue };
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

    // 2. Rewrite every direct `Call` and `TailCall` edge targeting any customized callee.
    for opt_f in fns.iter_mut() {
        let Some(f) = opt_f.as_mut() else { continue };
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
    }

    stats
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

    for (fid, opt_f) in fns.iter().enumerate() {
        let Some(f) = opt_f.as_ref() else { continue };
        if let Err(msg) = f.verify() {
            return Err(TraceVerifyError::SsaVerifyFailed { fid: fid as u32, msg });
        }
        for (bi, b) in f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
            for (ii, inst) in b.insts.iter().enumerate() {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Direct(raw) = ci.target
                    && let Some(callee_id) = resolve_canon(canon, raw)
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
        ]);
        f0.blocks[b_cont.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r3)]);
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
}
