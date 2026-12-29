//! The symbols of what the executable keeps (`lower_all`).

use crate::cx::Cx;
use crate::inst::Key;
use super::KeepMode;
use concorde_codegen::ir::{FuncId, ModuleBuf};

/// Post-reachability passes permitted for `(policy, keep_mode, has_prior)`:
/// returns `(vfe, peephole, nounwind_lsda, icf)`.
///
/// - `KeepMode::None`: full policy passes (VFE, peephole, `nounwind_lsda`, ICF).
/// - `KeepMode::IncPatch`: standalone `--incremental` / `watch --in-memory` capture where `m` is the final
///   executable (`PatchMap` / `JitImage`) and `PriorPack` drops `m.ops`. Runs strictly intra-function `peephole`
///   (`x19..x26` pinning, `x12..x15` BB cache, frameless leaves, `ICMP+JMP`/`PTRIDX` fusion, copy/const prop, DCE,
///   frame compaction) so `-O0` binaries run at full speed (`~2.4×` faster), while keeping VFE, cross-fn
///   `nounwind_lsda` pruning, and ICF off so future `BodyOnly` edits can safely add `dyn` calls, introduce unwinding,
///   or patch any function's unique `PatchMap` slot without aliasing another function.
/// - `KeepMode::HostShare`: shared-world proc-macro host reuse (`Env::prior`), leaving `m` untouched for the target
///   program's `lower_all`.
#[inline]
pub(super) const fn post_passes_for(
    policy: super::OptPolicy,
    keep_mode: KeepMode,
    has_prior: bool,
) -> (bool, bool, bool, bool) {
    if has_prior || matches!(keep_mode, KeepMode::HostShare) {
        return (false, false, false, false);
    }
    match keep_mode {
        KeepMode::None => (policy.vfe, policy.peephole, policy.nounwind_lsda, policy.icf),
        KeepMode::IncPatch => (false, policy.peephole, false, false),
        KeepMode::HostShare => (false, false, false, false),
    }
}

/// The symbols of the functions the executable keeps (`mangle.rs`; `ModuleBuf::names`), each made by the context that
/// lowered it (the shards' by `namer`), and what the executable keeps (`ModuleBuf::strip_plan`, worked out here for
/// that). The C `main` (`entry`, rustc's `main`, which calls `lang_start`) is `_main`.
pub(super) fn symbols(
    cx: &mut Cx,
    m: &mut ModuleBuf,
    namer: Option<crate::shards::Namer>,
    entry: Option<FuncId>,
    entry_sym: &str,
    prior: Option<Vec<Box<str>>>,
    keep_mode: KeepMode,
) {
    let policy = cx.opt_policy();
    let (do_vfe, do_peephole, do_nounwind, do_icf) = post_passes_for(policy, keep_mode, cx.prior.is_some());
    let mut spec_origins: Vec<(u32, u32)> = Vec::new();
    let mut plan = if do_vfe {
        // Finalize VFE tables and compute reachability BEFORE devirt/const_spec/arg_promo so all three
        // interprocedural passes skip unreachable functions (~88% on small/medium crates, ~30% on `rustc`)
        // and never let dead callers pollute `addr_taken` or `MAX_TOTAL_CLONES`.
        crate::merge_data::finalize_vtable_method_relocs(&mut m.vtable_method_relocs);
        m.virt_called = cx.sh.snapshot_virt_called();
        let span = concorde_cpu::trace::span("lower: what the executable keeps");
        let mut plan = concorde_codegen::strip::Funcs::reachable(m);
        drop(span);
        if entry.is_some() && policy.mid_opt.any() {
            let _s = concorde_cpu::trace::span("lower: vtable devirt + const_spec + arg_promo");
            let mut live_fids = vec![false; m.n_funcs];
            for (fid, &r) in plan.of_id.iter().enumerate() {
                if r != u32::MAX && plan.live[r as usize] {
                    live_fids[fid] = true;
                }
            }
            let ceval_sigs = cx.sh.snapshot_ceval_vtable_sigs();
            let devirt_n = super::devirt::devirt_vtable_calls_live(
                m,
                |meth| cx.sh.vtable_in_ceval(meth),
                &ceval_sigs,
                true,
                Some((&plan.starts, &plan.live)),
            );
            let aggressive_spec = matches!(
                cx.opt_mode,
                super::opt_mode::O3 | super::opt_mode::INTENSE_MIN..=250
            );
            spec_origins = super::const_spec::specialize_const_arg_calls_live(
                m,
                aggressive_spec,
                Some(&live_fids),
            );
            if m.n_funcs > live_fids.len() {
                live_fids.resize(m.n_funcs, true);
            }
            let (p1, p2, p3, p4, p5, p6) = super::arg_promo::promote_dead_and_readonly_args_live(
                m,
                cx.target.arch == concorde_load::Arch::X86_64,
                Some(&live_fids),
            );
            let promo_any = p1 + p2 + p3 + p4 + p5 + p6;
            if devirt_n > 0 || !spec_origins.is_empty() || promo_any > 0 {
                let span = concorde_cpu::trace::span("lower: what the executable keeps (post-opt)");
                plan = concorde_codegen::strip::Funcs::reachable(m);
                drop(span);
            }
        }
        plan
    } else {
        m.virt_called.clear();
        let span = concorde_cpu::trace::span("lower: what the executable keeps");
        let plan = concorde_codegen::strip::Funcs::reachable(m);
        drop(span);
        plan
    };
    if policy.compact_eh {
        m.compact_eh = true;
    }
    let use_tpde = cx.target.arch == concorde_load::Arch::Aarch64
        && !policy.mid_opt.any()
        && !matches!(keep_mode, KeepMode::HostShare | KeepMode::IncPatch)
        && cx.prior.is_none()
        && crate::tpde_a64::tpde_enabled();
    if use_tpde {
        if do_nounwind {
            let _s = concorde_cpu::trace::span("lower: prune LSDAs (pre-TPDE)");
            crate::peephole::optimize_and_prune_reachable_ex(
                m,
                &mut plan,
                true,
                false,
                policy.peephole_unlimited,
                false,
                policy.mid_opt,
                false,
            );
        }
        let _s = concorde_cpu::trace::span("lower: TPDE 2-pass ARM64 baseline codegen");
        let is_darwin = cx.target.os == concorde_load::Os::MacOs;
        let _stats = crate::tpde_a64::compile_module_tpde_a64(m, &plan, is_darwin);
        plan.sync_native_live(m);
        if do_peephole {
            let _s = concorde_cpu::trace::span("lower: peephole (TPDE fallback fns)");
            crate::peephole::optimize_and_prune_reachable_ex(
                m,
                &mut plan,
                false,
                true,
                policy.peephole_unlimited,
                false,
                policy.mid_opt,
                false,
            );
        }
    } else if do_nounwind || do_peephole {
        let _s = concorde_cpu::trace::span("lower: prune LSDAs + peephole (reachable)");
        let skip_stencil_regalloc =
            policy.mid_opt.any() && std::env::var_os("CONCORDE_NO_SSA_OPT").is_none();
        crate::peephole::optimize_and_prune_reachable_ex(
            m,
            &mut plan,
            do_nounwind,
            do_peephole,
            policy.peephole_unlimited,
            cx.target.arch == concorde_load::Arch::X86_64,
            policy.mid_opt,
            skip_stencil_regalloc,
        );
    }
    if do_icf && !use_tpde {
        let full_icf = policy.mid_opt.any() || policy.compact_eh;
        let _s = concorde_cpu::trace::span("lower: fold identical functions (ICF) + compact data");
        if full_icf {
            concorde_codegen::strip::fold_identical_ex(m, &mut plan, 2, true);
            concorde_codegen::strip::compact_data(m, &mut plan);
        } else {
            concorde_codegen::strip::fold_identical_ex(m, &mut plan, 1, false);
        }
    }
    let mut names: Vec<Box<str>> = vec![Box::default(); m.n_funcs];
    if policy.strip_local_syms || std::env::var_os("CONCORDE_STRIP_SYMS").is_some() {
        for (name, fid) in &m.exports {
            if let Some(n) = names.get_mut(*fid as usize) {
                *n = name.as_str().into();
            }
        }
    } else {
        let mut kept = vec![false; m.n_funcs];
        let mut seen_r = vec![false; plan.starts.len()];
        for (k, &r) in kept.iter_mut().zip(&plan.of_id) {
            if r != u32::MAX && plan.live[r as usize] && !seen_r[r as usize] {
                seen_r[r as usize] = true;
                *k = true;
            }
        }
        // Ensure original callees of kept constant-specialized clones are mangled so we can name `{orig}$spec{fid}`.
        for &(spec_fid, orig_fid) in &spec_origins {
            if kept.get(spec_fid as usize) == Some(&true)
                && let Some(k) = kept.get_mut(orig_fid as usize)
            {
                *k = true;
            }
        }
        let mine: Vec<(Key, u32)> =
            cx.fids.iter().filter(|(_, f)| kept[f.0 as usize]).map(|(k, f)| (k.clone(), f.0)).collect();
        // This context's functions (the base's: few, mangled in one shared SymCx without per-fn Arc clones),
        // then the shards' in parallel on `concorde_cpu::shared_pool()`.
        if !mine.is_empty() {
            cx.sym_cx(|sc| {
                for (k, f) in &mine {
                    names[*f as usize] = sc.symbol(k);
                }
            });
        }
        if let Some(n) = namer {
            n.name(cx, &kept, &mut names);
        }
        // A prior lowering's functions: the symbols its executable has, else made here from their keys.
        if let (Some(p), Some(pn)) = (cx.prior, prior) {
            let lim = p.prior.n_funcs.min(names.len());
            let mut missing = Vec::new();
            for f in 0..lim {
                if !kept[f] || !names[f].is_empty() {
                    continue;
                }
                match pn.get(f).filter(|s| !s.is_empty()) {
                    Some(s) => names[f] = s.clone(),
                    None => missing.push(f as u32),
                }
            }
            if !missing.is_empty() {
                cx.lc.tcx.solver.tcx.freeze();
                let shared = crate::shards::SymShared::of(cx);
                shared.mangle_prior(p, &cx.lc.tcx.solver.tcx, &missing, &mut names);
            }
        }
        for &(spec_fid, orig_fid) in &spec_origins {
            if names.get(spec_fid as usize).is_some_and(|s| s.is_empty())
                && let Some(orig_name) = names.get(orig_fid as usize).filter(|s| !s.is_empty())
            {
                names[spec_fid as usize] = format!("{orig_name}$spec{spec_fid}").into_boxed_str();
            }
        }
    }
    // The functions lowering made around the program's entry (`_main`/`main`, or `_start` for bare-metal `#![no_main]`).
    if let Some(entry) = entry {
        if let Some(n) = names.get_mut(entry.0 as usize) {
            *n = cx.obj_symbol(entry_sym).into_boxed_str();
        }
        if m.entry_func != entry.0
            && let Some(n) = names.get_mut(m.entry_func as usize)
        {
            *n = cx.obj_symbol("_concorde_entry").into_boxed_str();
        }
    }
    m.names = names;
    m.strip_plan = Some(Box::new(plan));
}
