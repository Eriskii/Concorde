//! Function calls, method calls, call-argument borrow modes, and signature-driven loan flows.

use crate::build::{
    B, BorrowRead, Gave, Op, OpK, SharedCache, SmallU32, VF_DOUBLE_REF_TOP, VF_REF_ONLY_TOP, VF_SPLIT_FUTURE,
    VF_SPLIT_FUTURE_ITER, VF_SPLIT_ITER, VF_SPLIT_OUT, VF_SUMMARIZED, WellKnown, local_val_in, push_flow,
    push_flow_same, push_flow_swap, set_flag,
};
use crate::ir::*;
use crate::sig::{ALL, CB_REF, CB_VALUE, INNER, OUT, TOP};
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::tcx::FxMap;

impl B<'_, '_> {
    #[inline]
    fn fn_edition(&self, d: u32) -> bool {
        let krate = self.cx.f.krate.get(d as usize).copied().unwrap_or(0);
        self.cx.f.crate_edition.get(krate as usize).map_or(self.edition_2024, |&e| e >= 2024)
    }

    /// If expression `n` is a direct argument to a non-constructor call or method call `p`,
    /// returns `(p, callee_def, arg_idx)` where `arg_idx < 32` matches `Sig` input numbering.
    fn parent_call_arg(&self, n: u32) -> Option<(u32, u32, usize)> {
        let p = self.tb.body.parent[n as usize];
        if p == concorde_check::ast::NONE {
            return None;
        }
        let kids = self.kids(p);
        let (def, arg_idx) = match self.kind(p) {
            k::E_CALL => {
                let pos = kids.get(1..)?.iter().position(|&x| x == n)?;
                let (def, ctor) = self.call_callee(p, kids[0], true);
                if ctor {
                    return None;
                }
                (def?, pos)
            }
            k::E_METHOD => {
                let pos = kids.get(2..)?.iter().position(|&x| x == n)?;
                (self.tb.callee.get(&p)?.0, 1 + pos)
            }
            _ => return None,
        };
        (arg_idx < 32).then_some((p, def, arg_idx))
    }

    fn eval_args(&mut self, nodes: &[u32]) -> Result<SmallU32, Gave> {
        let mut vs = SmallU32::default();
        for &a in nodes {
            vs.push(self.arg_node(a)?);
        }
        Ok(vs)
    }

    /// The result of call `n` to `def` (None: unknown callee) with input values `inputs`.
    pub(crate) fn finish_call(&mut self, n: u32, ty: u32, def: Option<u32>, inputs: &[u32], extra: Option<u32>) -> u32 {
        let r = self.val_for(ty);
        self.def_val(r, n);
        self.activate(n);
        for &v in inputs {
            self.use_val(v, n);
        }
        if let Some(v) = extra {
            self.use_val(v, n);
        }
        let n_live = inputs.iter().filter(|&&v| v != NONE).count();
        let may_flow = (n_live >= 1 && r != NONE) || n_live >= 2;
        if n_live >= 1 && let Some(d) = def {
            if !may_flow {
                // `r == NONE` and `n_live == 1`: no loans can flow between values; only `'static` bounds can matter.
                let ed = self.fn_edition(d);
                let static_inputs = self.sigs.get_shared_ref(self.shared, self.cx, d, ed).static_inputs;
                if static_inputs != 0 {
                    for (i, &src) in inputs.iter().enumerate().take(32) {
                        if (static_inputs & (1u32 << i)) != 0 && src != NONE {
                            self.ir.param_vals.push(src);
                        }
                    }
                }
            } else {
                let wk = self.shared.well_known(self.cx);
                let kids = self.kids(n);
                let is_method = self.kind(n) == k::E_METHOD;
                let recv_ty = if is_method && !kids.is_empty() { self.nty(kids[0]) } else { 0 };
                let recv_is_split_val = !inputs.is_empty() && self.has_val_flag(inputs[0], VF_SPLIT_ITER);
                let recv_is_split_future_iter = !inputs.is_empty() && self.has_val_flag(inputs[0], VF_SPLIT_FUTURE_ITER);
                let arg1_ty = if is_method { kids.get(2).map_or(0, |&a| self.nty(a)) } else { 0 };
                let arg1_is_split_val = inputs.get(1).is_some_and(|&v| v != NONE && self.has_val_flag(v, VF_SPLIT_ITER));
                let is_vec_push = is_method && WellKnown::eq(wk.vec_push, d);
                let recv_is_ref_vec = is_vec_push && recv_ty != 0 && self.is_ref_elem_seq_ty(recv_ty);
                let recv_is_ref_map_insert = is_method
                    && inputs.len() == 3
                    && inputs[1] == NONE
                    && inputs[2] != NONE
                    && kids.get(3).is_some_and(|&vn| self.is_shared_ref_or_ref_tuple(self.nty(vn)));
                let recv_is_split_future_vec =
                    is_vec_push && inputs.len() == 2 && inputs[1] != NONE && self.has_val_flag(inputs[1], VF_SPLIT_FUTURE);
                let is_option_map_ref = is_method && r != NONE && inputs.len() == 2 && inputs[0] == NONE
                    && WellKnown::eq(wk.option_map, d) && self.is_single_ref_wrapper_ty(ty);
                let all_flag = |f: u8| {
                    !inputs.is_empty()
                        && inputs.iter().any(|&v| self.has_val_flag(v, f))
                        && inputs.iter().all(|&v| v == NONE || self.has_val_flag(v, f))
                };
                let (inputs_all_split_future, inputs_all_split_future_iter) =
                    if r != NONE { (all_flag(VF_SPLIT_FUTURE), all_flag(VF_SPLIT_FUTURE_ITER)) } else { (false, false) };
                let is_poll_fn_summarized = r != NONE
                    && inputs.len() == 1
                    && self.has_val_flag(inputs[0], VF_SUMMARIZED)
                    && self.is_fn_mut_future(ty);
                let single_split_fut_ref =
                    (r != NONE && inputs.len() == 1).then(|| self.split_fut_ref_val(inputs[0])).flatten();
                let pin_as_mut_split_fut = (r != NONE && is_method && WellKnown::has(&wk.pin_as_ref, d))
                    .then(|| kids.first().and_then(|&k0| self.local_val_of_path(k0)).and_then(|lv| self.split_fut_ref_val(lv)))
                    .flatten();
                // `Option<&'s [mut] T>::{and_then, map}(fn_item)` or `Option<Result<&'s [mut] T, E>>::map(Result::cloned)`
                // where `fn_item` only reads `INNER` into `OUT`, dropping the outer `'s` borrow (requiring `E` to carry
                // no regions so `TOP` holds only `'s`).
                let item_inner_only = is_method
                    && r != NONE
                    && inputs.len() == 2
                    && (WellKnown::eq(wk.option_and_then, d) || WellKnown::eq(wk.option_map, d))
                    && self.has_val_flag(inputs[0], VF_SPLIT_OUT)
                    && (self.is_single_ref_wrapper_ty(recv_ty) || self.is_option_of_ref_wrapper_region_free_rest(recv_ty))
                    && kids.get(2).is_some_and(|&a| self.fn_item_reads_inner(a));
                let is_split_option_map_ref = is_method
                    && r != NONE
                    && inputs.len() == 2
                    && inputs[0] != NONE
                    && WellKnown::eq(wk.option_map, d)
                    && self.has_val_flag(inputs[0], VF_SPLIT_OUT)
                    && self.is_single_ref_wrapper_ty(recv_ty);
                let ed = self.fn_edition(d);
                let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
                let ret_is_output_only_future = r != NONE
                    && inputs_all_split_future_iter
                    && (sig.is_passthrough || (is_method && inputs.len() == 1 && WellKnown::eq(wk.val_item_consumers[0], d)))
                    && self.shared.future_adt_output_only_assoc(self.cx, ty);
                if r != NONE {
                    // Transparent passthrough wrappers (`Rev`, `Skip`, `Take`, ...) over an opaque split iterator
                    // preserve the `TOP`/`INNER` item-vs-capture split even though the inner opaque hides it syntactically.
                    let wraps_split_iter = recv_is_split_val
                        && sig.is_passthrough
                        && self.cx.tys.kind(ty) == tk::ADT
                        && WellKnown::has(&wk.wrap, self.cx.tys.ent(ty)[1]);
                    let mut flags = (u8::from(sig.self_ref_in_ref_only) * VF_REF_ONLY_TOP)
                        | (u8::from(sig.returns_split_iter || wraps_split_iter) * VF_SPLIT_ITER)
                        | (u8::from(sig.returns_split_out) * VF_SPLIT_OUT);
                    if sig.returns_split_future
                        || (sig.is_passthrough
                            && (inputs_all_split_future || is_poll_fn_summarized || ret_is_output_only_future))
                    {
                        flags |= VF_SPLIT_FUTURE;
                    } else if sig.is_passthrough && inputs_all_split_future_iter {
                        flags |= VF_SPLIT_FUTURE_ITER;
                    }
                    if let Some(fv) = pin_as_mut_split_fut.or_else(|| sig.is_passthrough.then_some(single_split_fut_ref).flatten()) {
                        self.k.split_fut_refs.push((r, fv));
                    }
                    set_flag(&mut self.k.val_flags, r, flags);
                    if sig.tuple_inner_only_mask != 0 {
                        self.k.tuple_inner_only_vals.push((r, sig.tuple_inner_only_mask));
                    }
                }
                if sig.static_inputs != 0 {
                    for (i, &src) in inputs.iter().enumerate().take(32) {
                        if (sig.static_inputs & (1u32 << i)) != 0 && src != NONE {
                            self.ir.param_vals.push(src);
                        }
                    }
                }
                // Interior-mutability `&self` write-back (`Cell::{set, replace, swap}`, `RefCell::{replace, swap}`, `OnceCell::set`).
                if inputs.len() >= 2 && inputs[0] != NONE && inputs[1] != NONE {
                    if WellKnown::has(&wk.cell_set_methods, d) {
                        push_flow(&mut self.ir.edges, inputs[1], ALL, inputs[0], INNER);
                    } else if WellKnown::has(&wk.cell_swap_methods, d) {
                        push_flow(&mut self.ir.edges, inputs[1], INNER, inputs[0], INNER);
                        push_flow(&mut self.ir.edges, inputs[0], INNER, inputs[1], INNER);
                    }
                }
                let tb = self.tb;
                let cx = self.cx;
                let shared = self.shared;
                let is_val_consumer = is_method && !recv_is_split_future_iter && WellKnown::has(&wk.val_item_consumers, d);
                let val_consumer_split =
                    is_val_consumer && (recv_is_split_val || (recv_ty != 0 && wk.is_split_iter_adapter(cx, recv_ty)));
                let val_consumer_inner = is_val_consumer
                    && !val_consumer_split
                    && recv_ty != 0
                    && cx.tys.kind(recv_ty) == tk::ADT
                    && shared.iter_adt_inner_only(cx, cx.tys.ent(recv_ty)[1]);
                let arg_node = |idx: u8| -> Option<u32> {
                    if is_method && idx == 0 { kids.first().copied() } else { kids.get(1 + idx as usize).copied() }
                };
                let local_val = |node: u32| local_val_in(tb, &self.k.local_of, &self.ir.locals, node);
                let ref_target = |an: u32| -> Option<u32> {
                    (tb.body.kind[an as usize] == k::E_REF && tb.body.flags[an as usize] & k::F_REF_RAW == 0)
                        .then(|| tb.body.kid_list(an).first().copied())
                        .flatten()
                };
                let summary_of = |an: u32| -> Option<(usize, &crate::build::ClosureSummary)> {
                    (tb.body.kind[an as usize] == k::E_CLOSURE)
                        .then(|| self.k.closures.get(&an).and_then(|&ci| self.k.closure_summaries.get(ci).filter(|s| s.known).map(|s| (ci, s))))
                        .flatten()
                };
                if is_method
                    && r != NONE
                    && !inputs.is_empty()
                    && WellKnown::eq(wk.future_poll, d)
                    && let Some(&(_, orig_fut)) = self.k.split_fut_refs.iter().find(|&&(x, _)| x == inputs[0])
                {
                    push_flow(&mut self.ir.edges, orig_fut, TOP, r, ALL);
                } else if is_method
                    && r != NONE
                    && inputs.len() == 1
                    && inputs[0] != NONE
                    && WellKnown::eq(wk.option_as_ref, d)
                    && recv_ty != 0
                    && cx.tys.ok(recv_ty)
                    && cx.tys.kind(recv_ty) == tk::ADT
                    && cx.tys
                        .list(cx.tys.ent(recv_ty)[2])
                        .first()
                        .is_some_and(|&a| a & concorde_ty::consts::CONST_TAG == 0 && cx.tys.ok(a) && cx.tys.kind(a) == tk::REF)
                    && let Some(ov) = self
                        .k
                        .temp_ref_vals
                        .iter()
                        .find(|&&(x, _)| x == inputs[0])
                        .map(|&(_, tv)| tv)
                        .or_else(|| kids.first().copied().and_then(local_val).filter(|&lv| lv != NONE))
                {
                    // `Option<&'local T>::as_ref(&'tmp self) -> Option<&'tmp &'local T>`: keep both outer
                    // shared-ref borrows (`'tmp`, `'local`) in `r.TOP` and `T`'s interior regions in `r.INNER`,
                    // flagged `VF_DOUBLE_REF_TOP` so `|f: &&T| *f` still sees `TOP` while `|f| (*f).clone()` drops it.
                    push_flow(&mut self.ir.edges, inputs[0], TOP, r, TOP);
                    push_flow(&mut self.ir.edges, ov, TOP, r, TOP);
                    push_flow(&mut self.ir.edges, ov, INNER, r, INNER);
                    set_flag(&mut self.k.val_flags, r, VF_SPLIT_OUT | VF_DOUBLE_REF_TOP);
                } else if is_option_map_ref
                    && let Some(&cb_arg) = kids.get(2)
                    && let Some((ci, sum)) = summary_of(cb_arg)
                    && sum.param_mask == 0
                    && !sum.item_cap_mask.is_empty()
                    && !sum.ret_inner_cap_mask.is_empty()
                {
                    let edges = &mut self.ir.edges;
                    for (k, cap) in tb.closures[ci].caps.iter().enumerate() {
                        let root = crate::build::alias_root_in(&tb.body.alias, cap.var);
                        let Some(&l) = self.k.local_of.get(root as usize) else { continue };
                        if l == NONE {
                            continue;
                        }
                        let lv = self.ir.locals[l as usize].val;
                        for (mask, dst_b) in [
                            (sum.item_cap_mask.get(k).copied().unwrap_or(7), TOP),
                            (sum.ret_inner_cap_mask.get(k).copied().unwrap_or(7), INNER),
                        ] {
                            if mask & 1 != 0 && inputs[1] != NONE {
                                push_flow(edges, inputs[1], TOP, r, dst_b);
                            }
                            if mask & 2 != 0 && lv != NONE {
                                push_flow(edges, lv, TOP, r, dst_b);
                            }
                            if mask & 4 != 0 && lv != NONE {
                                push_flow(edges, lv, INNER, r, dst_b);
                            }
                        }
                    }
                } else if is_split_option_map_ref
                    && let Some(&cb_arg) = kids.get(2)
                    && let Some((_, sum)) = summary_of(cb_arg)
                    && sum.cap_mask.is_empty()
                    && sum.ret_tuple_inner_only_mask != 0
                {
                    let tmask = sum.ret_tuple_inner_only_mask;
                    push_flow_same(&mut self.ir.edges, inputs[0], r);
                    self.k.tuple_inner_only_vals.push((r, tmask));
                } else if (recv_is_ref_vec || recv_is_split_future_vec)
                    && inputs.len() == 2
                    && inputs[1] != NONE
                    && let Some(&k0) = kids.first()
                    && let Some(lv) = local_val(k0)
                {
                    push_flow_same(&mut self.ir.edges, inputs[1], lv);
                    if recv_is_split_future_vec {
                        set_flag(&mut self.k.val_flags, lv, VF_SPLIT_FUTURE_ITER);
                    }
                } else if recv_is_ref_map_insert
                    && sig.known
                    && sig.self_ref == 2
                    && sig.flows.iter().any(|&[src, src_b, dst, _]| src == 2 && src_b != INNER && dst == 0)
                    && sig.flows.iter().all(|&[src, _, dst, _]| {
                        src == 1 || (src == 0 && dst == OUT) || (src == 2 && (dst == 0 || dst == OUT))
                    })
                    && let Some(&k0) = kids.first()
                    && let Some(lv) = local_val(k0)
                {
                    push_flow_same(&mut self.ir.edges, inputs[2], lv);
                    if r != NONE && sig.flows.iter().any(|&[src, _, dst, _]| (src == 0 || src == 2) && dst == OUT) {
                        push_flow_same(&mut self.ir.edges, lv, r);
                    }
                    set_flag(&mut self.k.val_flags, lv, VF_DOUBLE_REF_TOP);
                } else if is_method
                    && recv_is_split_future_iter
                    && r != NONE
                    && inputs.len() == 1
                    && WellKnown::eq(wk.val_item_consumers[0], d)
                    && (ret_is_output_only_future
                        || (cx.tys.ok(ty)
                            && cx.tys.ent(ty)[0] == tk::ADT
                            && (WellKnown::eq(wk.vec_adt, cx.tys.ent(ty)[1]) || cx.tys.ent(ty)[1] == cx.tys.boxed)))
                {
                    push_flow_same(&mut self.ir.edges, inputs[0], r);
                    set_flag(
                        &mut self.k.val_flags,
                        r,
                        if ret_is_output_only_future { VF_SPLIT_FUTURE } else { VF_SPLIT_FUTURE_ITER },
                    );
                } else if r != NONE && sig.self_ref == 0 && inputs.len() == 1 && wk.is_deref_item_iter(cx, ty) {
                    if inputs[0] != NONE {
                        if recv_is_split_val || (recv_ty != 0 && wk.is_split_iter_adapter(cx, recv_ty)) {
                            push_flow_same(&mut self.ir.edges, inputs[0], r);
                        } else {
                            push_flow_swap(&mut self.ir.edges, inputs[0], r);
                        }
                    }
                } else if r != NONE && inputs.len() >= 2 && wk.is_extract_if(cx, ty) {
                    let edges = &mut self.ir.edges;
                    if inputs[0] != NONE {
                        push_flow_swap(edges, inputs[0], r);
                        push_flow(edges, inputs[0], INNER, r, INNER);
                    }
                    for &inp in &inputs[1..] {
                        if inp != NONE {
                            push_flow(edges, inp, ALL, r, INNER);
                        }
                    }
                } else if r != NONE
                    && inputs.len() == 2
                    && let Some((inner_iter_ty, is_map)) = wk.split_iter_inner(cx, ty)
                {
                    let (param_mask, cb_ret_split_future) = if is_map
                        && let Some(&cb_arg) = kids.get(2)
                        && let Some((_, sum)) = summary_of(cb_arg)
                    {
                        if sum.ret_split_future { (sum.item_param_mask, true) } else { (sum.param_mask, false) }
                    } else {
                        (7u8, false)
                    };
                    let out_split_future_iter = cb_ret_split_future || (!is_map && recv_is_split_future_iter);
                    let edges = &mut self.ir.edges;
                    if inputs[0] != NONE {
                        if param_mask == 0 {
                            push_flow(edges, inputs[0], ALL, r, INNER);
                        } else if (!is_map && recv_is_split_future_iter)
                            || (!recv_is_split_future_iter
                                && (wk.is_split_iter_adapter(cx, inner_iter_ty) || recv_is_split_val))
                            || (cb_ret_split_future && recv_is_split_future_iter)
                        {
                            push_flow_same(edges, inputs[0], r);
                        } else if !recv_is_split_future_iter
                            && (cx.tys.kind(inner_iter_ty) == tk::REF_MUT
                                || ((param_mask & (1 | 2)) == 0
                                    && recv_ty != 0
                                    && shared.is_multi_region_adt_cached(cx, recv_ty, self.carry_memo)))
                        {
                            push_flow_swap(edges, inputs[0], r);
                        } else {
                            push_flow(edges, inputs[0], ALL, r, TOP);
                            if out_split_future_iter {
                                push_flow(edges, inputs[0], ALL, r, INNER);
                            }
                        }
                    }
                    if inputs[1] != NONE {
                        if is_map {
                            push_flow(edges, inputs[1], TOP, r, TOP);
                        }
                        push_flow(edges, inputs[1], ALL, r, INNER);
                    }
                    if out_split_future_iter {
                        set_flag(&mut self.k.val_flags, r, VF_SPLIT_FUTURE_ITER);
                    }
                } else if r != NONE
                    && inputs.len() == 2
                    && wk.is_chain_ty(cx, ty)
                    && let Some(chain_pair) = {
                        let classify = |is_sv: bool, sty: u32| -> (bool, bool) {
                            let sp = is_sv || (sty != 0 && wk.is_split_iter_adapter(cx, sty));
                            let inn = !sp
                                && sty != 0
                                && cx.tys.kind(sty) == tk::ADT
                                && shared.iter_adt_inner_only(cx, cx.tys.ent(sty)[1]);
                            (sp, inn)
                        };
                        let (a, b) = (classify(recv_is_split_val, recv_ty), classify(arg1_is_split_val, arg1_ty));
                        (a.0 || b.0 || a.1 || b.1).then_some([(inputs[0], a.0, a.1), (inputs[1], b.0, b.1)])
                    }
                {
                    let edges = &mut self.ir.edges;
                    for (inp, is_split, is_inner) in chain_pair {
                        if inp != NONE {
                            if is_split {
                                push_flow_same(edges, inp, r);
                            } else if is_inner {
                                push_flow_swap(edges, inp, r);
                            } else {
                                push_flow(edges, inp, ALL, r, TOP);
                            }
                        }
                    }
                    set_flag(&mut self.k.val_flags, r, VF_SPLIT_ITER);
                } else {
                    // `slice::{Iter, IterMut}::Item = &'s [mut] T`: preserve `TOP` (`'s` slice borrow) vs `INNER`
                    // (regions inside `T`) on `Option<Item>` returns (`next`/`find`/`nth`/`next_back`/`nth_back`/`rfind`),
                    // and on callback consumers (`find_map`/`try_for_each`) whose closure reads only `Item.INNER` (`T`).
                    let cb_param_mask: Option<u8> = if item_inner_only {
                        Some(4)
                    } else if sig.cb_arg_flows != 0 && sig.cb_out_inputs != 0 {
                        let (mut mask, mut any_cb, mut ok) = (0u8, false, true);
                        for idx in (0..inputs.len().min(32)).filter(|&i| (sig.cb_out_inputs & (1u32 << i)) != 0) {
                            any_cb = true;
                            match arg_node(idx as u8).and_then(summary_of) {
                                Some((_, s)) => mask |= s.param_mask,
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        (any_cb && ok).then_some(mask)
                    } else {
                        None
                    };
                    let slice_item = r != NONE && is_method && wk.projects_slice_item(cx, recv_ty, d);
                    let slice_cb_inner = r != NONE
                        && is_method
                        && !inputs.is_empty()
                        && cb_param_mask.is_some_and(|pm| pm != 0 && pm & (1 | 2) == 0)
                        && wk.is_slice_iter_ty(cx, recv_ty);
                    let orig_self_split_val = if is_method
                        && r != NONE
                        && !inputs.is_empty()
                        && (sig.self_adt_split_out || slice_item || slice_cb_inner)
                    {
                        self.k
                            .temp_ref_vals
                            .iter()
                            .find(|&&(x, _)| x == inputs[0])
                            .map(|&(_, tv)| tv)
                            .or_else(|| {
                                (recv_ty != 0 && shared.is_multi_region_adt_cached(cx, recv_ty, self.carry_memo))
                                    .then(|| kids.first().copied().and_then(local_val).filter(|&lv| lv != NONE))
                                    .flatten()
                            })
                    } else {
                        None
                    };
                    let mut callee_args: Option<&[u32]> = None;
                    for (fi, (&[i, sb, dst, db], cond)) in sig.flows.iter().zip(&sig.conds).enumerate() {
                        let mut sb = sb;
                        if fi < 64
                            && (sig.cb_arg_flows & (1u64 << fi)) != 0
                            && let Some(pm) = cb_param_mask
                        {
                            if pm == 0 {
                                continue;
                            }
                            if pm & (1 | 2) == 0 {
                                if sb == TOP {
                                    continue;
                                }
                                if sb == ALL {
                                    sb = INNER;
                                }
                            }
                        }
                        let Some(&src) = inputs.get(i as usize) else { continue };
                        let target = if dst == OUT { r } else { inputs.get(dst as usize).copied().unwrap_or(NONE) };
                        if src == NONE || target == NONE {
                            continue;
                        }
                        if !cond.is_empty() {
                            let args = *callee_args.get_or_insert_with(|| {
                                tb.callee
                                    .get(&n)
                                    .or_else(|| kids.first().and_then(|c| tb.callee.get(c)))
                                    .map_or(&[], |a| a.1.as_slice())
                            });
                            if !args.is_empty()
                                && !cond.iter().any(|&p| {
                                    param_carries_with(cx, shared, self.carry_memo, d, p, args)
                                        && !(dst == OUT
                                            && proj_out_drops_param_regions(cx, shared, self.carry_memo, d, p, args))
                                })
                            {
                                continue;
                            }
                        }
                        // Callback return loans sit in `(&F).INNER` (both for `&F` parameters via `CB_REF` and when
                        // passing `&closure` by value to `impl Fn*` via `CB_VALUE`), keeping the outer `&F` borrow
                        // distinct. Non-closure `&collection` passed to `impl IntoIterator` keeps `TOP`!
                        let flow_src = src;
                        if sb == CB_REF {
                            sb = INNER;
                        } else if sb == CB_VALUE {
                            let borrowed_closure = arg_node(i)
                                .and_then(ref_target)
                                .is_some_and(|node| cx.tys.kind(tb.ty.get(node as usize).copied().unwrap_or(0)) == tk::CLOSURE);
                            sb = if borrowed_closure { INNER } else { TOP };
                        }
                        let val_adt_inner_only = dst == OUT
                            && matches!(sb, ALL | TOP)
                            && (i as usize) < 32
                            && (sig.static_inputs & (1u32 << i)) == 0
                            && !sig.flows.iter().any(|&[src, _, dst2, _]| src == i && dst2 != OUT)
                            && arg_node(i).is_some_and(|an| {
                                let aty = tb.ty.get(an as usize).copied().unwrap_or(0);
                                cx.tys.ok(aty)
                                    && cx.tys.kind(aty) == tk::ADT
                                    && shared.is_multi_region_adt_cached(cx, aty, self.carry_memo)
                                    && generic_param_arg_adt_inner_only(cx, d, i as usize, aty, false)
                            });
                        if val_adt_inner_only && sb == TOP {
                            continue;
                        }
                        let flow_sb = if val_consumer_split && i == 0 && dst == OUT {
                            TOP
                        } else if (val_consumer_inner && i == 0 && dst == OUT) || val_adt_inner_only {
                            INNER
                        } else if dst != OUT
                            && sb == ALL
                            && !cond.is_empty()
                            && arg_node(i).is_some_and(|an| {
                                let sty = tb.ty.get(an as usize).copied().unwrap_or(0);
                                matches!(cx.tys.kind(sty), tk::REF | tk::REF_MUT)
                            })
                            && arg_node(dst).is_some_and(|dn| {
                                let dty = tb.ty.get(dn as usize).copied().unwrap_or(0);
                                cx.tys.ok(dty)
                                    && cx.tys.kind(dty) == tk::REF_MUT
                                    && ty_only_param_regions(cx, cx.tys.ent(dty)[1], 0)
                            })
                        {
                            // `find_augmenting_path(&network, ..., level_edges, visited)` (`petgraph/dinics.rs`):
                            // `src` is `&'local G_outer` (`TOP = &'local`, `INNER = G_outer`) while the `&mut` target
                            // pointee (`[Vec<G_outer::EdgeRef>]`, `G_outer::Map`) carries zero explicit lifetimes or
                            // lifetime-parameterized traits/ADTs — only `G_outer` (`src.INNER`) can flow into it.
                            INNER
                        } else {
                            sb
                        };
                        if i == 0 && sb == INNER && dst == OUT && let Some(ov) = orig_self_split_val {
                            if slice_cb_inner {
                                push_flow(&mut self.ir.edges, ov, INNER, r, db);
                            } else if slice_item {
                                push_flow_same(&mut self.ir.edges, ov, r);
                                set_flag(&mut self.k.val_flags, r, VF_SPLIT_OUT);
                            } else if db == TOP || db == INNER {
                                push_flow(&mut self.ir.edges, ov, db, r, db);
                            } else {
                                push_flow(&mut self.ir.edges, flow_src, flow_sb, target, db);
                            }
                            continue;
                        }
                        if dst != OUT && db == TOP {
                            let local_node = arg_node(dst).and_then(|an| ref_target(an).or((is_method && dst == 0).then_some(an)));
                            if let Some(ln) = local_node
                                && let Some(lv) = local_val(ln)
                                && lv != NONE
                                && let lty = tb.ty.get(ln as usize).copied().unwrap_or(0)
                                && shared.is_multi_region_adt_cached(cx, lty, self.carry_memo)
                            {
                                push_flow(&mut self.ir.edges, flow_src, flow_sb, lv, TOP);
                            } else {
                                push_flow(&mut self.ir.edges, flow_src, flow_sb, target, INNER);
                            }
                        } else {
                            push_flow(&mut self.ir.edges, flow_src, flow_sb, target, db);
                        }
                        if dst != OUT
                            && !self.k.split_fut_refs.is_empty()
                            && let Some(&(_, fv)) = self.k.split_fut_refs.iter().find(|&&(x, _)| x == target)
                        {
                            // Any write-back into a `split_fut_ref` (`Pin::set`, `mem::swap`, etc.) may replace
                            // the underlying future: flow into `fv.ALL` so `fv.TOP` stays sound.
                            push_flow(&mut self.ir.edges, flow_src, flow_sb, fv, ALL);
                        }
                    }
                }
            }
        } else if r != NONE
            && let Some(d) = def
        {
            let ed = self.fn_edition(d);
            if self.sigs.get_shared_ref(self.shared, self.cx, d, ed).returns_split_future {
                self.set_val_flag(r, VF_SPLIT_FUTURE);
            }
        }
        if self.cx.tys.kind(ty) == tk::NEVER || def.is_some_and(|d| self.returns_never(d)) {
            self.unreachable();
        }
        r
    }

    /// Whether `t` is a 1-arg wrapper (`Option<W>`) around a ref-wrapper ADT (`Result<&T, E>`) whose extra type args
    /// (`E`) carry no regions, so `Option::map(Result::cloned)` drops the outer `'s` borrow without dropping any loan in `E`.
    fn is_option_of_ref_wrapper_region_free_rest(&mut self, t: u32) -> bool {
        if !self.cx.tys.ok(t) {
            return false;
        }
        let e = self.cx.tys.ent(t);
        if e[0] != tk::ADT || self.cx.tys.lifetimes.contains_key(&e[1]) {
            return false;
        }
        let args = self.cx.tys.list(e[2]);
        if args.len() != 1 || args[0] & concorde_ty::consts::CONST_TAG != 0 || !self.cx.tys.ok(args[0]) {
            return false;
        }
        let ie = self.cx.tys.ent(args[0]);
        if ie[0] != tk::ADT || self.cx.tys.lifetimes.contains_key(&ie[1]) {
            return false;
        }
        let iargs = self.cx.tys.list(ie[2]);
        let Some(&first) = iargs.first() else { return false };
        first & concorde_ty::consts::CONST_TAG == 0
            && matches!(self.cx.tys.kind(first), tk::REF | tk::REF_MUT)
            && iargs[1..].iter().all(|&a| a & concorde_ty::consts::CONST_TAG != 0 || !self.carries(a))
    }

    /// True iff `a` is a known `FN_DEF` (such as `Option::take`) whose flows only project `arg0.INNER -> OUT`
    /// with no `'static` requirements — returning contained references without keeping the outer slot borrow.
    fn fn_item_reads_inner(&mut self, a: u32) -> bool {
        let e = self.cx.tys.ent(self.nty(a));
        if e[0] == tk::FN_PTR {
            return self.fn_ptr_reads_inner(a, e);
        }
        if e[0] != tk::FN_DEF {
            return false;
        }
        let d = e[1];
        let ed = self.fn_edition(d);
        let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
        sig.known
            && sig.static_inputs == 0
            && !sig.flows.is_empty()
            && sig.flows.iter().all(|&[i, sb, dst, _]| i == 0 && sb == INNER && dst == OUT)
    }

    /// Whether a 1-arg function pointer `for<'r> fn(&'r [mut] T) -> Ret` (`tk::FN_PTR`) drops the outer
    /// higher-ranked input borrow `'r` (neither tying `'r` to a free lifetime nor leaking `'r` into `Ret`,
    /// verified against both the GPU binder signature `e[2]` and the written `k::TY_FN` AST return type).
    fn fn_ptr_reads_inner(&self, a: u32, e: [u32; 4]) -> bool {
        let sig = self.cx.tys.list(e[1]);
        if sig.len() != 3 || !matches!(self.cx.tys.kind(sig[1]), tk::REF | tk::REF_MUT) {
            return false;
        }
        if e[2] == 0 || e[2] == concorde_ty::consts::UNSET {
            return false;
        }
        let blist = self.cx.tys.list(e[2]);
        if blist.is_empty() || blist[0] == concorde_ty::binder::OVERFLOW {
            return false;
        }
        let ents = concorde_ty::binder::entries(blist);
        let Some(&(var0, _)) = ents.iter().find(|&&(_, steps)| steps == [0, concorde_ty::binder::R]) else {
            return false;
        };
        if ents.iter().any(|&(v, steps)| v == var0 && steps.first() == Some(&1)) {
            return false;
        }
        let Some(fn_ty_node) = self.fn_ptr_ty_node(a) else {
            return false;
        };
        let ar = &self.cx.ar;
        if ar.flags(fn_ty_node) & k::F_HAS_RET == 0 {
            return false;
        }
        let Some(ret_ast) = ar.kids(fn_ty_node).filter(|&c| crate::sig::is_ty(ar.kind(c))).last() else {
            return false;
        };
        let mut binder_syms = SmallU32::default();
        if let Some(bd) = ar.kids(fn_ty_node).find(|&c| ar.kind(c) == k::BINDER) {
            for lp in ar.kids(bd) {
                if ar.kind(lp) == k::LIFETIME_PARAM {
                    binder_syms.push(ar.payload(lp));
                }
            }
        }
        fn_ptr_ret_closed(self.cx, ret_ast, sig[2], binder_syms.as_slice(), 0)
    }

    /// Resolves the written `k::TY_FN` header AST node for a field (`self.next`) or fn-parameter `tk::FN_PTR`.
    fn fn_ptr_ty_node(&self, a: u32) -> Option<u32> {
        let ar = &self.cx.ar;
        let tnode = match self.kind(a) {
            k::E_FIELD => {
                let base = *self.kids(a).first()?;
                let mut bt = self.nty(base);
                while matches!(self.cx.tys.kind(bt), tk::REF | tk::REF_MUT) {
                    bt = self.cx.tys.ent(bt)[1];
                }
                if self.cx.tys.kind(bt) != tk::ADT {
                    return None;
                }
                let adt = self.cx.tys.ent(bt)[1];
                let name = self.tb.body.payload[a as usize];
                let fd = *self.cx.f.fields.get(&adt)?.iter().find(|&&f| self.cx.w.defs[f as usize].name == name)?;
                let fnode = self.cx.w.defs[fd as usize].node;
                if fnode == concorde_check::ast::NONE {
                    return None;
                }
                if crate::sig::is_ty(ar.kind(fnode)) {
                    fnode
                } else {
                    ar.kids(fnode).find(|&c| crate::sig::is_ty(ar.kind(c)))?
                }
            }
            k::E_PATH => {
                let r = self.tb.body.res.get(a as usize).copied().unwrap_or(0);
                if concorde_resolve::consts::res::class(r) != concorde_resolve::consts::res::LOCAL {
                    return None;
                }
                let b = crate::build::alias_root_in(&self.tb.body.alias, concorde_resolve::consts::res::payload(r));
                let p = self.tb.body.parent.get(b as usize).copied().unwrap_or(concorde_check::ast::NONE);
                if p == concorde_check::ast::NONE || self.kind(p) != k::PARAM {
                    return None;
                }
                let ps = self.tb.body.parent[p as usize];
                let idx = self.kids(ps).iter().filter(|&&c| self.kind(c) == k::PARAM).position(|&c| c == p)?;
                let fn_node = self.cx.w.defs.get(self.tb.def as usize)?.node;
                if fn_node == concorde_check::ast::NONE {
                    return None;
                }
                let ar_ps = ar.kids(fn_node).find(|&c| ar.kind(c) == k::PARAMS)?;
                let ar_p = ar.kids(ar_ps).filter(|&c| ar.kind(c) == k::PARAM).nth(idx)?;
                ar.kids(ar_p).find(|&c| crate::sig::is_ty(ar.kind(c)))?
            }
            _ => return None,
        };
        let tnode = ar.strip_parens(tnode);
        (ar.kind(tnode) == k::TY_FN).then_some(tnode)
    }

    /// Whether `t` is unsized: `str`, a slice, a trait object, or a struct whose last field is one of them.
    fn is_unsized(&self, t: u32) -> bool {
        let e = self.cx.tys.ent(t);
        matches!(e[0], tk::STR | tk::SLICE | tk::DYN)
            || (e[0] == tk::ADT
                && self.cx.w.kind(e[1]) == dk::STRUCT
                && self
                    .cx
                    .f
                    .fields
                    .get(&e[1])
                    .and_then(|f| f.last())
                    .and_then(|&f| self.cx.w.ty_of.get(f as usize))
                    .is_some_and(|&ft| matches!(self.cx.tys.kind(ft), tk::STR | tk::SLICE | tk::DYN)))
    }

    /// Whether fn `d`'s signature returns `!`.
    fn returns_never(&self, d: u32) -> bool {
        let sig = self.cx.w.ty_of.get(d as usize).copied().unwrap_or(0);
        let e = self.cx.tys.ent(sig);
        e[0] == tk::FN_PTR && self.cx.tys.list(e[1]).last().is_some_and(|&o| self.cx.tys.kind(o) == tk::NEVER)
    }

    pub(crate) fn call(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let callee = kids[0];
        let (callee_def, ctor) = self.call_callee(n, callee, true);
        if ctor {
            let mut vs = SmallU32::default();
            for &a in &kids[1..] {
                vs.push(self.val_node(a)?);
            }
            // Tuple enum variants own their own fields; split only multi-lifetime enums (single-lifetime enums
            // like `Option<&T>` inherit their payload's split via `fold_vals`).
            let owner = match callee_def {
                Some(d) if self.cx.w.kind(d) == dk::VARIANT => {
                    self.cx.tys.lifetimes.get(&self.cx.w.parent(d)).is_some_and(|&n| n >= 2).then_some(d)
                }
                _ => self.adt_def(ty),
            };
            if let Some(owner) = owner
                && self.sigs.struct_field_buckets(self.shared, self.cx, owner).is_some_and(|b| b.len() == vs.len())
            {
                let r = self.val_for(ty);
                self.def_val(r, n);
                for (i, &v) in vs.iter().enumerate() {
                    let mask = self.sigs.struct_fields[&owner].as_deref().unwrap()[i];
                    self.use_val(v, n);
                    self.flow_struct_field(v, r, mask);
                }
                return Ok(Op::val(r, ty));
            }
            let merge = self.is_multi_region_adt(ty);
            return Ok(self.fold_vals(vs.as_slice(), ty, n, merge));
        }
        if callee_def.is_some() {
            let vs = self.eval_args(&kids[1..])?;
            return Ok(Op::val(self.finish_call(n, ty, callee_def, vs.as_slice(), None), ty));
        }
        // Call of a value: closure by its kind, else value itself (fn pointer, `&dyn Fn`, parameter).
        let c = self.adj(callee)?;
        let e = self.cx.tys.ent(c.ty);
        let through = self.tb.callee.get(&n).and_then(|c| self.cx.fn_calls.iter().position(|&d| d == c.0)).map(|i| i % 3);
        let kind = match through {
            Some(k) => Some(k as u32),
            None if e[0] == tk::CLOSURE => {
                let args = self.cx.tys.list(e[2]);
                Some(args.len().checked_sub(3).map_or(2, |i| args[i].wrapping_sub(concorde_ty::consts::ty::INT0)))
            }
            None => None,
        };
        let c = if kind.is_some() && matches!(e[0], tk::REF | tk::REF_MUT) && matches!(c.k, OpK::P(_)) {
            self.deref_builtin(c, callee)
        } else {
            c
        };
        let c_kind = self.cx.tys.kind(c.ty);
        let summarized = if self.summarizing && c_kind == tk::CLOSURE {
            let value = match &c.k {
                OpK::V(v) => *v,
                OpK::P(p)
                    if p.projs.is_empty()
                        || (p.projs.len() == 1 && matches!(p.projs.first(), Some(Proj::Deref(_)))) =>
                {
                    self.root_val(p)
                }
                _ => NONE,
            };
            self.has_val_flag(value, VF_SUMMARIZED).then_some((value, self.val_closure_idx(value)))
        } else {
            None
        };
        let cv = match kind {
            Some(0) => self.borrow(c, false, None, callee, false),
            Some(1) if c_kind == tk::CLOSURE => {
                // Invoking a `FnMut` closure never stores its `INNER` captures back into its `TOP` return-loan slot.
                self.borrow_expr_mode(None, c, true, None, callee, true, BorrowRead::NoWriteBack)
            }
            Some(1) => self.borrow(c, true, None, callee, true),
            _ => self.consume(c, callee),
        };
        let vs = self.eval_args(&kids[1..])?;
        let r = self.finish_call(n, ty, None, vs.as_slice(), Some(cv));
        if self.summarizing && r != NONE {
            // Inside closure summary mode, record precise dependency edges in `k.summary_edges` only (never forcing
            // caller lifetime equations for higher-ranked generic callbacks like `OP: FnOnce(ProbeContext<'_, 'tcx>) -> R`):
            // - Summarized local/sibling closures: use their exact `ClosureSummary` (`param_mask` + `cap_mask` via `v.TOP`,
            //   never leaking `v.INNER` captures like `&mut universe_of_region` or `&mut self` receiver borrows!).
            // - Plain `fn(...) -> ...` function pointers (`tk::FN_PTR`): flow arguments conservatively (`|| id(&local)`).
            let edges = &mut self.k.summary_edges;
            if let Some((v, opt_ci)) = summarized {
                let sum = opt_ci.and_then(|ci| self.k.closure_summaries.get(ci)).filter(|s| s.known);
                let (param_mask, returns_any_cap) = match sum {
                    Some(s) => (s.param_mask, s.cap_mask.iter().any(|&m| m != 0)),
                    None => (7u8, true),
                };
                if param_mask != 0 {
                    let arg_sb = if param_mask & (1 | 2) == 0 { INNER } else { ALL };
                    for &arg in vs.as_slice() {
                        push_flow(edges, arg, arg_sb, r, ALL);
                    }
                }
                if returns_any_cap {
                    push_flow(edges, v, TOP, r, ALL);
                }
            } else if c_kind == tk::FN_PTR {
                for &arg in vs.as_slice() {
                    push_flow(edges, arg, ALL, r, ALL);
                }
            }
        }
        Ok(Op::val(r, ty))
    }

    pub(crate) fn method(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let recv = self.adj(kids[0])?;
        let by_ref = match (&recv.k, self.tb.callee.get(&n)) {
            (OpK::P(_), Some((d, args))) => {
                let sr = self.shared.self_ref_cached(self.cx, *d);
                let in_trait = self.cx.w.kind(self.cx.w.parent(*d)) == dk::TRAIT;
                let self_arg = if in_trait { args.first().map_or(0, |&a| self.cx.tys.kind(a)) } else { 0 };
                let recv_ref = matches!(self.cx.tys.kind(recv.ty), tk::REF | tk::REF_MUT);
                match (sr, self_arg) {
                    (1, _) => Some(false),
                    (2, _) => Some(true),
                    (0, tk::REF) if !recv_ref => Some(false),
                    (0, tk::REF_MUT) if !recv_ref => Some(true),
                    (0, _) if self.is_pin_mut(recv.ty) && crate::sig::pin_shared_self_of(self.cx.ar, self.cx.w, *d) => {
                        Some(false)
                    }
                    _ if self.is_unsized(recv.ty) => Some(false),
                    _ => None,
                }
            }
            _ => None,
        };
        let rv = match by_ref {
            Some(m) => {
                let recv_v = match &recv.k {
                    OpK::V(v) => *v,
                    OpK::P(p) => self.root_val(p),
                };
                let read = self.method_borrow_read(n, recv.ty, recv_v, m);
                self.borrow_expr_mode(Some(kids[0]), recv, m, m.then_some(n), kids[0], true, read)
            }
            None => self.consume(recv, kids[0]),
        };
        let mut vs = SmallU32::default();
        vs.push(rv);
        for &a in &kids[2..] {
            vs.push(self.arg_node(a)?);
        }
        Ok(Op::val(self.finish_call(n, ty, self.tb.callee.get(&n).map(|c| c.0), vs.as_slice(), None), ty))
    }

    /// A call argument: a `&mut` place passed on is reborrowed (`&mut *x`), not moved.
    pub fn arg_node(&mut self, a: u32) -> Result<u32, Gave> {
        let o = self.adj(a)?;
        if matches!(o.k, OpK::P(_)) && self.cx.tys.kind(o.ty) == tk::REF_MUT {
            let d = self.deref_builtin(o, a);
            let call = self.receiver_of(a);
            return Ok(self.borrow(d, true, call, a, false));
        }
        Ok(self.consume(o, a))
    }

    /// Chooses `BorrowRead` for the `&self`/`&mut self` receiver of `call_node`.
    pub(crate) fn method_borrow_read(&mut self, call_node: u32, recv_ty: u32, recv_val: u32, mutable: bool) -> BorrowRead {
        if self.kind(call_node) != k::E_METHOD {
            return BorrowRead::All;
        }
        let Some(&(d, _)) = self.tb.callee.get(&call_node) else { return BorrowRead::All };
        let ret_carries = self.carries(self.nty(call_node));
        let is_split_val = self.has_val_flag(recv_val, VF_SPLIT_ITER);
        let kids = self.kids(call_node);
        let ref_map_args = mutable
            && kids.len() == 4
            && !self.carries(self.nty(kids[2]))
            && self.is_shared_ref_or_ref_tuple(self.nty(kids[3]));
        let ed = self.fn_edition(d);
        let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
        let is_split_ref_map_insert = ref_map_args
            && sig.known
            && sig.self_ref == 2
            && sig.flows.iter().any(|&[src, src_b, dst, _]| src == 2 && src_b != INNER && dst == 0)
            && sig.flows.iter().all(|&[src, _, dst, _]| {
                src == 1 || (src == 0 && dst == OUT) || (src == 2 && (dst == 0 || dst == OUT))
            });
        if mutable
            && sig.known
            && (is_split_ref_map_insert || !sig.flows.iter().any(|&[src, _, dst, _]| src == 0 && (dst != OUT || ret_carries)))
        {
            if sig.self_mut_disjoint_lts
                && self.adt_def(recv_ty).is_some_and(|adt| self.shared.struct_disjoint_lt_fields(self.cx, adt))
            {
                return BorrowRead::WriteOnlyKeepFields;
            }
            return BorrowRead::WriteOnly;
        }
        let (
            self_adt_inner,
            self_adt_top,
            ret_self_assoc_sym,
            self_assoc_only_in_out,
            self_assoc_only_everywhere,
            self_only_to_out,
        ) = (
            sig.self_adt_inner_only,
            sig.self_adt_top_only,
            sig.ret_self_assoc_sym,
            sig.self_assoc_only_in_out,
            sig.self_assoc_only_everywhere,
            sig.known
                && (sig.static_inputs & 1) == 0
                && !sig.flows.iter().any(|&[src, _, dst, _]| src == 0 && dst != OUT),
        );
        let wk = self.shared.well_known(self.cx);
        if WellKnown::has(&wk.pin_as_ref, d)
            && self.adt_def(recv_ty).is_some()
            && let Some(&p_ty) = self.cx.tys.list(self.cx.tys.ent(recv_ty)[2]).first()
            && self.cx.tys.ok(p_ty)
        {
            let pe = self.cx.tys.ent(p_ty);
            if matches!(pe[0], tk::REF | tk::REF_MUT)
                || (pe[0] == tk::ADT && self.shared.deref_adt_inner_only(self.cx, pe[1]))
            {
                return BorrowRead::InnerOnly;
            }
        }
        if WellKnown::has(&wk.slice_concat, d) && self.is_ref_elem_seq_ty(recv_ty) {
            return BorrowRead::InnerOnly;
        }
        if let Some(asym) = ret_self_assoc_sym
            && self.has_val_flag(recv_val, VF_SPLIT_OUT)
            && self.shared.assoc_ty_param_drops_refs(self.cx, recv_ty, asym)
        {
            return BorrowRead::InnerOnly;
        }
        if WellKnown::has(&wk.vec_as_slice, d)
            && self.is_ref_elem_seq_ty(recv_ty)
            && self.call_arg_is_adt_inner_only(call_node)
        {
            return BorrowRead::InnerOnly;
        }
        if WellKnown::has(&wk.mut_item_consumers, d) || (self_assoc_only_in_out && is_split_val) {
            if WellKnown::has(&wk.mut_item_consumers, d) && wk.projects_slice_item(self.cx, recv_ty, d) {
                // Advancing `slice::{Iter, IterMut}` never stores references back into the iterator.
                return BorrowRead::NoWriteBack;
            }
            if !self.has_val_flag(recv_val, VF_SPLIT_FUTURE_ITER)
                && (is_split_val || wk.is_split_iter_adapter(self.cx, recv_ty))
            {
                return BorrowRead::TopOnly;
            }
            if WellKnown::has(&wk.mut_item_consumers, d)
                && let Some(adt) = self.adt_def(recv_ty)
                && self.shared.iter_adt_inner_only(self.cx, adt)
            {
                return BorrowRead::InnerOnly;
            }
        }
        if self_assoc_only_everywhere
            && self.shared.trait_ref_mut_drops_outer_lt(self.cx, self.cx.w.parent(d), recv_ty)
        {
            return BorrowRead::InnerOnly;
        }
        if (self_adt_inner || self_adt_top) && (self.is_multi_region_adt(recv_ty) || self.is_single_ref_wrapper_ty(recv_ty)) {
            return if self_adt_inner { BorrowRead::InnerOnly } else { BorrowRead::TopOnly };
        }
        if self_only_to_out
            && self.is_multi_region_adt(recv_ty)
            && generic_param_arg_adt_inner_only(self.cx, d, 0, recv_ty, true)
        {
            return BorrowRead::InnerOnly;
        }
        BorrowRead::All
    }

    /// True if call/method expression `n` is passed directly as an argument whose callee's `arg_adt_inner_only` is set.
    pub(crate) fn call_arg_is_adt_inner_only(&mut self, n: u32) -> bool {
        let Some((_, d, arg_idx)) = self.parent_call_arg(n) else { return false };
        let ed = self.fn_edition(d);
        let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
        sig.known && (sig.arg_adt_inner_only & (1u32 << arg_idx)) != 0
    }

    /// Chooses `BorrowRead` for an explicit `&expr` / `&mut expr` node `n` passed as a call/method argument.
    pub(crate) fn ref_arg_borrow_read(&mut self, n: u32, pointee_ty: u32, mutable: bool) -> BorrowRead {
        let is_ref_seq = self.is_ref_elem_seq_ty(pointee_ty);
        if self.has_adj(n)
            && let Some(adjs) = self.tb.adj.get(&n)
            && !adjs.iter().all(|a| {
                matches!(a, Adj::Deref { overloaded: false } | Adj::Borrow { .. } | Adj::Unsize)
                    || (is_ref_seq && matches!(a, Adj::Deref { overloaded: true }))
            })
        {
            return BorrowRead::All;
        }
        let Some((p, d, arg_idx)) = self.parent_call_arg(n) else { return BorrowRead::All };
        let ret_carries = self.carries(self.nty(p));
        let is_closure_ty = self.cx.tys.kind(pointee_ty) == tk::CLOSURE;
        let target_val = if !self.k.val_flags.is_empty() && (is_closure_ty || self.tb.coerce_to.contains_key(&n)) {
            self.kids(n).first().and_then(|&target| self.local_val_of_path(target))
        } else {
            None
        };
        let target_is_split_future_iter = target_val.is_some_and(|v| self.has_val_flag(v, VF_SPLIT_FUTURE_ITER));
        let summarized = is_closure_ty
            && self.kids(n).first().is_some_and(|&target| {
                target_val.is_some_and(|v| self.has_val_flag(v, VF_SUMMARIZED))
                    || self.k.closures.get(&target).and_then(|&ci| self.k.closure_summaries.get(ci)).is_some_and(|s| s.known)
            });
        let ed = self.fn_edition(d);
        let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
        if !sig.known {
            return BorrowRead::All;
        }
        // Project a summarized closure's return loans (`TOP`) into `(&F).INNER` before implicit reborrow slot merge
        // when the callee only invokes the callback (never returning/storing `&F` itself or mutating it).
        if summarized
            && (arg_idx < 32 && (sig.cb_out_inputs & (1u32 << arg_idx)) != 0)
            && (sig.static_inputs & (1u32 << arg_idx)) == 0
            && sig.flows.iter().all(|&[src, sb, dst, _]| {
                dst as usize != arg_idx && (src as usize != arg_idx || matches!(sb, CB_VALUE | CB_REF))
            })
        {
            return BorrowRead::TopOnly;
        }
        if mutable {
            if !sig.flows.iter().any(|&[src, _, dst, _]| src as usize == arg_idx && (dst != OUT || ret_carries)) {
                if arg_idx == 0
                    && sig.self_mut_disjoint_lts
                    && self.adt_def(pointee_ty).is_some_and(|adt| self.shared.struct_disjoint_lt_fields(self.cx, adt))
                {
                    return BorrowRead::WriteOnlyKeepFields;
                }
                return BorrowRead::WriteOnly;
            }
            if (sig.cb_out_inputs & (1u32 << arg_idx)) != 0 && self.cx.tys.kind(pointee_ty) == tk::CLOSURE {
                return BorrowRead::ClosureRef;
            }
        }
        let inner_only = arg_idx < 32 && (sig.arg_adt_inner_only & (1u32 << arg_idx)) != 0;
        let arg_only_to_out = arg_idx < 32
            && (sig.static_inputs & (1u32 << arg_idx)) == 0
            && !sig.flows.iter().any(|&[src, _, dst, _]| src as usize == arg_idx && dst != OUT);
        // Coercing `&mut Filter<...>` to `&mut dyn Iterator<Item = T>` exposes only `Item` (`TOP`) when the outer
        // `&mut` never escapes and there is no explicit `+ 'a` bound on the `dyn Iterator` trait object.
        if let Some(&to) = self.tb.coerce_to.get(&n)
            && !target_is_split_future_iter
            && self.shared.well_known(self.cx).is_split_iter_adapter(self.cx, pointee_ty)
            && !sig.flows.iter().any(|&[src, sb, _, _]| src as usize == arg_idx && sb != INNER)
            && (arg_idx < 32 && (sig.static_inputs & (1u32 << arg_idx)) == 0)
            && self.is_dyn_iter_ref(d, arg_idx, to)
        {
            return BorrowRead::TopOnly;
        }
        if inner_only && (is_ref_seq || self.is_multi_region_adt(pointee_ty)) {
            return BorrowRead::InnerOnly;
        }
        if arg_only_to_out
            && self.is_multi_region_adt(pointee_ty)
            && generic_param_arg_adt_inner_only(self.cx, d, arg_idx, pointee_ty, true)
        {
            return BorrowRead::InnerOnly;
        }
        if arg_only_to_out
            && self.cx.tys.ok(pointee_ty)
            && self.cx.tys.ent(pointee_ty)[0] == tk::ADT
            && let adt = self.cx.tys.ent(pointee_ty)[1]
            && !self.cx.tys.lifetimes.contains_key(&adt)
            && self.cx.tys.list(self.cx.tys.ent(pointee_ty)[2]).len() >= 2
            && self.sigs.struct_field_buckets(self.shared, self.cx, adt).is_some()
            && let Some(bucket) = crate::sig_adt::type_param_adt_ref_arg_split(self.cx, self.shared, d, arg_idx, adt)
        {
            return if bucket == 1 { BorrowRead::TopOnly } else { BorrowRead::InnerOnly };
        }
        BorrowRead::All
    }

    /// True iff `to` is `&[mut] dyn Iterator<...>` and parameter `arg` of `d` has no explicit `+ 'lt` lifetime bound
    /// (so the trait object's default lifetime bound is tied strictly to the outer `&[mut]` reference).
    fn is_dyn_iter_ref(&self, d: u32, arg: usize, to: u32) -> bool {
        let Some((iter, _)) = self.shared.well_known(self.cx).iter_trait else { return false };
        let tys = &self.cx.tys;
        let Some(obj) = tys.pointee(to) else { return false };
        let e = tys.ent(obj);
        if e[0] != tk::DYN || tys.list(e[1]).first() != Some(&iter) {
            return false;
        }
        let ar = self.cx.ar;
        let node = self.cx.w.defs[d as usize].node;
        let Some(params) = ar.kids(node).find(|&x| ar.kind(x) == k::PARAMS) else { return false };
        let Some(param) = ar.kids(params).filter(|&x| matches!(ar.kind(x), k::PARAM | k::SELF_PARAM)).nth(arg) else {
            return false;
        };
        let Some(ty) = ar.kids(param).find(|&x| crate::sig::is_ty(ar.kind(x))) else { return false };
        let Some(x) = ar.ref_parts(ar.strip_parens(ty)).1 else { return false };
        let x = ar.strip_parens(x);
        ar.kind(x) == k::TY_DYN && !ar.kids(x).any(|b| ar.kind(b) == k::LIFETIME_BOUND)
    }
}

/// True if type `t` has no `&`/`&mut`, no `dyn`/closure/opaque, and no ADT or projection trait with lifetime
/// parameters — so any regions carried by `t` can only come from outer type parameters (never a local `&'a` borrow).
fn ty_only_param_regions(cx: &crate::Cx<'_>, t: u32, depth: u32) -> bool {
    if depth > 8 || t == 0 || t & concorde_ty::consts::CONST_TAG != 0 || !cx.tys.ok(t) {
        return false;
    }
    let e = cx.tys.ent(t);
    match e[0] {
        tk::PARAM | tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::STR | tk::NEVER => true,
        tk::SLICE | tk::ARRAY | tk::PTR_CONST | tk::PTR_MUT => ty_only_param_regions(cx, e[1], depth + 1),
        tk::TUPLE => cx.tys.list(e[1]).iter().all(|&x| {
            x & concorde_ty::consts::CONST_TAG != 0 || ty_only_param_regions(cx, x, depth + 1)
        }),
        tk::ADT => {
            !cx.tys.lifetimes.contains_key(&e[1])
                && cx.tys.list(e[2]).iter().all(|&x| {
                    x & concorde_ty::consts::CONST_TAG != 0 || ty_only_param_regions(cx, x, depth + 1)
                })
        }
        tk::ALIAS_PROJ => {
            let tr = cx.w.parent(e[1]);
            let tr_node = cx.w.defs.get(tr as usize).map_or(u32::MAX, |d| d.node);
            let tr_no_lt = tr != concorde_check::ast::NONE
                && !cx.tys.lifetimes.contains_key(&tr)
                && cx.ar.kind(tr_node) == k::TRAIT
                && !cx.ar.kids(tr_node).any(|c| {
                    cx.ar.kind(c) == k::GENERICS && cx.ar.kids(c).any(|g| cx.ar.kind(g) == k::LIFETIME_PARAM)
                });
            tr_no_lt
                && cx.tys.list(e[2]).iter().all(|&x| {
                    x & concorde_ty::consts::CONST_TAG != 0 || ty_only_param_regions(cx, x, depth + 1)
                })
        }
        _ => false,
    }
}

/// Resolves `(param_index_in_args, concrete_arg_ty)` for type param `sym` (`SELF_COND` = 0) of fn `d`.
fn param_arg_of(cx: &crate::Cx<'_>, d: u32, sym: u32, args: &[u32]) -> Option<(usize, u32)> {
    if sym == crate::sig::SELF_COND {
        return args.first().copied().map(|t| (0, t));
    }
    for owner in [d, cx.w.parent(d)] {
        let Some(pds) = cx.f.param_defs.get(&owner) else { continue };
        for &pd in pds {
            if cx.w.defs.get(pd as usize).is_some_and(|x| x.name == sym) {
                let &idx = cx.f.param_index.get(&pd)?;
                return args.get(idx as usize).copied().map(|t| (idx as usize, t));
            }
        }
    }
    None
}

/// Whether type parameter `sym` of fn `d` (or of its impl or trait; `SELF_COND`: the trait's `Self`) is
/// instantiated in `args` with a type that can hold a region (unknown: yes).
fn param_carries_with(
    cx: &crate::Cx<'_>,
    shared: &SharedCache,
    carry_memo: &mut FxMap<u32, bool>,
    d: u32,
    sym: u32,
    args: &[u32],
) -> bool {
    param_arg_of(cx, d, sym, args).is_none_or(|(_, t)| shared.carries_fast(cx, t, carry_memo))
}

/// Collects all `<Param(p_idx) as Trait>::Assoc` projections appearing in `t`, returning `false` if `Param(p_idx)`
/// appears bare (unprojected) anywhere in `t` or inside an unsupported type form.
fn collect_ret_projs(cx: &crate::Cx<'_>, t: u32, p_idx: u32, assocs: &mut SmallU32, depth: u32) -> bool {
    if depth >= 10 || !cx.tys.ok(t) {
        return false;
    }
    let e = cx.tys.ent(t);
    match e[0] {
        tk::PARAM => e[1] != p_idx,
        tk::ALIAS_PROJ => {
            let pargs = cx.tys.list(e[2]);
            let Some(&self_arg) = pargs.first() else { return false };
            if self_arg & concorde_ty::consts::CONST_TAG == 0
                && cx.tys.ok(self_arg)
                && cx.tys.ent(self_arg)[0] == tk::PARAM
                && cx.tys.ent(self_arg)[1] == p_idx
            {
                if !assocs.as_slice().contains(&e[1]) {
                    assocs.push(e[1]);
                }
                pargs[1..].iter().all(|&a| {
                    a & concorde_ty::consts::CONST_TAG != 0 || collect_ret_projs(cx, a, p_idx, assocs, depth + 1)
                })
            } else {
                pargs.iter().all(|&a| {
                    a & concorde_ty::consts::CONST_TAG != 0 || collect_ret_projs(cx, a, p_idx, assocs, depth + 1)
                })
            }
        }
        tk::ADT => cx.tys.list(e[2]).iter().all(|&a| {
            a & concorde_ty::consts::CONST_TAG != 0 || collect_ret_projs(cx, a, p_idx, assocs, depth + 1)
        }),
        tk::TUPLE => cx.tys.list(e[1]).iter().all(|&a| collect_ret_projs(cx, a, p_idx, assocs, depth + 1)),
        tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::ARRAY | tk::SLICE => {
            collect_ret_projs(cx, e[1], p_idx, assocs, depth + 1)
        }
        tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::STR | tk::NEVER => true,
        _ => false,
    }
}

/// Whether passing `w` (or `&[mut] w` when `by_ref` is true), where `w: Adt<'a, Rest...>` is a multi-region ADT,
/// to generic parameter `arg_idx` of `d` (`f: F` / `f: &[mut] F`) can only flow `w.INNER` (never `w.TOP = 'a`) into
/// `d`'s return value: every mention of `F` in `d`'s return type is projected through `F::Assoc`, `F` carries no
/// lifetime outlives bound (`F: 'x`), and every `impl Tr<...> for Adt<'a, ...>` for the relevant trait
/// bounds/projections drops `'a` from both the trait args and those associated types (e.g. `postcard-core`'s
/// `try_take_str(&mut ByRef<'_, Slice<'de>>)` and `serde(untagged)` `deserialize(ContentRefDe<'_, 'de, E>)`).
fn generic_param_arg_adt_inner_only(
    cx: &crate::Cx<'_>,
    d: u32,
    arg_idx: usize,
    adt_ty: u32,
    by_ref: bool,
) -> bool {
    if !cx.tys.ok(adt_ty) || cx.tys.ent(adt_ty)[0] != tk::ADT {
        return false;
    }
    let adt = cx.tys.ent(adt_ty)[1];
    let fn_ty = cx.w.ty_of.get(d as usize).copied().unwrap_or(0);
    if !cx.tys.ok(fn_ty) || cx.tys.ent(fn_ty)[0] != tk::FN_PTR {
        return false;
    }
    let sig_list = cx.tys.list(cx.tys.ent(fn_ty)[1]);
    if sig_list.len() < 2 + arg_idx {
        return false;
    }
    let param_ty = sig_list[1 + arg_idx];
    let ret_ty = *sig_list.last().unwrap();
    let inner_param = if by_ref {
        if !cx.tys.ok(param_ty) || !matches!(cx.tys.ent(param_ty)[0], tk::REF | tk::REF_MUT) {
            return false;
        }
        cx.tys.ent(param_ty)[1]
    } else {
        param_ty
    };
    if !cx.tys.ok(inner_param) || cx.tys.ent(inner_param)[0] != tk::PARAM {
        return false;
    }
    let p_idx = cx.tys.ent(inner_param)[1];
    let parent = cx.w.parent(d);
    let param_sym = if p_idx == 0
        && parent != concorde_check::ast::NONE
        && cx.w.kind(parent) == concorde_resolve::consts::dk::TRAIT
    {
        Some(cx.ar.sym_self)
    } else {
        [d, parent].into_iter().find_map(|owner| {
            let pds = cx.f.param_defs.get(&owner)?;
            pds.iter().find_map(|&pd| {
                (cx.f.param_index.get(&pd).copied() == Some(p_idx))
                    .then(|| cx.w.defs.get(pd as usize).map(|x| x.name))
                    .flatten()
            })
        })
    };
    let Some(param_sym) = param_sym else {
        return false;
    };
    let fn_node = cx.w.defs.get(d as usize).map_or(u32::MAX, |x| x.node);
    let parent_node = if parent != concorde_check::ast::NONE {
        cx.w.defs.get(parent as usize).map_or(u32::MAX, |x| x.node)
    } else {
        u32::MAX
    };
    if crate::sig_adt::fn_param_has_outlives_bound(cx.ar, fn_node, parent_node, param_sym) {
        return false;
    }
    let mut assocs = SmallU32::default();
    if !collect_ret_projs(cx, ret_ty, p_idx, &mut assocs, 0) {
        return false;
    }
    let mut traits = SmallU32::default();
    for &ai in assocs.as_slice() {
        let tr = cx.w.parent(ai);
        if tr != concorde_check::ast::NONE && !traits.as_slice().contains(&tr) {
            traits.push(tr);
        }
    }
    let trait_has_lt = |tr: u32| -> bool {
        if cx.tys.lifetimes.contains_key(&tr) {
            return true;
        }
        let tn = cx.w.defs.get(tr as usize).map_or(u32::MAX, |x| x.node);
        cx.ar.kind(tn) == k::TRAIT
            && cx.ar.kids(tn).any(|c| {
                cx.ar.kind(c) == k::GENERICS && cx.ar.kids(c).any(|g| cx.ar.kind(g) == k::LIFETIME_PARAM)
            })
    };
    if parent != concorde_check::ast::NONE
        && cx.w.kind(parent) == concorde_resolve::consts::dk::TRAIT
        && p_idx == 0
        && trait_has_lt(parent)
        && !traits.as_slice().contains(&parent)
    {
        traits.push(parent);
    }
    for owner in [d, parent] {
        if owner == concorde_check::ast::NONE {
            continue;
        }
        for pr in cx.w.preds_of(owner) {
            if pr.kind != concorde_ty::consts::pk::TRAIT || pr.a == 0 {
                continue;
            }
            let pargs = cx.tys.list(pr.a);
            let Some(&sarg) = pargs.first() else { continue };
            if sarg & concorde_ty::consts::CONST_TAG == 0
                && cx.tys.ok(sarg)
                && cx.tys.ent(sarg)[0] == tk::PARAM
                && cx.tys.ent(sarg)[1] == p_idx
                && (pargs.len() > 1 || trait_has_lt(pr.b))
                && !traits.as_slice().contains(&pr.b)
            {
                traits.push(pr.b);
            }
        }
    }
    if traits.is_empty() {
        return false;
    }
    for &tr in traits.as_slice() {
        let Some(&seg) = cx.w.tseg.get(tr as usize) else { return false };
        if seg[0] >= seg[2] || (seg[2] as usize) > cx.w.tent.len() {
            return false;
        }
        let entries = &cx.w.tent[seg[0] as usize..seg[2] as usize];
        if entries.iter().any(|en| {
            let st = cx.w.impls[en[2] as usize].self_ty;
            cx.tys.ok(st) && cx.tys.kind(st) == tk::PARAM
        }) {
            return false;
        }
        let mut saw = false;
        for en in entries {
            let imp = &cx.w.impls[en[2] as usize];
            if cx.tys.ok(imp.self_ty) {
                let ie = cx.tys.ent(imp.self_ty);
                if ie[0] == tk::ADT && ie[1] == adt {
                    saw = true;
                    let imp_node = cx.w.defs.get(imp.def as usize).map_or(u32::MAX, |x| x.node);
                    let mut an = SmallU32::default();
                    for &ai in assocs.as_slice() {
                        if cx.w.parent(ai) == tr {
                            let Some(ad) = cx.w.assoc_like(imp.def, ai) else { return false };
                            let anode = cx.w.defs.get(ad as usize).map_or(u32::MAX, |x| x.node);
                            if anode == u32::MAX {
                                return false;
                            }
                            an.push(anode);
                        }
                    }
                    if !crate::sig_adt::adt_impl_drops_leading_lt(cx.ar, imp_node, an.as_slice()) {
                        return false;
                    }
                }
            }
        }
        if !saw {
            return false;
        }
    }
    true
}

/// Whether every mention of type parameter `sym` in fn `d`'s lowered return type is inside `<Param as Trait>::Assoc`
/// projections whose concrete impls for `args[param_idx]` drop all regions of `args[param_idx]` (e.g.
/// `BinaryReader::visit_operator(&mut SingleFrameAdapter { visitor: &mut OperatorFactory }) -> Result<T::Output>`).
fn proj_out_drops_param_regions(
    cx: &crate::Cx<'_>,
    shared: &SharedCache,
    carry_memo: &mut FxMap<u32, bool>,
    d: u32,
    sym: u32,
    args: &[u32],
) -> bool {
    let Some((p_idx, concrete_t)) = param_arg_of(cx, d, sym, args) else { return false };
    let fn_ty = cx.w.ty_of.get(d as usize).copied().unwrap_or(0);
    if !cx.tys.ok(fn_ty) || cx.tys.ent(fn_ty)[0] != tk::FN_PTR {
        return false;
    }
    let Some(&ret_ty) = cx.tys.list(cx.tys.ent(fn_ty)[1]).last() else { return false };
    let mut assocs = SmallU32::default();
    if !collect_ret_projs(cx, ret_ty, p_idx as u32, &mut assocs, 0) || assocs.is_empty() {
        return false;
    }
    assocs
        .as_slice()
        .iter()
        .all(|&ai| assoc_item_drops_self_regions(cx, shared, carry_memo, ai, concrete_t, 0))
}

fn assoc_item_drops_self_regions(
    cx: &crate::Cx<'_>,
    shared: &SharedCache,
    carry_memo: &mut FxMap<u32, bool>,
    assoc_item: u32,
    concrete_t: u32,
    depth: u32,
) -> bool {
    if depth >= 6 || !cx.tys.ok(concrete_t) {
        return false;
    }
    if !shared.carries_fast(cx, concrete_t, carry_memo) {
        return true;
    }
    let tr = cx.w.parent(assoc_item);
    // An associated type explicitly bounded `: 'static` on its trait declaration
    // (`trait DynInfoType { type VTable: Copy + 'static; }`) cannot carry any non-`'static`
    // region from `Self` (e.g. `equator::traits::DynInfo::vtable(&self) -> &'static Self::VTable`).
    if cx.w.kind(tr) == dk::TRAIT
        && let Some(an) = cx.w.defs.get(assoc_item as usize).map(|d| d.node)
        && cx.ar.kind(an) == concorde_syntax::ast::TYPE_ALIAS
        && cx.ar.kids(an).any(|c| {
            cx.ar.kind(c) == concorde_syntax::ast::LIFETIME_BOUND && cx.ar.payload(c) == cx.ar.sym_static
        })
    {
        return true;
    }
    let Some(assoc_sym) = cx.w.defs.get(assoc_item as usize).map(|d| d.name) else { return false };
    let Some(trait_sym) = cx.w.defs.get(tr as usize).map(|d| d.name) else { return false };
    let Some(&seg) = cx.w.tseg.get(tr as usize) else { return false };
    if seg[0] >= seg[2] || (seg[2] as usize) > cx.w.tent.len() {
        return false;
    }
    let entries = &cx.w.tent[seg[0] as usize..seg[2] as usize];
    if entries.iter().any(|en| {
        let st = cx.w.impls[en[2] as usize].self_ty;
        cx.tys.ok(st) && cx.tys.kind(st) == tk::PARAM
    }) {
        return false;
    }
    let ce = cx.tys.ent(concrete_t);
    match ce[0] {
        tk::REF | tk::REF_MUT => {
            let mut saw = false;
            for en in entries {
                let imp = &cx.w.impls[en[2] as usize];
                if cx.tys.ok(imp.self_ty) && cx.tys.kind(imp.self_ty) == ce[0] {
                    saw = true;
                    let Some(ad) = cx.w.assoc_like(imp.def, assoc_item) else { return false };
                    let imp_node = cx.w.defs.get(imp.def as usize).map_or(u32::MAX, |x| x.node);
                    let assoc_node = cx.w.defs.get(ad as usize).map_or(u32::MAX, |x| x.node);
                    if !matches!(
                        crate::sig::assoc_impl_forward_step(cx.ar, imp_node, assoc_node, assoc_sym, trait_sym),
                        crate::sig::AssocForward::RefForward
                    ) {
                        return false;
                    }
                }
            }
            saw && assoc_item_drops_self_regions(cx, shared, carry_memo, assoc_item, ce[1], depth + 1)
        }
        tk::ADT => {
            let adt = ce[1];
            let mut ty_args = SmallU32::default();
            for &a in cx.tys.list(ce[2]) {
                if a & concorde_ty::consts::CONST_TAG == 0 {
                    ty_args.push(a);
                }
            }
            let mut saw = false;
            for en in entries {
                let imp = &cx.w.impls[en[2] as usize];
                if cx.tys.ok(imp.self_ty) {
                    let ie = cx.tys.ent(imp.self_ty);
                    if ie[0] == tk::ADT && ie[1] == adt {
                        saw = true;
                        let Some(ad) = cx.w.assoc_like(imp.def, assoc_item) else { return false };
                        let imp_node = cx.w.defs.get(imp.def as usize).map_or(u32::MAX, |x| x.node);
                        let assoc_node = cx.w.defs.get(ad as usize).map_or(u32::MAX, |x| x.node);
                        let crate::sig::AssocForward::AdtForward { proj_mask, bare_mask } =
                            crate::sig::assoc_impl_forward_step(cx.ar, imp_node, assoc_node, assoc_sym, trait_sym)
                        else {
                            return false;
                        };
                        for (k, &arg) in ty_args.as_slice().iter().enumerate().take(32) {
                            if (bare_mask >> k) & 1 != 0 && shared.carries_fast(cx, arg, carry_memo) {
                                return false;
                            }
                            if (proj_mask >> k) & 1 != 0
                                && !assoc_item_drops_self_regions(cx, shared, carry_memo, assoc_item, arg, depth + 1)
                            {
                                return false;
                            }
                        }
                    }
                }
            }
            saw
        }
        _ => false,
    }
}

/// Parallel `(ret_ast, ret_ty)` soundness check confirming `ret_ast` contains no elided (`'_`), bound (`binder_syms`),
/// or alias-hidden lifetime slots that `concorde_ty::binder` skips.
fn fn_ptr_ret_closed(cx: &crate::Cx<'_>, ast: u32, ty: u32, binder_syms: &[u32], depth: u8) -> bool {
    if depth > 8 || !cx.tys.ok(ty) {
        return false;
    }
    let ar = &cx.ar;
    let n = ar.strip_parens(ast);
    let te = cx.tys.ent(ty);
    match (ar.kind(n), te[0]) {
        (k::TY_NEVER, tk::NEVER) => true,
        (k::TY_PATH, tk::BOOL | tk::CHAR | tk::INT | tk::UINT | tk::FLOAT | tk::STR | tk::NEVER | tk::PARAM) => {
            let Some(seg) = ar.last_plain_seg(n) else { return false };
            let (lts, tys) = ar.seg_lts_tys(seg);
            lts.is_empty() && tys.is_empty() && !ar.kids(seg).any(|c| ar.kind(c) == k::ASSOC_BINDING)
        }
        (k::TY_TUPLE, tk::TUPLE) => {
            let mut ast_kids = SmallU32::default();
            for c in ar.kids(n).filter(|&c| crate::sig::is_ty(ar.kind(c))) {
                ast_kids.push(c);
            }
            let ty_kids = cx.tys.list(te[1]);
            ast_kids.len() == ty_kids.len()
                && ast_kids
                    .as_slice()
                    .iter()
                    .zip(ty_kids)
                    .all(|(&a, &t)| fn_ptr_ret_closed(cx, a, t, binder_syms, depth + 1))
        }
        (k::TY_ARRAY, tk::ARRAY) | (k::TY_SLICE, tk::SLICE) | (k::TY_PTR, tk::PTR_CONST | tk::PTR_MUT) => ar
            .kids(n)
            .find(|&c| crate::sig::is_ty(ar.kind(c)))
            .is_some_and(|c| fn_ptr_ret_closed(cx, c, te[1], binder_syms, depth + 1)),
        (k::TY_REF, tk::REF | tk::REF_MUT) => {
            let (Some(lt), Some(inner)) = ar.ref_parts(n) else { return false };
            let sym = ar.payload(lt);
            sym != ar.sym_anon
                && !binder_syms.contains(&sym)
                && fn_ptr_ret_closed(cx, inner, te[1], binder_syms, depth + 1)
        }
        (k::TY_PATH, tk::ADT) => {
            let Some(seg) = ar.last_plain_seg(n) else { return false };
            if ar.payload(seg) != cx.w.defs[te[1] as usize].name
                || ar.kids(seg).any(|c| ar.kind(c) == k::ASSOC_BINDING)
            {
                return false;
            }
            let (lts, tys) = ar.seg_lts_tys(seg);
            let need_lts = cx.tys.lifetimes.get(&te[1]).copied().unwrap_or(0) as usize;
            if lts.len() != need_lts
                || lts.as_slice().iter().any(|&lt| {
                    let sym = ar.payload(lt);
                    sym == ar.sym_anon || binder_syms.contains(&sym)
                })
            {
                return false;
            }
            let ty_args = cx.tys.list(te[2]);
            let mut ti = 0usize;
            for &t in ty_args {
                if t & concorde_ty::consts::CONST_TAG != 0 {
                    continue;
                }
                if let Some(&a) = tys.as_slice().get(ti) {
                    if !fn_ptr_ret_closed(cx, a, t, binder_syms, depth + 1) {
                        return false;
                    }
                    ti += 1;
                } else {
                    // Only permit region-free defaulted trailing type arguments (e.g. `Global` in `Vec<T>`).
                    if !cx.tys.ok(t)
                        || cx.tys.kind(t) != tk::ADT
                        || cx.tys.lifetimes.get(&cx.tys.ent(t)[1]).copied().unwrap_or(0) != 0
                        || !cx.tys.list(cx.tys.ent(t)[2]).is_empty()
                    {
                        return false;
                    }
                }
            }
            ti == tys.len()
        }
        _ => false,
    }
}
