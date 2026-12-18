//! Post-unification verification and `TypedBody` materialization for `gpu2::co_check`.

use super::ty::{is_closed, is_coercion_trivial, is_ref_reborrow_trivial, scalar_kind_closed};
use super::{CLAIMED, CoerceMode, PackedBody, PostCheck, UNCLAIMED};
use crate::ast::{Body, k};
use crate::cx::Adj;
use crate::exec::typed_node;
use crate::gpu::punify_metal::PRes;
use crate::infer::{CLASS_FLOAT, CLASS_INT};
use crate::typed::TypedBody;
use concorde_ty::consts::{UNSET, tk, ty};
use concorde_ty::solve_cpu::Tcx;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Claims the next unclaimed chunk from the front (`0, 1, 2, ...`) for a CPU worker.
pub fn claim_front(states: &[AtomicU8], cpu_next: &AtomicUsize) -> Option<usize> {
    loop {
        let c = cpu_next.fetch_add(1, Ordering::Relaxed);
        if c >= states.len() {
            return None;
        }
        if states[c].compare_exchange(UNCLAIMED, CLAIMED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            return Some(c);
        }
    }
}

/// Claims up to `max_chunks` unclaimed chunks from the back (`n - 1, n - 2, ...`) for the GPU feeder.
/// Stops immediately once the two ends meet.
pub fn claim_back_batch(states: &[AtomicU8], gpu_next: &AtomicUsize, max_chunks: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(max_chunks);
    while out.len() < max_chunks {
        let cur = gpu_next.load(Ordering::Acquire);
        if cur == 0 {
            break;
        }
        if gpu_next.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire).is_err() {
            continue;
        }
        let c = cur - 1;
        if states[c].compare_exchange(UNCLAIMED, CLAIMED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            out.push(c);
        } else {
            break;
        }
    }
    out
}

/// Adaptive back claim for the GPU feeder: skips unsuitable chunks, tapers `16 -> 8 -> 4 -> 1` as the ends
/// converge, and stops at `rem <= min_remain` so the feeder finishes slightly ahead of the last CPU workers.
pub fn claim_back_gpu(
    states: &[AtomicU8],
    suitable: &[bool],
    cpu_next: &AtomicUsize,
    gpu_next: &AtomicUsize,
    max_chunks: usize,
    min_remain: usize,
) -> Vec<usize> {
    claim_back_gpu_lazy(states, cpu_next, gpu_next, max_chunks, min_remain, |c| suitable[c])
}

/// Like [`claim_back_gpu`], evaluating `is_suitable(c)` lazily on the GPU feeder thread over immutable chunk
/// metadata so the main thread wakes CPU workers immediately without running `no_preds`/`is_closed` up front.
pub(crate) fn claim_back_gpu_lazy(
    states: &[AtomicU8],
    cpu_next: &AtomicUsize,
    gpu_next: &AtomicUsize,
    max_chunks: usize,
    min_remain: usize,
    mut is_suitable: impl FnMut(usize) -> bool,
) -> Vec<usize> {
    let rem = gpu_next.load(Ordering::Acquire).saturating_sub(cpu_next.load(Ordering::Acquire));
    if rem <= min_remain {
        return Vec::new();
    }
    let avail = rem - min_remain;
    let q = (max_chunks / 4).max(1);
    let want = if avail >= min_remain * 4 {
        max_chunks
    } else if avail >= min_remain * 2 {
        (max_chunks / 2).max(1)
    } else if avail >= min_remain {
        q
    } else {
        (avail / 4).clamp(1, q)
    };
    let mut out = Vec::with_capacity(want);
    while out.len() < want {
        let cur = gpu_next.load(Ordering::Acquire);
        if cur <= cpu_next.load(Ordering::Acquire).saturating_add(min_remain) {
            break;
        }
        if gpu_next.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire).is_err() {
            continue;
        }
        let c = cur - 1;
        if states[c].load(Ordering::Acquire) == UNCLAIMED
            && is_suitable(c)
            && states[c].compare_exchange(UNCLAIMED, CLAIMED, Ordering::AcqRel, Ordering::Acquire).is_ok()
        {
            out.push(c);
        }
    }
    out
}

/// Applies literal fallback, resolves all node types and generic callee arguments, verifies cleanliness, operator /
/// deref / field / cast / divergence / coercion exactness, and materializes a `TypedBody` identical to
/// `Chk::typed_with_verdicts`. Returns `None` if the body must fall back to the CPU.
pub fn finish_body(tcx: &mut Tcx, body: &Body, packed: &PackedBody, res: &PRes) -> Option<TypedBody> {
    if res.cpu || !res.marked.is_empty() {
        return None;
    }
    let mut ivar = res.ivar.clone();
    for (v, slot) in ivar.iter_mut().enumerate() {
        if *slot == UNSET {
            match packed.class[v] {
                CLASS_INT => *slot = ty::INT0 + 2,
                CLASS_FLOAT => *slot = ty::FLOAT0 + 2,
                _ => {}
            }
        }
    }
    let len = body.len();
    let mut ty_out = vec![0u32; len];
    let mut pexp_out = vec![0u32; len];
    for l in 0..len {
        let vt = packed.v_ty[l];
        if vt != UNSET {
            let t = tcx.resolve_all(vt, &ivar);
            ty_out[l] = t;
            if typed_node(body, l as u32) && !is_closed(tcx, t) {
                return None;
            }
        }
        if packed.pexp_var[l] != UNSET {
            let p = tcx.resolve_all(packed.pexp_var[l], &ivar);
            let kd = body.kind[l];
            let inert_pexp = matches!(kd, k::PAT_FIELD | k::PAT_REST)
                || (kd == k::PAT_PATH && {
                    let par = body.parent[l];
                    par != crate::ast::NONE
                        && par + 1 == l as u32
                        && matches!(body.kind[par as usize], k::PAT_STRUCT | k::PAT_TUPLE_STRUCT)
                });
            if !inert_pexp && !is_closed(tcx, p) {
                return None;
            }
            pexp_out[l] = p;
        }
    }

    let mut tb = TypedBody {
        def: body.def,
        ty: ty_out,
        pexp: pexp_out,
        bm: packed.bm.clone(),
        params: packed.params.clone(),
        ret: packed.ret,
        ..Default::default()
    };

    for (node, def, raw_args) in &packed.callees {
        let mut args = Vec::with_capacity(raw_args.len());
        for &a in raw_args {
            let r = tcx.resolve_all(a, &ivar);
            if !is_closed(tcx, r) {
                return None;
            }
            args.push(r);
        }
        tb.callee.insert(*node, (*def, args));
    }

    for &chk in &packed.checks {
        match chk {
            PostCheck::BinOp { l, r, op } => {
                let op = op as u32;
                let (tl, tr) = (tb.ty[l as usize], tb.ty[r as usize]);
                let (sl, sr) = (scalar_kind_closed(tcx, tl)?, scalar_kind_closed(tcx, tr)?);
                if (k::B_EQ..=k::B_GE).contains(&op) {
                    if tl != tr || !matches!(sl, 1..=5) {
                        return None;
                    }
                } else if matches!(op, k::B_SHL | k::B_SHR) {
                    if sl != 1 || sr != 1 {
                        return None;
                    }
                } else if matches!(op, k::B_BITAND | k::B_BITOR | k::B_BITXOR) {
                    if tl != tr || !matches!(sl, 1 | 3) {
                        return None;
                    }
                } else if tl != tr || !matches!(sl, 1 | 2) {
                    return None;
                }
            }
            PostCheck::UnOp { op_node, is_neg } => {
                let to = tb.ty[op_node as usize];
                if !is_closed(tcx, to) {
                    return None;
                }
                if is_neg {
                    if !matches!(tcx.kind(to), tk::INT | tk::FLOAT) {
                        return None;
                    }
                } else if !matches!(tcx.kind(to), tk::INT | tk::UINT | tk::BOOL) {
                    return None;
                }
            }
            PostCheck::Deref { op_node, expected_op } => {
                if tb.ty[op_node as usize] != expected_op {
                    return None;
                }
            }
            PostCheck::Field { base, expected_base, derefs } => {
                if tb.ty[base as usize] != expected_base {
                    return None;
                }
                if derefs > 0 {
                    if tb.adj.contains_key(&base) {
                        return None;
                    }
                    tb.adj.insert(base, vec![Adj::Deref { overloaded: false }; derefs as usize]);
                }
            }
            PostCheck::MethodRecv { recv, expected_recv, adj_kind } => {
                if tb.ty[recv as usize] != expected_recv {
                    return None;
                }
                if adj_kind != 0 {
                    if tb.adj.contains_key(&recv) {
                        return None;
                    }
                    let adjs = match adj_kind {
                        1 => vec![Adj::Borrow { mutable: false }],
                        2 => vec![Adj::Borrow { mutable: true }],
                        3 => vec![Adj::Deref { overloaded: false }],
                        4 => vec![Adj::Deref { overloaded: false }, Adj::Borrow { mutable: false }],
                        5 => vec![Adj::Deref { overloaded: false }, Adj::Borrow { mutable: true }],
                        _ => return None,
                    };
                    tb.adj.insert(recv, adjs);
                }
            }
            PostCheck::NonNever { expr } => {
                if tb.ty[expr as usize] == ty::NEVER {
                    return None;
                }
            }
            PostCheck::Cast { from_node, target } => {
                let from = tb.ty[from_node as usize];
                if !is_closed(tcx, from) {
                    return None;
                }
                let (fk, tk_) = (tcx.kind(from), tcx.kind(target));
                match tk_ {
                    tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR => {
                        if !matches!(
                            fk,
                            tk::INT
                                | tk::UINT
                                | tk::FLOAT
                                | tk::BOOL
                                | tk::CHAR
                                | tk::PTR_CONST
                                | tk::PTR_MUT
                                | tk::FN_PTR
                        ) {
                            return None;
                        }
                    }
                    tk::PTR_CONST | tk::PTR_MUT => {
                        let ok = matches!(fk, tk::INT | tk::UINT | tk::PTR_CONST | tk::PTR_MUT)
                            || (matches!(fk, tk::REF | tk::REF_MUT) && tcx.kind(tcx.ent(from)[1]) != tk::ARRAY);
                        if !ok {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
        }
    }

    for &(node, target, mode) in &packed.coercions {
        let rt = tcx.resolve_all(target, &ivar);
        let rf = tb.ty[node as usize];
        if !is_closed(tcx, rt) || tb.adj.contains_key(&node) {
            return None;
        }
        match mode {
            CoerceMode::Trivial => {
                if rf != rt || !is_coercion_trivial(tcx, rf) {
                    return None;
                }
            }
            CoerceMode::Exact { allow_ref } => {
                if rf == ty::NEVER {
                    if body.kind[node as usize] == k::E_BLOCK && super::known::block_has_tail(body, node) {
                        return None;
                    }
                    tb.adj.insert(node, vec![Adj::NeverToAny]);
                    tb.coerce_to.insert(node, rt);
                } else if rf == rt && is_coercion_trivial(tcx, rf) {
                    // Exact trivial coercion: zero Adj, zero coerce_to.
                } else if allow_ref && rf == rt {
                    let mutable = is_ref_reborrow_trivial(tcx, rf)?;
                    tb.adj.insert(node, vec![Adj::Deref { overloaded: false }, Adj::Borrow { mutable }]);
                    tb.coerce_to.insert(node, rt);
                } else {
                    return None;
                }
            }
        }
    }

    Some(tb)
}
