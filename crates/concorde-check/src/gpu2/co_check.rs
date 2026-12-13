//! Capability-aware GPU + CPU co-checker (`docs/GPU-FIRST.md`): classifies simple closed-signature bodies, packs
//! their type equations into flat columns, solves them in bulk on Metal (`gpu::punify_metal::PunifyGpu`, bounded
//! under 50 ms per command buffer) on a dedicated GPU feeder thread running concurrently with the CPU worker pool
//! over a dynamic dual-ended chunk queue.
//!
//! Any body that uses unsupported AST constructs, hits an order-sensitive mark / mismatch / overflow on the GPU, or
//! has a non-trivial coercion site falls back seamlessly to the CPU checker. Because `typed_run`'s sequential chunk
//! importer imports deltas body-by-body in strict body order and GPU-solved bodies emit exact `TypedBody`s, the
//! resulting `TypedBody`s and interner IDs are bit-for-bit identical to 100% CPU checking.

use crate::ast::{Body, NONE, k, lit};
use crate::cx::{Chk, Lang, is_pat_kind};
use crate::exec::{ChunkOut, Part, Verdict, check_chunk_cpu, panicked, typed_node, verdict};
use crate::facts::Facts;
use crate::gpu::punify::{self, PCaps};
use crate::gpu::punify_metal::{PIn, PRes, PunifyGpu};
use crate::gpu::tys::Tys;
use crate::infer::{CLASS_ANY, CLASS_FLOAT, CLASS_INT};
use crate::merge::{Base, Export};
use crate::stats::WaveStats;
use crate::typed::TypedBody;
use concorde_resolve::consts::{PRIM_NAMES, dk, res};
use concorde_ty::consts::{CONST_TAG, UNSET, fnh, pk as ppk, tf, tk, ty};
use concorde_ty::solve_cpu::{EnvTable, Solver, Tcx, World};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, OnceLock};

/// Dual-ended chunk state for dynamic CPU + GPU co-processing.
pub const UNCLAIMED: u8 = 0;
pub const CLAIMED: u8 = 1;
pub const DONE: u8 = 2;

/// Maximum chunks claimed per GPU batch (keeps command buffers well under `MAX_PAIRS` and `< 50 ms`).
pub const GPU_BATCH_CHUNKS: usize = 8;
/// Maximum nodes per eligible body on the GPU fast path.
const MAX_BODY_NODES: usize = 512;

/// Whether GPU co-checking is active: requires `Capabilities::global().has_gpu()` and `CONCORDE_CHECK_CPU_ONLY != 1`.
pub fn enabled() -> bool {
    concorde_cpu::Capabilities::global().has_gpu()
        && !std::env::var_os("CONCORDE_CHECK_CPU_ONLY").is_some_and(|v| v == "1")
}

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

/// Packed flat-column representation of one eligible body, ready for `punify::drain_par` or `PunifyGpu::run`.
#[derive(Clone)]
pub struct PackedBody {
    pub drain: PIn,
    pub class: Vec<u8>,
    pub v_ty: Vec<u32>,
    pub pexp_var: Vec<u32>,
    pub bm: Vec<u8>,
    pub params: Vec<u32>,
    pub ret: u32,
    pub callees: Vec<(u32, u32)>,
    /// Coercion sites `(expr_node, target_ty)` that must resolve identically to a coercion-trivial type.
    pub coercions: Vec<(u32, u32)>,
}

#[inline]
fn is_closed(tcx: &Tcx, t: u32) -> bool {
    t != 0
        && t != UNSET
        && t & CONST_TAG == 0
        && (t as usize) < tcx.n_ents()
        && tcx.flags(t) & (tf::HAS_INFER | tf::HAS_ERROR | tf::HAS_PROJ | tf::HAS_OPAQUE | tf::HAS_UNSUPPORTED) == 0
}

#[inline]
fn is_coercion_trivial(tcx: &Tcx, t: u32) -> bool {
    is_closed(tcx, t)
        && matches!(
            tcx.kind(t),
            tk::INT
                | tk::UINT
                | tk::FLOAT
                | tk::BOOL
                | tk::CHAR
                | tk::TUPLE
                | tk::ARRAY
                | tk::PARAM
                | tk::FOREIGN
                | tk::ADT
        )
}

fn no_preds(w: &World, def: u32) -> bool {
    let mut d = def;
    for _ in 0..4 {
        if d == NONE {
            break;
        }
        if w.kind(d) == dk::TRAIT && d != def {
            return false;
        }
        if (d as usize) < w.pred_first.len()
            && w.preds_of(d).iter().any(|pr| pr.tags & ppk::TAG_PRED != 0 && !pr.neg)
        {
            return false;
        }
        d = w.generics_parent(d);
    }
    true
}

fn suffix_ty(f: &Facts, sym: u32) -> Option<u32> {
    let name = f.syms.get(sym as usize)?;
    PRIM_NAMES.iter().position(|p| p == name).map(|i| crate::lower_ty::prim_ty(i as u32))
}

fn lower_simple_ty(tcx: &mut Tcx, b: &Body, n: u32) -> Option<u32> {
    match b.kind[n as usize] {
        k::TY_PATH => {
            if b.fl(n) & k::F_QSELF != 0 || b.rest[n as usize] & 0xFF != 0 {
                return None;
            }
            let r = b.res[n as usize];
            (res::class(r) == res::PRIM).then(|| crate::lower_ty::prim_ty(res::payload(r)))
        }
        k::TY_PAREN => {
            let kids = b.kid_list(n);
            (kids.len() == 1).then(|| lower_simple_ty(tcx, b, kids[0])).flatten()
        }
        k::TY_TUPLE => {
            let mut es = Vec::new();
            for c in b.children(n) {
                es.push(lower_simple_ty(tcx, b, c)?);
            }
            Some(tcx.tuple(&es))
        }
        _ => None,
    }
}

fn has_angle_seg(b: &Body, n: u32) -> bool {
    b.children(n).any(|c| b.kind[c as usize] == k::PATH_SEG && b.fl(c) & k::F_ANGLE != 0)
}

fn block_has_tail(b: &Body, n: u32) -> bool {
    b.children(n)
        .filter(|&c| matches!(b.kind[c as usize], k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI))
        .last()
        .is_some_and(|c| b.kind[c as usize] == k::STMT_EXPR)
}

/// Classifies `body` and packs its equality constraints into a `PackedBody` if eligible; returns `None` if the body
/// should stay on the CPU checker.
pub fn pack_body(f: &Facts, w: &World, tcx: &mut Tcx, b: &Body) -> Option<PackedBody> {
    let len = b.len();
    if len == 0 || len > MAX_BODY_NODES || b.n_unexpanded != 0 || b.wk || f.deleg.contains_key(&b.def) {
        return None;
    }
    let def = b.def;
    if (def as usize) >= w.ty_of.len() {
        return None;
    }
    let (params, ret) = if b.ret_override != 0 {
        if !is_closed(tcx, b.ret_override) {
            return None;
        }
        (vec![], b.ret_override)
    } else if matches!(w.kind(def), dk::CONST | dk::ASSOC_CONST | dk::STATIC) {
        let sig = w.ty_of[def as usize];
        if !is_closed(tcx, sig) {
            return None;
        }
        (vec![], sig)
    } else if matches!(w.kind(def), dk::FN | dk::ASSOC_FN) {
        let sig = w.ty_of[def as usize];
        if !is_closed(tcx, sig) || tcx.kind(sig) != tk::FN_PTR {
            return None;
        }
        let l = tcx.list(tcx.ent(sig)[1]).to_vec();
        if l.len() < 2 || l[0] & fnh::VARIADIC != 0 {
            return None;
        }
        let ps = l[1..l.len() - 1].to_vec();
        let r = l[l.len() - 1];
        if !is_closed(tcx, r) || ps.iter().any(|&p| !is_closed(tcx, p)) {
            return None;
        }
        (ps, r)
    } else {
        return None;
    };
    if !matches!(b.kind[0], k::FN | k::CONST_INIT | k::ARRAY_LEN | k::DISCR) {
        return None;
    }
    let root_block = b.children(0).find(|&c| b.kind[c as usize] == k::E_BLOCK)?;
    // If any `return` appears alongside a tail-less block, let the CPU handle block divergence (`!`).
    let has_ret = b.kind.contains(&k::E_RETURN);
    if has_ret && (0..len as u32).any(|n| b.kind[n as usize] == k::E_BLOCK && !block_has_tail(b, n)) {
        return None;
    }

    let mut ivar = vec![UNSET; len];
    let mut class = vec![CLASS_ANY; len];
    let mut v_ty = vec![UNSET; len];
    let mut pexp_var = vec![UNSET; len];
    let mut bm = vec![255u8; len];
    let mut tail_coerce = vec![false; len];
    let mut pairs: Vec<(u32, u32, u32)> = Vec::with_capacity(len * 2);
    let mut callees: Vec<(u32, u32)> = Vec::new();
    let mut coercions: Vec<(u32, u32)> = Vec::new();
    let mut allowed_ty_node = vec![false; len];

    for n in 0..len as u32 {
        let kd = b.kind[n as usize];
        if kd == k::E_LIT {
            class[n as usize] = match b.lit[n as usize] {
                lit::INT if b.suffix[n as usize] == NONE => CLASS_INT,
                lit::FLOAT if b.suffix[n as usize] == NONE => CLASS_FLOAT,
                _ => CLASS_ANY,
            };
        }
        v_ty[n as usize] = tcx.infer(n, class[n as usize] as u32);
        if is_pat_kind(kd) || kd == k::SELF_PARAM {
            let pv = ivar.len() as u32;
            ivar.push(UNSET);
            class.push(CLASS_ANY);
            pexp_var[n as usize] = tcx.infer(pv, 0);
        }
    }

    // Signature parameter binding.
    let mut pi = 0usize;
    if let Some(ps) = b.first_of(0, k::PARAMS) {
        for c in b.children(ps) {
            let &pt = params.get(pi)?;
            pi += 1;
            pairs.push((v_ty[c as usize], pt, 0));
            if b.kind[c as usize] == k::SELF_PARAM {
                pairs.push((pexp_var[c as usize], pt, 0));
                bm[c as usize] = 0;
            } else if let Some(pat) = b.children(c).next() {
                if !is_pat_kind(b.kind[pat as usize]) {
                    return None;
                }
                pairs.push((pexp_var[pat as usize], pt, 0));
                bm[pat as usize] = 0;
            } else {
                return None;
            }
            // Mark any signature type annotation subtrees inside `PARAM` (after its pattern) as inert.
            for ch in b.children(c).skip(1) {
                if (k::TY_PATH..=k::TY_TYPEOF).contains(&b.kind[ch as usize]) {
                    for sub in ch..b.end(ch) {
                        let sk = b.kind[sub as usize];
                        if (k::TY_PATH..=k::TY_TYPEOF).contains(&sk)
                            || matches!(
                                sk,
                                k::PATH_SEG
                                    | k::LIFETIME
                                    | k::DELIM
                                    | k::TRAIT_BOUND
                                    | k::ASSOC_BINDING
                                    | k::CONST_ARG
                                    | k::BINDER
                                    | k::LIFETIME_PARAM
                                    | k::LIFETIME_BOUND
                            )
                        {
                            allowed_ty_node[sub as usize] = true;
                        } else {
                            return None;
                        }
                    }
                }
            }
        }
    }
    if pi != params.len() {
        return None;
    }
    // Mark any return-type syntax nodes attached to node 0 as inert.
    for c in b.children(0) {
        if (k::TY_PATH..=k::TY_TYPEOF).contains(&b.kind[c as usize]) {
            for sub in c..b.end(c) {
                let sk = b.kind[sub as usize];
                if (k::TY_PATH..=k::TY_TYPEOF).contains(&sk)
                    || matches!(
                        sk,
                        k::PATH_SEG
                            | k::LIFETIME
                            | k::DELIM
                            | k::TRAIT_BOUND
                            | k::ASSOC_BINDING
                            | k::CONST_ARG
                            | k::BINDER
                            | k::LIFETIME_PARAM
                            | k::LIFETIME_BOUND
                    )
                {
                    allowed_ty_node[sub as usize] = true;
                } else {
                    return None;
                }
            }
        }
    }

    pairs.push((v_ty[root_block as usize], ret, 0));
    tail_coerce[root_block as usize] = true;

    for n in 0..len as u32 {
        let kd = b.kind[n as usize];
        let t = v_ty[n as usize];
        if is_pat_kind(kd) {
            if b.alias[n as usize] != NONE || bm[n as usize] != 0 {
                return None;
            }
            match kd {
                k::PAT_WILD => pairs.push((t, pexp_var[n as usize], 0)),
                k::PAT_IDENT => {
                    let rr = b.res[n as usize];
                    if (rr != 0 && res::class(rr) == res::DEF)
                        || b.fl(n) & k::F_PAT_REF != 0
                        || b.children(n).next().is_some()
                    {
                        return None;
                    }
                    pairs.push((t, pexp_var[n as usize], 0));
                }
                _ => return None,
            }
            continue;
        }
        match kd {
            k::E_LIT => {
                let suf = b.suffix[n as usize];
                match b.lit[n as usize] {
                    lit::INT | lit::FLOAT => {
                        if suf != NONE {
                            let sty = suffix_ty(f, suf)?;
                            pairs.push((t, sty, 0));
                        }
                    }
                    lit::BOOL => pairs.push((t, ty::BOOL, 0)),
                    lit::CHAR => pairs.push((t, ty::CHAR, 0)),
                    lit::BYTE => pairs.push((t, ty::UINT0, 0)),
                    lit::STR => {
                        let r = tcx.mk(tk::REF, ty::STR, 0);
                        pairs.push((t, r, 0));
                    }
                    _ => return None,
                }
            }
            k::E_PAREN => {
                let kids = b.kid_list(n);
                if b.fl(n) & k::F_ASCRIBE != 0 || kids.len() != 1 {
                    return None;
                }
                pairs.push((t, v_ty[kids[0] as usize], 0));
            }
            k::E_BLOCK => {
                if b.fl(n) & (k::F_TRY | k::F_CONST | k::F_BLOCK_LABEL) != 0
                    || crate::coroutine::is_closure_like(b, n)
                {
                    return None;
                }
                let mut stmts = Vec::new();
                for c in b.children(n) {
                    let ck = b.kind[c as usize];
                    if matches!(ck, k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI) {
                        stmts.push(c);
                    } else if !matches!(ck, k::ATTR | k::DELIM | k::LIFETIME) {
                        return None;
                    }
                }
                let tail = stmts.last().copied().filter(|&c| b.kind[c as usize] == k::STMT_EXPR);
                if stmts.iter().any(|&s| b.kind[s as usize] == k::STMT_EXPR && Some(s) != tail) {
                    return None;
                }
                if !tail_coerce[n as usize] && tail.is_some() {
                    let p = b.parent[n as usize];
                    if p != NONE && !matches!(b.kind[p as usize], k::STMT_SEMI | k::STMT_EXPR | k::STMT_LET) {
                        tail_coerce[n as usize] = true;
                    }
                }
                if let Some(s) = tail {
                    let ekids = b.kid_list(s);
                    let &e = ekids.first()?;
                    pairs.push((t, v_ty[e as usize], 0));
                    if tail_coerce[n as usize] {
                        if b.kind[e as usize] == k::E_BLOCK {
                            tail_coerce[e as usize] = true;
                        } else {
                            coercions.push((e, t));
                        }
                    }
                } else {
                    pairs.push((t, ty::UNIT, 0));
                }
            }
            k::STMT_LET => {
                if b.fl(n) & k::F_LET_INIT == 0 {
                    return None;
                }
                let kids = b.kid_list(n);
                let pi = kids.iter().position(|&c| is_pat_kind(b.kind[c as usize]))?;
                let pat = kids[pi];
                if !matches!(b.kind[pat as usize], k::PAT_IDENT | k::PAT_WILD) {
                    return None;
                }
                bm[pat as usize] = 0;
                let mut i = pi + 1;
                let ann = if b.fl(n) & k::F_HAS_TY != 0 {
                    let a = *kids.get(i)?;
                    i += 1;
                    Some(a)
                } else {
                    None
                };
                let init = *kids.get(i)?;
                // Reject `let ... else` or unexpected trailing children.
                if kids.len() != i + 1 {
                    return None;
                }
                if let Some(a) = ann {
                    let at = lower_simple_ty(tcx, b, a)?;
                    for sub in a..b.end(a) {
                        allowed_ty_node[sub as usize] = true;
                    }
                    pairs.push((pexp_var[pat as usize], at, 0));
                    pairs.push((v_ty[init as usize], at, 0));
                    coercions.push((init, at));
                } else {
                    pairs.push((pexp_var[pat as usize], v_ty[init as usize], 0));
                }
            }
            k::E_PATH => {
                let p = b.parent[n as usize];
                if p != NONE && b.kind[p as usize] == k::E_STRUCT {
                    return None;
                }
                if b.fl(n) & k::F_QSELF != 0 || b.rest[n as usize] & 0xFF != 0 {
                    return None;
                }
                let r = b.res[n as usize];
                match res::class(r) {
                    res::LOCAL => {
                        let l = res::payload(r) as usize;
                        if l >= len {
                            return None;
                        }
                        pairs.push((t, v_ty[l], 0));
                    }
                    res::DEF => {
                        let d = res::payload(r);
                        if (d as usize) >= w.ty_of.len() {
                            return None;
                        }
                        match w.kind(d) {
                            dk::CONST | dk::STATIC => {
                                let ct = w.ty_of[d as usize];
                                if !is_closed(tcx, ct) {
                                    return None;
                                }
                                pairs.push((t, ct, 0));
                            }
                            dk::ASSOC_CONST => {
                                if w.kind(w.parent(d)) == dk::TRAIT {
                                    return None;
                                }
                                let ct = w.ty_of[d as usize];
                                if !is_closed(tcx, ct) {
                                    return None;
                                }
                                pairs.push((t, ct, 0));
                            }
                            dk::FN | dk::ASSOC_FN => {
                                if b.fl(n) & crate::prep::deleg_body::F_DELEG_CALLEE != 0
                                    || w.gen_total[d as usize] != 0
                                    || has_angle_seg(b, n)
                                    || !no_preds(w, d)
                                {
                                    return None;
                                }
                                let l = tcx.intern_list(&[]);
                                let ft = tcx.mk(tk::FN_DEF, d, l);
                                pairs.push((t, ft, 0));
                                callees.push((n, d));
                            }
                            dk::STRUCT | dk::VARIANT => {
                                let adt = if w.kind(d) == dk::VARIANT { w.parent(d) } else { d };
                                if w.gen_total[adt as usize] != 0 || has_angle_seg(b, n) {
                                    return None;
                                }
                                match f.ctor.get(d as usize).copied().unwrap_or(2) {
                                    0 => {
                                        let at = tcx.adt(adt, &[]);
                                        pairs.push((t, at, 0));
                                    }
                                    1 => {
                                        let l = tcx.intern_list(&[]);
                                        let ft = tcx.mk(tk::FN_DEF, d, l);
                                        pairs.push((t, ft, 0));
                                        callees.push((n, d));
                                    }
                                    _ => return None,
                                }
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
            k::E_TUPLE => {
                let kids = b.kid_list(n);
                let mut es = Vec::with_capacity(kids.len());
                for &c in &kids {
                    let ct = v_ty[c as usize];
                    if b.kind[c as usize] != k::E_LIT {
                        coercions.push((c, ct));
                    }
                    es.push(ct);
                }
                let tt = tcx.tuple(&es);
                pairs.push((t, tt, 0));
            }
            k::E_REF => {
                let kids = b.kid_list(n);
                if b.fl(n) & k::F_REF_PIN != 0 || kids.len() != 1 {
                    return None;
                }
                let c = v_ty[kids[0] as usize];
                let tk_kind = if b.fl(n) & k::F_REF_RAW != 0 {
                    if b.fl(n) & k::F_REF_MUT != 0 { tk::PTR_MUT } else { tk::PTR_CONST }
                } else if b.fl(n) & k::F_REF_MUT != 0 {
                    tk::REF_MUT
                } else {
                    tk::REF
                };
                let tt = tcx.mk(tk_kind, c, 0);
                pairs.push((t, tt, 0));
            }
            k::E_BINARY => {
                let op = b.fl(n) & k::F_OP_MASK;
                let kids = b.kid_list(n);
                if op < k::B_AND || kids.len() != 2 {
                    return None;
                }
                pairs.push((v_ty[kids[0] as usize], ty::BOOL, 0));
                pairs.push((v_ty[kids[1] as usize], ty::BOOL, 0));
                pairs.push((t, ty::BOOL, 0));
            }
            k::E_CALL => {
                if b.fl(n) & crate::prep::deleg_body::F_DELEG_CALL != 0 {
                    return None;
                }
                let kids = b.kid_list(n);
                if kids.is_empty() {
                    return None;
                }
                let (callee_n, args) = (kids[0], &kids[1..]);
                if b.kind[callee_n as usize] != k::E_PATH
                    || b.fl(callee_n) & k::F_QSELF != 0
                    || b.rest[callee_n as usize] & 0xFF != 0
                    || res::class(b.res[callee_n as usize]) != res::DEF
                {
                    return None;
                }
                let d = res::payload(b.res[callee_n as usize]);
                if (d as usize) >= w.ty_of.len()
                    || !matches!(w.kind(d), dk::FN | dk::ASSOC_FN)
                    || w.gen_total[d as usize] != 0
                    || !no_preds(w, d)
                {
                    return None;
                }
                let sig = w.ty_of[d as usize];
                if !is_closed(tcx, sig) || tcx.kind(sig) != tk::FN_PTR {
                    return None;
                }
                let l = tcx.list(tcx.ent(sig)[1]).to_vec();
                if l.len() < 2 || l[0] & fnh::VARIADIC != 0 || fnh::splat(l[0]).is_some() {
                    return None;
                }
                let ins = &l[1..l.len() - 1];
                let out = l[l.len() - 1];
                if ins.len() != args.len() || !is_closed(tcx, out) || ins.iter().any(|&x| !is_closed(tcx, x)) {
                    return None;
                }
                pairs.push((t, out, 0));
                for (&a, &inp) in args.iter().zip(ins) {
                    pairs.push((v_ty[a as usize], inp, 0));
                    coercions.push((a, inp));
                }
            }
            k::E_RETURN => {
                pairs.push((t, ty::NEVER, 0));
                let val = b.children(n).find(|&c| b.kind[c as usize] != k::LIFETIME);
                if let Some(v) = val {
                    pairs.push((v_ty[v as usize], ret, 0));
                    coercions.push((v, ret));
                } else {
                    pairs.push((ret, ty::UNIT, 0));
                }
            }
            k::FN
            | k::PARAMS
            | k::PARAM
            | k::SELF_PARAM
            | k::CONST_INIT
            | k::ARRAY_LEN
            | k::DISCR
            | k::STMT_EXPR
            | k::STMT_SEMI
            | k::ATTR
            | k::ABI
            | k::LIFETIME
            | k::PATH_SEG
            | k::DELIM => {}
            _ if allowed_ty_node[n as usize] => {}
            _ => return None,
        }
    }

    Some(PackedBody {
        drain: PIn { ivar, pairs, n_bodies: 1 },
        class,
        v_ty,
        pexp_var,
        bm,
        params,
        ret,
        callees,
        coercions,
    })
}

/// Applies literal fallback, resolves all node types, verifies cleanliness and coercion exactness, and materializes a
/// `TypedBody` identical to `Chk::typed_with_verdicts`. Returns `None` if the body must fall back to the CPU.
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
        let t = tcx.resolve_all(packed.v_ty[l], &ivar);
        ty_out[l] = t;
        if typed_node(body, l as u32) && !is_closed(tcx, t) {
            return None;
        }
        if packed.pexp_var[l] != UNSET {
            let p = tcx.resolve_all(packed.pexp_var[l], &ivar);
            if !is_closed(tcx, p) {
                return None;
            }
            pexp_out[l] = p;
        }
    }
    for &(node, target) in &packed.coercions {
        let rt = tcx.resolve_all(target, &ivar);
        let rf = ty_out[node as usize];
        if rf != rt || !is_coercion_trivial(tcx, rf) {
            return None;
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
    for &(node, d) in &packed.callees {
        tb.callee.insert(node, (d, vec![]));
    }
    Some(tb)
}

/// CPU twin of the GPU co-checker: runs `punify::drain_par` on every `PackedBody` and materializes `TypedBody`s.
pub fn solve_twin(tcx: &mut Tcx, bodies: &[&Body], packed: &[PackedBody]) -> Vec<Option<TypedBody>> {
    let ents = tcx.to_ents_vec();
    let pool = tcx.to_pool_vec();
    let tys = Tys { ents: &ents, pool: &pool };
    let mut results = Vec::with_capacity(packed.len());
    for p in packed {
        let mut iv = p.drain.ivar.clone();
        let o = punify::drain_par(&tys, &mut iv, &p.drain.pairs, PCaps::DEFAULT);
        results.push(PRes { ivar: iv, marked: o.marked, cpu: o.status != 0 });
    }
    bodies.iter().zip(packed).zip(&results).map(|((b, p), r)| finish_body(tcx, b, p, r)).collect()
}

/// GPU co-checker on an explicit `PunifyGpu` instance (used by `tests/co_check.rs`).
pub fn solve_gpu_with(
    gpu: &mut PunifyGpu,
    tcx: &mut Tcx,
    bodies: &[&Body],
    packed: &[PackedBody],
) -> Result<(Vec<Option<TypedBody>>, f64), String> {
    let ents = tcx.to_ents_vec();
    let pool = tcx.to_pool_vec();
    gpu.set_types(&ents, &pool)?;
    let drains: Vec<PIn> = packed.iter().map(|p| p.drain.clone()).collect();
    let (res, ms, _, _) = gpu.run(&drains)?;
    let out = bodies.iter().zip(packed).zip(&res).map(|((b, p), r)| finish_body(tcx, b, p, r)).collect();
    Ok((out, ms))
}

type Reply = Result<(Vec<PRes>, f64), String>;
type Job = (Vec<[u32; 4]>, Vec<u32>, Vec<PIn>, Sender<Reply>);

/// Runs a batch of `PIn` drains on the persistent `check-co-gpu` Metal thread (started lazily on first use).
pub fn run_gpu_batch(ents: Vec<[u32; 4]>, pool: Vec<u32>, drains: Vec<PIn>) -> Reply {
    static SVC: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
    let tx = SVC.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        std::thread::Builder::new()
            .name("check-co-gpu".into())
            .spawn(move || {
                let mut gpu: Option<Result<PunifyGpu, String>> = None;
                for (ents, pool, drains, reply) in rx {
                    let g = gpu.get_or_insert_with(PunifyGpu::new);
                    let r = match g {
                        Ok(g) => g.set_types(&ents, &pool).and_then(|_| g.run(&drains).map(|(r, ms, _, _)| (r, ms))),
                        Err(e) => Err(e.clone()),
                    };
                    let _ = reply.send(r);
                }
            })
            .expect("check-co-gpu thread");
        Mutex::new(tx)
    });
    let (rtx, rrx) = channel();
    tx.lock().unwrap_or_else(|e| e.into_inner()).send((ents, pool, drains, rtx)).map_err(|e| e.to_string())?;
    rrx.recv().map_err(|e| e.to_string())?
}

/// Checks a batch of chunks on the GPU feeder thread: packs all eligible bodies across the batch into ONE GPU
/// `PunifyGpu::run` call, materializes GPU-solved bodies, checks any remaining bodies with `solver`, and assembles
/// each chunk's `Part`s in strict `0..part.len()` body order so `Import::chunk` produces bit-for-bit identical
/// interner IDs and `TypedBody`s.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_chunks_hybrid<'w>(
    f: &'w Facts,
    w: &'w World,
    on: (&'w Tcx, Option<EnvTable<'w>>),
    lang: &'w Lang,
    batch: &[(usize, &'w [Body])],
    solver: &mut Option<Solver<'w>>,
    panics: &AtomicUsize,
) -> Vec<(usize, ChunkOut)> {
    let base = Base::of(on.0);
    let mut gpu_tcx = on.0.clone();
    let closure_min = w.defs.len() as u32;

    // 1. Classify and pack eligible bodies across every chunk in the batch.
    let mut packed_slots: Vec<Vec<Option<usize>>> = Vec::with_capacity(batch.len());
    let mut packed: Vec<PackedBody> = Vec::new();
    let mut packed_refs: Vec<&Body> = Vec::new();
    for &(_, part) in batch {
        let mut slots = Vec::with_capacity(part.len());
        for b in part {
            if let Some(p) = pack_body(f, w, &mut gpu_tcx, b) {
                slots.push(Some(packed.len()));
                packed.push(p);
                packed_refs.push(b);
            } else {
                slots.push(None);
            }
        }
        packed_slots.push(slots);
    }

    // 2. Run all eligible bodies in ONE bulk GPU batch; any GPU error degrades cleanly to CPU.
    let mut gpu_done: Vec<Option<TypedBody>> = vec![None; packed.len()];
    if !packed.is_empty() {
        let _span = concorde_cpu::trace::span("check: GPU co-check batch");
        let drains: Vec<PIn> = packed.iter().map(|p| p.drain.clone()).collect();
        if let Ok((res, _ms)) = run_gpu_batch(gpu_tcx.to_ents_vec(), gpu_tcx.to_pool_vec(), drains) {
            for (i, ((b, p), r)) in packed_refs.iter().zip(&packed).zip(&res).enumerate() {
                gpu_done[i] = finish_body(&mut gpu_tcx, b, p, r);
            }
        }
    }

    // 3. Per chunk: solve non-GPU bodies on CPU and interleave Parts in strict body order `0..part.len()`.
    let mut out = Vec::with_capacity(batch.len());
    for (&(c, part), slots) in batch.iter().zip(packed_slots) {
        let mut gpu_bodies: Vec<Option<TypedBody>> =
            slots.into_iter().map(|s| s.and_then(|i| gpu_done[i].take())).collect();
        let cpu_idx: Vec<usize> = (0..part.len()).filter(|&k| gpu_bodies[k].is_none()).collect();
        if cpu_idx.len() == part.len() {
            let chunk_out = check_chunk_cpu(f, w, on.0, on.1, lang, part, solver, &cpu_idx, panics);
            out.push((c, chunk_out));
            continue;
        }
        if cpu_idx.is_empty() {
            let mut st = WaveStats {
                bodies: part.len(),
                nodes: part.iter().map(|b| b.len()).sum(),
                ..Default::default()
            };
            st.rounds = 1;
            st.rounds_total = 1;
            let mut parts = Vec::with_capacity(part.len());
            for (k, tb) in gpu_bodies.into_iter().enumerate() {
                let mut tb = tb.unwrap();
                let mut ex = Export::new(&gpu_tcx, base);
                ex.closure_min = closure_min;
                ex.body(&mut tb);
                parts.push(Part {
                    idx: vec![k],
                    typed: vec![tb],
                    verdicts: vec![Verdict::Clean],
                    delta: ex.finish(),
                    body_later: true,
                });
            }
            out.push((c, (parts, st)));
            continue;
        }
        // Mixed chunk: run `Chk` on `cpu_idx` once, then emit contiguous GPU / CPU `Part`s in strict `0..part.len()`
        // order so body-by-body import order is preserved identically.
        let chunk_out =
            finish_mixed_chunk(f, w, on, lang, part, &mut gpu_bodies, &cpu_idx, &gpu_tcx, base, solver, panics);
        out.push((c, chunk_out));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn finish_mixed_chunk<'w>(
    f: &'w Facts,
    w: &'w World,
    on: (&'w Tcx, Option<EnvTable<'w>>),
    lang: &'w Lang,
    part: &'w [Body],
    gpu_bodies: &mut [Option<TypedBody>],
    cpu_idx: &[usize],
    gpu_tcx: &Tcx,
    base: Base,
    solver: &mut Option<Solver<'w>>,
    panics: &AtomicUsize,
) -> ChunkOut {
    let closure_min = w.defs.len() as u32;
    let mut stats = WaveStats {
        bodies: part.len() - cpu_idx.len(),
        nodes: (0..part.len()).filter(|&k| gpu_bodies[k].is_some()).map(|k| part[k].len()).sum(),
        ..Default::default()
    };

    // Attempt checking all CPU bodies of this chunk together in one `Chk`.
    let refs: Vec<&Body> = cpu_idx.iter().map(|&i| &part[i]).collect();
    let s = solver.take().unwrap_or_else(|| match on.1 {
        Some(t) => Solver::with_envs(w, on.0.clone(), t),
        None => Solver::new(w, on.0.clone()),
    });
    let bulk = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut chk = Chk::new(f, w, s, lang, refs);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        if cfg!(debug_assertions) {
            for ((tb, b), v) in typed.iter().zip(&chk.bodies).zip(&verdicts) {
                debug_assert_eq!(&verdict(&chk.s.tcx, tb, b), v);
            }
        }
        let st = chk.stats.clone();
        (typed, verdicts, st, chk.into_solver())
    }));

    let mut parts: Vec<Part> = Vec::new();
    match bulk {
        Ok((cpu_typed, cpu_verdicts, st, s)) => {
            stats.merge(&st);
            let mut cpu_slot: Vec<Option<(TypedBody, Verdict)>> = (0..part.len()).map(|_| None).collect();
            for ((&k, tb), v) in cpu_idx.iter().zip(cpu_typed).zip(cpu_verdicts) {
                cpu_slot[k] = Some((tb, v));
            }
            let mut k = 0usize;
            while k < part.len() {
                if let Some(mut tb) = gpu_bodies[k].take() {
                    let mut ex = Export::new(gpu_tcx, base);
                    ex.closure_min = closure_min;
                    ex.body(&mut tb);
                    parts.push(Part {
                        idx: vec![k],
                        typed: vec![tb],
                        verdicts: vec![Verdict::Clean],
                        delta: ex.finish(),
                        body_later: true,
                    });
                    k += 1;
                } else {
                    let mut ex = Export::new(&s.tcx, base);
                    ex.closure_min = closure_min;
                    let (mut idx, mut typed, mut verdicts) = (vec![], vec![], vec![]);
                    while k < part.len() && gpu_bodies[k].is_none() {
                        let (mut tb, v) = cpu_slot[k].take().unwrap();
                        ex.body(&mut tb);
                        idx.push(k);
                        typed.push(tb);
                        verdicts.push(v);
                        k += 1;
                    }
                    parts.push(Part { idx, typed, verdicts, delta: ex.finish(), body_later: true });
                }
            }
            *solver = Some(s);
        }
        Err(_) => {
            // Bulk wave panicked: emit body-by-body in strict `0..part.len()` order.
            for k in 0..part.len() {
                if let Some(mut tb) = gpu_bodies[k].take() {
                    let mut ex = Export::new(gpu_tcx, base);
                    ex.closure_min = closure_min;
                    ex.body(&mut tb);
                    parts.push(Part {
                        idx: vec![k],
                        typed: vec![tb],
                        verdicts: vec![Verdict::Clean],
                        delta: ex.finish(),
                        body_later: true,
                    });
                } else {
                    let (mut ps, st) = check_chunk_cpu(f, w, on.0, on.1, lang, part, solver, &[k], panics);
                    stats.merge(&st);
                    if ps.is_empty() {
                        panics.fetch_add(1, Ordering::Relaxed);
                        parts.push(panicked(part, k));
                    } else {
                        parts.append(&mut ps);
                    }
                }
            }
        }
    }
    (parts, stats)
}
