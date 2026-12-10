//! `Infer::drain` in kernel shape (`shaders/check_unify.metal` mirrors it): one thread per chunk pops the chunk's
//! equality stack in the CPU's order, so the variable table ends up exactly as the CPU's. Every loop has fuel; the
//! stacks live in flat buffers whose high-water marks are recorded to size the GPU's.

use super::tys::Tys;
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk};

/// Steps of one drain (`Infer::step_budget`).
pub const FUEL_DRAIN: u64 = 50_000_000;
/// Pops of one occurs check (`Infer::occurs` gives up, answering "occurs", after this many).
pub const OCCURS_POPS: u32 = 4096;
/// Variable chain `shallow` follows.
pub const FUEL_CHAIN: u32 = 1024;
/// Steps of one drain on the GPU (the CPU checker measured at most 1,739 on the std selection). A chunk that runs
/// out reports it, and the host drains it again on the CPU from the state before the dispatch.
pub const FUEL_GDRAIN: u32 = 1 << 16;

#[derive(Default, Debug, Clone)]
pub struct DrainOut {
    /// `(variable, type)` in binding order: the host replays it into `Infer::ivar` after a GPU drain.
    pub log: Vec<(u32, u32)>,
    pub deferred: Vec<(u32, u32)>,
    pub steps: u64,
    pub mismatches: u64,
    pub max_chain: u32,
    pub budget_hit: bool,
    /// High-water marks of the equality stack and the occurs-check stack (GPU buffer sizing).
    pub max_stack: usize,
    pub max_occurs: usize,
}

/// Number of children of `t` (`Tcx::kids`), and child `j`.
pub fn nkids(tys: &Tys, t: u32) -> u32 {
    let [k, a, b, _] = tys.ents[t as usize];
    match k {
        tk::TUPLE => tys.list_len(a),
        tk::ARRAY => 2,
        tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => 1,
        tk::FN_DEF
        | tk::CLOSURE
        | tk::ADT
        | tk::ALIAS_PROJ
        | tk::ALIAS_OPAQUE
        | tk::ALIAS_INHERENT
        | tk::ALIAS_FREE => {
            if b != 0 && b != UNSET {
                tys.list_len(b)
            } else {
                0
            }
        }
        tk::FN_PTR => tys.list_len(a).saturating_sub(1),
        tk::DYN => {
            let (nargs, _, nb, _) = dyn_layout(tys, a);
            nargs + nb
        }
        _ => 0,
    }
}

/// `(number of args, first arg index, number of bindings, first binding index)` of a `DYN` list.
fn dyn_layout(tys: &Tys, l: u32) -> (u32, u32, u32, u32) {
    let na = tys.elem(l, 1);
    let p = 2 + na;
    let nargs = tys.elem(l, p);
    let q = p + 1 + nargs;
    (nargs, p + 1, tys.elem(l, q), q + 1)
}

pub fn kid(tys: &Tys, t: u32, j: u32) -> u32 {
    let [k, a, b, _] = tys.ents[t as usize];
    match k {
        tk::TUPLE => tys.elem(a, j),
        tk::ARRAY => {
            if j == 0 {
                a
            } else {
                CONST_TAG | b
            }
        }
        tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => a,
        tk::FN_PTR => tys.elem(a, 1 + j),
        tk::DYN => {
            let (nargs, args, _, binds) = dyn_layout(tys, a);
            if j < nargs { tys.elem(a, args + j) } else { tys.elem(a, binds + 2 * (j - nargs) + 1) }
        }
        _ => tys.elem(b, j),
    }
}

fn shallow(tys: &Tys, ivar: &[u32], mut t: u32, o: &mut DrainOut) -> u32 {
    let mut n = 0;
    for _ in 0..FUEL_CHAIN {
        let e = tys.ent(t);
        if e[0] != tk::INFER || ivar[e[1] as usize] == UNSET {
            break;
        }
        t = ivar[e[1] as usize];
        n += 1;
    }
    o.max_chain = o.max_chain.max(n);
    t
}

fn class_ok(tys: &Tys, class: u32, t: u32) -> bool {
    match class {
        1 => matches!(tys.kind(t), tk::INT | tk::UINT | tk::INFER | tk::ERROR),
        2 => matches!(tys.kind(t), tk::FLOAT | tk::INFER | tk::ERROR),
        _ => true,
    }
}

/// `Infer::occurs`, with the work list in `stack`.
fn occurs(tys: &Tys, ivar: &[u32], v: u32, t: u32, stack: &mut Vec<u32>, o: &mut DrainOut) -> bool {
    if tys.flags(t) & tf::HAS_INFER == 0 {
        return false;
    }
    stack.clear();
    stack.push(t);
    let mut n = 0;
    while let Some(x) = stack.pop() {
        n += 1;
        if n > OCCURS_POPS {
            return true;
        }
        if x == UNSET || x == 0 || x & CONST_TAG != 0 || tys.flags(x) & tf::HAS_INFER == 0 {
            continue;
        }
        let e = tys.ent(x);
        if e[0] == tk::INFER {
            if e[1] == v {
                return true;
            }
            let b = ivar[e[1] as usize];
            if b != UNSET {
                stack.push(b);
            }
            continue;
        }
        for j in 0..nkids(tys, x) {
            stack.push(kid(tys, x, j));
        }
        o.max_occurs = o.max_occurs.max(stack.len());
    }
    false
}

fn bind(ivar: &mut [u32], v: u32, t: u32, o: &mut DrainOut) {
    ivar[v as usize] = t;
    o.log.push((v, t));
}

/// `Infer::step`.
fn step(
    tys: &Tys,
    ivar: &mut [u32],
    p: u32,
    t: u32,
    stack: &mut Vec<(u32, u32)>,
    occ: &mut Vec<u32>,
    o: &mut DrainOut,
) -> bool {
    if p == t {
        return true;
    }
    if p == UNSET || t == UNSET || p == 0 || t == 0 {
        return false;
    }
    if (p ^ t) & CONST_TAG != 0 {
        let (c, other) = if p & CONST_TAG != 0 { (p, t) } else { (t, p) };
        let c = c & !CONST_TAG;
        return tys.list_len(c) == 0 || tys.elem(c, 0) == ck::ERROR || tys.kind(other) == tk::ERROR;
    }
    if p & CONST_TAG != 0 {
        let (pc, tc) = (p & !CONST_TAG, t & !CONST_TAG);
        if tys.list_len(pc) == 0 || tys.list_len(tc) == 0 {
            return true;
        }
        let (p0, t0) = (tys.elem(pc, 0), tys.elem(tc, 0));
        return p0 == ck::ERROR
            || t0 == ck::ERROR
            || p0 == ck::UNEVAL
            || t0 == ck::UNEVAL
            || p0 == ck::PARAM && t0 == ck::PARAM && tys.elem(pc, 1) == tys.elem(tc, 1);
    }
    let p = shallow(tys, ivar, p, o);
    let t = shallow(tys, ivar, t, o);
    if p == t {
        return true;
    }
    let (pe, te) = (tys.ent(p), tys.ent(t));
    match (pe[0] == tk::INFER, te[0] == tk::INFER) {
        (true, true) => {
            let (cp, ct) = (pe[2], te[2]);
            if cp != 0 && ct != 0 && cp != ct {
                return false;
            }
            let (from, to) = if cp != ct {
                if cp < ct { (pe[1], t) } else { (te[1], p) }
            } else if pe[1] > te[1] {
                (pe[1], t)
            } else {
                (te[1], p)
            };
            bind(ivar, from, to, o);
            return true;
        }
        (true, false) | (false, true) => {
            let (v, other) = if pe[0] == tk::INFER { (pe, t) } else { (te, p) };
            if !class_ok(tys, v[2], other) || occurs(tys, ivar, v[1], other, occ, o) {
                return false;
            }
            bind(ivar, v[1], other, o);
            return true;
        }
        _ => {}
    }
    if pe[0] == tk::ALIAS_PROJ || te[0] == tk::ALIAS_PROJ {
        o.deferred.push((p, t));
        return true;
    }
    if pe[0] != te[0] {
        return false;
    }
    match pe[0] {
        tk::ERROR => return true,
        tk::PARAM => return pe[1] == te[1],
        tk::FOREIGN | tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::STR | tk::NEVER => return false,
        tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE
            if pe[1] != te[1] =>
        {
            return false;
        }
        tk::FN_PTR if tys.elem(pe[1], 0) != tys.elem(te[1], 0) => return false,
        tk::DYN => {
            let (lp, lt) = (pe[1], te[1]);
            let (pa, pn) = (tys.elem(lp, 1), tys.elem(lt, 1));
            if tys.elem(lp, 0) != tys.elem(lt, 0) || pa != pn {
                return false;
            }
            for i in 0..pa {
                if tys.elem(lp, 2 + i) != tys.elem(lt, 2 + i) {
                    return false;
                }
            }
            if dyn_layout(tys, lp).0 != dyn_layout(tys, lt).0 {
                return false;
            }
        }
        _ => {}
    }
    let n = nkids(tys, p);
    if n != nkids(tys, t) {
        return false;
    }
    for i in (0..n).rev() {
        stack.push((kid(tys, p, i), kid(tys, t, i)));
    }
    true
}

/// Pops `stack` (pushed in the CPU's order, so the last pair goes first) until it is empty.
pub fn drain(tys: &Tys, ivar: &mut [u32], stack: &mut Vec<(u32, u32)>, o: &mut DrainOut) {
    let mut occ = vec![];
    let mut n = 0u64;
    o.max_stack = o.max_stack.max(stack.len());
    while let Some((p, t)) = stack.pop() {
        n += 1;
        o.steps += 1;
        if n > FUEL_DRAIN {
            o.budget_hit = true;
            stack.clear();
            return;
        }
        if !step(tys, ivar, p, t, stack, &mut occ, o) {
            o.mismatches += 1;
        }
        o.max_stack = o.max_stack.max(stack.len());
    }
}
