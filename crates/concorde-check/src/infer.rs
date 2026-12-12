//! The global variable table of a wave: union-find over inference variables with structural decomposition.
//!
//! Variables are numbered over all bodies of the wave (node `n` of body `b` has variable `base[b] + n`; items allocate
//! more). `ivar[v]` is the type `v` is bound to (`UNSET` while free). Binding two variables always points the larger
//! id at the smaller one, so the result does not depend on the order equalities are processed in. Unifying two
//! composite types pushes the child pairs onto `eqs`, which the next `drain` pass processes: this is the
//! "emit child equalities into the next pass" step of the design.

use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::dyn_parts;

pub const CLASS_ANY: u8 = 0;
pub const CLASS_INT: u8 = 1;
pub const CLASS_FLOAT: u8 = 2;

#[derive(Default, Debug, Clone)]
pub struct InferStats {
    pub steps: u64,
    pub passes: u64,
    pub max_chain: u32,
    pub mismatches: u64,
    pub budget_hits: u64,
    pub max_pass_len: u64,
}

pub struct Infer {
    pub ivar: Vec<u32>,
    pub class: Vec<u8>,
    pub eqs: Vec<(u32, u32)>,
    /// Alias pairs whose equality waits for normalization (`(a, b)`).
    pub deferred: Vec<(u32, u32)>,
    pub st: InferStats,
    /// Set when a unification failed during the current drain (the pair is in `last_fail`).
    pub last_fail: Option<(u32, u32)>,
    pub step_budget: u64,
    /// Variable ownership for the round census (`gpu::census`, `ECHK_CENSUS=1`); `None` otherwise.
    pub census: Option<Box<crate::gpu::census::InferCensus>>,
}

impl Infer {
    pub fn new(n_vars: usize) -> Infer {
        Infer {
            ivar: vec![UNSET; n_vars],
            class: vec![CLASS_ANY; n_vars],
            eqs: vec![],
            deferred: vec![],
            st: InferStats::default(),
            last_fail: None,
            step_budget: 50_000_000,
            census: None,
        }
    }

    pub fn fresh(&mut self, tcx: &mut Tcx, class: u8) -> u32 {
        let v = self.ivar.len() as u32;
        self.ivar.push(UNSET);
        self.class.push(class);
        if let Some(c) = self.census.as_mut() {
            c.owner.push(c.cur_body);
        }
        tcx.infer(v, class as u32)
    }

    /// The type of variable `v` (its class is part of the interned type).
    pub fn vty(&self, tcx: &mut Tcx, v: u32) -> u32 {
        tcx.infer(v, self.class[v as usize] as u32)
    }

    /// Follows bindings at the head of `t`.
    pub fn shallow(&mut self, tcx: &Tcx, mut t: u32) -> u32 {
        let mut n = 0;
        while let Some((v, _)) = tcx.as_infer(t) {
            let b = self.ivar[v as usize];
            if b == UNSET {
                break;
            }
            t = b;
            n += 1;
        }
        if n > self.st.max_chain {
            self.st.max_chain = n;
        }
        t
    }

    /// Follows the bindings of a const variable.
    fn shallow_const(&self, tcx: &Tcx, mut c: u32) -> u32 {
        for _ in 0..64 {
            match tcx.list(c & !CONST_TAG) {
                &[ck::INFER, v, ..] if self.ivar.get(v as usize).is_some_and(|&b| b != UNSET) => {
                    c = self.ivar[v as usize]
                }
                _ => break,
            }
        }
        c
    }

    pub fn resolve(&self, tcx: &mut Tcx, t: u32) -> u32 {
        tcx.resolve_all(t, &self.ivar)
    }

    /// The body the census attributes new variables to (`gpu::census`).
    pub fn census_body(&mut self, b: u32) {
        if let Some(c) = self.census.as_mut() {
            c.cur_body = b;
        }
    }

    pub fn is_unbound(&mut self, tcx: &Tcx, t: u32) -> bool {
        let s = self.shallow(tcx, t);
        tcx.as_infer(s).is_some()
    }

    /// Unifies and drains. Returns whether it succeeded.
    pub fn unify(&mut self, tcx: &mut Tcx, a: u32, b: u32) -> bool {
        self.eqs.push((a, b));
        self.drain(tcx)
    }

    fn class_ok(tcx: &Tcx, class: u32, t: u32) -> bool {
        match class {
            1 => matches!(tcx.kind(t), tk::INT | tk::UINT | tk::INFER | tk::ERROR),
            2 => matches!(tcx.kind(t), tk::FLOAT | tk::INFER | tk::ERROR),
            _ => true,
        }
    }

    fn occurs(&mut self, tcx: &Tcx, v: u32, t: u32) -> bool {
        if tcx.arg_flags(t) & tf::HAS_INFER == 0 {
            return false;
        }
        let mut stack = vec![t];
        let mut kids = vec![];
        let mut n = 0;
        while let Some(x) = stack.pop() {
            n += 1;
            if n > 4096 {
                return true;
            }
            if x == UNSET || x == 0 || x & CONST_TAG != 0 || tcx.flags(x) & tf::HAS_INFER == 0 {
                continue;
            }
            if let Some((w, _)) = tcx.as_infer(x) {
                if w == v {
                    return true;
                }
                let b = self.ivar[w as usize];
                if b != UNSET {
                    stack.push(b);
                }
                continue;
            }
            kids.clear();
            tcx.kids(x, &mut kids);
            stack.extend_from_slice(&kids);
        }
        false
    }

    /// Processes `eqs` until empty (one "pass" per drain). Failures are counted and recorded, processing continues.
    pub fn drain(&mut self, tcx: &mut Tcx) -> bool {
        if self.census.is_some() {
            return self.drain_census(tcx);
        }
        self.st.passes += 1;
        let mut ok = true;
        let mut kp = vec![];
        let mut kt = vec![];
        let mut n = 0u64;
        while let Some((p, t)) = self.eqs.pop() {
            n += 1;
            self.st.steps += 1;
            if n > self.step_budget {
                self.st.budget_hits += 1;
                self.eqs.clear();
                return false;
            }
            if !self.step(tcx, p, t, &mut kp, &mut kt) {
                ok = false;
                self.st.mismatches += 1;
                self.last_fail = Some((p, t));
            }
        }
        self.st.max_pass_len = self.st.max_pass_len.max(n);
        ok
    }

    pub(crate) fn step(&mut self, tcx: &mut Tcx, p: u32, t: u32, kp: &mut Vec<u32>, kt: &mut Vec<u32>) -> bool {
        if p == t {
            return true;
        }
        if p == UNSET || t == UNSET || p == 0 || t == 0 {
            return false;
        }
        if (p ^ t) & CONST_TAG != 0 {
            let (c, o) = if p & CONST_TAG != 0 { (p, t) } else { (t, p) };
            return tcx.list(c & !CONST_TAG).first().is_none_or(|&k| k == ck::ERROR || k == ck::INFER)
                || tcx.kind(o) == tk::ERROR;
        }
        if p & CONST_TAG != 0 {
            // Const variables: follow bindings, bind an unbound one (not to an error const).
            let (p, t) = (self.shallow_const(tcx, p), self.shallow_const(tcx, t));
            if p == t {
                return true;
            }
            let var = |c: u32| match tcx.list(c & !CONST_TAG) {
                &[ck::INFER, v, ..] => Some(v),
                _ => None,
            };
            let is_err = |c: u32| tcx.list(c & !CONST_TAG).first().is_none_or(|&k| k == ck::ERROR);
            match (var(p), var(t)) {
                (Some(v), _) if !is_err(t) => {
                    self.ivar[v as usize] = t;
                    return true;
                }
                (_, Some(v)) if !is_err(p) => {
                    self.ivar[v as usize] = p;
                    return true;
                }
                (Some(_), _) | (_, Some(_)) => return true,
                _ => {}
            }
            let (pc, tc) = (tcx.list(p & !CONST_TAG), tcx.list(t & !CONST_TAG));
            return pc.is_empty()
                || tc.is_empty()
                || pc[0] == ck::ERROR
                || tc[0] == ck::ERROR
                || pc[0] == ck::UNEVAL
                || tc[0] == ck::UNEVAL
                || pc[0] == ck::PARAM && tc[0] == ck::PARAM && pc[1] == tc[1];
        }
        let p = self.shallow(tcx, p);
        let t = self.shallow(tcx, t);
        if p == t {
            return true;
        }
        let (pe, te) = (tcx.ent(p), tcx.ent(t));
        match (pe[0] == tk::INFER, te[0] == tk::INFER) {
            (true, true) => {
                let (cp, ct) = (pe[2], te[2]);
                if cp != 0 && ct != 0 && cp != ct {
                    return false;
                }
                // The more specific class wins; among equals the smaller id is the root.
                let (from, to) = if cp != ct {
                    if cp < ct { (pe[1], t) } else { (te[1], p) }
                } else if pe[1] > te[1] {
                    (pe[1], t)
                } else {
                    (te[1], p)
                };
                self.ivar[from as usize] = to;
                return true;
            }
            (true, false) | (false, true) => {
                let (v, other) = if pe[0] == tk::INFER { (pe, t) } else { (te, p) };
                if !Self::class_ok(tcx, v[2], other) || self.occurs(tcx, v[1], other) {
                    return false;
                }
                self.ivar[v[1] as usize] = other;
                return true;
            }
            _ => {}
        }
        if pe[0] == tk::ALIAS_PROJ || te[0] == tk::ALIAS_PROJ {
            self.deferred.push((p, t));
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
            tk::FN_PTR if tcx.list(pe[1])[0] != tcx.list(te[1])[0] => return false,
            tk::DYN => {
                let (lp, lt) = (tcx.list(pe[1]), tcx.list(te[1]));
                let (dp, dt) = (dyn_parts(lp), dyn_parts(lt));
                if dp.principal != dt.principal
                    || lp[dp.autos.clone()] != lt[dt.autos.clone()]
                    || dp.args.len() != dt.args.len()
                {
                    return false;
                }
            }
            _ => {}
        }
        kp.clear();
        kt.clear();
        tcx.kids(p, kp);
        tcx.kids(t, kt);
        if kp.len() != kt.len() {
            return false;
        }
        for i in (0..kp.len()).rev() {
            self.eqs.push((kp[i], kt[i]));
        }
        true
    }
}
