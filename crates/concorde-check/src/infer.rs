//! The global variable table of a wave: union-find over inference variables with structural decomposition.
//!
//! Variables are numbered over all bodies of the wave (node `n` of body `b` has variable `base[b] + n`; items allocate
//! more). `ivar[v]` is the type `v` is bound to (`UNSET` while free). Binding two variables always points the larger
//! id at the smaller one, so the result does not depend on the order equalities are processed in. Unifying two
//! composite types pushes the child pairs onto `eqs`, which the next `drain` pass processes: this is the
//! "emit child equalities into the next pass" step of the design.
//!
//! Variables never cross bodies, and a body's results must not depend on the other bodies of its wave (rustc checks
//! every body on its own): every queued pair carries the body that queued it (`eq_body`, `cur_body` at the time), and
//! `unify_in` drains only its own body's pairs, as if the body were alone. A full `drain` processes every pair.

use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::dyn_parts;

pub const CLASS_ANY: u8 = 0;
/// An origin that names a body (`Infer::eq_org`), not a node.
pub const ORG_BODY: u32 = 0x8000_0000;
/// Failed unifications kept per wave (`Infer::fails`).
pub const MAX_FAILS: usize = 4096;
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
    /// The body that queued each pair of `eqs` (between drains; the pairs a drain pushes are its own), and per body
    /// how many of the queued pairs are its.
    pub eq_body: Vec<u32>,
    eq_count: Vec<u32>,
    /// The body whose generation or item is running (`NONE` outside any): queued pairs and fresh variables are its.
    pub cur_body: u32,
    /// Drains of one body's queued pairs in the middle of a round (`drain_own`, `unify_in`), counted.
    pub own_drains: u64,
    /// The kids of the two sides of a step (reused by every drain).
    kids: (Vec<u32>, Vec<u32>),
    /// `drain_own`'s queue of one body's pairs and their origins, kept between calls (no allocation per call).
    own_q: (Vec<(u32, u32)>, Vec<u32>),
    /// `occurs`'s stack, kept between calls.
    occ: Vec<u32>,
    /// Alias pairs whose equality waits for normalization (`(a, b)`), and the origin of each (`deferred_org`, as
    /// `eq_org`).
    pub deferred: Vec<(u32, u32)>,
    pub deferred_org: Vec<u32>,
    /// Where each pair of `eqs` comes from (`org`: the node whose generation or item queued it, else its body with
    /// `ORG_BODY`, else `UNSET`). A pair a drain pushes (the kids of two composite types) has its parent's origin.
    pub eq_org: Vec<u32>,
    /// The node (global) whose generation or item runs (`UNSET`: none): the origin of the pairs it queues.
    pub cur_node: u32,
    /// The origin of the pair `step` works on (its deferred pairs get it).
    step_org: u32,
    /// Failed unifications: `(origin, a, b)` of the pair that failed (the first `MAX_FAILS`; `st.mismatches` counts
    /// all). A failure is a type error of the program, or a gap of this checker: the body is not clean.
    pub fails: Vec<(u32, u32, u32)>,
    /// Failed unifications with a side the header lowering left unsupported (lenient: their bodies' errors are,
    /// rule 500).
    pub gaps: Vec<(u32, u32, u32)>,
    pub st: InferStats,
    pub step_budget: u64,
    /// True after [`Infer::compress_all`] when no `ivar` binding has changed since (skips redundant 2nd full-table
    /// sweep between `Chk::run` and `Chk::typed_with_verdicts_inner`).
    pub(crate) compressed: bool,
}

impl Default for Infer {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Infer {
    pub fn new(n_vars: usize) -> Infer {
        Infer {
            ivar: vec![UNSET; n_vars],
            class: vec![CLASS_ANY; n_vars],
            eqs: vec![],
            eq_body: vec![],
            eq_count: vec![],
            cur_body: UNSET,
            own_drains: 0,
            kids: (vec![], vec![]),
            own_q: (vec![], vec![]),
            occ: vec![],
            deferred: vec![],
            deferred_org: vec![],
            eq_org: vec![],
            cur_node: UNSET,
            step_org: UNSET,
            fails: vec![],
            gaps: vec![],
            st: InferStats::default(),
            step_budget: 50_000_000,
            compressed: false,
        }
    }

    /// Resets all state for a new wave of `n_vars` nodes while keeping every `Vec`'s allocated capacity.
    pub fn reset(&mut self, n_vars: usize) {
        self.ivar.clear();
        self.ivar.resize(n_vars, UNSET);
        self.class.clear();
        self.class.resize(n_vars, CLASS_ANY);
        self.eqs.clear();
        self.eq_body.clear();
        self.eq_count.clear();
        self.cur_body = UNSET;
        self.own_drains = 0;
        self.kids.0.clear();
        self.kids.1.clear();
        self.own_q.0.clear();
        self.own_q.1.clear();
        self.occ.clear();
        self.deferred.clear();
        self.deferred_org.clear();
        self.eq_org.clear();
        self.cur_node = UNSET;
        self.step_org = UNSET;
        self.fails.clear();
        self.gaps.clear();
        self.st = InferStats::default();
        self.step_budget = 50_000_000;
        self.compressed = false;
    }

    pub fn fresh_var(&mut self, class: u8) -> u32 {
        let v = self.ivar.len() as u32;
        self.ivar.push(UNSET);
        self.class.push(class);
        self.compressed = false;
        v
    }

    pub fn fresh(&mut self, tcx: &mut Tcx, class: u8) -> u32 {
        let v = self.fresh_var(class);
        tcx.infer(v, class as u32)
    }

    /// The type of variable `v` (its class is part of the interned type).
    pub fn vty(&self, tcx: &mut Tcx, v: u32) -> u32 {
        tcx.infer(v, self.class[v as usize] as u32)
    }

    /// Follows bindings at the head of `t`.
    #[inline]
    pub fn shallow(&mut self, tcx: &Tcx, t: u32) -> u32 {
        let Some((v, _)) = tcx.as_infer(t) else {
            return t;
        };
        let b = self.ivar[v as usize];
        if b == UNSET {
            return t;
        }
        if tcx.as_infer(b).is_none() {
            if self.st.max_chain < 1 {
                self.st.max_chain = 1;
            }
            return b;
        }
        self.shallow_chain(tcx, t, b)
    }

    /// Read-only `shallow` without path compression (for shared-borrow predicates such as `Tcx::any_node`).
    #[inline]
    pub fn shallow_ro(&self, tcx: &Tcx, mut t: u32) -> u32 {
        while let Some((v, _)) = tcx.as_infer(t) {
            let b = self.ivar[v as usize];
            if b == UNSET {
                break;
            }
            t = b;
        }
        t
    }

    #[cold]
    fn shallow_chain(&mut self, tcx: &Tcx, start: u32, mut t: u32) -> u32 {
        let mut n = 1u32;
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
        // Path compression: every variable of the chain is bound to its end. The roots are what unification chose,
        // so nothing resolves differently; without it, an array literal of thousands of literals (unicode-ident's
        // `LEAF`) chained its element variable through every element's, longer than `resolve_all` follows (4096).
        if n > 1 {
            let mut c = start;
            while let Some((v, _)) = tcx.as_infer(c) {
                let b = self.ivar[v as usize];
                if b == UNSET || b == t {
                    break;
                }
                self.ivar[v as usize] = t;
                c = b;
            }
        }
        t
    }

    /// Compresses every variable-to-variable chain in `ivar` directly to its end (O(N) total across all variables).
    /// LIFO draining of large arrays of compound literals (e.g. 13k+ `(u16, u16)` tuples in `unicode_names2`'s
    /// `NAME2CODE_DISP`) only calls `shallow` on the newest element's variables, leaving interior element variables
    /// with uncompressed chains longer than `Tcx::fold`'s 4096-link fuel cap.
    pub fn compress_all(&mut self, tcx: &Tcx) {
        if self.compressed {
            return;
        }
        let len = self.ivar.len();
        for v in 0..len {
            let b = self.ivar[v];
            if b == UNSET || tcx.as_infer(b).is_none() {
                continue;
            }
            let mut end = b;
            let mut steps = 0usize;
            while let Some((w, _)) = tcx.as_infer(end) {
                let Some(&nb) = self.ivar.get(w as usize) else {
                    break;
                };
                if nb == UNSET || steps >= len {
                    break;
                }
                end = nb;
                steps += 1;
            }
            if end == b {
                continue;
            }
            let mut cur = v;
            let mut wsteps = 0usize;
            while cur < len && wsteps <= steps {
                let next = self.ivar[cur];
                if next == UNSET || next == end {
                    break;
                }
                self.ivar[cur] = end;
                match tcx.as_infer(next) {
                    Some((w, _)) => {
                        cur = w as usize;
                        wsteps += 1;
                    }
                    None => break,
                }
            }
        }
        self.compressed = true;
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

    /// Whether the const `c` (tagged or not) is a const variable that nothing has bound yet.
    pub fn const_unbound(&self, tcx: &Tcx, c: u32) -> bool {
        let c = self.shallow_const(tcx, c | CONST_TAG);
        matches!(tcx.list(c & !CONST_TAG), &[ck::INFER, ..])
    }

    #[inline]
    pub fn resolve(&self, tcx: &mut Tcx, t: u32) -> u32 {
        if t == UNSET || t == 0 {
            return t;
        }
        if t & CONST_TAG == 0 && tcx.flags(t) & tf::HAS_INFER == 0 {
            return t;
        }
        tcx.resolve_all(t, &self.ivar)
    }

    /// The body whose generation or item runs from now on (`NONE`: none).
    pub fn set_body(&mut self, b: u32) {
        self.cur_body = b;
        self.cur_node = UNSET;
    }

    /// The origin of a pair queued now for `body`: the current node when it is that body's, else the body.
    fn org(&self, body: u32) -> u32 {
        if self.cur_node != UNSET && body == self.cur_body {
            self.cur_node
        } else if body != UNSET {
            ORG_BODY | body
        } else {
            UNSET
        }
    }

    /// Queues `a = b` for the next drain, as a pair of the current body.
    #[inline]
    pub fn push(&mut self, a: u32, b: u32) {
        self.push_for(a, b, self.cur_body);
    }

    /// Queues `a = b` as a pair of the current body with origin `org` (a deferred pair's, `Infer::deferred_org`).
    pub fn push_org(&mut self, a: u32, b: u32, org: u32) {
        if a == b {
            return;
        }
        self.push(a, b);
        if let Some(o) = self.eq_org.last_mut() {
            *o = org;
        }
    }

    /// Queues `a = b` as a pair of body `body`.
    #[inline]
    pub fn push_for(&mut self, a: u32, b: u32, body: u32) {
        if a == b {
            return;
        }
        self.eqs.push((a, b));
        self.eq_body.push(body);
        self.eq_org.push(self.org(body));
        if body != UNSET {
            let b = body as usize;
            if self.eq_count.len() <= b {
                self.eq_count.resize(b + 1, 0);
            }
            self.eq_count[b] += 1;
        }
    }

    /// The queue is empty: no body has pairs in it.
    pub(crate) fn queue_drained(&mut self) {
        self.eq_body.clear();
        self.eq_org.clear();
        self.eq_count.iter_mut().for_each(|c| *c = 0);
    }

    /// Unifies and drains. Returns whether it succeeded.
    pub fn unify(&mut self, tcx: &mut Tcx, a: u32, b: u32) -> bool {
        self.push(a, b);
        self.drain(tcx)
    }

    /// Unifies and drains the current body's queued pairs only: the pairs other bodies queued stay queued, so the
    /// outcome is what the body would get alone. Outside any body, a full drain.
    pub fn unify_in(&mut self, tcx: &mut Tcx, a: u32, b: u32) -> bool {
        let body = self.cur_body;
        if body == UNSET {
            return self.unify(tcx, a, b);
        }
        self.push(a, b);
        self.drain_own(tcx)
    }

    /// Drains the current body's queued pairs (in their order), leaving every other body's queued.
    pub fn drain_own(&mut self, tcx: &mut Tcx) -> bool {
        let body = self.cur_body;
        if body == UNSET {
            return self.drain(tcx);
        }
        debug_assert_eq!(self.eqs.len(), self.eq_body.len());
        let own = self.eq_count.get(body as usize).copied().unwrap_or(0) as usize;
        if own == 0 {
            return true;
        }
        self.own_drains += 1;
        if own == self.eqs.len() {
            return self.drain(tcx);
        }
        // The body's pairs are mostly on top of the stack (its items fire one after another): only the part from its
        // lowest pair up is scanned, the other bodies' pairs in it moved down in order.
        let mut lo = self.eqs.len();
        let mut seen = 0;
        while seen < own {
            lo -= 1;
            seen += (self.eq_body[lo] == body) as usize;
        }
        let (mut mine, mut mine_o) = std::mem::take(&mut self.own_q);
        mine.clear();
        mine_o.clear();
        let mut w = lo;
        for k in lo..self.eqs.len() {
            if self.eq_body[k] == body {
                mine.push(self.eqs[k]);
                mine_o.push(self.eq_org[k]);
            } else {
                self.eqs[w] = self.eqs[k];
                self.eq_body[w] = self.eq_body[k];
                self.eq_org[w] = self.eq_org[k];
                w += 1;
            }
        }
        self.eqs.truncate(w);
        self.eq_body.truncate(w);
        self.eq_org.truncate(w);
        let keep = std::mem::replace(&mut self.eqs, mine);
        let keep_b = std::mem::take(&mut self.eq_body);
        let keep_o = std::mem::replace(&mut self.eq_org, mine_o);
        let counts = std::mem::take(&mut self.eq_count);
        let ok = self.drain(tcx);
        self.own_q = (std::mem::replace(&mut self.eqs, keep), std::mem::replace(&mut self.eq_org, keep_o));
        self.eq_body = keep_b;
        self.eq_count = counts;
        self.eq_count[body as usize] = 0;
        ok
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
        let mut stack = std::mem::take(&mut self.occ);
        stack.clear();
        stack.push(t);
        let r = self.occurs_with(tcx, v, &mut stack);
        self.occ = stack;
        r
    }

    fn occurs_with(&self, tcx: &Tcx, v: u32, stack: &mut Vec<u32>) -> bool {
        let mut n = 0;
        while let Some(x) = stack.pop() {
            n += 1;
            if n > 4096 {
                return true;
            }
            // A const: the arguments of an `UNEVAL` (a generic signature's anonymous const) may hold the variable.
            if x != UNSET && x & CONST_TAG != 0 {
                stack.extend(tcx.uneval_args(x));
                continue;
            }
            if x == UNSET || x == 0 || tcx.flags(x) & tf::HAS_INFER == 0 {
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
            tcx.kids(x, stack);
        }
        false
    }

    /// Processes `eqs` until empty (one "pass" per drain). Failures are counted and recorded, processing continues.
    pub fn drain(&mut self, tcx: &mut Tcx) -> bool {
        self.st.passes += 1;
        if self.eqs.is_empty() {
            return true;
        }
        let mut ok = true;
        let (mut kp, mut kt) = std::mem::take(&mut self.kids);
        let mut n = 0u64;
        if self.eq_org.len() != self.eqs.len() {
            self.eq_org.clear();
            self.eq_org.resize(self.eqs.len(), UNSET);
        }
        while let Some((p, t)) = self.eqs.pop() {
            let o = self.eq_org.pop().unwrap_or(UNSET);
            n += 1;
            self.st.steps += 1;
            if n > self.step_budget {
                self.st.budget_hits += 1;
                self.eqs.clear();
                self.queue_drained();
                self.kids = (kp, kt);
                return false;
            }
            self.step_org = o;
            let before = self.eqs.len();
            if !self.step(tcx, p, t, &mut kp, &mut kt) {
                ok = false;
                self.fail(tcx, o, p, t);
            }
            let after = self.eqs.len();
            if after > before {
                self.eq_org.resize(after, o);
            }
        }
        self.queue_drained();
        self.kids = (kp, kt);
        self.st.max_pass_len = self.st.max_pass_len.max(n);
        if n > 2048 {
            self.compress_all(tcx);
        }
        ok
    }

    /// Records a failed unification of `(p, t)` from origin `o`. One side `!` is not an error: rustc coerces a value of
    /// type `!` to any type wherever an expression meets its expected type, where this checker often unifies (a block
    /// and its tail, a coercion site decided early, `if c { panic!() }`); the one direction that is an error, a value
    /// where `!` is expected, `fire_coerce` reports itself.
    pub(crate) fn fail(&mut self, tcx: &Tcx, o: u32, p: u32, t: u32) {
        self.st.mismatches += 1;
        let never = |s: &mut Self, x: u32| x & CONST_TAG == 0 && tcx.kind(s.shallow(tcx, x)) == tk::NEVER;
        // A side the header lowering left unsupported (`{unsupported:impl-trait}` of a type alias, a default with const
        // parameters) is the lowering's gap, not the program's: off by default (`CONCORDE_STRICT_ALL=1`, rule 254).
        let unsup = |s: &mut Self, x: u32| {
            let (mut stack, mut kids) = (vec![x], vec![]);
            for _ in 0..256 {
                let Some(y) = stack.pop() else { return false };
                if y == UNSET || y == 0 || y & CONST_TAG != 0 {
                    continue;
                }
                let y = s.shallow(tcx, y);
                let fl = tcx.flags(y);
                // (Types the CPU made, `prep/synth`'s, carry `HAS_ERROR` only: the leaf's reason says it.)
                if fl & tf::HAS_UNSUPPORTED != 0 || (tcx.kind(y) == tk::ERROR && tcx.ent(y)[1] != 0) {
                    return true;
                }
                if fl & (tf::HAS_INFER | tf::HAS_ERROR) != 0 && tcx.as_infer(y).is_none() {
                    kids.clear();
                    tcx.kids(y, &mut kids);
                    stack.extend_from_slice(&kids);
                }
            }
            false
        };
        let gap = !crate::errors::strict_all() && (unsup(self, p) || unsup(self, t));
        if never(self, p) || never(self, t) {
            return;
        }
        if gap {
            if self.gaps.len() < MAX_FAILS {
                self.gaps.push((o, p, t));
            }
        } else if self.fails.len() < MAX_FAILS {
            self.fails.push((o, p, t));
        }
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
                    self.compressed = false;
                    return true;
                }
                (_, Some(v)) if !is_err(p) => {
                    self.ivar[v as usize] = p;
                    self.compressed = false;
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
                self.compressed = false;
                return true;
            }
            (true, false) | (false, true) => {
                let (v, other) = if pe[0] == tk::INFER { (pe, t) } else { (te, p) };
                if v[2] != 0 && tcx.kind(other) == tk::ALIAS_PROJ {
                    if self.deferred_org.len() == self.deferred.len() {
                        self.deferred_org.push(self.step_org);
                    }
                    self.deferred.push((other, if pe[0] == tk::INFER { p } else { t }));
                    return true;
                }
                if !Self::class_ok(tcx, v[2], other) || self.occurs(tcx, v[1], other) {
                    return false;
                }
                self.ivar[v[1] as usize] = other;
                self.compressed = false;
                return true;
            }
            _ => {}
        }
        if pe[0] == tk::ALIAS_PROJ || te[0] == tk::ALIAS_PROJ {
            if self.deferred_org.len() == self.deferred.len() {
                self.deferred_org.push(self.step_org);
            }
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
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => {
                self.eqs.push((pe[1], te[1]));
                return true;
            }
            tk::ARRAY => {
                self.eqs.push((CONST_TAG | pe[2], CONST_TAG | te[2]));
                self.eqs.push((pe[1], te[1]));
                return true;
            }
            tk::TUPLE => {
                let (lp, lt) = (tcx.list(pe[1]), tcx.list(te[1]));
                return push_list_eqs(&mut self.eqs, lp, lt);
            }
            tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE => {
                if pe[1] != te[1] {
                    return false;
                }
                let lp = if pe[2] != 0 && pe[2] != UNSET { tcx.list(pe[2]) } else { &[] };
                let lt = if te[2] != 0 && te[2] != UNSET { tcx.list(te[2]) } else { &[] };
                return push_list_eqs(&mut self.eqs, lp, lt);
            }
            tk::FN_PTR => {
                let (lp, lt) = (tcx.list(pe[1]), tcx.list(te[1]));
                return lp[0] == lt[0] && push_list_eqs(&mut self.eqs, &lp[1..], &lt[1..]);
            }
            tk::DYN => {
                let (lp, lt) = (tcx.list(pe[1]), tcx.list(te[1]));
                let (dp, dt) = (dyn_parts(lp), dyn_parts(lt));
                // Auto traits as a set: `dyn Tr + Send + Send` is `dyn Tr + Send` (f48's `impl dyn Trait + Send + Send`).
                let set = |l: &[u32]| {
                    let mut v = l.to_vec();
                    v.sort_unstable();
                    v.dedup();
                    v
                };
                if dp.principal != dt.principal
                    || set(&lp[dp.autos.clone()]) != set(&lt[dt.autos.clone()])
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

#[inline]
fn push_list_eqs(eqs: &mut Vec<(u32, u32)>, lp: &[u32], lt: &[u32]) -> bool {
    if lp.len() != lt.len() {
        return false;
    }
    for i in (0..lp.len()).rev() {
        if lp[i] != lt[i] {
            eqs.push((lp[i], lt[i]));
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{base_tcx, fn_sig};
    use concorde_ty::consts::ty;

    #[test]
    fn shallow_fast_paths_and_step_direct_kid_push_match_tcx_kids() {
        let mut tcx = base_tcx();
        let mut inf = Infer::new(0);
        let v0 = inf.fresh(&mut tcx, CLASS_ANY);
        let v1 = inf.fresh(&mut tcx, CLASS_ANY);
        let v2 = inf.fresh(&mut tcx, CLASS_ANY);
        let v3 = inf.fresh(&mut tcx, CLASS_ANY);
        let v4 = inf.fresh(&mut tcx, CLASS_ANY);

        // 0-hop concrete & unbound var.
        assert_eq!(inf.shallow(&tcx, ty::BOOL), ty::BOOL);
        assert_eq!(inf.shallow(&tcx, v0), v0);
        assert_eq!(inf.st.max_chain, 0);

        // 1-hop to concrete.
        inf.ivar[0] = ty::CHAR;
        assert_eq!(inf.shallow(&tcx, v0), ty::CHAR);
        assert_eq!(inf.st.max_chain, 1);

        // 1-hop to unbound infer var.
        inf.ivar[1] = v2;
        assert_eq!(inf.shallow(&tcx, v1), v2);
        assert_eq!(inf.st.max_chain, 1);

        // 4-hop chain compresses directly to final concrete target.
        inf.ivar[2] = v3;
        inf.ivar[3] = v4;
        inf.ivar[4] = ty::UINT0 + 2;
        assert_eq!(inf.shallow(&tcx, v1), ty::UINT0 + 2);
        assert_eq!(inf.st.max_chain, 4);
        assert_eq!(inf.ivar[1], ty::UINT0 + 2);
        assert_eq!(inf.ivar[2], ty::UINT0 + 2);
        assert_eq!(inf.ivar[3], ty::UINT0 + 2);

        // Direct kid push in `step` must produce the exact same unification results and reverse push order as `Tcx::kids`.
        let a0 = inf.fresh(&mut tcx, CLASS_ANY);
        let a1 = inf.fresh(&mut tcx, CLASS_ANY);
        let ref_a0 = tcx.mk(tk::REF, a0, 0);
        let ref_bool = tcx.mk(tk::REF, ty::BOOL, 0);
        let tup_l = tcx.tuple(&[ref_a0, a1]);
        let tup_r = tcx.tuple(&[ref_bool, ty::CHAR]);
        assert!(inf.unify(&mut tcx, tup_l, tup_r));
        assert_eq!(inf.resolve(&mut tcx, a0), ty::BOOL);
        assert_eq!(inf.resolve(&mut tcx, a1), ty::CHAR);

        // ARRAY: element type + const length both unify in exact order.
        let elem_v = inf.fresh(&mut tcx, CLASS_ANY);
        let len_v = inf.fresh_var(CLASS_ANY);
        let len_cv = tcx.intern_list(&[ck::INFER, len_v, 0, 0]);
        let len_4 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 4, 0]);
        let arr_l = tcx.mk(tk::ARRAY, elem_v, len_cv);
        let arr_r = tcx.mk(tk::ARRAY, ty::UINT0, len_4);
        assert!(inf.unify(&mut tcx, arr_l, arr_r));
        assert_eq!(inf.resolve(&mut tcx, elem_v), ty::UINT0);
        assert_eq!(inf.ivar[len_v as usize], CONST_TAG | len_4);

        // ADT + FN_PTR direct kid push & header mismatch rejection.
        let p_arg = inf.fresh(&mut tcx, CLASS_ANY);
        let r_arg = inf.fresh(&mut tcx, CLASS_ANY);
        let adt_l = tcx.adt(7, &[p_arg]);
        let adt_r = tcx.adt(7, &[ty::STR]);
        assert!(inf.unify(&mut tcx, adt_l, adt_r));
        assert_eq!(inf.resolve(&mut tcx, p_arg), ty::STR);

        let f_l = fn_sig(&mut tcx, &[ty::BOOL], r_arg);
        let f_r = fn_sig(&mut tcx, &[ty::BOOL], ty::UINT0 + 5);
        let f_bad_hdr = {
            let l = tcx.intern_list(&[1, ty::BOOL, ty::UINT0 + 5]);
            tcx.mk(tk::FN_PTR, l, 0)
        };
        assert!(!inf.unify(&mut tcx, f_l, f_bad_hdr));
        assert!(inf.unify(&mut tcx, f_l, f_r));
        assert_eq!(inf.resolve(&mut tcx, r_arg), ty::UINT0 + 5);
    }

    #[test]
    fn class_infer_var_vs_alias_proj_defers_for_normalization() {
        let mut tcx = base_tcx();
        let mut inf = Infer::new(0);
        let int_v = inf.fresh(&mut tcx, CLASS_INT);
        let alias = tcx.alias(10, &[ty::UINT0 + 2]);
        assert!(inf.unify(&mut tcx, int_v, alias));
        assert_eq!(inf.deferred, vec![(alias, int_v)]);
        assert!(inf.fails.is_empty());
    }

    /// Regression for `unicode_names2::generated_phf::NAME2CODE_DISP` (`&[(u16, u16)] = &[(..), ..]` with 13k+ tuples):
    /// LIFO unification of large tuple arrays previously left interior literal vars with chains > 4096 links, causing
    /// `Tcx::resolve_all` to run out of fold fuel and leave `(_, _)` inference variables in `TypedBody`.
    #[test]
    fn large_tuple_array_lifo_unification_compresses_all_chains() {
        use crate::ast::{k, lit};
        use crate::cx::{Chk, Lang};
        use crate::exec::Verdict;
        use crate::test_util::{Ast, def, empty_facts, empty_world};
        use concorde_resolve::consts::dk;
        use concorde_ty::solve_cpu::Solver;

        const N: usize = 6000;
        let mut tcx = base_tcx();
        let u16_ty = ty::UINT0 + 1;
        let pair_ty = tcx.tuple(&[u16_ty, u16_ty]);
        let slice_ty = tcx.mk(tk::SLICE, pair_ty, 0);
        let ref_slice_ty = tcx.mk(tk::REF, slice_ty, 0);

        let mut w = empty_world(2);
        w.defs = vec![def(dk::MOD, crate::ast::NONE, 0), def(dk::STATIC, 0, 1)];
        w.ty_of[1] = ref_slice_ty;
        let mut f = empty_facts(&w);
        f.paths.push_child(crate::ast::NONE, "m");
        f.paths.push_child(0, "NAME2CODE_DISP");

        // Build `static NAME2CODE_DISP: &[(u16, u16)] = &[(0, 1), (2, 3), ...];` (6,000 tuples > 4,096 fold fuel).
        let mut tup_nodes = Vec::with_capacity(N);
        let b = Ast::fn_body(1, 0, 0, |a, blk, _| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, s| {
                a.wrap(k::E_REF, 0, 0, s, |a, rf| {
                    a.wrap(k::E_ARRAY, 0, 0, rf, |a, arr| {
                        for i in 0..N {
                            let tn = a.wrap(k::E_TUPLE, 0, 0, arr, |a, tp| {
                                a.lit(tp, lit::INT, i as u64);
                                a.lit(tp, lit::INT, (i + 1) as u64);
                                tp
                            });
                            tup_nodes.push(tn);
                        }
                    });
                });
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        let tcx = chk.into_solver().tcx;
        assert!(matches!(verdicts[0], Verdict::Clean), "expected Clean, got {:?}", verdicts[0]);
        for &tn in &tup_nodes {
            assert_eq!(typed[0].ty[tn as usize], pair_ty, "tuple node {tn} must resolve to (u16, u16)");
            assert_eq!(tcx.flags(typed[0].ty[tn as usize]) & tf::HAS_INFER, 0);
        }
    }

    #[test]
    fn compress_all_tracks_dirty_state_across_unifications_and_resets() {
        let mut tcx = base_tcx();
        let mut inf = Infer::new(0);
        let v0 = inf.fresh(&mut tcx, CLASS_ANY);
        let v1 = inf.fresh(&mut tcx, CLASS_ANY);
        let v2 = inf.fresh(&mut tcx, CLASS_ANY);
        assert!(!inf.compressed);
        assert!(inf.unify(&mut tcx, v0, v1));
        assert!(inf.unify(&mut tcx, v1, v2));
        assert!(inf.unify(&mut tcx, v2, ty::BOOL));
        assert!(!inf.compressed);
        inf.compress_all(&tcx);
        assert!(inf.compressed);
        assert_eq!(inf.ivar[0], ty::BOOL);
        assert_eq!(inf.ivar[1], ty::BOOL);
        assert_eq!(inf.ivar[2], ty::BOOL);
        // New unification clears `compressed` and subsequent `compress_all` compresses the new chain.
        let v3 = inf.fresh(&mut tcx, CLASS_ANY);
        let v4 = inf.fresh(&mut tcx, CLASS_ANY);
        assert!(!inf.compressed);
        assert!(inf.unify(&mut tcx, v3, v4));
        assert!(inf.unify(&mut tcx, v4, ty::CHAR));
        inf.compress_all(&tcx);
        assert!(inf.compressed);
        assert_eq!(inf.ivar[3], ty::CHAR);
        assert_eq!(inf.ivar[4], ty::CHAR);
        inf.reset(2);
        assert!(!inf.compressed);
    }
}
