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
    /// Drains of this chunk so far.
    pub n_drains: u32,
    /// The body of every variable and the chunk's bodies, kept only when `track_owner` (the GPU drain's check needs
    /// them: `gpu::punify_metal`).
    pub owner: Vec<u32>,
    pub n_bodies: u32,
    pub track_owner: bool,
    /// Alias pairs whose equality waits for normalization (`(a, b)`), and the origin of each (`deferred_org`, as
    /// `eq_org`; shorter when a GPU drain added pairs).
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
            eq_body: vec![],
            eq_count: vec![],
            cur_body: UNSET,
            own_drains: 0,
            kids: (vec![], vec![]),
            own_q: (vec![], vec![]),
            n_drains: 0,
            owner: vec![],
            n_bodies: 0,
            track_owner: false,
            deferred: vec![],
            deferred_org: vec![],
            eq_org: vec![],
            cur_node: UNSET,
            step_org: UNSET,
            fails: vec![],
            gaps: vec![],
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
            c.owner.push(self.cur_body);
        }
        if self.track_owner {
            self.owner.push(self.cur_body);
        }
        tcx.infer(v, class as u32)
    }

    /// The type of variable `v` (its class is part of the interned type).
    pub fn vty(&self, tcx: &mut Tcx, v: u32) -> u32 {
        tcx.infer(v, self.class[v as usize] as u32)
    }

    /// Follows bindings at the head of `t`.
    pub fn shallow(&mut self, tcx: &Tcx, mut t: u32) -> u32 {
        let start = t;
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

    pub fn resolve(&self, tcx: &mut Tcx, t: u32) -> u32 {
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
    pub fn push(&mut self, a: u32, b: u32) {
        self.push_for(a, b, self.cur_body);
    }

    /// Queues `a = b` as a pair of the current body with origin `org` (a deferred pair's, `Infer::deferred_org`).
    pub fn push_org(&mut self, a: u32, b: u32, org: u32) {
        self.push(a, b);
        if let Some(o) = self.eq_org.last_mut() {
            *o = org;
        }
    }

    /// Queues `a = b` as a pair of body `body`.
    pub fn push_for(&mut self, a: u32, b: u32, body: u32) {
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

    pub fn is_unbound(&mut self, tcx: &Tcx, t: u32) -> bool {
        let s = self.shallow(tcx, t);
        tcx.as_infer(s).is_some()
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
        let mut stack = vec![t];
        let mut kids = vec![];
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
            kids.clear();
            tcx.kids(x, &mut kids);
            stack.extend_from_slice(&kids);
        }
        false
    }

    /// Processes `eqs` until empty (one "pass" per drain). Failures are counted and recorded, processing continues.
    pub fn drain(&mut self, tcx: &mut Tcx) -> bool {
        self.n_drains += 1;
        if self.census.is_some() {
            return self.drain_census(tcx);
        }
        if !self.eqs.is_empty()
            && crate::dbg::on(crate::dbg::PAR_DRAIN)
            && let Some(ok) = self.drain_parallel(tcx)
        {
            return ok;
        }
        self.drain_seq(tcx)
    }

    /// The sequential drain (the stack, last pair first).
    pub(crate) fn drain_seq(&mut self, tcx: &mut Tcx) -> bool {
        self.st.passes += 1;
        let mut ok = true;
        let (mut kp, mut kt) = std::mem::take(&mut self.kids);
        let mut n = 0u64;
        // The origins stay in step with the stack (a GPU drain or the census may have left them out: none then).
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
            for _ in before..self.eqs.len() {
                self.eq_org.push(o);
            }
        }
        self.queue_drained();
        self.kids = (kp, kt);
        self.st.max_pass_len = self.st.max_pass_len.max(n);
        ok
    }

    /// Records a failed unification of `(p, t)` from origin `o`. One side `!` is not an error: rustc coerces a value of
    /// type `!` to any type wherever an expression meets its expected type, where this checker often unifies (a block
    /// and its tail, a coercion site decided early, `if c { panic!() }`); the one direction that is an error, a value
    /// where `!` is expected, `fire_coerce` reports itself.
    pub(crate) fn fail(&mut self, tcx: &Tcx, o: u32, p: u32, t: u32) {
        self.st.mismatches += 1;
        self.last_fail = Some((p, t));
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

    /// The drain as parallel unification (`gpu::punify`, `ECHK_PAR_DRAIN=1`): `None` when a body met a mismatch or the
    /// passes ran out, after restoring the table (the sequential drain then runs, exactly as without the switch).
    fn drain_parallel(&mut self, tcx: &mut Tcx) -> Option<bool> {
        use crate::gpu::punify;
        let pairs: Vec<(u32, u32, u32)> = self
            .eqs
            .iter()
            .enumerate()
            .map(|(k, &(a, b))| (a, b, self.eq_body.get(k).copied().unwrap_or(self.cur_body)))
            .collect();
        let snap = self.ivar.clone();
        if self.track_owner {
            // A pair belongs to the body of the first variable in it (the GPU redoes marked bodies by these).
            let owned: Vec<(u32, u32, u32)> =
                pairs.iter().map(|&(a, b, _)| (a, b, self.pair_owner(tcx, a, b))).collect();
            crate::gpu::punify_metal::note_drain(self.n_drains - 1, &snap, &owned, &self.owner, self.n_bodies);
        }
        let tys = crate::gpu::tys::Tys { ents: &tcx.ents, pool: &tcx.pool };
        let o = punify::drain_par(&tys, &mut self.ivar, &pairs, punify::PCaps::DEFAULT);
        let redo = o.status != 0 || !o.marked.is_empty();
        punify::note(&o, redo);
        if redo {
            self.ivar = snap;
            return None;
        }
        if std::env::var_os("ECHK_PAR_CHECK").is_some() {
            // The sequential drain on a copy: every variable must resolve to the same type.
            let mut seq = Infer::new(0);
            seq.ivar = snap;
            seq.eqs = self.eqs.clone();
            let seq_pairs = self.eqs.clone();
            seq.drain_seq(tcx);
            let mut bad = 0;
            for v in 0..self.ivar.len() as u32 {
                let t = tcx.infer(v, 0);
                let (a, b) = (tcx.resolve_all(t, &self.ivar), tcx.resolve_all(t, &seq.ivar));
                if a != b {
                    bad += 1;
                    if bad <= 3 {
                        let pr = |x: u32| format!("{x} {:?}", tcx.ent(x));
                        eprintln!("par drain differs at variable {v}: parallel {} sequential {}", pr(a), pr(b));
                        if bad == 1 && std::env::var_os("ECHK_PAR_TRACE").is_some() {
                            let desc = |tcx: &Tcx, x: u32| -> String {
                                let e = tcx.ent(x);
                                let mut s = format!("{x}{e:?}");
                                if matches!(e[0], tk::ADT | tk::ALIAS_PROJ | tk::FN_DEF) && e[2] != 0 {
                                    let l = tcx.list(e[2]).to_vec();
                                    s += &format!(" args {:?}", l.iter().map(|&k| (k, tcx.ent(k))).collect::<Vec<_>>());
                                }
                                if e[0] == tk::TUPLE {
                                    s += &format!(" elems {:?}", tcx.list(e[1]).to_vec());
                                }
                                s
                            };
                            for (i, &(p, t)) in seq_pairs.iter().enumerate() {
                                eprintln!("  pair {i}: {} = {}", desc(tcx, p), desc(tcx, t));
                            }
                            for w in 0..self.ivar.len() {
                                if self.ivar[w] != seq.ivar[w] {
                                    eprintln!(
                                        "  var {w}: par {} seq {}",
                                        desc(tcx, self.ivar[w]),
                                        desc(tcx, seq.ivar[w])
                                    );
                                }
                            }
                        }
                    }
                }
            }
            punify::note_check(bad);
        }
        self.eqs.clear();
        self.queue_drained();
        self.deferred.extend(o.deferred.iter().map(|d| (d.0, d.1)));
        self.st.passes += 1;
        self.st.steps += o.steps;
        Some(true)
    }

    /// The body of the first variable in `a` or `b` (`UNSET`: neither holds one).
    fn pair_owner(&self, tcx: &Tcx, a: u32, b: u32) -> u32 {
        let (mut stack, mut kids) = (vec![a, b], vec![]);
        let mut n = 0;
        while let Some(x) = stack.pop() {
            n += 1;
            if n > 256 || x == UNSET || x == 0 || x & CONST_TAG != 0 || tcx.flags(x) & tf::HAS_INFER == 0 {
                continue;
            }
            if let Some((w, _)) = tcx.as_infer(x) {
                return self.owner.get(w as usize).copied().unwrap_or(UNSET);
            }
            kids.clear();
            tcx.kids(x, &mut kids);
            stack.extend(kids.iter().rev());
        }
        UNSET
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
            tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE
                if pe[1] != te[1] =>
            {
                return false;
            }
            tk::FN_PTR if tcx.list(pe[1])[0] != tcx.list(te[1])[0] => return false,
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
