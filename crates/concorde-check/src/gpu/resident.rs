//! The GPU-resident check round (docs/TYPES.md, "The GPU-resident check"): its pieces in kernel shape, each the CPU
//! twin of a kernel in `shaders/check_resident.metal`.
//!
//! **The drain, per body.** Inference variables never cross bodies (`gpu::census`: 0 of 1,138,572 bindings of the std
//! build), so a chunk's equality stack splits into one stack per body, each holding that body's pairs in the CPU's
//! order, and every body drains on a thread of its own. Each body's pairs are then processed in the same order as by
//! `Infer::drain` on the whole stack, and no pair of one body reads or writes a variable of another, so the variable
//! table ends up exactly as `Infer::drain` leaves it (binding for binding), and each body's deferred alias pairs come
//! out in the CPU's order. Pairs without any variable (a closed type against a closed type) bind nothing; they drain
//! as one more lane. `Infer::step` with const variables, the class rule and the occurs check, over flat buffers of
//! fixed capacity, with one fuel counter per lane that every loop step takes from (drain steps, variable chains, the
//! occurs check), so the work of a lane is bounded whatever its input; running out, a full buffer or an out-of-range
//! read sets a status bit and stops the lane (the caller then drains that body on the CPU).

use super::tys::Tys;
use super::unify::{kid, nkids};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk};

/// Status bits of a lane (`shaders/check_resident.metal` uses the same).
pub mod st {
    pub const FUEL: u32 = 1;
    pub const STACK: u32 = 2;
    pub const DEFER: u32 = 4;
    pub const OCCURS: u32 = 8;
    pub const BAD: u32 = 16;
}

/// `Infer::occurs` gives up after this many pops (answering "occurs").
pub const OCCURS_POPS: u32 = 4096;
/// `Infer::shallow_const` follows at most this many links.
pub const CONST_CHAIN: u32 = 64;

/// What a lane may use: its fuel (loop steps of every kind, summed) and the capacities of its buffers.
#[derive(Clone, Copy, Debug)]
pub struct Caps {
    pub fuel: u32,
    pub stack: u32,
    pub occurs: u32,
    pub defer: u32,
}

impl Caps {
    /// Enough for any input the CPU drain accepts (its own budget is 50M steps per drain): for the census and the
    /// equality check, where the twin must never stop early.
    pub const UNBOUNDED: Caps = Caps { fuel: u32::MAX, stack: u32::MAX, occurs: u32::MAX, defer: u32::MAX };
}

/// A lane's result and the high-water marks that size the kernel's buffers and fuel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneOut {
    pub status: u32,
    /// Pairs popped (the CPU drain's steps).
    pub steps: u32,
    pub mismatches: u32,
    /// Fuel used: every iteration of every loop.
    pub fuel: u32,
    pub max_stack: u32,
    pub max_occurs: u32,
    pub max_chain: u32,
}

/// One lane's buffers: its stack (pairs, the last pushed on top), the occurs check's work list and its deferred pairs.
pub struct Lane<'a> {
    pub stack: &'a mut Vec<(u32, u32)>,
    pub occ: &'a mut Vec<u32>,
    pub defer: &'a mut Vec<(u32, u32)>,
}

struct Dx<'t, 'a> {
    tys: &'t Tys<'t>,
    ivar: &'a mut [u32],
    caps: Caps,
    o: LaneOut,
}

impl Dx<'_, '_> {
    /// One loop step from the lane's fuel.
    #[inline]
    fn take(&mut self) -> bool {
        if self.o.fuel == self.caps.fuel {
            self.o.status |= st::FUEL;
            return false;
        }
        self.o.fuel += 1;
        true
    }

    #[inline]
    fn ivar(&mut self, v: u32) -> u32 {
        match self.ivar.get(v as usize) {
            Some(&b) => b,
            None => {
                self.o.status |= st::BAD;
                UNSET
            }
        }
    }

    /// `Infer::shallow`.
    fn shallow(&mut self, mut t: u32) -> u32 {
        let mut n = 0;
        loop {
            let e = self.tys.ent(t);
            if e[0] != tk::INFER {
                break;
            }
            let b = self.ivar(e[1]);
            if b == UNSET || !self.take() {
                break;
            }
            t = b;
            n += 1;
        }
        self.o.max_chain = self.o.max_chain.max(n);
        t
    }

    /// `[ck::INFER, v, ..]`: the variable of a const variable.
    fn const_var(&self, c: u32) -> Option<u32> {
        let l = c & !CONST_TAG;
        (self.tys.list_len(l) >= 2 && self.tys.elem(l, 0) == ck::INFER).then(|| self.tys.elem(l, 1))
    }

    /// `Infer::shallow_const`.
    fn shallow_const(&mut self, mut c: u32) -> u32 {
        for _ in 0..CONST_CHAIN {
            let Some(v) = self.const_var(c) else { break };
            match self.ivar.get(v as usize) {
                Some(&b) if b != UNSET => c = b,
                _ => break,
            }
            if !self.take() {
                break;
            }
        }
        c
    }

    /// The first element of const `c`'s list, `None` for the empty list (the error const).
    fn const_head(&self, c: u32) -> Option<u32> {
        let l = c & !CONST_TAG;
        (self.tys.list_len(l) > 0).then(|| self.tys.elem(l, 0))
    }

    fn class_ok(&self, class: u32, t: u32) -> bool {
        match class {
            1 => matches!(self.tys.kind(t), tk::INT | tk::UINT | tk::INFER | tk::ERROR),
            2 => matches!(self.tys.kind(t), tk::FLOAT | tk::INFER | tk::ERROR),
            _ => true,
        }
    }

    /// `Infer::occurs`, with the work list in `occ`.
    fn occurs(&mut self, v: u32, t: u32, occ: &mut Vec<u32>) -> bool {
        if self.tys.flags(t) & tf::HAS_INFER == 0 {
            return false;
        }
        occ.clear();
        occ.push(t);
        let mut n = 0;
        while let Some(x) = occ.pop() {
            n += 1;
            if n > OCCURS_POPS {
                return true;
            }
            if !self.take() {
                return true;
            }
            if x == UNSET || x == 0 || x & CONST_TAG != 0 || self.tys.flags(x) & tf::HAS_INFER == 0 {
                continue;
            }
            let e = self.tys.ent(x);
            if e[0] == tk::INFER {
                if e[1] == v {
                    return true;
                }
                let b = self.ivar(e[1]);
                if b != UNSET {
                    if occ.len() as u64 + 1 > self.caps.occurs as u64 {
                        self.o.status |= st::OCCURS;
                        return true;
                    }
                    occ.push(b);
                }
                continue;
            }
            let k = nkids(self.tys, x);
            if occ.len() as u64 + k as u64 > self.caps.occurs as u64 {
                self.o.status |= st::OCCURS;
                return true;
            }
            for j in 0..k {
                occ.push(kid(self.tys, x, j));
            }
            self.o.max_occurs = self.o.max_occurs.max(occ.len() as u32);
        }
        false
    }

    fn bind(&mut self, v: u32, t: u32) {
        match self.ivar.get_mut(v as usize) {
            Some(b) => *b = t,
            None => self.o.status |= st::BAD,
        }
    }

    /// `Infer::step`: false on a mismatch.
    fn step(&mut self, p: u32, t: u32, l: &mut Lane) -> bool {
        if p == t {
            return true;
        }
        if p == UNSET || t == UNSET || p == 0 || t == 0 {
            return false;
        }
        if (p ^ t) & CONST_TAG != 0 {
            let (c, other) = if p & CONST_TAG != 0 { (p, t) } else { (t, p) };
            return self.const_head(c).is_none_or(|k| k == ck::ERROR || k == ck::INFER)
                || self.tys.kind(other) == tk::ERROR;
        }
        if p & CONST_TAG != 0 {
            let (p, t) = (self.shallow_const(p), self.shallow_const(t));
            if p == t {
                return true;
            }
            let is_err = |d: &Self, c: u32| d.const_head(c).is_none_or(|k| k == ck::ERROR);
            match (self.const_var(p), self.const_var(t)) {
                (Some(v), _) if !is_err(self, t) => {
                    self.bind(v, t);
                    return true;
                }
                (_, Some(v)) if !is_err(self, p) => {
                    self.bind(v, p);
                    return true;
                }
                (Some(_), _) | (_, Some(_)) => return true,
                _ => {}
            }
            let (ph, th) = (self.const_head(p), self.const_head(t));
            let (Some(p0), Some(t0)) = (ph, th) else { return true };
            return p0 == ck::ERROR
                || t0 == ck::ERROR
                || p0 == ck::UNEVAL
                || t0 == ck::UNEVAL
                || p0 == ck::PARAM
                    && t0 == ck::PARAM
                    && self.tys.list_len(p & !CONST_TAG) >= 2
                    && self.tys.list_len(t & !CONST_TAG) >= 2
                    && self.tys.elem(p & !CONST_TAG, 1) == self.tys.elem(t & !CONST_TAG, 1);
        }
        let p = self.shallow(p);
        let t = self.shallow(t);
        if p == t {
            return true;
        }
        let (pe, te) = (self.tys.ent(p), self.tys.ent(t));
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
                self.bind(from, to);
                return true;
            }
            (true, false) | (false, true) => {
                let (v, other) = if pe[0] == tk::INFER { (pe, t) } else { (te, p) };
                if !self.class_ok(v[2], other) || self.occurs(v[1], other, l.occ) {
                    return false;
                }
                self.bind(v[1], other);
                return true;
            }
            _ => {}
        }
        if pe[0] == tk::ALIAS_PROJ || te[0] == tk::ALIAS_PROJ {
            if l.defer.len() as u32 == self.caps.defer {
                self.o.status |= st::DEFER;
                return true;
            }
            l.defer.push((p, t));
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
            tk::FN_PTR if self.tys.elem(pe[1], 0) != self.tys.elem(te[1], 0) => return false,
            tk::DYN => {
                // `dyn_parts`: `[principal, #autos, autos.., #args, args.., #binds, (item, term)..]`.
                let (lp, lt) = (pe[1], te[1]);
                let (np, nt) = (self.tys.elem(lp, 1), self.tys.elem(lt, 1));
                if self.tys.elem(lp, 0) != self.tys.elem(lt, 0) || np != nt {
                    return false;
                }
                for i in 0..np {
                    if !self.take() || self.tys.elem(lp, 2 + i) != self.tys.elem(lt, 2 + i) {
                        return false;
                    }
                }
                if self.tys.elem(lp, 2 + np) != self.tys.elem(lt, 2 + nt) {
                    return false;
                }
            }
            _ => {}
        }
        let n = nkids(self.tys, p);
        if n != nkids(self.tys, t) {
            return false;
        }
        if l.stack.len() as u64 + n as u64 > self.caps.stack as u64 {
            self.o.status |= st::STACK;
            return true;
        }
        for i in (0..n).rev() {
            l.stack.push((kid(self.tys, p, i), kid(self.tys, t, i)));
        }
        true
    }
}

/// Drains one lane: pops `l.stack` (the last pair first) until it is empty, binding variables in `ivar` and appending
/// the alias pairs it meets to `l.defer`. Stops at the first status bit.
pub fn drain_lane(tys: &Tys, ivar: &mut [u32], l: &mut Lane, caps: Caps) -> LaneOut {
    let mut d = Dx { tys, ivar, caps, o: LaneOut::default() };
    d.o.max_stack = l.stack.len() as u32;
    if l.stack.len() as u64 > caps.stack as u64 {
        d.o.status |= st::STACK;
        return d.o;
    }
    while d.o.status == 0 && !l.stack.is_empty() {
        if !d.take() {
            break;
        }
        let (p, t) = l.stack.pop().unwrap();
        d.o.steps += 1;
        if !d.step(p, t, l) {
            d.o.mismatches += 1;
        }
        d.o.max_stack = d.o.max_stack.max(l.stack.len() as u32);
    }
    d.o
}
