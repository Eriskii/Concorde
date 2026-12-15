//! From the match log to lookup tables for the transcriber.
//!
//! Repetitions form a tree (`rep_parent`). Iterations of repetition `R` are numbered globally in match order;
//! those under one iteration of the parent are contiguous, so `cfirst/ccount[cbase[R] + parent_iteration]` is
//! their range. A binding captured inside repetitions `R_0 > .. > R_{m-1}` has one value per iteration of
//! `R_{m-1}` in `bval[bbase[x] + iteration]` (one value for a binding outside any repetition).
//! Looking up `x` at indices `i_0..i_{t-1}` of the transcriber's repetitions descends `m` levels with `i_k`, exactly
//! like rustc's `lookup_cur_matched` (outermost indices first, extra indices ignored).

use crate::isa::*;
use crate::program::{BindInfo, Program};

/// Default capacity of the tables (entries); the GPU kernels use `GpuCaps::tab_cap`.
pub const TAB_CAP: usize = 1 << 16;

const EMPTY_BIND: BindInfo = BindInfo { frag: 0, depth: 0, chain: [0xFF; MAX_DEPTH] };

#[derive(Clone)]
pub struct Tables {
    pub arm: u32,
    pub nit: [u32; MAX_REPS],
    pub cbase: [u32; MAX_REPS],
    pub bbase: [u32; MAX_BINDINGS],
    pub binfo: [BindInfo; MAX_BINDINGS],
    cur: [u32; MAX_REPS],
    cnt: [u32; MAX_REPS],
    pub cfirst: Vec<u32>,
    pub ccount: Vec<u32>,
    pub bval: Vec<[u32; 2]>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum LookupErr {
    NotRepeating,
    Index,
}

impl Default for Tables {
    fn default() -> Self {
        Tables {
            arm: 0,
            nit: [0; MAX_REPS],
            cbase: [0; MAX_REPS],
            bbase: [0; MAX_BINDINGS],
            binfo: [EMPTY_BIND; MAX_BINDINGS],
            cur: [0; MAX_REPS],
            cnt: [0; MAX_REPS],
            cfirst: vec![],
            ccount: vec![],
            bval: vec![],
        }
    }
}

impl Tables {
    /// Replays the chain ending at `head`. `Err(PS_OVER_TABLES)` if the tables exceed `cap`.
    pub fn build(prog: &Program, arm: u32, log: &[[u32; 4]], head: u32, cap: usize) -> Result<Tables, u32> {
        let mut t = Tables::default();
        let mut order = vec![];
        t.build_into(&mut order, prog, arm, log, head, cap)?;
        Ok(t)
    }

    /// Replays the chain ending at `head` into `self`, reusing `order` and the table buffers across invocations.
    pub fn build_into(
        &mut self,
        order: &mut Vec<u32>,
        prog: &Program,
        arm: u32,
        log: &[[u32; 4]],
        head: u32,
        cap: usize,
    ) -> Result<(), u32> {
        let (nb, nr) = (prog.arm_bindings(arm) as usize, prog.arm_reps(arm) as usize);
        self.arm = arm;
        // Fast path for arms with no repetitions (`nr == 0`): each binding has depth 0 (1 slot), so walking the match
        // log backwards once with a 128-bit mask gives the exact last-write-wins values without reversing `order`.
        if nr == 0 {
            if nb > cap {
                return Err(PS_OVER_TABLES);
            }
            for x in 0..nb {
                self.binfo[x] = prog.bind_info(arm, x as u32);
                self.bbase[x] = x as u32;
            }
            self.cfirst.clear();
            self.ccount.clear();
            self.bval.clear();
            self.bval.resize(nb, [0, 0]);
            let mut written = 0u128;
            let mut l = head;
            while l != LOG_NIL {
                let [prev, w, lo, hi] = log[l as usize];
                let id = (w & 0xFFFFFF) as usize;
                if w >> 24 != EV_ITER && (written & (1u128 << id)) == 0 {
                    written |= 1u128 << id;
                    self.bval[id] = [lo, hi];
                }
                l = prev;
            }
            return Ok(());
        }
        order.clear();
        self.nit[..nr].fill(0);
        let mut l = head;
        while l != LOG_NIL {
            order.push(l);
            let entry = log[l as usize];
            if entry[1] >> 24 == EV_ITER {
                self.nit[(entry[1] & 0xFFFFFF) as usize] += 1;
            }
            l = entry[0];
        }
        order.reverse();
        let mut rep_par = [0xFFu32; MAX_REPS];
        let (mut c_total, mut b_total) = (0usize, 0usize);
        for r in 0..nr {
            self.cbase[r] = c_total as u32;
            let p = prog.rep_parent(arm, r as u32);
            rep_par[r] = p;
            c_total += if p == 0xFF { 1 } else { self.nit[p as usize] as usize };
        }
        for x in 0..nb {
            let bi = prog.bind_info(arm, x as u32);
            self.binfo[x] = bi;
            self.bbase[x] = b_total as u32;
            b_total += if bi.depth == 0 { 1 } else { self.nit[bi.chain[bi.depth as usize - 1] as usize] as usize };
        }
        if c_total > cap || b_total > cap {
            return Err(PS_OVER_TABLES);
        }
        self.cfirst.clear();
        self.cfirst.resize(c_total, 0);
        self.ccount.clear();
        self.ccount.resize(c_total, 0);
        self.bval.clear();
        self.bval.resize(b_total, [0, 0]);
        self.cur[..nr].fill(0);
        self.cnt[..nr].fill(0);
        for &e in order.iter() {
            let [_, w, lo, hi] = log[e as usize];
            let id = (w & 0xFFFFFF) as usize;
            if w >> 24 == EV_ITER {
                let p = rep_par[id];
                let pg = if p == 0xFF { 0 } else { self.cur[p as usize] };
                let g = self.cnt[id];
                self.cnt[id] += 1;
                self.cur[id] = g;
                let ix = (self.cbase[id] + pg) as usize;
                if self.ccount[ix] == 0 {
                    self.cfirst[ix] = g;
                }
                self.ccount[ix] += 1;
            } else {
                let bi = self.binfo[id];
                let g = if bi.depth == 0 { 0 } else { self.cur[bi.chain[bi.depth as usize - 1] as usize] };
                self.bval[(self.bbase[id] + g) as usize] = [lo, hi];
            }
        }
        Ok(())
    }

    /// Iteration range `(first, count)` of repetition level `k` of binding `x` under global iteration `g` of
    /// level `k - 1` (`g` ignored for `k == 0`).
    #[inline]
    fn range(&self, x: u32, k: u32, g: u32) -> (u32, u32) {
        let r = self.binfo[x as usize].chain[k as usize] as usize;
        let ix = (self.cbase[r] + if k == 0 { 0 } else { g }) as usize;
        (self.cfirst[ix], self.ccount[ix])
    }

    /// The captured token range of `x` at transcriber indices `idx`.
    #[inline]
    pub fn lookup(&self, _prog: &Program, x: u32, idx: &[u32]) -> Result<[u32; 2], LookupErr> {
        let bi = &self.binfo[x as usize];
        let m = bi.depth;
        if m == 0 {
            return Ok(self.bval[self.bbase[x as usize] as usize]);
        }
        if m == 1 {
            let Some(&i0) = idx.first() else {
                return Err(LookupErr::NotRepeating);
            };
            let ix = self.cbase[bi.chain[0] as usize] as usize;
            if i0 >= self.ccount[ix] {
                return Err(LookupErr::Index);
            }
            let g = self.cfirst[ix] + i0;
            return Ok(self.bval[(self.bbase[x as usize] as usize) + g as usize]);
        }
        let mut g = 0;
        for k in 0..m {
            if k as usize >= idx.len() {
                return Err(LookupErr::NotRepeating);
            }
            let (first, count) = self.range(x, k, g);
            if idx[k as usize] >= count {
                return Err(LookupErr::Index);
            }
            g = first + idx[k as usize];
        }
        Ok(self.bval[(self.bbase[x as usize] as usize) + g as usize])
    }

    /// Number of iterations binding `x` imposes on a repetition at depth `idx.len()`, or `None` when it is not
    /// repeating at that depth.
    #[inline]
    pub fn iter_count(&self, _prog: &Program, x: u32, idx: &[u32]) -> Result<Option<u32>, LookupErr> {
        let bi = &self.binfo[x as usize];
        let m = bi.depth;
        let t = idx.len() as u32;
        if t >= m {
            return Ok(None);
        }
        if t == 0 {
            let ix = self.cbase[bi.chain[0] as usize] as usize;
            return Ok(Some(self.ccount[ix]));
        }
        let mut g = 0;
        for k in 0..t {
            let (first, count) = self.range(x, k, g);
            if idx[k as usize] >= count {
                return Err(LookupErr::Index);
            }
            g = first + idx[k as usize];
        }
        Ok(Some(self.range(x, t, g).1))
    }

    /// `${count(x, depth)}` at transcriber indices `idx`: the number of repetitions of `x` at the level `depth`
    /// levels above its innermost one, summed over the levels between the current position and that one (rustc's
    /// `count_repetitions`: `${count(x)}` is every innermost repetition below the current position).
    pub fn count(&self, _prog: &Program, x: u32, depth: u32, idx: &[u32]) -> Result<u32, LookupErr> {
        let m = self.binfo[x as usize].depth;
        let lvl = (idx.len() as u32).min(m);
        if lvl >= m {
            return Err(LookupErr::NotRepeating);
        }
        let mut g = 0;
        for k in 0..lvl {
            let (first, count) = self.range(x, k, g);
            if idx[k as usize] >= count {
                return Err(LookupErr::Index);
            }
            g = first + idx[k as usize];
        }
        if lvl + depth >= m {
            return Err(LookupErr::Index);
        }
        // rustc's `count_repetitions`: depth 0 counts the innermost repetitions of `$x` (summed over the ones
        // around them), each depth one level further out; `count_below` descends that many levels first.
        Ok(self.count_below(x, lvl, g, m - lvl - 1 - depth))
    }

    fn count_below(&self, x: u32, lvl: u32, g: u32, depth: u32) -> u32 {
        let (first, count) = self.range(x, lvl, g);
        if depth == 0 {
            return count;
        }
        (first..first + count).map(|j| self.count_below(x, lvl + 1, j, depth - 1)).sum()
    }
}
