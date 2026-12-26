//! Interprocedural register allocation: which registers a call really overwrites.
//!
//! The ABI lets a callee overwrite every caller-saved register, so a value that lives across a call needs a callee-saved
//! register or a stack slot. Small callees overwrite a few. The backend therefore compiles those before their callers
//! ([`Order`]) and records what each one's code overwrites ([`Clobbers::publish`]); the allocator of a caller asks
//! [`Clobbers::of_call`] and may keep a value in a caller-saved register the callee leaves alone.
//!
//! # What an allocator does
//!
//! - For each value, collect the union of `of_call(caller, callee)` over the calls it lives across; it may take any
//!   register outside that union. Indirect calls, imports and TLS lookups overwrite [`RegSet::ALL`].
//! - A value live into a landing pad of a call sees [`RegSet::ALL`] for that call, whatever the callee: the unwinder
//!   restores the callee-saved registers and no others.
//! - After the last pass over the machine code: publish every register written, scratch registers and what the calls and
//!   tail calls overwrite included, in the blocks from which the function can still return (landing-pad edges count as
//!   edges). No caller sees the registers after a block that only leads to a panic. Callee-saved registers the function
//!   saves and restores are left out. One that publishes nothing (compiled from stencils, say) overwrites everything.
//!
//! # Which callees are worth waiting for
//!
//! A function that makes an indirect call or calls an import on a way to its return overwrites everything, and so does one
//! that calls such a function there, or itself: known without compiling it. The others are *clear*. A caller waits for
//! its clear callees only, so chains of waiting functions stay short and the backend stays parallel.
//!
//! What `of_call` answers follows from the call graph alone, never from which thread was faster: a function the caller
//! does not wait for reads as [`RegSet::ALL`], finished or not. So builds stay deterministic.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use concorde_cpu::{Pool, spin_or_yield};

use crate::DisjointMut;
use crate::ir::{Block, CallTarget, Inst, SsaFn, Terminator};

/// Machine registers by number: bit `r` of `gpr` is `x{r}` (x86-64: the hardware number), of `fpr` is `v{r}` / `xmm{r}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegSet {
    pub gpr: u32,
    pub fpr: u32,
}

impl RegSet {
    pub const NONE: RegSet = RegSet { gpr: 0, fpr: 0 };
    /// Every register. An allocator takes its callee-saved ones out itself, since each target's ABI names its own.
    pub const ALL: RegSet = RegSet { gpr: u32::MAX, fpr: u32::MAX };

    #[inline]
    pub fn union(self, o: RegSet) -> RegSet {
        RegSet { gpr: self.gpr | o.gpr, fpr: self.fpr | o.fpr }
    }

    fn pack(self) -> u64 {
        u64::from(self.gpr) | u64::from(self.fpr) << 32
    }

    fn unpack(v: u64) -> RegSet {
        RegSet { gpr: v as u32, fpr: (v >> 32) as u32 }
    }
}

/// The level of a function that is not clear.
const OPAQUE: u32 = u32::MAX;

/// The direct calls of a function, aliases resolved, each callee once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Calls {
    /// All of them.
    pub all: Vec<u32>,
    /// Those from which the function can still return.
    pub returning: Vec<u32>,
    /// It makes a call it can return from whose callee is not known, or has no body here.
    pub unknown: bool,
}

impl Calls {
    /// The calls of `f`; `canon[g]` is the function whose code runs when `g` is called.
    pub fn of(f: &SsaFn, canon: &[u32]) -> Calls {
        let mut out = Calls::default();
        let can_ret = can_return(f);
        for (b, &returns) in f.blocks.iter().zip(&can_ret) {
            let mut extra_unknown = false;
            {
                let mut call = |t: &CallTarget| match t {
                    CallTarget::Direct(g) if (*g as usize) < canon.len() => {
                        out.all.push(canon[*g as usize]);
                        if returns {
                            out.returning.push(canon[*g as usize]);
                        }
                    }
                    _ => out.unknown |= returns,
                };
                for i in &b.insts {
                    match i {
                        Inst::Call(c) => {
                            call(&c.target);
                            if returns && c.lpad.is_some_and(|lp| can_ret.get(lp.index()).copied().unwrap_or(true)) {
                                extra_unknown = true;
                            }
                        }
                        Inst::GlobalAddr { kind: crate::ir::GlobalKind::Tls(_), .. } => extra_unknown |= returns,
                        _ => {}
                    }
                }
                if let Terminator::TailCall { target, .. } = &b.term {
                    call(target);
                }
            }
            out.unknown |= extra_unknown;
        }
        for v in [&mut out.all, &mut out.returning] {
            v.sort_unstable();
            v.dedup();
        }
        out
    }
}

/// The blocks from which `f` can still return to its caller, over landing-pad edges too.
fn can_return(f: &SsaFn) -> Vec<bool> {
    let ends = |b: &Block| matches!(b.term, Terminator::Ret(_) | Terminator::TailCall { .. });
    let mut yes: Vec<bool> = f.blocks.iter().map(ends).collect();
    if yes.iter().all(|&y| y) {
        return yes;
    }
    let preds = f.preds();
    let mut todo: Vec<usize> = (0..yes.len()).filter(|&b| yes[b]).collect();
    while let Some(b) = todo.pop() {
        for p in &preds[b] {
            if !std::mem::replace(&mut yes[p.index()], true) {
                todo.push(p.index());
            }
        }
    }
    yes
}

/// The order functions compile in: each after its clear callees.
pub struct Order {
    /// Of a clear function: one more than the highest level it calls on a way to its return. [`OPAQUE`]: not clear. A
    /// function waits for the callees on a lower level than its own, so no two ever wait for each other.
    level: Vec<u32>,
    /// `callers[first[f]..first[f + 1]]`: the functions waiting for `f`.
    callers: Vec<u32>,
    first: Vec<u32>,
    /// Optional LPT (Longest-Processing-Time-first) priority weight per function (`blocks + insts`, boosted by
    /// heaviest waiting callers) so parallel workers claim giant functions first and eliminate long-tail stalls!
    weight: Vec<u32>,
}

/// The lists `row(0..n)` turned around: `out[first[c]..first[c + 1]]` are the rows that hold `c`.
fn transpose<I: Iterator<Item = u32>>(n: usize, row: impl Fn(usize) -> I) -> (Vec<u32>, Vec<u32>) {
    let mut first = vec![0u32; n + 1];
    (0..n).flat_map(&row).for_each(|c| first[c as usize + 1] += 1);
    (0..n).for_each(|f| first[f + 1] += first[f]);
    let mut at = first.clone();
    let mut out = vec![0u32; first[n] as usize];
    for f in 0..n {
        for c in row(f) {
            out[at[c as usize] as usize] = f as u32;
            at[c as usize] += 1;
        }
    }
    (out, first)
}

impl Order {
    /// The order for a whole program (`canon` as in [`Calls::of`]), weighted largest-first (FTLC #3 LPT).
    pub fn of_program(pool: &Pool, fns: &[Option<SsaFn>], canon: &[u32]) -> Order {
        let mut calls = vec![Calls { unknown: true, ..Calls::default() }; fns.len()];
        let mut weight = vec![0u32; fns.len()];
        let raw_c = DisjointMut::new(&mut calls);
        let raw_w = DisjointMut::new(&mut weight);
        pool.for_each_claimed(fns.len(), 64, |f| {
            if let Some(body) = &fns[f] {
                let w: u32 = body
                    .blocks
                    .iter()
                    .map(|b| (b.insts.len() as u32).saturating_add(1))
                    .fold(0u32, u32::saturating_add);
                // SAFETY: each index is claimed by one thread.
                unsafe {
                    *raw_c.get_mut(f) = Calls::of(body, canon);
                    *raw_w.get_mut(f) = w;
                }
            }
        });
        let mut order = Order::new(&calls);
        // Propagate heaviest waiting caller weight downward one hop so callees blocking giant callers launch early!
        for f in 0..fns.len() {
            let (a, b) = (order.first[f] as usize, order.first[f + 1] as usize);
            let mut max_caller = 0u32;
            for &c in &order.callers[a..b] {
                let cw = weight[c as usize];
                if cw > max_caller {
                    max_caller = cw;
                }
            }
            if max_caller > 0 {
                weight[f] = weight[f].saturating_add(max_caller);
            }
        }
        order.weight = weight;
        order
    }

    pub fn new(calls: &[Calls]) -> Order {
        let n = calls.len();
        let (callers, first) = transpose(n, |f| calls[f].returning.iter().copied());
        // A function gets its level once all it calls on a way to its return have one. Those above an unknown call and
        // those in a cycle never do.
        let mut level = vec![OPAQUE; n];
        let mut left: Vec<u32> = calls.iter().map(|c| c.returning.len() as u32 + u32::from(c.unknown)).collect();
        let mut todo: Vec<usize> = (0..n).filter(|&f| left[f] == 0).collect();
        while let Some(f) = todo.pop() {
            level[f] = calls[f].returning.iter().map(|&c| level[c as usize] + 1).max().unwrap_or(0);
            for &c in &callers[first[f] as usize..first[f + 1] as usize] {
                left[c as usize] -= 1;
                if left[c as usize] == 0 {
                    todo.push(c as usize);
                }
            }
        }
        let of = level.as_slice();
        let (callers, first) = transpose(n, |f| calls[f].all.iter().copied().filter(move |&c| of[c as usize] < of[f]));
        Order { level, callers, first, weight: Vec::new() }
    }

    /// Runs `f` once for every function on `pool`, each after the callees it waits for (largest-first among ready fns).
    pub fn run(&self, pool: &Pool, f: impl Fn(u32) + Sync) {
        let n = self.level.len();
        let mut wait = vec![0u32; n];
        self.callers.iter().for_each(|&c| wait[c as usize] += 1);
        let wait: Vec<AtomicU32> = wait.into_iter().map(AtomicU32::new).collect();
        // The functions in the order they became ready, plus one (0: not known yet). Every function gets there once, so
        // a thread takes the next place and waits until it is filled: some other thread is running what fills it.
        let mut ready_init = vec![0u32; n];
        let mut init_filled = 0usize;
        for g in 0..n as u32 {
            if wait[g as usize].load(Ordering::Relaxed) == 0 {
                ready_init[init_filled] = g + 1;
                init_filled += 1;
            }
        }
        // FTLC #3 Largest-First (LPT): start the largest ready functions first so parallel workers never stall on a
        // late giant function at the end of Stage 5!
        if !self.weight.is_empty() && init_filled > 1 {
            let weights = &self.weight;
            ready_init[..init_filled].sort_unstable_by(|&a, &b| {
                weights[(b - 1) as usize].cmp(&weights[(a - 1) as usize]).then_with(|| a.cmp(&b))
            });
        }
        let ready: Vec<AtomicU32> = ready_init.into_iter().map(AtomicU32::new).collect();
        let (taken, filled) = (AtomicUsize::new(0), AtomicUsize::new(init_filled));
        let push = |g: u32| ready[filled.fetch_add(1, Ordering::Relaxed)].store(g + 1, Ordering::Release);
        pool.run_claimed(&|_| {
            while let Some(place) = ready.get(taken.fetch_add(1, Ordering::Relaxed)) {
                let mut spins = 0;
                let g = loop {
                    match place.load(Ordering::Acquire) {
                        0 if pool.abort_flag().load(Ordering::Relaxed) => return,
                        0 => spin_or_yield(&mut spins),
                        g => break g - 1,
                    }
                };
                f(g);
                let (a, b) = (self.first[g as usize] as usize, self.first[g as usize + 1] as usize);
                for &c in &self.callers[a..b] {
                    if wait[c as usize].fetch_sub(1, Ordering::AcqRel) == 1 {
                        push(c);
                    }
                }
            }
        });
    }
}

/// What each compiled function overwrites.
pub struct Clobbers {
    set: Vec<AtomicU64>,
    level: Vec<u32>,
    /// The function whose code runs when this one is called.
    canon: Vec<u32>,
}

impl Clobbers {
    pub fn new(order: &Order, canon: Vec<u32>) -> Clobbers {
        let set = order.level.iter().map(|_| AtomicU64::new(RegSet::ALL.pack())).collect();
        Clobbers { set, level: order.level.clone(), canon }
    }

    /// The registers a direct call of `callee` in `caller` overwrites.
    pub fn of_call(&self, caller: u32, callee: u32) -> RegSet {
        let c = self.canon.get(callee as usize).copied().unwrap_or(callee) as usize;
        match (self.level.get(caller as usize), self.level.get(c)) {
            // The caller waited for it.
            (Some(&a), Some(&b)) if b < a => RegSet::unpack(self.set[c].load(Ordering::Acquire)),
            _ => RegSet::ALL,
        }
    }

    /// What callers of `f` may count on `f` overwriting (returns [`RegSet::ALL`] if `f` is opaque/uncompiled).
    pub fn of_own(&self, f: u32) -> RegSet {
        let i = f as usize;
        match self.level.get(i) {
            Some(&lv) if lv != OPAQUE => RegSet::unpack(self.set[i].load(Ordering::Acquire)),
            _ => RegSet::ALL,
        }
    }

    /// Records that a call of `f` overwrites `regs` and nothing else.
    pub fn publish(&self, f: u32, regs: RegSet) {
        if let Some(slot) = self.set.get(f as usize) {
            slot.store(regs.pack(), Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BlockId, CallInfo, Val};

    const A: RegSet = RegSet { gpr: 0b1011, fpr: 1 << 31 };

    fn calls(callees: &[&[u32]]) -> Vec<Calls> {
        callees.iter().map(|c| Calls { all: c.to_vec(), returning: c.to_vec(), unknown: false }).collect()
    }

    fn clobbers(calls: &[Calls]) -> Clobbers {
        Clobbers::new(&Order::new(calls), (0..calls.len() as u32).collect())
    }

    /// Runs the order and gives the time each function ran at.
    fn times(calls: &[Calls], threads: usize) -> Vec<usize> {
        let (pool, clock) = (Pool::new(threads), AtomicUsize::new(1));
        let done: Vec<AtomicUsize> = calls.iter().map(|_| AtomicUsize::new(0)).collect();
        Order::new(calls).run(&pool, |f| {
            let t = clock.fetch_add(1, Ordering::SeqCst);
            assert_eq!(done[f as usize].swap(t, Ordering::SeqCst), 0, "f{f} ran twice");
        });
        done.iter().map(|d| d.load(Ordering::SeqCst)).collect()
    }

    #[test]
    fn clear_callees_come_before_their_callers() {
        // 0 -> 1 -> 2, 0 -> 2, 3 alone, 4 <-> 5 with 5 -> 1, and a chain of 200 above 2.
        let mut c = calls(&[&[1, 2], &[2], &[], &[], &[5], &[1, 4]]);
        (6..206).for_each(|f| c.extend(calls(&[&[if f == 6 { 2 } else { f - 1 }]])));
        for threads in [1, 4] {
            let at = times(&c, threads);
            assert!(at.iter().all(|&t| t != 0), "every function runs");
            for (f, cs) in c.iter().enumerate() {
                for &g in cs.all.iter().filter(|&&g| !matches!((f, g), (4, 5) | (5, 4))) {
                    assert!(at[g as usize] < at[f], "f{g} is called by f{f}");
                }
            }
        }
    }

    #[test]
    fn a_caller_sees_what_its_clear_callee_published() {
        let c = clobbers(&calls(&[&[1], &[]]));
        assert_eq!(c.of_call(0, 1), RegSet::ALL, "nothing published yet");
        c.publish(1, A);
        assert_eq!(c.of_call(0, 1), A);
    }

    #[test]
    fn a_caller_that_is_not_clear_still_waits_for_clear_callees() {
        let mut k = calls(&[&[1], &[]]);
        k[0].unknown = true;
        let c = clobbers(&k);
        c.publish(1, A);
        assert_eq!(c.of_call(0, 1), A);
        let at = times(&k, 4);
        assert!(at[1] < at[0]);
    }

    #[test]
    fn cycles_and_unknown_calls_read_as_everything() {
        // 0 <-> 1, both call 2; 3 calls itself; 4 makes an unknown call and 5 calls 4; 6 is on 2's level.
        let mut k = calls(&[&[1, 2], &[0, 2], &[], &[3], &[], &[4], &[]]);
        k[4].unknown = true;
        let c = clobbers(&k);
        (0..7).for_each(|f| c.publish(f, RegSet::NONE));
        for (a, b) in [(0, 1), (1, 0), (3, 3), (5, 4), (6, 2), (2, 0)] {
            assert_eq!(c.of_call(a, b), RegSet::ALL, "f{b} called by f{a}");
        }
        assert_eq!(c.of_call(0, 2), RegSet::NONE);
    }

    #[test]
    fn calls_on_the_way_to_a_panic_never_make_a_circle_of_waiting() {
        // 0 returns through 1, which panics through 0.
        let k = [
            Calls { all: vec![1], returning: vec![1], unknown: false },
            Calls { all: vec![0], returning: vec![], unknown: false },
        ];
        let c = clobbers(&k);
        (0..2).for_each(|f| c.publish(f, A));
        assert_eq!((c.of_call(0, 1), c.of_call(1, 0)), (A, RegSet::ALL));
        let at = times(&k, 4);
        assert!(at[1] < at[0]);
    }

    /// Blocks given as calls (callee, landing pad) and a terminator.
    fn func(blocks: &[(&[(CallTarget, Option<u32>)], Terminator)]) -> SsaFn {
        let mut f = SsaFn::new(0, "f".into());
        f.blocks.clear();
        for (calls, term) in blocks {
            let call = |&(target, lpad): &(CallTarget, Option<u32>)| {
                let lpad = lpad.map(BlockId);
                Inst::Call(Box::new(CallInfo { target, args: vec![], rets: vec![], lpad, lpad_catch: true }))
            };
            let mut b = Block::empty();
            b.insts = calls.iter().map(call).collect();
            b.term = term.clone();
            f.blocks.push(b);
        }
        f
    }

    #[test]
    fn only_calls_that_can_return_count() {
        use CallTarget::{Direct, Ext};
        let br = Terminator::BrIf { cond: Val(0), then_bb: BlockId(1), else_bb: BlockId(2) };
        let ret = Terminator::Ret(vec![]);
        let canon = [0, 1, 2, 2];
        // A panic block that calls an import, and a callee through its alias.
        let panics: &[_] = &[(Direct(1), None), (Ext(0), None)];
        let f = func(&[(&[(Direct(3), None)], br.clone()), (&[], ret.clone()), (panics, Terminator::Trap)]);
        assert_eq!(Calls::of(&f, &canon), Calls { all: vec![1, 2], returning: vec![2], unknown: false });
        // The same panic caught in this function, which then returns.
        let f = func(&[(&[], br), (&[], ret), (&[(Ext(0), Some(1))], Terminator::Trap)]);
        assert!(Calls::of(&f, &canon).unknown);
        // Tail calls return.
        let f = func(&[(&[], Terminator::TailCall { target: Direct(1), args: vec![] })]);
        assert_eq!(Calls::of(&f, &canon).returning, [1]);
        let f = func(&[(&[], Terminator::TailCall { target: Ext(1), args: vec![] })]);
        assert!(Calls::of(&f, &canon).unknown);
    }

    #[test]
    fn an_alias_reads_as_the_function_that_runs() {
        let c = Clobbers::new(&Order::new(&calls(&[&[2], &[], &[]])), vec![0, 2, 2]);
        c.publish(2, A);
        assert_eq!(c.of_call(0, 1), A);
    }

    #[test]
    fn a_panic_ends_the_run() {
        let o = Order::new(&calls(&[&[1], &[]]));
        let pool = Pool::new(4);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| o.run(&pool, |f| assert_ne!(f, 1))));
        assert!(r.is_err());
    }

    #[test]
    fn unknown_functions_read_as_everything() {
        let c = clobbers(&calls(&[&[], &[]]));
        assert_eq!(c.of_call(0, 9), RegSet::ALL);
        assert_eq!(c.of_call(9, 0), RegSet::ALL);
    }
}
