//! The shards' shared work (`shards.rs`): every shard runs on a thread of its own until no work is left anywhere.
//!
//! An instance is claimed by the first shard to need it: the claims are a set shared by all shards, keyed by canonical
//! form (`canon.rs`), each with its index (`Claims`). The claiming shard queues it on its own deque; every other shard
//! that needs it only declares it (the merge sends its references to the copy that was lowered, by claim index). A shard
//! takes its own claims last first (the instance it asked for last is the one whose caller it lowered last: warm), then
//! the next run of consecutive roots from a queue all shards share (in root order; long runs first, so related roots
//! stay together, then shorter ones, so the shards end together); with none left it takes another
//! shard's oldest claim (the instance's key read back from its canonical form). Nothing waits for anything else to
//! finish: a shard that finds no work anywhere sleeps until some is queued, and the work is done when no shard is
//! working and nothing is queued.
//!
//! Termination: `work` counts tokens, one per queued item and one per shard at work. A shard queues items while it
//! holds its token, takes an item's token when it takes the item, and gives its own token back when it finds no work;
//! the one that brings `work` to zero ends it.

use super::*;
use crate::canon::{canon_key_into, decanon};
use std::sync::atomic::AtomicU32;

/// The shortest run of the shared root queue: small enough to even out the end,
/// large enough that consecutive roots (which share types) stay together.
const ROOT_BLOCK: usize = 8;
/// Leading window from the back of `opts.roots` (where user & Cargo dependency crates live, often containing large
/// generated/state-machine bodies) distributed in smaller runs first so giant user/dep functions never straggle at the
/// tail of shard lowering.
const USER_TAIL_WINDOW: usize = 8192;
const USER_TAIL_MAX_RUN: usize = 32;

/// Stripes of the claims' table, each with a lock of its own: with one lock for all of it the sixteen shards waited on
/// each other (about a fifth of lowering's CPU went to the lock's waits in the kernel).
const STRIPES: usize = 128;

/// Entries sharing one 64-bit canonical-form hash inside a stripe (collisions are negligible, so `One` is the common
/// case and avoids allocating an `Arc<[u32]>` on lookup hits).
enum Bucket {
    One(Arc<[u32]>, u32),
    Many(Vec<(Arc<[u32]>, u32)>),
}

/// One stripe, on a cache line pair of its own.
#[repr(align(128))]
#[derive(Default)]
struct Stripe(Mutex<FxMap<u64, Bucket>>);

/// The instances claimed: each canonical form's claim index (in the stripe its hash selects), and each claim's form by
/// index (`Slots`).
pub(super) struct Claims {
    stripes: Box<[Stripe]>,
    next: AtomicU32,
    forms: Slots,
}

impl Claims {
    fn new() -> Claims {
        Claims {
            stripes: (0..STRIPES).map(|_| Stripe::default()).collect(),
            next: AtomicU32::new(0),
            forms: Slots::default(),
        }
    }

    fn claim_slice(&self, hash: u64, words: &[u32]) -> (u32, Option<Arc<[u32]>>) {
        let (g, arc) = {
            let mut t = self.stripes[hash as usize % STRIPES].0.lock().unwrap();
            match t.entry(hash) {
                std::collections::hash_map::Entry::Occupied(mut o) => match o.get_mut() {
                    Bucket::One(w, prev_g) => {
                        if w.as_ref() == words {
                            return (*prev_g, None);
                        }
                        let (prev, prev_g) = (w.clone(), *prev_g);
                        let g = self.next.fetch_add(1, Ordering::Relaxed);
                        let arc: Arc<[u32]> = Arc::from(words);
                        *o.get_mut() = Bucket::Many(vec![(prev, prev_g), (arc.clone(), g)]);
                        (g, arc)
                    }
                    Bucket::Many(v) => {
                        if let Some(&(_, g)) = v.iter().find(|(w, _)| w.as_ref() == words) {
                            return (g, None);
                        }
                        let g = self.next.fetch_add(1, Ordering::Relaxed);
                        let arc: Arc<[u32]> = Arc::from(words);
                        v.push((arc.clone(), g));
                        (g, arc)
                    }
                },
                std::collections::hash_map::Entry::Vacant(v) => {
                    let g = self.next.fetch_add(1, Ordering::Relaxed);
                    let arc: Arc<[u32]> = Arc::from(words);
                    v.insert(Bucket::One(arc.clone(), g));
                    (g, arc)
                }
            }
        };
        self.forms.set(g, arc.clone());
        (g, Some(arc))
    }

    /// How many claims were made (all of their forms are set once no shard works).
    pub(super) fn len(&self) -> usize {
        self.next.load(Ordering::Acquire) as usize
    }
}

/// The claims' forms by index, append-only: segment `k` holds `SLOTS << k` of them, made when first reached; a slot is
/// set once, by the shard that made the claim, and read by index (`forms_from`).
#[derive(Default)]
struct Slots {
    segs: [std::sync::OnceLock<Box<[std::sync::OnceLock<Arc<[u32]>>]>>; 24],
}

const SLOTS: usize = 4096;

impl Slots {
    /// The segment and the place in it of index `g`.
    fn at(g: u32) -> (usize, usize) {
        let x = g as usize / SLOTS + 1;
        let k = (usize::BITS - 1 - x.leading_zeros()) as usize;
        (k, g as usize - ((1 << k) - 1) * SLOTS)
    }

    fn set(&self, g: u32, form: Arc<[u32]>) {
        let (k, i) = Slots::at(g);
        let seg = self.segs[k].get_or_init(|| (0..SLOTS << k).map(|_| std::sync::OnceLock::new()).collect());
        let _ = seg[i].set(form);
    }

    fn get(&self, g: u32) -> Option<&Arc<[u32]>> {
        let (k, i) = Slots::at(g);
        self.segs.get(k)?.get()?.get(i)?.get()
    }
}

/// A shard's claims not yet taken: claim index and canonical form of each, oldest first.
type Claimed = VecDeque<(u32, Arc<[u32]>)>;

/// Cache-line-padded per-shard work deque with an atomic length hint so thieves skip empty deques lock-free.
#[repr(align(128))]
struct ShardQueue {
    mu: Mutex<Claimed>,
    len: AtomicUsize,
}

impl ShardQueue {
    fn new() -> Self {
        Self { mu: Mutex::new(VecDeque::new()), len: AtomicUsize::new(0) }
    }
}

/// The shared work: the roots (in blocks, the next one to take), per shard its claims not yet taken; the claims;
/// tokens of work left, items queued, and the idle shards' wait.
pub(super) struct Pool {
    n_roots: usize,
    next_root: AtomicUsize,
    insts: Vec<ShardQueue>,
    pub(super) claims: Claims,
    work: AtomicUsize,
    queued: AtomicUsize,
    done: AtomicBool,
    waiting: AtomicUsize,
    gate: Mutex<()>,
    cv: Condvar,
}

/// A queued item: a block of roots (indices `lo..hi`), or a claimed instance (claim index, canonical form).
enum Item {
    Roots(u32, u32),
    Inst(u32, Arc<[u32]>),
}

impl Pool {
    /// The work of `n` shards: `n_roots` roots (one queued item until the last run is taken).
    pub(super) fn new(n: usize, n_roots: usize) -> Pool {
        let roots = (n_roots > 0) as usize;
        Pool {
            n_roots,
            next_root: AtomicUsize::new(0),
            insts: (0..n).map(|_| ShardQueue::new()).collect(),
            claims: Claims::new(),
            work: AtomicUsize::new(n + roots),
            queued: AtomicUsize::new(roots),
            done: AtomicBool::new(false),
            waiting: AtomicUsize::new(0),
            gate: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    /// The canonical forms of the claims from index `from` on, up to the first not yet set.
    pub(super) fn forms_from(&self, from: usize) -> Vec<Arc<[u32]>> {
        (from as u32..).map_while(|g| self.claims.forms.get(g).cloned()).collect()
    }

    /// Ends the work (no work is left, or a shard failed): the others stop when they next look for work.
    pub(super) fn abort(&self) {
        self.done.store(true, Ordering::Release);
        let _g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    /// Counts `k` items about to be queued (before anyone can take them).
    fn add(&self, k: usize) {
        self.work.fetch_add(k, Ordering::AcqRel);
        self.queued.fetch_add(k, Ordering::AcqRel);
    }

    fn wake_n(&self, k: usize) {
        if k > 0 && self.waiting.load(Ordering::Acquire) > 0 {
            let _g = self.gate.lock().unwrap();
            if k == 1 {
                self.cv.notify_one();
            } else {
                self.cv.notify_all();
            }
        }
    }

    fn took(&self) {
        self.queued.fetch_sub(1, Ordering::AcqRel);
        self.work.fetch_sub(1, Ordering::AcqRel);
    }

    /// The shard's own next item: its last claim, else the next run of roots.
    fn own(&self, me: usize) -> Option<Item> {
        if self.insts[me].len.load(Ordering::Acquire) > 0 {
            let mut d = self.insts[me].mu.lock().unwrap();
            let got = d.pop_back();
            self.insts[me].len.store(d.len(), Ordering::Release);
            drop(d);
            if let Some((g, f)) = got {
                self.took();
                return Some(Item::Inst(g, f));
            }
        }
        self.next_roots()
    }

    /// The next run of the shared root queue, claimed from the back (`n_roots` down to `0`) so heavy user/Cargo crates
    /// at the high end of `opts.roots` start first in small runs (`<= 32`) while smaller `std` roots fill the guided
    /// tail (eliminating tail straggling with zero setup cost; `Ident::Root(i)` preserves exact deterministic order).
    fn next_roots(&self) -> Option<Item> {
        let share = 2 * self.insts.len();
        let mut taken = self.next_root.load(Ordering::Relaxed);
        loop {
            if taken >= self.n_roots {
                return None;
            }
            let rem = self.n_roots - taken;
            let run = if taken < USER_TAIL_WINDOW {
                (rem / (2 * share)).clamp(ROOT_BLOCK, USER_TAIL_MAX_RUN)
            } else {
                (rem / share).max(ROOT_BLOCK)
            };
            let next_taken = (taken + run).min(self.n_roots);
            match self.next_root.compare_exchange_weak(taken, next_taken, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => {
                    if next_taken == self.n_roots {
                        self.took();
                    }
                    let lo = self.n_roots - next_taken;
                    let hi = self.n_roots - taken;
                    return Some(Item::Roots(lo as u32, hi as u32));
                }
                Err(x) => taken = x,
            }
        }
    }

    /// Another shard's oldest claim (the shards after `me` first). Under reachability-driven lowering (`n_roots == 0`),
    /// steals up to `min(len / 2, 4)` extra items onto `me`'s own deque so parallel work fans out in a binary tree
    /// (`1 -> 2 -> 4 -> 8 -> 16`) instead of all idle shards contending on one shard's mutex.
    fn steal(&self, me: usize) -> Option<Item> {
        if self.queued.load(Ordering::Acquire) == 0 {
            return None;
        }
        let n = self.insts.len();
        for k in 1..n {
            let j = (me + k) % n;
            if self.insts[j].len.load(Ordering::Acquire) == 0 {
                continue;
            }
            let (first, mut extra, n_extra) = {
                let mut dj = self.insts[j].mu.lock().unwrap();
                let Some(first) = dj.pop_front() else {
                    self.insts[j].len.store(0, Ordering::Release);
                    continue;
                };
                let mut extra: [Option<(u32, Arc<[u32]>)>; 4] = [None, None, None, None];
                let mut n_extra = 0usize;
                if self.n_roots == 0 && dj.len() >= 3 {
                    let take = (dj.len() / 2).min(4);
                    for slot in extra.iter_mut().take(take) {
                        *slot = dj.pop_front();
                        if slot.is_some() {
                            n_extra += 1;
                        }
                    }
                }
                self.insts[j].len.store(dj.len(), Ordering::Release);
                (first, extra, n_extra)
            };
            self.took();
            if n_extra > 0 {
                let mut dm = self.insts[me].mu.lock().unwrap();
                for slot in extra.iter_mut().take(n_extra) {
                    if let Some(it) = slot.take() {
                        dm.push_back(it);
                    }
                }
                self.insts[me].len.store(dm.len(), Ordering::Release);
                drop(dm);
                self.wake_n(n_extra);
            }
            return Some(Item::Inst(first.0, first.1));
        }
        None
    }

    /// Gives the shard's token back and waits for an item to take (`None`: no work is left anywhere, or the work was
    /// ended).
    fn idle(&self, me: usize) -> Option<Item> {
        loop {
            if self.work.fetch_sub(1, Ordering::AcqRel) == 1 {
                self.abort();
                return None;
            }
            loop {
                if self.done.load(Ordering::Acquire) {
                    return None;
                }
                if self.queued.load(Ordering::Acquire) > 0 {
                    break;
                }
                let g = self.gate.lock().unwrap();
                self.waiting.fetch_add(1, Ordering::AcqRel);
                if self.queued.load(Ordering::Acquire) == 0 && !self.done.load(Ordering::Acquire) {
                    // (A bound on the wait, in case a wake-up is missed.)
                    let _ = self.cv.wait_timeout(g, std::time::Duration::from_millis(1)).unwrap();
                }
                self.waiting.fetch_sub(1, Ordering::AcqRel);
            }
            self.work.fetch_add(1, Ordering::AcqRel);
            if let Some(it) = self.next_roots().or_else(|| self.steal(me)) {
                return Some(it);
            }
        }
    }
}

impl<'a> Shard<'a> {
    /// Lowers what is queued, claims what it needs and takes items until no work is left anywhere.
    pub(super) fn claim_work(&mut self, pool: &Pool, me: usize, opts: &Opts, fault: &Fault) -> R<()> {
        // The keys of this shard's own claims not yet taken, by claim index, plus reusable canonicalization/claim buffers.
        let mut own: FxMap<u32, Key> = FxMap::default();
        let mut canon_buf: Vec<u32> = Vec::with_capacity(32);
        let mut canon_again: FxMap<u32, u32> = FxMap::default();
        let mut asks_buf: Vec<(FuncId, Key)> = Vec::new();
        let mut new_buf: Vec<(u32, Key, Arc<[u32]>)> = Vec::new();
        let (mut ops, mut bls) = (self.m.n_ops, self.m.n_blocks);
        // The time lowering is the time here less the waits for work (`idle`), so the clock is read only around those:
        // reading it around every item cost about 2% of lowering's CPU.
        let t0 = Instant::now();
        let mut waited = 0.0;
        loop {
            self.claim_lower(pool, me, &mut own, &mut canon_buf, &mut canon_again, &mut asks_buf, &mut new_buf, opts)?;
            fault.ops.fetch_add(self.m.n_ops - ops, Ordering::AcqRel);
            fault.blocks.fetch_add(self.m.n_blocks - bls, Ordering::AcqRel);
            (ops, bls) = (self.m.n_ops, self.m.n_blocks);
            if self.dr.qi < self.cx.queue.len() {
                continue;
            }
            // (`CONCORDE_CHAOS`: now and then another shard's work first, after a pause: timings rare under load.)
            concorde_cpu::chaos::pause();
            let first = if concorde_cpu::chaos::coin(4) { pool.steal(me) } else { None };
            let it = match first.or_else(|| pool.own(me)).or_else(|| pool.steal(me)) {
                Some(it) => it,
                None => {
                    let t = Instant::now();
                    let it = pool.idle(me);
                    waited += t.elapsed().as_secs_f64() * 1e3;
                    match it {
                        Some(it) => it,
                        None => break,
                    }
                }
            };
            match it {
                Item::Roots(lo, hi) => {
                    self.counts[2] += 1;
                    self.queue_roots(&opts.roots, lo..hi)?;
                }
                Item::Inst(g, form) => match own.remove(&g) {
                    Some(key) => self.cx.queue.push(key),
                    None => {
                        self.counts[1] += 1;
                        let key = decanon(&mut self.cx.lc.tcx.solver.tcx, &form)
                            .ok_or("lowering: a claimed instance's canonical form does not read back")?;
                        let id = match self.cx.fids.get(&key) {
                            Some(&id) => id,
                            None => {
                                if self.m.n_funcs >= self.m.func_first_op.len() {
                                    return Err(format!(
                                        "lowering shard {}: function capacity ({}) exceeded while stealing instance",
                                        self.index,
                                        self.m.func_first_op.len()
                                    ));
                                }
                                let id = self.m.declare_func();
                                self.cx.fids.insert(key.clone(), id);
                                id
                            }
                        };
                        self.of.insert(id.0, g);
                        self.cx.queue.push(key);
                    }
                },
            }
        }
        self.ms += t0.elapsed().as_secs_f64() * 1e3 - waited;
        Ok(())
    }

    /// Lowers the local queue; claims the instances it asked for that no shard has claimed yet (queued on its deque) and
    /// lowers those without a canonical form at once.
    #[allow(clippy::too_many_arguments)]
    fn claim_lower(
        &mut self,
        pool: &Pool,
        me: usize,
        own: &mut FxMap<u32, Key>,
        buf: &mut Vec<u32>,
        again: &mut FxMap<u32, u32>,
        asks: &mut Vec<(FuncId, Key)>,
        new: &mut Vec<(u32, Key, Arc<[u32]>)>,
        opts: &Opts,
    ) -> R<()> {
        loop {
            self.dr.run(&mut self.cx, &mut self.m, opts, &mut self.st)?;
            asks.clear();
            if let Some(def) = self.cx.deferred.as_mut() {
                std::mem::swap(def, asks);
            }
            if asks.is_empty() {
                return Ok(());
            }
            let mut local = false;
            new.clear();
            for (fid, key) in asks.drain(..) {
                if canon_key_into(&self.cx.lc.tcx.solver.tcx, self.prefix, &key, buf, again) {
                    let hash = form_hash(buf);
                    let (g, made) = pool.claims.claim_slice(hash, buf);
                    if let Some(words) = made {
                        new.push((g, key, words));
                    }
                    self.of.insert(fid.0, g);
                } else {
                    self.cx.queue.push(key);
                    local = true;
                }
            }
            if !new.is_empty() {
                self.counts[0] += new.len();
                // Keep the last newly claimed callee warm on this shard's local queue (zero mutex lock, zero atomic
                // `add`/`took`, zero `own` churn on single-callee chains!) and publish the remaining `k` items for
                // other shards to steal.
                if !local && !concorde_cpu::chaos::on()
                    && let Some((_, keep_key, _)) = new.pop()
                {
                    self.cx.queue.push(keep_key);
                }
                if !new.is_empty() {
                    let k = new.len();
                    pool.add(k);
                    let mut d = pool.insts[me].mu.lock().unwrap();
                    for (g, key, form) in new.drain(..) {
                        own.insert(g, key);
                        d.push_back((g, form));
                    }
                    pool.insts[me].len.store(d.len(), Ordering::Release);
                    drop(d);
                    pool.wake_n(k);
                }
            }
            if !local {
                return Ok(());
            }
        }
    }
}
