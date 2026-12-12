//! The shards' shared work (`shards.rs`): every shard runs on a thread of its own until no work is left anywhere.
//!
//! An instance is claimed by the first shard to need it: the claims are a set shared by all shards, keyed by canonical
//! form (`canon.rs`), each with its index (`Claims`). The claiming shard queues it on its own deque; every other shard
//! that needs it only declares it (the merge sends its references to the copy that was lowered, by claim index). A shard
//! takes its own claims last first (the instance it asked for last is the one whose caller it lowered last: warm), then
//! its next root block; with none left it takes another shard's last root block, else another's oldest claim (the
//! instance's key read back from its canonical form). Nothing waits for anything else to finish: a shard that finds no
//! work anywhere sleeps until some is queued, and the work is done when no shard is working and nothing is queued.
//!
//! Termination: `work` counts tokens, one per queued item and one per shard at work. A shard queues items while it
//! holds its token, takes an item's token when it takes the item, and gives its own token back when it finds no work;
//! the one that brings `work` to zero ends it.

use super::*;
use crate::canon::{canon_key, decanon};

/// Roots per block the shards' roots are queued in (`CONCORDE_LOWER_CLAIM_BLOCK` overrides): small enough to even out
/// the end, large enough that consecutive roots (which share types) stay together.
const ROOT_BLOCK: usize = 16;

/// The instances claimed: each one's canonical form, by claim index (found by hash).
#[derive(Default)]
pub(super) struct Claims {
    pub forms: Vec<Vec<u32>>,
    by_hash: FxMap<u64, Vec<u32>>,
}

impl Claims {
    fn find(&self, hash: u64, form: &[u32]) -> Option<u32> {
        self.by_hash.get(&hash)?.iter().copied().find(|&g| self.forms[g as usize] == form)
    }
}

/// A shard's claims not yet taken: claim index and canonical form of each, oldest first.
type Claimed = VecDeque<(u32, Vec<u32>)>;

/// The shared work: per shard, its root blocks and its claims not yet taken; the claims; tokens of work left, items
/// queued, and the idle shards' wait.
pub(super) struct Pool {
    roots: Vec<Mutex<VecDeque<Vec<u32>>>>,
    insts: Vec<Mutex<Claimed>>,
    claims: Mutex<Claims>,
    work: AtomicUsize,
    queued: AtomicUsize,
    done: AtomicBool,
    waiting: AtomicUsize,
    gate: Mutex<()>,
    cv: Condvar,
}

/// A queued item: a block of roots (indices), or a claimed instance (claim index, canonical form).
enum Item {
    Roots(Vec<u32>),
    Inst(u32, Vec<u32>),
}

impl Pool {
    pub(super) fn new(n: usize) -> Pool {
        Pool {
            roots: (0..n).map(|_| Mutex::new(VecDeque::new())).collect(),
            insts: (0..n).map(|_| Mutex::new(VecDeque::new())).collect(),
            claims: Mutex::new(Claims::default()),
            work: AtomicUsize::new(n),
            queued: AtomicUsize::new(0),
            done: AtomicBool::new(false),
            waiting: AtomicUsize::new(0),
            gate: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    /// Copies of the canonical forms of the claims from index `from` on.
    pub(super) fn forms_from(&self, from: usize) -> Vec<Vec<u32>> {
        let c = self.claims.lock().unwrap();
        c.forms.get(from..).map_or(vec![], |f| f.to_vec())
    }

    /// Ends the work (no work is left, or a shard failed): the others stop when they next look for work.
    pub(super) fn abort(&self) {
        self.done.store(true, Ordering::Release);
        let _g = self.gate.lock().unwrap();
        self.cv.notify_all();
    }

    /// Counts `k` items about to be queued (before anyone can take them).
    fn add(&self, k: usize) {
        self.work.fetch_add(k, Ordering::AcqRel);
        self.queued.fetch_add(k, Ordering::AcqRel);
    }

    fn wake(&self) {
        if self.waiting.load(Ordering::Acquire) > 0 {
            let _g = self.gate.lock().unwrap();
            self.cv.notify_all();
        }
    }

    fn took(&self) {
        self.queued.fetch_sub(1, Ordering::AcqRel);
        self.work.fetch_sub(1, Ordering::AcqRel);
    }

    /// The shard's own next item: its last claim, else its next root block.
    fn own(&self, me: usize) -> Option<Item> {
        let it = self.insts[me].lock().unwrap().pop_back().map(|(g, f)| Item::Inst(g, f));
        let it = it.or_else(|| self.roots[me].lock().unwrap().pop_front().map(Item::Roots));
        if it.is_some() {
            self.took();
        }
        it
    }

    /// Another shard's item: its last root block, else its oldest claim (the shards after `me` first).
    fn steal(&self, me: usize) -> Option<Item> {
        if self.queued.load(Ordering::Acquire) == 0 {
            return None;
        }
        let n = self.roots.len();
        for k in 1..n {
            let j = (me + k) % n;
            if let Some(b) = self.roots[j].lock().unwrap().pop_back() {
                self.took();
                return Some(Item::Roots(b));
            }
        }
        for k in 1..n {
            let j = (me + k) % n;
            if let Some((g, f)) = self.insts[j].lock().unwrap().pop_front() {
                self.took();
                return Some(Item::Inst(g, f));
            }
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
            if let Some(it) = self.steal(me) {
                return Some(it);
            }
        }
    }
}

impl<'a> Shard<'a> {
    /// Queues the shard's roots in blocks, then lowers what is queued, claims what it needs and takes items until no
    /// work is left anywhere.
    pub(super) fn claim_work(&mut self, pool: &Pool, me: usize, opts: &Opts, fault: &Fault) -> R<()> {
        let block = std::env::var("CONCORDE_LOWER_CLAIM_BLOCK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(ROOT_BLOCK)
            .max(1);
        let held = std::mem::take(&mut self.held);
        let blocks: Vec<Vec<u32>> = held.chunks(block).map(|c| c.to_vec()).collect();
        pool.add(blocks.len());
        pool.roots[me].lock().unwrap().extend(blocks);
        pool.wake();
        // The keys of this shard's own claims not yet taken, by claim index.
        let mut own: FxMap<u32, Key> = FxMap::default();
        let (mut ops, mut bls) = (self.m.n_ops, self.m.n_blocks);
        loop {
            let t = Instant::now();
            self.claim_lower(pool, me, &mut own, opts)?;
            self.ms += t.elapsed().as_secs_f64() * 1e3;
            fault.ops.fetch_add(self.m.n_ops - ops, Ordering::AcqRel);
            fault.blocks.fetch_add(self.m.n_blocks - bls, Ordering::AcqRel);
            (ops, bls) = (self.m.n_ops, self.m.n_blocks);
            let (it, mine) = match pool.own(me) {
                Some(it) => (it, true),
                None => match pool.steal(me).or_else(|| pool.idle(me)) {
                    Some(it) => (it, false),
                    None => break,
                },
            };
            match it {
                Item::Roots(idx) => {
                    self.counts[2] += !mine as usize;
                    self.queue_roots(&opts.roots, &idx);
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
        Ok(())
    }

    /// Lowers the local queue; claims the instances it asked for that no shard has claimed yet (queued on its deque) and
    /// lowers those without a canonical form at once.
    fn claim_lower(&mut self, pool: &Pool, me: usize, own: &mut FxMap<u32, Key>, opts: &Opts) -> R<()> {
        loop {
            self.dr.run(&mut self.cx, &mut self.m, opts, &mut self.st)?;
            let asks = self.cx.deferred.as_mut().map(std::mem::take).unwrap_or_default();
            if asks.is_empty() {
                return Ok(());
            }
            let mut local = false;
            let mut forms = vec![];
            for (fid, key) in asks {
                match canon_key(&self.cx.lc.tcx.solver.tcx, self.prefix, &key) {
                    Some(form) => forms.push((fid.0, key, form_hash(&form), form)),
                    None => {
                        self.cx.queue.push(key);
                        local = true;
                    }
                }
            }
            let mut new = vec![];
            if !forms.is_empty() {
                let mut c = pool.claims.lock().unwrap();
                for (fid, key, h, form) in forms {
                    let g = match c.find(h, &form) {
                        Some(g) => g,
                        None => {
                            let g = c.forms.len() as u32;
                            c.forms.push(form.clone());
                            c.by_hash.entry(h).or_default().push(g);
                            new.push((g, key, form));
                            g
                        }
                    };
                    self.of.insert(fid, g);
                }
            }
            if !new.is_empty() {
                self.counts[0] += new.len();
                pool.add(new.len());
                let mut d = pool.insts[me].lock().unwrap();
                for (g, key, form) in new {
                    own.insert(g, key);
                    d.push_back((g, form));
                }
                drop(d);
                pool.wake();
            }
            if !local {
                return Ok(());
            }
        }
    }
}
