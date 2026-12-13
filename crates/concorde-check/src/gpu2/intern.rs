//! Bulk hash-consing (docs/GPU-FIRST.md, "Interning in bulk"): every type and list a whole build's bodies make,
//! interned at once into one table by levels of the term DAG, instead of term by term into a copy of the interner per
//! worker and then merged.
//!
//! The input is a stream of *requests*, one per term a body makes (a body asks for each distinct term once; bodies
//! repeat each other's terms). A request is a type entry `(kind, a, b)` or a list, whose words are plain values or
//! references to earlier requests of the same body (`wr`). A request's level is one more than its deepest reference,
//! so a level's requests depend only on earlier levels.
//!
//! Per level, one thread per request, three passes (the kernel's dispatches, `shaders/gpu2_intern.metal`):
//!
//! 1. *resolve*: each word becomes its key word: a plain value, a base id, or "new term `q`" (`q` the request that
//!    represents the term, below);
//! 2. *insert*: hash the key and probe an open-addressing table (linear probing, compare-and-swap into an empty
//!    slot); a slot holds a base id or a request. A request whose key equals the slot's takes part in the slot's
//!    `atomic_min`, so the slot's representative is the **first** request of the term, whatever order the threads ran
//!    in;
//! 3. *canon*: each request's canonical value is its slot's base id or representative.
//!
//! Then the representatives are numbered in request order (a scan): new type ids from the base's count, new list ids
//! from the base pool's end. Those are exactly the ids `Tcx::mk` / `Tcx::intern_list` give when the same stream is
//! interned one request after another into the base (`replay`): the test compares every id.

use concorde_ty::consts::CONST_TAG;
use concorde_ty::solve_cpu::Tcx;
use std::sync::Barrier;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::Relaxed};

/// What a request word is.
pub mod wr {
    pub const PLAIN: u8 = 0;
    /// A type: the id of the referenced request.
    pub const TY: u8 = 1;
    /// A list id (an `ARRAY`'s length const, an args list).
    pub const LIST: u8 = 2;
    /// A const argument: `CONST_TAG | list id`.
    pub const CONST: u8 = 3;
}

pub const KIND_TY: u8 = 0;
pub const KIND_LIST: u8 = 1;
/// A canonical value or slot that names a request (the rest is the request's index).
pub const NEW: u32 = 1 << 31;
/// A slot that holds a base list (the rest is its id).
pub const LIST_BIT: u32 = 1 << 30;
pub const EMPTY: u32 = u32::MAX;
/// Probes per insert at most; a table that needs more is too full (the host makes it larger).
pub const MAX_PROBE: u32 = 256;
/// Words of a request at most (longer lists are split by nothing: the producer reports them).
pub const MAX_WORDS: u32 = 4096;

/// The requests of a build, in body order (`dump` makes them).
#[derive(Clone, Default)]
pub struct Requests {
    pub kind: Vec<u8>,
    pub off: Vec<u32>,
    pub len: Vec<u32>,
    pub level: Vec<u32>,
    pub body: Vec<u32>,
    pub words: Vec<u32>,
    pub wref: Vec<u8>,
}

impl Requests {
    pub fn n(&self) -> usize {
        self.kind.len()
    }

    pub fn levels(&self) -> u32 {
        self.level.iter().copied().max().map_or(0, |l| l + 1)
    }

    /// The requests in level order (stable), and where each level starts (`levels() + 1` offsets).
    pub fn level_order(&self) -> (Vec<u32>, Vec<u32>) {
        let nl = self.levels() as usize;
        let mut off = vec![0u32; nl + 1];
        for &l in &self.level {
            off[l as usize + 1] += 1;
        }
        for i in 0..nl {
            off[i + 1] += off[i];
        }
        let mut pos = off.clone();
        let mut order = vec![0u32; self.n()];
        for (r, &l) in self.level.iter().enumerate() {
            order[pos[l as usize] as usize] = r as u32;
            pos[l as usize] += 1;
        }
        (order, off)
    }

    /// Requests per body: the ranges of a body-ordered stream.
    pub fn body_ranges(&self) -> Vec<std::ops::Range<usize>> {
        let mut out: Vec<std::ops::Range<usize>> = vec![];
        for (r, &b) in self.body.iter().enumerate() {
            match out.last_mut() {
                Some(last) if self.body[last.start] == b => last.end = r + 1,
                _ => out.push(r..r + 1),
            }
        }
        out
    }
}

/// The interner the bodies start from: its entries, its pool, and the ids of the lists in the pool (in pool order).
pub struct Base<'a> {
    pub ents: &'a [[u32; 4]],
    pub pool: &'a [u32],
    pub lists: Vec<u32>,
}

impl<'a> Base<'a> {
    pub fn new(ents: &'a [[u32; 4]], pool: &'a [u32]) -> Base<'a> {
        // The pool is records `[len, elems..]` from offset 0 (`Tcx::from_view` walks it the same way).
        let mut lists = vec![];
        let mut p = 0usize;
        while p < pool.len() {
            let len = pool[p] as usize;
            if p + 1 + len > pool.len() {
                break;
            }
            if len > 0 {
                lists.push(p as u32 + 1);
            }
            p += len + 1;
        }
        Base { ents, pool, lists }
    }

    pub fn list(&self, id: u32) -> &[u32] {
        let len = self.pool[id as usize - 1] as usize;
        &self.pool[id as usize..id as usize + len]
    }
}

/// The key word of a resolved reference to request `ref_` of kind `wref`, given the referenced request's canonical
/// value `c`: `(value, new)` where `new` is 0 (a base id or plain value), 1 (a new term), 2 (a new const).
#[inline]
pub fn key_word(word: u32, wref: u8, c: u32) -> (u32, u8) {
    if wref == wr::PLAIN {
        return (word, 0);
    }
    if c & NEW != 0 {
        return (c & !NEW, if wref == wr::CONST { 2 } else { 1 });
    }
    (if wref == wr::CONST { CONST_TAG | c } else { c }, 0)
}

#[inline]
pub fn mix(h: u32, w: u32) -> u32 {
    let x = (h ^ w).wrapping_mul(0x9E37_79B1);
    x ^ (x >> 15)
}

#[inline]
pub fn hash_start(kind: u8, len: u32) -> u32 {
    mix(0x811C_9DC5, (kind as u32) << 16 | len)
}

#[inline]
pub fn hash_word(h: u32, v: u32, new: u8) -> u32 {
    mix(h, v.wrapping_add((new as u32).wrapping_mul(0x632B_E5AB)))
}

/// What a run produced: every request's id, the new entries (`[kind, a, b]`) and pool words, and counters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Out {
    pub ids: Vec<u32>,
    pub new_ents: Vec<[u32; 3]>,
    pub new_pool: Vec<u32>,
    pub status: u32,
}

pub mod st {
    /// A probe sequence passed `MAX_PROBE` (the table is too full).
    pub const FULL: u32 = 1;
    /// A request longer than `MAX_WORDS`.
    pub const LONG: u32 = 2;
}

/// Today's interner on the same stream: every request, in order, through `Tcx::mk` / `Tcx::intern_list` (the
/// requests of `range`, into `tcx`; `ids` is indexed by request).
pub fn replay(req: &Requests, tcx: &mut Tcx, range: std::ops::Range<usize>, ids: &mut [u32]) {
    let mut w = Vec::with_capacity(8);
    for r in range {
        let (o, n) = (req.off[r] as usize, req.len[r] as usize);
        w.clear();
        for k in o..o + n {
            let (v, wref) = (req.words[k], req.wref[k]);
            w.push(match wref {
                wr::PLAIN => v,
                wr::CONST => CONST_TAG | ids[v as usize],
                _ => ids[v as usize],
            });
        }
        ids[r] = if req.kind[r] == KIND_TY { tcx.mk(w[0], w[1], w[2]) } else { tcx.intern_list(&w) };
    }
}

/// The kernel-shaped twin: the GPU's passes on CPU threads, with the same atomics (any number of threads gives the
/// same ids). `table_bits`: log2 of the table's slots.
pub struct Twin<'a> {
    req: &'a Requests,
    base: &'a Base<'a>,
    mask: u32,
    table: Vec<AtomicU32>,
    rep: Vec<AtomicU32>,
    slot_of: Vec<AtomicU32>,
    canon: Vec<AtomicU32>,
    rw: Vec<AtomicU32>,
    rnew: Vec<AtomicU8>,
    status: AtomicU32,
    /// Probe steps and compared words, summed (the fuel the kernel takes), and the most one request took.
    pub steps: AtomicU32,
    pub max_steps: AtomicU32,
}

impl<'a> Twin<'a> {
    pub fn new(req: &'a Requests, base: &'a Base<'a>, table_bits: u32) -> Twin<'a> {
        let slots = 1usize << table_bits;
        let at = |n: usize, v: u32| (0..n).map(|_| AtomicU32::new(v)).collect::<Vec<_>>();
        Twin {
            req,
            base,
            mask: slots as u32 - 1,
            table: at(slots, EMPTY),
            rep: at(slots, EMPTY),
            slot_of: at(req.n(), EMPTY),
            canon: at(req.n(), EMPTY),
            rw: at(req.words.len(), 0),
            rnew: (0..req.words.len()).map(|_| AtomicU8::new(0)).collect(),
            status: AtomicU32::new(0),
            steps: AtomicU32::new(0),
            max_steps: AtomicU32::new(0),
        }
    }

    /// The base's types and lists into the table (one thread per entry; equal keys keep the smallest id).
    fn insert_base(&self, i: usize, n: usize) {
        let nt = self.base.ents.len();
        let mut k = i;
        while k < nt + self.base.lists.len() {
            if k == 0 {
                k += n;
                continue;
            }
            let (kind, words, val): (u8, &[u32], u32) = if k < nt {
                (KIND_TY, &self.base.ents[k][..3], k as u32)
            } else {
                let l = self.base.lists[k - nt];
                (KIND_LIST, self.base.list(l), LIST_BIT | l)
            };
            let mut h = hash_start(kind, words.len() as u32);
            for &w in words {
                h = hash_word(h, w, 0);
            }
            let mut s = h & self.mask;
            for _ in 0..MAX_PROBE {
                let cur = self.table[s as usize].load(Relaxed);
                if cur == EMPTY {
                    match self.table[s as usize].compare_exchange(EMPTY, val, Relaxed, Relaxed) {
                        Ok(_) => break,
                        Err(c) if self.base_equal(c, kind, words) => {
                            self.table[s as usize].fetch_min(val, Relaxed);
                            break;
                        }
                        Err(_) => {}
                    }
                } else if self.base_equal(cur, kind, words) {
                    self.table[s as usize].fetch_min(val, Relaxed);
                    break;
                }
                s = (s + 1) & self.mask;
            }
            k += n;
        }
    }

    /// Whether base slot value `cur` (`LIST_BIT` tells which) holds the key `kind`, `words`.
    fn base_equal(&self, cur: u32, kind: u8, words: &[u32]) -> bool {
        if cur & LIST_BIT != 0 {
            kind == KIND_LIST && self.base.list(cur & !LIST_BIT) == words
        } else {
            kind == KIND_TY && self.base.ents[cur as usize][..3] == *words
        }
    }

    fn resolve(&self, r: usize) {
        let (o, n) = (self.req.off[r] as usize, self.req.len[r] as usize);
        for k in o..o + n {
            let (word, wref) = (self.req.words[k], self.req.wref[k]);
            let c = if wref == wr::PLAIN { 0 } else { self.canon[word as usize].load(Relaxed) };
            let (v, new) = key_word(word, wref, c);
            self.rw[k].store(v, Relaxed);
            self.rnew[k].store(new, Relaxed);
        }
    }

    /// Whether request `r`'s key equals slot value `cur`'s; counts compared words in `steps`.
    fn equal(&self, r: usize, cur: u32, steps: &mut u32) -> bool {
        let (o, n, kind) = (self.req.off[r] as usize, self.req.len[r] as usize, self.req.kind[r]);
        if cur & NEW != 0 {
            let q = (cur & !NEW) as usize;
            if self.req.kind[q] != kind || self.req.len[q] as usize != n {
                return false;
            }
            let qo = self.req.off[q] as usize;
            for j in 0..n {
                *steps += 1;
                if self.rw[o + j].load(Relaxed) != self.rw[qo + j].load(Relaxed)
                    || self.rnew[o + j].load(Relaxed) != self.rnew[qo + j].load(Relaxed)
                {
                    return false;
                }
            }
            return true;
        }
        let words: &[u32] = if cur & LIST_BIT != 0 {
            if kind != KIND_LIST {
                return false;
            }
            self.base.list(cur & !LIST_BIT)
        } else {
            if kind != KIND_TY {
                return false;
            }
            &self.base.ents[cur as usize][..3]
        };
        if words.len() != n {
            return false;
        }
        for (j, &w) in words.iter().enumerate() {
            *steps += 1;
            if self.rnew[o + j].load(Relaxed) != 0 || self.rw[o + j].load(Relaxed) != w {
                return false;
            }
        }
        true
    }

    /// Returns the steps the request took (probes and compared words).
    fn insert(&self, r: usize) -> u32 {
        let (o, n, kind) = (self.req.off[r] as usize, self.req.len[r] as usize, self.req.kind[r]);
        if n as u32 > MAX_WORDS {
            self.status.fetch_or(st::LONG, Relaxed);
            return 0;
        }
        let mut h = hash_start(kind, n as u32);
        for k in o..o + n {
            h = hash_word(h, self.rw[k].load(Relaxed), self.rnew[k].load(Relaxed));
        }
        let mut s = h & self.mask;
        let mut steps = 0u32;
        let me = NEW | r as u32;
        let mut done = false;
        for _ in 0..MAX_PROBE {
            steps += 1;
            let mut cur = self.table[s as usize].load(Relaxed);
            if cur == EMPTY {
                match self.table[s as usize].compare_exchange(EMPTY, me, Relaxed, Relaxed) {
                    Ok(_) => {
                        self.slot_of[r].store(s, Relaxed);
                        self.rep[s as usize].fetch_min(r as u32, Relaxed);
                        done = true;
                        break;
                    }
                    Err(c) => cur = c,
                }
            }
            if self.equal(r, cur, &mut steps) {
                self.slot_of[r].store(s, Relaxed);
                // Most requests repeat a term an earlier request made: a read first keeps the slot's line shared
                // (an atomic on every duplicate serialized them on the hot terms' slots).
                if cur & NEW != 0 && (r as u32) < self.rep[s as usize].load(Relaxed) {
                    self.rep[s as usize].fetch_min(r as u32, Relaxed);
                }
                done = true;
                break;
            }
            s = (s + 1) & self.mask;
        }
        if !done {
            self.status.fetch_or(st::FULL, Relaxed);
        }
        steps
    }

    fn canon_of(&self, r: usize) {
        let s = self.slot_of[r].load(Relaxed);
        if s == EMPTY {
            return;
        }
        let cur = self.table[s as usize].load(Relaxed);
        let c = if cur & NEW != 0 { NEW | self.rep[s as usize].load(Relaxed) } else { cur & !LIST_BIT };
        self.canon[r].store(c, Relaxed);
    }

    /// Runs every pass on `threads` threads (a barrier between passes, as between dispatches).
    /// `order`, `off`: `Requests::level_order`.
    pub fn run(&self, threads: usize, order: &[u32], off: &[u32]) -> Out {
        let threads = threads.max(1);
        let bar = Barrier::new(threads);
        std::thread::scope(|sc| {
            for t in 0..threads {
                let bar = &bar;
                sc.spawn(move || {
                    self.insert_base(t, threads);
                    bar.wait();
                    let (mut sum, mut most) = (0u32, 0u32);
                    for l in 0..off.len() - 1 {
                        let lv = &order[off[l] as usize..off[l + 1] as usize];
                        // Contiguous blocks per thread (a stride would share the written lines between threads).
                        let per = lv.len().div_ceil(threads);
                        let mine = &lv[(t * per).min(lv.len())..((t + 1) * per).min(lv.len())];
                        for pass in 0..3 {
                            for &r in mine {
                                match pass {
                                    0 => self.resolve(r as usize),
                                    1 => {
                                        let s = self.insert(r as usize);
                                        sum += s;
                                        most = most.max(s);
                                    }
                                    _ => self.canon_of(r as usize),
                                }
                            }
                            bar.wait();
                        }
                    }
                    self.steps.fetch_add(sum, Relaxed);
                    self.max_steps.fetch_max(most, Relaxed);
                });
            }
        });
        self.finish()
    }

    /// Numbers the representatives in request order and writes the new entries and pool words (serial: the scan).
    pub fn finish(&self) -> Out {
        let canon: Vec<u32> = self.canon.iter().map(|c| c.load(Relaxed)).collect();
        number(self.req, self.base, &canon, self.status.load(Relaxed))
    }
}

/// The final ids from the canonical values (`NEW | representative`, or a base id): representatives in request order
/// get new type ids from the base's count and list ids from the pool's end; every word of a new entry or list is
/// rewritten to final ids.
pub fn number(req: &Requests, base: &Base, canon: &[u32], status: u32) -> Out {
    let n = req.n();
    let mut ids = vec![0u32; n];
    let (mut next_ty, mut next_pool) = (base.ents.len() as u32, base.pool.len() as u32);
    let mut reps = vec![];
    for r in 0..n {
        let c = canon[r];
        if c == EMPTY {
            ids[r] = EMPTY;
        } else if c & NEW == 0 {
            ids[r] = c;
        } else if c & !NEW == r as u32 {
            if req.kind[r] == KIND_TY {
                ids[r] = next_ty;
                next_ty += 1;
            } else {
                ids[r] = next_pool + 1;
                next_pool += req.len[r] + 1;
            }
            reps.push(r);
        } else {
            ids[r] = ids[(c & !NEW) as usize];
        }
    }
    let mut out = Out { ids, status, ..Default::default() };
    for r in reps {
        let (o, len) = (req.off[r] as usize, req.len[r] as usize);
        let w: Vec<u32> = (o..o + len)
            .map(|k| match req.wref[k] {
                wr::PLAIN => req.words[k],
                wr::CONST => CONST_TAG | out.ids[req.words[k] as usize],
                _ => out.ids[req.words[k] as usize],
            })
            .collect();
        if req.kind[r] == KIND_TY {
            out.new_ents.push([w[0], w[1], w[2]]);
        } else {
            out.new_pool.push(len as u32);
            out.new_pool.extend_from_slice(&w);
        }
    }
    out
}

/// The `Out` of `replay` into one copy of the base: ids per request, and what the interner gained.
pub fn replay_out(req: &Requests, base_tcx: &Tcx) -> Out {
    let mut tcx = base_tcx.clone();
    let (n0, p0) = (tcx.ents.len(), tcx.pool.len());
    let mut ids = vec![0u32; req.n()];
    replay(req, &mut tcx, 0..req.n(), &mut ids);
    let new_ents = tcx.ents[n0..].iter().map(|e| [e[0], e[1], e[2]]).collect();
    Out { ids, new_ents, new_pool: tcx.pool[p0..].to_vec(), status: 0 }
}
