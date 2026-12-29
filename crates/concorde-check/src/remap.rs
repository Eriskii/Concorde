//! Typed bodies from another world's interner: the macro host's world, which the program's world extends when the two
//! share one front (concorde-driver `pm/share.rs`). The two worlds have the same nodes and defs up to the host's last
//! crate, but not the same type ids: collect interns round by round, so the program's types fall between the host's.
//! `Remap` spells the host's types again in the program's interner (memoized, interning what is not there yet), with
//! the defs the checker made up (`DefMap`: synthetic opaque types, closures) mapped to the program's, and `body`
//! rewrites a host's typed body with it, as `merge::Map::body` rewrites a chunk's.

use crate::typed::TypedBody;
use concorde_ty::consts::{CONST_TAG, EMPTY_LIST, UNSET, ck, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::{FxMap, dyn_parts};

/// The source world's defs in the destination's: its real defs (`< n_real`, the resolver's, in both worlds' common
/// prefix) are the same; its synthetic opaque types (`n_real..n_defs`, made after the real defs by body preparation)
/// are `synth`'s; its closures (from `n_defs` on, numbered in order by the check's import) move to `closure_base` on.
#[derive(Clone)]
pub struct DefMap {
    pub n_real: u32,
    pub n_defs: u32,
    /// Per source opaque type (`d - n_real`): the destination's, `UNSET` if it has none.
    pub synth: Vec<u32>,
    pub closure_base: u32,
}

impl DefMap {
    pub fn def(&self, d: u32) -> u32 {
        if d < self.n_real || d == UNSET || d & crate::on_demand::ON_DEMAND_CLOSURE_BIT != 0 {
            d
        } else if d < self.n_defs {
            self.synth[(d - self.n_real) as usize]
        } else {
            d - self.n_defs + self.closure_base
        }
    }
}

/// How the elements of a list are read (as `merge::Lk`; a list is memoized per reading: two lists of different
/// meanings with the same words are one list of the interner).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lk {
    Args = 0,
    FnPtr = 1,
    Dyn = 2,
    Const = 3,
    Words = 4,
}

/// Reusable per-shard scratch buffers for O(body size) single-body remapping with zero per-call
/// `Vec` allocations (dirty-list reset instead of `vec![UNSET; src.n_ents()]` memset).
#[derive(Default)]
pub struct RemapScratch {
    tys: Vec<u32>,
    touched: Vec<u32>,
    lists: FxMap<u64, u32>,
    stack: Vec<u32>,
}

impl RemapScratch {
    fn reset(&mut self) {
        for idx in self.touched.drain(..) {
            self.tys[idx as usize] = UNSET;
        }
        self.lists.clear();
        self.stack.clear();
    }
}

struct SparseRemap<'a> {
    src: &'a Tcx,
    dst: &'a mut Tcx,
    defs: &'a DefMap,
    scratch: &'a mut RemapScratch,
    missing: usize,
}

impl<'a> SparseRemap<'a> {
    fn def(&mut self, d: u32) -> u32 {
        let r = self.defs.def(d);
        if r == UNSET && d != UNSET {
            self.missing += 1;
        }
        r
    }

    fn ty(&mut self, t: u32) -> u32 {
        if t == 0 || t == UNSET {
            return t;
        }
        if t & CONST_TAG != 0 {
            return CONST_TAG | self.list(t & !CONST_TAG, Lk::Const);
        }
        let i = t as usize;
        match self.scratch.tys.get(i) {
            Some(&r) if r != UNSET => return r,
            Some(_) => {}
            None => return t,
        }
        let [k, a, b, _] = self.src.ent(t);
        let (a, b) = match k {
            tk::TUPLE => (self.list(a, Lk::Args), b),
            tk::ARRAY => (self.ty(a), self.list(b, Lk::Const)),
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => (self.ty(a), b),
            tk::FN_DEF
            | tk::CLOSURE
            | tk::ADT
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => (self.def(a), self.list(b, Lk::Args)),
            tk::FN_PTR => (self.list(a, Lk::FnPtr), self.list(b, Lk::Words)),
            tk::DYN => (self.list(a, Lk::Dyn), self.list(b, Lk::Words)),
            _ => (a, b),
        };
        let r = self.dst.mk(k, a, b);
        self.scratch.tys[i] = r;
        self.scratch.touched.push(i as u32);
        r
    }

    fn list(&mut self, l: u32, lk: Lk) -> u32 {
        if l == 0 || l == UNSET || l == EMPTY_LIST {
            return l;
        }
        let key = (l as u64) << 3 | lk as u64;
        if let Some(&r) = self.scratch.lists.get(&key) {
            return r;
        }
        let src: &'a Tcx = self.src;
        let words = src.list(l);
        let at = self.scratch.stack.len();
        match lk {
            Lk::Args => {
                for &e in words {
                    let v = self.ty(e);
                    self.scratch.stack.push(v);
                }
            }
            Lk::FnPtr => {
                self.scratch.stack.push(words[0]);
                for &e in &words[1..] {
                    let v = self.ty(e);
                    self.scratch.stack.push(v);
                }
            }
            Lk::Dyn => {
                let p = dyn_parts(words);
                self.scratch.stack.extend_from_slice(words);
                for j in p.args.clone() {
                    let v = self.ty(words[j]);
                    self.scratch.stack[at + j] = v;
                }
                for j in p.binds.clone().step_by(2) {
                    let v = self.ty(words[j + 1]);
                    self.scratch.stack[at + j + 1] = v;
                }
            }
            Lk::Words => self.scratch.stack.extend_from_slice(words),
            Lk::Const => {
                self.scratch.stack.extend_from_slice(words);
                match words.first().copied() {
                    Some(ck::VALUE) if words.len() > 1 => {
                        let v = self.ty(words[1]);
                        self.scratch.stack[at + 1] = v;
                    }
                    Some(ck::UNEVAL) if words.len() > 2 => {
                        let v = self.list(words[2], Lk::Args);
                        self.scratch.stack[at + 2] = v;
                    }
                    _ => {}
                }
            }
        }
        let r = self.dst.intern_list(&self.scratch.stack[at..]);
        self.scratch.stack.truncate(at);
        self.scratch.lists.insert(key, r);
        r
    }
}

pub struct Remap<'a> {
    src: &'a Tcx,
    pub dst: &'a mut Tcx,
    defs: &'a DefMap,
    tys: Vec<u32>,
    lists: FxMap<u64, u32>,
    stack: Vec<u32>,
    /// Opaque types of the source with no counterpart (the destination's preparation did not make them).
    pub missing: usize,
}

impl<'a> Remap<'a> {
    pub fn new(src: &'a Tcx, dst: &'a mut Tcx, defs: &'a DefMap) -> Remap<'a> {
        Remap { src, dst, defs, tys: vec![UNSET; src.n_ents()], lists: FxMap::default(), stack: vec![], missing: 0 }
    }

    fn def(&mut self, d: u32) -> u32 {
        let r = self.defs.def(d);
        if r == UNSET && d != UNSET {
            self.missing += 1;
        }
        r
    }

    /// A type or tagged const of the source, in the destination.
    pub fn ty(&mut self, t: u32) -> u32 {
        if t == 0 || t == UNSET {
            return t;
        }
        if t & CONST_TAG != 0 {
            return CONST_TAG | self.list(t & !CONST_TAG, Lk::Const);
        }
        let i = t as usize;
        match self.tys.get(i) {
            Some(&r) if r != UNSET => return r,
            Some(_) => {}
            None => return t,
        }
        let [k, a, b, _] = self.src.ent(t);
        let (a, b) = match k {
            tk::TUPLE => (self.list(a, Lk::Args), b),
            tk::ARRAY => (self.ty(a), self.list(b, Lk::Const)),
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => (self.ty(a), b),
            tk::FN_DEF
            | tk::CLOSURE
            | tk::ADT
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => (self.def(a), self.list(b, Lk::Args)),
            tk::FN_PTR => (self.list(a, Lk::FnPtr), self.list(b, Lk::Words)),
            tk::DYN => (self.list(a, Lk::Dyn), self.list(b, Lk::Words)),
            _ => (a, b),
        };
        let r = self.dst.mk(k, a, b);
        self.tys[i] = r;
        r
    }

    fn list(&mut self, l: u32, lk: Lk) -> u32 {
        if l == 0 || l == UNSET || l == EMPTY_LIST {
            return l;
        }
        let key = (l as u64) << 3 | lk as u64;
        if let Some(&r) = self.lists.get(&key) {
            return r;
        }
        let src: &'a Tcx = self.src;
        let words = src.list(l);
        // The elements go on the stack (lists nested in them push above and pop again).
        let at = self.stack.len();
        match lk {
            Lk::Args => {
                for &e in words {
                    let v = self.ty(e);
                    self.stack.push(v);
                }
            }
            Lk::FnPtr => {
                self.stack.push(words[0]);
                for &e in &words[1..] {
                    let v = self.ty(e);
                    self.stack.push(v);
                }
            }
            Lk::Dyn => {
                let p = dyn_parts(words);
                self.stack.extend_from_slice(words);
                for j in p.args.clone() {
                    let v = self.ty(words[j]);
                    self.stack[at + j] = v;
                }
                for j in p.binds.clone().step_by(2) {
                    let v = self.ty(words[j + 1]);
                    self.stack[at + j + 1] = v;
                }
            }
            Lk::Words => self.stack.extend_from_slice(words),
            Lk::Const => {
                self.stack.extend_from_slice(words);
                match words.first().copied() {
                    Some(ck::VALUE) if words.len() > 1 => {
                        let v = self.ty(words[1]);
                        self.stack[at + 1] = v;
                    }
                    Some(ck::UNEVAL) if words.len() > 2 => {
                        let v = self.list(words[2], Lk::Args);
                        self.stack[at + 2] = v;
                    }
                    _ => {}
                }
            }
        }
        let r = self.dst.intern_list(&self.stack[at..]);
        self.stack.truncate(at);
        self.lists.insert(key, r);
        r
    }

    /// Rewrites a single `TypedBody` into `dst` reusing `scratch` (O(body size), zero per-call
    /// `Vec` allocations). Returns the count of missing synthetic opaque types (`0` on clean hit).
    pub fn body_with_scratch(
        src: &Tcx,
        dst: &mut Tcx,
        defs: &DefMap,
        scratch: &mut RemapScratch,
        tb: &mut TypedBody,
    ) -> usize {
        if scratch.tys.len() < src.n_ents() {
            scratch.tys.resize(src.n_ents(), UNSET);
        }
        let mut rm = SparseRemap { src, dst, defs, scratch, missing: 0 };
        crate::merge::rewrite(tb, &mut |t| rm.ty(t));
        Remap::defs_of(defs, tb);
        let missing = rm.missing;
        rm.scratch.reset();
        missing
    }

    /// Rewrites a source typed body into the destination: every type id, the callees' defs, the closures' defs.
    pub fn body(&mut self, tb: &mut TypedBody) {
        crate::merge::rewrite(tb, &mut |t| self.ty(t));
        Remap::defs_of(self.defs, tb);
    }

    fn defs_of(defs: &DefMap, tb: &mut TypedBody) {
        for (d, _) in tb.callee.values_mut() {
            *d = defs.def(*d);
        }
        for c in tb.closures.iter_mut() {
            c.def = defs.def(c.def);
        }
    }

    /// Every source type's id in the destination (`UNSET`: not mapped), after `all_types`.
    pub fn types(&self) -> &[u32] {
        &self.tys
    }

    /// Maps every type of the source (in id order: a type's parts are older than it) and the lists they hold.
    pub fn all_types(&mut self) {
        for t in 1..self.src.n_ents() as u32 {
            self.ty(t);
        }
    }

    /// The tagged consts among `tb`'s type ids that no type holds (`all_types` did not map them).
    pub fn unmapped_consts(&self, tb: &TypedBody, out: &mut Vec<u32>) {
        crate::merge::visit(tb, &mut |t| {
            let l = t & !CONST_TAG;
            if t & CONST_TAG != 0 && t != UNSET && l != 0 && l != EMPTY_LIST {
                let key = (l as u64) << 3 | Lk::Const as u64;
                if !self.lists.contains_key(&key) {
                    out.push(t);
                }
            }
        });
    }

    /// What `body_mapped` reads, without the destination interner (`all_types` and the tagged consts done).
    pub fn freeze(self) -> Frozen {
        Frozen { tys: self.tys, lists: self.lists, defs: self.defs.clone() }
    }

    /// `body` after `all_types` and `ty` of every tagged const `unmapped_consts` found: only lookups, so bodies can be
    /// rewritten on several threads at once.
    pub fn body_mapped(&self, tb: &mut TypedBody) {
        rewrite_mapped(&self.tys, &self.lists, self.defs, tb);
    }
}

fn rewrite_mapped(tys: &[u32], lists: &FxMap<u64, u32>, defs: &DefMap, tb: &mut TypedBody) {
    crate::merge::rewrite(tb, &mut |t| {
        if t == 0 || t == UNSET {
            t
        } else if t & CONST_TAG != 0 {
            let l = t & !CONST_TAG;
            if l == 0 || l == EMPTY_LIST {
                return t;
            }
            CONST_TAG | lists[&((l as u64) << 3 | Lk::Const as u64)]
        } else {
            tys.get(t as usize).copied().unwrap_or(t)
        }
    });
    Remap::defs_of(defs, tb);
}

/// A finished remap (`Remap::freeze`): the source's types and lists in the destination, and its defs.
pub struct Frozen {
    tys: Vec<u32>,
    lists: FxMap<u64, u32>,
    pub defs: DefMap,
}

impl Frozen {
    /// Every source type's id in the destination (`UNSET`: not mapped).
    pub fn types(&self) -> &[u32] {
        &self.tys
    }

    /// `Remap::body_mapped`.
    pub fn body_mapped(&self, tb: &mut TypedBody) {
        rewrite_mapped(&self.tys, &self.lists, &self.defs, tb);
    }
}

/// Another world's typed bodies in this world's interner, each rewritten the first time it is asked for
/// (`Session::body`): the program of a world shared with its macro host takes the host's bodies (concorde-driver
/// `pm/share.rs`), of which its lowering reads only those of what it lowers itself (generic fns, consts, closures'
/// owners, ...): the host's lowering has the rest.
pub struct LazyBodies {
    host: std::sync::Arc<FxMap<u32, std::sync::Arc<TypedBody>>>,
    map: Frozen,
    /// By def: the rewritten body once asked for.
    done: Vec<std::sync::OnceLock<Option<std::sync::Arc<TypedBody>>>>,
    /// Bodies rewritten (counts).
    pub taken: std::sync::atomic::AtomicUsize,
}

impl LazyBodies {
    /// `host`'s bodies through `map` (every tagged const of theirs mapped: `Remap::unmapped_consts`), for defs below
    /// `n_defs`.
    pub fn new(host: std::sync::Arc<FxMap<u32, std::sync::Arc<TypedBody>>>, map: Frozen, n_defs: usize) -> LazyBodies {
        let done = (0..n_defs).map(|_| std::sync::OnceLock::new()).collect();
        LazyBodies { host, map, done, taken: Default::default() }
    }

    pub fn map(&self) -> &Frozen {
        &self.map
    }

    /// The body of `def` here, if the other world has one.
    pub fn get(&self, def: u32) -> Option<std::sync::Arc<TypedBody>> {
        let slot = self.done.get(def as usize)?;
        slot.get_or_init(|| {
            let tb = self.host.get(&def)?;
            let mut tb = (**tb).clone();
            self.map.body_mapped(&mut tb);
            self.taken.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(std::sync::Arc::new(tb))
        })
        .clone()
    }
}
