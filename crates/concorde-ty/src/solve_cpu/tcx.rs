//! The CPU type interner of the solver: a mutable copy of the GPU tables (entries and list pool), extended in place.
//! Ids of types the GPU made are unchanged, so everything T1 and T2 produced stays valid. Equal types have equal ids.

use crate::consts::{CONST_TAG, EMPTY_LIST, UNSET, ck, tf, tk};
use crate::interner::{TyView, own_flags};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// A fast non-cryptographic hasher (the keys are small integers).
#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

impl Fx {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for Fx {
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.add(*b as u64);
        }
    }

    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }

    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// The interner's maps (and every map of the solver) hash with `concorde_cpu::Fx` (CRC32C). `Fx` above stays the
/// 64-bit multiply hash for the fingerprints lowering keys by hash alone (`form_hash`, `path_key`, data items).
pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<concorde_cpu::Fx>>;

/// The key of a list in the interner's list map: its length and elements, a word at a time (equal keys are compared:
/// `lmore`).
#[inline]
fn list_hash(elems: &[u32]) -> u64 {
    let mut h = concorde_cpu::Fx::default();
    h.write_usize(elems.len());
    for &e in elems {
        h.write_u32(e);
    }
    h.finish()
}

/// Where the parts of a `DYN` list are: `[principal, #autos, autos.., #args, args.., #binds, (item, term)..]`.
/// A coroutine type's parts (`Tcx::coro_of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coro {
    pub flavor: u32,
    pub resume: u32,
    pub yield_: u32,
    pub ret: u32,
    /// 0, or `coro::CL_BODY` (an `async` closure's body) / `coro::CL_MOVE` (its by-move future).
    pub cl: u32,
}

#[derive(Clone, Debug)]
pub struct DynParts {
    pub principal: u32,
    pub autos: std::ops::Range<usize>,
    pub args: std::ops::Range<usize>,
    pub binds: std::ops::Range<usize>,
}

pub fn dyn_parts(l: &[u32]) -> DynParts {
    let na = l[1] as usize;
    let autos = 2..2 + na;
    let p = 2 + na;
    let nargs = l[p] as usize;
    let args = p + 1..p + 1 + nargs;
    let q = p + 1 + nargs;
    let nb = l[q] as usize;
    DynParts { principal: l[0], autos, args, binds: q + 1..q + 1 + 2 * nb }
}

/// The hash maps of an interner's types and lists: a type by `(kind, a, b)`, a list by the hash of its elements
/// (`list_hash`): the first list with each hash, and in `lmore` the others with an equal hash (rare). The keys own no
/// memory.
#[derive(Clone, Default)]
struct Maps {
    tmap: FxMap<(u32, u32, u32), u32>,
    lmap: FxMap<u64, u32>,
    lmore: FxMap<u64, Vec<u32>>,
}

impl Maps {
    /// Records list `id` (not interned before) under its hash `h`.
    fn add_list(&mut self, h: u64, id: u32) {
        match self.lmap.entry(h) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(id);
            }
            std::collections::hash_map::Entry::Occupied(_) => self.lmore.entry(h).or_default().push(id),
        }
    }

    fn is_empty(&self) -> bool {
        self.tmap.is_empty() && self.lmap.is_empty()
    }
}

/// The maps of a prefix of an interner (`ents[..n_types]`, `pool[..pool_len]`), frozen and shared read-only by every
/// copy made from it (`Tcx::clone`): a check worker, an env worker or a lowering shard reads one shared table, sized
/// for a cluster's L2, instead of copying it, and adds what it interns to maps of its own.
struct Frozen {
    maps: Maps,
    n_types: usize,
    pool_len: usize,
}

pub struct Tcx {
    pub ents: Vec<[u32; 4]>,
    pub pool: Vec<u32>,
    /// The maps of the prefix this interner was copied from (`None`: none), and of what it added since (`own`): a
    /// type or list is looked up in the prefix's first, so ids are those one map over everything would give.
    base: Option<std::sync::Arc<Frozen>>,
    own: Maps,
    /// The frozen maps of everything this interner holds, made for its copies by the first `clone` (and again
    /// after it grew), with `ents.len()` / `pool.len()` when made.
    snap: std::sync::Mutex<Option<std::sync::Arc<Frozen>>>,
    /// Buffers `fold` reuses.
    pub(crate) scratch: super::fold::FoldScratch,
    /// `infer(v, class)` for classes 0..3 by variable (0: not made yet), so the variable of every node of a chunk is
    /// found without hashing.
    infer_ids: Vec<[u32; 3]>,
}

impl Clone for Tcx {
    /// A copy whose maps are the frozen maps of everything `self` holds (shared, made once per length of `self`), with
    /// empty maps of its own: copying an interner copies its tables, not its hash maps.
    fn clone(&self) -> Tcx {
        Tcx {
            ents: self.ents.clone(),
            pool: self.pool.clone(),
            base: Some(self.frozen()),
            own: Maps::default(),
            snap: std::sync::Mutex::new(None),
            scratch: Default::default(),
            infer_ids: self.infer_ids.clone(),
        }
    }
}

impl Tcx {
    /// Copies the GPU interner. Flags are recomputed so that consts count (a const parameter is `HAS_PARAM`).
    pub fn from_view(v: TyView<'_>, pool_words: usize) -> Tcx {
        let n = v.n_types;
        let mut t = Tcx {
            ents: v.ents[..n].to_vec(),
            pool: v.pool[..pool_words.max(1)].to_vec(),
            base: None,
            own: Maps::default(),
            snap: std::sync::Mutex::new(None),
            scratch: Default::default(),
            infer_ids: Vec::new(),
        };
        t.own.tmap.reserve(n);
        for id in 1..n {
            let e = t.ents[id];
            t.own.tmap.entry((e[0], e[1], e[2])).or_insert(id as u32);
        }
        let mut p = 0usize;
        while p < t.pool.len() {
            let len = t.pool[p] as usize;
            if p + 1 + len > t.pool.len() {
                break;
            }
            let elems = &t.pool[p + 1..p + 1 + len];
            let h = list_hash(elems);
            if t.find_list(h, elems).is_none() {
                t.add_list(h, p as u32 + 1);
            }
            p += len + 1;
        }
        for id in 1..n {
            let e = t.ents[id];
            t.ents[id][3] = t.flags_for(e[0], e[1], e[2]);
        }
        t
    }

    pub fn view(&self) -> TyView<'_> {
        TyView { ents: &self.ents, pool: &self.pool, n_types: self.ents.len() }
    }

    #[inline]
    pub fn ent(&self, t: u32) -> [u32; 4] {
        self.ents[t as usize]
    }

    #[inline]
    pub fn kind(&self, t: u32) -> u32 {
        self.ents[t as usize][0]
    }

    #[inline]
    pub fn flags(&self, t: u32) -> u32 {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 { 0 } else { self.ents[t as usize][3] }
    }

    #[inline]
    pub fn list(&self, id: u32) -> &[u32] {
        let len = self.pool[id as usize - 1] as usize;
        &self.pool[id as usize..id as usize + len]
    }

    pub fn intern_list(&mut self, elems: &[u32]) -> u32 {
        if elems.is_empty() {
            return EMPTY_LIST;
        }
        let _s = super::span::span2(super::span::k::INTERN);
        let h = list_hash(elems);
        if let Some(id) = self.find_list(h, elems) {
            super::span::count_intern(true, false);
            return id;
        }
        super::span::count_intern(true, true);
        self.pool.push(elems.len() as u32);
        let id = self.pool.len() as u32;
        self.pool.extend_from_slice(elems);
        self.add_list(h, id);
        id
    }

    /// The list equal to `elems`, if interned (`EMPTY_LIST` for none).
    pub fn lookup_list(&self, elems: &[u32]) -> Option<u32> {
        if elems.is_empty() {
            return Some(EMPTY_LIST);
        }
        self.find_list(list_hash(elems), elems)
    }

    /// The list equal to `elems` (whose `list_hash` is `h`), if interned: in the frozen prefix's maps, then in this
    /// interner's own.
    #[inline]
    fn find_list(&self, h: u64, elems: &[u32]) -> Option<u32> {
        if let Some(b) = &self.base
            && let Some(id) = self.find_list_in(&b.maps, h, elems)
        {
            return Some(id);
        }
        self.find_list_in(&self.own, h, elems)
    }

    #[inline]
    fn find_list_in(&self, m: &Maps, h: u64, elems: &[u32]) -> Option<u32> {
        let &id = m.lmap.get(&h)?;
        if self.list(id) == elems {
            return Some(id);
        }
        m.lmore.get(&h)?.iter().copied().find(|&id| self.list(id) == elems)
    }

    /// Records list `id` (not interned before) under its hash `h`.
    fn add_list(&mut self, h: u64, id: u32) {
        self.own.add_list(h, id);
    }

    /// The type `(kind, a, b)`, if interned.
    #[inline]
    fn find_ty(&self, key: (u32, u32, u32)) -> Option<u32> {
        if let Some(b) = &self.base
            && let Some(&id) = b.maps.tmap.get(&key)
        {
            return Some(id);
        }
        self.own.tmap.get(&key).copied()
    }

    /// The frozen maps of everything this interner holds (`Clone`): the prefix's when nothing was added since, else
    /// made once (the prefix's maps and this interner's own merged) and kept for the next copy of the same length.
    fn frozen(&self) -> std::sync::Arc<Frozen> {
        if let Some(b) = &self.base
            && self.own.is_empty()
            && b.n_types == self.ents.len()
            && b.pool_len == self.pool.len()
        {
            return b.clone();
        }
        let mut g = self.snap.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = g.as_ref()
            && s.n_types == self.ents.len()
            && s.pool_len == self.pool.len()
        {
            return s.clone();
        }
        let mut maps = match &self.base {
            Some(b) => b.maps.clone(),
            None => Maps::default(),
        };
        maps.tmap.reserve(self.own.tmap.len());
        // Own types and lists are newer than the prefix's (an equal key is never added twice): merged in id order.
        let mut tys: Vec<(&(u32, u32, u32), &u32)> = self.own.tmap.iter().collect();
        tys.sort_unstable_by_key(|x| *x.1);
        for (&k, &id) in tys {
            maps.tmap.entry(k).or_insert(id);
        }
        let mut lists: Vec<(u64, u32)> = self.own.lmap.iter().map(|(&h, &id)| (h, id)).collect();
        lists.extend(self.own.lmore.iter().flat_map(|(&h, v)| v.iter().map(move |&id| (h, id))));
        lists.sort_unstable_by_key(|x| x.1);
        for (h, id) in lists {
            maps.add_list(h, id);
        }
        let f = std::sync::Arc::new(Frozen { maps, n_types: self.ents.len(), pool_len: self.pool.len() });
        *g = Some(f.clone());
        f
    }

    /// The error const `[ERROR, 0, 0, 0]` (tagged), what a const parameter is instantiated with when its value is
    /// unknown. Unlike the empty list (a header the lowering could not make) it carries no `HAS_ERROR`.
    pub fn error_const(&mut self) -> u32 {
        CONST_TAG | self.intern_list(&[ck::ERROR, 0, 0, 0])
    }

    /// Flags of an argument: a type's flags, or those of a const.
    pub fn arg_flags(&self, e: u32) -> u32 {
        if e == UNSET || e == 0 {
            0
        } else if e & CONST_TAG != 0 {
            self.const_flags(e & !CONST_TAG)
        } else {
            self.ents[e as usize][3]
        }
    }

    pub fn const_flags(&self, c: u32) -> u32 {
        let l = self.list(c);
        // The empty list is the error const (id 0, an argument the header lowering could not make).
        let Some(&kind) = l.first() else { return tf::HAS_ERROR };
        match kind {
            ck::PARAM => tf::HAS_PARAM,
            ck::INFER => tf::HAS_INFER,
            ck::UNEVAL => {
                let mut f = 0;
                if l[2] != 0 && l[2] != UNSET {
                    for &e in self.list(l[2]) {
                        f |= self.arg_flags(e);
                    }
                }
                f
            }
            _ => 0,
        }
    }

    fn flags_for(&self, kind: u32, a: u32, b: u32) -> u32 {
        let mut f = own_flags(kind);
        let mut or_list = |l: u32, skip: usize| {
            if l != 0 && l != UNSET {
                for &e in &self.list(l)[skip..] {
                    f |= self.arg_flags(e);
                }
            }
        };
        match kind {
            tk::TUPLE => or_list(a, 0),
            tk::FN_PTR => or_list(a, 1),
            tk::FN_DEF
            | tk::CLOSURE
            | tk::ADT
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => or_list(b, 0),
            tk::ARRAY | tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => {
                f |= self.arg_flags(a);
                if kind == tk::ARRAY && b != 0 {
                    f |= self.const_flags(b);
                }
            }
            tk::DYN => {
                let l = self.list(a);
                let p = dyn_parts(l);
                for &e in &l[p.args] {
                    f |= self.arg_flags(e);
                }
                for pair in l[p.binds].chunks(2) {
                    f |= self.arg_flags(pair[1]);
                }
            }
            _ => {}
        }
        f
    }

    /// Finds or creates the type `(kind, a, b)`.
    pub fn mk(&mut self, kind: u32, a: u32, b: u32) -> u32 {
        let _s = super::span::span2(super::span::k::INTERN);
        if let Some(id) = self.find_ty((kind, a, b)) {
            super::span::count_intern(false, false);
            return id;
        }
        super::span::count_intern(false, true);
        let f = self.flags_for(kind, a, b);
        let id = self.ents.len() as u32;
        self.ents.push([kind, a, b, f]);
        self.own.tmap.insert((kind, a, b), id);
        id
    }

    pub fn mk_list_ty(&mut self, kind: u32, a: u32, elems: &[u32]) -> u32 {
        let l = self.intern_list(elems);
        self.mk(kind, a, l)
    }

    pub fn adt(&mut self, def: u32, args: &[u32]) -> u32 {
        self.mk_list_ty(tk::ADT, def, args)
    }

    pub fn tuple(&mut self, elems: &[u32]) -> u32 {
        if elems.is_empty() {
            return crate::consts::ty::UNIT;
        }
        let l = self.intern_list(elems);
        self.mk(tk::TUPLE, l, 0)
    }

    pub fn infer(&mut self, var: u32, class: u32) -> u32 {
        let (v, c) = (var as usize, class as usize);
        if c < 3 && v < 1 << 20 {
            if let Some(&id) = self.infer_ids.get(v).map(|r| &r[c]).filter(|&&id| id != 0) {
                return id;
            }
            let id = self.mk(tk::INFER, var, class);
            if self.infer_ids.len() <= v {
                self.infer_ids.resize(v + 1, [0; 3]);
            }
            self.infer_ids[v][c] = id;
            return id;
        }
        self.mk(tk::INFER, var, class)
    }

    pub fn alias(&mut self, item: u32, args: &[u32]) -> u32 {
        self.mk_list_ty(tk::ALIAS_PROJ, item, args)
    }

    /// The coroutine behind a `CLOSURE` type (`consts::coro`): `(flavor, resume, yield, return)`, `None` for a closure
    /// or any other type.
    pub fn coro_of(&self, t: u32) -> Option<Coro> {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 || self.kind(t) != tk::CLOSURE {
            return None;
        }
        let a = self.list(self.ent(t)[2]);
        if a.len() < 3 {
            return None;
        }
        let (kind, sig) = (a[a.len() - 3], a[a.len() - 2]);
        if self.kind(kind) != tk::TUPLE || self.kind(sig) != tk::FN_PTR {
            return None;
        }
        let m = self.list(self.ent(kind)[1]);
        let s = self.list(self.ent(sig)[1]);
        let flavor = m.first()?.wrapping_sub(crate::consts::ty::UINT0);
        if !(2..=3).contains(&m.len()) || flavor > crate::consts::coro::ASYNC_GEN || s.len() != 3 {
            return None;
        }
        let cl = m.get(2).map_or(0, |&c| c.wrapping_sub(crate::consts::ty::INT0));
        Some(Coro { flavor, resume: s[1], yield_: m[1], ret: s[2], cl })
    }

    /// `(var, class)` of an inference variable type.
    pub fn as_infer(&self, t: u32) -> Option<(u32, u32)> {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 {
            return None;
        }
        let e = self.ents[t as usize];
        (e[0] == tk::INFER).then_some((e[1], e[2]))
    }

    /// Whether `x` and `y` are the same type up to the binder signatures of their fn pointer and trait object types
    /// (`binder.rs`): `for<'a> fn(&'a u8)` and `fn(&'static u8)`, which only `TypeId`, `type_name` and selection tell
    /// apart (a cast between them, subtyping in rustc, changes nothing).
    pub fn same_mod_binders(&self, x: u32, y: u32) -> bool {
        self.same_mod_binders_at(x, y, 0)
    }

    fn same_mod_binders_at(&self, x: u32, y: u32, depth: u32) -> bool {
        if x == y {
            return true;
        }
        if depth > 64 || x == UNSET || y == UNSET || x == 0 || y == 0 || (x ^ y) & CONST_TAG != 0 || x & CONST_TAG != 0
        {
            return false;
        }
        let (ex, ey) = (self.ent(x), self.ent(y));
        if ex[0] != ey[0] {
            return false;
        }
        let same = |p: u32, q: u32| self.same_mod_binders_at(p, q, depth + 1);
        let lists = |a: u32, b: u32| {
            a == b || {
                let (la, lb) = (self.list(a), self.list(b));
                la.len() == lb.len() && la.iter().zip(lb).all(|(&p, &q)| same(p, q))
            }
        };
        match ex[0] {
            tk::TUPLE => lists(ex[1], ey[1]),
            // `[header, inputs.., output]`: the header word equal.
            tk::FN_PTR => {
                let (la, lb) = (self.list(ex[1]), self.list(ey[1]));
                la.len() == lb.len() && la[0] == lb[0] && la[1..].iter().zip(&lb[1..]).all(|(&p, &q)| same(p, q))
            }
            // Principal, auto traits, argument count and binding items equal; arguments and terms the same.
            tk::DYN => {
                let (la, lb) = (self.list(ex[1]), self.list(ey[1]));
                let (pa, pb) = (dyn_parts(la), dyn_parts(lb));
                la.len() == lb.len()
                    && pa.principal == pb.principal
                    && la[..pa.args.start] == lb[..pb.args.start]
                    && la[pa.args.clone()].iter().zip(&lb[pb.args.clone()]).all(|(&p, &q)| same(p, q))
                    && la[pa.binds.clone()]
                        .chunks(2)
                        .zip(lb[pb.binds.clone()].chunks(2))
                        .all(|(p, q)| p[0] == q[0] && same(p[1], q[1]))
            }
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => {
                self.same_mod_binders_at(ex[1], ey[1], depth + 1)
            }
            tk::ARRAY => ex[2] == ey[2] && self.same_mod_binders_at(ex[1], ey[1], depth + 1),
            tk::ADT
            | tk::FN_DEF
            | tk::CLOSURE
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => ex[1] == ey[1] && lists(ex[2], ey[2]),
            _ => false,
        }
    }

    /// Flags a pass over all entries would change (0 when the one-pass fix-up of `from_view` was enough).
    pub fn flag_fixups_left(&self) -> usize {
        (1..self.ents.len())
            .filter(|&i| self.ents[i][3] != self.flags_for(self.ents[i][0], self.ents[i][1], self.ents[i][2]))
            .count()
    }
}
