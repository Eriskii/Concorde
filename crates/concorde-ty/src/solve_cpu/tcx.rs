//! The CPU type interner of the solver: a mutable copy of the GPU tables (entries and list pool), extended in place.
//! Ids of types the GPU made are unchanged, so everything T1 and T2 produced stays valid. Equal types have equal ids.

use crate::consts::{CONST_TAG, EMPTY_LIST, UNSET, ck, tf, tk};
use crate::interner::{TcxView, TyView, own_flags};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::{Arc, Mutex};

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

/// The key of a list in the interner's list map: its length and elements, packed 2× `u32` per `u64` CRC32C word
/// (equal keys are compared: `lmore`).
#[inline]
fn list_hash(elems: &[u32]) -> u64 {
    let mut h = concorde_cpu::Fx::default();
    let n = elems.len();
    match n {
        1 => h.write_u64((1u64 << 32) | (elems[0] as u64)),
        2 => {
            h.write_u64((elems[0] as u64) | ((elems[1] as u64) << 32));
            h.write_u32(2);
        }
        _ => {
            h.write_usize(n);
            let mut chunks = elems.chunks_exact(2);
            for c in &mut chunks {
                h.write_u64((c[0] as u64) | ((c[1] as u64) << 32));
            }
            if let Some(&tail) = chunks.remainder().first() {
                h.write_u32(tail);
            }
        }
    }
    h.finish()
}

/// Type interner lookup key `(kind, a, b)` hashed as 1× `u64` + 1× `u32` (2 CRC32C ops instead of 3).
#[derive(Clone, Copy, PartialEq, Eq)]
struct TyKey(u32, u32, u32);

impl Hash for TyKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64((self.0 as u64) | ((self.1 as u64) << 32));
        state.write_u32(self.2);
    }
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
    tmap: FxMap<TyKey, u32>,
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

    /// Merges another `Maps` into `self` in-place (preserving existing entries on key collision).
    fn merge(&mut self, other: &Maps) {
        let work = other.tmap.len() + other.lmap.len();
        if work >= 8192 && concorde_cpu::Capabilities::global().cpu_threads >= 3 {
            let tmap = &mut self.tmap;
            let lmap = &mut self.lmap;
            let lmore = &mut self.lmore;
            std::thread::scope(|sc| {
                let h = sc.spawn(move || {
                    tmap.reserve(other.tmap.len());
                    for (&k, &v) in &other.tmap {
                        tmap.entry(k).or_insert(v);
                    }
                });
                lmap.reserve(other.lmap.len());
                for (&h, &id) in &other.lmap {
                    match lmap.entry(h) {
                        std::collections::hash_map::Entry::Vacant(v) => {
                            v.insert(id);
                        }
                        std::collections::hash_map::Entry::Occupied(_) => lmore.entry(h).or_default().push(id),
                    }
                }
                for (&h, ids) in &other.lmore {
                    for &id in ids {
                        match lmap.entry(h) {
                            std::collections::hash_map::Entry::Vacant(v) => {
                                v.insert(id);
                            }
                            std::collections::hash_map::Entry::Occupied(_) => lmore.entry(h).or_default().push(id),
                        }
                    }
                }
                h.join().unwrap();
            });
            return;
        }
        self.tmap.reserve(other.tmap.len());
        for (&k, &v) in &other.tmap {
            self.tmap.entry(k).or_insert(v);
        }
        self.lmap.reserve(other.lmap.len());
        for (&h, &id) in &other.lmap {
            self.add_list(h, id);
        }
        for (&h, ids) in &other.lmore {
            for &id in ids {
                self.add_list(h, id);
            }
        }
    }
}

/// The maps of one stretch of an interner, frozen and shared read-only by every copy made since: a check worker, an env
/// worker or a lowering shard reads the shared tables instead of copying them, and adds what it interns to maps of its
/// own.
struct Layer {
    maps: Maps,
}

/// Cached frozen snapshot for `Tcx::clone` when `self` has unfrozen `own_*` additions.
struct Snap {
    ents: Arc<[[u32; 4]]>,
    pool: Arc<[u32]>,
    layer: Option<Arc<Layer>>,
}

pub struct Tcx {
    base_ents: Arc<[[u32; 4]]>,
    own_ents: Vec<[u32; 4]>,
    base_pool: Arc<[u32]>,
    own_pool: Vec<u32>,
    /// The frozen maps of the prefix this interner was copied from, oldest first, and those of what it added since
    /// (`own`). Each layer holds only keys the ones before it lack, and they are looked up in order, so ids are those
    /// one map over everything would give.
    layers: Vec<Arc<Layer>>,
    own: Maps,
    /// Frozen tables + maps for unfrozen `clone` calls, made once per `(n_ents, pool_len)`.
    snap: Mutex<Option<Snap>>,
    /// Buffers `fold` reuses.
    pub(crate) scratch: super::fold::FoldScratch,
    /// `infer(v, class)` for classes 0..3 by variable (0: not made yet), so the variable of every node of a chunk is
    /// found without hashing.
    infer_ids: Vec<[u32; 3]>,
    /// Build-wide 64-stripe goal cache shared across frozen clones (check workers + lowering shards).
    pub(crate) shared_goals: Arc<super::shared_cache::SharedGoalCache>,
    /// Whether any frozen layer in `layers` holds a `tk::INFER` entry (false on normal header-lowered bases,
    /// letting `mk(tk::INFER, ..)` skip probing the large frozen `layers` maps).
    layers_have_infer: bool,
    /// Whether `own_ents` holds a `tk::INFER` entry (folded into `layers_have_infer` on `freeze`/`clone`).
    own_has_infer: bool,
    /// Revealed `ck::UNEVAL -> ck::VALUE` const mappings (`CONST_TAG | list_id`) populated by `Solver::reveal_const`.
    pub(crate) revealed_consts: FxMap<u32, u32>,
}

impl Clone for Tcx {
    /// Shares this interner's frozen tables and hash maps via `Arc` (0-byte copy when frozen), starting with empty
    /// `own_*` extensions.
    fn clone(&self) -> Tcx {
        let (base_ents, base_pool, layers, shared_goals, layers_have_infer) =
            if self.own_ents.is_empty() && self.own_pool.is_empty() && self.own.is_empty() {
                (
                    Arc::clone(&self.base_ents),
                    Arc::clone(&self.base_pool),
                    self.layers.clone(),
                    Arc::clone(&self.shared_goals),
                    self.layers_have_infer,
                )
            } else {
                let (n_ents, pool_len) = (self.n_ents(), self.pool_len());
                let mut g = self.snap.lock().unwrap_or_else(|e| e.into_inner());
                let snap = match g.as_ref() {
                    Some(s) if s.ents.len() == n_ents && s.pool.len() == pool_len => s,
                    _ => {
                        let ents = if self.own_ents.is_empty() {
                            Arc::clone(&self.base_ents)
                        } else {
                            concat_to_arc(&self.base_ents, &self.own_ents)
                        };
                        let pool = if self.own_pool.is_empty() {
                            Arc::clone(&self.base_pool)
                        } else {
                            concat_to_arc(&self.base_pool, &self.own_pool)
                        };
                        let layer = (!self.own.is_empty()).then(|| Arc::new(Layer { maps: self.own.clone() }));
                        g.insert(Snap { ents, pool, layer })
                    }
                };
                let mut layers = self.layers.clone();
                if let Some(l) = &snap.layer {
                    layers.push(Arc::clone(l));
                }
                // Unfrozen clone snapshots private `own_*` entries that other workers lack: isolate its shared cache.
                (
                    Arc::clone(&snap.ents),
                    Arc::clone(&snap.pool),
                    layers,
                    Arc::new(super::shared_cache::SharedGoalCache::new()),
                    self.layers_have_infer || self.own_has_infer,
                )
            };
        Tcx {
            base_ents,
            own_ents: Vec::new(),
            base_pool,
            own_pool: Vec::new(),
            layers,
            own: Maps::default(),
            snap: Mutex::new(None),
            scratch: Default::default(),
            infer_ids: self.infer_ids.clone(),
            shared_goals,
            layers_have_infer,
            own_has_infer: false,
            revealed_consts: self.revealed_consts.clone(),
        }
    }
}

impl Tcx {
    /// Copies the GPU interner into frozen shared `Arc` base tables. Flags are recomputed so that consts count (a const
    /// parameter is `HAS_PARAM`).
    pub fn from_view(v: TyView<'_>, pool_words: usize) -> Tcx {
        Self::from_slices(&v.ents[..v.n_types], &v.pool[..pool_words.max(1)], true)
    }

    /// Builds a frozen `Tcx` from already-validated tables whose `e[3]` flags are already computed (e.g. `CheckedPack`
    /// deserialization), skipping the redundant `compute_all_flags` pass while building `tmap`/`lmap` in parallel.
    pub fn from_frozen_tables(ents: &[[u32; 4]], pool: &[u32]) -> Tcx {
        Self::from_slices(ents, if pool.is_empty() { &[0] } else { pool }, false)
    }

    fn from_slices(src_ents: &[[u32; 4]], src_pool: &[u32], recompute_flags: bool) -> Tcx {
        let n = src_ents.len();
        let build_tmap = |ents: &[[u32; 4]]| {
            let mut tmap = FxMap::default();
            // 1.25x headroom keeps hashbrown's load factor <= ~70% across ~500k–1M types & millions of `mk` probes.
            tmap.reserve(ents.len().saturating_add(ents.len() >> 2));
            let mut has_infer = false;
            for (id, e) in ents.iter().enumerate().skip(1) {
                if e[0] == tk::INFER {
                    has_infer = true;
                }
                tmap.entry(TyKey(e[0], e[1], e[2])).or_insert(id as u32);
            }
            (tmap, has_infer)
        };
        let build_lmap = |pool: &[u32]| {
            let mut lmap: FxMap<u64, u32> = FxMap::default();
            let mut lmore: FxMap<u64, Vec<u32>> = FxMap::default();
            // Average list length is ~1.5–2.2 words (`[len, elems..]`); reserving `pool.len() / 2` avoids mid-build rehash.
            lmap.reserve((pool.len() / 2).max(16));
            let mut p = 0usize;
            while p < pool.len() {
                let len = pool[p] as usize;
                if p + 1 + len > pool.len() {
                    break;
                }
                let slice = &pool[p + 1..p + 1 + len];
                let h = list_hash(slice);
                let id = p as u32 + 1;
                match lmap.entry(h) {
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        slot.insert(id);
                    }
                    std::collections::hash_map::Entry::Occupied(occ) => {
                        let first = *occ.get() as usize;
                        let flen = pool[first - 1] as usize;
                        if &pool[first..first + flen] != slice {
                            let more = lmore.entry(h).or_default();
                            if !more.iter().any(|&m| {
                                let m = m as usize;
                                let ml = pool[m - 1] as usize;
                                &pool[m..m + ml] == slice
                            }) {
                                more.push(id);
                            }
                        }
                    }
                }
                p += len + 1;
            }
            (lmap, lmore)
        };
        let build_ents = |src: &[[u32; 4]], pool: &[u32]| {
            // Single allocation: copy once into `Arc` and fill `e[3]` (flags) in place without a second copy.
            let mut ents: Arc<[[u32; 4]]> = Arc::from(src);
            if recompute_flags
                && let Some(s) = Arc::get_mut(&mut ents)
            {
                compute_all_flags(s, pool);
            }
            ents
        };
        let (base_ents, base_pool, (tmap, layers_have_infer), (lmap, lmore)) =
            if n >= 4096 && concorde_cpu::Capabilities::global().cpu_threads >= 3 {
                std::thread::scope(|sc| {
                    let h_l = sc.spawn(|| {
                        let bp: Arc<[u32]> = Arc::from(src_pool);
                        let lm = build_lmap(&bp);
                        (bp, lm)
                    });
                    let h_t = sc.spawn(|| build_tmap(src_ents));
                    let be = build_ents(src_ents, src_pool);
                    let (bp, lm) = h_l.join().unwrap();
                    (be, bp, h_t.join().unwrap(), lm)
                })
            } else {
                let bp: Arc<[u32]> = Arc::from(src_pool);
                let lm = build_lmap(&bp);
                (build_ents(src_ents, &bp), bp, build_tmap(src_ents), lm)
            };
        Tcx {
            base_ents,
            own_ents: Vec::new(),
            base_pool,
            own_pool: Vec::new(),
            layers: if tmap.is_empty() && lmap.is_empty() {
                Vec::new()
            } else {
                vec![Arc::new(Layer { maps: Maps { tmap, lmap, lmore } })]
            },
            own: Maps::default(),
            snap: Mutex::new(None),
            scratch: Default::default(),
            infer_ids: Vec::new(),
            shared_goals: Arc::new(super::shared_cache::SharedGoalCache::new()),
            layers_have_infer,
            own_has_infer: false,
            revealed_consts: FxMap::default(),
        }
    }

    /// Resolves a `ck::UNEVAL` const (`CONST_TAG | list_id`) to its revealed concrete value if registered via
    /// `Solver::reveal_const`, otherwise returns `c` unchanged.
    #[inline]
    pub(crate) fn resolve_const(&self, c: u32) -> u32 {
        if self.revealed_consts.is_empty() {
            return c;
        }
        self.revealed_consts.get(&c).copied().unwrap_or(c)
    }

    pub fn view(&self) -> TcxView<'_> {
        TcxView {
            base_ents: &self.base_ents,
            own_ents: &self.own_ents,
            base_pool: &self.base_pool,
            own_pool: &self.own_pool,
            n_types: self.n_ents(),
        }
    }

    #[inline]
    pub fn n_ents(&self) -> usize {
        self.base_ents.len() + self.own_ents.len()
    }

    #[inline]
    pub fn pool_len(&self) -> usize {
        self.base_pool.len() + self.own_pool.len()
    }

    /// True when all entries, list-pool words, and interner maps live in shared frozen `Arc` storage (`clone()` is O(1)).
    #[inline]
    pub fn is_frozen(&self) -> bool {
        self.own_ents.is_empty() && self.own_pool.is_empty() && self.own.is_empty()
    }

    /// Returns shared contiguous `(ents, pool)` table snapshots for read-only consumers (e.g. borrowck) without cloning
    /// hash maps or allocating a `SharedGoalCache`: O(1) `Arc::clone` when `own_ents`/`own_pool` are empty.
    pub fn frozen_tables(&self) -> (Arc<[[u32; 4]]>, Arc<[u32]>) {
        let ents = if self.own_ents.is_empty() {
            Arc::clone(&self.base_ents)
        } else {
            concat_to_arc(&self.base_ents, &self.own_ents)
        };
        let pool = if self.own_pool.is_empty() {
            Arc::clone(&self.base_pool)
        } else {
            concat_to_arc(&self.base_pool, &self.own_pool)
        };
        (ents, pool)
    }

    /// Whether type (or tagged const) `t` lives strictly inside the immutable frozen base tables (valid across every
    /// clone of this `Tcx`).
    #[inline]
    pub fn is_base_ty(&self, t: u32) -> bool {
        if t == 0 || t == UNSET {
            return true;
        }
        if t & CONST_TAG != 0 {
            self.is_base_list(t & !CONST_TAG)
        } else {
            (t as usize) < self.base_ents.len()
        }
    }

    /// Whether list `l` lives strictly inside the immutable frozen base list pool (valid across every clone).
    #[inline]
    pub fn is_base_list(&self, l: u32) -> bool {
        l == 0 || l == UNSET || (l as usize) <= self.base_pool.len()
    }

    #[inline]
    pub fn ent(&self, t: u32) -> [u32; 4] {
        let i = t as usize;
        let bl = self.base_ents.len();
        if i < bl { self.base_ents[i] } else { self.own_ents[i - bl] }
    }

    #[inline]
    pub fn kind(&self, t: u32) -> u32 {
        self.ent(t)[0]
    }

    #[inline]
    pub fn flags(&self, t: u32) -> u32 {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 { 0 } else { self.ent(t)[3] }
    }

    #[inline]
    pub fn list(&self, id: u32) -> &[u32] {
        let i = id as usize;
        let bl = self.base_pool.len();
        if i <= bl {
            let len = self.base_pool[i - 1] as usize;
            &self.base_pool[i..i + len]
        } else {
            let o = i - bl;
            let len = self.own_pool[o - 1] as usize;
            &self.own_pool[o..o + len]
        }
    }

    /// Copy of entries `[start..n_ents()]`.
    pub fn ents_from(&self, start: usize) -> Vec<[u32; 4]> {
        copy_from(&self.base_ents, &self.own_ents, start)
    }

    /// Copy of pool words `[start..pool_len()]`.
    pub fn pool_from(&self, start: usize) -> Vec<u32> {
        copy_from(&self.base_pool, &self.own_pool, start)
    }

    /// Materializes the full entries `Vec` (for rare offline callers).
    pub fn to_ents_vec(&self) -> Vec<[u32; 4]> {
        self.ents_from(0)
    }

    /// Materializes the full list-pool `Vec` (for rare offline callers).
    pub fn to_pool_vec(&self) -> Vec<u32> {
        self.pool_from(0)
    }

    /// Hashes all entries and pool words identically to `Vec::hash` (`&[[u32; 4]]::hash` and `&[u32]::hash`).
    pub fn hash_tables<H: Hasher>(&self, h_ents: &mut H, h_pool: &mut H) {
        h_ents.write_usize(self.n_ents());
        Hash::hash_slice(&self.base_ents, h_ents);
        Hash::hash_slice(&self.own_ents, h_ents);
        h_pool.write_usize(self.pool_len());
        Hash::hash_slice(&self.base_pool, h_pool);
        Hash::hash_slice(&self.own_pool, h_pool);
    }

    pub fn intern_list(&mut self, elems: &[u32]) -> u32 {
        self.intern_list_with(elems, false)
    }

    /// Interns an argument list (types and tagged consts): skips probing frozen `layers` whenever any element was
    /// created after freezing (`>= base_ents.len()` or const `> base_pool.len()`).
    pub(crate) fn intern_args_list(&mut self, elems: &[u32]) -> u32 {
        let base_ents = self.base_ents.len();
        let base_pool = self.base_pool.len();
        let own_only = elems.iter().any(|&e| {
            if e == UNSET {
                false
            } else if e & CONST_TAG != 0 {
                ((e & !CONST_TAG) as usize) > base_pool
            } else {
                (e as usize) >= base_ents
            }
        });
        self.intern_list_with(elems, own_only)
    }

    fn intern_list_with(&mut self, elems: &[u32], skip_layers: bool) -> u32 {
        if elems.is_empty() {
            return EMPTY_LIST;
        }
        let h = list_hash(elems);
        if !skip_layers {
            for l in &self.layers {
                if let Some(id) = self.find_list_in(&l.maps, h, elems) {
                    return id;
                }
            }
        }
        let base_pool = &self.base_pool;
        let own_pool = &mut self.own_pool;
        match self.own.lmap.entry(h) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                own_pool.push(elems.len() as u32);
                let id = (base_pool.len() + own_pool.len()) as u32;
                own_pool.extend_from_slice(elems);
                slot.insert(id);
                id
            }
            std::collections::hash_map::Entry::Occupied(occ) => {
                let first = *occ.get();
                if list_in(base_pool, own_pool, first) == elems {
                    return first;
                }
                let more = self.own.lmore.entry(h).or_default();
                for &m in more.iter() {
                    if list_in(base_pool, own_pool, m) == elems {
                        return m;
                    }
                }
                own_pool.push(elems.len() as u32);
                let id = (base_pool.len() + own_pool.len()) as u32;
                own_pool.extend_from_slice(elems);
                more.push(id);
                id
            }
        }
    }

    /// The list equal to `elems`, if interned (`EMPTY_LIST` for none).
    pub fn lookup_list(&self, elems: &[u32]) -> Option<u32> {
        if elems.is_empty() {
            return Some(EMPTY_LIST);
        }
        self.find_list(list_hash(elems), elems)
    }

    /// The list equal to `elems` (whose `list_hash` is `h`), if interned: in the frozen layers' maps, then in this
    /// interner's own.
    #[inline]
    fn find_list(&self, h: u64, elems: &[u32]) -> Option<u32> {
        for l in &self.layers {
            if let Some(id) = self.find_list_in(&l.maps, h, elems) {
                return Some(id);
            }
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

    /// Freezes this interner's own tables and maps into shared `Arc` storage so subsequent `clone`s copy 0 bytes of
    /// entries/pool/maps. When uniquely owning `layers[0]`, merges all extra layers and `own` in-place so `layers.len()`
    /// collapses to 1 (avoiding multi-layer hash probes on every miss across check, import, and lower).
    pub fn freeze(&mut self) {
        let grew = !self.own_ents.is_empty() || !self.own_pool.is_empty();
        self.layers_have_infer |= self.own_has_infer;
        self.own_has_infer = false;
        let par_tables = grew
            && (self.base_ents.len() + self.own_ents.len() >= 16_384
                || self.base_pool.len() + self.own_pool.len() >= 65_536)
            && concorde_cpu::Capabilities::global().cpu_threads >= 3;
        let merge_maps_fn = |layers: &mut Vec<Arc<Layer>>, own: &mut Maps| {
            if !layers.is_empty() && Arc::strong_count(&layers[0]) == 1 {
                let extra: Vec<Arc<Layer>> = layers.drain(1..).collect();
                let own_taken = std::mem::take(own);
                if let Some(base) = Arc::get_mut(&mut layers[0]) {
                    for l in extra {
                        base.maps.merge(&l.maps);
                    }
                    if !own_taken.is_empty() {
                        base.maps.merge(&own_taken);
                    }
                } else {
                    layers.extend(extra);
                    if !own_taken.is_empty() {
                        layers.push(Arc::new(Layer { maps: own_taken }));
                    }
                }
            } else if !own.is_empty() {
                let maps = std::mem::take(own);
                layers.push(Arc::new(Layer { maps }));
            }
        };
        if par_tables {
            let base_ents = &mut self.base_ents;
            let own_ents = &mut self.own_ents;
            let base_pool = &mut self.base_pool;
            let own_pool = &mut self.own_pool;
            let layers = &mut self.layers;
            let own = &mut self.own;
            std::thread::scope(|sc| {
                let h_ents = sc.spawn(move || merge_arc(base_ents, own_ents));
                let h_pool = sc.spawn(move || merge_arc(base_pool, own_pool));
                merge_maps_fn(layers, own);
                h_ents.join().unwrap();
                h_pool.join().unwrap();
            });
        } else {
            merge_arc(&mut self.base_ents, &mut self.own_ents);
            merge_arc(&mut self.base_pool, &mut self.own_pool);
            merge_maps_fn(&mut self.layers, &mut self.own);
        }
        // If `base_ents`/`base_pool` grew while older clones (e.g. `OnDemand::base_tcx`) still hold this
        // `SharedGoalCache` at the smaller base, isolate a fresh cache so new base IDs never leak into older bases.
        if grew && Arc::strong_count(&self.shared_goals) > 1 {
            self.shared_goals = Arc::new(super::shared_cache::SharedGoalCache::new());
        }
        *self.snap.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// The error const `[ERROR, 0, 0, 0]` (tagged), what a const parameter is instantiated with when its value is
    /// unknown. Unlike the empty list (a header the lowering could not make) it carries no `HAS_ERROR`.
    pub fn error_const(&mut self) -> u32 {
        CONST_TAG | self.intern_list(&[ck::ERROR, 0, 0, 0])
    }

    /// Flags of an argument: a type's flags, or those of a const.
    #[inline]
    pub fn arg_flags(&self, e: u32) -> u32 {
        arg_flags_in(&self.base_ents, &self.own_ents, &self.base_pool, &self.own_pool, e)
    }

    pub fn const_flags(&self, c: u32) -> u32 {
        const_flags_in(&self.base_ents, &self.own_ents, &self.base_pool, &self.own_pool, c)
    }

    /// Finds or creates the type `(kind, a, b)`.
    pub fn mk(&mut self, kind: u32, a: u32, b: u32) -> u32 {
        let key = TyKey(kind, a, b);
        let bl = self.base_ents.len();
        let bp = self.base_pool.len();
        let own_only = match kind {
            tk::INFER => !self.layers_have_infer,
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => a != UNSET && (a as usize) >= bl,
            tk::ARRAY => (a != UNSET && (a as usize) >= bl) || (b != UNSET && (b as usize) > bp),
            tk::TUPLE => a != UNSET && (a as usize) > bp,
            tk::FN_PTR | tk::DYN => (a != UNSET && (a as usize) > bp) || (b != UNSET && (b as usize) > bp),
            tk::FN_DEF
            | tk::CLOSURE
            | tk::ADT
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => b != UNSET && (b as usize) > bp,
            _ => false,
        };
        if !own_only {
            for l in &self.layers {
                if let Some(&id) = l.maps.tmap.get(&key) {
                    return id;
                }
            }
        }
        let base_ents = &self.base_ents;
        let own_ents = &mut self.own_ents;
        let base_pool = &self.base_pool;
        let own_pool = &self.own_pool;
        match self.own.tmap.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let f = flags_for_in(base_ents, own_ents, base_pool, own_pool, kind, a, b);
                let id = (base_ents.len() + own_ents.len()) as u32;
                own_ents.push([kind, a, b, f]);
                slot.insert(id);
                if kind == tk::INFER {
                    self.own_has_infer = true;
                }
                id
            }
        }
    }

    pub fn mk_list_ty(&mut self, kind: u32, a: u32, elems: &[u32]) -> u32 {
        let l = self.intern_args_list(elems);
        self.mk(kind, a, l)
    }

    pub fn adt(&mut self, def: u32, args: &[u32]) -> u32 {
        self.mk_list_ty(tk::ADT, def, args)
    }

    pub fn tuple(&mut self, elems: &[u32]) -> u32 {
        if elems.is_empty() {
            return crate::consts::ty::UNIT;
        }
        let l = self.intern_args_list(elems);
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
        let e = self.ent(t);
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
        (1..self.n_ents())
            .filter(|&i| {
                let e = self.ent(i as u32);
                e[3] != flags_for_in(&self.base_ents, &self.own_ents, &self.base_pool, &self.own_pool, e[0], e[1], e[2])
            })
            .count()
    }
}

#[inline]
fn list_in<'a>(base_pool: &'a [u32], own_pool: &'a [u32], id: u32) -> &'a [u32] {
    let i = id as usize;
    let bl = base_pool.len();
    if i <= bl {
        let len = base_pool[i - 1] as usize;
        &base_pool[i..i + len]
    } else {
        let o = i - bl;
        let len = own_pool[o - 1] as usize;
        &own_pool[o..o + len]
    }
}

#[inline]
fn arg_flags_in(base_ents: &[[u32; 4]], own_ents: &[[u32; 4]], base_pool: &[u32], own_pool: &[u32], e: u32) -> u32 {
    if e == UNSET || e == 0 {
        0
    } else if e & CONST_TAG != 0 {
        const_flags_in(base_ents, own_ents, base_pool, own_pool, e & !CONST_TAG)
    } else {
        let i = e as usize;
        let bl = base_ents.len();
        if i < bl { base_ents[i][3] } else { own_ents[i - bl][3] }
    }
}

fn const_flags_in(base_ents: &[[u32; 4]], own_ents: &[[u32; 4]], base_pool: &[u32], own_pool: &[u32], c: u32) -> u32 {
    let l = list_in(base_pool, own_pool, c);
    // The empty list is the error const (id 0, an argument the header lowering could not make).
    let Some(&kind) = l.first() else { return tf::HAS_ERROR };
    match kind {
        ck::PARAM => tf::HAS_PARAM,
        ck::INFER => tf::HAS_INFER,
        ck::UNEVAL => {
            let mut f = 0;
            if l[2] != 0 && l[2] != UNSET {
                for &e in list_in(base_pool, own_pool, l[2]) {
                    f |= arg_flags_in(base_ents, own_ents, base_pool, own_pool, e);
                }
            }
            f
        }
        _ => 0,
    }
}

fn flags_for_in(
    base_ents: &[[u32; 4]],
    own_ents: &[[u32; 4]],
    base_pool: &[u32],
    own_pool: &[u32],
    kind: u32,
    a: u32,
    b: u32,
) -> u32 {
    let mut f = own_flags(kind);
    let mut or_list = |l: u32, skip: usize| {
        if l != 0 && l != UNSET {
            for &e in &list_in(base_pool, own_pool, l)[skip..] {
                f |= arg_flags_in(base_ents, own_ents, base_pool, own_pool, e);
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
            f |= arg_flags_in(base_ents, own_ents, base_pool, own_pool, a);
            if kind == tk::ARRAY && b != 0 {
                f |= const_flags_in(base_ents, own_ents, base_pool, own_pool, b);
            }
        }
        tk::DYN => {
            let l = list_in(base_pool, own_pool, a);
            let p = dyn_parts(l);
            for &e in &l[p.args] {
                f |= arg_flags_in(base_ents, own_ents, base_pool, own_pool, e);
            }
            for pair in l[p.binds].chunks(2) {
                f |= arg_flags_in(base_ents, own_ents, base_pool, own_pool, pair[1]);
            }
        }
        _ => {}
    }
    f
}

fn pool_slice(pool: &[u32], id: u32) -> &[u32] {
    if id == 0 || id == UNSET {
        return &[];
    }
    let len = pool[id as usize - 1] as usize;
    &pool[id as usize..id as usize + len]
}

fn const_flags_raw(ents: &[[u32; 4]], pool: &[u32], c: u32) -> u32 {
    let l = pool_slice(pool, c);
    let Some(&kind) = l.first() else { return tf::HAS_ERROR };
    match kind {
        ck::PARAM => tf::HAS_PARAM,
        ck::INFER => tf::HAS_INFER,
        ck::UNEVAL => {
            let mut f = 0;
            if l[2] != 0 && l[2] != UNSET {
                for &e in pool_slice(pool, l[2]) {
                    f |= arg_flags_raw(ents, pool, e);
                }
            }
            f
        }
        _ => 0,
    }
}

#[inline]
fn arg_flags_raw(ents: &[[u32; 4]], pool: &[u32], e: u32) -> u32 {
    if e == UNSET || e == 0 {
        0
    } else if e & CONST_TAG != 0 {
        const_flags_raw(ents, pool, e & !CONST_TAG)
    } else {
        ents[e as usize][3]
    }
}

fn compute_all_flags(ents: &mut [[u32; 4]], pool: &[u32]) {
    for id in 1..ents.len() {
        let [kind, a, b, _] = ents[id];
        let mut f = own_flags(kind);
        match kind {
            tk::TUPLE => {
                for &e in pool_slice(pool, a) {
                    f |= arg_flags_raw(ents, pool, e);
                }
            }
            tk::FN_PTR => {
                for &e in pool_slice(pool, a).get(1..).unwrap_or(&[]) {
                    f |= arg_flags_raw(ents, pool, e);
                }
            }
            tk::FN_DEF
            | tk::CLOSURE
            | tk::ADT
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => {
                for &e in pool_slice(pool, b) {
                    f |= arg_flags_raw(ents, pool, e);
                }
            }
            tk::ARRAY | tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => {
                f |= arg_flags_raw(ents, pool, a);
                if kind == tk::ARRAY && b != 0 {
                    f |= const_flags_raw(ents, pool, b);
                }
            }
            tk::DYN => {
                let l = pool_slice(pool, a);
                let p = dyn_parts(l);
                for &e in &l[p.args] {
                    f |= arg_flags_raw(ents, pool, e);
                }
                for pair in l[p.binds].chunks(2) {
                    f |= arg_flags_raw(ents, pool, pair[1]);
                }
            }
            _ => {}
        }
        ents[id][3] = f;
    }
}

fn copy_from<T: Copy>(base: &[T], own: &[T], start: usize) -> Vec<T> {
    let total = base.len() + own.len();
    if start >= total {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(total - start);
    if start < base.len() {
        out.extend_from_slice(&base[start..]);
        out.extend_from_slice(own);
    } else {
        out.extend_from_slice(&own[start - base.len()..]);
    }
    out
}

/// Concatenates `base` and `own` directly into a newly allocated `Arc<[T]>` in one allocation and one copy.
fn concat_to_arc<T: Copy>(base: &[T], own: &[T]) -> Arc<[T]> {
    let total = base.len() + own.len();
    let mut dst = Arc::<[T]>::new_uninit_slice(total);
    let ptr = Arc::get_mut(&mut dst).expect("fresh Arc is unique").as_mut_ptr().cast::<T>();
    // SAFETY: `dst` has capacity `total == base.len() + own.len()`, `base` and `own` are valid non-overlapping slices,
    // and every slot in `0..total` is initialized before `assume_init()`.
    unsafe {
        std::ptr::copy_nonoverlapping(base.as_ptr(), ptr, base.len());
        std::ptr::copy_nonoverlapping(own.as_ptr(), ptr.add(base.len()), own.len());
        dst.assume_init()
    }
}

fn merge_arc<T: Copy>(base: &mut Arc<[T]>, own: &mut Vec<T>) {
    if own.is_empty() {
        return;
    }
    if base.is_empty() {
        *base = Arc::from(std::mem::take(own));
    } else {
        *base = concat_to_arc(base, own);
        *own = Vec::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;

    #[test]
    fn arc_base_zero_copy_and_hash_parity() {
        let mut t = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let a = t.mk(tk::BOOL, 0, 0);
        let l1 = t.intern_list(&[a, a]);
        t.freeze();
        let mut c1 = t.clone();
        let c2 = t.clone();
        assert!(Arc::ptr_eq(&t.base_ents, &c1.base_ents));
        assert!(Arc::ptr_eq(&t.base_pool, &c2.base_pool));
        let b = c1.mk(tk::CHAR, 0, 0);
        let l2 = c1.intern_list(&[a, b]);
        assert_eq!(c1.list(l1), &[a, a]);
        assert_eq!(c1.list(l2), &[a, b]);
        assert_eq!(c1.view().list(l2), &[a, b]);
        assert_eq!(c1.view().ty(b).kind, tk::CHAR);
        let (mut he1, mut hp1) = (DefaultHasher::new(), DefaultHasher::new());
        c1.hash_tables(&mut he1, &mut hp1);
        let (mut he2, mut hp2) = (DefaultHasher::new(), DefaultHasher::new());
        c1.to_ents_vec().hash(&mut he2);
        c1.to_pool_vec().hash(&mut hp2);
        assert_eq!(he1.finish(), he2.finish());
        assert_eq!(hp1.finish(), hp2.finish());
        // Unique-owner `freeze()` collapses stacked layers back to 1 flat layer.
        drop((c1, c2));
        let mut owned = t;
        let extra_ty = owned.mk(tk::STR, 0, 0);
        let extra_list = owned.intern_list(&[a, extra_ty]);
        // Force a 2-layer state via a temporary clone, then drop the clone and freeze.
        let tmp = owned.clone();
        owned.freeze();
        assert_eq!(owned.layers.len(), 2);
        drop(tmp);
        let third_ty = owned.mk(tk::NEVER, 0, 0);
        owned.freeze();
        assert_eq!(owned.layers.len(), 1);
        assert_eq!(owned.mk(tk::BOOL, 0, 0), a);
        assert_eq!(owned.mk(tk::STR, 0, 0), extra_ty);
        assert_eq!(owned.mk(tk::NEVER, 0, 0), third_ty);
        assert_eq!(owned.intern_list(&[a, extra_ty]), extra_list);
    }

    #[test]
    fn own_only_intern_and_from_frozen_tables_dedup_correctly() {
        let mut t = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let u32_ty = t.mk(tk::UINT, 32, 0);
        let base_ref = t.mk(tk::REF, u32_ty, 0);
        t.freeze();
        assert!(!t.layers_have_infer);

        // Fresh infer + compound types skip frozen layers yet still deduplicate in `own`.
        let inf0 = t.infer(0, 0);
        let inf0_dup = t.mk(tk::INFER, 0, 0);
        assert_eq!(inf0, inf0_dup);
        let adt_a = t.adt(7, &[u32_ty, inf0]);
        let adt_b = t.adt(7, &[u32_ty, inf0]);
        assert_eq!(adt_a, adt_b);
        let ref_a = t.mk(tk::REF, adt_a, 0);
        let ref_b = t.mk(tk::REF, adt_b, 0);
        assert_eq!(ref_a, ref_b);
        assert_eq!(t.mk(tk::REF, u32_ty, 0), base_ref);

        // Freezing propagates `layers_have_infer` so subsequent clones find frozen `tk::INFER` entries.
        t.freeze();
        assert!(t.layers_have_infer);
        let mut cloned = t.clone();
        assert_eq!(cloned.mk(tk::INFER, 0, 0), inf0);
        assert_eq!(cloned.adt(7, &[u32_ty, inf0]), adt_a);

        // `from_frozen_tables` preserves flags, dedup, and `layers_have_infer`.
        let ents = t.to_ents_vec();
        let pool = t.to_pool_vec();
        let mut rebuilt = Tcx::from_frozen_tables(&ents, &pool);
        assert!(rebuilt.layers_have_infer);
        assert_eq!(rebuilt.flag_fixups_left(), 0);
        assert_eq!(rebuilt.mk(tk::INFER, 0, 0), inf0);
        assert_eq!(rebuilt.adt(7, &[u32_ty, inf0]), adt_a);
    }

    #[test]
    fn parallel_freeze_and_concat_to_arc_preserve_large_tables_and_dedup() {
        let mut t = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let u8_ty = t.mk(tk::UINT, 8, 0);
        t.freeze();
        // Grow past the 16_384-entry parallel `freeze()` + 8_192-entry parallel `Maps::merge` thresholds.
        let mut adts = Vec::with_capacity(17_000);
        for d in 0..17_000u32 {
            adts.push(t.adt(d + 100, &[u8_ty]));
        }
        // Check `frozen_tables` + unfrozen `clone` (`concat_to_arc`) before freezing.
        let (ents_snap, pool_snap) = t.frozen_tables();
        assert_eq!(ents_snap.len(), t.n_ents());
        assert_eq!(pool_snap.len(), t.pool_len());
        let mut unfrozen_clone = t.clone();
        assert_eq!(unfrozen_clone.adt(100, &[u8_ty]), adts[0]);
        assert_eq!(unfrozen_clone.adt(17_099, &[u8_ty]), adts[16_999]);
        drop(unfrozen_clone);

        // Parallel `freeze()` collapses `own` into `base_ents`/`base_pool`/`layers[0]`.
        t.freeze();
        assert!(t.is_frozen());
        assert_eq!(t.layers.len(), 1);
        assert_eq!(t.flag_fixups_left(), 0);
        for (i, &id) in adts.iter().enumerate() {
            assert_eq!(t.adt(i as u32 + 100, &[u8_ty]), id);
        }
    }
}
