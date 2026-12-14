//! Canonical instance keys, so that the merge can tell when two lowering shards lowered the same instance.
//!
//! A shard's `Key` names types by the ids of its own copy of the interner. Every shard starts from the same copy (the
//! end of phase A), so ids below that prefix (types, and pool offsets of lists and consts) mean the same in every shard;
//! the ones a shard added do not. The canonical form writes prefix ids as they are and spells out what a shard added,
//! field by field (the payload of each type kind as `Tcx::flags_for` reads it). The interner hash-conses types and lists,
//! so a type a shard added is never equal to a prefix type, and two shards' keys are the same instance exactly when
//! their canonical forms are equal. A key whose form cannot be written (an unknown kind, a form longer than `MAX_WORDS`)
//! has none, and is never shared.
//!
//! `decanon` reads a form back into another shard's interner (whose first `Prefix` entries are the same): prefix ids as
//! they are, the rest built with `mk` / `intern_list`: a shard that takes another shard's claim reads its key back this
//! way (`shards/claim.rs`).
//!
//! `type_hash` is the same walk with no prefix at all: a hash of a type's whole structure, which no interner id enters
//! (`TypeId`s).

use crate::inst::{Key, kind};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::{FxMap, dyn_parts};

mod read;
pub use read::decanon;
pub(crate) use read::{OldsIn, decanon_with};

/// Longest canonical form written (words); longer keys are not shared.
const MAX_WORDS: usize = 4096;
/// Longest form `type_hash` writes for one type (its nested types take four words each).
const MAX_HASHED_WORDS: usize = 1 << 20;
/// Deepest nesting of added types followed.
const MAX_DEPTH: u32 = 256;

/// Tags of the canonical form.
mod tag {
    pub const OLD_TY: u32 = 0;
    pub const OLD_POOL: u32 = 1;
    pub const TY: u32 = 2;
    pub const CONST: u32 = 3;
    pub const LIST: u32 = 4;
    pub const FN_SIG: u32 = 5;
    pub const DYN: u32 = 6;
    /// `type_hash` only: a nested type by its hash (four words).
    pub const HASHED: u32 = 7;
    /// A list of plain words (a binder signature, `concorde_ty::binder`).
    pub const WORDS: u32 = 8;
    /// A type the form spelled out before, by its number among the types spelled out so far (in the order they were
    /// finished: a type's parts before it).
    pub const AGAIN: u32 = 9;
}

/// The size of the shared prefix of the shards' interners.
#[derive(Clone, Copy, Debug)]
pub struct Prefix {
    pub types: u32,
    pub pool: u32,
}

impl Prefix {
    pub fn of(tcx: &Tcx) -> Prefix {
        Prefix { types: tcx.n_ents() as u32, pool: tcx.pool_len() as u32 }
    }
}

/// How a canonical form names what it does not spell out: the "old" types and lists (written by id) and the defs.
pub(crate) trait Olds {
    /// `Some(id)`: type `t` (of the interner being read) is written as old, by `id`.
    fn ty(&self, tcx: &Tcx, t: u32) -> Option<u32>;
    /// `Some(id)`: list `l` (a const without its tag), read as `lk`, is written as old, by `id`.
    fn list(&self, tcx: &Tcx, l: u32, lk: Lk) -> Option<u32>;
    /// The def `d` as the form writes it (`None`: the key has no form).
    fn def(&self, d: u32) -> Option<u32>;
}

/// How the elements of a list are read (a list's meaning: `remap.rs`'s `Lk`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Lk {
    Args,
    FnPtr,
    Dyn,
    Words,
    Const,
}

/// The shards' own forms: the ids of a shared prefix of their interners are old.
impl Olds for Prefix {
    #[inline]
    fn ty(&self, _: &Tcx, t: u32) -> Option<u32> {
        (t == UNSET || t < self.types).then_some(t)
    }

    #[inline]
    fn list(&self, _: &Tcx, l: u32, _: Lk) -> Option<u32> {
        (l == 0 || l == UNSET || l < self.pool).then_some(l)
    }

    #[inline]
    fn def(&self, d: u32) -> Option<u32> {
        Some(d)
    }
}

struct W<'a, 'm, O: Olds> {
    tcx: &'a Tcx,
    o: &'a O,
    out: Vec<u32>,
    /// The types spelled out so far, numbered in the order they were finished (`tag::AGAIN`): a type met again is
    /// written as its number, so a key whose types repeat a part (rayon's nested closures) stays short. Not for
    /// `type_hash`, whose nested types go in by hash.
    again: FxMap<u32, u32>,
    /// `type_hash`: the hashes of the types seen so far. Every type below the one being written (the first `ty` call,
    /// while `top` is set) goes in by its hash.
    hashes: Option<&'m mut FxMap<u32, u128>>,
    top: bool,
}

impl<O: Olds> W<'_, '_, O> {
    fn push(&mut self, w: u32) -> Option<()> {
        let max = if self.hashes.is_some() { MAX_HASHED_WORDS } else { MAX_WORDS };
        (self.out.len() < max).then(|| self.out.push(w))
    }

    fn arg(&mut self, e: u32, d: u32) -> Option<()> {
        if e != UNSET && e & CONST_TAG != 0 { self.konst(e & !CONST_TAG, d) } else { self.ty(e, d) }
    }

    fn ty(&mut self, t: u32, d: u32) -> Option<()> {
        if let Some(o) = self.o.ty(self.tcx, t) {
            self.push(tag::OLD_TY)?;
            return self.push(o);
        }
        if d > MAX_DEPTH || t as usize >= self.tcx.n_ents() {
            return None;
        }
        if !std::mem::replace(&mut self.top, false)
            && let Some(hs) = self.hashes.as_deref_mut()
        {
            let h = hash_at(self.tcx, t, d, hs)?;
            self.push(tag::HASHED)?;
            for i in 0..4 {
                self.push((h >> (32 * i)) as u32)?;
            }
            return Some(());
        }
        if self.hashes.is_none()
            && let Some(&n) = self.again.get(&t)
        {
            self.push(tag::AGAIN)?;
            return self.push(n);
        }
        self.ty_parts(t, d)?;
        if self.hashes.is_none() {
            let n = self.again.len() as u32;
            self.again.insert(t, n);
        }
        Some(())
    }

    /// Type `t` spelled out: its kind and payload.
    fn ty_parts(&mut self, t: u32, d: u32) -> Option<()> {
        let [k, a, b, _] = self.tcx.ent(t);
        self.push(tag::TY)?;
        self.push(k)?;
        match k {
            tk::FOREIGN => {
                self.push(self.o.def(a)?)?;
                self.push(b)
            }
            tk::BOOL..=tk::FLOAT | tk::PARAM | tk::INFER | tk::ERROR => {
                self.push(a)?;
                self.push(b)
            }
            tk::TUPLE => {
                self.list(a, d)?;
                self.push(b)
            }
            tk::ARRAY => {
                self.arg(a, d + 1)?;
                if b == 0 { self.push(0) } else { self.konst(b, d + 1) }
            }
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => {
                self.arg(a, d + 1)?;
                self.push(b)
            }
            tk::FN_DEF
            | tk::CLOSURE
            | tk::ADT
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => {
                self.push(self.o.def(a)?)?;
                self.list(b, d)
            }
            tk::FN_PTR => {
                self.fn_sig(a, d)?;
                self.words(b)
            }
            tk::DYN => {
                self.dyn_list(a, d)?;
                self.words(b)
            }
            _ => None,
        }
    }

    /// List `l` (read as `lk`) as old, if it is (`Olds::list`).
    fn old_list(&mut self, l: u32, lk: Lk) -> Option<bool> {
        match self.o.list(self.tcx, l, lk) {
            Some(o) => {
                self.push(tag::OLD_POOL)?;
                self.push(o)?;
                Some(true)
            }
            None => Some(false),
        }
    }

    /// A list of plain words, or 0 (a binder signature: `for<'a> fn(&'a u8)` and `fn(&'static u8)` differ only there).
    fn words(&mut self, l: u32) -> Option<()> {
        if self.old_list(l, Lk::Words)? {
            return Some(());
        }
        let elems = self.tcx.list(l).to_vec();
        self.push(tag::WORDS)?;
        self.push(elems.len() as u32)?;
        for e in elems {
            self.push(e)?;
        }
        Some(())
    }

    /// A list of generic arguments.
    fn list(&mut self, l: u32, d: u32) -> Option<()> {
        if self.old_list(l, Lk::Args)? {
            return Some(());
        }
        let elems = self.tcx.list(l).to_vec();
        self.push(tag::LIST)?;
        self.push(elems.len() as u32)?;
        for e in elems {
            self.arg(e, d + 1)?;
        }
        Some(())
    }

    /// `[header, inputs.., output]`.
    fn fn_sig(&mut self, l: u32, d: u32) -> Option<()> {
        if self.old_list(l, Lk::FnPtr)? {
            return Some(());
        }
        let elems = self.tcx.list(l).to_vec();
        self.push(tag::FN_SIG)?;
        self.push(elems.len() as u32)?;
        let (&header, rest) = elems.split_first()?;
        self.push(header)?;
        for e in rest.iter().copied() {
            self.arg(e, d + 1)?;
        }
        Some(())
    }

    /// `[principal, n, autos.., n, args.., n, (assoc item, arg)..]`.
    fn dyn_list(&mut self, l: u32, d: u32) -> Option<()> {
        if self.old_list(l, Lk::Dyn)? {
            return Some(());
        }
        let elems = self.tcx.list(l).to_vec();
        if elems.len() < 4 {
            return None;
        }
        let parts = dyn_parts(&elems);
        if parts.binds.end > elems.len() {
            return None;
        }
        self.push(tag::DYN)?;
        self.push(elems.len() as u32)?;
        // The principal trait and the auto traits are defs; the counts are not.
        for (j, &w) in elems[..parts.args.start].iter().enumerate() {
            let def = j == 0 || (j >= 2 && j + 1 < parts.args.start);
            self.push(if def { self.o.def(w)? } else { w })?;
        }
        for &e in &elems[parts.args.clone()] {
            self.arg(e, d + 1)?;
        }
        self.push(elems[parts.args.end])?;
        for pair in elems[parts.binds].chunks(2) {
            self.push(self.o.def(pair[0])?)?;
            self.arg(pair[1], d + 1)?;
        }
        Some(())
    }

    /// A const (`CONST_TAG` stripped): `[VALUE, type, lo, hi]`, `[PARAM, index, name, 0]`, `[UNEVAL, node, args, 0]`,
    /// `[ERROR, reason, 0, 0]`.
    fn konst(&mut self, c: u32, d: u32) -> Option<()> {
        if self.old_list(c, Lk::Const)? {
            return Some(());
        }
        let l = self.tcx.list(c).to_vec();
        self.push(tag::CONST)?;
        self.push(l.len() as u32)?;
        let (&k, rest) = l.split_first()?;
        self.push(k)?;
        match k {
            ck::VALUE => {
                self.ty(*rest.first()?, d + 1)?;
                for &w in &rest[1..] {
                    self.push(w)?;
                }
                Some(())
            }
            ck::UNEVAL => {
                let (&node, more) = rest.split_first()?;
                self.push(node)?;
                let (&args, tail) = more.split_first()?;
                if args == 0 || args == UNSET {
                    self.push(args)?
                } else {
                    self.list(args, d)?
                }
                for &w in tail {
                    self.push(w)?;
                }
                Some(())
            }
            ck::PARAM | ck::ERROR => {
                for &w in rest {
                    self.push(w)?;
                }
                Some(())
            }
            _ => None,
        }
    }
}

/// The canonical form of `key` (named in `tcx`, whose first `p` entries every shard shares), or `None` if it has none.
pub fn canon_key(tcx: &Tcx, p: Prefix, key: &Key) -> Option<Vec<u32>> {
    canon_key_with(tcx, &p, key)
}

/// Writes the canonical form of `key` into `out` (reusing `out` and `again` across calls to avoid per-key allocations),
/// returning `true` when `key` has a canonical form.
pub(crate) fn canon_key_into(
    tcx: &Tcx,
    p: Prefix,
    key: &Key,
    out: &mut Vec<u32>,
    again: &mut FxMap<u32, u32>,
) -> bool {
    out.clear();
    again.clear();
    let mut w = W {
        tcx,
        o: &p,
        out: std::mem::take(out),
        again: std::mem::take(again),
        hashes: None,
        top: false,
    };
    let ok = write_key(&mut w, key).is_some();
    *out = w.out;
    *again = w.again;
    ok
}

/// Writes the canonical form of concrete type `t` into `out` (reusing `out` and `again`), returning `true` on success.
pub(crate) fn canon_ty_into(
    tcx: &Tcx,
    p: Prefix,
    t: u32,
    out: &mut Vec<u32>,
    again: &mut FxMap<u32, u32>,
) -> bool {
    out.clear();
    again.clear();
    let mut w = W {
        tcx,
        o: &p,
        out: std::mem::take(out),
        again: std::mem::take(again),
        hashes: None,
        top: false,
    };
    let ok = w.ty(t, 0).is_some();
    *out = w.out;
    *again = w.again;
    ok
}

/// `canon_key` with the old ids and the defs named by `o` (`prior.rs`: a key of one world in the terms of another's
/// forms).
pub(crate) fn canon_key_with<O: Olds>(tcx: &Tcx, o: &O, key: &Key) -> Option<Vec<u32>> {
    let mut w = W {
        tcx,
        o,
        out: Vec::with_capacity(4 + key.args.len() * 2),
        again: FxMap::default(),
        hashes: None,
        top: false,
    };
    write_key(&mut w, key)?;
    Some(w.out)
}

fn write_key<O: Olds>(w: &mut W<'_, '_, O>, key: &Key) -> Option<()> {
    // The kind, and above it whether another crate's overflow checks instantiated it (`Key::inh`).
    w.push(key.kind as u32 | (key.inh as u32) << 8)?;
    match key.kind {
        kind::ITEM
        | kind::CLOSURE
        | kind::CTOR
        | kind::REIFY
        | kind::ONCE
        | kind::CORO
        | kind::CORO_SHIM
        | kind::TRACK
        | kind::VSHIM
        | kind::VIRT
        | kind::CORO_MOVE
        | kind::CORO_MOVE_SHIM => w.push(w.o.def(key.def)?)?,
        kind::DROP => w.ty(key.def, 0)?,
        _ => return None,
    }
    w.push(key.args.len() as u32)?;
    for &e in &key.args {
        w.arg(e, 0)?;
    }
    Some(())
}

/// A hash of type `t`'s structure: its kind and payload with every nested type, list and const spelled out (each
/// nested type by its own hash), so no interner id enters it. Equal types (one id in an interner, which hash-conses)
/// hash equally whatever ids the interner gave them and in every shard; distinct ones collide with negligible
/// probability (128 bits). A `TypeId`: unique per type, the same on every run and in every shard. A type with no form (an
/// unknown kind, nested deeper than `MAX_DEPTH`) hashes its id instead, with the top bit set.
pub fn type_hash(tcx: &Tcx, t: u32) -> u128 {
    let mut hs = FxMap::default();
    hash_at(tcx, t, 0, &mut hs).unwrap_or(1 << 127 | t as u128)
}

fn hash_at(tcx: &Tcx, t: u32, d: u32, hs: &mut FxMap<u32, u128>) -> Option<u128> {
    if let Some(&h) = hs.get(&t) {
        return Some(h);
    }
    let none = Prefix { types: 0, pool: 0 };
    let mut w = W { tcx, o: &none, out: vec![], again: FxMap::default(), hashes: Some(&mut *hs), top: true };
    w.ty(t, d)?;
    let h = words_hash(&w.out);
    hs.insert(t, h);
    Some(h)
}

/// 128 bits of hash over `words`: two SipHash runs with fixed, different keys.
fn words_hash(words: &[u32]) -> u128 {
    use std::hash::Hasher;
    let half = |seed: u64| {
        #[allow(deprecated)]
        let mut h = std::hash::SipHasher::new_with_keys(seed, !seed);
        for &w in words {
            h.write_u32(w);
        }
        h.write_usize(words.len());
        h.finish()
    };
    (half(0x9e37_79b9_7f4a_7c15) as u128) << 64 | half(0x6a09_e667_f3bc_c909) as u128
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_ty::interner::TyView;

    /// A base interner with `bool`, `u8` and `usize`.
    fn base() -> Tcx {
        let ents = [[0; 4], [tk::BOOL, 0, 0, 0], [tk::UINT, 0, 0, 0], [tk::UINT, 5, 0, 0]];
        Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1)
    }

    /// Keys over types one shard added (ADT, references, a const-length array, a fn pointer, a tuple, a dyn type, an
    /// unevaluated const) are read back into another shard's interner as the same instance.
    #[test]
    fn decanon_reads_back_what_canon_writes() {
        let b = base();
        let p = Prefix::of(&b);
        let (mut x, mut y) = (b.clone(), b.clone());
        // Something only `y` has, so its new ids differ from `x`'s.
        let _ = y.mk(tk::SLICE, 1, 0);
        let r = x.mk(tk::REF, 2, 0);
        let len = x.intern_list(&[ck::VALUE, 3, 16, 0]);
        let arr = x.mk(tk::ARRAY, r, len);
        let adt = x.adt(700, &[arr, 1]);
        let unev = x.intern_list(&[ck::UNEVAL, 41, 0, 7]);
        let tup = x.tuple(&[adt, CONST_TAG | unev]);
        let sig = x.intern_list(&[0, tup, 3]);
        let fp = x.mk(tk::FN_PTR, sig, 0);
        let dl = x.intern_list(&[90, 1, 91, 1, adt, 1, 92, fp]);
        let dy = x.mk(tk::DYN, dl, 0);
        let keys = [
            Key::item(12, vec![fp, dy, 3]),
            Key::new(kind::DROP, dy, vec![]),
            Key::new(kind::CLOSURE, 5, vec![tup, CONST_TAG | len]),
            Key::item(13, vec![]),
        ];
        for k in &keys {
            let f = canon_key(&x, p, k).expect("form");
            let back = decanon(&mut x, &f).expect("read back");
            assert_eq!(&back, k, "the same interner gives the same key");
            let other = decanon(&mut y, &f).expect("read into another shard");
            assert_eq!(canon_key(&y, p, &other).as_ref(), Some(&f), "the same instance in another shard");
        }
        assert!(decanon(&mut y, &[kind::ITEM as u32, 12, 1]).is_none(), "a truncated form");
    }

    /// A type a key repeats is spelled out once and named again after (`tag::AGAIN`); the form is the same in a shard
    /// that interned the types in another order, and reads back there.
    #[test]
    fn repeated_types_are_named_again() {
        let b = base();
        let p = Prefix::of(&b);
        let build = |t: &mut Tcx, flip: bool| {
            if flip {
                let _ = t.mk(tk::PTR_MUT, 2, 0);
            }
            let r = t.mk(tk::REF, 2, 0);
            let adt = t.adt(700, &[r, 1]);
            let inner = t.tuple(&[adt, adt, r]);
            let outer = t.adt(701, &[inner, adt]);
            Key::item(12, vec![outer, inner, adt])
        };
        let (mut x, mut y) = (b.clone(), b.clone());
        let (kx, ky) = (build(&mut x, false), build(&mut y, true));
        assert_ne!(kx, ky, "other ids");
        let (fx, fy) = (canon_key(&x, p, &kx).unwrap(), canon_key(&y, p, &ky).unwrap());
        assert_eq!(fx, fy);
        assert_eq!(fx.iter().filter(|&&w| w == tag::AGAIN).count(), 5, "{fx:?}");
        let mut z = b.clone();
        let _ = z.intern_list(&[7, 7]);
        let back = decanon(&mut z, &fx).expect("read back");
        assert_eq!(canon_key(&z, p, &back), Some(fx));
        let again = canon_key(&x, p, &kx).unwrap();
        assert_eq!(decanon(&mut x, &again), Some(kx));
    }

    /// Fn pointers that differ only in their binder signatures (`for<'a> fn(&'a u8)`, `fn(&'static u8)`) are distinct
    /// instances and `TypeId`s, and their forms read back into another shard.
    #[test]
    fn binder_signatures_are_spelled_out() {
        let b = base();
        let p = Prefix::of(&b);
        let (mut x, mut y) = (b.clone(), b.clone());
        let _ = y.intern_list(&[9, 9, 9]);
        let r = x.mk(tk::REF, 2, 0);
        let sig = x.intern_list(&[0, r, 1]);
        let bound = x.intern_list(&[2 << 8, 0, concorde_ty::binder::R]);
        let (erased, hr) = (x.mk(tk::FN_PTR, sig, 0), x.mk(tk::FN_PTR, sig, bound));
        assert_ne!(type_hash(&x, erased), type_hash(&x, hr));
        let (ke, kh) = (Key::item(12, vec![erased]), Key::item(12, vec![hr]));
        let (fe, fh) = (canon_key(&x, p, &ke).unwrap(), canon_key(&x, p, &kh).unwrap());
        assert_ne!(fe, fh);
        let back = decanon(&mut y, &fh).expect("read into another shard");
        let t = back.args[0];
        assert_eq!(y.list(y.ent(t)[2]), &[2 << 8, 0, concorde_ty::binder::R]);
        assert_eq!(canon_key(&y, p, &back), Some(fh));
    }

    /// The same types interned in another order (other ids, in the prefix or not) hash the same; distinct types do
    /// not.
    #[test]
    fn type_hash_ignores_ids() {
        let build = |t: &mut Tcx, flip: bool| {
            if flip {
                let _ = t.mk(tk::PTR_MUT, 2, 0);
                let _ = t.tuple(&[3, 1]);
            }
            let r = t.mk(tk::REF, 2, 0);
            let len = t.intern_list(&[ck::VALUE, 3, 16, 0]);
            let arr = t.mk(tk::ARRAY, r, len);
            let adt = t.adt(700, &[arr, 1]);
            let tup = t.tuple(&[adt, adt, r]);
            let sig = t.intern_list(&[0, tup, 3]);
            let fp = t.mk(tk::FN_PTR, sig, 0);
            vec![1, 2, r, arr, adt, tup, fp, t.adt(700, &[arr, 2]), t.adt(701, &[arr, 1])]
        };
        let (mut x, mut y) = (base(), base());
        let (a, b) = (build(&mut x, false), build(&mut y, true));
        assert_ne!(a, b, "other ids");
        let ha: Vec<u128> = a.iter().map(|&t| type_hash(&x, t)).collect();
        let hb: Vec<u128> = b.iter().map(|&t| type_hash(&y, t)).collect();
        assert_eq!(ha, hb);
        let distinct: concorde_cpu::FxSet<u128> = ha.iter().copied().collect();
        assert_eq!(distinct.len(), ha.len(), "distinct types, distinct hashes");
    }
}
