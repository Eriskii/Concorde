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
//! they are, the rest built with `mk` / `intern_list`. The rounds of `shards.rs` deal an instance one shard asked for to
//! another this way.
//!
//! `type_hash` is the same walk with no prefix at all: a hash of a type's whole structure, which no interner id enters
//! (`TypeId`s).

use crate::inst::{Key, kind};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::{FxMap, dyn_parts};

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
}

/// The size of the shared prefix of the shards' interners.
#[derive(Clone, Copy, Debug)]
pub struct Prefix {
    pub types: u32,
    pub pool: u32,
}

impl Prefix {
    pub fn of(tcx: &Tcx) -> Prefix {
        Prefix { types: tcx.ents.len() as u32, pool: tcx.pool.len() as u32 }
    }
}

struct W<'a, 'm> {
    tcx: &'a Tcx,
    p: Prefix,
    out: Vec<u32>,
    /// `type_hash`: the hashes of the types seen so far. Every type below the one being written (the first `ty` call,
    /// while `top` is set) goes in by its hash.
    hashes: Option<&'m mut FxMap<u32, u128>>,
    top: bool,
}

impl W<'_, '_> {
    fn push(&mut self, w: u32) -> Option<()> {
        let max = if self.hashes.is_some() { MAX_HASHED_WORDS } else { MAX_WORDS };
        (self.out.len() < max).then(|| self.out.push(w))
    }

    fn arg(&mut self, e: u32, d: u32) -> Option<()> {
        if e != UNSET && e & CONST_TAG != 0 { self.konst(e & !CONST_TAG, d) } else { self.ty(e, d) }
    }

    fn ty(&mut self, t: u32, d: u32) -> Option<()> {
        if t == UNSET || t < self.p.types {
            self.push(tag::OLD_TY)?;
            return self.push(t);
        }
        if d > MAX_DEPTH || t as usize >= self.tcx.ents.len() {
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
        let [k, a, b, _] = self.tcx.ent(t);
        self.push(tag::TY)?;
        self.push(k)?;
        match k {
            tk::BOOL..=tk::FLOAT | tk::FOREIGN | tk::PARAM | tk::INFER | tk::ERROR => {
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
                self.push(a)?;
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

    /// A list of plain words, or 0 (a binder signature: `for<'a> fn(&'a u8)` and `fn(&'static u8)` differ only there).
    fn words(&mut self, l: u32) -> Option<()> {
        if l == 0 || l == UNSET || l < self.p.pool {
            self.push(tag::OLD_POOL)?;
            return self.push(l);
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
        if l == 0 || l == UNSET || l < self.p.pool {
            self.push(tag::OLD_POOL)?;
            return self.push(l);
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
        if l == 0 || l == UNSET || l < self.p.pool {
            self.push(tag::OLD_POOL)?;
            return self.push(l);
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
        if l == 0 || l == UNSET || l < self.p.pool {
            self.push(tag::OLD_POOL)?;
            return self.push(l);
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
        for &w in &elems[..parts.args.start] {
            self.push(w)?;
        }
        for &e in &elems[parts.args.clone()] {
            self.arg(e, d + 1)?;
        }
        self.push(elems[parts.args.end])?;
        for pair in elems[parts.binds].chunks(2) {
            self.push(pair[0])?;
            self.arg(pair[1], d + 1)?;
        }
        Some(())
    }

    /// A const (`CONST_TAG` stripped): `[VALUE, type, lo, hi]`, `[PARAM, index, name, 0]`, `[UNEVAL, node, args, 0]`,
    /// `[ERROR, reason, 0, 0]`.
    fn konst(&mut self, c: u32, d: u32) -> Option<()> {
        if c == 0 || c < self.p.pool {
            self.push(tag::OLD_POOL)?;
            return self.push(c);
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
    let mut w = W { tcx, p, out: Vec::with_capacity(4 + key.args.len() * 2), hashes: None, top: false };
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
        | kind::CORO_MOVE_SHIM => w.push(key.def)?,
        kind::DROP => w.ty(key.def, 0)?,
        _ => return None,
    }
    w.push(key.args.len() as u32)?;
    for &e in &key.args {
        w.arg(e, 0)?;
    }
    Some(w.out)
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
    let mut w = W { tcx, p: Prefix { types: 0, pool: 0 }, out: vec![], hashes: Some(&mut *hs), top: true };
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

/// Reads canonical forms (`canon_key`) back.
struct Rd<'a, 'f> {
    tcx: &'a mut Tcx,
    f: &'f [u32],
    i: usize,
}

impl Rd<'_, '_> {
    fn word(&mut self) -> Option<u32> {
        let w = *self.f.get(self.i)?;
        self.i += 1;
        Some(w)
    }

    fn peek(&self) -> Option<u32> {
        self.f.get(self.i).copied()
    }

    fn arg(&mut self, d: u32) -> Option<u32> {
        match self.peek()? {
            tag::OLD_POOL | tag::CONST => Some(CONST_TAG | self.konst(d)?),
            _ => self.ty(d),
        }
    }

    fn ty(&mut self, d: u32) -> Option<u32> {
        if d > MAX_DEPTH + 1 {
            return None;
        }
        match self.word()? {
            tag::OLD_TY => self.word(),
            tag::TY => {
                let k = self.word()?;
                let (a, b) = match k {
                    tk::BOOL..=tk::FLOAT | tk::FOREIGN | tk::PARAM | tk::INFER | tk::ERROR => {
                        (self.word()?, self.word()?)
                    }
                    tk::TUPLE => (self.list(d)?, self.word()?),
                    tk::ARRAY => {
                        let e = self.arg(d + 1)?;
                        let c = if self.peek()? == 0 {
                            self.i += 1;
                            0
                        } else {
                            self.konst(d + 1)?
                        };
                        (e, c)
                    }
                    tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => (self.arg(d + 1)?, self.word()?),
                    tk::FN_DEF
                    | tk::CLOSURE
                    | tk::ADT
                    | tk::ALIAS_PROJ
                    | tk::ALIAS_OPAQUE
                    | tk::ALIAS_INHERENT
                    | tk::ALIAS_FREE => {
                        let a = self.word()?;
                        (a, self.list(d)?)
                    }
                    tk::FN_PTR => (self.fn_sig(d)?, self.words()?),
                    tk::DYN => (self.dyn_list(d)?, self.words()?),
                    _ => return None,
                };
                Some(self.tcx.mk(k, a, b))
            }
            _ => None,
        }
    }

    fn list(&mut self, d: u32) -> Option<u32> {
        match self.word()? {
            tag::OLD_POOL => self.word(),
            tag::LIST => {
                let n = self.word()? as usize;
                let mut e = Vec::with_capacity(n.min(MAX_WORDS));
                for _ in 0..n {
                    e.push(self.arg(d + 1)?);
                }
                Some(self.tcx.intern_list(&e))
            }
            _ => None,
        }
    }

    fn words(&mut self) -> Option<u32> {
        match self.word()? {
            tag::OLD_POOL => self.word(),
            tag::WORDS => {
                let n = self.word()? as usize;
                let mut e = Vec::with_capacity(n.min(MAX_WORDS));
                for _ in 0..n {
                    e.push(self.word()?);
                }
                Some(self.tcx.intern_list(&e))
            }
            _ => None,
        }
    }

    fn fn_sig(&mut self, d: u32) -> Option<u32> {
        match self.word()? {
            tag::OLD_POOL => self.word(),
            tag::FN_SIG => {
                let n = self.word()? as usize;
                let mut e = vec![self.word()?];
                for _ in 1..n {
                    e.push(self.arg(d + 1)?);
                }
                Some(self.tcx.intern_list(&e))
            }
            _ => None,
        }
    }

    /// `[principal, n, autos.., n, args.., n, (assoc item, arg)..]`.
    fn dyn_list(&mut self, d: u32) -> Option<u32> {
        match self.word()? {
            tag::OLD_POOL => self.word(),
            tag::DYN => {
                let n = self.word()? as usize;
                let mut e = vec![self.word()?];
                let autos = self.word()?;
                e.push(autos);
                for _ in 0..autos {
                    e.push(self.word()?);
                }
                let nargs = self.word()?;
                e.push(nargs);
                for _ in 0..nargs {
                    e.push(self.arg(d + 1)?);
                }
                let nb = self.word()?;
                e.push(nb);
                for _ in 0..nb {
                    e.push(self.word()?);
                    e.push(self.arg(d + 1)?);
                }
                (e.len() == n).then(|| self.tcx.intern_list(&e))
            }
            _ => None,
        }
    }

    fn konst(&mut self, d: u32) -> Option<u32> {
        match self.word()? {
            tag::OLD_POOL => self.word(),
            tag::CONST => {
                let n = self.word()? as usize;
                let k = self.word()?;
                let mut l = vec![k];
                match k {
                    ck::VALUE => {
                        l.push(self.ty(d + 1)?);
                        for _ in 2..n {
                            l.push(self.word()?);
                        }
                    }
                    ck::UNEVAL => {
                        l.push(self.word()?);
                        let args = match self.peek()? {
                            tag::OLD_POOL | tag::LIST => self.list(d)?,
                            _ => self.word()?,
                        };
                        l.push(args);
                        for _ in 3..n {
                            l.push(self.word()?);
                        }
                    }
                    ck::PARAM | ck::ERROR => {
                        for _ in 1..n {
                            l.push(self.word()?);
                        }
                    }
                    _ => return None,
                }
                (l.len() == n).then(|| self.tcx.intern_list(&l))
            }
            _ => None,
        }
    }
}

/// The key whose canonical form is `form`, interned into `tcx` (whose first `Prefix` entries are those `form` was
/// written against). `None` if the form is malformed.
pub fn decanon(tcx: &mut Tcx, form: &[u32]) -> Option<Key> {
    let mut r = Rd { tcx, f: form, i: 0 };
    let word = r.word()?;
    let (kind, inh) = (u8::try_from(word & 0xFF).ok()?, word >> 8 == 1);
    if word >> 8 > 1 {
        return None;
    }
    let def = match kind {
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
        | kind::CORO_MOVE_SHIM => r.word()?,
        kind::DROP => r.ty(0)?,
        _ => return None,
    };
    let n = r.word()? as usize;
    let mut args = Vec::with_capacity(n.min(MAX_WORDS));
    for _ in 0..n {
        args.push(r.arg(0)?);
    }
    (r.i == form.len()).then_some(Key { kind, def, args, inh })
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
        let distinct: std::collections::HashSet<u128> = ha.iter().copied().collect();
        assert_eq!(distinct.len(), ha.len(), "distinct types, distinct hashes");
    }
}
