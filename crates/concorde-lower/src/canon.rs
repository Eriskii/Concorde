//! Canonical instance keys, so that the merge can tell when two lowering shards lowered the same instance.
//!
//! A shard's `Key` names types by the ids of its own copy of the interner. Every shard starts from the same copy (the
//! end of phase A), so ids below that prefix (types, and pool offsets of lists and consts) mean the same in every shard;
//! the ones a shard added do not. The canonical form writes prefix ids as they are and spells out what a shard added,
//! field by field (the payload of each type kind as `Tcx::flags_for` reads it). The interner hash-conses types and lists,
//! so a type a shard added is never equal to a prefix type, and two shards' keys are the same instance exactly when
//! their canonical forms are equal. A key whose form cannot be written (an unknown kind, a form longer than `MAX_WORDS`)
//! has none, and is never shared.

use crate::inst::{Key, kind};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::dyn_parts;

/// Longest canonical form written (words); longer keys are not shared.
const MAX_WORDS: usize = 4096;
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

struct W<'a> {
    tcx: &'a Tcx,
    p: Prefix,
    out: Vec<u32>,
}

impl W<'_> {
    fn push(&mut self, w: u32) -> Option<()> {
        (self.out.len() < MAX_WORDS).then(|| self.out.push(w))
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
                self.push(b)
            }
            tk::DYN => {
                self.dyn_list(a, d)?;
                self.push(b)
            }
            _ => None,
        }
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
    let mut w = W { tcx, p, out: Vec::with_capacity(4 + key.args.len() * 2) };
    w.push(key.kind as u32)?;
    match key.kind {
        kind::ITEM | kind::CLOSURE | kind::CTOR | kind::REIFY => w.push(key.def)?,
        kind::DROP => w.ty(key.def, 0)?,
        _ => return None,
    }
    w.push(key.args.len() as u32)?;
    for &e in &key.args {
        w.arg(e, 0)?;
    }
    Some(w.out)
}
