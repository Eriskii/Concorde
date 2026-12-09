//! Host helpers for tests and the oracle comparison: making interned types and lists from the host (through the GPU
//! interner, so ids stay consistent with everything the GPU interned), and reading results back.

use crate::consts::{CONST_TAG, EMPTY_LIST, UNSET, tf, tk, ty};
use crate::interner::{TyView, inherited, own_flags};
use crate::tables::Lowered;
use concorde_gpu::MetalContext;
use std::collections::HashMap;

/// Finds or creates types and lists. The tables are read once at construction; everything created later is
/// remembered, so call `refresh` after the GPU interned more (for example after solving).
pub struct TyMaker<'a> {
    ctx: &'a MetalContext,
    l: &'a Lowered,
    types: HashMap<(u32, u32, u32), u32>,
    lists: HashMap<Vec<u32>, u32>,
    n_types: usize,
    n_pool: usize,
}

impl<'a> TyMaker<'a> {
    pub fn new(ctx: &'a MetalContext, l: &'a Lowered) -> TyMaker<'a> {
        let mut m = TyMaker { ctx, l, types: HashMap::new(), lists: HashMap::new(), n_types: 1, n_pool: 0 };
        m.refresh();
        m
    }

    /// Reads entries and lists the GPU added since the last call.
    pub fn refresh(&mut self) {
        let v = self.l.interner.view();
        for id in self.n_types..v.n_types {
            let e = v.ents[id];
            self.types.entry((e[0], e[1], e[2])).or_insert(id as u32);
        }
        self.n_types = v.n_types;
        let words = self.l.interner.pool_words();
        let mut p = self.n_pool;
        while p < words {
            let len = v.pool[p] as usize;
            self.lists.entry(v.pool[p + 1..p + 1 + len].to_vec()).or_insert(p as u32 + 1);
            p += len + 1;
        }
        self.n_pool = words;
    }

    pub fn view(&self) -> TyView<'a> {
        self.l.interner.view()
    }

    /// The id of the type `(kind, a, b)` if it exists.
    pub fn find(&self, kind: u32, a: u32, b: u32) -> Option<u32> {
        self.types.get(&(kind, a, b)).copied()
    }

    /// Finds or creates many lists (one GPU round for the missing ones).
    pub fn lists(&mut self, lists: &[Vec<u32>]) -> Result<Vec<u32>, String> {
        let mut missing: Vec<&Vec<u32>> = Vec::new();
        for l in lists {
            if !l.is_empty() && !self.lists.contains_key(l) && !missing.contains(&l) {
                missing.push(l);
            }
        }
        if !missing.is_empty() {
            let mut lsc: Vec<u32> = Vec::new();
            let mut lreq: Vec<[u32; 2]> = Vec::new();
            for l in &missing {
                lreq.push([lsc.len() as u32, l.len() as u32]);
                lsc.extend_from_slice(l);
            }
            let (lsc_b, lreq_b) = (self.ctx.upload_slice(&lsc)?, self.ctx.upload_slice(&lreq)?);
            let res = self.ctx.alloc_zeroed::<u32>(lreq.len())?;
            let b = self.ctx.begin_batch()?;
            self.l.interner.encode_lists(self.ctx, &b, &lsc_b, &lreq_b, &res, lreq.len())?;
            b.commit_and_wait()?;
            if self.l.interner.status() != 0 {
                return Err("interner overflow while making lists".into());
            }
            for (l, &id) in missing.iter().zip(res.as_slice()) {
                self.lists.insert((*l).clone(), id);
            }
            self.refresh();
        }
        Ok(lists.iter().map(|l| if l.is_empty() { EMPTY_LIST } else { self.lists[l] }).collect())
    }

    pub fn list(&mut self, l: &[u32]) -> Result<u32, String> {
        Ok(self.lists(&[l.to_vec()])?[0])
    }

    /// The list `(kind, a, b)` entries need: flags of an entry from its children.
    fn flags_of(&self, kind: u32, elems: &[u32], extra: &[u32]) -> u32 {
        let v = self.view();
        let mut f = own_flags(kind);
        f |= inherited(&v, elems);
        for &e in extra {
            f |= inherited(&v, &[e]);
        }
        f
    }

    /// Finds or creates many types `(kind, a, b, flags)` (one GPU round for the missing ones).
    pub fn types(&mut self, reqs: &[[u32; 4]]) -> Result<Vec<u32>, String> {
        let mut missing: Vec<[u32; 4]> = Vec::new();
        for r in reqs {
            if !self.types.contains_key(&(r[0], r[1], r[2])) && !missing.iter().any(|m| m[..3] == r[..3]) {
                missing.push(*r);
            }
        }
        if !missing.is_empty() {
            let req = self.ctx.upload_slice(&missing)?;
            let res = self.ctx.alloc_zeroed::<u32>(missing.len())?;
            let b = self.ctx.begin_batch()?;
            self.l.interner.encode_types(self.ctx, &b, &req, &res, missing.len())?;
            b.commit_and_wait()?;
            if self.l.interner.status() != 0 {
                return Err("interner overflow while making types".into());
            }
            for (m, &id) in missing.iter().zip(res.as_slice()) {
                self.types.insert((m[0], m[1], m[2]), id);
            }
            self.refresh();
        }
        Ok(reqs.iter().map(|r| self.types[&(r[0], r[1], r[2])]).collect())
    }

    /// A type whose payload words are `a`, `b`; the flags are derived from `elems` (the element ids of the list `a`
    /// or `b` refers to) and `extra` (type payloads that are not in a list).
    pub fn mk(&mut self, kind: u32, a: u32, b: u32, elems: &[u32], extra: &[u32]) -> Result<u32, String> {
        let f = self.flags_of(kind, elems, extra);
        Ok(self.types(&[[kind, a, b, f]])?[0])
    }

    pub fn adt(&mut self, def: u32, args: &[u32]) -> Result<u32, String> {
        let l = self.list(args)?;
        self.mk(tk::ADT, def, l, args, &[])
    }

    pub fn tuple(&mut self, elems: &[u32]) -> Result<u32, String> {
        if elems.is_empty() {
            return Ok(ty::UNIT);
        }
        let l = self.list(elems)?;
        self.mk(tk::TUPLE, l, 0, elems, &[])
    }

    pub fn reference(&mut self, t: u32, mutable: bool) -> Result<u32, String> {
        self.mk(if mutable { tk::REF_MUT } else { tk::REF }, t, 0, &[], &[t])
    }

    pub fn ptr(&mut self, t: u32, mutable: bool) -> Result<u32, String> {
        self.mk(if mutable { tk::PTR_MUT } else { tk::PTR_CONST }, t, 0, &[], &[t])
    }

    pub fn slice(&mut self, t: u32) -> Result<u32, String> {
        self.mk(tk::SLICE, t, 0, &[], &[t])
    }

    /// `[t; n]` with a value const of type usize.
    pub fn array(&mut self, t: u32, n: u64) -> Result<u32, String> {
        let c = self.konst_value(ty::UINT0 + 5, n)?;
        self.mk(tk::ARRAY, t, c & !CONST_TAG, &[], &[t])
    }

    /// A tagged const `[VALUE, ty, lo, hi]`.
    pub fn konst_value(&mut self, t: u32, v: u64) -> Result<u32, String> {
        let l = self.list(&[crate::consts::ck::VALUE, t, v as u32, (v >> 32) as u32])?;
        Ok(l | CONST_TAG)
    }

    pub fn fn_def(&mut self, def: u32, args: &[u32]) -> Result<u32, String> {
        let l = self.list(args)?;
        self.mk(tk::FN_DEF, def, l, args, &[])
    }

    /// A function pointer type `fn(inputs) -> output` (Rust ABI, safe).
    pub fn fn_ptr(&mut self, inputs: &[u32], output: u32) -> Result<u32, String> {
        let mut v = vec![0u32];
        v.extend_from_slice(inputs);
        v.push(output);
        let l = self.list(&v)?;
        self.mk(tk::FN_PTR, l, 0, &v[1..], &[])
    }

    /// A closure type: `parent` args followed by `[kind, signature (FN_PTR), upvars tuple]`. `kind`: 0 Fn, 1 FnMut,
    /// 2 FnOnce.
    pub fn closure(&mut self, def: u32, parent: &[u32], kind: u32, sig: u32, upvars: u32) -> Result<u32, String> {
        let mut v = parent.to_vec();
        v.extend_from_slice(&[ty::INT0 + kind.min(2), sig, upvars]);
        let l = self.list(&v)?;
        self.mk(tk::CLOSURE, def, l, &v, &[])
    }

    pub fn param(&mut self, index: u32, name: u32) -> Result<u32, String> {
        self.mk(tk::PARAM, index, name, &[], &[])
    }

    pub fn infer(&mut self, var: u32) -> Result<u32, String> {
        self.mk(tk::INFER, var, 0, &[], &[])
    }

    pub fn proj(&mut self, item: u32, args: &[u32]) -> Result<u32, String> {
        let l = self.list(args)?;
        self.mk(tk::ALIAS_PROJ, item, l, args, &[])
    }

    pub fn is_infer_free(&self, t: u32) -> bool {
        t == UNSET || self.view().flags(t) & tf::HAS_INFER == 0
    }
}
