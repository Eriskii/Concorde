//! The checker's structured output for lowering: per body, the final type of every node (ids in the solver's interner,
//! projections normalized, closure types completed with their kind and upvar tuple), callees, adjustments, binding
//! modes and closure captures. `result.rs` prints the same facts as text for the oracle comparison.

use crate::ast::Body;
use crate::capture_place::{MUT, PK, Place, UNIQUE, VALUE};
use crate::cx::{Adj, Chk};
use concorde_ty::consts::{CONST_TAG, UNSET, tk, ty};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::FxMap;

/// One captured place of a closure: root local (binding node), projections, capture kind (`IMM` 0, `UNIQUE` 1, `MUT` 2,
/// `VALUE` 3), the type of the place and the type of the upvar field (`&T`, `&mut T` or `T`).
#[derive(Clone, Debug)]
pub struct CapT {
    pub var: u32,
    pub projs: Vec<PK>,
    pub kind: u8,
    pub place_ty: u32,
    pub field_ty: u32,
}

#[derive(Clone, Debug)]
pub struct ClosT {
    /// The stand-in def of the closure type.
    pub def: u32,
    /// The `E_CLOSURE` node.
    pub node: u32,
    /// 0 `Fn`, 1 `FnMut`, 2 `FnOnce`.
    pub kind: u8,
    pub caps: Vec<CapT>,
    /// The completed closure type (with the generics of the owner as arguments).
    pub ty: u32,
    pub params: Vec<u32>,
    pub ret: u32,
}

#[derive(Default)]
pub struct TypedBody {
    pub body: Body,
    pub def: u32,
    pub ty: Vec<u32>,
    /// Pattern nodes: the type of the matched value.
    pub pexp: Vec<u32>,
    /// Pattern nodes: binding mode, 0 move, 1 ref, 2 ref mut.
    pub bm: Vec<u8>,
    pub callee: FxMap<u32, (u32, Vec<u32>)>,
    pub adj: FxMap<u32, Vec<Adj>>,
    /// Pattern nodes: number of references peeled by default binding modes.
    pub padj: FxMap<u32, u32>,
    /// Nodes with adjustments: the type after the coercion (valid for `Unsize`, `NeverToAny`, `Reify`).
    pub coerce_to: FxMap<u32, u32>,
    pub closures: Vec<ClosT>,
    pub params: Vec<u32>,
    pub ret: u32,
    pub unsupported: Option<String>,
}

/// Completes closure types: `CLOSURE(def, [.., kind, sig, upvars])` as the checker built it carries a placeholder kind
/// and `()` upvars; `map` has the final trailing arguments per closure def.
pub fn complete_closures(tcx: &mut Tcx, t: u32, map: &FxMap<u32, (u32, u32)>, memo: &mut FxMap<u32, u32>) -> u32 {
    if t == 0 || t == UNSET || map.is_empty() {
        return t;
    }
    if let Some(&r) = memo.get(&t) {
        return r;
    }
    let mut kids = vec![];
    if t & CONST_TAG == 0 {
        tcx.kids(t, &mut kids);
    }
    let new: Vec<u32> = kids.iter().map(|&k| complete_closures(tcx, k, map, memo)).collect();
    let mut r = if new == kids { t } else { tcx.rebuild(t, &new) };
    if r & CONST_TAG == 0 && tcx.kind(r) == tk::CLOSURE {
        let e = tcx.ent(r);
        if let Some(&(kind, ups)) = map.get(&e[1]) {
            let mut a = tcx.list(e[2]).to_vec();
            let n = a.len();
            a[n - 3] = kind;
            a[n - 1] = ups;
            let l = tcx.intern_list(&a);
            r = tcx.mk(tk::CLOSURE, e[1], l);
        }
    }
    memo.insert(t, r);
    r
}

impl Chk<'_> {
    pub fn typed(&mut self) -> Vec<TypedBody> {
        self.typed_with(true, None)
    }

    /// `typed`; without `clone_bodies` each result's `body` is left empty for the caller to move the body in. `pre`:
    /// node types the GPU resolved already (`gpu::resolve`; `UNSET` where the CPU path has to run).
    pub fn typed_with(&mut self, clone_bodies: bool, pre: Option<&crate::gpu::resolve::Pre>) -> Vec<TypedBody> {
        // Closure upvar tuples, inner closures first.
        let mut gs: Vec<u32> = self.cl_info.keys().copied().collect();
        gs.sort_by_key(|&g| {
            let bi = self.body_of(g);
            let n = g - self.bi[bi].base;
            (bi, n + self.bodies[bi].size[n as usize], std::cmp::Reverse(n))
        });
        let mut map: FxMap<u32, (u32, u32)> = FxMap::default();
        let mut memo: FxMap<u32, u32> = FxMap::default();
        let mut cl_caps: FxMap<u32, Vec<CapT>> = FxMap::default();
        let mut cl_def: FxMap<u32, u32> = FxMap::default();
        for &g in &gs {
            let bi = self.body_of(g);
            let info = self.cl_info[&g].clone();
            let path = self.closure_path.get(&g).cloned().unwrap_or_default();
            let Some(def) = self.closures.iter().find(|c| c.1 == path).map(|c| c.0) else { continue };
            let mut caps = vec![];
            let mut fields = vec![];
            for c in &info.caps {
                let pt = {
                    let r = self.resolve(c.place.ty());
                    self.norm_now(bi, r)
                };
                let pt = complete_closures(&mut self.s.tcx, pt, &map, &mut memo);
                let ft = match c.kind {
                    VALUE => pt,
                    MUT | UNIQUE => self.ref_(pt, true),
                    _ => self.ref_(pt, false),
                };
                fields.push(ft);
                caps.push(CapT {
                    var: c.place.var,
                    projs: c.place.projs.iter().map(|p| p.k).collect(),
                    kind: c.kind,
                    place_ty: pt,
                    field_ty: ft,
                });
            }
            let ups = self.s.tcx.tuple(&fields);
            // A coroutine keeps its marker (`coroutine.rs`), with the yield type resolved.
            let kind_arg = match self.coro.get(&g).copied() {
                Some(c) => {
                    let y = self.resolve(c.yield_);
                    let y = self.norm_now(bi, y);
                    let y = complete_closures(&mut self.s.tcx, y, &map, &mut memo);
                    self.s.tcx.tuple(&[ty::UINT0 + c.flavor, y])
                }
                None => ty::INT0 + info.kind as u32,
            };
            map.insert(def, (kind_arg, ups));
            cl_caps.insert(g, caps);
            cl_def.insert(g, def);
        }
        let mut out = vec![];
        for bi in 0..self.bodies.len() {
            let base = self.bi[bi].base as usize;
            let len = self.bi[bi].len as usize;
            let body = if clone_bodies { self.bodies[bi].clone() } else { Default::default() };
            let mut tb = TypedBody {
                body,
                def: self.bi[bi].def,
                unsupported: self.bi[bi].unsupported.clone(),
                ..Default::default()
            };
            tb.ty = vec![0; len];
            tb.pexp = vec![0; len];
            tb.bm = vec![255; len];
            for l in 0..len {
                let g = base + l;
                if self.ty[g] != UNSET {
                    let t = match pre.map(|p| p.ty[g]) {
                        Some(x) if x != UNSET && !crate::dbg::on(crate::dbg::RESOLVE) => x,
                        p => {
                            let mut t = self.resolve(self.ty[g]);
                            if self.kind(t) == tk::NEVER
                                && let Some(&to) = self.never_to.get(&(g as u32))
                            {
                                t = self.resolve(to);
                            }
                            let t = self.norm_now(bi, t);
                            crate::gpu::resolve::check(p, t);
                            t
                        }
                    };
                    tb.ty[l] = complete_closures(&mut self.s.tcx, t, &map, &mut memo);
                }
                if self.pexp[g] != UNSET {
                    let t = match pre.map(|p| p.pexp[g]) {
                        Some(x) if x != UNSET && !crate::dbg::on(crate::dbg::RESOLVE) => x,
                        p => {
                            let t = self.resolve(self.pexp[g]);
                            let t = self.norm_now(bi, t);
                            crate::gpu::resolve::check(p, t);
                            t
                        }
                    };
                    tb.pexp[l] = complete_closures(&mut self.s.tcx, t, &map, &mut memo);
                }
                tb.bm[l] = self.bm[g];
            }
            let ps = self.bi[bi].params.clone();
            tb.params = ps.iter().map(|&t| complete_closures(&mut self.s.tcx, t, &map, &mut memo)).collect();
            let rr = self.resolve(self.bi[bi].ret);
            let rr = self.norm_now(bi, rr);
            tb.ret = complete_closures(&mut self.s.tcx, rr, &map, &mut memo);
            out.push(tb);
        }
        let callees: Vec<(u32, u32, Vec<u32>)> = self.callee.iter().map(|(&g, c)| (g, c.def, c.args.clone())).collect();
        for (g, d, args) in callees {
            let bi = self.body_of(g);
            let args: Vec<u32> = args
                .into_iter()
                .map(|a| {
                    let r = self.resolve(a);
                    let r = self.norm_now(bi, r);
                    complete_closures(&mut self.s.tcx, r, &map, &mut memo)
                })
                .collect();
            let l = g - self.bi[bi].base;
            out[bi].callee.insert(l, (d, args));
        }
        for (&g, a) in self.adj.iter() {
            let bi = self.body_of(g);
            out[bi].adj.insert(g - self.bi[bi].base, a.clone());
        }
        let cts: Vec<(u32, u32)> = self.coerce_to.iter().map(|(&a, &b)| (a, b)).collect();
        for (g, t) in cts {
            if !self.adj.contains_key(&g) {
                continue;
            }
            let bi = self.body_of(g);
            let r = self.resolve(t);
            let r = self.norm_now(bi, r);
            let r = complete_closures(&mut self.s.tcx, r, &map, &mut memo);
            out[bi].coerce_to.insert(g - self.bi[bi].base, r);
        }
        for (&g, &c) in self.padj.iter() {
            let bi = self.body_of(g);
            out[bi].padj.insert(g - self.bi[bi].base, c);
        }
        for &g in &gs {
            let Some(&def) = cl_def.get(&g) else { continue };
            let bi = self.body_of(g);
            let l = g - self.bi[bi].base;
            let ct = out[bi].ty[l as usize];
            let info = &self.cl_info[&g];
            let (params, ret) = {
                let e = self.s.tcx.ent(ct);
                let a = self.s.tcx.list(e[2]).to_vec();
                let sig = self.s.tcx.list(self.s.tcx.ent(a[a.len() - 2])[1]).to_vec();
                (sig[1..sig.len() - 1].to_vec(), sig[sig.len() - 1])
            };
            let kind = info.kind;
            out[bi].closures.push(ClosT {
                def,
                node: l,
                kind,
                caps: cl_caps.remove(&g).unwrap_or_default(),
                ty: ct,
                params,
                ret,
            });
        }
        out
    }
}

#[allow(dead_code)]
fn _unused(_: &Place, _: &Adj) {}
