//! Patterns: bindings by move, copy, `ref` and `ref mut` out of the matched place, through default binding modes'
//! derefs, tuple, struct, slice, reference and box patterns; alternatives as branches.

use crate::build::{B, Gave, Op, OpK, SmallU32};
use crate::ir::*;
use concorde_check::ast::k;
use concorde_resolve::consts::res;
use concorde_ty::consts::tk;

impl<'a> B<'a, '_> {
    /// The binding nodes of pattern `p` (an or-pattern's first alternative's).
    pub fn bindings(&self, p: u32) -> SmallU32 {
        let end = self.tb.body.end(p);
        let mut out = SmallU32::default();
        for x in p..end {
            let kd = self.kind(x);
            if (kd == k::PAT_IDENT || (kd == k::PAT_FIELD && self.kids(x).is_empty()))
                && self.is_binding(x)
                && self.alias_root(x) == x
            {
                out.push(x);
            }
        }
        out
    }

    /// `o` dereferenced as the matched type's builtin pointer says.
    fn pat_deref(&mut self, o: Op) -> Op {
        let e = self.cx.tys.ent(o.ty);
        let ptr = match e[0] {
            tk::REF => Ptr::Shared,
            tk::REF_MUT => Ptr::Mut,
            tk::ADT if e[1] == self.cx.tys.boxed => Ptr::Box,
            tk::PTR_CONST => Ptr::Raw { mutable: false },
            tk::PTR_MUT => Ptr::Raw { mutable: true },
            _ => Ptr::Shared,
        };
        let ty = self.cx.tys.pointee(o.ty).unwrap_or(0);
        let (place, root_ty) = match o.k {
            OpK::P(p) => (p.with(Proj::Deref(ptr)), o.root_ty),
            OpK::V(v) => (Place::temp(v, Proj::Deref(ptr)), o.ty),
        };
        Op::place_root(place, ty, root_ty)
    }

    fn project(&self, o: &Op, pr: Proj, ty: u32) -> Op {
        let (place, root_ty) = match &o.k {
            OpK::P(p) => (p.with(pr), o.root_ty),
            OpK::V(v) => (Place::temp(*v, pr), o.ty),
        };
        Op::place_root(place, ty, root_ty)
    }

    /// The fields of the struct or variant a struct-like pattern names (by its resolution).
    fn pat_fields(&self, p: u32) -> Option<&'a [u32]> {
        let cands = std::iter::once(p).chain(self.kids(p).into_iter().take(1));
        for x in cands {
            let r = self.tb.body.res[x as usize];
            if res::class(r) == res::DEF
                && let Some(f) = self.cx.f.fields.get(&res::payload(r))
            {
                return Some(f.as_slice());
            }
        }
        // `Self { .. }` / a struct pattern of the matched ADT.
        let e = self.cx.tys.ent(self.tb.pexp.get(p as usize).copied().unwrap_or(0));
        if e[0] == tk::ADT {
            return self.cx.f.fields.get(&e[1]).map(|f| f.as_slice());
        }
        None
    }

    /// Binds pattern `p` against `o` (the matched place or value). `declare`: the bindings are declared in the
    /// current scope.
    pub fn bind_pat(&mut self, p: u32, o: Op, declare: bool) -> Result<(), Gave> {
        self.bind_pat_mode(p, o, declare, true)
    }

    /// Binds pattern `p` for a match guard without moving out of `o` (`may_move = false`), so a false guard
    /// leaves the scrutinee intact for subsequent match arms.
    pub fn bind_pat_guard(&mut self, p: u32, o: Op, declare: bool) -> Result<(), Gave> {
        self.bind_pat_mode(p, o, declare, false)
    }

    fn bind_pat_mode(&mut self, p: u32, o: Op, declare: bool, may_move: bool) -> Result<(), Gave> {
        let saved = self.dbm;
        let r = self.bind_pat_in(p, o, declare, may_move);
        self.dbm = saved;
        r
    }

    fn bind_pat_in(&mut self, p: u32, o: Op, declare: bool, may_move: bool) -> Result<(), Gave> {
        let mut o = o;
        // Default binding modes: the references the pattern matched through make its bindings `ref` (`ref mut` when
        // every one of them is `&mut`).
        let peel = self.tb.padj.get(&p).copied().unwrap_or(0);
        for _ in 0..peel.min(16) {
            let shared = self.cx.tys.kind(o.ty) != tk::REF_MUT;
            self.dbm = if shared || self.dbm == 1 { 1 } else { 2 };
            o = self.pat_deref(o);
        }
        let pexp = self.tb.pexp.get(p as usize).copied().unwrap_or(0);
        if pexp != 0 && o.ty == 0 {
            o.ty = pexp;
        }
        match self.kind(p) {
            // An identifier that names a constant or a unit struct or variant binds nothing.
            k::PAT_IDENT if !self.is_binding(p) => {}
            k::PAT_IDENT => {
                self.bind_one(p, o.clone(), declare, may_move);
                if self.fl(p) & k::F_HAS_SUB != 0
                    && let Some(&sub) = self.kids(p).iter().find(|&&c| crate::build::is_pat(self.kind(c)))
                {
                    self.bind_pat_mode(sub, o, declare, may_move)?;
                }
            }
            k::PAT_FIELD => {
                // A shorthand field binding (the field's own pattern is handled by the struct pattern).
                if self.kids(p).is_empty() {
                    self.bind_one(p, o, declare, may_move);
                }
            }
            k::PAT_TUPLE | k::PAT_TUPLE_STRUCT | k::PAT_SLICE => {
                let kd = self.kind(p);
                let mut pats = SmallU32::default();
                for c in self.kids(p) {
                    if crate::build::is_pat(self.kind(c)) && !(kd == k::PAT_TUPLE_STRUCT && self.kind(c) == k::PAT_PATH)
                    {
                        pats.push(c);
                    }
                }
                let arity = match kd {
                    k::PAT_TUPLE => {
                        let e = self.cx.tys.ent(o.ty);
                        if e[0] == tk::TUPLE { self.cx.tys.list(e[1]).len() } else { pats.len() }
                    }
                    k::PAT_TUPLE_STRUCT => self.pat_fields(p).map_or(pats.len(), |f| f.len()),
                    _ => pats.len(),
                };
                let rest = pats.iter().position(|&c| self.is_rest(c));
                for (i, &c) in pats.iter().enumerate() {
                    if self.kind(c) == k::PAT_REST {
                        continue;
                    }
                    let pr = if kd == k::PAT_SLICE {
                        let n_after = rest.map_or(0, |r| pats.len() - r - 1) as u32;
                        // An array's length places every element from both ends.
                        let len = self.cx.tys.array_len(o.ty).map(|n| n as u32);
                        match rest {
                            Some(r) if i > r => {
                                let j = (pats.len() - 1 - i) as u32;
                                Proj::Elem { i: idx16(len.map(|n| n.wrapping_sub(j + 1))), j: idx16(Some(j)) }
                            }
                            Some(r) if i == r => Proj::Sub { from: idx16(Some(r as u32)), to: idx16(Some(n_after)) },
                            _ => Proj::Elem {
                                i: idx16(Some(i as u32)),
                                j: idx16(len.map(|n| n.wrapping_sub(i as u32 + 1))),
                            },
                        }
                    } else {
                        let idx = match rest {
                            Some(r) if i > r => arity - (pats.len() - i),
                            _ => i,
                        };
                        Proj::Field(idx as u32)
                    };
                    let cty = self.tb.pexp.get(c as usize).copied().unwrap_or(0);
                    let sub = self.project(&o, pr, cty);
                    self.bind_pat_mode(c, sub, declare, may_move)?;
                }
            }
            k::PAT_STRUCT => {
                let fields = self.pat_fields(p);
                for f in self.kids(p) {
                    if self.kind(f) != k::PAT_FIELD {
                        continue;
                    }
                    let name = self.tb.body.payload[f as usize];
                    let idx = fields
                        .and_then(|fs| self.tb.body.field_pos(f, fs, |d| self.cx.w.defs[d as usize].name))
                        .map_or(0x4000_0000 | (name & 0x3FFF_FFFF), |i| i as u32);
                    let fty = self.tb.pexp.get(f as usize).copied().unwrap_or(0);
                    let sub = self.project(&o, Proj::Field(idx), fty);
                    match self.kids(f).into_iter().find(|&c| crate::build::is_pat(self.kind(c))) {
                        Some(c) => self.bind_pat_mode(c, sub, declare, may_move)?,
                        None => self.bind_pat_mode(f, sub, declare, may_move)?,
                    }
                }
            }
            k::PAT_REF | k::PAT_BOX => {
                if self.kind(p) == k::PAT_REF {
                    self.dbm = 0;
                }
                let d = self.pat_deref(o);
                if let Some(&c) = self.kids(p).iter().find(|&&c| crate::build::is_pat(self.kind(c))) {
                    self.bind_pat_mode(c, d, declare, may_move)?;
                }
            }
            k::PAT_PAREN => {
                if let Some(&c) = self.kids(p).first() {
                    self.bind_pat_mode(c, o, declare, may_move)?;
                }
            }
            k::PAT_OR => {
                let mut alts = SmallU32::default();
                for c in self.kids(p) {
                    if crate::build::is_pat(self.kind(c)) {
                        alts.push(c);
                    }
                }
                let join = self.new_block();
                let head = self.cur;
                let reach = self.reachable;
                for (i, &a) in alts.iter().enumerate() {
                    let b = self.new_block();
                    self.cur = head;
                    self.reachable = reach;
                    self.goto(b);
                    self.enter(b);
                    self.bind_pat_mode(a, o.clone(), declare && i == 0, may_move)?;
                    self.goto(join);
                }
                self.cur = join;
                self.reachable = reach;
            }
            // Literals, ranges, paths, wildcards, rest, constants, macros: nothing is bound.
            _ => {}
        }
        Ok(())
    }

    /// Whether identifier pattern `x` binds (it does not resolve to an item).
    pub fn is_binding(&self, x: u32) -> bool {
        self.tb.body.res.get(x as usize).is_some_and(|&r| r == 0 || res::class(r) == res::LOCAL)
    }

    /// The binding mode of binding `b`: 0 by value, 1 `ref`, 2 `ref mut` (written, else the default binding mode).
    pub fn binding_mode(&self, b: u32) -> u8 {
        let fl = self.fl(b);
        if fl & k::F_PAT_REF != 0 {
            return if fl & k::F_PAT_MUT != 0 { 2 } else { 1 };
        }
        match self.tb.bm[b as usize] {
            255 => self.dbm,
            m => m,
        }
    }

    fn is_rest(&self, c: u32) -> bool {
        match self.kind(c) {
            k::PAT_REST => true,
            // `rest @ ..` in a slice pattern.
            k::PAT_IDENT => self.kids(c).iter().any(|&x| self.kind(x) == k::PAT_REST),
            _ => false,
        }
    }

    /// Binding node `b` takes `o` by its binding mode (`may_move = false` reads without moving during a match guard).
    fn bind_one(&mut self, b: u32, o: Op, declare: bool, may_move: bool) {
        let l = self.local(b);
        if declare && self.alias_root(b) == b {
            self.declare(l);
        }
        let lv = self.ir.locals[l as usize].val;
        let v = match self.binding_mode(b) {
            1 => self.borrow(o, false, None, b, false),
            2 => self.borrow(o, may_move, None, b, may_move),
            _ => {
                let bty = self.nty(b);
                let o = Op { ty: if bty != 0 { bty } else { o.ty }, ..o };
                match o.k {
                    OpK::V(v) => v,
                    OpK::P(p) => self.read_place(&p, o.ty, o.root_ty, b, may_move),
                }
            }
        };
        // `local = v`: the local is written where `v` is last used (no point in between holds neither).
        self.def_val(lv, b);
        self.use_val(v, b);
        self.flow_same(v, lv);
        let path = self.ir.locals[l as usize].path;
        self.pt(op::INIT, path, 0, b);
    }
}

/// A slice pattern index as `Proj::Elem` keeps it (`ELEM_NONE`: unknown, or too large to keep).
fn idx16(x: Option<u32>) -> u16 {
    match x {
        Some(v) if v < ELEM_NONE as u32 => v as u16,
        _ => ELEM_NONE,
    }
}
