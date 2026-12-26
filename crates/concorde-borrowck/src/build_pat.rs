//! Patterns: bindings by move, copy, `ref` and `ref mut` out of the matched place, through default binding modes'
//! derefs, tuple, struct, slice, reference and box patterns; alternatives as branches.

use crate::build::{B, Gave, Op, OpK, SmallU32};
use crate::ir::*;
use concorde_check::ast::k;
use concorde_resolve::consts::res;
use concorde_ty::consts::tk;

impl<'a> B<'a, '_> {
    pub(crate) fn pexp(&self, p: u32) -> u32 {
        self.tb.pexp.get(p as usize).copied().unwrap_or(0)
    }

    pub(crate) fn first_pat(&self, p: u32) -> Option<u32> {
        self.kids(p).into_iter().find(|&c| crate::build::is_pat(self.kind(c)))
    }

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

    /// If binding `node` sits directly inside a struct/tuple-struct variant pattern (`Either::First(x)` or
    /// `Either::First { f: x }`), returns that variant's `DefId`.
    pub(crate) fn binding_variant(&self, node: u32) -> Option<u32> {
        let mut p = self.tb.body.parent[node as usize];
        if p != NONE && self.kind(p) == k::PAT_FIELD {
            p = self.tb.body.parent[p as usize];
        }
        if p == NONE || !matches!(self.kind(p), k::PAT_STRUCT | k::PAT_TUPLE_STRUCT) {
            return None;
        }
        std::iter::once(p).chain(self.kids(p).into_iter().take(1)).find_map(|c| {
            let r = self.tb.body.res[c as usize];
            (res::class(r) == res::DEF && self.cx.w.kind(res::payload(r)) == concorde_resolve::consts::dk::VARIANT)
                .then_some(res::payload(r))
        })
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
        let e = self.cx.tys.ent(self.pexp(p));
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

    /// Like [`bind_pat`], skipping the first builtin `padj` peel (already cancelled against an outer `E_REF`
    /// in `let pat = &[mut] r;` where `r` is itself `&[mut] T`) with initial default binding mode `init_dbm`.
    pub fn bind_pat_skip_ref(&mut self, p: u32, o: Op, declare: bool, init_dbm: u8) -> Result<(), Gave> {
        let saved = self.dbm;
        self.dbm = init_dbm;
        let r = self.bind_pat_in(p, o, declare, true, 1);
        self.dbm = saved;
        r
    }

    /// Binds pattern `p` for a match guard without moving out of `o` (`may_move = false`), so a false guard
    /// leaves the scrutinee intact for subsequent match arms.
    pub fn bind_pat_guard(&mut self, p: u32, o: Op, declare: bool) -> Result<(), Gave> {
        self.bind_pat_mode(p, o, declare, false)
    }

    fn bind_pat_mode(&mut self, p: u32, o: Op, declare: bool, may_move: bool) -> Result<(), Gave> {
        let saved = self.dbm;
        let r = self.bind_pat_in(p, o, declare, may_move, 0);
        self.dbm = saved;
        r
    }

    fn bind_pat_in(&mut self, p: u32, o: Op, declare: bool, may_move: bool, skip_peels: u32) -> Result<(), Gave> {
        let mut o = o;
        // Default binding modes and `deref_patterns` smart-pointer peels: references peeled make bindings `ref`
        // (`ref mut` when every one is `&mut`); `pderef` bits mark overloaded `Deref`/`DerefMut` (or `Box`) peels.
        let peel = self.tb.padj.get(&p).copied().unwrap_or(0);
        let pderef = self.tb.pderef.get(&p).copied().unwrap_or(0);
        let pderef_mut = pderef & (1 << 31) != 0;
        for i in skip_peels..peel.min(16) {
            o = if (pderef >> i) & 1 != 0 {
                if self.ptr_of(o.ty) == Some(Ptr::Box) {
                    self.deref_builtin(o, p)
                } else {
                    self.deref_overloaded(None, o, pderef_mut, p)
                }
            } else {
                let shared = self.cx.tys.kind(o.ty) != tk::REF_MUT;
                self.dbm = if shared || self.dbm == 1 { 1 } else { 2 };
                self.deref_builtin(o, p)
            };
        }
        let pexp = self.pexp(p);
        if pexp != 0 && o.ty == 0 {
            o.ty = pexp;
        }
        match self.kind(p) {
            // An identifier that names a constant or a unit struct or variant binds nothing.
            k::PAT_IDENT if !self.is_binding(p) => {}
            k::PAT_IDENT => {
                if self.fl(p) & k::F_HAS_SUB != 0
                    && let Some(sub) = self.first_pat(p)
                {
                    if self.binding_mode(p) != 1 {
                        // `x @ Pat { copy_field, .. }` and `ref mut x @ Some(copy_field)`: bind subpattern
                        // (copying/reading fields) before moving or taking `&mut` into `x`.
                        self.bind_pat_mode(sub, o.clone(), declare, may_move)?;
                        self.bind_one(p, o, declare, may_move);
                    } else {
                        self.bind_one(p, o.clone(), declare, may_move);
                        self.bind_pat_mode(sub, o, declare, may_move)?;
                    }
                } else {
                    self.bind_one(p, o, declare, may_move);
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
                        // An array's length places every element from both ends; a slice pattern guarantees
                        // at least `pats.len() - rest.is_some()` elements.
                        let len = self.cx.tys.array_len(o.ty).map(|n| n as u32);
                        let min_len = idx16(Some(len.unwrap_or((pats.len() - usize::from(rest.is_some())) as u32)));
                        match rest {
                            Some(r) if i > r => {
                                let j = (pats.len() - 1 - i) as u32;
                                Proj::Elem { i: idx16(len.map(|n| n.wrapping_sub(j + 1))), j: idx16(Some(j)), min_len }
                            }
                            Some(r) if i == r => Proj::Sub { from: idx16(Some(r as u32)), to: idx16(Some(n_after)) },
                            _ => Proj::Elem {
                                i: idx16(Some(i as u32)),
                                j: idx16(len.map(|n| n.wrapping_sub(i as u32 + 1))),
                                min_len,
                            },
                        }
                    } else {
                        let idx = match rest {
                            Some(r) if i > r => arity.saturating_sub(pats.len() - i),
                            _ => i,
                        };
                        Proj::Field(idx as u32)
                    };
                    let sub = self.project(&o, pr, self.pexp(c));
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
                    let sub = self.project(&o, Proj::Field(idx), self.pexp(f));
                    self.bind_pat_mode(self.first_pat(f).unwrap_or(f), sub, declare, may_move)?;
                }
            }
            k::PAT_REF => {
                self.dbm = 0;
                let d = self.deref_builtin(o, p);
                if let Some(c) = self.first_pat(p) {
                    self.bind_pat_mode(c, d, declare, may_move)?;
                }
            }
            k::PAT_BOX => {
                let ty = self.cx.tys.pointee(o.ty).unwrap_or(0);
                let d = self.project(&o, Proj::Deref(Ptr::Box), ty);
                if let Some(c) = self.first_pat(p) {
                    self.bind_pat_mode(c, d, declare, may_move)?;
                }
            }
            k::PAT_PAREN => {
                if let Some(&c) = self.kids(p).first() {
                    self.bind_pat_mode(c, o, declare, may_move)?;
                }
            }
            k::PAT_OR => self.for_pat_or(p, |this, a, first| this.bind_pat_mode(a, o.clone(), declare && first, may_move))?,
            // Literals, ranges, paths, wildcards, rest, constants, macros: nothing is bound.
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn for_pat_or(
        &mut self,
        p: u32,
        mut f: impl FnMut(&mut Self, u32, bool) -> Result<(), Gave>,
    ) -> Result<(), Gave> {
        let mut alts = SmallU32::default();
        for c in self.kids(p) {
            if crate::build::is_pat(self.kind(c)) {
                alts.push(c);
            }
        }
        let (join, head, reach) = (self.new_block(), self.cur, self.reachable);
        for (i, &a) in alts.iter().enumerate() {
            let b = self.new_block();
            (self.cur, self.reachable) = (head, reach);
            self.goto(b);
            self.enter(b);
            f(self, a, i == 0)?;
            self.goto(join);
        }
        (self.cur, self.reachable) = (join, reach);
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
        if fl & k::F_PAT_MUT != 0 && !self.edition_2024 {
            return 0;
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
        let mode = self.binding_mode(b);
        let v = match mode {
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
        if mode == 1 && lv != NONE && v != NONE && self.has_val_flag(v, crate::build::VF_DOUBLE_REF_TOP) {
            self.set_val_flag(lv, crate::build::VF_DOUBLE_REF_TOP);
        }
        if mode == 0 && lv != NONE && v != NONE {
            self.set_val_flag(lv, self.val_flags(v));
            if let Some(ci) = self.val_closure_idx(v) {
                self.k.val_closures.push((lv, ci));
            }
            let tmask = self.tuple_inner_only_mask(v);
            if tmask != 0 {
                self.k.tuple_inner_only_vals.push((lv, tmask));
            }
            if let Some(tv) = self.temp_ref_val(v) {
                self.k.temp_ref_vals.push((lv, tv));
            }
            if let Some(fv) = self.split_fut_ref_val(v) {
                self.k.split_fut_refs.push((lv, fv));
            }
        }
        // `local = v`: the local is written where `v` is last used (no point in between holds neither).
        self.merge_into(v, lv, b);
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
