//! Pattern bindings: declaring the locals a matched pattern introduces.

use crate::R;
use crate::fx::{Base, Fx, Pl};
use crate::moves::VAR_STEP;
use crate::pat::Origin;
use concorde_check::ast::k;
use concorde_check::capture_place::PK;
use concorde_codegen::opcodes::*;
use concorde_ty::consts::tk;

impl Fx<'_, '_, '_> {
    /// Binds the variables of `pat`, matched (`test_pat`) against the place `pl` of type `ty`. A binding that moves a
    /// value out of `origin` moves that part only (`note_pat_move`): the rest is dropped with its owner.
    pub fn bind_pat(&mut self, pat: u32, pl: Pl, ty: u32, origin: Option<Origin>) -> R<()> {
        let _p = crate::prof::span(crate::prof::sp::BIND_PAT);
        if let Some(Origin::Captured(var, projs)) = &origin {
            let mut projs = projs.clone();
            return self.bind_captured(pat, *var, &mut projs, ty);
        }
        let mut path = match &origin {
            Some(Origin::Local(_, Some(p)) | Origin::Temp(_, _, Some(p))) => p.clone(),
            _ => vec![],
        };
        self.bind_at(pat, pl, ty, origin.as_ref(), &mut path)
    }

    /// `bind_pat` at path `path` of the origin (the steps from it to `pl`: fields, `VAR_STEP` variants, elements).
    fn bind_at(&mut self, pat: u32, pl: Pl, ty: u32, origin: Option<&Origin>, path: &mut Vec<u32>) -> R<()> {
        // Behind a reference (default binding modes) nothing is moved out; behind boxes (deref patterns) a move is of
        // the boxes' contents.
        let boxes = self.box_peels(pat, ty);
        if let Some(nb) = boxes.filter(|&n| n > 0) {
            let (pl, ty) = self.peel(pat, pl, ty)?;
            let l = path.len();
            path.extend((0..nb).map(|_| crate::moves::BOX_STEP));
            let r = self.bind_peeled(pat, pl, ty, origin, path);
            path.truncate(l);
            return r;
        }
        let origin = if self.tb.padj.get(&pat).is_some_and(|&n| n > 0) { None } else { origin };
        let (pl, ty) = self.peel(pat, pl, ty)?;
        self.bind_peeled(pat, pl, ty, origin, path)
    }

    /// `bind_at` past the pattern's own peel steps.
    fn bind_peeled(&mut self, pat: u32, pl: Pl, ty: u32, origin: Option<&Origin>, path: &mut Vec<u32>) -> R<()> {
        match self.nk(pat) {
            k::PAT_WILD | k::PAT_REST | k::PAT_LIT | k::PAT_RANGE | k::PAT_PATH => Ok(()),
            k::PAT_PAREN => self.bind_at(self.kids(pat)[0], pl, ty, origin, path),
            k::PAT_IDENT => {
                if self.tb.body.res[pat as usize] != 0 {
                    return Ok(());
                }
                self.bind_var_at(pat, pl, ty, origin, path)?;
                match self.kids(pat).first() {
                    Some(&sub) if self.fl(pat) & k::F_HAS_SUB != 0 => self.bind_at(sub, pl, ty, origin, path),
                    _ => Ok(()),
                }
            }
            k::PAT_REF => {
                let pt = self.cx.pointee(ty).ok_or("`&` pattern")?;
                let tl = self.tl(ty)?;
                let v = self.load_v(pl, &tl);
                let (d, m) = self.ptr_parts(v, ty)?;
                self.bind_at(self.kids(pat)[0], Pl { b: Base::Ptr(d), off: 0, meta: m }, pt, None, path)
            }
            k::PAT_TUPLE => {
                let tys = self.field_tys(ty, 0)?;
                let pats = self.kids(pat);
                for (p, fi) in self.positional(&pats, tys.len()) {
                    let fp = self.field_pl(pl, ty, 0, fi)?;
                    path.push(fi as u32);
                    let r = self.bind_at(p, fp, tys[fi], origin, path);
                    path.pop();
                    r?;
                }
                Ok(())
            }
            k::PAT_TUPLE_STRUCT => {
                let def = self.pat_def(pat).ok_or("tuple-struct pattern path")?;
                let vi = self.variant_of_def(def);
                let tys = self.field_tys(ty, vi)?;
                let pats = self.sub_pats(pat);
                let fields: Vec<(u32, usize)> = self.positional(&pats, tys.len());
                self.bind_fields(pl, ty, vi, &tys, fields.into_iter().map(|(p, fi)| (p, fi, false)), origin, path)
            }
            k::PAT_STRUCT => {
                let def = self.pat_def(pat).unwrap_or_else(|| self.cx.ent(ty)[1]);
                let vi = self.variant_of_def(def);
                let tys = self.field_tys(ty, vi)?;
                let fields: Vec<(u32, usize, bool)> =
                    self.struct_fields(pat, def)
                        .into_iter()
                        .map(|(c, fi)| {
                            if self.fl(c) & k::F_SHORTHAND != 0 { (c, fi, true) } else { (self.kids(c)[0], fi, false) }
                        })
                        .collect();
                self.bind_fields(pl, ty, vi, &tys, fields.into_iter(), origin, path)
            }
            k::PAT_SLICE => self.bind_slice(pat, pl, ty, origin, path),
            k::PAT_OR => {
                let outer = self.or_roots.is_none();
                if outer {
                    self.or_roots = Some(vec![]);
                }
                let r = self.bind_or(pat, pl, ty, origin, path);
                if outer {
                    self.or_roots = None;
                }
                r
            }
            // `box p`: `p` binds in the box's contents (a move out of them is a move of that part, `BOX_STEP`).
            // `deref!(p)` of a smart pointer other than a box: `p` binds in the target, where nothing moves.
            k::PAT_BOX if self.fl(pat) & k::F_PAT_DEREF != 0 && self.cx.box_inner(ty).is_none() => {
                let m = self.tb.pderef.get(&pat).is_some_and(|&o| o >> 31 != 0);
                let (bp, inner) = self.deref_pat_step(pl, ty, m)?;
                self.bind_at(self.kids(pat)[0], bp, inner, None, path)
            }
            k::PAT_BOX => {
                let (bp, inner) = self.box_deref(pl, ty)?;
                path.push(crate::moves::BOX_STEP);
                let r = self.bind_at(self.kids(pat)[0], bp, inner, origin, path);
                path.pop();
                r
            }
            kd => Err(format!("unsupported pattern {}", concorde_check::ast::k::kind_name(kd))),
        }
    }

    /// Binds the irrefutable `pat` against the place `var` + `projs` of a closure body that captured only parts of it
    /// (`Origin::Captured`, TYPES.md rule 784): each binding reads its own capture (`capture_prefix`), and a move out
    /// of a by-value capture is a move of that capture (`note_cap_ent_move`).
    fn bind_captured(&mut self, pat: u32, var: u32, projs: &mut Vec<PK>, ty: u32) -> R<()> {
        if self.tb.pderef.contains_key(&pat) {
            return Err("a deref pattern on a place the closure captured in parts".into());
        }
        let n0 = projs.len();
        let mut ty = ty;
        for _ in 0..self.tb.padj.get(&pat).copied().unwrap_or(0) {
            ty = self.cx.pointee(ty).ok_or("pattern peels a non-reference")?;
            projs.push(PK::Deref);
        }
        let r = self.bind_captured_peeled(pat, var, projs, ty);
        projs.truncate(n0);
        r
    }

    fn bind_captured_peeled(&mut self, pat: u32, var: u32, projs: &mut Vec<PK>, ty: u32) -> R<()> {
        match self.nk(pat) {
            k::PAT_WILD | k::PAT_REST => Ok(()),
            k::PAT_PAREN => self.bind_captured(self.kids(pat)[0], var, projs, ty),
            k::PAT_IDENT => {
                if self.tb.body.res[pat as usize] != 0 {
                    return Err("a constant pattern on a place the closure captured in parts".into());
                }
                self.bind_captured_var(pat, var, projs, ty)?;
                match self.kids(pat).first() {
                    Some(&sub) if self.fl(pat) & k::F_HAS_SUB != 0 => self.bind_captured(sub, var, projs, ty),
                    _ => Ok(()),
                }
            }
            k::PAT_REF | k::PAT_BOX if self.fl(pat) & k::F_PAT_DEREF == 0 => {
                let pt = match self.cx.box_inner(ty) {
                    Some(t) => t,
                    None => self.cx.pointee(ty).ok_or("`&` pattern")?,
                };
                projs.push(PK::Deref);
                let r = self.bind_captured(self.kids(pat)[0], var, projs, pt);
                projs.pop();
                r
            }
            k::PAT_TUPLE | k::PAT_TUPLE_STRUCT | k::PAT_STRUCT => {
                let (vi, subs): (usize, Vec<(u32, usize, bool)>) = match self.nk(pat) {
                    k::PAT_TUPLE => {
                        let n = self.field_tys(ty, 0)?.len();
                        (0, self.positional(&self.kids(pat), n).into_iter().map(|(p, fi)| (p, fi, false)).collect())
                    }
                    k::PAT_TUPLE_STRUCT => {
                        let def = self.pat_def(pat).ok_or("tuple-struct pattern path")?;
                        let vi = self.variant_of_def(def);
                        let n = self.field_tys(ty, vi)?.len();
                        let pats = self.sub_pats(pat);
                        (vi, self.positional(&pats, n).into_iter().map(|(p, fi)| (p, fi, false)).collect())
                    }
                    _ => {
                        let def = self.pat_def(pat).unwrap_or_else(|| self.cx.ent(ty)[1]);
                        let vi = self.variant_of_def(def);
                        let fs = self.struct_fields(pat, def);
                        let subs = fs
                            .into_iter()
                            .map(|(c, fi)| {
                                if self.fl(c) & k::F_SHORTHAND != 0 {
                                    (c, fi, true)
                                } else {
                                    (self.kids(c)[0], fi, false)
                                }
                            })
                            .collect();
                        (vi, subs)
                    }
                };
                if self.is_enum(ty) {
                    return Err("a variant pattern on a place the closure captured in parts".into());
                }
                let tys = self.field_tys(ty, vi)?;
                for (p, fi, short) in subs {
                    projs.push(PK::Field(fi as u32, vi as u32));
                    let r = if short {
                        self.bind_captured_var(p, var, projs, tys[fi])
                    } else {
                        self.bind_captured(p, var, projs, tys[fi])
                    };
                    projs.pop();
                    r?;
                }
                Ok(())
            }
            kd => Err(format!(
                "pattern {} on a place the closure captured in parts",
                concorde_check::ast::k::kind_name(kd)
            )),
        }
    }

    /// The binding `node` of the captured place `var` + `projs` (`bind_captured`).
    fn bind_captured_var(&mut self, node: u32, var: u32, projs: &[PK], ty: u32) -> R<()> {
        let (pl, _) = self.capture_prefix(var, projs)?.ok_or("a binding of a place the closure did not capture")?;
        let bm = self.binding_mode(node, ty)?;
        if bm == 1 || bm == 2 {
            let rt = self.cx.tcx().mk(if bm == 2 { tk::REF_MUT } else { tk::REF }, ty, 0);
            let a = self.addr(pl);
            let v = match pl.meta {
                Some(m) => self.fat_v(a, m),
                None => crate::expr::V::Sc(a, TY_PTR),
            };
            let tl = self.tl(rt)?;
            let lp = self.binding_local(node, rt)?;
            self.store_v(lp, v, &tl);
            return Ok(());
        }
        let tl = self.tl(ty)?;
        let lp = self.binding_local(node, ty)?;
        self.copy(lp, pl, tl.size);
        if self.cx.needs_drop(ty) {
            self.note_cap_ent_move(var, projs);
            self.set_local_flag(self.binding_root(node));
        }
        Ok(())
    }

    /// Each name of the or-pattern `pat` binds one local in every alternative: links the later alternatives' bindings
    /// to the first's where the alias table does not.
    pub fn or_link(&mut self, pat: u32) {
        let alts = self.kids(pat);
        let mut first = vec![];
        if let Some(&a0) = alts.first() {
            self.pat_names(a0, &mut first);
        }
        for &a in alts.iter().skip(1) {
            let mut names = vec![];
            self.pat_names(a, &mut names);
            for (nm, node) in names {
                if let Some(&(_, n0)) = first.iter().find(|x| x.0 == nm) {
                    let (r0, r) = (self.binding_root(n0), self.binding_root(node));
                    if r != r0 {
                        self.or_alias.insert(r, r0);
                    }
                }
            }
        }
    }

    /// An or-pattern's bindings: the alternative that matched (`test_pat` recorded it) binds; none binds when no
    /// alternative has bindings.
    fn bind_or(&mut self, pat: u32, pl: Pl, ty: u32, origin: Option<&Origin>, path: &mut Vec<u32>) -> R<()> {
        self.or_link(pat);
        {
            {
                let alts = self.kids(pat);
                let Some(&sel) = self.or_sel.get(&pat) else {
                    // An irrefutable one nothing tested (`let (Ok(y) | Err(y)) = x;`): the first alternative that
                    // matches binds (the last one without a test).
                    let end = self.b.new_block();
                    for (i, &a) in alts.iter().enumerate() {
                        if i + 1 < alts.len() {
                            let next = self.b.new_block();
                            self.test_pat(a, pl, ty, next)?;
                            self.bind_at(a, pl, ty, origin, path)?;
                            self.goto(end);
                            self.b.place(next);
                        } else {
                            self.bind_at(a, pl, ty, origin, path)?;
                        }
                    }
                    self.enter(end);
                    return Ok(());
                };
                let end = self.b.new_block();
                for (i, &a) in alts.iter().enumerate() {
                    let next = self.b.new_block();
                    let c = self.konst(TY_I64, i as u64);
                    self.b.jmp_cmp(OP_JMP_NE, TY_I64, sel, c, next);
                    self.bind_at(a, pl, ty, origin, path)?;
                    self.goto(end);
                    self.b.place(next);
                }
                self.enter(end);
                Ok(())
            }
        }
    }

    /// Binds the field patterns `(pattern, field index, shorthand)` of variant `vi` of the value at `pl`.
    #[allow(clippy::too_many_arguments)]
    fn bind_fields(
        &mut self,
        pl: Pl,
        ty: u32,
        vi: usize,
        tys: &[u32],
        fields: impl Iterator<Item = (u32, usize, bool)>,
        origin: Option<&Origin>,
        path: &mut Vec<u32>,
    ) -> R<()> {
        // (The path only matters when something can be moved out.)
        let enum_ = origin.is_some() && self.is_enum(ty);
        if enum_ {
            path.push(VAR_STEP | vi as u32);
        }
        let mut r = Ok(());
        for (p, fi, short) in fields {
            let fp = self.field_pl(pl, ty, vi, fi)?;
            // An unsized tail field keeps the value's metadata (`Foo { ref inner, .. }` of a `Foo<[u8]>`).
            let fp = if self.cx.is_unsized(tys[fi]) { Pl { meta: pl.meta, ..fp } } else { fp };
            path.push(fi as u32);
            r = if short {
                self.bind_var_at(p, fp, tys[fi], origin, path)
            } else {
                self.bind_at(p, fp, tys[fi], origin, path)
            };
            path.pop();
            if r.is_err() {
                break;
            }
        }
        if enum_ {
            path.pop();
        }
        r
    }

    /// Whether `t` is an ADT with several variants (a path into it goes through a `VAR_STEP`).
    pub fn is_enum(&mut self, t: u32) -> bool {
        matches!(self.cx.kind_of(t), concorde_layout::tycx::Kind::Adt(a) if a.variants.len() > 1)
    }

    fn bind_slice(&mut self, pat: u32, pl: Pl, ty: u32, origin: Option<&Origin>, path: &mut Vec<u32>) -> R<()> {
        let (et, n, len) = self.slice_parts(pl, ty)?;
        let pats = self.kids(pat);
        let etl = self.tl(et)?;
        let is_rest = |s: &Self, p: u32| {
            s.nk(p) == k::PAT_REST
                || (s.nk(p) == k::PAT_IDENT && s.kids(p).first().is_some_and(|&c| s.nk(c) == k::PAT_REST))
        };
        let rest = pats.iter().position(|&p| is_rest(self, p));
        let base = self.addr(pl);
        for (i, &p) in pats.iter().enumerate() {
            if Some(i) == rest {
                // `rest @ ..`: the elements the others leave, a subslice (or a shorter array) from element `i`.
                if self.nk(p) == k::PAT_IDENT {
                    let bt = self.nty(p)?;
                    let sub = match self.cx.pointee(bt) {
                        Some(pt) if matches!(self.cx.tkind(pt), tk::SLICE | tk::ARRAY) => pt,
                        _ => bt,
                    };
                    let meta = match len {
                        Some(l) if self.cx.tkind(sub) == tk::SLICE => {
                            let c = self.konst(TY_I64, pats.len() as u64 - 1);
                            Some(self.b.bin_new(OP_SUB, TY_I64, l, c))
                        }
                        _ => None,
                    };
                    let start = Pl { b: Base::Ptr(base), off: i as u32 * etl.size, meta };
                    // A by-value `rest @ ..` of an array moves the elements it names (the others stay the array's:
                    // `let [_, rest @ ..] = arr;` leaves `arr[0]` to the array's drop).
                    let by_value = len.is_none()
                        && !self.guard_bind
                        && self.cx.tkind(sub) == tk::ARRAY
                        && self.binding_mode(p, sub)? == 0;
                    if by_value && self.cx.needs_drop(sub) {
                        let m = n.saturating_sub(pats.len() as u64 - 1);
                        let tl = self.tl(sub)?;
                        let lp = self.binding_local(p, sub)?;
                        self.copy(lp, start, tl.size);
                        if matches!(origin, Some(Origin::BoxTemp)) {
                            self.note_temp_move(start, tl.size);
                        }
                        for j in i as u64..i as u64 + m {
                            path.push(j as u32);
                            self.note_pat_move(origin, path);
                            path.pop();
                        }
                        self.set_local_flag(self.binding_root(p));
                    } else {
                        self.bind_var_at(p, start, sub, origin, path)?;
                    }
                }
                continue;
            }
            let ep = self.slice_elem(base, len, n, rest, i, pats.len(), etl.size);
            // An element of an array by its index (from the end after the `..`); a slice's cannot be moved out.
            let ei = match rest {
                Some(r) if i > r => n.wrapping_sub((pats.len() - i) as u64),
                _ => i as u64,
            };
            path.push(ei as u32);
            let r = self.bind_at(p, ep, et, origin, path);
            path.pop();
            r?;
        }
        Ok(())
    }

    /// How binding `node` binds a value of type `ty`: 0 by value, 1 by reference, 2 by mutable reference (read off the
    /// binding variable's type, which covers default binding modes).
    pub fn binding_mode(&mut self, node: u32, ty: u32) -> R<u8> {
        let bt = self.tb.ty[node as usize];
        if bt == 0 {
            return Ok(0);
        }
        let bt = self.mono(bt)?;
        if bt == ty {
            return Ok(0);
        }
        match self.cx.tkind(bt) {
            tk::REF if self.cx.pointee(bt) == Some(ty) => Ok(1),
            tk::REF_MUT if self.cx.pointee(bt) == Some(ty) => Ok(2),
            _ => Ok(0),
        }
    }

    /// The binding a binding node stands for: itself, or for a name an or-pattern repeats (`(x, 0) | (0, x)`), the
    /// first alternative's binding, whose local every alternative fills and every use names.
    pub fn binding_root(&self, node: u32) -> u32 {
        let al = &self.tb.body.alias;
        let mut d = node;
        for _ in 0..al.len() {
            match al.get(d as usize) {
                Some(&a) if a != concorde_check::ast::NONE => d = a,
                _ => break,
            }
        }
        self.or_alias.get(&d).copied().unwrap_or(d)
    }

    /// The by-name bindings (`PAT_IDENT`s that declare) in pattern `p`: (name, node).
    pub(crate) fn pat_names(&self, p: u32, out: &mut Vec<(u32, u32)>) {
        if self.nk(p) == k::PAT_IDENT && self.tb.body.res[p as usize] == 0 {
            out.push((self.tb.body.payload[p as usize], p));
        }
        for c in self.kids(p) {
            self.pat_names(c, out);
        }
    }

    /// The local of binding node `node` (declared here, or for a repeated or-pattern name, the first alternative's).
    fn binding_local(&mut self, node: u32, ty: u32) -> R<Pl> {
        let root = self.binding_root(node);
        if self.guard_bind {
            self.guard_refs.push(root);
        } else if self.guard_refs.contains(&root)
            && let Some(&(pl, _)) = self.locals.get(&root)
        {
            return Ok(pl);
        }
        match self.locals.get(&root) {
            // (Within one or-pattern every alternative binds the same local, whichever binds first.)
            Some(&(pl, _)) if root != node || self.or_roots.as_ref().is_some_and(|r| r.contains(&root)) => Ok(pl),
            _ => {
                if let Some(r) = self.or_roots.as_mut() {
                    r.push(root);
                }
                self.declare_local(root, ty)
            }
        }
    }

    /// Declares the local of binding node `node` for the matched place `pl` (path `path` of `origin`) of type `ty`.
    fn bind_var_at(&mut self, node: u32, pl: Pl, ty: u32, origin: Option<&Origin>, path: &[u32]) -> R<()> {
        let bm = self.binding_mode(node, ty)?;
        if self.guard_bind && bm == 0 {
            // In a match guard a by-value binding names the matched place (rustc binds it by reference until the guard
            // succeeds): nothing moves yet, and a failed guard leaves the value where it is.
            let root = self.binding_root(node);
            let slot = match self.guard_ptrs.get(&root) {
                Some(&s) => s,
                None => {
                    let s = self.b.slot(TY_PTR);
                    self.guard_ptrs.insert(root, s);
                    s
                }
            };
            let a = self.addr(pl);
            self.b.copy(TY_PTR, slot, a);
            self.locals.insert(root, (Pl { b: Base::Ptr(slot), off: 0, meta: None }, ty));
            self.guard_aliased.push(root);
            return Ok(());
        }
        if bm == 1 || bm == 2 {
            let rt = self.cx.tcx().mk(if bm == 2 { tk::REF_MUT } else { tk::REF }, ty, 0);
            let a = self.addr(pl);
            let v = match pl.meta {
                Some(m) => self.fat_v(a, m),
                None => crate::expr::V::Sc(a, TY_PTR),
            };
            let tl = self.tl(rt)?;
            let lp = self.binding_local(node, rt)?;
            self.store_v(lp, v, &tl);
            return Ok(());
        }
        let tl = self.tl(ty)?;
        let lp = self.binding_local(node, ty)?;
        self.copy(lp, pl, tl.size);
        if self.cx.needs_drop(ty) {
            if matches!(origin, Some(Origin::BoxTemp)) {
                self.note_temp_move(pl, tl.size);
            }
            self.note_pat_move(origin, path);
            self.set_local_flag(self.binding_root(node));
        }
        Ok(())
    }
}
