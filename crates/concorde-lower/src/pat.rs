//! Patterns: tests (jump to a failure block on mismatch) and bindings.

use crate::R;
use crate::fx::{Base, Fx, Pl};
use concorde_check::ast::k;
use concorde_codegen::ir::{Block, Slot};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

/// What owns the matched value: a binding that moves a droppable value out of it moves that part (or all of it).
#[derive(Clone, Debug)]
pub enum Origin {
    /// A local (its binding root) and the path of the matched place in it (`moves.rs`); `None`: a place the part
    /// paths do not reach, whose moves clear the whole local's flag.
    Local(u32, Option<Vec<u32>>),
    /// A temporary by its drop flag and type, and the path of the matched place in it, which holds all of its
    /// droppable contents (`Some(Option)`'s payload in a `for` loop); `None`: a place the paths do not reach. A move of
    /// the matched place clears the temporary's flag, a move of a part of it sets a flag of that part.
    Temp(Slot, u32, Option<Vec<u32>>),
    /// A place in the contents of a temporary box (`Fx::box_temps`) that is not all of them (`match (*gbox(t)).0 {
    /// .. }`): a binding that moves a part leaves the rest to the box's drop, which then frees it (`note_temp_move`).
    /// All of the contents are `Temp(box's flag, box type, Some([BOX_STEP]))`.
    BoxTemp,
    /// In a closure, the place `var` + projections that the closure captured only in parts (edition 2021: `let (_, b)
    /// = v;` captures `v.1`, TYPES.md rule 784): each binding reads its own capture (`bind_captured`).
    Captured(u32, Vec<concorde_check::capture_place::PK>),
}

impl Fx<'_, '_, '_> {
    pub fn scrutinee_origin(&mut self, n: u32) -> Option<Origin> {
        // A place of a local through fields and box contents (`match *boxed { .. }`): moves are of parts of it.
        if let Some((v, path)) = self.move_path(n)
            && self.lflag.contains_key(&v)
        {
            return Some(Origin::Local(v, Some(path)));
        }
        if let Some(o) = self.cap_ent_origin(n) {
            return Some(o);
        }
        let mut c = n;
        loop {
            match self.nk(c) {
                k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD => c = self.kids(c)[0],
                k::E_PATH => {
                    let r = self.tb.body.res[c as usize];
                    if !(res::class(r) == res::LOCAL && self.lflag.contains_key(&res::payload(r))) {
                        return None;
                    }
                    let v = res::payload(r);
                    let path = self.move_path(n).filter(|(root, _)| *root == v).map(|(_, p)| p);
                    return Some(Origin::Local(v, path));
                }
                _ => return None,
            }
        }
    }

    /// A place in a by-value capture of a `FnOnce` closure's body (`cap_ents`) that is not a whole local: the capture
    /// as a temporary with its flag, so a binding that moves a part of it sets a part flag and the body's end drops
    /// the rest (`let S0 { c, .. } = w.0;` with `w.0` captured whole dropped `w.0.c` again).
    fn cap_ent_origin(&mut self, n: u32) -> Option<Origin> {
        if self.cap_ents.is_empty() {
            return None;
        }
        let (var, projs) = self.chain_of_named(n)?;
        let v = self.binding_root(var);
        let path = self.cap_path(v, &projs)?;
        let (_, cp, flag) = self.cap_ents.iter().find(|(cv, cp, _)| *cv == v && path.starts_with(cp)).cloned()?;
        let caps = self.clo.as_ref()?.info.caps.clone();
        for cap in caps {
            if cap.kind != concorde_check::capture_place::VALUE || self.binding_root(cap.var) != v {
                continue;
            }
            if self.cap_path(cap.var, &cap.projs).as_deref() == Some(&cp[..]) {
                let t = self.mono(cap.place_ty).ok()?;
                return Some(Origin::Temp(flag, t, Some(path[cp.len()..].to_vec())));
            }
        }
        None
    }

    /// The place of the scrutinee `scr` of a `let`, `match`, `if let` or `while let`, its type, and what owns it: a
    /// local, or the temporary its value is put in (in the enclosing scope when `extend`: a `let` whose pattern binds
    /// by `ref`), or the temporary a place of it lies in.
    pub fn scrutinee(&mut self, scr: u32, extend: bool) -> R<(Pl, u32, Option<Origin>)> {
        // In a closure, a place the closure did not capture (edition 2021: `match p.0 { (_,) => .. }` reads nothing of
        // it, so rustc captures nothing): the patterns never read it, so any room of its type will do. Its root was
        // an unbound local of the closure's body before.
        if self.clo.is_some()
            && let Some((var, projs)) = self.chain_of_named(scr)
            && !self.locals.contains_key(&var)
            && self.capture_prefix(var, &projs)?.is_none()
        {
            let t = self.ety(scr)?;
            let tl = self.tl(t)?;
            // Parts of it captured (a `let` whose bindings take them): the bindings read the captures.
            let parts = self.clo.as_ref().is_some_and(|c| {
                c.info
                    .caps
                    .iter()
                    .any(|cap| cap.var == var && cap.projs.len() > projs.len() && cap.projs.starts_with(&projs))
            });
            let origin = parts.then_some(Origin::Captured(var, projs));
            return Ok((self.obj(tl.size, tl.align), t, origin));
        }
        let origin = self.scrutinee_origin(scr);
        let mark = self.temps.len();
        // A `let` that borrows a constant scrutinee (`let [_, ref x @ .., _] = [N(1), N(2), N(3)];`, `x` returned) is
        // promoted, as rustc promotes the borrow; in a const or static initializer the value goes in the data image
        // (rustc interns what the value points at), not in the frame the evaluation leaves (it read back as zeros,
        // tests/ui `array-slice-vec/subslice-patterns-const-eval.rs`).
        let promoted = extend && !self.promote && self.promotable(scr)?;
        if promoted {
            let t = self.ety(scr)?;
            if let Some(pl) = self.promoted_const(scr, t)? {
                return Ok((pl, t, origin));
            }
        }
        let st = self.adjusted(scr)?;
        match st {
            crate::expr::St::Vl(v, t) if extend && (promoted || self.promote) && !self.cx.needs_drop(t) => {
                Ok((self.promoted_place(v, t)?, t, origin))
            }
            crate::expr::St::Vl(v, t) => {
                let tl = self.tl(t)?;
                let p = self.v_place(v, &tl);
                if extend {
                    let si = self.scopes.len() - 1;
                    self.coro_extend_obj(p, si);
                }
                let mut own = None;
                if self.cx.needs_drop(t) {
                    let saved = std::mem::replace(&mut self.extending, extend);
                    let ext_to = self.extend_to;
                    if extend {
                        self.extend_to = self.scopes.len() - 1;
                    }
                    self.reg_temp(p, t);
                    (self.extending, self.extend_to) = (saved, ext_to);
                    own = Some(Origin::Temp(self.reg_temp_flag, t, Some(vec![])));
                }
                Ok((p, t, origin.or(own)))
            }
            crate::expr::St::P(p, t) => {
                let origin = origin
                    .or_else(|| {
                        self.temps[mark..]
                            .iter()
                            .rev()
                            .find(|e| e.pl.b == p.b && e.pl.off <= p.off)
                            .map(|e| Origin::Temp(e.flag, e.ty, (e.pl.off == p.off && e.ty == t).then(Vec::new)))
                    })
                    .or_else(|| self.box_temp_origin(p, t));
                Ok((p, t, origin))
            }
        }
    }

    /// The origin of a scrutinee place `p` (of type `t`) in the contents of a temporary box (`match *gbox(Some(d))
    /// { Some(x) => .. }`): a binding moves its part under the box's own flag (`BOX_STEP` paths, as for a local box), so
    /// the box's drop leaves out what moved, at run time (an arm that did not run moved nothing), then frees it.
    fn box_temp_origin(&mut self, p: Pl, t: u32) -> Option<Origin> {
        let &(_, bpl, sz) = self.box_temps.iter().rev().find(|&&(b, _, _)| b == p.b)?;
        let whole = p.off == 0 && self.tl(t).is_ok_and(|tl| tl.size == sz);
        let ent = self
            .temps
            .iter()
            .chain(self.scopes.iter().flatten())
            .rev()
            .find(|e| e.pl.b == bpl.b && e.pl.off == bpl.off);
        match ent {
            Some(e) if whole && self.cx.box_inner(e.ty) == Some(t) => {
                Some(Origin::Temp(e.flag, e.ty, Some(vec![crate::moves::BOX_STEP])))
            }
            _ => Some(Origin::BoxTemp),
        }
    }

    /// A binding moved the value at path `path` of `origin` (`bind_pat`): a part of a local sets the part's flag (the
    /// scan of `moves.rs` gave it one), a part of a temporary a flag made for it; a whole value clears its owner's flag.
    pub fn note_pat_move(&mut self, origin: Option<&Origin>, path: &[u32]) {
        let (flag, set) = match origin {
            // (`bind_var_at` notes the move by its place; `bind_captured` by its capture.)
            None | Some(Origin::BoxTemp) | Some(Origin::Captured(..)) => return,
            Some(Origin::Local(v, p)) => {
                let Some(&whole) = self.lflag.get(v) else { return };
                let l = match self.locals.get(v) {
                    Some(&(_, t)) => self.whole_len(t, path),
                    None => path.len(),
                };
                match (p, self.part_flag(*v, &path[..l])) {
                    (Some(_), Some(f)) if l > 0 => (f, 1),
                    _ => (whole, 0),
                }
            }
            Some(Origin::Temp(whole, t, pre)) => match pre {
                Some(pre) => {
                    let l = self.whole_len(*t, path);
                    // (A temporary box's contents moved: the box is still freed, `box_temp_origin`.)
                    if l > pre.len() || (l > 0 && path[0] == crate::moves::BOX_STEP) {
                        if !self.open_temps.contains(whole) {
                            self.open_temps.push(*whole);
                        }
                        (self.temp_part_flag(*whole, &path[..l]), 1)
                    } else {
                        (*whole, 0)
                    }
                }
                None => (*whole, 0),
            },
        };
        let c = self.konst(TY_I8, set);
        self.b.copy(TY_I8, flag, c);
    }

    /// Whether pattern `pat` binds a variable.
    pub fn pat_binds(&self, pat: u32) -> bool {
        match self.nk(pat) {
            k::PAT_IDENT => self.tb.body.res[pat as usize] == 0 || self.kids(pat).iter().any(|&c| self.pat_binds(c)),
            k::PAT_FIELD if self.fl(pat) & k::F_SHORTHAND != 0 => true,
            k::PAT_WILD | k::PAT_REST | k::PAT_LIT | k::PAT_RANGE | k::PAT_PATH => false,
            _ => self.kids(pat).iter().any(|&c| self.pat_binds(c)),
        }
    }

    pub(crate) fn deref_ref_pl(&mut self, pl: Pl, ty: u32, msg: &str) -> R<(Pl, u32)> {
        let pt = self.cx.pointee(ty).ok_or(msg)?;
        let tl = self.tl(ty)?;
        let v = self.load_v(pl, &tl);
        let (d, m) = self.ptr_parts(v, ty)?;
        Ok((Pl { b: Base::Ptr(d), off: 0, meta: m }, pt))
    }

    pub fn peel(&mut self, pat: u32, mut pl: Pl, mut ty: u32) -> R<(Pl, u32)> {
        let over = self.tb.pderef.get(&pat).copied().unwrap_or(0);
        for i in 0..self.tb.padj.get(&pat).copied().unwrap_or(0) {
            if over >> i & 1 != 0 {
                (pl, ty) = self.deref_pat_step(pl, ty, over >> 31 != 0)?;
            } else {
                (pl, ty) = self.deref_ref_pl(pl, ty, "pattern peels a non-reference")?;
            }
        }
        Ok((pl, ty))
    }

    /// One deref of a deref pattern (`deref_patterns`): a `Box`'s contents (builtin, rustc's `deref_pat_borrow_mode`),
    /// else `*Deref::deref(&p)`, or `*DerefMut::deref_mut(&mut p)` when the pattern binds by `ref mut` inside.
    pub fn deref_pat_step(&mut self, pl: Pl, ty: u32, want_mut: bool) -> R<(Pl, u32)> {
        if self.cx.box_inner(ty).is_some() {
            return self.box_deref(pl, ty);
        }
        let (t, p) = self.overloaded_deref(pl, ty, want_mut)?;
        Ok((p, t))
    }

    /// The number of peel steps of pattern `pat` when every one is a `Box`'s deref (a move out of the contents is a
    /// move of that part of the box), else `None`.
    pub fn box_peels(&mut self, pat: u32, mut ty: u32) -> Option<u32> {
        let n = self.tb.padj.get(&pat).copied().unwrap_or(0);
        let over = self.tb.pderef.get(&pat).copied().unwrap_or(0);
        for i in 0..n {
            if over >> i & 1 == 0 {
                return None;
            }
            ty = self.cx.box_inner(ty)?;
        }
        Some(n)
    }

    /// The variant a constructor-like pattern node names (its path child's resolution, or the node's own).
    pub fn pat_def(&self, pat: u32) -> Option<u32> {
        let path = if matches!(self.nk(pat), k::PAT_PATH | k::PAT_IDENT) { pat } else { self.kids(pat)[0] };
        // A type-relative path (`Self::CONST`) or `Self { .. }` names what the checker resolved it to.
        let r = self.tb.body.res[path as usize];
        if self.tb.body.rest[path as usize] & 0xFF != 0
            || matches!(res::class(r), res::SELF_TY_ALIAS | res::SELF_CTOR)
            || self.fl(path) & k::F_QSELF != 0
            || (res::class(r) == res::DEF && self.cx.w.kind(res::payload(r)) == dk::TY_ALIAS)
        {
            return self.tb.callee.get(&path).map(|c| c.0);
        }
        let r = self.tb.body.res[path as usize];
        match res::class(r) {
            res::DEF => Some(res::payload(r)),
            _ => None,
        }
    }

    pub fn test_variant(&mut self, pl: Pl, ty: u32, vi: usize, fail: Block) -> R<()> {
        let tl = self.tl(ty)?;
        // One variant laid out: the others are absent (uninhabited, `Err(_)` of a `Result<(), Infallible>`), and a
        // pattern naming one of them never matches (the comparison of two constants below): `match r { Err(e) => match
        // e {}, Ok(()) => .. }` takes the second arm (`array::from_fn`'s `ControlFlow<NeverShortCircuitResidual, ()>`).
        match tl.l.variants {
            concorde_layout::data::Variants::Single { index } if index == vi => return Ok(()),
            concorde_layout::data::Variants::Single { .. } | concorde_layout::data::Variants::Multiple { .. } => {}
            concorde_layout::data::Variants::Empty => return Ok(()),
        }
        let idx = self.variant_index(pl, ty)?;
        let c = self.konst(TY_I64, vi as u64);
        self.b.jmp_cmp(OP_JMP_NE, TY_I64, idx, c, fail);
        Ok(())
    }

    /// The field patterns of a tuple-struct pattern: all children after its path (a field pattern can itself be a
    /// path, `Some(Align::Left)`), borrowed directly from a stack-inline `Kids` slice.
    #[inline]
    pub fn sub_pats_slice<'k>(&self, kids: &'k [u32]) -> &'k [u32] {
        match kids.first() {
            Some(&p) if self.nk(p) == k::PAT_PATH => &kids[1..],
            _ => kids,
        }
    }

    /// Iterates `(pattern, field index)` pairs of a positional pattern list with an optional `..` among them
    /// without heap allocation (and without borrowing `self` during iteration).
    #[inline]
    pub fn positional<'p>(&self, pats: &'p [u32], nfields: usize) -> impl Iterator<Item = (u32, usize)> + 'p {
        let rest = pats.iter().position(|&p| self.nk(p) == k::PAT_REST);
        let len = pats.len();
        pats.iter().enumerate().filter_map(move |(i, &p)| match rest {
            Some(r) if i == r => None,
            Some(r) if i > r => Some((p, nfields - (len - i))),
            _ => Some((p, i)),
        })
    }

    pub fn struct_fields(&mut self, pat: u32, def: u32) -> Vec<(u32, usize)> {
        let fields = self.cx.f.fields.get(&def).map_or(&[][..], Vec::as_slice);
        let mut out = vec![];
        for c in self.kids(pat) {
            if self.nk(c) == k::PAT_FIELD
                && let Some(fi) = self.tb.body.field_pos(c, fields, |f| self.cx.w.defs[f as usize].name)
            {
                out.push((c, fi));
            }
        }
        out
    }

    pub(crate) fn is_rest_pat(&self, p: u32) -> bool {
        self.nk(p) == k::PAT_REST
            || (self.nk(p) == k::PAT_IDENT && self.kids(p).first().is_some_and(|&c| self.nk(c) == k::PAT_REST))
    }

    pub(crate) fn tuple_struct_def(&mut self, pat: u32, ty: u32) -> R<u32> {
        match self.pat_def(pat) {
            Some(d) => Ok(d),
            None if self.cx.tkind(ty) == tk::ADT && self.cx.w.kind(self.cx.ent(ty)[1]) == dk::STRUCT => {
                Ok(self.cx.ent(ty)[1])
            }
            None => Err("tuple-struct pattern path".into()),
        }
    }

    pub fn test_pat(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        let (pl, ty) = self.peel(pat, pl, ty)?;
        // A scrutinee of type `!` (`match return 1 { 2 => .. }`) is never reached.
        if self.cx.tkind(ty) == tk::NEVER {
            return Ok(());
        }
        match self.nk(pat) {
            k::PAT_WILD | k::PAT_REST => Ok(()),
            k::PAT_PAREN => self.test_pat(self.kids(pat)[0], pl, ty, fail),
            k::PAT_IDENT => {
                if self.tb.body.res[pat as usize] != 0 {
                    return self.test_path_pat(pat, pl, ty, fail);
                }
                match self.kids(pat).first() {
                    Some(&sub) if self.fl(pat) & k::F_HAS_SUB != 0 => self.test_pat(sub, pl, ty, fail),
                    _ => Ok(()),
                }
            }
            k::PAT_PATH => self.test_path_pat(pat, pl, ty, fail),
            k::PAT_LIT => self.test_lit(pat, pl, ty, fail),
            k::PAT_RANGE => self.test_range(pat, pl, ty, fail),
            k::PAT_REF => {
                let (rp, pt) = self.deref_ref_pl(pl, ty, "`&` pattern on a non-reference")?;
                self.test_pat(self.kids(pat)[0], rp, pt, fail)
            }
            k::PAT_TUPLE | k::PAT_TUPLE_STRUCT => {
                let kids = self.kids(pat);
                let (vi, pats) = if self.nk(pat) == k::PAT_TUPLE {
                    (0, &kids[..])
                } else {
                    let def = self.tuple_struct_def(pat, ty)?;
                    let vi = self.cx.variant_of_def(def);
                    self.test_variant(pl, ty, vi, fail)?;
                    (vi, self.sub_pats_slice(&kids))
                };
                let tys = self.field_tys(ty, vi)?;
                for (p, fi) in self.positional(pats, tys.len()) {
                    let fp = self.field_pl(pl, ty, vi, fi)?;
                    let fp = self.tail_meta(fp, pl, tys[fi]);
                    self.test_pat(p, fp, tys[fi], fail)?;
                }
                Ok(())
            }
            k::PAT_STRUCT => {
                let def = self.pat_def(pat).unwrap_or_else(|| self.cx.ent(ty)[1]);
                let vi = self.cx.variant_of_def(def);
                self.test_variant(pl, ty, vi, fail)?;
                let tys = self.field_tys(ty, vi)?;
                for (c, fi) in self.struct_fields(pat, def) {
                    let fp = self.field_pl(pl, ty, vi, fi)?;
                    let fp = self.tail_meta(fp, pl, tys[fi]);
                    if self.fl(c) & k::F_SHORTHAND == 0 {
                        self.test_pat(self.kids(c)[0], fp, tys[fi], fail)?;
                    }
                }
                Ok(())
            }
            k::PAT_SLICE => self.test_slice(pat, pl, ty, fail),
            k::PAT_BOX => {
                let (bp, inner) = if self.fl(pat) & k::F_PAT_DEREF != 0 {
                    let m = self.tb.pderef.get(&pat).is_some_and(|&o| o >> 31 != 0);
                    self.deref_pat_step(pl, ty, m)?
                } else {
                    self.box_deref(pl, ty)?
                };
                self.test_pat(self.kids(pat)[0], bp, inner, fail)
            }
            k::PAT_OR => {
                // Which alternative matched, for `bind_pat` (only when one binds something).
                let sel = self.pat_binds(pat).then(|| self.b.slot(TY_I64));
                let alts = self.kids(pat);
                let ok = self.b.new_block();
                // A guarded arm being retried (`match_expr`): only the alternative in `f` is tested.
                if let Some(&f) = self.or_force.get(&pat) {
                    for (i, &a) in alts.iter().enumerate() {
                        let skip = self.b.new_block();
                        let iv = self.konst(TY_I64, i as u64);
                        self.b.jmp_cmp(OP_JMP_NE, TY_I64, f, iv, skip);
                        self.test_pat(a, pl, ty, fail)?;
                        if let Some(s) = sel {
                            self.b.konst(TY_I64, s, i as u64);
                        }
                        self.goto(ok);
                        self.b.place(skip);
                    }
                    self.goto(fail);
                    self.enter(ok);
                    if let Some(s) = sel {
                        self.or_sel.insert(pat, s);
                    }
                    return Ok(());
                }
                for (i, &a) in alts.iter().enumerate() {
                    let last = i + 1 == alts.len();
                    let next = if last { fail } else { self.b.new_block() };
                    self.test_pat(a, pl, ty, next)?;
                    if let Some(s) = sel {
                        self.b.konst(TY_I64, s, i as u64);
                    }
                    if last {
                        break;
                    }
                    self.goto(ok);
                    self.b.place(next);
                }
                self.enter(ok);
                if let Some(s) = sel {
                    self.or_sel.insert(pat, s);
                }
                Ok(())
            }
            kd => Err(format!("unsupported pattern {}", concorde_check::ast::k::kind_name(kd))),
        }
    }

    fn test_scalar_eq(&mut self, ty: u32, sty: u8, a: Slot, c: Slot, fail: Block) -> R<()> {
        if self.is_f16(ty) || self.is_f128(ty) {
            let crate::expr::V::Sc(eq, _) = self.compare(k::B_EQ, ty, a, c)? else {
                return Err("comparison".into());
            };
            self.b.jmp_z(eq, fail);
        } else if sty == TY_F32 || sty == TY_F64 {
            let eq = self.b.cmp_new(OP_FCMP_EQ, sty, a, c);
            self.b.jmp_z(eq, fail);
        } else {
            let sty = if sty == TY_PTR { TY_I64 } else { sty };
            self.b.jmp_cmp(OP_JMP_NE, sty, a, c, fail);
        }
        Ok(())
    }

    fn test_path_pat(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        let def = self.pat_def(pat).ok_or("path pattern")?;
        match self.cx.w.kind(def) {
            dk::VARIANT | dk::STRUCT => {
                let vi = self.cx.variant_of_def(def);
                self.test_variant(pl, ty, vi, fail)
            }
            dk::CONST | dk::ASSOC_CONST => {
                let tl = self.tl(ty)?;
                let v = self.const_value(def, pat, ty)?;
                match tl.sc {
                    Some(sty) if !matches!(self.cx.tkind(ty), tk::REF | tk::REF_MUT) => {
                        let c = self.sc(v, sty)?;
                        let a = self.ld(pl, sty);
                        self.test_scalar_eq(ty, sty, a, c, fail)
                    }
                    _ => self.test_eq_value(pl, ty, v, fail),
                }
            }
            kd => Err(format!("path pattern of def kind {kd}")),
        }
    }

    /// `(negated, literal_token_text)` for a `PAT_LIT` node (`-0x80` has `-` at `body.tok[pat]` and `0x80` at `tok + 1`).
    fn pat_lit_token(&self, pat: u32) -> Option<(bool, String)> {
        let ex = self.cx.prov.as_ref()?.ex;
        let mut tok = *self.tb.body.tok.get(pat as usize)? as usize;
        let first = ex.src.text(*ex.toks.lo.get(tok)?, *ex.toks.hi.get(tok)?);
        let neg = first == b"-";
        if neg {
            tok += 1;
        }
        let text = String::from_utf8_lossy(ex.src.text(*ex.toks.lo.get(tok)?, *ex.toks.hi.get(tok)?)).into_owned();
        Some((neg, text))
    }

    /// The value of a range bound or literal pattern: a literal, or a const (`..MAX_ONE_B`, `..=char::MAX`) evaluated
    /// at compile time.
    fn lit_slot(&mut self, pat: u32, sty: u8, signed: bool) -> R<Slot> {
        if self.nk(pat) == k::PAT_PATH {
            let r = self.tb.body.res[pat as usize];
            let (def, args) = match self.mono_callee(pat)? {
                Some((d, a)) => (d, a),
                None if concorde_resolve::consts::res::class(r) == concorde_resolve::consts::res::DEF => {
                    (concorde_resolve::consts::res::payload(r), vec![])
                }
                None => return Err("range pattern bound path".into()),
            };
            let v = self.cx.eval_const(def, &args)?;
            let bytes = &v.bytes;
            let mut b = [0u8; 16];
            b[..bytes.len().min(16)].copy_from_slice(&bytes[..bytes.len().min(16)]);
            let x = u128::from_le_bytes(b);
            return Ok(if sty == TY_I128 { self.konst128(x) } else { self.konst(sty, x as u64) });
        }
        let v = self.tb.body.litval[pat as usize];
        let float = self.tb.body.lit[pat as usize] == concorde_check::ast::lit::FLOAT;
        let v = match sty {
            TY_F32 => {
                let fallback = if float { (f64::from_bits(v) as f32).to_bits() as u64 } else { (v as f32).to_bits() as u64 };
                self.pat_lit_token(pat)
                    .and_then(|(neg, s)| {
                        let b = crate::aggr::f32_text_bits(&s).or_else(|| crate::quad::float_bits(&s, 23, 8))? as u64;
                        Some(if neg { b | (1u64 << 31) } else { b })
                    })
                    .unwrap_or(fallback)
            }
            TY_F64 if !float => self
                .pat_lit_token(pat)
                .and_then(|(neg, s)| {
                    let b = crate::aggr::f64_text_bits(&s)?;
                    Some(if neg { b | (1u64 << 63) } else { b })
                })
                .unwrap_or_else(|| (v as f64).to_bits()),
            // An `f16` literal: its bits (the flat body keeps it as an `f64`).
            TY_I16 if float => crate::half::f16_bits(f64::from_bits(v)) as u64,
            // An `f128` one: from its text (its sign is the `f64`'s), else (a macro's) exactly from the `f64`.
            TY_I128 if float => {
                let x = f64::from_bits(v);
                let b = match self.pat_lit_token(pat).and_then(|(neg, t)| {
                    Some((neg, crate::quad::float_bits(&t, 112, 15)?))
                }) {
                    Some((neg, b)) => b | ((neg || x.is_sign_negative()) as u128) << 127,
                    None => f128_of_f64(x),
                };
                return Ok(self.konst128(b));
            }
            // 128-bit integer pattern literal (`-0x80..=0x7f`, `i128::MIN`, `> u64::MAX` `u128`): parse full 128-bit
            // magnitude + sign from the token text so negative `i128` bounds are sign-extended to 128 bits instead of
            // zero-extending the 64-bit `litval`!
            TY_I128 => {
                let x = pat_int128_bits(self.pat_lit_token(pat).as_ref().map(|(n, s)| (*n, s.as_str())), v, signed);
                return Ok(self.konst128(x));
            }
            _ => v,
        };
        Ok(self.konst(sty, v))
    }

    /// `PartialEq::eq(&place, &value)`, to `fail` when false.
    fn test_eq_value(&mut self, pl: Pl, ty: u32, v: crate::expr::V, fail: Block) -> R<()> {
        let tr = self.cx.sess.lang.ops[k::B_EQ as usize];
        let f = self.cx.trait_fn(tr, "eq")?;
        let tl = self.tl(ty)?;
        let cpl = self.v_place(v, &tl);
        let rt = self.ref_ty(ty, false);
        let (a, b) = (self.ptr_v(pl), self.ptr_v(cpl));
        let r = self.call_def(f, vec![ty, ty], vec![(a, rt), (b, rt)], concorde_ty::consts::ty::BOOL)?;
        let r = self.sc(r, TY_I8)?;
        self.b.jmp_z(r, fail);
        Ok(())
    }

    fn test_lit(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        if self.cx.tkind(ty) == tk::REF && self.tb.body.lit[pat as usize] == concorde_check::ast::lit::STR {
            return self.test_str_lit(pat, pl, fail);
        }
        // A string literal against a `str` place (`deref_patterns`).
        if self.cx.tkind(ty) == tk::STR && self.tb.body.lit[pat as usize] == concorde_check::ast::lit::STR {
            let d = self.addr_deferred(pl, crate::coro_live::EV_USE);
            return self.compare_bytes(pat, d, Some(pl.meta.ok_or("str place without a length")?), fail);
        }
        if self.tb.body.lit[pat as usize] == concorde_check::ast::lit::BYTESTR {
            return self.test_bytes_lit(pat, pl, ty, fail);
        }
        let tl = self.tl(ty)?;
        let sty = tl.sc.ok_or("literal pattern of a non-scalar")?;
        let signed = self.cx.tint(ty).is_some_and(|x| x.1);
        let c = self.lit_slot(pat, sty, signed)?;
        let a = self.ld(pl, sty);
        self.test_scalar_eq(ty, sty, a, c, fail)
    }

    /// A byte string literal pattern (`b"abc"`) against `[u8; N]`, `&[u8; N]`, `[u8]` or `&[u8]`: the length (for
    /// slices), then the bytes.
    fn test_bytes_lit(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        let (place, t) = if matches!(self.cx.tkind(ty), tk::REF | tk::REF_MUT) {
            self.deref_ref_pl(pl, ty, "byte string pattern")?
        } else {
            (pl, ty)
        };
        let len = match self.cx.tkind(t) {
            tk::ARRAY => None,
            tk::SLICE => Some(place.meta.ok_or("byte string pattern against a slice without a length")?),
            _ => return Err(format!("byte string pattern against {}", self.cx.show(t))),
        };
        let d = self.addr_deferred(place, crate::coro_live::EV_USE);
        self.compare_bytes(pat, d, len, fail)
    }

    fn test_str_lit(&mut self, pat: u32, pl: Pl, fail: Block) -> R<()> {
        let (d, m) = self.load_fat(pl);
        self.compare_bytes(pat, d, Some(m), fail)
    }

    /// The bytes at `d` (`len` of them, when not known statically) equal the string literal `pat`'s, else to `fail`.
    fn compare_bytes(&mut self, pat: u32, d: Slot, len_slot: Option<Slot>, fail: Block) -> R<()> {
        let val = self.tb.body.litval[pat as usize];
        let (off, len) = ((val >> 32) as usize, (val & 0xFFFF_FFFF) as usize);
        let bytes = self.tb.body.lits[off..off + len].to_vec();
        let l = self.konst(TY_I64, len as u64);
        if let Some(m) = len_slot {
            self.b.jmp_cmp(OP_JMP_NE, TY_I64, m, l, fail);
        }
        if len > 0 {
            let ro = self.cx.rodata(self.b.m, &bytes);
            let p = self.tmp(TY_PTR);
            self.b.global_addr(p, true, ro);
            let imp = self.import_c("memcmp");
            let r = self.b.call_ext(imp, &[(TY_PTR, d), (TY_PTR, p), (TY_I64, l)], Some(TY_I32)).unwrap();
            let z = self.konst(TY_I32, 0);
            self.b.jmp_cmp(OP_JMP_NE, TY_I32, r, z, fail);
        }
        Ok(())
    }

    fn test_range(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        let tl = self.tl(ty)?;
        let sty = tl.sc.ok_or("range pattern of a non-scalar")?;
        let signed = self.cx.tint(ty).is_some_and(|x| x.1);
        let (lt, le) = if signed { (OP_JMP_SLT, OP_JMP_SLE) } else { (OP_JMP_ULT, OP_JMP_ULE) };
        let a = self.ld(pl, sty);
        let my_lo = self.tb.body.span[pat as usize][0];
        let incl = self.fl(pat) & k::F_RANGE_INCL != 0;
        let half = self.is_f16(ty);
        let (a, fty) = if half { (self.half_to(a, TY_F32), TY_F32) } else { (a, sty) };
        for c in self.kids(pat) {
            let is_lo = self.tb.body.span[c as usize][0] == my_lo;
            let cv = self.lit_slot(c, sty, signed)?;
            let (cv, sty) = if half { (self.half_to(cv, TY_F32), fty) } else { (cv, sty) };
            // `f128`: compiler_builtins' comparisons (false for NaN).
            if self.is_f128(ty) {
                let ok = match (is_lo, incl) {
                    (true, _) => self.compare_f128(k::B_LE, cv, a)?,
                    (false, true) => self.compare_f128(k::B_LE, a, cv)?,
                    (false, false) => self.compare_f128(k::B_LT, a, cv)?,
                };
                let ok = self.sc(ok, TY_I8)?;
                self.b.jmp_z(ok, fail);
                continue;
            }
            // Floats: `lo <= a`, `a <= hi`, `a < hi` must hold (false for NaN), as float compares (`f16` as the `f32`
            // it widens to exactly).
            if sty == TY_F32 || sty == TY_F64 {
                let ok = match (is_lo, incl) {
                    (true, _) => self.b.cmp_new(OP_FCMP_LE, sty, cv, a),
                    (false, true) => self.b.cmp_new(OP_FCMP_LE, sty, a, cv),
                    (false, false) => self.b.cmp_new(OP_FCMP_LT, sty, a, cv),
                };
                self.b.jmp_z(ok, fail);
                continue;
            }
            if is_lo {
                self.b.jmp_cmp(lt, sty, a, cv, fail);
            } else if incl {
                self.b.jmp_cmp(lt, sty, cv, a, fail);
            } else {
                self.b.jmp_cmp(le, sty, cv, a, fail);
            }
        }
        Ok(())
    }

    /// A field place `fp` of the value at `pl`: an unsized tail field keeps the value's metadata.
    pub fn tail_meta(&mut self, fp: Pl, pl: Pl, fty: u32) -> Pl {
        if self.cx.is_unsized(fty) { Pl { meta: pl.meta, ..fp } } else { fp }
    }

    pub fn slice_parts(&mut self, pl: Pl, ty: u32) -> R<(u32, u64, Option<Slot>)> {
        match self.cx.tkind(ty) {
            tk::ARRAY => {
                let (et, n) = self.array_parts(ty)?;
                Ok((et, n, None))
            }
            tk::SLICE => Ok((self.cx.ent(ty)[1], 0, pl.meta)),
            _ => Err("slice pattern on a non-slice".into()),
        }
    }

    fn test_slice(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        let (et, n, len) = self.slice_parts(pl, ty)?;
        let pats = self.kids(pat);
        let rest = pats.iter().position(|&p| self.is_rest_pat(p));
        let fixed = pats.len() - rest.is_some() as usize;
        if let Some(len) = len {
            let c = self.konst(TY_I64, fixed as u64);
            if rest.is_some() {
                self.b.jmp_cmp(OP_JMP_ULT, TY_I64, len, c, fail);
            } else {
                self.b.jmp_cmp(OP_JMP_NE, TY_I64, len, c, fail);
            }
        }
        let etl = self.tl(et)?;
        let base = self.addr(pl);
        for (i, &p) in pats.iter().enumerate() {
            if Some(i) == rest {
                continue;
            }
            let ep = self.slice_elem(base, len, n, rest, i, pats.len(), etl.size);
            self.test_pat(p, ep, et, fail)?;
        }
        Ok(())
    }

    /// The place of element `i` of a slice pattern (from the end after the `..`).
    #[allow(clippy::too_many_arguments)]
    pub fn slice_elem(
        &mut self,
        base: Slot,
        len: Option<Slot>,
        n: u64,
        rest: Option<usize>,
        i: usize,
        total: usize,
        size: u32,
    ) -> Pl {
        match rest {
            Some(r) if i > r => {
                let from_end = (total - i) as u64;
                let l = match len {
                    Some(l) => l,
                    None => self.konst(TY_I64, n),
                };
                let c = self.konst(TY_I64, from_end);
                let idx = self.tmp(TY_I64);
                self.b.bin(OP_SUB, TY_I64, idx, l, c);
                let p = self.scaled_ptr(base, idx, size);
                Pl { b: Base::Ptr(p), off: 0, meta: None }
            }
            _ => Pl { b: Base::Ptr(base), off: i as u32 * size, meta: None },
        }
    }
}

/// The bits of the `f128` equal to `x` (exact).
fn f128_of_f64(x: f64) -> u128 {
    let b = x.to_bits();
    let sign = ((b >> 63) as u128) << 127;
    let (e, m) = (((b >> 52) & 0x7FF) as i64, (b & ((1 << 52) - 1)) as u128);
    match e {
        0x7FF => sign | 0x7FFF << 112 | m << 60,
        0 if m == 0 => sign,
        0 => {
            // A subnormal: normalized, its top bit implicit.
            let p = 127 - m.leading_zeros() as i64;
            sign | ((p - 1074 + 16383) as u128) << 112 | ((m << (112 - p)) & ((1 << 112) - 1))
        }
        _ => sign | ((e - 1023 + 16383) as u128) << 112 | m << 60,
    }
}

/// Computes the full 128-bit two's-complement bit pattern of a `PAT_LIT` integer bound (`i128` or `u128`).
fn pat_int128_bits(tok: Option<(bool, &str)>, fallback_litval: u64, signed: bool) -> u128 {
    if let Some((neg, text)) = tok
        && let Some(mag) = crate::aggr::parse_int_lit128(text)
    {
        return if neg { mag.wrapping_neg() } else { mag };
    }
    if signed { (fallback_litval as i64) as i128 as u128 } else { fallback_litval as u128 }
}

#[cfg(test)]
mod tests {
    use super::pat_int128_bits;

    #[test]
    fn pat_int128_bits_sign_extends_negative_bounds_and_handles_full_128bit_range() {
        // `Integer::fit_signed` bounds (`crates/concorde-layout/src/abi.rs`):
        assert_eq!(pat_int128_bits(Some((true, "0x80")), 0x80u64.wrapping_neg(), true) as i128, -0x80i128);
        assert_eq!(pat_int128_bits(Some((false, "0x7f")), 0x7f, true) as i128, 0x7fi128);
        assert_eq!(pat_int128_bits(Some((true, "0x8000")), 0x8000u64.wrapping_neg(), true) as i128, -0x8000i128);
        assert_eq!(
            pat_int128_bits(Some((true, "0x8000_0000_0000_0000")), 0x8000_0000_0000_0000u64.wrapping_neg(), true)
                as i128,
            i64::MIN as i128,
        );
        // Full 128-bit extremes (`i128::MIN` and `u128::MAX`):
        assert_eq!(
            pat_int128_bits(Some((true, "170_141_183_460_469_231_731_687_303_715_884_105_728i128")), 0, true) as i128,
            i128::MIN,
        );
        assert_eq!(
            pat_int128_bits(Some((false, "340_282_366_920_938_463_463_374_607_431_768_211_455u128")), u64::MAX, false),
            u128::MAX,
        );
        // Fallback without token text still sign-extends negative 64-bit `litval` for signed `i128`.
        assert_eq!(pat_int128_bits(None, (-128i64) as u64, true) as i128, -128i128);
        assert_eq!(pat_int128_bits(None, u64::MAX, false), u64::MAX as u128);
    }
}
