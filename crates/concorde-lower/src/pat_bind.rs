//! Pattern bindings: declaring the locals a matched pattern introduces.

use crate::R;
use crate::fx::{Base, Fx, Pl};
use crate::pat::Origin;
use concorde_check::ast::k;
use concorde_codegen::opcodes::*;
use concorde_ty::consts::tk;

impl Fx<'_, '_, '_> {
    pub fn bind_pat(&mut self, pat: u32, pl: Pl, ty: u32, origin: Option<Origin>) -> R<()> {
        let (pl, ty) = self.peel(pat, pl, ty)?;
        match self.nk(pat) {
            k::PAT_WILD | k::PAT_REST | k::PAT_LIT | k::PAT_RANGE | k::PAT_PATH => Ok(()),
            k::PAT_PAREN => self.bind_pat(self.kids(pat)[0], pl, ty, origin),
            k::PAT_IDENT => {
                if self.tb.body.res[pat as usize] != 0 {
                    return Ok(());
                }
                self.bind_var(pat, pl, ty, origin)?;
                match self.kids(pat).first() {
                    Some(&sub) if self.fl(pat) & k::F_HAS_SUB != 0 => self.bind_pat(sub, pl, ty, origin),
                    _ => Ok(()),
                }
            }
            k::PAT_REF => {
                let pt = self.cx.pointee(ty).ok_or("`&` pattern")?;
                let tl = self.tl(ty)?;
                let v = self.load_v(pl, &tl);
                let (d, m) = self.ptr_parts(v, ty)?;
                self.bind_pat(self.kids(pat)[0], Pl { b: Base::Ptr(d), off: 0, meta: m }, pt, None)
            }
            k::PAT_TUPLE => {
                let tys = self.field_tys(ty, 0)?;
                let pats = self.kids(pat);
                for (p, fi) in self.positional(&pats, tys.len()) {
                    let fp = self.field_pl(pl, ty, 0, fi)?;
                    self.bind_pat(p, fp, tys[fi], origin)?;
                }
                Ok(())
            }
            k::PAT_TUPLE_STRUCT => {
                let def = self.pat_def(pat).ok_or("tuple-struct pattern path")?;
                let vi = self.variant_of_def(def);
                let tys = self.field_tys(ty, vi)?;
                let pats = self.sub_pats(pat);
                for (p, fi) in self.positional(&pats, tys.len()) {
                    let fp = self.field_pl(pl, ty, vi, fi)?;
                    self.bind_pat(p, fp, tys[fi], origin)?;
                }
                Ok(())
            }
            k::PAT_STRUCT => {
                let def = self.pat_def(pat).unwrap_or_else(|| self.cx.ent(ty)[1]);
                let vi = self.variant_of_def(def);
                let tys = self.field_tys(ty, vi)?;
                for (c, fi) in self.struct_fields(pat, def) {
                    let fp = self.field_pl(pl, ty, vi, fi)?;
                    if self.fl(c) & k::F_SHORTHAND != 0 {
                        self.bind_var(c, fp, tys[fi], origin)?;
                    } else {
                        self.bind_pat(self.kids(c)[0], fp, tys[fi], origin)?;
                    }
                }
                Ok(())
            }
            k::PAT_SLICE => self.bind_slice(pat, pl, ty, origin),
            // `box p`: `p` binds in the box's contents. A move out of them clears the scrutinee's flag, as any partial
            // move by a pattern does here.
            k::PAT_BOX => {
                let (bp, inner) = self.box_deref(pl, ty)?;
                self.bind_pat(self.kids(pat)[0], bp, inner, origin)
            }
            k::PAT_OR => Ok(()),
            kd => Err(format!("unsupported pattern {}", concorde_check::ast::k::kind_name(kd))),
        }
    }

    fn bind_slice(&mut self, pat: u32, pl: Pl, ty: u32, origin: Option<Origin>) -> R<()> {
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
                    self.bind_var(p, start, sub, origin)?;
                }
                continue;
            }
            let ep = self.slice_elem(base, len, n, rest, i, pats.len(), etl.size);
            self.bind_pat(p, ep, et, origin)?;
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
        d
    }

    /// The local of binding node `node` (declared here, or for a repeated or-pattern name, the first alternative's).
    fn binding_local(&mut self, node: u32, ty: u32) -> R<Pl> {
        let root = self.binding_root(node);
        match self.locals.get(&root) {
            Some(&(pl, _)) if root != node => Ok(pl),
            _ => self.declare_local(root, ty),
        }
    }

    /// Declares the local of binding node `node` for the matched place `pl` of type `ty`.
    pub fn bind_var(&mut self, node: u32, pl: Pl, ty: u32, origin: Option<Origin>) -> R<()> {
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
            self.clear_origin(origin);
            self.set_local_flag(self.binding_root(node));
        }
        Ok(())
    }
}
