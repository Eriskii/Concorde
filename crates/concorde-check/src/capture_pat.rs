//! Patterns for the use visitor: the places each sub-pattern matches (`cat_pattern`), whether the scrutinee is read
//! (`maybe_read_scrutinee`), and the borrows / moves bindings perform (`walk_pat`).

use crate::ast::k;
use crate::capture_place::*;
use crate::capture_use::Vis;
use crate::cx::is_pat_kind;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

impl Vis<'_, '_> {
    fn pat_kids(&self, pat: u32) -> Vec<u32> {
        self.b.kid_list(pat).into_iter().filter(|&c| is_pat_kind(self.b.kind[c as usize])).collect()
    }

    fn multivariant(&mut self, t: u32) -> bool {
        let e = self.c.ent(t);
        e[0] == tk::ADT && self.c.f.variants.get(&e[1]).is_some_and(|v| v.len() > 1)
    }

    /// Def of the ctor/struct/const a pattern path resolves to (`callee` first for type aliases, `Self`, and
    /// type-relative paths recorded by `fire_pat`).
    fn pat_def(&self, path: u32) -> Option<u32> {
        if let Some(cal) = self.c.callee.get(&self.g(path)) {
            return Some(cal.def);
        }
        let r = self.b.res[path as usize];
        (res::class(r) == res::DEF).then(|| res::payload(r))
    }

    fn variant_field(&mut self, place: &Place, d: u32, i: usize) -> Option<Place> {
        let e = self.c.ent(place.ty());
        if e[0] != tk::ADT {
            return None;
        }
        let vidx = if self.c.w.kind(d) == dk::VARIANT {
            self.c.f.variants.get(&e[1])?.iter().position(|&v| v == d)? as u32
        } else {
            0
        };
        let fields = self.c.f.fields.get(&d)?.clone();
        let fd = *fields.get(i)?;
        let args = self.c.list(e[2]);
        let ft = self.c.s.tcx.subst(self.c.w.ty_of[fd as usize], &args);
        let ft = self.c.norm_now(self.bi, ft);
        Some(place.with(PK::Field(i as u32, vidx), ft))
    }

    pub fn cat_pat(&mut self, mut place: Place, pat: u32, out: &mut Vec<(Place, u32)>) {
        let b = self.b;
        let peeled = self.c.padj.get(&self.g(pat)).copied().unwrap_or(0);
        let over = self.c.pover.get(&self.g(pat)).copied();
        for i in 0..peeled {
            // A deref pattern's deref of a smart pointer other than a box borrows the place and matches a temporary
            // (rustc's `walk_pat` for `PatKind::Deref`): nothing under it is a place of the upvar.
            if over.is_some_and(|o| o >> i & 1 != 0) && !self.is_box(place.ty()) {
                self.deref_pat_borrow(&place, pat);
                return;
            }
            match self.deref_place(&place) {
                Some(p) => place = p,
                None => return,
            }
        }
        out.push((place.clone(), pat));
        let kids = self.pat_kids(pat);
        match b.kind[pat as usize] {
            k::PAT_IDENT | k::PAT_PAREN | k::PAT_OR => {
                for c in kids {
                    self.cat_pat(place.clone(), c, out);
                }
            }
            k::PAT_BOX if b.fl(pat) & k::F_PAT_DEREF != 0 && !self.is_box(place.ty()) => {
                self.deref_pat_borrow(&place, pat);
            }
            k::PAT_REF | k::PAT_BOX => {
                if let (Some(&c), Some(p)) = (kids.first(), self.deref_place(&place)) {
                    self.cat_pat(p, c, out);
                }
            }
            k::PAT_TUPLE => {
                let e = self.c.ent(place.ty());
                if e[0] != tk::TUPLE {
                    return;
                }
                let tys = self.c.list(e[1]);
                let rest = kids.iter().position(|&c| b.kind[c as usize] == k::PAT_REST);
                for (j, &c) in kids.iter().enumerate() {
                    if Some(j) == rest {
                        continue;
                    }
                    let idx = match rest {
                        Some(r) if j > r => tys.len().saturating_sub(kids.len() - j),
                        _ => j,
                    };
                    if let Some(&t) = tys.get(idx) {
                        self.cat_pat(place.with(PK::Field(idx as u32, 0), t), c, out);
                    }
                }
            }
            k::PAT_TUPLE_STRUCT => {
                let Some(d) = self.b.first_of(pat, k::PAT_PATH).and_then(|p| self.pat_def(p)) else { return };
                // Field patterns follow the path (and can be paths themselves: `Some(Align::Left)`).
                let subs: Vec<u32> = kids.iter().copied().skip(1).collect();
                let n_fields = self.c.f.fields.get(&d).map_or(0, |v| v.len());
                let rest = subs.iter().position(|&c| b.kind[c as usize] == k::PAT_REST);
                for (j, &c) in subs.iter().enumerate() {
                    if Some(j) == rest {
                        continue;
                    }
                    let idx = match rest {
                        Some(r) if j > r => n_fields.saturating_sub(subs.len() - j),
                        _ => j,
                    };
                    if let Some(p) = self.variant_field(&place, d, idx) {
                        self.cat_pat(p, c, out);
                    }
                }
            }
            k::PAT_STRUCT => {
                let Some(d) = self.b.first_of(pat, k::PAT_PATH).and_then(|p| self.pat_def(p)) else { return };
                let facts = self.c.f;
                let fields: &[u32] = facts.fields.get(&d).map_or(&[], Vec::as_slice);
                for f in b.children(pat).filter(|&c| b.kind[c as usize] == k::PAT_FIELD) {
                    let Some(i) = b.field_pos(f, fields, |x| self.c.w.defs[x as usize].name) else { continue };
                    let Some(p) = self.variant_field(&place, d, i) else { continue };
                    if b.fl(f) & k::F_SHORTHAND != 0 {
                        out.push((p, f));
                    } else if let Some(&s) = self.pat_kids(f).first() {
                        self.cat_pat(p, s, out);
                    }
                }
            }
            k::PAT_SLICE => {
                let t = place.ty();
                if !matches!(self.c.kind(t), tk::ARRAY | tk::SLICE) {
                    return;
                }
                let el = self.c.ent(t)[1];
                for c in kids {
                    let sub_rest = b.kind[c as usize] == k::PAT_IDENT
                        && self.pat_kids(c).first().is_some_and(|&s| b.kind[s as usize] == k::PAT_REST);
                    if b.kind[c as usize] == k::PAT_REST {
                        continue;
                    }
                    if sub_rest {
                        out.push((place.with(PK::Subslice, t), c));
                    } else {
                        self.cat_pat(place.with(PK::Index, el), c, out);
                    }
                }
            }
            _ => {}
        }
    }

    fn is_box(&self, t: u32) -> bool {
        let e = self.c.ent(t);
        e[0] == tk::ADT && e[1] == self.c.lang.boxed
    }

    /// The borrow of a deref pattern's `Deref::deref` / `DerefMut::deref_mut` call.
    fn deref_pat_borrow(&mut self, place: &Place, pat: u32) {
        let g = self.g(pat);
        let m = if self.c.pat_has_ref_mut(self.bi, g) { MUT } else { IMM };
        self.borrow(place, m);
    }

    fn is_const_def(&self, d: u32) -> bool {
        matches!(self.c.w.kind(d), dk::CONST | dk::ASSOC_CONST)
    }

    /// Does the pattern read the matched place (discriminant, value or length)?
    fn reads(&mut self, pl: &Place, pat: u32) -> bool {
        let b = self.b;
        match b.kind[pat as usize] {
            k::PAT_IDENT => match self.pat_def(pat) {
                Some(d) => self.is_const_def(d) || self.multivariant(pl.ty()),
                None => self.pat_kids(pat).is_empty(),
            },
            k::PAT_FIELD => b.fl(pat) & k::F_SHORTHAND != 0,
            k::PAT_PATH => match self.pat_def(pat) {
                Some(d) if self.is_const_def(d) => true,
                _ => self.multivariant(pl.ty()),
            },
            k::PAT_TUPLE_STRUCT | k::PAT_STRUCT => self.multivariant(pl.ty()),
            k::PAT_LIT | k::PAT_RANGE | k::PAT_CONST => true,
            k::PAT_SLICE => {
                let only_rest = {
                    let ks = self.pat_kids(pat);
                    ks.len() == 1 && b.kind[ks[0] as usize] == k::PAT_REST
                };
                let mut t = pl.ty();
                while matches!(self.c.kind(t), tk::REF | tk::REF_MUT) {
                    t = self.c.ent(t)[1];
                }
                !(only_rest || self.c.kind(t) == tk::ARRAY)
            }
            _ => false,
        }
    }

    /// `maybe_read_scrutinee` for `pats` matched against the expression `init` (already categorized as `pl`); also walks `init`.
    pub fn scrutinee(&mut self, pl: Option<Place>, init: u32, pats: &[u32]) -> Option<Place> {
        let mut needs = false;
        if let Some(p) = &pl {
            for &pat in pats {
                let mut out = vec![];
                self.cat_pat(p.clone(), pat, &mut out);
                for (pp, pt) in out {
                    needs |= self.reads(&pp, pt);
                }
            }
            if needs {
                self.borrow(p, IMM);
            }
        }
        self.walk(init, false);
        pl
    }

    /// Borrows and moves performed by the bindings and tests of `pat` against `place`.
    pub fn walk_pat(&mut self, place: Option<Place>, pat: u32) {
        let Some(place) = place else { return };
        let mut out = vec![];
        self.cat_pat(place, pat, &mut out);
        let b = self.b;
        for (pl, p) in out {
            let binding = match b.kind[p as usize] {
                k::PAT_IDENT => self.pat_def(p).is_none(),
                k::PAT_FIELD => b.fl(p) & k::F_SHORTHAND != 0,
                _ => false,
            };
            if binding {
                let f = b.fl(p);
                let mode = if f & k::F_PAT_REF != 0 {
                    if f & k::F_PAT_MUT != 0 { 2 } else { 1 }
                } else {
                    self.c.bm[self.g(p) as usize]
                };
                match mode {
                    1 => self.borrow(&pl, IMM),
                    2 => self.borrow(&pl, MUT),
                    0 => self.consume_place(&pl),
                    _ => {}
                }
            } else if self.reads(&pl, p) {
                self.borrow(&pl, IMM);
            }
        }
    }
}
