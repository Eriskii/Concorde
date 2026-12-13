//! Statements, blocks, matches, calls and struct expressions for the use visitor (see `capture_use`).

use crate::ast::k;
use crate::capture_place::*;
use crate::capture_use::Vis;
use concorde_ty::consts::tk;

impl Vis<'_, '_> {
    pub fn block(&mut self, n: u32) {
        let b = self.b;
        for s in b.kid_list(n) {
            let sk = b.kid_list(s);
            match b.kind[s as usize] {
                k::STMT_EXPR | k::STMT_SEMI => {
                    if let Some(&e) = sk.first() {
                        self.consume(e);
                    }
                }
                k::STMT_LET => {
                    let is_pat = |c: u32| crate::cx::is_pat_kind(b.kind[c as usize]);
                    let Some(pat) = sk.iter().copied().find(|&c| is_pat(c)) else { continue };
                    let mut exprs = sk
                        .iter()
                        .copied()
                        .filter(|&c| !is_pat(c) && (k::E_LIT..=k::E_USE).contains(&b.kind[c as usize]));
                    let init = (b.fl(s) & k::F_LET_INIT != 0).then(|| exprs.next()).flatten();
                    let els = (b.fl(s) & k::F_LET_ELSE != 0).then(|| sk.last().copied()).flatten();
                    match init {
                        Some(init) => {
                            let pl = self.cat(init);
                            // A `let` statement reads nothing of its initializer's place beyond what its bindings
                            // take (rustc's `walk_local` without a read of the scrutinee): `let (_, b) = v;` in a
                            // closure captures `v.1` alone (rule 784). It took a shared borrow of all of `v`, which,
                            // with `v.1` moved, captured all of `v` by value: the closure dropped `v.0`, still in use.
                            // A `let`-`else` tests its pattern, as a `match` does.
                            let pl = if els.is_none() {
                                self.walk(init, false);
                                pl
                            } else {
                                self.scrutinee(pl, init, &[pat])
                            };
                            if let Some(e) = els {
                                self.consume(e);
                            }
                            self.walk_pat(pl, pat);
                        }
                        None => {}
                    }
                }
                _ => {}
            }
        }
    }

    pub(crate) fn match_(&mut self, kids: &[u32]) {
        let b = self.b;
        let arms: Vec<u32> = kids[1..].iter().copied().filter(|&a| b.kind[a as usize] == k::ARM).collect();
        let pats: Vec<u32> = arms.iter().map(|&a| b.kid_list(a)[0]).collect();
        let pl = self.cat(kids[0]);
        let pl = self.scrutinee(pl, kids[0], &pats);
        for a in arms {
            let ak = b.kid_list(a);
            self.walk_pat(pl.clone(), ak[0]);
            if b.fl(a) & k::F_HAS_GUARD != 0 {
                self.consume(ak[1]);
            }
            self.consume(*ak.last().unwrap());
        }
    }

    pub(crate) fn call(&mut self, kids: &[u32]) {
        let callee = kids[0];
        let mut place = self.cat(callee);
        let mut t = self.ty(callee);
        while matches!(self.c.kind(t), tk::REF | tk::REF_MUT) {
            place = place.and_then(|p| self.deref_place(&p));
            t = self.c.ent(t)[1];
        }
        let args: Vec<u32> = kids[1..].iter().map(|&a| self.ty(a)).collect();
        let how = match self.c.kind(t) {
            tk::CLOSURE => self.c.closure_kind_of(t).unwrap_or(2),
            tk::FN_DEF | tk::FN_PTR => 3,
            _ => self.c.call_trait_kind(self.bi, t, &args),
        };
        if let Some(p) = place {
            match how {
                0 => self.borrow(&p, IMM),
                1 => self.borrow(&p, MUT),
                _ => self.consume_place(&p),
            }
        }
        self.walk(callee, false);
        for &a in &kids[1..] {
            self.consume(a);
        }
    }

    pub(crate) fn struct_expr(&mut self, n: u32, kids: &[u32]) {
        let b = self.b;
        let mut named = vec![];
        // `..base` is the last child; it may be a path itself (`S { a, ..s }`).
        let base = if b.fl(n) & k::F_HAS_BASE != 0 { kids.last().copied() } else { None };
        for &c in kids {
            if Some(c) == base || b.kind[c as usize] != k::E_FIELD_INIT {
                continue;
            }
            named.push(b.payload[c as usize]);
            if b.fl(c) & k::F_FI_SHORTHAND != 0 {
                self.consume(c);
            } else if let Some(&v) = b.kid_list(c).first() {
                self.consume(v);
            }
        }
        let Some(base) = base else { return };
        let pt = self.ty(n);
        let e = self.c.ent(pt);
        if let (Some(bp), tk::ADT) = (self.cat(base), e[0]) {
            let fields = self.c.f.fields.get(&e[1]).cloned().unwrap_or_default();
            for (i, f) in fields.iter().enumerate() {
                if named.contains(&self.c.w.defs[*f as usize].name) {
                    continue;
                }
                if let Some((fi, ft)) = self.c.proj_field(self.bi, bp.ty(), 0, Some(i)) {
                    self.consume_place(&bp.with(PK::Field(fi, 0), ft));
                }
            }
        }
        self.walk(base, false);
    }
}
