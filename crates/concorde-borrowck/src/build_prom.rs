//! Rvalue static promotion (`&expr` / `&mut expr` promoted to `'static` by rustc).

use crate::build::{B, SmallU32};
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_resolve::consts::{dk, pf, res};
use concorde_ty::consts::tk;

impl B<'_, '_> {
    fn is_zero_len_repeat(&self, n: u32, ty: u32) -> bool {
        self.cx.tys.array_len(ty) == Some(0)
            || self.kids(n).get(1).is_some_and(|&len| self.kind(len) == k::E_LIT && self.tb.body.litval[len as usize] == 0)
    }

    /// Whether borrowing expression `n` (`&n` or `&mut n`, of type `ty`) is rvalue-promoted to `'static` by rustc.
    pub fn is_promotable(&mut self, n: u32, mutable: bool, ty: u32) -> bool {
        let mut c = n;
        while self.kind(c) == k::E_PAREN {
            let Some(&x) = self.kids(c).first() else { return false };
            c = x;
        }
        if mutable {
            return match self.kind(c) {
                k::E_ARRAY => self.kids(c).is_empty(),
                k::E_REPEAT => self.is_zero_len_repeat(c, ty),
                k::E_BLOCK => {
                    self.fl(c) & k::F_CONST != 0
                        || (self.cx.tys.array_len(ty) == Some(0) && self.promotable_expr(c, true, 0))
                }
                k::E_INDEX => self.kids(c).first().is_some_and(|&base| self.is_promotable(base, true, self.nty(base))),
                k::E_MACRO | k::E_BUILTIN | k::E_INFER => true,
                _ => self.cx.tys.array_len(ty) == Some(0) && self.promotable_expr(c, true, 0),
            };
        }
        self.promotable_expr(c, true, 0)
    }

    /// Whether `t` is an ADT that directly implements `Drop` (including `Box`) or is `UnsafeCell`.
    fn adt_blocks_promotion(&self, t: u32) -> bool {
        let e = self.cx.tys.ent(t);
        e[0] == tk::ADT
            && (e[1] == self.cx.tys.boxed
                || self.shared.all_drop_adts(self.cx).contains_key(&e[1])
                || self.shared.well_known(self.cx).unsafe_cell == Some(e[1]))
    }

    /// Whether `n` names a place inside a `static` item (whose `&` / `&raw const` address is a `'static` constant).
    fn is_static_place(&mut self, n: u32, depth: u32) -> bool {
        if depth > 32 {
            return false;
        }
        let kids = self.kids(n);
        match self.kind(n) {
            k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD => {
                kids.first().is_some_and(|&c| self.is_static_place(c, depth + 1))
            }
            k::E_INDEX => {
                kids.len() >= 2
                    && self.is_static_place(kids[0], depth + 1)
                    && self.promotable_expr(kids[1], false, depth + 1)
            }
            k::E_PATH => {
                let r = self.tb.body.res[n as usize];
                res::class(r) == res::DEF
                    && self.tb.body.rest[n as usize] & pf::REST_MASK == 0
                    && self.cx.w.kind(res::payload(r)) == dk::STATIC
            }
            _ => false,
        }
    }

    fn promotable_expr(&mut self, n: u32, top: bool, depth: u32) -> bool {
        if depth > 32 {
            return true;
        }
        if !top
            && self.k.has_adj.get(n as usize).copied().unwrap_or(false)
            && let Some(a) = self.tb.adj.get(&n)
        {
            let shared = self.cx.tys.kind(self.nty(n)) == tk::REF;
            let mut derefs = 0u32;
            for x in a {
                match x {
                    Adj::Reify | Adj::Unsize | Adj::ClosureFnPtr => {}
                    Adj::Deref { overloaded: false } if shared => derefs += 1,
                    Adj::Borrow { mutable: false } => derefs = derefs.saturating_sub(1),
                    _ => return false,
                }
            }
            if derefs != 0 {
                return false;
            }
        }
        let kd = self.kind(n);
        let fl = self.fl(n);
        let kids = self.kids(n);
        match kd {
            k::E_LIT | k::E_INFER | k::E_MACRO | k::E_BUILTIN => true,
            k::E_BLOCK => {
                if fl & k::F_CONST != 0 {
                    return true;
                }
                if fl & (k::F_ASYNC | k::F_GEN | k::F_TRY | k::F_BLOCK_LABEL) != 0 {
                    return false;
                }
                let mut stmts = SmallU32::default();
                for c in self.tb.body.kid_list(n) {
                    if !matches!(self.kind(c), k::LIFETIME | k::ATTR) {
                        stmts.push(c);
                    }
                }
                let Some(&last) = stmts.last() else { return false };
                if stmts[..stmts.len() - 1].iter().any(|&s| {
                    let sk = self.kind(s);
                    matches!(sk, k::STMT_LET | k::STMT_SEMI | k::STMT_EXPR) || (k::E_LIT..=k::E_USE).contains(&sk)
                }) {
                    return false;
                }
                let tail = match self.kind(last) {
                    k::STMT_EXPR => match self.kids(last).last() {
                        Some(&e) => e,
                        None => return false,
                    },
                    tk_ if (k::E_LIT..=k::E_USE).contains(&tk_) && tk_ != k::ARM => last,
                    _ => return false,
                };
                self.promotable_expr(tail, top, depth + 1)
            }
            k::E_PAREN => kids.first().is_some_and(|&c| self.promotable_expr(c, top, depth + 1)),
            k::E_REF => {
                let Some(&c) = kids.first() else { return false };
                if fl & k::F_REF_RAW != 0 {
                    return fl & k::F_REF_MUT == 0 && self.is_static_place(c, depth + 1);
                }
                if fl & k::F_REF_MUT != 0 {
                    self.is_promotable(c, true, self.nty(c))
                } else {
                    self.is_static_place(c, depth + 1) || self.promotable_expr(c, false, depth + 1)
                }
            }
            k::E_PATH => {
                let r = self.tb.body.res[n as usize];
                if res::class(r) == res::LOCAL || self.adt_blocks_promotion(self.nty(n)) {
                    return false;
                }
                let is_const_def = |d: u32| {
                    matches!(
                        self.cx.w.kind(d),
                        dk::CONST | dk::ASSOC_CONST | dk::CONST_PARAM | dk::STRUCT | dk::VARIANT | dk::FN | dk::ASSOC_FN
                    )
                };
                if let Some(&(d, _)) = self.tb.callee.get(&n) {
                    return is_const_def(d);
                }
                if fl & k::F_QSELF != 0 {
                    return true;
                }
                let rest = self.tb.body.rest[n as usize] & pf::REST_MASK;
                match res::class(r) {
                    res::DEF => is_const_def(res::payload(r)) || rest != 0,
                    res::SELF_CTOR => true,
                    res::PRIM | res::SELF_TY_PARAM | res::SELF_TY_ALIAS => rest != 0,
                    _ => false,
                }
            }
            k::E_CLOSURE => self.k.closures.get(&n).is_none_or(|&ci| self.tb.closures[ci].caps.is_empty()),
            k::E_ARRAY | k::E_TUPLE | k::E_RANGE => {
                kids.iter().all(|&c| self.promotable_expr(c, false, depth + 1))
            }
            k::E_REPEAT => {
                self.is_zero_len_repeat(n, self.nty(n))
                    || kids.first().is_some_and(|&c| self.promotable_expr(c, false, depth + 1))
            }
            k::E_FIELD_INIT => kids.first().map_or_else(
                || res::class(self.tb.body.res[n as usize]) != res::LOCAL,
                |&c| self.promotable_expr(c, false, depth + 1),
            ),
            k::E_STRUCT => {
                !self.adt_blocks_promotion(self.nty(n))
                    && kids[1..].iter().all(|&c| self.promotable_expr(c, false, depth + 1))
            }
            k::E_FIELD | k::E_TUPLE_FIELD => kids.first().is_some_and(|&c| {
                !self.adt_blocks_promotion(self.nty(c)) && self.promotable_expr(c, top, depth + 1)
            }),
            k::E_INDEX => {
                kids.len() >= 2
                    && self.promotable_expr(kids[0], false, depth + 1)
                    && ((top
                        && !self.tb.callee.contains_key(&n)
                        && matches!(self.cx.tys.kind(self.nty(kids[0])), tk::ARRAY | tk::SLICE))
                        || self.promotable_expr(kids[1], false, depth + 1))
            }
            k::E_CAST => kids.first().is_some_and(|&c| self.promotable_expr(c, false, depth + 1)),
            k::E_UNARY => {
                fl & 3 != k::U_DEREF && kids.first().is_some_and(|&c| self.promotable_expr(c, false, depth + 1))
            }
            k::E_BINARY => {
                let ok_op = match fl & k::F_OP_MASK {
                    k::B_DIV | k::B_REM => kids.get(1).is_some_and(|&rhs| {
                        !(self.kind(rhs) == k::E_LIT && self.tb.body.litval[rhs as usize] == 0)
                    }),
                    k::B_AND | k::B_OR => kids.iter().all(|&c| self.cx.tys.kind(self.nty(c)) == tk::BOOL),
                    _ => true,
                };
                ok_op
                    && kids.iter().all(|&c| {
                        matches!(
                            self.cx.tys.kind(self.nty(c)),
                            tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR
                        ) && self.promotable_expr(c, false, depth + 1)
                    })
            }
            k::E_CALL => {
                let Some(&callee) = kids.first() else { return false };
                if self.adt_blocks_promotion(self.nty(n)) {
                    return false;
                }
                let (def, is_ctor) = self.call_callee(n, callee, false);
                let ok_callee = is_ctor
                    || def.is_some_and(|d| {
                        matches!(self.cx.w.kind(d), dk::FN | dk::ASSOC_FN) && self.shared.is_promotable_fn(self.cx, d)
                    });
                ok_callee && kids[1..].iter().all(|&c| self.promotable_expr(c, false, depth + 1))
            }
            k::E_METHOD => {
                !self.adt_blocks_promotion(self.nty(n))
                    && self.tb.callee.get(&n).is_some_and(|&(d, _)| self.shared.is_promotable_fn(self.cx, d))
                    && kids.first().is_some_and(|&c| self.promotable_expr(c, false, depth + 1))
                    && kids.get(2..).is_none_or(|a| a.iter().all(|&c| self.promotable_expr(c, false, depth + 1)))
            }
            _ => false,
        }
    }
}
