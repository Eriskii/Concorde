//! Decisions read off the typed body alone, shared by the lowerer (`Fx`) and the flat walk (`flat::build::Fb`): the
//! walk must decide exactly as the lowerer does, so both take them from here.

use crate::cx::Cx;
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

/// A walk over one typed body in the world of `Cx`.
pub trait Body<'a> {
    /// What a failed query gives: the lowerer's error, or the walk's stop.
    type Err;
    fn world(&self) -> &Cx<'a>;
    fn world_mut(&mut self) -> &mut Cx<'a>;
    fn typed(&self) -> &TypedBody;
    /// The type of node `n` before adjustments, in the instance (`Fx::nty`).
    fn node_ty(&mut self, n: u32) -> Result<u32, Self::Err>;

    /// The `i`-th child of `n` that is not an attribute.
    fn kid_at(&self, n: u32, i: usize) -> Option<u32> {
        let b = &self.typed().body;
        b.children(n).filter(|&c| b.kind[c as usize] != k::ATTR).nth(i)
    }

    /// Whether node `n` makes its value where `expr_dest` says (else that place would be an object nothing uses).
    fn takes_dest(&self, n: u32) -> bool {
        let b = &self.typed().body;
        match b.kind[n as usize] {
            k::E_CALL | k::E_METHOD | k::E_STRUCT | k::E_TUPLE | k::E_ARRAY | k::E_REPEAT | k::E_IF | k::E_MATCH => {
                true
            }
            k::E_LOOP => true,
            k::E_BLOCK => b.flags[n as usize] & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY) == 0,
            k::E_PAREN => self.kid_at(n, 0).is_some_and(|c| self.takes_dest(c)),
            _ => false,
        }
    }

    /// Whether node `n` is a place expression (a local, a static, a field, an index, a deref).
    fn is_place(&self, n: u32) -> bool {
        let b = &self.typed().body;
        match b.kind[n as usize] {
            // A shorthand field init names a local (or an item: below, as `E_PATH`).
            k::E_FIELD_INIT if self.kid_at(n, 0).is_some() => false,
            k::E_PATH | k::E_FIELD_INIT => {
                let r = b.res[n as usize];
                match res::class(r) {
                    res::LOCAL => true,
                    res::DEF => self.world().w.kind(res::payload(r)) == dk::STATIC,
                    _ => false,
                }
            }
            k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX => true,
            k::E_UNARY => b.flags[n as usize] & 3 == k::U_DEREF,
            k::E_PAREN => self.kid_at(n, 0).is_some_and(|c| self.is_place(c)),
            _ => false,
        }
    }

    /// Whether an assignment target destructures (`(a, b) = ..`, `[x, _] = ..`, `S { f, .. } = ..`, `T(a, b) = ..`).
    fn is_assignee_pattern(&self, lhs: u32) -> bool {
        match self.typed().body.kind[lhs as usize] {
            k::E_TUPLE | k::E_ARRAY | k::E_STRUCT | k::E_CALL | k::E_INFER => true,
            k::E_PAREN => self.kid_at(lhs, 0).is_some_and(|c| self.is_assignee_pattern(c)),
            _ => false,
        }
    }

    /// The binding a binding node stands for by the body's alias table: itself, or for a name an or-pattern repeats
    /// (`(x, 0) | (0, x)`), the first alternative's binding.
    fn alias_root(&self, node: u32) -> u32 {
        let al = &self.typed().body.alias;
        let mut d = node;
        for _ in 0..al.len() {
            match al.get(d as usize) {
                Some(&a) if a != concorde_check::ast::NONE => d = a,
                _ => break,
            }
        }
        d
    }

    /// Whether `&n` is promoted to a static (rustc's promotion of constant expressions): literals, consts, unit and
    /// tuple constructors, and tuples, arrays, struct literals, fields, casts and negations of those, of a type that
    /// needs no drop and has no interior mutability.
    fn promotable(&mut self, n: u32) -> Result<bool, Self::Err> {
        let mut nested = vec![];
        if !self.promotable_expr(n, &mut nested) {
            return Ok(false);
        }
        // The operand, and the operand of each `&` inside it (`&&D(..)` makes a `D` temporary).
        for m in std::iter::once(n).chain(nested) {
            let t = self.node_ty(m)?;
            if self.world_mut().needs_drop(t) || !self.world_mut().freeze(t) {
                return Ok(false);
            }
            // Nor through a field of a value that needs drop: `&BAR.0` of a `const BAR: A` with a destructor makes a
            // temporary `A`, dropped at the end of the statement (rustc promotes nothing that needs drop).
            let mut b = m;
            while matches!(self.typed().body.kind[b as usize], k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD) {
                let Some(c) = self.kid_at(b, 0) else { return Ok(false) };
                b = c;
                let bt = self.node_ty(b)?;
                if self.world_mut().needs_drop(bt) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// How binding `node` binds a value of type `ty`: 0 by value, 1 by reference, 2 by mutable reference (read off the
    /// binding variable's type, which covers default binding modes).
    fn binding_mode(&mut self, node: u32, ty: u32) -> Result<u8, Self::Err> {
        if self.typed().ty[node as usize] == 0 {
            return Ok(0);
        }
        let bt = self.node_ty(node)?;
        if bt == ty {
            return Ok(0);
        }
        let cx = self.world_mut();
        Ok(match cx.tkind(bt) {
            tk::REF if cx.pointee(bt) == Some(ty) => 1,
            tk::REF_MUT if cx.pointee(bt) == Some(ty) => 2,
            _ => 0,
        })
    }

    /// Whether `n` is a constant expression rustc promotes behind a `&` (`promotable` adds the type rules): literals,
    /// consts, unit and tuple constructors, and tuples, arrays, struct literals, fields, casts and negations of those.
    /// The operands of `&`s inside it go to `nested`.
    fn promotable_expr(&self, n: u32, nested: &mut Vec<u32>) -> bool {
        let (cx, tb) = (self.world(), self.typed());
        let tcx = &cx.lc.tcx.solver.tcx;
        let (kind, fl) = (tb.body.kind[n as usize], tb.body.flags[n as usize]);
        // Adjustments that keep a constant constant: a fn item reified to a fn pointer, an unsizing, and the reborrow
        // of a shared reference (`&*"x"`: a string literal coerced in `&["x"]`).
        if let Some(a) = tb.adj.get(&n) {
            // (A deref alone, autoderef to a field of `*S`, makes a place in the referent, not a constant.)
            let shared = tcx.kind(tb.ty[n as usize]) == tk::REF;
            let mut derefs = 0u32;
            for x in a {
                match x {
                    Adj::Reify | Adj::Unsize => {}
                    Adj::Deref { overloaded: false } if shared => derefs += 1,
                    Adj::Borrow { mutable: false } if derefs > 0 => derefs -= 1,
                    _ => return false,
                }
            }
            if derefs != 0 {
                return false;
            }
        }
        let kids = tb.body.kids(n);
        match kind {
            k::E_LIT => true,
            // A shared borrow of a constant inside one (`&[&[1, 2]]`).
            k::E_REF => {
                nested.push(kids[0]);
                fl & (k::F_REF_MUT | k::F_REF_RAW) == 0 && self.promotable_expr(kids[0], nested)
            }
            // Arithmetic, bit and comparison operators of primitive constants (`&(3 + N)`); not `/` and `%` (they may
            // panic) or the short-circuit ones.
            k::E_BINARY => {
                let op = fl & k::F_OP_MASK;
                let prim = |c: u32| {
                    matches!(tcx.kind(tb.ty[c as usize]), tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR)
                };
                !matches!(op, k::B_DIV | k::B_REM | k::B_AND | k::B_OR)
                    && kids.iter().all(|&c| prim(c) && self.promotable_expr(c, nested))
            }
            k::E_PATH => {
                let def = match tb.callee.get(&n) {
                    Some(&(d, _)) => d,
                    None => {
                        let r = tb.body.res[n as usize];
                        if res::class(r) != res::DEF {
                            return false;
                        }
                        res::payload(r)
                    }
                };
                matches!(
                    cx.w.kind(def),
                    dk::CONST | dk::ASSOC_CONST | dk::CONST_PARAM | dk::STRUCT | dk::VARIANT | dk::FN | dk::ASSOC_FN
                )
            }
            // A pointer, reference or fn cast to an integer exposes an address: never a constant (rustc promotes no
            // `PointerExposeProvenance`; `&(square as usize)` gave the const evaluator's fake address).
            k::E_CAST if crate::expr_cast::exposes_address(tcx, &tb.ty, n, kids[0]) => false,
            k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD | k::E_CAST => self.promotable_expr(kids[0], nested),
            k::E_UNARY => fl & 3 != k::U_DEREF && self.promotable_expr(kids[0], nested),
            k::E_TUPLE | k::E_ARRAY => kids.iter().all(|&c| self.promotable_expr(c, nested)),
            k::E_REPEAT => self.promotable_expr(kids[0], nested),
            k::E_FIELD_INIT => kids.first().is_some_and(|&c| self.promotable_expr(c, nested)),
            k::E_STRUCT => fl & k::F_HAS_BASE == 0 && kids[1..].iter().all(|&c| self.promotable_expr(c, nested)),
            // Constructors, and `#[rustc_promotable]` const fns (`&RawWakerVTable::new(clone::<W>, ..)` in
            // `Waker::from`), of constant arguments.
            k::E_CALL => {
                let r = tb.body.res[kids[0] as usize];
                let def = match tb.callee.get(&kids[0]) {
                    Some(&(d, _)) => Some(d),
                    None => (res::class(r) == res::DEF).then(|| res::payload(r)),
                };
                def.is_some_and(|d| {
                    matches!(cx.w.kind(d), dk::STRUCT | dk::VARIANT)
                        || (matches!(cx.w.kind(d), dk::FN | dk::ASSOC_FN) && cx.has_attr(d, "rustc_promotable"))
                }) && kids[1..].iter().all(|&c| self.promotable_expr(c, nested))
            }
            _ => false,
        }
    }
}

impl<'a> Body<'a> for crate::fx::Fx<'_, 'a, '_> {
    type Err = String;
    fn world(&self) -> &Cx<'a> {
        self.cx
    }
    fn world_mut(&mut self) -> &mut Cx<'a> {
        self.cx
    }
    fn typed(&self) -> &TypedBody {
        &self.tb
    }
    fn node_ty(&mut self, n: u32) -> crate::R<u32> {
        self.nty(n)
    }
}

impl<'a> Body<'a> for crate::flat::build::Fb<'_, '_, 'a> {
    type Err = crate::flat::build::Bail;
    fn world(&self) -> &Cx<'a> {
        self.cx
    }
    fn world_mut(&mut self) -> &mut Cx<'a> {
        self.cx
    }
    fn typed(&self) -> &TypedBody {
        self.tb
    }
    fn node_ty(&mut self, n: u32) -> crate::flat::build::B<u32> {
        self.nty(n)
    }
}
