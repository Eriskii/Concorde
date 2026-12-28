//! Decisions read off the typed body (`Fx`).

use crate::R;
use crate::fx::Fx;
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

impl Fx<'_, '_, '_> {
    /// The `i`-th child of `n` that is not an attribute.
    fn kid_at(&self, n: u32, i: usize) -> Option<u32> {
        let b = &self.tb.body;
        b.children(n).filter(|&c| b.kind[c as usize] != k::ATTR).nth(i)
    }

    /// Whether node `n` makes its value where `expr_dest` says (else that place would be an object nothing uses).
    pub(crate) fn takes_dest(&self, n: u32) -> bool {
        let b = &self.tb.body;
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
    pub(crate) fn is_place(&self, n: u32) -> bool {
        let b = &self.tb.body;
        match b.kind[n as usize] {
            // A shorthand field init names a local (or an item: below, as `E_PATH`).
            k::E_FIELD_INIT if self.kid_at(n, 0).is_some() => false,
            k::E_PATH | k::E_FIELD_INIT => {
                let r = b.res[n as usize];
                match res::class(r) {
                    res::LOCAL => true,
                    res::DEF => self.cx.w.kind(res::payload(r)) == dk::STATIC,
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
    pub(crate) fn is_assignee_pattern(&self, lhs: u32) -> bool {
        match self.tb.body.kind[lhs as usize] {
            k::E_TUPLE | k::E_ARRAY | k::E_STRUCT | k::E_CALL | k::E_INFER => true,
            k::E_PAREN => self.kid_at(lhs, 0).is_some_and(|c| self.is_assignee_pattern(c)),
            _ => false,
        }
    }

    /// The binding a binding node stands for by the body's alias table: itself, or for a name an or-pattern repeats
    /// (`(x, 0) | (0, x)`), the first alternative's binding.
    pub(crate) fn alias_root(&self, node: u32) -> u32 {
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

    /// Whether `&n` is promoted to a static (rustc's promotion of constant expressions): literals, consts, unit and
    /// tuple constructors, and tuples, arrays, struct literals, fields, casts and negations of those, of a type that
    /// needs no drop and has no interior mutability.
    pub(crate) fn promotable(&mut self, n: u32) -> R<bool> {
        self.promotable_inner(n, true)
    }

    /// Like [`Self::promotable`], ignoring top-level adjustments on `n` itself (for immutable autoref receivers like
    /// `[A, B, C].iter()` whose own adjustments are `[Deref, Borrow { mutable: false }, Unsize]`).
    pub(crate) fn promotable_autoref(&mut self, n: u32) -> R<bool> {
        self.promotable_inner(n, false)
    }

    fn promotable_inner(&mut self, n: u32, check_top_adj: bool) -> R<bool> {
        let mut nested = vec![];
        if !self.promotable_expr_inner(n, &mut nested, check_top_adj) {
            return Ok(false);
        }
        // The operand, and the operand of each `&` inside it (`&&D(..)` makes a `D` temporary).
        for m in std::iter::once(n).chain(nested) {
            if self.expr_needs_drop(m)? || !self.expr_is_freeze(m)? {
                return Ok(false);
            }
            // Nor through a field of a value that needs drop: `&BAR.0` of a `const BAR: A` with a destructor makes a
            // temporary `A`, dropped at the end of the statement (rustc promotes nothing that needs drop).
            let mut b = m;
            while matches!(self.tb.body.kind[b as usize], k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD) {
                let Some(c) = self.kid_at(b, 0) else { return Ok(false) };
                b = c;
                if self.expr_needs_drop(b)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Resolves the def targeted by an `E_PATH` node (or `None` for locals/unresolved paths).
    fn path_def(&self, n: u32) -> Option<u32> {
        match self.tb.callee.get(&n) {
            Some(&(d, _)) => Some(d),
            None => {
                let r = self.tb.body.res[n as usize];
                (res::class(r) == res::DEF).then(|| res::payload(r))
            }
        }
    }

    /// Expression-level `needs_drop` matching rustc's MIR const-qualification (`HasDrop`): inspects only the active
    /// enum variant's operand expressions (so `Cow::Borrowed("unix")` and `None::<String>` do not need drop even
    /// though `Cow::Owned(String)` / `Some(String)` do), while still rejecting ADTs with a `Drop` impl.
    pub(crate) fn expr_needs_drop(&mut self, n: u32) -> R<bool> {
        let t = self.nty(n)?;
        if !self.cx.needs_drop(t) {
            return Ok(false);
        }
        let kind = self.tb.body.kind[n as usize];
        let kids = self.tb.body.kids(n);
        match kind {
            k::E_LIT | k::E_REF | k::E_BINARY => Ok(false),
            k::E_PAREN | k::E_UNARY | k::E_CAST => match kids.first() {
                Some(&c) => self.expr_needs_drop(c),
                None => Ok(true),
            },
            k::E_FIELD_INIT => match kids.first() {
                Some(&c) => self.expr_needs_drop(c),
                None => Ok(true),
            },
            k::E_TUPLE | k::E_ARRAY => {
                for &c in &kids {
                    if self.expr_needs_drop(c)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            k::E_REPEAT => {
                if self.array_parts(t).is_ok_and(|(_, len)| len == 0) {
                    return Ok(false);
                }
                match kids.first() {
                    Some(&c) => self.expr_needs_drop(c),
                    None => Ok(true),
                }
            }
            k::E_PATH => match self.path_def(n).map(|d| self.cx.w.kind(d)) {
                Some(dk::STRUCT | dk::VARIANT) => Ok(self.cx.has_drop_impl(t)),
                Some(dk::FN | dk::ASSOC_FN) => Ok(false),
                _ => Ok(true),
            },
            k::E_STRUCT => {
                if self.tb.body.flags[n as usize] & (k::F_HAS_BASE | k::F_STRUCT_REST) != 0 || self.cx.has_drop_impl(t) {
                    return Ok(true);
                }
                for &c in kids.iter().skip(1) {
                    if self.expr_needs_drop(c)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            k::E_CALL => {
                let is_ctor = kids
                    .first()
                    .and_then(|&f| self.path_def(f))
                    .is_some_and(|d| matches!(self.cx.w.kind(d), dk::STRUCT | dk::VARIANT));
                if !is_ctor || self.cx.has_drop_impl(t) {
                    return Ok(true);
                }
                for &c in kids.iter().skip(1) {
                    if self.expr_needs_drop(c)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            _ => Ok(true),
        }
    }

    /// Expression-level `Freeze` matching rustc's MIR const-qualification (`HasMutInterior`): inspects only the active
    /// enum variant's operand expressions (so `None::<Cell<u32>>` is freeze while `Some(Cell::new(0))` and
    /// `UnsafeCell { value: 0 }` are not).
    pub(crate) fn expr_is_freeze(&mut self, n: u32) -> R<bool> {
        let t = self.nty(n)?;
        if self.cx.freeze(t) {
            return Ok(true);
        }
        let kind = self.tb.body.kind[n as usize];
        let kids = self.tb.body.kids(n);
        let is_cell = |cx: &mut crate::cx::Cx<'_>, ty: u32| {
            matches!(cx.kind_of(ty), concorde_layout::tycx::Kind::Adt(a) if a.special_no_niche)
        };
        match kind {
            k::E_LIT | k::E_REF | k::E_BINARY => Ok(true),
            k::E_PAREN | k::E_UNARY | k::E_CAST => match kids.first() {
                Some(&c) => self.expr_is_freeze(c),
                None => Ok(false),
            },
            k::E_FIELD_INIT => match kids.first() {
                Some(&c) => self.expr_is_freeze(c),
                None => Ok(false),
            },
            k::E_TUPLE | k::E_ARRAY => {
                for &c in &kids {
                    if !self.expr_is_freeze(c)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            k::E_REPEAT => {
                if self.array_parts(t).is_ok_and(|(_, len)| len == 0) {
                    return Ok(true);
                }
                match kids.first() {
                    Some(&c) => self.expr_is_freeze(c),
                    None => Ok(false),
                }
            }
            k::E_PATH => match self.path_def(n).map(|d| self.cx.w.kind(d)) {
                Some(dk::STRUCT | dk::VARIANT) => Ok(!is_cell(self.cx, t)),
                Some(dk::FN | dk::ASSOC_FN) => Ok(true),
                _ => Ok(false),
            },
            k::E_STRUCT => {
                if self.tb.body.flags[n as usize] & (k::F_HAS_BASE | k::F_STRUCT_REST) != 0 || is_cell(self.cx, t) {
                    return Ok(false);
                }
                for &c in kids.iter().skip(1) {
                    if !self.expr_is_freeze(c)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            k::E_CALL => {
                let is_ctor = kids
                    .first()
                    .and_then(|&f| self.path_def(f))
                    .is_some_and(|d| matches!(self.cx.w.kind(d), dk::STRUCT | dk::VARIANT));
                if !is_ctor || is_cell(self.cx, t) {
                    return Ok(false);
                }
                for &c in kids.iter().skip(1) {
                    if !self.expr_is_freeze(c)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// How binding `node` binds a value of type `ty`: 0 by value, 1 by reference, 2 by mutable reference (read off the
    /// binding variable's type, which covers default binding modes).
    pub(crate) fn binding_mode(&mut self, node: u32, ty: u32) -> R<u8> {
        if self.tb.ty[node as usize] == 0 {
            return Ok(0);
        }
        let bt = self.nty(node)?;
        if bt == ty {
            return Ok(0);
        }
        Ok(match self.cx.tkind(bt) {
            tk::REF if self.cx.pointee(bt) == Some(ty) => 1,
            tk::REF_MUT if self.cx.pointee(bt) == Some(ty) => 2,
            _ => 0,
        })
    }

    /// Whether `n` is a constant expression rustc promotes behind a `&` (`promotable` adds the type rules): literals,
    /// consts, unit and tuple constructors, and tuples, arrays, struct literals, fields, casts and negations of those.
    /// The operands of `&`s inside it go to `nested`.
    fn promotable_expr(&self, n: u32, nested: &mut Vec<u32>) -> bool {
        self.promotable_expr_inner(n, nested, true)
    }

    fn promotable_expr_inner(&self, n: u32, nested: &mut Vec<u32>, check_adj: bool) -> bool {
        let (cx, tb) = (&*self.cx, &self.tb);
        let tcx = &cx.lc.tcx.solver.tcx;
        let (kind, fl) = (tb.body.kind[n as usize], tb.body.flags[n as usize]);
        // Adjustments that keep a constant constant: a fn item reified to a fn pointer, an unsizing, and the reborrow
        // of a shared reference (`&*"x"`: a string literal coerced in `&["x"]`).
        if check_adj
            && let Some(a) = tb.adj.get(&n)
        {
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
