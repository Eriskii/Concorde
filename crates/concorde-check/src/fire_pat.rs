//! Patterns: wait for the matched type, peel references (default binding modes), relate the sub-patterns.

use crate::ast::{NONE, k, lit};
use crate::cx::{Callee, Chk};
use crate::errors::ek;
use crate::fire::Fire;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

impl Chk<'_> {
    fn set_child(&mut self, bi: usize, c: u32, t: u32, mode: u8) {
        let g = self.g(bi, c) as usize;
        let pe = self.pexp[g];
        self.unify(pe, t);
        self.bm[g] = mode;
    }

    /// Binds the binding pattern node `g` (a `PAT_IDENT` or shorthand `PAT_FIELD`) matched against `x` in mode `m`.
    fn bind_node(&mut self, g: u32, x: u32, m: u8) {
        self.bm[g as usize] = m;
        let t = self.ty[g as usize];
        let bt = match m {
            0 => x,
            1 => self.ref_(x, false),
            _ => {
                self.pmut.insert(g, ());
                self.ref_(x, true)
            }
        };
        self.unify(t, bt);
    }

    fn check_pat_binding_mode(&mut self, bi: usize, g: u32, f: u32, m: u8) -> u8 {
        if self.edition(bi) >= 2024 && m != 0 && f & crate::ast::F_PAT_MACRO == 0 {
            if f & k::F_PAT_REF != 0 {
                self.user_err(
                    bi,
                    ek::PAT_BIND_MODE,
                    g,
                    "cannot explicitly borrow within an implicitly-borrowing pattern".into(),
                );
            } else if f & k::F_PAT_MUT != 0 {
                self.user_err(
                    bi,
                    ek::PAT_BIND_MODE,
                    g,
                    "cannot mutably bind by value within an implicitly-borrowing pattern".into(),
                );
            }
        }
        if f & k::F_PAT_REF != 0 {
            if f & k::F_PAT_MUT != 0 { 2 } else { 1 }
        } else if f & k::F_PAT_MUT != 0 && self.edition(bi) < 2024 {
            // `mut a` resets the default binding mode to by-value before edition 2024 (`let Foo(mut a) =
            // &Foo(0)` binds a `u8`; 2024 rejects it above).
            0
        } else {
            m
        }
    }

    /// Whether any live direct producer (`COERCE` with a concrete source or transitive producer, `FIELD`, `METHOD`,
    /// `CALL`, `DEREF`, `INDEX`, `PROJ`) in the current body still targets the scrutinee variable `sx`.
    fn pat_producer_live(&mut self, bi: usize, skip_item: usize, sx: u32) -> bool {
        self.pat_producer_live_depth(bi, skip_item, sx, 0)
    }

    fn pat_producer_live_depth(&mut self, bi: usize, skip_item: usize, sx: u32, depth: u8) -> bool {
        if depth >= 4 {
            return true;
        }
        self.has_live_pend(bi as u32, |s, j, q| {
            if j == skip_item {
                return false;
            }
            if q.kind == crate::cx::pk::COERCE && s.shallow(q.b) == sx {
                let sa = s.shallow(q.a);
                return !s.is_infer(sa) || (sa != sx && s.pat_producer_live_depth(bi, j, sa, depth + 1));
            }
            (matches!(
                q.kind,
                crate::cx::pk::FIELD
                    | crate::cx::pk::METHOD
                    | crate::cx::pk::CALL
                    | crate::cx::pk::DEREF
                    | crate::cx::pk::INDEX
            ) && q.node != NONE
                && s.shallow(s.ty[q.node as usize]) == sx)
                || (q.kind == crate::cx::pk::PROJ && s.shallow(q.b) == sx)
        })
    }

    fn pat_can_default(&mut self, bi: usize, i: usize, n: u32, x: u32, min_phase: u8) -> bool {
        if self.phase < min_phase || self.pat_hold {
            return false;
        }
        if self.phase < 2 {
            if self.closure_param_call_pending(bi, n, x) {
                return false;
            }
            let sx = self.shallow(x);
            if self.is_infer(sx) && self.pat_producer_live(bi, i, sx) {
                return false;
            }
        }
        true
    }

    pub fn fire_pat(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let b = self.bodies[bi];
        let g = p.node;
        let n = g - self.bi[bi].base;
        let kd = b.kind[n as usize];
        let mut x = self.pexp[g as usize];
        let m = self.bm[g as usize];
        if m == 255 {
            return Fire::Wait;
        }
        let t = self.ty[g as usize];
        // A `!` scrutinee (`match return () { () => .. }`, `let () = panic!()`): rustc coerces it to a fresh variable
        // (never-to-any, a diverging one) that the patterns decide (rule 660). A binding keeps the `!`.
        let rr = b.res[n as usize];
        let binding = kd == k::PAT_IDENT
            && (rr == 0 || !matches!(res::class(rr), res::DEF | res::SELF_TY_ALIAS | res::SELF_CTOR));
        if binding {
            let mode = self.check_pat_binding_mode(bi, g, b.fl(n), m);
            self.bind_node(g, x, mode);
            if b.size[n as usize] > 1 {
                for c in b.children(n) {
                    self.set_child(bi, c, x, m);
                }
            }
            return Fire::Done;
        }
        let kids = b.kid_list(n);
        let mut never = false;
        if let Some(v) = self.never_scrutinee(bi, n, x) {
            (x, never) = (v, true);
        }
        // Identifier patterns: a constant / unit item (bindings returned above).
        let path_def = (kd == k::PAT_IDENT && rr != 0 && res::class(rr) == res::DEF).then(|| res::payload(rr));
        match kd {
            k::PAT_PAREN | k::PAT_OR => {
                for &c in &kids {
                    self.set_child(bi, c, x, m);
                }
                self.unify(t, x);
                return Fire::Done;
            }
            k::PAT_REF => {
                let xs = match self.head(x) {
                    Some(h) => h,
                    None if never || self.pat_can_default(bi, i, n, x, 1) => {
                        let inner = self.fresh();
                        let r = self.ref_(inner, b.fl(n) & k::F_PAT_MUT != 0);
                        self.unify(x, r);
                        r
                    }
                    None => return Fire::Wait,
                };
                if !matches!(self.kind(xs), tk::REF | tk::REF_MUT) {
                    // `&p` against a type that is no reference.
                    self.type_err(bi, ek::PAT, g, xs, 0);
                    self.unify(t, x);
                    return Fire::Done;
                }
                if self.edition(bi) >= 2024
                    && m != 0
                    && b.fl(n) & crate::ast::F_PAT_MACRO == 0
                    && !self.ref_pat_2024(bi)
                {
                    self.user_err(
                        bi,
                        ek::PAT_BIND_MODE,
                        g,
                        "cannot explicitly dereference within an implicitly-borrowing pattern".into(),
                    );
                }
                let inner = self.ent(xs)[1];
                self.set_child(bi, kids[0], inner, 0);
                self.unify(t, xs);
                return Fire::Done;
            }
            _ => {}
        }
        // Everything else peels references off the matched type, and with `deref_patterns` smart pointers too
        // (rustc's `peel_off_references`; `docs/TYPES.md`, rule 260).
        let dp = self.deref_patterns(bi);
        let str_lit = kd == k::PAT_LIT && matches!(b.lit[n as usize], lit::STR | lit::BYTESTR);
        // A type-relative path is resolved first: one that names an associated const (`i32::CONST_REF` of type
        // `&[u8; 3]`) matches the type as it is, as a const path does (rustc's `AdjustMode::Pass`), a variant peels.
        let rel = kd == k::PAT_PATH && b.rest[n as usize] & 0xFF != 0 && path_def_of(b, &kids, n).is_none();
        if rel && !self.callee.contains_key(&g) {
            match self.pathrel(bi, g, None) {
                Fire::Done => {}
                f => return f,
            }
        }
        let no_peel = match kd {
            k::PAT_LIT => str_lit && !dp,
            k::PAT_PATH => {
                b.fl(n) & k::F_QSELF != 0
                    || if rel {
                        self.callee.get(&g).map(|c| c.def)
                    } else {
                        path_def_of(b, &kids, n)
                    }
                    .is_some_and(|d| matches!(self.w.kind(d), dk::CONST | dk::ASSOC_CONST))
            }
            _ => path_def.is_some_and(|d| matches!(self.w.kind(d), dk::CONST | dk::ASSOC_CONST | dk::STATIC)),
        };
        // Drain this body's queued equalities before assuming the scrutinee is still unknown.
        if self.phase >= 1 && self.head(x).is_none() {
            let _ = self.drain_own_resolves(x);
        }
        // With deref patterns the matched type decides what is peeled, so the pattern waits through phase 1 too (an
        // array literal's element type is decided there: `for s in ["a"] { match s.to_string() { "a" => .. } }`).
        // For a slice pattern `[a]` whose scrutinee has no live producer left in phase 1 (e.g. `.try_into().expect()`
        // waiting on `TryFrom` in `infer/mod.rs:2278`), default in phase 1 so `TryFrom` resolves before phase 2.
        // (The diverging variable of a `!` scrutinee is the patterns' to decide: they do not wait for it.)
        let dp_slice_ready = dp
            && kd == k::PAT_SLICE
            && self.phase == 1
            && !self.pat_hold
            && self.head(x).is_none()
            && {
                let sx = self.shallow(x);
                !self.pat_producer_live(bi, i, sx)
            };
        let mut xs = match self.head(x) {
            Some(h) => h,
            None if never || self.pat_can_default(bi, i, n, x, 1 + u8::from(dp && !dp_slice_ready)) => self.shallow(x),
            None => return Fire::Wait,
        };
        // A string literal has one reference layer of its own (`"x": &str`); `box p` and `deref!(p)` peel references
        // only; a constructor pattern does not peel its own ADT (`Cow::Owned(_)` against a `Cow`).
        let layers = u32::from(str_lit);
        let until = if !dp || kd == k::PAT_BOX { STOP_ALL } else { self.pat_adt(bi, &kids, n, path_def) };
        let mut mode = m;
        let mut peeled = 0;
        let mut over = 0u32;
        while !no_peel && peeled < 30 {
            let by_ref = matches!(self.kind(xs), tk::REF | tk::REF_MUT)
                && (layers == 0
                    || match self.peel_ref(bi, xs, layers, until) {
                        Some(p) => p,
                        None if self.phase <= 1 => return Fire::Wait,
                        None => false,
                    });
            if by_ref {
                let e = self.ent(xs);
                mode = if e[0] == tk::REF || mode == 1 { 1 } else { 2 };
                xs = self.shallow(e[1]);
                peeled += 1;
            } else if let Some(inner) = self.smart_target(bi, xs, until) {
                // A smart pointer's deref keeps the binding mode (rustc's `PatAdjust::OverloadedDeref`).
                over |= 1 << peeled;
                xs = self.shallow(inner);
                peeled += 1;
            } else {
                break;
            }
        }
        // Wait when peeled down to an unknown type so further peeling runs once known.
        if peeled > 0 && self.is_infer(xs) && (self.phase == 0 || self.pat_hold || (dp && self.phase <= 1)) {
            return Fire::Wait;
        }
        if peeled > 0 {
            self.padj.insert(g, peeled);
        }
        if over != 0 || (kd == k::PAT_BOX && b.fl(n) & k::F_PAT_DEREF != 0) {
            self.pover.insert(g, over);
        } else {
            self.pover.remove(&g);
        }
        let pt = xs;
        match kd {
            k::PAT_TUPLE => {
                let rest = kids.iter().position(|&c| b.kind[c as usize] == k::PAT_REST);
                let elems: Vec<u32> = if self.kind(pt) == tk::TUPLE {
                    self.list(self.ent(pt)[1])
                } else if self.is_infer(pt) && rest.is_none() {
                    let es: Vec<u32> = kids.iter().map(|_| self.fresh()).collect();
                    let tt = self.tuple(&es);
                    self.unify(pt, tt);
                    es
                } else if self.is_infer(pt) {
                    return Fire::Wait;
                } else {
                    self.stats.mismatches += 1;
                    self.type_err(bi, ek::PAT, g, pt, 0);
                    return Fire::Done;
                };
                self.relate_seq(bi, &kids, &elems, rest, mode);
                self.unify(t, pt);
            }
            // `<i32 as Foo>::NUM`: typed and recorded (`callee`) like the expression.
            k::PAT_PATH if b.fl(n) & k::F_QSELF != 0 => {
                self.gen_qself_path(bi, n);
                let tg = self.ty[g as usize];
                self.unify(pt, tg);
            }
            k::PAT_TUPLE_STRUCT | k::PAT_STRUCT | k::PAT_PATH | k::PAT_IDENT => {
                let d = match path_def.or_else(|| path_def_of(b, &kids, n)) {
                    Some(d) => d,
                    // A type-relative path: an associated const (`Self::EXPONENT_MASK`) or a unit variant through an
                    // alias, typed and recorded (`callee`) like the expression.
                    None if kd == k::PAT_PATH && b.rest[n as usize] & 0xFF != 0 => {
                        let f = if self.callee.contains_key(&g) { Fire::Done } else { self.pathrel(bi, g, None) };
                        if matches!(f, Fire::Done) {
                            let tg = self.ty[g as usize];
                            self.unify(pt, tg);
                        }
                        return f;
                    }
                    // `Self::B(n)`, `Alias::S { x }`: the variant through a type-relative path, recorded (`callee`) on
                    // the path child, where the lowering looks for it.
                    None if matches!(kd, k::PAT_TUPLE_STRUCT | k::PAT_STRUCT)
                        && kids
                            .first()
                            .is_some_and(|&c| b.kind[c as usize] == k::PAT_PATH && b.rest[c as usize] & 0xFF != 0) =>
                    {
                        let gc = self.g(bi, kids[0]);
                        // `T::A { a, b }` with an associated type that is a struct (and variants, as below).
                        if kd == k::PAT_STRUCT
                            && let Some((d, at)) = self.rel_struct(bi, kids[0])
                        {
                            let args = self.list(self.ent(at)[2]);
                            self.callee.insert(gc, Callee { def: d, args });
                            self.unify(pt, at);
                            d
                        } else {
                            match self.pathrel(bi, gc, None) {
                                Fire::Done => match self.callee.get(&gc).cloned() {
                                    // The prefix's arguments hold for the matched type (`AlwaysBreak::Break(b)` with
                                    // `type AlwaysBreak<B> = ControlFlow<B, Infallible>`).
                                    Some(c) => {
                                        let at = self.adt(self.adt_of(c.def), &c.args);
                                        self.unify(pt, at);
                                        c.def
                                    }
                                    None => {
                                        self.unsupported(bi, "pattern path");
                                        return Fire::Done;
                                    }
                                },
                                f => return f,
                            }
                        }
                    }
                    // `Self` (unit struct, e.g. `let Self = self;` in `iroh-relay`), `Self { .. }`, `Self(..)`.
                    None if let Some(pn) = if matches!(kd, k::PAT_PATH | k::PAT_IDENT) {
                        Some(n)
                    } else if matches!(kd, k::PAT_TUPLE_STRUCT | k::PAT_STRUCT) {
                        kids.first().copied().filter(|&c| b.kind[c as usize] == k::PAT_PATH)
                    } else {
                        None
                    }
                    .filter(|&c| {
                        b.rest[c as usize] & 0xFF == 0
                            && matches!(res::class(b.res[c as usize]), res::SELF_TY_ALIAS | res::SELF_CTOR)
                    }) =>
                    {
                        let gc = self.g(bi, pn);
                        match self.self_struct(bi, res::payload(b.res[pn as usize])) {
                            Some((d, args)) => {
                                let at = self.adt(d, &args);
                                self.unify(pt, at);
                                self.callee.insert(gc, Callee { def: d, args });
                                d
                            }
                            None => {
                                self.unsupported(bi, "pattern path");
                                return Fire::Done;
                            }
                        }
                    }
                    None => {
                        self.unsupported(bi, "pattern path");
                        return Fire::Done;
                    }
                };
                let mut d = d;
                let mut via_alias = false;
                match self.w.kind(d) {
                    // A trait's const named through the trait (`Zero::ZERO` against a `Wrapper<usize>`): `Self` is
                    // inferred, as in the expression (`gen_path`), and the matched type decides it; the callee carries
                    // it to the lowering (rule 661). `Self::ZERO` inside the trait is the trait's own (below).
                    dk::ASSOC_CONST
                        if kd == k::PAT_PATH
                            && self.w.kind(self.w.parent(d)) == dk::TRAIT
                            && b.children(n).find(|&c| b.kind[c as usize] == k::PATH_SEG).is_none_or(|c| {
                                self.f.syms.get(b.payload[c as usize] as usize).is_none_or(|s| s != "Self")
                            }) =>
                    {
                        if !self.callee.contains_key(&g) {
                            match b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).last() {
                                Some(last) => self.use_item(bi, g, d, None, last),
                                None => {
                                    self.unsupported(bi, "trait const pattern without segments");
                                    return Fire::Done;
                                }
                            }
                        }
                        self.unify(t, pt);
                        return Fire::Done;
                    }
                    dk::CONST | dk::ASSOC_CONST | dk::STATIC => {
                        let ct = self.w.ty_of[d as usize];
                        self.unify(pt, ct);
                        self.unify(t, pt);
                        return Fire::Done;
                    }
                    dk::STRUCT | dk::VARIANT | dk::UNION => {}
                    // `Bar { x }` with `type Bar = Foo<u32>`, `S4::<u8> { x, y }` with `type S4<U> = S3<U, char>`: the
                    // aliased struct with the alias's arguments, recorded (`callee`) on the path for the lowering.
                    dk::TY_ALIAS if kd == k::PAT_STRUCT => {
                        let pn = kids[0];
                        let segs: Vec<u32> = b.children(pn).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect();
                        let given = match segs.last() {
                            Some(&s) if b.fl(s) & k::F_ANGLE != 0 => self.seg_args(bi, s).unwrap_or_default(),
                            _ => vec![],
                        };
                        let args = self.complete_args_infer(d, &given);
                        let at = self.s.tcx.subst(self.w.ty_of[d as usize], &args);
                        let at = self.norm_aliases(bi, at);
                        let at = self.resolve(at);
                        let e = self.ent(at);
                        if e[0] != tk::ADT || !matches!(self.w.kind(e[1]), dk::STRUCT | dk::UNION) {
                            self.unsupported(bi, "pattern path through an alias");
                            return Fire::Done;
                        }
                        self.unify(pt, at);
                        let gc = self.g(bi, pn);
                        self.callee.insert(gc, Callee { def: e[1], args: self.list(e[2]) });
                        (d, via_alias) = (e[1], true);
                    }
                    _ => {
                        self.unsupported(bi, "pattern path def");
                        return Fire::Done;
                    }
                }
                let adt = self.adt_of(d);
                // Arguments written in the path (`Foo::<i32>(a, b)`, `None::<u8>`, `Option::<u8>::None`) hold for
                // the matched type.
                let given = if via_alias { vec![] } else { self.pat_path_args(bi, &kids, n, d) };
                if !given.is_empty() {
                    let a = self.complete_args_infer(adt, &given);
                    let at = self.adt(adt, &a);
                    self.unify(pt, at);
                }
                let args = if self.kind(pt) == tk::ADT && self.ent(pt)[1] == adt {
                    self.list(self.ent(pt)[2])
                } else {
                    let a = self.complete_args_infer(adt, &[]);
                    let at = self.adt(adt, &a);
                    self.unify(pt, at);
                    a
                };
                let facts = self.f;
                let fields: &[u32] = facts.fields.get(&d).map_or(&[], Vec::as_slice);
                let ftys: Vec<u32> = fields
                    .iter()
                    .map(|&f| {
                        let ft = self.s.tcx.subst(self.w.ty_of[f as usize], &args);
                        self.norm_aliases(bi, ft)
                    })
                    .collect();
                if kd == k::PAT_TUPLE_STRUCT {
                    let rest = kids[1..].iter().position(|&c| b.kind[c as usize] == k::PAT_REST);
                    self.relate_seq(bi, &kids[1..], &ftys, rest, mode);
                } else if kd == k::PAT_STRUCT {
                    for &c in &kids[1..] {
                        if b.kind[c as usize] != k::PAT_FIELD {
                            continue;
                        }
                        let Some(fi) = b.field_pos(c, fields, |f| self.w.defs[f as usize].name) else {
                            self.unsupported(bi, "pattern field");
                            continue;
                        };
                        let gc = self.g(bi, c);
                        if b.fl(c) & k::F_SHORTHAND != 0 {
                            let fm = self.check_pat_binding_mode(bi, gc, b.fl(c), mode);
                            self.bind_node(gc, ftys[fi], fm);
                        } else if let Some(&sub) = b.kid_list(c).first() {
                            self.set_child(bi, sub, ftys[fi], mode);
                            let ct = self.ty[gc as usize];
                            self.unify(ct, ftys[fi]);
                        }
                    }
                }
                self.unify(t, pt);
            }
            // A byte string pattern against a byte slice (`b"ab"` matching `&[u8]`) is that slice (rustc's
            // `check_pat_lit`: it denotes arrays and slices alike); elsewhere it is `&[u8; N]`.
            k::PAT_LIT if b.lit[n as usize] == lit::BYTESTR && self.is_slice_ref(pt) => {
                self.unify(t, pt);
            }
            // Against a reference whose pointee is still unknown (`&buf[0..3]` before its `Index` output is
            // normalized) it waits: rustc has resolved the pointee to tell a slice from an array.
            k::PAT_LIT
                if b.lit[n as usize] == lit::BYTESTR
                    && self.phase <= 1
                    && matches!(self.kind(pt), tk::REF | tk::REF_MUT)
                    && self.is_unresolved_var(self.ent(pt)[1]) =>
            {
                return Fire::Wait;
            }
            // With `deref_patterns` a string literal matches a `str` (typed `str`), a byte string an array or slice of
            // bytes (typed `[u8; N]` / `[u8]`): rustc's `check_pat_lit`.
            k::PAT_LIT if dp && b.lit[n as usize] == lit::STR && self.kind(pt) == tk::STR => self.unify(t, pt),
            k::PAT_LIT if dp && b.lit[n as usize] == lit::BYTESTR && matches!(self.kind(pt), tk::ARRAY | tk::SLICE) => {
                let lt = if self.kind(pt) == tk::ARRAY {
                    let len = self.const_usize(b.litval[n as usize] & 0xFFFF_FFFF);
                    self.mk(tk::ARRAY, concorde_ty::consts::ty::UINT0, len)
                } else {
                    self.mk(tk::SLICE, concorde_ty::consts::ty::UINT0, 0)
                };
                self.unify(t, lt);
                self.unify(t, pt);
            }
            k::PAT_LIT => {
                self.gen_lit(bi, n);
                self.unify(t, pt);
            }
            k::PAT_RANGE => {
                for &c in &kids {
                    self.set_child(bi, c, pt, mode);
                }
                self.unify(t, pt);
            }
            // `deref!(p)` (`deref_patterns`) and `box p` (`box_patterns`): peel `Deref::Target` or `Box<T>`.
            k::PAT_BOX => {
                let is_deref = b.fl(n) & k::F_PAT_DEREF != 0;
                let inner = match self.kind(pt) {
                    tk::INFER => return Fire::Wait,
                    tk::ADT if is_deref => match self.deref_step(bi, pt) {
                        Some((x, _)) => x,
                        None => {
                            self.stats.mismatches += 1;
                            return Fire::Done;
                        }
                    },
                    tk::ADT if !is_deref && self.ent(pt)[1] == self.lang.boxed => self.list(self.ent(pt)[2])[0],
                    _ => {
                        self.stats.mismatches += 1;
                        if !is_deref {
                            self.type_err(bi, ek::PAT, g, pt, 0);
                        }
                        return Fire::Done;
                    }
                };
                if let Some(&c) = kids.first() {
                    self.set_child(bi, c, inner, mode);
                }
                self.unify(t, pt);
            }
            k::PAT_SLICE => {
                // (`rest @ ..` binds the sub-slice below, not an element.)
                let rest_binding = |c: u32| {
                    b.kind[c as usize] == k::PAT_IDENT
                        && b.kid_list(c).first().is_some_and(|&s| b.kind[s as usize] == k::PAT_REST)
                };
                let has_rest = kids.iter().any(|&c| b.kind[c as usize] == k::PAT_REST || rest_binding(c));
                let e = match self.kind(pt) {
                    tk::SLICE | tk::ARRAY => self.ent(pt)[1],
                    // A fixed-length `[a, b]` pattern against a still-unknown type (`let [w, h] = v.into();` where
                    // `Vec2: Into<[f32; 2]>` in `bevy_shape::inset::Rhombus::inset`): once earlier statements and
                    // slice/reference scrutinees have had their chance (`phase >= 1 && !pat_hold`), constrain the
                    // scrutinee to `[?elem; N]` so `Into<[?elem; N]>` resolves.
                    tk::INFER if !has_rest && (never || self.pat_can_default(bi, i, n, x, 1)) => {
                        let elem = self.fresh();
                        let l = self.const_usize(kids.len() as u64);
                        let at = self.mk(tk::ARRAY, elem, l);
                        self.unify(pt, at);
                        elem
                    }
                    tk::INFER => return Fire::Wait,
                    _ => {
                        self.stats.mismatches += 1;
                        self.type_err(bi, ek::PAT, g, pt, 0);
                        return Fire::Done;
                    }
                };
                // An array whose length is not a value yet (a callee's `const N`: `tokens.last_chunk()` against
                // `Some([a, b])`) takes the pattern's length when the pattern has no `..` (rustc's
                // `check_array_pat_len`: the pattern's array type is equated with the expected one).
                if self.kind(pt) == tk::ARRAY && !has_rest && self.array_len_of(pt).is_none() {
                    let l = self.const_usize(kids.len() as u64);
                    let at = self.mk(tk::ARRAY, e, l);
                    self.unify(pt, at);
                }
                for &c in &kids {
                    if b.kind[c as usize] == k::PAT_REST {
                        continue;
                    }
                    if rest_binding(c) {
                        // `rest @ ..` binds a sub-slice (or remaining-length array when matching a known-length array).
                        let sl = match self.array_len_of(pt) {
                            Some(len) => {
                                let fixed = kids.iter().filter(|&&x| x != c).count() as u64;
                                let l = self.const_usize(len.saturating_sub(fixed));
                                self.mk(tk::ARRAY, e, l)
                            }
                            None => self.mk(tk::SLICE, e, 0),
                        };
                        self.set_child(bi, c, sl, mode);
                    } else {
                        self.set_child(bi, c, e, mode);
                    }
                }
                self.unify(t, pt);
            }
            _ => {
                self.unsupported(bi, "pattern");
            }
        }
        Fire::Done
    }

    /// The diverging variable a top-level pattern `n` (under `|` and parentheses only) of a `match` arm, a `let` or a
    /// `let` condition is checked against when its matched type `x` is `!`: rustc's `demand_scrutinee_type` /
    /// `check_decl_initializer` coerce the scrutinee to a fresh variable, and a `!` coerces to anything (never-to-any),
    /// leaving the variable to the patterns (`for _ in match return () { () => Some(0) } {}`), else to the never-type
    /// fallback. One variable per scrutinee: every arm of a `match` meets the same. `None` for other patterns or types
    /// (a `!` nested in the scrutinee's type stays a mismatch, as in rustc).
    fn never_scrutinee(&mut self, bi: usize, n: u32, x: u32) -> Option<u32> {
        let sx = self.shallow(x);
        if self.kind(sx) != tk::NEVER {
            return None;
        }
        let b = self.bodies[bi];
        let mut top = n;
        for _ in 0..64 {
            let p = b.parent[top as usize];
            if p == NONE || !matches!(b.kind[p as usize], k::PAT_OR | k::PAT_PAREN) {
                break;
            }
            top = p;
        }
        let p = b.parent[top as usize];
        if p == NONE {
            return None;
        }
        let owner = match b.kind[p as usize] {
            k::ARM if b.kid_list(p).first() == Some(&top) => b.parent[p as usize],
            k::STMT_LET | k::E_LET => p,
            _ => return None,
        };
        if owner == NONE {
            return None;
        }
        let key = self.g(bi, owner);
        if let Some(&v) = self.never_scrut.get(&key) {
            return Some(v);
        }
        // An explicit `ref` binding in any of the patterns makes rustc take the scrutinee's own type, without a
        // coercion (`contains_explicit_ref_binding`): the patterns then meet the `!` itself.
        let tops: Vec<u32> = match b.kind[owner as usize] {
            k::E_MATCH => b.kid_list(owner)[1..]
                .iter()
                .filter(|&&a| b.kind[a as usize] == k::ARM)
                .filter_map(|&a| b.kid_list(a).first().copied())
                .collect(),
            _ => {
                b.kid_list(owner).into_iter().filter(|&c| crate::cx::is_pat_kind(b.kind[c as usize])).take(1).collect()
            }
        };
        let mut stack = tops;
        for _ in 0..4096 {
            let Some(q) = stack.pop() else { break };
            let named = b.kind[q as usize] == k::PAT_IDENT
                || (b.kind[q as usize] == k::PAT_FIELD && b.fl(q) & k::F_SHORTHAND != 0);
            if named && b.fl(q) & k::F_PAT_REF != 0 {
                return None;
            }
            stack.extend(b.kid_list(q).into_iter().filter(|&c| crate::cx::is_pat_kind(b.kind[c as usize])));
        }
        let v = self.fresh();
        self.diverging.push((v, bi as u32));
        self.never_scrut.insert(key, v);
        Some(v)
    }

    /// Whether `t` is a reference to a slice.
    fn is_slice_ref(&mut self, t: u32) -> bool {
        if !matches!(self.kind(t), tk::REF | tk::REF_MUT) {
            return false;
        }
        let p = self.shallow(self.ent(t)[1]);
        self.kind(p) == tk::SLICE
    }

    /// Whether the crate of body `bi` enables `deref_patterns`.
    #[inline]
    pub fn deref_patterns(&self, bi: usize) -> bool {
        self.has_feature(bi, crate::cx::cf::DEREF_PATTERNS, "deref_patterns")
    }

    /// Whether the crate of body `bi` enables the feature `name`.
    pub fn crate_feature(&self, bi: usize, name: &str) -> bool {
        let kr = self.f.krate.get(self.bi[bi].def as usize).copied().unwrap_or(u32::MAX);
        self.f.crate_features.get(kr as usize).is_some_and(|fs| fs.iter().any(|x| x == name))
    }

    /// The ADT a constructor pattern names (`STOP_NONE` for other patterns, `STOP_ALL` when its path is type-relative
    /// and not resolved yet): smart pointers of that ADT are not peeled.
    fn pat_adt(&mut self, bi: usize, kids: &[u32], n: u32, path_def: Option<u32>) -> u32 {
        let b = self.bodies[bi];
        let kd = b.kind[n as usize];
        if !matches!(kd, k::PAT_TUPLE_STRUCT | k::PAT_STRUCT | k::PAT_PATH | k::PAT_IDENT) {
            return STOP_NONE;
        }
        match path_def.or_else(|| path_def_of(b, kids, n)) {
            Some(d) if matches!(self.w.kind(d), dk::STRUCT | dk::VARIANT | dk::UNION) => self.adt_of(d),
            Some(_) => STOP_NONE,
            None => STOP_ALL,
        }
    }

    /// The target of a smart pointer `t` a pattern peels (`should_peel_smart_pointer`): an ADT other than `until`
    /// that implements `Deref`.
    fn smart_target(&mut self, bi: usize, t: u32, until: u32) -> Option<u32> {
        if until == STOP_ALL || self.kind(t) != tk::ADT || self.ent(t)[1] == until {
            return None;
        }
        self.deref_step(bi, t).map(|x| x.0)
    }

    /// `should_peel_ref` for a pattern with `layers` reference layers of its own (a string literal): peel when the
    /// matched type has more, a `&mut` among them, or a smart pointer under them.
    /// `None` while the type under the references is unknown.
    fn peel_ref(&mut self, bi: usize, t: u32, layers: u32, until: u32) -> Option<bool> {
        let (mut cur, mut n) = (t, 0);
        while matches!(self.kind(cur), tk::REF | tk::REF_MUT) && n < 64 {
            if self.kind(cur) == tk::REF_MUT {
                return Some(true);
            }
            n += 1;
            cur = self.shallow(self.ent(cur)[1]);
        }
        if layers < n {
            return Some(true);
        }
        if self.is_infer(cur) {
            return None;
        }
        Some(self.smart_target(bi, cur, until).is_some())
    }

    /// Whether the pattern `g` (global node) has a binding by `ref mut` (rustc's `pat_has_ref_mut_binding`).
    pub fn pat_has_ref_mut(&self, bi: usize, g: u32) -> bool {
        if self.pmut.is_empty() {
            return false;
        }
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let mut stack = vec![g - base];
        while let Some(n) = stack.pop() {
            if self.pmut.contains_key(&(base + n)) {
                return true;
            }
            stack.extend(b.kid_list(n).iter().copied().filter(|&c| crate::cx::is_pat_kind(b.kind[c as usize])));
        }
        false
    }

    /// Relates positional sub-patterns to element types, honouring a `..` at index `rest`.
    fn relate_seq(&mut self, bi: usize, kids: &[u32], elems: &[u32], rest: Option<usize>, mode: u8) {
        let b = self.bodies[bi];
        let n = kids.len();
        // Fewer sub-patterns than elements and no `..`.
        if rest.is_none() && n < elems.len() {
            let (g, t) = (self.inf.cur_node, self.tuple(elems));
            self.type_err(bi, ek::PAT, g, t, 0);
        }
        for (j, &c) in kids.iter().enumerate() {
            if b.kind[c as usize] == k::PAT_REST {
                continue;
            }
            let idx = match rest {
                Some(r) if j > r => elems.len().checked_sub(n - j),
                _ => Some(j),
            };
            match idx.and_then(|ix| elems.get(ix)) {
                Some(&e) => self.set_child(bi, c, e, mode),
                None => {
                    // More sub-patterns than the tuple has elements.
                    self.stats.mismatches += 1;
                    let (g, t) = (self.g(bi, c), self.tuple(elems));
                    self.type_err(bi, ek::PAT, g, t, 0);
                }
            }
        }
    }
    /// The struct `Self` names in the impl `imp` (or the ADT `imp` itself), with fresh arguments: `(struct def, args)`.
    fn self_struct(&mut self, bi: usize, imp: u32) -> Option<(u32, Vec<u32>)> {
        let st = match self.w.kind(imp) {
            dk::IMPL => {
                let iargs = self.fresh_args(imp);
                self.s.tcx.subst(self.w.ty_of[imp as usize], &iargs)
            }
            dk::STRUCT => {
                let args = self.fresh_args(imp);
                self.adt(imp, &args)
            }
            _ => return None,
        };
        let sr = self.resolve(st);
        let sr = self.norm_now(bi, sr);
        let e = self.ent(sr);
        (e[0] == tk::ADT && self.w.kind(e[1]) == dk::STRUCT).then(|| (e[1], self.list(e[2])))
    }

    /// Whether pattern `n` (local) is inside a parameter of a closure passed to a call whose call item, closure
    /// coercion, `Fn*` obligation, or parameter projection is still pending.
    fn closure_param_call_pending(&mut self, bi: usize, n: u32, x: u32) -> bool {
        use crate::cx::pk;
        let b = self.bodies[bi];
        let mut cur = n;
        let mut cl = NONE;
        for _ in 0..64 {
            let p = b.parent[cur as usize];
            if p == NONE {
                return false;
            }
            match b.kind[p as usize] {
                k::PARAM => {
                    let gp = b.parent[p as usize];
                    if gp != NONE && b.kind[gp as usize] == k::E_CLOSURE {
                        cl = gp;
                    }
                    break;
                }
                kd if crate::cx::is_pat_kind(kd) => cur = p,
                _ => return false,
            }
        }
        if cl == NONE {
            return false;
        }
        let mut c = cl;
        let mut p = b.parent[cl as usize];
        while p != NONE && b.kind[p as usize] == k::E_PAREN {
            (c, p) = (p, b.parent[p as usize]);
        }
        if p == NONE || !matches!(b.kind[p as usize], k::E_CALL | k::E_METHOD) || b.kid_list(p).first() == Some(&c) {
            return false;
        }
        let base = self.bi[bi].base;
        let (gp, gcl) = (base + p, base + cl);
        let cl_ty = self.shallow(self.ty[gcl as usize]);
        let sx = self.shallow(x);
        let mut k = 0;
        while let Some(j) = self.body_item(bi as u32, k) {
            k += 1;
            let q = self.pend[j];
            if !q.alive {
                continue;
            }
            if (q.node == gp && matches!(q.kind, pk::CALL | pk::METHOD))
                || (q.node == gcl && q.kind == pk::COERCE)
                || (q.kind == pk::PROJ && self.shallow(q.b) == sx)
                || (q.kind == pk::OBLIG
                    && (q.a == self.lang.fn_once
                        || q.a == self.lang.fn_mut
                        || q.a == self.lang.fn_
                        || self.lang.async_fns.contains(&q.a))
                    && self.list(q.b).first().is_some_and(|&s| self.shallow(s) == cl_ty))
            {
                return true;
            }
        }
        false
    }

    /// The generic arguments written in the path of the pattern `n` naming `d`: a struct's from its last segment, a
    /// variant's from the last segment or the enum's before it.
    fn pat_path_args(&mut self, bi: usize, kids: &[u32], n: u32, d: u32) -> Vec<Option<u32>> {
        let b = self.bodies[bi];
        let pn = if matches!(b.kind[n as usize], k::PAT_PATH | k::PAT_IDENT) {
            n
        } else {
            match kids.first().filter(|&&c| b.kind[c as usize] == k::PAT_PATH) {
                Some(&c) => c,
                None => return vec![],
            }
        };
        let segs: Vec<u32> = b.children(pn).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect();
        let angled = |s: &u32| b.fl(*s) & k::F_ANGLE != 0;
        let seg = segs
            .last()
            .filter(|s| angled(s))
            .or_else(|| (self.w.kind(d) == dk::VARIANT).then(|| segs.get(segs.len().wrapping_sub(2)).filter(|s| angled(s))).flatten());
        match seg {
            Some(&s) => self.seg_args(bi, s).unwrap_or_default(),
            None => vec![],
        }
    }
}

/// The def a `PAT_PATH` (own, or the first child of a tuple-struct / struct pattern) resolved to.
fn path_def_of(b: &crate::ast::Body, kids: &[u32], n: u32) -> Option<u32> {
    let pn = if b.kind[n as usize] == k::PAT_PATH {
        n
    } else {
        *kids.first().filter(|&&c| b.kind[c as usize] == k::PAT_PATH)?
    };
    let r = b.res[pn as usize];
    if r == 0 || b.rest[pn as usize] & 0xFF != 0 || res::class(r) != res::DEF {
        return None;
    }
    Some(res::payload(r))
}

/// `pat_adt` answers: no ADT named, or any ADT stops the peeling.
const STOP_NONE: u32 = u32::MAX;
const STOP_ALL: u32 = u32::MAX - 1;

#[cfg(test)]
mod tests {
    use crate::ast::k;
    use crate::cx::{Chk, Lang};
    use crate::exec::Verdict;
    use concorde_ty::consts::{tk, ty};
    use concorde_ty::solve_cpu::Solver;

    /// Regression for `criterion-0.5.1/src/html/mod.rs:719-720` (`resona` `cargo bench`):
    /// `let SavedSample { iters, times, .. } = match generic_load() { Ok(x) => x, Err(_) => return None };`
    /// must not deadlock Phase 1 on the dead `!` arm or poison the `match` type to `()` during diverging fallback
    /// in Edition 2018, Edition 2021, or under `#![feature(deref_patterns)]`.
    #[test]
    fn struct_pat_on_generic_match_with_diverging_arm_resolves_struct_not_unit() {
        let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
        let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
        let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));

        for (edition, extra_attr, tag) in [
            (2018u16, "", "ed2018"),
            (2021u16, "", "ed2021"),
            (2021u16, "#![feature(deref_patterns)]\n", "ed2021_dp"),
        ] {
            let path = std::env::temp_dir().join(format!("concorde_pat_div_{tag}_{}.rs", std::process::id()));
            let src = format!(
                r#"{extra_attr}extern crate alloc;
use alloc::vec::Vec;

pub trait Loadable: Sized {{}}

pub struct SavedSample {{
    pub mode: u8,
    pub iters: Vec<f64>,
    pub times: Vec<f64>,
}}

impl Loadable for SavedSample {{}}

fn generic_load<A: Loadable>() -> Result<A, ()> {{
    Err(())
}}

pub fn direct() -> Option<Vec<f64>> {{
    let SavedSample {{ iters, times, .. }} = match generic_load() {{
        Ok(x) => x,
        Err(_) => return None,
    }};
    Some(iters.into_iter().zip(times.into_iter()).map(|(a, b)| b / a).collect())
}}

pub fn in_filter_map(ids: &[u32]) -> Vec<(u32, Vec<f64>)> {{
    ids.iter()
        .filter_map(|id| {{
            let SavedSample {{ iters, times, .. }} = match generic_load() {{
                Ok(x) => x,
                Err(_) => {{
                    let closure = || None;
                    return closure();
                }}
            }};
            let avg = iters
                .into_iter()
                .zip(times.into_iter())
                .map(|(a, b)| b / a)
                .collect::<Vec<_>>();
            Some((*id, avg))
        }})
        .collect::<Vec<_>>()
}}
"#
            );
            std::fs::write(&path, src).expect("write temp crate");
            let mut opts = concorde_front::Options::new(&library);
            opts.lazy = true;
            opts.bodies = true;
            opts.lazy_std_bodies = true;
            opts.user = Some(concorde_load::UserCrate {
                name: format!("pat_div_{tag}"),
                root: path.clone(),
                edition,
                debug: true,
                features: vec![],
                cfgs: vec![],
            });
            let mut world = concorde_front::run(&opts, std::time::Instant::now())
                .expect("front")
                .into_world()
                .expect("world");
            let want = vec![format!("pat_div_{tag}::direct"), format!("pat_div_{tag}::in_filter_map")];
            let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
            let _ = std::fs::remove_file(&path);
            drop(world);

            let lang = Lang::new(&prep.facts);
            let body_refs: Vec<&crate::ast::Body> = prep.bodies.iter().collect();
            let mut chk = Chk::new(
                &prep.facts,
                &prep.sworld,
                Solver::new(&prep.sworld, prep.tcx),
                &lang,
                body_refs,
            );
            chk.run();
            let (typed, verdicts) = chk.typed_with_verdicts(false);
            assert_eq!(verdicts.len(), 2, "{tag}: expected 2 bodies");
            for (bi, (tb, v)) in typed.iter().zip(verdicts.iter()).enumerate() {
                assert_eq!(v, &Verdict::Clean, "{tag} body {} must be Clean: {v:?}", prep.body_paths[bi]);
                let b = &prep.bodies[bi];
                let match_node = b
                    .kind
                    .iter()
                    .position(|&kd| kd == k::E_MATCH)
                    .unwrap_or_else(|| panic!("{tag}: missing E_MATCH in {}", prep.body_paths[bi]));
                let mty = tb.ty[match_node];
                assert_ne!(mty, ty::UNIT, "{tag}: match in {} must not fall back to ()", prep.body_paths[bi]);
                assert_eq!(
                    chk.s.tcx.kind(mty),
                    tk::ADT,
                    "{tag}: match in {} must resolve to SavedSample ADT, got kind {}",
                    prep.body_paths[bi],
                    chk.s.tcx.kind(mty)
                );
            }
        }
    }

    /// Regression for `CONCORDE_REPORT.md` Parity Note #4 (Rust 2024 RFC 3627 Match Ergonomics):
    /// Edition 2024 rejects explicit `ref`, `ref mut`, `mut`, and `&`/`&mut` patterns inside an
    /// implicitly-borrowing pattern, while accepting valid Edition 2024 patterns and keeping
    /// Edition 2021 100% green.
    #[test]
    fn rfc3627_edition_2024_match_ergonomics() {
        let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
        let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
        let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));

        let src = r#"#![no_std]
pub struct S { pub a: i32, pub b: i32 }
pub fn err_ref_tuple(x: &(i32, i32)) { let (_a, ref _b) = x; }
pub fn err_mut_tuple(x: &(i32, i32)) { let (_a, mut _b) = x; }
pub fn err_ref_mut_tuple(x: &mut (i32, i32)) { let (_a, ref mut _b) = x; }
pub fn err_shorthand_ref(x: &S) { let S { a: _, ref b } = x; let _ = b; }
pub fn err_shorthand_mut(x: &S) { let S { a: _, mut b } = x; let _ = b; }
pub fn err_pat_ref(x: &(i32, &i32)) { let (_a, &_b) = x; }
pub fn ok_explicit_outer_ref(x: &(i32, i32)) { let &(_a, ref _b) = x; }
pub fn ok_explicit_outer_mut(x: &(i32, i32)) { let &(_a, mut _b) = x; }
pub fn ok_non_borrowing_pat_ref(x: Option<&i32>) { if let Some(&v) = x { let _: i32 = v; } }
pub fn ok_implicit_borrow(x: &(i32, i32)) { let (a, b) = x; let _: (&i32, &i32) = (a, b); }
macro_rules! gen_ref_pat {
    ($x:expr) => { let (_a, ref _b) = $x; };
}
pub fn ok_macro_expanded_ref(x: &(i32, i32)) { gen_ref_pat!(x); }
"#;
        let fns = [
            "err_ref_tuple",
            "err_mut_tuple",
            "err_ref_mut_tuple",
            "err_shorthand_ref",
            "err_shorthand_mut",
            "err_pat_ref",
            "ok_explicit_outer_ref",
            "ok_explicit_outer_mut",
            "ok_non_borrowing_pat_ref",
            "ok_implicit_borrow",
            "ok_macro_expanded_ref",
        ];
        for (edition, tag) in [(2024u16, "ed2024"), (2021u16, "ed2021")] {
            let path = std::env::temp_dir().join(format!("concorde_rfc3627_{tag}_{}.rs", std::process::id()));
            std::fs::write(&path, src).expect("write temp crate");
            let mut opts = concorde_front::Options::new(&library);
            opts.lazy = true;
            opts.bodies = true;
            opts.lazy_std_bodies = true;
            opts.user = Some(concorde_load::UserCrate {
                name: format!("rfc3627_{tag}"),
                root: path.clone(),
                edition,
                debug: true,
                features: vec![],
                cfgs: vec![],
            });
            let mut world = concorde_front::run(&opts, std::time::Instant::now())
                .expect("front")
                .into_world()
                .expect("world");
            let want: Vec<String> = fns.iter().map(|f| format!("rfc3627_{tag}::{f}")).collect();
            let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
            let _ = std::fs::remove_file(&path);
            drop(world);

            let lang = Lang::new(&prep.facts);
            let mut chk = Chk::new(
                &prep.facts,
                &prep.sworld,
                Solver::new(&prep.sworld, prep.tcx),
                &lang,
                prep.bodies.iter().collect(),
            );
            chk.run();
            let (typed, verdicts) = chk.typed_with_verdicts(false);
            for (bi, (tb, v)) in typed.iter().zip(verdicts.iter()).enumerate() {
                let p = &prep.body_paths[bi];
                let fname = p.rsplit("::").next().unwrap();
                if edition == 2021 || fname.starts_with("ok_") {
                    assert_eq!(v, &Verdict::Clean, "{tag} {fname} must be Clean, got {v:?} ({:?})", tb.errors);
                } else {
                    let want_msg = match fname {
                        "err_ref_tuple" | "err_ref_mut_tuple" | "err_shorthand_ref" => {
                            "cannot explicitly borrow within an implicitly-borrowing pattern"
                        }
                        "err_mut_tuple" | "err_shorthand_mut" => {
                            "cannot mutably bind by value within an implicitly-borrowing pattern"
                        }
                        "err_pat_ref" => "cannot explicitly dereference within an implicitly-borrowing pattern",
                        _ => unreachable!(),
                    };
                    assert!(
                        tb.errors.iter().any(|e| e.kind == crate::errors::ek::PAT_BIND_MODE && e.msg == want_msg),
                        "{tag} {fname} must report `{want_msg}`, got {v:?} ({:?})",
                        tb.errors
                    );
                }
            }
        }
    }
}
