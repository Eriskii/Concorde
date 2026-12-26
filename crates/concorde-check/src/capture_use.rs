//! rustc's `ExprUseVisitor` over the flat body: walks one closure's body with final types and adjustments and records
//! how each place rooted in a variable outside the closure is used (copy / borrow / mutate / move).
//! Overloaded dereferences and indexing are decided here from the types and the mutability context `mc` (rustc fixes the
//! recorded adjustments up to `DerefMut` / `IndexMut` the same way), so the checker's own adjustment records only need
//! the autoderef steps of receivers and bases.

use crate::ast::{Body, NONE, k};
use crate::capture_place::*;
use crate::cx::{Adj, Chk};
use concorde_resolve::consts::res;
use concorde_ty::consts::{UNSET, tk, ty};

pub struct Vis<'a, 'w> {
    pub c: &'a mut Chk<'w>,
    pub bi: usize,
    pub b: &'w Body,
    /// The closure's own subtree `[lo, hi)`: locals declared outside it are upvars.
    pub lo: u32,
    pub hi: u32,
    pub evs: Vec<(Place, u8)>,
}

impl<'a, 'w> Vis<'a, 'w> {
    pub fn g(&self, n: u32) -> u32 {
        self.c.bi[self.bi].base + n
    }
    pub fn ty(&mut self, n: u32) -> u32 {
        let t = self.c.ty[self.g(n) as usize];
        if t == UNSET { ty::ERROR } else { self.c.resolve(t) }
    }
    fn adjs(&self, n: u32) -> Vec<Adj> {
        self.c.adj.get(&self.g(n)).cloned().unwrap_or_default()
    }
    fn upvar(&self, d: u32) -> bool {
        d < self.lo || d >= self.hi
    }

    pub fn borrow(&mut self, p: &Place, mut kind: u8) {
        if !self.upvar(p.var) {
            return;
        }
        let raw = (0..p.projs.len()).any(|i| p.projs[i].k == PK::Deref && self.c.is_raw(p.ty_before(i)));
        if raw {
            kind = IMM;
        }
        self.evs.push((p.clone(), kind));
    }

    pub fn consume_place(&mut self, p: &Place) {
        if !self.upvar(p.var) {
            return;
        }
        let t = p.ty();
        if self.c.is_copy(self.bi, t) {
            self.borrow(p, IMM);
        } else {
            self.evs.push((p.clone(), VALUE));
        }
    }

    pub fn deref_place(&mut self, p: &Place) -> Option<Place> {
        let pt = self.c.builtin_deref(p.ty())?;
        Some(p.with(PK::Deref, pt))
    }

    /// A builtin deref adjustment: an array receiver's pseudo-step towards its slice (`fds.as_mut_ptr()`; the
    /// `Unsize` after the borrow does the work) keeps the place.
    fn deref_adj(&mut self, p: Option<Place>) -> Option<Place> {
        let p = p?;
        if self.c.kind(p.ty()) == tk::ARRAY { Some(p) } else { self.deref_place(&p) }
    }

    /// An array place unsized to its slice (a receiver's `Unsize` before its borrow) is the same place.
    fn unsize_adj(&mut self, p: Option<Place>) -> Option<Place> {
        p.filter(|x| self.c.kind(x.ty()) == tk::ARRAY)
    }

    fn local_place(&mut self, n: u32) -> Option<Place> {
        let b = self.b;
        let r = b.res[n as usize];
        if res::class(r) != res::LOCAL || b.rest[n as usize] & 0xFF != 0 {
            return None;
        }
        let mut d = res::payload(r);
        while (d as usize) < b.alias.len() && b.alias[d as usize] != NONE {
            d = b.alias[d as usize];
        }
        let name =
            if b.kind[d as usize] == k::SELF_PARAM { concorde_lex::sym::KW_SELF_LOWER } else { b.payload[d as usize] };
        // Shorthand `S { text }` stores the coerced field type on `n` (`gen_misc.rs:332`), while adjustments on `n`
        // start from the local binding `d`'s pre-adjustment type (e.g. `&&str -> &str` or `&String -> &str`).
        let t = if b.kind[n as usize] == k::E_FIELD_INIT { self.ty(d) } else { self.ty(n) };
        Some(Place { var: d, name, base_ty: t, projs: vec![] })
    }

    /// The place an expression denotes before its adjustments.
    pub fn cat_un(&mut self, n: u32) -> Option<Place> {
        let b = self.b;
        let kids = b.kid_list(n);
        match b.kind[n as usize] {
            k::E_PAREN => self.cat(*kids.first()?),
            k::E_PATH => self.local_place(n),
            k::E_FIELD_INIT if b.fl(n) & k::F_FI_SHORTHAND != 0 => self.local_place(n),
            k::E_FIELD | k::E_TUPLE_FIELD => {
                let bp = self.cat(*kids.first()?)?;
                let tuple = b.kind[n as usize] == k::E_TUPLE_FIELD;
                let idx = tuple.then(|| b.litval[n as usize] as usize);
                let (fi, ft) = self.c.proj_field(self.bi, bp.ty(), b.payload[n as usize], idx)?;
                Some(bp.with(PK::Field(fi, 0), ft))
            }
            k::E_INDEX => {
                let bp = self.cat(*kids.first()?)?;
                let it = self.ty(*kids.get(1)?);
                if matches!(self.c.kind(bp.ty()), tk::ARRAY | tk::SLICE) && self.c.kind(it) == tk::UINT {
                    let el = self.c.ent(bp.ty())[1];
                    return Some(bp.with(PK::Index, el));
                }
                None
            }
            k::E_UNARY if b.fl(n) & 3 == k::U_DEREF => {
                let p = self.cat(*kids.first()?)?;
                self.deref_place(&p)
            }
            _ => None,
        }
    }

    /// The place after the recorded adjustments (`None`: an rvalue).
    pub fn cat(&mut self, n: u32) -> Option<Place> {
        let mut p = self.cat_un(n);
        for a in self.adjs(n) {
            p = match a {
                Adj::Deref { overloaded: false } => self.deref_adj(p),
                Adj::Unsize => self.unsize_adj(p),
                _ => None,
            };
        }
        p
    }

    fn walk_adjust(&mut self, n: u32, mc: bool) {
        let adjs = self.adjs(n);
        if adjs.is_empty() {
            return;
        }
        let last_mut = matches!(adjs.last(), Some(Adj::Borrow { mutable: true }));
        let mut p = self.cat_un(n);
        for a in adjs {
            match a {
                Adj::Deref { overloaded: false } => p = self.deref_adj(p),
                Adj::Unsize if p.as_ref().is_some_and(|x| self.c.kind(x.ty()) == tk::ARRAY) => {}
                Adj::Deref { overloaded: true } => {
                    if let Some(pl) = &p {
                        self.borrow(pl, if mc || last_mut { MUT } else { IMM });
                    }
                    p = None;
                }
                Adj::Borrow { mutable } => {
                    if let Some(pl) = &p {
                        self.borrow(pl, if mutable { MUT } else { IMM });
                    }
                    p = None;
                }
                _ => {
                    if let Some(pl) = &p {
                        self.consume_place(pl);
                    }
                    p = None;
                }
            }
        }
    }

    /// A closure (or `async` / `gen` block) inside the one analyzed: its captures are uses of the enclosing one's.
    fn nested_closure(&mut self, n: u32) {
        let g = self.g(n);
        if let Some(info) = self.c.cl_info.get(&g).cloned() {
            for cap in info.caps {
                if !self.upvar(cap.place.var) {
                    continue;
                }
                if cap.kind == VALUE {
                    self.consume_place(&cap.place);
                } else {
                    self.borrow(&cap.place, cap.kind);
                }
            }
        }
    }

    pub fn consume(&mut self, n: u32) {
        if let Some(p) = self.cat(n) {
            self.consume_place(&p);
        }
        self.walk(n, false);
    }

    fn borrow_expr(&mut self, n: u32, kind: u8) {
        if let Some(p) = self.cat(n) {
            self.borrow(&p, kind);
        }
        self.walk(n, kind == MUT);
    }

    fn mutate_expr(&mut self, n: u32) {
        let b = self.b;
        match b.kind[n as usize] {
            // Destructuring assignment.
            k::E_TUPLE | k::E_ARRAY => {
                for c in b.kid_list(n) {
                    self.mutate_expr(c);
                }
            }
            k::E_INFER => {}
            k::E_PAREN => self.mutate_expr(b.kid_list(n)[0]),
            _ => self.borrow_expr(n, MUT),
        }
    }

    pub fn walk(&mut self, n: u32, mc: bool) {
        self.walk_adjust(n, mc);
        let b = self.b;
        let kids = b.kid_list(n);
        match b.kind[n as usize] {
            k::E_PAREN => self.walk(kids[0], mc),
            k::E_UNARY => {
                let op = kids[0];
                if b.fl(n) & 3 == k::U_DEREF {
                    let ot = self.ty(op);
                    let p = self.cat(op);
                    let builtin = self.c.builtin_deref(ot).is_some();
                    if !builtin && let Some(p) = p {
                        self.borrow(&p, if mc { MUT } else { IMM });
                    }
                    self.walk(op, builtin && mc);
                } else {
                    self.consume(op);
                }
            }
            k::E_FIELD | k::E_TUPLE_FIELD => self.walk(kids[0], mc),
            k::E_INDEX => {
                let bt = self.cat(kids[0]);
                let it = self.ty(kids[1]);
                if let Some(p) = bt
                    && !(matches!(self.c.kind(p.ty()), tk::ARRAY | tk::SLICE) && self.c.kind(it) == tk::UINT)
                {
                    self.borrow(&p, if mc { MUT } else { IMM });
                }
                self.walk(kids[0], mc);
                self.consume(kids[1]);
            }
            k::E_CALL => self.call(&kids),
            k::E_METHOD => {
                self.consume(kids[0]);
                for &a in &kids[2..] {
                    self.consume(a);
                }
            }
            k::E_BINARY => {
                let op = b.fl(n) & k::F_OP_MASK;
                if (k::B_EQ..=k::B_GE).contains(&op) {
                    self.borrow_expr(kids[0], IMM);
                    self.borrow_expr(kids[1], IMM);
                } else {
                    self.consume(kids[0]);
                    self.consume(kids[1]);
                }
            }
            k::E_ASSIGN | k::E_ASSIGN_OP => {
                self.mutate_expr(kids[0]);
                self.consume(kids[1]);
            }
            k::E_REF => self.borrow_expr(kids[0], if b.fl(n) & k::F_REF_MUT != 0 { MUT } else { IMM }),
            // `x.use` (rustc's `consume_clone_or_copy`): a `Copy` operand is a copy, a `UseCloned` one is cloned from a
            // shared borrow (a plain closure captures it by reference, rustc #157141), anything else is moved.
            k::E_USE => {
                let t = self.ty(kids[0]);
                if !self.c.is_copy(self.bi, t) && self.c.is_use_cloned(self.bi, t) {
                    self.borrow_expr(kids[0], IMM)
                } else {
                    self.consume(kids[0])
                }
            }
            k::E_CAST => {
                let from_ty = self.ty(kids[0]);
                let to_ty = self.ty(n);
                if self.c.kind(from_ty) == tk::REF_MUT
                    && matches!(self.c.kind(to_ty), tk::PTR_MUT | tk::PTR_CONST | tk::REF | tk::REF_MUT)
                {
                    let kind = if matches!(self.c.kind(to_ty), tk::PTR_MUT | tk::REF_MUT) { MUT } else { IMM };
                    if let Some(p) = self.cat(kids[0])
                        && let Some(dp) = self.deref_place(&p)
                    {
                        self.borrow(&dp, kind);
                    }
                    self.walk(kids[0], kind == MUT);
                } else {
                    self.consume(kids[0]);
                }
            }
            k::E_TRY | k::E_AWAIT | k::E_REPEAT => self.consume(kids[0]),
            k::E_TUPLE | k::E_ARRAY | k::E_RANGE => {
                for c in kids {
                    self.consume(c);
                }
            }
            k::E_FORMAT_ARGS => {
                for c in kids {
                    self.borrow_expr(c, IMM);
                }
            }
            // An `async` / `gen` block captures like a closure.
            k::E_BLOCK if crate::coroutine::is_closure_like(b, n) => self.nested_closure(n),
            k::E_BLOCK => self.block(n),
            k::E_LOOP => self.consume(*kids.last().unwrap()),
            k::E_WHILE | k::E_IF => {
                for c in kids {
                    if b.kind[c as usize] != k::LIFETIME {
                        self.consume(c);
                    }
                }
            }
            k::E_FOR => {
                let rest: Vec<u32> = kids.into_iter().filter(|&c| b.kind[c as usize] != k::LIFETIME).collect();
                if rest.len() == 3 {
                    self.consume(rest[1]);
                    self.consume(rest[2]);
                }
            }
            k::E_LET => {
                let (pat, init) = (kids[0], kids[1]);
                let pl = self.cat(init);
                if let Some(p) = &pl {
                    self.borrow(p, IMM);
                }
                self.walk(init, false);
                self.walk_pat(pl, pat);
            }
            k::E_MATCH => self.match_(&kids),
            k::E_CLOSURE => self.nested_closure(n),
            k::E_RETURN | k::E_BREAK | k::E_YIELD | k::E_BECOME | k::E_YEET => {
                for c in kids {
                    if b.kind[c as usize] != k::LIFETIME {
                        self.consume(c);
                    }
                }
            }
            k::E_STRUCT => self.struct_expr(n, &kids),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    /// Regression for `fancy_regex::{impl#20}::get` (`Wave 52O`):
    /// shorthand `E_FIELD_INIT` (`Match { text }`) coerced via deref (`&&str -> &str` and `&String -> &str`) inside a
    /// closure must read the local binding `d`'s pre-adjustment type in `local_place` so `walk_adjust` peels all
    /// `Adj::Deref` steps cleanly and records the capture of `text`.
    #[test]
    fn shorthand_field_init_deref_coerced_closure_captures_local() {
        let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
        let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
        let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
        let path = std::env::temp_dir().join(format!("concorde_capture_shorthand_{}.rs", std::process::id()));
        let src = r#"extern crate alloc;
use alloc::string::String;

pub struct Match<'t> {
    pub text: &'t str,
}

pub fn from_ref_ref<'t>(text: &'t &'t str) -> Match<'t> {
    let f = || Match { text };
    f()
}

pub fn from_ref_string<'t>(text: &'t String) -> Match<'t> {
    let f = || Match { text };
    f()
}
"#;
        std::fs::write(&path, src).expect("write temp crate");
        let mut opts = concorde_front::Options::new(library);
        opts.lazy = true;
        opts.bodies = true;
        opts.lazy_std_bodies = true;
        opts.user = Some(concorde_load::UserCrate {
            name: "capture_shorthand_test".into(),
            root: path.clone(),
            edition: 2021,
            debug: true,
            features: vec![],
            cfgs: vec![],
        });
        let mut world = concorde_front::run(&opts, std::time::Instant::now())
            .expect("front")
            .into_world()
            .expect("world");
        let want = vec![
            "capture_shorthand_test::from_ref_ref".to_string(),
            "capture_shorthand_test::from_ref_string".to_string(),
        ];
        let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
        let _ = std::fs::remove_file(&path);
        drop(world);

        let lang = crate::cx::Lang::new(&prep.facts);
        let body_refs: Vec<&crate::ast::Body> = prep.bodies.iter().collect();
        let mut chk = crate::cx::Chk::new(
            &prep.facts,
            &prep.sworld,
            concorde_ty::solve_cpu::Solver::new(&prep.sworld, prep.tcx),
            &lang,
            body_refs,
        );
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts.len(), 2);
        for (i, (v, tb)) in verdicts.iter().zip(typed.iter()).enumerate() {
            assert_eq!(v, &crate::exec::Verdict::Clean, "body {} must be Clean: {v:?}", prep.body_paths[i]);
            assert_eq!(tb.closures.len(), 1, "body {} must have 1 closure", prep.body_paths[i]);
            assert_eq!(
                tb.closures[0].caps.len(),
                1,
                "body {} closure must capture `text` (got {:?})",
                prep.body_paths[i],
                tb.closures[0].caps
            );
        }
    }

    /// Regression for `#1764`/`#1765` (`rustc_middle::ty::remap_generic_params_to_declaration_params` ICE):
    /// destructuring a captured upvar via a type alias (`let Alias { a, b } = upvar`), `Self { a, b }`,
    /// `Self(a, b)`, or type-relative variant alias (`Alias::Var { a }`) inside a closure must record the
    /// upvar captures in `ClosureInfo::caps` by consulting `Chk::callee` in `Vis::pat_def`.
    #[test]
    fn closure_destructuring_upvar_via_type_alias_self_and_rel_variant_captures_upvar() {
        let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
        let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
        let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
        let path = std::env::temp_dir().join(format!("concorde_capture_pat_alias_{}.rs", std::process::id()));
        let src = r#"#[derive(Copy, Clone)]
pub struct GenericKey<T> {
    pub def_id: u32,
    pub args: T,
}
pub type OpaqueTypeKey = GenericKey<u64>;

pub enum InnerEnum<T> {
    Var { x: T, y: u32 },
}
pub type EnumAlias = InnerEnum<u64>;

#[derive(Copy, Clone)]
pub struct TuplePair(pub u32, pub u64);

impl GenericKey<u64> {
    pub fn destruct_self_struct(self) -> u64 {
        let f = || {
            let Self { def_id, args } = self;
            def_id as u64 + args
        };
        f()
    }
}

impl TuplePair {
    pub fn destruct_self_tuple(self) -> u64 {
        let f = || {
            let Self(a, b) = self;
            a as u64 + b
        };
        f()
    }
}

pub fn destruct_type_alias(opaque_type_key: OpaqueTypeKey) -> u64 {
    let f = || {
        let OpaqueTypeKey { def_id, args } = opaque_type_key;
        def_id as u64 + args
    };
    f()
}

pub fn destruct_rel_variant_alias(e: EnumAlias) -> u64 {
    let f = || {
        let EnumAlias::Var { x, y } = e;
        x + y as u64
    };
    f()
}
"#;
        std::fs::write(&path, src).expect("write temp crate");
        let mut opts = concorde_front::Options::new(library);
        opts.lazy = true;
        opts.bodies = true;
        opts.lazy_std_bodies = true;
        opts.user = Some(concorde_load::UserCrate {
            name: "capture_pat_alias_test".into(),
            root: path.clone(),
            edition: 2021,
            debug: true,
            features: vec![],
            cfgs: vec![],
        });
        let mut world = concorde_front::run(&opts, std::time::Instant::now())
            .expect("front")
            .into_world()
            .expect("world");
        let want = vec![
            "capture_pat_alias_test::destruct_type_alias".to_string(),
            "capture_pat_alias_test::destruct_rel_variant_alias".to_string(),
            "capture_pat_alias_test::{impl#0}::destruct_self_struct".to_string(),
            "capture_pat_alias_test::{impl#1}::destruct_self_tuple".to_string(),
        ];
        let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
        let _ = std::fs::remove_file(&path);
        drop(world);

        let lang = crate::cx::Lang::new(&prep.facts);
        let body_refs: Vec<&crate::ast::Body> = prep.bodies.iter().collect();
        let mut chk = crate::cx::Chk::new(
            &prep.facts,
            &prep.sworld,
            concorde_ty::solve_cpu::Solver::new(&prep.sworld, prep.tcx),
            &lang,
            body_refs,
        );
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts.len(), 4, "expected 4 bodies, got {:?}", prep.body_paths);
        for (i, (v, tb)) in verdicts.iter().zip(typed.iter()).enumerate() {
            assert_eq!(v, &crate::exec::Verdict::Clean, "body {} must be Clean: {v:?}", prep.body_paths[i]);
            assert_eq!(tb.closures.len(), 1, "body {} must have 1 closure", prep.body_paths[i]);
            assert!(
                !tb.closures[0].caps.is_empty(),
                "body {} closure MUST capture its destructured upvar (got empty caps!)",
                prep.body_paths[i]
            );
        }
    }
}
