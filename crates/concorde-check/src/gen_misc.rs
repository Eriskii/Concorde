//! Generation for paths, struct literals, `for` loops.

use crate::ast::{NONE, k};
use crate::cx::{Callee, Chk, Pending, pk};
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

impl Chk<'_> {
    /// Explicit generic arguments on the segments of path `n`, last segment first that has any.
    fn path_args(&mut self, bi: usize, n: u32, skip_last: bool) -> Vec<Option<u32>> {
        let b = self.bodies[bi];
        let segs: Vec<u32> = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect();
        for &s in segs.iter().rev().skip(skip_last as usize) {
            if b.fl(s) & k::F_ANGLE != 0 {
                return self.seg_args(bi, s).unwrap_or_default();
            }
        }
        vec![]
    }

    /// A const argument written as an expression of this body (`function_with_bytes::<{ &[0x41, 0x41] }>()`: an
    /// anonymous const `[UNEVAL, owner, 0, 2 | node << 2]`) for parameter `j` of fn `d` is a coercion site to the
    /// parameter's type, as rustc types an anonymous const by its parameter: the literals are `u8`, the array a slice.
    fn anon_const_arg_expects(&mut self, bi: usize, d: u32, j: usize, a: u32) {
        use concorde_ty::consts::{CONST_TAG, ck};
        if a & CONST_TAG == 0 {
            return;
        }
        let owner = self.bi[bi].def;
        let node = match *self.s.tcx.list(a & !CONST_TAG) {
            [ck::UNEVAL, o, 0, w] if o == owner && w & 3 == 2 => w >> 2,
            _ => return,
        };
        let pd = self
            .f
            .param_defs
            .get(&d)
            .and_then(|v| v.iter().copied().find(|&p| self.f.param_index.get(&p) == Some(&(j as u32))));
        let Some(pt) = pd.and_then(|p| self.f.const_param_ty.get(&p).copied()) else { return };
        // Only a parameter type without parameters of its own (`&'static [u8]`, `&'static str`, `u8`).
        if pt == 0 || self.s.tcx.flags(pt) & concorde_ty::consts::tf::HAS_PARAM != 0 {
            return;
        }
        let b = self.bodies[bi];
        if node as usize >= b.len() {
            return;
        }
        let et = self.ty[self.g(bi, node) as usize];
        self.coerce_site(bi, node, et, pt);
    }

    /// The ADT def of a ctor def (struct or variant).
    pub fn adt_of(&self, d: u32) -> u32 {
        if self.w.kind(d) == dk::VARIANT { self.w.parent(d) } else { d }
    }

    pub fn gen_path(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let t = self.ty[g as usize];
        let (r, rest) = (b.res[n as usize], b.rest[n as usize] & 0xFF);
        if b.fl(n) & k::F_QSELF != 0 {
            return self.gen_qself_path(bi, n);
        }
        match res::class(r) {
            res::LOCAL => {
                let l = res::payload(r);
                let lg = self.g(bi, l);
                let lt = self.ty[lg as usize];
                self.unify(t, lt);
            }
            res::DEF if rest == 0 => {
                let d = res::payload(r);
                match self.w.kind(d) {
                    dk::FN | dk::ASSOC_FN => {
                        let mut args = self.fresh_args(d);
                        // A delegated fn's call of its callee: the arguments the delegation fixes (`prep/deleg.rs`).
                        if b.fl(n) & crate::prep::deleg_body::F_DELEG_CALLEE != 0
                            && let Some(x) = self.f.deleg.get(&self.bi[bi].def)
                        {
                            for (i, &a) in x.args.iter().enumerate() {
                                match args.get(i).copied() {
                                    Some(_) if a == concorde_ty::consts::UNSET => {}
                                    Some(_) if a & concorde_ty::consts::CONST_TAG != 0 => args[i] = a,
                                    Some(v) => self.unify(v, a),
                                    None => {}
                                }
                            }
                        }
                        let own = self.w.gen_own[d as usize] as usize;
                        let off = args.len().saturating_sub(own);
                        let segs: Vec<u32> = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect();
                        // The fn's own arguments are the last segment's; `Trait::<A>::method` gives the trait's
                        // (after `Self`) on the segment before (they were taken for the method's: `Extend::<(K,
                        // V)>::extend_reserve(self, n)` left the trait's argument to inference, which nothing decides).
                        let mut given: Vec<(usize, Option<u32>)> = vec![];
                        if let Some(&last) = segs.last()
                            && b.fl(last) & k::F_ANGLE != 0
                        {
                            let la = self.seg_args(bi, last).unwrap_or_default();
                            given.extend(la.into_iter().enumerate().map(|(i, a)| (off + i, a)));
                        }
                        if self.w.kind(d) == dk::ASSOC_FN
                            && self.w.kind(self.w.parent(d)) == dk::TRAIT
                            && segs.len() >= 2
                            && b.fl(segs[segs.len() - 2]) & k::F_ANGLE != 0
                        {
                            let ta = self.seg_args(bi, segs[segs.len() - 2]).unwrap_or_default();
                            given.extend(
                                ta.into_iter().enumerate().filter(|&(i, _)| 1 + i < off).map(|(i, a)| (1 + i, a)),
                            );
                        }
                        for (j, a) in given {
                            if let (Some(a), Some(&v)) = (a, args.get(j)) {
                                self.unify(v, a);
                                self.anon_const_arg_expects(bi, d, j, a);
                            }
                        }
                        let l = self.s.tcx.intern_list(&args);
                        let ft = self.mk(tk::FN_DEF, d, l);
                        self.unify(t, ft);
                        self.register_preds(bi, d, &args);
                        self.callee.insert(g, Callee { def: d, args });
                    }
                    dk::CONST_PARAM => match self.f.const_param_ty.get(&d) {
                        Some(&ct) => self.unify(t, ct),
                        None => self.unsupported(bi, "const parameter type"),
                    },
                    // A trait's const named through the trait (`MinInt::ZERO`): `Self` is inferred, as for
                    // `Trait::method`. (`Self::INDEX` inside the trait is the trait's own, with its own parameters:
                    // the arm below.)
                    dk::ASSOC_CONST
                        if self.w.kind(self.w.parent(d)) == dk::TRAIT
                            && b.children(n).find(|&c| b.kind[c as usize] == k::PATH_SEG).is_none_or(|c| {
                                self.f.syms.get(b.payload[c as usize] as usize).is_none_or(|s| s != "Self")
                            }) =>
                    {
                        let last = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).last();
                        match last {
                            Some(last) => self.use_item(bi, g, d, None, last),
                            None => self.unsupported(bi, "trait const path without segments"),
                        }
                    }
                    dk::CONST | dk::STATIC | dk::ASSOC_CONST => {
                        let ct = self.w.ty_of[d as usize];
                        let ct = self.norm_aliases(bi, ct);
                        self.unify(t, ct);
                    }
                    dk::STRUCT | dk::VARIANT => {
                        let adt = self.adt_of(d);
                        let given =
                            self.path_args(bi, n, self.w.kind(d) == dk::VARIANT && self.has_angle_before_last(bi, n));
                        let args = self.complete_args_infer(adt, &given);
                        match self.f.ctor[d as usize] {
                            0 => {
                                let at = self.adt(adt, &args);
                                self.unify(t, at);
                            }
                            1 => {
                                let l = self.s.tcx.intern_list(&args);
                                let ft = self.mk(tk::FN_DEF, d, l);
                                self.unify(t, ft);
                                self.callee.insert(g, Callee { def: d, args });
                            }
                            _ => {
                                self.unsupported(bi, &format!("named struct as a value: {}", self.f.paths[d as usize]))
                            }
                        }
                    }
                    k_ => self
                        .unsupported(bi, &format!("path to this kind of def: kind {k_} {}", self.f.paths[d as usize])),
                }
            }
            res::DEF | res::PRIM | res::SELF_TY_ALIAS | res::SELF_TY_PARAM | res::SELF_CTOR => {
                self.push(Pending {
                    kind: pk::PATHREL,
                    body: bi as u32,
                    node: g,
                    a: NONE,
                    b: NONE,
                    c: NONE,
                    seen: 0,
                    alive: true,
                });
                self.stats.created[pk::PATHREL as usize] += 1;
            }
            _ => {
                let w: Vec<String> = b
                    .children(n)
                    .filter(|&c| b.kind[c as usize] == k::PATH_SEG)
                    .map(|c| self.f.syms.get(b.payload[c as usize] as usize).cloned().unwrap_or_default())
                    .collect();
                self.unsupported(
                    bi,
                    &format!(
                        "unresolved path: {} (res {:x}, words {:x?})",
                        w.join("::"),
                        r,
                        crate::prep::locals::path_words(b, n)
                    ),
                )
            }
        }
    }

    fn has_angle_before_last(&self, bi: usize, n: u32) -> bool {
        let b = self.bodies[bi];
        let segs: Vec<u32> = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect();
        segs.len() >= 2 && b.fl(segs[segs.len() - 2]) & k::F_ANGLE != 0
    }

    /// Arguments of an ADT in an expression path: given ones, the rest fresh variables (defaults do not apply).
    pub fn complete_args_infer(&mut self, def: u32, given: &[Option<u32>]) -> Vec<u32> {
        let n = self.w.gen_total[def as usize] as usize;
        (0..n)
            .map(|i| match given.get(i).copied().flatten() {
                Some(t) => t,
                None if self.is_const_arg(def, i) => self.fresh_const(),
                None => self.fresh(),
            })
            .collect()
    }

    pub fn gen_struct(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let t = self.ty[g as usize];
        let Some(pn) = b.first_of(n, k::E_PATH) else { return self.unsupported(bi, "struct literal path") };
        let (r, rest) = (b.res[pn as usize], b.rest[pn as usize] & 0xFF);
        let (def, at) = match res::class(r) {
            res::DEF if rest == 0 && matches!(self.w.kind(res::payload(r)), dk::STRUCT | dk::VARIANT | dk::UNION) => {
                let d = res::payload(r);
                let adt = self.adt_of(d);
                let given = self.path_args(bi, pn, self.w.kind(d) == dk::VARIANT && self.has_angle_before_last(bi, pn));
                let args = self.complete_args_infer(adt, &given);
                (d, self.adt(adt, &args))
            }
            res::SELF_TY_ALIAS if rest == 0 && self.w.kind(res::payload(r)) == dk::IMPL => {
                let st = self.w.ty_of[res::payload(r) as usize];
                if self.kind(st) != tk::ADT {
                    return self.unsupported(bi, "Self struct literal");
                }
                (self.ent(st)[1], st)
            }
            // A type alias of a struct (`os_unfair_lock { .. }` with `type os_unfair_lock = os_unfair_lock_s`): the
            // aliased type, with the alias's arguments (the lowering takes the struct from the literal's type).
            res::DEF if rest == 0 && self.w.kind(res::payload(r)) == dk::TY_ALIAS => {
                let al = res::payload(r);
                let given = self.path_args(bi, pn, false);
                let args = self.complete_args_infer(al, &given);
                let at = self.s.tcx.subst(self.w.ty_of[al as usize], &args);
                let at = self.norm_aliases(bi, at);
                let at = self.shallow(at);
                if self.kind(at) != tk::ADT || self.w.kind(self.ent(at)[1]) != dk::STRUCT {
                    return self.unsupported(bi, "struct literal through an alias");
                }
                (self.ent(at)[1], at)
            }
            // `Self::Variant { .. }`, `Alias::Variant { .. }`, `T::Assoc { .. }`: recorded (`callee`) on the path,
            // where the lowering looks for the variant.
            _ => match self.rel_struct(bi, pn) {
                Some((d, at)) => {
                    let args = self.list(self.ent(at)[2]);
                    let gp = self.g(bi, pn);
                    self.callee.insert(gp, crate::cx::Callee { def: d, args });
                    (d, at)
                }
                None => return self.unsupported(bi, "struct literal path"),
            },
        };
        self.unify(t, at);
        let args = self.list(self.ent(at)[2]);
        let fields = self.f.fields.get(&def).cloned().unwrap_or_default();
        // `..base` is the last child; it may be a path itself (`S { a, ..s }`).
        let base = if b.fl(n) & k::F_HAS_BASE != 0 { b.kid_list(n).last().copied() } else { None };
        for c in b.children(n).collect::<Vec<_>>() {
            if Some(c) == base {
                let bt = self.ty[self.g(bi, c) as usize];
                self.unify(bt, at);
                continue;
            }
            match b.kind[c as usize] {
                k::E_FIELD_INIT => {
                    let fd = b.field_pos(c, &fields, |f| self.w.defs[f as usize].name).map(|i| fields[i]);
                    let Some(fd) = fd else {
                        self.unsupported(bi, "unknown or numeric field in a struct literal");
                        continue;
                    };
                    let ft = self.s.tcx.subst(self.w.ty_of[fd as usize], &args);
                    let ft = self.norm_aliases(bi, ft);
                    let gc = self.g(bi, c);
                    let vt = if b.fl(c) & k::F_FI_SHORTHAND != 0 {
                        let r = b.res[c as usize];
                        if res::class(r) == res::DEF {
                            // `S { decode_error_kind }`: a fn item, const or static typed like the path `E_PATH`
                            // (the node's type is the item's; the coercion to the field records its adjustments).
                            self.gen_path(bi, c);
                            let vt = self.ty[gc as usize];
                            self.coerce_site(bi, gc, vt, ft);
                            continue;
                        }
                        self.unify(self.ty[gc as usize], ft);
                        if res::class(r) != res::LOCAL {
                            self.unsupported(bi, "shorthand field init");
                            continue;
                        }
                        self.ty[self.g(bi, res::payload(r)) as usize]
                    } else {
                        self.unify(self.ty[gc as usize], ft);
                        let v = b.kid_list(c)[0];
                        self.ty[self.g(bi, v) as usize]
                    };
                    let site = if b.fl(c) & k::F_FI_SHORTHAND != 0 { gc } else { self.g(bi, b.kid_list(c)[0]) };
                    self.coerce_site(bi, site, vt, ft);
                }
                k::E_PATH => {}
                kd if kd != k::ATTR => {
                    let bt = self.ty[self.g(bi, c) as usize];
                    self.unify(bt, at);
                }
                _ => {}
            }
        }
    }

    pub fn gen_for(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let kids = b.kid_list(n);
        let rest: &[u32] = if b.fl(n) & k::F_LABEL != 0 { &kids[1..] } else { &kids };
        if rest.len() != 3 {
            return self.unsupported(bi, "for loop shape");
        }
        let (pat, iter) = (rest[0], rest[1]);
        let it = self.ty[self.g(bi, iter) as usize];
        let ii = self.mk_alias(self.lang.into_iter_into_iter, &[it]);
        let v1 = self.fresh();
        let item_alias = self.mk_alias(self.lang.iter_item, &[v1]);
        let v2 = self.fresh();
        for (alias, var) in [(ii, v1), (item_alias, v2)] {
            self.push_proj(bi, alias, var);
        }
        let gp = self.g(bi, pat);
        self.unify(self.pexp[gp as usize], v2);
        self.bm[gp as usize] = 0;
    }

    pub fn mk_alias(&mut self, item: u32, args: &[u32]) -> u32 {
        self.s.tcx.alias(item, args)
    }
}
