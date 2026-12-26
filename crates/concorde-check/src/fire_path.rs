//! Type-relative paths (`Vec::new`, `T::default`, `Self::CONST`, `Trait::method`, `Enum::Variant` through aliases).

use crate::ast::{NONE, k};
use crate::cx::{Callee, Chk};
use crate::fire::Fire;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{tf, tk, ty};
use concorde_ty::solve_cpu::unify::unify_args;

/// Collects `k::PATH_SEG` children of `n` into a stack buffer (spilling to `heap` only for > 8 segments).
#[inline]
fn path_segs<'a>(b: &crate::ast::Body, n: u32, stack: &'a mut [u32; 8], heap: &'a mut Vec<u32>) -> &'a [u32] {
    let mut len = 0usize;
    for c in b.children(n) {
        if b.kind[c as usize] != k::PATH_SEG {
            continue;
        }
        if len < 8 {
            stack[len] = c;
        } else {
            if len == 8 {
                heap.extend_from_slice(stack);
            }
            heap.push(c);
        }
        len += 1;
    }
    if len <= 8 { &stack[..len] } else { heap.as_slice() }
}

impl Chk<'_> {
    /// Does impl `imp`'s self type (parameters free) unify with `s` (a resolved type)?
    pub fn impl_matches(&mut self, imp: u32, s: u32) -> bool {
        let pat = self.w.ty_of[imp as usize];
        if pat == s && pat != 0 && pat != concorde_ty::consts::UNSET && self.s.tcx.flags(pat) & tf::HAS_PARAM == 0 {
            return true;
        }
        if !crate::probe::xform_head_may_match(&self.s.tcx, pat, s, 0) {
            return false;
        }
        let target = if self.s.tcx.arg_flags(s) & tf::HAS_INFER != 0 {
            self.s.tcx.canonicalize_one(s).0
        } else {
            s
        };
        let n_gen = self.w.gen_total[imp as usize] as usize;
        let st = &mut self.scratch_tmp.probe_ustate;
        st.reset(n_gen);
        unify_args(&self.s.tcx, &[pat], &[target], st, false)
    }

    /// Inherent associated item `name` of `s`: `(impl def, item def)`.
    pub fn find_inherent(&mut self, bi: usize, s: u32, name: u32, want_fn: bool) -> Option<(u32, u32)> {
        let simp = concorde_ty::solve_cpu::simp_of(&self.s.tcx, s);
        let facts = self.f;
        let recs = facts.inherent.get(&simp)?.as_slice();
        for &r in recs {
            let imp = self.w.impls[r as usize].def;
            let Some(&item) = self.w.assoc.get(&(imp, concorde_ty::solve_cpu::world::NS_VALUE | (name & 0x7FFF_FFFF)))
            else {
                continue;
            };
            if want_fn && self.w.kind(item) != dk::ASSOC_FN {
                continue;
            }
            if !self.field_visible(bi, item) {
                continue;
            }
            if self.impl_matches(imp, s) {
                return Some((imp, item));
            }
        }
        None
    }

    /// The sorted, deduped traits whose items a path or method call at global node `g` of body `bi` can name: in scope
    /// (with those of the block `use`s around `g`), plus the bounds of the owner.
    pub fn traits_for(&self, bi: usize, g: u32) -> std::borrow::Cow<'_, [u32]> {
        let base: &[u32] = &self.bi[bi].traits;
        let bt = &self.bodies[bi].block_traits;
        if bt.is_empty() {
            return std::borrow::Cow::Borrowed(base);
        }
        let n = g.wrapping_sub(self.bi[bi].base);
        let mut extra: Option<Vec<u32>> = None;
        for &[lo, hi, tr] in bt {
            if lo <= n && n < hi && base.binary_search(&tr).is_err() {
                extra.get_or_insert_with(|| base.to_vec()).push(tr);
            }
        }
        match extra {
            Some(mut v) => {
                v.sort_unstable();
                v.dedup();
                std::borrow::Cow::Owned(v)
            }
            None => std::borrow::Cow::Borrowed(base),
        }
    }

    pub fn fire_pathrel(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        self.pathrel(p.body as usize, p.node, (p.b == 1).then_some(p.a))
    }

    /// A type-relative path at global node `g` (an expression, or a pattern's associated const); `qself` is the
    /// prefix type of `<T>::name`, lowered when the path was generated.
    pub fn pathrel(&mut self, bi: usize, g: u32, qself: Option<u32>) -> Fire {
        let b = self.bodies[bi];
        let n = g - self.bi[bi].base;
        let (r, rest) = (b.res[n as usize], b.rest[n as usize] & 0xFF);
        let mut segs_buf = [0u32; 8];
        let mut segs_heap = Vec::new();
        let segs = path_segs(b, n, &mut segs_buf, &mut segs_heap);
        let last = *segs.last().unwrap();
        let name = b.payload[last as usize];
        if let Some(q) = qself {
            return self.pathrel_on(bi, g, q, name, last);
        }
        if rest > 2 {
            self.unsupported(bi, "path with several type-relative segments");
            return Fire::Done;
        }
        // The segment of the resolved prefix (its generic arguments); with two type-relative segments the first is an
        // associated type of the prefix (`Self::Int::ZERO`).
        let prefix_seg =
            if rest >= 1 && segs.len() > rest as usize { Some(segs[segs.len() - 1 - rest as usize]) } else { None };
        // Trait path: `Trait::method`.
        if res::class(r) == res::DEF && self.w.kind(res::payload(r)) == dk::TRAIT && rest == 1 {
            let tr = res::payload(r);
            let Some(&item) = self.w.assoc.get(&(tr, concorde_ty::solve_cpu::world::NS_VALUE | (name & 0x7FFF_FFFF)))
            else {
                let out_ty = self.ty[g as usize];
                self.unify(out_ty, ty::ERROR);
                let iname = self.f.syms.get((name & 0x7FFF_FFFF) as usize).map_or("", String::as_str);
                let tname = self.f.paths.get(tr as usize).map_or("trait", String::as_str);
                let msg = format!("no associated item named `{iname}` found for trait `{tname}`");
                self.user_err(bi, crate::errors::ek::NO_METHOD, g, msg);
                return Fire::Done;
            };
            self.use_item(bi, g, item, None, last);
            return Fire::Done;
        }
        // `Self(..)` / `Self` as a value in an impl of a tuple or unit struct: its constructor.
        if res::class(r) == res::SELF_CTOR && rest == 0 && self.w.kind(res::payload(r)) == dk::IMPL {
            let imp = res::payload(r);
            let iargs = self.fresh_args(imp);
            let st = self.s.tcx.subst(self.w.ty_of[imp as usize], &iargs);
            let sr = self.resolve(st);
            let sr = self.norm_now(bi, sr);
            if self.kind(sr) == tk::ADT {
                let e = self.ent(sr);
                let (d, args) = (e[1], self.list(e[2]));
                let t = self.ty[g as usize];
                match self.f.ctor.get(d as usize).copied() {
                    Some(0) => self.unify(t, sr),
                    Some(_) => {
                        let l = self.s.tcx.intern_list(&args);
                        let ft = self.mk(tk::FN_DEF, d, l);
                        self.unify(t, ft);
                        self.callee.insert(g, Callee { def: d, args });
                    }
                    None => self.unsupported(bi, "Self constructor of a non-struct"),
                }
                return Fire::Done;
            }
        }
        if rest == 0 && res::class(r) != res::SELF_CTOR {
            self.unsupported(bi, "type-relative path shape");
            return Fire::Done;
        }
        // The prefix type.
        let Some(s) = self.rel_prefix(bi, n, prefix_seg) else {
            self.unsupported(bi, "type-relative prefix");
            return Fire::Done;
        };
        let s = if rest == 2 {
            match self.assoc_ty_on(bi, s, segs[segs.len() - 2]) {
                Some((item, args)) => self.assoc_alias(bi, item, &args),
                None => {
                    self.unsupported(bi, "associated type in a type-relative path");
                    return Fire::Done;
                }
            }
        } else {
            s
        };
        self.pathrel_on(bi, g, s, name, last)
    }

    /// The type the resolved prefix of the type-relative path node `n` names (`Self`, `Alias::<A>`, `T`, a primitive):
    /// `prefix_seg` is the prefix's last segment (its generic arguments). `None` for a prefix of another kind.
    pub fn rel_prefix(&mut self, bi: usize, n: u32, prefix_seg: Option<u32>) -> Option<u32> {
        let b = self.bodies[bi];
        let r = b.res[n as usize];
        let s = match res::class(r) {
            res::PRIM => crate::lower_ty::prim_ty(res::payload(r)),
            res::SELF_TY_PARAM => ty::SELF_PARAM,
            res::SELF_TY_ALIAS if self.w.kind(res::payload(r)) == dk::IMPL => {
                let st = self.w.ty_of[res::payload(r) as usize];
                self.norm_now(bi, st)
            }
            // `Self` in a struct, enum or union definition (`[u8; Self::MAX_DIGITS]` in a field type): the type
            // itself over its own parameters.
            res::SELF_TY_ALIAS if matches!(self.w.kind(res::payload(r)), dk::STRUCT | dk::ENUM | dk::UNION) => {
                let d = res::payload(r);
                let args = self.identity_args(d);
                self.adt(d, &args)
            }
            res::DEF => {
                let d = res::payload(r);
                match self.w.kind(d) {
                    dk::FOREIGN_TY => self.mk(tk::FOREIGN, d, 0),
                    dk::STRUCT | dk::ENUM | dk::UNION | dk::TY_ALIAS => {
                        let given = match prefix_seg {
                            Some(ps) if b.fl(ps) & k::F_ANGLE != 0 => self.seg_args(bi, ps).unwrap_or_default(),
                            _ => vec![],
                        };
                        let args = self.complete_args(d, &given, true);
                        if self.w.kind(d) != dk::TY_ALIAS {
                            self.adt(d, &args)
                        } else {
                            let at = self.s.tcx.subst(self.w.ty_of[d as usize], &args);
                            // An alias of a projection normalizes to its target unless rigid/infer.
                            if self.kind(at) == tk::ALIAS_PROJ {
                                let e = self.ent(at);
                                let pargs = self.list(e[2]);
                                match self.solve_proj(bi, e[1], &pargs) {
                                    Ok(term) => {
                                        let r = self.resolve(term);
                                        if self.is_infer(r) { at } else { term }
                                    }
                                    Err(_) => self.norm_aliases(bi, at),
                                }
                            } else {
                                at
                            }
                        }
                    }
                    dk::TY_PARAM => {
                        let idx = self.f.param_index.get(&d).copied().unwrap_or(0);
                        self.mk(tk::PARAM, idx, self.w.defs[d as usize].name)
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some(s)
    }

    /// The struct or variant that the type-relative path node `pn` of a struct literal or struct pattern names, with
    /// the ADT type: a variant through `Self` or an alias (`Self::Baz { i }`, `Alias::<T>::V { x }`), or a struct an
    /// associated type normalizes to (`T::A { a, b }` with `T: Tr<A = S<u8>>`). `None` when the prefix is not known yet
    /// or names neither.
    pub fn rel_struct(&mut self, bi: usize, pn: u32) -> Option<(u32, u32)> {
        let b = self.bodies[bi];
        if b.rest[pn as usize] & 0xFF != 1 || b.fl(pn) & k::F_QSELF != 0 {
            return None;
        }
        let mut segs_buf = [0u32; 8];
        let mut segs_heap = Vec::new();
        let segs = path_segs(b, pn, &mut segs_buf, &mut segs_heap);
        let last = *segs.last()?;
        let name = b.payload[last as usize];
        let prefix_seg = (segs.len() > 1).then(|| segs[segs.len() - 2]);
        let s = self.rel_prefix(bi, pn, prefix_seg)?;
        let sr = self.resolve(s);
        let sr = self.norm_now(bi, sr);
        if self.kind(sr) == tk::ADT {
            let e = self.ent(sr);
            if let Some(vs) = self.f.variants.get(&e[1])
                && let Some(&v) = vs.iter().find(|&&v| self.w.defs[v as usize].name == name)
            {
                return Some((v, sr));
            }
        }
        if self.is_infer(sr) {
            return None;
        }
        // Field lookup needs the ADT head now: `Self::Item { value }` may project to `Record<?T>` before fields
        // constrain `?T`; deferring the entire type as an inference var would lose the struct head.
        let (item, args) = self.assoc_ty_on(bi, s, last)?;
        let at = self.solve_proj(bi, item, &args).ok()?;
        let at = self.resolve(at);
        let e = self.ent(at);
        (e[0] == tk::ADT && matches!(self.w.kind(e[1]), dk::STRUCT | dk::UNION)).then_some((e[1], at))
    }

    /// `S::name` for the type `s`: variants, inherent items, then items of traits in scope that `s` implements.
    fn pathrel_on(&mut self, bi: usize, g: u32, s: u32, name: u32, last: u32) -> Fire {
        let t = self.ty[g as usize];
        let mut sr = self.resolve(s);
        if self.kind(sr) == tk::ALIAS_PROJ {
            let n = self.norm_now(bi, sr);
            let nr = self.resolve(n);
            if !self.is_infer(nr) {
                sr = nr;
            }
        }
        // Variants through an enum alias.
        if self.kind(sr) == tk::ADT {
            let e = self.ent(sr);
            if let Some(vs) = self.f.variants.get(&e[1])
                && let Some(&v) = vs.iter().find(|&&v| self.w.defs[v as usize].name == name)
            {
                let args = self.list(e[2]);
                match self.f.ctor[v as usize] {
                    0 => self.unify(t, sr),
                    _ => {
                        let l = self.s.tcx.intern_list(&args);
                        let ft = self.mk(tk::FN_DEF, v, l);
                        self.unify(t, ft);
                    }
                }
                // (A unit variant too: the lowering finds the variant of `Self::A` here.)
                self.callee.insert(g, Callee { def: v, args });
                return Fire::Done;
            }
            // Prefix type-alias defaults may normalize even with open inference args (e.g. `<Once<?T> as Iterator>::Item = ?T`).
            if self.s.tcx.flags(sr) & tf::HAS_PROJ != 0 {
                sr = self.norm_now(bi, sr);
            }
        }
        // Inherent items first.
        if let Some((imp, item)) = self.find_inherent(bi, sr, name, false) {
            self.use_item(bi, g, item, Some((imp, sr)), last);
            return Fire::Done;
        }
        // Then traits: on a type parameter, the traits of its where-clauses (elaborated) first, as rustc's probe
        // takes them as inherent candidates (`T::from(x)` with `T: PrimInt` is `NumCast::from`, not the prelude's
        // `From::from` through `impl<T> From<T> for T`: num-bigint's `biguint_shl`); then the traits in scope.
        let param_traits = self.param_bound_traits(bi, sr);
        let key = concorde_ty::solve_cpu::world::NS_VALUE | (name & 0x7FFF_FFFF);
        let pitems: Vec<(u32, u32)> =
            param_traits.into_iter().filter_map(|tr| self.w.assoc.get(&(tr, key)).map(|&it| (tr, it))).collect();
        let mut hits = self.trait_item_hits(bi, sr, &pitems);
        if hits.is_empty() {
            let sitems: Vec<(u32, u32)> = {
                let traits = self.traits_for(bi, g);
                traits.iter().filter_map(|&tr| self.w.assoc.get(&(tr, key)).map(|&it| (tr, it))).collect()
            };
            hits = self.trait_item_hits(bi, sr, &sitems);
        }
        // On a type parameter, the items of its where-clauses' traits (supertraits included) come first: rustc's
        // probe takes them as inherent candidates (`T::from(n)` with `T: NumCast` is `NumCast::from`, not the
        // blanket `From<T> for T`).
        if matches!(self.kind(sr), tk::PARAM | tk::ALIAS_PROJ) && hits.len() > 1 {
            let env = self.bi[bi].env;
            let bound = |c: &Self, tr: u32| {
                c.s.env_list(env).iter().any(|cl| {
                    matches!(*cl, concorde_ty::solve_cpu::goal::Clause::Trait { trait_def, args }
                        if trait_def == tr && c.s.tcx.list(args).first() == Some(&sr))
                })
            };
            let (own, rest): (Vec<_>, Vec<_>) = hits.into_iter().partition(|h| bound(self, self.w.parent(h.1)));
            hits = if own.is_empty() { rest } else { own };
        }
        let picked = match hits.len() {
            0 => None,
            1 => Some(hits[0].1),
            _ => {
                // A trait the type is proven to implement wins over one it may implement (`F::Int::ONE` with `F: Float`:
                // `<F as Float>::Int: MinInt` holds, `<F as Float>::Int: Float` is only ambiguous).
                let mut th: Vec<(u32, u32)> = hits
                    .iter()
                    .filter(|h| h.0)
                    .chain(hits.iter().filter(|h| !h.0))
                    .map(|h| (self.w.parent(h.1), h.1))
                    .collect();
                // Supertrait item shadowing (`T::CONST` with `trait B: A` both declaring `CONST` is `B::CONST`).
                self.shadow_supertraits(&mut th);
                th.first().map(|h| h.1)
            }
        };
        match picked {
            Some(item) => {
                // On a type parameter, the trait's arguments are those of its where-clause (`Self::INDEX` in
                // `trait Swizzle<const N: usize>` is `<Self as Swizzle<N>>::INDEX`): the solver matches const
                // variables without binding them.
                let given = self.env_trait_args(bi, self.w.parent(item), sr);
                self.use_item_with(bi, g, item, Some((NONE, sr)), last, &given);
                Fire::Done
            }
            None if self.phase == 0 && self.is_infer(sr) => Fire::Wait,
            None => {
                let out_ty = self.ty[g as usize];
                self.unify(out_ty, ty::ERROR);
                if self.kind(sr) != tk::ERROR {
                    let names = concorde_ty::print::Printer::new(self.s.tcx.view(), self.f);
                    let iname = self.f.syms.get((name & 0x7FFF_FFFF) as usize).map_or("", String::as_str);
                    let msg = format!("no associated item named `{iname}` found for type `{}`", names.ty(sr));
                    self.user_err(bi, crate::errors::ek::NO_METHOD, g, msg);
                }
                Fire::Done
            }
        }
    }

    /// The value items `(trait, item)` that `sr` implements or may implement: `(proven, item)`.
    fn trait_item_hits(&mut self, bi: usize, sr: u32, items: &[(u32, u32)]) -> Vec<(bool, u32)> {
        let mut hits = vec![];
        for &(tr, item) in items {
            let ng = (self.w.gen_total[tr as usize] as usize).max(1);
            let mut buf = [0u32; 8];
            let mut heap = Vec::new();
            let args: &mut [u32] = if ng <= 8 {
                &mut buf[..ng]
            } else {
                heap.resize(ng, 0);
                &mut heap
            };
            args[0] = sr;
            for (j, slot) in args.iter_mut().enumerate().skip(1) {
                *slot = if self.is_const_arg(tr, j) { self.fresh_const() } else { self.fresh() };
            }
            self.use_eval = true;
            let st = self.solve_trait(bi, tr, args, false);
            self.use_eval = false;
            if matches!(st, concorde_ty::solve_cpu::Status::Ok | concorde_ty::solve_cpu::Status::Ambig) {
                hits.push((st == concorde_ty::solve_cpu::Status::Ok, item));
            }
        }
        hits
    }

    /// The traits of the where-clauses / item bounds (elaborated) of body `bi` whose self type is `sr` (a type
    /// parameter or rigid projection like `Self::Prev`), written into `out` sorted.
    pub(crate) fn param_bound_traits_into(&self, bi: usize, sr: u32, out: &mut Vec<u32>) {
        out.clear();
        if sr & concorde_ty::consts::CONST_TAG != 0 || !matches!(self.kind(sr), tk::PARAM | tk::ALIAS_PROJ) {
            return;
        }
        let env = self.bi[bi].env;
        for c in self.s.env_list(env) {
            if let concorde_ty::solve_cpu::goal::Clause::Trait { trait_def, args } = *c
                && self.s.tcx.list(args).first() == Some(&sr)
                && !out.contains(&trait_def)
            {
                out.push(trait_def);
            }
        }
        out.sort_unstable();
    }

    /// The traits of the where-clauses / item bounds (elaborated) of body `bi` whose self type is `sr`.
    pub(crate) fn param_bound_traits(&mut self, bi: usize, sr: u32) -> Vec<u32> {
        let mut out = vec![];
        self.param_bound_traits_into(bi, sr, &mut out);
        out
    }

    /// The arguments after `Self` of the one where-clause / item bound `sr: tr<..>` of the body's env, for `sr` a type
    /// parameter or rigid projection like `Self::Prev` (none when there is no such clause or several).
    fn env_trait_args(&mut self, bi: usize, tr: u32, sr: u32) -> Vec<Option<u32>> {
        if self.w.kind(tr) != dk::TRAIT
            || sr & concorde_ty::consts::CONST_TAG != 0
            || !matches!(self.kind(sr), tk::PARAM | tk::ALIAS_PROJ)
        {
            return vec![];
        }
        let env = self.bi[bi].env;
        let mut found: Option<u32> = None;
        for c in self.s.env_list(env) {
            if let concorde_ty::solve_cpu::goal::Clause::Trait { trait_def, args } = *c
                && trait_def == tr
                && self.s.tcx.list(args).first() == Some(&sr)
            {
                if found.is_some_and(|f| f != args) {
                    return vec![];
                }
                found = Some(args);
            }
        }
        let Some(l) = found else { return vec![] };
        let xs = self.s.tcx.list(l)[1..].to_vec();
        let mut out = Vec::with_capacity(xs.len());
        for (i, a) in xs.into_iter().enumerate() {
            // The env's `Self: Trait<..>` of the trait itself writes a const parameter as the type parameter of its
            // index: the checker's form is the const parameter.
            let a = if self.is_const_arg(tr, i + 1) && a & concorde_ty::consts::CONST_TAG == 0 {
                if self.kind(a) != tk::PARAM {
                    out.push(None);
                    continue;
                }
                let idx = self.ent(a)[1];
                let name = self
                    .f
                    .param_defs
                    .get(&tr)
                    .into_iter()
                    .flatten()
                    .copied()
                    .find(|&d| self.w.kind(d) == dk::CONST_PARAM && self.f.param_index.get(&d) == Some(&idx))
                    .map_or(0, |d| self.w.defs[d as usize].name);
                let c = self.s.tcx.intern_list(&[concorde_ty::consts::ck::PARAM, idx, name, 0]);
                concorde_ty::consts::CONST_TAG | c
            } else {
                a
            };
            out.push(Some(a));
        }
        out
    }

    /// Types path node `g` as the item `item` (fn or const) with `Self`/impl bound to `sr`.
    pub fn use_item(&mut self, bi: usize, g: u32, item: u32, owner: Option<(u32, u32)>, last_seg: u32) {
        self.use_item_with(bi, g, item, owner, last_seg, &[])
    }

    /// As `use_item`; `trait_given` are explicit arguments of the trait (after `Self`) of a trait item.
    pub fn use_item_with(
        &mut self,
        bi: usize,
        g: u32,
        item: u32,
        owner: Option<(u32, u32)>,
        last_seg: u32,
        trait_given: &[Option<u32>],
    ) {
        let t = self.ty[g as usize];
        let mut args = self.fresh_args(item);
        let parent = self.w.parent(item);
        if let Some((imp, sr)) = owner {
            if self.w.kind(parent) == dk::IMPL {
                let ng = self.w.gen_total[imp as usize] as usize;
                let it = self.w.ty_of[imp as usize];
                let st = self.s.tcx.subst(it, &args[..ng]);
                // Normalize open alias projections into fresh inference vars + projection obligations before
                // unifying, so occurs-check never rejects `?T = <Wrap<?T> as Trait>::Item` that reduces to `?T`.
                let st = self.norm_open_aliases(bi, st);
                self.unify(st, sr);
            } else if self.w.kind(parent) == dk::TRAIT {
                self.unify(args[0], sr);
                for (i, a) in trait_given.iter().enumerate() {
                    if let (Some(a), Some(&v)) = (a, args.get(1 + i)) {
                        self.unify(v, *a);
                    }
                }
            }
        }
        let b = self.bodies[bi];
        if b.fl(last_seg) & k::F_ANGLE != 0 {
            let given = self.seg_args(bi, last_seg).unwrap_or_default();
            let own = self.w.gen_own[item as usize] as usize;
            let off = args.len().saturating_sub(own);
            for (i, a) in given.into_iter().enumerate() {
                match (a, args.get(off + i).copied()) {
                    (Some(a), Some(_)) if a & concorde_ty::consts::CONST_TAG != 0 => args[off + i] = a,
                    (Some(a), Some(v)) => self.unify(v, a),
                    _ => {}
                }
            }
        }
        if self.w.kind(item) == dk::ASSOC_FN {
            let l = self.s.tcx.intern_list(&args);
            let ft = self.mk(tk::FN_DEF, item, l);
            self.unify(t, ft);
        } else {
            let ct = self.s.tcx.subst(self.w.ty_of[item as usize], &args);
            let ct = self.norm_aliases(bi, ct);
            self.unify(t, ct);
        }
        self.register_preds(bi, item, &args);
        self.callee.insert(g, Callee { def: item, args });
    }
}
