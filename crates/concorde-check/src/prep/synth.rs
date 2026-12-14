//! Arguments of the form `impl Trait` (CPU post-pass over the collected tables; the header kernels lower such a type
//! to an `ERROR(impl-trait)` leaf and its bounds with an error `Self`): each occurrence becomes a synthetic type
//! parameter after the explicit ones, the leaf in the signature is replaced by that parameter, and the bounds are
//! added as predicate rows (`P: Trait<Args>`, `<P as Trait>::Item = T`, `<P as FnOnce<(A,)>>::Output = R`).

use crate::ast::NONE;
use crate::facts::Facts;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{NS_TYPE, dk, res};
use concorde_syntax::ast as k;
use concorde_ty::consts::{err, fnh, pk as ppk, tk, ty};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::world::Pred;
use concorde_ty::solve_cpu::{Tcx, World};

/// The outermost `TY_IMPL` nodes strictly inside `n`, in pre-order (one pass over the subtree's node range).
pub(super) fn impl_nodes(d: &Dump<'_>, n: u32, out: &mut Vec<u32>) {
    let (head, size) = (d.c.parsed.ast.head.as_slice(), d.c.parsed.ast.size.as_slice());
    let (mut i, end) = (n + 1, n + size[n as usize]);
    while i < end {
        if k::kind_of(head[i as usize]) == k::TY_IMPL {
            out.push(i);
            i += size[i as usize].max(1);
        } else {
            i += 1;
        }
    }
}

/// Header path table of the resolver, sorted by node: the `Res` of path node `n`.
pub(super) struct PathRes<'a> {
    pub(super) nodes: &'a [u32],
    pub(super) res: &'a [u32],
}

impl PathRes<'_> {
    pub(super) fn get(&self, n: u32) -> Option<u32> {
        let i = self.nodes.partition_point(|&x| x < n);
        (self.nodes.get(i) == Some(&n)).then(|| self.res[i])
    }
}

/// Replaces the `ERROR(impl-trait)` leaves of `t` in occurrence order by `repl` (no memoization: equal leaves differ).
pub(super) fn replace_in_order(tcx: &mut Tcx, t: u32, leaf: u32, repl: &[u32], next: &mut usize) -> u32 {
    let _ = leaf;
    if tcx.kind(t) == tk::ERROR && tcx.ent(t)[1] == err::IMPL_TRAIT {
        let r = repl.get(*next).copied().unwrap_or(t);
        *next += 1;
        return r;
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    if kids.is_empty() || tcx.ent(t)[3] & concorde_ty::consts::tf::HAS_ERROR == 0 {
        return t;
    }
    let new: Vec<u32> = kids
        .iter()
        .map(|&c| if c & concorde_ty::consts::CONST_TAG != 0 { c } else { replace_in_order(tcx, c, leaf, repl, next) })
        .collect();
    tcx.rebuild(t, &new)
}

/// The associated type `name` of `tr` or of one of its supertraits, with the args of the trait that owns it.
fn assoc_item(w: &World, tcx: &mut Tcx, tr: u32, targs: &[u32], name: u32) -> Option<(u32, Vec<u32>)> {
    if let Some(&i) = w.assoc.get(&(tr, NS_TYPE | (name & 0x7FFF_FFFF))) {
        return Some((i, targs.to_vec()));
    }
    for pr in w.preds_of(tr) {
        if pr.kind == ppk::TRAIT && pr.tags & ppk::TAG_SUPER != 0 && pr.a != 0 {
            let sargs: Vec<u32> = tcx.list(pr.a).to_vec().into_iter().map(|e| tcx.subst(e, targs)).collect();
            if let Some(x) = assoc_item(w, tcx, pr.b, &sargs, name) {
                return Some(x);
            }
        }
    }
    None
}

/// How deep associated-type bounds nest (`I: Iterator<Item: IntoIterator<IntoIter: Clone>>` is 2).
const MAX_ASSOC_BOUND_DEPTH: u32 = 4;

/// Synthetic parameters of one fn's argument-position `impl Trait`s, nested ones included (a bound on the walk).
const MAX_NESTED_IMPLS: usize = 64;

/// Minimal AST + lowered-output view needed by `bound_rows` / `assoc_bound_rows` (implemented for `Dump` and unit tests).
trait AstDump {
    fn kind(&self, n: u32) -> u16;
    fn flags(&self, n: u32) -> u32;
    fn payload(&self, n: u32) -> u32;
    fn children(&self, n: u32) -> Vec<u32>;
    fn out_of(&self, n: u32) -> Option<u32>;
}

impl AstDump for Dump<'_> {
    fn kind(&self, n: u32) -> u16 {
        Dump::kind(self, n)
    }
    fn flags(&self, n: u32) -> u32 {
        Dump::flags(self, n)
    }
    fn payload(&self, n: u32) -> u32 {
        Dump::payload(self, n)
    }
    fn children(&self, n: u32) -> Vec<u32> {
        Dump::children(self, n)
    }
    fn out_of(&self, n: u32) -> Option<u32> {
        Dump::out_of(self, n)
    }
}

/// Whether an `ASSOC_BINDING` carries non-lifetime GAT arguments (lifetimes are erased, so lifetime-only GAT args
/// like `Trigger<'t> = ...` or `Searcher<'a>: Clone` behave like plain projections).
fn has_non_lifetime_args(dump: &impl AstDump, ab: u32) -> bool {
    if dump.flags(ab) & k::F_HAS_ARGS == 0 {
        return false;
    }
    let ga = dump.children(ab).into_iter().find(|&c| dump.kind(c) == k::GENERIC_ARGS);
    ga.is_some_and(|g| dump.children(g).into_iter().any(|c| dump.kind(c) != k::LIFETIME))
}

/// The trait-ref list of the bound `b` (`[Self, args..]`) with `self_ty` for `Self`, and for the defaults that are
/// `Self` (`Rhs = Self`): the header lowering gives a bound without a self type of its own (in `impl Trait`, in an
/// associated-type bound) the error type there.
fn bound_args(dump: &impl AstDump, tcx: &Tcx, b: u32, tref: u32, self_ty: u32) -> Vec<u32> {
    let mut args = tcx.list(tref).to_vec();
    args[0] = self_ty;
    let explicit = dump.children(b).into_iter().rev().find(|&c| dump.kind(c) == k::PATH_SEG).map_or(0, |seg| {
        dump.children(seg)
            .into_iter()
            .filter(|&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(c)) || dump.kind(c) == k::CONST_ARG)
            .count()
    });
    for a in args.iter_mut().skip(1 + explicit) {
        if *a == ty::ERROR {
            *a = self_ty;
        }
    }
    args
}

/// Predicate rows of the bounds that are children of `holder` (an `impl Trait` node, or an associated-type bound
/// `Name: Bounds`) for the type `self_ty`, with `tags`; the associated-type bounds inside them recursively.
#[allow(clippy::too_many_arguments)]
pub(super) fn bound_rows(
    dump: &Dump<'_>,
    paths: &PathRes<'_>,
    w: &World,
    tcx: &mut Tcx,
    holder: u32,
    self_ty: u32,
    fn_once_output: u32,
    tags: u32,
    depth: u32,
) -> Vec<Pred> {
    bound_rows_in(dump, paths, w, tcx, holder, self_ty, fn_once_output, tags, depth)
}

#[allow(clippy::too_many_arguments)]
fn bound_rows_in(
    dump: &impl AstDump,
    paths: &PathRes<'_>,
    w: &World,
    tcx: &mut Tcx,
    holder: u32,
    self_ty: u32,
    fn_once_output: u32,
    tags: u32,
    depth: u32,
) -> Vec<Pred> {
    let mut rows: Vec<Pred> = vec![];
    for b in dump.children(holder) {
        if dump.kind(b) != k::TRAIT_BOUND || dump.flags(b) & k::F_MAYBE != 0 {
            continue;
        }
        let (Some(tref), Some(rs)) = (dump.out_of(b), paths.get(b)) else { continue };
        if tref == 0 || res::class(rs) != res::DEF || w.kind(res::payload(rs)) != dk::TRAIT {
            continue;
        }
        let tr = res::payload(rs);
        let args = bound_args(dump, tcx, b, tref, self_ty);
        let la = tcx.intern_list(&args);
        rows.push(Pred { kind: ppk::TRAIT, tags, neg: false, a: la, b: tr });
        let Some(seg) = dump.children(b).into_iter().rev().find(|&c| dump.kind(c) == k::PATH_SEG) else { continue };
        if dump.flags(seg) & k::F_PAREN_ARGS != 0 && fn_once_output != u32::MAX {
            let ret = (dump.flags(seg) & k::F_HAS_RET != 0)
                .then(|| dump.children(seg).into_iter().last().and_then(|c| dump.out_of(c)))
                .flatten()
                .unwrap_or(ty::UNIT);
            // `AsyncFn*(A) -> R` binds `AsyncFnOnce::Output`.
            use concorde_ty::solve_cpu::consts::lk;
            let out = match w.lk(tr) {
                lk::ASYNC_FN | lk::ASYNC_FN_MUT | lk::ASYNC_FN_ONCE => {
                    w.lang_def[lk::ASYNC_FN_ONCE_OUTPUT as usize - 1]
                }
                _ => fn_once_output,
            };
            let al = tcx.alias(out, &args);
            rows.push(Pred { kind: ppk::PROJ, tags, neg: false, a: al, b: ret });
        } else if dump.flags(seg) & k::F_ANGLE != 0 {
            for ab in dump.children(seg).into_iter().filter(|&c| dump.kind(c) == k::ASSOC_BINDING) {
                if dump.flags(ab) & k::F_ASSOC_BOUND != 0 || has_non_lifetime_args(dump, ab) {
                    continue;
                }
                let Some(term) = dump.children(ab).into_iter().last().and_then(|c| dump.out_of(c)) else { continue };
                if let Some((item, iargs)) = assoc_item(w, tcx, tr, &args, dump.payload(ab)) {
                    let al = tcx.alias(item, &iargs);
                    rows.push(Pred { kind: ppk::PROJ, tags, neg: false, a: al, b: term });
                }
            }
            assoc_bound_rows(dump, paths, w, tcx, seg, tr, &args, fn_once_output, tags, depth, &mut rows);
        }
    }
    rows
}

/// Rows of the associated-type bounds among the arguments of the path segment `seg` of a bound on trait `tr` with the
/// trait-ref list `args`: `Searcher<'a>: Clone` in `P: Pattern<Searcher<'a>: Clone>` is `<P as Pattern>::Searcher:
/// Clone` (lifetimes are erased, so a GAT with lifetime arguments only is the plain projection; one with type arguments
/// is skipped).
#[allow(clippy::too_many_arguments)]
fn assoc_bound_rows(
    dump: &impl AstDump,
    paths: &PathRes<'_>,
    w: &World,
    tcx: &mut Tcx,
    seg: u32,
    tr: u32,
    args: &[u32],
    fn_once_output: u32,
    tags: u32,
    depth: u32,
    rows: &mut Vec<Pred>,
) {
    if depth >= MAX_ASSOC_BOUND_DEPTH {
        return;
    }
    for ab in dump.children(seg).into_iter().filter(|&c| dump.kind(c) == k::ASSOC_BINDING) {
        if dump.flags(ab) & k::F_ASSOC_BOUND == 0 || has_non_lifetime_args(dump, ab) {
            continue;
        }
        let Some((item, iargs)) = assoc_item(w, tcx, tr, args, dump.payload(ab)) else { continue };
        let alias = tcx.alias(item, &iargs);
        rows.extend(bound_rows_in(dump, paths, w, tcx, ab, alias, fn_once_output, tags, depth + 1));
    }
}

/// A stand-in def for an opaque type (like the checker's closure defs: kind 0, no node), appended to every per-def table.
pub(super) fn new_opaque_def(f: &mut Facts, w: &mut World, parent: u32, k: usize, node: u32, rows: Vec<Pred>) -> u32 {
    new_opaque_def_named(f, w, parent, parent, k, node, rows)
}

/// `new_opaque_def` with its path under `path_parent` (a type alias `impl Trait`'s is the alias's, as rustc names it,
/// while its parent def is the defining fn).
pub(super) fn new_opaque_def_named(
    f: &mut Facts,
    w: &mut World,
    parent: u32,
    path_parent: u32,
    k: usize,
    node: u32,
    rows: Vec<Pred>,
) -> u32 {
    use concorde_ty::solve_cpu::world::DefInfo;
    let id = w.defs.len() as u32;
    w.defs.push(DefInfo { kind: 0, parent, name: NONE, node });
    w.gen_total.push(w.gen_total[parent as usize]);
    w.gen_own.push(0);
    w.ty_of.push(0);
    w.lang.push(0);
    w.dflags.push(0);
    w.pred_first.push(w.preds.len() as u32);
    w.pred_count.push(rows.len() as u32);
    w.preds.extend(rows);
    f.paths.push_child(path_parent, &format!("{{opaque#{k}}}"));
    f.gen_total.push(w.gen_total[parent as usize]);
    f.parents.push(parent);
    f.names.push(NONE);
    f.module_of.push(f.module_of[parent as usize]);
    f.krate.push(f.krate[parent as usize]);
    f.ctor.push(0);
    f.has_self.push(false);
    id
}

/// Identity arguments of the fn `d` (its parents' parameters first); synthetic ones are `PARAM(idx, impl_sym)`.
pub fn identity(f: &Facts, w: &World, tcx: &mut Tcx, d: u32, impl_sym: u32) -> Vec<u32> {
    let n = w.gen_total[d as usize] as usize;
    let mut v: Vec<u32> = (0..n as u32).map(|i| tcx.mk(tk::PARAM, i, impl_sym)).collect();
    let mut o = d;
    for _ in 0..4 {
        if o == NONE {
            break;
        }
        if w.kind(o) == dk::TRAIT && n > 0 {
            v[0] = ty::SELF_PARAM;
        }
        if let Some(own) = f.own_idents.get(&o) {
            let off = (w.gen_total[o as usize] - w.gen_own[o as usize]) as usize;
            for (j, &t) in own.iter().enumerate() {
                if off + j < n {
                    v[off + j] = t;
                }
            }
        }
        for &p in f.param_defs.get(&o).into_iter().flatten() {
            let i = f.param_index[&p] as usize;
            if i < n {
                v[i] = if f.const_params.get(&o).is_some_and(|c| c.contains(&(i as u32))) {
                    let name = w.defs[p as usize].name;
                    concorde_ty::consts::CONST_TAG
                        | tcx.intern_list(&[concorde_ty::consts::ck::PARAM, i as u32, name, 0])
                } else {
                    tcx.mk(tk::PARAM, i as u32, w.defs[p as usize].name)
                };
            }
        }
        o = w.generics_parent(o);
    }
    v
}

/// A fn with `impl Trait` in its signature: `(def, outermost TY_IMPL nodes of the parameters, of the return type)`.
pub type Site = (u32, Vec<u32>, Vec<u32>);

/// The fns whose signature has `impl Trait` (a scan of the arena only, so it can run before the tables exist).
pub fn impl_trait_sites(dump: &Dump<'_>) -> Vec<Site> {
    let size = dump.c.parsed.ast.size.as_slice();
    let mut out = vec![];
    let (mut impls, mut ret_impls) = (vec![], vec![]);
    for def in &dump.defs {
        if !matches!(def.kind, dk::FN | dk::ASSOC_FN) || def.node == NONE {
            continue;
        }
        // The `PARAMS` child and the one after it (the return type), found by skipping subtrees.
        let (mut c, end) = (def.node + 1, def.node + size[def.node as usize]);
        while c < end && dump.kind(c) != k::PARAMS {
            c += size[c as usize].max(1);
        }
        if c >= end {
            continue;
        }
        let pn = c;
        impl_nodes(dump, pn, &mut impls);
        let rn = pn + size[pn as usize].max(1);
        let has_ret = dump.flags(def.node) & k::F_HAS_RET != 0 && rn < end;
        if has_ret && (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(rn)) {
            if dump.kind(rn) == k::TY_IMPL {
                ret_impls.push(rn);
            } else {
                impl_nodes(dump, rn, &mut ret_impls);
            }
        }
        if !impls.is_empty() || !ret_impls.is_empty() {
            out.push((def.id, std::mem::take(&mut impls), std::mem::take(&mut ret_impls)));
        }
    }
    out
}

/// Formats the AST tokens of a `TY_IMPL` node (`impl FnOnce(T) -> U`, `impl [const] Iterator<Item = T>`, ...)
/// in rustc's `pprust` spacing so APIT synthetic `PARAM`s print with their written bounds.
fn format_impl_tokens(toks: &[&str]) -> String {
    let mut out = String::new();
    let mut prev: Option<&str> = None;
    let mut paren_depth: usize = 0;
    let mut has_comma = [false; 16];
    for (i, &tok) in toks.iter().enumerate() {
        let next = toks.get(i + 1).copied();
        if tok == "," {
            if next == Some(">") {
                continue;
            }
            if next == Some(")") && paren_depth > 0 && has_comma[paren_depth.min(15)] {
                continue;
            }
            if paren_depth > 0 {
                has_comma[paren_depth.min(15)] = true;
            }
        }
        if let Some(p) = prev {
            let no_space_before = matches!(tok, ")" | "]" | ">" | "," | ";" | "::" | ":")
                || (matches!(tok, "(" | "<")
                    && !matches!(p, "impl" | "+" | "->" | "=" | "," | ";" | ":" | "dyn" | "mut" | "const"));
            let no_space_after = matches!(p, "(" | "[" | "<" | "::" | "&" | "?" | "*" | "~")
                || (p == "!" && !matches!(tok, "+" | ")" | "," | ">" | "]" | ";"));
            if !no_space_before && !no_space_after {
                out.push(' ');
            }
        }
        out.push_str(tok);
        prev = Some(tok);
        if tok == "(" {
            paren_depth += 1;
            if paren_depth < 16 {
                has_comma[paren_depth] = false;
            }
        } else if tok == ")" {
            paren_depth = paren_depth.saturating_sub(1);
        }
    }
    out
}

fn impl_trait_name(dump: &Dump<'_>, im: u32) -> Option<String> {
    let ast = &dump.c.parsed.ast;
    let t0 = *ast.tok_lo.as_slice().get(im as usize)? as usize;
    let t1 = *ast.tok_hi.as_slice().get(im as usize)? as usize;
    let kinds = dump.c.parsed.lex.kind.as_slice();
    if t0 >= t1 || t1 > kinds.len() {
        return None;
    }
    let mut raw = Vec::with_capacity(t1 - t0);
    for t in t0..t1 {
        if kinds[t] == 19 {
            continue;
        }
        raw.push(dump.c.parsed.tok_text(t));
    }
    if raw.is_empty() {
        return None;
    }
    let refs: Vec<&str> = raw.iter().map(String::as_str).collect();
    let s = format_impl_tokens(&refs);
    s.starts_with("impl ").then_some(s)
}

/// `sites`: `impl_trait_sites(dump)`.
pub fn synth_params(dump: &Dump<'_>, r: &Resolved, f: &mut Facts, w: &mut World, tcx: &mut Tcx, sites: &[Site]) {
    let n_paths = r.n(concorde_resolve::consts::slot::PATHS);
    let paths = PathRes { nodes: &r.pnode.as_slice()[..n_paths], res: &r.pres.as_slice()[..n_paths] };
    let leaf = ty::ERR0 + err::IMPL_TRAIT;
    let impl_sym = f.syms.len() as u32;
    f.syms.push("impl Trait".to_string());
    f.impl_sym = impl_sym;
    let mut impl_name_syms: concorde_cpu::FxMap<String, u32> = concorde_cpu::FxMap::default();
    let fn_once_output = f.lookup("core::ops::function::FnOnce::Output");
    let sizedness =
        ["core::marker::Sized", "core::marker::MetaSized", "core::marker::PointeeSized"].map(|p| f.lookup(p));
    for (d, impls, ret_impls) in sites {
        let d = *d;
        let sig = w.ty_of[d as usize];
        if (impls.is_empty() && ret_impls.is_empty()) || sig == 0 || tcx.kind(sig) != tk::FN_PTR {
            continue;
        }
        let explicit = f.param_defs.get(&d).map_or(0, |v| v.len()) as u32;
        let own_off = w.gen_total[d as usize].saturating_sub(w.gen_own[d as usize]);
        // An `impl Trait` in an associated-type binding of another (`impl IntoIterator<Item = impl Into<OsString>>`,
        // clap_lex's `insert`) is a synthetic parameter of its own, after the outer ones, that the binding names
        // (rustc's nested universal `impl Trait`). `order[j]` is the node of parameter `j`, `inner[j]` the slots of
        // the ones written in its bindings, in order.
        let mut order: Vec<u32> = impls.clone();
        let mut inner: Vec<std::ops::Range<usize>> = vec![];
        let mut q = 0;
        while q < order.len() && order.len() < MAX_NESTED_IMPLS {
            let start = order.len();
            impl_nodes(dump, order[q], &mut order);
            inner.push(start..order.len());
            q += 1;
        }
        inner.resize(order.len(), 0..0);
        if w.gen_own[d as usize] < explicit + order.len() as u32 {
            w.gen_own[d as usize] = explicit + order.len() as u32;
            w.gen_total[d as usize] = own_off + w.gen_own[d as usize];
            f.gen_total[d as usize] = w.gen_total[d as usize];
        }
        let params: Vec<u32> = order
            .iter()
            .enumerate()
            .map(|(j, &im)| {
                let sym = match impl_trait_name(dump, im) {
                    Some(name) => *impl_name_syms.entry(name).or_insert_with_key(|k| {
                        let id = f.syms.len() as u32;
                        f.syms.push(k.clone());
                        id
                    }),
                    None => impl_sym,
                };
                tcx.mk(tk::PARAM, own_off + explicit + j as u32, sym)
            })
            .collect();
        if !params.is_empty() {
            let mut own = Vec::with_capacity(explicit as usize + params.len());
            for j in 0..explicit {
                own.push(tcx.mk(tk::PARAM, own_off + j, impl_sym));
            }
            own.extend_from_slice(&params);
            f.own_idents.insert(d, own);
        }
        let mut repl: Vec<u32> = params[..impls.len()].to_vec();
        let mut rows: Vec<Pred> = vec![];
        for (j, &im) in order.iter().enumerate() {
            let mut own = bound_rows(dump, &paths, w, tcx, im, params[j], fn_once_output, ppk::TAG_PRED, 0);
            if !inner[j].is_empty() {
                let mut next = 0;
                for r in own.iter_mut().filter(|r| r.kind == ppk::PROJ) {
                    r.b = replace_in_order(tcx, r.b, leaf, &params[inner[j].clone()], &mut next);
                }
            }
            rows.extend(own);
            // The implicit sizedness bound of a type parameter (`impl Trait` is one): `Sized`, or `MetaSized` with
            // `?Sized`, none with an explicit sizedness bound (the predicate kernel's `sizedness_of_bounds`). Without
            // it, `Enumerate<impl Iterator>: Iterator` (whose impl needs `I: Sized`) did not hold, and no method of
            // the adapter was found.
            let (mut relaxed, mut explicit) = (false, false);
            for b in dump.children(im) {
                if dump.kind(b) != k::TRAIT_BOUND {
                    continue;
                }
                let Some(rs) = paths.get(b) else { continue };
                if res::class(rs) == res::DEF && sizedness.contains(&res::payload(rs)) {
                    if dump.flags(b) & k::F_MAYBE != 0 {
                        relaxed = true;
                    } else {
                        explicit = true;
                    }
                }
            }
            if !explicit {
                let tr = sizedness[relaxed as usize];
                if tr != u32::MAX {
                    let la = tcx.intern_list(&[params[j]]);
                    rows.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: la, b: tr });
                }
            }
        }
        // The def's own rows first (relocated to the end of the table, new ones appended), then the opaque defs.
        let (first, n) = (w.pred_first[d as usize] as usize, w.pred_count[d as usize] as usize);
        let old: Vec<Pred> = w.preds[first..first + n].to_vec();
        w.pred_first[d as usize] = w.preds.len() as u32;
        w.preds.extend(old);
        w.preds.extend(rows);
        w.pred_count[d as usize] = (w.preds.len() - w.pred_first[d as usize] as usize) as u32;
        if !ret_impls.is_empty() {
            // Nested return-position `impl Trait` (`-> impl Iterator<Item = (T, impl FnOnce(...) -> ...)>`,
            // addr2line's `preload_units`): expand nested `TY_IMPL`s in pre-order into sibling opaque defs and
            // substitute them into their enclosing opaque's bound/projection rows.
            let mut ret_order: Vec<u32> = ret_impls.clone();
            let mut ret_inner: Vec<std::ops::Range<usize>> = vec![];
            let mut rq = 0;
            while rq < ret_order.len() && ret_order.len() < MAX_NESTED_IMPLS {
                let start = ret_order.len();
                impl_nodes(dump, ret_order[rq], &mut ret_order);
                ret_inner.push(start..ret_order.len());
                rq += 1;
            }
            ret_inner.resize(ret_order.len(), 0..0);
            let ident = identity(f, w, tcx, d, impl_sym);
            let mut ret_ods = Vec::with_capacity(ret_order.len());
            let mut ret_opaques = Vec::with_capacity(ret_order.len());
            for (k_, &im) in ret_order.iter().enumerate() {
                // The opaque type's id is needed inside its own bounds: every def is created first, rows filled after.
                let od = new_opaque_def(f, w, d, k_, im, vec![]);
                let o = tcx.mk_list_ty(tk::ALIAS_OPAQUE, od, &ident);
                ret_ods.push(od);
                ret_opaques.push(o);
            }
            for (j, &im) in ret_order.iter().enumerate() {
                let od = ret_ods[j];
                let o = ret_opaques[j];
                let mut rows = bound_rows(dump, &paths, w, tcx, im, o, fn_once_output, ppk::TAG_PRED, 0);
                if !ret_inner[j].is_empty() {
                    let sub = &ret_opaques[ret_inner[j].clone()];
                    let mut next = 0;
                    for r in rows.iter_mut() {
                        if r.kind == ppk::PROJ {
                            r.b = replace_in_order(tcx, r.b, leaf, sub, &mut next);
                        } else if r.kind == ppk::TRAIT && r.a != 0 {
                            let list = tcx.list(r.a).to_vec();
                            if list.iter().skip(1).any(|&x| {
                                x & concorde_ty::consts::CONST_TAG == 0
                                    && tcx.ent(x)[3] & concorde_ty::consts::tf::HAS_ERROR != 0
                            }) {
                                let mut new_list = list;
                                for x in new_list.iter_mut().skip(1) {
                                    if *x & concorde_ty::consts::CONST_TAG == 0 {
                                        *x = replace_in_order(tcx, *x, leaf, sub, &mut next);
                                    }
                                }
                                r.a = tcx.intern_list(&new_list);
                            }
                        }
                    }
                }
                w.pred_first[od as usize] = w.preds.len() as u32;
                w.pred_count[od as usize] = rows.len() as u32;
                w.preds.extend(rows);
            }
            repl.extend_from_slice(&ret_opaques[..ret_impls.len()]);
        }
        let mut next = 0;
        w.ty_of[d as usize] = replace_in_order(tcx, sig, leaf, &repl, &mut next);
    }
}

/// `async fn f(..) -> T` and `gen fn f(..) -> T` return an opaque `impl Future<Output = T>` (`impl Iterator<Item =
/// T>`): its hidden type is the body's, an `async move` (`gen move`) block (`flatten_fn`, `coroutine.rs`). The header
/// lowering leaves an `async fn`'s output an error (`err::ASYNC`): `T` is its return type node's lowered type.
/// `sites`: `tail::async_sites(dump)`.
pub fn synth_async(dump: &Dump<'_>, f: &mut Facts, w: &mut World, tcx: &mut Tcx, sites: &[u32]) {
    let size = dump.c.parsed.ast.size.as_slice();
    let (fut, output) = (f.lookup("core::future::future::Future"), f.lookup("core::future::future::Future::Output"));
    let (iter, item) =
        (f.lookup("core::iter::traits::iterator::Iterator"), f.lookup("core::iter::traits::iterator::Iterator::Item"));
    let (aiter, aitem) = (
        f.lookup("core::async_iter::async_iter::AsyncIterator"),
        f.lookup("core::async_iter::async_iter::AsyncIterator::Item"),
    );
    if [fut, output, iter, item].contains(&NONE) {
        return;
    }
    let impl_sym = f.impl_sym;
    for def in sites.iter().map(|&i| &dump.defs[i as usize]) {
        let fl = dump.flags(def.node);
        let (tr, assoc) = match (fl & k::F_ASYNC != 0, fl & k::F_GEN != 0) {
            (true, false) => (fut, output),
            (false, true) => (iter, item),
            (true, true) if aiter != NONE && aitem != NONE => (aiter, aitem),
            _ => continue,
        };
        let d = def.id;
        let sig = w.ty_of[d as usize];
        if sig == 0 || tcx.kind(sig) != tk::FN_PTR {
            continue;
        }
        let mut l = tcx.list(tcx.ent(sig)[1]).to_vec();
        // An `async fn`'s (`async gen fn`'s) output is an error from the header kernel: the return type node's.
        let t = if tr != iter && l.last() == Some(&(ty::ERR0 + err::ASYNC)) {
            // The return type node follows `PARAMS` (found by skipping subtrees).
            let (mut c, end) = (def.node + 1, def.node + size[def.node as usize]);
            while c < end && dump.kind(c) != k::PARAMS {
                c += size[c as usize].max(1);
            }
            let rn = c + size.get(c as usize).copied().unwrap_or(1).max(1);
            let has_ret = fl & k::F_HAS_RET != 0 && c < end && rn < end;
            match has_ret {
                true if (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(rn)) => match dump.out_of(rn) {
                    Some(t) => t,
                    None => continue,
                },
                true => continue,
                false => ty::UNIT,
            }
        } else if tr == fut {
            continue;
        } else {
            *l.last().unwrap()
        };
        let ident = identity(f, w, tcx, d, impl_sym);
        // `impl Trait` in the output (`async fn f() -> impl Display`): the opaque types `synth_params` made for the
        // return type's `impl` nodes (defs whose parent is the fn and whose node is in the return type), in order.
        let t = if tr == fut && tcx.any_node(t, u32::MAX, &|_, x| x == ty::ERR0 + err::IMPL_TRAIT) {
            let (c, end) = (def.node + 1, def.node + size[def.node as usize]);
            let mut ods: Vec<(u32, u32)> = (dump.defs.len() as u32..w.defs.len() as u32)
                .filter(|&o| w.defs[o as usize].parent == d && (c..end).contains(&w.defs[o as usize].node))
                .map(|o| (w.defs[o as usize].node, o))
                .collect();
            ods.sort_unstable();
            let repl: Vec<u32> = ods.iter().map(|&(_, o)| tcx.mk_list_ty(tk::ALIAS_OPAQUE, o, &ident)).collect();
            let mut next = 0;
            replace_in_order(tcx, t, ty::ERR0 + err::IMPL_TRAIT, &repl, &mut next)
        } else {
            t
        };
        let od = new_opaque_def(f, w, d, 0, def.node, vec![]);
        let o = tcx.mk_list_ty(tk::ALIAS_OPAQUE, od, &ident);
        let la = tcx.intern_list(&[o]);
        let al = tcx.alias(assoc, &[o]);
        w.pred_first[od as usize] = w.preds.len() as u32;
        w.pred_count[od as usize] = 2;
        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: la, b: tr });
        w.preds.push(Pred { kind: ppk::PROJ, tags: ppk::TAG_PRED, neg: false, a: al, b: t });
        *l.last_mut().unwrap() = o;
        let nl = tcx.intern_list(&l);
        w.ty_of[d as usize] = tcx.mk(tk::FN_PTR, nl, 0);
    }
}

/// `#[rustc_splat]` inputs (`feature(splat)`): in the crates that enable the feature, a fn whose parameter (or `self`)
/// carries the attribute gets that input's index in its signature's header (`fnh::SPLAT_SHIFT`), which calls read
/// (`call_args`, lowering's `splat_args`). The header kernel leaves parameter attributes alone. `sites`:
/// `tail::input_attr_sites(dump)`.
pub fn synth_splat(dump: &Dump<'_>, f: &Facts, w: &mut World, tcx: &mut Tcx, sites: &[(u32, u32, u32)]) {
    let crates: Vec<u32> = (0..f.crate_features.len() as u32)
        .filter(|&k| f.crate_features[k as usize].iter().any(|x| x == "splat"))
        .collect();
    if crates.is_empty() {
        return;
    }
    let is_splat = |sym: u32| f.syms.get(sym as usize).is_some_and(|s| s == "rustc_splat");
    // The first splatted input of each fn (the sites are in def order, inputs ascending).
    let mut last = u32::MAX;
    for &(di, i, sym) in sites {
        let def = &dump.defs[di as usize];
        if di == last || !crates.contains(&def.krate) || !is_splat(sym) {
            continue;
        }
        last = di;
        let sig = w.ty_of[def.id as usize];
        if sig == 0 || tcx.kind(sig) != tk::FN_PTR || i + 1 > 0x3F {
            continue;
        }
        let mut l = tcx.list(tcx.ent(sig)[1]).to_vec();
        l[0] = (l[0] & !fnh::SPLAT_MASK) | ((i + 1) << fnh::SPLAT_SHIFT);
        let nl = tcx.intern_list(&l);
        w.ty_of[def.id as usize] = tcx.mk(tk::FN_PTR, nl, 0);
    }
}

/// The bounds the predicate kernel wrote rows for that hold an associated-type bound (`I: Iterator<Item:
/// IntoIterator>`; `preds.metal` skips `A_F_ASSOC_BOUND` bindings): the outermost `TRAIT_BOUND` of each such binding,
/// in a type parameter's bounds, a where clause, a trait's supertraits or an associated type's bounds. A scan of the
/// arena only, so it can run before the tables exist.
pub fn assoc_bound_sites(dump: &Dump<'_>) -> Vec<u32> {
    let a = &dump.c.parsed.ast;
    let (head, parent) = (&a.head.as_slice()[..a.n_nodes], a.parent.as_slice());
    let kind = |n: u32| k::kind_of(head[n as usize]);
    let mut out = vec![];
    for (n, &h) in head.iter().enumerate() {
        if k::kind_of(h) != k::ASSOC_BINDING || k::flags_of(h) & k::F_ASSOC_BOUND == 0 {
            continue;
        }
        // binding -> segment -> bound, and out through bindings of enclosing bounds.
        let mut b = parent[parent[n] as usize];
        for _ in 0..MAX_ASSOC_BOUND_DEPTH {
            let p = parent[b as usize];
            if p == NONE || kind(p) != k::ASSOC_BINDING {
                break;
            }
            b = parent[parent[p as usize] as usize];
        }
        if b == NONE || kind(b) != k::TRAIT_BOUND {
            continue;
        }
        let p = parent[b as usize];
        if p != NONE && matches!(kind(p), k::TYPE_PARAM | k::WHERE_TYPE | k::TRAIT | k::TYPE_ALIAS) {
            out.push(b);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Rows for the associated-type bounds of the bounds `sites` (`assoc_bound_sites`), appended to their owners' rows with
/// the tags the kernel gave the bound: `P: Pattern<Searcher<'a>: Clone>` adds `<P as Pattern>::Searcher: Clone`,
/// `I: Iterator<Item: IntoIterator<IntoIter = U>>` adds `<I as Iterator>::Item: IntoIterator` and
/// `<<I as Iterator>::Item as IntoIterator>::IntoIter == U`.
pub fn assoc_bounds(dump: &Dump<'_>, r: &Resolved, f: &Facts, w: &mut World, tcx: &mut Tcx, sites: &[u32]) {
    let n_paths = r.n(concorde_resolve::consts::slot::PATHS);
    let paths = PathRes { nodes: &r.pnode.as_slice()[..n_paths], res: &r.pres.as_slice()[..n_paths] };
    let fn_once_output = f.lookup("core::ops::function::FnOnce::Output");
    let parent = dump.c.parsed.ast.parent.as_slice();
    let mut add: Vec<(u32, Vec<Pred>)> = vec![];
    for &b in sites {
        let p = parent[b as usize];
        let (owner, mut tags) = match dump.kind(p) {
            k::TYPE_PARAM | k::WHERE_TYPE => (parent[parent[p as usize] as usize], ppk::TAG_PRED),
            k::TRAIT => (p, ppk::TAG_PRED | ppk::TAG_SUPER),
            _ => (p, ppk::TAG_BOUND),
        };
        let (Some(def), Some(tref), Some(rs)) = (dump.def_of(owner), dump.out_of(b), paths.get(b)) else { continue };
        if tref == 0 || res::class(rs) != res::DEF || w.kind(res::payload(rs)) != dk::TRAIT {
            continue;
        }
        let args = tcx.list(tref).to_vec();
        // `where Self: Bound<..>` on a trait is a supertrait clause too (as the kernel tags it).
        if dump.kind(p) == k::WHERE_TYPE && w.kind(def) == dk::TRAIT && args[0] == ty::SELF_PARAM {
            tags |= ppk::TAG_SUPER;
        }
        let Some(seg) = dump.children(b).into_iter().rev().find(|&c| dump.kind(c) == k::PATH_SEG) else { continue };
        let mut rows = vec![];
        let tr = res::payload(rs);
        assoc_bound_rows(dump, &paths, w, tcx, seg, tr, &args, fn_once_output, tags, 0, &mut rows);
        if !rows.is_empty() {
            add.push((def, rows));
        }
    }
    // Each owner's rows relocated to the end of the table once, the new ones after them.
    add.sort_by_key(|x| x.0);
    let mut i = 0;
    while i < add.len() {
        let d = add[i].0;
        let (first, n) = (w.pred_first[d as usize] as usize, w.pred_count[d as usize] as usize);
        let old: Vec<Pred> = w.preds[first..first + n].to_vec();
        w.pred_first[d as usize] = w.preds.len() as u32;
        w.preds.extend(old);
        while i < add.len() && add[i].0 == d {
            let rows = std::mem::take(&mut add[i].1);
            w.preds.extend(rows);
            i += 1;
        }
        w.pred_count[d as usize] = (w.preds.len() - w.pred_first[d as usize] as usize) as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_ty::consts::{CONST_TAG, ck, tf};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::world::DefInfo;

    #[derive(Default)]
    struct MockDump {
        kind: Vec<u16>,
        flags: Vec<u32>,
        payload: Vec<u32>,
        kids: Vec<Vec<u32>>,
        out: Vec<Option<u32>>,
    }

    impl MockDump {
        fn push(&mut self, kind: u16, flags: u32, payload: u32, out: Option<u32>) -> u32 {
            let n = self.kind.len() as u32;
            self.kind.push(kind);
            self.flags.push(flags);
            self.payload.push(payload);
            self.kids.push(Vec::new());
            self.out.push(out);
            n
        }

        fn add_kid(&mut self, p: u32, c: u32) {
            self.kids[p as usize].push(c);
        }
    }

    impl AstDump for MockDump {
        fn kind(&self, n: u32) -> u16 {
            self.kind[n as usize]
        }
        fn flags(&self, n: u32) -> u32 {
            self.flags[n as usize]
        }
        fn payload(&self, n: u32) -> u32 {
            self.payload[n as usize]
        }
        fn children(&self, n: u32) -> Vec<u32> {
            self.kids[n as usize].clone()
        }
        fn out_of(&self, n: u32) -> Option<u32> {
            self.out[n as usize]
        }
    }

    fn base_tcx() -> Tcx {
        let mut ents = vec![[0u32; 4]];
        for k_ in [tk::BOOL, tk::CHAR, tk::STR, tk::NEVER] {
            ents.push([k_, 0, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::INT, i, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::UINT, i, 0, 0]);
        }
        for i in 0..4 {
            ents.push([tk::FLOAT, i, 0, 0]);
        }
        ents.push([tk::ERROR, 0, 0, tf::HAS_ERROR]);
        ents.push([tk::TUPLE, 1, 0, 0]);
        ents.push([tk::PARAM, 0, 0, tf::HAS_PARAM]);
        let pool = vec![0u32];
        Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types: ents.len() }, pool.len())
    }

    /// Regression for `bevy_ecs::observer::system_param::{impl#1}::propagate`:
    /// nested `E: Outer<Assoc: Inner<Gat<'t> = Target<C, E::Assoc, T>>>` where `Gat` is a lifetime-only GAT on
    /// supertrait `Base` of `Inner` must emit `<<E as Outer>::Assoc as Base>::Gat = Target<C, E::Assoc, T>`,
    /// while a non-lifetime GAT `TyGat<'t, T> = bool` is still skipped.
    #[test]
    fn nested_assoc_bound_lifetime_only_gat_equality_emits_proj() {
        let mut tcx = base_tcx();
        let param_e = tcx.mk(tk::PARAM, 1, 10);
        let param_t = tcx.mk(tk::PARAM, 2, 11);
        let const_c = tcx.intern_list(&[ck::PARAM, 0, 12]) | CONST_TAG;
        let alias_assoc = tcx.alias(2, &[param_e]);
        let target_args = tcx.intern_list(&[const_c, alias_assoc, param_t]);
        let target_ty = tcx.mk(tk::ADT, 7, target_args);
        let super_list = tcx.intern_list(&[ty::SELF_PARAM]);
        let inner_tref = tcx.intern_list(&[ty::ERROR]);

        let n_defs = 8usize;
        let (sym_assoc, sym_gat, sym_ty_gat) = (0u32, 1u32, 2u32);
        let mut w = World {
            defs: vec![DefInfo::default(); n_defs],
            gen_total: vec![0; n_defs],
            gen_own: vec![0; n_defs],
            ty_of: vec![0; n_defs],
            lang: vec![0; n_defs],
            dflags: vec![0; n_defs],
            pred_first: vec![0; n_defs],
            pred_count: vec![0; n_defs],
            impl_trait: vec![NONE; n_defs],
            tseg: vec![[0, NONE, 0]; n_defs],
            lang_def: concorde_ty::solve_cpu::world::LangDefs([NONE; concorde_ty::solve_cpu::consts::LANG.len()]),
            ..Default::default()
        };
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
        w.defs[1] = DefInfo { kind: dk::TRAIT, parent: 0, name: 0, node: 0 }; // Outer
        w.defs[2] = DefInfo { kind: dk::ASSOC_TY, parent: 1, name: sym_assoc, node: 0 };
        w.defs[3] = DefInfo { kind: dk::TRAIT, parent: 0, name: 0, node: 0 }; // Base
        w.defs[4] = DefInfo { kind: dk::ASSOC_TY, parent: 3, name: sym_gat, node: 0 };
        w.defs[5] = DefInfo { kind: dk::ASSOC_TY, parent: 3, name: sym_ty_gat, node: 0 };
        w.defs[6] = DefInfo { kind: dk::TRAIT, parent: 0, name: 0, node: 0 }; // Inner: Base
        w.defs[7] = DefInfo { kind: dk::STRUCT, parent: 0, name: 0, node: 0 }; // Target
        w.assoc.insert((1, NS_TYPE | sym_assoc), 2);
        w.assoc.insert((3, NS_TYPE | sym_gat), 4);
        w.assoc.insert((3, NS_TYPE | sym_ty_gat), 5);
        w.pred_first[6] = 0;
        w.pred_count[6] = 1;
        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED | ppk::TAG_SUPER, neg: false, a: super_list, b: 3 });

        let mut dump = MockDump::default();
        let outer_seg = dump.push(k::PATH_SEG, k::F_ANGLE, 0, None);
        let assoc_ab = dump.push(k::ASSOC_BINDING, k::F_ASSOC_BOUND, sym_assoc, None);
        dump.add_kid(outer_seg, assoc_ab);
        let inner_bound = dump.push(k::TRAIT_BOUND, 0, 0, Some(inner_tref));
        dump.add_kid(assoc_ab, inner_bound);
        let inner_seg = dump.push(k::PATH_SEG, k::F_ANGLE, 0, None);
        dump.add_kid(inner_bound, inner_seg);

        // `Gat<'t> = Target<C, E::Assoc, T>` (lifetime-only GAT -> must emit PROJ).
        let gat_ab = dump.push(k::ASSOC_BINDING, k::F_HAS_ARGS, sym_gat, None);
        let gat_ga = dump.push(k::GENERIC_ARGS, 0, 0, None);
        let lt = dump.push(k::LIFETIME, 0, 0, None);
        dump.add_kid(gat_ga, lt);
        let gat_rhs = dump.push(k::TY_PATH, 0, 0, Some(target_ty));
        dump.add_kid(gat_ab, gat_ga);
        dump.add_kid(gat_ab, gat_rhs);
        dump.add_kid(inner_seg, gat_ab);

        // `TyGat<'t, T> = bool` (type-arg GAT -> must be skipped).
        let ty_gat_ab = dump.push(k::ASSOC_BINDING, k::F_HAS_ARGS, sym_ty_gat, None);
        let ty_gat_ga = dump.push(k::GENERIC_ARGS, 0, 0, None);
        let lt2 = dump.push(k::LIFETIME, 0, 0, None);
        let ty_arg = dump.push(k::TY_PATH, 0, 0, Some(param_t));
        dump.add_kid(ty_gat_ga, lt2);
        dump.add_kid(ty_gat_ga, ty_arg);
        let ty_gat_rhs = dump.push(k::TY_PATH, 0, 0, Some(ty::BOOL));
        dump.add_kid(ty_gat_ab, ty_gat_ga);
        dump.add_kid(ty_gat_ab, ty_gat_rhs);
        dump.add_kid(inner_seg, ty_gat_ab);

        let pnodes = [inner_bound];
        let pres = [res::def(6)];
        let paths = PathRes { nodes: &pnodes, res: &pres };
        let mut rows = vec![];
        assoc_bound_rows(&dump, &paths, &w, &mut tcx, outer_seg, 1, &[param_e], u32::MAX, ppk::TAG_PRED, 0, &mut rows);

        let expected_trait_args = tcx.intern_list(&[alias_assoc]);
        let expected_proj_lhs = tcx.alias(4, &[alias_assoc]);
        assert_eq!(rows.len(), 2, "expected TRAIT + lifetime-only GAT PROJ (and TyGat skipped), got {rows:?}");
        assert_eq!(rows[0].kind, ppk::TRAIT);
        assert_eq!(rows[0].a, expected_trait_args);
        assert_eq!(rows[0].b, 6);
        assert_eq!(rows[1].kind, ppk::PROJ);
        assert_eq!(rows[1].a, expected_proj_lhs);
        assert_eq!(rows[1].b, target_ty);
    }

    #[test]
    fn format_impl_tokens_matches_rustc_pprust_spacing() {
        let cases: &[(&[&str], &str)] = &[
            (&["impl", "FnOnce", "(", "T", ")", "->", "U"], "impl FnOnce(T) -> U"),
            (&["impl", "FnMut", "(", "&", "T", ")", "->", "bool"], "impl FnMut(&T) -> bool"),
            (&["impl", "FnMut", "(", "&", "mut", "T", ")", "->", "bool"], "impl FnMut(&mut T) -> bool"),
            (&["impl", "FnMut", "(", "&", "'a", "mut", "T", ")", "->", "bool"], "impl FnMut(&'a mut T) -> bool"),
            (&["impl", "FnMut", "(", "Acc", ",", "T", ")", "->", "R", "+", "'a"], "impl FnMut(Acc, T) -> R + 'a"),
            (&["impl", "[", "const", "]", "Iterator", "<", "Item", "=", "T", ">"], "impl [const] Iterator<Item = T>"),
            (
                &["impl", "[", "const", "]", "FnMut", "(", "usize", ")", "->", "R", "+", "[", "const", "]", "Destruct"],
                "impl [const] FnMut(usize) -> R + [const] Destruct",
            ),
            (&["impl", "Error", "+", "?", "Sized"], "impl Error + ?Sized"),
            (&["impl", "FnMut", "(", "Acc", ",", "I", "::", "Item", ")", "->", "Acc"], "impl FnMut(Acc, I::Item) -> Acc"),
            (&["impl", "FnOnce", "(", "T", ")", "->", "(", "T", ",", "R", ")"], "impl FnOnce(T) -> (T, R)"),
            (&["impl", "for", "<", "'a", ">", "FnMut", "(", "&", "'a", "T", ")"], "impl for<'a> FnMut(&'a T)"),
            (
                &["impl", "IntoIterator", "<", "Item", "=", "impl", "Into", "<", "OsString", ">", ">"],
                "impl IntoIterator<Item = impl Into<OsString>>",
            ),
            (&["impl", "Fn", "(", "*", "const", "u8", ")", "->", "*", "mut", "u8"], "impl Fn(*const u8) -> *mut u8"),
            (&["impl", "Iterator", "<", "Item", "=", "[", "u8", ";", "4", "]", ">"], "impl Iterator<Item = [u8; 4]>"),
            (&["impl", "FnOnce", "(", "(", "T", ",", ")", ")", "->", "U"], "impl FnOnce((T,)) -> U"),
            (&["impl", "FnMut", "(", "A", ",", "B", ",", ")", "->", "R"], "impl FnMut(A, B) -> R"),
            (&["impl", "!", "Unpin"], "impl !Unpin"),
            (&["impl", "Fn", "(", ")", "->", "!", "+", "Send"], "impl Fn() -> ! + Send"),
        ];
        for &(toks, want) in cases {
            assert_eq!(format_impl_tokens(toks), want, "toks={toks:?}");
        }
    }
}
