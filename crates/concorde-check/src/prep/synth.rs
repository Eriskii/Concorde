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
pub(super) fn replace_in_order(tcx: &mut Tcx, t: u32, repl: &[u32], next: &mut usize) -> u32 {
    if tcx.ent(t)[3] & concorde_ty::consts::tf::HAS_ERROR == 0 {
        return t;
    }
    if tcx.kind(t) == tk::ERROR && tcx.ent(t)[1] == err::IMPL_TRAIT {
        let r = repl.get(*next).copied().unwrap_or(t);
        *next += 1;
        return r;
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    if kids.is_empty() {
        return t;
    }
    for c in &mut kids {
        if *c & concorde_ty::consts::CONST_TAG == 0 {
            *c = replace_in_order(tcx, *c, repl, next);
        }
    }
    tcx.rebuild(t, &kids)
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
pub(super) trait AstDump {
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
/// associated-type bound) the error type there. Also returns the last `PATH_SEG` child of `b` so callers avoid a
/// second `dump.children(b)` allocation.
fn bound_args(dump: &impl AstDump, tcx: &Tcx, b: u32, tref: u32, self_ty: u32) -> (Vec<u32>, Option<u32>) {
    let mut args = tcx.list(tref).to_vec();
    args[0] = self_ty;
    let last_seg = dump.children(b).into_iter().rev().find(|&c| dump.kind(c) == k::PATH_SEG);
    let explicit = last_seg.map_or(0, |seg| {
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
    (args, last_seg)
}

/// If `ab` is an associated-type equality binding whose RHS is an `impl Trait` (`Item = impl AsRef<[u8]>`),
/// returns that `k::TY_IMPL` node; the GPU header pass emitted a placeholder `ERROR(impl-trait)` projection for it,
/// and `assoc_bound_rows` emits the real `<Self as Trait>::Item: Bounds` rows instead.
fn assoc_impl_child(dump: &impl AstDump, ab: u32) -> Option<u32> {
    if dump.flags(ab) & k::F_ASSOC_BOUND != 0 {
        return None;
    }
    dump.children(ab).into_iter().last().filter(|&c| dump.kind(c) == k::TY_IMPL)
}

/// Predicate rows of the bounds that are children of `holder` (an `impl Trait` node, or an associated-type bound
/// `Name: Bounds`) for the type `self_ty`, with `tags`; the associated-type bounds inside them recursively.
#[allow(clippy::too_many_arguments)]
pub(super) fn bound_rows(
    dump: &impl AstDump,
    paths: &PathRes<'_>,
    w: &World,
    tcx: &mut Tcx,
    holder: u32,
    self_ty: u32,
    fn_once_output: u32,
    tags: u32,
    depth: u32,
    allow_assoc_impl: bool,
) -> Vec<Pred> {
    bound_rows_with_sized(dump, paths, w, tcx, holder, self_ty, fn_once_output, tags, depth, allow_assoc_impl, None)
}

#[allow(clippy::too_many_arguments)]
fn bound_rows_with_sized(
    dump: &impl AstDump,
    paths: &PathRes<'_>,
    w: &World,
    tcx: &mut Tcx,
    holder: u32,
    self_ty: u32,
    fn_once_output: u32,
    tags: u32,
    depth: u32,
    allow_assoc_impl: bool,
    mut sizedness_out: Option<(&[u32; 3], &mut bool, &mut bool)>,
) -> Vec<Pred> {
    let mut rows: Vec<Pred> = vec![];
    for b in dump.children(holder) {
        if dump.kind(b) != k::TRAIT_BOUND {
            continue;
        }
        if dump.flags(b) & k::F_MAYBE != 0 {
            if let Some((sizedness, relaxed, _)) = sizedness_out.as_mut()
                && let Some(rs) = paths.get(b)
                && res::class(rs) == res::DEF
                && sizedness.contains(&res::payload(rs))
            {
                **relaxed = true;
            }
            continue;
        }
        let Some(rs) = paths.get(b) else { continue };
        if let Some((sizedness, _, explicit)) = sizedness_out.as_mut()
            && res::class(rs) == res::DEF
            && sizedness.contains(&res::payload(rs))
        {
            **explicit = true;
        }
        let Some(tref) = dump.out_of(b) else { continue };
        if tref == 0 || res::class(rs) != res::DEF || !matches!(w.kind(res::payload(rs)), dk::TRAIT | dk::TRAIT_ALIAS) {
            continue;
        }
        let tr = res::payload(rs);
        let (args, last_seg) = bound_args(dump, tcx, b, tref, self_ty);
        let la = tcx.intern_list(&args);
        rows.push(Pred { kind: ppk::TRAIT, tags, neg: false, a: la, b: tr });
        let Some(seg) = last_seg else { continue };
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
                if dump.flags(ab) & k::F_ASSOC_BOUND != 0
                    || has_non_lifetime_args(dump, ab)
                    || (allow_assoc_impl && assoc_impl_child(dump, ab).is_some())
                {
                    continue;
                }
                let Some(term) = dump.children(ab).into_iter().last().and_then(|c| dump.out_of(c)) else { continue };
                if let Some((item, iargs)) = assoc_item(w, tcx, tr, &args, dump.payload(ab)) {
                    let al = tcx.alias(item, &iargs);
                    rows.push(Pred { kind: ppk::PROJ, tags, neg: false, a: al, b: term });
                }
            }
            assoc_bound_rows(
                dump,
                paths,
                w,
                tcx,
                seg,
                tr,
                &args,
                fn_once_output,
                tags,
                depth,
                allow_assoc_impl,
                &mut rows,
                None,
            );
        }
    }
    rows
}

/// Rows of the associated-type bounds among the arguments of the path segment `seg` of a bound on trait `tr` with the
/// trait-ref list `args`: `Searcher<'a>: Clone` in `P: Pattern<Searcher<'a>: Clone>` (and `Item = impl AsRef<[u8]>` in
/// `I: Iterator<Item = impl AsRef<[u8]>>`) is `<P as Pattern>::Searcher: Clone` / `<I as Iterator>::Item: AsRef<[u8]>`
/// (lifetimes are erased, so a GAT with lifetime arguments only is the plain projection; one with type arguments is
/// skipped). When `strip_err_aliases` is `Some`, each `Item = impl Trait` alias is recorded so `assoc_bounds` strips
/// the stale `ERROR(impl-trait)` projection emitted by `preds.metal`.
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
    allow_assoc_impl: bool,
    rows: &mut Vec<Pred>,
    mut strip_err_aliases: Option<&mut Vec<u32>>,
) {
    if depth >= MAX_ASSOC_BOUND_DEPTH {
        return;
    }
    for ab in dump.children(seg).into_iter().filter(|&c| dump.kind(c) == k::ASSOC_BINDING) {
        if has_non_lifetime_args(dump, ab) {
            continue;
        }
        let holder = if dump.flags(ab) & k::F_ASSOC_BOUND != 0 {
            ab
        } else if allow_assoc_impl && let Some(ti) = assoc_impl_child(dump, ab) {
            ti
        } else {
            continue;
        };
        let Some((item, iargs)) = assoc_item(w, tcx, tr, args, dump.payload(ab)) else { continue };
        let alias = tcx.alias(item, &iargs);
        if holder != ab
            && let Some(strip) = strip_err_aliases.as_deref_mut()
        {
            strip.push(alias);
        }
        rows.extend(bound_rows(dump, paths, w, tcx, holder, alias, fn_once_output, tags, depth + 1, allow_assoc_impl));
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
    const OPAQUE_NAMES: [&str; 16] = [
        "{opaque#0}", "{opaque#1}", "{opaque#2}", "{opaque#3}", "{opaque#4}", "{opaque#5}", "{opaque#6}", "{opaque#7}",
        "{opaque#8}", "{opaque#9}", "{opaque#10}", "{opaque#11}", "{opaque#12}", "{opaque#13}", "{opaque#14}",
        "{opaque#15}",
    ];
    if let Some(&s) = OPAQUE_NAMES.get(k) {
        f.paths.push_child(path_parent, s);
    } else {
        f.paths.push_child(path_parent, &format!("{{opaque#{k}}}"));
    }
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

/// Records `def_id` into `out` if its fn signature at `node` (header word `head_word`) contains `impl Trait`
/// (called per `FN | ASSOC_FN` during the fused single-pass def scan `tail::collect_def_sites`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn check_impl_trait_fn(
    dump: &Dump<'_>,
    head: &[u32],
    size: &[u32],
    def_id: u32,
    node: u32,
    head_word: u32,
    impls: &mut Vec<u32>,
    ret_impls: &mut Vec<u32>,
    out: &mut Vec<Site>,
) {
    // The `PARAMS` child and the one after it (the return type), found by skipping subtrees.
    let (mut c, end) = (node + 1, node + size[node as usize]);
    while c < end && k::kind_of(head[c as usize]) != k::PARAMS {
        c += size[c as usize].max(1);
    }
    if c >= end {
        return;
    }
    let pn = c;
    impl_nodes(dump, pn, impls);
    let rn = pn + size[pn as usize].max(1);
    let has_ret = k::flags_of(head_word) & k::F_HAS_RET != 0 && rn < end;
    if has_ret {
        let rkd = k::kind_of(head[rn as usize]);
        if (k::TY_PATH..=k::TY_TYPEOF).contains(&rkd) {
            if rkd == k::TY_IMPL {
                ret_impls.push(rn);
            } else {
                impl_nodes(dump, rn, ret_impls);
            }
        }
    }
    if !impls.is_empty() || !ret_impls.is_empty() {
        out.push((def_id, std::mem::take(impls), std::mem::take(ret_impls)));
    }
}

/// Formats the AST tokens of a `TY_IMPL` node (`impl FnOnce(T) -> U`, `impl [const] Iterator<Item = T>`, ...)
/// in rustc's `pprust` spacing into `out` so APIT synthetic `PARAM`s print with their written bounds.
fn format_impl_tokens_into(toks: &[&str], out: &mut String) {
    out.clear();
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
}

#[cfg(test)]
fn format_impl_tokens(toks: &[&str]) -> String {
    let mut out = String::new();
    format_impl_tokens_into(toks, &mut out);
    out
}

/// Formats `TY_IMPL` node `im` into reusable `out` without per-token heap `String` allocations, returning `true` iff
/// the formatted name starts with `"impl "`.
fn impl_trait_name_into<'a>(
    dump: &'a Dump<'_>,
    im: u32,
    raw: &mut Vec<std::borrow::Cow<'a, str>>,
    refs: &mut Vec<&'a str>,
    out: &mut String,
) -> bool {
    let parsed = &dump.c.parsed;
    let ast = &parsed.ast;
    let (Some(&t0), Some(&t1)) = (ast.tok_lo.as_slice().get(im as usize), ast.tok_hi.as_slice().get(im as usize))
    else {
        return false;
    };
    let (t0, t1) = (t0 as usize, t1 as usize);
    let kinds = parsed.lex.kind.as_slice();
    if t0 >= t1 || t1 > kinds.len() {
        return false;
    }
    let src = parsed.src();
    let lex_lo = parsed.lex.lo.as_slice();
    let lex_hi = parsed.lex.hi.as_slice();
    raw.clear();
    refs.clear();
    let mut all_borrowed = true;
    for t in t0..t1 {
        if kinds[t] == 19 {
            continue;
        }
        let bytes = &src[lex_lo[t] as usize..lex_hi[t] as usize];
        if let Ok(s) = std::str::from_utf8(bytes) {
            if all_borrowed {
                refs.push(s);
            } else {
                raw.push(std::borrow::Cow::Borrowed(s));
            }
        } else {
            if all_borrowed {
                raw.extend(refs.drain(..).map(std::borrow::Cow::Borrowed));
                all_borrowed = false;
            }
            raw.push(String::from_utf8_lossy(bytes));
        }
    }
    if all_borrowed {
        if refs.is_empty() {
            return false;
        }
        format_impl_tokens_into(refs, out);
    } else {
        if raw.is_empty() {
            return false;
        }
        let owned_refs: Vec<&str> = raw.iter().map(std::borrow::Cow::as_ref).collect();
        format_impl_tokens_into(&owned_refs, out);
    }
    out.starts_with("impl ")
}

fn expand_nested_impls(dump: &Dump<'_>, seeds: &[u32]) -> (Vec<u32>, Vec<std::ops::Range<usize>>) {
    let mut order: Vec<u32> = seeds.to_vec();
    let mut inner: Vec<std::ops::Range<usize>> = Vec::new();
    let mut q = 0;
    while q < order.len() && order.len() < MAX_NESTED_IMPLS {
        let start = order.len();
        impl_nodes(dump, order[q], &mut order);
        inner.push(start..order.len());
        q += 1;
    }
    inner.resize(order.len(), 0..0);
    (order, inner)
}

fn append_def_preds(w: &mut World, d: u32, extra: Vec<Pred>) {
    if extra.is_empty() {
        return;
    }
    let (first, n) = (w.pred_first[d as usize] as usize, w.pred_count[d as usize] as usize);
    if n == 0 {
        w.pred_first[d as usize] = w.preds.len() as u32;
        w.pred_count[d as usize] = extra.len() as u32;
        w.preds.extend(extra);
        return;
    }
    if first + n == w.preds.len() {
        w.preds.extend(extra);
        w.pred_count[d as usize] = (w.preds.len() - first) as u32;
        return;
    }
    let new_first = w.preds.len();
    w.preds.reserve(n + extra.len());
    w.preds.extend_from_within(first..first + n);
    w.preds.extend(extra);
    w.pred_first[d as usize] = new_first as u32;
    w.pred_count[d as usize] = (w.preds.len() - new_first) as u32;
}

/// `sites`: `impl_trait_sites(dump)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn synth_params_with(
    dump: &Dump<'_>,
    r: &Resolved,
    f: &mut Facts,
    w: &mut World,
    tcx: &mut Tcx,
    sites: &[Site],
    fn_once_output: u32,
    sizedness: [u32; 3],
) {
    let impl_sym = f.syms.len() as u32;
    f.syms.push("impl Trait".to_string());
    f.impl_sym = impl_sym;
    if sites.is_empty() {
        return;
    }
    let n_paths = r.n(concorde_resolve::consts::slot::PATHS);
    let paths = PathRes { nodes: &r.pnode.as_slice()[..n_paths], res: &r.pres.as_slice()[..n_paths] };
    let mut impl_name_syms: concorde_cpu::FxMap<String, u32> = concorde_cpu::FxMap::default();
    let mut raw_buf: Vec<std::borrow::Cow<'_, str>> = Vec::with_capacity(32);
    let mut refs_buf: Vec<&str> = Vec::with_capacity(32);
    let mut fmt_buf = String::with_capacity(64);
    for (d, impls, ret_impls) in sites {
        let d = *d;
        let sig = w.ty_of[d as usize];
        if (impls.is_empty() && ret_impls.is_empty()) || sig == 0 || tcx.kind(sig) != tk::FN_PTR {
            continue;
        }
        let explicit = f.param_defs.get(&d).map_or(0, |v| v.len()) as u32;
        let own_off = w.gen_total[d as usize].saturating_sub(w.gen_own[d as usize]);
        let (order, inner) = expand_nested_impls(dump, impls);
        if w.gen_own[d as usize] < explicit + order.len() as u32 {
            w.gen_own[d as usize] = explicit + order.len() as u32;
            w.gen_total[d as usize] = own_off + w.gen_own[d as usize];
            f.gen_total[d as usize] = w.gen_total[d as usize];
        }
        let params: Vec<u32> = order
            .iter()
            .enumerate()
            .map(|(j, &im)| {
                let sym = if impl_trait_name_into(dump, im, &mut raw_buf, &mut refs_buf, &mut fmt_buf) {
                    if let Some(&id) = impl_name_syms.get(fmt_buf.as_str()) {
                        id
                    } else {
                        let id = f.syms.len() as u32;
                        let owned = fmt_buf.clone();
                        f.syms.push(owned.clone());
                        impl_name_syms.insert(owned, id);
                        id
                    }
                } else {
                    impl_sym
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
            let (mut relaxed, mut explicit_sized) = (false, false);
            let mut own = bound_rows_with_sized(
                dump,
                &paths,
                w,
                tcx,
                im,
                params[j],
                fn_once_output,
                ppk::TAG_PRED,
                0,
                false,
                Some((&sizedness, &mut relaxed, &mut explicit_sized)),
            );
            if !inner[j].is_empty() {
                let mut next = 0;
                for r in own.iter_mut().filter(|r| r.kind == ppk::PROJ) {
                    r.b = replace_in_order(tcx, r.b, &params[inner[j].clone()], &mut next);
                }
            }
            rows.extend(own);
            if !explicit_sized {
                let tr = sizedness[relaxed as usize];
                if tr != u32::MAX {
                    let la = tcx.intern_list(&[params[j]]);
                    rows.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: la, b: tr });
                }
            }
        }
        append_def_preds(w, d, rows);
        if !ret_impls.is_empty() {
            let (ret_order, ret_inner) = expand_nested_impls(dump, ret_impls);
            let ident = identity(f, w, tcx, d, impl_sym);
            let mut ret_ods = Vec::with_capacity(ret_order.len());
            let mut ret_opaques = Vec::with_capacity(ret_order.len());
            for (k_, &im) in ret_order.iter().enumerate() {
                let od = new_opaque_def(f, w, d, k_, im, vec![]);
                let o = tcx.mk_list_ty(tk::ALIAS_OPAQUE, od, &ident);
                ret_ods.push(od);
                ret_opaques.push(o);
            }
            for (j, &im) in ret_order.iter().enumerate() {
                let (od, o) = (ret_ods[j], ret_opaques[j]);
                let mut rows = bound_rows(dump, &paths, w, tcx, im, o, fn_once_output, ppk::TAG_PRED, 0, true);
                if !ret_inner[j].is_empty() {
                    let sub = &ret_opaques[ret_inner[j].clone()];
                    let mut next = 0;
                    for r in rows.iter_mut() {
                        if r.kind == ppk::PROJ {
                            r.b = replace_in_order(tcx, r.b, sub, &mut next);
                        } else if r.kind == ppk::TRAIT && r.a != 0 {
                            let mut list = tcx.list(r.a).to_vec();
                            if list.iter().skip(1).any(|&x| {
                                x & concorde_ty::consts::CONST_TAG == 0
                                    && tcx.ent(x)[3] & concorde_ty::consts::tf::HAS_ERROR != 0
                            }) {
                                for x in list.iter_mut().skip(1) {
                                    if *x & concorde_ty::consts::CONST_TAG == 0 {
                                        *x = replace_in_order(tcx, *x, sub, &mut next);
                                    }
                                }
                                r.a = tcx.intern_list(&list);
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
        w.ty_of[d as usize] = replace_in_order(tcx, sig, &repl, &mut next);
    }
}

/// `async fn f(..) -> T` and `gen fn f(..) -> T` return an opaque `impl Future<Output = T>` (`impl Iterator<Item =
/// T>`): its hidden type is the body's, an `async move` (`gen move`) block (`flatten_fn`, `coroutine.rs`). The header
/// lowering leaves an `async fn`'s output an error (`err::ASYNC`): `T` is its return type node's lowered type.
/// `sites`: `tail::async_sites(dump)`.
pub(super) fn synth_async_with(
    dump: &Dump<'_>,
    f: &mut Facts,
    w: &mut World,
    tcx: &mut Tcx,
    sites: &[u32],
    async_defs: [u32; 6],
) {
    if sites.is_empty() {
        return;
    }
    let size = dump.c.parsed.ast.size.as_slice();
    let [fut, output, iter, item, aiter, aitem] = async_defs;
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
            replace_in_order(tcx, t, &repl, &mut next)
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
/// (`call_args`, lowering's `splat_args`). The header kernel leaves parameter attributes alone.
pub fn synth_splat(dump: &Dump<'_>, f: &Facts, w: &mut World, tcx: &mut Tcx) {
    let crates: Vec<u32> = (0..f.crate_features.len() as u32)
        .filter(|&k| f.crate_features[k as usize].iter().any(|x| x == "splat"))
        .collect();
    if crates.is_empty() {
        return;
    }
    let Some(splat_sym) = f.syms.iter().position(|s| s == "rustc_splat").map(|i| i as u32) else {
        return;
    };
    let sites = super::tail::input_attr_sites_for_crates(dump, &crates, splat_sym);
    // The first splatted input of each fn (the sites are in def order, inputs ascending).
    let mut last = u32::MAX;
    for (di, i, _) in sites {
        let def = &dump.defs[di as usize];
        if di == last {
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
    let (head, parent, size) = (&a.head.as_slice()[..a.n_nodes], a.parent.as_slice(), a.size.as_slice());
    let scan_range = |lo: usize, hi: usize| -> Vec<u32> {
        let kind = |n: u32| k::kind_of(head[n as usize]);
        let has_impl_child = |n: u32| {
            let (mut c, end) = (n as usize + 1, n as usize + size[n as usize] as usize);
            while c < end {
                if k::kind_of(head[c]) == k::TY_IMPL {
                    return true;
                }
                c += size[c].max(1) as usize;
            }
            false
        };
        let mut out = vec![];
        for (off, &h) in head[lo..hi].iter().enumerate() {
            if k::kind_of(h) != k::ASSOC_BINDING {
                continue;
            }
            let n = lo + off;
            if k::flags_of(h) & (k::F_ASSOC_BOUND | k::F_HAS_ARGS) == 0 && !has_impl_child(n as u32) {
                continue;
            }
            // binding -> segment -> bound, and out through bindings (or `Item = impl Trait` wrappers) of enclosing bounds.
            let mut b = parent[parent[n] as usize];
            for _ in 0..MAX_ASSOC_BOUND_DEPTH {
                let p = parent[b as usize];
                if p == NONE {
                    break;
                }
                let ab = if kind(p) == k::ASSOC_BINDING {
                    p
                } else if kind(p) == k::TY_IMPL && parent[p as usize] != NONE && kind(parent[p as usize]) == k::ASSOC_BINDING
                {
                    parent[p as usize]
                } else {
                    break;
                };
                b = parent[parent[ab as usize] as usize];
            }
            if b == NONE || kind(b) != k::TRAIT_BOUND {
                continue;
            }
            let p = parent[b as usize];
            if p != NONE && matches!(kind(p), k::TYPE_PARAM | k::WHERE_TYPE | k::TRAIT | k::TYPE_ALIAS) {
                out.push(b);
            }
        }
        out
    };
    let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
    let mut out = if cpu_threads > 2 && head.len() >= 131_072 {
        let pieces = cpu_threads.clamp(1, 4);
        let per = head.len().div_ceil(pieces);
        let parts = std::thread::scope(|sc| {
            let mut hs = Vec::with_capacity(pieces - 1);
            let mut last = None;
            for p in 0..pieces {
                let (lo, hi) = ((p * per).min(head.len()), ((p + 1) * per).min(head.len()));
                if p + 1 == pieces {
                    last = Some(scan_range(lo, hi));
                } else {
                    hs.push(sc.spawn(move || scan_range(lo, hi)));
                }
            }
            hs.into_iter().map(|h| h.join().expect("assoc_bound_sites worker")).chain(last).collect::<Vec<_>>()
        });
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut merged = Vec::with_capacity(total);
        for p in parts {
            merged.extend(p);
        }
        merged
    } else {
        scan_range(0, head.len())
    };
    out.sort_unstable();
    out.dedup();
    out
}

/// Rows for the associated-type bounds of the bounds `sites` (`assoc_bound_sites`), appended to their owners' rows with
/// the tags the kernel gave the bound: `P: Pattern<Searcher<'a>: Clone>` adds `<P as Pattern>::Searcher: Clone`,
/// `I: Iterator<Item: IntoIterator<IntoIter = U>>` adds `<I as Iterator>::Item: IntoIterator` and
/// `<<I as Iterator>::Item as IntoIterator>::IntoIter == U`, and `I: Iterator<Item = impl AsRef<[u8]>>` replaces the
/// stale `ERROR(impl-trait)` projection with `<I as Iterator>::Item: AsRef<[u8]>`.
pub(super) fn assoc_bounds_with(
    dump: &Dump<'_>,
    r: &Resolved,
    w: &mut World,
    tcx: &mut Tcx,
    sites: &[u32],
    fn_once_output: u32,
) {
    if sites.is_empty() {
        return;
    }
    let n_paths = r.n(concorde_resolve::consts::slot::PATHS);
    let paths = PathRes { nodes: &r.pnode.as_slice()[..n_paths], res: &r.pres.as_slice()[..n_paths] };
    let parent = dump.c.parsed.ast.parent.as_slice();
    let mut add: Vec<(u32, Vec<Pred>, Vec<(u32, u32)>)> = vec![];
    let err_impl = ty::ERR0 + err::IMPL_TRAIT;
    for &b in sites {
        let p = parent[b as usize];
        let (owner, mut tags) = match dump.kind(p) {
            k::TYPE_PARAM | k::WHERE_TYPE => (parent[parent[p as usize] as usize], ppk::TAG_PRED),
            k::TRAIT => (p, ppk::TAG_PRED | ppk::TAG_SUPER),
            _ => (p, ppk::TAG_BOUND),
        };
        let (Some(def), Some(tref), Some(rs)) = (dump.def_of(owner), dump.out_of(b), paths.get(b)) else { continue };
        if tref == 0 || res::class(rs) != res::DEF || !matches!(w.kind(res::payload(rs)), dk::TRAIT | dk::TRAIT_ALIAS) {
            continue;
        }
        let args = tcx.list(tref).to_vec();
        // `where Self: Bound<..>` on a trait is a supertrait clause too (as the kernel tags it).
        if dump.kind(p) == k::WHERE_TYPE && w.kind(def) == dk::TRAIT && args[0] == ty::SELF_PARAM {
            tags |= ppk::TAG_SUPER;
        }
        let Some(seg) = dump.children(b).into_iter().rev().find(|&c| dump.kind(c) == k::PATH_SEG) else { continue };
        let mut rows = vec![];
        let mut strip_err = vec![];
        let tr = res::payload(rs);
        assoc_bound_rows(
            dump,
            &paths,
            w,
            tcx,
            seg,
            tr,
            &args,
            fn_once_output,
            tags,
            0,
            true,
            &mut rows,
            Some(&mut strip_err),
        );
        let mut strip: Vec<(u32, u32)> = strip_err.into_iter().map(|a| (a, err_impl)).collect();
        // Repair GAT equality bindings (`U: ArraySize<ArrayType<T> = [T; N]>`): `preds.metal` emits the projection
        // with only the trait's args (`[U]`), dropping the GAT args (`[T]`). Replace that stale row with the full
        // `[U, T]` projection.
        for ab in dump.children(seg).into_iter().filter(|&c| dump.kind(c) == k::ASSOC_BINDING) {
            if dump.flags(ab) & k::F_ASSOC_BOUND != 0
                || !has_non_lifetime_args(dump, ab)
                || assoc_impl_child(dump, ab).is_some()
            {
                continue;
            }
            let kids = dump.children(ab);
            let Some(&ga) = kids.iter().find(|&&c| dump.kind(c) == k::GENERIC_ARGS) else { continue };
            let mut gat_args = Vec::new();
            let mut ok = true;
            for c in dump.children(ga) {
                if dump.kind(c) == k::LIFETIME {
                    continue;
                }
                match dump.out_of(c) {
                    Some(a) => gat_args.push(a),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || gat_args.is_empty() {
                continue;
            }
            let Some(term) = kids
                .iter()
                .rev()
                .copied()
                .find(|&c| dump.kind(c) != k::GENERIC_ARGS)
                .and_then(|c| dump.out_of(c))
            else {
                continue;
            };
            if let Some((item, mut iargs)) = assoc_item(w, tcx, tr, &args, dump.payload(ab)) {
                let stale = tcx.alias(item, &iargs);
                iargs.extend(gat_args);
                let fixed = tcx.alias(item, &iargs);
                strip.push((stale, term));
                rows.push(Pred { kind: ppk::PROJ, tags, neg: false, a: fixed, b: term });
            }
        }
        if !rows.is_empty() || !strip.is_empty() {
            add.push((def, rows, strip));
        }
    }
    add.sort_by_key(|x| x.0);
    let mut i = 0;
    while i < add.len() {
        let d = add[i].0;
        let mut extra = Vec::new();
        let mut strip = Vec::new();
        while i < add.len() && add[i].0 == d {
            extra.extend(std::mem::take(&mut add[i].1));
            strip.extend(std::mem::take(&mut add[i].2));
            i += 1;
        }
        if strip.is_empty() {
            append_def_preds(w, d, extra);
        } else {
            let (first, n) = (w.pred_first[d as usize] as usize, w.pred_count[d as usize] as usize);
            let old: Vec<Pred> = w.preds[first..first + n]
                .iter()
                .copied()
                .filter(|pr| !(pr.kind == ppk::PROJ && !pr.neg && strip.contains(&(pr.a, pr.b))))
                .collect();
            w.pred_first[d as usize] = w.preds.len() as u32;
            w.preds.extend(old);
            w.preds.extend(extra);
            w.pred_count[d as usize] = (w.preds.len() - w.pred_first[d as usize] as usize) as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{base_tcx, def, empty_world};
    use concorde_ty::consts::{CONST_TAG, ck};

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

    /// Regression for `bevy_ecs::observer::system_param::{impl#1}::propagate`:
    /// nested `E: Outer<Assoc: Inner<Gat<'t> = Target<C, E::Assoc, T>>>` where `Gat` is a lifetime-only GAT on
    /// supertrait `Base` of `Inner` must emit `<<E as Outer>::Assoc as Base>::Gat = Target<C, E::Assoc, T>`,
    /// while a non-lifetime GAT `TyGat<'t, T> = bool` is still skipped.
    #[test]
    fn nested_assoc_bound_lifetime_only_gat_equality_emits_proj() {
        let mut tcx = base_tcx();
        assert_eq!(tcx.mk(tk::PARAM, 0, 0), ty::SELF_PARAM);
        let param_e = tcx.mk(tk::PARAM, 1, 10);
        let param_t = tcx.mk(tk::PARAM, 2, 11);
        let const_c = tcx.intern_list(&[ck::PARAM, 0, 12]) | CONST_TAG;
        let alias_assoc = tcx.alias(2, &[param_e]);
        let target_args = tcx.intern_list(&[const_c, alias_assoc, param_t]);
        let target_ty = tcx.mk(tk::ADT, 7, target_args);
        let super_list = tcx.intern_list(&[ty::SELF_PARAM]);
        let inner_tref = tcx.intern_list(&[ty::ERROR]);

        let (sym_assoc, sym_gat, sym_ty_gat) = (0u32, 1u32, 2u32);
        let mut w = empty_world(8);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::TRAIT, 0, 0); // Outer
        w.defs[2] = def(dk::ASSOC_TY, 1, sym_assoc);
        w.defs[3] = def(dk::TRAIT, 0, 0); // Base
        w.defs[4] = def(dk::ASSOC_TY, 3, sym_gat);
        w.defs[5] = def(dk::ASSOC_TY, 3, sym_ty_gat);
        w.defs[6] = def(dk::TRAIT, 0, 0); // Inner: Base
        w.defs[7] = def(dk::STRUCT, 0, 0); // Target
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
        assoc_bound_rows(
            &dump,
            &paths,
            &w,
            &mut tcx,
            outer_seg,
            1,
            &[param_e],
            u32::MAX,
            ppk::TAG_PRED,
            0,
            true,
            &mut rows,
            None,
        );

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

    /// Regression (`#1394` / `security-framework-3.7.0/src/trust.rs:178`): `I: Iterator<Item = impl AsRef<[u8]>>`
    /// must emit `<I as Iterator>::Item: AsRef<[u8]>` and record `<I as Iterator>::Item` in `strip_err_aliases`
    /// (instead of emitting a `PROJ` to `ERROR(impl-trait)`).
    #[test]
    fn assoc_impl_trait_emits_trait_bound_and_marks_err_strip() {
        let mut tcx = base_tcx();
        let sym_item = 10u32;
        let param_i = tcx.mk(tk::PARAM, 0, 0);
        let u8_slice = tcx.mk(tk::SLICE, ty::UINT0, 0);
        let as_ref_tref = tcx.intern_list(&[ty::ERROR, u8_slice]);
        let err_impl = ty::ERR0 + err::IMPL_TRAIT;

        // Defs: 0=mod, 1=trait Iterator, 2=assoc Item, 3=trait AsRef<T>
        let mut w = empty_world(4);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 0),
            def(dk::ASSOC_TY, 1, sym_item),
            def(dk::TRAIT, 0, 0),
        ];
        w.gen_total = vec![0, 1, 1, 2];
        w.assoc.insert((1, NS_TYPE | sym_item), 2);

        // `Iterator<Item = impl AsRef<[u8]>>`
        let mut dump = MockDump::default();
        let outer_seg = dump.push(k::PATH_SEG, k::F_ANGLE, 0, None);
        let item_ab = dump.push(k::ASSOC_BINDING, 0, sym_item, None);
        let ty_impl = dump.push(k::TY_IMPL, 0, 0, Some(err_impl));
        let as_ref_bound = dump.push(k::TRAIT_BOUND, 0, 0, Some(as_ref_tref));
        dump.add_kid(outer_seg, item_ab);
        dump.add_kid(item_ab, ty_impl);
        dump.add_kid(ty_impl, as_ref_bound);

        let pnodes = [as_ref_bound];
        let pres = [res::def(3)];
        let paths = PathRes { nodes: &pnodes, res: &pres };
        let mut rows = vec![];
        let mut strip = vec![];
        assoc_bound_rows(
            &dump,
            &paths,
            &w,
            &mut tcx,
            outer_seg,
            1,
            &[param_i],
            u32::MAX,
            ppk::TAG_PRED,
            0,
            true,
            &mut rows,
            Some(&mut strip),
        );

        let alias_item = tcx.alias(2, &[param_i]);
        let expected_args = tcx.intern_list(&[alias_item, u8_slice]);
        assert_eq!(strip, vec![alias_item], "must mark `<I as Iterator>::Item` for ERROR(impl-trait) stripping");
        assert_eq!(rows.len(), 1, "expected `<I as Iterator>::Item: AsRef<[u8]>`, got {rows:?}");
        assert_eq!(rows[0].kind, ppk::TRAIT);
        assert_eq!(rows[0].a, expected_args);
        assert_eq!(rows[0].b, 3);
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
