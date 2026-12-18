//! Type queries over the solver's interner: substitution, normalization, layout classes, drop needs.

use crate::R;
use crate::cx::Cx;
use concorde_codegen::opcodes::*;
use concorde_layout::TyCx;
use concorde_layout::abi::{Integer, Primitive};
use concorde_layout::data::BackendRepr;
use concorde_layout::tycx::Kind;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{CONST_TAG, tf, tk, ty};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::goal::Status;
use concorde_cpu::FxSet;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::rc::Rc;

/// A concrete type with its layout.
pub struct TL {
    pub ty: u32,
    pub l: concorde_layout::L,
    pub size: u32,
    pub align: u32,
    /// The IR type when the layout is a single scalar.
    pub sc: Option<u8>,
}

pub fn prim_ir(p: Primitive) -> u8 {
    match p {
        Primitive::Int(i, _) => crate::coro_live::int_ir(i),
        // `f16` and `f128` move as their bits.
        Primitive::Float(f) => match f.size() {
            2 => TY_I16,
            4 => TY_F32,
            8 => TY_F64,
            _ => TY_I128,
        },
        Primitive::Pointer => TY_PTR,
    }
}

impl Cx<'_> {
    pub fn tcx(&mut self) -> &mut Tcx {
        &mut self.lc.tcx.solver.tcx
    }
    /// A pattern type's synthetic id (a field of a niche type, from the layout's shapes) answers as its base type.
    pub fn tkind(&mut self, t: u32) -> u32 {
        let t = self.lc.tcx.unpat(t);
        if t == 0 || t == u32::MAX || t & CONST_TAG != 0 { 0 } else { self.tcx().kind(t) }
    }
    pub fn ent(&mut self, t: u32) -> [u32; 4] {
        let t = self.lc.tcx.unpat(t);
        self.tcx().ent(t)
    }
    pub fn list(&mut self, l: u32) -> Vec<u32> {
        self.tcx().list(l).to_vec()
    }
    /// Arguments of an ADT, fn def or closure type.
    pub fn targs(&mut self, t: u32) -> Vec<u32> {
        let e = self.ent(t);
        self.list(e[2])
    }

    /// Substitutes `args` into `t`, normalizes the projections that appear and evaluates const lengths.
    pub fn mono(&mut self, t: u32, args: &[u32]) -> R<u32> {
        let s = self.tcx().subst(t, args);
        let s = self.norm(s)?;
        self.eval_consts(s, args)
    }

    /// Replaces opaque `impl Trait` types by the hidden type of their defining fn's body: the part of the body's return
    /// type at the opaque's position in the declared one (`Option<impl Write>` against `Option<Stderr>`).
    pub fn reveal(&mut self, t: u32) -> R<u32> {
        if t == 0 || t & CONST_TAG != 0 || self.tcx().arg_flags(t) & tf::HAS_OPAQUE == 0 {
            return Ok(t);
        }
        let e = self.ent(t);
        if e[0] == tk::ALIAS_OPAQUE {
            let f = self.w.parent(e[1]);
            // Normalize the opaque's generic arguments first (e.g. `<E as EntityEvent>::Components` in RPITIT
            // `Bundle::component_ids`) so trait-method resolution sees concrete types instead of unnormalized aliases.
            let args: Vec<u32> = self.list(e[2]).into_iter().map(|a| self.norm(a)).collect::<R<_>>()?;
            let decl = self.w.ty_of[f as usize];
            let decl_out = (decl != 0 && self.tkind(decl) == tk::FN_PTR).then(|| {
                let dl = self.ent(decl)[1];
                *self.list(dl).last().unwrap()
            });
            let record = |cx: &mut Self, r: u32| {
                cx.lc.tcx.solver.reveal_opaque(t, r);
                let al = cx.tcx().intern_list(&args);
                if al != e[2] {
                    let nt = cx.tcx().mk(tk::ALIAS_OPAQUE, e[1], al);
                    cx.lc.tcx.solver.reveal_opaque(nt, r);
                }
                r
            };
            // An `impl Trait` in a trait method's output (RPITIT / `async fn` in a trait): the method the arguments
            // select (an impl's) returns its own type at that place.
            let fp = self.w.parent(f);
            if fp != concorde_ty::consts::UNSET
                && self.w.kind(fp) == concorde_resolve::consts::dk::TRAIT
                && let Some(dout) = decl_out
                && let concorde_ty::solve_cpu::Instance::Item { def: g, args: ga } =
                    self.resolve_instance(f, &args)
                && g != f
            {
                let gdecl = self.w.ty_of[g as usize];
                if gdecl != 0 && self.tkind(gdecl) == tk::FN_PTR {
                    let gl = self.ent(gdecl)[1];
                    let gout = *self.list(gl).last().unwrap();
                    if let Some(h) = self.opaque_at(dout, gout, e[1]) {
                        let h = self.tcx().subst(h, &ga);
                        let r = self.reveal(h)?;
                        return Ok(record(self, r));
                    }
                }
                if let Ok(tb) = self.body_of(g) {
                    let hidden = self.hidden_opaque(Some(dout), tb.ret, e[1]);
                    let h = self.tcx().subst(hidden, &ga);
                    let r = self.reveal(h)?;
                    return Ok(record(self, r));
                }
            }
            let tb = self.body_of(f)?;
            let hidden = self.hidden_opaque(decl_out, tb.ret, e[1]);
            let h = self.tcx().subst(hidden, &args);
            let r = self.reveal(h)?;
            return Ok(record(self, r));
        }
        let mut kids = vec![];
        self.tcx().kids(t, &mut kids);
        let new: Vec<u32> = kids.into_iter().map(|k| self.reveal(k)).collect::<R<_>>()?;
        Ok(self.tcx().rebuild(t, &new))
    }

    fn hidden_opaque(&mut self, decl_out: Option<u32>, ret: u32, op: u32) -> u32 {
        decl_out
            .and_then(|d| self.opaque_at(d, ret, op).or_else(|| self.async_output_opaque(d, ret, op)))
            .unwrap_or(ret)
    }

    /// Field types that hold an opaque type (only a type alias `impl Trait` can: `Inner::Captured(LazyLock<Capture,
    /// LazyResolve>)` in `std::backtrace`) get its hidden type in the ADT table, which the layout reads without the
    /// typed bodies. Before the lowering shards share the table.
    pub fn reveal_field_opaques(&mut self) -> R<()> {
        let mut todo: Vec<(u32, usize, usize, u32)> = vec![];
        for (&def, info) in self.lc.tcx.table().adts.iter() {
            for (vi, v) in info.variants.iter().enumerate() {
                for (fi, f) in v.iter().enumerate() {
                    if let concorde_layout::Field::Ty(t) = *f
                        && t != 0
                        && t & CONST_TAG == 0
                        && self.lc.tcx.solver.tcx.arg_flags(t) & tf::HAS_OPAQUE != 0
                    {
                        todo.push((def, vi, fi, t));
                    }
                }
            }
        }
        // In def order: the types the reveal interns do not depend on the table's hash order.
        todo.sort_unstable();
        let mut done = vec![];
        for (def, vi, fi, t) in todo {
            // A field whose defining body does not check keeps the opaque (its layout fails as before).
            if let Ok(r) = self.reveal(t) {
                done.push((def, vi, fi, r));
            }
        }
        let Some(table) = self.lc.tcx.table_mut() else { return Err("the ADT table is shared already".into()) };
        for (def, vi, fi, r) in done {
            if let Some(f) = table.adts.get_mut(&def).and_then(|a| a.variants.get_mut(vi)).and_then(|v| v.get_mut(fi)) {
                *f = concorde_layout::Field::Ty(r);
            }
        }
        Ok(())
    }

    /// An `impl Trait` in an `async fn`'s output (`async fn f() -> impl Display`): `decl` is the fn's future (an opaque
    /// type bound by `Future<Output = T>`), `body` the body's coroutine; the part of the coroutine's return type at the
    /// position of `op` in `T`.
    fn async_output_opaque(&mut self, decl: u32, body: u32, op: u32) -> Option<u32> {
        if decl == 0 || decl & CONST_TAG != 0 || self.tkind(decl) != tk::ALIAS_OPAQUE {
            return None;
        }
        let ret = self.tcx().coro_of(body)?.ret;
        let od = self.ent(decl)[1];
        let terms: Vec<u32> = self
            .w
            .preds_of(od)
            .iter()
            .filter(|p| p.kind == concorde_ty::consts::pk::PROJ && !p.neg)
            .map(|p| p.b)
            .collect();
        terms.into_iter().find_map(|t| self.opaque_at(t, ret, op))
    }

    /// Enum discriminants the ADT table could not take from their tokens (`Bar = { let x = 1; 3 }`, `Boo = *[&FOO;
    /// 4][3]`) are evaluated as the anonymous consts the checker made of them (`prep::anon`, keyed by variant and
    /// `DISCR` node), a variant without one being the previous plus one. Before the lowering shards share the table;
    /// an enum whose discriminants do not all evaluate keeps its error (its layout fails as before).
    pub fn fix_discriminants(&mut self) -> R<()> {
        let mut todo: Vec<u32> = self
            .lc
            .tcx
            .table()
            .adts
            .iter()
            .filter(|(_, a)| a.kind == concorde_layout::AdtKind::Enum && a.discrs.is_err())
            .map(|(&d, _)| d)
            .collect();
        todo.sort_unstable();
        let mut done = vec![];
        for def in todo {
            if let Ok(v) = self.discriminants(def) {
                done.push((def, v));
            }
        }
        let Some(table) = self.lc.tcx.table_mut() else { return Err("the ADT table is shared already".into()) };
        for (def, v) in done {
            if let Some(a) = table.adts.get_mut(&def) {
                a.discrs = Ok(v);
            }
        }
        Ok(())
    }

    /// The discriminant bits of each variant of enum `def` (`fix_discriminants`).
    fn discriminants(&mut self, def: u32) -> R<Vec<u128>> {
        let it = self.lc.tcx.table().adts.get(&def).ok_or("no ADT")?.repr.discr_type();
        let bits = it.integer().size() * 8;
        let base = if it.is_signed() { ty::INT0 } else { ty::UINT0 };
        let t = base + match it.integer() {
            Integer::I8 => 0,
            Integer::I16 => 1,
            Integer::I32 => 2,
            Integer::I64 => if matches!(it, concorde_layout::abi::IntegerType::Pointer(_)) { 5 } else { 3 },
            Integer::I128 => 4,
        };
        let mask = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
        let vars = self.f.variants.get(&def).cloned().ok_or("enum without variants")?;
        let dump = self.prov.dump;
        let mut out = Vec::with_capacity(vars.len());
        let mut next: u128 = 0;
        for v in vars {
            let node = self.w.defs[v as usize].node;
            let discr = dump.children(node).into_iter().find(|&c| dump.kind(c) == concorde_syntax::ast::DISCR);
            if let Some(dn) = discr {
                next = if self.sess.sig_consts.contains_key(&(v, dn)) {
                    let c = self.eval_anon(v, crate::ceval::SIG_BIT | dn, &[], t)?;
                    let mut b = [0u8; 16];
                    b[..c.bytes.len().min(16)].copy_from_slice(&c.bytes[..c.bytes.len().min(16)]);
                    u128::from_le_bytes(b)
                } else {
                    // A literal one (the checker made no const of it).
                    let p = &self.prov.refs.corpus.parsed;
                    let (t0, t1) =
                        (p.ast.tok_lo.as_slice()[dn as usize] as usize, p.ast.tok_hi.as_slice()[dn as usize] as usize);
                    let toks: Vec<String> = (t0..t1).map(|t| p.tok_text(t)).collect();
                    concorde_ty::const_expr::eval(&toks).ok_or("a discriminant that does not evaluate")? as u128
                };
            }
            out.push(next & mask);
            next = next.wrapping_add(1);
        }
        Ok(out)
    }

    /// The part of `body` (a body's return type) at the position of the opaque `op` in `decl` (its declared one).
    fn opaque_at(&mut self, decl: u32, body: u32, op: u32) -> Option<u32> {
        if decl == 0 || decl & CONST_TAG != 0 || self.tcx().arg_flags(decl) & tf::HAS_OPAQUE == 0 {
            return None;
        }
        let e = self.ent(decl);
        if e[0] == tk::ALIAS_OPAQUE {
            return (e[1] == op).then_some(body);
        }
        if body == 0 || body & CONST_TAG != 0 || self.tkind(body) != e[0] {
            return None;
        }
        let (mut dk, mut bk) = (vec![], vec![]);
        self.tcx().kids(decl, &mut dk);
        self.tcx().kids(body, &mut bk);
        if dk.len() != bk.len() {
            return None;
        }
        dk.into_iter().zip(bk).find_map(|(d, b)| self.opaque_at(d, b, op))
    }

    pub fn norm(&mut self, s: u32) -> R<u32> {
        let s = self.reveal(s)?;
        if s == 0 || s & CONST_TAG != 0 || self.tcx().arg_flags(s) & (tf::HAS_PROJ | tf::HAS_OPAQUE) == 0 {
            return Ok(s);
        }
        let sol = self.lc.tcx.solver.normalize(s, 0);
        match sol.ans.status {
            Status::Ok | Status::Rigid if sol.ans.term != u32::MAX && sol.ans.term != 0 => {
                // A projection may name an opaque type (`<{fn f} as AsyncFnOnce<()>>::CallOnceFuture` of an `async
                // fn` is its future): revealed too.
                let t = self.lc.tcx.solver.term(&sol);
                if t != s && t & CONST_TAG == 0 && self.tcx().arg_flags(t) & tf::HAS_OPAQUE != 0 {
                    return self.norm(t);
                }
                Ok(t)
            }
            st => {
                // Cold path: if `s` contains a `FN_DEF` whose signature returns an `ALIAS_OPAQUE`, another shard may
                // have revealed that opaque into `s` before this shard's `Solver` ever saw it. Seed `reveal_opaque`
                // on this shard's `Solver` deterministically and retry on `s`.
                let mut seen = FxSet::default();
                if self.seed_fn_def_opaques(s, &mut seen) {
                    let sol = self.lc.tcx.solver.normalize(s, 0);
                    if matches!(sol.ans.status, Status::Ok | Status::Rigid)
                        && sol.ans.term != u32::MAX
                        && sol.ans.term != 0
                    {
                        let t = self.lc.tcx.solver.term(&sol);
                        if t != s && t & CONST_TAG == 0 && self.tcx().arg_flags(t) & tf::HAS_OPAQUE != 0 {
                            return self.norm(t);
                        }
                        return Ok(t);
                    }
                }
                // Fallback if an impl header mentions the unrevealed opaque `O` directly.
                if let Some(alt) = self.unreveal_fn_def_ty(s) {
                    let sol = self.lc.tcx.solver.normalize(alt, 0);
                    if sol.ans.status == Status::Ok && sol.ans.term != u32::MAX && sol.ans.term != 0 {
                        let t = self.lc.tcx.solver.term(&sol);
                        let t = self.reveal(t)?;
                        if t != s && t & CONST_TAG == 0 && self.tcx().arg_flags(t) & (tf::HAS_PROJ | tf::HAS_OPAQUE) != 0 {
                            return self.norm(t);
                        }
                        return Ok(t);
                    }
                }
                Err(format!("cannot normalize {}: {st:?}", self.show(s)))
            }
        }
    }

    fn collect_opaques(&mut self, t: u32, out: &mut Vec<u32>, seen: &mut FxSet<u32>) {
        if t == 0 || t & CONST_TAG != 0 || !seen.insert(t) || self.tcx().arg_flags(t) & tf::HAS_OPAQUE == 0 {
            return;
        }
        if self.tkind(t) == tk::ALIAS_OPAQUE {
            out.push(t);
            return;
        }
        let mut kids = vec![];
        self.tcx().kids(t, &mut kids);
        for k in kids {
            self.collect_opaques(k, out, seen);
        }
    }

    /// Seeds `Solver::reveal_opaque` on this shard for every `FN_DEF` reachable in `t` whose declared signature
    /// (`w.ty_of`) returns an `ALIAS_OPAQUE`, making shard-local resolution/normalization/layout independent of
    /// lowering order. Returns `true` if any opaque was revealed.
    fn seed_fn_def_opaques(&mut self, t: u32, seen: &mut FxSet<u32>) -> bool {
        if t == 0 || t & CONST_TAG != 0 || !seen.insert(t) {
            return false;
        }
        let mut seeded = false;
        if self.tkind(t) == tk::FN_DEF {
            let e = self.ent(t);
            let sig = self.w.ty_of.get(e[1] as usize).copied().unwrap_or(0);
            if sig != 0 && sig & CONST_TAG == 0 && self.tcx().arg_flags(sig) & tf::HAS_OPAQUE != 0 {
                let fargs = self.list(e[2]);
                let sig = self.tcx().subst(sig, &fargs);
                let (mut ops, mut oseen) = (vec![], FxSet::default());
                self.collect_opaques(sig, &mut ops, &mut oseen);
                for o in ops {
                    if let Ok(h) = self.reveal(o) {
                        seeded = true;
                        if h != o {
                            self.seed_fn_def_opaques(h, seen);
                        }
                    }
                }
            }
        }
        let mut kids = vec![];
        self.tcx().kids(t, &mut kids);
        for k in kids {
            seeded |= self.seed_fn_def_opaques(k, seen);
        }
        seeded
    }

    /// Collects `(revealed_hidden, opaque)` pairs for every `FN_DEF` reachable in `t` whose declared signature
    /// (`w.ty_of`) returns an `ALIAS_OPAQUE`, so the solver can match `w.ty_of[f]` against unrevealed `O`.
    fn fn_def_opaque_pairs(&mut self, t: u32, pairs: &mut Vec<(u32, u32)>, seen: &mut FxSet<u32>) {
        if t == 0 || t & CONST_TAG != 0 || !seen.insert(t) {
            return;
        }
        if self.tkind(t) == tk::FN_DEF {
            let e = self.ent(t);
            let sig = self.w.ty_of.get(e[1] as usize).copied().unwrap_or(0);
            if sig != 0 && sig & CONST_TAG == 0 && self.tcx().arg_flags(sig) & tf::HAS_OPAQUE != 0 {
                let fargs = self.list(e[2]);
                let sig = self.tcx().subst(sig, &fargs);
                let (mut ops, mut oseen) = (vec![], FxSet::default());
                self.collect_opaques(sig, &mut ops, &mut oseen);
                for o in ops {
                    if let Ok(h) = self.reveal(o)
                        && h != o
                        && !pairs.iter().any(|&(ph, _)| ph == h)
                    {
                        pairs.push((h, o));
                        self.fn_def_opaque_pairs(h, pairs, seen);
                    }
                }
            }
        }
        let mut kids = vec![];
        self.tcx().kids(t, &mut kids);
        for k in kids {
            self.fn_def_opaque_pairs(k, pairs, seen);
        }
    }

    fn replace_ty_pairs(&mut self, t: u32, pairs: &[(u32, u32)]) -> u32 {
        if t == 0 || t & CONST_TAG != 0 {
            return t;
        }
        if let Some(&(_, o)) = pairs.iter().find(|&&(h, _)| h == t) {
            return o;
        }
        let mut kids = vec![];
        self.tcx().kids(t, &mut kids);
        if kids.is_empty() {
            return t;
        }
        let mut changed = false;
        let mut new = Vec::with_capacity(kids.len());
        for k in kids {
            let nk = self.replace_ty_pairs(k, pairs);
            changed |= nk != k;
            new.push(nk);
        }
        if changed { self.tcx().rebuild(t, &new) } else { t }
    }

    fn unreveal_fn_def_ty(&mut self, t: u32) -> Option<u32> {
        let (mut pairs, mut seen) = (vec![], FxSet::default());
        self.fn_def_opaque_pairs(t, &mut pairs, &mut seen);
        if pairs.is_empty() {
            return None;
        }
        let alt = self.replace_ty_pairs(t, &pairs);
        (alt != t).then_some(alt)
    }

    /// Cold fallback for `Cx::resolve_instance` when `reveal` replaced a nested opaque `O` (returned by a `FN_DEF`'s
    /// unrevealed `w.ty_of`) with its hidden type `H`, causing `F: FnMut(..) -> U` bounds (e.g. `FlatMap`) to mismatch.
    pub(crate) fn resolve_instance_uncached(&mut self, item: u32, args: &[u32]) -> concorde_ty::solve_cpu::Instance {
        use concorde_ty::solve_cpu::Instance;
        let inst = self.lc.tcx.solver.resolve_instance(item, args, 0);
        if !matches!(inst, Instance::Unresolved(..)) {
            return inst;
        }
        let try_alt = |cx: &mut Self, alt: &[u32]| -> Option<Instance> {
            let mut r = cx.lc.tcx.solver.resolve_instance(item, alt, 0);
            if matches!(r, Instance::Unresolved(..)) {
                return None;
            }
            match &mut r {
                Instance::Item { args: rargs, .. } | Instance::Shim { args: rargs, .. } => {
                    for x in rargs.iter_mut() {
                        if let Ok(rev) = cx.reveal(*x) {
                            *x = rev;
                        }
                    }
                }
                Instance::Virtual { .. } | Instance::Unresolved(..) => {}
            }
            Some(r)
        };
        // Seed `Solver::reveal_opaque` for every `FN_DEF` in `args` whose signature returns an `ALIAS_OPAQUE` so any
        // shard resolves `FlatMap`/`Flatten`/`Vec::from_iter` deterministically regardless of worklist order.
        let mut seeded = false;
        let mut seen = FxSet::default();
        for &a in args {
            seeded |= self.seed_fn_def_opaques(a, &mut seen);
        }
        if seeded && let Some(r) = try_alt(self, args) {
            return r;
        }
        // Pass 1: rewrite only individual args that contain a `FN_DEF` returning an opaque (avoids touching unrelated args).
        let mut all_pairs = vec![];
        let mut per_arg = args.to_vec();
        let mut per_changed = false;
        for a in &mut per_arg {
            let (mut pairs, mut seen) = (vec![], FxSet::default());
            self.fn_def_opaque_pairs(*a, &mut pairs, &mut seen);
            if !pairs.is_empty() {
                let alt = self.replace_ty_pairs(*a, &pairs);
                if alt != *a {
                    *a = alt;
                    per_changed = true;
                }
                for p in pairs {
                    if !all_pairs.iter().any(|&(ph, _)| ph == p.0) {
                        all_pairs.push(p);
                    }
                }
            }
        }
        if per_changed && let Some(r) = try_alt(self, &per_arg) {
            return r;
        }
        if !all_pairs.is_empty() && args.len() > 1 {
            let cross: Vec<u32> = args.iter().map(|&a| self.replace_ty_pairs(a, &all_pairs)).collect();
            if cross != per_arg && cross != args && let Some(r) = try_alt(self, &cross) {
                return r;
            }
        }
        inst
    }

    /// How many of the arguments `args` of `def` rustc's printers show: without the trailing ones equal to their
    /// defaults (`own_args_no_defaults`; the mangler's `own_args`).
    fn own_args(&mut self, def: u32, args: &[u32]) -> usize {
        let f = self.f;
        let mut end = args.len();
        let Some(pds) = f.param_defs.get(&def) else { return end };
        while end > 0 {
            let i = (end - 1) as u32;
            let Some(&pd) = pds.iter().find(|&&d| f.param_index.get(&d) == Some(&i)) else { break };
            let Some(&dt) = f.param_default.get(&pd) else { break };
            if self.lc.tcx.solver.tcx.subst(dt, args) != args[end - 1] {
                break;
            }
            end -= 1;
        }
        end
    }

    /// `std::any::type_name::<t>()`: `show` with fn items as their paths and closures, coroutines and `async` blocks
    /// as rustc names them (`krate::f<u8>::{{closure}}`, one level per enclosing closure-like expression; the by-move
    /// future of an `async` closure that is not `FnOnce` adds `::{{call_once}}`).
    pub fn type_name(&mut self, t: u32) -> String {
        self.type_name_at(t, 0)
    }

    /// `type_name` within `depth` owners' names (a closure's owner names its arguments).
    fn type_name_at(&mut self, t: u32, depth: u32) -> String {
        let mut info: FxMap<u32, (String, u32, bool)> = FxMap::default();
        // ADT types whose trailing arguments equal their defaults: how many to print.
        let mut own: FxMap<u32, usize> = FxMap::default();
        let mut stack = vec![t];
        let mut kids = vec![];
        let mut seen = 0;
        while let Some(x) = stack.pop() {
            seen += 1;
            if x == 0 || x & CONST_TAG != 0 || seen > 4096 || info.contains_key(&x) {
                continue;
            }
            if self.tkind(x) == tk::CLOSURE {
                let def = self.ent(x)[1];
                if let Some(&(owner, node)) = self.sess.closures.get(&def)
                    && let Ok(tb) = self.body_of(owner)
                {
                    let b = &tb.body;
                    let mut levels = 1;
                    let mut p = b.parent[node as usize];
                    while p != concorde_check::ast::NONE {
                        levels += concorde_check::coroutine::is_closure_like(b, p) as u32;
                        p = b.parent[p as usize];
                    }
                    let once = self.tcx().coro_of(x).is_some_and(|c| c.cl == concorde_ty::consts::coro::CL_MOVE)
                        && self.coro_upvars(x).first().is_some_and(|&c| {
                            let l = self.ent(c)[2];
                            let a = self.list(l);
                            a.len() >= 3 && a[a.len() - 3] != ty::INT0 + 2
                        });
                    let l = self.ent(x)[2];
                    let a = self.list(l);
                    let args = a[..a.len().saturating_sub(3)].to_vec();
                    let name = self.owner_name(owner, &args, depth);
                    info.insert(x, (name, levels, once));
                }
            }
            if self.tkind(x) == tk::ADT {
                let e = self.ent(x);
                let args = self.list(e[2]).to_vec();
                let n = self.own_args(e[1], &args);
                if n < args.len() {
                    own.insert(x, n);
                }
                // A type declared in a method's body: named through the impl, as a fn there is
                // (`krate::main::Wrap<&()>::get::Info`).
                if let Some(name) = self.impl_item_name(e[1], &args, depth) {
                    info.insert(x, (name, 0, false));
                }
            }
            // A fn item under an impl: rustc names the impl by its self type (`krate::S<u8>::m`, a fn declared in
            // a method `krate::S<_>::m::f`).
            if self.tkind(x) == tk::FN_DEF {
                let (def, l) = (self.ent(x)[1], self.ent(x)[2]);
                let args = self.list(l).to_vec();
                if let Some(name) = self.impl_item_name(def, &args, depth) {
                    info.insert(x, (name, 0, false));
                }
            }
            kids.clear();
            self.tcx().kids(x, &mut kids);
            stack.extend(kids.iter().copied());
        }
        let f = self.f;
        let view = self.lc.tcx.solver.tcx.view();
        let names = |id: u32| info.get(&id).cloned();
        let own_args = |id: u32| own.get(&id).copied();
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            concorde_ty::print::Printer::new(view, f).rust_names(&names).own_args(&own_args).ty(t)
        }))
        .unwrap_or_else(|_| format!("type#{t}"))
    }

    fn fmt_type_args(&mut self, args: &[u32], depth: u32) -> String {
        if args.is_empty() {
            return String::new();
        }
        let v: Vec<String> = args.iter().map(|&a| self.type_name_at(a, depth + 1)).collect();
        format!("<{}>", v.join(", "))
    }

    fn impl_head_name(&mut self, self_ty: u32, trait_def: u32, tref: u32, subst: &[u32], depth: u32) -> String {
        let st = self.tcx().subst(self_ty, subst);
        let head = self.type_name_at(st, depth + 1);
        if trait_def != concorde_ty::consts::NONE && tref != 0 {
            let tl = self.tcx().list(tref).to_vec();
            let ta = self.tcx().subst_all(&tl, subst);
            let targs = self.fmt_type_args(ta.get(1..).unwrap_or(&[]), depth);
            return format!("<{head} as {}{targs}>", self.path(trait_def));
        }
        head
    }

    fn impl_item_name(&mut self, def: u32, args: &[u32], depth: u32) -> Option<String> {
        let mut chain = vec![def];
        let mut p = self.w.parent(def);
        if p != concorde_ty::consts::UNSET && p != concorde_ty::consts::NONE && self.w.kind(p) == dk::TRAIT {
            let n = (self.w.gen_total[p as usize] as usize).min(args.len());
            let self_name = self.type_name_at(*args.first()?, depth + 1);
            let (targs, own) = (self.fmt_type_args(&args[1..n], depth), self.fmt_type_args(&args[n..], depth));
            return Some(format!("<{self_name} as {}{targs}>::{}{own}", self.path(p), self.name_of(def)));
        }
        for _ in 0..16 {
            if p == concorde_ty::consts::UNSET || p == concorde_ty::consts::NONE || self.w.kind(p) == dk::MOD {
                return None;
            }
            if self.w.kind(p) == dk::IMPL {
                break;
            }
            chain.push(p);
            p = self.w.parent(p);
        }
        if self.w.kind(p) != dk::IMPL { return None; }
        if chain.len() == 1 { return Some(self.owner_name(def, args, depth)); }
        let (self_ty, trait_def, tref) = self.w.impls.iter().find(|r| r.def == p).map(|r| (r.self_ty, r.trait_def, r.tref))?;
        let infer = self.tcx().mk(tk::INFER, 0, 0);
        let holes = vec![infer; self.w.gen_total[p as usize] as usize];
        let mut head = self.impl_head_name(self_ty, trait_def, tref, &holes, depth);
        for &d in chain.iter().rev() {
            head.push_str("::");
            head.push_str(&self.name_of(d));
        }
        head.push_str(&self.fmt_type_args(args, depth));
        Some(head)
    }

    fn owner_name(&mut self, def: u32, args: &[u32], depth: u32) -> String {
        if depth > 8 {
            return self.path(def);
        }
        let parent = self.w.parent(def);
        let imp = (parent != concorde_ty::consts::UNSET && self.w.kind(parent) == dk::IMPL)
            .then(|| self.w.impls.iter().find(|r| r.def == parent).map(|r| (r.self_ty, r.trait_def, r.tref)))
            .flatten();
        let Some((self_ty, trait_def, tref)) = imp else {
            let k = if parent == concorde_ty::consts::UNSET { u32::MAX } else { self.w.kind(parent) };
            if !matches!(k, dk::IMPL | dk::TRAIT) && let Some(name) = self.impl_item_name(def, args, depth) {
                return name;
            }
            return format!("{}{}", self.path(def), self.fmt_type_args(args, depth));
        };
        let np = (self.w.gen_total[parent as usize] as usize).min(args.len());
        let head = self.impl_head_name(self_ty, trait_def, tref, &args[..np], depth);
        format!("{head}::{}{}", self.name_of(def), self.fmt_type_args(&args[np..], depth))
    }

    pub fn show(&mut self, t: u32) -> String {
        let f = self.f;
        let view = self.lc.tcx.solver.tcx.view();
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| concorde_ty::print::Printer::new(view, f).ty(t)))
            .unwrap_or_else(|_| format!("type#{t}"))
    }

    fn cache_tl(&mut self, t: u32, l: concorde_layout::L) -> Rc<TL> {
        let sc = match l.backend_repr {
            BackendRepr::Scalar(s) => Some(prim_ir(s.primitive())),
            _ => None,
        };
        let x = Rc::new(TL { ty: t, size: l.size as u32, align: l.align as u32, l, sc });
        self.tls.insert(t, x.clone());
        x
    }

    pub fn tl(&mut self, t: u32) -> R<Rc<TL>> {
        if let Some(x) = self.tls.get(&t) {
            return Ok(x.clone());
        }
        let k = self.tkind(t);
        let compound = matches!(k, tk::ADT | tk::TUPLE | tk::ARRAY | tk::SLICE | tk::CLOSURE);
        // Fast-path: frozen base types already in shared `LayoutTable` with clean ADT shapes.
        if self.coro.placeholders.is_empty()
            && let Some(i) = self.lc.tcx.shared_index(t)
            && let Some(l) = self.lc.table.as_ref().and_then(|tb| tb.get(i).cloned())
        {
            let clean = !compound
                || (self.tcx().coro_of(t).is_none()
                    && self
                        .sh
                        .clean_shapes
                        .get()
                        .and_then(|cs| cs.get(i))
                        .is_some_and(|s| s.load(std::sync::atomic::Ordering::Acquire) == 1));
            if clean {
                self.lc.insert_cached(t, l.clone());
                return Ok(self.cache_tl(t, l));
            }
        }
        if compound {
            self.fix_shapes(t)?;
            self.measure_coros(t)?;
        }
        // `&[]` whose element type the checker left open (`[_; 0]`): zero bytes, strictest alignment.
        if k == tk::ARRAY {
            let e = self.ent(t);
            let len = self.list(e[2]);
            if self.tkind(e[1]) == tk::INFER && len.len() >= 3 && len[0] == concorde_ty::consts::ck::VALUE && len[2] == 0 {
                let z = self.tcx().mk(tk::ARRAY, ty::UINT0 + 4, e[2]);
                let x = self.tl(z)?;
                self.tls.insert(t, x.clone());
                return Ok(x);
            }
        }
        // 64-stripe canonical layout cache strictly for shard-local monomorphized ADTs (`t >= shared_below`).
        let mut canon_ok = false;
        if k == tk::ADT
            && self.coro.placeholders.is_empty()
            && self.lc.tcx.shared_index(t).is_none()
            && self.lc.tcx.unpat(t) == t
            && let Some(p) = self.shares()
            && self.tcx().coro_of(t).is_none()
        {
            let (mut buf, mut again) = (std::mem::take(&mut self.canon_buf), std::mem::take(&mut self.canon_again));
            canon_ok = crate::canon::canon_ty_into(&self.lc.tcx.solver.tcx, p, t, &mut buf, &mut again);
            (self.canon_buf, self.canon_again) = (buf, again);
            if canon_ok && let Some(l) = self.sh.canon_layouts.get(&self.canon_buf) {
                self.lc.insert_cached(t, l.clone());
                return Ok(self.cache_tl(t, l));
            }
        }
        let l = match self.lc.layout_of(t) {
            Ok(l) => l,
            Err(e) => {
                let mut seen = FxSet::default();
                if self.seed_fn_def_opaques(t, &mut seen) {
                    self.lc.layout_of(t).map_err(|e2| format!("layout of {}: {e2:?}", self.show(t)))?
                } else {
                    return Err(format!("layout of {}: {e:?}", self.show(t)));
                }
            }
        };
        if canon_ok && self.coro.placeholders.is_empty() {
            self.sh.canon_layouts.put(&self.canon_buf, l.clone());
        }
        if !self.coro.placeholders.is_empty() {
            self.coro.placeholder_tls.push(t);
        }
        Ok(self.cache_tl(t, l))
    }

    /// `(pointee, mutable)` of a reference or raw pointer.
    pub fn pointee(&mut self, t: u32) -> Option<u32> {
        match self.tkind(t) {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => Some(self.ent(t)[1]),
            _ => None,
        }
    }

    /// The pointee of a `Box<T, A>`.
    pub fn box_inner(&mut self, t: u32) -> Option<u32> {
        if self.tkind(t) != tk::ADT || self.ent(t)[1] != self.sess.lang.boxed {
            return None;
        }
        self.targs(t).first().copied()
    }

    /// Whether pointers to `t` carry metadata (slices, `str`, `dyn`).
    pub fn is_unsized(&mut self, t: u32) -> bool {
        match self.tkind(t) {
            tk::SLICE | tk::STR | tk::DYN => true,
            tk::ADT | tk::TUPLE => self.tl(t).map(|x| !x.l.is_sized()).unwrap_or(false),
            _ => false,
        }
    }

    pub fn is_fat(&mut self, ptr_ty: u32) -> bool {
        match self.pointee(ptr_ty) {
            Some(p) => self.is_unsized(p),
            None => false,
        }
    }

    pub fn kind_of(&mut self, t: u32) -> Kind<u32> {
        self.lc.tcx.kind(t)
    }

    #[inline]
    fn shared_flag(&self, sh_idx: Option<usize>, known: u8, val: u8) -> Option<bool> {
        let v = self.sh.needs_drop.get()?.get(sh_idx?)?.load(std::sync::atomic::Ordering::Relaxed);
        (v & known != 0).then(|| v & val != 0)
    }

    #[inline]
    fn set_shared_flag(&self, sh_idx: Option<usize>, known: u8, val: u8, r: bool) {
        if let Some(slot) = sh_idx.and_then(|i| self.sh.needs_drop.get()?.get(i)) {
            slot.fetch_or(known | if r { val } else { 0 }, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether `t` is `Freeze` (contains no `UnsafeCell`), lock-free cached for frozen base types on `Shared`.
    pub fn freeze(&mut self, t: u32) -> bool {
        if matches!(
            self.tkind(t),
            tk::BOOL
                | tk::CHAR
                | tk::INT
                | tk::UINT
                | tk::FLOAT
                | tk::STR
                | tk::REF
                | tk::REF_MUT
                | tk::PTR_CONST
                | tk::PTR_MUT
                | tk::FN_DEF
                | tk::FN_PTR
                | tk::NEVER
        ) {
            return true;
        }
        let sh_idx = self.lc.tcx.shared_index(t);
        if let Some(r) = self.shared_flag(sh_idx, 1 << 4, 1 << 5) {
            return r;
        }
        let r = match self.kind_of(t) {
            Kind::Adt(a) => !a.special_no_niche && a.variants.iter().flatten().all(|&f| self.freeze(f)),
            Kind::Tuple(v) | Kind::Closure(v) => v.iter().all(|&f| self.freeze(f)),
            Kind::Array(e, _) => self.freeze(e),
            _ => true,
        };
        self.set_shared_flag(sh_idx, 1 << 4, 1 << 5, r);
        r
    }

    /// Whether the unsized tail of `t` is a trait object (its alignment is known only from the vtable).
    pub fn dyn_tail(&mut self, t: u32) -> bool {
        let mut t = t;
        for _ in 0..64 {
            match self.kind_of(t) {
                Kind::Dyn => return true,
                Kind::Adt(a) if a.variants.len() == 1 && !a.variants[0].is_empty() => {
                    t = *a.variants[0].last().unwrap()
                }
                Kind::Tuple(v) if !v.is_empty() => t = *v.last().unwrap(),
                _ => return false,
            }
        }
        false
    }

    /// `(IR type, signed)` of an integer-like type (`expr_ops::int_info`).
    pub fn tint(&mut self, t: u32) -> Option<(u8, bool)> {
        let (kd, e) = (self.tkind(t), self.ent(t));
        crate::expr_ops::int_info(kd, e)
    }

    /// The IR type of `f32` and `f64` (`f16` is `half.rs`'s; `f128` has no arithmetic here).
    pub fn tfloat(&mut self, t: u32) -> Option<u8> {
        if self.tkind(t) != tk::FLOAT {
            return None;
        }
        match self.ent(t)[1] {
            1 => Some(TY_F32),
            2 => Some(TY_F64),
            _ => None,
        }
    }

    pub fn is_scalar_ty(&mut self, t: u32) -> bool {
        matches!(self.tkind(t), tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::PTR_CONST | tk::PTR_MUT)
    }

    /// The index of variant `d` in its enum; 0 for any other def.
    pub fn variant_of_def(&self, d: u32) -> usize {
        if self.w.kind(d) == dk::VARIANT {
            let en = self.w.parent(d);
            self.f.variants.get(&en).and_then(|v| v.iter().position(|&x| x == d)).unwrap_or(0)
        } else {
            0
        }
    }

    /// Whether `t` is `Copy`, lock-free cached across all shards for frozen base types on `Shared`.
    pub fn is_copy(&mut self, t: u32) -> bool {
        match self.tkind(t) {
            tk::BOOL
            | tk::CHAR
            | tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::REF
            | tk::PTR_CONST
            | tk::PTR_MUT
            | tk::FN_DEF
            | tk::FN_PTR
            | tk::NEVER => return true,
            tk::REF_MUT | tk::STR | tk::SLICE | tk::DYN => return false,
            _ => {}
        }
        let sh_idx = self.lc.tcx.shared_index(t);
        if let Some(r) = self.shared_flag(sh_idx, 1 << 2, 1 << 3) {
            return r;
        }
        let copy = self.w.lang_def[concorde_ty::solve_cpu::consts::lk::COPY as usize - 1];
        let r = self.lc.tcx.solver.eval(copy, &[t], 0).ans.status == Status::Ok;
        self.set_shared_flag(sh_idx, 1 << 2, 1 << 3, r);
        r
    }

    /// Does dropping a value of `t` run any code? Checks primitive fast-path and lock-free `Shared` base-type bitset first.
    pub fn needs_drop(&mut self, t: u32) -> bool {
        match self.tkind(t) {
            tk::BOOL
            | tk::CHAR
            | tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::STR
            | tk::REF
            | tk::REF_MUT
            | tk::PTR_CONST
            | tk::PTR_MUT
            | tk::FN_DEF
            | tk::FN_PTR
            | tk::NEVER => return false,
            tk::DYN => return true,
            _ => {}
        }
        let sh_idx = self.lc.tcx.shared_index(t);
        if let Some(r) = self.shared_flag(sh_idx, 1 << 0, 1 << 1) {
            return r;
        }
        if let Some(&r) = self.nd.get(&t) {
            return r;
        }
        self.nd.insert(t, false);
        let r = match self.kind_of(t) {
            Kind::Dyn => true,
            Kind::Array(e, n) => n != Some(0) && self.needs_drop(e),
            Kind::Slice(e) => self.needs_drop(e),
            Kind::Tuple(v) | Kind::Closure(v) => v.into_iter().any(|x| self.needs_drop(x)),
            Kind::Coroutine(..) => true,
            Kind::Adt(a) => {
                let e = self.ent(t);
                if self.f.paths.get(e[1] as usize).is_some_and(|p| p == "core::mem::manually_drop::ManuallyDrop") {
                    false
                } else {
                    self.has_drop_impl(t) || a.variants.iter().flatten().any(|&x| self.needs_drop(x))
                }
            }
            _ => false,
        };
        self.nd.insert(t, r);
        self.set_shared_flag(sh_idx, 1 << 0, 1 << 1, r);
        r
    }

    pub fn has_drop_impl(&mut self, t: u32) -> bool {
        let drop_tr = self.w.lang_def[concorde_ty::solve_cpu::consts::lk::DROP as usize - 1];
        if drop_tr == u32::MAX {
            return false;
        }
        let sol = self.lc.tcx.solver.select(drop_tr, &[t], 0);
        sol.ans.status == Status::Ok
    }
}
