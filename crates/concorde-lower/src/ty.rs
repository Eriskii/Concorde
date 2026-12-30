//! Type queries over the solver's interner: substitution, normalization, layout classes, drop needs.

use crate::R;
use crate::cx::Cx;
use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_codegen::opcodes::*;
use concorde_layout::TyCx;
use concorde_layout::abi::{Integer, Primitive};
use concorde_layout::data::BackendRepr;
use concorde_layout::tycx::Kind;
use concorde_resolve::consts::{dk, res};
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
        if t <= ty::UNIT {
            return Ok(t);
        }
        let s = if args.is_empty() || (t & CONST_TAG == 0 && self.tcx().arg_flags(t) & tf::HAS_PARAM == 0) {
            t
        } else {
            self.tcx().subst(t, args)
        };
        let s = if s != 0 && s & CONST_TAG == 0 && self.tcx().arg_flags(s) & (tf::HAS_PROJ | tf::HAS_OPAQUE) != 0 {
            self.norm(s)?
        } else {
            s
        };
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
            // Arguments that still carry type parameters (e.g. generic ADT fields in `reveal_field_opaques`) are only
            // revealed here and normalized once monomorphized.
            let args: Vec<u32> = self
                .list(e[2])
                .into_iter()
                .map(|a| {
                    if a != 0 && a & CONST_TAG == 0 && self.tcx().arg_flags(a) & tf::HAS_PARAM != 0 {
                        self.reveal(a)
                    } else {
                        self.norm(a)
                    }
                })
                .collect::<R<_>>()?;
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
                    let hidden = self.hidden_opaque(g, Some(dout), &tb, e[1])?;
                    let h = self.tcx().subst(hidden, &ga);
                    let r = self.reveal(h)?;
                    return Ok(record(self, r));
                }
            }
            let tb = self.body_of(f)?;
            let hidden = self.hidden_opaque(f, decl_out, &tb, e[1])?;
            let h = self.tcx().subst(hidden, &args);
            let r = self.reveal(h)?;
            let r = if r != 0
                && r & CONST_TAG == 0
                && self.tcx().arg_flags(r) & (tf::HAS_PROJ | tf::HAS_PARAM) == tf::HAS_PROJ
            {
                self.norm(r).unwrap_or(r)
            } else {
                r
            };
            return Ok(record(self, r));
        }
        let mut kids = vec![];
        self.tcx().kids(t, &mut kids);
        let new: Vec<u32> = kids.into_iter().map(|k| self.reveal(k)).collect::<R<_>>()?;
        Ok(self.tcx().rebuild(t, &new))
    }

    fn hidden_opaque(&mut self, f: u32, decl_out: Option<u32>, tb: &TypedBody, op: u32) -> R<u32> {
        let ret = tb.ret;
        if let Some(d) = decl_out {
            if let Some(h) = self.opaque_at(d, ret, op).or_else(|| self.async_output_opaque(d, ret, op)) {
                return Ok(h);
            }
            // ATPIT (`impl Trait for Foo { type IntoIter = impl Iterator<...>; fn into_iter(self) -> Self::IntoIter }`):
            // `decl_out` holds `<Self as Trait>::IntoIter` (`ALIAS_PROJ`), whose sibling `ASSOC_TY` in the same `IMPL`
            // holds `ALIAS_OPAQUE(op, ...)`.
            if d & CONST_TAG == 0 && self.tcx().arg_flags(d) & tf::HAS_PROJ != 0 {
                let expanded = self.expand_impl_assoc_opaques(f, d);
                if expanded != d
                    && let Some(h) = self.opaque_at(expanded, ret, op)
                {
                    return Ok(h);
                }
            }
        }
        // Body-defined TAIT (`#[define_opaque(T)]` where `T` appears in a struct field, constructor arg, or param
        // rather than directly in `decl_out`, e.g. `ObligationForest::new` defining `ObligationTreeIdGenerator`).
        if let Some(h) = self.opaque_in_body(f, tb, op) {
            return Ok(h);
        }
        if decl_out.is_none_or(|d| d & CONST_TAG == 0 && self.tcx().arg_flags(d) & tf::HAS_OPAQUE != 0) {
            Ok(ret)
        } else {
            Err(format!("cannot find hidden type for opaque def {op} in def {f}"))
        }
    }

    fn expand_impl_assoc_opaques(&mut self, f: u32, t: u32) -> u32 {
        let w = self.w;
        expand_impl_assoc_opaques_in(w, self.tcx(), f, t)
    }

    fn opaque_in_body(&mut self, f: u32, tb: &TypedBody, op: u32) -> Option<u32> {
        let (w, facts) = (self.w, self.f);
        opaque_in_body_in(w, facts, self.tcx(), f, tb, op)
    }

    /// Single-pass ADT table preparation: reveals field opaques (`reveal_field_opaques`) and evaluates const-eval
    /// enum discriminants (`fix_discriminants`) in ONE scan over `table().adts` before the lowering shards share it.
    pub fn prepare_adt_table(&mut self) -> R<()> {
        let mut op_todo: Vec<(u32, usize, usize, u32)> = vec![];
        let mut discr_todo: Vec<u32> = vec![];
        for (&def, info) in self.lc.tcx.table().adts.iter() {
            if info.kind == concorde_layout::AdtKind::Enum
                && matches!(&info.discrs, Err(e) if e == "discriminant needs const evaluation")
            {
                discr_todo.push(def);
            }
            for (vi, v) in info.variants.iter().enumerate() {
                for (fi, f) in v.iter().enumerate() {
                    if let concorde_layout::Field::Ty(t) = *f
                        && t != 0
                        && t & CONST_TAG == 0
                        && self.lc.tcx.solver.tcx.arg_flags(t) & tf::HAS_OPAQUE != 0
                    {
                        op_todo.push((def, vi, fi, t));
                    }
                }
            }
        }
        if op_todo.is_empty() && discr_todo.is_empty() {
            return Ok(());
        }
        op_todo.sort_unstable();
        let mut op_done = Vec::with_capacity(op_todo.len());
        for (def, vi, fi, t) in op_todo {
            if let Ok(r) = self.reveal(t) {
                op_done.push((def, vi, fi, r));
            }
        }
        discr_todo.sort_unstable();
        let mut discr_done = Vec::with_capacity(discr_todo.len());
        for def in discr_todo {
            if let Ok(v) = self.discriminants(def) {
                discr_done.push((def, v));
            }
        }
        if op_done.is_empty() && discr_done.is_empty() {
            return Ok(());
        }
        let Some(table) = self.lc.tcx.table_mut() else { return Err("the ADT table is shared already".into()) };
        for (def, vi, fi, r) in op_done {
            if let Some(f) = table.adts.get_mut(&def).and_then(|a| a.variants.get_mut(vi)).and_then(|v| v.get_mut(fi)) {
                *f = concorde_layout::Field::Ty(r);
            }
        }
        for (def, v) in discr_done {
            if let Some(a) = table.adts.get_mut(&def) {
                a.discrs = Ok(v);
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

    /// The discriminant bits of each variant of enum `def` (`prepare_adt_table`).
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
        let vars: &[u32] = self.f.variants.get(&def).ok_or("enum without variants")?;
        let prov = self.need_prov("enum_discrs")?;
        let dump = prov.dump;
        let mut out = Vec::with_capacity(vars.len());
        let mut next: u128 = 0;
        for &v in vars {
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
                    let p = &self.need_prov("enum_discrs_lit")?.refs.corpus.parsed;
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
        opaque_at_in(self.tcx(), decl, body, op)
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
                // Cold path: if `s` contains an unevaluated const generic arg (e.g. `<BitsImpl<HASH_WIDTH> as Bits>::Store`
                // where `HASH_WIDTH` is a `const` / `const fn` item), evaluate its const args first and retry normalization.
                if let Ok(s2) = self.eval_consts(s, &[])
                    && s2 != s
                {
                    return self.norm(s2);
                }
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

    /// Seeds `Solver::reveal_opaque` on this shard for every `FN_DEF` and `CLOSURE` reachable in `t` whose declared
    /// signature (`w.ty_of`) returns an `ALIAS_OPAQUE` (or references another `FN_DEF`/`CLOSURE` that does), making
    /// shard-local resolution/normalization/layout independent of lowering order. Returns `true` if any opaque was
    /// revealed.
    fn seed_fn_def_opaques(&mut self, t: u32, seen: &mut FxSet<u32>) -> bool {
        if t == 0 || t & CONST_TAG != 0 || !seen.insert(t) {
            return false;
        }
        let mut seeded = false;
        let kind = self.tkind(t);
        if kind == tk::ALIAS_OPAQUE {
            if let Ok(h) = self.reveal(t) {
                seeded = true;
                if h != t {
                    self.seed_fn_def_opaques(h, seen);
                }
            }
        }
        if matches!(kind, tk::FN_DEF | tk::CLOSURE) {
            let e = self.ent(t);
            let sig = self.w.ty_of.get(e[1] as usize).copied().unwrap_or(0);
            if sig != 0 && sig & CONST_TAG == 0 {
                let has_opaque = self.tcx().arg_flags(sig) & tf::HAS_OPAQUE != 0;
                if has_opaque || kind == tk::CLOSURE {
                    let fargs = self.list(e[2]);
                    let sig = self.tcx().subst(sig, &fargs);
                    if has_opaque || self.tcx().arg_flags(sig) & tf::HAS_OPAQUE != 0 {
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
                    if kind == tk::CLOSURE {
                        seeded |= self.seed_fn_def_opaques(sig, seen);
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

    /// Collects `(revealed_hidden, opaque)` pairs for every `FN_DEF` and `CLOSURE` reachable in `t` whose declared
    /// signature (`w.ty_of`) returns an `ALIAS_OPAQUE`, so the solver can match `w.ty_of[f]` against unrevealed `O`.
    fn fn_def_opaque_pairs(&mut self, t: u32, pairs: &mut Vec<(u32, u32)>, seen: &mut FxSet<u32>) {
        if t == 0 || t & CONST_TAG != 0 || !seen.insert(t) {
            return;
        }
        let kind = self.tkind(t);
        if kind == tk::ALIAS_OPAQUE {
            if let Ok(h) = self.reveal(t)
                && h != t
                && !pairs.iter().any(|&(ph, _)| ph == h)
            {
                pairs.push((h, t));
                self.fn_def_opaque_pairs(h, pairs, seen);
            }
        }
        if matches!(kind, tk::FN_DEF | tk::CLOSURE) {
            let e = self.ent(t);
            let sig = self.w.ty_of.get(e[1] as usize).copied().unwrap_or(0);
            if sig != 0 && sig & CONST_TAG == 0 {
                let has_opaque = self.tcx().arg_flags(sig) & tf::HAS_OPAQUE != 0;
                if has_opaque || kind == tk::CLOSURE {
                    let fargs = self.list(e[2]);
                    let sig = self.tcx().subst(sig, &fargs);
                    if has_opaque || self.tcx().arg_flags(sig) & tf::HAS_OPAQUE != 0 {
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
                    if kind == tk::CLOSURE {
                        self.fn_def_opaque_pairs(sig, pairs, seen);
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
        if matches!(inst, Instance::Unresolved(Status::Ambig, _))
            && let Some(r) = self.resolve_const_ambig_impl(item, args)
        {
            return r;
        }
        inst
    }

    /// Cold fallback when `Solver::resolve_instance` returns `Status::Ambig` because multiple concrete impl headers
    /// carry unevaluated `const fn` / `const` array-length expressions (e.g. `brotli-decompressor`'s
    /// `impl HuffmanTable for [HuffmanCode; LITERAL_TABLE_WINDOW]` vs `[HuffmanCode; INSERT_COPY_TABLE_WINDOW]`):
    /// evaluates each monomorphic candidate impl's `tref` via `eval_consts` and selects the unique exact match.
    fn resolve_const_ambig_impl(&mut self, item: u32, args: &[u32]) -> Option<concorde_ty::solve_cpu::Instance> {
        use concorde_ty::consts::{NONE, UNSET};
        use concorde_ty::index::iflag;
        use concorde_ty::solve_cpu::{Instance, consts::dyf};

        let parent = self.w.parent(item);
        if parent == UNSET || self.w.kind(parent) != dk::TRAIT {
            return None;
        }
        let ntr = self.w.gen_total.get(parent as usize).copied().unwrap_or(0) as usize;
        if ntr == 0 || args.len() < ntr {
            return None;
        }
        let seg = self.w.tseg.get(parent as usize).copied().filter(|s| s[0] != NONE)?;
        let lo = seg[0] as usize;
        let hi = seg[2] as usize;
        let exact_hi = if seg[1] == NONE { hi } else { seg[1] as usize };
        if exact_hi < hi {
            // Blanket impls exist for this trait; do not override genuine ambiguity.
            return None;
        }
        let eval_args: Vec<u32> = args[..ntr].iter().map(|&a| self.eval_consts(a, &[]).unwrap_or(a)).collect();
        let self_kind = self.tkind(eval_args[0]);
        let mut saw_uneval_impl = false;
        let mut matched: Option<u32> = None;
        for j in lo..exact_hi {
            let rec = self.w.tent[j][2] as usize;
            let im = self.w.impls[rec];
            if im.reservation || im.flags & (iflag::ERROR | iflag::NEG) != 0 {
                continue;
            }
            if self.w.gen_total.get(im.def as usize).copied().unwrap_or(0) != 0 {
                if self.tkind(im.self_ty) == self_kind {
                    return None;
                }
                continue;
            }
            if self.tkind(im.self_ty) != self_kind {
                continue;
            }
            let tref = self.list(im.tref);
            if tref.len() != ntr {
                continue;
            }
            let Ok(et) = tref.iter().map(|&a| self.eval_consts(a, &[])).collect::<R<Vec<_>>>() else {
                continue;
            };
            if et != tref {
                saw_uneval_impl = true;
            }
            if et == eval_args {
                if matched.is_some() {
                    return None;
                }
                matched = Some(im.def);
            }
        }
        if !saw_uneval_impl {
            return None;
        }
        let imp_def = matched?;
        if let Some(leaf) = self.w.assoc_like(imp_def, item) {
            Some(Instance::Item { def: leaf, args: args[ntr..].to_vec() })
        } else if self.w.flags(item) & dyf::HAS_VALUE != 0 {
            Some(Instance::Item { def: item, args: args.to_vec() })
        } else {
            None
        }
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
                if let Some((owner, node)) = self.sess.closure(def)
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
        if t <= ty::UNIT {
            self.prim_tls[t as usize] = Some(x.clone());
        } else {
            self.tls.insert(t, x.clone());
            self.tl_fast[crate::cx::tl_fast_idx(t)] = (t, Some(x.clone()));
        }
        x
    }

    #[inline]
    pub fn tl(&mut self, t: u32) -> R<Rc<TL>> {
        if t <= ty::UNIT {
            if let Some(x) = &self.prim_tls[t as usize] {
                return Ok(x.clone());
            }
        } else {
            let idx = crate::cx::tl_fast_idx(t);
            let slot = &self.tl_fast[idx];
            if slot.0 == t
                && let Some(x) = &slot.1
            {
                return Ok(x.clone());
            }
            if let Some(x) = self.tls.get(&t) {
                let x = x.clone();
                self.tl_fast[idx] = (t, Some(x.clone()));
                return Ok(x);
            }
        }
        self.tl_slow(t)
    }

    fn tl_slow(&mut self, t: u32) -> R<Rc<TL>> {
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
        // 64-stripe canonical layout cache strictly for clean shard-local monomorphized ADTs (`t >= shared_below`):
        // only ADTs with zero fixed shapes and zero reachable coroutines are cached here, so a hit skips both
        // `prepare_compound_layout` and `layout_of` and marks `shapes_seen` + `coro.seen` so outer ADTs stop here too.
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
                self.shapes_seen.insert(t);
                self.coro.seen.insert(t, ());
                self.lc.insert_cached(t, l.clone());
                return Ok(self.cache_tl(t, l));
            }
        }
        let (any_fixed, any_coro) = if compound { self.prepare_compound_layout(t)? } else { (false, false) };
        // `&[]` whose element type the checker left open (`[_; 0]`): zero bytes, strictest alignment.
        if k == tk::ARRAY {
            let e = self.ent(t);
            if self.tkind(e[1]) == tk::INFER {
                let is_zero_len = {
                    let len = self.tcx().list(e[2]);
                    len.len() >= 3 && len[0] == concorde_ty::consts::ck::VALUE && len[2] == 0
                };
                if is_zero_len {
                    let z = self.tcx().mk(tk::ARRAY, ty::UINT0 + 4, e[2]);
                    let x = self.tl(z)?;
                    self.tls.insert(t, x.clone());
                    self.tl_fast[crate::cx::tl_fast_idx(t)] = (t, Some(x.clone()));
                    return Ok(x);
                }
            }
        }
        let l = match self.lc.layout_of(t) {
            Ok(l) => l,
            Err(e) => {
                // Evict stale speculative `Err(Unsupported(...))` entries (e.g. an unmeasured coroutine or
                // unevaluated const array length probed earlier behind `&T`/`Box<T>` by `I-05b`) before falling
                // back to opaque-type seeding.
                let retried = if matches!(e, concorde_layout::LayoutError::Unsupported(_)) {
                    self.lc.clear_cache();
                    self.lc.layout_of(t)
                } else {
                    Err(e)
                };
                match retried {
                    Ok(l) => l,
                    Err(e1) => {
                        let mut seen = FxSet::default();
                        if self.seed_fn_def_opaques(t, &mut seen) {
                            self.lc.clear_cache();
                            if compound {
                                for &s in &seen {
                                    self.shapes_seen.remove(&s);
                                    self.coro.seen.remove(&s);
                                }
                                self.shapes_seen.remove(&t);
                                self.coro.seen.remove(&t);
                                self.prepare_compound_layout(t)?;
                            }
                            self.lc.layout_of(t).map_err(|e2| format!("layout of {}: {e2:?}", self.show(t)))?
                        } else {
                            return Err(format!("layout of {}: {e1:?}", self.show(t)));
                        }
                    }
                }
            }
        };
        if canon_ok && !any_fixed && !any_coro && self.coro.placeholders.is_empty() {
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
        if self.tkind(t) != tk::ADT {
            return None;
        }
        let e = self.ent(t);
        if e[1] != self.sess.lang.boxed {
            return None;
        }
        self.tcx().list(e[2]).first().copied()
    }

    /// Whether pointers to `t` carry metadata (slices, `str`, `dyn`; `extern type` tails have thin pointers).
    pub fn is_unsized(&mut self, t: u32) -> bool {
        match self.tkind(t) {
            tk::SLICE | tk::STR | tk::DYN => true,
            tk::ADT | tk::TUPLE => {
                use crate::shared::tf_bit::{UNSIZED_KNOWN as KNOWN, UNSIZED_VAL as VAL};
                let sh_idx = self.lc.tcx.shared_index(t);
                if let Some(r) = self.shared_flag(sh_idx, KNOWN, VAL) {
                    return r;
                }
                if sh_idx.is_none()
                    && let Some(r) = self.local_flag(t, KNOWN, VAL)
                {
                    return r;
                }
                let Ok(x) = self.tl(t) else {
                    return false;
                };
                let r = !x.l.is_sized() && !self.foreign_tail(t);
                if self.coro.placeholders.is_empty() {
                    if sh_idx.is_some() {
                        self.set_shared_flag(sh_idx, KNOWN, VAL, r);
                    } else {
                        self.set_local_flag(t, KNOWN, VAL, r);
                    }
                }
                r
            }
            _ => false,
        }
    }

    pub fn is_fat(&mut self, ptr_ty: u32) -> bool {
        match self.pointee(ptr_ty) {
            Some(p) => self.is_unsized(p),
            None => false,
        }
    }

    #[inline]
    pub(crate) fn field_has_uneval(&mut self, f: u32) -> bool {
        let f = self.lc.tcx.unpat(f);
        if f < ty::N_PRESEEDED || f == u32::MAX || f & CONST_TAG != 0 || (f as usize) >= self.tcx().n_ents() {
            return false;
        }
        !matches!(self.tkind(f), tk::FN_PTR | tk::FN_DEF) && self.has_uneval(f)
    }

    pub fn kind_of(&mut self, t: u32) -> Kind<u32> {
        let k = self.lc.tcx.kind(t);
        if let Kind::Adt(ref a) = k
            && !self.shapes_seen.contains(&t)
            && !self.shapes_fixing.contains(&t)
            && !self
                .sh
                .clean_shapes
                .get()
                .and_then(|cs| cs.get(t as usize))
                .is_some_and(|s| s.load(std::sync::atomic::Ordering::Acquire) == 1)
            && a.variants.iter().flatten().any(|&f| self.field_has_uneval(f))
        {
            self.shapes_fixing.push(t);
            let ok = self.prepare_compound_layout(t).is_ok();
            self.shapes_fixing.pop();
            if ok {
                return self.lc.tcx.kind(t);
            }
        }
        k
    }

    #[inline]
    pub(crate) fn shared_flag(&self, sh_idx: Option<usize>, known: u16, val: u16) -> Option<bool> {
        let v = self.sh.needs_drop.get()?.get(sh_idx?)?.load(std::sync::atomic::Ordering::Relaxed);
        (v & known != 0).then(|| v & val != 0)
    }

    #[inline]
    pub(crate) fn set_shared_flag(&self, sh_idx: Option<usize>, known: u16, val: u16, r: bool) {
        if let Some(slot) = sh_idx.and_then(|i| self.sh.needs_drop.get()?.get(i)) {
            slot.fetch_or(known | if r { val } else { 0 }, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn local_flag(&self, t: u32, known: u16, val: u16) -> Option<bool> {
        let &v = self.nd.get(&t)?;
        (v & known != 0).then(|| v & val != 0)
    }

    #[inline]
    pub(crate) fn set_local_flag(&mut self, t: u32, known: u16, val: u16, r: bool) {
        let bits = known | if r { val } else { 0 };
        self.nd.entry(t).and_modify(|v| *v = (*v & !val) | bits).or_insert(bits);
    }

    /// Whether `t` is `Freeze` (contains no `UnsafeCell` / `UnsafePinned` and no unknown interior mutability such as
    /// `dyn Trait`, `extern type`, coroutines, or unresolved types), cached lock-free for frozen base types on `Shared`
    /// and per-shard in `self.nd` for shard-local monomorphized types.
    pub fn freeze(&mut self, t: u32) -> bool {
        self.freeze_rec(t, 0)
    }

    fn freeze_rec(&mut self, t: u32, depth: u32) -> bool {
        if depth > 64 {
            return false;
        }
        if is_inert_prim_tk(self.tkind(t)) {
            return true;
        }
        use crate::shared::tf_bit::{FREEZE_KNOWN as KNOWN, FREEZE_VAL as VAL};
        let sh_idx = self.lc.tcx.shared_index(t);
        if let Some(r) = self.shared_flag(sh_idx, KNOWN, VAL) {
            return r;
        }
        if sh_idx.is_none()
            && let Some(r) = self.local_flag(t, KNOWN, VAL)
        {
            return r;
        }
        let r = match self.kind_of(t) {
            Kind::Bool
            | Kind::Char
            | Kind::Int(..)
            | Kind::Float(..)
            | Kind::Never
            | Kind::Str
            | Kind::FnPtr
            | Kind::FnDef
            | Kind::Ref(_)
            | Kind::RawPtr(_) => true,
            Kind::Adt(a) => !a.special_no_niche && a.variants.iter().flatten().all(|&f| self.freeze_rec(f, depth + 1)),
            Kind::Tuple(v) | Kind::Closure(v) => v.iter().all(|&f| self.freeze_rec(f, depth + 1)),
            Kind::Array(e, len) => len == Some(0) || self.freeze_rec(e, depth + 1),
            Kind::Slice(e) => self.freeze_rec(e, depth + 1),
            Kind::Pat(base, _) => self.freeze_rec(base, depth + 1),
            Kind::Dyn | Kind::Foreign | Kind::Coroutine(..) | Kind::Bad(_) => false,
        };
        if sh_idx.is_some() {
            self.set_shared_flag(sh_idx, KNOWN, VAL, r);
        } else {
            self.set_local_flag(t, KNOWN, VAL, r);
        }
        r
    }

    /// Whether `t` is guaranteed `Unpin` and free of `UnsafePinned` / `PhantomPinned` / coroutines / `dyn Trait` /
    /// `extern type`, making `&mut t` and `Box<t>` sound for Rust `noalias` metadata (`PARAM_NOALIAS`).
    pub fn unpin_safe(&mut self, t: u32) -> bool {
        self.unpin_safe_rec(t, 0)
    }

    fn unpin_safe_rec(&mut self, t: u32, depth: u32) -> bool {
        if depth > 64 {
            return false;
        }
        if is_inert_prim_tk(self.tkind(t)) {
            return true;
        }
        use crate::shared::tf_bit::{UNPIN_KNOWN as KNOWN, UNPIN_VAL as VAL};
        let sh_idx = self.lc.tcx.shared_index(t);
        if let Some(r) = self.shared_flag(sh_idx, KNOWN, VAL) {
            return r;
        }
        if sh_idx.is_none()
            && let Some(r) = self.local_flag(t, KNOWN, VAL)
        {
            return r;
        }
        let r = match self.kind_of(t) {
            Kind::Bool
            | Kind::Char
            | Kind::Int(..)
            | Kind::Float(..)
            | Kind::Never
            | Kind::Str
            | Kind::FnPtr
            | Kind::FnDef
            | Kind::Ref(_)
            | Kind::RawPtr(_) => true,
            Kind::Adt(a) => {
                let pinned_marker = self.tkind(t) == tk::ADT && {
                    let def = self.ent(t)[1];
                    let pp = *self.sh.phantom_pinned_def.get_or_init(|| self.f.lookup("core::marker::PhantomPinned"));
                    let up = *self
                        .sh
                        .unsafe_pinned_def
                        .get_or_init(|| self.f.lookup("core::pin::unsafe_pinned::UnsafePinned"));
                    (pp != u32::MAX && def == pp) || (up != u32::MAX && def == up)
                };
                !pinned_marker && a.variants.iter().flatten().all(|&f| self.unpin_safe_rec(f, depth + 1))
            }
            Kind::Tuple(v) | Kind::Closure(v) => v.iter().all(|&f| self.unpin_safe_rec(f, depth + 1)),
            Kind::Array(e, len) => len == Some(0) || self.unpin_safe_rec(e, depth + 1),
            Kind::Slice(e) => self.unpin_safe_rec(e, depth + 1),
            Kind::Pat(base, _) => self.unpin_safe_rec(base, depth + 1),
            Kind::Dyn | Kind::Foreign | Kind::Coroutine(..) | Kind::Bad(_) => false,
        };
        if sh_idx.is_some() {
            self.set_shared_flag(sh_idx, KNOWN, VAL, r);
        } else {
            self.set_local_flag(t, KNOWN, VAL, r);
        }
        r
    }

    /// Whether the unsized tail of `t` is a non-ZST slice (`[E]` with `size(E) > 0`) or `str`.
    fn unsized_tail_non_zst(&mut self, mut t: u32) -> bool {
        for _ in 0..32 {
            match self.kind_of(t) {
                Kind::Str => return true,
                Kind::Slice(e) => return self.tl(e).is_ok_and(|tl| tl.size > 0),
                Kind::Adt(a) if a.kind == concorde_layout::tycx::AdtKind::Struct && !a.variants[0].is_empty() => {
                    t = *a.variants[0].last().unwrap()
                }
                Kind::Tuple(v) if !v.is_empty() => t = *v.last().unwrap(),
                _ => return false,
            }
        }
        false
    }

    /// Whether pointee `pt` has non-zero addressable size (false for ZSTs, `[()]`, `dyn Trait`, `extern type`).
    pub fn pointee_non_zst(&mut self, pt: u32) -> bool {
        match self.kind_of(pt) {
            Kind::Str => true,
            Kind::Slice(e) => self.tl(e).is_ok_and(|tl| tl.size > 0),
            Kind::Dyn | Kind::Foreign | Kind::Bad(_) => false,
            _ => {
                !self.dyn_tail(pt)
                    && !self.foreign_tail(pt)
                    && self
                        .tl(pt)
                        .is_ok_and(|tl| tl.size > 0 || (tl.l.is_unsized() && self.unsized_tail_non_zst(pt)))
            }
        }
    }

    /// Computes a 64-bit per-8B-word `Freeze` bitmask covering byte offsets `[0 .. 512)` of a `!Freeze` pointee `pt`
    /// (bit `k` is `1` iff all 8 bytes `[8*k .. 8*k+8)` lie strictly within `pt`'s sized prefix with zero overlap
    /// with any `UnsafeCell`/`UnsafePinned`/non-freeze enum/union/slice/dyn/foreign/coroutine field).
    pub fn word_freeze_mask(&mut self, pt: u32) -> u64 {
        if let Some(&m) = self.word_freeze_cache.get(&pt) {
            return m;
        }
        let m = compute_word_freeze_mask_with(self, pt);
        self.word_freeze_cache.insert(pt, m);
        m
    }

    /// Classifies an incoming Rust pointer parameter `(t, abi, tl)` into `(noalias, readonly, word_freeze_mask)`:
    /// - `&T` (or single-non-ZST-field `Struct` wrapper around `&T`, e.g. `Interned`/`Ty`) with non-ZST `T: Freeze`
    ///   -> `(true, true, 0)`.
    /// - `&T` (or single-non-ZST-field `Struct` wrapper around `&T`, e.g. `TyCtxt<'tcx>` -> `&GlobalCtxt`) where `T`
    ///   is `!Freeze` -> `(false, false, word_freeze_mask(T))` (`bit k` = `[8*k..8*k+8)` strictly `Freeze`).
    /// - `&mut T` (direct, non-ZST `T: Unpin`-safe) or `Box<T, ZstAlloc>` (non-ZST `T: Unpin`-safe) -> `(true, false, 0)`.
    /// - Raw pointers (`*const`/`*mut`), `dyn Trait`, `Pin`, `MaybeUninit`, `ManuallyDrop`, `Option<&T>`, and ZST
    ///   pointees -> `(false, false, 0)`.
    pub fn ptr_param_attrs_full(&mut self, t: u32, abi: crate::abi::Abi, tl: &TL) -> (bool, bool, u64) {
        classify_ptr_param_full_with(self, t, abi, crate::nonnull::word0_nonzero(tl), tl.size)
    }

    /// Whether unsubstituted type `t` mentions any generic parameter index present in `erased_mask`.
    pub fn ty_mentions_erased_param(&mut self, t: u32, erased_mask: u32) -> bool {
        ty_mentions_erased_param_in(self.tcx(), t, erased_mask)
    }

    /// Whether the unsized tail of `t` is an `extern type` (`Kind::Foreign`), whose pointers are thin.
    pub fn foreign_tail(&mut self, mut t: u32) -> bool {
        for _ in 0..64 {
            match self.kind_of(t) {
                Kind::Foreign => return true,
                Kind::Adt(a) if a.kind == concorde_layout::tycx::AdtKind::Struct && !a.variants[0].is_empty() => {
                    t = *a.variants[0].last().unwrap()
                }
                Kind::Tuple(v) if !v.is_empty() => t = *v.last().unwrap(),
                _ => return false,
            }
        }
        false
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

    /// Builds the exact set of ADT defs that have an impl of `trait_def` in `w.tseg[trait_def]`. Returns `None` if any
    /// blanket or unnormalized/alias self-type impl exists (triggering exact fallback to `solver`).
    fn build_adt_impl_set(&self, trait_def: u32) -> Option<concorde_cpu::FxSet<u32>> {
        adt_impl_set_in(self.w, &self.lc.tcx.solver.tcx, trait_def)
    }

    /// Whether `t` is `Copy`, cached lock-free across all shards for frozen base types on `Shared` and per-shard in
    /// `self.nd` for shard-local monomorphized types.
    pub fn is_copy(&mut self, t: u32) -> bool {
        let k = self.tkind(t);
        if matches!(k, tk::REF_MUT | tk::STR | tk::SLICE | tk::DYN | tk::FOREIGN) {
            return false;
        }
        if is_inert_prim_tk(k) {
            return true;
        }
        use crate::shared::tf_bit::{COPY_KNOWN as KNOWN, COPY_VAL as VAL, DROP_KNOWN, DROP_VAL};
        let sh_idx = self.lc.tcx.shared_index(t);
        if let Some(r) = self.shared_flag(sh_idx, KNOWN, VAL) {
            return r;
        }
        if sh_idx.is_none()
            && let Some(r) = self.local_flag(t, KNOWN, VAL)
        {
            return r;
        }
        // Any type already known to need drop cannot be `Copy` (`E0184`).
        let known_drop =
            self.shared_flag(sh_idx, DROP_KNOWN, DROP_VAL).or_else(|| sh_idx.is_none().then(|| self.local_flag(t, DROP_KNOWN, DROP_VAL)).flatten());
        let copy = self.w.lang_def[concorde_ty::solve_cpu::consts::lk::COPY as usize - 1];
        let r = if known_drop == Some(true) || copy == u32::MAX {
            false
        } else if k == tk::TUPLE {
            let lid = self.ent(t)[1];
            let elts = self.list(lid);
            elts.into_iter().all(|x| self.is_copy(x))
        } else if k == tk::CLOSURE {
            if self.tcx().coro_of(t).is_some() {
                false
            } else {
                let lid = self.ent(t)[2];
                self.tcx().list(lid).last().copied().is_some_and(|up| self.is_copy(up))
            }
        } else if k == tk::ADT {
            let adt_def = self.ent(t)[1];
            if self
                .sh
                .copy_adts
                .get_or_init(|| self.build_adt_impl_set(copy))
                .as_ref()
                .is_some_and(|set| !set.contains(&adt_def))
            {
                false
            } else {
                self.lc.tcx.solver.eval(copy, &[t], 0).ans.status == Status::Ok
            }
        } else {
            self.lc.tcx.solver.eval(copy, &[t], 0).ans.status == Status::Ok
        };
        if sh_idx.is_some() {
            self.set_shared_flag(sh_idx, KNOWN, VAL, r);
        } else {
            self.set_local_flag(t, KNOWN, VAL, r);
        }
        r
    }

    /// Does dropping a value of `t` run any code? Checks primitive fast-path and lock-free `Shared` base-type bitset first.
    pub fn needs_drop(&mut self, t: u32) -> bool {
        let k = self.tkind(t);
        if is_inert_prim_tk(k) {
            return false;
        }
        if k == tk::DYN {
            return true;
        }
        use crate::shared::tf_bit::{COPY_KNOWN, COPY_VAL, DROP_KNOWN as KNOWN, DROP_VAL as VAL};
        let sh_idx = self.lc.tcx.shared_index(t);
        if let Some(r) = self.shared_flag(sh_idx, KNOWN, VAL) {
            return r;
        }
        if let Some(r) = self.local_flag(t, KNOWN, VAL) {
            return r;
        }
        // Any type already known to be `Copy` never needs drop (`E0184`).
        let known_copy =
            self.shared_flag(sh_idx, COPY_KNOWN, COPY_VAL).or_else(|| sh_idx.is_none().then(|| self.local_flag(t, COPY_KNOWN, COPY_VAL)).flatten());
        if known_copy == Some(true) {
            self.set_local_flag(t, KNOWN, VAL, false);
            self.set_shared_flag(sh_idx, KNOWN, VAL, false);
            return false;
        }
        self.set_local_flag(t, KNOWN, VAL, false);
        let r = match k {
            tk::CLOSURE if self.tcx().coro_of(t).is_some() => true,
            tk::SLICE => {
                let elem = self.ent(t)[1];
                self.needs_drop(elem)
            }
            tk::ARRAY => {
                let elem = self.ent(t)[1];
                if !self.needs_drop(elem) {
                    false
                } else if let Kind::Array(e, n) = self.kind_of(t) {
                    n != Some(0) && self.needs_drop(e)
                } else {
                    false
                }
            }
            tk::TUPLE => {
                let lid = self.ent(t)[1];
                let elts = self.list(lid);
                elts.into_iter().any(|x| self.needs_drop(x))
            }
            tk::ADT => {
                let adt_def = self.ent(t)[1];
                let md = *self.sh.manually_drop_def.get_or_init(|| self.f.lookup("core::mem::manually_drop::ManuallyDrop"));
                if md != u32::MAX && adt_def == md {
                    false
                } else if self.has_drop_impl(t) {
                    true
                } else if let Kind::Adt(a) = self.kind_of(t) {
                    a.variants.iter().flatten().any(|&x| self.needs_drop(x))
                } else {
                    false
                }
            }
            _ => match self.kind_of(t) {
                Kind::Dyn => true,
                Kind::Array(e, n) => n != Some(0) && self.needs_drop(e),
                Kind::Slice(e) => self.needs_drop(e),
                Kind::Tuple(v) | Kind::Closure(v) => v.into_iter().any(|x| self.needs_drop(x)),
                Kind::Coroutine(..) => true,
                Kind::Adt(a) => {
                    let e = self.ent(t);
                    let md = *self
                        .sh
                        .manually_drop_def
                        .get_or_init(|| self.f.lookup("core::mem::manually_drop::ManuallyDrop"));
                    if md != u32::MAX && e[1] == md {
                        false
                    } else {
                        self.has_drop_impl(t) || a.variants.iter().flatten().any(|&x| self.needs_drop(x))
                    }
                }
                _ => false,
            },
        };
        self.set_local_flag(t, KNOWN, VAL, r);
        self.set_shared_flag(sh_idx, KNOWN, VAL, r);
        r
    }

    pub fn has_drop_impl(&mut self, t: u32) -> bool {
        let drop_tr = self.w.lang_def[concorde_ty::solve_cpu::consts::lk::DROP as usize - 1];
        if drop_tr == u32::MAX {
            return false;
        }
        if self.tkind(t) == tk::ADT {
            let adt_def = self.ent(t)[1];
            if self
                .sh
                .drop_adts
                .get_or_init(|| self.build_adt_impl_set(drop_tr))
                .as_ref()
                .is_some_and(|set| !set.contains(&adt_def))
            {
                return false;
            }
        }
        let sol = self.lc.tcx.solver.select(drop_tr, &[t], 0);
        sol.ans.status == Status::Ok
    }
}

/// Exact set of ADT defs implementing `trait_def` in `w.tseg[trait_def]`, or `None` if any blanket/alias/param
/// self-type impl exists (requiring full trait-solver fallback).
fn adt_impl_set_in(w: &concorde_ty::solve_cpu::World, tcx: &concorde_ty::solve_cpu::Tcx, trait_def: u32) -> Option<concorde_cpu::FxSet<u32>> {
    if trait_def == u32::MAX {
        return Some(Default::default());
    }
    let Some(seg) = w.tseg.get(trait_def as usize).copied().filter(|s| s[0] != concorde_ty::consts::NONE) else {
        return Some(Default::default());
    };
    if seg[1] != concorde_ty::consts::NONE {
        return None;
    }
    let n_ents = tcx.n_ents();
    let mut set = concorde_cpu::FxSet::default();
    for entry in &w.tent[seg[0] as usize..seg[2] as usize] {
        let self_ty = w.impls[entry[2] as usize].self_ty;
        if self_ty == 0 || self_ty as usize >= n_ents {
            return None;
        }
        let e = tcx.ent(self_ty);
        match e[0] {
            tk::ADT => {
                set.insert(e[1]);
            }
            tk::PARAM
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE
            | tk::INFER
            | tk::ERROR => return None,
            _ => {}
        }
    }
    Some(set)
}

#[inline]
fn is_inert_prim_tk(k: u32) -> bool {
    matches!(
        k,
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
    )
}

fn opaque_at_in(tcx: &Tcx, decl: u32, body: u32, op: u32) -> Option<u32> {
    if decl == 0 || decl & CONST_TAG != 0 || tcx.arg_flags(decl) & tf::HAS_OPAQUE == 0 {
        return None;
    }
    let e = tcx.ent(decl);
    if e[0] == tk::ALIAS_OPAQUE {
        return (e[1] == op).then_some(body);
    }
    if body == 0 || body & CONST_TAG != 0 || tcx.kind(body) != e[0] {
        return None;
    }
    let (mut dk, mut bk) = (vec![], vec![]);
    tcx.kids(decl, &mut dk);
    tcx.kids(body, &mut bk);
    if dk.len() != bk.len() {
        return None;
    }
    dk.into_iter().zip(bk).find_map(|(d, b)| opaque_at_in(tcx, d, b, op))
}

fn contains_opaque_in(tcx: &Tcx, t: u32, op: u32) -> bool {
    if t == 0 || t & CONST_TAG != 0 || tcx.arg_flags(t) & tf::HAS_OPAQUE == 0 {
        return false;
    }
    let e = tcx.ent(t);
    if e[0] == tk::ALIAS_OPAQUE {
        return e[1] == op;
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    kids.into_iter().any(|k| contains_opaque_in(tcx, k, op))
}

/// Replaces `<Self as Trait>::Assoc` (`ALIAS_PROJ`) in an impl method `f`'s declared return type with the impl's
/// own associated type definition when that definition contains an `ALIAS_OPAQUE` (ATPIT).
fn expand_impl_assoc_opaques_in(w: &concorde_ty::solve_cpu::World, tcx: &mut Tcx, f: u32, t: u32) -> u32 {
    if t == 0 || t & CONST_TAG != 0 || tcx.arg_flags(t) & tf::HAS_PROJ == 0 {
        return t;
    }
    let imp = w.parent(f);
    if imp == concorde_ty::consts::UNSET || w.kind(imp) != dk::IMPL {
        return t;
    }
    let e = tcx.ent(t);
    if e[0] == tk::ALIAS_PROJ
        && let Some(impl_item) = w.assoc_like(imp, e[1])
        && let rhs = w.ty_of.get(impl_item as usize).copied().unwrap_or(0)
        && rhs != 0
        && rhs & CONST_TAG == 0
        && tcx.arg_flags(rhs) & tf::HAS_OPAQUE != 0
    {
        return rhs;
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    if kids.is_empty() {
        return t;
    }
    let new: Vec<u32> = kids.iter().map(|&k| expand_impl_assoc_opaques_in(w, tcx, f, k)).collect();
    if new == kids { t } else { tcx.rebuild(t, &new) }
}

/// Extracts the hidden type of a body-defined TAIT `op` from its defining body `tb` when `op` does not appear
/// directly in `f`'s declared return type (parameters, struct-literal field initializers, and call/method args).
fn opaque_in_body_in(
    w: &concorde_ty::solve_cpu::World,
    facts: &concorde_check::facts::Facts,
    tcx: &mut Tcx,
    f: u32,
    tb: &TypedBody,
    op: u32,
) -> Option<u32> {
    let decl = w.ty_of.get(f as usize).copied().unwrap_or(0);
    if decl != 0 && decl & CONST_TAG == 0 && tcx.kind(decl) == tk::FN_PTR {
        let dl = tcx.ent(decl)[1];
        let sig = tcx.list(dl).to_vec();
        let dparams = if sig.len() >= 2 { &sig[1..sig.len() - 1] } else { &[] };
        for (&dparam, &bparam) in dparams.iter().zip(tb.params.iter()) {
            if let Some(h) = opaque_at_in(tcx, dparam, bparam, op)
                && !contains_opaque_in(tcx, h, op)
            {
                return Some(h);
            }
        }
    }
    let b = &tb.body;
    for n in 0..b.len() as u32 {
        match b.kind[n as usize] {
            k::E_STRUCT => {
                let t = tb.ty.get(n as usize).copied().unwrap_or(0);
                if t == 0 || t & CONST_TAG != 0 || tcx.kind(t) != tk::ADT {
                    continue;
                }
                let kids = b.kids(n);
                let Some(&path) = kids.first() else { continue };
                let r = b.res[path as usize];
                let def = match res::class(r) {
                    res::DEF if matches!(w.kind(res::payload(r)), dk::STRUCT | dk::VARIANT | dk::UNION) => {
                        res::payload(r)
                    }
                    _ => match tb.callee.get(&path) {
                        Some(c) => c.0,
                        None => tcx.ent(t)[1],
                    },
                };
                let Some(fields) = facts.fields.get(&def) else { continue };
                if !fields.iter().any(|&fd| {
                    let ft = w.ty_of.get(fd as usize).copied().unwrap_or(0);
                    ft != 0 && ft & CONST_TAG == 0 && tcx.arg_flags(ft) & tf::HAS_OPAQUE != 0
                }) {
                    continue;
                }
                let adt_args = tcx.list(tcx.ent(t)[2]).to_vec();
                let base = if b.flags[n as usize] & k::F_HAS_BASE != 0 { kids.last().copied() } else { None };
                for &c in &kids[1..] {
                    if Some(c) == base || b.kind[c as usize] != k::E_FIELD_INIT {
                        continue;
                    }
                    let Some(fi) = b.field_pos(c, fields, |fd| w.defs[fd as usize].name) else { continue };
                    let raw_fty = w.ty_of.get(fields[fi] as usize).copied().unwrap_or(0);
                    if raw_fty == 0 || raw_fty & CONST_TAG != 0 || tcx.arg_flags(raw_fty) & tf::HAS_OPAQUE == 0 {
                        continue;
                    }
                    let fty = if tcx.arg_flags(raw_fty) & tf::HAS_PARAM == 0 {
                        raw_fty
                    } else {
                        tcx.subst(raw_fty, &adt_args)
                    };
                    let vty = if let Some(v) = b.first_kid(c) {
                        tb.ty.get(v as usize).copied().unwrap_or(0)
                    } else if res::class(b.res[c as usize]) == res::LOCAL {
                        tb.ty.get(res::payload(b.res[c as usize]) as usize).copied().unwrap_or(0)
                    } else {
                        tb.ty.get(c as usize).copied().unwrap_or(0)
                    };
                    if let Some(h) = opaque_at_in(tcx, fty, vty, op)
                        && !contains_opaque_in(tcx, h, op)
                    {
                        return Some(h);
                    }
                }
            }
            k::E_CALL | k::E_METHOD => {
                let kids = b.kids(n);
                let (callee_def, cargs): (u32, Vec<u32>) = if let Some((d, a)) = tb.callee.get(&n) {
                    (*d, a.clone())
                } else if b.kind[n as usize] == k::E_CALL
                    && let Some(&callee_n) = kids.first()
                    && let ct = tb.ty.get(callee_n as usize).copied().unwrap_or(0)
                    && ct != 0
                    && ct & CONST_TAG == 0
                    && tcx.kind(ct) == tk::FN_DEF
                {
                    let ce = tcx.ent(ct);
                    (ce[1], tcx.list(ce[2]).to_vec())
                } else {
                    continue;
                };
                let sig = w.ty_of.get(callee_def as usize).copied().unwrap_or(0);
                if sig == 0 || sig & CONST_TAG != 0 || tcx.kind(sig) != tk::FN_PTR {
                    continue;
                }
                let has_op = tcx.arg_flags(sig) & tf::HAS_OPAQUE != 0
                    || cargs
                        .iter()
                        .any(|&a| a != 0 && a & CONST_TAG == 0 && tcx.arg_flags(a) & tf::HAS_OPAQUE != 0);
                if !has_op {
                    continue;
                }
                let sl = tcx.ent(sig)[1];
                let sig_list = tcx.list(sl).to_vec();
                let params = if sig_list.len() >= 2 { &sig_list[1..sig_list.len() - 1] } else { &[] };
                let arg_nodes: Vec<u32> = if b.kind[n as usize] == k::E_METHOD {
                    kids.into_iter().filter(|&c| b.kind[c as usize] != k::PATH_SEG).collect()
                } else {
                    kids.into_iter().skip(1).collect()
                };
                for (&pty, &arg_n) in params.iter().zip(arg_nodes.iter()) {
                    let pty_sub = if pty == 0 || pty & CONST_TAG != 0 || tcx.arg_flags(pty) & tf::HAS_PARAM == 0 {
                        pty
                    } else {
                        tcx.subst(pty, &cargs)
                    };
                    if pty_sub == 0 || pty_sub & CONST_TAG != 0 || tcx.arg_flags(pty_sub) & tf::HAS_OPAQUE == 0 {
                        continue;
                    }
                    let vty = tb.ty.get(arg_n as usize).copied().unwrap_or(0);
                    if let Some(h) = opaque_at_in(tcx, pty_sub, vty, op)
                        && !contains_opaque_in(tcx, h, op)
                    {
                        return Some(h);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Compact layout info needed by [`compute_word_freeze_mask_with`] to map every field/element byte range `[lo..hi)`.
enum WordFreezeFields {
    Arbitrary(Vec<u64>),
    Array { stride: u64, count: u64 },
    Other,
}

struct WordFreezeLayout {
    size: u64,
    is_unsized: bool,
    uninhabited: bool,
    fields: WordFreezeFields,
}

/// Oracle interface abstracting `Cx` type queries so [`classify_ptr_param_full_with`] and
/// [`compute_word_freeze_mask_with`] run identically in production and standalone soundness unit tests.
trait AliasTyOracle {
    fn tkind(&mut self, t: u32) -> u32;
    fn pointee(&mut self, t: u32) -> Option<u32>;
    fn adt_def_and_args(&mut self, t: u32) -> (u32, Vec<u32>);
    fn boxed_def(&self) -> u32;
    fn pin_def(&self) -> u32;
    fn manually_drop_def(&mut self) -> u32;
    fn kind_of(&mut self, t: u32) -> Kind<u32>;
    fn size_of(&mut self, t: u32) -> Option<u32>;
    fn layout_for_word_freeze(&mut self, t: u32) -> Option<WordFreezeLayout>;
    fn freeze(&mut self, t: u32) -> bool;
    fn unpin_safe(&mut self, t: u32) -> bool;
    fn pointee_non_zst(&mut self, pt: u32) -> bool;
    fn word_freeze_mask(&mut self, pt: u32) -> u64;
}

impl AliasTyOracle for Cx<'_> {
    #[inline]
    fn tkind(&mut self, t: u32) -> u32 {
        Cx::tkind(self, t)
    }
    #[inline]
    fn pointee(&mut self, t: u32) -> Option<u32> {
        Cx::pointee(self, t)
    }
    #[inline]
    fn adt_def_and_args(&mut self, t: u32) -> (u32, Vec<u32>) {
        let e = self.ent(t);
        (e[1], self.list(e[2]))
    }
    #[inline]
    fn boxed_def(&self) -> u32 {
        self.sess.lang.boxed
    }
    #[inline]
    fn pin_def(&self) -> u32 {
        self.sess.lang.pin
    }
    #[inline]
    fn manually_drop_def(&mut self) -> u32 {
        *self.sh.manually_drop_def.get_or_init(|| self.f.lookup("core::mem::manually_drop::ManuallyDrop"))
    }
    #[inline]
    fn kind_of(&mut self, t: u32) -> Kind<u32> {
        Cx::kind_of(self, t)
    }
    #[inline]
    fn size_of(&mut self, t: u32) -> Option<u32> {
        self.tl(t).ok().map(|tl| tl.size)
    }
    fn layout_for_word_freeze(&mut self, t: u32) -> Option<WordFreezeLayout> {
        let tl = self.tl(t).ok()?;
        let fields = match &tl.l.fields {
            concorde_layout::data::FieldsShape::Arbitrary { offsets, .. } => WordFreezeFields::Arbitrary(offsets.clone()),
            concorde_layout::data::FieldsShape::Array { stride, count } => {
                WordFreezeFields::Array { stride: *stride, count: *count }
            }
            _ => WordFreezeFields::Other,
        };
        Some(WordFreezeLayout {
            size: tl.size as u64,
            is_unsized: tl.l.is_unsized(),
            uninhabited: tl.l.uninhabited,
            fields,
        })
    }
    #[inline]
    fn freeze(&mut self, t: u32) -> bool {
        Cx::freeze(self, t)
    }
    #[inline]
    fn unpin_safe(&mut self, t: u32) -> bool {
        Cx::unpin_safe(self, t)
    }
    #[inline]
    fn pointee_non_zst(&mut self, pt: u32) -> bool {
        Cx::pointee_non_zst(self, pt)
    }
    #[inline]
    fn word_freeze_mask(&mut self, pt: u32) -> u64 {
        Cx::word_freeze_mask(self, pt)
    }
}

/// Taints every 8-byte word `k in 0..64` whose byte interval `[8*k .. 8*k+8)` overlaps `[lo .. hi)`.
#[inline]
fn taint_word_range(mut_mask: &mut u64, lo: u64, hi: u64) {
    if hi <= lo || lo >= 512 {
        return;
    }
    let w_lo = (lo / 8) as u32;
    let w_hi = ((hi.min(512) - 1) / 8) as u32;
    let count = w_hi - w_lo + 1;
    let bits = if count >= 64 { u64::MAX } else { ((1u64 << count) - 1) << w_lo };
    *mut_mask |= bits;
}

/// Recursively taints every 8-byte word in `[0 .. 512)` overlapped by any non-`Freeze` byte of `t` placed at `base`.
fn mark_mutable_words_with<O: AliasTyOracle>(o: &mut O, t: u32, base: u64, mut_mask: &mut u64, depth: u32) {
    if base >= 512 || o.freeze(t) {
        return;
    }
    if depth > 32 {
        taint_word_range(mut_mask, base, 512);
        return;
    }
    match o.kind_of(t) {
        Kind::Adt(a) => {
            if a.special_no_niche || a.kind != concorde_layout::tycx::AdtKind::Struct || a.variants.len() != 1 {
                match o.layout_for_word_freeze(t) {
                    Some(lay) if !lay.is_unsized => {
                        taint_word_range(mut_mask, base, base.saturating_add(lay.size));
                    }
                    _ => taint_word_range(mut_mask, base, 512),
                }
                return;
            }
            let Some(lay) = o.layout_for_word_freeze(t) else {
                taint_word_range(mut_mask, base, 512);
                return;
            };
            let WordFreezeFields::Arbitrary(offsets) = lay.fields else {
                taint_word_range(mut_mask, base, 512);
                return;
            };
            if offsets.len() != a.variants[0].len() {
                taint_word_range(mut_mask, base, 512);
                return;
            }
            for (&fty, &foff) in a.variants[0].iter().zip(&offsets) {
                mark_mutable_words_with(o, fty, base.saturating_add(foff), mut_mask, depth + 1);
            }
        }
        Kind::Tuple(fields) | Kind::Closure(fields) => {
            let Some(lay) = o.layout_for_word_freeze(t) else {
                taint_word_range(mut_mask, base, 512);
                return;
            };
            let WordFreezeFields::Arbitrary(offsets) = lay.fields else {
                taint_word_range(mut_mask, base, 512);
                return;
            };
            if offsets.len() != fields.len() {
                taint_word_range(mut_mask, base, 512);
                return;
            }
            for (&fty, &foff) in fields.iter().zip(&offsets) {
                mark_mutable_words_with(o, fty, base.saturating_add(foff), mut_mask, depth + 1);
            }
        }
        Kind::Array(elem, Some(len)) => {
            let Some(lay) = o.layout_for_word_freeze(t) else {
                taint_word_range(mut_mask, base, 512);
                return;
            };
            if let WordFreezeFields::Array { stride, count } = lay.fields
                && count == len
            {
                if stride == 0 {
                    return;
                }
                for i in 0..count {
                    let off = base.saturating_add(i.saturating_mul(stride));
                    if off >= 512 {
                        break;
                    }
                    mark_mutable_words_with(o, elem, off, mut_mask, depth + 1);
                }
            } else {
                taint_word_range(mut_mask, base, 512);
            }
        }
        Kind::Pat(inner, _) => mark_mutable_words_with(o, inner, base, mut_mask, depth + 1),
        Kind::Slice(_) | Kind::Dyn | Kind::Foreign | Kind::Coroutine(..) | Kind::Array(_, None) | Kind::Bad(_) => {
            taint_word_range(mut_mask, base, 512);
        }
        Kind::Bool
        | Kind::Char
        | Kind::Int(..)
        | Kind::Float(..)
        | Kind::Never
        | Kind::Str
        | Kind::FnPtr
        | Kind::FnDef
        | Kind::Ref(_)
        | Kind::RawPtr(_) => {}
    }
}

/// Computes the 64-bit per-8B-word `Freeze` mask (`0..512B`) for a `!Freeze` pointee `pt`.
fn compute_word_freeze_mask_with<O: AliasTyOracle>(o: &mut O, pt: u32) -> u64 {
    let Some(lay) = o.layout_for_word_freeze(pt) else {
        return 0;
    };
    if lay.uninhabited {
        return 0;
    }
    let n_full_words = (lay.size.min(512) / 8) as u32;
    if n_full_words == 0 {
        return 0;
    }
    let valid_mask = if n_full_words >= 64 { u64::MAX } else { (1u64 << n_full_words) - 1 };
    let mut mut_mask = 0u64;
    if lay.is_unsized {
        // Conservatively taint everything from `lay.size` onward in case the unsized tail starts there.
        taint_word_range(&mut mut_mask, lay.size, 512);
    }
    mark_mutable_words_with(o, pt, 0, &mut mut_mask, 0);
    valid_mask & !mut_mask
}

fn classify_ptr_param_full_with<O: AliasTyOracle>(
    o: &mut O,
    t: u32,
    abi: crate::abi::Abi,
    word0_nonzero: bool,
    outer_size: u32,
) -> (bool, bool, u64) {
    if !matches!(abi, crate::abi::Abi::W8 | crate::abi::Abi::W16) || !word0_nonzero {
        return (false, false, 0);
    }
    let mut cur = t;
    for depth in 0..8 {
        match o.tkind(cur) {
            tk::REF => {
                let Some(pt) = o.pointee(cur) else { return (false, false, 0) };
                if o.pointee_non_zst(pt) && o.freeze(pt) {
                    return (true, true, 0);
                }
                let wf = o.word_freeze_mask(pt);
                return (false, false, wf);
            }
            tk::REF_MUT => {
                if depth != 0 {
                    return (false, false, 0);
                }
                let Some(pt) = o.pointee(cur) else { return (false, false, 0) };
                return if o.pointee_non_zst(pt) && o.unpin_safe(pt) {
                    (true, false, 0)
                } else {
                    (false, false, 0)
                };
            }
            tk::ADT => {
                let (def, args) = o.adt_def_and_args(cur);
                let boxed = o.boxed_def();
                if boxed != 0 && def == boxed {
                    let Some(&pt) = args.first() else { return (false, false, 0) };
                    let alloc_zst = args.get(1).is_none_or(|&al| o.size_of(al) == Some(0));
                    return if alloc_zst && o.pointee_non_zst(pt) && o.unpin_safe(pt) {
                        (true, false, 0)
                    } else {
                        (false, false, 0)
                    };
                }
                let pin = o.pin_def();
                if pin != 0 && def == pin {
                    return (false, false, 0);
                }
                let md = o.manually_drop_def();
                if md != u32::MAX && def == md {
                    return (false, false, 0);
                }
                let Kind::Adt(a) = o.kind_of(cur) else { return (false, false, 0) };
                if a.kind != concorde_layout::tycx::AdtKind::Struct || a.special_no_niche || a.variants.len() != 1 {
                    return (false, false, 0);
                }
                let mut sole = None;
                for &f in &a.variants[0] {
                    let Some(fsize) = o.size_of(f) else { return (false, false, 0) };
                    if fsize == 0 {
                        continue;
                    }
                    if sole.is_some() || fsize != outer_size {
                        return (false, false, 0);
                    }
                    sole = Some(f);
                }
                let Some(inner) = sole else { return (false, false, 0) };
                cur = inner;
            }
            _ => return (false, false, 0),
        }
    }
    (false, false, 0)
}

fn ty_mentions_erased_param_in(tcx: &concorde_ty::solve_cpu::Tcx, t: u32, erased_mask: u32) -> bool {
    fn rec(tcx: &concorde_ty::solve_cpu::Tcx, t: u32, erased_mask: u32, depth: u32) -> bool {
        if t == 0 || t == u32::MAX || (t & concorde_ty::consts::CONST_TAG) != 0 || depth > 16 {
            return depth > 16;
        }
        if (t as usize) >= tcx.n_ents() {
            return true;
        }
        let e = tcx.ent(t);
        if e[0] == tk::PARAM {
            return e[1] >= 29 || ((erased_mask >> e[1]) & 1) != 0;
        }
        let mut kids = Vec::new();
        tcx.kids(t, &mut kids);
        kids.into_iter().any(|k| rec(tcx, k, erased_mask, depth + 1))
    }
    rec(tcx, t, erased_mask, 0)
}

#[cfg(test)]
mod tests {
    use super::{expand_impl_assoc_opaques_in, opaque_at_in, opaque_in_body_in};
    use concorde_check::ast::{Body, NONE, k};
    use concorde_check::facts::Facts;
    use concorde_check::typed::TypedBody;
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::{tk, ty};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::world::{DefInfo, NS_TYPE};
    use concorde_ty::solve_cpu::{Tcx, World};

    fn test_tcx() -> Tcx {
        let mut ents = vec![[0u32; 4]; ty::N_PRESEEDED as usize];
        ents[ty::UNIT as usize] = [tk::TUPLE, 0, 0, 0];
        ents[ty::BOOL as usize] = [tk::BOOL, 0, 0, 0];
        ents[ty::UINT0 as usize] = [tk::UINT, 0, 0, 0];
        ents[(ty::UINT0 + 2) as usize] = [tk::UINT, 2, 0, 0]; // u32
        ents[(ty::UINT0 + 5) as usize] = [tk::UINT, 5, 0, 0]; // usize
        Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1)
    }

    fn empty_world(n: usize) -> World {
        let mut w = World::default();
        w.defs = vec![DefInfo::default(); n];
        w.gen_total = vec![0; n];
        w.gen_own = vec![0; n];
        w.ty_of = vec![0; n];
        w.lang = vec![0; n];
        w.dflags = vec![0; n];
        w.pred_first = vec![0; n];
        w.pred_count = vec![0; n];
        w.impl_trait = vec![NONE; n];
        w.tseg = vec![[NONE; 3]; n];
        w
    }

    #[test]
    fn atpit_expands_impl_assoc_proj_in_direct_and_wrapped_returns() {
        let mut tcx = test_tcx();
        let mut w = empty_world(8);
        // Defs: 0=mod, 1=trait IntoIterator, 2=IntoIterator::IntoIter, 3=struct Foo,
        //       4=impl IntoIterator for Foo, 5=impl::IntoIter, 6=impl::into_iter, 7=opaque_def
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: NONE };
        w.defs[1] = DefInfo { kind: dk::TRAIT, parent: 0, name: 1, node: NONE };
        w.defs[2] = DefInfo { kind: dk::ASSOC_TY, parent: 1, name: 10, node: NONE };
        w.defs[3] = DefInfo { kind: dk::STRUCT, parent: 0, name: 2, node: NONE };
        w.defs[4] = DefInfo { kind: dk::IMPL, parent: 0, name: 0, node: NONE };
        w.defs[5] = DefInfo { kind: dk::ASSOC_TY, parent: 4, name: 10, node: NONE };
        w.defs[6] = DefInfo { kind: dk::ASSOC_FN, parent: 4, name: 11, node: NONE };
        w.defs[7] = DefInfo { kind: dk::TY_ALIAS, parent: 6, name: 12, node: NONE };
        w.assoc.insert((4, NS_TYPE | 10), 5);

        let foo_ty = tcx.adt(3, &[]);
        let op_ty = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 7, &[]);
        w.ty_of[5] = op_ty;
        let proj = tcx.alias(2, &[foo_ty]);
        let opt_proj = tcx.adt(3, &[proj]);
        let concrete_iter = ty::UINT0 + 5;
        let opt_concrete = tcx.adt(3, &[concrete_iter]);

        let exp_direct = expand_impl_assoc_opaques_in(&w, &mut tcx, 6, proj);
        assert_eq!(exp_direct, op_ty);
        assert_eq!(opaque_at_in(&tcx, exp_direct, concrete_iter, 7), Some(concrete_iter));

        let exp_wrapped = expand_impl_assoc_opaques_in(&w, &mut tcx, 6, opt_proj);
        assert_eq!(opaque_at_in(&tcx, exp_wrapped, opt_concrete, 7), Some(concrete_iter));
    }

    #[test]
    fn field_defined_tait_extracts_hidden_type_from_struct_literal_and_call_args() {
        let mut tcx = test_tcx();
        let mut w = empty_world(10);
        // Defs: 0=mod, 1=struct Forest<O>, 2=field gen: ALIAS_OPAQUE(5), 3=impl<O> Forest<O>,
        //       4=fn Forest::new() -> Forest<O>, 5=opaque_def, 6=fn take(x: ALIAS_OPAQUE(5))
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: NONE };
        w.defs[1] = DefInfo { kind: dk::STRUCT, parent: 0, name: 1, node: NONE };
        w.defs[2] = DefInfo { kind: dk::FIELD, parent: 1, name: 42, node: NONE };
        w.defs[3] = DefInfo { kind: dk::IMPL, parent: 0, name: 0, node: NONE };
        w.defs[4] = DefInfo { kind: dk::ASSOC_FN, parent: 3, name: 2, node: NONE };
        w.defs[5] = DefInfo { kind: dk::TY_ALIAS, parent: 4, name: 3, node: NONE };
        w.defs[6] = DefInfo { kind: dk::FN, parent: 0, name: 4, node: NONE };

        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let op_ty = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 5, &[]);
        let forest_p0 = tcx.adt(1, &[p0]);
        let concrete_gen = ty::UINT0 + 5; // concrete hidden iterator stand-in
        w.ty_of[2] = op_ty;
        let new_sig_l = tcx.intern_list(&[0, forest_p0]);
        let new_sig = tcx.mk(tk::FN_PTR, new_sig_l, 0);
        w.ty_of[4] = new_sig;
        let take_sig_l = tcx.intern_list(&[0, op_ty, ty::UNIT]);
        let take_sig = tcx.mk(tk::FN_PTR, take_sig_l, 0);
        w.ty_of[6] = take_sig;
        let take_fn_def = tcx.mk_list_ty(tk::FN_DEF, 6, &[]);

        let mut facts = Facts::default();
        facts.fields.insert(1, vec![2]);

        // Case 1: `Forest { gen: concrete_gen }` (mirrors `ObligationForest::<O>::new`).
        let mut body = Body { def: 4, ..Body::default() };
        let n_struct = body.push(k::E_STRUCT, 0, 0, NONE, [0, 0]);
        let n_path = body.push(k::E_PATH, 0, 0, n_struct, [0, 0]);
        body.res[n_path as usize] = res::def(1);
        let n_fi = body.push(k::E_FIELD_INIT, 0, 42, n_struct, [0, 0]);
        let n_val = body.push(k::E_PATH, 0, 0, n_fi, [0, 0]);
        body.size[n_fi as usize] = 2;
        body.size[n_struct as usize] = 4;
        let mut tb = TypedBody { body, def: 4, ty: vec![forest_p0, 0, op_ty, concrete_gen], ret: forest_p0, ..Default::default() };
        assert_eq!(opaque_in_body_in(&w, &facts, &mut tcx, 4, &tb, 5), Some(concrete_gen));

        // Self-referential opaque value must NOT be returned as the hidden type.
        tb.ty[n_val as usize] = op_ty;
        assert_eq!(opaque_in_body_in(&w, &facts, &mut tcx, 4, &tb, 5), None);

        // Case 2: Call-arg defined TAIT (`take(concrete_gen)` via `FN_DEF` on callee node).
        let mut body2 = Body { def: 4, ..Body::default() };
        let n_call = body2.push(k::E_CALL, 0, 0, NONE, [0, 0]);
        let _n_callee = body2.push(k::E_PATH, 0, 0, n_call, [0, 0]);
        let _n_arg = body2.push(k::E_PATH, 0, 0, n_call, [0, 0]);
        body2.size[n_call as usize] = 3;
        let tb2 =
            TypedBody { body: body2, def: 4, ty: vec![ty::UNIT, take_fn_def, concrete_gen], ret: ty::UNIT, ..Default::default() };
        assert_eq!(opaque_in_body_in(&w, &facts, &mut tcx, 4, &tb2, 5), Some(concrete_gen));
    }

    #[test]
    fn adt_impl_set_handles_concrete_blanket_and_alias_impls() {
        use concorde_ty::solve_cpu::world::ImplRec;
        let mut tcx = test_tcx();
        let mut w = empty_world(8);
        let adt_a = tcx.adt(3, &[]);
        let ref_u8 = tcx.mk(tk::REF, ty::UINT0, 0);
        let param_t = tcx.mk(tk::PARAM, 0, 0);
        let mk_impl = |trait_def: u32, self_ty: u32| ImplRec {
            def: 0,
            trait_def,
            self_ty,
            tref: 0,
            flags: 0,
            reservation: false,
            simp: 0,
            node: 0,
        };
        w.impls = vec![
            mk_impl(1, adt_a),   // rec 0: ADT(3)
            mk_impl(1, ref_u8),  // rec 1: &u8 (non-ADT concrete, safely ignored)
            mk_impl(2, param_t), // rec 2: blanket param -> must force fallback
        ];
        // Trait 1: exact impls `[0..2)`, no blanket (`seg[1] == NONE`).
        w.tent = vec![[1, 0, 0], [1, 1, 1], [2, 0, 2]];
        w.tseg[1] = [0, NONE, 2];
        // Trait 2: has non-ADT param self_ty -> returns None.
        w.tseg[2] = [2, NONE, 3];
        // Trait 4: has blanket range (`seg[1] != NONE`) -> returns None.
        w.tseg[4] = [0, 1, 2];

        let set1 = super::adt_impl_set_in(&w, &tcx, 1).expect("concrete trait 1 must produce ADT set");
        assert!(set1.contains(&3));
        assert!(!set1.contains(&5));
        assert!(super::adt_impl_set_in(&w, &tcx, 2).is_none(), "param self_ty must fall back to solver");
        assert!(super::adt_impl_set_in(&w, &tcx, 4).is_none(), "blanket segment must fall back to solver");
        assert!(super::adt_impl_set_in(&w, &tcx, 5).unwrap().is_empty(), "trait with zero impls yields empty set");
    }

    #[test]
    fn wave98_param_noalias_readonly_soundness_matrix() {
        use super::{
            AliasTyOracle, WordFreezeFields, WordFreezeLayout, classify_ptr_param_full_with,
            compute_word_freeze_mask_with, ty_mentions_erased_param_in,
        };
        use crate::FxMap;
        use crate::abi::Abi;
        use concorde_layout::repr::Repr;
        use concorde_layout::tycx::{Adt, AdtKind, Kind};
        use std::rc::Rc;

        // Well-known mock def ids.
        const DEF_BOX: u32 = 1;
        const DEF_PIN: u32 = 2;
        const DEF_MANUALLY_DROP: u32 = 3;
        const DEF_UNSAFE_CELL: u32 = 4;
        const DEF_CELL: u32 = 5;
        const DEF_REFCELL: u32 = 6;
        const DEF_ATOMIC_U64: u32 = 7;
        const DEF_MUTEX: u32 = 8;
        const DEF_UNSAFE_PINNED: u32 = 9;
        const DEF_PHANTOM_PINNED: u32 = 10;
        const DEF_MY_PINNED: u32 = 11;
        const DEF_NONNULL: u32 = 12;
        const DEF_VEC: u32 = 13;
        const DEF_TYS: u32 = 14;
        const DEF_INTERNED: u32 = 15;
        const DEF_MAYBE_UNINIT: u32 = 16;
        const DEF_OPTION: u32 = 17;
        const DEF_WRAP_MUT: u32 = 18;
        const DEF_GLOBAL: u32 = 19;
        const DEF_NONZST_ALLOC: u32 = 20;
        const DEF_CTX: u32 = 21;
        const DEF_TYCTXT: u32 = 22;
        const DEF_SHARED_WORD: u32 = 23;
        const DEF_PACKED_STRADDLE: u32 = 24;
        const DEF_OUTER_CTX: u32 = 25;
        const DEF_WITH_ENUM: u32 = 26;
        const DEF_MUT_UNION: u32 = 27;
        const DEF_WITH_UNION: u32 = 28;
        const DEF_UNSIZED_OK: u32 = 29;
        const DEF_UNSIZED_SHORT: u32 = 30;
        const DEF_ENTRY: u32 = 31;
        const DEF_BIG_CTX: u32 = 32;

        struct MockOracle {
            tcx: Tcx,
            kinds: FxMap<u32, Kind<u32>>,
            sizes: FxMap<u32, u32>,
            offsets: FxMap<u32, Vec<u64>>,
            unsized_tys: FxMap<u32, bool>,
            arr_layouts: FxMap<u32, (u64, u64)>,
        }

        impl MockOracle {
            fn mk_struct(&mut self, def: u32, args: &[u32], fields: Vec<u32>, size: u32, special_no_niche: bool) -> u32 {
                let mut offs = Vec::with_capacity(fields.len());
                let mut cur = 0u64;
                for &f in &fields {
                    offs.push(cur);
                    cur += self.sizes.get(&f).copied().unwrap_or(8) as u64;
                }
                self.mk_struct_at(def, args, fields, offs, size, special_no_niche, false)
            }
            #[allow(clippy::too_many_arguments)]
            fn mk_struct_at(
                &mut self,
                def: u32,
                args: &[u32],
                fields: Vec<u32>,
                offs: Vec<u64>,
                size: u32,
                special_no_niche: bool,
                is_unsized: bool,
            ) -> u32 {
                let t = self.tcx.adt(def, args);
                self.kinds.insert(
                    t,
                    Kind::Adt(Rc::new(Adt {
                        kind: AdtKind::Struct,
                        repr: Repr::default(),
                        variants: vec![fields],
                        discrs: vec![0],
                        maybe_unsized: is_unsized,
                        special_no_niche,
                    })),
                );
                self.sizes.insert(t, size);
                self.offsets.insert(t, offs);
                if is_unsized {
                    self.unsized_tys.insert(t, true);
                }
                t
            }
            fn mk_union(&mut self, def: u32, args: &[u32], fields: Vec<u32>, size: u32) -> u32 {
                let t = self.tcx.adt(def, args);
                self.kinds.insert(
                    t,
                    Kind::Adt(Rc::new(Adt {
                        kind: AdtKind::Union,
                        repr: Repr::default(),
                        variants: vec![fields],
                        discrs: vec![0],
                        maybe_unsized: false,
                        special_no_niche: false,
                    })),
                );
                self.sizes.insert(t, size);
                t
            }
            fn mk_enum(&mut self, def: u32, args: &[u32], variants: Vec<Vec<u32>>, size: u32) -> u32 {
                let t = self.tcx.adt(def, args);
                let discrs = (0..variants.len() as u128).collect();
                self.kinds.insert(
                    t,
                    Kind::Adt(Rc::new(Adt {
                        kind: AdtKind::Enum,
                        repr: Repr::default(),
                        variants,
                        discrs,
                        maybe_unsized: false,
                        special_no_niche: false,
                    })),
                );
                self.sizes.insert(t, size);
                t
            }
            fn freeze_rec(&mut self, t: u32) -> bool {
                match self.kind_of(t) {
                    Kind::Bool
                    | Kind::Char
                    | Kind::Int(..)
                    | Kind::Float(..)
                    | Kind::Never
                    | Kind::Str
                    | Kind::FnPtr
                    | Kind::FnDef
                    | Kind::Ref(_)
                    | Kind::RawPtr(_) => true,
                    Kind::Adt(a) => !a.special_no_niche && a.variants.iter().flatten().all(|&f| self.freeze_rec(f)),
                    Kind::Tuple(v) | Kind::Closure(v) => v.iter().all(|&f| self.freeze_rec(f)),
                    Kind::Array(e, len) => len == Some(0) || self.freeze_rec(e),
                    Kind::Slice(e) => self.freeze_rec(e),
                    Kind::Pat(b, _) => self.freeze_rec(b),
                    Kind::Dyn | Kind::Foreign | Kind::Coroutine(..) | Kind::Bad(_) => false,
                }
            }
            fn unpin_rec(&mut self, t: u32) -> bool {
                match self.kind_of(t) {
                    Kind::Bool
                    | Kind::Char
                    | Kind::Int(..)
                    | Kind::Float(..)
                    | Kind::Never
                    | Kind::Str
                    | Kind::FnPtr
                    | Kind::FnDef
                    | Kind::Ref(_)
                    | Kind::RawPtr(_) => true,
                    Kind::Adt(a) => {
                        let pinned = self.tcx.ent(t)[0] == tk::ADT
                            && matches!(self.tcx.ent(t)[1], DEF_PHANTOM_PINNED | DEF_UNSAFE_PINNED);
                        !pinned && a.variants.iter().flatten().all(|&f| self.unpin_rec(f))
                    }
                    Kind::Tuple(v) | Kind::Closure(v) => v.iter().all(|&f| self.unpin_rec(f)),
                    Kind::Array(e, len) => len == Some(0) || self.unpin_rec(e),
                    Kind::Slice(e) => self.unpin_rec(e),
                    Kind::Pat(b, _) => self.unpin_rec(b),
                    Kind::Dyn | Kind::Foreign | Kind::Coroutine(..) | Kind::Bad(_) => false,
                }
            }
        }

        impl AliasTyOracle for MockOracle {
            fn tkind(&mut self, t: u32) -> u32 {
                self.tcx.ent(t)[0]
            }
            fn pointee(&mut self, t: u32) -> Option<u32> {
                matches!(self.tcx.ent(t)[0], tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
                    .then(|| self.tcx.ent(t)[1])
            }
            fn adt_def_and_args(&mut self, t: u32) -> (u32, Vec<u32>) {
                let e = self.tcx.ent(t);
                (e[1], self.tcx.list(e[2]).to_vec())
            }
            fn boxed_def(&self) -> u32 {
                DEF_BOX
            }
            fn pin_def(&self) -> u32 {
                DEF_PIN
            }
            fn manually_drop_def(&mut self) -> u32 {
                DEF_MANUALLY_DROP
            }
            fn kind_of(&mut self, t: u32) -> Kind<u32> {
                if let Some(k) = self.kinds.get(&t) {
                    return k.clone();
                }
                match self.tcx.ent(t)[0] {
                    tk::UINT | tk::INT => Kind::Int(concorde_layout::abi::Integer::I64, false),
                    tk::STR => Kind::Str,
                    tk::REF | tk::REF_MUT => Kind::Ref(self.tcx.ent(t)[1]),
                    tk::PTR_CONST | tk::PTR_MUT => Kind::RawPtr(self.tcx.ent(t)[1]),
                    tk::SLICE => Kind::Slice(self.tcx.ent(t)[1]),
                    tk::TUPLE => {
                        let lid = self.tcx.ent(t)[1];
                        Kind::Tuple(if lid == 0 { vec![] } else { self.tcx.list(lid).to_vec() })
                    }
                    tk::DYN => Kind::Dyn,
                    tk::FOREIGN => Kind::Foreign,
                    _ => Kind::Bad("mock".into()),
                }
            }
            fn size_of(&mut self, t: u32) -> Option<u32> {
                if let Some(&s) = self.sizes.get(&t) {
                    return Some(s);
                }
                match self.tcx.ent(t)[0] {
                    tk::UINT | tk::INT => Some(8),
                    tk::TUPLE => {
                        let lid = self.tcx.ent(t)[1];
                        (lid == 0 || self.tcx.list(lid).is_empty()).then_some(0)
                    }
                    tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => {
                        let pt = self.tcx.ent(t)[1];
                        Some(if matches!(self.kind_of(pt), Kind::Str | Kind::Slice(_) | Kind::Dyn) { 16 } else { 8 })
                    }
                    _ => None,
                }
            }
            fn layout_for_word_freeze(&mut self, t: u32) -> Option<WordFreezeLayout> {
                let size = self.size_of(t)? as u64;
                let is_unsized = self.unsized_tys.get(&t).copied().unwrap_or(false);
                let fields = if let Some(&(stride, count)) = self.arr_layouts.get(&t) {
                    WordFreezeFields::Array { stride, count }
                } else if let Some(offs) = self.offsets.get(&t) {
                    WordFreezeFields::Arbitrary(offs.clone())
                } else {
                    WordFreezeFields::Other
                };
                Some(WordFreezeLayout { size, is_unsized, uninhabited: false, fields })
            }
            fn freeze(&mut self, t: u32) -> bool {
                self.freeze_rec(t)
            }
            fn unpin_safe(&mut self, t: u32) -> bool {
                self.unpin_rec(t)
            }
            fn pointee_non_zst(&mut self, pt: u32) -> bool {
                match self.kind_of(pt) {
                    Kind::Str => true,
                    Kind::Slice(e) => self.size_of(e).is_some_and(|s| s > 0),
                    Kind::Dyn | Kind::Foreign | Kind::Bad(_) => false,
                    _ => self.size_of(pt).is_some_and(|s| s > 0),
                }
            }
            fn word_freeze_mask(&mut self, pt: u32) -> u64 {
                compute_word_freeze_mask_with(self, pt)
            }
        }

        let mut o = MockOracle {
            tcx: test_tcx(),
            kinds: FxMap::default(),
            sizes: FxMap::default(),
            offsets: FxMap::default(),
            unsized_tys: FxMap::default(),
            arr_layouts: FxMap::default(),
        };
        let t_usize = ty::UINT0 + 5;
        let t_u64 = ty::UINT0 + 2; // u32/u64 scalar stand-in seeded in test_tcx
        let t_unit = ty::UNIT;
        let t_str = ty::STR;
        o.kinds.insert(t_unit, Kind::Tuple(vec![]));
        o.sizes.insert(t_unit, 0);
        o.kinds.insert(t_str, Kind::Str);
        let t_ptr_u64 = o.tcx.mk(tk::PTR_CONST, t_u64, 0);
        let t_mut_ptr_u64 = o.tcx.mk(tk::PTR_MUT, t_u64, 0);
        let dyn_l = o.tcx.intern_list(&[0, 0, 0, 0]);
        let t_dyn = o.tcx.mk(tk::DYN, dyn_l, 0);
        let t_foreign = o.tcx.mk(tk::FOREIGN, 98, 0);
        let t_coro = o.tcx.mk(tk::CLOSURE, 99, concorde_ty::consts::EMPTY_LIST);
        o.kinds.insert(t_coro, Kind::Coroutine(vec![], None));
        o.sizes.insert(t_coro, 32);

        // Interior-mutable and pinned ADTs.
        let t_uc_u64 = o.mk_struct(DEF_UNSAFE_CELL, &[t_u64], vec![t_u64], 8, true);
        let t_cell_u64 = o.mk_struct(DEF_CELL, &[t_u64], vec![t_uc_u64], 8, false);
        let t_refcell_u64 = o.mk_struct(DEF_REFCELL, &[t_u64], vec![t_cell_u64, t_uc_u64], 16, false);
        let t_atomic_u64 = o.mk_struct(DEF_ATOMIC_U64, &[], vec![t_uc_u64], 8, false);
        let t_mutex_u64 = o.mk_struct(DEF_MUTEX, &[t_u64], vec![t_atomic_u64, t_uc_u64], 16, false);
        let t_up_u64 = o.mk_struct(DEF_UNSAFE_PINNED, &[t_u64], vec![t_u64], 8, true);
        let t_pp = o.mk_struct(DEF_PHANTOM_PINNED, &[], vec![], 0, false);
        let t_my_pinned = o.mk_struct(DEF_MY_PINNED, &[], vec![t_u64, t_pp], 8, false);
        let t_global = o.mk_struct(DEF_GLOBAL, &[], vec![], 0, false);
        let t_nonzst_alloc = o.mk_struct(DEF_NONZST_ALLOC, &[], vec![t_u64], 8, false);

        // Freeze structs (`Vec<u64>` holds `*const u64` + `usize`; `TyS` holds plain `u64`s).
        let t_nonnull = o.mk_struct(DEF_NONNULL, &[t_u64], vec![t_ptr_u64], 8, false);
        let t_vec_u64 = o.mk_struct(DEF_VEC, &[t_u64], vec![t_nonnull, t_usize, t_usize], 24, false);
        let t_tys = o.mk_struct(DEF_TYS, &[], vec![t_u64, t_usize], 16, false);

        // References, slices, Box, wrappers.
        let ref_usize = o.tcx.mk(tk::REF, t_usize, 0);
        let ref_str = o.tcx.mk(tk::REF, t_str, 0);
        let sl_u64 = o.tcx.mk(tk::SLICE, t_u64, 0);
        let sl_cell = o.tcx.mk(tk::SLICE, t_cell_u64, 0);
        let sl_unit = o.tcx.mk(tk::SLICE, t_unit, 0);
        let ref_sl_u64 = o.tcx.mk(tk::REF, sl_u64, 0);
        let ref_sl_cell = o.tcx.mk(tk::REF, sl_cell, 0);
        let ref_sl_unit = o.tcx.mk(tk::REF, sl_unit, 0);
        let ref_tys = o.tcx.mk(tk::REF, t_tys, 0);
        let ref_vec = o.tcx.mk(tk::REF, t_vec_u64, 0);
        let t_interned_tys = o.mk_struct(DEF_INTERNED, &[t_tys], vec![ref_tys, t_global], 8, false);

        let mut_usize = o.tcx.mk(tk::REF_MUT, t_usize, 0);
        let mut_vec = o.tcx.mk(tk::REF_MUT, t_vec_u64, 0);
        let mut_sl_u64 = o.tcx.mk(tk::REF_MUT, sl_u64, 0);
        let mut_cell = o.tcx.mk(tk::REF_MUT, t_cell_u64, 0);
        let mut_atomic = o.tcx.mk(tk::REF_MUT, t_atomic_u64, 0);
        let mut_unit = o.tcx.mk(tk::REF_MUT, t_unit, 0);
        let mut_sl_unit = o.tcx.mk(tk::REF_MUT, sl_unit, 0);
        let mut_dyn = o.tcx.mk(tk::REF_MUT, t_dyn, 0);
        let mut_pinned = o.tcx.mk(tk::REF_MUT, t_my_pinned, 0);
        let mut_up = o.tcx.mk(tk::REF_MUT, t_up_u64, 0);
        let mut_coro = o.tcx.mk(tk::REF_MUT, t_coro, 0);

        let box_u64 = o.mk_struct(DEF_BOX, &[t_u64, t_global], vec![t_nonnull, t_global], 8, false);
        let box_sl_u64 = o.mk_struct(DEF_BOX, &[sl_u64, t_global], vec![ref_sl_u64, t_global], 16, false);
        let box_unit = o.mk_struct(DEF_BOX, &[t_unit, t_global], vec![t_nonnull, t_global], 8, false);
        let box_dyn = o.mk_struct(DEF_BOX, &[t_dyn, t_global], vec![ref_sl_u64, t_global], 16, false);
        let box_pinned = o.mk_struct(DEF_BOX, &[t_my_pinned, t_global], vec![t_nonnull, t_global], 8, false);
        let box_nonzst_alloc = o.mk_struct(DEF_BOX, &[t_u64, t_nonzst_alloc], vec![t_nonnull, t_nonzst_alloc], 16, false);

        let pin_mut = o.mk_struct(DEF_PIN, &[mut_usize], vec![mut_usize], 8, false);
        let md_ref = o.mk_struct(DEF_MANUALLY_DROP, &[ref_usize], vec![ref_usize], 8, false);
        let mu_ref = o.mk_union(DEF_MAYBE_UNINIT, &[ref_usize], vec![ref_usize], 8);
        let opt_ref = o.mk_enum(DEF_OPTION, &[ref_usize], vec![vec![], vec![ref_usize]], 8);
        let wrap_mut = o.mk_struct(DEF_WRAP_MUT, &[mut_usize], vec![mut_usize], 8, false);

        // Positive cases: `&T` freeze (thin, fat, struct, wrapper around `&T`) — whole-param readonly, `word_freeze == 0`.
        assert_eq!(classify_ptr_param_full_with(&mut o, ref_usize, Abi::W8, true, 8), (true, true, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, ref_str, Abi::W16, true, 16), (true, true, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, ref_sl_u64, Abi::W16, true, 16), (true, true, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, ref_tys, Abi::W8, true, 8), (true, true, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, ref_vec, Abi::W8, true, 8), (true, true, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, t_interned_tys, Abi::W8, true, 8), (true, true, 0));

        // Positive cases: `&mut T` & `Box<T>` (`noalias` only, NEVER `readonly` or `word_freeze`).
        assert_eq!(classify_ptr_param_full_with(&mut o, mut_usize, Abi::W8, true, 8), (true, false, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, mut_vec, Abi::W8, true, 8), (true, false, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, mut_sl_u64, Abi::W16, true, 16), (true, false, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, mut_cell, Abi::W8, true, 8), (true, false, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, mut_atomic, Abi::W8, true, 8), (true, false, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, box_u64, Abi::W8, true, 8), (true, false, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, box_sl_u64, Abi::W16, true, 16), (true, false, 0));

        // Negative soundness cases: pure interior-mutable / opaque / ZST types MUST get `(false, false, 0)`.
        for (name, pt) in [
            ("UnsafeCell", t_uc_u64),
            ("Cell", t_cell_u64),
            ("RefCell", t_refcell_u64),
            ("AtomicU64", t_atomic_u64),
            ("Mutex", t_mutex_u64),
            ("UnsafePinned", t_up_u64),
            ("dyn Trait", t_dyn),
            ("extern type", t_foreign),
            ("Coroutine", t_coro),
            ("()", t_unit),
        ] {
            let r = o.tcx.mk(tk::REF, pt, 0);
            let abi = if pt == t_dyn { Abi::W16 } else { Abi::W8 };
            let sz = if abi == Abi::W16 { 16 } else { 8 };
            assert_eq!(
                classify_ptr_param_full_with(&mut o, r, abi, true, sz),
                (false, false, 0),
                "&{name} must NEVER get noalias/readonly/word_freeze"
            );
        }
        assert_eq!(classify_ptr_param_full_with(&mut o, ref_sl_cell, Abi::W16, true, 16), (false, false, 0));
        assert_eq!(classify_ptr_param_full_with(&mut o, ref_sl_unit, Abi::W16, true, 16), (false, false, 0));

        // Negative soundness cases: raw pointers, NonNull, ZSTs, !Unpin, dyn, Pin, MaybeUninit, ManuallyDrop, Option.
        for (name, ty_id, abi, nz, sz) in [
            ("*const u64", t_ptr_u64, Abi::W8, false, 8),
            ("*mut u64", t_mut_ptr_u64, Abi::W8, false, 8),
            ("NonNull<u64>", t_nonnull, Abi::W8, true, 8),
            ("&mut ()", mut_unit, Abi::W8, true, 8),
            ("&mut [()]", mut_sl_unit, Abi::W16, true, 16),
            ("&mut dyn Trait", mut_dyn, Abi::W16, true, 16),
            ("&mut MyPinned", mut_pinned, Abi::W8, true, 8),
            ("&mut UnsafePinned", mut_up, Abi::W8, true, 8),
            ("&mut Coroutine", mut_coro, Abi::W8, true, 8),
            ("Box<()>", box_unit, Abi::W8, true, 8),
            ("Box<dyn Trait>", box_dyn, Abi::W16, true, 16),
            ("Box<MyPinned>", box_pinned, Abi::W8, true, 8),
            ("Box<u64, NonZstAlloc>", box_nonzst_alloc, Abi::W16, true, 16),
            ("Pin<&mut usize>", pin_mut, Abi::W8, true, 8),
            ("ManuallyDrop<&usize>", md_ref, Abi::W8, true, 8),
            ("MaybeUninit<&usize>", mu_ref, Abi::W8, true, 8),
            ("Option<&usize>", opt_ref, Abi::W8, false, 8),
            ("WrapMut(&mut usize)", wrap_mut, Abi::W8, true, 8),
        ] {
            assert_eq!(
                classify_ptr_param_full_with(&mut o, ty_id, abi, nz, sz),
                (false, false, 0),
                "{name} must NEVER get noalias/readonly/word_freeze"
            );
        }

        // --- Wave 99: Per-field `word_freeze_mask` on `!Freeze` structs (e.g. `GlobalCtxt`, `FnCtxt`, `TyCtxt`) ---
        // 1. `struct Ctx { sess: &usize @ 0, lock: RefCell<u64> @ 8..24, arenas: &usize @ 24 }` (size = 32):
        let t_ctx = o.mk_struct_at(DEF_CTX, &[], vec![ref_usize, t_refcell_u64, ref_usize], vec![0, 8, 24], 32, false, false);
        let ref_ctx = o.tcx.mk(tk::REF, t_ctx, 0);
        let mut_ctx = o.tcx.mk(tk::REF_MUT, t_ctx, 0);
        let t_tyctxt = o.mk_struct_at(DEF_TYCTXT, &[], vec![ref_ctx], vec![0], 8, false, false);
        assert_eq!(
            classify_ptr_param_full_with(&mut o, ref_ctx, Abi::W8, true, 8),
            (false, false, 0b1001),
            "&Ctx: words 0 (sess) and 3 (arenas) freeze; words 1..=2 (RefCell) strictly 0"
        );
        assert_eq!(
            classify_ptr_param_full_with(&mut o, t_tyctxt, Abi::W8, true, 8),
            (false, false, 0b1001),
            "TyCtxt(&Ctx) wrapper must peel to &Ctx and earn identical word_freeze_mask"
        );
        assert_eq!(
            classify_ptr_param_full_with(&mut o, mut_ctx, Abi::W8, true, 8),
            (true, false, 0),
            "&mut Ctx gets noalias only, never word_freeze"
        );

        // 2. Sub-8B fields sharing word 0 with `Cell<u8>` at +4: ENTIRE word 0 MUST be 0; word 1 stays 1!
        let t_u8 = ty::UINT0;
        o.sizes.insert(t_u8, 1);
        let t_uc_u8 = o.mk_struct_at(DEF_UNSAFE_CELL, &[t_u8], vec![t_u8], vec![0], 1, true, false);
        let t_cell_u8 = o.mk_struct_at(DEF_CELL, &[t_u8], vec![t_uc_u8], vec![0], 1, false, false);
        let t_shared = o.mk_struct_at(
            DEF_SHARED_WORD,
            &[],
            vec![t_u8, t_cell_u8, t_u8, ref_usize],
            vec![0, 4, 6, 8],
            16,
            false,
            false,
        );
        assert_eq!(
            compute_word_freeze_mask_with(&mut o, t_shared),
            0b10,
            "sub-8B Cell<u8> at +4 must taint entire word 0 [0..8) while keeping word 1 [8..16) freeze"
        );

        // 3. Packed `Cell<u16>` straddling word boundary [7..9): BOTH word 0 and word 1 MUST be 0!
        let t_u16 = ty::UINT0 + 1;
        o.sizes.insert(t_u16, 2);
        let t_uc_u16 = o.mk_struct_at(DEF_UNSAFE_CELL, &[t_u16], vec![t_u16], vec![0], 2, true, false);
        let t_cell_u16 = o.mk_struct_at(DEF_CELL, &[t_u16], vec![t_uc_u16], vec![0], 2, false, false);
        let t_packed = o.mk_struct_at(DEF_PACKED_STRADDLE, &[], vec![t_u8, t_cell_u16], vec![0, 7], 16, false, false);
        assert_eq!(
            compute_word_freeze_mask_with(&mut o, t_packed),
            0,
            "packed Cell<u16> at [7..9) must taint BOTH word 0 and word 1"
        );

        // 4. Nested `!Freeze` struct: `Outer { head: u64 @ 0, inner: Ctx @ 8..40, tail: u64 @ 40 }` (size = 48):
        //    words 0 (head), 1 (inner.sess), 4 (inner.arenas), 5 (tail) = 1; words 2..=3 (inner.lock) = 0 -> 0b11_0011!
        let t_outer =
            o.mk_struct_at(DEF_OUTER_CTX, &[], vec![t_u64, t_ctx, t_u64], vec![0, 8, 40], 48, false, false);
        assert_eq!(compute_word_freeze_mask_with(&mut o, t_outer), 0b11_0011);

        // 5. Non-freeze `Enum` (`Option<Cell<u64>>` @ 8..24) & non-freeze `Union` (@ 8..16) taint their full spans.
        let t_opt_cell = o.mk_enum(DEF_OPTION, &[t_cell_u64], vec![vec![], vec![t_cell_u64]], 16);
        let t_with_enum =
            o.mk_struct_at(DEF_WITH_ENUM, &[], vec![t_u64, t_opt_cell, t_u64], vec![0, 8, 24], 32, false, false);
        assert_eq!(compute_word_freeze_mask_with(&mut o, t_with_enum), 0b1001);
        let t_mut_union = o.mk_union(DEF_MUT_UNION, &[], vec![t_u64, t_cell_u64], 8);
        let t_with_union =
            o.mk_struct_at(DEF_WITH_UNION, &[], vec![t_u64, t_mut_union, t_u64], vec![0, 8, 16], 24, false, false);
        assert_eq!(compute_word_freeze_mask_with(&mut o, t_with_union), 0b101);

        // 6. Unsized structs with `!Freeze` slice tail: full prefix words stay freeze, short (< 8B) prefix is 0.
        let t_unsized_ok =
            o.mk_struct_at(DEF_UNSIZED_OK, &[], vec![t_u64, sl_cell], vec![0, 8], 8, false, true);
        assert_eq!(compute_word_freeze_mask_with(&mut o, t_unsized_ok), 0b01);
        let t_unsized_short =
            o.mk_struct_at(DEF_UNSIZED_SHORT, &[], vec![t_u8, sl_cell], vec![0, 4], 4, false, true);
        assert_eq!(compute_word_freeze_mask_with(&mut o, t_unsized_short), 0);

        // 7. Fixed array of partial-freeze structs `[Entry { id: u64, lock: Cell<u64> }; 2]` (stride = 16, size = 32).
        let t_entry = o.mk_struct_at(DEF_ENTRY, &[], vec![t_u64, t_cell_u64], vec![0, 8], 16, false, false);
        let t_arr = o.tcx.mk(tk::ARRAY, t_entry, 2);
        o.kinds.insert(t_arr, Kind::Array(t_entry, Some(2)));
        o.sizes.insert(t_arr, 32);
        o.arr_layouts.insert(t_arr, (16, 2));
        assert_eq!(compute_word_freeze_mask_with(&mut o, t_arr), 0b0101);

        // 8. Large struct > 512B (`size = 600`, `Cell<u64>` at +8 and +520): all 64 bits except bit 1.
        let t_big = o.mk_struct_at(
            DEF_BIG_CTX,
            &[],
            vec![t_u64, t_cell_u64, t_cell_u64],
            vec![0, 8, 520],
            600,
            false,
            false,
        );
        assert_eq!(compute_word_freeze_mask_with(&mut o, t_big), !2u64);

        // Polymorphized erased generic parameter guard.
        let p0 = o.tcx.mk(tk::PARAM, 0, 0);
        let p1 = o.tcx.mk(tk::PARAM, 1, 0);
        let ref_p0 = o.tcx.mk(tk::REF, p0, 0);
        let ref_p1 = o.tcx.mk(tk::REF, p1, 0);
        assert!(ty_mentions_erased_param_in(&o.tcx, ref_p0, 1 << 0));
        assert!(!ty_mentions_erased_param_in(&o.tcx, ref_p1, 1 << 0));
        assert!(!ty_mentions_erased_param_in(&o.tcx, ref_usize, 1 << 0));
    }
}
