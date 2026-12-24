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
        let had_discr = !discr_done.is_empty();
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
        if had_discr {
            // Evaluating a discriminant can create a value of its enum while the table still holds the placeholder
            // discriminants used to break the dependency between the expression and the enum's own layout.
            self.tls.clear();
            self.lc.take_cache();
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

    /// The discriminant bits of each variant of enum `def` (`prepare_adt_table`). While an expression such as
    /// `A = next_bit(A as u128)` is evaluated, its enum variant value needs the enum's layout; the table therefore
    /// carries the already-evaluated variants' discriminants (zeros for the not-yet-evaluated ones) as a temporary
    /// layout, restored to the original error if an expression cannot be evaluated.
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
        let prov = self.need_prov("enum_discrs")?;
        let dump = prov.dump;
        let orig = self
            .lc
            .tcx
            .table()
            .adts
            .get(&def)
            .map(|a| a.discrs.clone())
            .unwrap_or_else(|| Err("discriminant needs const evaluation".into()));
        let r: R<Vec<u128>> = (|| {
            let mut out = Vec::with_capacity(vars.len());
            let mut next: u128 = 0;
            for &v in &vars {
                let mut ph = vec![0u128; vars.len()];
                ph[..out.len()].copy_from_slice(&out);
                if let Some(a) = self.lc.tcx.table_mut().and_then(|table| table.adts.get_mut(&def)) {
                    a.discrs = Ok(ph);
                }
                let node = self.w.defs[v as usize].node;
                let discr =
                    dump.children(node).into_iter().find(|&c| dump.kind(c) == concorde_syntax::ast::DISCR);
                if let Some(dn) = discr {
                    next = if self.sess.sig_consts.contains_key(&(v, dn)) {
                        let c = self.eval_anon(v, crate::ceval::SIG_BIT | dn, &[], t)?;
                        let mut b = [0u8; 16];
                        b[..c.bytes.len().min(16)].copy_from_slice(&c.bytes[..c.bytes.len().min(16)]);
                        u128::from_le_bytes(b)
                    } else {
                        // A literal one (the checker made no const of it).
                        let p = &self.need_prov("enum_discrs_lit")?.refs.corpus.parsed;
                        let (t0, t1) = (
                            p.ast.tok_lo.as_slice()[dn as usize] as usize,
                            p.ast.tok_hi.as_slice()[dn as usize] as usize,
                        );
                        let toks: Vec<String> = (t0..t1).map(|t| p.tok_text(t)).collect();
                        concorde_ty::const_expr::eval(&toks).ok_or("a discriminant that does not evaluate")? as u128
                    };
                }
                out.push(next & mask);
                next = next.wrapping_add(1);
            }
            Ok(out)
        })();
        if let Some(a) = self.lc.tcx.table_mut().and_then(|table| table.adts.get_mut(&def)) {
            a.discrs = match &r {
                Ok(v) => Ok(v.clone()),
                Err(_) => orig,
            };
        }
        r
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
        }
        x
    }

    pub fn tl(&mut self, t: u32) -> R<Rc<TL>> {
        if t <= ty::UNIT {
            if let Some(x) = &self.prim_tls[t as usize] {
                return Ok(x.clone());
            }
        } else if let Some(x) = self.tls.get(&t) {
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
        let (any_fixed, any_coro) = if compound {
            match self.prepare_compound_layout(t) {
                Ok(v) => v,
                Err(e) => {
                    // Shard-order-independent opaque reveals: another shard may have revealed an `FN_DEF`'s
                    // returned `impl Trait` before this shard's solver saw it. Seed reveals for every `FN_DEF`
                    // reachable in `t` and recompute shapes/layouts that were attempted unrevealed.
                    let mut seen = FxSet::default();
                    if !self.seed_fn_def_opaques(t, &mut seen) {
                        return Err(e);
                    }
                    self.lc.clear_cache();
                    self.lc.tcx.shapes.clear();
                    self.shapes_seen.clear();
                    self.shapes_fixed.clear();
                    self.coro.seen.clear();
                    self.coro.has_coro.clear();
                    self.prepare_compound_layout(t)?
                }
            }
        } else {
            (false, false)
        };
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
                    return Ok(x);
                }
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
            tk::ADT | tk::TUPLE => self.tl(t).map(|x| !x.l.is_sized()).unwrap_or(false) && !self.foreign_tail(t),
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
        let r = self.lc.tcx.kind(t);
        if let Kind::Bad(why) = &r {
            let mut seen = FxSet::default();
            let seeded = self.seed_fn_def_opaques(t, &mut seen);
            if seeded {
                self.lc.tcx.shapes.clear();
                let r2 = self.lc.tcx.kind(t);
                if !matches!(r2, Kind::Bad(_)) {
                    return r2;
                }
            }
        }
        r
    }

    #[inline]
    pub(crate) fn shared_flag(&self, sh_idx: Option<usize>, known: u8, val: u8) -> Option<bool> {
        let v = self.sh.needs_drop.get()?.get(sh_idx?)?.load(std::sync::atomic::Ordering::Relaxed);
        (v & known != 0).then(|| v & val != 0)
    }

    #[inline]
    pub(crate) fn set_shared_flag(&self, sh_idx: Option<usize>, known: u8, val: u8, r: bool) {
        if let Some(slot) = sh_idx.and_then(|i| self.sh.needs_drop.get()?.get(i)) {
            slot.fetch_or(known | if r { val } else { 0 }, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn local_flag(&self, t: u32, known: u8, val: u8) -> Option<bool> {
        let &v = self.nd.get(&t)?;
        (v & known != 0).then(|| v & val != 0)
    }

    #[inline]
    pub(crate) fn set_local_flag(&mut self, t: u32, known: u8, val: u8, r: bool) {
        let bits = known | if r { val } else { 0 };
        self.nd.entry(t).and_modify(|v| *v = (*v & !val) | bits).or_insert(bits);
    }

    /// Whether `t` is `Freeze` (contains no `UnsafeCell`), cached lock-free for frozen base types on `Shared` and
    /// per-shard in `self.nd` for shard-local monomorphized types.
    pub fn freeze(&mut self, t: u32) -> bool {
        if is_inert_prim_tk(self.tkind(t)) {
            return true;
        }
        const KNOWN: u8 = 1 << 4;
        const VAL: u8 = 1 << 5;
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
            Kind::Adt(a) => !a.special_no_niche && a.variants.iter().flatten().all(|&f| self.freeze(f)),
            Kind::Tuple(v) | Kind::Closure(v) => v.iter().all(|&f| self.freeze(f)),
            Kind::Array(e, _) => self.freeze(e),
            _ => true,
        };
        if sh_idx.is_some() {
            self.set_shared_flag(sh_idx, KNOWN, VAL, r);
        } else {
            self.set_local_flag(t, KNOWN, VAL, r);
        }
        r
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
        const DROP_KNOWN: u8 = 1 << 0;
        const DROP_VAL: u8 = 1 << 1;
        const KNOWN: u8 = 1 << 2;
        const VAL: u8 = 1 << 3;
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
        const KNOWN: u8 = 1 << 0;
        const VAL: u8 = 1 << 1;
        const COPY_KNOWN: u8 = 1 << 2;
        const COPY_VAL: u8 = 1 << 3;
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
}
