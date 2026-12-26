//! `HeaderCx`: the type provider over concorde-ty's interner, T1 tables and the CPU solver. ADT field types are
//! the generic `type_of` of each field, substituted with the instance's arguments and normalized by the solver.

use crate::abi::*;
use crate::header_adt::{AdtTable, Field};
use crate::tycx::*;
use concorde_ty::consts::{CONST_TAG, UNSET, ck, err, tf, tk};
use concorde_ty::dump::Dump;
use concorde_ty::print::Printer;
use concorde_ty::solve_cpu::goal::Status;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::rc::Rc;
use std::sync::Arc;

/// Synthetic type ids (pattern types) start here; real ids are far below and tagged consts have bit 31.
const PAT_BASE: u32 = 0x4000_0000;

pub struct HeaderCx<'a> {
    pub solver: Solver<'a>,
    pub dump: Option<&'a Dump<'a>>,
    /// Read only once built: shared by the contexts of parallel lowering shards (`with_table`).
    table: Arc<AdtTable>,
    pub shapes: FxMap<u32, Rc<Adt<u32>>>,
    pats: Vec<(u32, Option<u128>, u128)>,
    pub stats: Stats,
    /// Coroutine types whose body lowering has measured: type -> what it saves (`Kind::Coroutine`).
    pub coro_body: FxMap<u32, std::rc::Rc<crate::calc_coro::CoroShape>>,
    /// Types below this id are the same in every context that shares the `LayoutCx::table` (lowering's shards: their
    /// interners' common prefix); 0 when nothing is shared.
    pub shared_below: u32,
    /// Optional closed-world `I-05b` pointer-tagging soundness certificates (`def_id -> ClosedWorldCert`),
    /// populated by `concorde-lower`'s `ptr_tag_cert` scanner.
    pub ptr_tag_certs: Option<Arc<FxMap<u32, crate::optimize::ClosedWorldCert>>>,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub normalizations: usize,
    pub substitutions: usize,
}

impl<'a> HeaderCx<'a> {
    pub fn new(dump: &'a Dump<'a>, world: &'a World) -> Self {
        let il = &dump.l.interner;
        let tcx = Tcx::from_view(il.view(), il.pool_words());
        Self::with_tcx(dump, world, tcx)
    }

    /// As `new`, over an interner that already extends the dump's (the checker's, with its closure types).
    pub fn with_tcx(dump: &'a Dump<'a>, world: &'a World, tcx: Tcx) -> Self {
        Self::with_adts(dump, world, tcx, AdtTable::build(dump, world))
    }

    /// As `with_tcx`, with the ADT table built ahead (`AdtTable::build(dump, world)`, on another thread say).
    pub fn with_adts(dump: &'a Dump<'a>, world: &'a World, mut tcx: Tcx, mut table: AdtTable) -> Self {
        crate::known::apply(&mut table, &mut tcx);
        Self::with_table(dump, world, tcx, Arc::new(table))
    }

    /// A context over `tcx` sharing an already built ADT table (`table()` of a context whose interner `tcx` extends):
    /// for parallel lowering shards, which would otherwise each build the table again.
    pub fn with_table(dump: &'a Dump<'a>, world: &'a World, tcx: Tcx, table: Arc<AdtTable>) -> Self {
        Self::with_opt_dump(Some(dump), world, tcx, table)
    }

    /// Dump-free context over a deserialized `Arc<AdtTable>` (used by zero-GPU pack-only incremental lowering).
    pub fn with_table_no_dump(world: &'a World, tcx: Tcx, table: Arc<AdtTable>) -> Self {
        Self::with_opt_dump(None, world, tcx, table)
    }

    /// Dump-free context applying `known::apply` to a deserialized `AdtTable`.
    pub fn with_adts_no_dump(world: &'a World, mut tcx: Tcx, mut table: AdtTable) -> Self {
        crate::known::apply(&mut table, &mut tcx);
        Self::with_opt_dump(None, world, tcx, Arc::new(table))
    }

    fn with_opt_dump(dump: Option<&'a Dump<'a>>, world: &'a World, tcx: Tcx, table: Arc<AdtTable>) -> Self {
        HeaderCx {
            solver: Solver::new(world, tcx),
            dump,
            table,
            shapes: FxMap::default(),
            pats: vec![],
            stats: Stats::default(),
            coro_body: FxMap::default(),
            shared_below: 0,
            ptr_tag_certs: None,
        }
    }

    /// The ADT table (built from the headers, with the well-known layouts applied).
    pub fn table(&self) -> &Arc<AdtTable> {
        &self.table
    }

    /// The ADT table to change, while no other context shares it (before the lowering shards start).
    pub fn table_mut(&mut self) -> Option<&mut AdtTable> {
        Arc::get_mut(&mut self.table)
    }

    /// Forgets the ADT instances and the solver's goals (a cold start; the interner keeps its types).
    pub fn forget(&mut self) {
        self.shapes.clear();
        self.solver.cache_clear();
    }

    pub fn tcx(&mut self) -> &mut Tcx {
        &mut self.solver.tcx
    }

    /// The base type of a pattern type's synthetic id (`u32` for `pattern_type!(u32 is 1..)`); any other id itself.
    pub fn unpat(&self, t: u32) -> u32 {
        if t >= PAT_BASE && t & CONST_TAG == 0 { self.pats.get((t - PAT_BASE) as usize).map_or(t, |p| p.0) } else { t }
    }

    fn pat_id(&mut self, base: u32, start: u128, end: Option<u128>) -> u32 {
        let k = (base, end, start);
        if let Some(i) = self.pats.iter().position(|p| *p == k) {
            return PAT_BASE + i as u32;
        }
        self.pats.push(k);
        PAT_BASE + self.pats.len() as u32 - 1
    }

    /// Normalizes the aliases inside `t` (a no-op for types without projections or revealed opaques).
    fn normalize(&mut self, t: u32) -> Result<u32, String> {
        let mask = if self.solver.has_revealed_opaques() { tf::HAS_PROJ | tf::HAS_OPAQUE } else { tf::HAS_PROJ };
        if self.solver.tcx.flags(t) & mask == 0 {
            return Ok(t);
        }
        self.stats.normalizations += 1;
        let sol = self.solver.normalize(t, 0);
        if sol.ans.status != Status::Ok {
            return Err(format!("cannot normalize ({:?})", sol.ans.status));
        }
        let n = self.solver.term(&sol);
        if self.solver.tcx.flags(n) & tf::HAS_PROJ != 0 { Err("alias stays rigid".into()) } else { Ok(n) }
    }

    /// Whether the generic type `t` of a field of `owner` may be unsized (`T: ?Sized`, slices, `dyn`, nested structs).
    fn may_be_unsized(&mut self, t: u32, owner: u32, depth: u32) -> bool {
        if depth > 32 || t == UNSET || t == 0 || t & CONST_TAG != 0 {
            return false;
        }
        let e = self.solver.tcx.ent(t);
        match e[0] {
            tk::SLICE | tk::STR | tk::DYN | tk::FOREIGN => true,
            tk::PARAM => {
                let sized = self.solver.w.lang_def[0];
                let w = self.solver.w;
                let (mut d, mut n) = (owner, 0);
                while d != u32::MAX && n < 4 {
                    let has = w.preds_of(d).iter().any(|p| {
                        p.kind == concorde_ty::consts::pk::TRAIT
                            && p.b == sized
                            && !p.neg
                            && p.a != 0
                            && self.solver.tcx.list(p.a).first() == Some(&t)
                    });
                    if has {
                        return false;
                    }
                    d = w.parent(d);
                    n += 1;
                }
                true
            }
            tk::TUPLE => {
                let l = self.solver.tcx.list(e[1]).to_vec();
                l.last().is_some_and(|&x| self.may_be_unsized(x, owner, depth + 1))
            }
            tk::ADT => {
                let Some(info) = self.table.adts.get(&e[1]) else { return false };
                if info.kind != AdtKind::Struct {
                    return false;
                }
                let Some(Field::Ty(last)) = info.variants[0].last().copied() else { return false };
                let args = self.solver.tcx.list(e[2]).to_vec();
                let inner = self.solver.tcx.subst(last, &args);
                self.may_be_unsized(inner, owner, depth + 1)
            }
            // A projection that normalizes to an unsized type (`c: <[i32] as Mirror>::Assoc`, tests/ui
            // `offset-of/offset-of-slice-normalized.rs`; rustc asks `is_sized` of the normalized type).
            // When the projection stays rigid (e.g. `S::Buffer<T>` where `trait Storage { type Buffer<T>: ?Sized; }`
            // in `heapless::spsc::QueueInner<T, S>`), check the associated type's own item bounds and `owner`'s
            // where-clauses for `Sized`; if neither establishes `Sized`, the tail field may be unsized!
            tk::ALIAS_PROJ | tk::ALIAS_INHERENT | tk::ALIAS_FREE => match self.normalize(t) {
                Ok(n) if n != t => self.may_be_unsized(n, owner, depth + 1),
                _ if e[0] == tk::ALIAS_PROJ => {
                    let sized = self.solver.w.lang_def[0];
                    let w = self.solver.w;
                    let item = e[1];
                    let item_sized = (item as usize) < w.pred_first.len()
                        && w.preds_of(item).iter().any(|p| {
                            p.kind == concorde_ty::consts::pk::TRAIT
                                && p.b == sized
                                && !p.neg
                                && p.a != 0
                                && self.solver.tcx.list(p.a).first().is_some_and(|&self_ty| {
                                    let se = self.solver.tcx.ent(self_ty);
                                    se[0] == tk::ALIAS_PROJ && se[1] == item
                                })
                        });
                    if item_sized {
                        return false;
                    }
                    let (mut d, mut n) = (owner, 0);
                    while d != u32::MAX && n < 4 {
                        let has = (d as usize) < w.pred_first.len()
                            && w.preds_of(d).iter().any(|p| {
                                p.kind == concorde_ty::consts::pk::TRAIT
                                    && p.b == sized
                                    && !p.neg
                                    && p.a != 0
                                    && self.solver.tcx.list(p.a).first() == Some(&t)
                            });
                        if has {
                            return false;
                        }
                        d = w.parent(d);
                        n += 1;
                    }
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn adt_instance(&mut self, def: u32, args_list: u32) -> Result<Rc<Adt<u32>>, String> {
        let table = Arc::clone(&self.table);
        let info = table.adts.get(&def).ok_or_else(|| format!("no ADT info for def {def}"))?;
        let args = self.solver.tcx.list(args_list).to_vec();
        let mut variants = Vec::with_capacity(info.variants.len());
        for (vi, v) in info.variants.iter().enumerate() {
            let mut fs = Vec::with_capacity(v.len());
            for (fi, f) in v.iter().enumerate() {
                self.stats.substitutions += 1;
                fs.push(match *f {
                    Field::Ty(t) => {
                        let s = self.solver.tcx.subst(t, &args);
                        self.normalize(s).map_err(|why| {
                            if why.contains(" in field ") {
                                why
                            } else {
                                let p = if !info.path.is_empty() {
                                    info.path.clone()
                                } else if let Some(d) = self.dump {
                                    d.path(def)
                                } else {
                                    format!("def#{def}")
                                };
                                if info.kind == AdtKind::Enum {
                                    format!("{why} in field {vi}.{fi} of {p}")
                                } else {
                                    format!("{why} in field {fi} of {p}")
                                }
                            }
                        })?
                    }
                    Field::Pat { base, start, end } => {
                        let b = self.solver.tcx.subst(base, &args);
                        self.pat_id(b, start, end)
                    }
                });
            }
            variants.push(fs);
        }
        let discrs = info.discrs.clone()?;
        let maybe_unsized = info.kind == AdtKind::Struct
            && match info.variants[0].last() {
                Some(Field::Ty(last)) => self.may_be_unsized(*last, def, 0),
                _ => false,
            };
        let special = info.path == "core::cell::UnsafeCell" || info.path == "core::pin::unsafe_pinned::UnsafePinned";
        Ok(Rc::new(Adt {
            kind: info.kind,
            repr: info.repr,
            variants,
            discrs,
            maybe_unsized,
            special_no_niche: special,
        }))
    }

    fn pat_kind(&mut self, i: usize) -> Kind<u32> {
        let (base, end, start) = self.pats[i];
        let end = match end {
            Some(e) => e,
            None => match self.kind(base) {
                Kind::Int(i, _) => int_max(i.size()),
                Kind::Char => 0x10FFFF,
                Kind::RawPtr(_) | Kind::Ref(_) | Kind::FnPtr => int_max(POINTER_SIZE),
                _ => return Kind::Bad("pattern base".into()),
            },
        };
        Kind::Pat(base, WrappingRange { start, end })
    }
}

fn int_of(width: u32, signed: bool) -> Kind<u32> {
    let i = [Integer::I8, Integer::I16, Integer::I32, Integer::I64, Integer::I128, Integer::I64][width.min(5) as usize];
    Kind::Int(i, signed)
}

impl TyCx for HeaderCx<'_> {
    type Ty = u32;

    fn shared_index(&self, t: u32) -> Option<usize> {
        (t < self.shared_below && t != 0).then_some(t as usize)
    }

    fn field_heats(&mut self, t: u32) -> Option<Vec<crate::optimize::FieldHeat>> {
        let d = self.dump?;
        if t >= PAT_BASE || t == 0 || t == UNSET || t & CONST_TAG != 0 {
            return None;
        }
        let e = self.solver.tcx.ent(t);
        if e[0] != tk::ADT {
            return None;
        }
        let def_id = e[1];
        let info = self.table.adts.get(&def_id)?;
        if info.kind != AdtKind::Struct || info.repr.inhibit_struct_field_reordering() {
            return None;
        }
        let def = d.defs.get(def_id as usize)?;
        if def.node == concorde_ty::consts::NONE {
            return None;
        }
        let p = &d.c.parsed;
        let head = p.ast.head.as_slice();
        let dead = d.c.dead.as_slice();
        let fields_node = d
            .children(def.node)
            .into_iter()
            .find(|&c| concorde_syntax::ast::kind_of(head[c as usize]) == concorde_syntax::ast::FIELDS)?;
        let mut heats = Vec::new();
        for f in d.children(fields_node) {
            if concorde_syntax::ast::kind_of(head[f as usize]) != concorde_syntax::ast::FIELD
                || dead.get(f as usize).copied().unwrap_or(0) != 0
            {
                continue;
            }
            let name_sym = d.def_of(f).and_then(|id| d.defs.get(id as usize)).map(|fd| fd.name);
            let h = match name_sym {
                Some(sym) if sym != concorde_ty::consts::NONE => {
                    crate::optimize::classify_field_name(&d.sym(sym))
                }
                _ => crate::optimize::FieldHeat::Normal,
            };
            heats.push(h);
        }
        (heats.len() == info.variants.first().map_or(0, Vec::len)).then_some(heats)
    }

    fn ptr_tag_cert(&mut self, t: u32) -> Option<crate::optimize::ClosedWorldCert> {
        let certs = self.ptr_tag_certs.as_ref()?;
        if t >= PAT_BASE || t == 0 || t == UNSET || t & CONST_TAG != 0 {
            return None;
        }
        let e = self.solver.tcx.ent(t);
        (e[0] == tk::ADT).then(|| certs.get(&e[1]).copied()).flatten()
    }

    fn text(&mut self, t: u32) -> String {
        if t >= PAT_BASE {
            return format!("{{pattern #{}}}", t - PAT_BASE);
        }
        match self.dump {
            Some(d) => Printer::new(self.solver.tcx.view(), d).ty(t),
            None => format!("ty#{t}"),
        }
    }

    fn kind(&mut self, t: u32) -> Kind<u32> {
        if t >= PAT_BASE && t & CONST_TAG == 0 {
            return self.pat_kind((t - PAT_BASE) as usize);
        }
        if t == 0 || t == UNSET || t & CONST_TAG != 0 {
            return Kind::Bad("missing type".into());
        }
        let e = self.solver.tcx.ent(t);
        match e[0] {
            tk::BOOL => Kind::Bool,
            tk::CHAR => Kind::Char,
            tk::STR => Kind::Str,
            tk::NEVER => Kind::Never,
            tk::INT => int_of(e[1], true),
            tk::UINT => int_of(e[1], false),
            tk::FLOAT => Kind::Float([Float::F16, Float::F32, Float::F64, Float::F128][e[1].min(3) as usize]),
            tk::TUPLE => Kind::Tuple(self.solver.tcx.list(e[1]).to_vec()),
            tk::ARRAY => {
                let c = self.solver.tcx.list(e[2]);
                let len = (c.len() >= 4 && c[0] == ck::VALUE).then(|| c[2] as u64 | (c[3] as u64) << 32);
                Kind::Array(e[1], len)
            }
            tk::SLICE => Kind::Slice(e[1]),
            tk::PTR_CONST | tk::PTR_MUT => Kind::RawPtr(e[1]),
            tk::REF | tk::REF_MUT => Kind::Ref(e[1]),
            tk::FN_DEF => Kind::FnDef,
            tk::FN_PTR => Kind::FnPtr,
            tk::CLOSURE if self.solver.tcx.coro_of(t).is_some() => {
                let ups = self.solver.tcx.list(e[2]).last().map(|&u| self.solver.tcx.ent(u));
                let ups = match ups {
                    Some(u) if u[0] == tk::TUPLE => self.solver.tcx.list(u[1]).to_vec(),
                    _ => vec![],
                };
                Kind::Coroutine(ups, self.coro_body.get(&t).cloned())
            }
            tk::CLOSURE => {
                let l = self.solver.tcx.list(e[2]);
                match l.last().map(|&u| self.solver.tcx.ent(u)) {
                    Some(u) if u[0] == tk::TUPLE => Kind::Closure(self.solver.tcx.list(u[1]).to_vec()),
                    Some(_) => Kind::Closure(vec![]),
                    None => Kind::Bad("closure without captures".into()),
                }
            }
            tk::FOREIGN => Kind::Foreign,
            tk::DYN => Kind::Dyn,
            tk::ADT => {
                if let Some(a) = self.shapes.get(&t) {
                    return Kind::Adt(a.clone());
                }
                match self.adt_instance(e[1], e[2]) {
                    Ok(a) => {
                        self.shapes.insert(t, a.clone());
                        Kind::Adt(a)
                    }
                    Err(why) => Kind::Bad(why),
                }
            }
            tk::ALIAS_PROJ | tk::ALIAS_INHERENT | tk::ALIAS_FREE | tk::ALIAS_OPAQUE => match self.normalize(t) {
                Ok(n) if n != t => self.kind(n),
                Ok(_) => Kind::Bad("alias".into()),
                Err(why) => Kind::Bad(why),
            },
            tk::PARAM => Kind::Bad("type parameter".into()),
            tk::ERROR => Kind::Bad(format!("error type ({})", err::NAMES.get(e[1] as usize).copied().unwrap_or("?"))),
            _ => Kind::Bad("inference variable".into()),
        }
    }
}

impl HeaderCx<'_> {
    /// ADT fields whose generic type the front end could not lower: `(ADT path, variant, field, type text)`.
    pub fn error_fields(&mut self) -> Vec<(String, usize, usize, String)> {
        let mut out = Vec::new();
        let mut defs: Vec<u32> = self.table.adts.keys().copied().collect();
        defs.sort();
        for def in defs {
            let info = self.table.adts[&def].clone();
            for (vi, v) in info.variants.iter().enumerate() {
                for (fi, f) in v.iter().enumerate() {
                    let Field::Ty(t) = *f else { continue };
                    if t == 0 || self.solver.tcx.flags(t) & (tf::HAS_ERROR | tf::HAS_UNSUPPORTED) != 0 {
                        let text = if t == 0 { "<missing>".to_string() } else { self.text(t) };
                        let p = if !info.path.is_empty() {
                            info.path.clone()
                        } else if let Some(d) = self.dump {
                            d.path(def)
                        } else {
                            format!("def#{def}")
                        };
                        out.push((p, vi, fi, text));
                    }
                }
            }
        }
        out
    }
}
