//! Partial moves out of locals: a part moved out (`let s = x.name;`, `let v = *boxed;`) leaves the rest of the local
//! to be dropped, which is rustc's drop elaboration with a flag per moved path.
//!
//! A path is a list of steps from the local: a field index, or `BOX_STEP` for a box's contents. Before the body is
//! lowered, a scan collects per local the paths a value expression could move out of (field and box-deref chains
//! rooted at the local, of a type that needs drop, not borrowed); `declare_local` gives each a flag (zeroed with the
//! others at entry). A move of a part sets its flag instead of clearing the local's; the local's drop then drops the
//! parts whose flags are clear, and frees a box whose contents moved without dropping them. Whole reinitialization
//! clears the part flags; an assignment to a part drops its old value only if it was not moved out.

use crate::R;
use crate::fx::{DropEnt, Fx, Pl};
use crate::nodes::Body;
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::tycx::Kind;
use concorde_resolve::consts::res;
use concorde_ty::solve_cpu::tcx::FxMap;

/// The path step into a box's contents.
pub const BOX_STEP: u32 = u32::MAX;
/// The path step into variant `vi` of an enum (`VAR_STEP | vi`), before the field's.
pub const VAR_STEP: u32 = 0x8000_0000;

impl Fx<'_, '_, '_> {
    /// The local (its binding root) and the path of place expression `n`, when `n` names a part of a local through
    /// fields of structs and tuples and box contents only (a move out of it leaves the rest of the local).
    pub fn move_path(&mut self, n: u32) -> Option<(u32, Vec<u32>)> {
        let mut rev: Vec<u32> = vec![];
        let mut c = n;
        for _ in 0..64 {
            match self.nk(c) {
                k::E_PAREN => c = self.kids(c)[0],
                k::E_FIELD | k::E_TUPLE_FIELD => {
                    let base = self.kids(c)[0];
                    let bt = self.ety(base).ok()?;
                    let single = match self.cx.kind_of(bt) {
                        Kind::Adt(a) => a.variants.len() == 1 && !self.cx.has_drop_impl(bt),
                        Kind::Tuple(_) => true,
                        _ => false,
                    };
                    if !single || self.cx.tkind(bt) == concorde_ty::consts::tk::ADT && self.is_union(bt) {
                        return None;
                    }
                    rev.push(self.field_index(c, bt).ok()? as u32);
                    // The base's adjustments come first (autoderef through boxes only), so they go on after the field.
                    let mut t = self.nty(base).ok()?;
                    let mut steps = vec![];
                    for a in self.tb.adj.get(&base).cloned().unwrap_or_default() {
                        match a {
                            Adj::Deref { overloaded: false } => {
                                t = self.cx.box_inner(t)?;
                                steps.push(BOX_STEP);
                            }
                            _ => return None,
                        }
                    }
                    rev.extend(steps.into_iter().rev());
                    c = base;
                }
                k::E_UNARY if self.fl(c) & 3 == k::U_DEREF => {
                    let op = self.kids(c)[0];
                    if self.tb.adj.get(&op).is_some_and(|a| !a.is_empty()) {
                        return None;
                    }
                    let ot = self.nty(op).ok()?;
                    self.cx.box_inner(ot)?;
                    rev.push(BOX_STEP);
                    c = op;
                }
                k::E_PATH | k::E_FIELD_INIT if self.nk(c) == k::E_PATH || self.kids(c).is_empty() => {
                    let r = self.tb.body.res[c as usize];
                    if res::class(r) != res::LOCAL {
                        return None;
                    }
                    rev.reverse();
                    return Some((self.binding_root(res::payload(r)), rev));
                }
                _ => return None,
            }
        }
        None
    }

    /// `move_path` of `n` after its own builtin derefs of boxes, the place a by-value use of `n` moves out of: a
    /// method receiver found through a box (`s.x.with(..)` with `x: Box<D>` and `with(self)` moves `*s.x`).
    pub fn move_path_adj(&mut self, n: u32) -> Option<(u32, Vec<u32>)> {
        let (v, mut path) = self.move_path(n)?;
        let Some(adjs) = self.tb.adj.get(&n).filter(|a| !a.is_empty()).cloned() else { return Some((v, path)) };
        let mut t = self.nty(n).ok()?;
        for a in adjs {
            if !matches!(a, Adj::Deref { overloaded: false }) {
                break;
            }
            t = self.cx.box_inner(t)?;
            path.push(BOX_STEP);
        }
        Some((v, path))
    }

    fn is_union(&mut self, t: u32) -> bool {
        let d = self.cx.ent(t)[1];
        self.cx.w.kind(d) == concorde_resolve::consts::dk::UNION
    }

    /// Per local, the paths a value expression of the body may move out of (an over-approximation: a flag that is
    /// never set changes nothing).
    fn scan_moves(&mut self) -> FxMap<u32, Vec<Vec<u32>>> {
        let mut out: FxMap<u32, Vec<Vec<u32>>> = FxMap::default();
        let n_nodes = self.tb.body.kind.len() as u32;
        for n in 0..n_nodes {
            let kd = self.nk(n);
            let is_deref = kd == k::E_UNARY && self.fl(n) & 3 == k::U_DEREF;
            if !(kd == k::E_FIELD || kd == k::E_TUPLE_FIELD || is_deref || kd == k::E_CALL) {
                continue;
            }
            // Borrowed, projected further, assigned to, or a method receiver taken by reference: not a move of this
            // place. A receiver without adjustments, or found through boxes, is passed by value (`self.a =
            // self.a.with(x)` moves `self.a` out, and the assignment then must not drop it again).
            let adjs = self.tb.adj.get(&n);
            if adjs.is_some_and(|a| a.iter().any(|x| matches!(x, Adj::Borrow { .. }))) {
                continue;
            }
            let p = self.tb.body.parent[n as usize];
            if p != concorde_check::ast::NONE {
                let first = self.kids(p).first() == Some(&n);
                match self.nk(p) {
                    k::E_REF => continue,
                    k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX | k::E_ASSIGN | k::E_ASSIGN_OP if first => continue,
                    k::E_METHOD
                        if first
                            && adjs
                                .is_some_and(|a| a.iter().any(|x| !matches!(x, Adj::Deref { overloaded: false }))) =>
                    {
                        continue;
                    }
                    k::E_UNARY if self.fl(p) & 3 == k::U_DEREF => continue,
                    _ => {}
                }
            }
            if kd == k::E_CALL {
                // A boxed callable called (`call_once` moves the contents out).
                let callee = self.kids(n)[0];
                if let Ok(ct) = self.nty(callee)
                    && self.cx.box_inner(ct).is_some()
                    && let Some((v, mut path)) = self.move_path(callee)
                {
                    path.push(BOX_STEP);
                    let e = out.entry(v).or_default();
                    if !e.contains(&path) {
                        e.push(path);
                    }
                }
                continue;
            }
            let Ok(t) = self.nty(n) else { continue };
            if !self.cx.needs_drop(t) {
                continue;
            }
            if let Some((v, path)) = self.move_path_adj(n)
                && !path.is_empty()
            {
                let e = out.entry(v).or_default();
                if !e.contains(&path) {
                    e.push(path);
                }
            }
        }
        // Struct update syntax: the fields a literal takes from a base that is a place of a local (`S { a, ..s }`).
        for n in 0..n_nodes {
            if self.nk(n) != k::E_STRUCT || self.fl(n) & k::F_HAS_BASE == 0 {
                continue;
            }
            let kids = self.kids(n);
            let b = *kids.last().unwrap();
            let Some((v, prefix)) = self.move_path(b) else { continue };
            let Ok(t) = self.nty(n) else { continue };
            let Kind::Adt(a) = self.cx.kind_of(t) else { continue };
            if a.variants.len() != 1 {
                continue;
            }
            let def = self.cx.ent(t)[1];
            let fields = self.cx.f.fields.get(&def).cloned().unwrap_or_default();
            let given: Vec<usize> = kids[1..]
                .iter()
                .filter(|&&c| c != b && self.nk(c) == k::E_FIELD_INIT)
                .filter_map(|&c| self.tb.body.field_pos(c, &fields, |f| self.cx.w.defs[f as usize].name))
                .collect();
            for fi in 0..fields.len() {
                let ft = a.variants[0].get(fi).copied().unwrap_or(0);
                if given.contains(&fi) || ft == 0 || !self.cx.needs_drop(ft) {
                    continue;
                }
                let mut p = prefix.clone();
                p.push(fi as u32);
                let e = out.entry(v).or_default();
                if !e.contains(&p) {
                    e.push(p);
                }
            }
        }
        // Captures by value of parts of a local (2021's disjoint captures: `move || s.a`).
        let tb = self.tb.clone();
        for cl in &tb.closures {
            for cap in cl.caps.iter().filter(|c| c.kind == concorde_check::capture_place::VALUE && !c.projs.is_empty())
            {
                let Ok(pt) = self.mono(cap.place_ty) else { continue };
                if !self.cx.needs_drop(pt) {
                    continue;
                }
                if let Some(p) = self.cap_path(cap.var, &cap.projs) {
                    let e = out.entry(self.binding_root(cap.var)).or_default();
                    if !p.is_empty() && !e.contains(&p) {
                        e.push(p);
                    }
                }
            }
        }
        // Pattern bindings by value out of a place of a local (`let (a, _) = t;`, `match x.f { Some(v) => .. }`).
        for n in 0..n_nodes {
            let kids = self.kids(n);
            let (pats, scr): (Vec<u32>, u32) = match self.nk(n) {
                k::STMT_LET if self.fl(n) & k::F_LET_INIT != 0 => {
                    (vec![kids[0]], kids[if self.fl(n) & k::F_HAS_TY != 0 { 2 } else { 1 }])
                }
                k::E_LET => (vec![kids[0]], kids[1]),
                k::E_MATCH => {
                    (kids[1..].iter().filter(|&&a| self.nk(a) == k::ARM).map(|&a| self.kids(a)[0]).collect(), kids[0])
                }
                _ => continue,
            };
            let Some((v, prefix)) = self.move_path(scr) else { continue };
            let Ok(t) = self.ety(scr) else { continue };
            let Ok(vt) = self.nty(v) else { continue };
            for p in pats {
                let mut path = prefix.clone();
                let mut found = vec![];
                self.scan_pat(p, t, &mut path, &mut found);
                for mut f in found {
                    f.truncate(self.whole_len(vt, &f));
                    let e = out.entry(v).or_default();
                    if !f.is_empty() && !e.contains(&f) {
                        e.push(f);
                    }
                }
            }
        }
        out
    }

    /// The length of `path` (from a value of type `t`) without its trailing steps into enum variants whose field holds
    /// all of the enum's droppable contents: moving `Some(x)`'s `x` out of an `Option` moves all of it, so its whole
    /// flag can be cleared (no part flag, no variant test at its drop). A variant's field is never reinitialized alone.
    pub fn whole_len(&mut self, t: u32, path: &[u32]) -> usize {
        let mut tys = vec![t];
        let mut cur = t;
        let mut i = 0;
        while i < path.len() {
            let s = path[i];
            let next = if s == BOX_STEP {
                self.cx.box_inner(cur)
            } else if s & VAR_STEP != 0 {
                let Some(&fi) = path.get(i + 1) else { return path.len() };
                tys.push(cur);
                i += 1;
                self.field_tys(cur, (s & !VAR_STEP) as usize).ok().and_then(|v| v.get(fi as usize).copied())
            } else {
                match self.cx.kind_of(cur) {
                    Kind::Array(e, _) => Some(e),
                    _ => self.field_tys(cur, 0).ok().and_then(|v| v.get(s as usize).copied()),
                }
            };
            let Some(n) = next else { return path.len() };
            cur = n;
            tys.push(cur);
            i += 1;
        }
        let mut len = path.len();
        while len >= 2 && path[len - 2] != BOX_STEP && path[len - 2] & VAR_STEP != 0 {
            let (vi, fi) = ((path[len - 2] & !VAR_STEP) as usize, path[len - 1] as usize);
            let Kind::Adt(a) = self.cx.kind_of(tys[len - 2]) else { break };
            let only =
                a.variants.iter().enumerate().all(|(v, fs)| {
                    fs.iter().enumerate().all(|(f, &ft)| (v == vi && f == fi) || !self.cx.needs_drop(ft))
                });
            if !only {
                break;
            }
            len -= 2;
        }
        len
    }

    /// The paths (from `path`) of the by-value bindings of a type that needs drop in pattern `pat` matched against a
    /// place of type `ty`: `bind_pat`'s walk, without code.
    fn scan_pat(&mut self, pat: u32, ty: u32, path: &mut Vec<u32>, out: &mut Vec<Vec<u32>>) {
        if self.tb.padj.get(&pat).is_some_and(|&n| n > 0) {
            // Deref patterns through boxes only: their contents' parts.
            let Some(nb) = self.box_peels(pat, ty) else { return };
            let mut t = ty;
            for _ in 0..nb {
                t = self.cx.box_inner(t).unwrap_or(t);
            }
            let l = path.len();
            path.extend((0..nb).map(|_| BOX_STEP));
            self.scan_peeled(pat, t, path, out);
            path.truncate(l);
            return;
        }
        self.scan_peeled(pat, ty, path, out);
    }

    fn scan_peeled(&mut self, pat: u32, ty: u32, path: &mut Vec<u32>, out: &mut Vec<Vec<u32>>) {
        match self.nk(pat) {
            k::PAT_PAREN => self.scan_pat(self.kids(pat)[0], ty, path, out),
            k::PAT_OR => {
                for a in self.kids(pat) {
                    self.scan_pat(a, ty, path, out);
                }
            }
            k::PAT_BOX => {
                if let Some(inner) = self.cx.box_inner(ty) {
                    path.push(BOX_STEP);
                    self.scan_pat(self.kids(pat)[0], inner, path, out);
                    path.pop();
                }
            }
            k::PAT_IDENT if self.tb.body.res[pat as usize] == 0 => {
                if self.binding_mode(pat, ty).is_ok_and(|m| m == 0) && self.cx.needs_drop(ty) {
                    out.push(path.clone());
                }
                if self.fl(pat) & k::F_HAS_SUB != 0
                    && let Some(&sub) = self.kids(pat).first()
                {
                    self.scan_pat(sub, ty, path, out);
                }
            }
            k::PAT_TUPLE => {
                let Ok(tys) = self.field_tys(ty, 0) else { return };
                let pats = self.kids(pat);
                for (p, fi) in self.positional(&pats, tys.len()) {
                    path.push(fi as u32);
                    self.scan_pat(p, tys[fi], path, out);
                    path.pop();
                }
            }
            k::PAT_TUPLE_STRUCT | k::PAT_STRUCT => {
                let def = match self.pat_def(pat) {
                    Some(d) => d,
                    None if self.nk(pat) == k::PAT_STRUCT => self.cx.ent(ty)[1],
                    None => return,
                };
                let vi = self.cx.variant_of_def(def);
                let Ok(tys) = self.field_tys(ty, vi) else { return };
                let fields: Vec<(u32, usize, bool)> = if self.nk(pat) == k::PAT_STRUCT {
                    self.struct_fields(pat, def)
                        .into_iter()
                        .map(|(c, fi)| {
                            if self.fl(c) & k::F_SHORTHAND != 0 { (c, fi, true) } else { (self.kids(c)[0], fi, false) }
                        })
                        .collect()
                } else {
                    let pats = self.sub_pats(pat);
                    self.positional(&pats, tys.len()).into_iter().map(|(p, fi)| (p, fi, false)).collect()
                };
                let enum_ = self.is_enum(ty);
                if enum_ {
                    path.push(VAR_STEP | vi as u32);
                }
                for (p, fi, short) in fields {
                    path.push(fi as u32);
                    if short {
                        if self.binding_mode(p, tys[fi]).is_ok_and(|m| m == 0) && self.cx.needs_drop(tys[fi]) {
                            out.push(path.clone());
                        }
                    } else {
                        self.scan_pat(p, tys[fi], path, out);
                    }
                    path.pop();
                }
                if enum_ {
                    path.pop();
                }
            }
            k::PAT_SLICE if self.cx.tkind(ty) == concorde_ty::consts::tk::ARRAY => {
                let Ok((et, n)) = self.array_parts(ty) else { return };
                let pats = self.kids(pat);
                let rest = pats.iter().position(|&p| {
                    self.nk(p) == k::PAT_REST
                        || (self.nk(p) == k::PAT_IDENT
                            && self.kids(p).first().is_some_and(|&c| self.nk(c) == k::PAT_REST))
                });
                for (i, &p) in pats.iter().enumerate() {
                    if Some(i) == rest {
                        // A by-value `rest @ ..` moves the elements it covers, each its own path.
                        if self.nk(p) == k::PAT_IDENT && self.cx.needs_drop(et) {
                            let m = n.saturating_sub(pats.len() as u64 - 1);
                            let sub = self.nty(p).unwrap_or(0);
                            if sub != 0 && self.binding_mode(p, sub).is_ok_and(|b| b == 0) {
                                for j in i as u64..i as u64 + m {
                                    path.push(j as u32);
                                    out.push(path.clone());
                                    path.pop();
                                }
                            }
                        }
                        continue;
                    }
                    let ei = match rest {
                        Some(r) if i > r => n.wrapping_sub((pats.len() - i) as u64),
                        _ => i as u64,
                    };
                    path.push(ei as u32);
                    self.scan_pat(p, et, path, out);
                    path.pop();
                }
            }
            _ => {}
        }
    }

    /// Flags for the paths of local `node` that the body may move out of, under the local's drop flag `whole`.
    pub fn declare_parts(&mut self, node: u32, whole: Slot) {
        if self.move_cands.is_none() {
            let m = self.scan_moves();
            self.move_cands = Some(m);
        }
        let mut paths = self.move_cands.as_ref().and_then(|m| m.get(&node)).cloned().unwrap_or_default();
        if paths.is_empty() {
            return;
        }
        // A variant a path goes through is a path of its own (rustc's move path of `(x as Some)`), which a `match` on
        // the enum forgets on the edges to the other variants (`forget_variants`).
        for i in 0..paths.len() {
            for j in 0..paths[i].len() {
                let s = paths[i][j];
                if s != BOX_STEP && s & VAR_STEP != 0 && !paths.iter().any(|p| p[..] == paths[i][..=j]) {
                    let v = paths[i][..=j].to_vec();
                    paths.push(v);
                }
            }
        }
        let v: Vec<(Vec<u32>, Slot)> = paths.into_iter().map(|p| (p, self.flag_slot())).collect();
        self.part_flags.insert(whole, v);
    }

    /// A mutable borrow or raw address of the place expression `n`: if it is a part of a local, the variants a `match`
    /// forgot under it count as there again (rustc's `MaybeInitializedPlaces` makes every path under a mutably borrowed
    /// or raw-addressed place maybe-initialized, #90752: `opt.insert(x)` after `match opt { None => .. }`).
    pub fn reinit_variants(&mut self, n: u32) {
        if self.part_flags.is_empty() {
            return;
        }
        let Some((v, path)) = self.move_path(n) else { return };
        let Some(&whole) = self.lflag.get(&v) else { return };
        let fs: Vec<Slot> = self
            .part_flags
            .get(&whole)
            .map(|parts| {
                parts
                    .iter()
                    .filter(|(q, _)| {
                        q.starts_with(&path) && q.last().is_some_and(|&s| s != BOX_STEP && s & VAR_STEP != 0)
                    })
                    .map(|&(_, f)| f)
                    .collect()
            })
            .unwrap_or_default();
        for f in fs {
            let z = self.konst(TY_I8, 0);
            self.b.copy(TY_I8, f, z);
        }
    }

    /// The arm of a `match` on the place at `path` of local `v` (of enum type) that pattern `pat` names a variant of
    /// is entered: the other variants' paths count as moved out, as rustc's drop elaboration has it (its
    /// `MaybeInitializedPlaces` forgets them along the switch's edges), so a variant written later behind the local's
    /// back (through a raw pointer: `issue-90752-raw-ptr-shenanigans`) is not dropped where the paths say it is not
    /// there. A whole assignment to the local initializes them again.
    pub fn forget_variants(&mut self, v: u32, path: &[u32], pat: u32, ty: u32) {
        let mut p = pat;
        while self.nk(p) == k::PAT_PAREN {
            p = self.kids(p)[0];
        }
        if !matches!(self.nk(p), k::PAT_TUPLE_STRUCT | k::PAT_STRUCT | k::PAT_PATH | k::PAT_IDENT) || !self.is_enum(ty)
        {
            return;
        }
        let Some(def) = self.pat_def(p) else { return };
        if self.cx.w.kind(def) != concorde_resolve::consts::dk::VARIANT {
            return;
        }
        let vi = self.cx.variant_of_def(def) as u32;
        let Some(&whole) = self.lflag.get(&v) else { return };
        let fs: Vec<Slot> = self
            .part_flags
            .get(&whole)
            .map(|parts| {
                parts
                    .iter()
                    .filter(|(q, _)| {
                        q.len() == path.len() + 1
                            && q.starts_with(path)
                            && q[path.len()] & VAR_STEP != 0
                            && q[path.len()] != BOX_STEP
                            && q[path.len()] != VAR_STEP | vi
                    })
                    .map(|&(_, f)| f)
                    .collect()
            })
            .unwrap_or_default();
        for f in fs {
            let one = self.konst(TY_I8, 1);
            self.b.copy(TY_I8, f, one);
        }
    }

    /// The flag of part `path` of the temporary with drop flag `whole` (made on first use: a temporary is matched
    /// once, so every drop of it is emitted after the flags its patterns use exist, except on paths where they are
    /// clear).
    pub fn temp_part_flag(&mut self, whole: Slot, path: &[u32]) -> Slot {
        if let Some(&(_, f)) = self.part_flags.get(&whole).and_then(|v| v.iter().find(|(p, _)| p == path)) {
            return f;
        }
        let f = self.flag_slot();
        self.part_flags.entry(whole).or_default().push((path.to_vec(), f));
        f
    }

    /// The flag of part `path` of local `v`, if the scan gave it one.
    pub fn part_flag(&self, v: u32, path: &[u32]) -> Option<Slot> {
        let whole = *self.lflag.get(&v)?;
        self.part_flags.get(&whole)?.iter().find(|(p, _)| p == path).map(|&(_, f)| f)
    }

    /// A value was moved out of the place expression `n` names: a part of a local sets the part's flag. Returns
    /// whether it did (otherwise the caller treats it as a move of the whole local or of a temporary).
    pub fn note_part_move(&mut self, n: u32) -> bool {
        let Some((v, path)) = self.move_path_adj(n) else { return false };
        if path.is_empty() {
            return false;
        }
        match self.part_flag(v, &path) {
            Some(f) => {
                let one = self.konst(TY_I8, 1);
                self.b.copy(TY_I8, f, one);
                true
            }
            None => false,
        }
    }

    /// The contents of the box that expression `n` (at place `bp`) names were moved out (a `call_once` through it):
    /// the box is freed without dropping them.
    pub fn note_box_contents_moved(&mut self, n: u32, bp: Pl) {
        match self.move_path(n) {
            Some((v, mut path)) => {
                path.push(BOX_STEP);
                match self.part_flag(v, &path) {
                    Some(f) => {
                        let one = self.konst(TY_I8, 1);
                        self.b.copy(TY_I8, f, one);
                    }
                    // Not a part the scan saw: the box is not dropped at all (it leaks, its contents are not dropped
                    // twice).
                    None => self.note_move(n),
                }
            }
            None => self.note_temp_box_move(bp),
        }
    }

    /// Clears the part flags of the local with drop flag `whole` whose paths start with `prefix` (the parts are
    /// initialized again).
    pub fn clear_parts(&mut self, whole: Slot, prefix: &[u32]) {
        let fs: Vec<Slot> = self
            .part_flags
            .get(&whole)
            .map(|v| v.iter().filter(|(p, _)| p.starts_with(prefix)).map(|&(_, f)| f).collect())
            .unwrap_or_default();
        for f in fs {
            let z = self.konst(TY_I8, 0);
            self.b.copy(TY_I8, f, z);
        }
    }

    /// Drops the value at `pl` of type `t` (path `prefix` of a local whose part flags are `parts`), leaving out the
    /// parts whose flags are set.
    pub fn drop_parts(&mut self, pl: Pl, t: u32, prefix: &mut Vec<u32>, parts: &[(Vec<u32>, Slot)]) -> R<()> {
        if !self.cx.needs_drop(t) {
            return Ok(());
        }
        let exact = parts.iter().find(|(p, _)| p == prefix).map(|&(_, f)| f);
        let skip = self.b.new_block();
        if let Some(f) = exact {
            self.b.jmp_nz(f, skip);
        }
        let deeper = parts.iter().any(|(p, _)| p.len() > prefix.len() && p.starts_with(prefix));
        if !deeper && self.async_drops() && self.cx.needs_async_drop(t) {
            self.async_drop_value(pl, t)?;
        } else if !deeper {
            self.drop_value(pl, t)?;
        } else if let Some(inner) = self.cx.box_inner(t) {
            // The contents (minus their moved parts), then the box's own drop, which frees it.
            let (ip, it) = self.box_deref(pl, t)?;
            prefix.push(BOX_STEP);
            let r = self.drop_parts(ip, it, prefix, parts);
            prefix.pop();
            r?;
            let _ = inner;
            // `Drop for Box` frees it; its fields (a custom allocator) are dropped after, as the box's glue does (awaited
            // in an `async` body when they need async drop).
            self.drop_impl(pl, t)?;
            if self.async_drops() && self.cx.needs_async_drop(t) {
                self.async_drop_box_fields(pl, t)?;
            } else {
                self.drop_field_values(pl, t)?;
            }
        } else {
            match self.cx.kind_of(t) {
                Kind::Adt(a) if a.variants.len() > 1 => {
                    // The active variant's fields, under its `VAR_STEP`.
                    let idx = self.variant_index(pl, t)?;
                    let end = self.b.new_block();
                    for (vi, fs) in a.variants.iter().enumerate() {
                        if !fs.iter().any(|&f| self.cx.needs_drop(f)) {
                            continue;
                        }
                        let next = self.b.new_block();
                        let c = self.konst(TY_I64, vi as u64);
                        self.b.jmp_cmp(OP_JMP_NE, TY_I64, idx, c, next);
                        prefix.push(VAR_STEP | vi as u32);
                        // (A variant a `match` forgot: `forget_variants`.)
                        if let Some(&(_, f)) = parts.iter().find(|(p, _)| p == prefix) {
                            self.b.jmp_nz(f, end);
                        }
                        let r = self.drop_part_fields(pl, t, vi, fs, prefix, parts);
                        prefix.pop();
                        r?;
                        self.goto(end);
                        self.b.place(next);
                    }
                    self.enter(end);
                }
                Kind::Adt(a) if a.variants.len() == 1 => {
                    self.drop_part_fields(pl, t, 0, &a.variants[0], prefix, parts)?
                }
                Kind::Tuple(v) => self.drop_part_fields(pl, t, 0, &v, prefix, parts)?,
                Kind::Array(e, Some(n)) => {
                    // rustc's `open_drop_for_array` when some element may be moved out: the runs of elements nothing
                    // moves out of and the elements with paths, in index order, are dropped last first (a run's
                    // elements in order). When none is (rustc decides that statically, here it is the flags), the
                    // array's own glue drops them in order.
                    // (A temporary a pattern may move a part of is an open drop whatever moved: `open_drop`. A
                    // `match [a, b] { [V2(x), ..] => .., _ => .. }` drops `b` first even when the first arm did not
                    // run, as rustc does.)
                    let size = self.tl(e)?.size;
                    let d = prefix.len();
                    let open = self.b.new_block();
                    let end = self.b.new_block();
                    if self.open_drop {
                        self.goto(open);
                    } else {
                        for (_, f) in parts.iter().filter(|(p, _)| p.len() > d && p.starts_with(prefix)) {
                            self.b.jmp_nz(*f, open);
                        }
                        self.drop_value(pl, t)?;
                        self.goto(end);
                    }
                    self.b.place(open);
                    let has = |i: u32| parts.iter().any(|(p, _)| p.len() > d && p.starts_with(prefix) && p[d] == i);
                    let mut items: Vec<(u32, u32, bool)> = vec![];
                    let mut start = 0;
                    for i in 0..n as u32 {
                        if has(i) {
                            items.push((start, i, false));
                            items.push((i, i + 1, true));
                            start = i + 1;
                        }
                    }
                    items.push((start, n as u32, false));
                    let mut seq = vec![];
                    for (lo, hi, _) in items.into_iter().rev() {
                        for i in lo..hi {
                            let mut path = prefix.clone();
                            path.push(i);
                            seq.push((pl.at(i * size), e, path));
                        }
                    }
                    self.drop_ladder(seq, parts)?;
                    self.enter(end);
                }
                _ => {}
            }
        }
        self.enter(skip);
        Ok(())
    }

    /// `drop_parts` of each of `seq` (place, type, path) in order, as rustc's drop ladder: while one is dropped, the
    /// ones after it are entries (their moved parts left out), so a panic in one drop still drops the rest.
    fn drop_ladder(&mut self, seq: Vec<(Pl, u32, Vec<u32>)>, parts: &[(Vec<u32>, Slot)]) -> R<()> {
        let mut ladder: Vec<Option<DropEnt>> = vec![None; seq.len()];
        if self.unwinds && seq.len() > 1 {
            for (j, (p, t, path)) in seq.iter().enumerate().rev() {
                if !self.cx.needs_drop(*t) {
                    continue;
                }
                let flag = self.flag_slot();
                match parts.iter().find(|(q, _)| q == path) {
                    Some(&(_, moved)) => {
                        let z = self.konst(TY_I8, 0);
                        let c = self.b.cmp_new(OP_ICMP_EQ, TY_I8, moved, z);
                        self.b.copy(TY_I8, flag, c);
                    }
                    None => {
                        let one = self.konst(TY_I8, 1);
                        self.b.copy(TY_I8, flag, one);
                    }
                }
                let d = path.len();
                let deeper: Vec<(Vec<u32>, Slot)> = parts
                    .iter()
                    .filter(|(q, _)| q.len() > d && q.starts_with(path))
                    .map(|(q, f)| (q[d..].to_vec(), *f))
                    .collect();
                if !deeper.is_empty() {
                    self.part_flags.insert(flag, deeper);
                }
                let e = self.new_ent(*p, *t, flag);
                self.temps.push(e);
                ladder[j] = Some(e);
            }
        }
        for (j, (p, t, mut path)) in seq.into_iter().enumerate() {
            if let Some(e) = ladder[j] {
                let z = self.konst(TY_I8, 0);
                self.b.copy(TY_I8, e.flag, z);
                self.temps.retain(|x| x.seq != e.seq);
            }
            self.drop_parts(p, t, &mut path, parts)?;
        }
        Ok(())
    }

    /// `drop_parts` of each field of variant `vi` (types `fs`) of the value at `pl`.
    fn drop_part_fields(
        &mut self,
        pl: Pl,
        t: u32,
        vi: usize,
        fs: &[u32],
        prefix: &[u32],
        parts: &[(Vec<u32>, Slot)],
    ) -> R<()> {
        let pack = match self.cx.kind_of(t) {
            Kind::Adt(a) => a.repr.pack,
            _ => None,
        };
        let mut seq = vec![];
        for (fi, &ft) in fs.iter().enumerate() {
            let fp = self.field_pl(pl, t, vi, fi)?;
            let fp = if self.cx.needs_drop(ft) { self.aligned_field(fp, ft, pack)? } else { fp };
            let mut path = prefix.to_vec();
            path.push(fi as u32);
            seq.push((fp, ft, path));
        }
        self.drop_ladder(seq, parts)?;
        Ok(())
    }
}
