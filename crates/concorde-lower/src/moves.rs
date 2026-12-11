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
use crate::fx::{Fx, Pl};
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::tycx::Kind;
use concorde_resolve::consts::res;
use concorde_ty::solve_cpu::tcx::FxMap;

/// The path step into a box's contents.
pub const BOX_STEP: u32 = u32::MAX;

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
            // Borrowed, projected further, assigned to, or a method receiver: not a move of this place.
            if self.tb.adj.get(&n).is_some_and(|a| a.iter().any(|x| matches!(x, Adj::Borrow { .. }))) {
                continue;
            }
            let p = self.tb.body.parent[n as usize];
            if p != concorde_check::ast::NONE {
                let first = self.kids(p).first() == Some(&n);
                match self.nk(p) {
                    k::E_REF => continue,
                    k::E_FIELD | k::E_TUPLE_FIELD | k::E_METHOD | k::E_INDEX | k::E_ASSIGN | k::E_ASSIGN_OP
                        if first =>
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
            if let Some((v, path)) = self.move_path(n)
                && !path.is_empty()
            {
                let e = out.entry(v).or_default();
                if !e.contains(&path) {
                    e.push(path);
                }
            }
        }
        out
    }

    /// Flags for the paths of local `node` that the body may move out of, under the local's drop flag `whole`.
    pub fn declare_parts(&mut self, node: u32, whole: Slot) {
        if self.move_cands.is_none() {
            let m = self.scan_moves();
            self.move_cands = Some(m);
        }
        let paths = self.move_cands.as_ref().and_then(|m| m.get(&node)).cloned().unwrap_or_default();
        if paths.is_empty() {
            return;
        }
        let v: Vec<(Vec<u32>, Slot)> = paths.into_iter().map(|p| (p, self.flag_slot())).collect();
        self.part_flags.insert(whole, v);
    }

    /// The flag of part `path` of local `v`, if the scan gave it one.
    fn part_flag(&self, v: u32, path: &[u32]) -> Option<Slot> {
        let whole = *self.lflag.get(&v)?;
        self.part_flags.get(&whole)?.iter().find(|(p, _)| p == path).map(|&(_, f)| f)
    }

    /// A value was moved out of the place expression `n` names: a part of a local sets the part's flag. Returns
    /// whether it did (otherwise the caller treats it as a move of the whole local or of a temporary).
    pub fn note_part_move(&mut self, n: u32) -> bool {
        let Some((v, path)) = self.move_path(n) else { return false };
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
        if !deeper {
            self.drop_value(pl, t)?;
        } else if let Some(inner) = self.cx.box_inner(t) {
            // The contents (minus their moved parts), then the box's own drop, which frees it.
            let (ip, it) = self.box_deref(pl, t)?;
            prefix.push(BOX_STEP);
            let r = self.drop_parts(ip, it, prefix, parts);
            prefix.pop();
            r?;
            let _ = inner;
            self.drop_impl(pl, t)?;
        } else {
            let fs = match self.cx.kind_of(t) {
                Kind::Adt(a) if a.variants.len() == 1 => a.variants[0].clone(),
                Kind::Tuple(v) => v,
                _ => vec![],
            };
            let tl = self.tl(t)?;
            for (fi, ft) in fs.into_iter().enumerate() {
                let off = self.field_off(&tl, 0, fi)?;
                prefix.push(fi as u32);
                let r = self.drop_parts(pl.at(off), ft, prefix, parts);
                prefix.pop();
                r?;
            }
        }
        self.enter(skip);
        Ok(())
    }
}
