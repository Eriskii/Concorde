//! The walk from a typed body to its points (`ir.rs`): expressions in evaluation order with their adjustments,
//! places, borrows (loans), copies and moves, values carrying loans and the flow between them, scopes, control flow.
//!
//! The walk follows rustc's MIR building where it matters to borrow checking: two-phase borrows for autoref'd method
//! receivers and overloaded compound assignment, unreachable code left out, a block's locals dead at its end, the
//! return place and the parameters live to the end. Closure and async block bodies are not walked (their captures
//! are borrows and moves at the closure); a construct the walk does not follow gives up on the body (no errors).

use crate::Cx;
use crate::ir::*;
use crate::sig::{ALL, INNER, TOP};
use crate::tyq::Copyness;
use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_ty::solve_cpu::goal::Clause;
use concorde_ty::solve_cpu::tcx::FxMap;

/// An evaluated expression before it is consumed: a place, a value (its value id, or NONE when it carries no loans),
/// or nothing; with its type (0 when not known).
#[derive(Clone, Debug)]
pub enum OpK {
    P(Place),
    V(u32),
}

#[derive(Clone, Debug)]
pub struct Op {
    pub k: OpK,
    pub ty: u32,
}

impl Op {
    pub fn none() -> Op {
        Op { k: OpK::V(NONE), ty: 0 }
    }
    pub fn val(v: u32, ty: u32) -> Op {
        Op { k: OpK::V(v), ty }
    }
}

/// A loop or labeled block a `break` can leave.
pub(crate) struct Exit {
    pub label: u32,
    pub brk: u32,
    /// The `continue` target (NONE for a labeled block).
    pub cont: u32,
    /// The value `break v` flows into.
    pub val: u32,
    pub scope_depth: usize,
}

pub(crate) struct B<'a, 'c> {
    pub cx: &'c Cx<'a>,
    pub tb: &'c TypedBody,
    pub ir: &'c mut Ir,
    pub sigs: &'c mut crate::sig::Sigs,
    pub carry_memo: &'c mut FxMap<u32, bool>,
    pub copy_memo: &'c mut FxMap<u32, Copyness>,
    /// By type id, across bodies: 0 not known, 1 no, 2 yes (`carries`; `is_copy` of types without parameters).
    pub carry_dense: &'c mut Vec<u8>,
    pub copy_dense: &'c mut Vec<u8>,
    pub env: &'a [Clause],
    /// The current block (a block without predecessors once the code is unreachable).
    pub cur: u32,
    pub reachable: bool,
    /// Body node of a binding -> its local.
    /// Body node of a binding -> its local (NONE: none yet).
    pub local_of: Vec<u32>,
    /// Per body node: it has adjustments (a lookup in `TypedBody::adj` only then).
    pub has_adj: Vec<bool>,
    /// The scopes' locals, innermost last: `scope_locals[scope_marks[i]..]` are scope `i`'s and its inner ones'.
    pub scope_locals: Vec<u32>,
    pub scope_marks: Vec<usize>,
    pub exits: Vec<Exit>,
    pub path_ix: FxMap<Place, u32>,
    /// Two-phase loans reserved and not yet activated, with the call node that activates them.
    pub pending: Vec<(u32, u32)>,
    pub errors: Vec<crate::Error>,
    pub closures: FxMap<u32, usize>,
    pub edition_2024: bool,
    /// The default binding mode while binding a pattern: 0 by value, 1 `ref`, 2 `ref mut`.
    pub dbm: u8,
}

/// Why the walk gave up.
pub type Gave = &'static str;

pub fn build(cx: &Cx<'_>, tb: &TypedBody, sc: &mut crate::Scratch) -> Result<Vec<crate::Error>, Gave> {
    sc.ir.clear();
    let env: &[Clause] = match cx.w.env_of.get(&tb.def) {
        Some(&i) => cx.w.envs.get(i as usize).map_or(&[], |v| v.as_slice()),
        None => &[],
    };
    let krate = cx.f.krate.get(tb.def as usize).copied().unwrap_or(0);
    let edition_2024 = cx.f.crate_edition.get(krate as usize).is_some_and(|&e| e >= 2024);
    // (The `carries` memo holds across bodies: it does not depend on the param env.)
    sc.copy.clear();
    let mut keep = std::mem::take(&mut sc.keep);
    keep.local_of.clear();
    keep.local_of.resize(tb.body.len(), NONE);
    keep.scope_locals.clear();
    keep.scope_marks.clear();
    keep.has_adj.clear();
    keep.has_adj.resize(tb.body.len(), false);
    for &n in tb.adj.keys() {
        if let Some(x) = keep.has_adj.get_mut(n as usize) {
            *x = true;
        }
    }
    keep.path_ix.clear();
    keep.closures.clear();
    keep.closures.extend(tb.closures.iter().enumerate().map(|(i, c)| (c.node, i)));
    let mut b = B {
        cx,
        tb,
        ir: &mut sc.ir,
        sigs: &mut sc.sigs,
        carry_memo: &mut sc.carry,
        copy_memo: &mut sc.copy,
        carry_dense: &mut sc.carry_dense,
        copy_dense: &mut sc.copy_dense,
        env,
        cur: 0,
        reachable: true,
        local_of: std::mem::take(&mut keep.local_of),
        has_adj: std::mem::take(&mut keep.has_adj),
        scope_locals: std::mem::take(&mut keep.scope_locals),
        scope_marks: std::mem::take(&mut keep.scope_marks),
        exits: vec![],
        path_ix: std::mem::take(&mut keep.path_ix),
        pending: vec![],
        errors: vec![],
        closures: std::mem::take(&mut keep.closures),
        edition_2024,
        dbm: 0,
    };
    let r = b.body();
    let errors = std::mem::take(&mut b.errors);
    keep.local_of = std::mem::take(&mut b.local_of);
    keep.has_adj = std::mem::take(&mut b.has_adj);
    keep.scope_locals = std::mem::take(&mut b.scope_locals);
    keep.scope_marks = std::mem::take(&mut b.scope_marks);
    keep.path_ix = std::mem::take(&mut b.path_ix);
    keep.closures = std::mem::take(&mut b.closures);
    sc.keep = keep;
    r.map(|_| errors)
}

/// The walk's maps, kept from body to body (cleared, their memory reused).
#[derive(Default)]
pub struct Keep {
    pub scope_locals: Vec<u32>,
    pub scope_marks: Vec<usize>,
    pub local_of: Vec<u32>,
    pub has_adj: Vec<bool>,
    pub path_ix: FxMap<Place, u32>,
    pub closures: FxMap<u32, usize>,
}

impl B<'_, '_> {
    // ---- blocks and points

    pub fn new_block(&mut self) -> u32 {
        let pts = self.ir.spare_pts.pop().unwrap_or_default();
        let succ = self.ir.spare_succ.pop().unwrap_or_default();
        self.ir.blocks.push(pts);
        self.ir.succ.push(succ);
        (self.ir.blocks.len() - 1) as u32
    }

    pub fn pt(&mut self, op: u8, a: u32, b: u32, node: u32) {
        match op {
            op::MOVE | op::DECL => self.ir.n_moves += 1,
            op::ASSIGN if !self.ir.locals[a as usize].mutable => self.ir.n_assigns += 1,
            _ => {}
        }
        let c = self.cur as usize;
        self.ir.blocks[c].push(Pt { op, a, b, node });
    }

    /// An edge from the current block to `to` (none from unreachable code).
    pub fn goto(&mut self, to: u32) {
        if self.reachable {
            let c = self.cur as usize;
            if !self.ir.succ[c].contains(&to) {
                self.ir.succ[c].push(to);
            }
        }
    }

    /// Continues in `b` (reachable).
    pub fn enter(&mut self, b: u32) {
        self.cur = b;
        self.reachable = true;
    }

    /// The code from here on is unreachable: its points go to a block nothing jumps to.
    pub fn unreachable(&mut self) {
        let b = self.new_block();
        self.cur = b;
        self.reachable = false;
    }

    /// Jumps to `to` and goes on in a fresh block reachable from `to`'s other predecessors only.
    pub fn jump(&mut self, to: u32) {
        self.goto(to);
        self.unreachable();
    }

    // ---- values

    pub fn new_val(&mut self) -> u32 {
        self.ir.n_vals += 1;
        self.ir.n_vals - 1
    }

    /// A value for a result of type `t`, if `t` can carry loans.
    pub fn val_for(&mut self, t: u32) -> u32 {
        if self.carries(t) { self.new_val() } else { NONE }
    }

    pub fn carries(&mut self, t: u32) -> bool {
        if !self.cx.tys.ok(t) {
            return false;
        }
        let i = t as usize;
        if i >= self.carry_dense.len() {
            self.carry_dense.resize(self.cx.tys.ents.len(), 0);
        }
        match self.carry_dense[i] {
            1 => false,
            2 => true,
            _ => {
                let c = self.cx.tys.carries(t, self.carry_memo);
                self.carry_dense[i] = 1 + c as u8;
                c
            }
        }
    }

    pub fn is_copy(&mut self, t: u32) -> bool {
        if !self.cx.tys.ok(t) {
            return true;
        }
        // A type without parameters is `Copy` or not whatever the param env.
        let i = t as usize;
        let free = self.cx.tys.ents[i][3] & concorde_ty::consts::tf::HAS_PARAM == 0;
        if free {
            if i >= self.copy_dense.len() {
                self.copy_dense.resize(self.cx.tys.ents.len(), 0);
            }
            if self.copy_dense[i] != 0 {
                return self.copy_dense[i] == 2;
            }
        }
        let c = self.cx.tys.copy(t, self.env, self.copy_memo) == Copyness::Yes;
        if free {
            self.copy_dense[i] = 1 + c as u8;
        }
        c
    }

    /// Loans in slot `from` flow into slot `to`.
    pub fn edge(&mut self, from: u32, to: u32) {
        if from != to {
            self.ir.edges.push((from, to));
        }
    }

    /// Every loan value `src` holds (bucket `sb`: TOP, INNER or ALL) flows into value `dst`'s bucket `db`.
    pub fn flow(&mut self, src: u32, sb: u8, dst: u32, db: u8) {
        if src == NONE || dst == NONE {
            return;
        }
        let dbs: &[u8] = if db == ALL { &[TOP, INNER] } else { std::slice::from_ref(&db) };
        let sbs: &[u8] = if sb == ALL { &[TOP, INNER] } else { std::slice::from_ref(&sb) };
        for &s in sbs {
            for &d in dbs {
                self.edge(Ir::slot(src, s), Ir::slot(dst, d));
            }
        }
    }

    /// `src`'s loans into `dst`, bucket for bucket.
    pub fn flow_same(&mut self, src: u32, dst: u32) {
        self.flow(src, TOP, dst, TOP);
        self.flow(src, INNER, dst, INNER);
    }

    pub fn use_val(&mut self, v: u32, node: u32) {
        if v != NONE {
            self.pt(op::USE, v, 0, node);
        }
    }

    pub fn def_val(&mut self, v: u32, node: u32) {
        if v != NONE {
            self.pt(op::DEF, v, 0, node);
        }
    }

    // ---- locals, places, paths

    /// The local of binding node `node` (declared on first sight).
    pub fn local(&mut self, node: u32) -> u32 {
        let node = self.alias_root(node);
        if let Some(&l) = self.local_of.get(node as usize)
            && l != NONE
        {
            return l;
        }
        let ty = self.tb.ty.get(node as usize).copied().unwrap_or(0);
        // `mut x` (not `ref mut x`, whose `mut` is the reference's).
        let mutable = self.tb.body.kind.get(node as usize).is_some_and(|&kd| {
            let fl = self.tb.body.flags[node as usize];
            matches!(kd, k::PAT_IDENT | k::PAT_FIELD) && fl & k::F_PAT_MUT != 0 && fl & k::F_PAT_REF == 0
        }) || self.tb.body.kind.get(node as usize) == Some(&k::SELF_PARAM)
            && self.tb.body.flags[node as usize] & (k::F_SELF_MUT | k::F_REF) == k::F_SELF_MUT;
        self.add_local(node, ty, mutable, false)
    }

    pub fn add_local(&mut self, node: u32, ty: u32, mutable: bool, param: bool) -> u32 {
        let val = self.val_for(ty);
        let l = self.ir.locals.len() as u32;
        let path = self.ir.paths.len() as u32;
        self.ir.paths.push(Place::local(l));
        self.ir.locals.push(Local { node, mutable, val, path, ty, param, moved: false });
        if (node as usize) < self.local_of.len() {
            self.local_of[node as usize] = l;
        }
        l
    }

    pub fn alias_root(&self, node: u32) -> u32 {
        let al = &self.tb.body.alias;
        let mut d = node;
        for _ in 0..64 {
            match al.get(d as usize) {
                Some(&a) if a != concorde_check::ast::NONE => d = a,
                _ => break,
            }
        }
        d
    }

    pub fn place_id(&mut self, p: &Place) -> u32 {
        let i = self.ir.places.len() as u32;
        self.ir.places.push(p.clone());
        i
    }

    /// The move path of `p` when it is one (a local through fields and box derefs).
    pub fn path_of(&mut self, p: &Place) -> Option<u32> {
        if !matches!(p.root, Root::Local(_)) {
            return None;
        }
        if !p.projs.iter().all(|x| matches!(x, Proj::Field(_) | Proj::Deref(Ptr::Box))) {
            return None;
        }
        if p.projs.is_empty()
            && let Root::Local(l) = p.root
        {
            return Some(self.ir.locals[l as usize].path);
        }
        if let Some(&i) = self.path_ix.get(p) {
            return Some(i);
        }
        let i = self.ir.paths.len() as u32;
        self.ir.paths.push(p.clone());
        self.path_ix.insert(p.clone(), i);
        Some(i)
    }

    /// The value of the root of `p` (NONE for none).
    pub fn root_val(&self, p: &Place) -> u32 {
        match p.root {
            Root::Local(l) => self.ir.locals[l as usize].val,
            Root::Temp(v) => v,
            Root::Other => NONE,
        }
    }

    /// The slots the value at place `p` holds its loans in: `(top sources, inner sources)`.
    pub fn place_slots(&self, p: &Place) -> (Vec<u32>, Vec<u32>) {
        let v = self.root_val(p);
        if v == NONE {
            return (vec![], vec![]);
        }
        let (t, i) = (Ir::slot(v, TOP), Ir::slot(v, INNER));
        match p.projs.iter().position(|x| matches!(x, Proj::Deref(Ptr::Shared | Ptr::Mut | Ptr::Raw { .. }))) {
            None => (vec![t], vec![i]),
            Some(0) => (vec![i], vec![i]),
            Some(_) => (vec![t, i], vec![t, i]),
        }
    }

    /// A use of the root's value when reading `p` reads it (a local's value read whole or in part).
    pub fn use_root(&mut self, p: &Place, node: u32) {
        let v = self.root_val(p);
        self.use_val(v, node);
    }

    // ---- consuming and borrowing

    /// The value of `o`: a place is copied or moved out (by its type), a value is itself.
    pub fn consume(&mut self, o: Op, node: u32) -> u32 {
        match o.k {
            OpK::V(v) => v,
            OpK::P(p) => self.read_place(&p, o.ty, node, true),
        }
    }

    /// Reads place `p` of type `ty` into a new value (moving it out when `ty` is not `Copy` and `may_move`).
    pub fn read_place(&mut self, p: &Place, ty: u32, node: u32, may_move: bool) -> u32 {
        let moves = may_move && ty != 0 && !self.is_copy(ty);
        let v = self.val_for(ty);
        self.def_val(v, node);
        if let Root::Local(_) = p.root {
            let id = self.place_id(p);
            self.pt(op::ACCESS, id, if moves { acc::MOVE } else { acc::READ }, node);
            if moves && let Some(path) = self.path_of(p) {
                self.pt(op::MOVE, path, 0, node);
                if let Root::Local(l) = p.root {
                    self.ir.locals[l as usize].moved = true;
                }
            }
        }
        if moves && (p.through_ptr() || matches!(p.root, Root::Temp(_)) && !p.projs.is_empty()) {
            self.move_out_of_ref(p, node);
        }
        self.use_root(p, node);
        if v != NONE {
            let (tops, inners) = self.place_slots(p);
            for s in tops {
                self.edge(s, Ir::slot(v, TOP));
            }
            for s in inners {
                self.edge(s, Ir::slot(v, INNER));
            }
        }
        v
    }

    /// E0507: a move out of data behind a reference (or a smart pointer's deref) is an error; reported only when
    /// the place is plainly behind a reference the walk saw.
    fn move_out_of_ref(&mut self, p: &Place, node: u32) {
        if p.projs.iter().any(|x| matches!(x, Proj::Deref(Ptr::Shared | Ptr::Mut))) {
            // Out of an element of a slice or array (behind the reference): E0508; else E0507.
            let elem = p.projs.iter().rev().find(|x| !matches!(x, Proj::Field(_)));
            let code = if matches!(elem, Some(Proj::Index | Proj::Elem { .. } | Proj::Sub { .. })) { 508 } else { 507 };
            let subject = match p.root {
                Root::Local(l) => self.ir.locals[l as usize].node,
                _ => NONE,
            };
            self.errors.push(crate::Error {
                code,
                node,
                msg: "cannot move out of a value which is behind a reference".into(),
                subject,
            });
        }
    }

    /// Borrows `o` (shared or mutable; `two_phase` reserves until the call `call` activates it). Returns the
    /// reference's value.
    pub fn borrow(&mut self, o: Op, mutable: bool, two_phase: Option<u32>, node: u32, check_mut: bool) -> u32 {
        let t = self.new_val();
        // The reference is made before the loan comes into scope, so the loan's region starts with it.
        self.def_val(t, node);
        match o.k {
            OpK::V(v) => {
                // A borrow of a temporary: the reference holds what the value holds.
                self.flow(v, ALL, t, INNER);
            }
            OpK::P(p) => {
                // A borrow of data behind a shared reference or a raw pointer takes no loan (rustc's
                // `ignore_borrow`: the reference is `Copy`, the data frozen or untracked); its access is still checked.
                let untracked = p.projs.iter().any(|x| matches!(x, Proj::Deref(Ptr::Shared | Ptr::Raw { .. })));
                if let Root::Local(_) = p.root
                    && untracked
                {
                    if mutable && check_mut {
                        self.check_mutable(&p, node, true);
                    }
                    let id = self.place_id(&p);
                    self.pt(op::ACCESS, id, if mutable { acc::BORROW_MUT } else { acc::BORROW }, node);
                } else if let Root::Local(_) = p.root {
                    if mutable && check_mut {
                        self.check_mutable(&p, node, true);
                    }
                    let id = self.place_id(&p);
                    let kind = match (mutable, two_phase) {
                        (true, Some(_)) => acc::RESERVE,
                        (true, None) => acc::BORROW_MUT,
                        (false, _) => acc::BORROW,
                    };
                    self.pt(op::ACCESS, id, kind, node);
                    let loan = self.ir.loans.len() as u32;
                    self.ir.loans.push(Loan {
                        place: id,
                        mutable,
                        two_phase: two_phase.is_some(),
                        node,
                        slot: Ir::slot(t, TOP),
                    });
                    self.pt(op::LOAN, loan, 0, node);
                    if let Some(call) = two_phase {
                        self.pending.push((loan, call));
                    }
                }
                // A borrow uses the local (its regions must be live where the reference is made).
                self.use_root(&p, node);
                self.reborrow_flows(&p, t, mutable);
            }
        }
        t
    }

    /// What a new reference `t` to place `p` holds: a borrow of owned data holds the data's loans; a reborrow
    /// through references holds the regions of its supporting prefixes (NLL): the references dereferenced, from the
    /// last one back, stopping after the first shared one. A mutable borrow writes back into where the data's regions
    /// live (invariance).
    fn reborrow_flows(&mut self, p: &Place, t: u32, mutable: bool) {
        let derefs: Vec<usize> = p
            .projs
            .iter()
            .enumerate()
            .filter(|(_, x)| matches!(x, Proj::Deref(Ptr::Shared | Ptr::Mut | Ptr::Raw { .. })))
            .map(|(i, _)| i)
            .collect();
        let Some(&last) = derefs.last() else {
            let v = self.root_val(p);
            self.flow(v, ALL, t, INNER);
            if mutable {
                self.flow(t, INNER, v, ALL);
            }
            return;
        };
        let at = |d: usize| p.prefix(d);
        let (tops, inners) = self.place_slots(&at(last));
        for &s in &tops {
            self.edge(s, Ir::slot(t, TOP));
        }
        for &s in &inners {
            self.edge(s, Ir::slot(t, INNER));
            if mutable {
                self.edge(Ir::slot(t, INNER), s);
            }
        }
        for &d in derefs.iter().rev() {
            if matches!(p.projs[d], Proj::Deref(Ptr::Shared)) {
                break;
            }
            let (tops, _) = self.place_slots(&at(d));
            for s in tops {
                self.edge(s, Ir::slot(t, TOP));
            }
        }
    }

    /// E0596 / E0594: a mutable borrow of (or an assignment to) a place that is not mutable.
    pub fn check_mutable(&mut self, p: &Place, node: u32, borrow: bool) {
        let Root::Local(l) = p.root else { return };
        let mut m = self.ir.locals[l as usize].mutable;
        let mut behind_shared = false;
        for x in p.projs.iter() {
            match x {
                Proj::Deref(Ptr::Shared) => {
                    m = false;
                    behind_shared = true;
                }
                Proj::Deref(Ptr::Mut) | Proj::Deref(Ptr::Raw { mutable: true }) => {
                    m = true;
                    behind_shared = false;
                }
                Proj::Deref(Ptr::Raw { mutable: false }) => {
                    m = false;
                    behind_shared = true;
                }
                _ => {}
            }
        }
        if m {
            return;
        }
        // An assignment to a whole local is E0384's (a second assignment), not this.
        if !borrow && p.projs.is_empty() {
            return;
        }
        let (code, what) = if borrow { (596, "borrow as mutable") } else { (594, "assign to") };
        let why = if behind_shared { "it is behind a `&` reference" } else { "it is not declared as mutable" };
        let subject = self.ir.locals[l as usize].node;
        self.errors.push(crate::Error { code, node, msg: format!("cannot {what} this place, as {why}"), subject });
    }

    /// Activates the two-phase loans reserved for call `call`.
    pub fn activate(&mut self, call: u32) {
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].1 == call {
                let (loan, _) = self.pending.swap_remove(i);
                self.pt(op::ACTIVATE, loan, 0, call);
            } else {
                i += 1;
            }
        }
    }

    // ---- scopes

    pub fn push_scope(&mut self) {
        self.scope_marks.push(self.scope_locals.len());
    }

    /// The number of open scopes.
    pub fn depth(&self) -> usize {
        self.scope_marks.len()
    }

    pub fn declare(&mut self, l: u32) {
        if !self.scope_marks.is_empty() {
            self.scope_locals.push(l);
        }
    }

    /// Ends the innermost scope: its locals die (latest first).
    pub fn pop_scope(&mut self, node: u32) {
        let m = self.scope_marks.pop().unwrap_or(self.scope_locals.len());
        self.kill_from(m, node);
        self.scope_locals.truncate(m);
    }

    /// The locals of `scope_locals[from..]` die, latest first.
    fn kill_from(&mut self, from: usize, node: u32) {
        for i in (from..self.scope_locals.len()).rev() {
            let l = self.scope_locals[i];
            // Its drop uses what it borrows (a guard, a struct with `Drop` and lifetimes).
            let loc = &self.ir.locals[l as usize];
            let (v, ty, moved) = (loc.val, loc.ty, loc.moved);
            if v != NONE && !moved && self.cx.tys.drop_uses(ty, 0) {
                self.use_val(v, node);
            }
            self.pt(op::DEAD, l, 0, node);
            let v = self.ir.locals[l as usize].val;
            self.def_val(v, node);
        }
    }

    /// The locals of every scope deeper than `depth` die (a jump out of them).
    pub fn kill_scopes_above(&mut self, depth: usize, node: u32) {
        let from = self.scope_marks.get(depth).copied().unwrap_or(self.scope_locals.len());
        self.kill_from(from, node);
    }

    // ---- the body

    fn body(&mut self) -> Result<(), Gave> {
        let b = &self.tb.body;
        if b.is_empty() {
            return Err("empty body");
        }
        let entry = self.new_block();
        self.ir.exit = self.new_block();
        self.enter(entry);
        let ret_ty = self.tb.ret;
        let ret = self.add_local(NONE, ret_ty, true, false);
        self.ir.ret_val = self.ir.locals[ret as usize].val;
        self.push_scope();
        // Node 0 is the owner, then the parameter list, then the body block.
        let kids = self.tb.body.kid_list(0);
        let mut body_expr = None;
        let mut pi = 0usize;
        for &c in &kids {
            match self.tb.body.kind[c as usize] {
                k::PARAMS => {
                    for p in self.tb.body.kid_list(c) {
                        self.param(p, pi)?;
                        pi += 1;
                    }
                }
                _ => body_expr = Some(c),
            }
        }
        let Some(e) = body_expr else { return Err("no body expression") };
        let v = self.val_node(e)?;
        if self.reachable {
            let rv = self.ir.ret_val;
            self.def_val(rv, e);
            self.use_val(v, e);
            self.flow(v, TOP, rv, TOP);
            self.flow(v, INNER, rv, INNER);
        }
        self.goto(self.ir.exit);
        // The exit: every local dies, the return place and the parameters are used (their regions outlive the body).
        self.cur = self.ir.exit;
        self.reachable = true;
        self.kill_from(0, 0);
        let rv = self.ir.ret_val;
        self.use_val(rv, 0);
        for i in 0..self.ir.param_vals.len() {
            let pv = self.ir.param_vals[i];
            self.use_val(pv, 0);
        }
        Ok(())
    }

    /// Parameter `p` (a `PARAM` or `SELF_PARAM` node): its pattern binds the incoming value.
    fn param(&mut self, p: u32, _i: usize) -> Result<(), Gave> {
        let kd = self.tb.body.kind[p as usize];
        let pat = match kd {
            k::PARAM => self.tb.body.kid_list(p).into_iter().find(|&c| is_pat(self.tb.body.kind[c as usize])),
            _ => Some(p),
        };
        let Some(pat) = pat else { return Ok(()) };
        let ty = self.tb.pexp.get(pat as usize).copied().filter(|&t| t != 0).unwrap_or(self.tb.ty[pat as usize]);
        let v = self.val_for(ty);
        if v != NONE {
            self.ir.param_vals.push(v);
        }
        let tmp = self.add_local(NONE, ty, true, true);
        self.ir.locals[tmp as usize].val = v;
        let path = self.ir.locals[tmp as usize].path;
        self.pt(op::INIT, path, 0, p);
        let place = Place::local(tmp);
        self.bind_pat(pat, Op { k: OpK::P(place), ty }, true)?;
        Ok(())
    }
}

/// Whether `kd` is a pattern kind.
pub(crate) fn is_pat(kd: u16) -> bool {
    (k::PAT_WILD..=k::PAT_CONST).contains(&kd)
}
