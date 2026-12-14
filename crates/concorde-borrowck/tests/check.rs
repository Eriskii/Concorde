//! The checks on hand-made points (`ir.rs`): conflicts by kind and place, loans leaving scope at their carriers' last
//! use, two-phase borrows, moves and reinitialization, storage ends, the return place, rustc's grouping of errors.

use concorde_borrowck::ir::*;
use concorde_borrowck::{Stats, check, flow};

/// A body under construction: one block, locals with values.
struct T {
    ir: Ir,
}

impl T {
    fn new(n_locals: u32) -> T {
        let mut ir = Ir::default();
        ir.blocks.push(vec![]);
        ir.succ.push(vec![]);
        ir.ret_val = NONE;
        for l in 0..n_locals {
            ir.paths.push(Place::local(l));
            ir.locals.push(Local { node: 100 + l, mutable: true, val: l, path: l, ty: 0, param: false, moved: false });
        }
        ir.n_vals = n_locals;
        T { ir }
    }
    fn pt(&mut self, op: u8, a: u32, b: u32, node: u32) {
        match op {
            op::MOVE | op::DECL => self.ir.n_moves += 1,
            op::ASSIGN => self.ir.n_assigns += 1,
            _ => {}
        }
        self.ir.blocks[0].push(Pt { op, a, b, node });
    }
    fn place(&mut self, p: Place) -> u32 {
        self.ir.places.push(p);
        (self.ir.places.len() - 1) as u32
    }
    /// `val = &[mut] place` at `node`: the loan's carrier is `val` (its TOP slot).
    fn borrow(&mut self, place: Place, mutable: bool, two_phase: bool, val: u32, node: u32) -> u32 {
        let p = self.place(place);
        self.pt(op::DEF, val, 0, node);
        let kind = if two_phase {
            acc::RESERVE
        } else if mutable {
            acc::BORROW_MUT
        } else {
            acc::BORROW
        };
        self.pt(op::ACCESS, p, kind, node);
        let l = self.ir.loans.len() as u32;
        self.ir.loans.push(Loan { place: p, mutable, two_phase, node, slot: Ir::slot(val, 0) });
        self.pt(op::LOAN, l, 0, node);
        l
    }
    fn access(&mut self, place: Place, kind: u32, node: u32) {
        let p = self.place(place);
        self.pt(op::ACCESS, p, kind, node);
    }
    fn codes(mut self) -> Vec<(u16, u32)> {
        let mut fs = flow::Scratch::default();
        let mut st = Stats::default();
        let mut e = check::run(&self.ir, &mut fs, &mut st, false);
        concorde_borrowck::group(&mut e);
        self.ir.blocks.clear();
        e.iter().map(|e| (e.code, e.node)).collect()
    }
}

#[test]
fn two_mutable_borrows() {
    // let a = &mut x; let b = &mut x; use(a)
    let mut t = T::new(3);
    t.borrow(Place::local(0), true, false, 1, 10);
    t.borrow(Place::local(0), true, false, 2, 11);
    t.pt(op::USE, 1, 0, 12);
    assert_eq!(t.codes(), vec![(499, 11)]);
}

#[test]
fn dead_loan_no_error() {
    // let a = &mut x; let b = &mut x; (a never used again)
    let mut t = T::new(3);
    t.borrow(Place::local(0), true, false, 1, 10);
    t.borrow(Place::local(0), true, false, 2, 11);
    t.pt(op::USE, 2, 0, 12);
    assert_eq!(t.codes(), vec![]);
}

#[test]
fn write_while_borrowed_and_disjoint_fields() {
    let mut t = T::new(3);
    t.borrow(Place::local(0).with(Proj::Field(0)), false, false, 1, 10);
    t.access(Place::local(0).with(Proj::Field(1)), acc::WRITE, 11);
    t.access(Place::local(0).with(Proj::Field(0)), acc::WRITE, 12);
    t.pt(op::USE, 1, 0, 13);
    assert_eq!(t.codes(), vec![(506, 12)]);
}

#[test]
fn two_phase_borrow() {
    // v.push(v.len()): reserve, shared read, activate: fine.
    let mut t = T::new(3);
    let l = t.borrow(Place::local(0), true, true, 1, 10);
    t.borrow(Place::local(0), false, false, 2, 11);
    t.pt(op::USE, 2, 0, 11);
    t.pt(op::ACTIVATE, l, 0, 12);
    t.pt(op::USE, 1, 0, 12);
    assert_eq!(t.codes(), vec![]);
    // let r = &v; v.push(1); use(r): the activation conflicts.
    let mut t = T::new(3);
    t.borrow(Place::local(0), false, false, 2, 9);
    let l = t.borrow(Place::local(0), true, true, 1, 10);
    t.pt(op::ACTIVATE, l, 0, 12);
    t.pt(op::USE, 1, 0, 12);
    t.pt(op::USE, 2, 0, 13);
    assert_eq!(t.codes(), vec![(502, 12)]);
}

#[test]
fn moves() {
    // let y = x; use(x) -> E0382; x = ..; use(x) fine.
    let mut t = T::new(2);
    t.access(Place::local(0), acc::MOVE, 10);
    t.pt(op::MOVE, 0, 0, 10);
    t.access(Place::local(0), acc::READ, 11);
    t.access(Place::local(0), acc::READ, 12);
    t.access(Place::local(0), acc::WRITE, 13);
    t.pt(op::INIT, 0, 0, 13);
    t.access(Place::local(0), acc::READ, 14);
    // One use of a moved local is reported (rustc's grouping).
    assert_eq!(t.codes(), vec![(382, 11)]);
}

#[test]
fn dead_while_borrowed() {
    // let r; { let x; r = &x; } use(r)
    let mut t = T::new(3);
    t.borrow(Place::local(0), false, false, 2, 10);
    t.pt(op::DEF, 1, 0, 11);
    t.pt(op::USE, 2, 0, 11);
    t.ir.edges.push((Ir::slot(2, 0), Ir::slot(1, 0)));
    t.pt(op::DEAD, 0, 0, 12);
    t.pt(op::USE, 1, 0, 13);
    assert_eq!(t.codes(), vec![(597, 10)]);
    // The same loan carried into the return place: E0515.
    let mut t = T::new(3);
    t.ir.ret_val = 1;
    t.borrow(Place::local(0), false, false, 2, 10);
    t.pt(op::DEF, 1, 0, 11);
    t.pt(op::USE, 2, 0, 11);
    t.ir.edges.push((Ir::slot(2, 0), Ir::slot(1, 0)));
    t.pt(op::DEAD, 0, 0, 12);
    t.pt(op::USE, 1, 0, 13);
    assert_eq!(t.codes(), vec![(515, 10)]);
}

#[test]
fn reborrow_behind_shared_is_not_killed_by_shallow_write() {
    // let a = &mut *p; p = q; use(a): the shallow write of `p` does not reach `*p`.
    let mut t = T::new(3);
    t.borrow(Place::local(0).with(Proj::Deref(Ptr::Mut)), true, false, 1, 10);
    t.access(Place::local(0), acc::WRITE, 11);
    t.pt(op::USE, 1, 0, 12);
    assert_eq!(t.codes(), vec![]);
}
