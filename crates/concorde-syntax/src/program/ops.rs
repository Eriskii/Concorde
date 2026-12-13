//! Instruction emitters and structured-control combinators of the grammar assembler.

use super::*;

impl Asm {
    pub fn jmp(&mut self, l: Label) {
        self.emit_jump(Op::Jmp, 0, 0, 0, l);
    }
    pub fn call(&mut self, r: Rule) {
        self.emit_jump(Op::Call, 0, 0, 0, r);
    }
    pub fn ret(&mut self) {
        self.emit(Op::Ret, 0, 0, 0, 0);
    }
    /// Jump if the condition holds.
    pub fn if_(&mut self, c: impl Into<Cond>, l: Label) {
        self.cond(Op::If, c.into(), l);
    }
    /// Jump if the condition does not hold.
    pub fn ifn(&mut self, c: impl Into<Cond>, l: Label) {
        self.cond(Op::IfN, c.into(), l);
    }
    fn cond(&mut self, op: Op, c: Cond, l: Label) {
        let (a, b, c3) = match c {
            Cond::One(a) => (a, 0, 0),
            Cond::Two(a, b) => (a, b, 0),
            Cond::Three(a, b, c) => (a, b, c),
        };
        self.emit_jump(op, a, b, c3, l);
    }
    /// Consume one terminal of the set or fail.
    pub fn exp(&mut self, s: Set) {
        self.emit(Op::Exp, s, 0, 0, 0);
    }
    pub fn adv(&mut self) {
        self.emit(Op::Adv, 0, 0, 0, 0);
    }
    pub fn open(&mut self, kind: u16) {
        self.emit(Op::Open, kind, 0, 0, 0);
    }
    pub fn close(&mut self) {
        self.emit(Op::Close, 0, 0, 0, 0);
    }
    pub fn leaf(&mut self, kind: u16) {
        self.emit(Op::Leaf, kind, 0, 0, 0);
    }
    pub fn setk(&mut self, kind: u16) {
        self.emit(Op::SetK, kind, 0, 0, 0);
    }
    /// OR flag bits (as in `ast::F_*`) into the innermost open node.
    pub fn flag(&mut self, bits: u32) {
        assert!(bits < 1 << 16);
        self.emit(Op::Flag, 0, 0, bits, 0);
    }
    pub fn paytok(&mut self) {
        self.emit(Op::PayTok, 0, 0, 0, 0);
    }
    pub fn paypos(&mut self) {
        self.emit(Op::PayPos, 0, 0, 0, 0);
    }
    /// Payload = index of the terminal `back` tokens before the current one.
    pub fn paypos_back(&mut self, back: u16) {
        self.emit(Op::PayPos, back, 0, 0, 0);
    }
    pub fn cntinc(&mut self) {
        self.emit(Op::CntInc, 0, 0, 0, 0);
    }
    pub fn paycnt(&mut self) {
        self.emit(Op::PayCnt, 0, 0, 0, 0);
    }
    pub fn skipg(&mut self) {
        self.emit(Op::SkipG, 0, 0, 0, 0);
    }
    /// Skip an opaque expression ending before a depth-0 token of `term`.
    pub fn skipx(&mut self, term: Set, angles: bool) {
        self.emit(Op::SkipX, term, angles as u16, 0, 0);
    }
    /// Skip any number of terminals of the set.
    pub fn skipset(&mut self, set: Set) {
        self.emit(Op::SkipSet, set, 0, 0, 0);
    }
    pub fn enter(&mut self) {
        self.emit(Op::Enter, 0, 0, 0, 0);
    }
    pub fn exit(&mut self) {
        self.emit(Op::Exit, 0, 0, 0, 0);
    }
    pub fn toend(&mut self) {
        self.emit(Op::ToEnd, 0, 0, 0, 0);
    }
    pub fn spawn(&mut self, done: Label) {
        self.emit_jump(Op::Spawn, 0, 0, 0, done);
    }
    pub fn err(&mut self) {
        self.emit(Op::Err, 0, 0, 0, 0);
    }
    /// Split a big item list into queued chunks and jump to `done`.
    pub fn splitif(&mut self, done: Label) {
        self.emit_jump(Op::SplitIf, 0, 0, 0, done);
    }
    pub fn attr(&mut self, kind: u16) {
        self.emit(Op::Attr, kind, 0, 0, 0);
    }
    /// Open a node of `kind` adopting the last completed node as its first child.
    pub fn wrap(&mut self, kind: u16) {
        self.emit(Op::Wrap, kind, 0, 0, 0);
    }
    /// Leaf over one terminal with the token index as payload.
    pub fn leafpos(&mut self, kind: u16) {
        self.emit(Op::LeafPos, kind, 0, 0, 0);
    }
    /// Binary operator step: see `Op::BinOp`. `rhs` is the rule that parses an operand (the expression rule).
    pub fn binop(&mut self, exit: Label, cast: Label, range: Label, rhs: Rule) {
        let at = self.code.len();
        self.emit(Op::BinOp, 0, 0, 0, 0);
        self.fixups.push((at, exit.0, 0));
        self.fixups.push((at, cast.0, 1));
        self.fixups.push((at, range.0, 2));
        self.fixups.push((at, rhs.0, 3));
    }
    /// Call `r` with `ctx = (ctx & !mask) | (val & mask)`; the caller's context returns with the callee.
    pub fn callx(&mut self, r: Rule, val: u16, mask: u16) {
        self.emit_jump(Op::CallX, val, mask, 0, r);
    }
    /// Change the context of the current rule (restored when it returns).
    pub fn ctx(&mut self, val: u16, mask: u16) {
        self.emit(Op::Ctx, val, mask, 0, 0);
    }
    pub fn blkmark(&mut self) {
        self.emit(Op::BlkMark, 0, 0, 0, 0);
    }
    /// `blkmark` for a brace macro call: not in a match arm (`CTX_ARM`).
    pub fn blkmark_macro(&mut self) {
        self.emit(Op::BlkMark, 2, 0, 0, 0);
    }
    /// Forget the block-like end mark: the expression that just closed is not block-like.
    pub fn blkclear(&mut self) {
        self.emit(Op::BlkMark, 1, 0, 0, 0);
    }
    /// Cut a big group's contents into chunk units (`kind`: 0 statements, 1 expressions, 2 arms, 3 fields).
    pub fn splitbody(&mut self, kind: u16, done: Label) {
        self.emit_jump(Op::SplitBody, kind, 0, 0, done);
    }
    /// Lookahead predicate jump (`invert`: jump when it does not hold).
    pub fn ifx(&mut self, sub: Look, set: Set, invert: bool, l: Label) {
        self.emit_jump(Op::IfX, sub as u16, set, invert as u16, l);
    }

    /// Jump table on the class at pos: each arm lists its classes. Unlisted classes go to `default`.
    pub fn switch(&mut self, arms: &[(&[u8], Label)], default: Label) -> u16 {
        self.switch_op(arms, default, None)
    }

    /// A label that, as a jump table target, means `RET`.
    pub fn ret_target(&self) -> Label {
        Label(usize::MAX)
    }

    /// Another `SWITCH` instruction over an existing jump table (see the table id `switch` returned).
    pub fn switch_again(&mut self, table: u16) {
        self.emit(Op::Switch, table, 0, 0, 0);
    }

    /// Fused plain path (see `Op::Path`); jumps to `slow` when the path is not plain.
    pub fn path(&mut self, kind: u16, mode: u16, slow: Label) {
        self.emit_jump(Op::Path, kind, mode, 0, slow);
    }

    /// Jump table on a native classification of the position (`sub` is a `Look` classifier); arms list values.
    pub fn switchx(&mut self, sub: Look, arms: &[(&[u8], Label)], default: Label) -> u16 {
        self.switch_op(arms, default, Some(sub))
    }

    fn switch_op(&mut self, arms: &[(&[u8], Label)], default: Label, sub: Option<Look>) -> u16 {
        let t = self.tables.len();
        self.tables.push([0; 128]);
        for c in 0..128 {
            self.table_fixups.push((t, c, default.0));
        }
        for (cls, l) in arms {
            for &c in *cls {
                self.table_fixups.retain(|&(tt, cc, _)| !(tt == t && cc == c as usize));
                self.table_fixups.push((t, c as usize, l.0));
            }
        }
        match sub {
            None => self.emit(Op::Switch, t as u16, 0, 0, 0),
            Some(x) => self.emit(Op::SwitchX, t as u16, x as u16, 0, 0),
        }
        t as u16
    }

    // ---- combinators -------------------------------------------------------------------------------------

    /// `if cond { body }`
    pub fn when(&mut self, c: impl Into<Cond>, body: impl FnOnce(&mut Asm)) {
        let end = self.label();
        self.ifn(c, end);
        body(self);
        self.bind(end);
    }

    /// `if cond { then } else { otherwise }`
    pub fn when_else(&mut self, c: impl Into<Cond>, then: impl FnOnce(&mut Asm), otherwise: impl FnOnce(&mut Asm)) {
        let (els, end) = (self.label(), self.label());
        self.ifn(c, els);
        then(self);
        self.jmp(end);
        self.bind(els);
        otherwise(self);
        self.bind(end);
    }

    /// `while cond { body }`
    pub fn while_(&mut self, c: impl Into<Cond>, body: impl FnOnce(&mut Asm)) {
        let (top, end) = (self.label(), self.label());
        self.bind(top);
        self.ifn(c, end);
        body(self);
        self.jmp(top);
        self.bind(end);
    }

    /// Comma-separated items of the group at pos: `ENTER item (, item)* ,? EXIT`.
    pub fn comma_group(&mut self, eof: Set, comma: Set, mut item: impl FnMut(&mut Asm)) {
        self.enter();
        let (top, end) = (self.label(), self.label());
        self.bind(top);
        self.if_(eof, end);
        item(self);
        self.ifn(comma, end);
        self.adv();
        self.jmp(top);
        self.bind(end);
        self.exit();
    }
}
