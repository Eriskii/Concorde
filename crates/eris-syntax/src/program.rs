//! Assembler for parser machine programs: labels, class sets, jump tables and combinators for the grammar files.

use crate::classes;
use crate::isa::*;
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Label(usize);
/// A grammar rule: a label that `Asm::call` jumps to and `Asm::def` binds.
pub type Rule = Label;
/// A set id (class bitmap).
pub type Set = u16;

/// A branch condition: classes of up to three consecutive terminals starting at the current one.
#[derive(Clone, Copy)]
pub enum Cond {
    One(Set),
    Two(Set, Set),
    Three(Set, Set, Set),
}
impl From<Set> for Cond {
    fn from(s: Set) -> Cond {
        Cond::One(s)
    }
}
impl From<(Set, Set)> for Cond {
    fn from((a, b): (Set, Set)) -> Cond {
        Cond::Two(a, b)
    }
}
impl From<(Set, Set, Set)> for Cond {
    fn from((a, b, c): (Set, Set, Set)) -> Cond {
        Cond::Three(a, b, c)
    }
}

/// An assembled program, ready to upload.
pub struct Program {
    pub code: Vec<u32>,
    pub sets: Vec<u32>,
    pub jump_tables: Vec<u32>,
    pub entry_pc: [u32; N_ENTRIES],
    /// pc -> rule name, for diagnostics.
    names: Vec<(u32, String)>,
    set_classes: Vec<Vec<u8>>,
}

impl Program {
    pub fn len(&self) -> usize {
        self.code.len() / 2
    }

    pub fn is_empty(&self) -> bool {
        self.code.is_empty()
    }

    /// Rule that contains `pc`.
    pub fn rule_at(&self, pc: u32) -> &str {
        let i = self.names.partition_point(|(p, _)| *p <= pc);
        if i == 0 { "?" } else { &self.names[i - 1].1 }
    }

    /// Human text for a failing instruction.
    pub fn describe(&self, pc: u32) -> String {
        let rule = self.rule_at(pc);
        let ins = [self.code[pc as usize * 2], self.code[pc as usize * 2 + 1]];
        let (op, a) = ((ins[0] & 0xFF) as u8, ((ins[0] >> 8) & 0xFFF) as usize);
        match op {
            OP_EXP => {
                let names: Vec<String> = self.set_classes[a].iter().take(8).map(|&c| classes::class_name(c)).collect();
                format!("in `{rule}`: expected one of {}", names.join(", "))
            }
            OP_ERR => format!("in `{rule}`: unexpected token"),
            OP_SPAWN => format!("in `{rule}`: expected `{{`"),
            _ => format!("in `{rule}` (pc {pc}, op {op})"),
        }
    }
}

pub struct Asm {
    code: Vec<[u32; 2]>,
    sets: Vec<[u32; 4]>,
    set_classes: Vec<Vec<u8>>,
    set_ids: HashMap<[u32; 4], Set>,
    labels: Vec<Option<u32>>,
    fixups: Vec<(usize, usize)>,
    tables: Vec<[u32; 128]>,
    table_fixups: Vec<(usize, usize, usize)>,
    names: BTreeMap<u32, String>,
    entries: [Option<Label>; N_ENTRIES],
}

impl Asm {
    pub fn new() -> Asm {
        let mut a = Asm {
            code: Vec::new(),
            sets: Vec::new(),
            set_classes: Vec::new(),
            set_ids: HashMap::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
            tables: Vec::new(),
            table_fixups: Vec::new(),
            names: BTreeMap::new(),
            entries: [None; N_ENTRIES],
        };
        // Reserved sets: 0 = none, 1 = all, 2 = path segment starters, 3 = range operators.
        a.sets.push([0; 4]);
        a.set_classes.push(vec![]);
        a.sets.push([u32::MAX; 4]);
        a.set_classes.push((0..classes::N_CLASSES as u8).collect());
        let pathseg = a.mk_set(&path_segment_classes());
        assert_eq!(pathseg, SET_PATHSEG);
        let range = a.mk_set(&[classes::DOTDOT, classes::DOTDOTEQ, classes::ELLIPSIS]);
        assert_eq!(range, SET_RANGE_OPS);
        let item_start = a.mk_set(&item_start_classes());
        assert_eq!(item_start, SET_ITEM_START);
        a.set_ids.clear();
        for (i, s) in a.sets.iter().enumerate() {
            a.set_ids.insert(*s, i as Set);
        }
        a
    }

    fn mk_set(&mut self, cls: &[u8]) -> Set {
        let mut bits = [0u32; 4];
        for &c in cls {
            bits[(c >> 5) as usize] |= 1 << (c & 31);
        }
        if let Some(&id) = self.set_ids.get(&bits) {
            return id;
        }
        let id = self.sets.len() as Set;
        self.sets.push(bits);
        let mut v: Vec<u8> = cls.to_vec();
        v.sort_unstable();
        v.dedup();
        self.set_classes.push(v);
        self.set_ids.insert(bits, id);
        id
    }

    /// Set of the given classes (deduplicated).
    pub fn s(&mut self, cls: &[u8]) -> Set {
        self.mk_set(cls)
    }

    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    pub fn bind(&mut self, l: Label) {
        assert!(self.labels[l.0].is_none(), "label bound twice");
        self.labels[l.0] = Some(self.code.len() as u32);
    }

    /// Declares a rule (forward reference).
    pub fn rule(&mut self) -> Rule {
        self.label()
    }

    /// Binds a rule here and names it for diagnostics.
    pub fn def(&mut self, r: Rule, name: &str) {
        self.bind(r);
        self.names.insert(self.code.len() as u32, name.to_string());
    }

    pub fn entry(&mut self, which: u32, r: Rule) {
        self.entries[which as usize] = Some(r);
    }

    fn emit(&mut self, op: u8, a: u16, b: u16, t: u32, c: u16) {
        self.code.push(enc(op, a, b, t, c));
    }

    fn emit_jump(&mut self, op: u8, a: u16, b: u16, c: u16, l: Label) {
        self.fixups.push((self.code.len(), l.0));
        self.emit(op, a, b, 0, c);
    }

    pub fn jmp(&mut self, l: Label) {
        self.emit_jump(OP_JMP, 0, 0, 0, l);
    }
    pub fn call(&mut self, r: Rule) {
        self.emit_jump(OP_CALL, 0, 0, 0, r);
    }
    pub fn ret(&mut self) {
        self.emit(OP_RET, 0, 0, 0, 0);
    }
    /// Jump if the condition holds.
    pub fn if_(&mut self, c: impl Into<Cond>, l: Label) {
        self.cond(OP_IF, c.into(), l);
    }
    /// Jump if the condition does not hold.
    pub fn ifn(&mut self, c: impl Into<Cond>, l: Label) {
        self.cond(OP_IFN, c.into(), l);
    }
    fn cond(&mut self, op: u8, c: Cond, l: Label) {
        let (a, b, c3) = match c {
            Cond::One(a) => (a, 0, 0),
            Cond::Two(a, b) => (a, b, 0),
            Cond::Three(a, b, c) => (a, b, c),
        };
        self.emit_jump(op, a, b, c3, l);
    }
    /// Consume one terminal of the set or fail.
    pub fn exp(&mut self, s: Set) {
        self.emit(OP_EXP, s, 0, 0, 0);
    }
    pub fn adv(&mut self) {
        self.emit(OP_ADV, 0, 0, 0, 0);
    }
    pub fn open(&mut self, kind: u16) {
        self.emit(OP_OPEN, kind, 0, 0, 0);
    }
    pub fn close(&mut self) {
        self.emit(OP_CLOSE, 0, 0, 0, 0);
    }
    pub fn leaf(&mut self, kind: u16) {
        self.emit(OP_LEAF, kind, 0, 0, 0);
    }
    pub fn setk(&mut self, kind: u16) {
        self.emit(OP_SETK, kind, 0, 0, 0);
    }
    /// OR flag bits (as in `ast::F_*`) into the innermost open node.
    pub fn flag(&mut self, bits: u32) {
        assert!(bits < 1 << 16);
        self.emit(OP_FLAG, 0, 0, bits, 0);
    }
    pub fn paytok(&mut self) {
        self.emit(OP_PAYTOK, 0, 0, 0, 0);
    }
    pub fn paypos(&mut self) {
        self.emit(OP_PAYPOS, 0, 0, 0, 0);
    }
    pub fn cntinc(&mut self) {
        self.emit(OP_CNTINC, 0, 0, 0, 0);
    }
    pub fn paycnt(&mut self) {
        self.emit(OP_PAYCNT, 0, 0, 0, 0);
    }
    pub fn skipg(&mut self) {
        self.emit(OP_SKIPG, 0, 0, 0, 0);
    }
    /// Skip an opaque expression ending before a depth-0 token of `term`.
    pub fn skipx(&mut self, term: Set, angles: bool) {
        self.emit(OP_SKIPX, term, angles as u16, 0, 0);
    }
    pub fn enter(&mut self) {
        self.emit(OP_ENTER, 0, 0, 0, 0);
    }
    pub fn exit(&mut self) {
        self.emit(OP_EXIT, 0, 0, 0, 0);
    }
    pub fn toend(&mut self) {
        self.emit(OP_TOEND, 0, 0, 0, 0);
    }
    pub fn spawn(&mut self, done: Label) {
        self.emit_jump(OP_SPAWN, 0, 0, 0, done);
    }
    pub fn err(&mut self) {
        self.emit(OP_ERR, 0, 0, 0, 0);
    }
    /// Split a big item list into queued chunks and jump to `done`.
    pub fn splitif(&mut self, done: Label) {
        self.emit_jump(OP_SPLITIF, 0, 0, 0, done);
    }
    pub fn attr(&mut self, kind: u16) {
        self.emit(OP_ATTR, kind, 0, 0, 0);
    }
    /// Lookahead predicate jump (`invert`: jump when it does not hold).
    pub fn ifx(&mut self, sub: u8, set: Set, invert: bool, l: Label) {
        self.emit_jump(OP_IFX, sub as u16, set, invert as u16, l);
    }

    /// Jump table on the class at pos: each arm lists its classes. Unlisted classes go to `default`.
    pub fn switch(&mut self, arms: &[(&[u8], Label)], default: Label) {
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
        self.emit(OP_SWITCH, t as u16, 0, 0, 0);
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

    pub fn finish(mut self) -> Result<Program, String> {
        for (pc, l) in std::mem::take(&mut self.fixups) {
            let t = self.labels[l].ok_or("unbound label")?;
            self.code[pc][1] |= t;
        }
        for (t, c, l) in std::mem::take(&mut self.table_fixups) {
            self.tables[t][c] = self.labels[l].ok_or("unbound label in jump table")?;
        }
        let mut entry_pc = [0u32; N_ENTRIES];
        for (i, e) in self.entries.iter().enumerate() {
            if let Some(l) = e {
                entry_pc[i] = self.labels[l.0].ok_or("unbound entry")?;
            }
        }
        if self.code.len() >= 1 << 20 {
            return Err("program too large".into());
        }
        Ok(Program {
            code: self.code.iter().flatten().copied().collect(),
            sets: self.sets.iter().flatten().copied().collect(),
            jump_tables: self.tables.iter().flatten().copied().collect(),
            entry_pc,
            names: self.names.into_iter().collect(),
            set_classes: self.set_classes,
        })
    }
}

impl Default for Asm {
    fn default() -> Self {
        Self::new()
    }
}

/// Classes that can begin a path segment: identifiers (including contextual and tolerated reserved words) plus
/// `self`, `Self`, `crate` and `super`.
pub fn path_segment_classes() -> Vec<u8> {
    let mut v = ident_like_classes();
    v.extend([classes::KW_SELF_LOWER, classes::KW_SELF_UPPER, classes::KW_CRATE, classes::KW_SUPER]);
    v
}

/// Classes accepted where an identifier is required (mirrors which words `syn` accepts as identifiers).
pub fn ident_like_classes() -> Vec<u8> {
    use classes::*;
    vec![IDENT, MACRO_RULES, RAW, SAFE, UNION, AUTO, DEFAULT, BUILTIN, KW_GEN]
}

/// Classes that can start an item at list level (including macro invocations, which start with a path).
pub fn item_start_classes() -> Vec<u8> {
    use classes::*;
    let mut v = path_segment_classes();
    v.extend([
        HASH, DOC_OUTER, KW_PUB, KW_FN, KW_STRUCT, KW_ENUM, KW_TRAIT, KW_IMPL, KW_TYPE, KW_STATIC, KW_CONST, KW_MOD,
        KW_USE, KW_UNSAFE, KW_EXTERN, KW_ASYNC, KW_MACRO, KW_FINAL, COLONCOLON,
    ]);
    v
}
