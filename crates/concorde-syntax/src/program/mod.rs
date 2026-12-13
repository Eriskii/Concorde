//! Assembler for parser machine programs: labels, class sets, jump tables and combinators for the grammar files.
//! `ops.rs` has the instruction emitters, `sets.rs` the class sets the grammar shares.

mod ops;
mod sets;

use crate::classes;
use crate::isa::*;
use concorde_cpu::FxMap;
use std::collections::BTreeMap;

pub use sets::{
    dyn_2015_bound_classes, ident_like_classes, item_start_classes, path_segment_classes, stmt_after_brace_classes,
};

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
        let (op, a) = (Op::from_raw((ins[0] & 0xFF) as u8), ((ins[0] >> 8) & 0xFFF) as usize);
        match op {
            Some(Op::Exp) => {
                let names: Vec<String> = self.set_classes[a].iter().take(8).map(|&c| classes::class_name(c)).collect();
                format!("in `{rule}`: expected one of {}", names.join(", "))
            }
            Some(Op::Err) => format!("in `{rule}`: unexpected token"),
            Some(Op::Spawn) => format!("in `{rule}`: expected `{{`"),
            _ => format!("in `{rule}` (pc {pc}, op {})", ins[0] & 0xFF),
        }
    }
}

pub struct Asm {
    code: Vec<[u32; 2]>,
    sets: Vec<[u32; 4]>,
    set_classes: Vec<Vec<u8>>,
    set_ids: FxMap<[u32; 4], Set>,
    labels: Vec<Option<u32>>,
    fixups: Vec<(usize, usize, u8)>,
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
            set_ids: FxMap::default(),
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
        let after_brace = a.mk_set(&stmt_after_brace_classes());
        assert_eq!(after_brace, SET_STMT_AFTER_BRACE);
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

    fn emit(&mut self, op: Op, a: u16, b: u16, t: u32, c: u16) {
        self.code.push(enc(op, a, b, t, c));
    }

    fn emit_jump(&mut self, op: Op, a: u16, b: u16, c: u16, l: Label) {
        self.fixups.push((self.code.len(), l.0, 0));
        self.emit(op, a, b, 0, c);
    }

    pub fn finish(mut self) -> Result<Program, String> {
        for (pc, l, field) in std::mem::take(&mut self.fixups) {
            let t = self.labels[l].ok_or("unbound label")?;
            match field {
                0 => self.code[pc][1] |= t,
                1 => self.code[pc][0] |= t << 8,
                2 => self.code[pc][0] |= t << 20,
                _ => self.code[pc][1] |= t << 20,
            }
            if field != 0 && t >= 4096 {
                return Err("jump target does not fit a 12-bit operand".into());
            }
        }
        for (t, c, l) in std::mem::take(&mut self.table_fixups) {
            self.tables[t][c] =
                if l == usize::MAX { JT_RET } else { self.labels[l].ok_or("unbound label in jump table")? };
        }
        // Peepholes: `CALL x; RET` is `JMP x`, a jump to a `RET` is a `RET`.
        for i in 0..self.code.len() {
            let op = Op::from_raw((self.code[i][0] & 0xFF) as u8);
            let next_is_ret =
                i + 1 < self.code.len() && Op::from_raw((self.code[i + 1][0] & 0xFF) as u8) == Some(Op::Ret);
            if op == Some(Op::Call) && next_is_ret {
                self.code[i][0] = (self.code[i][0] & !0xFF) | Op::Jmp as u32;
            } else if op == Some(Op::Jmp) {
                let target = (self.code[i][1] & 0xFFFFF) as usize;
                if Op::from_raw((self.code[target][0] & 0xFF) as u8) == Some(Op::Ret) {
                    self.code[i] = [Op::Ret as u32, 0];
                }
            }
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
