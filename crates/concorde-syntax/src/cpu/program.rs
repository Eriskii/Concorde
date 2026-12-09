//! The grammar bytecode, pre-decoded for the CPU interpreter.
//!
//! The words of `program::Program` (`w0 = op | a << 8 | b << 20`, `w1 = t | c << 20`) are unpacked once into
//! [`Ins`], class sets become one byte per (set, class) so membership is a single load, and every operand that
//! names a set, a jump target or a jump table is range-checked here so the interpreter loop never has to.

use crate::classes::N_CLASSES;
use crate::isa::*;
use crate::program::Program;

/// One decoded instruction (12 bytes).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Ins {
    pub op: Op,
    pub a: u16,
    pub b: u16,
    pub c: u16,
    pub t: u32,
}

pub struct CpuProgram {
    /// The instructions followed by one `Err` sentinel, so running off the end fails instead of reading garbage.
    pub ins: Vec<Ins>,
    /// The same instructions as the packed 64-bit words of the bytecode (`w0 | w1 << 32`), padded with `Err` to a
    /// power of two so the interpreter can fetch with `pc & word_mask` and decode fields with shifts.
    pub words: Vec<u64>,
    pub word_mask: usize,
    /// `set_tab[set * 128 + class]` is 1 when the class is in the set.
    pub set_tab: Vec<u8>,
    /// `jump[table * 128 + class]` is a pc.
    pub jump: Vec<u32>,
    pub entry_pc: [u32; N_ENTRIES],
    pub n_sets: usize,
}

impl CpuProgram {
    /// Decodes `p`, or says which instruction the CPU path cannot run.
    pub fn new(p: &Program) -> Result<CpuProgram, String> {
        let n = p.len();
        let n_sets = p.sets.len() / 4;
        let n_tables = p.jump_tables.len() / N_CLASSES;
        let mut set_tab = vec![0u8; n_sets * N_CLASSES];
        for s in 0..n_sets {
            for c in 0..N_CLASSES {
                set_tab[s * N_CLASSES + c] = ((p.sets[s * 4 + (c >> 5)] >> (c & 31)) & 1) as u8;
            }
        }
        let mut ins = Vec::with_capacity(n + 1);
        for pc in 0..n {
            let (w0, w1) = (p.code[pc * 2], p.code[pc * 2 + 1]);
            let raw = (w0 & 0xFF) as u8;
            let op = Op::from_raw(raw).ok_or_else(|| format!("pc {pc}: opcode {raw} is not implemented on the CPU"))?;
            let i =
                Ins { op, a: ((w0 >> 8) & 0xFFF) as u16, b: (w0 >> 20) as u16, c: (w1 >> 20) as u16, t: w1 & 0xFFFFF };
            let set_ok = |s: u16, allow_none: bool| (s as usize) < n_sets && (allow_none || s != SET_NONE);
            let pc_ok = |t: u32| (t as usize) < n;
            // No wildcard: a new opcode must say here which operands it has to have in range.
            let ok = match op {
                Op::Jmp | Op::Call | Op::Spawn | Op::SplitIf | Op::SplitBody | Op::CallX | Op::Path => pc_ok(i.t),
                Op::If | Op::IfN => pc_ok(i.t) && set_ok(i.a, true) && set_ok(i.b, true) && set_ok(i.c, true),
                Op::Exp | Op::SkipX | Op::SkipSet => set_ok(i.a, true),
                Op::IfX => pc_ok(i.t) && set_ok(i.b, true) && Look::from_raw(i.a as u8).is_some() && i.a < 256,
                Op::Switch => (i.a as usize) < n_tables,
                Op::SwitchX => (i.a as usize) < n_tables && Look::from_raw(i.b as u8).is_some() && i.b < 256,
                Op::BinOp => pc_ok(i.t) && pc_ok(i.a as u32) && pc_ok(i.b as u32) && pc_ok(i.c as u32),
                Op::Ret
                | Op::Adv
                | Op::Open
                | Op::Close
                | Op::Leaf
                | Op::LeafPos
                | Op::Wrap
                | Op::SetK
                | Op::Flag
                | Op::PayTok
                | Op::PayImm
                | Op::PayPos
                | Op::CntInc
                | Op::PayCnt
                | Op::SkipG
                | Op::Enter
                | Op::Exit
                | Op::ToEnd
                | Op::Err
                | Op::Ctx
                | Op::BlkMark
                | Op::Attr => true,
            };
            if !ok {
                return Err(format!("pc {pc}: operands of {op:?} out of range ({i:?})"));
            }
            ins.push(i);
        }
        ins.push(Ins { op: Op::Err, a: 0, b: 0, c: 0, t: 0 });
        if p.jump_tables.iter().any(|&t| t != JT_RET && t as usize >= n) {
            return Err("a jump table entry points outside the program".into());
        }
        if p.entry_pc.iter().any(|&e| e as usize >= n.max(1)) {
            return Err("an entry point lies outside the program".into());
        }
        let err_word = Op::Err as u64;
        let mut words: Vec<u64> = (0..n).map(|pc| p.code[pc * 2] as u64 | (p.code[pc * 2 + 1] as u64) << 32).collect();
        words.resize((n + 1).next_power_of_two(), err_word);
        let word_mask = words.len() - 1;
        Ok(CpuProgram { ins, words, word_mask, set_tab, jump: p.jump_tables.clone(), entry_pc: p.entry_pc, n_sets })
    }
}
