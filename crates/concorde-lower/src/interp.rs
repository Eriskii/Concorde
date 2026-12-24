//! A CPU interpreter for the codegen IR (`concorde-codegen/IR.md`), for compile-time evaluation of constants
//! (`ceval.rs`): the same lowering that produces runtime code produces the code that computes a const, so the value
//! is the one the program would compute.
//!
//! Memory is a few byte images at fixed fake addresses: rodata, data (a private copy), the stack (frames as the
//! arm64 code lays them out: `stp x29, x30` then the frame, so stack arguments are at `x29 + 16 + 8k`), and function
//! "addresses". Registers `x0..x7`/`d0..d7` carry arguments and results as the internal and C conventions do. Every
//! run has a step budget; a trap, a bad address or an unsupported import is an error (the constant does not
//! evaluate).

use crate::R;
use concorde_codegen::ir::{ModuleBuf, Op, RelocTarget};
use concorde_codegen::opcodes::*;

/// Fake addresses for each memory kind, distinct and aligned to 2^36 so evaluated words distinguish pointers from ints.
const RO_BASE: u64 = 0x0000_6F10_0000_0000;
const DATA_BASE: u64 = 0x0000_6F20_0000_0000;
const STACK_BASE: u64 = 0x0000_6F30_0000_0000;
const HEAP_BASE: u64 = 0x0000_6F40_0000_0000;
const HEAP_SHIFT: u32 = 24;
const FUNC_BASE: u64 = 0x0000_6F50_0000_0000;
/// Promoted ZST address (`ZST_BASE + align`) for `ptr_guaranteed_cmp`, converted back to `align` in results.
pub const ZST_BASE: u64 = 0x0000_6F60_0000_0000;
const REGION: u64 = 1 << 36;
const STACK_SIZE: usize = 256 << 10;
const PAGE: usize = 16 << 10;
const STACK_MAX: usize = 256 << 20;
const STACK_TOP: u64 = STACK_BASE + STACK_MAX as u64;
const STEP_BUDGET: u64 = 50_000_000;

pub fn ro_addr(o: u32) -> u64 { RO_BASE + o as u64 }
pub fn data_addr(o: u32) -> u64 { DATA_BASE + o as u64 }
pub fn heap_addr(i: u32) -> u64 { HEAP_BASE + ((i as u64) << HEAP_SHIFT) }

/// What a pointer-sized word of memory is, by its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    Int(u64),
    Ro(u32),
    Data(u32),
    Heap(u32, u32),
    Func(u32, u32),
    Zst(u64),
    Stack,
}

impl Word {
    pub fn of(w: u64) -> Word {
        if !(RO_BASE..ZST_BASE + REGION).contains(&w) {
            return Word::Int(w);
        }
        let o = w % REGION;
        match w - o {
            RO_BASE if o < 1 << 32 => Word::Ro(o as u32),
            DATA_BASE if o < 1 << 32 => Word::Data(o as u32),
            STACK_BASE => Word::Stack,
            HEAP_BASE => Word::Heap((o >> HEAP_SHIFT) as u32, (o & ((1 << HEAP_SHIFT) - 1)) as u32),
            FUNC_BASE if o / 16 < 1 << 32 => Word::Func((o / 16) as u32, (o % 16) as u32),
            ZST_BASE => Word::Zst(o),
            _ => Word::Int(w),
        }
    }
}

struct Frame {
    ret_pc: usize,
    caller_sp: u64,
}

fn fake_addr(r: &concorde_codegen::ir::Reloc) -> u64 {
    match r.target {
        RelocTarget::Rodata(o) => RO_BASE + (o + r.addend) as u64,
        RelocTarget::Data(o) => DATA_BASE + (o + r.addend) as u64,
        RelocTarget::Func(f) => FUNC_BASE + f.0 as u64 * 16 + r.addend as u64,
    }
}

fn patch_relocs(data: &mut [u8], m: &ModuleBuf, lo: usize, hi: usize) {
    for r in m.relocs.iter().filter(|r| (lo..hi).contains(&(r.at as usize))) {
        data[r.at as usize..r.at as usize + 8].copy_from_slice(&fake_addr(r).to_le_bytes());
    }
}

/// What a run is waiting for.
pub enum Outcome {
    /// The outermost function returned `(x0, x1)`.
    Done(u64, u64),
    /// A call reached a function that is not lowered yet; lower it and run again (the call is retried).
    Need(u32),
}

/// The machine state, kept between runs (the module grows in between: the caller lowers what a run needs).
pub struct State {
    mem: Vec<u8>,
    data: Vec<u8>,
    sp: u64,
    fp: u64,
    x: [u64; 9],
    f: [u64; 8],
    steps: u64,
    frames: Vec<Frame>,
    pc: usize,
    /// The function the next run enters (the start, until it is lowered).
    enter: Option<u32>,
    /// The lowest stack address accessed (`take_stack` zeroes from here up).
    low: u64,
    /// The const heap's allocations (`const_allocate`) and their alignments.
    heap: Vec<(Vec<u8>, u32)>,
    /// The data image's statics, `(offset, length)` (`ptr_guaranteed_cmp`: distinct statics never overlap).
    pub statics: Vec<(u32, u32)>,
    /// Statics whose values are not in the image yet, `(offset, length, index)`: a read of one stops the run
    /// (`need_static`, the index) before the op that reads it, which runs again once the value is there. A static is
    /// evaluated only when something reads it: statics that take each other's addresses (`A -> &B -> &A`) are data.
    pub pending: Vec<(u32, u32, u32)>,
    pub need_static: Option<u32>,
    /// The op being run (where a run stopped by `need_static` resumes).
    op_pc: usize,
}

impl State {
    /// A machine about to call function `f` with integer arguments `args` (internal convention).
    pub fn new(f: u32, args: &[u64]) -> State {
        State::with_stack(f, args, vec![0; STACK_SIZE])
    }

    /// Stack memory for `with_stack`, made ahead (`ceval::Scratch::ahead`): its top `touch` bytes, where frames go
    /// first, faulted in.
    pub fn stack_ahead(touch: usize) -> Vec<u8> {
        let mut mem = vec![0u8; STACK_SIZE];
        let lo = STACK_SIZE.saturating_sub(touch);
        for i in (lo..STACK_SIZE).step_by(PAGE) {
            // SAFETY: `i` is in bounds; a volatile write of the zero already there faults the page in (a plain one could
            // be left out).
            unsafe { std::ptr::write_volatile(mem.as_mut_ptr().add(i), 0) };
        }
        mem
    }

    /// `new` on the stack memory of an earlier state (`take_stack`): all zero, as a new one is.
    pub fn with_stack(f: u32, args: &[u64], mem: Vec<u8>) -> State {
        debug_assert_eq!(mem.len(), STACK_SIZE);
        let mut x = [0; 9];
        for (i, &a) in args.iter().enumerate().take(8) {
            x[i] = a;
        }
        let top = STACK_TOP;
        State {
            mem,
            data: vec![],
            sp: top,
            fp: 0,
            x,
            f: [0; 8],
            steps: 0,
            frames: vec![],
            pc: 0,
            enter: Some(f),
            low: top,
            heap: vec![],
            statics: vec![],
            pending: vec![],
            need_static: None,
            op_pc: 0,
        }
    }

    pub fn resume_with_static(&mut self, m: &ModuleBuf, off: u32, len: u32) {
        self.pc = self.op_pc;
        let (lo, hi) = (off as usize, (off + len) as usize);
        if hi <= self.data.len() {
            self.data[lo..hi].copy_from_slice(&m.data[lo..hi]);
            patch_relocs(&mut self.data, m, lo, hi);
        }
    }

    /// The stack memory, zeroed where runs wrote it, for the next state (`with_stack`). Allocating and freeing 8 MiB
    /// per evaluation costs more than most evaluations (the kernel's VM work, contended between lowering shards).
    pub fn take_stack(&mut self) -> Vec<u8> {
        if self.mem.len() != STACK_SIZE {
            // (A grown stack is not kept: its pages stay touched.)
            return vec![0; STACK_SIZE];
        }
        let lo = self.low.clamp(self.stack_lo(), STACK_TOP) - self.stack_lo();
        let mut mem = std::mem::take(&mut self.mem);
        mem[lo as usize..].fill(0);
        mem
    }

    /// The lowest stack address the memory covers.
    fn stack_lo(&self) -> u64 {
        STACK_TOP - self.mem.len() as u64
    }

    /// Grows the stack's memory to cover `sp` (up to `STACK_MAX`).
    fn cover_sp(&mut self) -> R<()> {
        if self.sp >= self.stack_lo() {
            return Ok(());
        }
        let need = STACK_TOP.saturating_sub(self.sp) as usize;
        if self.sp < STACK_BASE || need > STACK_MAX {
            return Err("const eval: stack overflow".into());
        }
        let len = (self.mem.len() * 2).max(need.next_power_of_two()).min(STACK_MAX);
        let mut mem = vec![0; len];
        mem[len - self.mem.len()..].copy_from_slice(&self.mem);
        self.mem = mem;
        Ok(())
    }

    /// A scratch object on the stack (for an sret result), before the run starts.
    pub fn alloc_stack(&mut self, n: usize) -> u64 {
        self.sp -= (n as u64 + 15) & !15;
        // (Past `STACK_MAX`, the run fails at its first access.)
        let _ = self.cover_sp();
        self.sp
    }
}

pub struct Interp<'m> {
    m: &'m ModuleBuf,
    ops: &'m [Op],
    s: &'m mut State,
    ready: &'m dyn Fn(u32) -> bool,
}

fn size(ty: u8) -> usize {
    1 << TY_LOG2[ty as usize]
}

fn mask(ty: u8) -> u128 {
    match size(ty) {
        16 => u128::MAX,
        n => (1u128 << (n * 8)) - 1,
    }
}

fn sext(v: u128, ty: u8) -> i128 {
    let b = size(ty) * 8;
    ((v << (128 - b)) as i128) >> (128 - b)
}

impl<'m> Interp<'m> {
    pub fn new(m: &'m ModuleBuf, s: &'m mut State, ready: &'m dyn Fn(u32) -> bool) -> Interp<'m> {
        let old = s.data.len();
        if m.data.len() > old {
            s.data.extend_from_slice(&m.data[old..]);
            patch_relocs(&mut s.data, m, old, usize::MAX);
        }
        Interp { m, ops: m.ops(), s, ready }
    }

    /// The size and alignment of const heap allocation `i`.
    pub fn heap_info(&self, i: u32) -> Option<(usize, u32)> {
        self.s.heap.get(i as usize).map(|(b, a)| (b.len(), *a))
    }

    /// Checks whether a read of `[addr, addr + n)` touches an unevaluated pending static.
    fn check_pending(&mut self, addr: u64, n: usize) -> R<()> {
        if !self.s.pending.is_empty()
            && let Word::Data(o) = Word::of(addr)
        {
            let lo = o as u64;
            let hi = lo.saturating_add(n as u64);
            if let Some(p) = self.s.pending.iter().find(|p| {
                let plo = p.0 as u64;
                let phi = plo + p.1 as u64;
                lo < phi && hi > plo
            }) {
                self.s.need_static = Some(p.2);
                return Err("const eval: reads a static not evaluated yet".into());
            }
        }
        Ok(())
    }

    /// Reads `n` bytes at a fake address (the result of a const that returns by pointer).
    pub fn bytes(&mut self, addr: u64, n: usize) -> R<Vec<u8>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        self.check_pending(addr, n)?;
        if (RO_BASE..RO_BASE + self.m.rodata.len() as u64).contains(&addr) {
            let o = (addr - RO_BASE) as usize;
            return self.m.rodata.get(o..o + n).map(|s| s.to_vec()).ok_or_else(|| "const eval: read past rodata".into());
        }
        Ok(self.mem(addr, n)?.to_vec())
    }

    fn mem(&mut self, addr: u64, n: usize) -> R<&mut [u8]> {
        let lo = self.s.stack_lo();
        let (img, off): (&mut [u8], u64) = if (lo..STACK_TOP).contains(&addr) {
            self.s.low = self.s.low.min(addr);
            (&mut self.s.mem, addr - lo)
        } else if (DATA_BASE..DATA_BASE + self.s.data.len() as u64).contains(&addr) {
            (&mut self.s.data, addr - DATA_BASE)
        } else if let Word::Heap(i, o) = Word::of(addr)
            && let Some((h, _)) = self.s.heap.get_mut(i as usize)
        {
            (h, o as u64)
        } else {
            return Err(format!("const eval: write to or read of a bad address {addr:#x}"));
        };
        let off = off as usize;
        img.get_mut(off..off + n).ok_or_else(|| format!("const eval: access past an image at {addr:#x}"))
    }

    fn read(&mut self, addr: u64, n: usize) -> R<u128> {
        let mut b = [0u8; 16];
        self.check_pending(addr, n)?;
        if (RO_BASE..RO_BASE + self.m.rodata.len() as u64).contains(&addr) {
            let o = (addr - RO_BASE) as usize;
            let s = self.m.rodata.get(o..o + n).ok_or("const eval: read past rodata")?;
            b[..n].copy_from_slice(s);
        } else {
            b[..n].copy_from_slice(self.mem(addr, n)?);
        }
        Ok(u128::from_le_bytes(b))
    }

    fn write(&mut self, addr: u64, n: usize, v: u128) -> R<()> {
        let b = v.to_le_bytes();
        self.mem(addr, n)?.copy_from_slice(&b[..n]);
        Ok(())
    }

    fn rd(&mut self, ty: u8, slot: u32) -> R<u128> {
        self.read(self.s.sp + slot as u64, size(ty))
    }

    fn wr(&mut self, ty: u8, slot: u32, v: u128) -> R<()> {
        self.write(self.s.sp + slot as u64, size(ty), v & mask(ty))
    }

    fn copy(&mut self, dst: u64, src: u64, n: usize) -> R<()> {
        if n == 0 {
            return Ok(());
        }
        self.check_pending(src, n)?;
        if (RO_BASE..RO_BASE + self.m.rodata.len() as u64).contains(&src) {
            let o = (src - RO_BASE) as usize;
            let ro = self.m.rodata.get(o..o + n).ok_or("const eval: read past rodata")?;
            self.mem(dst, n)?.copy_from_slice(ro);
            return Ok(());
        }
        let lo = self.s.stack_lo();
        if (lo..STACK_TOP).contains(&src) && (lo..STACK_TOP).contains(&dst) {
            let (so, doff) = ((src - lo) as usize, (dst - lo) as usize);
            let len = self.s.mem.len();
            if so.checked_add(n).is_some_and(|e| e <= len) && doff.checked_add(n).is_some_and(|e| e <= len) {
                self.s.low = self.s.low.min(src).min(dst);
                self.s.mem.copy_within(so..so + n, doff);
                return Ok(());
            }
        }
        let tmp = self.mem(src, n)?.to_vec();
        self.mem(dst, n)?.copy_from_slice(&tmp);
        Ok(())
    }

    fn block_pc(&self, b: u32) -> usize {
        self.m.block_first_op.as_slice()[b as usize] as usize
    }

    fn func_pc(&self, f: u32) -> R<usize> {
        if f as usize >= self.m.n_funcs {
            return Err(format!("const eval: call of an unknown function {f}"));
        }
        Ok(self.m.func_first_op.as_slice()[f as usize] as usize)
    }

    /// Runs until the outermost function returns or a call needs a function that is not lowered yet.
    pub fn run(&mut self) -> R<Outcome> {
        if let Some(f) = self.s.enter.take() {
            if !(self.ready)(f) {
                self.s.enter = Some(f);
                return Ok(Outcome::Need(f));
            }
            self.s.pc = self.func_pc(f)?;
        }
        loop {
            self.s.steps += 1;
            if self.s.steps > STEP_BUDGET {
                return Err("const eval: step budget exhausted".into());
            }
            let pc = self.s.pc;
            let op = *self.ops.get(pc).ok_or("const eval: ran off the code")?;
            self.s.pc = pc + 1;
            self.s.op_pc = pc;
            let (ty, d, a, b, sub) = (op.ty, op.d, op.a, op.b, (op.flags & 7) as u8);
            match op.code {
                OP_NOP | OP_FENCE => {}
                OP_PROLOGUE => {
                    // (The long form's size is `a | b << 32`.)
                    let size = if sub == 1 { a as u64 | (b as u64) << 32 } else { a as u64 };
                    self.s.sp -= 16;
                    self.s.fp = self.s.sp;
                    self.s.sp -= size;
                    self.s.cover_sp()?;
                    // A frame starts zeroed: what an earlier call left there must not show in the padding of a value
                    // built in it (a stray old pointer next to a `bool` would read as a pointer in the result,
                    // `ceval.rs` `Extract`, whose relocation would then overwrite the `bool`).
                    let lo = (self.s.sp - self.s.stack_lo()) as usize;
                    self.s.mem[lo..lo + size as usize].fill(0);
                    self.s.low = self.s.low.min(self.s.sp);
                }
                OP_CONST => self.wr(ty, d, a as u128 | (b as u128) << 32)?,
                OP_COPY => {
                    let v = self.rd(ty, a)?;
                    self.wr(ty, d, v)?;
                }
                OP_COPYN => self.copy(self.s.sp + d as u64, self.s.sp + a as u64, b as usize)?,
                OP_FRAMEADDR => self.wr(TY_PTR, d, (self.s.sp + a as u64) as u128)?,
                OP_PARAMADDR => self.wr(TY_PTR, d, (self.s.fp + a as u64) as u128)?,
                OP_GLOBALADDR if sub == 2 => return Err("const eval: the address of an extern static".into()),
                OP_GLOBALADDR => {
                    let base = if op.flags & 1 != 0 { RO_BASE } else { DATA_BASE };
                    self.wr(TY_PTR, d, (base + a as u64) as u128)?;
                }
                OP_FUNCADDR => self.wr(TY_PTR, d, (FUNC_BASE + a as u64 * 16) as u128)?,
                OP_LOAD | OP_ATOMIC_LOAD => {
                    let p = self.rd(TY_PTR, a)? as u64;
                    let off = if op.code == OP_LOAD { b as u64 } else { 0 };
                    let v = self.read(p + off, size(ty))?;
                    self.wr(ty, d, v)?;
                }
                OP_STORE | OP_ATOMIC_STORE => {
                    let p = self.rd(TY_PTR, d)? as u64;
                    let off = if op.code == OP_STORE { b as u64 } else { 0 };
                    let v = self.rd(ty, a)?;
                    self.write(p + off, size(ty), v & mask(ty))?;
                }
                OP_MEMCPY => {
                    let (dp, sp) = (self.rd(TY_PTR, d)? as u64, self.rd(TY_PTR, a)? as u64);
                    self.copy(dp, sp, b as usize)?;
                }
                OP_PTRIDX => {
                    let (p, i) = (self.rd(TY_PTR, a)?, self.rd(TY_I64, b)?);
                    self.wr(TY_I64, d, p.wrapping_add(i << sub))?;
                }
                OP_ADD..=OP_SREM => {
                    let (x, y) = (self.rd(ty, a)?, self.rd(ty, b)?);
                    let v = self.arith(op.code, ty, x, y)?;
                    self.wr(ty, d, v)?;
                }
                OP_ADDI..=OP_ASHRI | OP_XORI => {
                    let x = self.rd(ty, a)?;
                    let code = if op.code == OP_XORI {
                        OP_XOR
                    } else {
                        [OP_ADD, OP_SUB, OP_AND, OP_OR, OP_SHL, OP_LSHR, OP_ASHR][(op.code - OP_ADDI) as usize]
                    };
                    let v = self.arith(code, ty, x, b as u128)?;
                    self.wr(ty, d, v)?;
                }
                OP_NEG => {
                    let x = self.rd(ty, a)?;
                    self.wr(ty, d, x.wrapping_neg())?;
                }
                OP_NOT => {
                    let x = self.rd(ty, a)?;
                    self.wr(ty, d, !x)?;
                }
                OP_ZEXT => {
                    let x = self.rd(sub, a)?;
                    self.wr(ty, d, x)?;
                }
                OP_SEXT => {
                    let x = self.rd(sub, a)?;
                    self.wr(ty, d, sext(x, sub) as u128)?;
                }
                OP_TRUNC => {
                    let x = self.rd(ty, a)?;
                    self.wr(ty, d, x)?;
                }
                OP_ADDOVF_U..=OP_MULOVF_S => {
                    let (x, y) = (self.rd(ty, a)?, self.rd(ty, b)?);
                    let (v, o) = ovf(op.code, ty, x, y);
                    self.wr(ty, d, v)?;
                    self.wr(TY_I8, d + size(ty) as u32, o as u128)?;
                }
                OP_ICMP_EQ..=OP_ICMP_SLE => {
                    let x = self.rd(ty, a)?;
                    let y = if sub == 1 { b as u128 } else { self.rd(ty, b)? };
                    self.wr(TY_I8, d, icmp(op.code - OP_ICMP_EQ, ty, x, y) as u128)?;
                }
                OP_BITOP => {
                    let x = self.rd(ty, a)?;
                    let r: u128 = match (sub, ty) {
                        (0, TY_I32) => (x as u32).leading_zeros() as u128,
                        (0, TY_I64) => (x as u64).leading_zeros() as u128,
                        (1, TY_I32) => (x as u32).reverse_bits() as u128,
                        (1, TY_I64) => (x as u64).reverse_bits() as u128,
                        (2, TY_I16) => (x as u16).swap_bytes() as u128,
                        (2, TY_I32) => (x as u32).swap_bytes() as u128,
                        (2, TY_I64) => (x as u64).swap_bytes() as u128,
                        (3, TY_I32) => {
                            let k = self.rd(TY_I32, b)? as u32;
                            (x as u32).rotate_right(k) as u128
                        }
                        (3, TY_I64) => {
                            let k = self.rd(TY_I64, b)? as u32;
                            (x as u64).rotate_right(k) as u128
                        }
                        _ => return Err(format!("const eval: unsupported OP_BITOP sub={sub} ty={ty}")),
                    };
                    self.wr(ty, d, r)?;
                }
                OP_SIMD64 => {
                    let r: u64 = match sub {
                        0 => {
                            let x = (self.rd(TY_I8, a)? as u8) as u64;
                            x * 0x0101_0101_0101_0101
                        }
                        1 | 2 | 3 => {
                            let xa = (self.rd(TY_I64, a)? as u64).to_le_bytes();
                            let xb = (self.rd(TY_I64, b)? as u64).to_le_bytes();
                            let mut out = [0u8; 8];
                            for i in 0..8 {
                                let hit = match sub {
                                    1 => xa[i] == xb[i],
                                    2 => (xa[i] as i8) < (xb[i] as i8),
                                    _ => (xa[i] as i8) >= (xb[i] as i8),
                                };
                                out[i] = if hit { 0xFF } else { 0x00 };
                            }
                            u64::from_le_bytes(out)
                        }
                        _ => return Err(format!("const eval: unsupported OP_SIMD64 sub={sub} ty={ty}")),
                    };
                    self.wr(TY_I64, d, r as u128)?;
                }
                OP_FADD..=OP_FSQRT | OP_FCMP_EQ..=OP_FPTRUNC => self.float(op)?,
                OP_BR => self.s.pc = self.block_pc(a),
                OP_JMPNZ | OP_JMPZ => {
                    let c = self.rd(TY_I8, a)?;
                    if (c != 0) == (op.code == OP_JMPNZ) {
                        self.s.pc = self.block_pc(b);
                    }
                }
                OP_JMP_EQ..=OP_JMP_SLE => {
                    let x = self.rd(ty, a)?;
                    let y = if sub == 1 { b as u128 } else { self.rd(ty, b)? };
                    if icmp(op.code - OP_JMP_EQ, ty, x, y) {
                        self.s.pc = self.block_pc(d);
                    }
                }
                OP_RET | OP_RETI => {
                    if op.code == OP_RETI {
                        let v = self.rd(ty, a)?;
                        self.s.x[0] = v as u64;
                        self.s.x[1] = (v >> 64) as u64;
                    }
                    self.s.sp = self.s.fp + 16;
                    match self.s.frames.pop() {
                        Some(fr) => {
                            self.s.pc = fr.ret_pc;
                            self.s.fp = self.read(self.s.sp - 16, 8)? as u64;
                            debug_assert_eq!(self.s.sp, fr.caller_sp);
                        }
                        None => return Ok(Outcome::Done(self.s.x[0], self.s.x[1])),
                    }
                }
                OP_TRAP => return Err("const eval: the evaluation panicked or aborted".into()),
                OP_PARAM => {
                    let v = self.s.x[sub as usize] as u128 | (self.s.x[sub as usize + 1] as u128) << 64;
                    self.wr(ty, d, v)?;
                }
                OP_PARAMF => self.wr(ty, d, self.s.f[sub as usize] as u128)?,
                OP_ARG | OP_ARGS => {
                    let v = self.rd(ty, a)?;
                    let v = if op.code == OP_ARGS { sext(v, ty) as u128 } else { v };
                    self.s.x[sub as usize] = v as u64;
                    if ty == TY_I128 {
                        self.s.x[sub as usize + 1] = (v >> 64) as u64;
                    }
                }
                OP_ARGF => self.s.f[sub as usize] = self.rd(ty, a)? as u64,
                OP_CALL | OP_CALLIND | OP_TAILCALL | OP_TAILCALLIND => {
                    let callee = if matches!(op.code, OP_CALL | OP_TAILCALL) {
                        a
                    } else {
                        let p = self.rd(TY_PTR, a)? as u64;
                        if p < FUNC_BASE || !(p - FUNC_BASE).is_multiple_of(16) {
                            return Err(format!("const eval: indirect call of {p:#x}"));
                        }
                        ((p - FUNC_BASE) / 16) as u32
                    };
                    if !(self.ready)(callee) {
                        // Retry this call once the callee is lowered.
                        self.s.pc = pc;
                        return Ok(Outcome::Need(callee));
                    }
                    if matches!(op.code, OP_TAILCALL | OP_TAILCALLIND) {
                        // The epilogue first (`Ret`'s): the callee returns to this function's caller.
                        self.s.sp = self.s.fp + 16;
                        self.s.fp = self.read(self.s.sp - 16, 8)? as u64;
                        self.write(self.s.sp - 16, 8, self.s.fp as u128)?;
                    } else {
                        // `stp x29, x30, [sp, -16]!` happens in the callee's prologue; save x29 where it would be.
                        self.write(self.s.sp - 16, 8, self.s.fp as u128)?;
                        self.s.frames.push(Frame { ret_pc: pc + 1, caller_sp: self.s.sp });
                        if self.s.frames.len() > 10_000 {
                            return Err("const eval: call depth".into());
                        }
                    }
                    self.s.pc = self.func_pc(callee)?;
                }
                OP_CALLEXT => self.ext(a)?,
                OP_RETVAL => {
                    let v = if sub == 1 {
                        self.s.x[1] as u128
                    } else {
                        self.s.x[0] as u128 | (self.s.x[1] as u128) << 64
                    };
                    self.wr(ty, d, v)?;
                }
                OP_RETVALF => self.wr(ty, d, self.s.f[0] as u128)?,
                OP_ARGSTK => {
                    let v = self.rd(ty, a)?;
                    let n = if sub == 1 { size(ty) } else if ty == TY_I128 { 16 } else { 8 };
                    self.write(self.s.sp + b as u64, n, v)?;
                }
                OP_PARAMSTK => {
                    let v = self.read(self.s.fp + a as u64, size(ty))?;
                    self.wr(ty, d, v)?;
                }
                OP_ATOMIC_XCHG | OP_FETCH_ADD..=OP_FETCH_NAND => {
                    let p = self.rd(TY_PTR, a)? as u64;
                    let (old, x) = (self.read(p, size(ty))?, self.rd(ty, b)?);
                    let new = match op.code {
                        OP_ATOMIC_XCHG => x,
                        OP_FETCH_ADD => old.wrapping_add(x),
                        OP_FETCH_SUB => old.wrapping_sub(x),
                        OP_FETCH_AND => old & x,
                        OP_FETCH_OR => old | x,
                        OP_FETCH_XOR => old ^ x,
                        OP_FETCH_NAND => !(old & x),
                        OP_FETCH_SMAX => if sext(old, ty) >= sext(x, ty) { old } else { x },
                        OP_FETCH_SMIN => if sext(old, ty) <= sext(x, ty) { old } else { x },
                        OP_FETCH_UMAX => old.max(x),
                        _ => old.min(x),
                    };
                    self.write(p, size(ty), new & mask(ty))?;
                    self.wr(ty, d, old)?;
                }
                OP_ATOMIC_CAS => {
                    let p = self.rd(TY_PTR, a)? as u64;
                    let (exp, new) = (self.rd(ty, b)?, self.rd(ty, b + size(ty) as u32)?);
                    let old = self.read(p, size(ty))?;
                    if old == exp {
                        self.write(p, size(ty), new)?;
                    }
                    self.wr(ty, d, old)?;
                    self.wr(TY_I8, d + size(ty) as u32, (old == exp) as u128)?;
                }
                OP_INSN => self.insn(a)?,
                c => return Err(format!("const eval: opcode {c} is not supported")),
            }
        }
    }

    fn arith(&self, code: u8, ty: u8, x: u128, y: u128) -> R<u128> {
        arith_op(code, ty, x, y)
    }

    fn float(&mut self, op: Op) -> R<()> {
        let (ty, d, a, b, sub) = (op.ty, op.d, op.a, op.b, (op.flags & 7) as u8);
        let f64_of = |s: &mut Self, t: u8, slot: u32| -> R<f64> {
            let v = s.rd(t, slot)?;
            Ok(if t == TY_F32 { f32::from_bits(v as u32) as f64 } else { f64::from_bits(v as u64) })
        };
        let bits_of =
            |t: u8, v: f64| -> u128 { if t == TY_F32 { (v as f32).to_bits() as u128 } else { v.to_bits() as u128 } };
        match op.code {
            OP_FADD..=OP_FDIV => {
                let (x, y) = (f64_of(self, ty, a)?, f64_of(self, ty, b)?);
                let r = if ty == TY_F32 {
                    let (x, y) = (x as f32, y as f32);
                    (match op.code {
                        OP_FADD => x + y,
                        OP_FSUB => x - y,
                        OP_FMUL => x * y,
                        _ => x / y,
                    }) as f64
                } else {
                    match op.code {
                        OP_FADD => x + y,
                        OP_FSUB => x - y,
                        OP_FMUL => x * y,
                        _ => x / y,
                    }
                };
                self.wr(ty, d, bits_of(ty, r))?;
            }
            OP_FNEG => {
                let v = self.rd(ty, a)?;
                self.wr(ty, d, v ^ if ty == TY_F32 { 1 << 31 } else { 1 << 63 })?;
            }
            OP_FSQRT => {
                let x = f64_of(self, ty, a)?;
                let r = if ty == TY_F32 { (x as f32).sqrt() as f64 } else { x.sqrt() };
                self.wr(ty, d, bits_of(ty, r))?;
            }
            OP_FCMP_EQ..=OP_FCMP_GE => {
                let (x, y) = (f64_of(self, ty, a)?, f64_of(self, ty, b)?);
                let r = match op.code {
                    OP_FCMP_EQ => x == y,
                    OP_FCMP_NE => x != y,
                    OP_FCMP_LT => x < y,
                    OP_FCMP_LE => x <= y,
                    OP_FCMP_GT => x > y,
                    _ => x >= y,
                };
                self.wr(TY_I8, d, r as u128)?;
            }
            OP_SITOFP | OP_UITOFP => {
                let (v, sg) = (self.rd(sub, a)?, op.code == OP_SITOFP);
                let r = if ty == TY_F32 {
                    (if sg { sext(v, sub) as f32 } else { v as f32 }).to_bits() as u128
                } else {
                    (if sg { sext(v, sub) as f64 } else { v as f64 }).to_bits() as u128
                };
                self.wr(ty, d, r)?;
            }
            OP_FPTOSI | OP_FPTOUI => {
                let x = f64_of(self, if sub == 0 { TY_F32 } else { TY_F64 }, a)?;
                // Rust's `as` at the width: saturating, NaN to 0. (A clamp to `2^63 - 1` as an `f64` is `2^63`, which
                // wrapped to `i64::MIN`: `f32::INFINITY as i8` evaluated to -128 through the 64-bit conversion.)
                let r = match (op.code == OP_FPTOSI, size(ty)) {
                    (true, 1) => x as i8 as i128 as u128,
                    (true, 2) => x as i16 as i128 as u128,
                    (true, 4) => x as i32 as i128 as u128,
                    (true, 8) => x as i64 as i128 as u128,
                    (true, _) => x as i128 as u128,
                    (false, 1) => x as u8 as u128,
                    (false, 2) => x as u16 as u128,
                    (false, 4) => x as u32 as u128,
                    (false, 8) => x as u64 as u128,
                    (false, _) => x as u128,
                };
                self.wr(ty, d, r)?;
            }
            OP_FPEXT => {
                let x = f64_of(self, TY_F32, a)?;
                self.wr(TY_F64, d, x.to_bits() as u128)?;
            }
            _ => {
                let x = f64_of(self, TY_F64, a)?;
                self.wr(TY_F32, d, (x as f32).to_bits() as u128)?;
            }
        }
        Ok(())
    }

    /// The libc/compiler-rt calls lowering emits for memory and 128-bit intrinsics (both Mach-O `_`-prefixed and ELF
    /// unprefixed symbol names).
    fn ext(&mut self, imp: u32) -> R<()> {
        let name = self.m.imports.get(imp as usize).cloned().unwrap_or_default();
        let (a0, a1, a2) = (self.s.x[0], self.s.x[1], self.s.x[2]);
        match name.as_str() {
            "_memcpy" | "memcpy" | "_memmove" | "memmove" => {
                self.copy(a0, a1, a2 as usize)?;
                self.s.x[0] = a0;
            }
            "_memset" | "memset" => {
                if a2 > 0 {
                    self.mem(a0, a2 as usize)?.fill(a1 as u8);
                }
                self.s.x[0] = a0;
            }
            "_memcmp" | "memcmp" | "_bcmp" | "bcmp" => {
                let mut r = 0i64;
                for i in 0..a2 {
                    let (x, y) = (self.read(a0 + i, 1)? as u8, self.read(a1 + i, 1)? as u8);
                    if x != y {
                        r = x as i64 - y as i64;
                        break;
                    }
                }
                self.s.x[0] = r as u64;
            }
            "___udivti3" | "__udivti3" | "___umodti3" | "__umodti3"
            | "___divti3" | "__divti3" | "___modti3" | "__modti3" => {
                let a = self.s.x[0] as u128 | (self.s.x[1] as u128) << 64;
                let b = self.s.x[2] as u128 | (self.s.x[3] as u128) << 64;
                let r: u128 = match name.trim_start_matches('_') {
                    _ if b == 0 => {
                        return Err("const eval: 128-bit division by zero".into());
                    }
                    "udivti3" => a / b,
                    "umodti3" => a % b,
                    "divti3" => (a as i128).wrapping_div(b as i128) as u128,
                    _ => (a as i128).wrapping_rem(b as i128) as u128,
                };
                self.s.x[0] = r as u64;
                self.s.x[1] = (r >> 64) as u64;
            }
            "___floattisf" | "__floattisf" | "___floattidf" | "__floattidf"
            | "___floatuntisf" | "__floatuntisf" | "___floatuntidf" | "__floatuntidf" => {
                let a = self.s.x[0] as u128 | (self.s.x[1] as u128) << 64;
                self.s.f[0] = match name.trim_start_matches('_') {
                    "floattisf" => (a as i128 as f32).to_bits() as u64,
                    "floattidf" => (a as i128 as f64).to_bits(),
                    "floatuntisf" => (a as f32).to_bits() as u64,
                    _ => (a as f64).to_bits(),
                };
            }
            "___fixsfti" | "__fixsfti" | "___fixdfti" | "__fixdfti"
            | "___fixunssfti" | "__fixunssfti" | "___fixunsdfti" | "__fixunsdfti" => {
                let r: u128 = match name.trim_start_matches('_') {
                    "fixsfti" => (f32::from_bits(self.s.f[0] as u32) as i128) as u128,
                    "fixdfti" => (f64::from_bits(self.s.f[0]) as i128) as u128,
                    "fixunssfti" => f32::from_bits(self.s.f[0] as u32) as u128,
                    _ => f64::from_bits(self.s.f[0]) as u128,
                };
                self.s.x[0] = r as u64;
                self.s.x[1] = (r >> 64) as u64;
            }
            "_fmodf" | "fmodf" => {
                let r = f32::from_bits(self.s.f[0] as u32) % f32::from_bits(self.s.f[1] as u32);
                self.s.f[0] = r.to_bits() as u64;
            }
            "_fmod" | "fmod" => {
                let r = f64::from_bits(self.s.f[0]) % f64::from_bits(self.s.f[1]);
                self.s.f[0] = r.to_bits();
            }
            "___powisf2" | "__powisf2" => {
                let r = f32::from_bits(self.s.f[0] as u32).powi(self.s.x[0] as i32);
                self.s.f[0] = r.to_bits() as u64;
            }
            "___powidf2" | "__powidf2" => {
                let r = f64::from_bits(self.s.f[0]).powi(self.s.x[0] as i32);
                self.s.f[0] = r.to_bits();
            }
            // Const evaluation's own intrinsics (lowered so only in a scratch module: `Fx::ceval_intrinsic`).
            "#const_allocate" => {
                let (size, align) = (a0, a1);
                if size >= 1 << HEAP_SHIFT || align >= 1 << HEAP_SHIFT || self.s.heap.len() >= 1 << 12 {
                    return Err("const eval: const heap allocation too large".into());
                }
                self.s.x[0] = HEAP_BASE + ((self.s.heap.len() as u64) << HEAP_SHIFT);
                self.s.heap.push((vec![0; size as usize], align.max(1) as u32));
            }
            "#guaranteed_cmp" => self.s.x[0] = self.guaranteed_cmp(a0, a1) as u64,
            _ => return Err(format!("const eval: call of `{name}`")),
        }
        Ok(())
    }

    /// The machine instructions lowering emits outside core_arch: `f16` conversions (`half.rs`).
    fn insn(&mut self, word: u32) -> R<()> {
        let (x, f) = (&mut self.s.x, &mut self.s.f);
        match word {
            // fmov s0, w0 / fmov w0, s0
            0x1E27_0000 => f[0] = x[0] & 0xFFFF_FFFF,
            0x1E26_0000 => x[0] = f[0] & 0xFFFF_FFFF,
            // fcvt s0, h0 / fcvt d0, h0
            0x1EE2_4000 => f[0] = (f16_to_f64(f[0] as u16) as f32).to_bits() as u64,
            0x1EE2_C000 => f[0] = f16_to_f64(f[0] as u16).to_bits(),
            // fcvt h0, s0 / fcvt h0, d0 (an `f32` widens exactly, so this rounds once)
            0x1E23_C000 => f[0] = crate::half::f16_bits(f32::from_bits(f[0] as u32) as f64) as u64,
            0x1E63_C000 => f[0] = crate::half::f16_bits(f64::from_bits(f[0])) as u64,
            w => return Err(format!("const eval: machine instruction {w:#010x}")),
        }
        Ok(())
    }

    /// rustc's `ptr_guaranteed_cmp` in const evaluation: 1 if the pointers are equal at run time, 0 if they are not, 2
    /// if that is not known before. Integers compare; a pointer into memory is not null; two pointers are known equal
    /// or unequal only into statics (the same one: by their offsets; distinct ones: unequal when both are strictly in
    /// bounds); everything else (functions, vtables, promoted constants, which may be merged) is unknown.
    fn guaranteed_cmp(&self, a: u64, b: u64) -> u8 {
        let in_static = |o: u32| self.s.statics.iter().position(|&(s, n)| o >= s && o - s < n.max(1));
        match (Word::of(a), Word::of(b)) {
            (Word::Int(x), Word::Int(y)) => (x == y) as u8,
            (Word::Int(0), _) | (_, Word::Int(0)) => 0,
            (Word::Int(_), _) | (_, Word::Int(_)) => 2,
            (Word::Data(x), Word::Data(y)) => match (in_static(x), in_static(y)) {
                (Some(i), Some(j)) if i == j => (x == y) as u8,
                (Some(_), Some(_)) => 0,
                _ => 2,
            },
            _ => 2,
        }
    }
}

fn arith_op(code: u8, ty: u8, x: u128, y: u128) -> R<u128> {
    let bits = size(ty) as u32 * 8;
    let m = mask(ty);
    Ok(match code {
        OP_ADD => x.wrapping_add(y),
        OP_SUB => x.wrapping_sub(y),
        OP_MUL => x.wrapping_mul(y),
        OP_AND => x & y,
        OP_OR => x | y,
        OP_XOR => x ^ y,
        OP_SHL | OP_LSHR | OP_ASHR => {
            let ym = y & m;
            if ym >= bits as u128 {
                return Err("const eval: shift amount out of range".into());
            }
            let s = ym as u32;
            match code {
                OP_SHL => x << s,
                OP_LSHR => (x & m) >> s,
                _ => (sext(x, ty) >> s) as u128,
            }
        }
        _ => {
            if y & m == 0 {
                return Err("const eval: division by zero".into());
            }
            match code {
                OP_UDIV => (x & m) / (y & m),
                OP_UREM => (x & m) % (y & m),
                OP_SDIV => sext(x, ty).wrapping_div(sext(y, ty)) as u128,
                _ => sext(x, ty).wrapping_rem(sext(y, ty)) as u128,
            }
        }
    } & m)
}

fn ovf(code: u8, ty: u8, x: u128, y: u128) -> (u128, bool) {
    let m = mask(ty);
    let (ux, uy) = (x & m, y & m);
    let (sx, sy) = (sext(x, ty), sext(y, ty));
    let bits = size(ty) as u32 * 8;
    let smin = i128::MIN >> (128 - bits);
    let smax = ((1u128 << (bits - 1)) - 1) as i128;
    let (v, o) = match code {
        OP_ADDOVF_U => {
            let (sum, carry) = ux.overflowing_add(uy);
            (sum, carry || sum > m)
        }
        OP_SUBOVF_U => (ux.wrapping_sub(uy), uy > ux),
        OP_MULOVF_U => {
            let r = ux.checked_mul(uy);
            (ux.wrapping_mul(uy), r.is_none_or(|r| r > m))
        }
        OP_ADDOVF_S => {
            let (sum, ov) = sx.overflowing_add(sy);
            (sum as u128, ov || sum < smin || sum > smax)
        }
        OP_SUBOVF_S => {
            let (diff, ov) = sx.overflowing_sub(sy);
            (diff as u128, ov || diff < smin || diff > smax)
        }
        _ => match sx.checked_mul(sy) {
            Some(r) => (r as u128, r < smin || r > smax),
            None => (sx.wrapping_mul(sy) as u128, true),
        },
    };
    (v & m, o)
}

/// `k`: eq, ne, ult, ule, slt, sle.
fn icmp(k: u8, ty: u8, x: u128, y: u128) -> bool {
    let m = mask(ty);
    match k {
        0 => x & m == y & m,
        1 => x & m != y & m,
        2 => x & m < y & m,
        3 => x & m <= y & m,
        4 => sext(x, ty) < sext(y, ty),
        _ => sext(x, ty) <= sext(y, ty),
    }
}

/// The value of the `f16` with bits `h` (exact).
fn f16_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((h >> 10) & 0x1F, (h & 0x3FF) as f64);
    match e {
        0 => sign * m * 2f64.powi(-24),
        0x1F if m == 0.0 => sign * f64::INFINITY,
        // A NaN keeps its payload, quieted (as `fcvt` does).
        0x1F => f64::from_bits(((h as u64 & 0x8000) << 48) | 0x7FF8_0000_0000_0000 | ((h as u64 & 0x3FF) << 42)),
        _ => sign * (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ovf_handles_i128_u128_and_narrow_extremes_without_debug_overflow() {
        assert_eq!(ovf(OP_ADDOVF_U, TY_I128, u128::MAX, 1), (0, true));
        assert_eq!(ovf(OP_ADDOVF_U, TY_I128, u128::MAX - 1, 1), (u128::MAX, false));
        assert_eq!(ovf(OP_SUBOVF_U, TY_I128, 0, 1), (u128::MAX, true));
        assert_eq!(ovf(OP_MULOVF_U, TY_I128, 1u128 << 64, 1u128 << 64), (0, true));
        assert_eq!(ovf(OP_ADDOVF_S, TY_I128, i128::MAX as u128, 1), (i128::MIN as u128, true));
        assert_eq!(ovf(OP_ADDOVF_S, TY_I128, i128::MIN as u128, (-1i128) as u128), (i128::MAX as u128, true));
        assert_eq!(ovf(OP_SUBOVF_S, TY_I128, i128::MIN as u128, 1), (i128::MAX as u128, true));
        assert_eq!(ovf(OP_SUBOVF_S, TY_I128, i128::MAX as u128, (-1i128) as u128), (i128::MIN as u128, true));
        assert_eq!(ovf(OP_MULOVF_S, TY_I128, i128::MIN as u128, (-1i128) as u128), (i128::MIN as u128, true));
        assert_eq!(ovf(OP_ADDOVF_S, TY_I8, 127, 1), (128, true));
        assert_eq!(ovf(OP_SUBOVF_S, TY_I8, 128, 1), (127, true));
        assert_eq!(ovf(OP_ADDOVF_U, TY_I8, 255, 1), (0, true));
    }

    #[test]
    fn arith_shift_rejects_high_bit_overflow_without_u32_truncation() {
        // Previously `(y & m) as u32` truncated `1u64 << 32` to `0`, silently allowing out-of-range 64/128-bit shifts.
        assert!(arith_op(OP_SHL, TY_I64, 1, 1u128 << 32).is_err());
        assert!(arith_op(OP_LSHR, TY_I64, 16, (1u128 << 32) | 2).is_err());
        assert!(arith_op(OP_ASHR, TY_I128, 16, 1u128 << 64).is_err());
        assert_eq!(arith_op(OP_SHL, TY_I64, 1, 63), Ok(1u128 << 63));
        assert_eq!(arith_op(OP_LSHR, TY_I128, 1u128 << 127, 127), Ok(1));
        assert_eq!(arith_op(OP_ASHR, TY_I8, 0x80, 7), Ok(0xFF));
    }

    #[test]
    fn interp_executes_imm12_jmp_cmp_and_icmp_sub1_exact() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 8 }).unwrap();
        let f = m.declare_func();
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let x = b.param(TY_I64, 0);
        let lt_blk = b.new_block();
        let eq_blk = b.new_block();
        // Immediate `sub = 1` compare-and-branch (`x < 5` -> 10, `x == 5` -> 20, else `x == 6 ? 31 : 30`).
        b.op(OP_JMP_ULT, TY_I64, 1, lt_blk.0, x, 5);
        b.op(OP_JMP_EQ, TY_I64, 1, eq_blk.0, x, 5);
        let is6 = b.slot(TY_I8);
        b.op(OP_ICMP_EQ, TY_I64, 1, is6, x, 6);
        let is6_64 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I8, 0, is6_64, is6, TY_I64 as u32);
        let thirty = b.konst_new(TY_I64, 30);
        let r_gt = b.slot(TY_I64);
        b.op(OP_ADD, TY_I64, 0, r_gt, thirty, is6_64);
        b.ret_val(TY_I64, r_gt);
        b.place(lt_blk);
        let r_lt = b.konst_new(TY_I64, 10);
        b.ret_val(TY_I64, r_lt);
        b.place(eq_blk);
        let r_eq = b.konst_new(TY_I64, 20);
        b.ret_val(TY_I64, r_eq);
        b.finish();

        let ready = |_: u32| true;
        for (arg, want) in [(0u64, 10u64), (4, 10), (5, 20), (6, 31), (999, 30)] {
            let mut st = State::new(f.0, &[arg]);
            let mut ip = Interp::new(&m, &mut st, &ready);
            match ip.run().unwrap() {
                Outcome::Done(v, _) => assert_eq!(v, want, "x={arg}"),
                Outcome::Need(need) => panic!("unexpected Need({need})"),
            }
        }
    }

    #[test]
    fn interp_executes_op_simd64_sub0_to_sub3_exact() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 8 }).unwrap();
        let ctrl: u64 = u64::from_le_bytes([0x80, 0xFF, 0x00, 0x42, 0x7F, 0xFE, 0x42, 0x01]);
        let mut run_sub = |sub: u16, a: u64, b_val: u64| -> u64 {
            let f = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, f, 0);
            let sa = fb.param(if sub == 0 { TY_I8 } else { TY_I64 }, 0);
            let sb = if sub == 0 { 0 } else { fb.param(TY_I64, 1) };
            let d = fb.slot(TY_I64);
            fb.op(OP_SIMD64, TY_I64, sub, d, sa, sb);
            fb.ret_val(TY_I64, d);
            fb.finish();
            let ready = |_: u32| true;
            let mut st = if sub == 0 { State::new(f.0, &[a]) } else { State::new(f.0, &[a, b_val]) };
            match Interp::new(&m, &mut st, &ready).run().unwrap() {
                Outcome::Done(v, _) => v,
                Outcome::Need(need) => panic!("unexpected Need({need})"),
            }
        };
        assert_eq!(run_sub(0, 0x42, 0), 0x4242_4242_4242_4242);
        assert_eq!(
            run_sub(1, ctrl, 0x4242_4242_4242_4242),
            u64::from_le_bytes([0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0xFF, 0x00])
        );
        let lt0 = u64::from_le_bytes([0xFF, 0xFF, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00]);
        assert_eq!(run_sub(2, ctrl, 0), lt0);
        assert_eq!(run_sub(3, ctrl, 0), !lt0);
    }
}
