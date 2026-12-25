//! Runs the finished ARM64 machine code of a function on the made-up inputs of [`super`], to compare it with the
//! `SsaFn` it was made from: every word the emitter wrote, from the first instruction of the prologue to `ret`.
//!
//! Registers and memory have undefined bits as in [`super`]. Undefined at the start: what is above a narrow argument,
//! and every register that is no parameter. After a call: every register the callee may overwrite, the flags, and the
//! stack below `sp`. At `ret` and at tail calls the registers and the stack pointer that belong to the caller must be
//! as they were. When a call unwinds, the frame must be the one the unwind information describes.
//!
//! An instruction this file does not know ends the run without a verdict ([`unknown`] counts them).

use std::collections::BTreeMap;
use std::sync::Mutex;

use concorde_codegen::ir::{NativeFn, NativeReloc};

use super::*;

/// Where the code of the function is, one instruction every 4 bytes.
const CODE: u64 = 8 << 40;
/// What `x19` to `x30` and `d8` to `d15` hold at the entry (and the register's number).
const CALLERS: u64 = 9 << 40;
const LR: usize = 30;

/// Instructions that ended a run because this file does not know them: how often.
static UNKNOWN: Mutex<BTreeMap<u32, usize>> = Mutex::new(BTreeMap::new());

fn unknown<T>(w: u32) -> Res<T> {
    *UNKNOWN.lock().unwrap().entry(w).or_default() += 1;
    Err(Stop::Unknown)
}

/// The instructions no run could go past, and how often that was.
pub fn unknown_words() -> Vec<(u32, usize)> {
    let mut all: Vec<_> = UNKNOWN.lock().unwrap().iter().map(|(&w, &n)| (w, n)).collect();
    all.sort_by_key(|x| std::cmp::Reverse(x.1));
    all
}

pub(super) struct Cpu<'a> {
    code: &'a NativeFn,
    x: [V; 31],
    sp: V,
    v: [V; 32],
    /// N, Z, C, V from bit 3 down, as in an instruction.
    flags: V,
    /// The first address of the frame, `sp` at the entry, the end of the caller's arguments.
    stack: (u64, u64, u64),
    /// The registers something was written to, by this function or by one it calls: `x{r}`, `v{r}`.
    wrote: (u32, u32),
    promises: &'a Promises<'a>,
}

/// Bits `lo..lo + n` of an instruction.
fn at(w: u32, lo: u32, n: u32) -> u32 {
    w >> lo & ((1 << n) - 1)
}

fn signed(x: u32, bits: u32) -> i64 {
    ((x as i64) << (64 - bits)) >> (64 - bits)
}

fn bit(b: bool) -> V {
    V::new(b as u128, 1)
}

fn zero() -> V {
    V::default()
}

fn and(a: V, b: V, bits: u32) -> V {
    int_bin(IntBinOp::And, bits, a, b).unwrap_or_default()
}

fn or(a: V, b: V, bits: u32) -> V {
    int_bin(IntBinOp::Or, bits, a, b).unwrap_or_default()
}

fn xor(a: V, b: V, bits: u32) -> V {
    int_bin(IntBinOp::Xor, bits, a, b).unwrap_or_default()
}

fn not(a: V, bits: u32) -> V {
    int_un(IntUnOp::Not, bits, a)
}

fn add(a: V, b: V, bits: u32) -> V {
    int_bin(IntBinOp::Add, bits, a, b).unwrap_or_default()
}

/// `a + b + carry` and its flags (a subtraction is `a + !b + 1`).
fn add_flags(a: V, b: V, carry: V, bits: u32) -> (V, V) {
    let (a, b) = (a.cut(bits), b.cut(bits));
    let r = add(add(a, b, bits), carry.cut(1), bits);
    let sum = a.v + b.v + (carry.v & 1);
    let top = |x: u128| x >> (bits - 1) & 1;
    let (n, c) = (top(r.v), if bits == 64 { sum >> 64 & 1 } else { sum >> bits & 1 });
    let v = (top(a.v) == top(b.v) && top(r.v) != top(a.v)) as u128;
    let undefined = a.u | b.u | carry.u & 1 != 0;
    // Without carry, `a == !b + 1`: one defined bit in which they differ makes the result something other than zero.
    let some_bit =
        r.v & !r.u != 0 || (carry.u & 1 == 0 && carry.v & 1 == 1 && (a.v ^ !b.v) & !(a.u | b.u) & mask(bits) != 0);
    let z = (r.v == 0 && !some_bit) as u128;
    let u = if undefined { 0b1011 | (!some_bit as u128) << 2 } else { 0 };
    (r, V { v: n << 3 | z << 2 | c << 1 | v, u })
}

fn logic_flags(r: V, bits: u32) -> V {
    let z = if r.v & !r.u != 0 { zero() } else { V { v: (r.v & !r.u == 0) as u128, u: (r.u != 0) as u128 } };
    V { v: (r.v >> (bits - 1) & 1) << 3 | z.v << 2, u: (r.u >> (bits - 1) & 1) << 3 | z.u << 2 }
}

/// The mask of a logical immediate: N, immr, imms.
fn bit_mask(n: u32, immr: u32, imms: u32, bits: u32) -> Option<u128> {
    let len = 31 - (n << 6 | !imms & 0x3F).leading_zeros().min(31);
    let size = 1u32 << len;
    if len == 0 || size > bits || imms & (size - 1) == size - 1 {
        return None;
    }
    let ones = mask((imms & (size - 1)) + 1);
    let r = immr & (size - 1);
    let one = if r == 0 { ones } else { (ones >> r | ones << (size - r)) & mask(size) };
    Some((0..bits / size).fold(0, |m, k| m | one << (k * size)))
}

/// The 8-bit immediate of `fmov`, as a value of `bits` bits.
fn float_imm(imm: u32, bits: u32) -> u128 {
    let (sign, b6, rest) = ((imm >> 7) as u128, (imm >> 6 & 1) as u128, (imm & 0x3F) as u128);
    let (exp, frac) = if bits == 64 { (11, 52) } else { (8, 23) };
    let e = (b6 ^ 1) << (exp - 1) | (if b6 != 0 { mask(exp - 3) << 2 } else { 0 }) | rest >> 4;
    sign << (bits - 1) | e << frac | (rest & 15) << (frac - 4)
}

fn elem_of(size: u32) -> VecElem {
    [VecElem::I8, VecElem::I16, VecElem::I32, VecElem::I64][size as usize]
}

fn float_of(is64: bool) -> VecElem {
    if is64 { VecElem::F64 } else { VecElem::F32 }
}

/// Applies `f` to each lane of `bits` bits in the lower `width` bits.
fn each(width: u32, bits: u32, mut f: impl FnMut(u32) -> Res<V>) -> Res<V> {
    let mut r = V::default();
    for k in 0..width / bits {
        let x = f(k)?.cut(bits);
        r = V { v: r.v | x.v << (bits * k), u: r.u | x.u << (bits * k) };
    }
    Ok(r)
}

fn part(v: V, bits: u32, k: u32) -> V {
    V { v: v.v >> (bits * k), u: v.u >> (bits * k) }.cut(bits)
}

/// What an instruction does to the program counter.
enum Next {
    Go,
    To(u64),
    Skip(usize),
    End(End),
}

/// Who is called.
enum Callee {
    Fn(u32),
    Import(u32),
    Pointer(V),
}

impl Machine<'_> {
    /// Runs `code`, made from `f`, on made-up arguments.
    pub(super) fn run_a64(&mut self, f: &SsaFn, code: &NativeFn, promises: &Promises) -> Res<End> {
        let params: Vec<(AbiReg, Ty)> = f.blocks[0]
            .insts
            .iter()
            .filter_map(|i| match *i {
                Inst::Param { reg, ty, .. } => Some((reg, ty)),
                _ => None,
            })
            .collect();
        // (By address: how much of it, nobody says.)
        let by_address = f.blocks.iter().flat_map(|b| &b.insts).filter_map(|i| match *i {
            Inst::ParamAddr { off, .. } => Some(off + 256),
            _ => None,
        });
        let on_stack = params.iter().filter_map(|p| match p.0 {
            AbiReg::Stack { off, .. } => Some(off + 16),
            _ => None,
        });
        let above = by_address.chain(on_stack).max().unwrap_or(0).next_multiple_of(16);
        let below = code.unwind.frame_bytes + 512;
        if below + above > 0xA_0000 {
            return Err(Stop::Fuel);
        }
        let size = below + above;
        let mut frame =
            Frame { at: vec![0], size: vec![size], bytes: vec![0xAA; size as usize], undef: vec![0xFF; size as usize] };
        for k in 0..above {
            let word = self.stack_word((k / 8) as u64);
            frame.bytes[(below + k) as usize] = (word >> (8 * (k % 8))) as u8;
            frame.undef[(below + k) as usize] = 0;
        }
        let low = STACK + ((self.frames.len() as u64) << 36) + SLOT_AT;
        self.calls += 1;
        self.frames.push(frame);
        let mut cpu = Cpu {
            code,
            x: [V::undef(64); 31],
            sp: V::new((low + below as u64) as u128, 64),
            v: [V::undef(128); 32],
            flags: V::undef(4),
            stack: (low, low + below as u64, low + size as u64),
            wrote: (0, 0),
            promises,
        };
        for r in 19..31 {
            cpu.x[r] = V::new((CALLERS + r as u64) as u128, 64);
        }
        for r in 8..16 {
            cpu.v[r] = V { v: (CALLERS + 100 + r as u64) as u128, u: !mask(64) };
        }
        for (reg, ty) in params {
            let v = Run { m: self, f, args: None, stack_args: 0, frame: 0, block: BlockId::ENTRY }.param(reg, ty)?;
            match reg {
                AbiReg::Gpr(r) | AbiReg::GprSext(r) => {
                    cpu.x[r as usize] = V { v: v.v, u: v.u | !mask(ty.bits()) }.cut(64);
                    if ty == Ty::I128 {
                        cpu.x[r as usize + 1] = part(v, 64, 1);
                    }
                }
                AbiReg::Fpr(r) => cpu.v[r as usize] = V { v: v.v, u: v.u | !mask(ty.bits()) },
                AbiReg::Stack { .. } => {}
            }
        }
        let end = cpu.go(self, f);
        self.frames.pop();
        end
    }
}

impl Cpu<'_> {
    fn go(&mut self, m: &mut Machine, f: &SsaFn) -> Res<End> {
        let mut pc = 0usize;
        loop {
            m.burn(1)?;
            let Some(&w) = self.code.words.get(pc) else { return ub("it runs past the end of its code") };
            match self.step(m, f, pc, w)? {
                Next::Go => pc += 1,
                Next::Skip(n) => pc += n,
                Next::To(a) if a >> 40 == CODE >> 40 && a & 3 == 0 => pc = (a - CODE) as usize / 4,
                Next::To(a) => return ub(format!("jump to {a:#x}")),
                Next::End(e) => return Ok(e),
            }
        }
    }

    /// Register `r`, 31 being zero.
    fn get(&self, r: u32) -> V {
        if r == 31 { zero() } else { self.x[r as usize] }
    }

    /// Register `r`, 31 being `sp`.
    fn get_sp(&self, r: u32) -> V {
        if r == 31 { self.sp } else { self.x[r as usize] }
    }

    fn set(&mut self, r: u32, v: V, bits: u32) -> Res<()> {
        if r == 18 {
            return ub("write to x18, which belongs to the system");
        }
        if r != 31 {
            self.x[r as usize] = v.cut(bits);
            self.wrote.0 |= 1 << r;
        }
        Ok(())
    }

    fn set_v(&mut self, r: u32, v: V) {
        self.v[r as usize] = v;
        self.wrote.1 |= 1 << r;
    }

    fn set_sp(&mut self, r: u32, v: V, bits: u32) -> Res<()> {
        if r == 31 {
            self.sp = v.cut(bits);
            return Ok(());
        }
        self.set(r, v, bits)
    }

    /// Condition `cond` of an instruction.
    fn holds(&self, cond: u32) -> V {
        let f = |k: u32| V { v: self.flags.v >> k & 1, u: self.flags.u >> k & 1 };
        let (n, z, c, v) = (f(3), f(2), f(1), f(0));
        let r = match cond >> 1 {
            0 => z,
            1 => c,
            2 => n,
            3 => v,
            4 => and(c, not(z, 1), 1),
            5 => not(xor(n, v, 1), 1),
            6 => and(not(xor(n, v, 1), 1), not(z, 1), 1),
            _ => return bit(true),
        };
        if cond & 1 != 0 { not(r, 1) } else { r }
    }

    fn branch(c: V, pc: usize, by: i64) -> Res<Next> {
        if c.u & 1 != 0 && by != 1 {
            return ub("branch on an undefined value");
        }
        Ok(if c.v & 1 != 0 { Next::To(CODE.wrapping_add(((pc as i64 + by) * 4) as u64)) } else { Next::Go })
    }

    fn load(&self, m: &mut Machine, a: V, len: u32) -> Res<V> {
        if a.u & mask(64) != 0 {
            return ub("read through an undefined pointer");
        }
        let a = a.v as u64;
        if a >> 40 == CODE >> 40 && a & 3 == 0 && len == 4 {
            return match self.code.words.get((a - CODE) as usize / 4) {
                Some(&w) => Ok(V::new(w as u128, 32)),
                None => ub("read behind the code"),
            };
        }
        m.read(a, len)
    }

    fn store(&self, m: &mut Machine, a: V, len: u32, v: V) -> Res<()> {
        if a.u & mask(64) != 0 {
            return ub("write through an undefined pointer");
        }
        m.write(a.v as u64, len, v)
    }

    fn step(&mut self, m: &mut Machine, f: &SsaFn, pc: usize, w: u32) -> Res<Next> {
        let code = self.code;
        if let Some(r) = code.relocs.iter().find(|r| word_of(r) == Some(pc as u32)) {
            return self.linked(m, pc, r);
        }
        let (rd, rn, rm) = (at(w, 0, 5), at(w, 5, 5), at(w, 16, 5));
        let bits = if w >> 31 != 0 { 64 } else { 32 };
        if !exists(w) {
            return unknown(w);
        }
        match w {
            0xD503_201F => {}
            // dmb
            _ if w & 0xFFFF_F0FF == 0xD503_30BF => {}
            _ if w & 0xFFE0_001F == 0xD420_0000 => return Ok(Next::End(End::Abort)),
            0xD65F_03C0 => {
                self.leave("returns")?;
                return self.returned(f).map(Next::End);
            }
            _ if w & 0xFFFF_FC1F == 0xD61F_0000 => {
                let to = self.get(rn);
                if to.u == 0 && to.v as u64 >> 40 == CODE >> 40 {
                    return Ok(Next::To(to.v as u64));
                }
                return self.tail(m, Callee::Pointer(to));
            }
            _ if w & 0xFFFF_FC1F == 0xD63F_0000 => {
                let to = self.get(rn);
                return self.call(m, pc, Callee::Pointer(to));
            }
            _ if w & 0xFC00_0000 == 0x1400_0000 => {
                return Self::branch(bit(true), pc, signed(at(w, 0, 26), 26));
            }
            _ if w & 0xFF00_0010 == 0x5400_0000 => {
                return Self::branch(self.holds(at(w, 0, 4)), pc, signed(at(w, 5, 19), 19));
            }
            _ if w & 0x7E00_0000 == 0x3400_0000 => {
                let op = if at(w, 24, 1) == 0 { ICmpOp::Eq } else { ICmpOp::Ne };
                return Self::branch(icmp(op, bits, self.get(rd), zero()), pc, signed(at(w, 5, 19), 19));
            }
            _ if w & 0x7E00_0000 == 0x3600_0000 => {
                let k = at(w, 31, 1) << 5 | at(w, 19, 5);
                let b = part(self.get(rd), 1, k);
                let c = if at(w, 24, 1) == 0 { not(b, 1) } else { b };
                return Self::branch(c, pc, signed(at(w, 5, 14), 14));
            }
            _ => {
                match at(w, 25, 4) {
                    0b1000 | 0b1001 => self.immediate(pc, w, bits)?,
                    0b0101 | 0b1101 => self.registers(w, bits)?,
                    0b0111 | 0b1111 => self.floats(w)?,
                    0b0100 | 0b0110 | 0b1100 | 0b1110 => self.memory(m, w)?,
                    _ => return unknown(w),
                };
                let _ = rm;
            }
        }
        Ok(Next::Go)
    }

    /// The words the linker fills in, as a unit: calls, addresses.
    fn linked(&mut self, m: &mut Machine, pc: usize, r: &NativeReloc) -> Res<Next> {
        let words = &self.code.words[pc..];
        let address = |s: &mut Self, a: u64| {
            let (rd, w1) = (words[0] & 31, words[1]);
            if words[0] & !31 != 0x9000_0000 || w1 & 0xFFC0_0000 != 0x9100_0000 || at(w1, 5, 5) != rd {
                return ub("the two instructions of an address do not belong together");
            }
            s.set(w1 & 31, V::new(a as u128, 64), 64)?;
            Ok(Next::Skip(2))
        };
        match *r {
            NativeReloc::CallFunc { func, is_tail, .. } => {
                if is_tail {
                    return self.tail(m, Callee::Fn(func));
                }
                self.call(m, pc, Callee::Fn(func))
            }
            NativeReloc::CallExt { import, is_tail, .. } => {
                self.x[16] = V::undef(64);
                if is_tail {
                    return self.tail(m, Callee::Import(import));
                }
                if (words[0] & 0x7C00_0000) == 0x1400_0000 {
                    // Direct 1-word `bl __stubs` trampoline call.
                    self.call(m, pc, Callee::Import(import))
                } else {
                    match self.call(m, pc + 2, Callee::Import(import))? {
                        Next::Go => Ok(Next::Skip(3)),
                        next => Ok(next),
                    }
                }
            }
            NativeReloc::FuncAddr { func, .. } => address(self, FUNC + func as u64 * 16),
            NativeReloc::RodataAddr { off, .. } => address(self, RODATA + off as u64),
            NativeReloc::DataAddr { off, .. } => address(self, DATA + off as u64),
            NativeReloc::ExtDataGot { import, .. } => {
                let a = STATICS + (1 << 38) + ((import as u64) << 16);
                self.set(words[1] & 31, V::new(a as u128, 64), 64)?;
                Ok(Next::Skip(2))
            }
            NativeReloc::TlsAddr { tlv, .. } | NativeReloc::Arm64TlsLocalExec { tlv, .. } => {
                if !matches!(words, [0x9000_0000, 0x9100_0000, 0xF940_0010, 0xD63F_0200, ..] | [0xD53B_D040, ..]) {
                    return unknown(words[0]);
                }
                self.set(0, V::new((STATICS + ((tlv as u64) << 16)) as u128, 64), 64)?;
                for r in [16, 17, LR] {
                    self.x[r] = V::undef(64);
                }
                self.flags = V::undef(4);
                Ok(Next::Skip(4))
            }
            _ => unknown(words[0]),
        }
    }

    /// The arguments, as registers: which of them mean something, the callee knows.
    fn args(&self, m: &mut Machine, callee: &Callee) -> Res<Vec<(AbiReg, Ty, V)>> {
        let mut args: Vec<_> = (0..9).map(|r| (AbiReg::Gpr(r), Ty::I64, self.x[r as usize])).collect();
        args.extend((0..8).map(|r| (AbiReg::Fpr(r), Ty::V128, self.v[r as usize])));
        let id = match *callee {
            Callee::Fn(id) => id,
            Callee::Pointer(V { v, u: 0 }) if v as u64 >> 40 == FUNC >> 40 => ((v as u64 - FUNC) >> 4) as u32,
            _ => return Ok(args),
        };
        // What the callee reads of the stack.
        if let Some(Some(g)) = m.world.fns.get(id as usize) {
            for i in g.blocks.iter().flat_map(|b| &b.insts) {
                let (from, to) = match *i {
                    Inst::Param { reg: AbiReg::Stack { off, .. }, ty, .. } => (off, off + ty.bytes()),
                    Inst::ParamAddr { off, .. } => (off, off + 256),
                    _ => continue,
                };
                for off in from..to {
                    let reg = AbiReg::Stack { off, packed: true };
                    let a = self.sp.v as u64 + off as u64;
                    if a < self.stack.2 && !args.iter().any(|x| x.0 == reg) {
                        args.push((reg, Ty::I8, m.read(a, 1)?));
                    }
                }
            }
        }
        Ok(args)
    }

    fn enter(&mut self, m: &mut Machine, callee: Callee) -> Res<End> {
        if self.sp.u != 0 || self.sp.v & 15 != 0 {
            return ub("call with a stack pointer that is not aligned");
        }
        let args = self.args(m, &callee)?;
        m.code_sp = Some(self.sp.v as u64);
        let end = match callee {
            Callee::Fn(id) => m.call(id, args),
            Callee::Import(id) => m.import(id, &args),
            Callee::Pointer(p) => m.pointer(p, args),
        };
        m.code_sp = None;
        end
    }

    /// A call: `pc` is the word that jumps.
    fn call(&mut self, m: &mut Machine, pc: usize, callee: Callee) -> Res<Next> {
        let kept = self.kept(&callee);
        let end = self.enter(m, callee)?;
        // (Only after a return: the unwinder restores the caller's registers and no others.)
        self.overwritten(if let End::Return(_) = end { kept } else { Kept::default() });
        // The callee's frame was there.
        let used = (self.sp.v as u64 - self.stack.0) as usize;
        if let Some(f) = m.frames.last_mut() {
            f.undef[..used].fill(0xFF);
        }
        match end {
            End::Return(regs) => {
                self.results(&regs, kept.results);
                Ok(Next::Go)
            }
            End::Abort => Ok(Next::End(End::Abort)),
            End::Unwind => match self.code.call_sites.iter().find(|c| c.call_word == pc as u32) {
                Some(c) => {
                    self.x[0] = V::new(EXCEPTION as u128, 64);
                    Ok(Next::To(CODE + c.lpad_word as u64 * 4))
                }
                None => {
                    self.unwound(m)?;
                    Ok(Next::End(End::Unwind))
                }
            },
        }
    }

    fn kept(&self, callee: &Callee) -> Kept {
        match *callee {
            Callee::Fn(id) => (self.promises.of)(id),
            _ => Kept::default(),
        }
    }

    /// After a call of a function that keeps `kept`.
    fn overwritten(&mut self, kept: Kept) {
        // (The linker may put code that uses x16 and x17 between a call and the callee.)
        for r in 0..19 {
            if r >= 16 || kept.gpr >> r & 1 == 0 {
                self.x[r] = V::undef(64);
                self.wrote.0 |= 1 << r;
            }
        }
        self.x[LR] = V::undef(64);
        for r in 0..32 {
            if (8..16).contains(&r) {
                // The callee restores the low half.
                self.v[r].u |= !mask(64);
            } else if kept.fpr >> r & 1 == 0 {
                self.v[r] = V::undef(128);
                self.wrote.1 |= 1 << r;
            }
        }
        self.flags = V::undef(4);
    }

    /// Whether the function did what its callers count on beyond the calling convention.
    fn keeps_promises(&self, results: &[(AbiReg, V)]) -> Res<()> {
        let own = self.promises.own;
        let (x, v) = (self.wrote.0 & own.gpr & 0xFFFF, self.wrote.1 & own.fpr & 0xFFFF_00FF);
        if x | v != 0 {
            let name = if x != 0 { format!("x{}", x.trailing_zeros()) } else { format!("v{}", v.trailing_zeros()) };
            return ub(format!("it overwrites {name}, which its callers take for kept"));
        }
        for &(reg, v) in results {
            let (AbiReg::Gpr(r) | AbiReg::GprSext(r)) = reg else { continue };
            let two = v.u >> 64 != mask(64);
            for (r, v) in [(r, v.cut(64)), (r + 1, part(v, 64, 1))].into_iter().take(1 + two as usize) {
                let n = own.results.get(r as usize).copied().unwrap_or(64) as u32;
                if (v.v | v.u) & !mask(n) != 0 {
                    return ub(format!("it returns {v:x?} in x{r}, whose bits from {n} up its callers take for 0"));
                }
            }
        }
        Ok(())
    }

    /// Puts what a callee returned where it returns it.
    /// (Of each integer register, `bits` low bits can be set.)
    fn results(&mut self, regs: &[(AbiReg, V)], bits: [u8; 8]) {
        let known = |v: V, r: u8| v.cut(bits.get(r as usize).copied().unwrap_or(64) as u32);
        for &(reg, v) in regs {
            match reg {
                AbiReg::Gpr(r) | AbiReg::GprSext(r) => {
                    self.x[r as usize] = known(v.cut(64), r);
                    if v.u >> 64 != mask(64) {
                        self.x[r as usize + 1] = known(part(v, 64, 1), r + 1);
                    }
                }
                AbiReg::Fpr(r) => self.v[r as usize] = v,
                AbiReg::Stack { .. } => {}
            }
        }
    }

    /// The callee's results are this function's.
    fn tail(&mut self, m: &mut Machine, callee: Callee) -> Res<Next> {
        self.leave("jumps to another function")?;
        let kept = self.kept(&callee);
        let end = self.enter(m, callee)?;
        if let End::Return(results) = &end {
            self.overwritten(kept);
            // What the callee promises about its results holds here too.
            let clean = |r: u8, v: V| v.cut(kept.results.get(r as usize).copied().unwrap_or(64) as u32);
            let results = results.iter().map(|&(reg, v)| match reg {
                AbiReg::Gpr(r) | AbiReg::GprSext(r) => {
                    let (lo, hi) = (clean(r, v.cut(64)), clean(r + 1, V { v: v.v >> 64, u: v.u >> 64 }));
                    let hi = if v.u >> 64 == mask(64) { V::undef(64) } else { hi };
                    (reg, V { v: lo.v | hi.v << 64, u: lo.u | hi.u << 64 })
                }
                _ => (reg, v),
            });
            self.keeps_promises(&results.collect::<Vec<_>>())?;
        }
        Ok(Next::End(end))
    }

    /// What the caller counts on when it gets control back.
    fn leave(&self, how: &str) -> Res<()> {
        let is = |v: V, want: u64| v.cut(64) == V::new(want as u128, 64);
        if !is(self.sp, self.stack.1) {
            return ub(format!("it {how} with sp off by {}", (self.sp.v as u64).wrapping_sub(self.stack.1) as i64));
        }
        if let Some(r) = (19..31).find(|&r| !is(self.x[r], CALLERS + r as u64)) {
            return ub(format!("it {how} without the caller's x{r}"));
        }
        if let Some(r) = (8..16).find(|&r| !is(self.v[r], CALLERS + 100 + r as u64)) {
            return ub(format!("it {how} without the caller's d{r}"));
        }
        Ok(())
    }

    /// The results at a `ret`, in the registers `f` returns them in.
    fn returned(&self, f: &SsaFn) -> Res<End> {
        let rets = f.blocks.iter().find_map(|b| match &b.term {
            Terminator::Ret(vs) => Some(&vs[..]),
            _ => None,
        });
        let mut out = vec![];
        for &(reg, ty, _) in rets.unwrap_or_default() {
            out.push(match reg {
                AbiReg::Gpr(r) | AbiReg::GprSext(r) => {
                    let hi = if ty == Ty::I128 { self.x[r as usize + 1] } else { V::undef(64) };
                    let lo = self.x[r as usize];
                    let v = V { v: lo.v | hi.v << 64, u: lo.u | hi.u << 64 };
                    extended(reg, ty, v, "it returns")?;
                    (reg, v)
                }
                AbiReg::Fpr(r) => (reg, self.v[r as usize]),
                AbiReg::Stack { .. } => return Err(Stop::Unknown),
            });
        }
        self.keeps_promises(&out)?;
        Ok(End::Return(out))
    }

    /// Unwinds through this frame by its unwind information, and looks whether the caller's registers come out.
    fn unwound(&self, m: &mut Machine) -> Res<()> {
        let u = &self.code.unwind;
        if u.frameless || !u.has_fp_lr {
            return ub("a call unwinds, but by its unwind information the function calls nobody");
        }
        let fp = self.x[29];
        if fp != V::new((self.stack.1 - 16) as u128, 64) {
            return ub("a call unwinds while x29 does not point to the frame");
        }
        let fp = fp.v as u64;
        let mut places = vec![(29, fp), (30, fp + 8)];
        let mut below = fp;
        for (mask, first) in [(u.saved_gpr_mask as u32, 19), (u.saved_fpr_mask as u32, 108)] {
            for pair in 0..5 {
                if mask >> (2 * pair) & 3 != 0 {
                    places.push((first + 2 * pair, below - 8));
                    places.push((first + 2 * pair + 1, below - 16));
                    below -= 16;
                }
            }
        }
        for r in (19..31).chain(108..116) {
            let now = match places.iter().find(|p| p.0 == r) {
                Some(&(_, a)) => m.read(a, 8)?,
                None if r < 100 => self.x[r as usize],
                None => self.v[r as usize - 100].cut(64),
            };
            if now != V::new((CALLERS + r as u64) as u128, 64) {
                let name = if r < 100 { format!("x{r}") } else { format!("d{}", r - 100) };
                return ub(format!("a call unwinds, and the unwind information does not lead to the caller's {name}"));
            }
        }
        Ok(())
    }

    fn immediate(&mut self, pc: usize, w: u32, bits: u32) -> Res<()> {
        let (rd, rn) = (at(w, 0, 5), at(w, 5, 5));
        match at(w, 23, 3) {
            // adr (an adrp the linker does not know leads nowhere)
            0 | 1 => {
                if w >> 31 != 0 {
                    return ub("an address the linker does not fill in");
                }
                let by = signed(at(w, 5, 19) << 2 | at(w, 29, 2), 21);
                self.set(rd, V::new(CODE.wrapping_add(4 * pc as u64).wrapping_add(by as u64) as u128, 64), 64)
            }
            2 => {
                let imm = V::new((at(w, 10, 12) as u128) << (12 * at(w, 22, 1)), 64);
                let sub = at(w, 30, 1) != 0;
                let b = if sub { not(imm, bits) } else { imm };
                let (r, flags) = add_flags(self.get_sp(rn), b, bit(sub), bits);
                if at(w, 29, 1) == 0 {
                    return self.set_sp(rd, r, bits);
                }
                self.flags = flags;
                self.set(rd, r, bits)
            }
            4 => {
                let Some(m) = bit_mask(at(w, 22, 1), at(w, 16, 6), at(w, 10, 6), bits) else { return unknown(w) };
                let (a, b) = (self.get(rn), V::new(m, bits));
                match at(w, 29, 2) {
                    0 => self.set_sp(rd, and(a, b, bits), bits),
                    1 => self.set_sp(rd, or(a, b, bits), bits),
                    2 => self.set_sp(rd, xor(a, b, bits), bits),
                    _ => {
                        let r = and(a, b, bits);
                        self.flags = logic_flags(r, bits);
                        self.set(rd, r, bits)
                    }
                }
            }
            5 => {
                let by = 16 * at(w, 21, 2);
                let imm = V::new((at(w, 5, 16) as u128) << by, bits);
                let r = match at(w, 29, 2) {
                    0 => not(imm, bits),
                    2 => imm,
                    3 => or(and(self.get(rd), V::new(!(0xFFFF << by), 64), bits), imm, bits),
                    _ => return unknown(w),
                };
                self.set(rd, r, bits)
            }
            6 => {
                let (immr, imms) = (at(w, 16, 6), at(w, 10, 6));
                let a = self.get(rn).cut(bits);
                let (field, width, to) = if imms >= immr {
                    (V { v: a.v >> immr, u: a.u >> immr }, imms - immr + 1, 0)
                } else {
                    (a, imms + 1, bits - immr)
                };
                let field = field.cut(width);
                let up = |v: V| V { v: v.v << to, u: v.u << to };
                let r = match at(w, 29, 2) {
                    0 => up(field.sext(width, 128)),
                    1 => {
                        let hole = V::new(!(mask(width) << to), 128);
                        or(and(self.get(rd), hole, 128), up(field), 128)
                    }
                    2 => up(field),
                    _ => return unknown(w),
                };
                self.set(rd, r, bits)
            }
            7 => {
                let (hi, lo) = (self.get(rn).cut(bits), self.get(at(w, 16, 5)).cut(bits));
                let n = at(w, 10, 6);
                let r = V { v: (hi.v << bits | lo.v) >> n, u: (hi.u << bits | lo.u) >> n };
                self.set(rd, r, bits)
            }
            _ => unknown(w),
        }
    }

    fn shifted(&self, w: u32, bits: u32) -> Res<V> {
        let op = [IntBinOp::Shl, IntBinOp::LShr, IntBinOp::AShr, IntBinOp::Ror][at(w, 22, 2) as usize];
        int_bin(op, bits, self.get(at(w, 16, 5)), V::new(at(w, 10, 6) as u128, 8))
    }

    /// A register extended as `option` says, then shifted left.
    fn extended(&self, r: u32, option: u32, shift: u32) -> V {
        let from = 8 << (option & 3);
        let v = self.get(r).cut(from);
        let v = if option & 4 != 0 { v.sext(from, 64) } else { v };
        V { v: v.v << shift, u: v.u << shift }.cut(64)
    }

    fn registers(&mut self, w: u32, bits: u32) -> Res<()> {
        let (rd, rn, rm, ra) = (at(w, 0, 5), at(w, 5, 5), at(w, 16, 5), at(w, 10, 5));
        let (a, b) = (self.get(rn), self.get(rm));
        let r = if w & 0x1F00_0000 == 0x0A00_0000 {
            let mut b = self.shifted(w, bits)?;
            if at(w, 21, 1) != 0 {
                b = not(b, bits);
            }
            match at(w, 29, 2) {
                0 => and(a, b, bits),
                1 => or(a, b, bits),
                2 => xor(a, b, bits),
                _ => {
                    let r = and(a, b, bits);
                    self.flags = logic_flags(r, bits);
                    r
                }
            }
        } else if w & 0x1F00_0000 == 0x0B00_0000 {
            let extend = at(w, 21, 1) != 0;
            let (a, b) = if extend {
                (self.get_sp(rn), self.extended(rm, at(w, 13, 3), at(w, 10, 3)))
            } else {
                (a, self.shifted(w, bits)?)
            };
            let sub = at(w, 30, 1) != 0;
            let (r, flags) = add_flags(a, if sub { not(b, bits) } else { b }, bit(sub), bits);
            if at(w, 29, 1) != 0 {
                self.flags = flags;
            } else if extend {
                return self.set_sp(rd, r, bits);
            }
            r
        } else if w & 0x1FE0_FC00 == 0x1A00_0000 {
            let b = if at(w, 30, 1) != 0 { not(b, bits) } else { b };
            let (r, flags) = add_flags(a, b, part(self.flags, 1, 1), bits);
            if at(w, 29, 1) != 0 {
                self.flags = flags;
            }
            r
        } else if w & 0x3FE0_0410 == 0x3A40_0000 {
            // ccmp, ccmn
            let b = if at(w, 11, 1) != 0 { V::new(rm as u128, 64) } else { b };
            let sub = at(w, 30, 1) != 0;
            let (_, flags) = add_flags(a, if sub { not(b, bits) } else { b }, bit(sub), bits);
            self.flags = choose(self.holds(at(w, 12, 4)), flags, V::new(at(w, 0, 4) as u128, 4)).cut(4);
            return Ok(());
        } else if w & 0x3FE0_0800 == 0x1A80_0000 {
            let mut b = b.cut(bits);
            if at(w, 30, 1) != 0 {
                b = not(b, bits);
            }
            if at(w, 10, 1) != 0 {
                b = add(b, bit(true), bits);
            }
            choose(self.holds(at(w, 12, 4)), a.cut(bits), b)
        } else if w & 0x7F00_0000 == 0x1B00_0000 {
            let c = self.get(ra);
            let op = if at(w, 15, 1) != 0 { IntBinOp::Sub } else { IntBinOp::Add };
            match at(w, 21, 3) {
                0 => int_bin(op, bits, c, int_bin(IntBinOp::Mul, bits, a, b)?)?,
                1 | 5 if bits == 64 => {
                    let wide = |v: V| if at(w, 23, 1) != 0 { v.cut(32) } else { v.cut(32).sext(32, 64) };
                    int_bin(op, 64, c, int_bin(IntBinOp::Mul, 64, wide(a), wide(b))?)?
                }
                2 if bits == 64 && at(w, 15, 1) == 0 => int_bin(IntBinOp::MulHS, 64, a, b)?,
                6 if bits == 64 && at(w, 15, 1) == 0 => int_bin(IntBinOp::MulHU, 64, a, b)?,
                _ => return unknown(w),
            }
        } else if w & 0x7FE0_0000 == 0x1AC0_0000 {
            let by = b.cut(if bits == 64 { 6 } else { 5 });
            match at(w, 10, 6) {
                2 | 3 => {
                    let signed = at(w, 10, 1) != 0;
                    if a.cut(bits).u | b.cut(bits).u != 0 {
                        V::undef(bits)
                    } else if b.cut(bits).v == 0 {
                        zero()
                    } else if signed && b.cut(bits).v == mask(bits) {
                        int_un(IntUnOp::Neg, bits, a)
                    } else {
                        int_bin(if signed { IntBinOp::SDiv } else { IntBinOp::UDiv }, bits, a, b)?
                    }
                }
                8 => int_bin(IntBinOp::Shl, bits, a, by)?,
                9 => int_bin(IntBinOp::LShr, bits, a, by)?,
                10 => int_bin(IntBinOp::AShr, bits, a, by)?,
                11 => int_bin(IntBinOp::Ror, bits, a, by)?,
                _ => return unknown(w),
            }
        } else if w & 0x7FFF_0000 == 0x5AC0_0000 {
            let swap = |size: u32| each(bits, size, |k| Ok(int_un(IntUnOp::Bswap, size, part(a, size, k))));
            match at(w, 10, 6) {
                0 => int_un(IntUnOp::Rbit, bits, a),
                1 => swap(16)?,
                2 => swap(32)?,
                3 if bits == 64 => swap(64)?,
                4 => int_un(IntUnOp::Clz, bits, a),
                _ => return unknown(w),
            }
        } else {
            return unknown(w);
        };
        self.set(rd, r, bits)
    }

    /// The address of a load or store with an immediate, and what the base becomes. `mode`: 1 after, 3 before, 0 or 2
    /// the base stays.
    fn based(&mut self, rn: u32, by: i64, mode: u32) -> Res<V> {
        let base = self.get_sp(rn);
        let moved = add(base, V::new(by as u64 as u128, 64), 64);
        if mode & 1 != 0 {
            self.set_sp(rn, moved, 64)?;
        }
        Ok(if mode == 1 { base } else { moved })
    }

    fn memory(&mut self, m: &mut Machine, w: u32) -> Res<()> {
        let (rt, rn, rm) = (at(w, 0, 5), at(w, 5, 5), at(w, 16, 5));
        let (size, vector) = (at(w, 30, 2), at(w, 26, 1) != 0);
        if w & 0x3A00_0000 == 0x2800_0000 {
            // Two registers.
            let (len, wide) = match (vector, size) {
                (false, 0) => (4, false),
                (false, 1) => (4, true),
                (false, 2) => (8, false),
                (true, 0..3) => (4 << size, false),
                _ => return unknown(w),
            };
            let (mode, load) = (at(w, 23, 2), at(w, 22, 1) != 0);
            let rt2 = at(w, 10, 5);
            let stored = [rt, rt2].map(|r| if vector { self.v[r as usize] } else { self.get(r) });
            if mode & 1 != 0 && !vector && rn != 31 && (rt == rn || rt2 == rn) || load && rt == rt2 {
                return ub(format!("{w:#010x}: the registers of a pair overlap"));
            }
            let a = self.based(rn, signed(at(w, 15, 7), 7) * len as i64, if mode == 0 { 2 } else { mode })?;
            let b = add(a, V::new(len as u128, 64), 64);
            if load {
                let got = [self.load(m, a, len)?, self.load(m, b, len)?];
                for (r, v) in [rt, rt2].into_iter().zip(got) {
                    if vector {
                        self.set_v(r, v);
                    } else {
                        self.set(r, if wide { v.sext(32, 64) } else { v }, 64)?;
                    }
                }
            } else {
                self.store(m, a, len, stored[0])?;
                self.store(m, b, len, stored[1])?;
            }
            return Ok(());
        }
        if w & 0x3B00_0000 == 0x3900_0000 || w & 0x3B20_0000 == 0x3800_0000 || w & 0x3B20_0C00 == 0x3820_0800 {
            let opc = at(w, 22, 2);
            let log = if vector { size | (opc & 2) << 1 } else { size };
            let len = 1u32 << log;
            if log > 4 || !vector && size == 3 && opc > 1 || !vector && size == 2 && opc == 3 {
                return unknown(w);
            }
            let stored = if vector { self.v[rt as usize] } else { self.get(rt) };
            let a = if at(w, 24, 1) != 0 {
                self.based(rn, (at(w, 10, 12) << log) as i64, 2)?
            } else if at(w, 21, 1) == 0 {
                let mode = at(w, 10, 2);
                if mode == 2 || mode & 1 != 0 && !vector && rn == rt && rn != 31 {
                    return ub(format!("{w:#010x}: the base is the register that is loaded or stored"));
                }
                self.based(rn, signed(at(w, 12, 9), 9), mode)?
            } else {
                let option = at(w, 13, 3);
                if option & 2 == 0 {
                    return unknown(w);
                }
                add(self.get_sp(rn), self.extended(rm, option, if at(w, 12, 1) != 0 { log } else { 0 }), 64)
            };
            if opc == 0 || vector && opc == 2 {
                return self.store(m, a, len, stored);
            }
            let v = self.load(m, a, len)?;
            if vector {
                self.set_v(rt, v);
                return Ok(());
            }
            return match opc {
                1 => self.set(rt, v, 64),
                2 => self.set(rt, v.sext(8 * len, 64), 64),
                _ => self.set(rt, v.sext(8 * len, 32), 64),
            };
        }
        if vector {
            return unknown(w);
        }
        let (len, bits) = (1u32 << size, 8u32 << size);
        let a = self.get_sp(rn);
        if w & 0x3FFF_FC00 == 0x08DF_FC00 || w & 0x3FFF_FC00 == 0x38BF_C000 {
            let v = self.load(m, a, len)?;
            return self.set(rt, v, 64);
        }
        if w & 0x3FFF_FC00 == 0x089F_FC00 {
            return self.store(m, a, len, self.get(rt));
        }
        if w & 0x3FA0_7C00 == 0x08A0_7C00 {
            // cas: rs holds what is expected, and gets what was there.
            let (want, new) = (self.get(rm), self.get(rt));
            let old = self.load(m, a, len)?;
            let same = icmp(ICmpOp::Eq, bits, old, want);
            if same.u != 0 {
                return ub("atomic compare of undefined values");
            }
            if same.v != 0 {
                self.store(m, a, len, new)?;
            }
            return self.set(rm, old, 64);
        }
        if w & 0x3B20_0C00 == 0x3820_0000 {
            let v = self.get(rm).cut(bits);
            let old = self.load(m, a, len)?;
            let pick = |op| choose(icmp(op, bits, old, v), old, v);
            let new = match (at(w, 15, 1), at(w, 12, 3)) {
                (0, 0) => add(old, v, bits),
                (0, 1) => and(old, not(v, bits), bits),
                (0, 2) => xor(old, v, bits),
                (0, 3) => or(old, v, bits),
                (0, 4) => pick(ICmpOp::SGt),
                (0, 5) => pick(ICmpOp::SLt),
                (0, 6) => pick(ICmpOp::UGt),
                (0, 7) => pick(ICmpOp::ULt),
                (1, 0) => v,
                _ => return unknown(w),
            };
            self.store(m, a, len, new)?;
            return self.set(rt, old, 64);
        }
        unknown(w)
    }

    fn floats(&mut self, w: u32) -> Res<()> {
        let (rd, rn, rm) = (at(w, 0, 5), at(w, 5, 5), at(w, 16, 5));
        let (n, m) = (self.v[rn as usize], self.v[rm as usize]);
        if w & 0x5F00_0000 != 0x1E00_0000 && w & 0xFF00_0000 != 0x1F00_0000 {
            return self.vectors(w);
        }
        let kind = at(w, 22, 2);
        if kind > 1 {
            return unknown(w);
        }
        let (ty, fb) = if kind == 1 { (Ty::F64, 64) } else { (Ty::F32, 32) };
        let (a, b) = (n.cut(fb), m.cut(fb));
        let sign = V::new(1 << (fb - 1), fb);
        let r = if at(w, 24, 1) != 0 {
            // fmadd, fmsub, fnmadd, fnmsub
            let c = self.v[at(w, 10, 5) as usize].cut(fb);
            let (neg_c, neg_p) = (at(w, 21, 1) != 0, at(w, 21, 1) != at(w, 15, 1));
            float(
                ty,
                [a, b, c],
                |[a, b, c]| (if neg_p { -a } else { a }).mul_add(b, if neg_c { -c } else { c }),
                |[a, b, c]| (if neg_p { -a } else { a }).mul_add(b, if neg_c { -c } else { c }),
            )?
        } else if at(w, 21, 1) == 0 {
            return unknown(w);
        } else if at(w, 10, 6) == 0 {
            return self.converts(w, ty, a);
        } else if w >> 31 != 0 {
            return unknown(w);
        } else if at(w, 10, 5) == 0b10000 {
            match at(w, 15, 6) {
                0 => a,
                1 => and(a, not(sign, fb), fb),
                2 => xor(a, sign, fb),
                3 => float(ty, [a, zero(), zero()], |[a, ..]| a.sqrt(), |[a, ..]| a.sqrt())?,
                4 if kind == 1 => {
                    let x = f64::from_bits(a.v as u64) as f32;
                    if a.u != 0 { V::undef(32) } else { V::new(nan32(x), 32) }
                }
                5 if kind == 0 => {
                    let x = f32::from_bits(a.v as u32) as f64;
                    if a.u != 0 { V::undef(64) } else { V::new(nan64(x), 64) }
                }
                k @ (8..=12 | 14 | 15) => float(
                    ty,
                    [a, zero(), zero()],
                    |[a, ..]| match k {
                        9 => a.ceil(),
                        10 => a.floor(),
                        11 => a.trunc(),
                        12 => a.round(),
                        _ => a.round_ties_even(),
                    },
                    |[a, ..]| match k {
                        9 => a.ceil(),
                        10 => a.floor(),
                        11 => a.trunc(),
                        12 => a.round(),
                        _ => a.round_ties_even(),
                    },
                )?,
                _ => return unknown(w),
            }
        } else if at(w, 10, 4) == 0b1000 {
            let b = if at(w, 3, 1) != 0 { zero() } else { b };
            let of = |v: V| if kind == 1 { f64::from_bits(v.v as u64) } else { f32::from_bits(v.v as u32) as f64 };
            self.flags = match of(a).partial_cmp(&of(b)) {
                _ if a.u | b.u != 0 => V::undef(4),
                None => V::new(0b0011, 4),
                Some(std::cmp::Ordering::Less) => V::new(0b1000, 4),
                Some(std::cmp::Ordering::Equal) => V::new(0b0110, 4),
                Some(std::cmp::Ordering::Greater) => V::new(0b0010, 4),
            };
            return Ok(());
        } else if at(w, 10, 3) == 0b100 {
            V::new(float_imm(at(w, 13, 8), fb), fb)
        } else if at(w, 10, 2) == 0b10 {
            let op = match at(w, 12, 4) {
                0 | 8 => FltBinOp::FMul,
                1 => FltBinOp::FDiv,
                2 => FltBinOp::FAdd,
                3 => FltBinOp::FSub,
                _ => return unknown(w),
            };
            let r = float(ty, [a, b, zero()], |[a, b, _]| flt_bin(op, a, b), |[a, b, _]| flt_bin(op, a, b))?;
            if at(w, 12, 4) == 8 { xor(r, sign, fb) } else { r }
        } else if at(w, 10, 2) == 0b11 {
            choose(self.holds(at(w, 12, 4)), a, b)
        } else {
            return unknown(w);
        };
        self.set_v(rd, r.cut(64));
        Ok(())
    }

    /// Between integers and floats.
    fn converts(&mut self, w: u32, ty: Ty, a: V) -> Res<()> {
        let (rd, rn) = (at(w, 0, 5), at(w, 5, 5));
        let (fb, bits) = (ty.bits(), if w >> 31 != 0 { 64 } else { 32 });
        let x = self.get(rn).cut(bits);
        match (at(w, 19, 2), at(w, 16, 3)) {
            (0, k @ (2 | 3)) => {
                let s = x.sext(bits, 128).v as i128;
                let r = match (fb, k) {
                    (32, 2) => (s as f32).to_bits() as u128,
                    (32, _) => (x.v as f32).to_bits() as u128,
                    (_, 2) => (s as f64).to_bits() as u128,
                    _ => (x.v as f64).to_bits() as u128,
                };
                self.set_v(rd, if x.u != 0 { V::undef(fb) } else { V::new(r, fb) });
                Ok(())
            }
            (0, 6) if fb == bits => self.set(rd, a, bits),
            (0, 7) if fb == bits => {
                self.set_v(rd, x);
                Ok(())
            }
            (3, k @ (0 | 1)) => {
                let f = if fb == 64 { f64::from_bits(a.v as u64) } else { f32::from_bits(a.v as u32) as f64 };
                let r = match (bits, k) {
                    (32, 0) => f as i32 as u32 as u128,
                    (32, _) => f as u32 as u128,
                    (_, 0) => f as i64 as u64 as u128,
                    _ => f as u64 as u128,
                };
                self.set(rd, if a.u != 0 { V::undef(bits) } else { V::new(r, bits) }, bits)
            }
            _ => unknown(w),
        }
    }

    fn vectors(&mut self, w: u32) -> Res<()> {
        let (rd, rn, rm) = (at(w, 0, 5) as usize, at(w, 5, 5), at(w, 16, 5));
        let (n, m, d) = (self.v[rn as usize], self.v[rm as usize], self.v[rd]);
        let (width, u, size) = (if at(w, 30, 1) != 0 { 128 } else { 64 }, at(w, 29, 1), at(w, 22, 2));
        let bits = 8 << size;
        let on = |f: &dyn Fn(V, V) -> Res<V>| each(width, bits, |k| f(part(n, bits, k), part(m, bits, k)));
        // Two lanes of `n`, then of `m`: for pairwise operations.
        let pair = |k: u32, bits: u32| {
            let lanes = width / bits;
            let of = |i: u32| if i < lanes { part(n, bits, i) } else { part(m, bits, i - lanes) };
            (of(2 * k), of(2 * k + 1))
        };
        let fe = float_of(size & 1 != 0);
        let (fty, fb) = (fe.scalar_ty(), fe.scalar_ty().bits());
        let r = if w & 0xFFE0_FC00 == 0x5E00_0400 {
            let log = at(w, 16, 5).trailing_zeros();
            if log > 3 {
                return unknown(w);
            }
            part(n, 8 << log, at(w, 16, 5) >> (log + 1))
        } else if w & 0xFFFF_FC00 == 0x5EF1_B800 {
            add(part(n, 64, 0), part(n, 64, 1), 64)
        } else if w & 0xFFBF_FC00 == 0x7E30_D800 {
            let a = [part(n, fb, 0), part(n, fb, 1), zero()];
            float(fty, a, |[a, b, _]| a + b, |[a, b, _]| a + b)?
        } else if w & 0x9F20_0400 == 0x0E20_0400 {
            let op = at(w, 11, 5);
            let same = |op: VecBinOp| on(&|a, b| lane_bin(op, elem_of(size), a, b));
            let fsame = |op: VecBinOp| each(width, fb, |k| lane_bin(op, fe, part(n, fb, k), part(m, fb, k)));
            match (op, u) {
                (3, 0) => match size {
                    0 => and(n, m, width),
                    1 => and(n, not(m, width), width),
                    2 => or(n, m, width),
                    _ => or(n, not(m, width), width),
                },
                (3, _) => {
                    // Where the mask is set, the first, otherwise the second.
                    let pick = |c: V, t: V, f: V| {
                        let u = c.u & (t.u | f.u | (t.v ^ f.v)) | !c.u & (c.v & t.u | !c.v & f.u);
                        V { v: c.v & t.v | !c.v & f.v, u }.cut(width)
                    };
                    match size {
                        0 => xor(n, m, width),
                        1 => pick(d, n, m),
                        2 => pick(m, n, d),
                        _ => pick(m, d, n),
                    }
                }
                (0x10, 0) => same(VecBinOp::Add)?,
                (0x10, _) => same(VecBinOp::Sub)?,
                (0x13, 0) => same(VecBinOp::Mul)?,
                (0x12, _) => each(width, bits, |k| {
                    let p = int_bin(IntBinOp::Mul, bits, part(n, bits, k), part(m, bits, k))?;
                    int_bin(if u == 0 { IntBinOp::Add } else { IntBinOp::Sub }, bits, part(d, bits, k), p)
                })?,
                (0x06, 0) => same(VecBinOp::CmGtS)?,
                (0x06, _) => same(VecBinOp::CmGtU)?,
                (0x07, _) => {
                    let op = if u == 0 { VecBinOp::CmLtS } else { VecBinOp::CmGtU };
                    let e = elem_of(size);
                    // a >= b: not a < b, not b > a.
                    on(&|a, b| Ok(not(if u == 0 { lane_bin(op, e, a, b)? } else { lane_bin(op, e, b, a)? }, bits)))?
                }
                (0x11, 0) => on(&|a, b| {
                    let c = icmp(ICmpOp::Ne, bits, and(a, b, bits), zero());
                    Ok(if c.u != 0 { V::undef(bits) } else { V::new(if c.v != 0 { !0 } else { 0 }, bits) })
                })?,
                (0x11, _) => same(VecBinOp::CmEq)?,
                (0x0C, 0) => same(VecBinOp::MaxS)?,
                (0x0C, _) => same(VecBinOp::MaxU)?,
                (0x0D, 0) => same(VecBinOp::MinS)?,
                (0x0D, _) => same(VecBinOp::MinU)?,
                (0x17, 0) => each(width, bits, |k| {
                    let (a, b) = pair(k, bits);
                    Ok(add(a, b, bits))
                })?,
                (0x14 | 0x15, _) => each(width, bits, |k| {
                    let (a, b) = pair(k, bits);
                    let op = match (op, u) {
                        (0x14, 0) => VecBinOp::MaxS,
                        (0x14, _) => VecBinOp::MaxU,
                        (_, 0) => VecBinOp::MinS,
                        _ => VecBinOp::MinU,
                    };
                    lane_bin(op, elem_of(size), a, b)
                })?,
                (0x1A, 0) => fsame(if size & 2 == 0 { VecBinOp::FAdd } else { VecBinOp::FSub })?,
                (0x1A, _) if size & 2 == 0 => each(width, fb, |k| {
                    let (a, b) = pair(k, fb);
                    lane_bin(VecBinOp::FAdd, fe, a, b)
                })?,
                (0x1B, 1) if size & 2 == 0 => fsame(VecBinOp::FMul)?,
                (0x1F, 1) if size & 2 == 0 => fsame(VecBinOp::FDiv)?,
                (0x19, 0) => {
                    let minus = size & 2 != 0;
                    each(width, fb, |k| {
                        let a = [part(n, fb, k), part(m, fb, k), part(d, fb, k)];
                        float(
                            fty,
                            a,
                            |[a, b, c]| (if minus { -a } else { a }).mul_add(b, c),
                            |[a, b, c]| (if minus { -a } else { a }).mul_add(b, c),
                        )
                    })?
                }
                (0x1C, _) if (u, size & 2) != (0, 2) => {
                    let op = match (u, size & 2) {
                        (0, _) => FCmpOp::Eq,
                        (_, 0) => FCmpOp::Ge,
                        _ => FCmpOp::Gt,
                    };
                    each(width, fb, |k| Ok(float_mask(op, fb, part(n, fb, k), part(m, fb, k))))?
                }
                _ => return unknown(w),
            }
        } else if w & 0x9F3E_0C00 == 0x0E20_0800 {
            let zero_cmp = |op: ICmpOp| {
                each(width, bits, |k| {
                    let c = icmp(op, bits, part(n, bits, k), zero());
                    Ok(if c.u != 0 { V::undef(bits) } else { V::new(if c.v != 0 { !0 } else { 0 }, bits) })
                })
            };
            match (at(w, 12, 5), u) {
                (0, 0) => {
                    each(width, 64, |g| each(64, bits, |k| Ok(part(n, bits, g * (64 / bits) + 64 / bits - 1 - k))))?
                }
                (0, _) => {
                    each(width, 32, |g| each(32, bits, |k| Ok(part(n, bits, g * (32 / bits) + 32 / bits - 1 - k))))?
                }
                (1, 0) => each(width, 16, |g| each(16, 8, |k| Ok(part(n, 8, g * 2 + 1 - k))))?,
                (4, 1) => each(width, bits, |k| Ok(int_un(IntUnOp::Clz, bits, part(n, bits, k))))?,
                (5, 0) => each(width, 8, |k| {
                    let x = part(n, 8, k);
                    Ok(if x.u != 0 { V { v: 0, u: 15 } } else { V::new(x.v.count_ones() as u128, 8) })
                })?,
                (5, _) if size == 0 => not(n, width),
                (5, _) => each(width, 8, |k| Ok(int_un(IntUnOp::Rbit, 8, part(n, 8, k))))?,
                (8, 0) => zero_cmp(ICmpOp::SGt)?,
                (8, _) => zero_cmp(ICmpOp::SGe)?,
                (9, 0) => zero_cmp(ICmpOp::Eq)?,
                (9, _) => zero_cmp(ICmpOp::SLe)?,
                (0xA, 0) => zero_cmp(ICmpOp::SLt)?,
                (0xB, _) => each(width, bits, |k| {
                    let x = part(n, bits, k);
                    Ok(if u == 0 { abs(bits, x) } else { int_un(IntUnOp::Neg, bits, x) })
                })?,
                (0xF, _) if size & 2 != 0 => each(width, fb, |k| {
                    let (x, sign) = (part(n, fb, k), V::new(1 << (fb - 1), fb));
                    Ok(if u == 0 { and(x, not(sign, fb), fb) } else { xor(x, sign, fb) })
                })?,
                (0x1F, 1) if size & 2 != 0 => each(width, fb, |k| {
                    float(fty, [part(n, fb, k), zero(), zero()], |[a, ..]| a.sqrt(), |[a, ..]| a.sqrt())
                })?,
                (0x12, 0) => {
                    // xtn, xtn2
                    let low = each(64, bits, |k| Ok(part(n, 2 * bits, k)))?;
                    if width == 64 {
                        low
                    } else {
                        V { v: d.v & mask(64) | low.v << 64, u: d.u & mask(64) | low.u << 64 }
                    }
                }
                (0x1D, _) if size & 2 == 0 => each(width, fb, |k| {
                    let x = part(n, fb, k);
                    let s = x.sext(fb, 128).v as i128;
                    let r = match (fb, u) {
                        (32, 0) => (s as f32).to_bits() as u128,
                        (32, _) => (x.v as f32).to_bits() as u128,
                        (_, 0) => (s as f64).to_bits() as u128,
                        _ => (x.v as f64).to_bits() as u128,
                    };
                    Ok(if x.u != 0 { V::undef(fb) } else { V::new(r, fb) })
                })?,
                _ => return unknown(w),
            }
        } else if w & 0x9F3E_0C00 == 0x0E30_0800 {
            let lanes = width / bits;
            let op = match (at(w, 12, 5), u) {
                (0x1B, 0) => VecBinOp::Add,
                (0x0A, 0) => VecBinOp::MaxS,
                (0x0A, _) => VecBinOp::MaxU,
                (0x1A, 0) => VecBinOp::MinS,
                (0x1A, _) => VecBinOp::MinU,
                (3, _) => {
                    let wide = |x: V| if u == 0 { x.sext(bits, 2 * bits) } else { x };
                    let sum = (0..lanes).fold(zero(), |s, k| add(s, wide(part(n, bits, k)), 2 * bits));
                    self.set_v(rd as u32, sum);
                    return Ok(());
                }
                _ => return unknown(w),
            };
            let e = elem_of(size);
            (1..lanes).try_fold(part(n, bits, 0), |s, k| lane_bin(op, e, s, part(n, bits, k)))?
        } else if w & 0x9FE0_8400 == 0x0E00_0400 {
            let imm5 = at(w, 16, 5);
            let log = imm5.trailing_zeros();
            if log > 3 {
                return unknown(w);
            }
            let (bits, index) = (8 << log, imm5 >> (log + 1));
            let insert = |x: V| each(128, bits, |k| Ok(if k == index { x } else { part(d, bits, k) }));
            match (u, at(w, 11, 4)) {
                (0, 0) => each(width, bits, |_| Ok(part(n, bits, index)))?,
                (0, 1) => {
                    let x = self.get(rn);
                    each(width, bits, |_| Ok(x))?
                }
                (0, 3) => insert(self.get(rn))?,
                (0, k @ (5 | 7)) => {
                    let x = part(n, bits, index);
                    let to = if width == 128 { 64 } else { 32 };
                    return self.set(rd as u32, if k == 5 { x.sext(bits, to) } else { x }, 64);
                }
                (1, k) => insert(part(n, bits, k >> log))?,
                _ => return unknown(w),
            }
        } else if w & 0x9FF8_0400 == 0x0F00_0400 {
            let (imm, cmode) = (at(w, 16, 3) << 5 | at(w, 5, 5), at(w, 12, 4));
            let every = |bits: u32, x: u128| each(width, bits, |_| Ok(V::new(x, bits)));
            let x = match (cmode, u) {
                (0..=7, _) => every(32, (imm as u128) << (8 * (cmode >> 1)))?,
                (8..=11, _) => every(16, (imm as u128) << (8 * (cmode >> 1 & 1)))?,
                (14, 0) => every(8, imm as u128)?,
                (14, _) => every(64, (0..8).fold(0, |m, k| if imm >> k & 1 != 0 { m | 0xFF << (8 * k) } else { m }))?,
                (15, _) => every(if u == 0 { 32 } else { 64 }, float_imm(imm, if u == 0 { 32 } else { 64 }))?,
                _ => return unknown(w),
            };
            match cmode {
                14 | 15 => x,
                _ if cmode & 1 != 0 && u == 0 => or(d, x, width),
                _ if cmode & 1 != 0 => and(d, not(x, width), width),
                _ if u != 0 => not(x, width),
                _ => x,
            }
        } else if w & 0x9F80_0400 == 0x0F00_0400 {
            let imm = at(w, 16, 7);
            let bits = 8 << (31 - (imm >> 3).leading_zeros());
            let by = |n: u32| V::new(n as u128, 8);
            let right = |x: V| {
                let n = 2 * bits - imm;
                let op = if u == 0 { IntBinOp::AShr } else { IntBinOp::LShr };
                match (n == bits, u) {
                    (true, 0) => int_bin(IntBinOp::AShr, 128, x.sext(bits, 128), by(n)),
                    (true, _) => Ok(zero()),
                    _ if bits < 32 && u == 0 => int_bin(op, 32, x.sext(bits, 32), by(n)),
                    _ => int_bin(op, bits.max(32), x, by(n)),
                }
            };
            match (at(w, 11, 5), u) {
                (0, _) => each(width, bits, |k| right(part(n, bits, k)))?,
                (2, _) => each(width, bits, |k| Ok(add(part(d, bits, k), right(part(n, bits, k))?.cut(bits), bits)))?,
                (10, 0) => each(width, bits, |k| int_bin(IntBinOp::Shl, 64, part(n, bits, k), by(imm - bits)))?,
                (0x14, _) => {
                    let from = if width == 128 { 64 / bits } else { 0 };
                    each(128, 2 * bits, |k| {
                        let x = part(n, bits, from + k);
                        let x = if u == 0 { x.sext(bits, 2 * bits) } else { x };
                        int_bin(IntBinOp::Shl, 64, x, by(imm - bits))
                    })?
                }
                (0x10, 0) => {
                    let low =
                        each(64, bits, |k| int_bin(IntBinOp::LShr, 64, part(n, 2 * bits, k), by(2 * bits - imm)))?;
                    if width == 64 {
                        low
                    } else {
                        V { v: d.v & mask(64) | low.v << 64, u: d.u & mask(64) | low.u << 64 }
                    }
                }
                _ => return unknown(w),
            }
        } else if w & 0xBFE0_8400 == 0x2E00_0000 {
            let from = 8 * at(w, 11, 4);
            let (a, b) = (n.cut(width), m.cut(width));
            let up = |a: u128, b: u128| a >> from | if from == 0 { 0 } else { b << (width - from) };
            V { v: up(a.v, b.v), u: up(a.u, b.u) }.cut(width)
        } else if w & 0xBFE0_8C00 == 0x0E00_0000 {
            let regs = at(w, 13, 2) + 1;
            each(width, 8, |k| {
                let i = part(m, 8, k);
                if i.u != 0 {
                    return Ok(V::undef(8));
                }
                let i = i.v as u32;
                let old = if at(w, 12, 1) != 0 { part(d, 8, k) } else { zero() };
                Ok(if i < 16 * regs { part(self.v[(rn + i / 16) as usize % 32], 8, i % 16) } else { old })
            })?
        } else if w & 0xBF20_8C00 == 0x0E00_0800 {
            let lanes = width / bits;
            let second = at(w, 14, 1);
            let both = |i: u32| if i < lanes { part(n, bits, i) } else { part(m, bits, i - lanes) };
            each(width, bits, |k| {
                Ok(match at(w, 12, 2) {
                    1 => both(2 * k + second),
                    2 => part(if k & 1 == 0 { n } else { m }, bits, (k & !1) + second),
                    3 => part(if k & 1 == 0 { n } else { m }, bits, k / 2 + second * lanes / 2),
                    _ => return unknown(w),
                })
            })?
        } else if w & 0x9F20_0C00 == 0x0E20_0000 && size < 3 {
            let from = if width == 128 { 64 / bits } else { 0 };
            let wide = |x: V| if u == 0 { x.sext(bits, 2 * bits) } else { x };
            let get = |v: V, k: u32| wide(part(v, bits, from + k));
            let op = |op, a, b| int_bin(op, 2 * bits, a, b);
            each(128, 2 * bits, |k| {
                let old = part(d, 2 * bits, k);
                match at(w, 12, 4) {
                    0 => op(IntBinOp::Add, get(n, k), get(m, k)),
                    1 => op(IntBinOp::Add, part(n, 2 * bits, k), get(m, k)),
                    2 => op(IntBinOp::Sub, get(n, k), get(m, k)),
                    3 => op(IntBinOp::Sub, part(n, 2 * bits, k), get(m, k)),
                    8 => op(IntBinOp::Add, old, op(IntBinOp::Mul, get(n, k), get(m, k))?),
                    10 => op(IntBinOp::Sub, old, op(IntBinOp::Mul, get(n, k), get(m, k))?),
                    12 => op(IntBinOp::Mul, get(n, k), get(m, k)),
                    _ => unknown(w),
                }
            })?
        } else {
            return unknown(w);
        };
        self.set_v(rd as u32, r);
        Ok(())
    }
}

/// False for encodings the processor does not have although they look like ones it has.
fn exists(w: u32) -> bool {
    let (wide, q) = (at(w, 31, 1), at(w, 30, 1));
    let (size, op, u) = (at(w, 22, 2), at(w, 11, 5), at(w, 29, 1));
    if w & 0x1F80_0000 == 0x1280_0000 {
        return wide != 0 || at(w, 21, 2) < 2;
    }
    if w & 0x1F00_0000 == 0x1300_0000 {
        return at(w, 22, 1) == wide && (wide != 0 || at(w, 21, 1) == 0 && at(w, 15, 1) == 0);
    }
    if w & 0x1F00_0000 == 0x0A00_0000 {
        return wide != 0 || at(w, 15, 1) == 0;
    }
    if w & 0x1F20_0000 == 0x0B00_0000 {
        return size != 3 && (wide != 0 || at(w, 15, 1) == 0);
    }
    if w & 0x1F20_0000 == 0x0B20_0000 {
        return at(w, 10, 3) < 5;
    }
    // Two registers: there is only a load that extends.
    if w & 0x3E00_0000 == 0x2800_0000 && at(w, 30, 2) == 1 {
        return at(w, 22, 1) != 0 && at(w, 23, 2) != 0;
    }
    if w & 0x9F20_0400 == 0x0E20_0400 {
        let float = op >= 0x18;
        return match op {
            3 => true,
            _ if float => at(w, 22, 1) == 0 || q != 0,
            0x0C..=0x0F | 0x12..=0x15 => size != 3,
            _ => size != 3 || q != 0,
        };
    }
    if w & 0x9F3E_0C00 == 0x0E20_0800 {
        return match at(w, 12, 5) {
            0 => size < 3 - u,
            1 => size == 0,
            4 | 0x12 => size != 3,
            5 => size == 0 || u != 0 && size == 1,
            0xF | 0x1D | 0x1F => at(w, 22, 1) == 0 || q != 0,
            _ => size != 3 || q != 0,
        };
    }
    if w & 0x9F3E_0C00 == 0x0E30_0800 {
        return size < 2 || size == 2 && q != 0;
    }
    if w & 0x9FE0_8400 == 0x0E00_0400 {
        let log = at(w, 16, 5).trailing_zeros();
        return match (u, at(w, 11, 4)) {
            (0, 0 | 1) => log < 3 || q != 0,
            (0, 5) => log < 2 + q,
            (0, 7) => {
                if q != 0 {
                    log == 3
                } else {
                    log < 3
                }
            }
            _ => q != 0,
        };
    }
    if w & 0x9FF8_0400 == 0x0F00_0400 {
        return at(w, 11, 1) == 0 && (at(w, 12, 4) != 15 || u == 0 || q != 0);
    }
    if w & 0x9F80_0400 == 0x0F00_0400 {
        let long = at(w, 22, 1) != 0;
        return if matches!(op, 0x10 | 0x14) { !long } else { !long || q != 0 };
    }
    if w & 0xBFE0_8400 == 0x2E00_0000 {
        return q != 0 || at(w, 14, 1) == 0;
    }
    if w & 0xBF20_8C00 == 0x0E00_0800 {
        return size != 3 || q != 0;
    }
    true
}

/// All ones where the comparison holds.
fn float_mask(op: FCmpOp, bits: u32, a: V, b: V) -> V {
    let of = |v: V| if bits == 64 { f64::from_bits(v.v as u64) } else { f32::from_bits(v.v as u32) as f64 };
    if a.u | b.u != 0 { V::undef(bits) } else { V::new(if fcmp(op, of(a), of(b)) { !0 } else { 0 }, bits) }
}

/// The word a relocation begins at.
fn word_of(r: &NativeReloc) -> Option<u32> {
    match *r {
        NativeReloc::CallFunc { word, .. }
        | NativeReloc::CallExt { word, .. }
        | NativeReloc::FuncAddr { word, .. }
        | NativeReloc::RodataAddr { word, .. }
        | NativeReloc::DataAddr { word, .. }
        | NativeReloc::ExtDataGot { word, .. }
        | NativeReloc::TlsAddr { word, .. }
        | NativeReloc::JumpTable { word, .. }
        | NativeReloc::Arm64TlsLocalExec { word, .. }
        | NativeReloc::Arm64TlsDescGot { word, .. } => Some(word),
        _ => None,
    }
}

#[cfg(all(test, target_arch = "aarch64", target_os = "macos"))]
mod tests {
    use concorde_codegen::ir::NativeUnwind;
    use concorde_codegen::patch::sym_hash;

    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 += 1;
            hash(self.0, 0xC0C0)
        }
        fn below(&mut self, n: u32) -> u32 {
            ((self.next() >> 20) % n as u64) as u32
        }
    }

    /// Registers, flags and memory for one instruction, and back. The memory's middle is what `x10` points to.
    #[repr(C, align(16))]
    #[derive(Clone)]
    struct State {
        x: [u64; 16],
        flags: u64,
        pad: u64,
        v: [u128; 8],
        mem: [u8; 256],
    }

    /// A function that loads a [`State`], runs `w` and stores the state.
    fn stub(w: u32) -> NativeFn {
        let mut words = vec![0xAA00_03EF]; // mov x15, x0
        let pairs = |words: &mut Vec<u32>, x: u32, q: u32| {
            words.extend((1..6).map(|k| x | ((2 * k) << 15) | ((2 * k + 1) << 10) | (15 << 5) | (2 * k)));
            words.extend((0..4).map(|k| q | ((9 + 2 * k) << 15) | ((2 * k + 1) << 10) | (15 << 5) | (2 * k)));
        };
        words.extend([0xF940_0000 | 16 << 10 | 15 << 5 | 16, 0xD51B_4210]); // ldr x16; msr nzcv, x16
        pairs(&mut words, 0xA940_0000, 0xAD40_0000);
        words.extend([w, 0xD53B_4210, 0xF900_0000 | 16 << 10 | 15 << 5 | 16]); // mrs x16, nzcv; str x16
        pairs(&mut words, 0xA900_0000, 0xAD00_0000);
        words.push(0xD65F_03C0);
        NativeFn { words, ..NativeFn::default() }
    }

    /// Every kind of instruction: the fixed bits, the bits to choose, and which register fields there are (d, n, m, a).
    #[rustfmt::skip]
    const KINDS: [(u32, u32, &str); 45] = [
        (0x1100_0000, 0xE07F_FC00, "dn"),
        (0x1200_0000, 0xE07F_FC00, "dn"),
        (0x1280_0000, 0xE07F_FFE0, "d"),
        (0x1300_0000, 0xE07F_FC00, "dn"),
        (0x1380_0000, 0x8040_FC00, "dnm"),
        (0x0A00_0000, 0xE0E0_FC00, "dnm"),
        (0x0B00_0000, 0xE0C0_FC00, "dnm"),
        (0x0B20_0000, 0xE000_FC00, "dnm"),
        (0x1A00_0000, 0xE000_0000, "dnm"),
        (0x3A40_0000, 0xC01F_F80F, "n"),
        (0x3A40_0000, 0xC000_F00F, "nm"),
        (0x1A80_0000, 0xC000_F400, "dnm"),
        (0x1B00_0000, 0x80E0_8000, "dnma"),
        (0x1AC0_0000, 0x8000_3C00, "dnm"),
        (0x5AC0_0000, 0x8000_1C00, "dn"),
        (0x1E20_4000, 0x00DF_8000, "dn"),
        (0x1E20_2000, 0x00C0_0010, "nm"),
        (0x1E20_2008, 0x00C0_0010, "n"),
        (0x1E20_1000, 0x00DF_E000, "d"),
        (0x1E20_0800, 0x00C0_F000, "dnm"),
        (0x1E20_0C00, 0x00C0_F000, "dnm"),
        (0x1F00_0000, 0x00E0_8000, "dnma"),
        (0x1E20_0000, 0x80DF_0000, "dn"),
        (0x0E20_0400, 0x60C0_F800, "dnm"),
        (0x0E20_0400, 0x60C0_F800, "dnm"),
        (0x0E20_0800, 0x60C1_F000, "dn"),
        (0x0E20_0800, 0x60C1_F000, "dn"),
        (0x0E30_0800, 0x60C1_F000, "dn"),
        (0x0E00_0400, 0x601F_7800, "dn"),
        (0x0F00_0400, 0x6007_F3E0, "d"),
        (0x0F00_0400, 0x607F_F800, "dn"),
        (0x2E00_0000, 0x4000_7800, "dnm"),
        (0x0E00_0000, 0x4000_3000, "dtm"),
        (0x0E00_0800, 0x40C0_7000, "dnm"),
        (0x0E20_0000, 0x60C0_F000, "dnm"),
        (0x5E00_0400, 0x001F_0000, "dn"),
        (0x5EF1_B800, 0, "dn"),
        (0x7E30_D800, 0x0040_0000, "dn"),
        // Memory at x10, with x11 as an index.
        (0x3900_0140, 0xC4C0_0C00, "d"),
        (0x3800_0140, 0xC4C1_FC00, "d"),
        (0x382B_0940, 0xC4C0_F000, "d"),
        (0x2800_0140, 0xC5C1_8000, "da"),
        (0x3820_0140, 0xC0C0_F000, "dm"),
        (0x08A0_7D40, 0xC040_8000, "dm"),
        (0x089F_FD40, 0xC040_0000, "d"),
    ];

    fn word(r: &mut Rng) -> u32 {
        let (fixed, free, regs) = KINDS[r.below(KINDS.len() as u32) as usize];
        let mut w = fixed | r.next() as u32 & free;
        for c in regs.chars() {
            w |= match c {
                'd' => 2 + r.below(6),
                'n' => (2 + r.below(6)) << 5,
                't' => (2 + r.below(3)) << 5,
                'm' => (2 + r.below(6)) << 16,
                _ => (2 + r.below(6)) << 10,
            };
        }
        w
    }

    fn value(r: &mut Rng) -> u64 {
        match r.below(8) {
            0 | 1 => number(r.next()),
            2 => FLOATS[r.below(16) as usize].to_bits(),
            3 => {
                let mut f = || (FLOATS[r.below(16) as usize] as f32).to_bits() as u64;
                f() | f() << 32
            }
            4 => r.next() & 0xFF,
            5 => u64::from(r.next() as u32),
            6 => 0x0101_0101_0101_0101 * (r.next() & 0xFF),
            _ => r.next(),
        }
    }

    /// Which bits are not defined: mostly none.
    fn holes(r: &mut Rng) -> u64 {
        match r.below(10) {
            0 => !0,
            1 => !0xFF,
            2 => !0xFFFF_FFFF,
            3 => r.next() & r.next() & r.next(),
            _ => 0,
        }
    }

    /// Equal where `v` is defined; or NaNs, of which this file knows only one.
    fn agree(v: V, got: u128) -> bool {
        let lanes = |bits: u32, nan: &dyn Fn(u128) -> bool| {
            (0..128 / bits).all(|k| {
                let (w, g) = (part(v, bits, k), part(V::new(got, 128), bits, k));
                (w.v ^ g.v) & !w.u == 0 || w.u == 0 && nan(w.v) && nan(g.v)
            })
        };
        lanes(32, &|x| f32::from_bits(x as u32).is_nan()) || lanes(64, &|x| f64::from_bits(x as u64).is_nan())
    }

    /// This file against the processor: the defined bits are the same, whatever the processor finds in the others.
    #[test]
    fn instructions_do_what_the_processor_does() {
        let mut r = Rng(1);
        let words: Vec<u32> =
            std::collections::BTreeSet::from_iter((0..6000).map(|_| word(&mut r))).into_iter().collect();
        let f = SsaFn::new(0, "f".into());
        let (world, none) = (World::default(), Promises::none());
        let mut cases = vec![];
        for (k, &w) in words.iter().enumerate() {
            let code = NativeFn { words: vec![w], ..NativeFn::default() };
            for _ in 0..40 {
                let mut m = Machine::new(&world, 0, Given::Seed(0), &[], 1000);
                let bytes: Vec<u8> = (0..256).map(|k| (r.next() >> (k % 8)) as u8).collect();
                let undef: Vec<u8> = (0..256).map(|_| if r.below(12) == 0 { r.next() as u8 } else { 0 }).collect();
                m.frames.push(Frame { at: vec![0], size: vec![256], bytes, undef });
                let low = STACK + SLOT_AT;
                let v64 = |r: &mut Rng| {
                    let (v, u) = (value(r), holes(r));
                    V { v: v as u128, u: u as u128 }
                };
                let mut cpu = Cpu {
                    code: &code,
                    x: [V::undef(64); 31],
                    sp: V::new(low as u128, 64),
                    v: [V::undef(128); 32],
                    flags: V::new(r.below(16) as u128, 4),
                    stack: (low, low + 256, low + 256),
                    wrote: (0, 0),
                    promises: &none,
                };
                if r.below(8) == 0 {
                    cpu.flags.u = r.below(16) as u128;
                }
                for x in &mut cpu.x[2..10] {
                    *x = v64(&mut r);
                }
                cpu.x[10] = V::new((low + 128) as u128, 64);
                cpu.x[11] = V::new(r.below(3) as u128, 64);
                for v in &mut cpu.v[..8] {
                    let (lo, hi) = (v64(&mut r), v64(&mut r));
                    *v = V { v: lo.v | hi.v << 64, u: lo.u | hi.u << 64 };
                }
                let mut fill = |v: V| v.v ^ (r.next() as u128 | (r.next() as u128) << 64) & v.u;
                let mut s = State { x: [0; 16], flags: 0, pad: 0, v: [0; 8], mem: [0; 256] };
                for k in 2..12 {
                    s.x[k] = fill(cpu.x[k]) as u64;
                }
                s.flags = (fill(cpu.flags) as u64) << 28;
                for k in 0..8 {
                    s.v[k] = fill(cpu.v[k]);
                }
                for k in 0..256 {
                    s.mem[k] = fill(V { v: m.frames[0].bytes[k] as u128, u: m.frames[0].undef[k] as u128 }) as u8;
                }
                if matches!(cpu.step(&mut m, &f, 0, w), Ok(Next::Go)) {
                    let frame = m.frames.pop().unwrap();
                    cases.push((k, s, (cpu.x, cpu.flags, cpu.v), frame));
                }
            }
        }
        let known: std::collections::BTreeSet<usize> = cases.iter().map(|c| c.0).collect();
        assert!(known.len() > 2500, "only {} of {} words are known", known.len(), words.len());
        let names: Vec<String> = known.iter().map(|k| format!("_w{k}")).collect();
        let fns = names.iter().zip(&known).map(|(n, &k)| (n.as_str(), stub(words[k]))).collect();
        let mut jit = crate::emit_a64::tests::load_native_jit(fns);
        let mut wrong = vec![];
        for (k, before, (x, flags, v), frame) in &cases {
            let mut s = before.clone();
            let base = s.mem.as_ptr() as u64 + 128;
            // (If the processor does not know the instruction, the last line says which.)
            eprintln!("{:#010x}", words[*k]);
            s.x[10] = base;
            jit.call_i64(sym_hash(&format!("_w{k}")), &raw mut s as i64, 0).unwrap();
            s.x[10] = s.x[10].wrapping_sub(base).wrapping_add(STACK + SLOT_AT + 128);
            let mut why = vec![];
            for (r, &x) in x.iter().enumerate().take(12).skip(2) {
                if !agree(x, s.x[r] as u128) {
                    why.push(format!("x{r} is {:#x}, not {x:x?} (was {:#x})", s.x[r], before.x[r]));
                }
            }
            if !agree(*flags, (s.flags >> 28) as u128) {
                why.push(format!("flags are {:04b}, not {flags:x?}", s.flags >> 28));
            }
            for (r, &v) in v.iter().enumerate().take(8) {
                if !agree(v, s.v[r]) {
                    why.push(format!("v{r} is {:#x}, not {v:x?} (was {:#x})", s.v[r], before.v[r]));
                }
            }
            for at in 0..256 {
                if (s.mem[at] ^ frame.bytes[at]) & !frame.undef[at] != 0 {
                    why.push(format!("byte {at} is {:#x}, not {:#x}", s.mem[at], frame.bytes[at]));
                }
            }
            if !why.is_empty() && !wrong.iter().any(|(w, _)| *w == words[*k]) {
                wrong.push((words[*k], why.join(", ")));
            }
        }
        let some: Vec<String> = wrong.iter().take(25).map(|(w, why)| format!("{w:#010x}: {why}")).collect();
        assert!(wrong.is_empty(), "{} of {} words differ:\n{}", wrong.len(), known.len(), some.join("\n"));
    }

    /// `f(x, y) = x + g(y)` and the code the backend makes for it.
    fn adds_a_result() -> (World, SsaFn, NativeFn) {
        use crate::ir::CallInfo;
        let mut f = SsaFn::new(0, "f".into());
        f.new_block();
        let [x, y, r, sum] = [Ty::I64; 4].map(|t| f.new_val(t));
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)];
        f.blocks[0].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, y)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: r },
        ];
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        let code = crate::emit_a64::compile_fn(&f).unwrap();
        (World { fns: vec![None, None], ..World::default() }, f, code)
    }

    #[test]
    fn wrong_words_are_seen() {
        let (w, f, code) = adds_a_result();
        let differ = |code: &NativeFn| code_differs(&w, &f, code, &Promises::none(), 0..24, &mut Ran::default());
        assert_eq!(differ(&code), None);
        // Each instruction does something: without it, what the caller or the outside sees changes. (Except the call,
        // which has a relocation, and `mov x29, sp`: only the unwinder reads it, and nothing here unwinds.)
        for k in 0..code.words.len() {
            let mut less = code.clone();
            if less.words[k] == 0x9100_03FD || less.words[k] >> 26 == 0x25 {
                continue;
            }
            less.words[k] = 0xD503_201F; // nop
            assert!(differ(&less).is_some(), "without word {k} ({:#010x}) of {:x?}", code.words[k], code.words);
        }
    }

    #[test]
    fn callers_count_on_what_callees_promise() {
        let (w, f, _) = adds_a_result();
        // `x` waits in x9 for the end of the call.
        #[rustfmt::skip]
        let words = vec![
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0x9100_03FD, // mov x29, sp
            0xAA00_03E9, // mov x9, x0
            0xAA01_03E0, // mov x0, x1
            0x9400_0000, // bl g
            0x8B00_0120, // add x0, x9, x0
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            0xD65F_03C0, // ret
        ];
        let code = NativeFn {
            words,
            relocs: vec![NativeReloc::CallFunc { word: 4, func: 1, is_tail: false }],
            unwind: NativeUnwind { has_fp_lr: true, ..NativeUnwind::default() },
            ..NativeFn::default()
        };
        let differ = |of: Kept, own: Kept| {
            code_differs(&w, &f, &code, &Promises { of: &|_| of, own }, 0..24, &mut Ran::default())
        };
        let (none, x9) = (Kept::default(), Kept { gpr: 1 << 9, ..Kept::default() });
        assert!(differ(none, none).is_some(), "g may overwrite x9");
        assert_eq!(differ(x9, none), None);
        assert!(differ(x9, x9).is_some_and(|e| e.contains("overwrites x9")), "f does overwrite it");
        let small = Kept { results: [32, 64, 64, 64, 64, 64, 64, 64], ..Kept::default() };
        assert!(differ(x9, small).is_some_and(|e| e.contains("whose bits from 32 up")), "x + g(y) has 64 bits");
    }
}
