//! Superoptimizer micro-IR, Apple Silicon cost model, ARM64 `OP_RAW_A64` encoder, and canonical DAG window extractor
//! over `concorde-codegen::ir::ModuleBuf`.

use concorde_codegen::ir::{ModuleBuf, Op};
use concorde_codegen::opcodes::*;

/// Maximum live scalar inputs in an extracted superopt window.
pub const MAX_INPUTS: usize = 4;
/// Maximum instructions in a candidate program evaluated on CPU/GPU.
pub const MAX_CAND_INSTS: usize = 8;
/// Maximum instructions in an extracted specification window.
pub const MAX_WINDOW_INSTS: usize = 12;

/// Scalar integer bit-width supported by the superoptimizer and SAT prover.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Width {
    W8 = 8,
    W16 = 16,
    W32 = 32,
    W64 = 64,
}

impl Width {
    #[inline]
    pub const fn bits(self) -> u32 {
        self as u32
    }

    #[inline]
    pub const fn mask(self) -> u64 {
        match self {
            Width::W8 => 0xFF,
            Width::W16 => 0xFFFF,
            Width::W32 => 0xFFFF_FFFF,
            Width::W64 => u64::MAX,
        }
    }

    #[inline]
    pub const fn sign_bit(self) -> u64 {
        1u64 << (self.bits() - 1)
    }

    #[inline]
    pub const fn shift_mask(self) -> u32 {
        self.bits() - 1
    }

    #[inline]
    pub const fn from_ir_ty(ty: u8) -> Option<Self> {
        match ty {
            TY_I8 => Some(Width::W8),
            TY_I16 => Some(Width::W16),
            TY_I32 => Some(Width::W32),
            TY_I64 => Some(Width::W64),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_ir_ty(self) -> u8 {
        match self {
            Width::W8 => TY_I8,
            Width::W16 => TY_I16,
            Width::W32 => TY_I32,
            Width::W64 => TY_I64,
        }
    }

    #[inline]
    pub const fn elem_bytes(self) -> u32 {
        self.bits() / 8
    }

    #[inline]
    pub const fn trunc(self, v: u64) -> u64 {
        v & self.mask()
    }

    #[inline]
    pub const fn sext_i64(self, v: u64) -> i64 {
        let shift = 64 - self.bits();
        ((v << shift) as i64) >> shift
    }
}

/// Opcode constants shared identically between CPU evaluator, Metal GPU shader, and bit-blasted SAT prover.
pub mod op {
    pub const NOP: u8 = 0;
    pub const CONST: u8 = 1;
    pub const COPY: u8 = 2;

    // Binary reg-reg
    pub const ADD: u8 = 3;
    pub const SUB: u8 = 4;
    pub const MUL: u8 = 5;
    pub const AND: u8 = 6;
    pub const OR: u8 = 7;
    pub const XOR: u8 = 8;
    pub const BIC: u8 = 9; // a & !b
    pub const ORN: u8 = 10; // a | !b
    pub const EON: u8 = 11; // a ^ !b
    pub const LSL: u8 = 12;
    pub const LSR: u8 = 13;
    pub const ASR: u8 = 14;
    pub const ROR: u8 = 15;

    // Unary reg
    pub const NEG: u8 = 16;
    pub const MVN: u8 = 17;
    pub const CLZ: u8 = 18;
    pub const RBIT: u8 = 19;
    pub const REV: u8 = 20;

    // Ternary multiply-accumulate
    pub const MADD: u8 = 21; // c + a * b
    pub const MSUB: u8 = 22; // c - a * b

    // Comparisons (produce 0 or 1)
    pub const CMP_EQ: u8 = 23;
    pub const CMP_NE: u8 = 24;
    pub const CMP_SLT: u8 = 25;
    pub const CMP_ULT: u8 = 26;
    pub const CMP_SLE: u8 = 27;
    pub const CMP_ULE: u8 = 28;

    // Conditional select / inc / inv / neg (condition is `a != 0`)
    pub const CSEL: u8 = 29; // a != 0 ? b : c
    pub const CSINC: u8 = 30; // a != 0 ? b : c + 1
    pub const CSINV: u8 = 31; // a != 0 ? b : !c
    pub const CSNEG: u8 = 32; // a != 0 ? b : -c

    // Immediate & bitfield ops
    pub const ADD_IMM: u8 = 33;
    pub const SUB_IMM: u8 = 34;
    pub const AND_IMM: u8 = 35;
    pub const OR_IMM: u8 = 36;
    pub const XOR_IMM: u8 = 37;
    pub const LSL_IMM: u8 = 38;
    pub const LSR_IMM: u8 = 39;
    pub const ASR_IMM: u8 = 40;
    pub const ROR_IMM: u8 = 41;
    pub const UBFX: u8 = 42; // (a >> b) & ((1 << c) - 1), b=lsb, c=width
    pub const SBFX: u8 = 43; // sext((a >> b) & ((1 << c) - 1), c)

    // Compare-against-zero (maps directly to 1-word `cmp a, #0`)
    pub const CMP_SGE0: u8 = 44; // signed(a) >= 0 ? 1 : 0
    pub const CMP_EQ0: u8 = 45; // a == 0 ? 1 : 0

    // Constant pool load (used internally for 64-bit constants on GPU)
    pub const CONST_POOL: u8 = 46;

    // ARM64 1-cycle shifted-register ALU ops (`c` = shift amount `1..width-1`, NOT a register!)
    pub const ADD_LSL: u8 = 47; // a + (b << c)
    pub const ADD_LSR: u8 = 48; // a + (b >> c)
    pub const SUB_LSL: u8 = 49; // a - (b << c)
    pub const SUB_LSR: u8 = 50; // a - (b >> c)
    pub const AND_LSL: u8 = 51; // a & (b << c)
    pub const AND_LSR: u8 = 52; // a & (b >> c)
    pub const OR_LSL: u8 = 53;  // a | (b << c)
    pub const OR_LSR: u8 = 54;  // a | (b >> c)
    pub const XOR_LSL: u8 = 55; // a ^ (b << c)
    pub const XOR_LSR: u8 = 56; // a ^ (b >> c)
}

/// One SSA micro-instruction. Register indices `0..n_inputs` are live inputs; instruction `i` writes register
/// `n_inputs + i`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Inst {
    pub op: u8,
    pub a: u8,
    pub b: u8,
    pub c: u8,
    pub imm: u64,
}

impl Inst {
    #[inline]
    pub const fn unary(op: u8, a: u8) -> Self {
        Self { op, a, b: 0, c: 0, imm: 0 }
    }

    #[inline]
    pub const fn binary(op: u8, a: u8, b: u8) -> Self {
        Self { op, a, b, c: 0, imm: 0 }
    }

    #[inline]
    pub const fn ternary(op: u8, a: u8, b: u8, c: u8) -> Self {
        Self { op, a, b, c, imm: 0 }
    }

    #[inline]
    pub const fn reg_imm(op: u8, a: u8, imm: u64) -> Self {
        Self { op, a, b: 0, c: 0, imm }
    }

    #[inline]
    pub const fn konst(imm: u64) -> Self {
        Self { op: op::CONST, a: 0, b: 0, c: 0, imm }
    }

    #[inline]
    pub const fn bitfield(op: u8, a: u8, lsb: u8, width: u8) -> Self {
        Self { op, a, b: lsb, c: width, imm: 0 }
    }

    #[inline]
    pub const fn shifted_alu(op: u8, a: u8, b: u8, shift: u8) -> Self {
        Self { op, a, b, c: shift, imm: 0 }
    }

    /// Returns register operands actually read by this instruction.
    pub fn uses(&self) -> [Option<u8>; 3] {
        match self.op {
            op::NOP | op::CONST | op::CONST_POOL => [None, None, None],
            op::COPY
            | op::NEG
            | op::MVN
            | op::CLZ
            | op::RBIT
            | op::REV
            | op::ADD_IMM
            | op::SUB_IMM
            | op::AND_IMM
            | op::OR_IMM
            | op::XOR_IMM
            | op::LSL_IMM
            | op::LSR_IMM
            | op::ASR_IMM
            | op::ROR_IMM
            | op::UBFX
            | op::SBFX
            | op::CMP_SGE0
            | op::CMP_EQ0 => [Some(self.a), None, None],
            op::ADD
            | op::SUB
            | op::MUL
            | op::AND
            | op::OR
            | op::XOR
            | op::BIC
            | op::ORN
            | op::EON
            | op::LSL
            | op::LSR
            | op::ASR
            | op::ROR
            | op::CMP_EQ
            | op::CMP_NE
            | op::CMP_SLT
            | op::CMP_ULT
            | op::CMP_SLE
            | op::CMP_ULE
            | op::ADD_LSL
            | op::ADD_LSR
            | op::SUB_LSL
            | op::SUB_LSR
            | op::AND_LSL
            | op::AND_LSR
            | op::OR_LSL
            | op::OR_LSR
            | op::XOR_LSL
            | op::XOR_LSR => [Some(self.a), Some(self.b), None],
            op::MADD | op::MSUB | op::CSEL | op::CSINC | op::CSINV | op::CSNEG => {
                [Some(self.a), Some(self.b), Some(self.c)]
            }
            _ => [None, None, None],
        }
    }
}

/// Straight-line SSA scalar program (`n_inputs` inputs, `insts` body, output register `out_reg`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Program {
    pub width: Width,
    pub n_inputs: u8,
    pub insts: Vec<Inst>,
    pub out_reg: u8,
}

/// Specification extracted from an IR window (or constructed directly in tests).
pub type Spec = Program;

/// Deterministic 64-bit structural fingerprint of a `Program`/`Spec` (for deterministic per-DAG seeding).
pub fn spec_fingerprint(spec: &Spec) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    };
    mix(spec.width.bits() as u64);
    mix(spec.n_inputs as u64);
    mix(spec.out_reg as u64);
    mix(spec.insts.len() as u64);
    for inst in &spec.insts {
        let w0 = (inst.op as u64)
            | ((inst.a as u64) << 8)
            | ((inst.b as u64) << 16)
            | ((inst.c as u64) << 24);
        mix(w0);
        mix(inst.imm);
    }
    h
}

/// Apple Silicon latency & code-size cost pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cost {
    /// Approximate Apple Silicon execution latency (cycles).
    pub latency: u32,
    /// Approximate ARM64 instruction word count.
    pub words: u32,
}

impl Cost {
    #[inline]
    pub const fn key(self, prefer_size: bool) -> (u32, u32) {
        if prefer_size { (self.words, self.latency) } else { (self.latency, self.words) }
    }

    #[inline]
    pub const fn is_better_than(self, other: Self, prefer_size: bool) -> bool {
        let a = self.key(prefer_size);
        let b = other.key(prefer_size);
        a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
    }
}

/// Number of ARM64 instruction words to materialize constant `v` at bit-width `w`.
#[inline]
pub fn const_a64_words(v: u64, w: Width) -> u32 {
    let v = w.trunc(v);
    if v == 0 || v == w.mask() {
        return 1;
    }
    let chunks = if w == Width::W64 { 4 } else { 2 };
    let mut nz = 0u32;
    let mut nf = 0u32;
    for i in 0..chunks {
        let part = (v >> (i * 16)) & 0xFFFF;
        if part != 0 {
            nz += 1;
        }
        if part != 0xFFFF {
            nf += 1;
        }
    }
    nz.min(nf).max(1)
}

/// Cost of one micro-instruction on Apple Silicon (M1-M4).
#[inline]
pub fn inst_cost(inst: &Inst, w: Width) -> Cost {
    match inst.op {
        op::NOP | op::COPY => Cost { latency: 0, words: 0 },
        op::CONST => Cost { latency: 1, words: const_a64_words(inst.imm, w) },
        op::MUL | op::MADD | op::MSUB => Cost { latency: 3, words: 1 },
        op::ADD_IMM | op::SUB_IMM => {
            let imm = w.trunc(inst.imm);
            let words = if imm < 4096 || (imm & 0xFFF == 0 && (imm >> 12) < 4096) { 1 } else { 1 + const_a64_words(imm, w) };
            Cost { latency: if words == 1 { 1 } else { 2 }, words }
        }
        op::AND_IMM | op::OR_IMM | op::XOR_IMM => {
            let imm = w.trunc(inst.imm);
            let words = if encode_a64_logical_imm(imm, w == Width::W64).is_some() { 1 } else { 1 + const_a64_words(imm, w) };
            Cost { latency: if words == 1 { 1 } else { 2 }, words }
        }
        _ => Cost { latency: 1, words: 1 },
    }
}

/// Computes total `(latency, words)` cost of a `Program`.
/// Uses summed cycle cost (which naturally penalizes extra instructions even off the critical path) combined with
/// ARM64 word count.
pub fn program_cost(p: &Program) -> Cost {
    let mut total = Cost::default();
    for inst in &p.insts {
        let c = inst_cost(inst, p.width);
        total.latency += c.latency;
        total.words += c.words;
    }
    total
}

/// Evaluates one instruction given current register file `regs` and scalar `width`.
#[inline]
pub fn eval_inst(inst: &Inst, regs: &[u64], w: Width) -> u64 {
    let m = w.mask();
    let bits = w.bits();
    let sm = w.shift_mask();
    let ra = regs.get(inst.a as usize).copied().unwrap_or(0) & m;
    let rb = regs.get(inst.b as usize).copied().unwrap_or(0) & m;
    let rc = regs.get(inst.c as usize).copied().unwrap_or(0) & m;
    let imm = inst.imm & m;
    let res = match inst.op {
        op::NOP => 0,
        op::CONST => imm,
        op::COPY => ra,
        op::ADD => ra.wrapping_add(rb),
        op::SUB => ra.wrapping_sub(rb),
        op::MUL => ra.wrapping_mul(rb),
        op::AND => ra & rb,
        op::OR => ra | rb,
        op::XOR => ra ^ rb,
        op::BIC => ra & !rb,
        op::ORN => ra | !rb,
        op::EON => ra ^ !rb,
        op::LSL => ra.wrapping_shl((rb as u32) & sm),
        op::LSR => ra.wrapping_shr((rb as u32) & sm),
        op::ASR => (w.sext_i64(ra).wrapping_shr((rb as u32) & sm)) as u64,
        op::ROR => {
            let s = (rb as u32) & sm;
            if s == 0 { ra } else { (ra >> s) | (ra << (bits - s)) }
        }
        op::NEG => 0u64.wrapping_sub(ra),
        op::MVN => !ra,
        op::CLZ => {
            if ra == 0 {
                bits as u64
            } else {
                (ra.leading_zeros() - (64 - bits)) as u64
            }
        }
        op::RBIT => ra.reverse_bits() >> (64 - bits),
        op::REV => match w {
            Width::W8 => ra,
            Width::W16 => (ra as u16).swap_bytes() as u64,
            Width::W32 => (ra as u32).swap_bytes() as u64,
            Width::W64 => ra.swap_bytes(),
        },
        op::MADD => rc.wrapping_add(ra.wrapping_mul(rb)),
        op::MSUB => rc.wrapping_sub(ra.wrapping_mul(rb)),
        op::CMP_EQ => u64::from(ra == rb),
        op::CMP_NE => u64::from(ra != rb),
        op::CMP_SLT => u64::from(w.sext_i64(ra) < w.sext_i64(rb)),
        op::CMP_ULT => u64::from(ra < rb),
        op::CMP_SLE => u64::from(w.sext_i64(ra) <= w.sext_i64(rb)),
        op::CMP_ULE => u64::from(ra <= rb),
        op::CSEL => if ra != 0 { rb } else { rc },
        op::CSINC => if ra != 0 { rb } else { rc.wrapping_add(1) },
        op::CSINV => if ra != 0 { rb } else { !rc },
        op::CSNEG => if ra != 0 { rb } else { 0u64.wrapping_sub(rc) },
        op::ADD_IMM => ra.wrapping_add(imm),
        op::SUB_IMM => ra.wrapping_sub(imm),
        op::AND_IMM => ra & imm,
        op::OR_IMM => ra | imm,
        op::XOR_IMM => ra ^ imm,
        op::LSL_IMM => ra.wrapping_shl((inst.imm as u32) & sm),
        op::LSR_IMM => ra.wrapping_shr((inst.imm as u32) & sm),
        op::ASR_IMM => (w.sext_i64(ra).wrapping_shr((inst.imm as u32) & sm)) as u64,
        op::ROR_IMM => {
            let s = (inst.imm as u32) & sm;
            if s == 0 { ra } else { (ra >> s) | (ra << (bits - s)) }
        }
        op::UBFX => {
            let lsb = (inst.b as u32).min(bits - 1);
            let fw = (inst.c as u32).clamp(1, bits - lsb);
            let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
            (ra >> lsb) & fmask
        }
        op::SBFX => {
            let lsb = (inst.b as u32).min(bits - 1);
            let fw = (inst.c as u32).clamp(1, bits - lsb);
            let extracted = ra >> lsb;
            let shift = 64 - fw;
            (((extracted << shift) as i64) >> shift) as u64
        }
        op::CMP_SGE0 => u64::from(w.sext_i64(ra) >= 0),
        op::CMP_EQ0 => u64::from(ra == 0),
        op::ADD_LSL => ra.wrapping_add(rb.wrapping_shl((inst.c as u32) & sm)),
        op::ADD_LSR => ra.wrapping_add(rb.wrapping_shr((inst.c as u32) & sm)),
        op::SUB_LSL => ra.wrapping_sub(rb.wrapping_shl((inst.c as u32) & sm)),
        op::SUB_LSR => ra.wrapping_sub(rb.wrapping_shr((inst.c as u32) & sm)),
        op::AND_LSL => ra & rb.wrapping_shl((inst.c as u32) & sm),
        op::AND_LSR => ra & rb.wrapping_shr((inst.c as u32) & sm),
        op::OR_LSL => ra | rb.wrapping_shl((inst.c as u32) & sm),
        op::OR_LSR => ra | rb.wrapping_shr((inst.c as u32) & sm),
        op::XOR_LSL => ra ^ rb.wrapping_shl((inst.c as u32) & sm),
        op::XOR_LSR => ra ^ rb.wrapping_shr((inst.c as u32) & sm),
        _ => 0,
    };
    res & m
}

/// Evaluates `prog` on input vector `inputs[0..prog.n_inputs]`.
#[inline]
pub fn eval_program(prog: &Program, inputs: &[u64; MAX_INPUTS]) -> u64 {
    let mut regs = [0u64; MAX_INPUTS + MAX_WINDOW_INSTS];
    let m = prog.width.mask();
    let n_in = prog.n_inputs as usize;
    for i in 0..n_in.min(MAX_INPUTS) {
        regs[i] = inputs[i] & m;
    }
    for (idx, inst) in prog.insts.iter().enumerate() {
        let dst = n_in + idx;
        if dst < regs.len() {
            regs[dst] = eval_inst(inst, &regs[..dst], prog.width);
        }
    }
    regs.get(prog.out_reg as usize).copied().unwrap_or(0) & m
}

/// Eliminates dead instructions and copy chains from `prog`, compacting register numbers cleanly.
pub fn dead_code_eliminate(prog: &Program) -> Program {
    let n_in = prog.n_inputs as usize;
    let n_inst = prog.insts.len();
    if n_inst == 0 || (prog.out_reg as usize) < n_in {
        return Program { width: prog.width, n_inputs: prog.n_inputs, insts: Vec::new(), out_reg: prog.out_reg };
    }
    // Resolve pure COPY chains.
    let mut alias = vec![0u8; n_in + n_inst];
    for (i, slot) in alias.iter_mut().enumerate().take(n_in) {
        *slot = i as u8;
    }
    for (idx, inst) in prog.insts.iter().enumerate() {
        let reg = n_in + idx;
        alias[reg] = if inst.op == op::COPY && (inst.a as usize) < reg { alias[inst.a as usize] } else { reg as u8 };
    }
    let root = alias[prog.out_reg as usize];
    if (root as usize) < n_in {
        return Program { width: prog.width, n_inputs: prog.n_inputs, insts: Vec::new(), out_reg: root };
    }

    let mut live = vec![false; n_inst];
    let mut stack = vec![root as usize - n_in];
    while let Some(i) = stack.pop() {
        if i >= n_inst || live[i] {
            continue;
        }
        live[i] = true;
        for u in prog.insts[i].uses().into_iter().flatten() {
            let r = alias[u as usize] as usize;
            if r >= n_in {
                stack.push(r - n_in);
            }
        }
    }

    let mut remap = vec![0u8; n_in + n_inst];
    for (i, slot) in remap.iter_mut().enumerate().take(n_in) {
        *slot = i as u8;
    }
    let mut new_insts = Vec::with_capacity(n_inst);
    for (i, &inst) in prog.insts.iter().enumerate() {
        if !live[i] {
            continue;
        }
        let mut ni = inst;
        let uses = inst.uses();
        if uses[0].is_some() {
            ni.a = remap[alias[inst.a as usize] as usize];
        }
        if uses[1].is_some() {
            ni.b = remap[alias[inst.b as usize] as usize];
        }
        if uses[2].is_some() {
            ni.c = remap[alias[inst.c as usize] as usize];
        }
        let new_reg = (n_in + new_insts.len()) as u8;
        remap[n_in + i] = new_reg;
        new_insts.push(ni);
    }
    let new_out = remap[root as usize];
    Program { width: prog.width, n_inputs: prog.n_inputs, insts: new_insts, out_reg: new_out }
}

// =================================================================================================
// ARM64 logical bitmask immediate encoder + `OP_RAW_A64` machine-code emitter
// =================================================================================================

/// Encodes an ARM64 bitmask immediate (`N:immr:imms` packed into 13 bits `(N<<12)|(immr<<6)|imms`),
/// returning `None` if `val` cannot be represented as a single ARM64 logical immediate.
pub fn encode_a64_logical_imm(val: u64, is64: bool) -> Option<u32> {
    let w = if is64 { 64u32 } else { 32u32 };
    let v = if is64 { val } else { val & 0xFFFF_FFFF };
    if v == 0 || (is64 && v == u64::MAX) || (!is64 && v == 0xFFFF_FFFF) {
        return None;
    }
    // Find smallest repeating element size `size` in {2, 4, 8, 16, 32, 64}.
    let mut size = w;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        let lo = v & mask;
        let hi = (v >> half) & mask;
        if lo == hi {
            size = half;
        } else {
            break;
        }
    }
    let mask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    let elem = v & mask;
    // Verify periodicity across the whole width `w`.
    let mut check = 0u64;
    let mut shift = 0u32;
    while shift < w {
        check |= elem << shift;
        shift += size;
    }
    if check != v {
        return None;
    }
    // Check that `elem` is a single contiguous run of 1s (possibly wrapped around `size`).
    let ones = elem.count_ones();
    if ones == 0 || ones == size {
        return None;
    }
    let mut r = 0u32;
    let mut found = false;
    let run = (1u64 << ones) - 1;
    for rot in 0..size {
        let rotated = if rot == 0 {
            run
        } else {
            ((run >> rot) | (run << (size - rot))) & mask
        };
        if rotated == elem {
            r = rot;
            found = true;
            break;
        }
    }
    if !found {
        return None;
    }
    let n = u32::from(size == 64);
    let immr = r & 63;
    let imms = ((!(size * 2 - 1)) & 0x3F) | (ones - 1);
    Some((n << 12) | (immr << 6) | (imms & 0x3F))
}

/// Emits a self-contained ARM64 instruction sequence for `prog` (using ONLY scratch registers `x0..x11`, never
/// touching `x12..x15` or callee-saved `x19..x28`), loading inputs from `[sp, #in_slots[i]]` and storing the result
/// into `[sp, #out_slot]`. Returns `None` if `prog` cannot be encoded cleanly within `<= 64` words.
pub fn encode_raw_a64(prog: &Program, in_slots: &[u32], out_slot: u32) -> Option<Vec<u32>> {
    if !matches!(prog.width, Width::W32 | Width::W64) {
        return None;
    }
    let is64 = prog.width == Width::W64;
    let sf = u32::from(is64);
    let shift = if is64 { 3u32 } else { 2u32 };
    let align_mask = (1u32 << shift) - 1;
    let n_in = prog.n_inputs as usize;
    if in_slots.len() != n_in || n_in + prog.insts.len() > 11 {
        return None;
    }
    // Check SP-relative scaled immediate reach for every slot.
    for &s in in_slots {
        if (s & align_mask) != 0 || (s >> shift) >= 4096 {
            return None;
        }
    }
    if (out_slot & align_mask) != 0 || (out_slot >> shift) >= 4096 {
        return None;
    }

    let mut words = Vec::with_capacity(n_in + prog.insts.len() * 2 + 2);
    let emit_mov_imm = |words: &mut Vec<u32>, rd: u32, val: u64| {
        let v = prog.width.trunc(val);
        let chunks = if is64 { 4 } else { 2 };
        let mut first = true;
        for hw in 0..chunks {
            let part = ((v >> (hw * 16)) & 0xFFFF) as u32;
            if part != 0 || (hw == chunks - 1 && first) {
                let opc = if first { 0x5280_0000 } else { 0x7280_0000 };
                words.push((sf << 31) | opc | (hw << 21) | (part << 5) | rd);
                first = false;
            }
        }
    };

    // Count uses of each instruction output so we can fuse single-use `CMP_*` into `CSEL`/`CSINC`/`CSINV`/`CSNEG`.
    let mut use_cnt = vec![0u32; n_in + prog.insts.len()];
    if (prog.out_reg as usize) < use_cnt.len() {
        use_cnt[prog.out_reg as usize] += 1;
    }
    for inst in &prog.insts {
        for u in inst.uses().into_iter().flatten() {
            if (u as usize) < use_cnt.len() {
                use_cnt[u as usize] += 1;
            }
        }
    }

    // Load only inputs actually referenced.
    for (i, &slot) in in_slots.iter().enumerate() {
        if use_cnt[i] > 0 {
            let ldr_base = if is64 { 0xF940_03E0 } else { 0xB940_03E0 };
            words.push(ldr_base | ((slot >> shift) << 10) | (i as u32));
        }
    }

    // Track whether an instruction was fused as a flag-only compare for the immediately following `CS*`.
    let mut fused_cond: Vec<Option<u32>> = vec![None; prog.insts.len()];
    for i in 0..prog.insts.len() {
        let reg = (n_in + i) as u8;
        if use_cnt[reg as usize] == 1 && i + 1 < prog.insts.len() {
            let next = prog.insts[i + 1];
            let is_cs = matches!(next.op, op::CSEL | op::CSINC | op::CSINV | op::CSNEG) && next.a == reg;
            if is_cs {
                let cond = match prog.insts[i].op {
                    op::CMP_EQ => Some(0), // EQ
                    op::CMP_NE => Some(1), // NE
                    op::CMP_ULT => Some(3), // LO
                    op::CMP_ULE => Some(9), // LS
                    op::CMP_SLT => Some(11), // LT
                    op::CMP_SLE => Some(13), // LE
                    op::CMP_SGE0 => Some(10), // GE
                    op::CMP_EQ0 => Some(0), // EQ
                    _ => None,
                };
                fused_cond[i] = cond;
            }
        }
    }

    const SCRATCH: u32 = 11; // x11/w11 temporary for non-encodable immediates
    let wbits = prog.width.bits();

    for (i, &inst) in prog.insts.iter().enumerate() {
        let rd = (n_in + i) as u32;
        let ra = inst.a as u32;
        let rb = inst.b as u32;
        let rc = inst.c as u32;
        match inst.op {
            op::NOP => {}
            op::CONST => emit_mov_imm(&mut words, rd, inst.imm),
            op::COPY => words.push((sf << 31) | 0x2A00_03E0 | (ra << 16) | rd),
            op::ADD => words.push((sf << 31) | 0x0B00_0000 | (rb << 16) | (ra << 5) | rd),
            op::SUB => words.push((sf << 31) | 0x4B00_0000 | (rb << 16) | (ra << 5) | rd),
            op::MUL => words.push((sf << 31) | 0x1B00_7C00 | (rb << 16) | (ra << 5) | rd),
            op::AND => words.push((sf << 31) | 0x0A00_0000 | (rb << 16) | (ra << 5) | rd),
            op::OR => words.push((sf << 31) | 0x2A00_0000 | (rb << 16) | (ra << 5) | rd),
            op::XOR => words.push((sf << 31) | 0x4A00_0000 | (rb << 16) | (ra << 5) | rd),
            op::BIC => words.push((sf << 31) | 0x0A20_0000 | (rb << 16) | (ra << 5) | rd),
            op::ORN => words.push((sf << 31) | 0x2A20_0000 | (rb << 16) | (ra << 5) | rd),
            op::EON => words.push((sf << 31) | 0x4A20_0000 | (rb << 16) | (ra << 5) | rd),
            op::LSL => words.push((sf << 31) | 0x1AC0_2000 | (rb << 16) | (ra << 5) | rd),
            op::LSR => words.push((sf << 31) | 0x1AC0_2400 | (rb << 16) | (ra << 5) | rd),
            op::ASR => words.push((sf << 31) | 0x1AC0_2800 | (rb << 16) | (ra << 5) | rd),
            op::ROR => words.push((sf << 31) | 0x1AC0_2C00 | (rb << 16) | (ra << 5) | rd),
            op::NEG => words.push((sf << 31) | 0x4B00_03E0 | (ra << 16) | rd),
            op::MVN => words.push((sf << 31) | 0x2A20_03E0 | (ra << 16) | rd),
            op::CLZ => words.push((sf << 31) | 0x5AC0_1000 | (ra << 5) | rd),
            op::RBIT => words.push((sf << 31) | 0x5AC0_0000 | (ra << 5) | rd),
            op::REV => words.push((if is64 { 0xDAC0_0C00 } else { 0x5AC0_0800 }) | (ra << 5) | rd),
            op::MADD => words.push((sf << 31) | 0x1B00_0000 | (rb << 16) | (rc << 10) | (ra << 5) | rd),
            op::MSUB => words.push((sf << 31) | 0x1B00_8000 | (rb << 16) | (rc << 10) | (ra << 5) | rd),
            op::CMP_EQ | op::CMP_NE | op::CMP_SLT | op::CMP_ULT | op::CMP_SLE | op::CMP_ULE => {
                // `CMP ra, rb`
                words.push((sf << 31) | 0x6B00_001F | (rb << 16) | (ra << 5));
                if fused_cond[i].is_none() {
                    let cond = match inst.op {
                        op::CMP_EQ => 0u32,
                        op::CMP_NE => 1,
                        op::CMP_ULT => 3,
                        op::CMP_ULE => 9,
                        op::CMP_SLT => 11,
                        _ => 13,
                    };
                    // `CSET rd, cond` (`CSINC rd, xzr, xzr, cond ^ 1`)
                    words.push((sf << 31) | 0x1A9F_07E0 | ((cond ^ 1) << 12) | rd);
                }
            }
            op::CMP_SGE0 | op::CMP_EQ0 => {
                // `CMP ra, #0`
                words.push((sf << 31) | 0x7100_001F | (ra << 5));
                if fused_cond[i].is_none() {
                    let cond = if inst.op == op::CMP_SGE0 { 10u32 } else { 0u32 };
                    words.push((sf << 31) | 0x1A9F_07E0 | ((cond ^ 1) << 12) | rd);
                }
            }
            op::CSEL | op::CSINC | op::CSINV | op::CSNEG => {
                let cond = if i > 0 && fused_cond[i - 1].is_some() {
                    fused_cond[i - 1].unwrap()
                } else {
                    // `CMP ra, #0` then select on NE (cond = 1).
                    words.push((sf << 31) | 0x7100_001F | (ra << 5));
                    1
                };
                let opc = match inst.op {
                    op::CSEL => 0x1A80_0000,
                    op::CSINC => 0x1A80_0400,
                    op::CSINV => 0x5A80_0000,
                    _ => 0x5A80_0400,
                };
                words.push((sf << 31) | opc | (rc << 16) | (cond << 12) | (rb << 5) | rd);
            }
            op::ADD_IMM | op::SUB_IMM => {
                let v = prog.width.trunc(inst.imm);
                let is_sub = inst.op == op::SUB_IMM;
                let base_imm = if is_sub { 0x5100_0000 } else { 0x1100_0000 };
                let base_reg = if is_sub { 0x4B00_0000 } else { 0x0B00_0000 };
                if v < 4096 {
                    words.push((sf << 31) | base_imm | ((v as u32) << 10) | (ra << 5) | rd);
                } else if (v & 0xFFF) == 0 && (v >> 12) < 4096 {
                    words.push((sf << 31) | base_imm | (1 << 22) | (((v >> 12) as u32) << 10) | (ra << 5) | rd);
                } else {
                    emit_mov_imm(&mut words, SCRATCH, v);
                    words.push((sf << 31) | base_reg | (SCRATCH << 16) | (ra << 5) | rd);
                }
            }
            op::AND_IMM | op::OR_IMM | op::XOR_IMM => {
                let v = prog.width.trunc(inst.imm);
                if let Some(enc) = encode_a64_logical_imm(v, is64) {
                    let base = match inst.op {
                        op::AND_IMM => 0x1200_0000,
                        op::OR_IMM => 0x3200_0000,
                        _ => 0x5200_0000,
                    };
                    words.push((sf << 31) | base | (enc << 10) | (ra << 5) | rd);
                } else {
                    emit_mov_imm(&mut words, SCRATCH, v);
                    let base = match inst.op {
                        op::AND_IMM => 0x0A00_0000,
                        op::OR_IMM => 0x2A00_0000,
                        _ => 0x4A00_0000,
                    };
                    words.push((sf << 31) | base | (SCRATCH << 16) | (ra << 5) | rd);
                }
            }
            op::LSL_IMM => {
                let s = (inst.imm as u32) & prog.width.shift_mask();
                if s == 0 {
                    words.push((sf << 31) | 0x2A00_03E0 | (ra << 16) | rd);
                } else {
                    let immr = (wbits - s) & 63;
                    let imms = (wbits - 1 - s) & 63;
                    words.push((sf << 31) | 0x5300_0000 | (sf << 22) | (immr << 16) | (imms << 10) | (ra << 5) | rd);
                }
            }
            op::LSR_IMM => {
                let s = (inst.imm as u32) & prog.width.shift_mask();
                if s == 0 {
                    words.push((sf << 31) | 0x2A00_03E0 | (ra << 16) | rd);
                } else {
                    words.push((sf << 31) | 0x5300_0000 | (sf << 22) | (s << 16) | ((wbits - 1) << 10) | (ra << 5) | rd);
                }
            }
            op::ASR_IMM => {
                let s = (inst.imm as u32) & prog.width.shift_mask();
                if s == 0 {
                    words.push((sf << 31) | 0x2A00_03E0 | (ra << 16) | rd);
                } else {
                    words.push((sf << 31) | 0x1300_0000 | (sf << 22) | (s << 16) | ((wbits - 1) << 10) | (ra << 5) | rd);
                }
            }
            op::ROR_IMM => {
                let s = (inst.imm as u32) & prog.width.shift_mask();
                if s == 0 {
                    words.push((sf << 31) | 0x2A00_03E0 | (ra << 16) | rd);
                } else {
                    words.push((sf << 31) | 0x1380_0000 | (sf << 22) | (ra << 16) | (s << 10) | (ra << 5) | rd);
                }
            }
            op::UBFX | op::SBFX => {
                let lsb = (inst.b as u32).min(wbits - 1);
                let fw = (inst.c as u32).clamp(1, wbits - lsb);
                let imms = lsb + fw - 1;
                let base = if inst.op == op::UBFX { 0x5300_0000 } else { 0x1300_0000 };
                words.push((sf << 31) | base | (sf << 22) | (lsb << 16) | (imms << 10) | (ra << 5) | rd);
            }
            op::ADD_LSL | op::ADD_LSR | op::SUB_LSL | op::SUB_LSR | op::AND_LSL | op::AND_LSR | op::OR_LSL
            | op::OR_LSR | op::XOR_LSL | op::XOR_LSR => {
                let s = (inst.c as u32) & prog.width.shift_mask();
                let base = match inst.op {
                    op::ADD_LSL => 0x0B00_0000,
                    op::ADD_LSR => 0x0B40_0000,
                    op::SUB_LSL => 0x4B00_0000,
                    op::SUB_LSR => 0x4B40_0000,
                    op::AND_LSL => 0x0A00_0000,
                    op::AND_LSR => 0x0A40_0000,
                    op::OR_LSL => 0x2A00_0000,
                    op::OR_LSR => 0x2A40_0000,
                    op::XOR_LSL => 0x4A00_0000,
                    _ => 0x4A40_0000,
                };
                words.push((sf << 31) | base | (rb << 16) | (s << 10) | (ra << 5) | rd);
            }
            _ => return None,
        }
    }

    // Store final output register to `[sp, #out_slot]`.
    let out_reg = prog.out_reg as u32;
    let str_base = if is64 { 0xF900_03E0 } else { 0xB900_03E0 };
    words.push(str_base | ((out_slot >> shift) << 10) | out_reg);

    // Cap at <= 20 words to preserve `concorde-codegen`'s `SHORT_BR_OPS` (`K_B19` <= 20 words/op) invariant!
    if words.is_empty() || words.len() > 20 {
        return None;
    }
    Some(words)
}

// =================================================================================================
// Canonical Straight-Line DAG Window Extractor over `concorde-codegen::ir::ModuleBuf`
// =================================================================================================

/// One pure straight-line scalar window extracted from `ModuleBuf::ops[op_start..op_end]`.
#[derive(Clone, Debug)]
pub struct Window {
    pub func_id: u32,
    pub func_first_op: u32,
    pub op_start: usize,
    pub op_end: usize,
    pub ty: u8,
    pub in_slots: Vec<u32>,
    pub out_slot: u32,
    /// Dead intermediate frame slots written inside the window that may be reused as temporaries on rewrite.
    /// Excludes narrow 1-byte `OP_ICMP_*` / `OP_TRUNC` slots that are narrower than `ty`.
    pub scratch_slots: Vec<u32>,
    pub spec: Spec,
}

#[derive(Clone, Copy)]
enum InstKind {
    Const(u64),
    Unary(u8),
    Binary(u8),
    Ternary(u8),
    RegImm(u8, u64),
    /// `OP_ICMP_*`: compares two `w`-bit slots, writes 1-byte `0`/`1` bool to `d`.
    Icmp(u8),
    /// `OP_SELECT sub=1`: `(cond != 0) ? slot(b) : 0`.
    SelectZero,
    /// `OP_SELECT sub=0`: `(cond != 0) ? *(b) : *(b + elem_bytes)`.
    SelectPair,
    /// `OP_ZEXT`/`OP_SEXT` from narrow `src_ty` (internal `OP_ICMP_*` or `OP_TRUNC` temp).
    Extend { signed: bool, src_bits: u8 },
    /// `OP_TRUNC` from `w` to `dst_bits` (internal temp consumed by `OP_ZEXT`/`OP_SEXT`).
    Trunc { dst_bits: u8 },
}

#[derive(Clone, Copy)]
struct PureOpInfo {
    width: Width,
    dst: u32,
    /// True if `dst` is narrower than `width` (e.g. `OP_ICMP_*` 1-byte bool or `OP_TRUNC`), so `dst` must stay
    /// strictly internal to the window and cannot be used as `out_slot` or a full-width scratch slot.
    narrow_dst: bool,
    reads: [Option<u32>; 3],
    kind: InstKind,
}

/// Extracts pure scalar op metadata for both pre-Pass-F (`flags == 0`) and post-peephole (`FLAG_CA`/`FLAG_CB`/
/// `FLAG_FD`/`FLAG_REG_ONLY_D`/`FLAG_DEAD_D`) IR ops. Register-cache soundness is enforced per window in
/// `try_build_window`.
fn pure_scalar_op_info(ir_op: &Op, win_width: Option<Width>) -> Option<PureOpInfo> {
    let sub = (ir_op.flags & 7) as u8;
    let w = match ir_op.code {
        OP_TRUNC => {
            // `OP_TRUNC` writes a narrow `ir_op.ty` from source type `sub`.
            let src_w = Width::from_ir_ty(sub)?;
            let dst_w = Width::from_ir_ty(ir_op.ty)?;
            if dst_w.bits() >= src_w.bits() {
                return None;
            }
            if let Some(ww) = win_width
                && src_w != ww
            {
                return None;
            }
            return Some(PureOpInfo {
                width: src_w,
                dst: ir_op.d,
                narrow_dst: true,
                reads: [Some(ir_op.a), None, None],
                kind: InstKind::Trunc { dst_bits: dst_w.bits() as u8 },
            });
        }
        OP_ZEXT | OP_SEXT => {
            let dst_w = Width::from_ir_ty(ir_op.ty)?;
            let src_w = Width::from_ir_ty(sub)?;
            if src_w.bits() >= dst_w.bits() {
                return None;
            }
            return Some(PureOpInfo {
                width: dst_w,
                dst: ir_op.d,
                narrow_dst: false,
                reads: [Some(ir_op.a), None, None],
                kind: InstKind::Extend { signed: ir_op.code == OP_SEXT, src_bits: src_w.bits() as u8 },
            });
        }
        _ => Width::from_ir_ty(ir_op.ty)?,
    };

    let (reads, kind, narrow_dst) = match ir_op.code {
        OP_CONST => {
            let imm = ((ir_op.b as u64) << 32) | (ir_op.a as u64);
            ([None, None, None], InstKind::Const(imm), false)
        }
        OP_COPY => ([Some(ir_op.a), None, None], InstKind::Unary(op::COPY), false),
        OP_NEG => ([Some(ir_op.a), None, None], InstKind::Unary(op::NEG), false),
        OP_NOT => ([Some(ir_op.a), None, None], InstKind::Unary(op::MVN), false),
        OP_ADD => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Binary(op::ADD), false),
        OP_SUB => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Binary(op::SUB), false),
        OP_MUL => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Binary(op::MUL), false),
        OP_AND => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Binary(op::AND), false),
        OP_OR => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Binary(op::OR), false),
        OP_XOR => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Binary(op::XOR), false),
        OP_SHL => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Binary(op::LSL), false),
        OP_LSHR => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Binary(op::LSR), false),
        OP_ASHR => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Binary(op::ASR), false),
        OP_ADDI => ([Some(ir_op.a), None, None], InstKind::RegImm(op::ADD_IMM, ir_op.b as u64), false),
        OP_SUBI => ([Some(ir_op.a), None, None], InstKind::RegImm(op::SUB_IMM, ir_op.b as u64), false),
        OP_ANDI => ([Some(ir_op.a), None, None], InstKind::RegImm(op::AND_IMM, ir_op.b as u64), false),
        OP_ORI => ([Some(ir_op.a), None, None], InstKind::RegImm(op::OR_IMM, ir_op.b as u64), false),
        OP_XORI => ([Some(ir_op.a), None, None], InstKind::RegImm(op::XOR_IMM, ir_op.b as u64), false),
        OP_SHLI => ([Some(ir_op.a), None, None], InstKind::RegImm(op::LSL_IMM, ir_op.b as u64), false),
        OP_LSHRI => ([Some(ir_op.a), None, None], InstKind::RegImm(op::LSR_IMM, ir_op.b as u64), false),
        OP_ASHRI => ([Some(ir_op.a), None, None], InstKind::RegImm(op::ASR_IMM, ir_op.b as u64), false),
        OP_BITOP => match sub {
            0 => ([Some(ir_op.a), None, None], InstKind::Unary(op::CLZ), false),
            1 => ([Some(ir_op.a), None, None], InstKind::Unary(op::RBIT), false),
            2 => ([Some(ir_op.a), None, None], InstKind::Unary(op::REV), false),
            3 => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Binary(op::ROR), false),
            _ => return None,
        },
        OP_ICMP_EQ => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Icmp(op::CMP_EQ), true),
        OP_ICMP_NE => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Icmp(op::CMP_NE), true),
        OP_ICMP_ULT => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Icmp(op::CMP_ULT), true),
        OP_ICMP_ULE => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Icmp(op::CMP_ULE), true),
        OP_ICMP_SLT => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Icmp(op::CMP_SLT), true),
        OP_ICMP_SLE => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::Icmp(op::CMP_SLE), true),
        OP_SELECT => match sub {
            0 => {
                let eb = w.elem_bytes();
                ([Some(ir_op.a), Some(ir_op.b), Some(ir_op.b.wrapping_add(eb))], InstKind::SelectPair, false)
            }
            1 => ([Some(ir_op.a), Some(ir_op.b), None], InstKind::SelectZero, false),
            _ => return None,
        },
        OP_MADD | OP_MSUB if sub == 0 && matches!(w, Width::W32 | Width::W64) => {
            let eb = w.elem_bytes();
            let opc = if ir_op.code == OP_MADD { op::MADD } else { op::MSUB };
            ([Some(ir_op.a), Some(ir_op.a.wrapping_add(eb)), Some(ir_op.b)], InstKind::Ternary(opc), false)
        }
        _ => return None,
    };
    Some(PureOpInfo { width: w, dst: ir_op.d, narrow_dst, reads, kind })
}

/// Returns the target block id of a branch op, if any.
fn branch_target_block(op: &Op) -> Option<u32> {
    match op.code {
        OP_BR => Some(op.a),
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => Some(op.b),
        OP_JMP_EQ..=OP_JMP_SLE => Some(op.d),
        _ => None,
    }
}

/// Returns true if `o` writes `slot` without storing it to `[sp, #slot]` (`FLAG_REG_ONLY_D` or `FLAG_DEAD_D`).
#[inline]
fn op_reg_only_dst(o: &Op) -> Option<u32> {
    let reg_only = (o.flags & FLAG_REG_ONLY_D) != 0 || has_dead_d(o.flags);
    if !reg_only {
        return None;
    }
    if matches!(
        o.code,
        OP_NOP
            | OP_PROLOGUE
            | OP_BR
            | OP_RET
            | OP_RETI
            | OP_TRAP
            | OP_STORE
            | OP_STORE_IDX
            | OP_CALL
            | OP_CALLEXT
            | OP_CALLIND
            | OP_TAILCALL
            | OP_TAILCALLIND
            | OP_JMPNZ
            | OP_JMPZ
            | OP_BR_OVF
            | OP_JMP_EQ..=OP_JMP_SLE
    ) {
        return None;
    }
    Some(o.d)
}

/// Calls `f(granule)` for every 8-byte stack granule (`slot >> 3`) that `op` may read (returns `true` if `op` is
/// a bulk/unknown op that conservatively may read ANY slot). Using 8-byte granules soundly catches all partial or
/// sub-slot overlaps (e.g. `i32`/`i8` fields inside an `i64`/`i128` aggregate) in O(1)!
fn for_each_read_granule(op: &Op, mut f: impl FnMut(u32)) -> bool {
    let ty_sz = 1u32 << TY_LOG2[(op.ty as usize).min(N_TY - 1)];
    let mut emit_slot = |slot: u32, sz: u32| {
        let g0 = slot >> 3;
        let g1 = slot.saturating_add(sz.saturating_sub(1)) >> 3;
        for g in g0..=g1 {
            f(g);
        }
    };
    match op.code {
        OP_NOP | OP_PROLOGUE | OP_CONST | OP_GLOBALADDR | OP_FUNCADDR | OP_FRAMEADDR | OP_BR | OP_TRAP | OP_PARAM
        | OP_PARAMF | OP_RETVAL | OP_RETVALF | OP_FENCE | OP_TLSADDR | OP_PARAMSTK | OP_PARAMADDR | OP_INSN
        | OP_CALL | OP_CALLEXT | OP_TAILCALL => false,
        OP_COPYN | OP_MEMCPY | OP_RAW_A64 => true,
        OP_COPY | OP_NEG | OP_NOT | OP_ADDI | OP_SUBI | OP_ANDI | OP_ORI | OP_XORI | OP_SHLI | OP_LSHRI
        | OP_ASHRI | OP_FNEG | OP_FSQRT | OP_SITOFP | OP_UITOFP | OP_FPTOSI | OP_FPTOUI | OP_FPEXT | OP_FPTRUNC
        | OP_ARG | OP_ARGF | OP_ARGSTK | OP_VLD | OP_ZLD | OP_RETI => {
            emit_slot(op.a, ty_sz);
            false
        }
        OP_ZEXT | OP_SEXT | OP_TRUNC => {
            let src_sz = 1u32 << TY_LOG2[((op.flags & 7) as usize).min(N_TY - 1)];
            emit_slot(op.a, src_sz.max(ty_sz));
            false
        }
        OP_LOAD | OP_ATOMIC_LOAD | OP_CALLIND | OP_TAILCALLIND => {
            emit_slot(op.a, 8);
            false
        }
        OP_JMPNZ | OP_JMPZ => {
            emit_slot(op.a, 1);
            false
        }
        OP_RET => {
            emit_slot(op.a, ty_sz);
            emit_slot(op.d, ty_sz);
            false
        }
        OP_STORE | OP_ATOMIC_STORE | OP_VST | OP_ZST => {
            emit_slot(op.d, 8);
            emit_slot(op.a, ty_sz);
            false
        }
        OP_STORE_IDX | OP_LOAD_IDX => {
            emit_slot(op.d, 8);
            emit_slot(op.a, ty_sz.max(8));
            emit_slot(op.b, 8);
            false
        }
        OP_SELECT => {
            emit_slot(op.a, 1);
            emit_slot(op.b, ty_sz);
            if (op.flags & 7) == 0 {
                emit_slot(op.b.wrapping_add(ty_sz), ty_sz);
            }
            false
        }
        OP_MADD | OP_MSUB => {
            emit_slot(op.a, ty_sz);
            emit_slot(op.a.wrapping_add(ty_sz), ty_sz);
            emit_slot(op.b, ty_sz);
            false
        }
        OP_BITOP => {
            emit_slot(op.a, ty_sz);
            if (op.flags & 7) == 3 {
                emit_slot(op.b, ty_sz);
            }
            false
        }
        OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_ASHR | OP_UDIV | OP_SDIV
        | OP_UREM | OP_SREM | OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S | OP_MULOVF_U | OP_MULOVF_S
        | OP_ICMP_EQ..=OP_ICMP_SLE | OP_FADD..=OP_FDIV | OP_FCMP_EQ..=OP_FCMP_GE | OP_JMP_EQ..=OP_JMP_SLE
        | OP_MULHU | OP_MULHS | OP_PTRIDX => {
            emit_slot(op.a, ty_sz);
            emit_slot(op.b, ty_sz);
            false
        }
        _ => {
            emit_slot(op.a, 16);
            emit_slot(op.b, 16);
            emit_slot(op.d, 16);
            false
        }
    }
}

/// Reusable O(N) per-function slot liveness, back-edge, ABI-scratch, and post-peephole regcache summary.
#[derive(Default)]
struct FnScan {
    /// Keyed by 8-byte stack granule (`slot >> 3`) so partial/sub-slot overlaps are always caught!
    first_read_g: std::collections::HashMap<u32, usize>,
    last_read_g: std::collections::HashMap<u32, usize>,
    reg_only_range_g: std::collections::HashMap<u32, (usize, usize)>,
    cached_read_last_g: std::collections::HashMap<u32, usize>,
    bulk_first: usize,
    bulk_last: usize,
    /// Largest op index of any `OP_PARAM`/`OP_PARAMF` in the function (0 if none): windows must start AFTER all
    /// incoming register params so `x0..x7` are dead scratch registers.
    last_param_idx: usize,
    /// Per-op flag: true if an `OP_ARG`/`OP_ARGF`/`OP_ARGS` is currently live (not yet consumed by a call),
    /// meaning `x0..x7` hold outgoing call arguments and must not be clobbered by `OP_RAW_A64`.
    arg_live: Vec<bool>,
    /// `suffix_min_target[idx - f_start]` = smallest target op index of any branch at `>= idx` (or `usize::MAX`).
    suffix_min_target: Vec<usize>,
    f_start: usize,
}

impl FnScan {
    fn reset_and_build(&mut self, ops: &[Op], f_start: usize, f_end: usize, block_starts: &[u32]) {
        let len = f_end - f_start;
        self.first_read_g.clear();
        self.last_read_g.clear();
        self.reg_only_range_g.clear();
        self.cached_read_last_g.clear();
        self.bulk_first = usize::MAX;
        self.bulk_last = 0;
        self.last_param_idx = 0;
        self.arg_live.clear();
        self.arg_live.resize(len, false);
        self.suffix_min_target.clear();
        self.suffix_min_target.resize(len + 1, usize::MAX);
        self.f_start = f_start;

        let mut in_arg_setup = false;
        for idx in f_start..f_end {
            let o = &ops[idx];
            match o.code {
                OP_PARAM | OP_PARAMF => self.last_param_idx = idx,
                OP_ARG | OP_ARGF | OP_ARGS => in_arg_setup = true,
                OP_CALL | OP_CALLEXT | OP_CALLIND | OP_TAILCALL | OP_TAILCALLIND | OP_BR | OP_RET | OP_RETI
                | OP_TRAP => in_arg_setup = false,
                _ => {}
            }
            self.arg_live[idx - f_start] = in_arg_setup;

            if for_each_read_granule(o, |g| {
                self.first_read_g.entry(g).or_insert(idx);
                self.last_read_g.insert(g, idx);
            }) {
                self.bulk_first = self.bulk_first.min(idx);
                self.bulk_last = self.bulk_last.max(idx);
            }
            if let Some(d) = op_reg_only_dst(o) {
                let sz = 1u32 << TY_LOG2[(o.ty as usize).min(N_TY - 1)];
                let g0 = d >> 3;
                let g1 = d.saturating_add(sz.saturating_sub(1)) >> 3;
                for g in g0..=g1 {
                    self.reg_only_range_g
                        .entry(g)
                        .and_modify(|r| {
                            r.0 = r.0.min(idx);
                            r.1 = r.1.max(idx);
                        })
                        .or_insert((idx, idx));
                }
            }
            if unpack_ca(o.flags) != 0 {
                self.cached_read_last_g.insert(o.a >> 3, idx);
            }
            if unpack_cb(o.flags) != 0 {
                self.cached_read_last_g.insert(o.b >> 3, idx);
            }
        }

        let mut min_t = usize::MAX;
        for idx in (f_start..f_end).rev() {
            if let Some(tb) = branch_target_block(&ops[idx])
                && let Some(&t_op) = block_starts.get(tb as usize)
            {
                min_t = min_t.min(t_op as usize);
            }
            self.suffix_min_target[idx - f_start] = min_t;
        }
    }

    #[inline]
    fn live_after(&self, slot: u32, op_end: usize) -> bool {
        (self.bulk_last >= op_end && self.bulk_first != usize::MAX)
            || self.last_read_g.get(&(slot >> 3)).is_some_and(|&r| r >= op_end)
    }

    #[inline]
    fn live_before(&self, slot: u32, op_start: usize) -> bool {
        self.bulk_first < op_start || self.first_read_g.get(&(slot >> 3)).is_some_and(|&r| r < op_start)
    }

    #[inline]
    fn has_backedge_across(&self, op_start: usize, op_end: usize) -> bool {
        self.suffix_min_target[op_end - self.f_start] < op_start
    }

    #[inline]
    fn reg_only_outside(&self, slot: u32, op_start: usize, op_end: usize) -> bool {
        self.reg_only_range_g.get(&(slot >> 3)).is_some_and(|&(lo, hi)| lo < op_start || hi >= op_end)
    }

    #[inline]
    fn cached_read_after(&self, slot: u32, op_end: usize) -> bool {
        self.cached_read_last_g.get(&(slot >> 3)).is_some_and(|&r| r >= op_end)
    }

    #[inline]
    fn abi_regs_live(&self, op_start: usize, op_end: usize) -> bool {
        if self.last_param_idx >= op_start {
            return true;
        }
        for idx in op_start..op_end {
            if self.arg_live[idx - self.f_start] {
                return true;
            }
        }
        false
    }
}

/// Fast zero-allocation pre-filter: returns `Some(has_frameaddr)` iff function `ops[f_start..f_end]` is eligible
/// (not a frameless leaf) AND contains at least one 2-op contiguous pure scalar run.
fn fn_has_candidate_run(ops: &[Op], f_start: usize, f_end: usize, is_block_head: &[bool]) -> Option<bool> {
    if f_start + 3 > f_end {
        return None;
    }
    let pro = &ops[f_start];
    // Frameless leaf (`OP_PROLOGUE` TY_I64 sub 4): no stack frame allocated at `sp`!
    if pro.code == OP_PROLOGUE && pro.ty == TY_I64 && (pro.flags & 7) == 4 {
        return None;
    }
    let mut prev_w: Option<Width> = None;
    let mut found = false;
    let mut has_frameaddr = false;
    for idx in (f_start + 1)..f_end {
        let o = &ops[idx];
        if o.code == OP_FRAMEADDR {
            has_frameaddr = true;
        }
        if is_block_head[idx] {
            prev_w = None;
        }
        if let Some(info) = pure_scalar_op_info(o, prev_w) {
            if prev_w == Some(info.width) {
                found = true;
            }
            prev_w = Some(info.width);
        } else {
            prev_w = None;
        }
    }
    found.then_some(has_frameaddr)
}

#[allow(clippy::too_many_arguments)]
fn extract_fn_windows(
    ops: &[Op],
    f_start: usize,
    f_end: usize,
    func_id: u32,
    max_ops: usize,
    is_block_head: &[bool],
    block_starts: &[u32],
    scan: &mut FnScan,
    out: &mut Vec<Window>,
) {
    let Some(has_frameaddr) = fn_has_candidate_run(ops, f_start, f_end, is_block_head) else {
        return;
    };
    scan.reset_and_build(ops, f_start, f_end, block_starts);
    let mut i = f_start + 1; // skip OP_PROLOGUE
    while i < f_end {
        let Some(first_info) = pure_scalar_op_info(&ops[i], None) else {
            i += 1;
            continue;
        };
        let w = first_info.width;
        let run_start = i;
        let mut j = i + 1;
        while j < f_end && j - run_start < max_ops && !is_block_head[j] {
            if let Some(info2) = pure_scalar_op_info(&ops[j], Some(w))
                && info2.width == w
            {
                j += 1;
            } else {
                break;
            }
        }
        if j - run_start < 2 {
            i = j;
            continue;
        }
        let mut extracted = false;
        for win_end in (run_start + 2..=j).rev() {
            if let Some(win) = try_build_window(ops, scan, f_start, f_end, func_id, run_start, win_end, w, has_frameaddr) {
                out.push(win);
                i = win_end;
                extracted = true;
                break;
            }
        }
        if !extracted {
            i += 1;
        }
    }
}

/// Extracts non-overlapping pure straight-line scalar windows (`2..=max_window_ops` ops, `1..=4` inputs, `1` output)
/// from all functions in `m` in strict O(N) linear time (parallelized across `concorde_cpu::shared_pool()` for large
/// modules). Guaranteed sound for BOTH pre-Pass-F (clean stack-slot) AND post-peephole `ModuleBuf` IR!
pub fn extract_windows(m: &ModuleBuf, max_window_ops: usize) -> Vec<Window> {
    let max_ops = max_window_ops.clamp(2, MAX_WINDOW_INSTS);
    let ops = m.ops();
    let func_starts = &m.func_first_op.as_slice()[..m.n_funcs];
    let block_starts = &m.block_first_op.as_slice()[..m.n_blocks];

    // Sort function spans in op order so we know each function's `[start, end)`.
    let mut fn_order: Vec<(usize, u32)> =
        func_starts.iter().enumerate().map(|(id, &start)| (start as usize, id as u32)).collect();
    fn_order.sort_unstable_by_key(|&(start, _)| start);

    // Mark every basic block start op index so windows never cross branch targets.
    let mut is_block_head = vec![false; ops.len() + 1];
    for &b in block_starts {
        if (b as usize) < ops.len() {
            is_block_head[b as usize] = true;
        }
    }

    let n_fns = fn_order.len();
    if n_fns < 256 {
        let mut scan = FnScan::default();
        let mut windows = Vec::new();
        for (fi, &(f_start, func_id)) in fn_order.iter().enumerate() {
            let f_end = fn_order.get(fi + 1).map_or(ops.len(), |&(next, _)| next).min(ops.len());
            extract_fn_windows(ops, f_start, f_end, func_id, max_ops, &is_block_head, block_starts, &mut scan, &mut windows);
        }
        return windows;
    }

    // Parallel chunked extraction on `concorde_cpu::shared_pool()` (preserves exact deterministic function order!).
    const CHUNK: usize = 128;
    let n_chunks = n_fns.div_ceil(CHUNK);
    let chunk_out: Vec<std::sync::Mutex<Vec<Window>>> =
        (0..n_chunks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    concorde_cpu::shared_pool().for_each_claimed(n_chunks, 2, |ci| {
        let lo = ci * CHUNK;
        let hi = (lo + CHUNK).min(n_fns);
        let mut scan = FnScan::default();
        let mut local = Vec::new();
        for fi in lo..hi {
            let (f_start, func_id) = fn_order[fi];
            let f_end = fn_order.get(fi + 1).map_or(ops.len(), |&(next, _)| next).min(ops.len());
            extract_fn_windows(ops, f_start, f_end, func_id, max_ops, &is_block_head, block_starts, &mut scan, &mut local);
        }
        if !local.is_empty() {
            *chunk_out[ci].lock().unwrap() = local;
        }
    });

    let mut windows = Vec::new();
    for slot in chunk_out {
        windows.extend(slot.into_inner().unwrap());
    }
    windows
}

#[allow(clippy::too_many_arguments)]
fn try_build_window(
    ops: &[Op],
    scan: &FnScan,
    f_start: usize,
    f_end: usize,
    func_id: u32,
    op_start: usize,
    op_end: usize,
    w: Width,
    has_frameaddr: bool,
) -> Option<Window> {
    // Guard 0 (ABI & NZCV): never rewrite across incoming `OP_PARAM`, live `OP_ARG..OP_CALL`, or `OP_BR_OVF`.
    if scan.abi_regs_live(op_start, op_end) {
        return None;
    }
    if op_end < f_end && ops[op_end].code == OP_BR_OVF {
        return None;
    }

    // Guard 1 (post-peephole): if the op immediately before `op_start` forwards its result in `r0` (`FLAG_DEAD_D`),
    // we must not sever the forwarding pair.
    if op_start > f_start && has_dead_d(ops[op_start - 1].flags) {
        return None;
    }

    let last_op = &ops[op_end - 1];
    // Guard 2 (post-peephole): if the final op mirrors its result into a cache register (`FLAG_FD` / `FLAG_REG_ONLY_D`),
    // downstream ops may read that cache register instead of `[sp, #out_slot]`.
    if unpack_fd(last_op.flags) != 0 || (last_op.flags & FLAG_REG_ONLY_D) != 0 {
        return None;
    }

    let last_info = pure_scalar_op_info(last_op, Some(w))?;
    if last_info.narrow_dst {
        return None;
    }
    let out_slot = last_info.dst;

    // Verify no downstream op reads `out_slot` (or its 8-byte granule) from a stale cache register.
    if scan.cached_read_after(out_slot, op_end) {
        return None;
    }

    // Collect all non-output written slots (separating full-width reusable scratch slots from narrow internal temps).
    let mut written_slots: Vec<u32> = Vec::new();
    let mut scratch_slots: Vec<u32> = Vec::new();
    let eb = w.elem_bytes();
    for ir_op in &ops[op_start..op_end] {
        let info = pure_scalar_op_info(ir_op, Some(w))?;
        let d = info.dst;
        if d != out_slot {
            // In functions containing `OP_FRAMEADDR`, only eliminate internal temps that `concorde-lower`'s Pass F
            // already formally proved non-aliased (`FLAG_DEAD_D` or `FLAG_REG_ONLY_D`)!
            if has_frameaddr && !has_dead_d(ir_op.flags) && (ir_op.flags & FLAG_REG_ONLY_D) == 0 {
                return None;
            }
            if !written_slots.contains(&d) {
                // Ensure non-output temp slot does not partially overlap `out_slot`.
                if d < out_slot.saturating_add(eb) && out_slot < d.saturating_add(eb) {
                    return None;
                }
                written_slots.push(d);
                if !info.narrow_dst {
                    scratch_slots.push(d);
                }
            }
        }
    }

    // O(1) per-slot verification (at 8-byte granule!) that no non-output written slot escapes after `op_end`
    // (or across a back-edge). Also reject if an internal temp shares an 8-byte granule with `out_slot` or another
    // live input that escapes.
    let backedge = scan.has_backedge_across(op_start, op_end);
    for &slot in &written_slots {
        if (slot >> 3) == (out_slot >> 3) {
            return None;
        }
        if scan.live_after(slot, op_end) {
            return None;
        }
        if backedge && scan.live_before(slot, op_start) {
            return None;
        }
    }

    // Pass 1: determine distinct live inputs and validate narrow internal defs (`OP_ICMP_*`, `OP_TRUNC`).
    let mut in_slots: Vec<u32> = Vec::new();
    let mut defined_in_win: Vec<u32> = Vec::new();
    let mut narrow_defs: Vec<(u32, bool, u8)> = Vec::new();

    for ir_op in &ops[op_start..op_end] {
        let info = pure_scalar_op_info(ir_op, Some(w))?;
        match info.kind {
            InstKind::SelectPair | InstKind::SelectZero => {
                let cond_slot = info.reads[0]?;
                if !narrow_defs.iter().rev().any(|&(s, is_cmp, _)| s == cond_slot && is_cmp) {
                    return None;
                }
            }
            InstKind::Extend { src_bits, .. } => {
                let src_slot = info.reads[0]?;
                let matched = narrow_defs
                    .iter()
                    .rev()
                    .find(|&&(s, _, _)| s == src_slot)
                    .is_some_and(|&(_, is_cmp, bits)| (is_cmp && src_bits == 8) || (!is_cmp && bits == src_bits));
                if !matched {
                    return None;
                }
            }
            _ => {
                for r in info.reads.into_iter().flatten() {
                    if narrow_defs.iter().rev().any(|&(s, _, _)| s == r) {
                        return None;
                    }
                }
            }
        }

        for r in info.reads.into_iter().flatten() {
            if !defined_in_win.contains(&r) && !in_slots.contains(&r) {
                if in_slots.len() >= MAX_INPUTS {
                    return None;
                }
                in_slots.push(r);
            }
        }
        defined_in_win.push(info.dst);
        narrow_defs.retain(|&(s, _, _)| s != info.dst);
        match info.kind {
            InstKind::Icmp(_) => narrow_defs.push((info.dst, true, 8)),
            InstKind::Trunc { dst_bits } => narrow_defs.push((info.dst, false, dst_bits)),
            _ => {}
        }
    }

    // Pairwise non-overlap check between live inputs and dead temp slots (prevents partial sub-slot aliasing).
    for (ai, &sa) in in_slots.iter().enumerate() {
        for &sb in &in_slots[ai + 1..] {
            if sa < sb.saturating_add(eb) && sb < sa.saturating_add(eb) {
                return None;
            }
        }
        for &ws in &written_slots {
            if (sa >> 3) == (ws >> 3) {
                return None;
            }
        }
    }

    // Guard 3 (post-peephole): every live input MUST reside validly in `[sp, #s]` (O(1) granule lookup!).
    for &s in &in_slots {
        if scan.reg_only_outside(s, op_start, op_end) {
            return None;
        }
    }

    if in_slots.is_empty() {
        // Pure constant chain (`n_inputs = 1` dummy input) so constant folding works uniformly.
        in_slots.push(out_slot);
    }

    // Pass 2: build canonical SSA `Spec`.
    let n_in = in_slots.len() as u8;
    let mut slot_to_reg: Vec<(u32, u8)> = in_slots.iter().enumerate().map(|(idx, &s)| (s, idx as u8)).collect();
    let mut narrow_meta: Vec<(u32, bool, u8)> = Vec::new();
    let mut insts: Vec<Inst> = Vec::with_capacity(op_end - op_start + 2);

    let lookup = |map: &[(u32, u8)], s: u32| -> Option<u8> {
        map.iter().rev().find(|&&(k, _)| k == s).map(|&(_, r)| r)
    };

    for ir_op in &ops[op_start..op_end] {
        let info = pure_scalar_op_info(ir_op, Some(w))?;
        let ra = info.reads[0].and_then(|s| lookup(&slot_to_reg, s));
        let rb = info.reads[1].and_then(|s| lookup(&slot_to_reg, s));
        let rc = info.reads[2].and_then(|s| lookup(&slot_to_reg, s));

        let dst_reg = match info.kind {
            InstKind::Const(v) => {
                insts.push(Inst::konst(v));
                n_in + (insts.len() - 1) as u8
            }
            InstKind::Unary(opc) => {
                insts.push(Inst::unary(opc, ra?));
                n_in + (insts.len() - 1) as u8
            }
            InstKind::Binary(opc) | InstKind::Icmp(opc) => {
                insts.push(Inst::binary(opc, ra?, rb?));
                n_in + (insts.len() - 1) as u8
            }
            InstKind::Ternary(opc) => {
                insts.push(Inst::ternary(opc, ra?, rb?, rc?));
                n_in + (insts.len() - 1) as u8
            }
            InstKind::RegImm(opc, imm) => {
                insts.push(Inst::reg_imm(opc, ra?, imm));
                n_in + (insts.len() - 1) as u8
            }
            InstKind::SelectPair => {
                insts.push(Inst::ternary(op::CSEL, ra?, rb?, rc?));
                n_in + (insts.len() - 1) as u8
            }
            InstKind::SelectZero => {
                let zero_reg = n_in + insts.len() as u8;
                insts.push(Inst::konst(0));
                insts.push(Inst::ternary(op::CSEL, ra?, rb?, zero_reg));
                n_in + (insts.len() - 1) as u8
            }
            InstKind::Trunc { .. } => {
                insts.push(Inst::unary(op::COPY, ra?));
                n_in + (insts.len() - 1) as u8
            }
            InstKind::Extend { signed, src_bits } => {
                let src_slot = info.reads[0]?;
                let is_cmp = narrow_meta.iter().rev().find(|&&(s, _, _)| s == src_slot).is_some_and(|&(_, c, _)| c);
                if is_cmp {
                    // `OP_ICMP_*` produces `0`/`1`, so both `ZEXT` and `SEXT` from `I8` produce `0`/`1` at width `w`.
                    insts.push(Inst::unary(op::COPY, ra?));
                } else if signed {
                    insts.push(Inst::bitfield(op::SBFX, ra?, 0, src_bits));
                } else {
                    insts.push(Inst::bitfield(op::UBFX, ra?, 0, src_bits));
                }
                n_in + (insts.len() - 1) as u8
            }
        };
        if insts.len() > MAX_WINDOW_INSTS {
            return None;
        }
        slot_to_reg.push((info.dst, dst_reg));
        narrow_meta.retain(|&(s, _, _)| s != info.dst);
        match info.kind {
            InstKind::Icmp(_) => narrow_meta.push((info.dst, true, 8)),
            InstKind::Trunc { dst_bits } => narrow_meta.push((info.dst, false, dst_bits)),
            _ => {}
        }
    }

    let out_reg = lookup(&slot_to_reg, out_slot)?;
    let spec = Program { width: w, n_inputs: n_in, insts, out_reg };
    Some(Window {
        func_id,
        func_first_op: f_start as u32,
        op_start,
        op_end,
        ty: w.to_ir_ty(),
        in_slots,
        out_slot,
        scratch_slots,
        spec,
    })
}
