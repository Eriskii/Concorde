//! Mathematically airtight bit-blasted AIG + pure-Rust 1-UIP CDCL SAT equivalence prover.
//!
//! ZERO unproven rewrites are ever accepted:
//! - Small input domains (`W8` with 1-2 inputs, `W16` with 1 input) use exact exhaustive verification over all inputs.
//! - All other widths/arities (including 32-bit and 64-bit) bit-blast both `orig` and `cand` into a structurally
//!   hashed And-Inverter Graph (AIG), construct the miter `orig(x) != cand(x)`, Tseitin-encode the reachable cone to
//!   CNF, and solve with a pure-Rust 2-watched-literal VSIDS + 1-UIP CDCL SAT solver.
//! - `ProveResult::Proven` is returned ONLY on exhaustive verification or formal `UNSAT`.
//! - `ProveResult::Counterexample(cex)` returns an exact input vector (double-checked by concrete evaluation!) for
//!   CEGIS refinement.
//! - `ProveResult::Unknown` is returned on conflict-budget exhaustion and is NEVER accepted as equivalent.

use concorde_cpu::FxMap;

use crate::slice::{Inst, MAX_INPUTS, Program, Width, eval_program, op};

/// Default CDCL conflict budget per equivalence query.
pub const DEFAULT_CONFLICT_BUDGET: u32 = 50_000;

thread_local!(static PROOFS_UNTIL: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) });

/// Proofs on this thread give up (`Unknown`) once it is `t`, as long as this value lives: one hard proof must not hold
/// up everything that waits for this thread. (20,000 conflicts over a 64-bit product take seconds.)
#[must_use]
pub struct Until {
    before: Option<std::time::Instant>,
}

impl Until {
    pub fn new(t: std::time::Instant) -> Self {
        let before = PROOFS_UNTIL.get();
        PROOFS_UNTIL.set(Some(before.map_or(t, |b| b.min(t))));
        Until { before }
    }
}

/// This thread waited `d` for something that is no work of its own: its proofs may take until that much later.
pub fn later(d: std::time::Duration) {
    PROOFS_UNTIL.set(PROOFS_UNTIL.get().map(|t| t + d));
}

/// How many proofs were given up because it was too late.
pub fn given_up() -> u64 {
    GIVEN_UP.load(std::sync::atomic::Ordering::Relaxed)
}

/// Returns `true` if this thread has an active [`Until`] deadline that has already elapsed.
#[inline]
pub(crate) fn is_past_deadline() -> bool {
    PROOFS_UNTIL.get().is_some_and(|t| std::time::Instant::now() >= t)
}

/// Records one proof aborted due to wall-clock deadline exhaustion.
#[inline]
pub(crate) fn record_given_up() {
    GIVEN_UP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

static GIVEN_UP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for Until {
    fn drop(&mut self) {
        PROOFS_UNTIL.set(self.before);
    }
}

/// Result of a formal equivalence check between `orig` and `cand`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProveResult {
    /// Formally proven `orig(x) == cand(x)` for ALL inputs `x`.
    Proven,
    /// Disproven: exact input assignment where `orig(cex) != cand(cex)`.
    Counterexample([u64; MAX_INPUTS]),
    /// Prover budget exhausted before proving or disproving (must be rejected!).
    Unknown,
}

/// Formally checks whether `orig` and `cand` compute the exact same function on ALL `2^(width * n_inputs)` inputs.
pub fn prove_equiv(orig: &Program, cand: &Program, conflict_budget: u32) -> ProveResult {
    if orig.width != cand.width || orig.n_inputs != cand.n_inputs {
        return ProveResult::Unknown;
    }
    let w = orig.width;
    let n_in = orig.n_inputs as usize;

    // Fast exact exhaustive verification for small domains (<= 65,536 total input states).
    match (w, n_in) {
        (Width::W8, 1) => {
            for x in 0..256u64 {
                let inp = [x, 0, 0, 0];
                if eval_program(orig, &inp) != eval_program(cand, &inp) {
                    return ProveResult::Counterexample(inp);
                }
            }
            return ProveResult::Proven;
        }
        (Width::W8, 2) => {
            for x in 0..256u64 {
                for y in 0..256u64 {
                    let inp = [x, y, 0, 0];
                    if eval_program(orig, &inp) != eval_program(cand, &inp) {
                        return ProveResult::Counterexample(inp);
                    }
                }
            }
            return ProveResult::Proven;
        }
        (Width::W16, 1) => {
            for x in 0..65_536u64 {
                let inp = [x, 0, 0, 0];
                if eval_program(orig, &inp) != eval_program(cand, &inp) {
                    return ProveResult::Counterexample(inp);
                }
            }
            return ProveResult::Proven;
        }
        _ => {}
    }

    // Full bit-blasted AIG miter + CDCL SAT proof.
    if is_past_deadline() {
        record_given_up();
        return ProveResult::Unknown;
    }
    let bits = w.bits() as usize;
    let mut aig = Aig::new();
    let mut in_bits: Vec<Vec<u32>> = Vec::with_capacity(n_in);
    for _ in 0..n_in {
        let mut bv = Vec::with_capacity(bits);
        for _ in 0..bits {
            bv.push(aig.new_input());
        }
        in_bits.push(bv);
    }

    let orig_bv = aig.blast_program(orig, &in_bits);
    let cand_bv = aig.blast_program(cand, &in_bits);

    // Miter: `diff = OR_{i=0..bits-1} (orig[i] ^ cand[i])`.
    let mut diff = LIT_FALSE;
    for i in 0..bits {
        let d = aig.xor(orig_bv[i], cand_bv[i]);
        diff = aig.or(diff, d);
        if diff == LIT_TRUE {
            break;
        }
    }

    if diff == LIT_FALSE {
        // Structurally collapsed to constant FALSE -> mathematically identical!
        return ProveResult::Proven;
    }
    if diff == LIT_TRUE {
        // Structurally collapsed to constant TRUE -> any input is a counterexample!
        let cex = [0u64; MAX_INPUTS];
        if eval_program(orig, &cex) != eval_program(cand, &cex) {
            return ProveResult::Counterexample(cex);
        }
        return ProveResult::Unknown;
    }

    // Tseitin CNF encoding of the reachable AIG cone of `diff`.
    if is_past_deadline() {
        record_given_up();
        return ProveResult::Unknown;
    }
    let (mut solver, aig_to_sat) = aig.to_cnf(diff);
    match solver.solve(conflict_budget) {
        SatResult::Unsat => ProveResult::Proven,
        SatResult::Sat => {
            let mut cex = [0u64; MAX_INPUTS];
            for (ii, bv) in in_bits.iter().enumerate() {
                let mut val = 0u64;
                for (bit, &aig_lit) in bv.iter().enumerate() {
                    let node_id = (aig_lit >> 1) as usize;
                    if let Some(&sat_var) = aig_to_sat.get(node_id).filter(|&&v| v != u32::MAX)
                        && solver.model_var(sat_var)
                    {
                        val |= 1u64 << bit;
                    }
                }
                cex[ii] = val & w.mask();
            }
            // Defensive double-check: confirm the extracted assignment really disagrees on concrete evaluation.
            if eval_program(orig, &cex) != eval_program(cand, &cex) {
                ProveResult::Counterexample(cex)
            } else {
                ProveResult::Unknown
            }
        }
        SatResult::Unknown => ProveResult::Unknown,
    }
}

// =================================================================================================
// Structurally Hashed And-Inverter Graph (AIG) + Exact Bitvector Bit-Blaster
// =================================================================================================

const LIT_FALSE: u32 = 0;
const LIT_TRUE: u32 = 1;

#[inline]
const fn lit_neg(l: u32) -> u32 {
    l ^ 1
}

#[derive(Clone, Copy)]
struct AigNode {
    /// `u32::MAX` denotes a primary input; otherwise left/right AIG literals of an AND gate.
    a: u32,
    b: u32,
}

struct Aig {
    nodes: Vec<AigNode>,
    strash: FxMap<(u32, u32), u32>,
}

impl Aig {
    fn new() -> Self {
        Self {
            nodes: vec![AigNode { a: 0, b: 0 }], // index 0 = constant false/true
            strash: FxMap::default(),
        }
    }

    fn new_input(&mut self) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(AigNode { a: u32::MAX, b: u32::MAX });
        id << 1
    }

    #[inline]
    fn and(&mut self, a: u32, b: u32) -> u32 {
        if a == LIT_FALSE || b == LIT_FALSE || a == lit_neg(b) {
            return LIT_FALSE;
        }
        if a == LIT_TRUE {
            return b;
        }
        if b == LIT_TRUE || a == b {
            return a;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&existing) = self.strash.get(&key) {
            return existing;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(AigNode { a: key.0, b: key.1 });
        let lit = id << 1;
        self.strash.insert(key, lit);
        lit
    }

    #[inline]
    fn or(&mut self, a: u32, b: u32) -> u32 {
        lit_neg(self.and(lit_neg(a), lit_neg(b)))
    }

    #[inline]
    fn xor(&mut self, a: u32, b: u32) -> u32 {
        if a == LIT_FALSE {
            return b;
        }
        if a == LIT_TRUE {
            return lit_neg(b);
        }
        if b == LIT_FALSE {
            return a;
        }
        if b == LIT_TRUE {
            return lit_neg(a);
        }
        if a == b {
            return LIT_FALSE;
        }
        if a == lit_neg(b) {
            return LIT_TRUE;
        }
        let x = self.and(a, lit_neg(b));
        let y = self.and(lit_neg(a), b);
        self.or(x, y)
    }

    #[inline]
    fn mux(&mut self, sel: u32, t: u32, f: u32) -> u32 {
        if sel == LIT_TRUE {
            return t;
        }
        if sel == LIT_FALSE {
            return f;
        }
        if t == f {
            return t;
        }
        if t == LIT_TRUE && f == LIT_FALSE {
            return sel;
        }
        if t == LIT_FALSE && f == LIT_TRUE {
            return lit_neg(sel);
        }
        let a = self.and(sel, t);
        let b = self.and(lit_neg(sel), f);
        self.or(a, b)
    }

    fn bv_const(&self, val: u64, bits: usize) -> Vec<u32> {
        (0..bits).map(|i| if ((val >> i) & 1) != 0 { LIT_TRUE } else { LIT_FALSE }).collect()
    }

    fn bv_not(&self, a: &[u32]) -> Vec<u32> {
        a.iter().map(|&l| lit_neg(l)).collect()
    }

    fn bv_add_carry(&mut self, a: &[u32], b: &[u32], mut carry: u32) -> (Vec<u32>, u32) {
        let bits = a.len();
        let mut out = Vec::with_capacity(bits);
        for i in 0..bits {
            let ax = a[i];
            let bx = b[i];
            let axb = self.xor(ax, bx);
            let sum = self.xor(axb, carry);
            let c1 = self.and(ax, bx);
            let c2 = self.and(axb, carry);
            carry = self.or(c1, c2);
            out.push(sum);
        }
        (out, carry)
    }

    fn bv_add(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        self.bv_add_carry(a, b, LIT_FALSE).0
    }

    fn bv_sub(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let nb = self.bv_not(b);
        self.bv_add_carry(a, &nb, LIT_TRUE).0
    }

    fn bv_neg(&mut self, a: &[u32]) -> Vec<u32> {
        let na = self.bv_not(a);
        let zero = vec![LIT_FALSE; a.len()];
        self.bv_add_carry(&na, &zero, LIT_TRUE).0
    }

    fn bv_mul(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let mut acc = vec![LIT_FALSE; bits];
        for i in 0..bits {
            let bi = b[i];
            if bi == LIT_FALSE {
                continue;
            }
            let mut partial = vec![LIT_FALSE; bits];
            for j in 0..(bits - i) {
                partial[i + j] = self.and(a[j], bi);
            }
            acc = self.bv_add(&acc, &partial);
        }
        acc
    }

    fn bv_shl_imm(&self, a: &[u32], s: usize) -> Vec<u32> {
        let bits = a.len();
        let mut out = vec![LIT_FALSE; bits];
        for i in s..bits {
            out[i] = a[i - s];
        }
        out
    }

    fn bv_lsr_imm(&self, a: &[u32], s: usize) -> Vec<u32> {
        let bits = a.len();
        let mut out = vec![LIT_FALSE; bits];
        for i in 0..(bits - s) {
            out[i] = a[i + s];
        }
        out
    }

    fn bv_asr_imm(&self, a: &[u32], s: usize) -> Vec<u32> {
        let bits = a.len();
        let sign = a[bits - 1];
        let mut out = vec![sign; bits];
        for i in 0..(bits - s) {
            out[i] = a[i + s];
        }
        out
    }

    fn bv_ror_imm(&self, a: &[u32], s: usize) -> Vec<u32> {
        let bits = a.len();
        let s = s % bits;
        let mut out = vec![LIT_FALSE; bits];
        for i in 0..bits {
            out[i] = a[(i + s) % bits];
        }
        out
    }

    fn bv_barrel_shift(&mut self, a: &[u32], b: &[u32], kind: u8) -> Vec<u32> {
        let bits = a.len();
        let log_w = bits.trailing_zeros() as usize;
        let mut cur = a.to_vec();
        for stage in 0..log_w {
            let sel = b[stage];
            let step = 1usize << stage;
            let shifted = match kind {
                op::LSL => self.bv_shl_imm(&cur, step),
                op::LSR => self.bv_lsr_imm(&cur, step),
                op::ASR => self.bv_asr_imm(&cur, step),
                _ => self.bv_ror_imm(&cur, step),
            };
            let mut next = Vec::with_capacity(bits);
            for i in 0..bits {
                next.push(self.mux(sel, shifted[i], cur[i]));
            }
            cur = next;
        }
        cur
    }

    fn bv_clz(&mut self, a: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let cnt_bits = (bits.trailing_zeros() as usize) + 1;
        let mut count = vec![LIT_FALSE; cnt_bits];
        let mut seen_one = LIT_FALSE;
        for &bit in a.iter().rev() {
            seen_one = self.or(seen_one, bit);
            let mut carry = lit_neg(seen_one);
            for c in &mut count {
                let sum = self.xor(*c, carry);
                carry = self.and(*c, carry);
                *c = sum;
            }
        }
        let mut out = vec![LIT_FALSE; bits];
        for (i, &c) in count.iter().enumerate().take(bits) {
            out[i] = c;
        }
        out
    }

    fn bv_or_reduce(&mut self, a: &[u32]) -> u32 {
        let mut r = LIT_FALSE;
        for &bit in a {
            r = self.or(r, bit);
        }
        r
    }

    fn bv_eq(&mut self, a: &[u32], b: &[u32]) -> u32 {
        let mut diff = LIT_FALSE;
        for i in 0..a.len() {
            let x = self.xor(a[i], b[i]);
            diff = self.or(diff, x);
        }
        lit_neg(diff)
    }

    fn bv_ult(&mut self, a: &[u32], b: &[u32]) -> u32 {
        let nb = self.bv_not(b);
        let (_, carry_out) = self.bv_add_carry(a, &nb, LIT_TRUE);
        lit_neg(carry_out)
    }

    fn bv_slt(&mut self, a: &[u32], b: &[u32]) -> u32 {
        let mut af = a.to_vec();
        let mut bf = b.to_vec();
        let msb = a.len() - 1;
        af[msb] = lit_neg(af[msb]);
        bf[msb] = lit_neg(bf[msb]);
        self.bv_ult(&af, &bf)
    }

    fn bv_bool(&self, bit: u32, bits: usize) -> Vec<u32> {
        let mut out = vec![LIT_FALSE; bits];
        out[0] = bit;
        out
    }

    fn bv_mux(&mut self, sel: u32, t: &[u32], f: &[u32]) -> Vec<u32> {
        (0..t.len()).map(|i| self.mux(sel, t[i], f[i])).collect()
    }

    fn blast_inst(&mut self, inst: &Inst, regs: &[Vec<u32>], w: Width) -> Vec<u32> {
        let bits = w.bits() as usize;
        let sm = w.shift_mask() as usize;
        let ra = &regs[inst.a as usize];
        let rb = regs.get(inst.b as usize);
        let rc = regs.get(inst.c as usize);
        match inst.op {
            op::NOP => vec![LIT_FALSE; bits],
            op::CONST => self.bv_const(inst.imm & w.mask(), bits),
            op::COPY => ra.clone(),
            op::ADD => self.bv_add(ra, rb.unwrap()),
            op::SUB => self.bv_sub(ra, rb.unwrap()),
            op::MUL => self.bv_mul(ra, rb.unwrap()),
            op::AND => {
                let rb = rb.unwrap();
                (0..bits).map(|i| self.and(ra[i], rb[i])).collect()
            }
            op::OR => {
                let rb = rb.unwrap();
                (0..bits).map(|i| self.or(ra[i], rb[i])).collect()
            }
            op::XOR => {
                let rb = rb.unwrap();
                (0..bits).map(|i| self.xor(ra[i], rb[i])).collect()
            }
            op::BIC => {
                let rb = rb.unwrap();
                (0..bits).map(|i| self.and(ra[i], lit_neg(rb[i]))).collect()
            }
            op::ORN => {
                let rb = rb.unwrap();
                (0..bits).map(|i| self.or(ra[i], lit_neg(rb[i]))).collect()
            }
            op::EON => {
                let rb = rb.unwrap();
                (0..bits).map(|i| self.xor(ra[i], lit_neg(rb[i]))).collect()
            }
            op::LSL | op::LSR | op::ASR | op::ROR => self.bv_barrel_shift(ra, rb.unwrap(), inst.op),
            op::NEG => self.bv_neg(ra),
            op::MVN => self.bv_not(ra),
            op::CLZ => self.bv_clz(ra),
            op::RBIT => ra.iter().copied().rev().collect(),
            op::REV => {
                let n_bytes = bits / 8;
                let mut out = vec![LIT_FALSE; bits];
                for byte in 0..n_bytes {
                    let src_byte = n_bytes - 1 - byte;
                    for b in 0..8 {
                        out[byte * 8 + b] = ra[src_byte * 8 + b];
                    }
                }
                out
            }
            op::MADD => {
                let prod = self.bv_mul(ra, rb.unwrap());
                self.bv_add(rc.unwrap(), &prod)
            }
            op::MSUB => {
                let prod = self.bv_mul(ra, rb.unwrap());
                self.bv_sub(rc.unwrap(), &prod)
            }
            op::CMP_EQ => {
                let b = self.bv_eq(ra, rb.unwrap());
                self.bv_bool(b, bits)
            }
            op::CMP_NE => {
                let b = lit_neg(self.bv_eq(ra, rb.unwrap()));
                self.bv_bool(b, bits)
            }
            op::CMP_SLT => {
                let b = self.bv_slt(ra, rb.unwrap());
                self.bv_bool(b, bits)
            }
            op::CMP_ULT => {
                let b = self.bv_ult(ra, rb.unwrap());
                self.bv_bool(b, bits)
            }
            op::CMP_SLE => {
                let b = lit_neg(self.bv_slt(rb.unwrap(), ra));
                self.bv_bool(b, bits)
            }
            op::CMP_ULE => {
                let b = lit_neg(self.bv_ult(rb.unwrap(), ra));
                self.bv_bool(b, bits)
            }
            op::CSEL => {
                let sel = self.bv_or_reduce(ra);
                self.bv_mux(sel, rb.unwrap(), rc.unwrap())
            }
            op::CSINC => {
                let sel = self.bv_or_reduce(ra);
                let one = self.bv_const(1, bits);
                let c_inc = self.bv_add(rc.unwrap(), &one);
                self.bv_mux(sel, rb.unwrap(), &c_inc)
            }
            op::CSINV => {
                let sel = self.bv_or_reduce(ra);
                let c_inv = self.bv_not(rc.unwrap());
                self.bv_mux(sel, rb.unwrap(), &c_inv)
            }
            op::CSNEG => {
                let sel = self.bv_or_reduce(ra);
                let c_neg = self.bv_neg(rc.unwrap());
                self.bv_mux(sel, rb.unwrap(), &c_neg)
            }
            op::ADD_IMM => {
                let k = self.bv_const(inst.imm & w.mask(), bits);
                self.bv_add(ra, &k)
            }
            op::SUB_IMM => {
                let k = self.bv_const(inst.imm & w.mask(), bits);
                self.bv_sub(ra, &k)
            }
            op::AND_IMM => {
                let k = self.bv_const(inst.imm & w.mask(), bits);
                (0..bits).map(|i| self.and(ra[i], k[i])).collect()
            }
            op::OR_IMM => {
                let k = self.bv_const(inst.imm & w.mask(), bits);
                (0..bits).map(|i| self.or(ra[i], k[i])).collect()
            }
            op::XOR_IMM => {
                let k = self.bv_const(inst.imm & w.mask(), bits);
                (0..bits).map(|i| self.xor(ra[i], k[i])).collect()
            }
            op::LSL_IMM => self.bv_shl_imm(ra, (inst.imm as usize) & sm),
            op::LSR_IMM => self.bv_lsr_imm(ra, (inst.imm as usize) & sm),
            op::ASR_IMM => self.bv_asr_imm(ra, (inst.imm as usize) & sm),
            op::ROR_IMM => self.bv_ror_imm(ra, (inst.imm as usize) & sm),
            op::UBFX => {
                let lsb = (inst.b as usize).min(bits - 1);
                let fw = (inst.c as usize).clamp(1, bits - lsb);
                let mut out = vec![LIT_FALSE; bits];
                for i in 0..fw {
                    out[i] = ra[lsb + i];
                }
                out
            }
            op::SBFX => {
                let lsb = (inst.b as usize).min(bits - 1);
                let fw = (inst.c as usize).clamp(1, bits - lsb);
                let sign = ra[lsb + fw - 1];
                let mut out = vec![sign; bits];
                for i in 0..fw {
                    out[i] = ra[lsb + i];
                }
                out
            }
            op::CMP_SGE0 => self.bv_bool(lit_neg(ra[bits - 1]), bits),
            op::CMP_EQ0 => {
                let any = self.bv_or_reduce(ra);
                self.bv_bool(lit_neg(any), bits)
            }
            op::ADD_LSL | op::ADD_LSR | op::SUB_LSL | op::SUB_LSR | op::AND_LSL | op::AND_LSR | op::OR_LSL
            | op::OR_LSR | op::XOR_LSL | op::XOR_LSR => {
                let s = (inst.c as usize) & sm;
                let rb = rb.unwrap();
                let sb = if matches!(inst.op, op::ADD_LSL | op::SUB_LSL | op::AND_LSL | op::OR_LSL | op::XOR_LSL) {
                    self.bv_shl_imm(rb, s)
                } else {
                    self.bv_lsr_imm(rb, s)
                };
                match inst.op {
                    op::ADD_LSL | op::ADD_LSR => self.bv_add(ra, &sb),
                    op::SUB_LSL | op::SUB_LSR => self.bv_sub(ra, &sb),
                    op::AND_LSL | op::AND_LSR => (0..bits).map(|i| self.and(ra[i], sb[i])).collect(),
                    op::OR_LSL | op::OR_LSR => (0..bits).map(|i| self.or(ra[i], sb[i])).collect(),
                    _ => (0..bits).map(|i| self.xor(ra[i], sb[i])).collect(),
                }
            }
            _ => vec![LIT_FALSE; bits],
        }
    }

    fn blast_program(&mut self, prog: &Program, in_bits: &[Vec<u32>]) -> Vec<u32> {
        let mut regs: Vec<Vec<u32>> = in_bits.to_vec();
        for inst in &prog.insts {
            let bv = self.blast_inst(inst, &regs, prog.width);
            regs.push(bv);
        }
        regs[prog.out_reg as usize].clone()
    }

    /// Tseitin-encodes the cone of influence of `root_lit` into a fresh `CdclSolver`.
    fn to_cnf(&self, root_lit: u32) -> (CdclSolver, Vec<u32>) {
        let n_nodes = self.nodes.len();
        let mut aig_to_sat = vec![u32::MAX; n_nodes];
        let mut order: Vec<usize> = Vec::new();
        let mut stack = vec![(root_lit >> 1) as usize];
        let mut visited = vec![false; n_nodes];

        while let Some(id) = stack.pop() {
            if id == 0 || visited[id] {
                continue;
            }
            visited[id] = true;
            order.push(id);
            let node = self.nodes[id];
            if node.a != u32::MAX {
                let la = (node.a >> 1) as usize;
                let lb = (node.b >> 1) as usize;
                if la != 0 && !visited[la] {
                    stack.push(la);
                }
                if lb != 0 && !visited[lb] {
                    stack.push(lb);
                }
            }
        }

        let mut next_var = 0u32;
        for &id in &order {
            aig_to_sat[id] = next_var;
            next_var += 1;
        }
        let mut solver = CdclSolver::new(next_var as usize);
        let map_lit = |aig_lit: u32, map: &[u32]| -> u32 {
            let v = map[(aig_lit >> 1) as usize];
            (v << 1) | (aig_lit & 1)
        };

        for &id in &order {
            let node = self.nodes[id];
            if node.a == u32::MAX {
                continue; // primary input
            }
            let y = aig_to_sat[id] << 1;
            let a = map_lit(node.a, &aig_to_sat);
            let b = map_lit(node.b, &aig_to_sat);
            // y <-> (a & b)
            solver.add_clause(vec![lit_neg(y), a]);
            solver.add_clause(vec![lit_neg(y), b]);
            solver.add_clause(vec![y, lit_neg(a), lit_neg(b)]);
        }

        // Assert miter root is true.
        let r = map_lit(root_lit, &aig_to_sat);
        solver.add_clause(vec![r]);
        (solver, aig_to_sat)
    }
}

// =================================================================================================
// Pure-Rust 2-Watched-Literal + VSIDS + 1-UIP + Luby-Restart CDCL SAT Solver
// =================================================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum SatResult {
    Sat,
    Unsat,
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Val {
    Undef = 0,
    True = 1,
    False = 2,
}

#[derive(Clone, Copy)]
struct Watcher {
    clause: u32,
    blocker: u32,
}

struct CdclSolver {
    n_vars: usize,
    clauses: Vec<Vec<u32>>,
    watches: Vec<Vec<Watcher>>,
    vals: Vec<Val>,
    level: Vec<u32>,
    reason: Vec<u32>, // u32::MAX = decision
    saved_phase: Vec<bool>,
    trail: Vec<u32>,
    trail_lim: Vec<usize>,
    qhead: usize,
    // VSIDS activity + binary max-heap
    activity: Vec<f64>,
    var_inc: f64,
    heap: Vec<u32>,
    heap_pos: Vec<u32>, // u32::MAX = not in heap
    seen: Vec<bool>,
    unsat: bool,
}

impl CdclSolver {
    fn new(n_vars: usize) -> Self {
        let mut heap = Vec::with_capacity(n_vars);
        let mut heap_pos = vec![u32::MAX; n_vars];
        for v in 0..n_vars {
            heap.push(v as u32);
            heap_pos[v] = v as u32;
        }
        Self {
            n_vars,
            clauses: Vec::new(),
            watches: vec![Vec::new(); n_vars * 2],
            vals: vec![Val::Undef; n_vars],
            level: vec![0; n_vars],
            reason: vec![u32::MAX; n_vars],
            saved_phase: vec![false; n_vars],
            trail: Vec::with_capacity(n_vars),
            trail_lim: Vec::new(),
            qhead: 0,
            activity: vec![0.0; n_vars],
            var_inc: 1.0,
            heap,
            heap_pos,
            seen: vec![false; n_vars],
            unsat: false,
        }
    }

    #[inline]
    fn lit_val_in(vals: &[Val], lit: u32) -> Val {
        let v = vals[(lit >> 1) as usize];
        if v == Val::Undef {
            return Val::Undef;
        }
        let is_neg = (lit & 1) != 0;
        match (v, is_neg) {
            (Val::True, false) | (Val::False, true) => Val::True,
            _ => Val::False,
        }
    }

    #[inline]
    fn lit_val(&self, lit: u32) -> Val {
        Self::lit_val_in(&self.vals, lit)
    }

    #[inline]
    fn model_var(&self, v: u32) -> bool {
        self.vals[v as usize] == Val::True
    }

    #[inline]
    fn cur_level(&self) -> u32 {
        self.trail_lim.len() as u32
    }

    fn add_clause(&mut self, mut lits: Vec<u32>) {
        if self.unsat {
            return;
        }
        lits.sort_unstable();
        lits.dedup();
        // Check for tautology (`x | !x`).
        for i in 1..lits.len() {
            if lits[i] == (lits[i - 1] ^ 1) {
                return;
            }
        }
        // Filter already-false level-0 literals, skip if any is true.
        let mut j = 0;
        for i in 0..lits.len() {
            match self.lit_val(lits[i]) {
                Val::True => return,
                Val::False => {}
                Val::Undef => {
                    lits[j] = lits[i];
                    j += 1;
                }
            }
        }
        lits.truncate(j);
        if lits.is_empty() {
            self.unsat = true;
            return;
        }
        if lits.len() == 1 {
            if !self.enqueue(lits[0], u32::MAX) {
                self.unsat = true;
            }
            return;
        }
        let ci = self.clauses.len() as u32;
        let l0 = lits[0];
        let l1 = lits[1];
        self.clauses.push(lits);
        self.watches[l0 as usize].push(Watcher { clause: ci, blocker: l1 });
        self.watches[l1 as usize].push(Watcher { clause: ci, blocker: l0 });
    }

    fn enqueue(&mut self, lit: u32, reason: u32) -> bool {
        match self.lit_val(lit) {
            Val::True => true,
            Val::False => false,
            Val::Undef => {
                let v = (lit >> 1) as usize;
                self.vals[v] = if (lit & 1) == 0 { Val::True } else { Val::False };
                self.saved_phase[v] = (lit & 1) == 0;
                self.level[v] = self.cur_level();
                self.reason[v] = reason;
                self.trail.push(lit);
                true
            }
        }
    }

    fn propagate(&mut self) -> Option<u32> {
        while self.qhead < self.trail.len() {
            let p = self.trail[self.qhead];
            self.qhead += 1;
            let false_lit = p ^ 1;
            let mut ws = std::mem::take(&mut self.watches[false_lit as usize]);
            let mut i = 0;
            let mut j = 0;
            let mut conflict = None;

            while i < ws.len() {
                let w = ws[i];
                if self.lit_val(w.blocker) == Val::True {
                    ws[j] = w;
                    j += 1;
                    i += 1;
                    continue;
                }
                let ci = w.clause as usize;
                let c = &mut self.clauses[ci];
                if c[0] == false_lit {
                    c.swap(0, 1);
                }
                let first = c[0];
                let new_w = Watcher { clause: w.clause, blocker: first };
                if first != w.blocker && Self::lit_val_in(&self.vals, first) == Val::True {
                    ws[j] = new_w;
                    j += 1;
                    i += 1;
                    continue;
                }
                // Search for replacement watch in c[2..].
                let mut found = false;
                for k in 2..c.len() {
                    let ck = c[k];
                    if Self::lit_val_in(&self.vals, ck) != Val::False {
                        c.swap(1, k);
                        self.watches[ck as usize].push(new_w);
                        found = true;
                        break;
                    }
                }
                if found {
                    i += 1;
                    continue;
                }
                ws[j] = new_w;
                j += 1;
                i += 1;
                if self.lit_val(first) == Val::False {
                    conflict = Some(w.clause);
                    // Copy remaining watches unchanged.
                    while i < ws.len() {
                        ws[j] = ws[i];
                        j += 1;
                        i += 1;
                    }
                    break;
                } else {
                    self.enqueue(first, w.clause);
                }
            }
            ws.truncate(j);
            self.watches[false_lit as usize] = ws;
            if conflict.is_some() {
                return conflict;
            }
        }
        None
    }

    fn backtrack(&mut self, target_level: u32) {
        if self.cur_level() <= target_level {
            return;
        }
        let lim = self.trail_lim[target_level as usize];
        while self.trail.len() > lim {
            let lit = self.trail.pop().unwrap();
            let v = (lit >> 1) as usize;
            self.vals[v] = Val::Undef;
            self.reason[v] = u32::MAX;
            self.heap_insert(v as u32);
        }
        self.trail_lim.truncate(target_level as usize);
        self.qhead = self.trail.len();
    }

    fn bump_var(&mut self, v: u32) {
        let vi = v as usize;
        self.activity[vi] += self.var_inc;
        if self.activity[vi] > 1e100 {
            for a in &mut self.activity {
                *a *= 1e-100;
            }
            self.var_inc *= 1e-100;
        }
        if self.heap_pos[vi] != u32::MAX {
            self.heap_sift_up(self.heap_pos[vi] as usize);
        }
    }

    fn heap_insert(&mut self, v: u32) {
        if self.heap_pos[v as usize] != u32::MAX {
            return;
        }
        let pos = self.heap.len();
        self.heap.push(v);
        self.heap_pos[v as usize] = pos as u32;
        self.heap_sift_up(pos);
    }

    fn heap_sift_up(&mut self, mut pos: usize) {
        let v = self.heap[pos];
        let act = self.activity[v as usize];
        while pos > 0 {
            let parent = (pos - 1) >> 1;
            let pv = self.heap[parent];
            if self.activity[pv as usize] >= act {
                break;
            }
            self.heap[pos] = pv;
            self.heap_pos[pv as usize] = pos as u32;
            pos = parent;
        }
        self.heap[pos] = v;
        self.heap_pos[v as usize] = pos as u32;
    }

    fn heap_pop(&mut self) -> Option<u32> {
        let top = *self.heap.first()?;
        self.heap_pos[top as usize] = u32::MAX;
        let last = self.heap.pop().unwrap();
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.heap_pos[last as usize] = 0;
            let mut pos = 0;
            let len = self.heap.len();
            let act = self.activity[last as usize];
            loop {
                let left = (pos << 1) + 1;
                if left >= len {
                    break;
                }
                let right = left + 1;
                let best = if right < len && self.activity[self.heap[right] as usize] > self.activity[self.heap[left] as usize] {
                    right
                } else {
                    left
                };
                if act >= self.activity[self.heap[best] as usize] {
                    break;
                }
                let bv = self.heap[best];
                self.heap[pos] = bv;
                self.heap_pos[bv as usize] = pos as u32;
                pos = best;
            }
            self.heap[pos] = last;
            self.heap_pos[last as usize] = pos as u32;
        }
        Some(top)
    }

    fn pick_decision(&mut self) -> Option<u32> {
        while let Some(v) = self.heap_pop() {
            if self.vals[v as usize] == Val::Undef {
                let sign = u32::from(!self.saved_phase[v as usize]);
                return Some((v << 1) | sign);
            }
        }
        None
    }

    /// 1-UIP conflict analysis: returns `(learnt_clause, backtrack_level)`.
    fn analyze(&mut self, mut confl: u32) -> (Vec<u32>, u32) {
        let cur = self.cur_level();
        let mut learnt = vec![0u32]; // slot 0 reserved for asserting literal
        let mut path_c = 0u32;
        let mut p = u32::MAX;
        let mut idx = self.trail.len();
        let mut to_clear: Vec<usize> = Vec::new();

        loop {
            let start = usize::from(p != u32::MAX);
            // Copy clause slice indices to avoid borrow conflict with `bump_var`.
            let cl_len = self.clauses[confl as usize].len();
            for k in start..cl_len {
                let q = self.clauses[confl as usize][k];
                let v = (q >> 1) as usize;
                if !self.seen[v] && self.level[v] > 0 {
                    self.seen[v] = true;
                    to_clear.push(v);
                    self.bump_var(v as u32);
                    if self.level[v] == cur {
                        path_c += 1;
                    } else {
                        learnt.push(q);
                    }
                }
            }
            loop {
                idx -= 1;
                p = self.trail[idx];
                if self.seen[(p >> 1) as usize] {
                    break;
                }
            }
            let pv = (p >> 1) as usize;
            self.seen[pv] = false;
            path_c -= 1;
            if path_c == 0 {
                learnt[0] = p ^ 1;
                break;
            }
            confl = self.reason[pv];
            debug_assert_ne!(confl, u32::MAX);
        }

        for v in to_clear {
            self.seen[v] = false;
        }

        let bt_level = if learnt.len() == 1 {
            0
        } else {
            let mut max_i = 1;
            let mut max_l = self.level[(learnt[1] >> 1) as usize];
            for i in 2..learnt.len() {
                let l = self.level[(learnt[i] >> 1) as usize];
                if l > max_l {
                    max_l = l;
                    max_i = i;
                }
            }
            learnt.swap(1, max_i);
            max_l
        };

        self.var_inc *= 1.0 / 0.95;
        (learnt, bt_level)
    }

    fn solve(&mut self, conflict_budget: u32) -> SatResult {
        if self.unsat {
            return SatResult::Unsat;
        }
        let mut total_conflicts = 0u32;
        let mut restart_conflicts = 0u32;
        let mut restart_idx = 1u32;
        let mut restart_lim = luby(restart_idx) * 100;
        let until = PROOFS_UNTIL.get();
        if until.is_some_and(|t| std::time::Instant::now() >= t) {
            record_given_up();
            return SatResult::Unknown;
        }
        let mut steps = 0u32;

        loop {
            steps = steps.wrapping_add(1);
            if (steps & 31) == 0 && until.is_some_and(|t| std::time::Instant::now() >= t) {
                record_given_up();
                return SatResult::Unknown;
            }
            if let Some(confl) = self.propagate() {
                total_conflicts += 1;
                restart_conflicts += 1;
                if self.cur_level() == 0 {
                    return SatResult::Unsat;
                }
                if total_conflicts >= conflict_budget {
                    return SatResult::Unknown;
                }
                let (learnt, bt_level) = self.analyze(confl);
                self.backtrack(bt_level);
                let uip = learnt[0];
                if learnt.len() == 1 {
                    if !self.enqueue(uip, u32::MAX) {
                        return SatResult::Unsat;
                    }
                } else {
                    let ci = self.clauses.len() as u32;
                    let l1 = learnt[1];
                    self.clauses.push(learnt);
                    self.watches[uip as usize].push(Watcher { clause: ci, blocker: l1 });
                    self.watches[l1 as usize].push(Watcher { clause: ci, blocker: uip });
                    self.enqueue(uip, ci);
                }
                if restart_conflicts >= restart_lim {
                    restart_conflicts = 0;
                    restart_idx += 1;
                    restart_lim = luby(restart_idx) * 100;
                    self.backtrack(0);
                }
            } else {
                let Some(dec) = self.pick_decision() else {
                    debug_assert!(self.vals.iter().take(self.n_vars).all(|&v| v != Val::Undef));
                    return SatResult::Sat;
                };
                self.trail_lim.push(self.trail.len());
                self.enqueue(dec, u32::MAX);
            }
        }
    }
}

/// Standard Luby restart sequence (1-indexed: 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, ...).
fn luby(mut i: u32) -> u32 {
    let mut size = 1u32;
    let mut seq = 0u32;
    while size < i + 1 {
        seq += 1;
        size = 2 * size + 1;
    }
    while size - 1 != i {
        size = (size - 1) >> 1;
        seq -= 1;
        i %= size;
    }
    1u32 << seq
}

// =================================================================================================
// Wave 65 Extended 128-Op ARM64 + 128-Bit NEON SIMD AIG Bit-Blaster & Tiered CEGIS SAT Prover
// =================================================================================================

/// Maximum inputs supported by [`prove_super_raw`] (matches `isa::MAX_SUPER_INPUTS`).
pub const MAX_RAW_SUPER_INPUTS: usize = 8;

/// Raw opcode-discriminant instruction matching `isa::SuperInst` 1:1 (`op` in `0..=127`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawSuperInst {
    pub op: u8,
    pub a: u8,
    pub b: u8,
    pub c: u8,
    pub imm: u64,
    pub imm_hi: u64,
}

/// Result of a formal equivalence proof on two 128-op ARM64 / 128-bit NEON programs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RawSuperProveResult {
    /// Formally proven `orig(x) == cand(x)` across ALL `2^(bits * n_inputs)` inputs (`UNSAT`).
    Proven,
    /// Disproven: exact `(lo, hi)` counterexample assignment for up to 8 inputs.
    Counterexample([(u64, u64); MAX_RAW_SUPER_INPUTS]),
    /// Conflict budget exhausted or unsupported/invalid program (MUST be rejected!).
    Unknown,
}

#[inline]
fn raw_ty_bits(ty_id: u8) -> Option<usize> {
    match ty_id {
        0 => Some(8),
        1 => Some(16),
        2 => Some(32),
        3 => Some(64),
        4 => Some(128),
        _ => None,
    }
}

/// Returns `true` if every instruction in `insts` is purely width-polymorphic so a fast 8-bit/16-bit
/// bit-blasted pre-check can safely accelerate disproof before running full 32/64-bit proof.
/// (NOTE: `Proven` is NEVER returned from a narrow tier — only from the exact target width!)
fn is_width_polymorphic(insts: &[RawSuperInst]) -> bool {
    for inst in insts {
        match inst.op {
            // Ops whose exact semantics depend on bit-width constants/lanes/shifts:
            0 | 2 | 4 | 5 | 6 | 7 | 8 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 64..=79 => {}
            1 => {
                // Only width-polymorphic for tiny constants `0..=15` or all-ones.
                if inst.imm > 15 && inst.imm != u64::MAX {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Bit-width-tiered formal equivalence check (`8b` fast disproof when width-polymorphic -> exact full-width
/// AIG + 1-UIP CDCL SAT proof). `Proven` is returned ONLY after full-width formal `UNSAT`!
pub fn prove_super_raw_tiered(
    ty_id: u8,
    n_inputs: u8,
    orig_insts: &[RawSuperInst],
    orig_out: u8,
    cand_insts: &[RawSuperInst],
    cand_out: u8,
    conflict_budget: u32,
) -> RawSuperProveResult {
    if is_past_deadline() {
        record_given_up();
        return RawSuperProveResult::Unknown;
    }
    // Fast 8-bit disproof pre-filter for wide `I32`/`I64` width-polymorphic programs (saves massive SAT work on bugs!).
    if matches!(ty_id, 2 | 3) && is_width_polymorphic(orig_insts) && is_width_polymorphic(cand_insts) {
        if let RawSuperProveResult::Counterexample(narrow_cex) =
            prove_super_raw(0, n_inputs, orig_insts, orig_out, cand_insts, cand_out, (conflict_budget / 8).max(1000))
        {
            // Keep narrowing hint only to trigger full-width verification (caller verifies concretely on `orig`/`cand`).
            let full = prove_super_raw(ty_id, n_inputs, orig_insts, orig_out, cand_insts, cand_out, conflict_budget);
            return match full {
                RawSuperProveResult::Unknown => RawSuperProveResult::Counterexample(narrow_cex),
                other => other,
            };
        }
    }
    prove_super_raw(ty_id, n_inputs, orig_insts, orig_out, cand_insts, cand_out, conflict_budget)
}

/// Formally checks whether two 128-op ARM64 / 128-bit NEON programs (`ty_id`: `0=I8, 1=I16, 2=I32, 3=I64, 4=V128`)
/// compute the exact same function on ALL `2^(bits * n_inputs)` inputs via bit-blasted AIG + 1-UIP CDCL SAT.
pub fn prove_super_raw(
    ty_id: u8,
    n_inputs: u8,
    orig_insts: &[RawSuperInst],
    orig_out: u8,
    cand_insts: &[RawSuperInst],
    cand_out: u8,
    conflict_budget: u32,
) -> RawSuperProveResult {
    let Some(bits) = raw_ty_bits(ty_id) else {
        return RawSuperProveResult::Unknown;
    };
    let n_in = n_inputs as usize;
    if n_in > MAX_RAW_SUPER_INPUTS {
        return RawSuperProveResult::Unknown;
    }
    if (orig_out as usize) >= n_in + orig_insts.len() || (cand_out as usize) >= n_in + cand_insts.len() {
        return RawSuperProveResult::Unknown;
    }
    if is_past_deadline() {
        record_given_up();
        return RawSuperProveResult::Unknown;
    }

    let mut aig = Aig::new();
    let mut in_bits: Vec<Vec<u32>> = Vec::with_capacity(n_in);
    for _ in 0..n_in {
        let mut bv = Vec::with_capacity(bits);
        for _ in 0..bits {
            bv.push(aig.new_input());
        }
        in_bits.push(bv);
    }

    let Some(orig_bv) = aig.blast_super_prog(orig_insts, orig_out, &in_bits, bits) else {
        return RawSuperProveResult::Unknown;
    };
    let Some(cand_bv) = aig.blast_super_prog(cand_insts, cand_out, &in_bits, bits) else {
        return RawSuperProveResult::Unknown;
    };

    let mut diff = LIT_FALSE;
    for i in 0..bits {
        let d = aig.xor(orig_bv[i], cand_bv[i]);
        diff = aig.or(diff, d);
        if diff == LIT_TRUE {
            break;
        }
    }

    if diff == LIT_FALSE {
        return RawSuperProveResult::Proven;
    }
    if diff == LIT_TRUE {
        return RawSuperProveResult::Counterexample([(0, 0); MAX_RAW_SUPER_INPUTS]);
    }

    if is_past_deadline() {
        record_given_up();
        return RawSuperProveResult::Unknown;
    }
    let (mut solver, aig_to_sat) = aig.to_cnf(diff);
    match solver.solve(conflict_budget) {
        SatResult::Unsat => RawSuperProveResult::Proven,
        SatResult::Sat => {
            let mut cex = [(0u64, 0u64); MAX_RAW_SUPER_INPUTS];
            for (ii, bv) in in_bits.iter().enumerate() {
                let (mut lo, mut hi) = (0u64, 0u64);
                for (bit, &aig_lit) in bv.iter().enumerate() {
                    let node_id = (aig_lit >> 1) as usize;
                    if let Some(&sat_var) = aig_to_sat.get(node_id).filter(|&&v| v != u32::MAX)
                        && solver.model_var(sat_var)
                    {
                        if bit < 64 {
                            lo |= 1u64 << bit;
                        } else {
                            hi |= 1u64 << (bit - 64);
                        }
                    }
                }
                cex[ii] = (lo, hi);
            }
            RawSuperProveResult::Counterexample(cex)
        }
        SatResult::Unknown => RawSuperProveResult::Unknown,
    }
}

impl Aig {
    fn bv_const128(&self, lo: u64, hi: u64, bits: usize) -> Vec<u32> {
        (0..bits)
            .map(|i| {
                let b = if i < 64 { (lo >> i) & 1 } else { (hi >> (i - 64)) & 1 };
                if b != 0 { LIT_TRUE } else { LIT_FALSE }
            })
            .collect()
    }

    fn bv_mul_high(&mut self, a: &[u32], b: &[u32], signed: bool) -> Vec<u32> {
        let bits = a.len();
        let w2 = bits * 2;
        let sa = if signed { a[bits - 1] } else { LIT_FALSE };
        let sb = if signed { b[bits - 1] } else { LIT_FALSE };
        let mut ea = Vec::with_capacity(w2);
        let mut eb = Vec::with_capacity(w2);
        ea.extend_from_slice(a);
        ea.resize(w2, sa);
        eb.extend_from_slice(b);
        eb.resize(w2, sb);
        let prod = self.bv_mul(&ea, &eb);
        prod[bits..w2].to_vec()
    }

    /// Exact unsigned restoring binary division/remainder (`b == 0 -> q = 0, r = a`, matching ARM64 `udiv`).
    fn bv_udiv_urem_core(&mut self, a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let bits = a.len();
        let nb = self.bv_not(b);
        let mut rem = vec![LIT_FALSE; bits];
        let mut q = vec![LIT_FALSE; bits];
        for i in (0..bits).rev() {
            let top = rem[bits - 1];
            let mut rem_next = Vec::with_capacity(bits);
            rem_next.push(a[i]);
            rem_next.extend_from_slice(&rem[..bits - 1]);
            let (diff, carry_out) = self.bv_add_carry(&rem_next, &nb, LIT_TRUE);
            let ge = self.or(top, carry_out);
            q[i] = ge;
            rem = self.bv_mux(ge, &diff, &rem_next);
        }
        (q, rem)
    }

    fn bv_udiv_urem(&mut self, a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let bits = a.len();
        let (q, r) = self.bv_udiv_urem_core(a, b);
        let b_zero = lit_neg(self.bv_or_reduce(b));
        let zero = vec![LIT_FALSE; bits];
        (self.bv_mux(b_zero, &zero, &q), self.bv_mux(b_zero, a, &r))
    }

    /// Exact signed division/remainder (`b == 0 -> q = 0, r = a`; `MIN / -1 -> q = MIN, r = 0`, matching ARM64 `sdiv`).
    fn bv_sdiv_srem(&mut self, a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let bits = a.len();
        let a_neg = a[bits - 1];
        let b_neg = b[bits - 1];
        let neg_a = self.bv_neg(a);
        let neg_b = self.bv_neg(b);
        let abs_a = self.bv_mux(a_neg, &neg_a, a);
        let abs_b = self.bv_mux(b_neg, &neg_b, b);
        let (uq, ur) = self.bv_udiv_urem_core(&abs_a, &abs_b);
        let q_neg = self.xor(a_neg, b_neg);
        let neg_uq = self.bv_neg(&uq);
        let neg_ur = self.bv_neg(&ur);
        let sq = self.bv_mux(q_neg, &neg_uq, &uq);
        let sr = self.bv_mux(a_neg, &neg_ur, &ur);
        let b_zero = lit_neg(self.bv_or_reduce(b));
        let zero = vec![LIT_FALSE; bits];
        (self.bv_mux(b_zero, &zero, &sq), self.bv_mux(b_zero, a, &sr))
    }

    fn bv_abs(&mut self, a: &[u32]) -> Vec<u32> {
        let neg = self.bv_neg(a);
        self.bv_mux(a[a.len() - 1], &neg, a)
    }

    fn bv_cls(&mut self, a: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let sign = a[bits - 1];
        let cnt_bits = (bits.trailing_zeros() as usize) + 1;
        let mut count = vec![LIT_FALSE; cnt_bits];
        let mut seen_diff = LIT_FALSE;
        for &bit in a[..bits - 1].iter().rev() {
            let d = self.xor(bit, sign);
            seen_diff = self.or(seen_diff, d);
            let mut carry = lit_neg(seen_diff);
            for c in &mut count {
                let sum = self.xor(*c, carry);
                carry = self.and(*c, carry);
                *c = sum;
            }
        }
        let mut out = vec![LIT_FALSE; bits];
        for (i, &c) in count.iter().enumerate().take(bits) {
            out[i] = c;
        }
        out
    }

    fn bv_popcnt(&mut self, a: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let cnt_bits = (bits.trailing_zeros() as usize) + 1;
        let mut count = vec![LIT_FALSE; cnt_bits];
        for &bit in a {
            let mut carry = bit;
            for c in &mut count {
                let sum = self.xor(*c, carry);
                carry = self.and(*c, carry);
                *c = sum;
            }
        }
        let mut out = vec![LIT_FALSE; bits];
        for (i, &c) in count.iter().enumerate().take(bits) {
            out[i] = c;
        }
        out
    }

    fn bv_rev_in_chunks(&self, a: &[u32], chunk_bytes: usize) -> Vec<u32> {
        let bits = a.len();
        let total_bytes = bits / 8;
        if total_bytes <= 1 {
            return a.to_vec();
        }
        let cb = chunk_bytes.min(total_bytes);
        let mut out = vec![LIT_FALSE; bits];
        let mut base = 0;
        while base + cb <= total_bytes {
            for b in 0..cb {
                let src = base + (cb - 1 - b);
                let dst = base + b;
                for k in 0..8 {
                    out[dst * 8 + k] = a[src * 8 + k];
                }
            }
            base += cb;
        }
        out
    }

    fn bv_sat_add_u(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let (sum, carry) = self.bv_add_carry(a, b, LIT_FALSE);
        let ones = vec![LIT_TRUE; a.len()];
        self.bv_mux(carry, &ones, &sum)
    }

    fn bv_sat_sub_u(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let nb = self.bv_not(b);
        let (diff, carry_out) = self.bv_add_carry(a, &nb, LIT_TRUE);
        let zero = vec![LIT_FALSE; a.len()];
        self.bv_mux(carry_out, &diff, &zero)
    }

    fn bv_sat_add_s(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let msb = bits - 1;
        let (sum, _) = self.bv_add_carry(a, b, LIT_FALSE);
        let same_sign = lit_neg(self.xor(a[msb], b[msb]));
        let flipped = self.xor(sum[msb], a[msb]);
        let ovf = self.and(same_sign, flipped);
        let mut min_s = vec![LIT_FALSE; bits];
        min_s[msb] = LIT_TRUE;
        let mut max_s = vec![LIT_TRUE; bits];
        max_s[msb] = LIT_FALSE;
        let sat = self.bv_mux(a[msb], &min_s, &max_s);
        self.bv_mux(ovf, &sat, &sum)
    }

    fn bv_sat_sub_s(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let msb = bits - 1;
        let nb = self.bv_not(b);
        let (diff, _) = self.bv_add_carry(a, &nb, LIT_TRUE);
        let diff_sign = self.xor(a[msb], b[msb]);
        let flipped = self.xor(diff[msb], a[msb]);
        let ovf = self.and(diff_sign, flipped);
        let mut min_s = vec![LIT_FALSE; bits];
        min_s[msb] = LIT_TRUE;
        let mut max_s = vec![LIT_TRUE; bits];
        max_s[msb] = LIT_FALSE;
        let sat = self.bv_mux(a[msb], &min_s, &max_s);
        self.bv_mux(ovf, &sat, &diff)
    }

    /// 64×64 -> 128-bit GF(2) carry-less polynomial multiply of `a[0..64]` and `b[0..64]`.
    /// Partial products per output bit are sorted by canonical AIG literal ID and reduced in a balanced
    /// XOR tree so commutative inputs (`pmull(a, b)` vs `pmull(b, a)`) collapse structurally in 0 conflicts!
    fn bv_pmull_64(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let mut out = vec![LIT_FALSE; 128];
        let mut terms: Vec<u32> = Vec::with_capacity(64);
        for k in 0..127usize {
            terms.clear();
            let i_lo = k.saturating_sub(63);
            let i_hi = k.min(63);
            for i in i_lo..=i_hi {
                let j = k - i;
                let p = self.and(a[i], b[j]);
                if p != LIT_FALSE {
                    terms.push(p);
                }
            }
            if terms.is_empty() {
                continue;
            }
            terms.sort_unstable();
            while terms.len() > 1 {
                let mut next = Vec::with_capacity(terms.len().div_ceil(2));
                let mut idx = 0;
                while idx + 1 < terms.len() {
                    next.push(self.xor(terms[idx], terms[idx + 1]));
                    idx += 2;
                }
                if idx < terms.len() {
                    next.push(terms[idx]);
                }
                terms = next;
            }
            out[k] = terms[0];
        }
        out
    }

    fn bv_lanes_bin<F>(&mut self, a: &[u32], b: &[u32], lane_bits: usize, mut f: F) -> Vec<u32>
    where
        F: FnMut(&mut Self, &[u32], &[u32]) -> Vec<u32>,
    {
        let mut out = Vec::with_capacity(a.len());
        let n_lanes = a.len() / lane_bits;
        for l in 0..n_lanes {
            let lo = l * lane_bits;
            let hi = lo + lane_bits;
            let res = f(self, &a[lo..hi], &b[lo..hi]);
            out.extend_from_slice(&res);
        }
        out
    }

    fn bv_lanes_un<F>(&mut self, a: &[u32], lane_bits: usize, mut f: F) -> Vec<u32>
    where
        F: FnMut(&mut Self, &[u32]) -> Vec<u32>,
    {
        let mut out = Vec::with_capacity(a.len());
        let n_lanes = a.len() / lane_bits;
        for l in 0..n_lanes {
            let lo = l * lane_bits;
            let hi = lo + lane_bits;
            let res = f(self, &a[lo..hi]);
            out.extend_from_slice(&res);
        }
        out
    }

    fn blast_super_inst(&mut self, inst: &RawSuperInst, regs: &[Vec<u32>], bits: usize) -> Option<Vec<u32>> {
        let sm = bits.min(64) - 1;
        let get = |idx: u8| regs.get(idx as usize);
        match inst.op {
            0 => Some(vec![LIT_FALSE; bits]), // Nop
            1 => Some(self.bv_const128(inst.imm, 0, bits)), // Const
            2 => Some(get(inst.a)?.clone()), // Copy
            3 => Some(self.bv_const128(inst.imm, inst.imm_hi, bits)), // ConstVec
            // ---- Scalar Arith (4..=16) ----
            4 => Some(self.bv_add(get(inst.a)?, get(inst.b)?)), // Add
            5 => Some(self.bv_sub(get(inst.a)?, get(inst.b)?)), // Sub
            6 => Some(self.bv_mul(get(inst.a)?, get(inst.b)?)), // Mul
            7 => {
                let prod = self.bv_mul(get(inst.a)?, get(inst.b)?);
                Some(self.bv_add(get(inst.c)?, &prod))
            }
            8 => {
                let prod = self.bv_mul(get(inst.a)?, get(inst.b)?);
                Some(self.bv_sub(get(inst.c)?, &prod))
            }
            9 => Some(self.bv_mul_high(get(inst.a)?, get(inst.b)?, true)), // SMulH
            10 => Some(self.bv_mul_high(get(inst.a)?, get(inst.b)?, false)), // UMulH
            11 => Some(self.bv_udiv_urem(get(inst.a)?, get(inst.b)?).0), // UDiv
            12 => Some(self.bv_sdiv_srem(get(inst.a)?, get(inst.b)?).0), // SDiv
            13 => Some(self.bv_udiv_urem(get(inst.a)?, get(inst.b)?).1), // URem
            14 => Some(self.bv_sdiv_srem(get(inst.a)?, get(inst.b)?).1), // SRem
            15 => Some(self.bv_neg(get(inst.a)?)), // Neg
            16 => Some(self.bv_abs(get(inst.a)?)), // Abs
            // ---- Scalar Bitwise (17..=23) ----
            17 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                Some((0..bits).map(|i| self.and(ra[i], rb[i])).collect())
            }
            18 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                Some((0..bits).map(|i| self.or(ra[i], rb[i])).collect())
            }
            19 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                Some((0..bits).map(|i| self.xor(ra[i], rb[i])).collect())
            }
            20 => Some(self.bv_not(get(inst.a)?)), // Not
            21 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                Some((0..bits).map(|i| self.and(ra[i], lit_neg(rb[i]))).collect())
            }
            22 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                Some((0..bits).map(|i| self.or(ra[i], lit_neg(rb[i]))).collect())
            }
            23 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                Some((0..bits).map(|i| self.xor(ra[i], lit_neg(rb[i]))).collect())
            }
            // ---- Variable Shifts & Extr (24..=28) ----
            24 => Some(self.bv_barrel_shift(get(inst.a)?, get(inst.b)?, op::LSL)),
            25 => Some(self.bv_barrel_shift(get(inst.a)?, get(inst.b)?, op::LSR)),
            26 => Some(self.bv_barrel_shift(get(inst.a)?, get(inst.b)?, op::ASR)),
            27 => Some(self.bv_barrel_shift(get(inst.a)?, get(inst.b)?, op::ROR)),
            28 => {
                // Extr: `(a:b) >> s`
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                let s = (inst.imm as usize) & sm;
                if s == 0 {
                    Some(rb.clone())
                } else {
                    Some((0..bits).map(|i| if i + s < bits { rb[i + s] } else { ra[i + s - bits] }).collect())
                }
            }
            // ---- Imm ALU & Shifts (29..=37) ----
            29 => {
                let k = self.bv_const(inst.imm, bits);
                Some(self.bv_add(get(inst.a)?, &k))
            }
            30 => {
                let k = self.bv_const(inst.imm, bits);
                Some(self.bv_sub(get(inst.a)?, &k))
            }
            31 => {
                let ra = get(inst.a)?;
                let k = self.bv_const(inst.imm, bits);
                Some((0..bits).map(|i| self.and(ra[i], k[i])).collect())
            }
            32 => {
                let ra = get(inst.a)?;
                let k = self.bv_const(inst.imm, bits);
                Some((0..bits).map(|i| self.or(ra[i], k[i])).collect())
            }
            33 => {
                let ra = get(inst.a)?;
                let k = self.bv_const(inst.imm, bits);
                Some((0..bits).map(|i| self.xor(ra[i], k[i])).collect())
            }
            34 => Some(self.bv_shl_imm(get(inst.a)?, (inst.imm as usize) & sm)),
            35 => Some(self.bv_lsr_imm(get(inst.a)?, (inst.imm as usize) & sm)),
            36 => Some(self.bv_asr_imm(get(inst.a)?, (inst.imm as usize) & sm)),
            37 => Some(self.bv_ror_imm(get(inst.a)?, (inst.imm as usize) & sm)),
            // ---- Shifted-Register ALU (38..=52) ----
            38..=52 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                let s = (inst.imm as usize) & sm;
                let group = (inst.op - 38) / 3;
                let sk = (inst.op - 38) % 3;
                let sb = match sk {
                    0 => self.bv_shl_imm(rb, s),
                    1 => self.bv_lsr_imm(rb, s),
                    _ => self.bv_asr_imm(rb, s),
                };
                match group {
                    0 => Some(self.bv_add(ra, &sb)),
                    1 => Some(self.bv_sub(ra, &sb)),
                    2 => Some((0..bits).map(|i| self.and(ra[i], sb[i])).collect()),
                    3 => Some((0..bits).map(|i| self.or(ra[i], sb[i])).collect()),
                    _ => Some((0..bits).map(|i| self.xor(ra[i], sb[i])).collect()),
                }
            }
            // ---- Bitmanip & Bitfield (53..=63) ----
            53 => Some(self.bv_clz(get(inst.a)?)),
            54 => Some(self.bv_cls(get(inst.a)?)),
            55 => {
                let rev: Vec<u32> = get(inst.a)?.iter().copied().rev().collect();
                Some(self.bv_clz(&rev))
            }
            56 => Some(get(inst.a)?.iter().copied().rev().collect()), // Rbit
            57 => Some(self.bv_popcnt(get(inst.a)?)),
            58 => Some(self.bv_rev_in_chunks(get(inst.a)?, 2)), // Rev16
            59 => Some(self.bv_rev_in_chunks(get(inst.a)?, 4)), // Rev32
            60 => Some(self.bv_rev_in_chunks(get(inst.a)?, 8)), // Rev64
            61 => {
                // Ubfx
                let ra = get(inst.a)?;
                let lsb = ((inst.imm & 63) as usize).min(bits - 1);
                let fw = (((inst.imm >> 8) & 63) as usize).clamp(1, bits - lsb);
                let mut out = vec![LIT_FALSE; bits];
                for i in 0..fw {
                    out[i] = ra[lsb + i];
                }
                Some(out)
            }
            62 => {
                // Sbfx
                let ra = get(inst.a)?;
                let lsb = ((inst.imm & 63) as usize).min(bits - 1);
                let fw = (((inst.imm >> 8) & 63) as usize).clamp(1, bits - lsb);
                let sign = ra[lsb + fw - 1];
                let mut out = vec![sign; bits];
                for i in 0..fw {
                    out[i] = ra[lsb + i];
                }
                Some(out)
            }
            63 => {
                // Bfi
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                let lsb = ((inst.imm & 63) as usize).min(bits - 1);
                let fw = (((inst.imm >> 8) & 63) as usize).clamp(1, bits - lsb);
                let mut out = ra.clone();
                for i in 0..fw {
                    out[lsb + i] = rb[i];
                }
                Some(out)
            }
            // ---- Scalar Comparisons (64..=71) ----
            64 => {
                let b = self.bv_eq(get(inst.a)?, get(inst.b)?);
                Some(self.bv_bool(b, bits))
            }
            65 => {
                let b = lit_neg(self.bv_eq(get(inst.a)?, get(inst.b)?));
                Some(self.bv_bool(b, bits))
            }
            66 => {
                let b = self.bv_ult(get(inst.a)?, get(inst.b)?);
                Some(self.bv_bool(b, bits))
            }
            67 => {
                let b = lit_neg(self.bv_ult(get(inst.b)?, get(inst.a)?));
                Some(self.bv_bool(b, bits))
            }
            68 => {
                let b = self.bv_slt(get(inst.a)?, get(inst.b)?);
                Some(self.bv_bool(b, bits))
            }
            69 => {
                let b = lit_neg(self.bv_slt(get(inst.b)?, get(inst.a)?));
                Some(self.bv_bool(b, bits))
            }
            70 => {
                let any = self.bv_or_reduce(get(inst.a)?);
                Some(self.bv_bool(lit_neg(any), bits))
            }
            71 => Some(self.bv_bool(lit_neg(get(inst.a)?[bits - 1]), bits)),
            // ---- Conditional Select, Min/Max, Sat Arith (72..=83) ----
            72 => {
                let sel = self.bv_or_reduce(get(inst.a)?);
                Some(self.bv_mux(sel, get(inst.b)?, get(inst.c)?))
            }
            73 => {
                let sel = self.bv_or_reduce(get(inst.a)?);
                let one = self.bv_const(1, bits);
                let inc = self.bv_add(get(inst.c)?, &one);
                Some(self.bv_mux(sel, get(inst.b)?, &inc))
            }
            74 => {
                let sel = self.bv_or_reduce(get(inst.a)?);
                let inv = self.bv_not(get(inst.c)?);
                Some(self.bv_mux(sel, get(inst.b)?, &inv))
            }
            75 => {
                let sel = self.bv_or_reduce(get(inst.a)?);
                let neg = self.bv_neg(get(inst.c)?);
                Some(self.bv_mux(sel, get(inst.b)?, &neg))
            }
            76 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                let le = lit_neg(self.bv_slt(rb, ra));
                Some(self.bv_mux(le, ra, rb))
            }
            77 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                let ge = lit_neg(self.bv_slt(ra, rb));
                Some(self.bv_mux(ge, ra, rb))
            }
            78 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                let le = lit_neg(self.bv_ult(rb, ra));
                Some(self.bv_mux(le, ra, rb))
            }
            79 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                let ge = lit_neg(self.bv_ult(ra, rb));
                Some(self.bv_mux(ge, ra, rb))
            }
            80 => Some(self.bv_sat_add_u(get(inst.a)?, get(inst.b)?)),
            81 => Some(self.bv_sat_sub_u(get(inst.a)?, get(inst.b)?)),
            82 => Some(self.bv_sat_add_s(get(inst.a)?, get(inst.b)?)),
            83 => Some(self.bv_sat_sub_s(get(inst.a)?, get(inst.b)?)),
            // ---- SExt / ZExt / Trunc (84..=86) ----
            84 => {
                let ra = get(inst.a)?;
                let fb = (inst.imm as usize).clamp(1, bits);
                let sign = ra[fb - 1];
                Some((0..bits).map(|i| if i < fb { ra[i] } else { sign }).collect())
            }
            85 | 86 => {
                let ra = get(inst.a)?;
                let w = (inst.imm as usize).clamp(1, bits);
                Some((0..bits).map(|i| if i < w { ra[i] } else { LIT_FALSE }).collect())
            }
            // ---- 128-Bit NEON SIMD Lane Ops (87..=127) ----
            87 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 8, Aig::bv_add)),
            88 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 16, Aig::bv_add)),
            89 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 32, Aig::bv_add)),
            90 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 64, Aig::bv_add)),
            91 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 8, Aig::bv_sub)),
            92 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 16, Aig::bv_sub)),
            93 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 32, Aig::bv_sub)),
            94 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 64, Aig::bv_sub)),
            95 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 32, Aig::bv_mul)),
            96 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 16, Aig::bv_mul)),
            97 if bits == 128 => Some(self.bv_lanes_un(get(inst.a)?, 32, Aig::bv_abs)),
            98 if bits == 128 => Some(self.bv_lanes_un(get(inst.a)?, 64, Aig::bv_abs)),
            99 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 32, |g, x, y| {
                let le = lit_neg(g.bv_slt(y, x));
                g.bv_mux(le, x, y)
            })),
            100 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 32, |g, x, y| {
                let ge = lit_neg(g.bv_slt(x, y));
                g.bv_mux(ge, x, y)
            })),
            101 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 32, |g, x, y| {
                let le = lit_neg(g.bv_ult(y, x));
                g.bv_mux(le, x, y)
            })),
            102 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 32, |g, x, y| {
                let ge = lit_neg(g.bv_ult(x, y));
                g.bv_mux(ge, x, y)
            })),
            103 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 8, |g, x, y| {
                let le = lit_neg(g.bv_slt(y, x));
                g.bv_mux(le, x, y)
            })),
            104 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 8, |g, x, y| {
                let ge = lit_neg(g.bv_slt(x, y));
                g.bv_mux(ge, x, y)
            })),
            105 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 8, |g, x, y| {
                let le = lit_neg(g.bv_ult(y, x));
                g.bv_mux(le, x, y)
            })),
            106 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 8, |g, x, y| {
                let ge = lit_neg(g.bv_ult(x, y));
                g.bv_mux(ge, x, y)
            })),
            107 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 8, |g, x, y| {
                vec![g.bv_eq(x, y); 8]
            })),
            108 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 32, |g, x, y| {
                vec![g.bv_eq(x, y); 32]
            })),
            109 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 32, |g, x, y| {
                vec![g.bv_slt(y, x); 32]
            })),
            110 if bits == 128 => Some(self.bv_lanes_bin(get(inst.a)?, get(inst.b)?, 64, |g, x, y| {
                vec![g.bv_slt(y, x); 64]
            })),
            111 if bits == 128 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                Some((0..128).map(|i| self.and(ra[i], rb[i])).collect())
            }
            112 if bits == 128 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                Some((0..128).map(|i| self.or(ra[i], rb[i])).collect())
            }
            113 if bits == 128 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                Some((0..128).map(|i| self.xor(ra[i], rb[i])).collect())
            }
            114 if bits == 128 => Some(self.bv_not(get(inst.a)?)),
            115 if bits == 128 => {
                let (ra, rb) = (get(inst.a)?, get(inst.b)?);
                Some((0..128).map(|i| self.and(ra[i], lit_neg(rb[i]))).collect())
            }
            116 if bits == 128 => {
                // VecBsl: `(a & b) | (!a & c)`
                let (ra, rb, rc) = (get(inst.a)?, get(inst.b)?, get(inst.c)?);
                Some((0..128).map(|i| self.mux(ra[i], rb[i], rc[i])).collect())
            }
            117 if bits == 128 => {
                // VecBit: `(c & b) | (!c & a)`
                let (ra, rb, rc) = (get(inst.a)?, get(inst.b)?, get(inst.c)?);
                Some((0..128).map(|i| self.mux(rc[i], rb[i], ra[i])).collect())
            }
            118 if bits == 128 => {
                // VecBif: `(!c & b) | (c & a)`
                let (ra, rb, rc) = (get(inst.a)?, get(inst.b)?, get(inst.c)?);
                Some((0..128).map(|i| self.mux(rc[i], ra[i], rb[i])).collect())
            }
            119 if bits == 128 => {
                let s = (inst.imm as usize) & 31;
                Some(self.bv_lanes_un(get(inst.a)?, 32, |g, x| g.bv_shl_imm(x, s)))
            }
            120 if bits == 128 => {
                let s = (inst.imm as usize) & 31;
                Some(self.bv_lanes_un(get(inst.a)?, 32, |g, x| g.bv_lsr_imm(x, s)))
            }
            121 if bits == 128 => {
                let s = (inst.imm as usize) & 31;
                Some(self.bv_lanes_un(get(inst.a)?, 32, |g, x| g.bv_asr_imm(x, s)))
            }
            122 if bits == 128 => {
                let s = (inst.imm as usize) & 63;
                Some(self.bv_lanes_un(get(inst.a)?, 64, |g, x| g.bv_shl_imm(x, s)))
            }
            123 if bits == 128 => Some(self.bv_lanes_un(get(inst.a)?, 8, Aig::bv_popcnt)),
            124 if bits == 128 => {
                // VecAddv16B: wrapping sum of 16 unsigned bytes into bits `0..8`.
                let ra = get(inst.a)?;
                let mut acc = ra[0..8].to_vec();
                for l in 1..16 {
                    acc = self.bv_add(&acc, &ra[l * 8..(l + 1) * 8]);
                }
                let mut out = vec![LIT_FALSE; 128];
                out[0..8].copy_from_slice(&acc);
                Some(out)
            }
            125 if bits == 128 => {
                // VecAddv4S: wrapping sum of 4 `u32` lanes into bits `0..32`.
                let ra = get(inst.a)?;
                let s0 = self.bv_add(&ra[0..32], &ra[32..64]);
                let s1 = self.bv_add(&ra[64..96], &ra[96..128]);
                let sum = self.bv_add(&s0, &s1);
                let mut out = vec![LIT_FALSE; 128];
                out[0..32].copy_from_slice(&sum);
                Some(out)
            }
            126 if bits == 128 => {
                // VecEor3: `a ^ b ^ c`
                let (ra, rb, rc) = (get(inst.a)?, get(inst.b)?, get(inst.c)?);
                Some(
                    (0..128)
                        .map(|i| {
                            let ab = self.xor(ra[i], rb[i]);
                            self.xor(ab, rc[i])
                        })
                        .collect(),
                )
            }
            127 if bits == 128 => Some(self.bv_pmull_64(get(inst.a)?, get(inst.b)?)),
            _ => None,
        }
    }

    fn blast_super_prog(
        &mut self,
        insts: &[RawSuperInst],
        out_reg: u8,
        in_bits: &[Vec<u32>],
        bits: usize,
    ) -> Option<Vec<u32>> {
        let mut regs: Vec<Vec<u32>> = in_bits.to_vec();
        for inst in insts {
            if is_past_deadline() {
                record_given_up();
                return None;
            }
            let bv = self.blast_super_inst(inst, &regs, bits)?;
            regs.push(bv);
        }
        regs.get(out_reg as usize).cloned()
    }
}
