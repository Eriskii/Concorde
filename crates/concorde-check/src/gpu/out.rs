//! What a kernel decides for one item: a verdict and the side effects `Chk::fire` would have had, as fixed-size words
//! (the GPU writes exactly these). The host applies them in item order, so the variable table, the equality stack
//! and every map end up as if the CPU had fired the item.

use crate::cx::{Adj, Chk};
use concorde_ty::consts::NONE;

pub const K_EQ: usize = 8;
pub const K_BM: usize = 8;
pub const K_ADJ: usize = 8;
/// Words per item record: status, adjustment node, packed adjustments, equalities, binding-mode writes.
pub const OUT_WORDS: usize = 3 + 2 * K_EQ + 2 * K_BM;

/// Verdicts (status bits 0..2).
pub const WAIT: u32 = 0;
pub const DONE: u32 = 1;
/// Not decidable by the kernel: the host fires the item on the CPU (`Chk::fire`), ignoring the record.
pub const CPU: u32 = 2;

/// Status word layout.
pub mod st {
    pub const VERDICT: u32 = 3;
    pub const EQ_SHIFT: u32 = 2;
    pub const BM_SHIFT: u32 = 6;
    pub const ADJ_SHIFT: u32 = 10;
    pub const COERCE_TO: u32 = 1 << 14;
    pub const NEVER_TO: u32 = 1 << 15;
    pub const PADJ_SHIFT: u32 = 16;
    pub const MISMATCH_SHIFT: u32 = 24;
}

/// Adjustment codes (4 bits each in `adj`).
pub mod adj {
    pub const NEVER_TO_ANY: u32 = 1;
    pub const DEREF: u32 = 2;
    pub const DEREF_OVERLOADED: u32 = 3;
    pub const BORROW: u32 = 4;
    pub const BORROW_MUT: u32 = 5;
    pub const UNSIZE: u32 = 6;
    pub const MUT_TO_CONST: u32 = 9;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Out {
    pub w: [u32; OUT_WORDS],
}

impl Default for Out {
    fn default() -> Out {
        Out { w: [0; OUT_WORDS] }
    }
}

impl Out {
    pub fn verdict(&self) -> u32 {
        self.w[0] & st::VERDICT
    }
    fn count(&self, shift: u32) -> usize {
        ((self.w[0] >> shift) & 15) as usize
    }
    /// Sets the verdict; `CPU` is sticky (a record that overflowed stays with the CPU path).
    pub fn set(&mut self, v: u32) {
        if self.verdict() != CPU {
            self.w[0] = (self.w[0] & !st::VERDICT) | v;
        }
    }
    pub fn done(&mut self) {
        self.set(DONE);
    }
    /// Gives up on the item: the CPU path fires it. Recorded effects are dropped by the host.
    pub fn cpu(&mut self) {
        self.set(CPU);
    }
    pub fn eq(&mut self, a: u32, b: u32) {
        let n = self.count(st::EQ_SHIFT);
        if n == K_EQ {
            return self.cpu();
        }
        self.w[3 + 2 * n] = a;
        self.w[4 + 2 * n] = b;
        self.w[0] += 1 << st::EQ_SHIFT;
    }
    pub fn bm(&mut self, node: u32, mode: u32) {
        let n = self.count(st::BM_SHIFT);
        if n == K_BM {
            return self.cpu();
        }
        self.w[3 + 2 * K_EQ + 2 * n] = node;
        self.w[4 + 2 * K_EQ + 2 * n] = mode;
        self.w[0] += 1 << st::BM_SHIFT;
    }
    /// `Chk::record_adj(node, a)`; every adjustment of one item goes to the same node.
    pub fn adj(&mut self, node: u32, code: u32) {
        let n = self.count(st::ADJ_SHIFT);
        if n == K_ADJ || (n > 0 && self.w[1] != node) {
            return self.cpu();
        }
        self.w[1] = node;
        self.w[2] |= code << (4 * n);
        self.w[0] += 1 << st::ADJ_SHIFT;
    }
    pub fn flag(&mut self, f: u32) {
        self.w[0] |= f;
    }
    pub fn padj(&mut self, peeled: u32) {
        if peeled > 255 {
            return self.cpu();
        }
        self.w[0] = (self.w[0] & !(255 << st::PADJ_SHIFT)) | peeled << st::PADJ_SHIFT;
    }
    pub fn mismatch(&mut self) {
        self.w[0] += 1 << st::MISMATCH_SHIFT;
    }
}

fn decode_adj(c: u32) -> Adj {
    match c {
        adj::NEVER_TO_ANY => Adj::NeverToAny,
        adj::DEREF => Adj::Deref { overloaded: false },
        adj::DEREF_OVERLOADED => Adj::Deref { overloaded: true },
        adj::BORROW => Adj::Borrow { mutable: false },
        adj::BORROW_MUT => Adj::Borrow { mutable: true },
        adj::UNSIZE => Adj::Unsize,
        _ => Adj::MutToConst,
    }
}

/// Applies item `i`'s record to `chk` (everything but the verdict, which the caller turns into `alive`).
pub fn apply(chk: &mut Chk, i: usize, o: &Out) {
    let p = chk.pend[i];
    let s = o.w[0];
    if s & st::COERCE_TO != 0 {
        chk.coerce_to.insert(p.node, p.b);
    }
    if s & st::NEVER_TO != 0 {
        chk.never_to.insert(p.node, p.b);
    }
    for j in 0..o.count(st::ADJ_SHIFT) {
        let node = o.w[1];
        if node != NONE {
            chk.adj.entry(node).or_default().push(decode_adj((o.w[2] >> (4 * j)) & 15));
        }
    }
    let peeled = (s >> st::PADJ_SHIFT) & 255;
    if peeled > 0 {
        chk.padj.insert(p.node, peeled);
    }
    chk.stats.mismatches += ((s >> st::MISMATCH_SHIFT) & 15) as u64;
    for j in 0..o.count(st::EQ_SHIFT) {
        chk.inf.push_for(o.w[3 + 2 * j], o.w[4 + 2 * j], p.body);
    }
    for j in 0..o.count(st::BM_SHIFT) {
        let (node, mode) = (o.w[3 + 2 * K_EQ + 2 * j], o.w[4 + 2 * K_EQ + 2 * j]);
        chk.bm[node as usize] = mode as u8;
    }
}
