//! A set of compiled macros: the flat arrays the interpreters read. Appending a macro never moves existing ones,
//! so a GPU copy can be extended incrementally (macros defined by expansion).

use crate::isa::*;

pub const MK_RULES: u32 = 0;
pub const MK_MACRO2: u32 = 1;
pub const MK_BUILTIN: u32 = 2;
pub const MF_OPAQUE: u32 = 1 << 8;
/// The attribute rules of a `macro_rules!` (`attr(..) {..} => ..`), a macro of their own (`compile::compile_macro`).
pub const MF_ATTR: u32 = 1 << 9;
/// The derive rules of a `macro_rules!` (`derive() {..} => ..`).
pub const MF_DERIVE: u32 = 1 << 10;
/// `#[rustc_macro_transparency = "transparent"]` (or block-local `macro` 2.0): transcribed tokens inherit `call_ctx`
/// while `$crate` still carries `ctx_base + class` to resolve to the defining crate.
pub const MF_TRANSPARENT: u32 = 1 << 11;

#[derive(Default, Clone)]
pub struct Program {
    pub code: Vec<Ins>,
    /// Per arm: `[matcher_pc, transcriber_pc, n_bind | n_rep << 16, meta_off]`.
    pub arms: Vec<[u32; 4]>,
    /// Arm tables (bindings, repetitions) and macro context classes.
    pub meta: Vec<u32>,
    /// Per macro: `[first_arm, n_arms, kind | flags, class_off]`; `meta[class_off]` = number of context classes,
    /// followed by that many def-token contexts.
    pub macros: Vec<[u32; 4]>,
}

/// One binding of an arm, decoded from `meta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindInfo {
    pub frag: u32,
    /// Number of matcher repetitions around it.
    pub depth: u32,
    /// Chain of enclosing repetitions, outermost first (0xFF = none).
    pub chain: [u8; MAX_DEPTH],
}

impl Program {
    pub fn arm_bindings(&self, arm: u32) -> u32 {
        self.arms[arm as usize][2] & 0xFFFF
    }
    pub fn arm_reps(&self, arm: u32) -> u32 {
        self.arms[arm as usize][2] >> 16
    }
    pub fn bind_info(&self, arm: u32, x: u32) -> BindInfo {
        let off = self.arms[arm as usize][3] as usize + 4 * x as usize;
        let w = self.meta[off];
        let (lo, hi) = (self.meta[off + 1], self.meta[off + 2]);
        let mut chain = [0xFF; MAX_DEPTH];
        for (k, c) in chain.iter_mut().enumerate() {
            let word = if k < 4 { lo } else { hi };
            *c = (word >> (8 * (k % 4))) as u8;
        }
        BindInfo { frag: w & 0xFF, depth: (w >> 8) & 0xFF, chain }
    }
    /// Symbol of the metavariable's name.
    pub fn bind_name(&self, arm: u32, x: u32) -> u32 {
        self.meta[self.arms[arm as usize][3] as usize + 4 * x as usize + 3]
    }
    /// Parent repetition of repetition `r` (0xFF for none).
    pub fn rep_parent(&self, arm: u32, r: u32) -> u32 {
        let a = self.arms[arm as usize];
        self.meta[a[3] as usize + 4 * (a[2] & 0xFFFF) as usize + r as usize]
    }
    pub fn macro_classes(&self, m: u32) -> &[u32] {
        let off = self.macros[m as usize][3] as usize;
        &self.meta[off + 1..off + 1 + self.meta[off] as usize]
    }
    pub fn macro_kind(&self, m: u32) -> u32 {
        self.macros[m as usize][2] & 0xFF
    }
    pub fn macro_arms(&self, m: u32) -> std::ops::Range<u32> {
        let r = self.macros[m as usize];
        r[0]..r[0] + r[1]
    }
}

impl Program {
    /// Appends the macros of `o` (a program compiled on its own) and returns the id of its first one. The absolute
    /// pcs of the matcher (`M_SPLIT`, `M_JMP`) and the offsets into `meta` and `arms` are shifted.
    pub fn append(&mut self, o: &Program) -> u32 {
        let (code_base, arm_base, meta_base) = (self.code.len() as u32, self.arms.len() as u32, self.meta.len() as u32);
        let first = self.macros.len() as u32;
        let mut code = o.code.clone();
        for a in &o.arms {
            for ins in &mut code[a[0] as usize..a[1] as usize] {
                match op(ins) {
                    M_SPLIT => {
                        ins[1] += code_base;
                        ins[2] += code_base;
                    }
                    M_JMP => ins[1] += code_base,
                    _ => {}
                }
            }
        }
        self.code.extend(code);
        self.arms.extend(o.arms.iter().map(|a| [a[0] + code_base, a[1] + code_base, a[2], a[3] + meta_base]));
        self.meta.extend_from_slice(&o.meta);
        self.macros.extend(o.macros.iter().map(|m| [m[0] + arm_base, m[1], m[2], m[3] + meta_base]));
        first
    }
}
