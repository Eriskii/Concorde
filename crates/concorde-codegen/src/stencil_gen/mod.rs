//! Build-time stencil generator: one machine-code template per (opcode, type, variant), with holes.
//!
//! Runs from `build.rs` (and from tests / the `dump_stencils` example). The output table is uploaded to the GPU,
//! where the emit kernel copies a stencil per IR op and patches its holes.

pub mod asm;
mod asm_atomic;
mod asm_fp;
mod ops_atomic;
mod ops_ctl;
mod ops_fp;
mod ops_int;
mod ops_mem;
mod ops_vec;
mod table;

use std::collections::HashMap;

pub use asm::{Asm, Hole};
pub use table::{metal_defines, serialize};
#[cfg(test)]
mod tests;

use crate::opcodes::*;

#[derive(Clone)]
pub struct Stencil {
    pub words: Vec<u32>,
    pub holes: Vec<Hole>,
    pub text: Vec<String>,
}

pub struct Table {
    pub stencils: Vec<Stencil>,
    /// `lut[(code * 8 + ty) * 8 + sub]` = stencil id, or `NONE`.
    pub lut: Vec<u16>,
    /// Variant rule per opcode (`RULE_*`).
    pub rules: [u8; N_OPCODES],
    /// Largest stencil (in words) per opcode, over all types and variants.
    pub max_words: [u8; N_OPCODES],
    /// Names of the keys, for dumps: `(code, ty, sub, stencil id)`.
    pub keys: Vec<(u8, u8, u8, u16)>,
}

pub const NONE: u16 = 0xFFFF;

pub struct Gen {
    t: Table,
    dedup: HashMap<(Vec<u32>, Vec<Hole>), u16>,
}

impl Gen {
    fn new() -> Self {
        Gen {
            t: Table {
                stencils: Vec::new(),
                lut: vec![NONE; N_OPCODES * N_TY * 8],
                rules: [RULE_FLAGS; N_OPCODES],
                max_words: [0; N_OPCODES],
                keys: Vec::new(),
            },
            dedup: HashMap::new(),
        }
    }

    /// Define the stencil for `(code, ty, sub)`.
    pub fn def(&mut self, code: u8, ty: u8, sub: u8, a: Asm) {
        assert!(a.words.len() < 256 && a.holes.len() < 32);
        let key = (a.words.clone(), a.holes.clone());
        let id = match self.dedup.get(&key) {
            Some(&id) => id,
            None => {
                let id = self.t.stencils.len() as u16;
                self.t.stencils.push(Stencil { words: a.words.clone(), holes: a.holes.clone(), text: a.text.clone() });
                self.dedup.insert(key, id);
                id
            }
        };
        let idx = (code as usize * N_TY + ty as usize) * 8 + sub as usize;
        assert_eq!(self.t.lut[idx], NONE, "duplicate stencil key code={code} ty={ty} sub={sub}");
        self.t.lut[idx] = id;
        self.t.keys.push((code, ty, sub, id));
        let m = &mut self.t.max_words[code as usize];
        *m = (*m).max(a.words.len() as u8);
    }

    /// Define a stencil for every type in `tys`, calling `f(ty, asm)`.
    pub fn each_ty(&mut self, code: u8, tys: &[u8], mut f: impl FnMut(u8, &mut Asm)) {
        for &ty in tys {
            let mut a = Asm::new();
            f(ty, &mut a);
            self.def(code, ty, 0, a);
        }
    }
}

/// Alias class used for plain data movement: floats move like same-sized integers, pointers like i64.
pub fn move_sz(ty: u8) -> u32 {
    TY_LOG2[ty as usize] as u32
}

pub const INT_TYS: [u8; 4] = [TY_I8, TY_I16, TY_I32, TY_I64];
pub const INT_TYS128: [u8; 5] = [TY_I8, TY_I16, TY_I32, TY_I64, TY_I128];
pub const ALL_TYS: [u8; 8] = [TY_I8, TY_I16, TY_I32, TY_I64, TY_I128, TY_F32, TY_F64, TY_PTR];
pub const MOVE_TYS: [u8; 8] = ALL_TYS;
pub const FP_TYS: [u8; 2] = [TY_F32, TY_F64];

pub fn generate() -> Table {
    let mut g = Gen::new();
    ops_int::define(&mut g);
    ops_fp::define(&mut g);
    ops_mem::define(&mut g);
    ops_ctl::define(&mut g);
    ops_atomic::define(&mut g);
    ops_vec::define(&mut g);
    g.t.rules[OP_ADDI as usize] = RULE_B12;
    g.t.rules[OP_SUBI as usize] = RULE_B12;
    g.t
}
