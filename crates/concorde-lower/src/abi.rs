//! The internal calling convention (our own, `LOWER.md`): every value of at most 8 bytes travels as one 64-bit word
//! (raw bytes), at most 16 bytes as an `I128` (two registers), anything larger by pointer to a caller-made copy;
//! results larger than 16 bytes use a hidden first pointer argument (sret); zero-sized values are dropped.

use crate::ty::TL;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Abi {
    Zst,
    W8,
    W16,
    Ind,
}

impl Abi {
    pub fn of(t: &TL) -> Abi {
        match t.size {
            0 => Abi::Zst,
            1..=8 => Abi::W8,
            9..=16 => Abi::W16,
            _ => Abi::Ind,
        }
    }
}
