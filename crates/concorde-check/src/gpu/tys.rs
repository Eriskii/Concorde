//! Read-only views the kernels (and their CPU twin) work on: the type table, and a round's snapshot of one wave.
//! Every loop here is bounded by fuel; running out sets `Fuel::out` and the caller hands the item to the CPU path.

use super::flat::{FlatAst, Statics};
use concorde_ty::consts::{CONST_TAG, UNSET, tk};

/// Longest variable chain `shallow` follows (the CPU checker measured 13 on the std selection).
pub const FUEL_CHAIN: u32 = 64;

/// The interner's entries `[kind, a, b, flags]` and list pool (a list id points just past its length word).
#[derive(Clone, Copy)]
pub struct Tys<'a> {
    pub ents: &'a [[u32; 4]],
    pub pool: &'a [u32],
}

impl Tys<'_> {
    #[inline]
    pub fn ent(&self, t: u32) -> [u32; 4] {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 { [0; 4] } else { self.ents[t as usize] }
    }
    #[inline]
    pub fn kind(&self, t: u32) -> u32 {
        self.ent(t)[0]
    }
    #[inline]
    pub fn flags(&self, t: u32) -> u32 {
        self.ent(t)[3]
    }
    /// Whether a variable of class `class` (1 integer, 2 float, else any) may be bound to `t`.
    pub fn class_ok(&self, class: u32, t: u32) -> bool {
        match class {
            1 => matches!(self.kind(t), tk::INT | tk::UINT | tk::INFER | tk::ERROR),
            2 => matches!(self.kind(t), tk::FLOAT | tk::INFER | tk::ERROR),
            _ => true,
        }
    }
    #[inline]
    pub fn list(&self, id: u32) -> &[u32] {
        let len = self.pool[id as usize - 1] as usize;
        &self.pool[id as usize..id as usize + len]
    }
    #[inline]
    pub fn list_len(&self, id: u32) -> u32 {
        self.pool[id as usize - 1]
    }
    #[inline]
    pub fn elem(&self, id: u32, i: u32) -> u32 {
        self.pool[(id + i) as usize]
    }
}

/// Set when a bounded loop ran out (the item then goes to the CPU path; a drain reports a budget overflow).
/// Also counts the loop iterations of one item (the twin records the maximum, which sizes the kernel's fuel).
#[derive(Default)]
pub struct Fuel {
    pub out: bool,
    pub iters: u32,
}

/// The state every item of a round reads: types and variables as of the round's start.
pub struct Snap<'a> {
    pub tys: Tys<'a>,
    pub ivar: &'a [u32],
    /// Per node (wave numbering): its type variable, its pattern's expected type, its binding mode (255 unknown).
    pub ty: &'a [u32],
    pub pexp: &'a [u32],
    pub bm: &'a [u8],
    pub ast: &'a FlatAst,
    pub st: &'a Statics,
    /// Per body of the wave: the declared return type (after opaque types were opened).
    pub body_ret: &'a [u32],
    pub phase: u8,
}

impl Snap<'_> {
    #[inline]
    pub fn kind(&self, t: u32) -> u32 {
        self.tys.kind(t)
    }
    #[inline]
    pub fn ent(&self, t: u32) -> [u32; 4] {
        self.tys.ent(t)
    }

    /// Follows variable bindings at the head of `t` (`Chk::shallow`).
    pub fn shallow(&self, t: u32, f: &mut Fuel) -> u32 {
        if t == UNSET || t & CONST_TAG != 0 {
            return t;
        }
        let mut t = t;
        for _ in 0..FUEL_CHAIN {
            let e = self.tys.ent(t);
            if e[0] != tk::INFER {
                return t;
            }
            let b = self.ivar[e[1] as usize];
            if b == UNSET {
                return t;
            }
            t = b;
            f.iters += 1;
        }
        f.out = true;
        t
    }

    #[inline]
    pub fn is_infer(&self, t: u32) -> bool {
        self.kind(t) == tk::INFER
    }

    /// `Chk::head`: the shallow-resolved type unless it is a variable.
    pub fn head(&self, t: u32, f: &mut Fuel) -> Option<u32> {
        let s = self.shallow(t, f);
        (!self.is_infer(s)).then_some(s)
    }

    /// `Chk::is_unresolved_var`: a variable of no literal class.
    pub fn is_unresolved_var(&self, t: u32, f: &mut Fuel) -> bool {
        let s = self.shallow(t, f);
        self.is_infer(s) && self.ent(s)[2] == 0
    }

    /// `Chk::scalar_kind`: 1 integral, 2 floating, 3 bool, 4 char, 5 pointer, 0 none.
    pub fn scalar_kind(&self, t: u32, f: &mut Fuel) -> u32 {
        let s = self.shallow(t, f);
        let e = self.ent(s);
        match e[0] {
            tk::INT | tk::UINT => 1,
            tk::FLOAT => 2,
            tk::BOOL => 3,
            tk::CHAR => 4,
            tk::PTR_CONST | tk::PTR_MUT => 5,
            tk::INFER if e[2] == 1 => 1,
            tk::INFER if e[2] == 2 => 2,
            _ => 0,
        }
    }

    /// `Chk::heads_compatible`: can two shallow-resolved heads unify at the top?
    pub fn heads_compatible(&self, x: u32, y: u32) -> bool {
        let (ex, ey) = (self.ent(x), self.ent(y));
        if ex[0] == tk::INFER || ey[0] == tk::INFER || ex[0] == tk::ERROR || ey[0] == tk::ERROR {
            return true;
        }
        if ex[0] != ey[0] {
            return false;
        }
        match ex[0] {
            tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::FOREIGN | tk::PARAM => ex[1] == ey[1],
            tk::INT | tk::UINT | tk::FLOAT => ex[1] == ey[1],
            tk::TUPLE => self.tys.list_len(ex[1]) == self.tys.list_len(ey[1]),
            _ => true,
        }
    }
}
