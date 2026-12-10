//! Flat tables of a wave, in the layout the kernels read: the bodies' nodes concatenated (wave node `g` is body
//! `base + n`, exactly `Chk`'s numbering), and the per-def tables of the world the item rules look up.

use crate::ast::{Body, NONE, k, lit};
use crate::cx::Lang;
use crate::facts::Facts;
use concorde_ty::consts::ty;
use concorde_ty::solve_cpu::World;

/// Longest child walk of one node (statements of a block, fields of a pattern) a rule follows.
pub const FUEL_KIDS: u32 = 1 << 16;
/// Longest parent walk (`closure_ret_of`).
pub const FUEL_UP: u32 = 1 << 12;

/// The nodes of a wave. `parent` is a wave node (or `NONE`).
#[derive(Default)]
pub struct FlatAst {
    pub kind: Vec<u32>,
    pub flags: Vec<u32>,
    pub payload: Vec<u32>,
    pub size: Vec<u32>,
    pub parent: Vec<u32>,
    pub res: Vec<u32>,
    pub rest: Vec<u32>,
    pub lit: Vec<u32>,
    /// `litval`, saturated to 32 bits (tuple field indices).
    pub litval: Vec<u32>,
    /// Per `PAT_LIT` node: the type `gen_lit` unifies it with, 0 for none (unsuffixed numbers), `NONE` when
    /// `gen_lit` would intern a type or report (the item then goes to the CPU path).
    pub lit_ty: Vec<u32>,
}

impl FlatAst {
    pub fn push_body(&mut self, f: &Facts, b: &Body) {
        let base = self.kind.len() as u32;
        for n in 0..b.len() {
            let kd = b.kind[n];
            self.kind.push(kd as u32);
            self.flags.push(b.flags[n]);
            self.payload.push(b.payload[n]);
            self.size.push(b.size[n]);
            self.parent.push(if b.parent[n] == NONE { NONE } else { base + b.parent[n] });
            self.res.push(b.res[n]);
            self.rest.push(b.rest[n]);
            self.lit.push(b.lit[n] as u32);
            self.litval.push(b.litval[n].min(u32::MAX as u64) as u32);
            self.lit_ty.push(if kd == k::PAT_LIT { lit_ty(f, b, n) } else { 0 });
        }
    }

    pub fn len(&self) -> usize {
        self.kind.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kind.is_empty()
    }

    /// The non-attribute children of `g` (`Body::kids`), at most `FUEL_KIDS` of them.
    pub fn kids(&self, g: u32, out: &mut Vec<u32>) -> bool {
        out.clear();
        let (mut c, end) = (g + 1, g + self.size[g as usize]);
        for _ in 0..FUEL_KIDS {
            if c >= end {
                return true;
            }
            if self.kind[c as usize] != k::ATTR as u32 {
                out.push(c);
            }
            c += self.size[c as usize].max(1);
        }
        false
    }

    /// First non-attribute child of `g`, or `NONE`.
    pub fn kid0(&self, g: u32) -> u32 {
        let (mut c, end) = (g + 1, g + self.size[g as usize]);
        for _ in 0..FUEL_KIDS {
            if c >= end {
                return NONE;
            }
            if self.kind[c as usize] != k::ATTR as u32 {
                return c;
            }
            c += self.size[c as usize].max(1);
        }
        NONE
    }
}

/// `gen_lit`'s type for a literal pattern when no interning is needed.
fn lit_ty(f: &Facts, b: &Body, n: usize) -> u32 {
    let suf = b.suffix[n];
    let sty = if suf == NONE {
        None
    } else {
        f.syms.get(suf as usize).and_then(|name| {
            concorde_resolve::consts::PRIM_NAMES
                .iter()
                .position(|p| p == name)
                .map(|i| crate::lower_ty::prim_ty(i as u32))
        })
    };
    match b.lit[n] {
        lit::INT | lit::FLOAT => match sty {
            Some(s) => s,
            None if suf != NONE => NONE,
            None => 0,
        },
        lit::CHAR => ty::CHAR,
        lit::BYTE => ty::UINT0,
        lit::BOOL => ty::BOOL,
        _ => NONE,
    }
}

/// Per-def tables of the world and the well-known defs the rules need. Built once per run.
pub struct Statics {
    pub def_kind: Vec<u32>,
    pub def_parent: Vec<u32>,
    pub def_name: Vec<u32>,
    pub ty_of: Vec<u32>,
    /// `Facts::fields` as CSR over defs: fields of `d` are `fld[fld_start[d]..fld_start[d + 1]]`.
    pub fld_start: Vec<u32>,
    pub fld: Vec<u32>,
    pub option: u32,
    pub result: u32,
    pub boxed: u32,
}

impl Statics {
    pub fn new(f: &Facts, w: &World, lang: &Lang) -> Statics {
        let n = w.defs.len();
        let mut fld_start = Vec::with_capacity(n + 1);
        let mut fld = vec![];
        for d in 0..n as u32 {
            fld_start.push(fld.len() as u32);
            if let Some(v) = f.fields.get(&d) {
                fld.extend_from_slice(v);
            }
        }
        fld_start.push(fld.len() as u32);
        Statics {
            def_kind: w.defs.iter().map(|d| d.kind).collect(),
            def_parent: w.defs.iter().map(|d| d.parent).collect(),
            def_name: w.defs.iter().map(|d| d.name).collect(),
            ty_of: w.ty_of.clone(),
            fld_start,
            fld,
            option: lang.option,
            result: lang.result,
            boxed: lang.boxed,
        }
    }

    /// `World::kind` (0 past the table).
    pub fn kind(&self, d: u32) -> u32 {
        self.def_kind.get(d as usize).copied().unwrap_or(0)
    }

    /// The fields of `d` (`Facts::fields`; empty past the table).
    pub fn fields(&self, d: u32) -> &[u32] {
        if d as usize + 1 >= self.fld_start.len() {
            return &[];
        }
        &self.fld[self.fld_start[d as usize] as usize..self.fld_start[d as usize + 1] as usize]
    }

    /// `Chk::adt_of`: a variant's enum, else the def itself.
    pub fn adt_of(&self, d: u32) -> u32 {
        if self.kind(d) == concorde_resolve::consts::dk::VARIANT {
            self.def_parent.get(d as usize).copied().unwrap_or(NONE)
        } else {
            d
        }
    }
}
