//! Capture places: a local (the root variable) with projections, in rustc's `Place` shape, plus the type queries the
//! use visitor needs on final (resolved) types. Printing follows rustc's `place_to_string_for_capture`.

use crate::cx::Chk;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
use concorde_ty::print::Names;
use concorde_ty::solve_cpu::Status;

/// Capture kinds in lattice order: the maximum of two is their merge.
pub const IMM: u8 = 0;
pub const UNIQUE: u8 = 1;
pub const MUT: u8 = 2;
pub const VALUE: u8 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PK {
    Deref,
    /// Field index in the ADT's / tuple's field list, variant index (0 for structs and tuples).
    Field(u32, u32),
    Index,
    Subslice,
}

#[derive(Clone, Debug)]
pub struct Proj {
    pub k: PK,
    /// Type after the projection.
    pub ty: u32,
}

#[derive(Clone, Debug)]
pub struct Place {
    /// Declaring node (local index in the body) of the root variable, after or-pattern aliasing.
    pub var: u32,
    /// Symbol of the variable's name.
    pub name: u32,
    pub base_ty: u32,
    pub projs: Vec<Proj>,
}

impl Place {
    pub fn ty(&self) -> u32 {
        self.projs.last().map_or(self.base_ty, |p| p.ty)
    }
    pub fn ty_before(&self, i: usize) -> u32 {
        if i == 0 { self.base_ty } else { self.projs[i - 1].ty }
    }
    pub fn with(&self, k: PK, ty: u32) -> Place {
        let mut p = self.clone();
        p.projs.push(Proj { k, ty });
        p
    }
    pub fn same(&self, o: &Place) -> bool {
        self.var == o.var && self.projs.len() == o.projs.len() && self.is_prefix_of(o)
    }
    pub fn is_prefix_of(&self, o: &Place) -> bool {
        self.var == o.var
            && self.projs.len() <= o.projs.len()
            && self.projs.iter().zip(o.projs.iter()).all(|(a, b)| a.k == b.k)
    }
    /// Truncates to `len` projections; a `&mut` dereference among the dropped ones turns a mutable borrow unique.
    pub fn truncate(&mut self, len: usize, kind: &mut u8, mut_ref: &dyn Fn(u32) -> bool) {
        if *kind == MUT {
            for i in len..self.projs.len() {
                if self.projs[i].k == PK::Deref && mut_ref(self.ty_before(i)) {
                    *kind = UNIQUE;
                    break;
                }
            }
        }
        self.projs.truncate(len);
    }
}

impl Chk<'_> {
    /// Normalizes projections in `t` now (the rounds are over), leaving `t` when the solver cannot.
    pub fn norm_now(&mut self, bi: usize, t: u32) -> u32 {
        if self.s.tcx.arg_flags(t) & concorde_ty::consts::tf::HAS_PROJ == 0 {
            return t;
        }
        let env = self.bi[bi].env;
        let sol = {
            let _p = crate::gpu::prof::span(crate::gpu::prof::sp::NORMALIZE);
            self.s.normalize(t, env)
        };
        match sol.ans.status {
            Status::Ok | Status::Rigid if sol.ans.term != concorde_ty::consts::UNSET && sol.ans.term != 0 => {
                self.s.term(&sol)
            }
            _ => t,
        }
    }

    /// Pointee of a builtin dereference (references, raw pointers, `Box`).
    pub fn builtin_deref(&mut self, t: u32) -> Option<u32> {
        let e = self.ent(t);
        match e[0] {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => Some(e[1]),
            tk::ADT if e[1] == self.lang.boxed => self.list(e[2]).first().copied(),
            _ => None,
        }
    }

    pub fn is_mut_ref(&self, t: u32) -> bool {
        self.kind(t) == tk::REF_MUT
    }

    pub fn is_raw(&self, t: u32) -> bool {
        matches!(self.kind(t), tk::PTR_CONST | tk::PTR_MUT)
    }

    /// `(index, type)` of the field named `name` (or at tuple position `idx`) of a struct, union or tuple type.
    pub fn proj_field(&mut self, bi: usize, t: u32, name: u32, idx: Option<usize>) -> Option<(u32, u32)> {
        let e = self.ent(t);
        match e[0] {
            tk::TUPLE => {
                let i = idx?;
                let ty = *self.list(e[1]).get(i)?;
                Some((i as u32, ty))
            }
            tk::ADT => {
                let fields = self.f.fields.get(&e[1])?.clone();
                let i = match idx {
                    Some(i) => i,
                    None => fields.iter().position(|&f| self.w.defs[f as usize].name == name)?,
                };
                let fd = *fields.get(i)?;
                let args = self.list(e[2]);
                let ft = self.s.tcx.subst(self.w.ty_of[fd as usize], &args);
                Some((i as u32, self.norm_now(bi, ft)))
            }
            _ => None,
        }
    }

    pub fn is_union(&self, t: u32) -> bool {
        let e = self.ent(t);
        e[0] == tk::ADT && self.w.kind(e[1]) == dk::UNION
    }

    pub fn is_copy(&mut self, bi: usize, t: u32) -> bool {
        if let Some(&c) = self.cap_copy.get(&(bi as u32, t)) {
            return c;
        }
        let tr = self.f.lookup("core::marker::Copy");
        let env = self.bi[bi].env;
        let c = tr != u32::MAX && self.s.eval(tr, &[t], env).ans.status == Status::Ok;
        self.cap_copy.insert((bi as u32, t), c);
        c
    }

    /// `t: UseCloned` (ergonomic_clones: `x.use` and `use ||` captures clone such a value).
    pub fn is_use_cloned(&mut self, bi: usize, t: u32) -> bool {
        let tr = self.f.lookup("core::clone::UseCloned");
        let env = self.bi[bi].env;
        tr != u32::MAX && self.s.eval(tr, &[t], env).ans.status == Status::Ok
    }

    pub fn has_drop_impl(&mut self, bi: usize, t: u32) -> bool {
        if self.kind(t) != tk::ADT {
            return false;
        }
        let tr = self.f.lookup("core::ops::drop::Drop");
        let env = self.bi[bi].env;
        tr != u32::MAX && self.s.eval(tr, &[t], env).ans.status == Status::Ok
    }

    pub fn place_text(&mut self, p: &Place) -> String {
        let mut s = self.f.sym(p.name);
        for (i, pr) in p.projs.iter().enumerate() {
            match pr.k {
                PK::Deref => s = format!("*{s}"),
                PK::Field(idx, var) => {
                    let e = self.ent(p.ty_before(i));
                    let name = match e[0] {
                        tk::ADT => {
                            let owner = if self.w.kind(e[1]) == dk::ENUM {
                                self.f.variants.get(&e[1]).and_then(|v| v.get(var as usize)).copied().unwrap_or(e[1])
                            } else {
                                e[1]
                            };
                            let fd = self.f.fields.get(&owner).and_then(|v| v.get(idx as usize)).copied();
                            match fd {
                                Some(f) if self.f.ctor[owner as usize] != 1 => self.f.sym(self.w.defs[f as usize].name),
                                _ => idx.to_string(),
                            }
                        }
                        _ => idx.to_string(),
                    };
                    s = format!("{s}.{name}");
                }
                PK::Index => s = format!("{s}[]"),
                PK::Subslice => s = format!("{s}[..]"),
            }
        }
        s
    }
}
