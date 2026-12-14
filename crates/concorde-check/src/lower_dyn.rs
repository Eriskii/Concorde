//! `dyn Trait<Args, Assoc = T> + Auto` written inside bodies: the interner's object type
//! `[principal | NONE, #autos, autos.., #args, args.., #bindings, (item, term)..]`, autos sorted by def, bindings by item.
//! A bare trait path (`&Tr`, `Box<Fn(u8) -> u8>`, editions 2015 and 2018) is the same object type.

use crate::ast::k;
use crate::cx::Chk;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{tk, ty};
use concorde_ty::solve_cpu::consts::dyf;
use concorde_ty::solve_cpu::world::NS_TYPE;

impl Chk<'_> {
    pub fn lower_dyn(&mut self, bi: usize, n: u32) -> u32 {
        let b = self.bodies[bi];
        let (mut principal, mut autos, mut args, mut binds) = (u32::MAX, vec![], vec![], vec![]);
        for bound in b.kid_list(n) {
            if b.kind[bound as usize] != k::TRAIT_BOUND || b.fl(bound) & k::F_MAYBE != 0 {
                continue;
            }
            let r = b.res[bound as usize];
            if res::class(r) != res::DEF || self.w.kind(res::payload(r)) != dk::TRAIT {
                self.unsupported(bi, "dyn bound is not a trait");
                return ty::ERROR;
            }
            let tr = res::payload(r);
            if self.w.flags(tr) & dyf::AUTO != 0 {
                autos.push(tr);
                continue;
            }
            // `PointeeSized` is no bound at all (rustc removes it before the solver): `dyn PointeeSized + Send` is
            // `dyn Send` (tests/ui `dyn-compatibility/pointeesized.rs`: two `TypeId`s).
            if self.w.lk(tr) == concorde_ty::solve_cpu::consts::lk::POINTEE_SIZED {
                continue;
            }
            if principal != u32::MAX {
                self.unsupported(bi, "dyn with several principal traits");
                return ty::ERROR;
            }
            principal = tr;
            if !self.dyn_principal(bi, bound, tr, &mut args, &mut binds) {
                return ty::ERROR;
            }
        }
        let sig = self.binder_sig(bi, n);
        self.mk_dyn(principal, autos, &args, binds, sig)
    }

    /// A type path naming a trait: a trait object without `dyn` (editions 2015 and 2018, rustc's
    /// `TraitObjectSyntax::None`; later editions reject it). An auto trait alone is an object with no principal.
    pub fn lower_bare_dyn(&mut self, bi: usize, n: u32, tr: u32) -> u32 {
        if self.w.flags(tr) & dyf::AUTO != 0 {
            return self.mk_dyn(u32::MAX, vec![tr], &[], vec![], 0);
        }
        let (mut args, mut binds) = (vec![], vec![]);
        if !self.dyn_principal(bi, n, tr, &mut args, &mut binds) {
            return ty::ERROR;
        }
        let sig = self.binder_sig(bi, n);
        self.mk_dyn(tr, vec![], &args, binds, sig)
    }

    /// The arguments and bindings of the principal trait `tr`, written in the last path segment of `holder` (a
    /// `TRAIT_BOUND`, or a bare trait's `TY_PATH`).
    fn dyn_principal(
        &mut self,
        bi: usize,
        holder: u32,
        tr: u32,
        args: &mut Vec<u32>,
        binds: &mut Vec<(u32, u32)>,
    ) -> bool {
        let b = self.bodies[bi];
        let Some(&seg) = b.children(holder).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect::<Vec<_>>().last()
        else {
            return false;
        };
        let me = ty::ERROR;
        if b.fl(seg) & k::F_PAREN_ARGS != 0 {
            let tys: Vec<u32> =
                b.children(seg).filter(|&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&b.kind[c as usize])).collect();
            let has_ret = b.fl(seg) & k::F_HAS_RET != 0;
            let (ins, ret) = if has_ret { (&tys[..tys.len() - 1], Some(tys[tys.len() - 1])) } else { (&tys[..], None) };
            let ins: Vec<u32> = ins.iter().map(|&c| self.lower_ty(bi, c)).collect();
            args.push(self.tuple(&ins));
            let rt = ret.map_or(ty::UNIT, |c| self.lower_ty(bi, c));
            binds.push((self.lang.fn_once_output, rt));
        } else {
            let given = self.seg_args(bi, seg).unwrap_or_default();
            let all = self.complete_args(
                tr,
                &[Some(me)].iter().copied().chain(given.iter().copied()).collect::<Vec<_>>(),
                false,
            );
            args.extend_from_slice(&all[1..]);
            for ab in b.children(seg).filter(|&c| b.kind[c as usize] == k::ASSOC_BINDING).collect::<Vec<_>>() {
                if b.fl(ab) & k::F_ASSOC_BOUND != 0 {
                    continue;
                }
                if b.fl(ab) & k::F_HAS_ARGS != 0 {
                    let ga = b.children(ab).find(|&c| b.kind[c as usize] == k::GENERIC_ARGS);
                    if ga.is_some_and(|g| b.children(g).any(|c| b.kind[c as usize] != k::LIFETIME)) {
                        continue;
                    }
                }
                let Some(tn) = b.children(ab).last() else { continue };
                let term = self.lower_ty(bi, tn);
                if let Some((item, _)) = self.trait_item(tr, &[me], b.payload[ab as usize], NS_TYPE, 0) {
                    binds.push((item, term));
                }
            }
        }
        true
    }

    /// The object type; `sig` its binder signature (`Chk::binder_sig`).
    fn mk_dyn(
        &mut self,
        principal: u32,
        mut autos: Vec<u32>,
        args: &[u32],
        mut binds: Vec<(u32, u32)>,
        sig: u32,
    ) -> u32 {
        autos.sort_unstable();
        autos.dedup();
        binds.sort_unstable();
        let mut l = vec![principal, autos.len() as u32];
        l.extend(&autos);
        l.push(args.len() as u32);
        l.extend(args);
        l.push(binds.len() as u32);
        for (i, t) in binds {
            l.extend([i, t]);
        }
        let lid = self.s.tcx.intern_list(&l);
        self.mk(tk::DYN, lid, sig)
    }
}
