//! Binder signatures of the fn pointer and trait object types written in bodies (`concorde_ty::binder`, the walk the
//! header lowering runs on the GPU): the same walk over the flat body, so `for<'a> fn(&'a u8)` in a body and in a
//! signature are one type.

use crate::ast::{Body, k};
use crate::cx::Chk;
use concorde_resolve::consts::{dk, res};
use concorde_ty::binder::{PathKind, Syntax, signature};
use concorde_ty::solve_cpu::consts::dyf;
use concorde_ty::solve_cpu::world::NS_TYPE;

struct BodySyntax<'a, 'c> {
    chk: &'a Chk<'c>,
    b: &'a Body,
}

impl BodySyntax<'_, '_> {
    fn named(&self, n: u32) -> PathKind {
        let r = self.b.res[n as usize];
        if res::class(r) != res::DEF || self.b.rest[n as usize] & 0xFF != 0 {
            return PathKind::Other;
        }
        let d = res::payload(r);
        let lts = self.chk.f.lifetimes.get(&d).copied().unwrap_or(0) as u32;
        match self.chk.w.kind(d) {
            dk::STRUCT | dk::ENUM | dk::UNION => PathKind::Adt { lts },
            dk::TY_ALIAS => PathKind::Alias { lts },
            dk::TRAIT => PathKind::Trait {
                lts,
                nargs: self.chk.w.gen_total[d as usize].saturating_sub(1),
                auto: self.chk.w.flags(d) & dyf::AUTO != 0,
            },
            _ => PathKind::Other,
        }
    }

    /// The associated type `name` of trait `tr` or of one of its supertraits (by def; no arguments needed).
    fn assoc_def(&self, tr: u32, name: u32, depth: u32) -> Option<u32> {
        if let Some(&i) = self.chk.w.assoc.get(&(tr, NS_TYPE | (name & 0x7FFF_FFFF))) {
            return Some(i);
        }
        if depth > 6 {
            return None;
        }
        self.chk.w.preds_of(tr).iter().find_map(|pr| {
            (pr.kind == concorde_ty::consts::pk::TRAIT && pr.tags & concorde_ty::consts::pk::TAG_SUPER != 0)
                .then(|| self.assoc_def(pr.b, name, depth + 1))
                .flatten()
        })
    }
}

impl Syntax for BodySyntax<'_, '_> {
    fn kind(&self, n: u32) -> u16 {
        self.b.kind[n as usize]
    }
    fn flags(&self, n: u32) -> u32 {
        self.b.fl(n)
    }
    fn payload(&self, n: u32) -> u32 {
        self.b.payload[n as usize]
    }
    fn parent(&self, n: u32) -> u32 {
        self.b.parent[n as usize]
    }
    fn size(&self, n: u32) -> u32 {
        self.b.size[n as usize]
    }
    fn path(&self, n: u32) -> PathKind {
        if self.b.fl(n) & k::F_QSELF != 0 { PathKind::Other } else { self.named(n) }
    }
    fn bound(&self, n: u32) -> PathKind {
        match self.named(n) {
            t @ PathKind::Trait { .. } => t,
            _ => PathKind::Other,
        }
    }
    fn binding_rank(&self, obj: u32, term: u32) -> u32 {
        let b = self.b;
        // The principal's path segment and trait.
        let (holder, tr) = if b.kind[obj as usize] == k::TY_PATH {
            (obj, res::payload(b.res[obj as usize]))
        } else {
            let Some(tb) = b.children(obj).find(|&c| {
                b.kind[c as usize] == k::TRAIT_BOUND
                    && matches!(self.named(c), PathKind::Trait { auto: false, .. })
                    && b.fl(c) & k::F_MAYBE == 0
            }) else {
                return 0;
            };
            (tb, res::payload(b.res[tb as usize]))
        };
        let Some(seg) = b.children(holder).filter(|&c| b.kind[c as usize] == k::PATH_SEG).last() else { return 0 };
        if b.fl(seg) & k::F_PAREN_ARGS != 0 {
            // `Fn(..) -> R`: `Output` is the one binding.
            return 0;
        }
        let items: Vec<(u32, u32)> = b
            .children(seg)
            .filter(|&c| b.kind[c as usize] == k::ASSOC_BINDING && b.fl(c) & (k::F_ASSOC_BOUND | k::F_HAS_ARGS) == 0)
            .filter_map(|ab| {
                let t = b.children(ab).last()?;
                Some((self.assoc_def(tr, b.payload[ab as usize], 0)?, t))
            })
            .collect();
        let Some(&(mine, _)) = items.iter().find(|x| x.1 == term) else { return 0 };
        items.iter().filter(|x| x.0 < mine).count() as u32
    }
    fn sym_static(&self) -> u32 {
        self.chk.f.sym_static
    }
    fn sym_anon(&self) -> u32 {
        self.chk.f.sym_anon
    }
}

impl Chk<'_> {
    /// The binder signature (`b` word) of the fn pointer or trait object type written at node `n` of body `bi`: 0, or
    /// its list.
    pub fn binder_sig(&mut self, bi: usize, n: u32) -> u32 {
        let b = self.bodies[bi];
        let (words, _) = signature(&BodySyntax { chk: self, b }, n);
        if words.is_empty() { 0 } else { self.s.tcx.intern_list(&words) }
    }
}
