//! The read-only tables the solver needs, as plain Rust vectors: per-def facts, predicate rows, the impl records and
//! their sorted index. `build` copies them from the T1/T2 results (the GPU buffers are shared memory, so this is a
//! linear pass over arrays, no GPU work).

use super::consts::LANG;
use super::tcx::FxMap;
use crate::consts::NONE;
use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic per-instance identity for `World` (prevents `SharedGoalCache` pointer-reuse ABA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WorldId(pub(crate) u64);

impl Default for WorldId {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        WorldId(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DefInfo {
    pub kind: u32,
    pub parent: u32,
    pub name: u32,
    pub node: u32,
}

/// One predicate row of a def (`consts::pk` kinds).
#[derive(Clone, Copy, Debug)]
pub struct Pred {
    pub kind: u32,
    pub tags: u32,
    pub neg: bool,
    /// Trait clause: argument list `[Self, args..]`. Projection clause: the alias type.
    pub a: u32,
    /// Trait clause: the trait def. Projection clause: the term.
    pub b: u32,
}

/// An impl record of the T2 index.
#[derive(Clone, Copy, Debug)]
pub struct ImplRec {
    pub def: u32,
    pub trait_def: u32,
    pub self_ty: u32,
    pub flags: u32,
    pub simp: u32,
    /// Trait ref as an argument list `[Self, args..]`.
    pub tref: u32,
    pub node: u32,
    pub reservation: bool,
}

#[derive(Default)]
pub struct World {
    pub(crate) id: WorldId,
    pub defs: Vec<DefInfo>,
    pub gen_total: Vec<u32>,
    pub gen_own: Vec<u32>,
    pub ty_of: Vec<u32>,
    pub lang: Vec<u8>,
    pub dflags: Vec<u32>,
    pub pred_first: Vec<u32>,
    pub pred_count: Vec<u32>,
    pub preds: Vec<Pred>,
    pub impls: Vec<ImplRec>,
    /// Per impl record (parallel to `impls`): the crate id that defines the impl (`NONE` if unknown).
    pub impl_krate: Vec<u32>,
    /// Per crate id `0..n_crates`: transitive reachability bitset of crates visible from that crate (reflexive).
    /// Empty in synthetic worlds that do not restrict impl visibility by crate graph.
    pub crate_deps: Vec<Vec<u64>>,
    /// Per def: the trait an impl def implements (`NONE` for inherent impls and other defs).
    pub impl_trait: Vec<u32>,
    /// Sorted trait impls `(trait, simplified self type, impl record)`.
    pub tent: Vec<[u32; 3]>,
    /// Per trait def: `(first, first blanket | NONE, end)` into `tent`.
    pub tseg: Vec<[u32; 3]>,
    pub spec_parent: Vec<u32>,
    pub assoc: FxMap<(u32, u32), u32>,
    /// Fields of structs, unions and enum variants in def order; for an enum, its variants.
    pub fields: FxMap<u32, Vec<u32>>,
    pub lang_def: LangDefs,
    /// Associated fns of each trait, in def order.
    pub trait_fns: FxMap<u32, Vec<u32>>,
    /// Associated types (without generics of their own) of each trait, in def order.
    pub trait_tys: FxMap<u32, Vec<u32>>,
    /// Type and const parameters of each trait, in def order: the one at position `k` has index `1 + k` (after
    /// `Self`). Their names make `Self: Trait<identity args>` in a trait's env the types its signatures use.
    pub trait_params: FxMap<u32, Vec<u32>>,
    /// Param envs computed ahead of time for many defs at once (empty unless a caller installs them): clause lists,
    /// and def -> index into `envs`. Every `Solver::new` starts with them, so `env_of_def` only looks them up.
    pub envs: Vec<Vec<super::goal::Clause>>,
    pub env_of: FxMap<u32, u32>,
    /// Cached `(envs.len(), hash_env_table(&envs))` populated by [`World::set_envs`] so `Solver::new` avoids
    /// re-hashing every clause in `w.envs` per worker/shard/crate.
    pub(crate) envs_tag: (usize, u64),
    /// Enums with a `repr(int)`: def -> the integer type id of `<E as DiscriminantKind>::Discriminant` (others have
    /// `isize`).
    pub discr_ty: FxMap<u32, u32>,
}

/// The def of each lang item of `LANG` (`NONE` when absent), by index (`lk::* - 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LangDefs(pub [u32; LANG.len()]);

impl Default for LangDefs {
    fn default() -> Self {
        LangDefs([0; LANG.len()])
    }
}

impl std::ops::Index<usize> for LangDefs {
    type Output = u32;
    fn index(&self, i: usize) -> &u32 {
        &self.0[i]
    }
}

impl std::ops::IndexMut<usize> for LangDefs {
    fn index_mut(&mut self, i: usize) -> &mut u32 {
        &mut self.0[i]
    }
}

pub const NS_TYPE: u32 = 0;
pub const NS_VALUE: u32 = 1 << 31;

impl World {
    /// Installs ahead-of-time param envs and precomputes their content fingerprint once so every subsequent
    /// `Solver::new` shares it in O(1).
    pub fn set_envs(&mut self, envs: Vec<Vec<super::goal::Clause>>, env_of: FxMap<u32, u32>) {
        self.set_envs_with_tag(envs, env_of, 0);
    }

    /// Like [`World::set_envs`], reusing a precomputed [`super::solver::hash_env_table`] fingerprint (`tag != 0`) so
    /// installing an already-fingerprinted `EnvTable` avoids re-hashing every clause serially.
    pub fn set_envs_with_tag(&mut self, envs: Vec<Vec<super::goal::Clause>>, env_of: FxMap<u32, u32>, tag: u64) {
        let tag = if envs.is_empty() {
            0
        } else if tag != 0 {
            debug_assert_eq!(tag, super::solver::hash_env_table(&envs));
            tag
        } else {
            super::solver::hash_env_table(&envs)
        };
        self.envs_tag = (envs.len(), tag);
        self.envs = envs;
        self.env_of = env_of;
    }

    #[inline]
    pub(crate) fn cached_envs_tag(&self) -> u64 {
        if self.envs_tag.1 != 0 && self.envs_tag.0 == self.envs.len() { self.envs_tag.1 } else { 0 }
    }

    /// Kind of a def (0 for stand-in defs beyond the table, such as closures of the oracle harness).
    pub fn kind(&self, d: u32) -> u32 {
        self.defs.get(d as usize).map_or(0, |x| x.kind)
    }

    pub fn parent(&self, d: u32) -> u32 {
        self.defs.get(d as usize).map_or(NONE, |x| x.parent)
    }

    /// The parent whose generics and where-clauses `d` inherits: `NONE` at a module, and for an item declared in a
    /// body (its parent is the fn, const or static that holds it), which sees nothing of the enclosing item (as in
    /// rustc).
    pub fn generics_parent(&self, d: u32) -> u32 {
        use concorde_resolve::consts::dk;
        let p = self.parent(d);
        if p == NONE
            || matches!(self.kind(p), dk::MOD | dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC)
        {
            NONE
        } else {
            p
        }
    }

    /// The trait the impl `d` implements, `NONE` for an inherent impl or another kind of def.
    pub fn trait_of_impl(&self, d: u32) -> u32 {
        self.impl_trait.get(d as usize).copied().unwrap_or(NONE)
    }

    /// Lang item index + 1 of `d` (`consts::lk`), 0 if none.
    pub fn lk(&self, d: u32) -> u32 {
        self.lang.get(d as usize).copied().unwrap_or(0) as u32
    }

    pub fn flags(&self, d: u32) -> u32 {
        self.dflags.get(d as usize).copied().unwrap_or(0)
    }

    pub fn preds_of(&self, d: u32) -> &[Pred] {
        let (f, n) = (self.pred_first[d as usize] as usize, self.pred_count[d as usize] as usize);
        &self.preds[f..f + n]
    }

    /// The associated item of `parent` (a trait or an impl) with the name and namespace of `item`.
    pub fn assoc_like(&self, parent: u32, item: u32) -> Option<u32> {
        let d = &self.defs[item as usize];
        let ns = if d.kind == concorde_resolve::consts::dk::ASSOC_TY { NS_TYPE } else { NS_VALUE };
        self.assoc.get(&(parent, ns | (d.name & 0x7FFF_FFFF))).copied()
    }

    /// Whether impl record `rec` is defined in a crate transitively reachable from `from_krate`.
    /// Returns `true` when `crate_deps` is empty or `from_krate`/`impl_krate` is out of range.
    #[inline]
    pub fn impl_visible(&self, from_krate: u32, rec: u32) -> bool {
        let Some(bits) = self.crate_deps.get(from_krate as usize) else {
            return true;
        };
        let Some(&ik) = self.impl_krate.get(rec as usize) else {
            return true;
        };
        if ik == NONE {
            return true;
        }
        bits.get((ik as usize) >> 6).is_none_or(|&w| (w >> (ik & 63)) & 1 != 0)
    }

    /// Trait segment bounds: exact-key range and blanket range in `tent` for `(trait, simp)`.
    pub fn impls_for(&self, trait_def: u32, simp: u32) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let Some(seg) = self.tseg.get(trait_def as usize).copied().filter(|s| s[0] != NONE) else {
            return (0..0, 0..0);
        };
        let hi = seg[2] as usize;
        let lo = seg[0] as usize;
        let exact = if simp == u32::MAX {
            0..0
        } else {
            let start = lo + self.tent[lo..hi].partition_point(|e| e[1] < simp);
            let end = start + self.tent[start..hi].iter().take_while(|e| e[1] == simp).count();
            start..end
        };
        let blanket = if seg[1] == NONE { 0..0 } else { seg[1] as usize..hi };
        (exact, blanket)
    }
}
