//! Trait solver: goal nodes, local/shared caches, and an iterative (no-recursion) work-queue driver.
//! Cycles fail for inductive traits and hold for coinductive traits; `Config::step_budget` bounds every root.

use super::consts::{MAX_DEPTH, STEP_BUDGET};
use super::goal::*;
use super::shared_cache::{SharedEntry, SharedKey};
use super::stats::Stats;
use super::tcx::{FxMap, Tcx};
use super::world::World;
use crate::consts::{UNSET, tf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum St {
    New,
    Active,
    Done,
}

pub(crate) enum Work {
    None,
    /// Inline zero-alloc wait state for `step_trait` with a single candidate awaiting its `op::CANDEVAL` child.
    TraitOne { packed: u32, reserved: bool },
    Trait(Box<super::step_trait::TraitWork>),
    /// Inline zero-alloc wait state for `step_eval` once `norm_done` holds (bit 0: asked `TRAIT`, bit 1: asked `CANDEVAL`).
    EvalFast(u8),
    EvalNorm(Box<super::step_trait::EvalNormWork>),
    Cand(Box<super::step_cand::CandWork>),
    /// Inline zero-alloc wait state for `step_proj` while waiting on its `op::TRAIT` child.
    ProjWaitTrait,
    Proj(Box<super::step_proj::ProjWork>),
    /// Inline zero-alloc wait state for `step_norm` on a bare leaf `ALIAS_PROJ` waiting on its `op::PROJ` child.
    NormLeaf,
    Norm(Box<super::step_proj::NormWork>),
}

pub(crate) struct Node {
    pub key: Key,
    pub st: St,
    pub ans: Answer,
    pub work: Work,
    pub child_rounds: u32,
    pub rounds: u32,
    pub cyc: bool,
    pub root: u32,
    /// The first trait whose goal answered `No` somewhere below this goal (`NONE` if none).
    pub taint: u32,
}

pub(crate) enum Step {
    Done(Answer),
    Wait,
}

#[derive(Clone, Copy)]
pub struct Config {
    pub step_budget: u32,
    pub max_depth: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config { step_budget: STEP_BUDGET, max_depth: MAX_DEPTH }
    }
}

/// A param env: elaborated where-clauses.
#[derive(Default, Clone)]
pub struct Env {
    pub clauses: Vec<Clause>,
    /// True when all clauses in `clauses` already ran through `add_item_bounds_from` + `normalize_env_clauses`.
    pub(crate) elaborated: bool,
}

/// The clauses of env `id` (see `Solver::envs`): a free function over the two tables (the solver's `table`, its
/// own additions), so callers keep their other fields borrowable.
#[inline]
pub(crate) fn env_clauses<'a>(table: &'a [Vec<Clause>], own: &'a [Env], id: u32) -> &'a [Clause] {
    match (id as usize).checked_sub(1) {
        None => &[],
        Some(i) if i < table.len() => &table[i],
        Some(i) => &own[i - table.len()].clauses,
    }
}

/// Param envs computed ahead of time (`World::envs`, `World::env_of`): clause lists, def -> index into them, and an
/// optional precomputed content fingerprint (`tag == 0` falls back to `World::cached_envs_tag` or lazy hashing).
#[derive(Clone, Copy)]
pub struct EnvTable<'w> {
    pub envs: &'w [Vec<Clause>],
    pub env_of: &'w FxMap<u32, u32>,
    pub tag: u64,
}

/// The result of a root goal. `vars[k]` is the caller's variable that canonical variable `k` stands for.
#[derive(Clone, Debug)]
pub struct Solution {
    pub ans: Answer,
    pub vars: Vec<u32>,
    /// The first trait that answered `No` below this goal (`NONE` if none): a hint for where a mismatch came from.
    pub taint: u32,
}

/// Compact root-goal cache key packing 7 `u32` words into 4 `u64` `Hasher::write_u64` calls (~2× fewer CRC32C ops).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct RawKey(pub [u32; 7]);

impl std::hash::Hash for RawKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.0[0] as u64 | ((self.0[1] as u64) << 32));
        state.write_u64(self.0[2] as u64 | ((self.0[3] as u64) << 32));
        state.write_u64(self.0[4] as u64 | ((self.0[5] as u64) << 32));
        state.write_u32(self.0[6]);
    }
}

/// Inline-small canonical var mapping for `Solver::raw`: zero heap allocations for `0..=2` inference vars (~98% of
/// root goals) and 16B compact storage vs 24B `Vec<u32>`.
#[derive(Clone)]
pub(crate) enum RawVars {
    Inline([u32; 2], u8),
    Heap(Vec<u32>),
}

impl RawVars {
    #[inline]
    fn from_slice(vars: &[u32]) -> Self {
        match vars {
            [] => Self::Inline([0, 0], 0),
            &[a] => Self::Inline([a, 0], 1),
            &[a, b] => Self::Inline([a, b], 2),
            _ => Self::Heap(vars.to_vec()),
        }
    }

    #[inline]
    fn to_vec(&self) -> Vec<u32> {
        match self {
            Self::Inline(_, 0) => Vec::new(),
            Self::Inline(buf, n) => buf[..*n as usize].to_vec(),
            Self::Heap(v) => v.clone(),
        }
    }
}

/// A solver's owned memory (`Solver::into_owned`), freed when dropped (nothing reads it).
#[allow(clippy::type_complexity)]
pub struct Owned(
    #[allow(dead_code)]
    Box<(
        Option<Tcx>,
        Vec<Node>,
        FxMap<Key, u32>,
        FxMap<RawKey, (u32, RawVars)>,
        Vec<Env>,
        Vec<u32>,
        FxMap<u32, u32>,
        FxMap<(u32, u32), u32>,
    )>,
);

pub struct Solver<'w> {
    pub tcx: Tcx,
    pub w: &'w World,
    pub(crate) table: EnvTable<'w>,
    /// Content fingerprint of `table.envs` (`0` = uncomputed / empty), avoiding raw-pointer ABA in `SharedKey`.
    env_table_tag: AtomicU64,
    pub cfg: Config,
    pub stats: Stats,
    pub(crate) nodes: Vec<Node>,
    pub(crate) cache: FxMap<Key, u32>,
    /// Root-goal cache keyed by raw caller args (`raw_key`).
    pub(crate) raw: FxMap<RawKey, (u32, RawVars)>,
    /// Solver-local param envs (id 0 = empty, `1..=table.envs.len()` = world envs, then these).
    pub(crate) envs: Vec<Env>,
    pub(crate) want: Vec<u32>,
    pub(crate) def_envs: FxMap<u32, u32>,
    pub(crate) contrib_envs: FxMap<[u32; 8], u32>,
    pub(crate) opaque_envs: FxMap<(u32, u32), u32>,
    /// Concrete opaque envs -> `(base_env, sorted opaque ty ids)` so child goals never re-stack duplicate opaque envs.
    pub(crate) opaque_env_base: FxMap<u32, (u32, Vec<u32>)>,
    /// Open opaque envs (holding canonical vars) -> base env they extend (`child_env`).
    pub(crate) open_envs: FxMap<u32, u32>,
    cur_root: u32,
    dstack: Vec<(u32, usize)>,
    pub(crate) covers: FxMap<(u32, u32), bool>,
    /// Optional crate visibility filter (`Some(k)` hides impls unreachable from `k` in `World::crate_deps`).
    pub(crate) cur_krate: Option<u32>,
    /// Revealed `ALIAS_OPAQUE -> hidden` mappings for post-analysis lowering/layout normalization.
    pub(crate) opaque_hidden: FxMap<u32, u32>,
    /// Reusable scratch buffer for `root_goal` canonicalization of `> 4`-arg goals (`FTLC #4` zero-churn scratch).
    canon_scratch: Vec<u32>,
    pub last_taint: u32,
}

impl<'w> Solver<'w> {
    /// The predicate rows of `d`, read in place (the world outlives the solver, so they borrow nothing of it).
    #[inline]
    pub(crate) fn preds(&self, d: u32) -> &'w [super::world::Pred] {
        let w: &'w World = self.w;
        w.preds_of(d)
    }

    /// The clauses of param env `id`.
    pub fn env_list(&self, id: u32) -> &[Clause] {
        env_clauses(self.table.envs, &self.envs, id)
    }

    pub fn new(w: &'w World, tcx: Tcx) -> Solver<'w> {
        Solver::with_envs(w, tcx, EnvTable { envs: &w.envs, env_of: &w.env_of, tag: w.cached_envs_tag() })
    }

    /// A solver that reads `table` as the envs computed ahead of time instead of the world's (`tcx` must hold their
    /// types): a table built while solvers without it already run.
    pub fn with_envs(w: &'w World, tcx: Tcx, table: EnvTable<'w>) -> Solver<'w> {
        let cached_tag = if table.tag != 0 {
            table.tag
        } else if std::ptr::eq(table.envs.as_ptr(), w.envs.as_ptr()) && table.envs.len() == w.envs.len() {
            w.cached_envs_tag()
        } else {
            0
        };
        Solver {
            tcx,
            w,
            table,
            env_table_tag: AtomicU64::new(cached_tag),
            cfg: Config::default(),
            stats: Stats::default(),
            nodes: Vec::new(),
            cache: FxMap::default(),
            raw: FxMap::default(),
            envs: Vec::new(),
            want: Vec::new(),
            def_envs: FxMap::default(),
            contrib_envs: FxMap::default(),
            opaque_envs: FxMap::default(),
            opaque_env_base: FxMap::default(),
            open_envs: FxMap::default(),
            cur_root: 0,
            dstack: Vec::new(),
            covers: FxMap::default(),
            cur_krate: None,
            opaque_hidden: FxMap::default(),
            canon_scratch: Vec::new(),
            last_taint: crate::consts::NONE,
        }
    }

    /// Registers a revealed `ALIAS_OPAQUE -> hidden` mapping for post-analysis lowering/layout normalization,
    /// invalidating local goal caches if a new mapping is added.
    pub fn reveal_opaque(&mut self, opaque: u32, hidden: u32) {
        if opaque != hidden && self.opaque_hidden.insert(opaque, hidden) != Some(hidden) {
            self.cache_clear();
        }
    }

    pub fn has_revealed_opaques(&self) -> bool {
        !self.opaque_hidden.is_empty()
    }

    /// Registers a revealed `ck::UNEVAL -> ck::VALUE` const mapping (`CONST_TAG | list_id`) for post-analysis
    /// lowering/monomorphization (e.g. impls over `const fn`-computed array lengths like `brotli-decompressor`'s
    /// `HuffmanTable`), invalidating local goal caches if a new mapping is added.
    pub fn reveal_const(&mut self, uneval: u32, value: u32) {
        if uneval != value
            && (uneval & value) & crate::consts::CONST_TAG != 0
            && self.tcx.revealed_consts.insert(uneval, value) != Some(value)
        {
            self.cache_clear();
        }
    }

    pub fn has_revealed_consts(&self) -> bool {
        !self.tcx.revealed_consts.is_empty()
    }

    /// Collects all unique ground `ck::UNEVAL` consts (`CONST_TAG | list_id`, no free params) appearing in the
    /// trait-ref headers of impls of `trait_def`. Callers with a const evaluator (e.g. `concorde-lower`) can evaluate
    /// these and feed them back via [`Solver::reveal_const`] to disambiguate `Ambig` impl selection.
    pub fn trait_impl_uneval_consts(&self, trait_def: u32) -> Vec<u32> {
        use crate::consts::{CONST_TAG, ck};
        let mut out = Vec::new();
        let Some(&[lo, _, hi]) = self.w.tseg.get(trait_def as usize) else {
            return out;
        };
        let mut stack = Vec::new();
        let mut kids = Vec::new();
        let mut seen = FxMap::<u32, ()>::default();
        for &[_, _, rec] in &self.w.tent[lo as usize..hi as usize] {
            let tref = self.w.impls[rec as usize].tref;
            if tref == 0 || tref == UNSET {
                continue;
            }
            stack.extend_from_slice(self.tcx.list(tref));
            while let Some(x) = stack.pop() {
                if x == 0 || x == UNSET {
                    continue;
                }
                if x & CONST_TAG != 0 {
                    let l = self.tcx.list(x & !CONST_TAG);
                    if l.first() == Some(&ck::UNEVAL)
                        && self.tcx.arg_flags(x) & tf::HAS_PARAM == 0
                        && !out.contains(&x)
                    {
                        out.push(x);
                    }
                    continue;
                }
                if seen.insert(x, ()).is_some() {
                    continue;
                }
                kids.clear();
                self.tcx.kids(x, &mut kids);
                stack.extend_from_slice(&kids);
            }
        }
        out
    }

    /// Sets the active crate visibility filter (`Some(k)` hides impls from crates unreachable from `k` in
    /// `World::crate_deps`; `None` sees all impls). Clears the goal caches (`nodes`, `cache`, `raw`) when the active
    /// crate changes so impl selection from one crate never leaks into another.
    pub fn set_krate(&mut self, krate: Option<u32>) {
        if self.cur_krate != krate {
            self.cur_krate = krate;
            self.cache_clear();
        }
    }

    /// What the solver owns (its interner and caches), apart from the world and tables it borrows: to be freed on
    /// another thread (a check worker's solvers, which the check would otherwise wait for at its end).
    pub fn into_owned(self) -> Owned {
        let (tcx, mut o) = self.split_tcx();
        o.0.0 = Some(tcx);
        o
    }

    /// The interner, and the rest of what the solver owns (`into_owned`).
    pub fn split_tcx(self) -> (Tcx, Owned) {
        let Solver { tcx, nodes, cache, raw, envs, want, def_envs, opaque_envs, .. } = self;
        (tcx, Owned(Box::new((None, nodes, cache, raw, envs, want, def_envs, opaque_envs))))
    }

    pub fn add_env(&mut self, clauses: Vec<Clause>) -> u32 {
        self.envs.push(Env { clauses, elaborated: false });
        (self.table.envs.len() + self.envs.len()) as u32
    }

    /// Registers an already-elaborated param env (`env_of_def` / `env_with_opaques`) so later opaque extensions skip
    /// re-elaborating its prefix clauses.
    pub(crate) fn add_elaborated_env(&mut self, clauses: Vec<Clause>) -> u32 {
        self.envs.push(Env { clauses, elaborated: true });
        (self.table.envs.len() + self.envs.len()) as u32
    }

    /// Whether env `id` already had its item bounds elaborated (`id == 0`, precomputed `table.envs`, or `elaborated`).
    #[inline]
    pub(crate) fn env_is_elaborated(&self, id: u32) -> bool {
        match (id as usize).checked_sub(1) {
            None => true,
            Some(i) if i < self.table.envs.len() => true,
            Some(i) => self.envs.get(i - self.table.envs.len()).is_some_and(|e| e.elaborated),
        }
    }

    /// Forgets every goal (the interner keeps its types): the next root starts with a cold cache.
    pub fn cache_clear(&mut self) {
        self.nodes.clear();
        self.cache.clear();
        self.raw.clear();
    }

    fn node_for(&mut self, key: Key) -> (u32, bool) {
        match self.cache.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => (*e.get(), false),
            std::collections::hash_map::Entry::Vacant(v) => {
                let id = self.nodes.len() as u32;
                self.nodes.push(Node {
                    key,
                    st: St::New,
                    ans: Answer::default(),
                    work: Work::None,
                    child_rounds: 0,
                    rounds: 0,
                    cyc: false,
                    root: self.cur_root,
                    taint: crate::consts::NONE,
                });
                v.insert(id);
                self.stats.goals += 1;
                (id, true)
            }
        }
    }

    /// Requests the answer to `key` on behalf of node `me`. `None`: not computed yet, the child was added to
    /// `want`. `asked` records whether this slot looked the key up before (only first lookups count as cache hits).
    pub(crate) fn child(&mut self, me: u32, key: Key, asked: &mut Option<Key>) -> Option<(u32, Answer)> {
        let first = *asked != Some(key);
        *asked = Some(key);
        let (id, created) = self.node_for(key);
        if created
            && matches!(key.op(), op::EVAL | op::PROJ)
            && self.tcx.shared_goals.is_nonempty()
            && let Some(sk) = self.shared_key_for_list_goal(key)
            && let Some((ans, taint)) = self.shared_get(&sk)
        {
            let n = &mut self.nodes[id as usize];
            n.st = St::Done;
            n.ans = ans;
            n.rounds = 1;
            n.taint = taint;
            if first {
                self.stats.lookups += 1;
                self.stats.hits += 1;
                self.stats.hits_cross += 1;
            }
            let m = &mut self.nodes[me as usize];
            m.child_rounds = m.child_rounds.max(1);
            if m.taint == crate::consts::NONE {
                m.taint = taint;
            }
            return Some((id, ans));
        }
        if first {
            self.stats.lookups += 1;
            if !created && self.nodes[id as usize].st == St::Done {
                self.stats.hits += 1;
                if self.nodes[id as usize].root != self.cur_root {
                    self.stats.hits_cross += 1;
                }
            }
        }
        match self.nodes[id as usize].st {
            St::Done => {
                let (r, c, t) =
                    (self.nodes[id as usize].rounds, self.nodes[id as usize].cyc, self.nodes[id as usize].taint);
                let m = &mut self.nodes[me as usize];
                m.child_rounds = m.child_rounds.max(r);
                m.cyc |= c;
                if m.taint == crate::consts::NONE {
                    m.taint = t;
                }
                Some((id, self.nodes[id as usize].ans))
            }
            St::Active => {
                self.nodes[me as usize].cyc = true;
                self.stats.cycles += 1;
                Some((id, self.cycle_answer(key)))
            }
            St::New => {
                self.want.push(id);
                None
            }
        }
    }

    fn cycle_answer(&self, key: Key) -> Answer {
        let mut a = match key.op() {
            op::TRAIT | op::EVAL
                if self.w.flags(key.def()) & (super::consts::dyf::COINDUCTIVE | super::consts::dyf::AUTO) != 0 =>
            {
                Answer { status: Status::Ok, cand: CandKind::Auto, ..Default::default() }
            }
            op::TRAIT | op::EVAL | op::CANDEVAL | op::SPEC => Answer::of(Status::No),
            _ => Answer::err(Why::Child),
        };
        a.flags |= af::CYCLE;
        a
    }

    fn finish(&mut self, g: u32, ans: Answer) {
        let n = &mut self.nodes[g as usize];
        n.ans = ans;
        n.st = St::Done;
        n.work = Work::None;
        n.rounds = n.child_rounds + 1;
        if ans.status == Status::No
            && n.taint == crate::consts::NONE
            && matches!(n.key.op(), op::TRAIT | op::EVAL | op::PROJ)
        {
            n.taint = if n.key.op() == op::PROJ { self.w.parent(n.key.def()) } else { n.key.def() };
        }
    }

    /// Solves the goal `key` to completion (or budget) and returns its node.
    pub(crate) fn drive(&mut self, key: Key) -> u32 {
        self.cur_root += 1;
        let before = self.nodes.len();
        let (root, _) = self.node_for(key);
        if self.nodes[root as usize].st == St::Done {
            self.stats.root_hits += 1;
            return root;
        }
        let (mut steps, mut qmax) = (0u32, 1usize);
        let mut stack = std::mem::take(&mut self.dstack);
        stack.clear();
        stack.push((root, 0));
        while let Some(&(g, depth)) = stack.last() {
            if self.nodes[g as usize].st == St::Done {
                stack.pop();
                continue;
            }
            if steps >= self.cfg.step_budget {
                self.stats.note_overflow(false);
                for &(s, _) in &stack {
                    if self.nodes[s as usize].st != St::Done {
                        self.finish(s, Answer::err(Why::Overflow));
                        self.nodes[s as usize].cyc = true;
                    }
                }
                break;
            }
            steps += 1;
            self.nodes[g as usize].st = St::Active;
            self.want.clear();
            match self.step(g) {
                Step::Done(a) => {
                    self.finish(g, a);
                    stack.pop();
                }
                Step::Wait => {
                    let want = std::mem::take(&mut self.want);
                    let child_depth = depth + 1;
                    for &c in want.iter().rev() {
                        if self.nodes[c as usize].st != St::New {
                            continue;
                        }
                        if child_depth >= self.cfg.max_depth {
                            self.stats.note_overflow(true);
                            self.finish(c, Answer::err(Why::Depth));
                            self.nodes[c as usize].cyc = true;
                        } else {
                            stack.push((c, child_depth));
                            qmax = qmax.max(child_depth + 1);
                        }
                    }
                    self.want = want;
                }
            }
        }
        self.dstack = stack;
        // Results that rest on a provisional cycle are valid for this root only.
        // Multi-round non-cycle base-only `EVAL`/`PROJ` sub-goals are published to `SharedGoalCache` so other
        // check workers and lowering shards reuse expensive shared subtrees in O(1).
        for i in before..self.nodes.len() {
            if self.nodes[i].ans.status == Status::Err {
                let k = self.nodes[i].key;
                self.cache.remove(&k);
            } else if i as u32 == root {
                continue;
            } else if self.nodes[i].cyc {
                let k = self.nodes[i].key;
                self.cache.remove(&k);
            } else if self.nodes[i].st == St::Done
                && self.nodes[i].rounds >= 3
                && matches!(self.nodes[i].key.op(), op::EVAL | op::PROJ)
            {
                let (k, ans, taint) = (self.nodes[i].key, self.nodes[i].ans, self.nodes[i].taint);
                if let Some(sk) = self.shared_key_for_list_goal(k) {
                    self.shared_put(sk, ans, taint, false);
                }
            }
        }
        let n = &self.nodes[root as usize];
        self.stats.record_root(steps, qmax, n.rounds, self.nodes.len() - before);
        root
    }

    fn step(&mut self, g: u32) -> Step {
        match self.nodes[g as usize].key.op() {
            op::TRAIT => self.step_trait(g),
            op::EVAL => self.step_eval(g),
            op::CANDEVAL | op::SPEC => self.step_cand(g),
            op::PROJ => self.step_proj(g),
            op::NORM => self.step_norm(g),
            _ => Step::Done(Answer::err(Why::Unsupported)),
        }
    }

    // ---- the public interface -------------------------------------------------------------------------------

    /// The key of a root goal as the caller asked it (at most 4 arguments).
    fn raw_key(w0: u32, env: u32, elems: &[u32]) -> Option<RawKey> {
        if elems.len() > 4 {
            return None;
        }
        let mut k = [w0, env, elems.len() as u32, UNSET, UNSET, UNSET, UNSET];
        k[3..3 + elems.len()].copy_from_slice(elems);
        Some(RawKey(k))
    }

    /// A root goal asked before with the same arguments: its finished root node.
    fn raw_hit(&mut self, rk: &RawKey) -> Option<Solution> {
        let (g, rv) = self.raw.get(rk)?;
        let (g, vars) = (*g, rv.to_vec());
        self.cur_root += 1;
        self.stats.root_hits += 1;
        let n = &self.nodes[g as usize];
        let (ans, taint) = (n.ans, n.taint);
        self.last_taint = taint;
        Some(Solution { ans, vars, taint })
    }

    /// Build-wide cache key for a list-payload goal `Key` (`op::EVAL` / `op::PROJ`) using a stack slice.
    #[inline]
    fn shared_key_for_list_goal(&self, key: Key) -> Option<SharedKey> {
        // Never cache or look up `skip_env != 0` (`key.0[3] != 0`) goals under the normal `SharedKey`:
        // otherwise `step_proj`'s `Env -> Impl` fallback (`skip_env = 1`) poisons `SharedGoalCache` with
        // `Status::No` for an `Env`-satisfied trait goal (`typenum-1.20.1` `UInt<Ul, Bl>: LenFoo`)!
        if key.0[3] != 0 {
            return None;
        }
        let l = self.tcx.list(key.0[1]);
        if l.len() > 4 {
            return None;
        }
        let mut buf = [0u32; 4];
        let n = l.len();
        buf[..n].copy_from_slice(l);
        self.shared_key(key.0[0], key.0[2], &buf[..n])
    }

    /// Build-wide cache key for a base-only canonical root goal (`None` if custom budget, solver-local env, or any
    /// non-base type appears in `canon`).
    #[inline]
    fn shared_key(&self, w0: u32, env: u32, canon: &[u32]) -> Option<SharedKey> {
        if self.cfg.step_budget != STEP_BUDGET
            || self.cfg.max_depth != MAX_DEPTH
            || !self.opaque_hidden.is_empty()
            || !self.tcx.revealed_consts.is_empty()
            || canon.len() > 4
            || (env != 0 && env as usize > self.table.envs.len())
            || !canon.iter().all(|&e| self.tcx.is_base_ty(e))
        {
            return None;
        }
        let env_tag = if env == 0 {
            0
        } else {
            let tag = self.env_table_tag.load(Ordering::Relaxed);
            if tag != 0 {
                tag
            } else {
                let h = hash_env_table(self.table.envs);
                self.env_table_tag.store(h, Ordering::Relaxed);
                h
            }
        };
        let mut elems = [UNSET; 4];
        elems[..canon.len()].copy_from_slice(canon);
        Some(SharedKey {
            world: self.w.id.0,
            env_tag,
            w0,
            env,
            krate: self.cur_krate.unwrap_or(u32::MAX),
            len: canon.len() as u32,
            elems,
        })
    }

    #[inline]
    fn shared_get(&mut self, sk: &SharedKey) -> Option<(Answer, u32)> {
        let e = self.tcx.shared_goals.get(sk)?;
        let mut ans = e.ans;
        if !self.tcx.is_base_ty(ans.term) {
            debug_assert!(false, "SharedGoalCache returned non-base term {}", ans.term);
            return None;
        }
        if e.args_inline_len != u8::MAX {
            ans.args = self.tcx.intern_list(&e.args_inline[..e.args_inline_len as usize]);
        } else if !self.tcx.is_base_list(ans.args) {
            debug_assert!(false, "SharedGoalCache returned non-base args list {}", ans.args);
            return None;
        }
        if e.binds_inline_len != u8::MAX {
            ans.binds = self.tcx.intern_list(&e.binds_inline[..e.binds_inline_len as usize]);
        } else if !self.tcx.is_base_list(ans.binds) {
            debug_assert!(false, "SharedGoalCache returned non-base binds list {}", ans.binds);
            return None;
        }
        Some((ans, e.taint))
    }

    #[inline]
    fn pack_shared_list(&self, l: u32) -> Option<(u32, [u32; 4], u8)> {
        if self.tcx.is_base_list(l) {
            return Some((l, [0; 4], u8::MAX));
        }
        let s = self.tcx.list(l);
        if s.len() > 4 || !s.iter().all(|&e| self.tcx.is_base_ty(e)) {
            return None;
        }
        let mut inline = [0u32; 4];
        inline[..s.len()].copy_from_slice(s);
        Some((0, inline, s.len() as u8))
    }

    fn shared_put(&self, sk: SharedKey, mut ans: Answer, taint: u32, cyc: bool) {
        let op = sk.w0 >> 24;
        if cyc
            || ans.flags & af::CYCLE != 0
            || ans.status == Status::None
            || ans.status == Status::Err
            || (matches!(op, op::PROJ | op::NORM)
                && matches!(ans.status, Status::Ok | Status::Rigid)
                && (ans.term == 0 || ans.term == UNSET))
            || !self.tcx.is_base_ty(ans.term)
        {
            return;
        }
        let Some((args_id, args_inline, args_inline_len)) = self.pack_shared_list(ans.args) else { return };
        let Some((binds_id, binds_inline, binds_inline_len)) = self.pack_shared_list(ans.binds) else { return };
        ans.args = args_id;
        ans.binds = binds_id;
        self.tcx.shared_goals.insert(
            sk,
            SharedEntry { ans, taint, args_inline, args_inline_len, binds_inline, binds_inline_len },
        );
    }

    fn record_shared_hit(&mut self, key: Key, ans: Answer, taint: u32) -> u32 {
        match self.cache.entry(key) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let g = *e.get();
                if self.nodes[g as usize].st == St::Done {
                    return g;
                }
                let id = self.nodes.len() as u32;
                self.nodes.push(Node {
                    key,
                    st: St::Done,
                    ans,
                    work: Work::None,
                    child_rounds: 0,
                    rounds: 1,
                    cyc: false,
                    root: self.cur_root,
                    taint,
                });
                e.insert(id);
                id
            }
            std::collections::hash_map::Entry::Vacant(v) => {
                let id = self.nodes.len() as u32;
                self.nodes.push(Node {
                    key,
                    st: St::Done,
                    ans,
                    work: Work::None,
                    child_rounds: 0,
                    rounds: 1,
                    cyc: false,
                    root: self.cur_root,
                    taint,
                });
                v.insert(id);
                id
            }
        }
    }

    fn root_goal(&mut self, op: u32, def: u32, elems: &[u32], env: u32) -> Solution {
        let w0 = op << 24 | def & 0xFF_FFFF;
        let rk = Self::raw_key(w0, env, elems);
        if let Some(s) = rk.as_ref().and_then(|k| self.raw_hit(k)) {
            return s;
        }
        let mut flags = 0u32;
        for &e in elems {
            flags |= self.tcx.arg_flags(e);
        }
        let mut canon_stack = [0u32; 8];
        let mut canon_heap: Vec<u32> = Vec::new();
        let used_scratch;
        let (canon, vars): (&[u32], super::fold::CanonVars) = if flags & tf::HAS_INFER == 0 {
            used_scratch = false;
            (elems, super::fold::CanonVars::new())
        } else if elems.len() <= 8 {
            used_scratch = false;
            let n = elems.len();
            canon_stack[..n].copy_from_slice(elems);
            let vars = self.tcx.canonicalize_in_place_small(&mut canon_stack[..n]);
            (&canon_stack[..n], vars)
        } else {
            used_scratch = true;
            canon_heap = std::mem::take(&mut self.canon_scratch);
            canon_heap.clear();
            canon_heap.extend_from_slice(elems);
            let vars = self.tcx.canonicalize_in_place_small(&mut canon_heap);
            (&canon_heap, vars)
        };
        // Over the canonical arguments: the bounds of an opaque type whose arguments hold variables bind the goal's
        // variables (`opt(one(b'+'))`'s `impl Parser<I, Option<O>, E>`, its `I` still the caller's variable).
        // Canonicalization only renumbers `tk::INFER`, so `HAS_OPAQUE` on `elems` is invariant on `canon`.
        let env = if flags & tf::HAS_OPAQUE == 0 && self.open_envs.is_empty() {
            env
        } else {
            self.env_with_opaques(env, canon)
        };
        let payload = if op == op::NORM { canon[0] } else { self.tcx.intern_args_list(canon) };
        let key = Key([w0, payload, env, 0]);
        if let Some(&g) = self.cache.get(&key)
            && self.nodes[g as usize].st == St::Done
        {
            if used_scratch {
                self.canon_scratch = canon_heap;
            }
            self.cur_root += 1;
            self.stats.root_hits += 1;
            if let Some(k) = rk {
                self.raw.insert(k, (g, RawVars::from_slice(&vars)));
            }
            let n = &self.nodes[g as usize];
            if op != op::NORM {
                self.last_taint = n.taint;
            }
            return Solution { ans: n.ans, vars: vars.into_vec(), taint: n.taint };
        }
        let sk = self.shared_key(w0, env, canon);
        if used_scratch {
            self.canon_scratch = canon_heap;
        }
        if let Some(ref k) = sk
            && let Some((ans, taint)) = self.shared_get(k)
        {
            self.cur_root += 1;
            self.stats.root_hits += 1;
            let g = self.record_shared_hit(key, ans, taint);
            if let Some(rk) = rk {
                self.raw.insert(rk, (g, RawVars::from_slice(&vars)));
            }
            if op != op::NORM {
                self.last_taint = taint;
            }
            return Solution { ans, vars: vars.into_vec(), taint };
        }
        let steps_before = self.stats.steps;
        let g = self.drive(key);
        if let Some(sk) = sk {
            let n = &self.nodes[g as usize];
            if self.stats.steps - steps_before >= 4 || n.ans.cand == CandKind::Impl {
                self.shared_put(sk, n.ans, n.taint, n.cyc);
            }
        }
        let n = &self.nodes[g as usize];
        if let Some(k) = rk
            && n.ans.status != Status::Err
        {
            self.raw.insert(k, (g, RawVars::from_slice(&vars)));
        }
        if op != op::NORM {
            self.last_taint = n.taint;
        }
        Solution { ans: n.ans, vars: vars.into_vec(), taint: n.taint }
    }

    /// Selects a candidate for `args[0]: trait_def<args[1..]>` (no nested obligations unless the choice needs them).
    pub fn select(&mut self, trait_def: u32, args: &[u32], env: u32) -> Solution {
        self.root_goal(op::TRAIT, trait_def, args, env)
    }

    /// Whether `args[0]: trait_def<args[1..]>` holds: selection plus its nested obligations.
    pub fn eval(&mut self, trait_def: u32, args: &[u32], env: u32) -> Solution {
        self.root_goal(op::EVAL, trait_def, args, env)
    }

    /// Normalizes the projection `<args[0] as Trait<..>>::item<own>`; `args` is `[Self, trait args.., own args..]`.
    pub fn project(&mut self, item: u32, args: &[u32], env: u32) -> Solution {
        self.root_goal(op::PROJ, item, args, env)
    }

    /// Normalizes every alias in `ty`.
    pub fn normalize(&mut self, ty: u32, env: u32) -> Solution {
        self.root_goal(op::NORM, 0, &[ty], env)
    }

    /// The variables a solution binds: `(caller variable, type)` in the caller's variable numbering. Bindings that
    /// introduce fresh existential variables (e.g. `?0 = [?fresh; 3]`) are skipped here; use [`Self::bindings_with`] to
    /// instantiate them in the caller's inference table.
    pub fn bindings(&mut self, s: &Solution) -> Vec<(u32, u32)> {
        self.collect_bindings(s, None::<&mut fn(u32) -> u32>)
    }

    /// Like [`Self::bindings`], instantiating any canonical existential response variables (`>= s.vars.len()`) via
    /// `fresh(class)` so structural ambiguous bindings like `?0 = [?fresh; 3]` propagate into the caller's inference
    /// table without colliding with existing variable indices.
    pub fn bindings_with(&mut self, s: &Solution, mut fresh: impl FnMut(u32) -> u32) -> Vec<(u32, u32)> {
        self.collect_bindings(s, Some(&mut fresh))
    }

    fn collect_bindings(&mut self, s: &Solution, fresh: Option<&mut impl FnMut(u32) -> u32>) -> Vec<(u32, u32)> {
        if s.ans.binds == 0 || s.ans.binds == UNSET || s.vars.is_empty() {
            return Vec::new();
        }
        let ng = s.vars.len() as u32;
        let mut b_stack = [0u32; 8];
        let b_heap: Vec<u32>;
        let b: &[u32] = {
            let l = self.tcx.list(s.ans.binds);
            if l.len() <= 8 {
                b_stack[..l.len()].copy_from_slice(l);
                &b_stack[..l.len()]
            } else {
                b_heap = l.to_vec();
                &b_heap
            }
        };
        let ext: Vec<u32>;
        let (skip_local, map): (bool, &[u32]) = match fresh {
            None => (true, &s.vars),
            Some(f) => {
                let ex = self.existential_classes(b, ng);
                if ex.is_empty() {
                    (false, &s.vars)
                } else {
                    ext = s.vars.iter().copied().chain(ex.into_iter().map(f)).collect();
                    (false, &ext)
                }
            }
        };
        let mut out = Vec::new();
        for (k, &t) in b.iter().enumerate() {
            if t != UNSET && k < s.vars.len() && (!skip_local || !self.has_local_var(t, ng)) {
                out.push((s.vars[k], self.tcx.uncanon(t, map)));
            }
        }
        out
    }

    /// The `term` of a projection or norm solution in the caller's variable numbering.
    pub fn term(&mut self, s: &Solution) -> u32 {
        self.tcx.uncanon(s.ans.term, &s.vars)
    }
}

/// Content fingerprint of an ahead-of-time param env table (`0` when empty, guaranteed non-zero otherwise).
/// Content-based (never pointer-based) so distinct tables allocated at reused addresses never alias in `SharedGoalCache`.
pub fn hash_env_table(envs: &[Vec<Clause>]) -> u64 {
    if envs.is_empty() {
        return 0;
    }
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mix = |h: u64, x: u64| (h.rotate_left(5) ^ x).wrapping_mul(K);
    let mut h = mix(0x9E37_79B9_7F4A_7C15, envs.len() as u64);
    for env in envs {
        h = mix(h, env.len() as u64);
        for &c in env {
            match c {
                Clause::Trait { trait_def, args } => {
                    h = mix(h, 1u64 | ((trait_def as u64) << 1) | ((args as u64) << 33));
                }
                Clause::Proj { item, args, term } => {
                    h = mix(h, ((item as u64) << 1) | ((args as u64) << 33));
                    h = mix(h, term as u64);
                }
            }
        }
    }
    (h ^ (h >> 29)) | 1
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{WorldB, imp, tcx};
    use super::*;
    use crate::consts::{NONE, tk, ty};
    use crate::solve_cpu::consts::lk;
    use concorde_resolve::consts::dk;

    #[test]
    fn shared_goal_cache_shares_base_goals_and_isolates_krate() {
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let args_u8 = tcx.intern_list(&[u8_ty]);
        tcx.freeze();
        let mut wb = WorldB::new(
            &[(dk::MOD, NONE, 0), (dk::TRAIT, 0, 0), (dk::TRAIT, 0, 0), (dk::IMPL, 0, 0)],
            &[0, 1, 1, 0],
        );
        wb.lang(1, lk::SIZED);
        wb.imp(imp(&tcx, 3, 2, u8_ty, args_u8, 0));
        wb.w.impl_krate = vec![1];
        wb.w.crate_deps = vec![vec![0b01u64], vec![0b11u64]];
        let w = wb.build();

        let (mut s1, mut s2) = (Solver::new(&w, tcx.clone()), Solver::new(&w, tcx.clone()));
        assert_eq!(s1.eval(1, &[u8_ty], 0).ans.status, Status::Ok);
        assert!(s1.stats.steps < 4 && tcx.shared_goals.len() == 0);

        let steps0 = s1.stats.steps;
        let m1 = s1.eval(2, &[u8_ty], 0);
        // Wave 107b: unconditional 0-predicate impl sets `af::EVALUATED` in `lone()`, skipping redundant `CANDEVAL`
        // (3 steps instead of 5) while still populating `SharedGoalCache` via `cand == CandKind::Impl`.
        assert!(m1.ans.status == Status::Ok && m1.ans.flags & af::EVALUATED != 0);
        assert!(s1.stats.steps - steps0 <= 3 && tcx.shared_goals.len() == 1);
        assert_eq!(s2.eval(2, &[u8_ty], 0).ans, m1.ans);
        assert_eq!((s2.stats.root_hits, s2.stats.goals), (1, 0));

        s1.set_krate(Some(1));
        assert_eq!(s1.eval(2, &[u8_ty], 0).ans.status, Status::Ok);
        assert_eq!(tcx.shared_goals.len(), 2);
        s2.set_krate(Some(0));
        assert_eq!(s2.eval(2, &[u8_ty], 0).ans.status, Status::No);
        let mut s3 = Solver::new(&w, tcx.clone());
        s3.set_krate(Some(1));
        assert_eq!(s3.eval(2, &[u8_ty], 0).ans.status, Status::Ok);
        assert_eq!((s3.stats.root_hits, s3.stats.goals), (1, 0));

        let priv_ty = s1.tcx.mk(tk::SLICE, u8_ty, 0);
        assert!(!s1.tcx.is_base_ty(priv_ty));
        assert_eq!(s1.eval(1, &[priv_ty], 0).ans.status, Status::No);
        assert_eq!(tcx.shared_goals.len(), 2);
    }

    #[test]
    fn reveal_opaque_normalizes_fn_def_output() {
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let opaque = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 4, &[]);
        let fn_list = tcx.intern_list(&[0, opaque]);
        let fn_sig = tcx.mk(tk::FN_PTR, fn_list, 0);
        let fn_def = tcx.mk_list_ty(tk::FN_DEF, 3, &[]);
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),    // 1: FnOnce
                (dk::ASSOC_TY, 1, 0), // 2: FnOnce::Output
                (dk::FN, 0, 0),       // 3: fn() -> impl ...
                (dk::TY_ALIAS, 3, 0), // 4: opaque
            ],
            &[0, 2, 2, 0, 0],
        );
        wb.lang(1, lk::FN_ONCE);
        wb.lang(2, lk::FN_ONCE_OUTPUT);
        wb.w.ty_of[3] = fn_sig;
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let p0 = s.project(2, &[fn_def, ty::UNIT], 0);
        assert_eq!((p0.ans.status, p0.ans.term), (Status::Ok, opaque));

        s.reveal_opaque(opaque, u8_ty);
        let p1 = s.project(2, &[fn_def, ty::UNIT], 0);
        assert_eq!((p1.ans.status, p1.ans.term), (Status::Ok, u8_ty));
        let n1 = s.normalize(opaque, 0);
        assert_eq!((n1.ans.status, n1.ans.term), (Status::Ok, u8_ty));
    }

    #[test]
    fn shared_goal_cache_isolates_distinct_worlds_and_env_tables() {
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let args_u8 = tcx.intern_list(&[u8_ty]);
        tcx.freeze();

        // Build and drop `w1` (has impl for trait 2) in a boxed slot, then construct `w2` (no impl for trait 2)
        // sharing the same frozen `tcx` (and its `SharedGoalCache`). Monotonic `WorldId` prevents ABA hits even when
        // the allocator reuses `w1`'s heap address.
        let mut wb1 = WorldB::new(
            &[(dk::MOD, NONE, 0), (dk::TRAIT, 0, 0), (dk::TRAIT, 0, 0), (dk::IMPL, 0, 0)],
            &[0, 1, 1, 0],
        );
        wb1.lang(1, lk::SIZED);
        wb1.imp(imp(&tcx, 3, 2, u8_ty, args_u8, 0));
        let w1 = Box::new(wb1.build());
        let id1 = w1.id.0;
        {
            let mut s1 = Solver::new(&w1, tcx.clone());
            assert_eq!(s1.eval(2, &[u8_ty], 0).ans.status, Status::Ok);
            assert_eq!(tcx.shared_goals.len(), 1);
        }
        drop(w1);

        let mut wb2 =
            WorldB::new(&[(dk::MOD, NONE, 0), (dk::TRAIT, 0, 0), (dk::TRAIT, 0, 0)], &[0, 1, 1]);
        wb2.lang(1, lk::SIZED);
        let w2 = Box::new(wb2.build());
        assert_ne!(id1, w2.id.0);
        let mut s2 = Solver::new(&w2, tcx.clone());
        assert_eq!(s2.eval(2, &[u8_ty], 0).ans.status, Status::No);

        // Two distinct external `EnvTable`s over the same `World` and `env == 1` must also stay isolated even when
        // allocated sequentially in identical slots.
        let empty_of = FxMap::default();
        let envs_a = vec![vec![Clause::Trait { trait_def: 2, args: args_u8 }]];
        let tag_a = hash_env_table(&envs_a);
        let mut sa = Solver::with_envs(&w2, tcx.clone(), EnvTable { envs: &envs_a, env_of: &empty_of, tag: tag_a });
        assert_eq!(sa.env_table_tag.load(Ordering::Relaxed), tag_a);
        assert_eq!(sa.eval(2, &[u8_ty], 1).ans.status, Status::Ok);
        drop(sa);
        drop(envs_a);

        let envs_b = vec![vec![Clause::Trait { trait_def: 1, args: args_u8 }]];
        let mut sb = Solver::with_envs(&w2, tcx.clone(), EnvTable { envs: &envs_b, env_of: &empty_of, tag: 0 });
        assert_eq!(sb.eval(2, &[u8_ty], 1).ans.status, Status::No);
    }

    #[test]
    fn freeze_after_clone_isolates_shared_goal_cache_across_grown_base_and_concurrent_threads() {
        use super::super::world::NS_TYPE;
        use std::sync::Arc;

        // Reproduces `back.rs:524` (`OnDemand` clone at base N1) vs Phase A + `shards.rs:540` (`freeze` at base N2):
        // trait 2 (`Tr`) has assoc type 3 (`Out`, name 1); `impl<T> Tr for Wrap<T> { type Out = Wrap<Wrap<T>>; }`.
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let wrap_p0 = tcx.adt(5, &[p0]);
        let wrap_wrap_p0 = tcx.adt(5, &[wrap_p0]);
        let wrap_u8 = tcx.adt(5, &[u8_ty]);
        let tref_wrap_p0 = tcx.intern_list(&[wrap_p0]);
        let proj_wrap_u8 = tcx.alias(3, &[wrap_u8]);
        tcx.freeze();

        // Pre-Phase-A clone (`OnDemand::base_tcx` at N1, P1).
        let on_demand_base = tcx.clone();
        let n1 = on_demand_base.n_ents() as u32;

        // Phase A interns `Wrap<Wrap<u8>>` into `tcx` (ID in `N1..N2`) and freezes again (`shards.rs:540`).
        let phase_a_out = tcx.adt(5, &[wrap_u8]);
        assert!(phase_a_out >= n1);
        tcx.freeze();
        assert!(
            !Arc::ptr_eq(&on_demand_base.shared_goals, &tcx.shared_goals),
            "Tcx::freeze() after growing base tables must isolate SharedGoalCache from older clones"
        );

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),   // 0
                (dk::TRAIT, 0, 0),    // 1: Sized
                (dk::TRAIT, 0, 0),    // 2: Tr
                (dk::ASSOC_TY, 2, 1), // 3: Tr::Out (name 1)
                (dk::IMPL, 0, 0),     // 4: impl<T> Tr for Wrap<T>
                (dk::STRUCT, 0, 2),   // 5: Wrap<T>
                (dk::ASSOC_TY, 4, 1), // 6: impl Tr::Out = Wrap<Wrap<T>> (name 1)
            ],
            &[0, 1, 1, 1, 1, 1, 1],
        );
        wb.lang(1, lk::SIZED);
        wb.imp(imp(&tcx, 4, 2, wrap_p0, tref_wrap_p0, 0));
        wb.w.assoc.insert((4, NS_TYPE | 1), 6);
        wb.w.ty_of[6] = wrap_wrap_p0;
        let w = wb.build();

        // Populate `tcx.shared_goals` (N2) first so any accidental sharing would immediately poison `on_demand_base`.
        let mut s_shard = Solver::new(&w, tcx.clone());
        let sol = s_shard.normalize(proj_wrap_u8, 0);
        assert_eq!((sol.ans.status, sol.ans.term), (Status::Ok, phase_a_out));
        assert!(tcx.shared_goals.len() >= 1);

        // Concurrent stress: 4 shard threads (N2) + 4 OnDemand threads (N1) whose `own_ents` allocate unrelated dummy
        // types right at `phase_a_out`'s numeric ID (`N1`) so any cross-base leak causes silent type confusion.
        std::thread::scope(|sc| {
            for t in 0..8usize {
                let is_shard = t % 2 == 0;
                let base_t = if is_shard { tcx.clone() } else { on_demand_base.clone() };
                let w_ref = &w;
                sc.spawn(move || {
                    for iter in 0..64u32 {
                        let mut s = Solver::new(w_ref, base_t.clone());
                        if !is_shard {
                            // Occupy ID `n1` (`== phase_a_out`) with a completely unrelated type (`*const bool`)!
                            let decoy = s.tcx.mk(tk::PTR_CONST, ty::BOOL, iter & 1);
                            if iter & 1 == 0 {
                                assert_eq!(decoy, phase_a_out);
                            }
                        }
                        let norm = s.normalize(proj_wrap_u8, 0);
                        assert_eq!(norm.ans.status, Status::Ok);
                        let got = s.term(&norm);
                        let e = s.tcx.ent(got);
                        assert_eq!((e[0], e[1]), (tk::ADT, 5), "got corrupted type {e:?} instead of Wrap<Wrap<u8>>");
                        assert_eq!(s.tcx.list(e[2]), &[wrap_u8]);

                        let proj = s.project(3, &[wrap_u8], 0);
                        assert_eq!(proj.ans.status, Status::Ok);
                        let pgot = s.term(&proj);
                        assert_eq!(pgot, got);
                    }
                });
            }
        });
    }

    #[test]
    fn ambig_impl_proj_with_missing_assoc_ty_stays_ambig_not_zero_term() {
        use super::super::world::NS_TYPE;
        use crate::consts::pk;

        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let p1 = tcx.mk(tk::PARAM, 1, 0);
        let p2 = tcx.mk(tk::PARAM, 2, 0);
        let wrap_p0 = tcx.adt(5, &[p0]);
        let wrap_u8 = tcx.adt(5, &[u8_ty]);
        let tref_wrap_p0_p1 = tcx.intern_list(&[wrap_p0, p1]);
        let pred_p1_p2 = tcx.intern_list(&[p1, p2]);
        tcx.freeze();

        // `impl<A, B, C> Tr<B> for Wrap<A> where B: Helper<C>` selected with `B = ?0` yields `Status::Ambig` with
        // partial `sel.args = [u8, ?0, UNSET]`, and its `type Out` has `ty_of == 0` (missing). Projecting
        // `<Wrap<u8> as Tr<?0>>::Out` must stay `Status::Ambig`, never `Status::Ok` with `term == 0`.
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),    // 1: Sized
                (dk::TRAIT, 0, 0),    // 2: Tr<B>
                (dk::ASSOC_TY, 2, 1), // 3: Tr::Out (name 1)
                (dk::IMPL, 0, 0),     // 4: impl<A, B, C> Tr<B> for Wrap<A> where B: Helper<C>
                (dk::STRUCT, 0, 2),   // 5: Wrap<T>
                (dk::ASSOC_TY, 4, 1), // 6: impl Tr::Out (ty_of == 0)
                (dk::TRAIT, 0, 0),    // 7: Helper<C>
            ],
            &[0, 1, 2, 2, 3, 1, 3, 2],
        );
        wb.lang(1, lk::SIZED);
        wb.imp(imp(&tcx, 4, 2, wrap_p0, tref_wrap_p0_p1, 0));
        wb.pred(4, pk::TRAIT, pk::TAG_PRED, pred_p1_p2, 7);
        wb.w.assoc.insert((4, NS_TYPE | 1), 6);
        wb.w.ty_of[6] = 0;
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let v0 = s.tcx.infer(0, 0);
        let sel = s.select(2, &[wrap_u8, v0], 0);
        assert_eq!(sel.ans.status, Status::Ambig);
        assert!(sel.ans.args != 0 && sel.ans.args != UNSET);
        let sol = s.project(3, &[wrap_u8, v0], 0);
        assert_eq!(sol.ans.status, Status::Ambig);
        assert_eq!(sol.ans.term, 0);
    }

    #[test]
    fn world_set_envs_caches_tag_and_invalidates_on_direct_push() {
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let args_u8 = tcx.intern_list(&[u8_ty]);
        tcx.freeze();

        let mut wb = WorldB::new(&[(dk::MOD, NONE, 0), (dk::TRAIT, 0, 0), (dk::TRAIT, 0, 0)], &[0, 1, 1]);
        wb.lang(1, lk::SIZED);
        let mut w = wb.build();
        assert_eq!(w.cached_envs_tag(), 0);

        let envs = vec![vec![Clause::Trait { trait_def: 2, args: args_u8 }]];
        let want_tag = hash_env_table(&envs);
        w.set_envs(envs, FxMap::default());
        assert_eq!(w.cached_envs_tag(), want_tag);

        let mut s1 = Solver::new(&w, tcx.clone());
        assert_eq!(s1.env_table_tag.load(Ordering::Relaxed), want_tag);
        assert_eq!(s1.eval(2, &[u8_ty], 1).ans.status, Status::Ok);

        // Mutating `w.envs` directly without `set_envs` must invalidate `cached_envs_tag` so `Solver` recomputes.
        w.envs.push(vec![Clause::Trait { trait_def: 1, args: args_u8 }]);
        assert_eq!(w.cached_envs_tag(), 0);
        let s2 = Solver::new(&w, tcx.clone());
        assert_eq!(s2.env_table_tag.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn wave107_inline_work_keeps_node_compact_and_preserves_eval_proj_norm_semantics() {
        use super::super::world::NS_TYPE;
        use crate::consts::pk;

        // Inline zero-alloc wait states (`EvalFast`, `ProjWaitTrait`, `NormLeaf`) must not enlarge `Work` beyond 16 B.
        assert!(std::mem::size_of::<Work>() <= 16, "Work grew to {} bytes", std::mem::size_of::<Work>());

        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let wrap_p0 = tcx.adt(5, &[p0]);
        let wrap_u8 = tcx.adt(5, &[u8_ty]);
        let tref_wrap_p0 = tcx.intern_list(&[wrap_p0]);
        let tref_u8 = tcx.intern_list(&[u8_ty]);
        let pred_p0 = tcx.intern_list(&[p0]);
        let proj_wrap_u8 = tcx.alias(3, &[wrap_u8]);
        let proj_param = tcx.alias(3, &[p0]);
        let env_p0 = tcx.intern_list(&[p0]);
        tcx.freeze();

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),    // 1: Helper
                (dk::TRAIT, 0, 0),    // 2: Tr
                (dk::ASSOC_TY, 2, 1), // 3: Tr::Out
                (dk::IMPL, 0, 0),     // 4: impl<T: Helper> Tr for Wrap<T> { type Out = T; }
                (dk::STRUCT, 0, 2),   // 5: Wrap<T>
                (dk::ASSOC_TY, 4, 1), // 6: impl Tr::Out = T
                (dk::IMPL, 0, 0),     // 7: impl Helper for u8
            ],
            &[0, 1, 1, 1, 1, 1, 1, 0],
        );
        wb.imp(imp(&tcx, 4, 2, wrap_p0, tref_wrap_p0, 0));
        wb.pred(4, pk::TRAIT, pk::TAG_PRED, pred_p0, 1);
        wb.w.assoc.insert((4, NS_TYPE | 1), 6);
        wb.w.ty_of[6] = p0;
        wb.imp(imp(&tcx, 7, 1, u8_ty, tref_u8, 0));
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        // `EVAL` waits on `TRAIT` -> `CANDEVAL` via inline `Work::EvalFast` (zero Box/Vec allocs).
        let ev = s.eval(2, &[wrap_u8], 0);
        assert_eq!(ev.ans.status, Status::Ok);
        // Bare leaf `NORM` waits on `PROJ` -> `TRAIT` via inline `Work::NormLeaf` + `Work::ProjWaitTrait`.
        let n = s.normalize(proj_wrap_u8, 0);
        assert_eq!((n.ans.status, n.ans.term), (Status::Ok, u8_ty));
        // Rigid projection lazily constructs `alias` only on rigid return.
        let env = s.add_env(vec![Clause::Trait { trait_def: 2, args: env_p0 }]);
        let rigid = s.project(3, &[p0], env);
        assert_eq!((rigid.ans.status, rigid.ans.term), (Status::Rigid, proj_param));
    }

    #[test]
    fn shared_goal_cache_shares_multi_round_subgoals_across_solvers() {
        use crate::consts::pk;
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let inner_p0 = tcx.adt(7, &[p0]);
        let inner_u8 = tcx.adt(7, &[u8_ty]);
        let w1_p0 = tcx.adt(8, &[p0]);
        let w2_p0 = tcx.adt(9, &[p0]);
        let w1_inner_u8 = tcx.adt(8, &[inner_u8]);
        let w2_inner_u8 = tcx.adt(9, &[inner_u8]);
        let tref_u8 = tcx.intern_list(&[u8_ty]);
        let tref_inner_p0 = tcx.intern_list(&[inner_p0]);
        let tref_w1_p0 = tcx.intern_list(&[w1_p0]);
        let tref_w2_p0 = tcx.intern_list(&[w2_p0]);
        let pred_p0 = tcx.intern_list(&[p0]);
        tcx.freeze();

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),  // 1: Leaf
                (dk::TRAIT, 0, 0),  // 2: Mid
                (dk::TRAIT, 0, 0),  // 3: Top
                (dk::IMPL, 0, 0),   // 4: impl Leaf for u8
                (dk::IMPL, 0, 0),   // 5: impl<T: Leaf> Mid for Inner<T>
                (dk::IMPL, 0, 0),   // 6: impl<T: Mid> Top for Wrap1<T>
                (dk::STRUCT, 0, 0), // 7: Inner<T>
                (dk::STRUCT, 0, 0), // 8: Wrap1<T>
                (dk::STRUCT, 0, 0), // 9: Wrap2<T>
                (dk::IMPL, 0, 0),   // 10: impl<T: Mid> Top for Wrap2<T>
            ],
            &[0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1],
        );
        wb.imp(imp(&tcx, 4, 1, u8_ty, tref_u8, 0));
        wb.imp(imp(&tcx, 5, 2, inner_p0, tref_inner_p0, 0));
        wb.pred(5, pk::TRAIT, pk::TAG_PRED, pred_p0, 1);
        wb.imp(imp(&tcx, 6, 3, w1_p0, tref_w1_p0, 0));
        wb.pred(6, pk::TRAIT, pk::TAG_PRED, pred_p0, 2);
        wb.imp(imp(&tcx, 10, 3, w2_p0, tref_w2_p0, 0));
        wb.pred(10, pk::TRAIT, pk::TAG_PRED, pred_p0, 2);
        let w = wb.build();

        let (mut s1, mut s2) = (Solver::new(&w, tcx.clone()), Solver::new(&w, tcx.clone()));
        let r1 = s1.eval(3, &[w1_inner_u8], 0);
        assert_eq!(r1.ans.status, Status::Ok);
        let s1_steps = s1.stats.steps;
        // Both root (`Wrap1<Inner<u8>>: Top`) and multi-round sub-goal (`Inner<u8>: Mid`) are cached.
        assert!(tcx.shared_goals.len() >= 2, "expected multi-round sub-goal in SharedGoalCache");

        // Second solver evaluates a distinct root (`Wrap2<Inner<u8>>: Top`) and reuses `Inner<u8>: Mid` in O(1).
        let r2 = s2.eval(3, &[w2_inner_u8], 0);
        assert_eq!(r2.ans.status, Status::Ok);
        assert!(s2.stats.hits_cross >= 1, "expected cross-solver sub-goal hit");
        assert!(
            s2.stats.steps < s1_steps,
            "shared sub-goal hit must cut steps ({} vs {})",
            s2.stats.steps,
            s1_steps
        );
    }

    #[test]
    fn unrelated_concrete_proj_env_clause_keeps_param_projection_rigid() {
        // Mirrors `cases/layout.rs`: `fn width<T: Convert>() where <() as Has>::X: Convert<Item = [u8; 64]>`
        // must keep `<T as Convert>::Item` rigid instead of projecting it to `[u8; 64]`.
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let u32_ty = ty::UINT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let arr64_len = tcx.intern_list(&[crate::consts::ck::VALUE, ty::UINT0 + 5, 64, 0]);
        let arr64 = tcx.mk(tk::ARRAY, u8_ty, arr64_len);
        let has_x = tcx.alias(4, &[ty::UNIT]);
        let tref_p0 = tcx.intern_list(&[p0]);
        let tref_has_x = tcx.intern_list(&[has_x]);
        let tref_unit = tcx.intern_list(&[ty::UNIT]);
        let tref_u32 = tcx.intern_list(&[u32_ty]);
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: Convert
                (dk::ASSOC_TY, 1, 2), // 2: Convert::Item
                (dk::TRAIT, 0, 3),    // 3: Has
                (dk::ASSOC_TY, 3, 4), // 4: Has::X
                (dk::IMPL, 0, 5),     // 5: impl Has for ()
                (dk::ASSOC_TY, 5, 4), // 6: type X = u32
                (dk::IMPL, 0, 6),     // 7: impl Convert for u32
                (dk::ASSOC_TY, 7, 2), // 8: type Item = [u8; 64]
            ],
            &[0, 1, 1, 1, 1, 0, 0, 0, 0],
        );
        wb.imp(imp(&tcx, 5, 3, ty::UNIT, tref_unit, 0));
        wb.w.ty_of[6] = u32_ty;
        wb.imp(imp(&tcx, 7, 1, u32_ty, tref_u32, 0));
        wb.w.ty_of[8] = arr64;
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![
            Clause::Trait { trait_def: 1, args: tref_p0 },
            Clause::Trait { trait_def: 1, args: tref_has_x },
            Clause::Proj { item: 2, args: tref_has_x, term: arr64 },
        ]);
        let p_t = s.project(2, &[p0], env);
        assert_eq!(p_t.ans.status, Status::Rigid);
        assert_ne!(p_t.ans.term, arr64);
        let p_x = s.project(2, &[has_x], env);
        assert_eq!((p_x.ans.status, p_x.ans.term), (Status::Ok, arr64));
    }

    #[test]
    fn closed_goal_prefers_unique_concrete_impl_over_competing_global_env_clauses() {
        // Mirrors `cases/receiver.rs`: multiple elaborated global env clauses for `D: Sub<D>` alongside
        // `impl Sub for D` must select the unique concrete impl instead of collapsing to `Ambig`.
        let mut tcx = tcx();
        let d_ty = tcx.adt(3, &[]);
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let dd = tcx.intern_list(&[d_ty, d_ty]);
        let pp = tcx.intern_list(&[p0, p0]);
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: Sub<Rhs>
                (dk::ASSOC_TY, 1, 2), // 2: Sub::Output
                (dk::STRUCT, 0, 3),   // 3: D
                (dk::IMPL, 0, 4),     // 4: impl Sub<D> for D
                (dk::ASSOC_TY, 4, 2), // 5: type Output = D
            ],
            &[0, 2, 2, 0, 0, 0],
        );
        wb.imp(imp(&tcx, 4, 1, d_ty, dd, 0));
        wb.w.assoc.insert((4, 2), 5);
        wb.w.ty_of[5] = d_ty;
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![
            Clause::Trait { trait_def: 1, args: dd },
            Clause::Trait { trait_def: 1, args: dd },
            Clause::Trait { trait_def: 1, args: pp },
        ]);
        let sel_d = s.select(1, &[d_ty, d_ty], env);
        assert_eq!((sel_d.ans.status, sel_d.ans.cand), (Status::Ok, CandKind::Impl));
        let proj_d = s.project(2, &[d_ty, d_ty], env);
        assert_eq!((proj_d.ans.status, proj_d.ans.term), (Status::Ok, d_ty));
        // Parameterized goals still prefer the env clause over impls.
        let sel_p = s.select(1, &[p0, p0], env);
        assert_eq!((sel_p.ans.status, sel_p.ans.cand), (Status::Ok, CandKind::Env));
    }

    #[test]
    fn err_answers_never_poison_local_or_shared_cache_and_nested_opaques_reveal_transitively() {
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let opaque_inner = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 4, &[]);
        let opaque_outer = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 5, &[]);
        let wrap_inner = tcx.adt(6, &[opaque_inner]);
        let wrap_u8 = tcx.adt(6, &[u8_ty]);
        let missing_proj = tcx.alias(2, &[u8_ty]);
        tcx.freeze();

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: Tr
                (dk::ASSOC_TY, 1, 2), // 2: Tr::Out (no impl for u8 -> Err(Child))
                (dk::FN, 0, 3),       // 3: fn
                (dk::TY_ALIAS, 3, 4), // 4: opaque_inner
                (dk::TY_ALIAS, 3, 5), // 5: opaque_outer
                (dk::STRUCT, 0, 6),   // 6: Wrap<T>
            ],
            &[0, 1, 1, 0, 0, 0, 1],
        );
        wb.lang(1, lk::ITERATOR);
        let w = wb.build();

        // 1. `Status::Err` (including `Why::Child`, not just `Overflow`/`Depth`) must NEVER enter `SharedGoalCache`,
        //    `self.cache`, or `self.raw`.
        let mut s = Solver::new(&w, tcx.clone());
        let bad = s.normalize(missing_proj, 0);
        assert_eq!(bad.ans.status, Status::Err);
        assert_eq!(tcx.shared_goals.len(), 0, "Status::Err must never pollute SharedGoalCache!");
        assert!(s.raw.is_empty(), "Status::Err root must never be cached in self.raw!");

        // 2. Nested revealed opaques (`opaque_outer -> Wrap<opaque_inner>`, `opaque_inner -> u8`) must resolve
        //    transitively to `Wrap<u8>` in a single `normalize` call.
        s.reveal_opaque(opaque_outer, wrap_inner);
        s.reveal_opaque(opaque_inner, u8_ty);
        let norm = s.normalize(opaque_outer, 0);
        assert_eq!((norm.ans.status, norm.ans.term), (Status::Ok, wrap_u8));
    }

    #[test]
    fn reveal_const_disambiguates_multiple_uneval_array_len_impls() {
        use crate::consts::{CONST_TAG, ck};
        let mut tcx = tcx();
        let hcode = tcx.adt(3, &[]);
        let c_lit = tcx.intern_list(&[ck::UNEVAL, 10, 0, 1]);
        let c_ic = tcx.intern_list(&[ck::UNEVAL, 11, 0, 1]);
        let c_256 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 256, 0]);
        let c_632 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 632, 0]);
        let c_1080 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 1080, 0]);
        let c_999 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 999, 0]);

        let arr_lit = tcx.mk(tk::ARRAY, hcode, c_lit);
        let arr_ic = tcx.mk(tk::ARRAY, hcode, c_ic);
        let arr_256 = tcx.mk(tk::ARRAY, hcode, c_256);
        let arr_632 = tcx.mk(tk::ARRAY, hcode, c_632);
        let arr_1080 = tcx.mk(tk::ARRAY, hcode, c_1080);
        let arr_999 = tcx.mk(tk::ARRAY, hcode, c_999);

        let tr_lit = tcx.intern_list(&[arr_lit]);
        let tr_ic = tcx.intern_list(&[arr_ic]);
        let tr_256 = tcx.intern_list(&[arr_256]);
        tcx.freeze();

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: HuffmanTable
                (dk::ASSOC_FN, 1, 2), // 2: HuffmanTable::entry
                (dk::STRUCT, 0, 3),   // 3: HuffmanCode
                (dk::IMPL, 0, 4),     // 4: impl for [HuffmanCode; LITERAL_TABLE_WINDOW]
                (dk::ASSOC_FN, 4, 2), // 5: entry (lit)
                (dk::IMPL, 0, 6),     // 6: impl for [HuffmanCode; INSERT_COPY_TABLE_WINDOW]
                (dk::ASSOC_FN, 6, 2), // 7: entry (ic)
                (dk::IMPL, 0, 8),     // 8: impl for [HuffmanCode; 256]
                (dk::ASSOC_FN, 8, 2), // 9: entry (256)
                (dk::CONST, 0, 10),   // 10: LITERAL_TABLE_WINDOW
                (dk::CONST, 0, 11),   // 11: INSERT_COPY_TABLE_WINDOW
            ],
            &[0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        );
        wb.imp(imp(&tcx, 4, 1, arr_lit, tr_lit, 0));
        wb.imp(imp(&tcx, 6, 1, arr_ic, tr_ic, 0));
        wb.imp(imp(&tcx, 8, 1, arr_256, tr_256, 0));
        wb.w.assoc.insert((4, super::super::world::NS_VALUE | 2), 5);
        wb.w.assoc.insert((6, super::super::world::NS_VALUE | 2), 7);
        wb.w.assoc.insert((8, super::super::world::NS_VALUE | 2), 9);
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        // Before revealing consts, both UNEVAL impls match `[HuffmanCode; 632]` -> Ambig.
        assert_eq!(
            s.resolve_instance(2, &[arr_632], 0),
            super::super::resolve::Instance::Unresolved(Status::Ambig, Why::None)
        );
        let unevals = s.trait_impl_uneval_consts(1);
        assert_eq!(unevals.len(), 2);
        assert!(unevals.contains(&(CONST_TAG | c_lit)));
        assert!(unevals.contains(&(CONST_TAG | c_ic)));

        // Reveal both evaluated consts -> every concrete size resolves unambiguously to its exact impl!
        s.reveal_const(CONST_TAG | c_lit, CONST_TAG | c_632);
        s.reveal_const(CONST_TAG | c_ic, CONST_TAG | c_1080);
        assert_eq!(
            s.resolve_instance(2, &[arr_632], 0),
            super::super::resolve::Instance::Item { def: 5, args: vec![] }
        );
        assert_eq!(
            s.resolve_instance(2, &[arr_1080], 0),
            super::super::resolve::Instance::Item { def: 7, args: vec![] }
        );
        assert_eq!(
            s.resolve_instance(2, &[arr_256], 0),
            super::super::resolve::Instance::Item { def: 9, args: vec![] }
        );
        assert!(matches!(
            s.resolve_instance(2, &[arr_999], 0),
            super::super::resolve::Instance::Unresolved(Status::No, _)
        ));
    }

    /// Wave 126 (`typenum-1.20.1`, `#3586`): `step_proj`'s `Env -> Impl` fallback (`op::EVAL` with `key.0[3] = 1`,
    /// `skip_env = 1`) MUST NOT write into or read from `SharedGoalCache` under the `skip_env = 0` key!
    /// Otherwise projecting `<UInt<Ul, Bl> as LenFoo>::Foo` in an env containing `UInt<Ul, Bl>: LenFoo` runs
    /// `impl<U: Copy, B> LenFoo for UInt<U, B>` with `skip_env = 1`, fails `Ul: Copy` (`Status::No`, `rounds >= 3`),
    /// and poisons `SharedGoalCache` so the subsequent normal `eval(LenFoo, &[UInt<Ul, Bl>], env)` fails with `No`!
    #[test]
    fn skip_env_proj_fallback_never_poisons_shared_goal_cache() {
        use crate::consts::pk;
        let mut tcx = tcx();
        let u = tcx.mk(tk::PARAM, 0, 1);
        let b = tcx.mk(tk::PARAM, 1, 2);
        let uint_ub = tcx.adt(4, &[u, b]);
        let tref_uint = tcx.intern_list(&[uint_ub]);
        let tref_u = tcx.intern_list(&[u]);
        tcx.freeze();

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: Copy
                (dk::TRAIT, 0, 2),    // 2: LenFoo
                (dk::ASSOC_TY, 2, 3), // 3: LenFoo::Foo
                (dk::STRUCT, 0, 4),   // 4: UInt<U, B>
                (dk::IMPL, 0, 5),     // 5: impl<U: Copy, B> LenFoo for UInt<U, B>
                (dk::ASSOC_TY, 5, 3), // 6: type Foo = ()
            ],
            &[0, 1, 1, 0, 2, 2, 0],
        );
        wb.imp(imp(&tcx, 5, 2, uint_ub, tref_uint, 0));
        wb.pred(5, pk::TRAIT, pk::TAG_PRED, tref_u, 1);
        wb.w.ty_of[6] = ty::UNIT;
        wb.w.assoc.insert((5, super::super::world::NS_TYPE | 3), 6);
        let mut w = wb.build();
        w.set_envs(
            vec![vec![Clause::Trait { trait_def: 2, args: tref_uint }]],
            super::super::tcx::FxMap::default(),
        );

        let mut s1 = Solver::new(&w, tcx.clone());
        let p = s1.project(3, &[uint_ub], 1);
        assert_eq!(p.ans.status, Status::Rigid, "unproved impl where-clause must keep projection rigid");

        // Fresh solver sharing `tcx.shared_goals`: normal `skip_env = 0` eval MUST still see `Env` (`Status::Ok`)!
        let mut s2 = Solver::new(&w, tcx);
        let ev = s2.eval(2, &[uint_ub], 1);
        assert_eq!(
            (ev.ans.status, ev.ans.cand),
            (Status::Ok, CandKind::Env),
            "skip_env = 1 Status::No must never poison SharedGoalCache for skip_env = 0 Env clause!"
        );
    }
}
