//! The solver: goal nodes, the global goal cache and the work-queue driver.
//!
//! A root goal is solved with an explicit stack of goal ids, no recursion. Each step of a goal either finishes it or
//! names the child goals it waits for; the driver pushes the unfinished ones on top and steps them first, then comes
//! back to the waiting goal, which re-reads its children from the cache. A goal whose child is already on the stack
//! is in a cycle (inductive: fails; coinductive traits: holds). Every root has a hard step budget; running out
//! reports `Why::Overflow` for the goals still open instead of looping.

use super::consts::{MAX_DEPTH, STEP_BUDGET};
use super::goal::*;
use super::shared_cache::{SharedEntry, SharedKey};
use super::stats::Stats;
use super::tcx::{FxMap, Tcx};
use super::world::World;
use crate::consts::{UNSET, tf};
use std::borrow::Cow;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum St {
    New,
    Active,
    Done,
}

pub(crate) enum Work {
    None,
    Trait(Box<super::step_trait::TraitWork>),
    Cand(Box<super::step_cand::CandWork>),
    Proj(Box<super::step_proj::ProjWork>),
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

/// Param envs computed ahead of time (`World::envs`, `World::env_of`): clause lists, and def -> index into them.
#[derive(Clone, Copy)]
pub struct EnvTable<'w> {
    pub envs: &'w [Vec<Clause>],
    pub env_of: &'w FxMap<u32, u32>,
}

/// The result of a root goal. `vars[k]` is the caller's variable that canonical variable `k` stands for.
#[derive(Clone, Debug)]
pub struct Solution {
    pub ans: Answer,
    pub vars: Vec<u32>,
    /// The first trait that answered `No` below this goal (`NONE` if none): a hint for where a mismatch came from.
    pub taint: u32,
}

/// A solver's owned memory (`Solver::into_owned`), freed when dropped (nothing reads it).
#[allow(clippy::type_complexity)]
pub struct Owned(
    #[allow(dead_code)]
    Box<(
        Option<Tcx>,
        Vec<Node>,
        FxMap<Key, u32>,
        FxMap<[u32; 7], (u32, Vec<u32>)>,
        Vec<Env>,
        Vec<u32>,
        FxMap<u32, u32>,
        FxMap<(u32, u32), u32>,
    )>,
);

pub struct Solver<'w> {
    pub tcx: Tcx,
    pub w: &'w World,
    /// The envs computed ahead of time this solver reads (the world's, unless made `with_envs`).
    pub(crate) table: EnvTable<'w>,
    pub cfg: Config,
    pub stats: Stats,
    pub(crate) nodes: Vec<Node>,
    pub(crate) cache: FxMap<Key, u32>,
    /// Root goals by the arguments as the caller passed them (`raw_key`): the root node and the canonical variables.
    /// The opaque env and the canonical form are functions of those arguments, and finished root nodes stay cached,
    /// so a repeated root goal skips both (most root goals are root-cache hits).
    pub(crate) raw: FxMap<[u32; 7], (u32, Vec<u32>)>,
    /// Param envs this solver added (`add_env`). Env ids: 0 is the empty env, `1..=w.envs.len()` the world's envs
    /// (read in place: copying ~8k envs per solver cost ~3.6 ms), then these.
    pub(crate) envs: Vec<Env>,
    pub(crate) want: Vec<u32>,
    /// Envs of defs this solver built (`env_of_def`; the world's `env_of` is looked up first), and by the defs on the
    /// chain that add clauses (`contributors`).
    pub(crate) def_envs: FxMap<u32, u32>,
    pub(crate) contrib_envs: FxMap<[u32; 8], u32>,
    pub(crate) opaque_envs: FxMap<(u32, u32), u32>,
    /// Opaque envs whose opaque types hold (canonical) variables, to the env they extend: their clauses are in the
    /// variable numbering of the goal they were made for, so a child goal canonicalized anew gets its own
    /// (`child_env`).
    pub(crate) open_envs: FxMap<u32, u32>,
    cur_root: u32,
    /// `drive`'s stack of goals, kept between roots.
    dstack: Vec<u32>,
    /// `header_covers(general, specific)` by the pair (a function of the two impl headers).
    pub(crate) covers: FxMap<(u32, u32), bool>,
    /// Optional crate visibility filter (`Some(k)` hides impls from crates unreachable from `k` in `World::crate_deps`;
    /// `None` sees all impls, e.g. during monomorphizing lowering and standalone tests).
    pub(crate) cur_krate: Option<u32>,
    /// Revealed opaque types (`ALIAS_OPAQUE -> concrete hidden type`) registered during monomorphizing lowering
    /// (`TypingMode::PostAnalysis`), so projections such as `<{fn f} as FnOnce<...>>::Output` returning an opaque
    /// normalize to the already-revealed hidden type when unified with revealed outer parameters (e.g. `FlatMap`).
    pub(crate) opaque_hidden: FxMap<u32, u32>,
    /// Concrete `ALIAS_OPAQUE` types encountered during lowering (`cur_krate.is_none()`) that were not yet present
    /// in `opaque_hidden`. Lowering drains these via [`Self::take_unrevealed_opaques`], reveals them via `Cx::reveal`,
    /// and retries the goal so parallel lowering shards are 100% order-independent.
    pub(crate) unrevealed_opaques: Vec<u32>,
    /// Taint of the last root goal solved.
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
        Solver::with_envs(w, tcx, EnvTable { envs: &w.envs, env_of: &w.env_of })
    }

    /// A solver that reads `table` as the envs computed ahead of time instead of the world's (`tcx` must hold their
    /// types): a table built while solvers without it already run.
    pub fn with_envs(w: &'w World, tcx: Tcx, table: EnvTable<'w>) -> Solver<'w> {
        Solver {
            tcx,
            w,
            table,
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
            open_envs: FxMap::default(),
            cur_root: 0,
            dstack: Vec::new(),
            covers: FxMap::default(),
            cur_krate: None,
            opaque_hidden: FxMap::default(),
            unrevealed_opaques: Vec::new(),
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

    /// Drains concrete `ALIAS_OPAQUE` types seen during lowering (`cur_krate.is_none()`) that were not yet in
    /// `opaque_hidden`, so lowering can reveal them on demand and retry the goal deterministically across shards.
    pub fn take_unrevealed_opaques(&mut self) -> Vec<u32> {
        if self.unrevealed_opaques.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut self.unrevealed_opaques)
        }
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

    /// Currently active crate visibility filter (`None`: all impls visible).
    pub fn cur_krate(&self) -> Option<u32> {
        self.cur_krate
    }

    /// What the solver owns (its interner and caches), apart from the world and tables it borrows: to be freed on
    /// another thread (a check worker's solvers, which the check would otherwise wait for at its end).
    pub fn into_owned(self) -> Owned {
        let Solver { tcx, nodes, cache, raw, envs, want, def_envs, opaque_envs, .. } = self;
        Owned(Box::new((Some(tcx), nodes, cache, raw, envs, want, def_envs, opaque_envs)))
    }

    /// The interner, and the rest of what the solver owns (`into_owned`).
    pub fn split_tcx(self) -> (Tcx, Owned) {
        let Solver { tcx, nodes, cache, raw, envs, want, def_envs, opaque_envs, .. } = self;
        (tcx, Owned(Box::new((None, nodes, cache, raw, envs, want, def_envs, opaque_envs))))
    }

    pub fn add_env(&mut self, clauses: Vec<Clause>) -> u32 {
        self.envs.push(Env { clauses });
        (self.table.envs.len() + self.envs.len()) as u32
    }

    /// Forgets every goal (the interner keeps its types): the next root starts with a cold cache.
    pub fn cache_clear(&mut self) {
        self.nodes.clear();
        self.cache.clear();
        self.raw.clear();
    }

    fn node_for(&mut self, key: Key) -> (u32, bool) {
        if let Some(&i) = self.cache.get(&key) {
            return (i, false);
        }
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
        self.cache.insert(key, id);
        self.stats.goals += 1;
        (id, true)
    }

    /// Requests the answer to `key` on behalf of node `me`. `None`: not computed yet, the child was added to
    /// `want`. `asked` records whether this slot looked the key up before (only first lookups count as cache hits).
    pub(crate) fn child(&mut self, me: u32, key: Key, asked: &mut Option<Key>) -> Option<(u32, Answer)> {
        let first = *asked != Some(key);
        *asked = Some(key);
        let (id, created) = self.node_for(key);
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
            op::TRAIT | op::EVAL if self.w.flags(key.def()) & super::consts::dyf::COINDUCTIVE != 0 => {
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
        stack.push(root);
        while let Some(&g) = stack.last() {
            if self.nodes[g as usize].st == St::Done {
                stack.pop();
                continue;
            }
            if steps >= self.cfg.step_budget {
                self.stats.note_overflow(false);
                for &s in &stack {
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
                    for &c in want.iter().rev() {
                        if self.nodes[c as usize].st != St::New {
                            continue;
                        }
                        if stack.len() >= self.cfg.max_depth {
                            self.stats.note_overflow(true);
                            self.finish(c, Answer::err(Why::Depth));
                            self.nodes[c as usize].cyc = true;
                        } else {
                            stack.push(c);
                        }
                    }
                    self.want = want;
                }
            }
            qmax = qmax.max(stack.len());
        }
        self.dstack = stack;
        // Results that rest on a provisional cycle are valid for this root only.
        for i in before..self.nodes.len() {
            if self.nodes[i].cyc && i as u32 != root {
                let k = self.nodes[i].key;
                self.cache.remove(&k);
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
    fn raw_key(w0: u32, env: u32, elems: &[u32]) -> Option<[u32; 7]> {
        if elems.len() > 4 {
            return None;
        }
        let mut k = [w0, env, elems.len() as u32, UNSET, UNSET, UNSET, UNSET];
        k[3..3 + elems.len()].copy_from_slice(elems);
        Some(k)
    }

    /// A root goal asked before with the same arguments: its finished root node.
    fn raw_hit(&mut self, rk: &[u32; 7]) -> Option<Solution> {
        let (g, vars) = self.raw.get(rk)?.clone();
        self.cur_root += 1;
        self.stats.root_hits += 1;
        let n = &self.nodes[g as usize];
        let (ans, taint) = (n.ans, n.taint);
        self.last_taint = taint;
        Some(Solution { ans, vars, taint })
    }

    /// Build-wide cache key for a base-only canonical root goal (`None` if custom budget, solver-local env, or any
    /// non-base type appears in `canon`).
    #[inline]
    fn shared_key(&self, w0: u32, env: u32, canon: &[u32]) -> Option<SharedKey> {
        if self.cfg.step_budget != STEP_BUDGET
            || self.cfg.max_depth != MAX_DEPTH
            || !self.opaque_hidden.is_empty()
            || canon.len() > 4
            || (env != 0 && env as usize > self.table.envs.len())
            || !canon.iter().all(|&e| self.tcx.is_base_ty(e))
        {
            return None;
        }
        let mut elems = [UNSET; 4];
        elems[..canon.len()].copy_from_slice(canon);
        Some(SharedKey {
            world: self.w as *const World as usize,
            env_ptr: if env == 0 { 0 } else { self.table.envs.as_ptr() as usize },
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
        if e.args_inline_len != u8::MAX {
            ans.args = self.tcx.intern_list(&e.args_inline[..e.args_inline_len as usize]);
        }
        if e.binds_inline_len != u8::MAX {
            ans.binds = self.tcx.intern_list(&e.binds_inline[..e.binds_inline_len as usize]);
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
        if cyc
            || ans.flags & af::CYCLE != 0
            || ans.status == Status::None
            || (ans.status == Status::Err && matches!(ans.why, Why::Overflow | Why::Depth))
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
        if let Some(&g) = self.cache.get(&key)
            && self.nodes[g as usize].st == St::Done
        {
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
        self.cache.insert(key, id);
        id
    }

    fn root_goal(&mut self, op: u32, def: u32, elems: &[u32], env: u32) -> Solution {
        let w0 = op << 24 | def & 0xFF_FFFF;
        let rk = Self::raw_key(w0, env, elems);
        if let Some(s) = rk.as_ref().and_then(|k| self.raw_hit(k)) {
            return s;
        }
        let (canon, vars): (Cow<'_, [u32]>, Vec<u32>) = if elems.iter().all(|&e| self.tcx.arg_flags(e) & tf::HAS_INFER == 0) {
            (Cow::Borrowed(elems), Vec::new())
        } else {
            let (c, v) = self.tcx.canonicalize(elems);
            (Cow::Owned(c), v)
        };
        // Over the canonical arguments: the bounds of an opaque type whose arguments hold variables bind the goal's
        // variables (`opt(one(b'+'))`'s `impl Parser<I, Option<O>, E>`, its `I` still the caller's variable).
        let env = self.env_with_opaques(env, &canon);
        let list = self.tcx.intern_list(&canon);
        let key = Key([w0, list, env, 0]);
        let local_hit = self.cache.get(&key).is_some_and(|&g| self.nodes[g as usize].st == St::Done);
        let sk = if local_hit { None } else { self.shared_key(w0, env, &canon) };
        if let Some(ref k) = sk
            && let Some((ans, taint)) = self.shared_get(k)
        {
            self.cur_root += 1;
            self.stats.root_hits += 1;
            let g = self.record_shared_hit(key, ans, taint);
            if let Some(rk) = rk {
                self.raw.insert(rk, (g, vars.clone()));
            }
            self.last_taint = taint;
            return Solution { ans, vars, taint };
        }
        let steps_before = self.stats.steps;
        let unrev_before = self.unrevealed_opaques.len();
        let g = self.drive(key);
        if let Some(sk) = sk
            && self.stats.steps - steps_before >= 4
            && self.unrevealed_opaques.len() == unrev_before
        {
            let n = &self.nodes[g as usize];
            self.shared_put(sk, n.ans, n.taint, n.cyc);
        }
        if let Some(k) = rk {
            self.raw.insert(k, (g, vars.clone()));
        }
        self.last_taint = self.nodes[g as usize].taint;
        Solution { ans: self.nodes[g as usize].ans, vars, taint: self.nodes[g as usize].taint }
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
        let w0 = op::NORM << 24;
        let rk = Self::raw_key(w0, env, &[ty]);
        if let Some(s) = rk.as_ref().and_then(|k| self.raw_hit(k)) {
            return s;
        }
        let (canon_ty, vars) = if self.tcx.arg_flags(ty) & tf::HAS_INFER == 0 {
            (ty, Vec::new())
        } else {
            let (c, v) = self.tcx.canonicalize(&[ty]);
            (c[0], v)
        };
        let canon = [canon_ty];
        let env = self.env_with_opaques(env, &canon);
        let key = Key([w0, canon_ty, env, 0]);
        let local_hit = self.cache.get(&key).is_some_and(|&g| self.nodes[g as usize].st == St::Done);
        let sk = if local_hit { None } else { self.shared_key(w0, env, &canon) };
        if let Some(ref k) = sk
            && let Some((ans, taint)) = self.shared_get(k)
        {
            self.cur_root += 1;
            self.stats.root_hits += 1;
            let g = self.record_shared_hit(key, ans, taint);
            if let Some(rk) = rk {
                self.raw.insert(rk, (g, vars.clone()));
            }
            return Solution { ans, vars, taint };
        }
        let steps_before = self.stats.steps;
        let unrev_before = self.unrevealed_opaques.len();
        let g = self.drive(key);
        if let Some(sk) = sk
            && self.stats.steps - steps_before >= 4
            && self.unrevealed_opaques.len() == unrev_before
        {
            let n = &self.nodes[g as usize];
            self.shared_put(sk, n.ans, n.taint, n.cyc);
        }
        if let Some(k) = rk {
            self.raw.insert(k, (g, vars.clone()));
        }
        Solution { ans: self.nodes[g as usize].ans, vars, taint: self.nodes[g as usize].taint }
    }

    /// The variables a solution binds: `(caller variable, type)` in the caller's variable numbering. Bindings that
    /// introduce fresh existential variables (e.g. `?0 = [?fresh; 3]`) are skipped here; use [`Self::bindings_with`] to
    /// instantiate them in the caller's inference table.
    pub fn bindings(&mut self, s: &Solution) -> Vec<(u32, u32)> {
        if s.ans.binds == 0 || s.ans.binds == UNSET || s.vars.is_empty() {
            return Vec::new();
        }
        let ng = s.vars.len() as u32;
        let b = self.tcx.list(s.ans.binds).to_vec();
        let mut out = Vec::new();
        for (k, &t) in b.iter().enumerate() {
            if t != UNSET && k < s.vars.len() && !self.has_local_var(t, ng) {
                out.push((s.vars[k], self.tcx.uncanon(t, &s.vars)));
            }
        }
        out
    }

    /// Like [`Self::bindings`], instantiating any canonical existential response variables (`>= s.vars.len()`) via
    /// `fresh(class)` so structural ambiguous bindings like `?0 = [?fresh; 3]` propagate into the caller's inference
    /// table without colliding with existing variable indices.
    pub fn bindings_with(&mut self, s: &Solution, mut fresh: impl FnMut(u32) -> u32) -> Vec<(u32, u32)> {
        if s.ans.binds == 0 || s.ans.binds == UNSET || s.vars.is_empty() {
            return Vec::new();
        }
        let b = self.tcx.list(s.ans.binds).to_vec();
        let ex = self.existential_classes(&b, s.vars.len() as u32);
        let ext: Vec<u32>;
        let map: &[u32] = if ex.is_empty() {
            &s.vars
        } else {
            let mut v = Vec::with_capacity(s.vars.len() + ex.len());
            v.extend_from_slice(&s.vars);
            for class in ex {
                v.push(fresh(class));
            }
            ext = v;
            &ext
        };
        let mut out = Vec::new();
        for (k, &t) in b.iter().enumerate() {
            if t != UNSET && k < s.vars.len() {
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

#[cfg(test)]
mod tests {
    use super::super::test_util::{def, imp, tcx};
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
        let u8_simp = super::super::assemble::simp_of(&tcx, u8_ty);
        let defs = vec![def(dk::MOD, NONE, 0), def(dk::TRAIT, 0, 0), def(dk::TRAIT, 0, 0), def(dk::IMPL, 0, 0)];
        let n = defs.len();
        let (mut lang, mut tseg) = (vec![0u8; n], vec![[0, NONE, 0]; n]);
        (lang[1], tseg[2]) = (lk::SIZED as u8, [0, NONE, 1]);
        let mut w = World {
            defs,
            gen_total: vec![0, 1, 1, 0],
            gen_own: vec![0; n],
            lang,
            dflags: vec![0; n],
            ty_of: vec![0; n],
            pred_first: vec![0; n],
            pred_count: vec![0; n],
            impls: vec![imp(&tcx, 3, 2, u8_ty, args_u8, 0)],
            impl_krate: vec![1],
            crate_deps: vec![vec![0b01u64], vec![0b11u64]],
            impl_trait: vec![NONE, NONE, NONE, 2],
            tent: vec![[2, u8_simp, 0]],
            tseg,
            ..Default::default()
        };
        w.lang_def[lk::SIZED as usize - 1] = 1;

        let (mut s1, mut s2) = (Solver::new(&w, tcx.clone()), Solver::new(&w, tcx.clone()));
        assert_eq!(s1.eval(1, &[u8_ty], 0).ans.status, Status::Ok);
        assert!(s1.stats.steps < 4 && tcx.shared_goals.len() == 0);

        let steps0 = s1.stats.steps;
        let m1 = s1.eval(2, &[u8_ty], 0);
        assert!(m1.ans.status == Status::Ok && s1.stats.steps - steps0 >= 4 && tcx.shared_goals.len() == 1);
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
        use super::super::consts::lk;
        use super::super::test_util::{def, tcx};
        use crate::consts::{NONE, ty};
        use concorde_resolve::consts::dk;

        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let opaque = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 4, &[]);
        let fn_list = tcx.intern_list(&[0, opaque]);
        let fn_sig = tcx.mk(tk::FN_PTR, fn_list, 0);
        let fn_def = tcx.mk_list_ty(tk::FN_DEF, 3, &[]);
        let unit_args = ty::UNIT;
        let defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 0),    // 1: FnOnce
            def(dk::ASSOC_TY, 1, 0), // 2: FnOnce::Output
            def(dk::FN, 0, 0),       // 3: fn() -> impl ...
            def(dk::TY_ALIAS, 3, 0), // 4: opaque
        ];
        let n = defs.len();
        let mut lang = vec![0u8; n];
        (lang[1], lang[2]) = (lk::FN_ONCE as u8, lk::FN_ONCE_OUTPUT as u8);
        let mut ty_of = vec![0u32; n];
        ty_of[3] = fn_sig;
        let mut w = World {
            defs,
            gen_total: vec![0, 2, 2, 0, 0],
            gen_own: vec![0; n],
            lang,
            dflags: vec![0; n],
            ty_of,
            pred_first: vec![0; n],
            pred_count: vec![0; n],
            tseg: vec![[0, NONE, 0]; n],
            ..Default::default()
        };
        w.lang_def[lk::FN_ONCE as usize - 1] = 1;
        w.lang_def[lk::FN_ONCE_OUTPUT as usize - 1] = 2;

        let mut s = Solver::new(&w, tcx);
        let p0 = s.project(2, &[fn_def, unit_args], 0);
        assert_eq!((p0.ans.status, p0.ans.term), (Status::Ok, opaque));

        s.reveal_opaque(opaque, u8_ty);
        let p1 = s.project(2, &[fn_def, unit_args], 0);
        assert_eq!((p1.ans.status, p1.ans.term), (Status::Ok, u8_ty));
        let n1 = s.normalize(opaque, 0);
        assert_eq!((n1.ans.status, n1.ans.term), (Status::Ok, u8_ty));
    }
}
