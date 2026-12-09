//! T3: the trait solver (`docs/TYPES.md`). Goals live in one GPU hash table (the global cache); every round steps
//! every unfinished goal once, child goals are inserted deterministically, and interned types and lists are made by
//! the same list and type rounds the lowering uses. See `SOLVE.md` for the design and the goal formats.
//!
//! ```text
//! Solver::new(ctx, &input, &lowered)          preparation (per-def tables, sorted impl / assoc entries)
//! solver.encode_submit(ctx, b, goals, n, gids)  goals (GPU array of keys) -> goal ids, deduplicated by the cache
//! solver.encode_rounds(ctx, b, k)             k rounds, counts stay on the GPU
//! solver.solve(ctx, &[Goal]) -> Vec<Answer>    host convenience: submit, iterate to the fixpoint, read results
//! ```

pub mod consts;
pub mod host;
pub mod oracle;
mod prep;
mod rounds;

pub use prep::Tables;

use crate::gpu::Launch;
use crate::input::TyInput;
use crate::tables::Lowered;
use consts::{layout, op};
use concorde_gpu::{CommandBatch, GpuBuffer, Len, MetalContext};

/// Mirrors `struct SP` in `shaders/solve_common.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct SpParams {
    pub n_tent: u32,
    pub n_aent: u32,
    pub n_defs: u32,
    pub n_impls: u32,
    pub goal_cap: u32,
    pub tab_mask: u32,
    pub n_envs: u32,
    pub flags: u32,
    pub pad: [u32; 4],
    /// DefId of lang item `k` (index into `consts::LANG`), `NONE` if the crate graph has none.
    pub langd: [u32; 32],
}

/// A goal: the four key words (`consts::op` in word 0's top byte).
pub type Goal = [u32; 4];

pub fn trait_goal(trait_def: u32, args_list: u32, env: u32) -> Goal {
    [op::TRAIT << 24 | (trait_def & 0xFF_FFFF), args_list, env, 0]
}

pub fn proj_goal(item: u32, args_list: u32, env: u32) -> Goal {
    [op::PROJ << 24 | (item & 0xFF_FFFF), args_list, env, 0]
}

pub fn norm_ty_goal(ty: u32, env: u32) -> Goal {
    [op::NORM_TY << 24, ty, env, 0]
}

pub fn norm_list_goal(list: u32, env: u32, layout: u32) -> Goal {
    [op::NORM_LIST << 24, list, env, layout]
}

pub fn subst_ty_goal(ty: u32, args_list: u32) -> Goal {
    [op::SUBST_TY << 24, ty, args_list, 0]
}

pub fn subst_list_goal(list: u32, args_list: u32, layout: u32) -> Goal {
    [op::SUBST_LIST << 24, list, args_list, layout]
}

/// A result as the shaders store it (`gres`): status byte, candidate kind and flags in word 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Answer {
    pub status: u32,
    pub cand: u32,
    pub flags: u32,
    pub why: u32,
    /// The result words: `[value, extra, extra]` (a type or list id; for trait goals the candidate index, the impl
    /// argument list and a spare word).
    pub words: [u32; 3],
}

impl Answer {
    pub fn from_gres(g: [u32; 4]) -> Answer {
        Answer {
            status: g[0] & 0xFF,
            cand: (g[0] >> consts::rf::CAND_SHIFT) & 15,
            flags: g[0] & 0xF000,
            why: g[0] >> consts::rf::WHY_SHIFT,
            words: [g[1], g[2], g[3]],
        }
    }

    pub fn ok(&self) -> bool {
        self.status == consts::rs::OK
    }
}

/// Counters of the solver (read back from `ctl`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SolveStats {
    pub goals: usize,
    pub steps: usize,
    pub requests: usize,
    pub cache_hits: usize,
    pub rounds_run: usize,
    pub batches: usize,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

/// Capacities of the goal table (overflow is reported and the solver rebuilt with doubled ones).
#[derive(Clone, Copy, Debug)]
pub struct SolveCaps {
    pub goals: usize,
}

impl Default for SolveCaps {
    fn default() -> Self {
        SolveCaps { goals: 1 << 14 }
    }
}

pub struct Solver<'l> {
    pub l: &'l Lowered,
    pub t: Tables,
    pub caps: SolveCaps,
    pub sp: SpParams,
    pub gk: GpuBuffer<[u32; 4]>,
    pub gres: GpuBuffer<[u32; 4]>,
    pub gaux: GpuBuffer<[u32; 4]>,
    pub gst: GpuBuffer<u32>,
    gst2: GpuBuffer<u32>,
    gtab: GpuBuffer<u32>,
    gmin: GpuBuffer<u32>,
    act: GpuBuffer<u32>,
    nact: GpuBuffer<u32>,
    /// `[0]` goals, `[2]` status bits, see `shaders/solve_table.metal`.
    pub ctl: GpuBuffer<u32>,
    /// Param envs: `env_idx[env] = (first clause, count)`; clauses `(kind, a, b, c)`, see `Clause`.
    env_idx: GpuBuffer<[u32; 2]>,
    env_cl: GpuBuffer<[u32; 4]>,
    n_env: usize,
    n_cl: usize,
    pub stats: SolveStats,
}

impl<'l> Solver<'l> {
    pub fn new(ctx: &MetalContext, input: &TyInput, l: &'l Lowered) -> Result<Solver<'l>, String> {
        Solver::with_caps(ctx, input, l, SolveCaps::default())
    }

    pub fn with_caps(ctx: &MetalContext, input: &TyInput, l: &'l Lowered, caps: SolveCaps) -> Result<Solver<'l>, String> {
        let t = Tables::build(ctx, input, l)?;
        Solver::from_tables(ctx, l, t, caps)
    }

    /// A solver with empty goal tables over already prepared tables (shares nothing mutable with `self`).
    pub fn from_tables(ctx: &MetalContext, l: &'l Lowered, t: Tables, caps: SolveCaps) -> Result<Solver<'l>, String> {
        let cap = caps.goals;
        let slots = (cap * 4).next_power_of_two();
        let sp = SpParams {
            n_tent: t.n_tent as u32,
            n_aent: t.n_aent as u32,
            n_defs: t.ndefs as u32,
            n_impls: l.index.n_impls.as_slice()[0],
            goal_cap: cap as u32,
            tab_mask: slots as u32 - 1,
            n_envs: 0,
            flags: 0,
            pad: [0; 4],
            langd: [crate::consts::NONE; 32],
        };
        let s = Solver {
            l,
            t,
            caps,
            sp,
            gk: ctx.alloc_zeroed(cap)?,
            gres: ctx.alloc_zeroed(cap)?,
            gaux: ctx.alloc_zeroed(cap)?,
            gst: ctx.alloc_zeroed(cap)?,
            gst2: ctx.alloc_zeroed(cap)?,
            gtab: ctx.alloc_buffer(slots)?,
            gmin: ctx.alloc_buffer(slots)?,
            act: ctx.alloc_zeroed(cap)?,
            nact: ctx.alloc_zeroed(1)?,
            ctl: ctx.alloc_zeroed(16)?,
            env_idx: ctx.alloc_zeroed(ENV_CAP)?,
            env_cl: ctx.alloc_zeroed(CLAUSE_CAP)?,
            n_env: 1,
            n_cl: 0,
            stats: SolveStats::default(),
        };
        let mut s = s;
        {
            let dxs = s.t.dx.as_slice();
            let mut langd = [crate::consts::NONE; 32];
            for (d, e) in dxs.iter().enumerate() {
                if e[1] != 0 && (e[1] as usize) <= consts::LANG.len() {
                    langd[e[1] as usize - 1] = d as u32;
                }
            }
            s.sp.langd = langd;
        }
        let b = ctx.begin_batch()?;
        b.bind_pipeline(ctx.pipeline("sv_tab_init"));
        b.set_buffer(0, &s.gtab);
        b.set_buffer(1, &s.gmin);
        b.set_bytes(2, &s.sp);
        b.dispatch_threads(slots, 256);
        b.commit_and_wait()?;
        Ok(s)
    }

    /// Number of goals in the table.
    pub fn n_goals(&self) -> usize {
        self.ctl.as_slice()[0] as usize
    }

    /// Overflow bits (`CTL_*`), 0 when nothing overflowed.
    pub fn status(&self) -> u32 {
        self.ctl.as_slice()[2]
    }

    /// Result of goal `gid` (valid once the goal is done and the batch completed).
    pub fn answer(&self, gid: u32) -> Answer {
        Answer::from_gres(self.gres.as_slice()[gid as usize])
    }

    /// Whether goal `gid` has finished.
    pub fn is_done(&self, gid: u32) -> bool {
        self.gst.as_slice()[gid as usize] == 2
    }

    pub fn key(&self, gid: u32) -> Goal {
        self.gk.as_slice()[gid as usize]
    }

    /// Encodes the insertion of `n` goals (keys in `goals`) into the table; `gids[i]` receives the goal id of key
    /// `i` (existing goals are found, new ones are created in deterministic order).
    pub fn encode_submit<'a>(
        &self,
        ctx: &MetalContext,
        b: &CommandBatch,
        goals: &GpuBuffer<[u32; 4]>,
        n: impl Into<Len<'a>>,
        gids: &GpuBuffer<u32>,
    ) -> Result<(), String> {
        let n = n.into();
        let rslot = ctx.scratch::<u32>(b, n.capacity())?;
        self.encode_insert(ctx, b, goals, n, &rslot)?;
        let launch = Launch::plan(ctx, b, n)?;
        launch.run(ctx, b, "sv_gresolve", 3, |bb| {
            bb.set_buffer(0, &rslot);
            bb.set_buffer(1, &self.gtab);
            bb.set_buffer(2, gids);
        });
        Ok(())
    }

    /// Host convenience: submits `goals`, runs rounds until every goal is done (or a cycle is certain), and returns
    /// the goal ids.
    pub fn solve(&mut self, ctx: &MetalContext, goals: &[Goal]) -> Result<Vec<u32>, String> {
        let t0 = std::time::Instant::now();
        let req = ctx.upload_slice(goals)?;
        let gids = ctx.alloc_zeroed::<u32>(goals.len().max(1))?;
        let b = ctx.begin_batch()?;
        self.encode_submit(ctx, &b, &req, goals.len(), &gids)?;
        self.stats.gpu_ms += b.commit_and_wait()?;
        self.run_to_fixpoint(ctx)?;
        self.stats.wall_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(gids.as_slice()[..goals.len()].to_vec())
    }

    /// `solve` for one list of goals, then the answers.
    pub fn answers(&mut self, ctx: &MetalContext, goals: &[Goal]) -> Result<Vec<Answer>, String> {
        let gids = self.solve(ctx, goals)?;
        Ok(gids.iter().map(|&g| self.answer(g)).collect())
    }

    /// Rounds of `ROUNDS` per command buffer until nothing is left to do.
    pub fn run_to_fixpoint(&mut self, ctx: &MetalContext) -> Result<(), String> {
        let rounds = std::env::var("CONCORDE_SOLVE_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(rounds::ROUNDS);
        for _ in 0..if std::env::var_os("CONCORDE_SOLVE_DEBUG").is_some() { 200 } else { 8 } {
            let b = ctx.begin_batch()?;
            self.encode_rounds(ctx, &b, rounds)?;
            self.stats.gpu_ms += b.commit_and_wait()?;
            self.stats.batches += 1;
            self.refresh_stats();
            if std::env::var_os("CONCORDE_SOLVE_DEBUG").is_some() {
                eprintln!("batch: goals {} active {} changes {} gpu {:.2} ms", self.n_goals(), self.nact.as_slice()[0], self.ctl.as_slice()[14], self.stats.gpu_ms);
            }
            if self.status() != 0 {
                return Err(format!("solver overflow: status bits {:#x} ({} goals)", self.status(), self.n_goals()));
            }
            if self.l.interner.status() != 0 {
                return Err(format!("interner overflow during solving: status {}", self.l.interner.status()));
            }
            if self.nact.as_slice()[0] == 0 {
                return Ok(());
            }
            if self.ctl.as_slice()[14] == 0 {
                // No state changed in the last round: what is left waits on itself.
                let b = ctx.begin_batch()?;
                self.encode_cycles(ctx, &b)?;
                b.commit_and_wait()?;
                return Ok(());
            }
        }
        Err("solver did not converge within 8 batches of rounds (128 rounds): non-convergence".into())
    }

    fn refresh_stats(&mut self) {
        let c = self.ctl.as_slice();
        self.stats.goals = c[0] as usize;
        self.stats.steps = c[8] as usize;
        self.stats.requests = c[9] as usize;
        self.stats.cache_hits = c[10] as usize;
        self.stats.rounds_run = c[12] as usize;
    }
}

const ENV_CAP: usize = 1 << 12;
const CLAUSE_CAP: usize = 1 << 16;

/// A where-clause of a param env (already elaborated by the caller: supertraits included).
#[derive(Clone, Copy, Debug)]
pub enum Clause {
    /// `args[0]: Trait<args[1..]>`
    Trait { trait_def: u32, args: u32 },
    /// `<args[0] as Trait<args[1..]>>::Item == term`
    Proj { item: u32, args: u32, term: u32 },
}

impl Solver<'_> {
    /// Adds a param env (env 0 is the empty one) and returns its id. Only call while no batch is running.
    pub fn add_env(&mut self, clauses: &[Clause]) -> Result<u32, String> {
        if self.n_env >= ENV_CAP || self.n_cl + clauses.len() > CLAUSE_CAP {
            return Err("too many param envs".into());
        }
        let first = self.n_cl;
        for c in clauses {
            self.env_cl.as_mut_slice()[self.n_cl] = match *c {
                Clause::Trait { trait_def, args } => [1, trait_def, args, 0],
                Clause::Proj { item, args, term } => [2, item, args, term],
            };
            self.n_cl += 1;
        }
        self.env_idx.as_mut_slice()[self.n_env] = [first as u32, clauses.len() as u32];
        self.n_env += 1;
        self.sp.n_envs = self.n_env as u32;
        Ok(self.n_env as u32 - 1)
    }
}

/// Layouts of the lists in a type entry of kind `kind` (for host helpers): `PLAIN` unless a fn pointer or `dyn`.
pub fn list_layout(kind: u32) -> u32 {
    match kind {
        crate::consts::tk::FN_PTR => layout::FNPTR,
        crate::consts::tk::DYN => layout::DYN,
        _ => layout::PLAIN,
    }
}
