//! Counters of the solver. The per-root maxima are what a future GPU kernel's budgets are derived from.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Process-wide: roots that ran out of their step budget, goals past `MAX_DEPTH`, and the deepest goal stack of any
/// root (`overflow_counts`). A root that overflows gets an error answer, and whether it overflows can depend on what
/// the solver's cache already holds (a warm cache answers subgoals without pushing them), so a build whose solvers
/// overflow may depend on which solver met which goal first.
static OVERFLOWS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// `(budget overflows, depth overflows, deepest goal stack)` of every solver of the process so far.
pub fn overflow_counts() -> (usize, usize, usize) {
    let g = |i: usize| OVERFLOWS[i].load(Ordering::Relaxed);
    (g(0), g(1), g(2))
}

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub roots: usize,
    pub root_hits: usize,
    /// Goal nodes created.
    pub goals: usize,
    /// First lookups of child goals, and those answered by an existing finished goal.
    pub lookups: usize,
    pub hits: usize,
    /// Hits on goals of an earlier root (the global cache proper).
    pub hits_cross: usize,
    pub cycles: usize,
    pub overflows: usize,
    pub depth_overflows: usize,
    /// Steps per goal operation (`goal::op::NAMES`).
    pub ops: [u64; 8],
    pub steps: u64,
    /// Maxima over roots: steps, queue (stack) depth, rounds (longest dependency chain), goals created.
    pub max_steps: u32,
    pub max_queue: usize,
    pub max_rounds: u32,
    pub max_goals: usize,
    /// `(steps, queue, rounds, goals)` per root (for percentiles).
    pub log: Vec<[u32; 4]>,
}

impl Stats {
    pub fn record_root(&mut self, steps: u32, queue: usize, rounds: u32, goals: usize, _op: u32) {
        if queue > OVERFLOWS[2].load(Ordering::Relaxed) {
            OVERFLOWS[2].fetch_max(queue, Ordering::Relaxed);
        }
        self.roots += 1;
        self.steps += steps as u64;
        self.max_steps = self.max_steps.max(steps);
        self.max_queue = self.max_queue.max(queue);
        self.max_rounds = self.max_rounds.max(rounds);
        self.max_goals = self.max_goals.max(goals);
        self.log.push([steps, queue as u32, rounds, goals as u32]);
    }

    /// The `p`-quantile (0..=1) of column `col` of the per-root log (0 steps, 1 queue, 2 rounds, 3 goals).
    pub fn quantile(&self, col: usize, p: f64) -> u32 {
        let mut v: Vec<u32> = self.log.iter().map(|r| r[col]).collect();
        v.sort_unstable();
        if v.is_empty() { 0 } else { v[((v.len() - 1) as f64 * p) as usize] }
    }

    pub(crate) fn note_overflow(&mut self, depth: bool) {
        if depth {
            self.depth_overflows += 1;
        } else {
            self.overflows += 1;
        }
        OVERFLOWS[depth as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub fn hit_rate(&self) -> f64 {
        self.hits as f64 / self.lookups.max(1) as f64
    }

    pub fn report(&self) -> String {
        let q =
            |c| format!("p50 {} p99 {} max {}", self.quantile(c, 0.5), self.quantile(c, 0.99), self.quantile(c, 1.0));
        format!(
            "roots {} (answered from cache {}), goals created {}, steps {}\n  child lookups {} hits {} ({:.1}%), of which from earlier roots {}\n  cycles {} overflows {} depth-overflows {}\n  steps/root: {}\n  queue depth/root: {}\n  rounds/root: {}\n  goals/root: {}",
            self.roots,
            self.root_hits,
            self.goals,
            self.steps,
            self.lookups,
            self.hits,
            100.0 * self.hit_rate(),
            self.hits_cross,
            self.cycles,
            self.overflows,
            self.depth_overflows,
            q(0),
            q(1),
            q(2),
            q(3)
        )
    }
}
