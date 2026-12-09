//! What a wave records, because the budgets of a future GPU kernel are derived from it.

use crate::cx::pk;

#[derive(Default, Clone, Debug)]
pub struct WaveStats {
    pub bodies: usize,
    pub nodes: usize,
    /// Rounds until quiescence before fallback, and total including fallback rounds.
    pub rounds: usize,
    pub rounds_total: usize,
    pub fallback_phases: usize,
    /// Live pending items at the start of each round, and how many fired in it.
    pub pending_per_round: Vec<u32>,
    pub fired_per_round: Vec<u32>,
    /// Items created per kind, and how many were still live after the last round.
    pub created: [u32; 21],
    pub stuck: [u32; 21],
    pub max_pending: u32,
    pub solver_calls: u64,
    pub budget_overflow: bool,
    pub unify_steps: u64,
    pub unify_passes: u64,
    pub max_chain: u32,
    pub max_pass_len: u64,
    pub mismatches: u64,
}

impl WaveStats {
    pub fn merge(&mut self, o: &WaveStats) {
        self.bodies += o.bodies;
        self.nodes += o.nodes;
        self.rounds = self.rounds.max(o.rounds);
        self.rounds_total = self.rounds_total.max(o.rounds_total);
        self.fallback_phases = self.fallback_phases.max(o.fallback_phases);
        for (i, &p) in o.pending_per_round.iter().enumerate() {
            if self.pending_per_round.len() <= i {
                self.pending_per_round.resize(i + 1, 0);
                self.fired_per_round.resize(i + 1, 0);
            }
            self.pending_per_round[i] = self.pending_per_round[i].max(p);
            self.fired_per_round[i] = self.fired_per_round[i].max(o.fired_per_round[i]);
        }
        for i in 0..21 {
            self.created[i] += o.created[i];
            self.stuck[i] += o.stuck[i];
        }
        self.max_pending = self.max_pending.max(o.max_pending);
        self.solver_calls += o.solver_calls;
        self.budget_overflow |= o.budget_overflow;
        self.unify_steps += o.unify_steps;
        self.unify_passes += o.unify_passes;
        self.max_chain = self.max_chain.max(o.max_chain);
        self.max_pass_len = self.max_pass_len.max(o.max_pass_len);
        self.mismatches += o.mismatches;
    }

    pub fn kinds(a: &[u32; 21]) -> String {
        (1..21).filter(|&i| a[i] > 0).map(|i| format!("{}={}", pk::NAMES[i], a[i])).collect::<Vec<_>>().join(" ")
    }
}
