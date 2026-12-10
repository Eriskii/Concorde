//! Expansion inside bodies, on demand: the bodies a caller asks for are parsed (a copy of their tokens, as a block or
//! an expression unit: no wrapper tokens), the macro invocations found in them (expression, statement, pattern and
//! type position, and items inside blocks) are expanded in rounds, and every output is parsed with the entry point of
//! its position and linked under the invocation.
//!
//! Results: `body_root[leaf]` is the root of the parsed body (`E_BLOCK` for a function body, the expression for an
//! initializer; its parent is the leaf), and for an expanded macro node `exp_of[node]` is its expansion, whose `root`
//! is the first root of the parsed output (every root has the macro node as its parent):
//!
//! | position   | entry (`concorde_syntax::isa`) | the roots are                                |
//! | ---------- | -------------------------- | -------------------------------------------- |
//! | expression | `ENTRY_EXPR`               | one expression                               |
//! | statement  | `ENTRY_STMTS`              | the statements (a tail macro too: see below) |
//! | pattern    | `ENTRY_PAT`                | one pattern                                  |
//! | type       | `ENTRY_TYPE`               | one type                                     |
//!
//! A macro that is a whole statement or the tail of a block (`E_MACRO` directly under a `STMT_EXPR`/`STMT_SEMI`) may
//! expand to statements, so it is parsed as a statement list.

use super::*;
use crate::parse::FragParser;

#[derive(Clone, Debug, Default)]
pub struct BodyStats {
    pub bodies: usize,
    pub invocations: usize,
    pub rounds: usize,
    pub failed: usize,
}

/// The token copies of a batch of body leaves, ready for one parser call (`Expander::stage_bodies`): tokens
/// `lo..hi` of the expander's buffer, cut at `starts` (global token indices), piece `i` with entry `entries[i]`
/// belonging to leaf `order[i]`.
#[derive(Clone, Debug, Default)]
pub struct StagedBodies {
    pub lo: usize,
    pub hi: usize,
    pub starts: Vec<u32>,
    pub entries: Vec<u32>,
    pub order: Vec<u32>,
}

impl Expander {
    /// Parses the body leaves (`FN_BODY`, `CONST_INIT`) that were not parsed yet into segments under them. A leaf
    /// whose tokens were left out of an expansion (`defer`) is transcribed first: this is `materialize_bodies`.
    /// It is `stage_bodies`, one `parse_fragments` call, then `attach_bodies`.
    pub fn materialize_bodies(&mut self, syn: &mut dyn FragParser, leaves: &[u32]) -> Result<usize, String> {
        let st = self.stage_bodies(leaves)?;
        if st.order.is_empty() {
            return Ok(0);
        }
        let parsed = syn.parse_fragments(&self.toks, st.lo, st.hi, &st.starts, &st.entries)?;
        self.attach_bodies(&st, &parsed);
        Ok(st.order.len())
    }

    /// `stage_bodies` one leaf at a time on this thread: the twin the parallel version (`stage.rs`) must equal.
    pub fn stage_bodies_serial(&mut self, leaves: &[u32]) -> Result<StagedBodies, String> {
        let mut st = StagedBodies { lo: self.toks.len(), ..Default::default() };
        for &leaf in leaves {
            if self.body_root.contains_key(&leaf) || self.dead[leaf as usize] != 0 {
                continue;
            }
            let (kd, a, b) =
                (self.arena.kind(leaf as usize), self.arena.tok_lo[leaf as usize], self.arena.tok_hi[leaf as usize]);
            let entry = match kd {
                k::FN_BODY => crate::parse::ENTRY_BLOCK,
                // `CONST_INIT`, `ARRAY_LEN`.
                91 | 92 => crate::parse::ENTRY_EXPR,
                _ => continue,
            };
            st.starts.push(self.toks.len() as u32);
            st.entries.push(entry);
            match self.deferred_at(a).filter(|_| kd == k::FN_BODY) {
                Some(d) => match self.materialized.get(&(d as u32)).copied() {
                    // Produced before (`body_tokens`): copy it. Otherwise it is written right here.
                    Some((x, y)) => self.toks.copy_range(x as usize, y as usize),
                    None => {
                        self.transcribe_body(d)?;
                    }
                },
                None => self.toks.copy_range(a as usize, b as usize),
            }
            st.order.push(leaf);
        }
        st.hi = self.toks.len();
        Ok(st)
    }

    /// Links the parse of staged bodies into the arena: the roots of piece `i` go under leaf `order[i]`; parse
    /// errors become diagnostics on the leaf.
    pub fn attach_bodies(&mut self, st: &StagedBodies, parsed: &crate::parse::Parsed) {
        let lo = st.lo;
        for e in &parsed.errors {
            let node = st.order.get(e.file).copied().unwrap_or(NONE);
            self.diags.push(Diag {
                node,
                msg: format!("parse error in body: {} (token {})", e.message, e.token + lo as u32),
            });
        }
        let base = self.append_parsed(&parsed.arena, lo as u32, NONE);
        // The roots are the nodes the parser gave no parent. (Stepping from root to root by `size` would go wrong
        // after a unit with a parse error, whose sizes need not be consistent, and lose the roots of later units.)
        for i in base..self.arena.len() {
            if self.arena.parent[i] != NONE {
                continue;
            }
            let j = st.starts.partition_point(|&s| s <= self.arena.tok_lo[i]) - 1;
            self.arena.parent[i] = st.order[j];
            self.body_root.entry(st.order[j]).or_insert(i as u32);
        }
        self.kill_scan(vec![(base, self.arena.len())]);
    }

    /// Expands the macro invocations `nodes` (found in parsed bodies or in headers): one wrapped pseudo-file each.
    fn expand_macro_nodes(
        &mut self,
        syn: &mut dyn FragParser,
        nodes: Vec<u32>,
        st: &mut BodyStats,
    ) -> Result<(), String> {
        let lo = self.toks.len();
        let mut starts: Vec<u32> = vec![];
        let mut entries: Vec<u32> = vec![];
        let mut jobs: Vec<(u32, u32, u32, Option<u32>)> = vec![]; // (node, macro, arm, format record)
        for node in nodes {
            if self.dead[node as usize] != 0 || self.exp_of.contains_key(&node) {
                continue;
            }
            let Some(m) = self.resolve_call(node) else {
                self.body_pending.push(node);
                continue;
            };
            let Some(call) = self.call_of_node(node) else { continue };
            let entry = match self.arena.kind(node as usize) {
                k::TY_MACRO => crate::parse::ENTRY_TYPE,
                k::PAT_MACRO => crate::parse::ENTRY_PAT,
                k::STMT_MACRO => crate::parse::ENTRY_STMTS,
                _ => {
                    let p = self.arena.parent[node as usize];
                    let whole_stmt = p != NONE && matches!(self.arena.kind(p as usize), 101 | 102);
                    if whole_stmt { crate::parse::ENTRY_STMTS } else { crate::parse::ENTRY_EXPR }
                }
            };
            let start = self.toks.len();
            self.last_format = None;
            match self.expand_call(m, &call, None, false) {
                Ok(arm) => {
                    starts.push(start as u32);
                    entries.push(entry);
                    jobs.push((node, m, arm, self.last_format.take()));
                    st.invocations += 1;
                }
                Err(msg) => {
                    self.truncate_toks(start);
                    self.diags.push(Diag { node, msg });
                    st.failed += 1;
                }
            }
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let hi = self.toks.len();
        let parsed = syn.parse_fragments(&self.toks, lo, hi, &starts, &entries)?;
        for e in &parsed.errors {
            let node = jobs.get(e.file).map_or(NONE, |j| j.0);
            self.diags.push(Diag {
                node,
                msg: format!("parse error in expansion: {} (token {})", e.message, e.token + lo as u32),
            });
        }
        let base = self.append_parsed(&parsed.arena, lo as u32, NONE);
        let first_exp = self.expansions.len();
        for &(node, m, arm, _) in &jobs {
            let idx = self.expansions.len() as u32;
            self.expansions.push(Exp { node, macro_id: m, lo: 0, hi: 0, root: NONE, arm, ctx_base: 0, args: (0, 0) });
            self.exp_of.insert(node, idx);
        }
        // The roots are the nodes the parser gave no parent (see `materialize_bodies`).
        for i in base..self.arena.len() {
            if self.arena.parent[i] != NONE {
                continue;
            }
            let j = starts.partition_point(|&s| s <= self.arena.tok_lo[i]) - 1;
            self.arena.parent[i] = jobs[j].0;
            if self.expansions[first_exp + j].root == NONE {
                self.expansions[first_exp + j].root = i as u32;
            }
            if let Some(f) = jobs[j].3 {
                // The array of arguments becomes the `format_args` node.
                if let Some(arr) =
                    (i..self.arena.end(i).min(self.arena.len())).find(|&n| self.arena.kind(n) == k::E_ARRAY)
                {
                    self.arena.head[arr] = k::E_FORMAT_ARGS as u32;
                    self.arena.payload[arr] = f;
                }
            }
        }
        self.kill_scan(vec![(base, self.arena.len())]);
        Ok(())
    }

    fn call_of_node(&self, node: u32) -> Option<crate::builtins::Call> {
        let a = &self.arena;
        let delim = a.children(node as usize).filter(|&c| a.kind(c) == k::DELIM).last()?;
        let seg = a.children(node as usize).find(|&c| a.kind(c) == k::PATH_SEG)?;
        Some(crate::builtins::Call {
            node,
            args: (a.tok_lo[delim] as usize + 1, a.tok_hi[delim] as usize - 1),
            path_tok: a.tok_lo[seg],
        })
    }

    /// Parses the given body leaves and expands every macro invocation in them, transitively.
    pub fn expand_bodies(&mut self, syn: &mut dyn FragParser, leaves: &[u32]) -> Result<BodyStats, String> {
        self.expand_bodies_with(None, syn, leaves)
    }

    /// `expand_bodies` with the leaves themselves parsed by `bodies` (one batch call, the GPU parser say) instead of
    /// `syn`, which still parses the macro outputs.
    pub fn expand_bodies_with(
        &mut self,
        bodies: Option<&mut dyn FragParser>,
        syn: &mut dyn FragParser,
        leaves: &[u32],
    ) -> Result<BodyStats, String> {
        let first_seg = self.arena.len();
        let n = match bodies {
            Some(b) => self.materialize_bodies(b, leaves)?,
            None => self.materialize_bodies(syn, leaves)?,
        };
        self.expand_in_bodies(first_seg, syn, BodyStats { bodies: n, ..Default::default() })
    }

    /// The macro calls of the bodies materialized since the arena had `first_seg` nodes (`stage_bodies` +
    /// `attach_bodies`, or `materialize_bodies`): expanded in rounds, transitively, with `syn` parsing the outputs.
    pub fn expand_in_bodies(
        &mut self,
        first_seg: usize,
        syn: &mut dyn FragParser,
        mut st: BodyStats,
    ) -> Result<BodyStats, String> {
        let mut stuck = 0;
        loop {
            // Items in blocks and their derives go through the ordinary rounds.
            self.run(syn, 64)?;
            let (todo, keep): (Vec<u32>, Vec<u32>) =
                std::mem::take(&mut self.body_pending).into_iter().partition(|&n| n as usize >= first_seg);
            self.body_pending = keep;
            if todo.is_empty() {
                break;
            }
            let before = self.expansions.len();
            self.expand_macro_nodes(syn, todo, &mut st)?;
            st.rounds += 1;
            // Nodes whose macro is not defined yet go back to the queue: stop when a round makes no progress.
            if self.expansions.len() == before {
                stuck += 1;
                if stuck > 1 {
                    break;
                }
            }
        }
        Ok(st)
    }

    /// The type-position macro calls of item headers (`type RawOsError = cfg_select! { .. };`, a field of type
    /// `pattern_type!(u32 is 1..)`): the scan queues them with the calls of bodies, but they sit outside every body
    /// leaf, so no body round takes them. Each is expanded and its output parsed as a type under its node; an output
    /// holding further type macros takes another round (at most `max_rounds`). Calls whose macro is not found stay
    /// queued. Returns what was expanded.
    pub fn expand_header_types(&mut self, syn: &mut dyn FragParser, max_rounds: usize) -> Result<BodyStats, String> {
        let mut st = BodyStats::default();
        for _ in 0..max_rounds {
            let (todo, keep): (Vec<u32>, Vec<u32>) = std::mem::take(&mut self.body_pending)
                .into_iter()
                .partition(|&n| self.arena.kind(n as usize) == k::TY_MACRO && !self.under_body_leaf(n));
            self.body_pending = keep;
            if todo.is_empty() {
                break;
            }
            let before = self.expansions.len();
            self.expand_macro_nodes(syn, todo, &mut st)?;
            st.rounds += 1;
            if self.expansions.len() == before {
                break;
            }
        }
        Ok(st)
    }

    /// Whether `n` lies inside an opaque leaf of a header (`FN_BODY`, `CONST_INIT`, `ARRAY_LEN`, `DISCR`,
    /// `CONST_ARG`): code, not a header type. The walk up is bounded by the arena size.
    fn under_body_leaf(&self, n: u32) -> bool {
        let mut p = self.arena.parent[n as usize];
        for _ in 0..self.arena.len() {
            if p == NONE {
                break;
            }
            if (k::FN_BODY..=94).contains(&self.arena.kind(p as usize)) {
                return true;
            }
            p = self.arena.parent[p as usize];
        }
        false
    }

    /// The `FN_BODY` and `CONST_INIT` leaves among the descendants of `node` (what a caller usually wants to expand).
    pub fn body_leaves(&self, node: u32) -> Vec<u32> {
        (node as usize..self.arena.end(node as usize))
            .filter(|&i| matches!(self.arena.kind(i), k::FN_BODY | 91) && self.dead[i] == 0)
            .map(|i| i as u32)
            .collect()
    }
}
