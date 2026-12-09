//! Expansion inside bodies, on demand: the bodies a caller asks for are parsed (a copy of their tokens wrapped as
//! `fn __eris_b() { .. }`), the macro invocations found in them (expression, statement, pattern and type position,
//! and items inside blocks) are expanded in rounds, and every output is wrapped for its position, parsed and linked
//! under the invocation. The wrappers exist because the parser has no entry point for a bare expression, statement
//! list, pattern or type; `syntax_glue.rs` says what would replace them.
//!
//! Results: `body_root[leaf]` is the root `FILE` of the parsed body (`FILE > FN > FN_BODY > E_BLOCK`), and for an
//! expanded macro node `exp_of[node]` is its expansion, whose `root` is the root `FILE` of its wrapped output:
//!
//! | position   | wrapper                           | the result is                                  |
//! | ---------- | --------------------------------- | ---------------------------------------------- |
//! | expression | `fn __eris_e() { OUT }`           | the single tail expression of the `E_BLOCK`    |
//! | statement  | `fn __eris_e() { OUT }`           | the statements of the `E_BLOCK`                |
//! | pattern    | `fn __eris_p() { let OUT = (); }` | the pattern child of the `STMT_LET`            |
//! | type       | `type __eris_t = OUT;`            | the type child of the `TYPE_ALIAS`             |

use super::*;
use crate::parse::FragParser;

#[derive(Clone, Debug, Default)]
pub struct BodyStats {
    pub bodies: usize,
    pub invocations: usize,
    pub rounds: usize,
    pub failed: usize,
}

impl Expander {
    fn synth(&mut self, text: &str) -> Result<(), String> {
        self.add_synth_source(text.as_bytes()).map(|_| ())
    }

    /// Parses the body leaves (`FN_BODY`, `CONST_INIT`) that were not parsed yet into segments under them.
    fn parse_leaves(&mut self, syn: &mut dyn FragParser, leaves: &[u32]) -> Result<usize, String> {
        let lo = self.toks.len();
        let mut starts = vec![];
        let mut order = vec![];
        for &leaf in leaves {
            if self.body_root.contains_key(&leaf) || self.dead[leaf as usize] != 0 {
                continue;
            }
            let (kd, a, b) =
                (self.arena.kind(leaf as usize), self.arena.tok_lo[leaf as usize], self.arena.tok_hi[leaf as usize]);
            let (pre, post) = match kd {
                k::FN_BODY => ("fn __eris_b ( )", ""),
                91 => ("const __eris_c : _ =", ";"),
                _ => continue,
            };
            starts.push(self.toks.len() as u32);
            self.synth(pre)?;
            for i in a as usize..b as usize {
                self.toks.copy_from(i, self.toks.ctx[i]);
            }
            if !post.is_empty() {
                self.synth(post)?;
            }
            order.push(leaf);
        }
        if order.is_empty() {
            return Ok(0);
        }
        let hi = self.toks.len();
        let parsed = syn.parse_deep(&self.toks, lo, hi, &starts)?;
        for e in &parsed.errors {
            let node = order.get(e.file).copied().unwrap_or(NONE);
            self.diags.push(Diag {
                node,
                msg: format!("parse error in body: {} (token {})", e.message, e.token + lo as u32),
            });
        }
        let base = self.arena.append(&parsed.arena, lo as u32, NONE);
        let mut i = base;
        while i < self.arena.len() {
            let j = starts.partition_point(|&s| s <= self.arena.tok_lo[i]) - 1;
            self.arena.parent[i] = order[j];
            self.body_root.insert(order[j], i as u32);
            i += (self.arena.size[i] as usize).max(1);
        }
        self.kill_pass(base, self.arena.len());
        self.scan(base, self.arena.len());
        Ok(order.len())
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
            let (pre, post) = match self.arena.kind(node as usize) {
                k::TY_MACRO => ("type __eris_t =", ";"),
                k::PAT_MACRO => ("fn __eris_p ( ) { let", "= ( ) ; }"),
                _ => ("fn __eris_e ( ) {", "}"),
            };
            let start = self.toks.len();
            self.synth(pre)?;
            self.last_format = None;
            match self.expand_call(m, &call, None) {
                Ok(arm) => {
                    self.synth(post)?;
                    starts.push(start as u32);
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
        let parsed = syn.parse_deep(&self.toks, lo, hi, &starts)?;
        for e in &parsed.errors {
            let node = jobs.get(e.file).map_or(NONE, |j| j.0);
            self.diags.push(Diag {
                node,
                msg: format!("parse error in expansion: {} (token {})", e.message, e.token + lo as u32),
            });
        }
        let base = self.arena.append(&parsed.arena, lo as u32, NONE);
        let first_exp = self.expansions.len();
        for &(node, m, arm, _) in &jobs {
            let idx = self.expansions.len() as u32;
            self.expansions.push(Exp { node, macro_id: m, lo: 0, hi: 0, root: NONE, arm });
            self.exp_of.insert(node, idx);
        }
        let mut i = base;
        while i < self.arena.len() {
            let j = starts.partition_point(|&s| s <= self.arena.tok_lo[i]) - 1;
            self.arena.parent[i] = jobs[j].0;
            self.expansions[first_exp + j].root = i as u32;
            if let Some(f) = jobs[j].3 {
                // The array of arguments becomes the `format_args` node.
                if let Some(arr) = (i..self.arena.end(i)).find(|&n| self.arena.kind(n) == k::E_ARRAY) {
                    self.arena.head[arr] = k::E_FORMAT_ARGS as u32;
                    self.arena.payload[arr] = f;
                }
            }
            i += (self.arena.size[i] as usize).max(1);
        }
        self.kill_pass(base, self.arena.len());
        self.scan(base, self.arena.len());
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
        let mut st = BodyStats::default();
        let first_seg = self.arena.len();
        st.bodies = self.parse_leaves(syn, leaves)?;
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

    /// The `FN_BODY` and `CONST_INIT` leaves among the descendants of `node` (what a caller usually wants to expand).
    pub fn body_leaves(&self, node: u32) -> Vec<u32> {
        (node as usize..self.arena.end(node as usize))
            .filter(|&i| matches!(self.arena.kind(i), k::FN_BODY | 91) && self.dead[i] == 0)
            .map(|i| i as u32)
            .collect()
    }
}
