//! Macro-name resolution by `concorde-resolve`'s `query`, as a check on the expander's own.
//!
//! The expander resolves a macro path while expanding, before any name table exists (textual `macro_rules!` scope,
//! `#[macro_export]` by crate, `$crate` through hygiene: `Expander::resolve_path`). Once the tables exist, every
//! path-based call (two or more segments, or `$crate::name!`) can be asked of `Resolved::query` in the namespace of
//! macros, from the module the call sits in. `check` does that for every expansion and counts agreements. A call whose
//! macro the query finds somewhere else is a bug of one of the two resolvers.

use crate::inputs::Staged;
use crate::splice::Merged;
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;
use concorde_expand::tok::DOLLAR_CRATE;
use concorde_gpu::MetalContext;
use concorde_lex::sym;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{NS_MACRO, dk, res, seg};
use concorde_resolve::query::Query;
use std::collections::HashMap;

#[derive(Debug, Default, Clone)]
pub struct MacroCheck {
    pub expansions: usize,
    /// Calls with a path of 2+ segments or starting with `$crate`.
    pub path_calls: usize,
    pub agree: usize,
    pub disagree: usize,
    pub unresolved: usize,
    pub samples: Vec<String>,
}

pub fn check(ctx: &MetalContext, ex: &Expander, m: &Merged, st: &Staged, r: &Resolved) -> Result<MacroCheck, String> {
    let defs = r.defs();
    let mod_cidx: HashMap<u32, u32> = defs.iter().filter(|d| d.kind == dk::MOD).map(|d| (d.node, d.cidx)).collect();
    let a = &ex.arena;
    let new_of = m.new_of(a.len());
    let mut out = MacroCheck::default();
    let (mut queries, mut want, mut names) = (vec![], vec![], vec![]);
    for e in &ex.expansions {
        if e.macro_id == NONE || a.kind(e.node as usize) != k::MACRO_CALL {
            continue;
        }
        out.expansions += 1;
        let segs: Vec<usize> = a.children(e.node as usize).filter(|&c| a.kind(c) == k::PATH_SEG).collect();
        let global = a.flags(e.node as usize) & concorde_expand::arena::F_GLOBAL != 0;
        let first = segs.first().map(|&s| a.payload[s]);
        if segs.len() < 2 && first != Some(DOLLAR_CRATE) && !global {
            continue;
        }
        // Scope: the nearest enclosing module that made it into the final arena.
        let mut n = a.parent[e.node as usize];
        let mut scope = NONE;
        while n != NONE {
            let nn = new_of[n as usize];
            if nn != NONE
                && let Some(&c) = mod_cidx.get(&nn)
            {
                scope = c;
                break;
            }
            n = a.parent[n as usize];
        }
        let target = new_of[ex.macros[e.macro_id as usize].def_node as usize];
        if scope == NONE || target == NONE {
            continue;
        }
        let mut words = vec![];
        if global {
            words.push(seg::ROOT);
        }
        for &s in &segs {
            let p = a.payload[s];
            words.push(match p {
                sym::KW_CRATE => seg::CRATE,
                sym::KW_SELF_LOWER => seg::SELF_MOD,
                sym::KW_SUPER => seg::SUPER,
                DOLLAR_CRATE => {
                    let ctx_id = ex.toks.ctx[a.tok_lo[s] as usize];
                    let c = ex.hyg.dollar_crate_macro(ctx_id).map_or(0, |mm| ex.macros[mm as usize].crate_id as u32);
                    seg::DOLLAR | c
                }
                p => p,
            });
        }
        out.path_calls += 1;
        queries.push(Query { segs: words, scope, def: NONE, ns: NS_MACRO });
        want.push(target);
        names.push(ex.sym_text(a.payload[*segs.last().unwrap()]));
    }
    for (i, q) in r.query(ctx, &st.arena(), &queries)?.iter().enumerate() {
        if q.res == 0 || res::class(q.res) != res::DEF || q.rest != 0 {
            out.unresolved += 1;
            if out.samples.len() < 8 {
                out.samples.push(format!("unresolved: {}!", names[i]));
            }
        } else if r.def(res::payload(q.res)).node == want[i] {
            out.agree += 1;
        } else {
            out.disagree += 1;
            if out.samples.len() < 8 {
                out.samples.push(format!("different macro: {}!", names[i]));
            }
        }
    }
    Ok(out)
}
