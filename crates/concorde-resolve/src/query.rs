//! Path queries: resolve paths given as segment words in a module scope (and optionally the generics of a def),
//! after `resolve_headers`. This is the API macro-name resolution (`concorde-expand`) and the tests use; the body
//! resolver uses the same kernel for the paths it cannot answer from its own scopes.

use crate::consts::slot;
use crate::rounds::bind_tab;
use crate::tables::Resolved;
use concorde_gpu::MetalContext;

/// One path to resolve.
#[derive(Clone, Debug)]
pub struct Query {
    /// Segment words: symbol ids, or `consts::seg` codes (`crate`, `self`, `super`, leading `::`, `Self`, `$crate`).
    pub segs: Vec<u32>,
    /// Container index of the module the path is written in.
    pub scope: u32,
    /// DefId of the item whose generic parameters (and `Self`) are in scope, or `NONE`.
    pub def: u32,
    /// Namespace of the last segment (`NS_TYPE`, `NS_VALUE`, `NS_MACRO`).
    pub ns: u32,
}

/// Result of a query: `res` (0 if nothing resolved), `rest` unresolved trailing segments, `flags` (`pf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryResult {
    pub res: u32,
    pub rest: u32,
    pub flags: u32,
}

impl Resolved {
    /// Resolves `queries` against the final tables, in one command buffer of its own.
    pub fn query(
        &self,
        ctx: &MetalContext,
        arena: &crate::input::ArenaView,
        queries: &[Query],
    ) -> Result<Vec<QueryResult>, String> {
        if queries.is_empty() {
            return Ok(vec![]);
        }
        let mut segs = Vec::new();
        let mut info = Vec::new();
        for q in queries {
            info.push([segs.len() as u32, q.segs.len() as u32, q.scope, q.def]);
            segs.extend_from_slice(&q.segs);
        }
        let qseg = ctx.upload_slice(&segs)?;
        let qinfo = ctx.upload_slice(&info)?;
        let qns = ctx.upload_slice(&queries.iter().map(|q| q.ns).collect::<Vec<_>>())?;
        let qout = ctx.alloc_buffer::<[u32; 2]>(queries.len())?;
        let n = queries.len() as u32;
        let n_defs = self.n(slot::DEFS) as u32;
        let fuel0 = self.status.as_slice()[crate::consts::st::FUEL];
        let batch = ctx.begin_batch()?;
        batch.bind_pipeline(ctx.pipeline("res_query"));
        bind_tab(&batch, self);
        batch.set_buffer(17, arena.head);
        batch.set_buffer(18, arena.parent);
        batch.set_buffer(19, arena.size);
        batch.set_buffer(20, arena.tok_lo);
        batch.set_buffer(21, arena.payload);
        batch.set_buffer(22, &self.d0);
        batch.set_buffer(23, &self.crates);
        batch.set_buffer(24, &qseg);
        batch.set_buffer(25, &qinfo);
        batch.set_buffer(26, &qout);
        batch.set_buffer(27, &qns);
        batch.set_bytes(28, &self.params);
        batch.set_bytes(29, &n_defs);
        batch.set_bytes(30, &n);
        batch.dispatch_threads(queries.len(), 64);
        batch.commit_and_wait()?;
        let fuel = self.status.as_slice()[crate::consts::st::FUEL] - fuel0;
        if fuel != 0 {
            return Err(format!("resolver queries: {fuel} ran out of loop fuel (consts::fuel)"));
        }
        Ok(qout
            .as_slice()
            .iter()
            .map(|o| QueryResult {
                res: o[0],
                rest: o[1] & crate::consts::pf::REST_MASK,
                flags: o[1] & !crate::consts::pf::REST_MASK,
            })
            .collect())
    }
}
