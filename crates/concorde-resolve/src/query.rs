//! Path queries: resolve paths given as segment words in a module scope (and optionally the generics of a def),
//! after `resolve_headers`. This is the API macro-name resolution (`concorde-expand`) and the tests use; the body
//! resolver uses the same kernel for the paths it cannot answer from its own scopes.

use crate::bound::{self, Bound};
use crate::consts::{NS_TYPE, NS_VALUE, QUERY_GENERIC_ARG, cap, pf, pool, slot, st};
use crate::rounds::bind_tab;
use crate::tables::Resolved;
use concorde_gpu::MetalContext;
use concorde_syntax::ast as k;

/// Whether a bare single-segment type path may be reinterpreted as a const generic argument (`List<N>` yes;
/// `List<N<>>`, `List<N()>`, `Fn(N)` no).
#[inline]
pub fn may_be_const(parent_kind: u16, parent_flags: u32, segment_flags: u32) -> bool {
    (parent_kind == k::GENERIC_ARGS || (parent_kind == k::PATH_SEG && parent_flags & k::F_ANGLE != 0))
        && segment_flags & (k::F_ANGLE | k::F_PAREN_ARGS) == 0
}

/// Queries per command buffer: its pool (`consts::pool::QUERY`) holds a fixed number of steps.
const PART: usize = 1 << 16;

/// One path to resolve.
#[derive(Clone, Debug)]
pub struct Query {
    /// Segment words: symbol ids, or `consts::seg` codes (`crate`, `self`, `super`, leading `::`, `Self`, `$crate`).
    pub segs: Vec<u32>,
    /// Container index of the module the path is written in.
    pub scope: u32,
    /// DefId of the item whose generic parameters (and `Self`) are in scope, or `NONE`.
    pub def: u32,
    /// Namespace of the last segment (`NS_TYPE`, `NS_VALUE`, `NS_MACRO`), or `QUERY_GENERIC_ARG` for a bare generic
    /// argument (type namespace first, value namespace fallback on miss).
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
    /// Resolves `queries` against the final tables, in command buffers of their own (at most `PART` queries each,
    /// committed back to back).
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
        let n_defs = self.n(slot::DEFS) as u32;
        let fuel0 = self.status.as_slice()[st::FUEL];
        let mut params = self.params;
        params.pool = st::POOL0 as u32;
        let mut sent = Vec::new();
        for lo in (0..queries.len()).step_by(PART) {
            let n = (queries.len() - lo).min(PART) as u32;
            // The tables' status words with this command buffer's pool (and its count of threads out of fuel).
            let share = (pool::QUERY * n as u64).clamp(pool::MIN, crate::gpu::Gpu::room(cap::QUERY));
            let (stat, p) = self.status_with_pool(ctx, share)?;
            let mut b = Bound::new("queries");
            b.cap(cap::QUERY);
            b.pool(p as u64);
            if let Err(e) = b.check() {
                for (_, _, _, s) in sent {
                    let _ = concorde_gpu::PendingBatch::wait(s);
                }
                return Err(e);
            }
            let batch = ctx.begin_batch()?;
            batch.bind_pipeline(ctx.pipeline("res_query"));
            bind_tab(&batch, self);
            batch.set_buffer(16, &stat);
            batch.set_buffer(17, arena.head);
            batch.set_buffer(18, arena.parent);
            batch.set_buffer(19, arena.size);
            batch.set_buffer(20, arena.tok_lo);
            batch.set_buffer(21, arena.payload);
            batch.set_buffer(22, &self.d0);
            batch.set_buffer(23, &self.crates);
            batch.set_buffer(24, &qseg);
            batch.set_buffer_offset(25, &qinfo, lo * 16);
            batch.set_buffer_offset(26, &qout, lo * 8);
            batch.set_buffer_offset(27, &qns, lo * 4);
            batch.set_bytes(28, &params);
            batch.set_bytes(29, &n_defs);
            batch.set_bytes(30, &n);
            batch.dispatch_threads(n as usize, 64);
            sent.push((b, stat, p, batch.commit()));
        }
        let mut err = None;
        let mut fuel = 0;
        for (b, stat, p, s) in sent {
            if let Err(e) = s.wait() {
                err = err.or(Some(e));
                continue;
            }
            let w = stat.as_slice();
            if let Err(e) = bound::spent(b.name, "status", p, w[st::POOL0]) {
                err = err.or(Some(e));
            }
            fuel += w[st::FUEL] - fuel0;
        }
        if let Some(e) = err {
            return Err(e);
        }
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

    /// Lock-free CPU twin of [`Resolved::query`]: resolves `queries` against the final tables using
    /// `twin::resolve_segs` with zero GPU commits (safe to call concurrently from all worker shards).
    pub fn query_cpu(&self, arena: &crate::input::ArenaView, queries: &[Query]) -> Vec<QueryResult> {
        if queries.is_empty() {
            return vec![];
        }
        let t = crate::twin::Tab::of(self);
        let a = crate::twin::arena(arena, None);
        let n_defs = self.n(slot::DEFS);
        let d0 = &self.d0.as_slice()[..n_defs];
        let crates = self.crates.as_slice();
        let mut out = Vec::with_capacity(queries.len());
        let mut ovf = 0u32;
        let mut meter = crate::twin::Meter::default();
        for q in queries {
            let cnt = q.segs.len().min(16);
            let m = q.scope;
            let cr = t.cinfo[m as usize][3];
            let ed = crates[cr as usize][3] & 3;
            let mut lookup = |ns| {
                crate::twin::resolve_segs(
                    &t,
                    &a,
                    d0,
                    q.def,
                    m,
                    cr,
                    &q.segs[..cnt],
                    cnt as u32,
                    ns,
                    ed,
                    &mut ovf,
                    &mut meter,
                )
            };
            let generic = q.ns == QUERY_GENERIC_ARG;
            let mut p = lookup(if generic { NS_TYPE } else { q.ns });
            if generic && p.flags & pf::UNRESOLVED != 0 {
                p = lookup(NS_VALUE);
            }
            let rest = p.rest.min(crate::consts::pf::REST_MASK);
            out.push(QueryResult { res: p.res, rest, flags: p.flags });
        }
        out
    }
}
