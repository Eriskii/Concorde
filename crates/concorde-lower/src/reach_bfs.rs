//! Level-synchronous parallel dead-function reachability BFS (`gpucc` D0 yoink, `shaders/reach_bfs.metal`).
//!
//! Builds a compressed-sparse-row (`CsrCallGraph`) over checked `TypedBody` direct call / path edges and runs a
//! level-synchronous breadth-first search from program roots (both an Apple Silicon Metal compute kernel and a
//! bit-exact parallel CPU frontier twin) to prune provably unreachable non-exported free/inherent roots BEFORE
//! IR lowering allocates shard ops/blocks.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use concorde_check::typed::TypedBody;
use concorde_gpu::{LibrarySpec, MetalContext, safety};
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::NONE;

use crate::cx::Cx;

const SHADER: &str = include_str!("../shaders/reach_bfs.metal");

pub const SPEC: LibrarySpec<'static> = LibrarySpec {
    label: "concorde-lower/reach_bfs",
    sources: &[("reach_bfs.metal", SHADER)],
    kernels: &["reach_bfs_expand"],
};

/// Sentinel distance for unreachable nodes in BFS output.
pub const UNREACHED: u32 = u32::MAX;

/// Minimum graph node count before dispatching to the Metal GPU (below this, CPU frontier BFS is sub-100µs).
const GPU_MIN_NODES: usize = 4096;
/// Rule-0 maximum BFS levels allowed on GPU before falling back to CPU twin.
const MAX_GPU_LEVELS: u32 = 4096;
/// Rule-0 per-thread edge iteration bound in `shaders/reach_bfs.metal`.
const MAX_DEGREE_ITERS: u32 = 65_536;
const TG_SIZE: usize = 256;

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct BfsParams {
    n_nodes: u32,
    frontier_len: u32,
    next_level: u32,
    max_degree_iters: u32,
}

const _: () = {
    assert!(std::mem::size_of::<BfsParams>() == 16);
    assert!(std::mem::align_of::<BfsParams>() == 16);
};

/// Compressed-Sparse-Row (CSR) directed call/reference graph over `0..n_nodes`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CsrCallGraph {
    pub n_nodes: usize,
    /// Length `n_nodes + 1`: edges of node `u` live in `edges[row_offsets[u]..row_offsets[u + 1]]`.
    pub row_offsets: Vec<u32>,
    /// Flattened destination node IDs (`< n_nodes`).
    pub edges: Vec<u32>,
}

/// Summary statistics from a reachability BFS execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BfsStats {
    pub used_gpu: bool,
    pub levels: u32,
    pub visited: usize,
    pub n_nodes: usize,
    pub n_edges: usize,
}

impl CsrCallGraph {
    /// Builds a CSR graph from `(src, dst)` edge pairs via O(V + E) counting sort (ignores out-of-range endpoints).
    pub fn from_edges(n_nodes: usize, pairs: &[(u32, u32)]) -> Self {
        let mut counts = vec![0u32; n_nodes];
        let mut valid_edges = 0usize;
        for &(u, v) in pairs {
            if (u as usize) < n_nodes && (v as usize) < n_nodes {
                counts[u as usize] += 1;
                valid_edges += 1;
            }
        }
        let mut row_offsets = vec![0u32; n_nodes + 1];
        let mut acc = 0u32;
        for u in 0..n_nodes {
            row_offsets[u] = acc;
            acc = acc.saturating_add(counts[u]);
        }
        row_offsets[n_nodes] = acc;
        let mut cursor = row_offsets[..n_nodes].to_vec();
        let mut edges = vec![0u32; valid_edges];
        for &(u, v) in pairs {
            let (ui, vi) = (u as usize, v as usize);
            if ui < n_nodes && vi < n_nodes {
                let pos = cursor[ui] as usize;
                edges[pos] = v;
                cursor[ui] += 1;
            }
        }
        Self { n_nodes, row_offsets, edges }
    }

    /// Builds a CSR graph directly from per-node adjacency lists `adj[u]`.
    pub fn from_adj(n_nodes: usize, adj: &[Vec<u32>]) -> Self {
        let mut row_offsets = Vec::with_capacity(n_nodes + 1);
        let total: usize = adj.iter().take(n_nodes).map(Vec::len).sum();
        let mut edges = Vec::with_capacity(total);
        for u in 0..n_nodes {
            row_offsets.push(edges.len() as u32);
            if let Some(list) = adj.get(u) {
                for &v in list {
                    if (v as usize) < n_nodes {
                        edges.push(v);
                    }
                }
            }
        }
        row_offsets.push(edges.len() as u32);
        Self { n_nodes, row_offsets, edges }
    }

    /// Extracts all direct def-to-def call/path/closure edges from checked `TypedBody`s into a CSR graph.
    pub fn from_typed_bodies(n_defs: usize, bodies: &[(u32, &TypedBody)]) -> Self {
        if n_defs == 0 || bodies.is_empty() {
            return Self { n_nodes: n_defs, row_offsets: vec![0; n_defs + 1], edges: Vec::new() };
        }
        let extract_one = |tb: &TypedBody, out: &mut Vec<u32>| {
            out.clear();
            for &(callee_def, _) in tb.callee.values() {
                if (callee_def as usize) < n_defs {
                    out.push(callee_def);
                }
            }
            for &r in &tb.body.res {
                if res::class(r) == res::DEF {
                    let d = res::payload(r);
                    if (d as usize) < n_defs {
                        out.push(d);
                    }
                }
            }
            for c in &tb.closures {
                if (c.def as usize) < n_defs {
                    out.push(c.def);
                }
            }
            if out.len() > 1 {
                out.sort_unstable();
                out.dedup();
            }
        };

        let mut per_body: Vec<(u32, Vec<u32>)> = Vec::with_capacity(bodies.len());
        let pool = concorde_cpu::shared_pool();
        if bodies.len() >= 1024 && pool.threads() >= 2 {
            per_body.resize_with(bodies.len(), || (0, Vec::new()));
            struct OutPtr(*mut (u32, Vec<u32>));
            // SAFETY: each worker writes strictly disjoint indices in `0..bodies.len()`.
            unsafe impl Sync for OutPtr {}
            let out = OutPtr(per_body.as_mut_ptr());
            let out_ref = &out;
            pool.for_each_claimed(bodies.len(), 64, |i| {
                let (owner, tb) = bodies[i];
                let mut local = Vec::new();
                extract_one(tb, &mut local);
                // SAFETY: `i` is claimed exclusively by this worker.
                unsafe { *out_ref.0.add(i) = (owner, local) };
            });
        } else {
            for &(owner, tb) in bodies {
                let mut local = Vec::new();
                extract_one(tb, &mut local);
                per_body.push((owner, local));
            }
        }

        let mut counts = vec![0u32; n_defs];
        let mut total_edges = 0usize;
        for (owner, list) in &per_body {
            if (*owner as usize) < n_defs {
                counts[*owner as usize] = counts[*owner as usize].saturating_add(list.len() as u32);
                total_edges += list.len();
            }
        }
        let mut row_offsets = vec![0u32; n_defs + 1];
        let mut acc = 0u32;
        for u in 0..n_defs {
            row_offsets[u] = acc;
            acc = acc.saturating_add(counts[u]);
        }
        row_offsets[n_defs] = acc;
        let mut cursor = row_offsets[..n_defs].to_vec();
        let mut edges = vec![0u32; total_edges];
        for (owner, list) in per_body {
            let ui = owner as usize;
            if ui < n_defs {
                let start = cursor[ui] as usize;
                edges[start..start + list.len()].copy_from_slice(&list);
                cursor[ui] += list.len() as u32;
            }
        }
        Self { n_nodes: n_defs, row_offsets, edges }
    }

    #[inline]
    pub fn neighbors(&self, u: u32) -> &[u32] {
        let ui = u as usize;
        let lo = self.row_offsets[ui] as usize;
        let hi = self.row_offsets[ui + 1] as usize;
        &self.edges[lo..hi]
    }
}

/// Reference sequential BFS returning per-node shortest distance from `seeds` (`UNREACHED` = unreachable).
pub fn bfs_seq(graph: &CsrCallGraph, seeds: &[u32]) -> Vec<u32> {
    let n = graph.n_nodes;
    let mut dist = vec![UNREACHED; n];
    let mut queue = Vec::with_capacity(seeds.len().min(n));
    for &s in seeds {
        let si = s as usize;
        if si < n && dist[si] == UNREACHED {
            dist[si] = 0;
            queue.push(s);
        }
    }
    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        let next_d = dist[u as usize] + 1;
        for &v in graph.neighbors(u) {
            let vi = v as usize;
            if vi < n && dist[vi] == UNREACHED {
                dist[vi] = next_d;
                queue.push(v);
            }
        }
    }
    dist
}

/// Level-synchronous parallel CPU frontier BFS over `concorde_cpu::shared_pool()`, bit-exact with [`bfs_seq`].
pub fn bfs_parallel_cpu(graph: &CsrCallGraph, seeds: &[u32]) -> (Vec<u32>, BfsStats) {
    let n = graph.n_nodes;
    let mut dist = vec![UNREACHED; n];
    let visited: Vec<AtomicU8> = (0..n).map(|_| AtomicU8::new(0)).collect();
    let mut cur_frontier = Vec::with_capacity(seeds.len().min(n));
    for &s in seeds {
        let si = s as usize;
        if si < n && visited[si].swap(1, Ordering::Relaxed) == 0 {
            dist[si] = 0;
            cur_frontier.push(s);
        }
    }
    let mut total_visited = cur_frontier.len();
    let mut level = 0u32;
    let mut next_frontier = Vec::new();
    let pool = concorde_cpu::shared_pool();

    while !cur_frontier.is_empty() {
        level += 1;
        next_frontier.clear();
        if cur_frontier.len() >= 1024 && pool.threads() >= 2 {
            const CHUNK: usize = 256;
            let n_chunks = cur_frontier.len().div_ceil(CHUNK);
            let mut chunk_next: Vec<Vec<u32>> = (0..n_chunks).map(|_| Vec::new()).collect();
            struct ParCtx<'a> {
                graph: &'a CsrCallGraph,
                cur: &'a [u32],
                visited: &'a [AtomicU8],
                out: *mut Vec<u32>,
            }
            // SAFETY: workers read immutable `graph`/`cur`, update `visited` atomically, and own disjoint `out[ci]`.
            unsafe impl Sync for ParCtx<'_> {}
            let pctx = ParCtx { graph, cur: &cur_frontier, visited: &visited, out: chunk_next.as_mut_ptr() };
            let pctx_ref = &pctx;
            pool.for_each_claimed(n_chunks, 1, |ci| {
                let lo = ci * CHUNK;
                let hi = (lo + CHUNK).min(pctx_ref.cur.len());
                let mut local = Vec::new();
                for &u in &pctx_ref.cur[lo..hi] {
                    for &v in pctx_ref.graph.neighbors(u) {
                        let vi = v as usize;
                        if vi < pctx_ref.visited.len()
                            && pctx_ref.visited[vi].load(Ordering::Relaxed) == 0
                            && pctx_ref.visited[vi].swap(1, Ordering::Relaxed) == 0
                        {
                            local.push(v);
                        }
                    }
                }
                // SAFETY: `ci` is exclusively claimed by this worker.
                unsafe { *pctx_ref.out.add(ci) = local };
            });
            for batch in chunk_next {
                for v in batch {
                    dist[v as usize] = level;
                    next_frontier.push(v);
                }
            }
        } else {
            for &u in &cur_frontier {
                for &v in graph.neighbors(u) {
                    let vi = v as usize;
                    if vi < n
                        && visited[vi].load(Ordering::Relaxed) == 0
                        && visited[vi].swap(1, Ordering::Relaxed) == 0
                    {
                        dist[vi] = level;
                        next_frontier.push(v);
                    }
                }
            }
        }
        total_visited += next_frontier.len();
        std::mem::swap(&mut cur_frontier, &mut next_frontier);
    }

    let stats = BfsStats {
        used_gpu: false,
        levels: level,
        visited: total_visited,
        n_nodes: n,
        n_edges: graph.edges.len(),
    };
    (dist, stats)
}

thread_local! {
    /// Lazily-registered local Metal context fallback when caller passes a `MetalContext` without `SPEC` prewarmed.
    static LOCAL_BFS_CTX: RefCell<Option<MetalContext>> = const { RefCell::new(None) };
}

fn with_registered_ctx<R>(
    ctx: &MetalContext,
    f: impl FnOnce(&MetalContext) -> Result<R, String>,
) -> Result<R, String> {
    if ctx.has_library(SPEC.label) {
        return f(ctx);
    }
    LOCAL_BFS_CTX.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let mut local = MetalContext::empty()?;
            local.declare_libraries(&[SPEC])?;
            *slot = Some(local);
        }
        f(slot.as_ref().unwrap())
    })
}

/// Level-synchronous Metal GPU CSR BFS (`shaders/reach_bfs.metal`), bit-exact with [`bfs_seq`].
pub fn bfs_gpu(ctx: &MetalContext, graph: &CsrCallGraph, seeds: &[u32]) -> Result<(Vec<u32>, BfsStats), String> {
    let n = graph.n_nodes;
    if n == 0 || seeds.is_empty() {
        let stats = BfsStats { used_gpu: true, levels: 0, visited: 0, n_nodes: n, n_edges: graph.edges.len() };
        return Ok((vec![UNREACHED; n], stats));
    }

    // Rule-0 budget guard before committing GPU work.
    let worst_ms = safety::buffer_ms(&[MAX_DEGREE_ITERS as u64], graph.edges.len().max(1) as u64, 0, safety::STEP_NS);
    safety::check_budget("concorde-lower/reach_bfs", worst_ms)?;

    let mut visited_init = vec![0u32; n];
    let mut dist_init = vec![UNREACHED; n];
    let mut seed_frontier = Vec::with_capacity(seeds.len().min(n));
    for &s in seeds {
        let si = s as usize;
        if si < n && visited_init[si] == 0 {
            visited_init[si] = 1;
            dist_init[si] = 0;
            seed_frontier.push(s);
        }
    }
    if seed_frontier.is_empty() {
        let stats = BfsStats { used_gpu: true, levels: 0, visited: 0, n_nodes: n, n_edges: graph.edges.len() };
        return Ok((dist_init, stats));
    }

    with_registered_ctx(ctx, |gpu| {
        let row_buf = gpu.upload_slice(&graph.row_offsets)?;
        let edge_src = if graph.edges.is_empty() { &[0u32][..] } else { graph.edges.as_slice() };
        let edge_buf = gpu.upload_slice(edge_src)?;
        let visited_buf = gpu.upload_slice(&visited_init)?;
        let dist_buf = gpu.upload_slice(&dist_init)?;
        let mut front_a = gpu.alloc_zeroed::<u32>(n)?;
        let mut front_b = gpu.alloc_zeroed::<u32>(n)?;
        front_a.as_mut_slice()[..seed_frontier.len()].copy_from_slice(&seed_frontier);
        let mut counters = gpu.alloc_zeroed::<u32>(4)?;

        let pso = gpu.pipeline("reach_bfs_expand");
        let mut cur_len = seed_frontier.len();
        let mut total_visited = cur_len;
        let mut level = 0u32;

        while cur_len > 0 {
            level += 1;
            if level > MAX_GPU_LEVELS {
                return Err("reach_bfs GPU exceeded MAX_GPU_LEVELS".into());
            }
            {
                let c = counters.as_mut_slice();
                c[0] = 0;
                c[1] = 0;
            }
            let params = BfsParams {
                n_nodes: n as u32,
                frontier_len: cur_len as u32,
                next_level: level,
                max_degree_iters: MAX_DEGREE_ITERS,
            };
            let batch = gpu.begin_batch()?;
            batch.bind_pipeline(pso);
            batch.set_buffer(0, &row_buf);
            batch.set_buffer(1, &edge_buf);
            batch.set_buffer(2, &front_a);
            batch.set_buffer(3, &front_b);
            batch.set_buffer(4, &visited_buf);
            batch.set_buffer(5, &dist_buf);
            batch.set_buffer(6, &counters);
            batch.set_bytes(7, &params);
            batch.dispatch_threads(cur_len, TG_SIZE);
            batch.commit().wait()?;

            let c = counters.as_slice();
            if c[1] != 0 {
                return Err("reach_bfs GPU degree/frontier overflow".into());
            }
            let next_len = c[0] as usize;
            if next_len > n {
                return Err("reach_bfs GPU frontier count out of range".into());
            }
            total_visited += next_len;
            cur_len = next_len;
            std::mem::swap(&mut front_a, &mut front_b);
        }

        let dist = dist_buf.as_slice().to_vec();
        let stats = BfsStats {
            used_gpu: true,
            levels: level,
            visited: total_visited,
            n_nodes: n,
            n_edges: graph.edges.len(),
        };
        Ok((dist, stats))
    })
}

/// Runs [`bfs_gpu`] when a live Metal GPU is available and the graph is large enough (unless `CONCORDE_REACH_BFS=cpu`),
/// automatically falling back to the bit-exact [`bfs_parallel_cpu`] twin.
pub fn bfs_auto(ctx: Option<&MetalContext>, graph: &CsrCallGraph, seeds: &[u32]) -> (Vec<u32>, BfsStats) {
    let force_cpu = std::env::var("CONCORDE_REACH_BFS").as_deref() == Ok("cpu");
    let force_gpu = std::env::var("CONCORDE_REACH_BFS").as_deref() == Ok("gpu");
    if !force_cpu
        && concorde_cpu::Capabilities::global().has_gpu()
        && let Some(gpu) = ctx
        && (force_gpu || graph.n_nodes >= GPU_MIN_NODES)
        && let Ok(res) = bfs_gpu(gpu, graph, seeds)
    {
        return res;
    }
    bfs_parallel_cpu(graph, seeds)
}

/// Returns whether a candidate non-generic root `d` is provably safe to prune when unreachable by direct call/path
/// edges: only non-exported free `dk::FN` or inherent-impl `dk::ASSOC_FN` (never trait impls, `#[no_mangle]`,
/// `#[export_name]`, `#[used]`, `#[link_section]`, `#[lang]`, or generic items).
fn is_prunable_candidate(cx: &Cx<'_>, d: u32, exported_defs: &concorde_cpu::FxSet<u32>) -> bool {
    let w = cx.w;
    let di = d as usize;
    if di >= w.defs.len() || w.gen_total.get(di).copied().unwrap_or(1) != 0 || exported_defs.contains(&d) {
        return false;
    }
    let kd = w.kind(d);
    if kd == dk::ASSOC_FN {
        let parent = w.parent(d);
        if parent == NONE || w.kind(parent) != dk::IMPL {
            return false;
        }
        // Any trait impl method can be dispatched dynamically via trait/vtable/Drop resolution; never prune it.
        if w.impl_trait.get(parent as usize).copied().unwrap_or(NONE) != NONE {
            return false;
        }
    } else if kd != dk::FN {
        return false;
    }
    if cx.has_attr(d, "no_mangle")
        || cx.has_attr(d, "export_name")
        || cx.has_attr(d, "used")
        || cx.has_attr(d, "link_section")
        || cx.has_attr(d, "lang")
        || cx.has_attr(d, "rustc_std_internal_symbol")
    {
        return false;
    }
    true
}

/// Pre-lowering dead-function reachability pruning over `roots`: builds a CSR call graph over all checked bodies,
/// runs level-synchronous GPU/CPU BFS from conservative program seeds (entry, panic handler, exports, statics/consts,
/// generics, trait impls, and any unchecked defs), and drops provably unreachable free/inherent candidates before
/// `shards::run` allocates ops/blocks.
pub(crate) fn prune_unreachable_roots(
    cx: &Cx<'_>,
    ctx: Option<&MetalContext>,
    roots: Vec<u32>,
    mandatory_roots: &[u32],
    exported_defs: &concorde_cpu::FxSet<u32>,
) -> Vec<u32> {
    if roots.len() < 64 {
        return roots;
    }
    let t0 = Instant::now();
    let n_defs = cx.w.defs.len();
    let mut bodies: Vec<(u32, &TypedBody)> = Vec::with_capacity(cx.sess.typed.len() + cx.sess.sig_consts.len());
    for (&def, tb) in cx.sess.typed.iter() {
        bodies.push((def, tb.as_ref()));
    }
    for (&(owner, _), tb) in cx.sess.sig_consts.iter() {
        bodies.push((owner, tb.as_ref()));
    }
    let graph = CsrCallGraph::from_typed_bodies(n_defs, &bodies);

    // Conservative seed set: every mandatory root + every non-prunable def (trait impls, generics, statics, consts,
    // exports, lang items) + any def that has a body not present in `sess.typed` so we never miss an indirect edge.
    let mut seeds = Vec::with_capacity(mandatory_roots.len() + n_defs / 4);
    seeds.extend_from_slice(mandatory_roots);
    for d in 0..(n_defs as u32) {
        if !is_prunable_candidate(cx, d, exported_defs) || !cx.sess.typed.contains_key(&d) {
            seeds.push(d);
        }
    }

    let (dist, stats) = bfs_auto(ctx, &graph, &seeds);
    let before = roots.len();
    let kept: Vec<u32> = roots
        .into_iter()
        .filter(|&d| {
            !is_prunable_candidate(cx, d, exported_defs)
                || dist.get(d as usize).copied().unwrap_or(0) != UNREACHED
        })
        .collect();
    let pruned = before - kept.len();
    if std::env::var_os("CONCORDE_GPU_CG_STATS").is_some()
        || std::env::var_os("CONCORDE_REACH_BFS_STATS").is_some()
    {
        eprintln!(
            "[reach_bfs] mode={} roots={} pruned={} kept={} nodes={} edges={} levels={} time={:.2}ms",
            if stats.used_gpu { "gpu" } else { "cpu" },
            before,
            pruned,
            kept.len(),
            stats.n_nodes,
            stats.n_edges,
            stats.levels,
            t0.elapsed().as_secs_f64() * 1e3,
        );
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_call_graph(n_nodes: usize, seed_state: u64) -> (CsrCallGraph, Vec<u32>) {
        let mut x = seed_state;
        let mut next_u32 = || -> u32 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x as u32) ^ ((x >> 32) as u32)
        };
        let mut pairs = Vec::with_capacity(n_nodes * 4);
        // Component 0 (reachable): 60% of nodes with diamonds, cycles, and high-fanout hubs.
        let reach_cap = (n_nodes * 3) / 5;
        for u in 0..reach_cap {
            if u + 1 < reach_cap {
                pairs.push((u as u32, (u + 1) as u32));
            }
            if u + 7 < reach_cap {
                pairs.push((u as u32, (u + 7) as u32));
            }
            // Backedge cycle + random cross-edge within component 0.
            if u >= 11 && u % 13 == 0 {
                pairs.push((u as u32, (u - 11) as u32));
            }
            let target = (next_u32() as usize) % reach_cap;
            pairs.push((u as u32, target as u32));
        }
        // Component 1 (dead / unreachable island): 40% of nodes with internal cycles.
        for u in reach_cap..n_nodes {
            let span = n_nodes - reach_cap;
            let next = reach_cap + ((u - reach_cap + 1) % span);
            pairs.push((u as u32, next as u32));
            let jump = reach_cap + ((next_u32() as usize) % span);
            pairs.push((u as u32, jump as u32));
        }
        let seeds = vec![0, 5, 17, 0]; // Intentional duplicate seed to test deduplication.
        (CsrCallGraph::from_edges(n_nodes, &pairs), seeds)
    }

    #[test]
    fn wave136_reach_bfs_cpu_parallel_matches_sequential_bit_exact() {
        for &(n, rng) in &[(64usize, 0x1234_5678u64), (4096, 0xDEAD_BEEF), (12_000, 0xCAFE_BABE)] {
            let (graph, seeds) = synthetic_call_graph(n, rng);
            let seq = bfs_seq(&graph, &seeds);
            let (par, stats) = bfs_parallel_cpu(&graph, &seeds);
            assert_eq!(par, seq, "parallel CPU BFS diverged from sequential BFS for n={n}");
            assert_eq!(stats.n_nodes, n);
            assert_eq!(stats.visited, seq.iter().filter(|&&d| d != UNREACHED).count());
            // Verify unreachable island stayed `UNREACHED`.
            let reach_cap = (n * 3) / 5;
            assert!(par[..reach_cap].iter().all(|&d| d != UNREACHED));
            assert!(par[reach_cap..].iter().all(|&d| d == UNREACHED));
        }
    }

    #[test]
    fn wave136_reach_bfs_gpu_matches_cpu_and_sequential_bit_exact() {
        let (graph, seeds) = synthetic_call_graph(6000, 0x5150_CAFE_u64);
        let seq = bfs_seq(&graph, &seeds);
        let (par, _) = bfs_parallel_cpu(&graph, &seeds);
        assert_eq!(par, seq);
        if !concorde_cpu::Capabilities::global().has_gpu() {
            return;
        }
        let Ok(mut ctx) = MetalContext::empty() else {
            return;
        };
        ctx.declare_libraries(&[SPEC]).expect("compile reach_bfs.metal");
        let (gpu_dist, gpu_stats) = bfs_gpu(&ctx, &graph, &seeds).expect("run reach_bfs_expand on Metal GPU");
        assert!(gpu_stats.used_gpu);
        assert_eq!(gpu_dist, seq, "Metal GPU BFS diverged from sequential reference BFS");
        assert_eq!(gpu_stats.visited, seq.iter().filter(|&&d| d != UNREACHED).count());
    }

    #[test]
    fn wave136_reach_bfs_handles_empty_disconnected_and_oob_edges() {
        let empty = CsrCallGraph::from_edges(0, &[]);
        assert!(bfs_seq(&empty, &[0]).is_empty());
        assert!(bfs_parallel_cpu(&empty, &[0]).0.is_empty());

        let g = CsrCallGraph::from_edges(5, &[(0, 2), (2, 4), (0, 99), (99, 1), (3, 1)]);
        let seq = bfs_seq(&g, &[0, 42]);
        let (par, stats) = bfs_parallel_cpu(&g, &[0, 42]);
        assert_eq!(seq, vec![0, UNREACHED, 1, UNREACHED, 2]);
        assert_eq!(par, seq);
        assert_eq!(stats.visited, 3);
    }

    #[test]
    fn wave136_reach_bfs_from_typed_bodies_extracts_callees_paths_and_closures() {
        use concorde_check::ast::Body;
        use concorde_check::typed::ClosT;

        let mut tb_main = TypedBody::default();
        tb_main.def = 0;
        tb_main.callee.insert(1, (1, Vec::new()));
        tb_main.body.res = vec![res::def(2)];
        tb_main.closures.push(ClosT {
            def: 3,
            node: 0,
            kind: 0,
            caps: Vec::new(),
            ty: 0,
            params: Vec::new(),
            ret: 0,
        });

        let mut tb_helper = TypedBody::default();
        tb_helper.def = 1;
        tb_helper.callee.insert(0, (4, Vec::new()));

        let mut tb_dead = TypedBody::default();
        tb_dead.def = 5;
        tb_dead.body = Body::default();
        tb_dead.callee.insert(0, (6, Vec::new()));

        let bodies = vec![(0, &tb_main), (1, &tb_helper), (5, &tb_dead)];
        let g = CsrCallGraph::from_typed_bodies(8, &bodies);
        let seq = bfs_seq(&g, &[0]);
        let (par, _) = bfs_parallel_cpu(&g, &[0]);
        assert_eq!(par, seq);
        // 0 -> {1, 2, 3} at dist 1; 1 -> 4 at dist 2; dead helpers {5, 6, 7} remain UNREACHED.
        assert_eq!(seq, vec![0, 1, 1, 1, 2, UNREACHED, UNREACHED, UNREACHED]);
    }
}
