//! How much memory a parse will touch, for [`CpuParser::prefault`](super::CpuParser::prefault).
//!
//! The sizes mirror the allocations of `run.rs` (`Run::new`, the arena and the body table), with the arena and body
//! counts estimated from the token count (core+alloc+std: 0.206 nodes and 0.011 bodies per token). An estimate that
//! is too small only means the missing part is faulted in during the parse, as without prefaulting.

use super::records::BLK;

/// `(bytes to map, bytes to touch)` for every buffer big enough to matter (at least 64 KiB).
pub fn plan(n: usize, n_files: usize, cuts: (u32, u32, u32), threads: usize) -> Vec<(usize, usize)> {
    let est_nodes = n * 23 / 100 + 4096;
    let est_bodies = n * 13 / 1000 + 1024;
    // The pool reserves room for the body passes too (see `records::Records::new`).
    let pool_records = n / 2 + 8192 + n + 2 * BLK as usize;
    let unit_cap = n_files + 2 * (n / cuts.2.max(1) as usize + n / cuts.0.max(1) as usize) + 1024;
    let est_units = n_files + n / 80 + 1024;
    let touched_records = est_nodes + threads * BLK as usize;
    let list = [
        (n, n),
        (4 * n, 4 * n),
        (4 * (n + 1), 4 * (n + 1)),
        (4 * (n + 1), 4 * (n + 1)),
        (pool_records * 20, touched_records * 20),
        (unit_cap * 32, est_units * 32),
        (4 * est_nodes, 4 * est_nodes),
        (4 * est_nodes, 4 * est_nodes),
        (4 * est_nodes, 4 * est_nodes),
        (4 * est_nodes, 4 * est_nodes),
        (4 * est_nodes, 4 * est_nodes),
        (4 * est_nodes, 4 * est_nodes),
        (4 * est_nodes, 4 * est_nodes),
        (4 * est_bodies, 4 * est_bodies),
        (16 * est_bodies, 16 * est_bodies),
    ];
    list.into_iter().filter(|&(bytes, _)| bytes >= 1 << 16).collect()
}
