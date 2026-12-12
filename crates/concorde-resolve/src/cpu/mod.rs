//! A single-threaded Rust version of the whole resolution, written to measure whether the CPU would beat the GPU for
//! this stage (the inputs are small: ~6k imports). It follows the shader code rule for rule so the results can be
//! compared exactly (`tests/cpu_vs_gpu.rs`). It assumes the arena is properly nested (every subtree is
//! `[i, i + size)`, which holds for the parser's output), which lets one pass with a stack replace the parent walks.
//!
//! Not a compiler path: `docs/ARCHITECTURE.md` allows CPU versions only for the boot window and requires them to be
//! byte-identical to the GPU stage; this one is a measurement tool and a test oracle for the kernels.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::collapsible_else_if,
    clippy::type_complexity
)]

mod build;
mod defs;
mod entries;
mod fill;
mod imports;
mod lookup;
mod paths;
mod tables;

use crate::input::ResolveInput;
use std::time::Instant;

pub use tables::Tables;

/// Wall time of each phase, in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct CpuTimes {
    pub scan: f64,
    pub defs: f64,
    pub entries: f64,
    pub sort: f64,
    pub imports: f64,
    pub paths: f64,
    pub total: f64,
}

/// What the CPU version produced.
pub struct CpuResult {
    pub t: Tables,
    pub times: CpuTimes,
    /// `(node, res, flags | rest)` of every header path, in arena order.
    pub paths: Vec<(u32, u32, u32)>,
}

impl CpuResult {
    pub fn n_defs(&self) -> usize {
        self.t.defs.len()
    }
}

/// Runs the resolution on the CPU. `with_paths`: also resolve the header paths.
pub fn resolve_cpu(input: &ResolveInput, with_paths: bool) -> CpuResult {
    let t0 = Instant::now();
    let a = build::Arena::of(input);
    let mut times = CpuTimes::default();
    let t = Instant::now();
    let scan = build::scan(&a, input);
    times.scan = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let mut tab = defs::defs(&a, input, &scan);
    times.defs = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let imports = entries::entries(&a, input, &scan, &mut tab);
    times.entries = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    tab.sort_entries();
    tab.finish_imports(imports);
    times.sort = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    tab.fixpoint();
    times.imports = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let paths = if with_paths { paths::resolve(&a, &tab, &scan.paths) } else { Vec::new() };
    times.paths = t.elapsed().as_secs_f64() * 1e3;
    times.total = t0.elapsed().as_secs_f64() * 1e3;
    CpuResult { t: tab, times, paths }
}
