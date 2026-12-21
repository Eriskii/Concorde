#![forbid(unsafe_code)]
//! WebGPU compute runtime (WGSL) for Concorde.
//!
//! This crate is the initial WebGPU port of `concorde-gpu`'s Metal runtime and its primitive shader library. It
//! exposes the same primitive API shape (buffers, `Len`, `CommandBatch`, scan, reduce, compact, radix sort) backed
//! by `wgpu` and WGSL shaders in `shaders/`.
//!
//! Ported from `concorde-gpu`:
//! - runtime: context, pipelines, batches, buffers, GPU-resident `Len`, dispatch chain planner
//! - shaders: `ops.metal`, `compact.metal`, `scan_u32.metal`, `reduce_u32.metal`, `radix.metal`, `fuel.metal`
//!
//! WebGPU differences are documented on [`WebGpuContext`], [`crate::len`], and in the WGSL files.

mod buffer;
pub mod compact;
mod context;
pub mod fuel;
pub mod len;
pub mod ops;
pub mod radix;
pub mod reduce;
pub mod scan;
mod shaders;

pub use buffer::GpuBuffer;
pub use context::{CommandBatch, PendingBatch, PipelineEntry, ReadbackHandle, WebGpuContext};
pub use len::Len;
