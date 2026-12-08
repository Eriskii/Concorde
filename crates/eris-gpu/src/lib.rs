//! Metal compute runtime and data-parallel primitives shared by every compiler stage.

mod context;
pub mod scan;

pub use context::{CommandBatch, GpuBuffer, MetalContext};
