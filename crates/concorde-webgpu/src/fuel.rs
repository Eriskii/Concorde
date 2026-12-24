//! Bounded-fuel helpers ported from `concorde-gpu/shaders/fuel.metal`.
//!
//! `SOURCE` is the WGSL prelude to concatenate before a kernel module that charges loop steps to a shared pool. The
//! pool uses a fixed binding index [`POOL_BINDING`] so helper functions can access it without pointer-to-storage
//! parameters.

/// WGSL source of the `GpuFuel` helpers.
pub const SOURCE: &str = include_str!("../shaders/fuel.wgsl");

/// Bind group binding index of the shared fuel pool.
pub const POOL_BINDING: u32 = 15;

/// Default run chunk (`GPU_FUEL_CHUNK` in the WGSL module).
pub const CHUNK: u32 = 256;
