#![allow(dead_code)]
//! Shared helpers for the concorde-gpu integration tests: context setup, a deterministic RNG, batch runner.

use concorde_gpu::{CommandBatch, MetalContext};

/// A context with every concorde-gpu library registered.
pub fn ctx() -> MetalContext {
    let mut ctx = MetalContext::empty().expect("Metal device");
    concorde_gpu::register_all(&mut ctx).expect("register libraries");
    ctx
}

/// Runs `encode` on a fresh batch, commits it and waits. Returns the GPU time in ms.
pub fn run(ctx: &MetalContext, encode: impl FnOnce(&CommandBatch) -> Result<(), String>) -> f64 {
    let batch = ctx.begin_batch().unwrap();
    encode(&batch).unwrap();
    batch.commit_and_wait().unwrap()
}

/// xorshift64*: deterministic, good enough for test data.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Uniform-ish value below `bound` (> 0).
    pub fn below(&mut self, bound: u32) -> u32 {
        (((self.next_u64() >> 32) * bound as u64) >> 32) as u32
    }
}

/// Sizes that cross the 256 / 1024 / 4096 block and tile boundaries, plus a few big ones.
pub const BOUNDARY_SIZES: &[usize] =
    &[0, 1, 2, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 8192, 10_000, 1 << 20, (1 << 20) + 7];

/// `BOUNDARY_SIZES` without the million-element ones (debug-build CPU checks are slow).
pub const SMALL_SIZES: &[usize] =
    &[0, 1, 2, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 8192, 10_000];

/// How a test supplies the item count to a primitive.
#[derive(Clone, Copy, Debug)]
pub enum Mode {
    /// `Len::Host(n)`.
    Host,
    /// `Len::Device` with the count written by a `fill` kernel in the same batch and a capacity of `n + slack`.
    Device { slack: usize },
}

pub const MODES: &[Mode] = &[Mode::Host, Mode::Device { slack: 0 }, Mode::Device { slack: 5000 }];

/// Buffers must hold `capacity` elements: `n` for host mode, `n + slack` for device mode.
pub fn capacity(mode: Mode, n: usize) -> usize {
    match mode {
        Mode::Host => n,
        Mode::Device { slack } => n + slack,
    }
}

/// Encodes into one batch, giving `f` the `Len` for `n` in `mode`. For device mode the count is produced on the
/// GPU by an `ops::encode_fill_u32` in the same batch (so no CPU write precedes the dependent kernels).
pub fn run_with_len(
    ctx: &MetalContext,
    mode: Mode,
    n: usize,
    f: impl FnOnce(&CommandBatch, concorde_gpu::Len<'_>) -> Result<(), String>,
) -> f64 {
    let count = ctx.alloc_zeroed::<u32>(1).unwrap();
    let batch = ctx.begin_batch().unwrap();
    let len = match mode {
        Mode::Host => concorde_gpu::Len::Host(n),
        Mode::Device { slack } => {
            concorde_gpu::ops::encode_fill_u32(ctx, &batch, &count, 1usize, n as u32).unwrap();
            concorde_gpu::Len::device(&count, n + slack)
        }
    };
    f(&batch, len).unwrap();
    batch.commit_and_wait().unwrap()
}
