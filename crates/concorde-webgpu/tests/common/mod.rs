#![allow(dead_code)]
//! Shared helpers for the concorde-webgpu integration tests.

use concorde_webgpu::{CommandBatch, Len, WebGpuContext};

pub fn ctx() -> WebGpuContext {
    WebGpuContext::new().expect("WebGPU device")
}

pub fn run(ctx: &WebGpuContext, encode: impl FnOnce(&CommandBatch) -> Result<(), String>) {
    let batch = ctx.begin_batch().unwrap();
    encode(&batch).unwrap();
    batch.commit_and_wait().unwrap();
}

/// xorshift64*: deterministic test data.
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

    pub fn below(&mut self, bound: u32) -> u32 {
        (((self.next_u64() >> 32) * bound as u64) >> 32) as u32
    }
}

pub const BOUNDARY_SIZES: &[usize] =
    &[0, 1, 2, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 8192, 10_000];

pub const RADIX_SIZES: &[usize] = &[0, 1, 2, 31, 32, 33, 255, 256, 257, 1023, 2047, 2048, 2049, 4095, 4096, 4097, 8192];

/// How a test supplies the item count.
#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Host,
    Device { slack: usize },
}

pub const MODES: &[Mode] = &[Mode::Host, Mode::Device { slack: 0 }, Mode::Device { slack: 5000 }];

pub fn capacity(mode: Mode, n: usize) -> usize {
    match mode {
        Mode::Host => n,
        Mode::Device { slack } => n + slack,
    }
}

/// Runs `f` in one batch with the `Len` for `n` in `mode`. Device mode writes the count on the GPU with a fill.
pub fn run_with_len(
    ctx: &WebGpuContext,
    mode: Mode,
    n: usize,
    f: impl FnOnce(&CommandBatch, Len<'_>) -> Result<(), String>,
) {
    let count = ctx.alloc_zeroed::<u32>(1).unwrap();
    let batch = ctx.begin_batch().unwrap();
    let len = match mode {
        Mode::Host => Len::Host(n),
        Mode::Device { slack } => {
            concorde_webgpu::ops::encode_fill_u32(ctx, &batch, &count, 1usize, n as u32).unwrap();
            Len::device(&count, n + slack)
        }
    };
    f(&batch, len).unwrap();
    batch.commit_and_wait().unwrap();
}
