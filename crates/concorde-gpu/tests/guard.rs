//! The soft GPU-time limit turns long batches into errors. (The hard-deadline abort is deliberately not exercised:
//! testing it would need a runaway kernel, which is exactly what took the machine down once.)

use concorde_gpu::{MetalContext, ops};

#[test]
fn batch_over_the_soft_limit_is_an_error() {
    // SAFETY: set before any thread reads it; this test binary has a single test.
    unsafe { std::env::set_var("CONCORDE_GPU_MAX_MS", "0") };
    let mut ctx = MetalContext::empty().unwrap();
    ops::register(&mut ctx).unwrap();
    let buf = ctx.alloc_buffer::<u32>(1 << 20).unwrap();
    let batch = ctx.begin_batch().unwrap();
    ops::encode_fill_u32(&ctx, &batch, &buf, 1usize << 20, 7).unwrap();
    let err = batch.commit_and_wait().expect_err("a batch with nonzero GPU time must exceed a 0 ms limit");
    assert!(err.contains("CONCORDE_GPU_MAX_MS"), "{err}");
}
