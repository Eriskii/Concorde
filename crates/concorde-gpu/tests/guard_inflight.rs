//! The guard with batches in flight (`commit_notify`): each batch still counts against the soft GPU-time limit on its
//! own, the completion callback fires, and the in-flight depth is capped at `MAX_IN_FLIGHT`. (The hard-deadline abort
//! is deliberately not exercised, as in `guard.rs`.)

use concorde_gpu::{MAX_IN_FLIGHT, MetalContext, ops};
use std::sync::mpsc::channel;
use std::time::Duration;

#[test]
fn batches_in_flight_still_trip_the_soft_limit() {
    // SAFETY: set before any thread reads it; this test binary has a single test.
    unsafe { std::env::set_var("CONCORDE_GPU_MAX_MS", "0") };
    let mut ctx = MetalContext::empty().unwrap();
    ops::register(&mut ctx).unwrap();
    let buf = ctx.alloc_buffer::<u32>(1 << 20).unwrap();
    let (tx, rx) = channel();
    let mut pending = vec![];
    for k in 0..MAX_IN_FLIGHT {
        let batch = ctx.begin_batch().unwrap();
        ops::encode_fill_u32(&ctx, &batch, &buf, 1usize << 20, k as u32).unwrap();
        let tx = tx.clone();
        pending.push(batch.commit_notify(move || tx.send(k).unwrap()).unwrap());
    }
    // The count is the process's: a batch of another context is one too many as well.
    let mut other = MetalContext::empty().unwrap();
    ops::register(&mut other).unwrap();
    let theirs = other.alloc_buffer::<u32>(16).unwrap();
    let extra = other.begin_batch().unwrap();
    ops::encode_fill_u32(&other, &extra, &theirs, 16, 9).unwrap();
    assert!(extra.commit_notify(|| {}).is_err());
    let extra = ctx.begin_batch().unwrap();
    ops::encode_fill_u32(&ctx, &extra, &buf, 1usize << 20, 9).unwrap();
    let err = extra.commit_notify(|| {}).err().expect("a batch beyond MAX_IN_FLIGHT must be refused");
    assert!(err.contains("MAX_IN_FLIGHT"), "{err}");
    let mut done: Vec<usize> = (0..MAX_IN_FLIGHT).map(|_| rx.recv_timeout(Duration::from_secs(4)).unwrap()).collect();
    done.sort();
    assert_eq!(done, (0..MAX_IN_FLIGHT).collect::<Vec<_>>());
    for p in pending {
        assert!(p.is_complete());
        let err = p.wait().expect_err("a batch with nonzero GPU time must exceed a 0 ms limit");
        assert!(err.contains("CONCORDE_GPU_MAX_MS"), "{err}");
    }
    // Waiting released the depth: a new batch is accepted.
    let again = ctx.begin_batch().unwrap();
    ops::encode_fill_u32(&ctx, &again, &buf, 1usize << 20, 3).unwrap();
    let err = again.commit_notify(|| {}).unwrap().wait().expect_err("over the limit");
    assert!(err.contains("CONCORDE_GPU_MAX_MS"), "{err}");
    assert!(buf.as_slice().iter().all(|&x| x == 3));
}
