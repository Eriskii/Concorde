//! Tests for `concorde_gpu::awake::Awake` (GPU keep-awake lease lifecycle and yielding to real work).

use concorde_gpu::MetalContext;
use concorde_gpu::awake::Awake;

#[test]
fn awake_lease_runs_and_stops_cleanly() {
    let mut ctx = MetalContext::empty().expect("a GPU context");
    let awake = Awake::start(&mut ctx).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(15));
    let leases = awake.finish().unwrap();
    assert!(leases >= 1, "expected at least one keep-awake lease to run");
}

#[test]
fn awake_yields_to_real_batch_and_resumes() {
    let mut ctx = MetalContext::empty().expect("a GPU context");
    concorde_gpu::ops::register(&mut ctx).unwrap();
    let awake = Awake::start(&mut ctx).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(6));
    let buf = ctx.alloc_zeroed::<u32>(4096).unwrap();
    let batch = ctx.begin_batch().unwrap();
    concorde_gpu::ops::encode_fill_u32(&ctx, &batch, &buf, 4096, 42).unwrap();
    batch.commit_and_wait().unwrap();
    assert!(buf.as_slice().iter().all(|&v| v == 42));
    std::thread::sleep(std::time::Duration::from_millis(10));
    let leases = awake.finish().unwrap();
    assert!(leases >= 1, "expected keep-awake leases to run and resume cleanly");
}
