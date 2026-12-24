mod common;

use common::*;

#[test]
fn fuel_matches_metal_semantics() {
    let ctx = ctx();

    // Runs out at cap: takes exactly `cap` steps and drains the pool.
    let out = ctx.alloc_zeroed::<u32>(5).unwrap();
    let pool = ctx.upload_slice(&[100u32]).unwrap();
    let params = ctx.upload_slice(&[4u32, 0, 256, 8]).unwrap();
    let batch = ctx.begin_batch().unwrap();
    batch.bind_pipeline(ctx.pipeline("fuel_test").unwrap());
    batch.set_buffer(0, &out);
    batch.set_buffer(1, &params);
    batch.set_buffer(15, &pool);
    batch.dispatch_threadgroups(1, 1).unwrap();
    batch.commit_and_wait().unwrap();
    let got = out.read(&ctx).unwrap();
    assert_eq!(got[0], 4, "took cap steps");
    assert_eq!(got[4], 0, "pool drained");
    assert_eq!(pool.read(&ctx).unwrap()[0], 0, "pool word drained");

    // Free steps do not touch the pool.
    let out = ctx.alloc_zeroed::<u32>(5).unwrap();
    let pool = ctx.upload_slice(&[100u32]).unwrap();
    let params = ctx.upload_slice(&[10u32, 4, 256, 3]).unwrap();
    let batch = ctx.begin_batch().unwrap();
    batch.bind_pipeline(ctx.pipeline("fuel_test").unwrap());
    batch.set_buffer(0, &out);
    batch.set_buffer(1, &params);
    batch.set_buffer(15, &pool);
    batch.dispatch_threadgroups(1, 1).unwrap();
    batch.commit_and_wait().unwrap();
    let got = out.read(&ctx).unwrap();
    assert_eq!(got[0], 3);
    assert_eq!(got[4], 1, "pool still alive");
    assert_eq!(pool.read(&ctx).unwrap()[0], 100);

    // Pool smaller than requested prepaid run: fails when the atomic fetch_sub would underflow.
    let out = ctx.alloc_zeroed::<u32>(5).unwrap();
    let pool = ctx.upload_slice(&[2u32]).unwrap();
    let params = ctx.upload_slice(&[10u32, 0, 256, 10]).unwrap();
    let batch = ctx.begin_batch().unwrap();
    batch.bind_pipeline(ctx.pipeline("fuel_test").unwrap());
    batch.set_buffer(0, &out);
    batch.set_buffer(1, &params);
    batch.set_buffer(15, &pool);
    batch.dispatch_threadgroups(1, 1).unwrap();
    batch.commit_and_wait().unwrap();
    let got = out.read(&ctx).unwrap();
    assert_eq!(got[0], 1, "one step prepaid before underflow");
    assert_eq!(got[4], 0);
    assert_eq!(pool.read(&ctx).unwrap()[0], 0);
}

#[test]
fn fuel_module_compiles_with_test_kernel() {
    let ctx = ctx();
    ctx.pipeline("fuel_test").expect("fuel_test compiles");
    assert_eq!(concorde_webgpu::fuel::CHUNK, 256);
    assert_eq!(concorde_webgpu::fuel::POOL_BINDING, 15);
    assert!(concorde_webgpu::fuel::SOURCE.contains("fuel_take"));
}
