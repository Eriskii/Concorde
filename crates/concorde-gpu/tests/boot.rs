#![cfg(target_vendor = "apple")]
//! Boot: the constructor, context adoption, and wrapping page-aligned memory.
//!
//! This test binary invokes `boot_at_start!`, so boot starts before `main`, as in the driver.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use concorde_cpu::PageBuf;
use concorde_gpu::boot;
use concorde_gpu::{GpuBuffer, MetalContext, ops};
use objc2_metal::{MTLDevice, MTLResourceOptions};

concorde_gpu::boot_at_start!(concorde_gpu::all_specs);
// Both forms compile in one crate (the second constructor finds boot already started and does nothing).
concorde_gpu::boot_at_start!();

fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn wait_for(what: &str, mut cond: impl FnMut() -> bool) {
    let t = Instant::now();
    while !cond() {
        assert!(t.elapsed() < Duration::from_secs(5), "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn the_constructor_started_boot_before_main() {
    let _g = serial();
    assert!(boot::is_started());
    let gpu = boot::device().unwrap();
    assert!(gpu.ready_ms() > 0.0 && gpu.device_ms() > 0.0);
    assert!(!gpu.device().name().to_string().is_empty());
    assert!(gpu.device().hasUnifiedMemory());
    // Asking again gives the same device, and `select_device` agrees on which one is best.
    assert!(std::ptr::eq(gpu, boot::device().unwrap()));
    assert_eq!(concorde_gpu::device::select_device().unwrap().name().to_string(), gpu.device().name().to_string());
}

#[test]
fn contexts_come_from_the_boot_device_and_run_kernels() {
    let _g = serial();
    let ctx = common::ctx();
    assert!(ctx.startup().boot);
    assert!(ctx.report().contains("(boot thread)"));
    let out = ctx.alloc_buffer::<u32>(5000).unwrap();
    common::run(&ctx, |b| ops::encode_fill_u32(&ctx, b, &out, out.len(), 7));
    assert!(out.as_slice().iter().all(|&v| v == 7));
    // `boot::context` gives another context on the same device.
    let other = boot::context().unwrap();
    assert_eq!(other.device_name(), ctx.device_name());
}

struct Guard(Arc<AtomicBool>);
impl Drop for Guard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[test]
fn page_aligned_memory_is_wrapped_without_a_copy_and_freed_at_the_end() {
    let _g = serial();
    let ctx = common::ctx();
    let mut mem = PageBuf::<u32>::zeroed(100_000).unwrap();
    mem.as_mut_slice().fill(1);
    let ptr = mem.as_ptr();
    let dropped = Arc::new(AtomicBool::new(false));
    let buf = unsafe { ctx.wrap_pages(ptr, 100_000, (mem, Guard(dropped.clone()))) }.unwrap();
    assert_eq!(buf.len(), 100_000);
    assert_eq!(buf.as_slice().as_ptr(), ptr as *const u32, "wrapped, not copied");
    assert_eq!(buf.as_slice()[99_999], 1);
    common::run(&ctx, |b| ops::encode_fill_u32(&ctx, b, &buf, buf.len(), 9));
    assert!(buf.as_slice().iter().all(|&v| v == 9), "the GPU wrote the CPU's memory in place");
    assert!(!dropped.load(Ordering::SeqCst));
    let view: GpuBuffer<u8> = buf.reinterpret();
    drop(buf);
    assert!(!dropped.load(Ordering::SeqCst), "a view keeps the memory alive");
    drop(view);
    wait_for("the keepalive to drop", || dropped.load(Ordering::SeqCst));
}

#[test]
fn wrap_pages_edge_cases() {
    let _g = serial();
    let ctx = common::ctx();
    let dropped = Arc::new(AtomicBool::new(false));
    let mem = PageBuf::<u8>::zeroed(1 << 20).unwrap();
    let unaligned = unsafe { mem.as_ptr().add(16) };
    let err = unsafe { ctx.wrap_pages(unaligned, 1000, Guard(dropped.clone())) }.err().unwrap();
    assert!(err.contains("not page aligned"), "{err}");
    assert!(dropped.load(Ordering::SeqCst), "the keepalive is dropped on failure too");
    let dropped = Arc::new(AtomicBool::new(false));
    let empty = unsafe { ctx.wrap_pages(mem.as_ptr(), 0, Guard(dropped.clone())) }.unwrap();
    assert!(empty.is_empty());
    assert!(dropped.load(Ordering::SeqCst));
}

#[test]
fn from_metal_buffer_wraps_a_buffer_of_your_own() {
    let _g = serial();
    let ctx = common::ctx();
    let raw = ctx.metal_device().newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared).unwrap();
    let buf = GpuBuffer::<u32>::from_metal_buffer(raw, 700);
    assert_eq!(buf.len(), 700);
    common::run(&ctx, |b| ops::encode_fill_u32(&ctx, b, &buf, buf.len(), 5));
    assert!(buf.as_slice().iter().all(|&v| v == 5));
}

#[test]
#[should_panic(expected = "cannot hold")]
fn from_metal_buffer_rejects_a_buffer_that_is_too_small() {
    let _g = serial();
    let ctx = common::ctx();
    let raw = ctx.metal_device().newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared).unwrap();
    let _ = GpuBuffer::<u32>::from_metal_buffer(raw, 1000);
}

#[test]
fn a_context_made_without_boot_still_works() {
    let _g = serial();
    let device = concorde_gpu::device::select_device().unwrap();
    let queue = objc2_metal::MTLDevice::newCommandQueue(&*device).unwrap();
    let ctx = MetalContext::from_parts(device, queue, Default::default());
    assert!(!ctx.startup().boot);
    let out = ctx.alloc_buffer::<u32>(100).unwrap();
    let mut ctx = ctx;
    concorde_gpu::register_all(&mut ctx).unwrap();
    common::run(&ctx, |b| ops::encode_fill_u32(&ctx, b, &out, out.len(), 4));
    assert!(out.as_slice().iter().all(|&v| v == 4));
}

#[test]
fn gpu_caps_and_early_lock_release_round_trip() {
    let _g = serial();
    let ctx = common::ctx();
    assert!(boot::is_ready());
    let caps = ctx.gpu_caps();
    assert!(!caps.name.is_empty());
    assert!(caps.has_unified_memory);
    assert!(caps.recommended_max_working_set_bytes > 0);
    assert!(caps.max_buffer_bytes > 0);
    assert!(caps.max_threads_per_threadgroup >= 256);

    // Releasing the lock when idle and committing another batch must re-acquire automatically.
    concorde_gpu::release_lock_when_idle();
    let out = ctx.alloc_buffer::<u32>(128).unwrap();
    common::run(&ctx, |b| ops::encode_fill_u32(&ctx, b, &out, out.len(), 42));
    assert!(out.as_slice().iter().all(|&v| v == 42));
    concorde_gpu::release_lock_when_idle();
}

#[test]
fn ensure_cap_reuses_and_grows_geometrically() {
    let _g = serial();
    let ctx = common::ctx();
    let mut slot: Option<GpuBuffer<u32>> = None;

    let buf = concorde_gpu::ensure_cap(&mut slot, &ctx, 10).unwrap();
    assert_eq!(buf.len(), 64);
    let first_ptr = buf.as_slice().as_ptr();

    // Request within existing capacity reuses the exact same MTLBuffer (0 syscalls).
    let buf = concorde_gpu::ensure_cap(&mut slot, &ctx, 64).unwrap();
    assert_eq!(buf.as_slice().as_ptr(), first_ptr);

    // Request above capacity grows at least 1.5x.
    let buf = concorde_gpu::ensure_cap(&mut slot, &ctx, 70).unwrap();
    assert!(buf.len() >= 96, "expected geometric growth >= 96, got {}", buf.len());
    let grown_ptr = buf.as_slice().as_ptr();
    assert_ne!(grown_ptr, first_ptr);

    // Inherent method reuses after truncate without reallocating.
    buf.truncate(16);
    assert_eq!(buf.len(), 16);
    buf.ensure_cap(&ctx, 80).unwrap();
    assert!(buf.len() >= 96);
    assert_eq!(buf.as_slice().as_ptr(), grown_ptr);
}
