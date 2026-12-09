//! Boot: the constructor, context adoption, wrapping page-aligned memory, and the clock pump.
//!
//! This test binary invokes `boot_at_start!`, so boot starts before `main`, as in the driver. The tests share the
//! process-wide pump (and a committed batch stops it), so they run one at a time.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use concorde_cpu::PageBuf;
use concorde_gpu::boot::{self, PumpConfig};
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
fn the_pump_runs_until_stopped_and_never_commits_after() {
    let _g = serial();
    boot::pump_start();
    wait_for("the first pump command buffer", || boot::pump_stats().command_buffers >= 3);
    let stats = boot::pump_stop();
    assert!(stats.command_buffers >= 3 && stats.first_commit_ms > 0.0 && stats.ran_ms >= stats.first_commit_ms);
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(boot::pump_stats().command_buffers, stats.command_buffers, "committed after pump_stop returned");
    assert_eq!(boot::pump_stop().command_buffers, stats.command_buffers, "stopping twice is harmless");
}

#[test]
fn real_work_stops_the_pump_and_the_pump_can_restart() {
    let _g = serial();
    let ctx = common::ctx();
    let out = ctx.alloc_buffer::<u32>(1000).unwrap();
    for round in 0..3 {
        boot::pump_start();
        wait_for("pump commits", || boot::pump_stats().command_buffers >= 2);
        // Committing a batch is the hand-over: the pump stops by itself.
        common::run(&ctx, |b| ops::encode_fill_u32(&ctx, b, &out, out.len(), round));
        let n = boot::pump_stats().command_buffers;
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(boot::pump_stats().command_buffers, n, "round {round}: the pump kept committing");
        assert!(out.as_slice().iter().all(|&v| v == round));
    }
}

#[test]
fn the_pump_ends_itself_after_max_ms() {
    let _g = serial();
    boot::pump_start_with(PumpConfig { max_ms: 30, ..PumpConfig::default() });
    wait_for("the pump to start", || boot::pump_stats().command_buffers > 0);
    std::thread::sleep(Duration::from_millis(100));
    let a = boot::pump_stats().command_buffers;
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(boot::pump_stats().command_buffers, a);
    assert!(boot::pump_stats().ran_ms < 200.0);
    // A new run after the deadline works.
    boot::pump_start();
    wait_for("the second run", || boot::pump_stats().command_buffers > 0);
    boot::pump_stop();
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
