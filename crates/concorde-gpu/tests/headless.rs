//! Headless & paravirtualized macOS VM auto-fallback tests (no `boot_at_start!`).
//!
//! Verifies that:
//! 1. `MetalContext::host_only()` performs all buffer/file/wrap operations over 16-KiB page-aligned host memory with
//!    zero Metal API calls, returns a clear diagnostic from `begin_batch()`, and turns `Awake::start()` into a no-op.
//! 2. Under `CONCORDE_SIMULATE_HEADLESS_VM=1`, `MetalContext::empty()` automatically disables `Units::METAL_GPU` and
//!    falls back to a working host-only context when unpinned, while returning an error when `--units gpu` is pinned.
//! 3. Paravirtual device detection (`is_paravirtual_name_or_memory`) identifies `Apple Paravirtual device` and
//!    non-unified GPUs while leaving physical Apple Silicon GPUs untouched.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use concorde_cpu::{Capabilities, PageBuf, Units};
use concorde_gpu::awake::Awake;
use concorde_gpu::device::is_paravirtual_name_or_memory;
use concorde_gpu::{GpuBuffer, MetalContext, ensure_cap};

fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct DropFlag(Arc<AtomicBool>);
impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn verify_host_buffer_ops(ctx: &mut MetalContext) {
    assert!(!ctx.has_device());
    assert!(!ctx.has_unified_memory());
    assert!(ctx.device_name().contains("host-only"));
    let caps = ctx.gpu_caps();
    assert!(!caps.has_unified_memory);
    assert_eq!(caps.max_threads_per_threadgroup, 0);
    assert!(caps.recommended_max_working_set_bytes > 0);

    // Library declaration & prewarm are instant no-ops without Metal.
    concorde_gpu::register_all(ctx).unwrap();
    ctx.prewarm(&["ops_fill_u32"]).unwrap();
    ctx.prewarm_all().unwrap();

    // `Awake::start` is a zero-cost no-op without Metal.
    let awake = Awake::start(ctx).unwrap();
    assert_eq!(awake.finish().unwrap(), 0);

    // `alloc_zeroed` / `alloc_buffer` / `as_mut_slice` / `reinterpret` / `ensure_cap`.
    let mut buf = ctx.alloc_zeroed::<u32>(1024).unwrap();
    assert_eq!(buf.len(), 1024);
    assert!(buf.capacity_bytes() >= 4096);
    assert_eq!((buf.as_ptr() as usize) % 4096, 0, "host buffer must be page-aligned");
    assert!(buf.as_slice().iter().all(|&v| v == 0));
    for (i, slot) in buf.as_mut_slice().iter_mut().enumerate() {
        *slot = (i as u32).wrapping_mul(3).wrapping_add(7);
    }
    let bytes: GpuBuffer<u8> = buf.reinterpret();
    assert_eq!(bytes.len(), 4096);
    assert_eq!(bytes.as_slice()[0], 7);
    drop(bytes);

    let mut slot: Option<GpuBuffer<u32>> = None;
    let grown = ensure_cap(&mut slot, ctx, 50).unwrap();
    assert!(grown.len() >= 50);
    let old_ptr = grown.as_ptr();
    grown.ensure_cap(ctx, 64).unwrap();
    assert_eq!(grown.as_ptr(), old_ptr, "reused existing host buffer within capacity");
    grown.ensure_cap(ctx, 20_000).unwrap();
    assert!(grown.len() >= 20_000);

    // `upload_slice` (non-empty and empty).
    let up = ctx.upload_slice(&[10u32, 20, 30, 40]).unwrap();
    assert_eq!(up.as_slice(), &[10, 20, 30, 40]);
    let up_empty = ctx.upload_slice::<u32>(&[]).unwrap();
    assert!(up_empty.is_empty());

    // `wrap_pages` + keepalive drop + unaligned rejection + zero-length.
    let mut pages = PageBuf::<u32>::zeroed(4096).unwrap();
    pages.as_mut_slice().fill(0xCAFE_BABE);
    let ptr = pages.as_ptr();
    let dropped = Arc::new(AtomicBool::new(false));
    let wrapped = unsafe { ctx.wrap_pages(ptr, 4096, (pages, DropFlag(dropped.clone()))) }.unwrap();
    assert_eq!(wrapped.as_ptr(), ptr as *const u32);
    assert_eq!(wrapped.as_slice()[4095], 0xCAFE_BABE);
    let alias: GpuBuffer<u8> = wrapped.reinterpret();
    drop(wrapped);
    assert!(!dropped.load(Ordering::SeqCst), "reinterpret alias must keep wrapped memory alive");
    drop(alias);
    assert!(dropped.load(Ordering::SeqCst), "keepalive must drop once last view drops");

    let unaligned_pages = PageBuf::<u8>::zeroed(32768).unwrap();
    let dropped2 = Arc::new(AtomicBool::new(false));
    let err = unsafe { ctx.wrap_pages(unaligned_pages.as_ptr().add(16), 128, DropFlag(dropped2.clone())) }.err().unwrap();
    assert!(err.contains("not page aligned"), "{err}");
    assert!(dropped2.load(Ordering::SeqCst));

    // `create_output_file`, `map_file`, `map_file_region`, and `load_files`.
    let dir = std::env::temp_dir().join(format!("concorde_gpu_headless_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let out_path = dir.join("out.bin");
    {
        let out = ctx.create_output_file(&out_path, 4096).unwrap();
        let payload = b"hello headless host-memory concorde!";
        // SAFETY: exclusive write to freshly created `OutputFile` buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(payload.as_ptr(), out.buffer().as_mut_ptr(), payload.len());
        }
        out.finish(payload.len(), 0o644).unwrap();
    }
    let mapped = ctx.map_file(&out_path).unwrap();
    assert_eq!(mapped.as_slice(), b"hello headless host-memory concorde!");
    let reg = ctx.map_file_region(&out_path, 0, 5).unwrap();
    assert_eq!(reg.as_slice(), b"hello");
    let loaded = ctx.load_files(&[&out_path], 2).unwrap();
    assert_eq!(loaded.bytes.as_slice(), b"hello headless host-memory concorde!");
    assert_eq!(loaded.file_start, vec![0, 36]);
    let _ = std::fs::remove_dir_all(&dir);

    // `begin_batch` must return a clear diagnostic explaining that Metal is required for resolve/ty.
    let err = ctx.begin_batch().err().expect("host-only begin_batch must return Err");
    assert!(err.contains("no Metal device is available"), "unexpected error: {err}");
}

#[test]
fn host_only_context_runs_all_buffer_and_file_ops_without_metal() {
    let _g = serial();
    let mut ctx = MetalContext::host_only();
    verify_host_buffer_ops(&mut ctx);
}

#[test]
fn simulated_headless_vm_auto_falls_back_and_respects_explicit_gpu_pin() {
    let _g = serial();
    let saved_caps = Capabilities::global();
    // SAFETY: serialized by `serial()` mutex inside this dedicated test binary.
    unsafe { std::env::set_var("CONCORDE_SIMULATE_HEADLESS_VM", "1") };

    // 1. Unpinned host with GPU initially enabled -> auto-fallback to host-only + `disable_gpu()`.
    Capabilities::set_global(Capabilities {
        units: Units::CPU.with(Units::METAL_GPU),
        cpu_threads: saved_caps.cpu_threads.max(2),
        pinned: false,
    });
    let mut ctx = MetalContext::empty().expect("unpinned headless VM must auto-fallback to host-only");
    assert!(!ctx.has_device());
    assert!(!Capabilities::global().has_gpu(), "auto-fallback must clear Units::METAL_GPU");
    verify_host_buffer_ops(&mut ctx);

    // 2. Explicitly pinned `--units gpu` -> must return a clear error rather than silently ignoring the pin.
    Capabilities::set_global(Capabilities::from_spec("gpu"));
    let err = MetalContext::empty().err().expect("explicitly pinned --units gpu must fail with 0 Metal devices");
    assert!(err.contains("CONCORDE_SIMULATE_HEADLESS_VM"), "unexpected error: {err}");

    // 3. Explicitly pinned `--units no-gpu` -> falls back cleanly to host-only with zero Metal calls.
    Capabilities::set_global(Capabilities::from_spec("no-gpu"));
    let ctx_nogpu = MetalContext::empty().expect("--units no-gpu on headless VM must succeed with host-only");
    assert!(!ctx_nogpu.has_device());

    // Restore environment and capabilities.
    unsafe { std::env::remove_var("CONCORDE_SIMULATE_HEADLESS_VM") };
    Capabilities::set_global(saved_caps);
}

#[test]
fn paravirtual_device_detection_matches_ci_vms_only() {
    assert!(!is_paravirtual_name_or_memory("Apple M5 Pro", true));
    assert!(!is_paravirtual_name_or_memory("Apple M1", true));
    assert!(is_paravirtual_name_or_memory("Apple Paravirtual device", true));
    assert!(is_paravirtual_name_or_memory("Apple Paravirtual device", false));
    assert!(is_paravirtual_name_or_memory("Discrete GPU", false));
}

/// A context that is only used for memory neither waits for the GPU lock nor keeps others from it.
#[test]
fn no_gpu_does_not_wait_for_the_gpu_lock() {
    use std::os::fd::AsRawFd;
    let _g = serial();
    if std::env::var_os("CONCORDE_GPU_LOCK").is_some_and(|v| v == "0") {
        return;
    }
    // Another process has the lock: another open file does. (Ours, if a test before this one took it, goes back first.)
    concorde_gpu::release_lock_when_idle();
    let path = std::env::temp_dir().join("concorde-gpu.lock");
    let other = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(path).unwrap();
    // SAFETY: `other` is open.
    while unsafe { libc::flock(other.as_raw_fd(), libc::LOCK_EX) } != 0 {}

    let saved_caps = Capabilities::global();
    Capabilities::set_global(Capabilities::from_spec("no-gpu"));
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let ctx = MetalContext::empty().expect("a context for memory");
        let buf: GpuBuffer<u32> = ctx.upload_slice(&[1, 2, 3]).expect("a buffer");
        let _ = tx.send(buf.as_slice()[..3].to_vec());
    });
    let got = rx.recv_timeout(std::time::Duration::from_secs(20));
    Capabilities::set_global(saved_caps);
    // (Closing `other` lets go of the lock.)
    drop(other);
    assert_eq!(got.expect("it waited for the lock"), [1, 2, 3]);
}
