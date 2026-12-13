//! Thread creation that works before `main`.
//!
//! The boot constructor runs before the Rust runtime is set up, so threads are made with `pthread_create`
//! directly: detached, 2 MiB stack (the size `std::thread` uses), no name, panics caught and printed by the hook.
//!
//! **The gate.** A thread made before `main` waits until the process reaches `main` (`open_gate`) before it runs its
//! task. The constructor runs while dyld is still running image initializers on the main thread (for 0.3-0.6 ms
//! more: the upward links' initializers, then the call of `main`), and every boot task calls into dyld from its own
//! thread: the driver bundle's `dlopen` adds images to the loader list dyld is walking there (a pointer-authentication
//! trap in `runInitializersBottomUp`), and Open Directory's first use (`getpwuid`, `confstr`'s user directories)
//! registers an image callback with dyld's allocator (a fault in `lsl::Allocator`). Both killed builds before `main`
//! now and then under load (macOS crash reports of 2026-12-12 and 2026-12-13; about 1 build in 300 in
//! `tools/determinism.py` runs), silently: the crash report on stderr is installed by `main`.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};

type Task = Box<dyn FnOnce() + Send>;

static OPEN: AtomicBool = AtomicBool::new(false);
static GATE: Mutex<()> = Mutex::new(());
static OPENED: Condvar = Condvar::new();

/// Lets the threads made before `main` run their tasks (and every later one at once). Idempotent.
pub(crate) fn open_gate() {
    if !OPEN.swap(true, Ordering::AcqRel) {
        let _g = GATE.lock().unwrap_or_else(|e| e.into_inner());
        OPENED.notify_all();
    }
}

/// Waits until `open_gate` was called.
fn wait_gate() {
    if OPEN.load(Ordering::Acquire) {
        return;
    }
    let mut g = GATE.lock().unwrap_or_else(|e| e.into_inner());
    while !OPEN.load(Ordering::Acquire) {
        g = OPENED.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}

extern "C" fn trampoline(arg: *mut c_void) -> *mut c_void {
    // SAFETY: `arg` is the `Box<Task>` leaked by `spawn`, handed to exactly one thread.
    let task: Box<Task> = unsafe { Box::from_raw(arg.cast()) };
    wait_gate();
    let _ = catch_unwind(AssertUnwindSafe(task));
    std::ptr::null_mut()
}

/// Runs `f` on a new thread once the gate is open (at once after `main`). If the thread cannot be created, runs it on
/// the calling thread instead, so a task is never lost (before `main` that waits for the gate: only `start` makes
/// threads before `main`, and it opens the gate when called after it).
pub(crate) fn spawn(f: impl FnOnce() + Send + 'static) {
    let arg: *mut c_void = Box::into_raw(Box::new(Box::new(f) as Task)).cast();
    let created = unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        let mut tid: libc::pthread_t = std::mem::zeroed();
        libc::pthread_attr_init(&mut attr);
        libc::pthread_attr_setdetachstate(&mut attr, libc::PTHREAD_CREATE_DETACHED);
        libc::pthread_attr_setstacksize(&mut attr, 2 << 20);
        let rc = libc::pthread_create(&mut tid, &attr, trampoline, arg);
        libc::pthread_attr_destroy(&mut attr);
        rc == 0
    };
    if !created {
        trampoline(arg);
    }
}
