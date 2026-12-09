//! Thread creation that works before `main`.
//!
//! The boot constructor runs before the Rust runtime is set up, so threads are made with `pthread_create`
//! directly: detached, 2 MiB stack (the size `std::thread` uses), no name, panics caught and printed by the hook.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};

type Task = Box<dyn FnOnce() + Send>;

extern "C" fn trampoline(arg: *mut c_void) -> *mut c_void {
    // SAFETY: `arg` is the `Box<Task>` leaked by `spawn`, handed to exactly one thread.
    let task: Box<Task> = unsafe { Box::from_raw(arg.cast()) };
    let _ = catch_unwind(AssertUnwindSafe(task));
    std::ptr::null_mut()
}

/// Runs `f` on a new thread. If the thread cannot be created, runs it on the calling thread instead, so a task is
/// never lost.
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
