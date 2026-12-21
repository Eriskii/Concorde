#![cfg(target_os = "macos")]
//! The crash report: a child process (this test binary again) installs it and faults on a named thread; the parent
//! checks the report and that the child still died of SIGSEGV.

use std::os::unix::process::ExitStatusExt;
use std::process::Command;

#[test]
fn a_fault_is_reported_and_still_kills() {
    if std::env::var_os("CRASH_CHILD").is_some() {
        concorde_cpu::crash::install();
        std::thread::Builder::new()
            .name("faulty".into())
            .spawn(|| {
                let p = std::hint::black_box(16usize) as *const u64;
                // SAFETY: none; this is the fault under test.
                unsafe { std::ptr::read_volatile(p) }
            })
            .unwrap()
            .join()
            .unwrap();
        return;
    }
    let me = std::env::current_exe().unwrap();
    let out = Command::new(me)
        .args(["a_fault_is_reported_and_still_kills", "--exact", "--nocapture", "--test-threads=1"])
        .env("CRASH_CHILD", "1")
        .env("CONCORDE_CRASH_TRACE", "1")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.signal(), Some(libc::SIGSEGV), "{err}");
    assert!(err.contains("concorde: crashed: SIGSEGV"), "{err}");
    assert!(err.contains("at address 0x10 on thread 'faulty'"), "{err}");
    assert!(err.contains("frames (atos -l 0x"), "{err}");
}

/// With `CONCORDE_CRASH_TRACE` the Mach side reports too, also for a stack overflow on a thread without an alternate
/// signal stack (a plain pthread), where no signal handler can run.
#[test]
fn a_stack_overflow_is_reported_from_the_mach_side() {
    if std::env::var_os("CRASH_CHILD").is_some() {
        concorde_cpu::crash::install_early();
        extern "C" fn deep(_: *mut libc::c_void) -> *mut libc::c_void {
            #[inline(never)]
            fn recurse(n: u64) -> u64 {
                let pad = std::hint::black_box([n; 64]);
                if n == u64::MAX { 0 } else { recurse(n + 1) + pad[3] }
            }
            std::hint::black_box(recurse(0));
            std::ptr::null_mut()
        }
        // SAFETY: a plain pthread with a small stack, joined.
        unsafe {
            let mut attr: libc::pthread_attr_t = std::mem::zeroed();
            let mut tid: libc::pthread_t = std::mem::zeroed();
            libc::pthread_attr_init(&mut attr);
            libc::pthread_attr_setstacksize(&mut attr, 256 << 10);
            libc::pthread_create(&mut tid, &attr, deep, std::ptr::null_mut());
            libc::pthread_join(tid, std::ptr::null_mut());
        }
        return;
    }
    let me = std::env::current_exe().unwrap();
    let out = Command::new(me)
        .args(["a_stack_overflow_is_reported_from_the_mach_side", "--exact", "--nocapture", "--test-threads=1"])
        .env("CRASH_CHILD", "1")
        .env("CONCORDE_CRASH_TRACE", "1")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.signal().is_some(), "{err}");
    assert!(err.contains("concorde: exception 1"), "{err}");
    assert!(err.contains("a stack overflow"), "{err}");
}
