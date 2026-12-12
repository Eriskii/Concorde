//! Ending the process with the allocator's memory given back on several threads first ([`release_and_exit`]).
//!
//! After `exit` the kernel tears the process down on one thread, and its parent wakes only when that is done: about
//! 15-20 ms per GB of touched anonymous memory under load (1 GB in 128 mappings, load 17: 20.5 ms), whatever the
//! number of mappings. `munmap` of the same memory on 8 threads at once takes 8.4 ms in all (2 threads 13.2, 16
//! threads 7.8: the kernel's page freeing does not scale further), and the teardown that follows has nothing of it
//! left to walk (`docs/SPEED.md`, "Exit").
//!
//! At the end of a build every large block (`crate::big`) and small-block chunk (`crate::small`) is dead, but other
//! threads may still run (helper threads freeing the front's world, parked pool workers that wake on a timeout,
//! Metal's and the watchdogs' threads) and any of them may touch the heap. So [`release_and_exit`]:
//!
//! 1. starts its helper threads (raw pthreads that never allocate, spinning on a flag in static memory), before
//!    anything is stopped: creating a thread takes locks a stopped thread could hold;
//! 2. suspends every other thread of the process (`thread_suspend`, until no new one shows up). A thread inside the
//!    kernel stops when it returns to user mode, so no kernel lock stays held; user-level locks some of them may hold
//!    are never taken again: from here on only `munmap` and `_exit` run;
//! 3. lists the large blocks (live and cached: the reservation's touched part in pieces of `PIECE`, the rest in one)
//!    and the chunks, reading the allocator's tables without their locks (a stopped thread may have stopped in the
//!    middle of an update: an entry met twice is unmapped twice, which is harmless with every other thread stopped;
//!    one missed is left to the teardown);
//! 4. unmaps them on the helpers and this thread, and calls `_exit`.
//!
//! What it does not touch: the system allocator's regions (Metal's and the system libraries' threads use them), Metal
//! buffers (their teardown is the driver's), thread stacks and images. No memory the allocator hands out may be
//! wrapped as a Metal buffer or otherwise used by the kernel when this runs (none is: `wrap_pages` takes `PageBuf`
//! memory).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Unmapped in pieces of at most this many bytes of touched memory, so that the threads share the work evenly.
const PIECE: usize = 8 << 20;
/// At most this many pieces (beyond: left to the teardown).
const MAX_PIECES: usize = 1 << 14;
/// Helper threads besides the calling one (measured: 8 threads in all is where the kernel stops scaling).
const HELPERS: usize = 7;
/// At most this many threads are suspended (beyond: the rest stay running, and nothing is unmapped).
const MAX_THREADS: usize = 4096;

struct Pieces(UnsafeCell<[(usize, usize); MAX_PIECES]>);
// SAFETY: written by one thread before `GO` is set, read by all after (release/acquire on `GO`).
unsafe impl Sync for Pieces {}

static PIECES: Pieces = Pieces(UnsafeCell::new([(0, 0); MAX_PIECES]));
static N: AtomicUsize = AtomicUsize::new(0);
static NEXT: AtomicUsize = AtomicUsize::new(0);
static GO: AtomicBool = AtomicBool::new(false);
static DONE: AtomicUsize = AtomicUsize::new(0);
/// Bytes of address space given back, and threads suspended (for the stamp).
static BYTES: AtomicU64 = AtomicU64::new(0);
static THREADS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" {
    fn thread_suspend(thread: libc::mach_port_t) -> libc::kern_return_t;
}

/// Whether the build ends with [`release_and_exit`] (`CONCORDE_EXIT_RELEASE` is not `0`). Safe anywhere: `getenv`
/// does not allocate.
pub fn enabled() -> bool {
    // SAFETY: `getenv` with a NUL-terminated name.
    let v = unsafe { libc::getenv(c"CONCORDE_EXIT_RELEASE".as_ptr()) };
    v.is_null() || unsafe { std::ffi::CStr::from_ptr(v) }.to_bytes() != b"0"
}

/// Gives the allocator's memory back on several threads and ends the process with `code` (`_exit`: no destructor,
/// `atexit` handler or buffered output runs, so flush stdout before). Everything the process must leave behind (the
/// executable written and closed, its output printed) must be done before this is called. With `CONCORDE_EXIT_STAMP`
/// it prints `[stamp] released <uptime ns> pieces <n> bytes <n> threads <n> us <helpers' start> <suspension> <listing>
/// <unmapping>` to stderr right before `_exit`.
pub fn release_and_exit(code: i32) -> ! {
    // SAFETY: `getenv` with a NUL-terminated name.
    let stamp = unsafe { !libc::getenv(c"CONCORDE_EXIT_STAMP".as_ptr()).is_null() };
    let now = crate::trace::uptime_ns;
    let mut t = [now(); 5];
    let mut helpers = [0 as libc::mach_port_t; HELPERS];
    let mut started = 0;
    for h in helpers.iter_mut() {
        // SAFETY: plain pthread calls; `helper` never returns and touches only static memory.
        unsafe {
            let mut attr: libc::pthread_attr_t = std::mem::zeroed();
            libc::pthread_attr_init(&mut attr);
            libc::pthread_attr_setstacksize(&mut attr, 64 << 10);
            crate::Qos::UserInitiated.apply_to_attr(&mut attr);
            let mut t: libc::pthread_t = std::mem::zeroed();
            if libc::pthread_create(&mut t, &attr, helper, std::ptr::null_mut()) == 0 {
                *h = libc::pthread_mach_thread_np(t);
                started += 1;
            }
            libc::pthread_attr_destroy(&mut attr);
        }
    }
    t[1] = now();
    let suspended = suspend_others(&helpers[..started]);
    t[2] = now();
    if let Some(n) = suspended {
        THREADS.store(n, Ordering::Relaxed);
        gather();
        t[3] = now();
        GO.store(true, Ordering::Release);
        work();
        while DONE.load(Ordering::Acquire) < started {
            std::hint::spin_loop();
        }
    }
    t[4] = now();
    if stamp {
        // Formatted on the stack: the heap is gone.
        let mut out = StackText([0; 128], 0);
        let _ = std::fmt::Write::write_fmt(
            &mut out,
            format_args!(
                "[stamp] released {} pieces {} bytes {} threads {} us {} {} {} {}\n",
                t[4],
                N.load(Ordering::Relaxed),
                BYTES.load(Ordering::Relaxed),
                THREADS.load(Ordering::Relaxed),
                (t[1] - t[0]) / 1000,
                (t[2] - t[1]) / 1000,
                t[3].saturating_sub(t[2]) / 1000,
                t[4].saturating_sub(t[3]) / 1000,
            ),
        );
        // SAFETY: writes the buffer's text to stderr.
        unsafe { libc::write(2, out.0.as_ptr().cast(), out.1) };
    }
    // SAFETY: ends the process without running handlers (the heap is gone).
    unsafe { libc::_exit(code) }
}

/// Suspends every thread of the task but this one and `keep`, until a listing shows no new thread, and returns how
/// many it suspended; `None` if it could not tell that all were (nothing may be unmapped then).
fn suspend_others(keep: &[libc::mach_port_t]) -> Option<usize> {
    let mut done = [0 as libc::mach_port_t; MAX_THREADS];
    let mut n_done = 0;
    // SAFETY: plain Mach calls on our own task and threads; the thread lists (out-of-line memory the kernel maps
    // into the task) are left mapped: the process ends.
    #[allow(deprecated)]
    unsafe {
        let me = libc::mach_thread_self();
        for _ in 0..8 {
            let mut list: libc::thread_act_array_t = std::ptr::null_mut();
            let mut n: libc::mach_msg_type_number_t = 0;
            #[allow(deprecated)]
            if libc::task_threads(libc::mach_task_self(), &mut list, &mut n) != 0 {
                return None;
            }
            let mut new = 0;
            for &t in std::slice::from_raw_parts(list, n as usize) {
                if t == me || keep.contains(&t) || done[..n_done].contains(&t) {
                    continue;
                }
                if n_done == MAX_THREADS {
                    return None;
                }
                thread_suspend(t);
                done[n_done] = t;
                n_done += 1;
                new += 1;
            }
            if new == 0 {
                return Some(n_done);
            }
        }
    }
    None
}

/// Lists what is to be unmapped into `PIECES`.
fn gather() {
    // SAFETY: only this thread writes `PIECES`, before `GO`.
    let pieces = unsafe { &mut *PIECES.0.get() };
    let mut n = 0;
    let mut push = |a: usize, len: usize| {
        if n < MAX_PIECES && len > 0 {
            pieces[n] = (a, len);
            n += 1;
        }
    };
    crate::big::each_mapping(&mut |addr, len, touched| {
        // (`munmap` takes page-aligned addresses.)
        let touched = crate::round_up_page(touched).min(len);
        let mut off = 0;
        while off < touched {
            let l = PIECE.min(touched - off);
            push(addr + off, l);
            off += l;
        }
        push(addr + off, len - off);
    });
    crate::small::each_chunk(&mut |addr, len| push(addr, len));
    N.store(n, Ordering::Release);
}

fn work() {
    let n = N.load(Ordering::Acquire);
    // SAFETY: written before `GO`, read-only now.
    let pieces = unsafe { &*PIECES.0.get() };
    loop {
        let i = NEXT.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        let (a, len) = pieces[i];
        // SAFETY: allocator memory nothing will touch again: every other thread is suspended and this one only
        // unmaps and exits.
        if unsafe { libc::munmap(a as *mut libc::c_void, len) } == 0 {
            BYTES.fetch_add(len as u64, Ordering::Relaxed);
        }
    }
}

extern "C" fn helper(_: *mut libc::c_void) -> *mut libc::c_void {
    while !GO.load(Ordering::Acquire) {
        std::hint::spin_loop();
    }
    work();
    DONE.fetch_add(1, Ordering::Release);
    // Never returns: a thread's exit runs destructors that may touch the heap.
    loop {
        // SAFETY: sleeps until the process ends.
        unsafe { libc::pause() };
    }
}

/// Text written into a fixed buffer.
struct StackText([u8; 128], usize);

impl std::fmt::Write for StackText {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let n = s.len().min(self.0.len() - self.1);
        self.0[self.1..self.1 + n].copy_from_slice(&s.as_bytes()[..n]);
        self.1 += n;
        Ok(())
    }
}

/// `CONCORDE_DETACH=1` (an experiment, off by default; `docs/SPEED.md`, "Exit"): the process the user started only
/// launches the build in a child (the same executable, arguments and environment) and ends as soon as the child
/// reports that the build ended with its output complete ([`report`]); the child's own end (the unmapping and the
/// kernel's teardown) then runs after the launcher is gone. True in the launcher, before it spawns: the boot
/// constructor leaves the device to the child.
pub fn launcher() -> bool {
    // SAFETY: `getenv` with NUL-terminated names.
    let (on, child) =
        unsafe { (libc::getenv(c"CONCORDE_DETACH".as_ptr()), libc::getenv(c"CONCORDE_DETACH_FD".as_ptr())) };
    !on.is_null() && unsafe { std::ffi::CStr::from_ptr(on) }.to_bytes() == b"1" && child.is_null()
}

/// In a launcher ([`launcher`]): runs the build in a child and returns the code to exit with as soon as the child
/// reports it (or, if the child ends without a report, its exit status). `None` elsewhere, or if the child could not
/// be started (the build then runs in this process).
pub fn detach() -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    if !launcher() {
        return None;
    }
    let mut fds = [0; 2];
    // SAFETY: a pipe; its read end is not inherited by the child.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return None;
    }
    unsafe { libc::fcntl(fds[0], libc::F_SETFD, libc::FD_CLOEXEC) };
    let exe = std::env::current_exe().ok()?;
    let child = std::process::Command::new(exe)
        .args(std::env::args_os().skip(1))
        .env("CONCORDE_DETACH_FD", fds[1].to_string())
        .spawn();
    // SAFETY: our copy of the write end; the child holds its own.
    unsafe { libc::close(fds[1]) };
    let mut child = child.ok()?;
    let mut b = [0u8; 1];
    let n = loop {
        // SAFETY: reads one byte into `b`.
        let n = unsafe { libc::read(fds[0], b.as_mut_ptr().cast(), 1) };
        if n >= 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            break n;
        }
    };
    if n == 1 {
        // SAFETY: `getenv` with a NUL-terminated name.
        if unsafe { !libc::getenv(c"CONCORDE_EXIT_STAMP".as_ptr()).is_null() } {
            eprintln!("[stamp] launcher woke {}", crate::trace::uptime_ns());
        }
        return Some(i32::from(b[0]));
    }
    let st = child.wait().ok()?;
    Some(st.code().unwrap_or_else(|| 128 + st.signal().unwrap_or(0)))
}

/// In a child of [`detach`]: tells the launcher that the build ended with `code` (0-255), everything it leaves behind
/// complete. Nothing elsewhere. Call it once, right before the process ends.
pub fn report(code: i32) {
    // SAFETY: `getenv` with a NUL-terminated name.
    let v = unsafe { libc::getenv(c"CONCORDE_DETACH_FD".as_ptr()) };
    if v.is_null() {
        return;
    }
    let Some(fd) = unsafe { std::ffi::CStr::from_ptr(v) }.to_str().ok().and_then(|s| s.parse::<i32>().ok()) else {
        return;
    };
    let b = [code.clamp(0, 255) as u8];
    // SAFETY: writes one byte to the pipe the launcher reads, then closes our end, and points stdout and stderr at
    // `/dev/null`: a reader of the launcher's output (a pipe) would otherwise wait for this process to end.
    unsafe {
        libc::write(fd, b.as_ptr().cast(), 1);
        libc::close(fd);
        let null = libc::open(c"/dev/null".as_ptr(), libc::O_WRONLY);
        if null >= 0 {
            libc::dup2(null, 1);
            libc::dup2(null, 2);
            libc::close(null);
        }
    }
}
