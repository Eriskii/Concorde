//! A crash report on stderr for SIGSEGV, SIGBUS, SIGILL, SIGTRAP and SIGFPE ([`install`], called first thing in the
//! driver's `main`): macOS writes no crash report for repeated crashes of one binary, and debuggers are off limits
//! (they pop dialogs), so the process reports itself.
//!
//! The report names the signal, the faulting address, the thread (name, stack range), the registers that matter, the
//! executable's load address, and the return addresses of the frame-pointer chain from the faulting frame (each
//! checked against the thread's stack before it is read). Symbolize them offline with
//! `atos -o <binary> -l <load address> <addresses>`. With `CONCORDE_CRASH_TRACE=1` the report also names each frame
//! (`dladdr`) and adds std's symbolized backtrace and the thread's innermost trace span; that part allocates and takes
//! locks, which is not async-signal-safe (a debugging aid). Then the previous handler runs (std's stack-overflow
//! message, or the default action), so the process still dies of the same signal.
//!
//! `CONCORDE_CRASH_TRACE` also installs both before `main` ([`install_early`], from the boot constructor), with a
//! Mach exception port whose thread reports crashes a signal handler cannot catch (e.g., an unusable or overflowed
//! stack).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};

const SIGNALS: [libc::c_int; 5] = [libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGTRAP, libc::SIGFPE];

/// The handlers that were installed before ours, by position in `SIGNALS`.
static mut PREVIOUS: [std::mem::MaybeUninit<libc::sigaction>; 5] = [const { std::mem::MaybeUninit::zeroed() }; 5];
static INSTALLED: AtomicBool = AtomicBool::new(false);
static VERBOSE: AtomicBool = AtomicBool::new(false);
/// Set by the first thread that reports; another thread crashing meanwhile waits for it rather than interleaving.
static REPORTING: AtomicBool = AtomicBool::new(false);

/// Installs the report before `main` (the driver's boot constructor calls this) when `CONCORDE_CRASH_TRACE` is set,
/// to catch crashes before `main` too. A debugging aid only: std installs its stack-overflow handler only over the
/// default action, so with this a thread that overflows its stack dies without std's message.
pub fn install_early() {
    // SAFETY: `getenv` with a NUL-terminated name.
    let v = unsafe { libc::getenv(c"CONCORDE_CRASH_TRACE".as_ptr()) };
    if !v.is_null() && unsafe { std::ffi::CStr::from_ptr(v) }.to_bytes() != b"0" {
        install();
        exceptions::start();
    }
}

/// Installs the crash report (once per process).
pub fn install() {
    if INSTALLED.swap(true, Ordering::SeqCst) {
        return;
    }
    VERBOSE.store(std::env::var_os("CONCORDE_CRASH_TRACE").is_some_and(|v| v != "0"), Ordering::Relaxed);
    for (i, &sig) in SIGNALS.iter().enumerate() {
        // SAFETY: plain sigaction calls; `PREVIOUS` is written here, before any of our handlers can run.
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = handler as *const () as usize;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            libc::sigemptyset(&mut sa.sa_mask);
            let prev = (&raw mut PREVIOUS[i]).cast::<libc::sigaction>();
            libc::sigaction(sig, &sa, prev);
        }
    }
}

/// `__darwin_arm_exception_state64`, `__darwin_arm_thread_state64` and the start of `__darwin_mcontext64`.
#[repr(C)]
struct MContext {
    far: u64,
    esr: u32,
    exception: u32,
    x: [u64; 29],
    fp: u64,
    lr: u64,
    sp: u64,
    pc: u64,
    cpsr: u32,
    pad: u32,
}

/// The start of `__darwin_ucontext` (64-bit).
#[repr(C)]
struct UContext {
    onstack: i32,
    sigmask: u32,
    ss_sp: *mut libc::c_void,
    ss_size: usize,
    ss_flags: i32,
    link: *mut libc::c_void,
    mcsize: usize,
    mcontext: *const MContext,
}

/// A fixed buffer for formatting without allocating.
struct Buf {
    b: [u8; 1024],
    n: usize,
}

impl std::fmt::Write for Buf {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let k = s.len().min(self.b.len() - self.n);
        self.b[self.n..self.n + k].copy_from_slice(&s.as_bytes()[..k]);
        self.n += k;
        Ok(())
    }
}

impl Buf {
    fn new() -> Self {
        Self { b: [0; 1024], n: 0 }
    }

    fn flush(&mut self) {
        let mut off = 0;
        while off < self.n {
            // SAFETY: writes our own buffer to stderr.
            let r = unsafe { libc::write(2, self.b[off..].as_ptr().cast(), self.n - off) };
            if r <= 0 {
                break;
            }
            off += r as usize;
        }
        self.n = 0;
    }
}

fn signal_name(sig: libc::c_int) -> &'static str {
    match sig {
        libc::SIGSEGV => "SIGSEGV",
        libc::SIGBUS => "SIGBUS",
        libc::SIGILL => "SIGILL",
        libc::SIGTRAP => "SIGTRAP",
        libc::SIGFPE => "SIGFPE",
        _ => "signal",
    }
}

/// The executable's load address (its Mach header; `atos -l`).
#[allow(deprecated)]
fn load_address() -> usize {
    // SAFETY: image 0 is the main executable.
    unsafe { libc::_dyld_get_image_header(0) as usize }
}

fn symbol(out: &mut Buf, pc: usize) {
    // SAFETY: `dladdr` fills `info` for addresses inside a loaded image.
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(pc as *const libc::c_void, &mut info) != 0 && !info.dli_sname.is_null() {
            let name = std::ffi::CStr::from_ptr(info.dli_sname).to_string_lossy();
            let _ = write!(out, " {name}+{:#x}", pc - info.dli_saddr as usize);
        }
    }
}

extern "C" fn handler(sig: libc::c_int, info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    // One report at a time: a second crashing thread waits (bounded) for the first one's report to finish.
    let mut spins = 0u32;
    while REPORTING.swap(true, Ordering::AcqRel) && spins < 2000 {
        // SAFETY: usleep is async-signal-safe.
        unsafe { libc::usleep(1000) };
        spins += 1;
    }
    let verbose = VERBOSE.load(Ordering::Relaxed);
    let mut out = Buf::new();
    // SAFETY: the kernel passes a valid siginfo and ucontext to an SA_SIGINFO handler.
    let (addr, code) = unsafe { ((*info).si_addr as usize, (*info).si_code) };
    // SAFETY: pthread calls on the current thread.
    let (me, stack_hi, stack_size) = unsafe {
        let me = libc::pthread_self();
        (me, libc::pthread_get_stackaddr_np(me) as usize, libc::pthread_get_stacksize_np(me))
    };
    let stack_lo = stack_hi.saturating_sub(stack_size);
    let mut name = [0 as libc::c_char; 64];
    // SAFETY: the buffer is 64 bytes and NUL-terminated by the call.
    unsafe { libc::pthread_getname_np(me, name.as_mut_ptr(), name.len()) };
    // SAFETY: NUL-terminated above (the call always terminates within the length).
    let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }.to_string_lossy();
    let _ = writeln!(
        out,
        "\nconcorde: crashed: {} (code {code}) at address {addr:#x} on thread '{name}' (stack {stack_lo:#x}..{stack_hi:#x})",
        signal_name(sig)
    );
    let mc = if ctx.is_null() { std::ptr::null() } else { unsafe { (*ctx.cast::<UContext>()).mcontext } };
    let load = load_address();
    let mut pcs = [0usize; 64];
    let mut n = 0;
    if !mc.is_null() {
        // SAFETY: the kernel's machine context for this thread.
        let m = unsafe { &*mc };
        let _ = writeln!(
            out,
            "  pc {:#x} lr {:#x} fp {:#x} sp {:#x} far {:#x} esr {:#x}; load address {load:#x}",
            m.pc, m.lr, m.fp, m.sp, m.far, m.esr
        );
        let _ = writeln!(
            out,
            "  x0-x7 {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x}",
            m.x[0], m.x[1], m.x[2], m.x[3], m.x[4], m.x[5], m.x[6], m.x[7]
        );
        let _ = writeln!(
            out,
            "  x8-x15 {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x}",
            m.x[8], m.x[9], m.x[10], m.x[11], m.x[12], m.x[13], m.x[14], m.x[15]
        );
        let _ = writeln!(
            out,
            "  x16-x23 {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x}",
            m.x[16], m.x[17], m.x[18], m.x[19], m.x[20], m.x[21], m.x[22], m.x[23]
        );
        let _ = writeln!(out, "  x24-x28 {:#x} {:#x} {:#x} {:#x} {:#x}", m.x[24], m.x[25], m.x[26], m.x[27], m.x[28]);
        out.flush();
        pcs[0] = m.pc as usize;
        pcs[1] = m.lr as usize;
        n = 2;
        // The faulting frame may not have pushed its record yet (a leaf): the walk starts at `fp` either way and
        // skips a return address equal to `lr`.
        let mut fp = m.fp as usize;
        while n < pcs.len() && fp >= stack_lo && fp + 16 <= stack_hi && fp & 7 == 0 {
            // SAFETY: inside this thread's stack, checked above.
            let (next, ret) = unsafe { (*(fp as *const usize), *((fp + 8) as *const usize)) };
            if !(n == 2 && ret == pcs[1]) && ret != 0 {
                pcs[n] = ret;
                n += 1;
            }
            if next <= fp {
                break;
            }
            fp = next;
        }
    }
    let _ = write!(out, "  frames (atos -l {load:#x}):");
    for &pc in &pcs[..n] {
        let _ = write!(out, " {pc:#x}");
    }
    let _ = writeln!(out);
    out.flush();
    if verbose {
        for (i, &pc) in pcs[..n].iter().enumerate() {
            let _ = write!(out, "  #{i} {pc:#x}");
            symbol(&mut out, pc);
            let _ = writeln!(out);
            out.flush();
        }
        let span = crate::trace::current_quiet();
        let _ = writeln!(out, "  innermost trace span: '{span}'");
        out.flush();
        let bt = std::backtrace::Backtrace::force_capture();
        eprintln!("  std backtrace (from the handler):\n{bt}");
    }
    REPORTING.store(false, Ordering::Release);
    // Hand over to the previous handler (std's stack-overflow check, or the default action on return, which re-runs
    // the faulting instruction).
    let i = SIGNALS.iter().position(|&s| s == sig).unwrap_or(0);
    // SAFETY: `PREVIOUS[i]` was filled by `install` before this handler was installed.
    unsafe {
        let prev = &*(&raw const PREVIOUS[i]).cast::<libc::sigaction>();
        let h = prev.sa_sigaction;
        if h == libc::SIG_DFL || h == libc::SIG_IGN {
            libc::signal(sig, libc::SIG_DFL);
        } else if prev.sa_flags & libc::SA_SIGINFO != 0 {
            let f: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) = std::mem::transmute(h);
            f(sig, info, ctx);
        } else {
            let f: extern "C" fn(libc::c_int) = std::mem::transmute(h);
            f(sig);
        }
    }
}

/// The same report from the Mach side, for crashes a signal handler cannot report: a thread that overflowed its stack
/// with no alternate signal stack (the kernel cannot push the signal frame and kills the process with SIGILL), or
/// whose stack is otherwise unusable. A thread of its own receives the task's exception messages (bad access, bad
/// instruction, arithmetic, breakpoint) before any signal exists, prints the faulting thread's state, frames and
/// faulting instruction (as mapped and as in the executable file, which tells a corrupted page of code apart from a
/// jump to a bad address), and answers "not handled", so the signal path runs as before. Started with
/// `CONCORDE_CRASH_TRACE` only (child processes inherit the exception port).
mod exceptions {
    use super::Buf;
    use std::fmt::Write as _;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Header {
        bits: u32,
        size: u32,
        remote: u32,
        local: u32,
        voucher: u32,
        id: i32,
    }

    #[repr(C, packed(4))]
    #[derive(Clone, Copy)]
    struct PortDesc {
        name: u32,
        pad1: u32,
        bits: u32,
    }

    /// `__Request__mach_exception_raise_t` (MIG, `#pragma pack(4)`), with room for a trailer.
    #[repr(C, packed(4))]
    struct Request {
        head: Header,
        descriptors: u32,
        thread: PortDesc,
        task: PortDesc,
        ndr: [u8; 8],
        exception: i32,
        code_count: u32,
        code: [i64; 2],
        trailer: [u8; 128],
    }

    #[repr(C, packed(4))]
    struct Reply {
        head: Header,
        ndr: [u8; 8],
        ret: i32,
    }

    unsafe extern "C" {
        fn mach_port_allocate(task: u32, right: u32, name: *mut u32) -> i32;
        fn mach_port_insert_right(task: u32, name: u32, poly: u32, poly_poly: u32) -> i32;
        fn task_set_exception_ports(task: u32, mask: u32, port: u32, behavior: i32, flavor: i32) -> i32;
        fn mach_msg(
            msg: *mut Header,
            option: i32,
            send: u32,
            rcv: u32,
            rcv_name: u32,
            timeout: u32,
            notify: u32,
        ) -> i32;
        fn thread_get_state(thread: u32, flavor: i32, state: *mut u32, count: *mut u32) -> i32;
        fn mach_vm_region(
            task: libc::mach_port_t,
            address: *mut u64,
            size: *mut u64,
            flavor: i32,
            info: *mut i32,
            count: *mut u32,
            object_name: *mut libc::mach_port_t,
        ) -> libc::kern_return_t;
    }

    #[repr(C)]
    #[derive(Default)]
    struct RegionInfo {
        protection: i32,
        user_tag: u32,
        _pages_resident: u32,
        _pages_shared_now_private: u32,
        _pages_swapped_out: u32,
        _pages_dirtied: u32,
        _ref_count: u32,
        _shadow_depth: u16,
        _external_pager: u8,
        _share_mode: u8,
        _pages_reusable: u32,
    }

    const VM_REGION_EXTENDED_INFO: i32 = 13;

    fn region_at(addr: u64) -> Option<(u64, u64, i32, u32)> {
        let (mut a, mut size) = (addr, 0u64);
        let mut info = RegionInfo::default();
        let mut count = (std::mem::size_of::<RegionInfo>() / 4) as u32;
        let mut obj: libc::mach_port_t = 0;
        // SAFETY: plain Mach call on our own task.
        let r = unsafe {
            mach_vm_region(
                task(),
                &mut a,
                &mut size,
                VM_REGION_EXTENDED_INFO,
                (&raw mut info).cast(),
                &mut count,
                &mut obj,
            )
        };
        (r == 0).then_some((a, a + size, info.protection, info.user_tag))
    }

    const EXC_MASKS: u32 = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6);
    const EXCEPTION_DEFAULT_CODES: i32 = (1u32 | 0x8000_0000) as i32;
    const ARM_THREAD_STATE64: i32 = 6;
    const ARM_EXCEPTION_STATE64: i32 = 7;

    #[allow(deprecated)]
    fn task() -> u32 {
        // SAFETY: returns this task's port.
        unsafe { libc::mach_task_self() }
    }

    /// Allocates the port, makes it the task's exception port and starts the receiving thread (a plain pthread: this
    /// runs before `main`).
    pub(super) fn start() {
        let mut port = 0u32;
        // SAFETY: Mach calls on our own task with valid out-pointers.
        unsafe {
            if mach_port_allocate(task(), 1, &mut port) != 0 || mach_port_insert_right(task(), port, port, 20) != 0 {
                return;
            }
            if task_set_exception_ports(task(), EXC_MASKS, port, EXCEPTION_DEFAULT_CODES, ARM_THREAD_STATE64) != 0 {
                return;
            }
            let mut attr: libc::pthread_attr_t = std::mem::zeroed();
            let mut tid: libc::pthread_t = std::mem::zeroed();
            libc::pthread_attr_init(&mut attr);
            libc::pthread_attr_setdetachstate(&mut attr, libc::PTHREAD_CREATE_DETACHED);
            libc::pthread_attr_setstacksize(&mut attr, 1 << 20);
            libc::pthread_create(&mut tid, &attr, receive, port as usize as *mut libc::c_void);
            libc::pthread_attr_destroy(&mut attr);
        }
    }

    extern "C" fn receive(arg: *mut libc::c_void) -> *mut libc::c_void {
        let port = arg as usize as u32;
        // SAFETY: names this thread.
        unsafe { libc::pthread_setname_np(c"crash-exceptions".as_ptr()) };
        loop {
            // SAFETY: a receive into a buffer of the size given.
            let mut req: Request = unsafe { std::mem::zeroed() };
            let size = std::mem::size_of::<Request>() as u32;
            let r = unsafe { mach_msg(&mut req.head, 2, 0, size, port, 0, 0) };
            if r != 0 {
                continue;
            }
            let (thread, exception, code) = (req.thread.name, req.exception, req.code);
            report(thread, exception, code);
            let mut reply = Reply {
                head: Header {
                    bits: req.head.bits & 0x1f,
                    size: std::mem::size_of::<Reply>() as u32,
                    remote: req.head.remote,
                    local: 0,
                    voucher: 0,
                    id: req.head.id + 100,
                },
                ndr: [0, 0, 0, 0, 1, 0, 0, 0],
                // KERN_FAILURE: not handled, go on to the signal.
                ret: 5,
            };
            // SAFETY: sends the reply to the kernel's reply port.
            unsafe { mach_msg(&mut reply.head, 1, reply.head.size, 0, 0, 0, 0) };
        }
    }

    /// The region an address lies in (or the next one above it): range, protection, VM tag and mapped file.
    fn describe(out: &mut Buf, what: &str, a: u64) {
        let Some((lo, hi, prot, tag)) = region_at(a) else {
            let _ = writeln!(out, "  {what} {a:#x}: no region at or above it");
            return;
        };
        let mut path = [0u8; 1024];
        // SAFETY: the buffer's length is passed.
        let n = unsafe { libc::proc_regionfilename(libc::getpid(), a, path.as_mut_ptr().cast(), path.len() as u32) };
        let file = std::str::from_utf8(&path[..n.max(0) as usize]).unwrap_or("?");
        let inside = if a < lo { " (unmapped: the next region)" } else { "" };
        let _ = writeln!(out, "  {what} {a:#x}: region {lo:#x}..{hi:#x}{inside} prot {prot} tag {tag} {file}");
    }

    fn report(thread: u32, exception: i32, code: [i64; 2]) {
        let mut out = Buf::new();
        let mut st = [0u64; 34];
        let mut count = 68u32;
        let mut ex = [0u64; 2];
        let mut ex_count = 4u32;
        // SAFETY: the buffers hold `count` words.
        let ok = unsafe { thread_get_state(thread, ARM_THREAD_STATE64, st.as_mut_ptr().cast(), &mut count) } == 0;
        unsafe { thread_get_state(thread, ARM_EXCEPTION_STATE64, ex.as_mut_ptr().cast(), &mut ex_count) };
        // SAFETY: pthread calls on a thread of this process (null if it is not a pthread).
        let (name, lo, hi) = unsafe {
            let pt = libc::pthread_from_mach_thread_np(thread);
            let mut name = [0 as libc::c_char; 64];
            if pt == 0 {
                (String::from("?"), 0, 0)
            } else {
                libc::pthread_getname_np(pt, name.as_mut_ptr(), name.len());
                let hi = libc::pthread_get_stackaddr_np(pt) as usize;
                let lo = hi.saturating_sub(libc::pthread_get_stacksize_np(pt));
                (std::ffi::CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(), lo, hi)
            }
        };
        let (fp, lr, sp, pc) = (st[29] as usize, st[30] as usize, st[31] as usize, st[32] as usize);
        let load = super::load_address();
        let _ = writeln!(
            out,
            "\nconcorde: exception {exception} (codes {:#x} {:#x}) on thread '{name}' (stack {lo:#x}..{hi:#x}): \
             pc {pc:#x} lr {lr:#x} fp {fp:#x} sp {sp:#x} far {:#x} esr {:#x}; load address {load:#x}",
            code[0],
            code[1],
            ex[0],
            ex[1] & 0xffff_ffff
        );
        if !ok {
            let _ = writeln!(out, "  (no thread state)");
        }
        out.flush();
        if sp < lo + 64 * 1024 && sp >= lo.saturating_sub(1 << 20) {
            let _ = writeln!(
                out,
                "  sp is within 64 KiB of the stack's end ({} bytes left): a stack overflow",
                sp as isize - lo as isize
            );
        }
        for (what, a) in [("pc", pc), ("sp", sp)] {
            describe(&mut out, what, a as u64);
        }
        out.flush();
        // The faulting instruction as mapped and as in the executable file (main image only).
        let text_end = load + 64 * 1024 * 1024;
        if (load..text_end).contains(&pc) && pc % 4 == 0 {
            // SAFETY: inside our own image's text (checked against a generous bound; a fault here only ends the
            // report).
            let mem = unsafe { std::ptr::read_volatile(pc as *const u32) };
            let file = std::env::current_exe().ok().and_then(|p| {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = std::fs::File::open(p).ok()?;
                f.seek(SeekFrom::Start((pc - load) as u64)).ok()?;
                let mut b = [0u8; 4];
                f.read_exact(&mut b).ok()?;
                Some(u32::from_le_bytes(b))
            });
            let _ = match file {
                Some(f) if f == mem => writeln!(out, "  instruction at pc: {mem:#010x}, as in the file"),
                Some(f) => {
                    writeln!(out, "  instruction at pc: {mem:#010x} in memory, {f:#010x} in the file: corrupted code")
                }
                None => writeln!(out, "  instruction at pc: {mem:#010x} (file not readable)"),
            };
        }
        let _ = write!(out, "  frames (atos -l {load:#x}): {pc:#x} {lr:#x}");
        let mut f = fp;
        let mut n = 0;
        while n < 48 && f >= lo && f + 16 <= hi && f & 7 == 0 {
            // SAFETY: inside the thread's stack, checked above.
            let (next, ret) = unsafe { (*(f as *const usize), *((f + 8) as *const usize)) };
            if ret != 0 && !(n == 0 && ret == lr) {
                let _ = write!(out, " {ret:#x}");
            }
            n += 1;
            if next <= f {
                break;
            }
            f = next;
        }
        let _ = writeln!(out);
        out.flush();
    }
}
